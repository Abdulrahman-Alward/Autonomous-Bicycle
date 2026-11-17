"""#64 (#81-#84) software checks on SYNTHETIC fixtures: data contracts and loading, IMU stream / tilt / lean-rate
analysis, observation normalisation, command gate (motor always disabled), motor-off runs and correction direction.
These tests check the software, not the hardware."""
import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hwprep import contracts, controller_io as C, dataio, imu, synthetic as S

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.load(open(ROOT / "configs" / "hwprep_v0.toml", "rb"))
DEG = math.pi / 180
HAVE_RUNS = (ROOT / "runs/ppo/v2_main/seed_0/selected.zip").exists() and (ROOT / "runs/ppo/main_rewardB/seed_0/best.zip").exists()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return S.all_imu(tmp_path_factory.mktemp("imu"))


# ---------------------------------------------------------------- contracts and loading
def test_unit_conversions():
    assert contracts.to_si("deg", 180.0) == pytest.approx(math.pi)
    assert contracts.to_si("deg_s", 57.29577951308232) == pytest.approx(1.0)
    assert contracts.to_si("rpm", 60.0) == pytest.approx(2 * math.pi)
    assert contracts.to_si("mA", 1500.0) == pytest.approx(1.5) and contracts.to_si("ms", 10.0) == pytest.approx(0.01)
    assert contracts.to_si("pwm", 127.5, {"pwm_full_scale": 255}) == pytest.approx(0.5)
    assert contracts.to_si("counts", 10.0, {"encoder_cpr": 1000}, dt=0.01) == pytest.approx(2 * math.pi)
    with pytest.raises(ValueError):
        contracts.to_si("pwm", 1.0)


def test_contract_docs_cover_every_contract():
    md = contracts.markdown()
    assert all(f"`{name}`" in md for name in contracts.CONTRACTS) and "PROPOSED" in md


def test_round_trip_and_unit_variants(tmp_path):
    cols = {"t": np.arange(5) * 0.01, "theta": np.array([0, 1, 2, 3, 4]) * DEG, "theta_dot": np.zeros(5)}
    p = dataio.write(tmp_path / "a.csv", "imu_stream", cols, S._meta(**S.IMU_META), units={"theta": "deg", "theta_dot": "rad_s"})
    ds = dataio.load(p)
    assert ds.ok and ds.units["theta"] == "deg" and np.allclose(ds["theta"], cols["theta"]) and ds.synthetic
    assert "theta_deg" in p.read_text().splitlines()[0]


def test_loader_reports_problems_instead_of_guessing(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("t_s,theta_deg\n0.00,0\n0.02,1\n0.01,2\n0.03,200\n")
    ds = dataio.load(p, "imu_stream")
    joined = " ".join(ds.errors)
    assert "metadata file" in joined and "theta_dot" in joined and "backwards" in joined and "plausible range" in joined
    assert not ds.ok


# ---------------------------------------------------------------- #81 stream
def test_stream_report_finds_every_injected_fault(files):
    r = imu.stream_report(dataio.load(files["stream"]), CFG)
    assert r["missing_by_seq_total"] == 4                                  # 3 + 1 dropped samples
    assert [round(g["t_s"]) for g in r["gaps"]] == [10, 30, 45]            # two drops and one 25 ms pause
    assert r["non_finite_samples"] == 1 and r["flagged_invalid"] == 1 and not r["continuous"]
    assert r["criteria"]["pass_81"] and r["duration_s"] >= 60 and abs(r["mean_rate_hz"] - 100) < 1


def test_stream_report_fails_short_or_slow_streams(tmp_path):
    short = imu.stream_report(dataio.load(S.imu_stream(tmp_path / "s.csv", duration=30)), CFG)
    slow = imu.stream_report(dataio.load(S.imu_stream(tmp_path / "w.csv", rate=90.0)), CFG)
    assert not short["criteria"]["pass_81"] and not short["criteria"]["duration_ok"]
    assert not slow["criteria"]["pass_81"] and not slow["criteria"]["rate_ok"]


# ---------------------------------------------------------------- #82 tilt and lean rate
def test_tilt_accuracy(files, tmp_path):
    assert imu.tilt_accuracy(dataio.load(files["known"]), CFG)["pass_82"]
    biased = imu.tilt_accuracy(dataio.load(S.imu_known_angles(tmp_path / "b.csv", bias_deg=1.5)), CFG)
    few = imu.tilt_accuracy(dataio.load(S.imu_known_angles(tmp_path / "f.csv", n_each=8)), CFG)
    assert not biased["pass_82"] and not few["pass_82"]


def test_lean_rate_units_and_sign(files):
    ok = imu.rate_consistency(dataio.load(files["sweep"]), CFG)
    unit = imu.rate_consistency(dataio.load(files["sweep_unit_error"]), CFG)
    sign = imu.rate_consistency(dataio.load(files["sweep_sign_error"]), CFG)
    assert ok["pass"] and abs(ok["scale"] - 1) < 0.05 and ok["segments"] == 4
    assert not unit["pass"] and "deg/s labelled as rad/s" in unit["diagnosis"]
    assert not sign["pass"] and "opposite sign" in sign["diagnosis"]


# ---------------------------------------------------------------- observation (#66 schema) and gate (#83)
def test_observation_spec_matches_training_environments():
    v1, v2 = C.spec_for("v1"), C.spec_for("v2")
    assert (v1.obs_dim, v1.history, v2.obs_dim, v2.history) == (5, 2, 6, 3)
    for s in (v1, v2):
        assert s.theta_max_rad == pytest.approx(15 * DEG) and s.theta_dot_scale == 5.0 and s.wheel_speed_input
        assert s.omega_scale == pytest.approx(v1.omega_scale) and s.clip == 5.0
    o = C.build_observation(v2, 3 * DEG, 0.5, 100.0, [0.1, -0.2, 0.3])
    assert np.allclose(o, [3 / 15, 0.1, 100 / v2.omega_scale, 0.1, -0.2, 0.3], atol=1e-6)
    with pytest.raises(ValueError):
        C.build_observation(v2, math.nan, 0.0, 0.0, [0, 0, 0])


def test_gate_never_enables_motor_and_clamps_rate_limits_latches():
    with pytest.raises(C.MotorEnableRefused):
        C.CommandGate(0.3, 0.1, 2, motor_enabled=True)
    g = C.CommandGate(0.3, 0.1, 2)
    outs = [g.step(1.0) for _ in range(5)]
    assert [round(o.sent, 3) for o in outs] == [0.1, 0.2, 0.3, 0.3, 0.3] and all(o.actuated == 0.0 for o in outs)
    assert g.history == pytest.approx([0.3, 0.3])                       # history = SENT commands, not raw (1.0)
    nan = g.step(math.nan)
    assert nan.latched and nan.sent == 0.0 and "non-finite" in nan.reason
    assert g.step(0.2).sent == 0.0 and g.latched                        # stays latched ...
    g.reset()
    assert not g.latched and g.step(0.05).sent == pytest.approx(0.05)   # ... until an explicit reset
    g2 = C.CommandGate(0.3, 0.1, 3)
    assert g2.step(0.1, input_ok=False, input_reason="stale").reason == "stale"


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
@pytest.mark.parametrize("family", ["lqr_tuned", "lqg", "v1", "v2"])
def test_motor_off_commands_and_direction(files, family):
    ctrl, spec = C.load_controller(family)
    d = C.direction_check(ctrl, spec, CFG["command"]["test_angles_deg"])
    assert d["pass_84"]
    log = C.motor_off_run(dataio.load(files["sweep"]), ctrl, spec, C.CommandGate(0.3, 0.1, spec.history), CFG)
    rep = C.command_report(log, 0.3, CFG["command"]["test_angles_deg"])
    assert rep["pass_83"] and rep["never_actuated"] and rep["latched_samples"] == 0
    assert C.direction_from_log(log)["pass_84"]


def test_motor_off_run_latches_on_the_first_fault(files):
    ctrl, spec = C.load_controller("lqr_tuned")
    log = C.motor_off_run(dataio.load(files["stream"]), ctrl, spec, C.CommandGate(0.3, 0.1, spec.history), CFG)
    t, latched = log["t"], log["latched"] > 0.5
    first = t[np.argmax(latched)]
    assert 9.9 < first < 10.2 and latched[t > first].all()             # 40 ms gap at 10 s -> stale -> latched
    assert np.all(log["sent"][latched] == 0.0) and "stale" in log["latch_reasons"][0]


def test_wrong_sign_controller_is_caught(files):
    ctrl, spec = C.load_controller("lqr_tuned")

    class Flipped:
        def reset(self):
            ctrl.reset()

        def act(self, obs):
            return -np.asarray(ctrl.act(obs))
    assert not C.direction_check(Flipped(), spec, [-2.0, 2.0])["pass_84"]
    log = C.motor_off_run(dataio.load(files["sweep"]), Flipped(), spec, C.CommandGate(0.3, 0.1, spec.history), CFG)
    assert not C.direction_from_log(log)["pass_84"]


def test_expected_direction_table_is_written_before_testing():
    tab = C.expected_direction_table("right")
    assert "| right | + | + |" in tab and "| left | - | - |" in tab
    with pytest.raises(KeyError):
        C.expected_direction_table("up")


def test_synthetic_files_are_labelled(files):
    for p in files.values():
        meta = json.loads(dataio.meta_path(p).read_text())
        assert meta["synthetic"] is True and "SYNTHETIC" in meta["label"]
