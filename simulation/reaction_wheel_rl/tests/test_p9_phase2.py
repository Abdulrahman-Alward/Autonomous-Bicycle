"""2026-12-21 work: #66 comparison framework, #85 CAD derivation, #87 timing/delay, #88 provenance and readiness,
#82/#84 holds, #86/#90/#91/#92 trials and their checkers. Simulation only: no hardware is touched."""
import copy
import datetime as dt
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from p9 import PI_DIR, RL_DIR, pi_module
from p9 import compare66 as C
from p9 import logs as L
from p9 import trial_checks as T
from p9.robot_sim import SIM_APPROVAL, AutoAuthorizer, SimIO

sys.path.append(str(RL_DIR / "scripts"))          # after the packages: scripts/hwprep.py must not shadow hwprep/
LEARN = pi_module("p9_learn")
TRIALS = pi_module("p9_trials")
CORE = pi_module("p9_core")
CAD = RL_DIR.parent / "reaction_wheel_prototype" / "params" / "p9_estimate_v0.toml"
V0 = str(PI_DIR / "p9_fit_actor.npz")
TODAY = dt.date.today()
quiet = lambda *_: None  # noqa: E731
FAKE_PI = {"model": "Raspberry Pi 4 Model B (test fake)", "hostname": "test"}


@pytest.fixture(autouse=True)
def _synced_fake_pi(monkeypatch):
    """Tests run on a laptop: the Pi clock check and device model are faked as a synchronised Pi (the refusal for an
    unsynchronised clock is tested separately)."""
    monkeypatch.setattr(TRIALS, "clock_status", lambda: {"ntp_synchronized": True, "utc_offset": "+0000", "timezone": "UTC"})
    monkeypatch.setattr(TRIALS, "device_info", lambda: dict(FAKE_PI))


def _approval(tmp_path, name="approval.toml", **over):
    a = {"inspected_by": "A", "approved_by": "B", "date": TODAY.isoformat(),
         "wheel_turns_freely_no_scraping": True, "collet_and_wheel_retention_checked": True,
         "motor_mount_firm_not_heat_softened": True, "wiring_and_driver_checked": True, "supply_current_limit_A": 3.0,
         "emergency_stop_tested": True, "clear_area_and_catch_ready": True, "powered_trials": True, "exploration": False,
         "max_duty": 0.8, "cutoff_deg": 15.0}
    a.update(over)
    p = tmp_path / name
    p.write_text("[approval]\n" + "".join(f"{k} = {'true' if v is True else 'false' if v is False else json.dumps(v)}\n"
                                          for k, v in a.items()))
    return str(p)


class FakeHardware(SimIO):
    """Simulator that CLAIMS to be hardware, so every hardware-only safeguard must engage."""
    is_hardware = True


class Console(LEARN.ConsoleAuthorizer):
    """The real console authorizer, fed answers (no TTY in tests)."""

    def __init__(self, answer="auto"):
        super().__init__(inp=self._inp, out=quiet, require_tty=False)
        self.answer, self.plan = answer, None

    def authorize(self, plan):
        self.plan = plan
        return super().authorize(plan)

    def _inp(self, _):
        return f"GO {self.plan['trial']}" if self.answer == "auto" else self.answer


class HeldIO(FakeHardware):
    """The operator holds the arm still at a true angle (motor supply off); the IMU reads it with noise and an error."""

    def __init__(self, imu_error_deg=0.0, **kw):
        super().__init__(seed=3, **kw)
        self.true_deg, self.imu_error = 0.0, imu_error_deg
        self.noise = np.random.default_rng(5)

    def read(self):
        lean = self.zero_true + self.true_deg + self.imu_error + self.noise.normal(0, 0.1)
        return lean, self.noise.normal(0, 0.02), (lean, self.t)

    def wait_until(self, t):
        self.t = max(self.t + 0.01, t)

    def drive(self, duty):                       # a hold must never get here
        raise AssertionError("holds must never drive the motor")


def _holds(io, out_dir, ctrl, refs_true, incl_offset=0.3, samples=50, zero=None):
    """Run record_holds answering like an operator: inclinometer reads true angle + a constant offset."""
    answers = iter(["SUPPLY OFF", f"{incl_offset:.2f}"] + [x for r in refs_true for x in (f"{r + incl_offset:.2f}", "")] + ["q"])
    pending = list(refs_true)

    def inp(prompt):
        a = next(answers)
        if prompt.startswith("Hold the arm STILL"):
            io.true_deg = pending.pop(0)
        return a
    return TRIALS.record_holds(io, ctrl, str(out_dir), io.zero_true if zero is None else zero, samples=samples,
                               out=quiet, inp=inp)


# ======================================================================================================== #66
def test_p9_lqr_lqg_designs_are_stable_and_refuse_bad_settings():
    from p9.classical import P9LQG, P9LQR
    spec = C.load_protocol()
    env = C.make_env(spec, 1, 2)
    for cls in (P9LQR, P9LQG):
        c = cls(env, design_delay=1)
        assert c.closed_loop_radius < 1.0
        with pytest.raises(ValueError, match="design_delay"):
            cls(env, design_delay=3)
    assert P9LQG(env).estimator_radius < 1.0
    with pytest.raises(ValueError, match="positive"):
        P9LQG(env, process_std=0.0)
    cfg = copy.deepcopy(env.unwrapped.cfg)
    cfg["sensors"]["wheel_speed_sensor"] = True
    from rwrl.env import ReactionWheelBalanceEnv                   # P9Env itself refuses this configuration
    with pytest.raises(ValueError, match="WITHOUT a wheel-speed sensor"):
        P9LQR(ReactionWheelBalanceEnv(cfg))


def test_classical_controllers_see_only_the_observation():
    """LQR balances the nominal model from the observation alone (no simulator truth is passed to it)."""
    spec = C.load_protocol()
    env = C.make_env(spec, 1, 5)
    c = C.build_controller({"name": "l", "kind": "lqr", "q_omega": 100.0, "r": 1.0, "design_delay": 1}, env)
    res = C.run_episode(env, c, C.episode_seeds(spec, "development", "release30")[0], {"pushes": []})
    assert not res.terminated and res.t[-1] == pytest.approx(5.0)
    with pytest.raises(C.ProtocolError, match="unknown controller"):
        C.build_controller({"name": "x", "kind": "mpc"}, env)


def test_harness_matches_the_existing_p9_evaluator_for_ppo():
    from p9 import V0_ACTOR
    from p9.evaluate import NumpyPolicy, run_episode
    from p9.simenv import P9Env
    spec = C.load_protocol()
    env = C.make_env(spec, 1, 4)
    env0 = P9Env(copy.deepcopy(env.unwrapped.cfg), {"obs": "v0"})
    ctrl = C.build_controller(spec["controllers"]["ppo"][0], env)
    for s in C.episode_seeds(spec, "development", "release30")[:2]:
        o = C.scenario_options(spec, "release30", s)
        a, b = C.run_episode(env, ctrl, s, o), run_episode(env0, NumpyPolicy(V0_ACTOR), s, dict(o))
        assert np.array_equal(a.action.astype(np.float64), np.asarray(b.sent, np.float64))


def test_seed_ranges_are_registered_and_disjoint():
    spec = C.load_protocol()
    lo80, hi80 = C.OTHER_RANGES["#80 held-out"]
    for stage in C.RANGES_66:
        for suite in spec["scenarios"]:
            sd = C.episode_seeds(spec, stage, suite)
            lo, hi = C.RANGES_66[stage]
            assert lo <= sd[0] and sd[-1] < hi and not (lo80 <= sd[0] < hi80)
    bad = copy.deepcopy(spec)
    bad["scenarios"]["push10"]["seed_offset"] = 0                       # same seeds as release30
    with pytest.raises(C.ProtocolError, match="share seeds"):
        C.check_seed_plan(bad)
    bad = copy.deepcopy(spec)
    bad["scenarios"]["push10"]["episodes"] = 100_000
    with pytest.raises(C.ProtocolError, match="leave the heldout range"):
        C.episode_seeds(bad, "heldout", "push10")


def _analysis(tmp_path, classes=("HARDWARE",), synthetic=False, name="sysid.json", tau_ok=True, verdict=True):
    import p9_analyze_logs as A
    phys = {"K_t": {"median": 0.0123, "basis": "IDENTIFIED"}, "R": {"median": 0.71, "basis": "IDENTIFIED"},
            "J_pivot_a": {"median": 0.0099, "basis": "IDENTIFIED"}, "b_p": {"median": 1e-3, "basis": "IDENTIFIED"}}
    an = {"provenance": {"classes": list(classes), "synthetic": synthetic}, "physical": phys}
    if verdict:
        an["reliability"] = A.reliability_88(an, {"tau_reliable": tau_ok, "alpha_fixed_from_releases": True,
                                                  "at_grid_edge": False,
                                                  "tau_unreliable_because": [] if tau_ok else ["fit R2 0.20 < 0.5"]})
    f = tmp_path / name
    f.write_text(json.dumps(an))
    return f


def _calibrated_copy(tmp_path, analysis=None, set_params=None, **cal):
    analysis = analysis or _analysis(tmp_path)
    c = {"issue": "#88", "analysis_file": str(analysis), "analysis_sha256": C.sha256(analysis), "synthetic": False,
         "reviewed_by": "Team", "parameters_from_analysis": []}
    c.update(cal)
    c = {k: v for k, v in c.items() if v is not None}
    text = CAD.read_text()
    for name, (value, status) in (set_params or {}).items():          # replace value/status of [params.NAME]
        import re
        block = re.search(rf"\[params\.{name}\]\n(?:(?!\[).*\n)*", text).group(0)
        new = re.sub(r"(?m)^value = .*$", f"value = {value!r}", block)
        new = re.sub(r'(?m)^status = .*$', f'status = "{status}"', new)
        text = text.replace(block, new)
    p = tmp_path / "p9_calibrated_test.toml"
    p.write_text(text + "\n[calibration]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in c.items()))
    return p


def test_params_info_recognises_only_reviewed_real_calibrations(tmp_path):
    assert not C.params_info(CAD)["is_calibrated"] and C.params_info(CAD)["is_cad_estimate"]
    assert C.params_info(_calibrated_copy(tmp_path))["is_calibrated"]
    for bad in ({"synthetic": True}, {"reviewed_by": " "}, {"issue": "#65"}, {"analysis_sha256": ""},
                {"analysis_sha256": "ab" * 32}, {"analysis_file": str(tmp_path / "missing.json")}):
        assert not C.params_info(_calibrated_copy(tmp_path, **bad))["is_calibrated"], bad
    # the analysis it points at must come from HARDWARE logs only
    for kw in ({"classes": ("SYNTHETIC",), "synthetic": True}, {"classes": ("HARDWARE", "UNLABELLED")}):
        an = _analysis(tmp_path, name="a2.json", **kw)
        assert not C.params_info(_calibrated_copy(tmp_path, analysis=an))["is_calibrated"], kw


def test_calibration_cannot_pass_unreliable_identified_values_as_validated(tmp_path):
    """#87/#88: identified values never pass silently as measurements, and unreliable ones are refused."""
    def problems(**kw):
        info = C.params_info(_calibrated_copy(tmp_path, **kw))
        return info["is_calibrated"], " | ".join(info["calibration_problems"])
    good, bad_an = _analysis(tmp_path, name="ok.json"), _analysis(tmp_path, name="bad.json", tau_ok=False)
    # reliable analysis, identified K_t declared and labelled calc: accepted
    ok, why = problems(analysis=good, parameters_from_analysis=["K_t"], set_params={"K_t": (0.0123, "calc")})
    assert ok, why
    # the same copy when the analysis rejected tau: refused, with the reason
    ok, why = problems(analysis=bad_an, parameters_from_analysis=["K_t"], set_params={"K_t": (0.0123, "calc")})
    assert not ok and "NOT RELIABLE" in why and "R2 0.20" in why
    # alpha-derived J_pivot stays usable when only tau is unreliable
    ok, why = problems(analysis=bad_an, parameters_from_analysis=["J_pivot"], set_params={"J_pivot": (0.0099, "calc")})
    assert ok, why
    # pivot damping is never identifiable
    ok, why = problems(analysis=good, parameters_from_analysis=["b_p"], set_params={"b_p": (1e-3, "calc")})
    assert not ok and "b_p" in why
    # an identified value labelled as a measurement or a datasheet value: refused
    for st in ("measured", "datasheet"):
        ok, why = problems(analysis=good, parameters_from_analysis=["K_t"], set_params={"K_t": (0.0123, st)})
        assert not ok and "not measurements" in why, st
    # an undeclared copy of an identified value (even relabelled measured): refused
    ok, why = problems(analysis=good, set_params={"R": (0.71, "measured")})
    assert not ok and "not listed in parameters_from_analysis" in why
    # a different, really measured value is not mistaken for a copy
    ok, why = problems(analysis=good, set_params={"R": (0.9, "measured")})
    assert ok, why
    # missing declaration, unknown parameter, or an analysis without a verdict: refused
    assert not problems(analysis=good, parameters_from_analysis=None)[0]
    assert not problems(analysis=good, parameters_from_analysis=["m"])[0]
    ok, why = problems(analysis=_analysis(tmp_path, name="old.json", verdict=False))
    assert not ok and "no reliability verdict" in why


def test_reliability_verdict_marks_physical_values():
    import p9_analyze_logs as A
    an = {"physical": {"K_t": {"median": 1.0, "basis": "IDENTIFIED"}, "J_B": {"median": 1.0, "basis": "IDENTIFIED"},
                       "b_p": {"median": 1.0, "basis": "x"}}}
    v = A.reliability_88(an, {"tau_reliable": False, "alpha_fixed_from_releases": True, "at_grid_edge": False,
                              "tau_unreliable_because": ["tau profile is flat"]})
    assert not v["tau_eff_reliable"] and "K_t" in v["unreliable_parameters"] and "J_B" not in v["unreliable_parameters"]
    assert an["physical"]["K_t"]["reliable"] is False and an["physical"]["K_t"]["basis"].startswith("NOT RELIABLE")
    assert an["physical"]["J_B"]["reliable"] is True and an["physical"]["b_p"]["reliable"] is False
    edge = A.reliability_88({}, {"tau_reliable": True, "alpha_fixed_from_releases": False, "at_grid_edge": True})
    assert {"K_t", "J_B"} <= set(edge["unreliable_parameters"]) and edge["delay_at_grid_edge"]
    assert set(A.reliability_88({}, None)["unreliable_parameters"]) >= {"K_t", "R", "J_pivot_a"}


def _agreed_protocol(tmp_path, params, name="protocol.toml"):
    src = C.PROTOCOL_DEFAULT.read_text().replace('status = "PROVISIONAL"           # PROVISIONAL', 'status = "AGREED"  # was')
    src = src.replace('agreement_ref = ""', 'agreement_ref = "https://example.invalid/agreement"')
    src = src.replace('params = "../reaction_wheel_prototype/params/p9_estimate_v0.toml"', f'params = "{params}"')
    p = tmp_path / name
    p.write_text(src)
    return p


def _tuned(tmp_path, params, proto, stage="tuning"):
    t = tmp_path / "tuned.json"
    t.write_text(json.dumps({"params_sha256": C.sha256(params), "protocol_sha256": C.sha256(proto), "stage": stage,
                             "weights": {}}))
    return t


def test_final_comparison_refused_until_every_guard_holds(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REGISTRY_DIR", tmp_path / "registry")
    spec = C.load_protocol()
    with pytest.raises(C.ProtocolError, match="not AGREED"):
        C.freeze(spec, "nothing.json")
    with pytest.raises(C.ProtocolError) as e:
        C.check_final_allowed(spec, tmp_path / "t.json", tmp_path / "out")
    msg = str(e.value)
    assert "no freeze record" in msg and "not calibrated" in msg and "PROVISIONAL" in msg
    # an AGREED protocol on the CAD estimate still cannot be frozen
    proto_cad = _agreed_protocol(tmp_path, CAD, "p_cad.toml")
    with pytest.raises(C.ProtocolError, match="not a reviewed calibrated"):
        C.freeze(C.load_protocol(proto_cad), _tuned(tmp_path, CAD, proto_cad))
    cal = _calibrated_copy(tmp_path)
    proto = _agreed_protocol(tmp_path, cal)
    spec_ok = C.load_protocol(proto)
    with pytest.raises(C.ProtocolError, match="different model"):
        C.freeze(spec_ok, _tuned(tmp_path, CAD, proto))
    with pytest.raises(C.ProtocolError, match="tuning stage of this protocol"):
        C.freeze(spec_ok, _tuned(tmp_path, cal, proto, stage="development"))
    with pytest.raises(C.ProtocolError, match="tuning stage of this protocol"):
        C.freeze(spec_ok, _tuned(tmp_path, cal, proto_cad))                 # tuned under another protocol
    tuned = _tuned(tmp_path, cal, proto)
    C.freeze(spec_ok, tuned)
    with pytest.raises(C.ProtocolError, match="done once"):
        C.freeze(spec_ok, tuned)                                             # whatever output path: fixed registry
    C.check_final_allowed(spec_ok, tuned, tmp_path / "heldout")
    # what the freeze covers: protocol, model file, code/config (rwrl, rwp, base config), output folder
    files = [str(f) for f in C.code_files(spec_ok)]
    assert any(f.endswith("rwrl/env.py") for f in files) and any(f.endswith("rwp/params.py") for f in files)
    assert any(f.endswith("configs/train_p9_fit.toml") for f in files) and any(f.endswith("env_default.toml") for f in files)
    real = C.code_hashes(spec_ok)
    monkeypatch.setattr(C, "code_hashes", lambda spec=None: dict(real, **{"x/rwrl/env.py": "changed"}))
    with pytest.raises(C.ProtocolError, match="code or configuration changed"):
        C.check_final_allowed(spec_ok, tuned, tmp_path / "heldout")
    monkeypatch.setattr(C, "code_hashes", lambda spec=None: real)
    cal.write_text(cal.read_text().replace("[params.g]", "[params.g]  # edited after the freeze"))
    with pytest.raises(C.ProtocolError, match="model parameter file changed"):
        C.check_final_allowed(spec_ok, tuned, tmp_path / "heldout")
    (tmp_path / "heldout").mkdir()
    with pytest.raises(C.ProtocolError, match="exists"):
        C.check_final_allowed(spec_ok, tuned, tmp_path / "heldout")
    proto.write_text(proto.read_text() + "\n# edited\n")
    with pytest.raises(C.ProtocolError, match="protocol changed"):
        C.check_final_allowed(C.load_protocol(proto), tuned, tmp_path / "heldout2")


def test_final_lock_is_taken_before_any_held_out_episode_and_only_once(tmp_path, monkeypatch):
    """No held-out episode is run here: only the lock and the library-level refusal are exercised."""
    monkeypatch.setattr(C, "REGISTRY_DIR", tmp_path / "registry")
    cal = _calibrated_copy(tmp_path)
    proto = _agreed_protocol(tmp_path, cal)
    spec = C.load_protocol(proto)
    tuned = _tuned(tmp_path, cal, proto)
    C.freeze(spec, tuned)
    with pytest.raises(C.ProtocolError, match="only by the one-time final"):
        C.evaluate(spec, "heldout", [])                                      # library callers cannot bypass the guards
    token = C.start_final(spec, tuned, tmp_path / "out1")
    assert (tmp_path / "registry" / C.FINAL_LOCK_NAME).exists() and C._final_lock_matches(token)
    assert not C._final_lock_matches("wrong")
    with pytest.raises(C.ProtocolError, match="already started"):          # a new --out does not help
        C.start_final(spec, tuned, tmp_path / "out2")


def test_seed_plan_has_a_lower_bound(tmp_path):
    spec = C.load_protocol()
    for off in (-100_000, -2_000_000):
        bad = copy.deepcopy(spec)
        bad["scenarios"]["push10"]["seed_offset"] = off
        with pytest.raises(C.ProtocolError, match="leave the"):
            C.episode_seeds(bad, "heldout", "push10")


def test_cli_final_is_refused_on_the_provisional_protocol(tmp_path, monkeypatch):
    import p9_compare66
    monkeypatch.setattr(C, "REGISTRY_DIR", tmp_path / "registry")
    with pytest.raises(C.ProtocolError, match="final comparison refused"):
        p9_compare66.main(["final", "--tuned", str(tmp_path / "t.json"), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists() and not (tmp_path / "registry" / C.FINAL_LOCK_NAME).exists()


def test_parallel_evaluation_is_identical_and_criteria_apply_limits():
    spec = C.load_protocol()
    for s in spec["scenarios"].values():
        s["episodes_development"], s["seconds"] = 2, 1.0
    ctrls = [{"name": "p9_fit_v0", "kind": "ppo", "policy": spec["controllers"]["ppo"][0]["policy"]},
             {"name": "lqr", "kind": "lqr", "q_omega": 100.0, "r": 1.0, "design_delay": 1}]
    a = C.evaluate(spec, "development", ctrls, delays=[1], log=quiet, workers=1)["summaries"]
    b = C.evaluate(spec, "development", ctrls, delays=[1], log=quiet, workers=2)["summaries"]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    with pytest.raises(C.ProtocolError, match="unknown stage"):
        C.evaluate(spec, "final", ctrls, log=quiet)
    spec["controllers"]["ppo"] = [{"name": "x"}]
    summ = {"x": {"1": {"s": {"strong_reversals_per_s": {"mean": 0.4}, "osc_band_share_2_8hz": {"mean": 0.9}, "chatter_trips": 0}},
                  "2": {"s": {"strong_reversals_per_s": {"mean": 0.6}, "osc_band_share_2_8hz": {"mean": 0.1}, "chatter_trips": 3}}}}
    r = C.check_criteria(spec, summ)["per_controller"]["x"]
    assert r["oscillation"] == {"delay1/s": True, "delay2/s": False} and r["no_sustained_oscillation"] is False
    assert r["no_chatter_stop_nominal_delay"] is True                    # nominal delay 1 had no trip


# ======================================================================================================== #85
# the CAD archive is deliberately not committed (it holds a pickle; tests/test_p9_integration.py NOT_COMMITTED)
needs_cad_zip = pytest.mark.skipif(not (RL_DIR / "p9" / "evidence" / "P9_85_mass_props.zip").exists(),
                                   reason="P9_85_mass_props.zip is not in this checkout (not committed)")


@needs_cad_zip
def test_cad_derivation_reproduces_the_v0_estimate_and_never_opens_the_pickle(monkeypatch):
    import p9_mass_props_85 as M
    read = []
    orig = zipfile.ZipFile.read
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda self, name, *a: read.append(name) or orig(self, name, *a))
    geo, _ = M.load_geometry()
    assert read == ["p9_cad_geometry.json"]
    p = M.properties(geo, M.estimated_masses(geo))
    assert p["m_kg"] == pytest.approx(0.62, abs=0.005) and p["h_m"] == pytest.approx(0.115, abs=0.001)
    assert p["J_pivot_kgm2"] == pytest.approx(0.0092, abs=1e-4) and p["I_w_kgm2"] == pytest.approx(4.1e-4, abs=1e-5)
    # round trip: the CAD's own m g h and alpha give back the CAD J_pivot
    c = M.combine(geo, M.estimated_masses(geo), {}, p["gravity_torque_per_rad_Nm"],
                  M.properties(geo, M.estimated_masses(geo), I_m=2e-5)["alpha_per_s2"])
    assert c["J_pivot_from_releases_kgm2"] == pytest.approx(p["J_pivot_kgm2"], rel=1e-9)
    with pytest.raises(ValueError):
        M.combine(geo, M.estimated_masses(geo), {}, -0.7)
    with pytest.raises(ValueError):
        M.combine(geo, M.estimated_masses(geo), {}, 0.7, 0.0)


@needs_cad_zip
def test_cad_record_loads_with_the_calibration_loader_and_claims_nothing_measured(tmp_path):
    import p9_mass_props_85 as M
    from hwprep.calibration import load_measured
    M.main(["--out", str(tmp_path)])
    rec = tmp_path / "p9_cad_85_params.toml"
    vals, errors, warnings = load_measured(rec)
    assert not errors and not warnings
    assert set(vals) == {"m", "h", "J_pivot", "I_w", "N"} and {v["status"] for v in vals.values()} == {"CAD"}
    assert all("not a statistical bound" in vals[k]["uncertainty"] for k in ("m", "h", "J_pivot", "I_w"))
    assert "measured" not in rec.read_text().split("[meta]")[1].split("[params.m]")[0]


@needs_cad_zip
def test_cad_tool_refuses_bad_scale_readings(tmp_path):
    import p9_mass_props_85 as M
    for bad in ({"motor_envelope": 0}, {"motor_envelope": -3}, {"spare_part": 10}):
        f = tmp_path / "m.json"
        f.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            M.main(["--masses", str(f), "--out", str(tmp_path / "o")])
    f.write_text(json.dumps({"motor_envelope": 320.0}))
    M.main(["--masses", str(f), "--out", str(tmp_path / "o")])
    d = json.loads((tmp_path / "o" / "p9_mass_props_85_with_team_inputs.json").read_text())
    assert d["combined"]["mass_source"]["motor_envelope"] == "MEASURED"
    assert d["combined"]["mass_source"]["arm"] == "CAD-ESTIMATE"


# ======================================================================================================== #87/#88
def _synthetic_dir(tmp_path, n_logs=3, n_rel=10, fmt="learn_trial", seconds=8):
    from p9 import sysid
    from p9_sysid_validate import Dither, realistic
    d = tmp_path / "logs"
    d.mkdir()
    for i in range(n_logs):
        lg, _ = sysid.synthetic_log(None, seconds=seconds, seed=30 + i, zero_error_deg=1.0, policy=Dither(0.1, i),
                                    overrides=realistic(), name=f"s{i}")
        lg.loop_s = np.full(lg.t.size, 0.004 + 0.001 * i)
        L.write_synthetic(lg, d / f"trial_{i + 1:05d}.csv", fmt)
    for i in range(n_rel):
        lg, _ = sysid.synthetic_release(None, seed=70 + i, zero_error_deg=1.0, start_deg=(1.0 if i % 2 == 0 else -1.0),
                                        overrides=realistic())
        L.write_synthetic(lg, d / f"release_{i + 1:02d}.csv", "release")
    return d


@pytest.mark.parametrize("fmt", ["rl_demo", "pd", "learn_trial", "release"])
def test_synthetic_writer_uses_the_pi_formats_and_always_marks_synthetic(tmp_path, fmt):
    from p9 import sysid
    lg, _ = sysid.synthetic_log(None, seconds=1, seed=31, zero_error_deg=0.0)
    p = L.write_synthetic(lg, tmp_path / f"rl_x_{fmt}.csv", fmt)
    back = L.load(p)
    assert back.fmt == fmt and back.t.size == lg.t.size and not back.issues
    assert np.allclose(np.degrees(back.theta), np.degrees(lg.theta), atol=2e-3)
    if fmt != "release":
        assert np.allclose(back.u, lg.u, atol=1e-3)
    assert L.provenance(p)["class"] == L.SYNTHETIC
    assert json.loads(p.with_name(p.name + ".provenance.json").read_text())["synthetic"] is True


def test_provenance_classes(tmp_path):
    from p9 import sysid
    lg, _ = sysid.synthetic_log(None, seconds=1, seed=31)
    p = L.write_synthetic(lg, tmp_path / "trial_00001.csv", "learn_trial")
    p.with_name(p.name + ".provenance.json").unlink()
    assert L.provenance(p)["class"] == L.UNLABELLED
    assert L.provenance(p, {"log": "x"})["class"] == L.HARDWARE
    assert L.provenance(p, {"synthetic": True})["class"] == L.SYNTHETIC
    p.with_suffix(".json").write_text(json.dumps({"io": "hardware", "csv_sha256": L.load(p).sha256}))
    assert L.provenance(p)["class"] == L.HARDWARE
    p.with_suffix(".json").write_text(json.dumps({"io": "hardware", "csv_sha256": "0" * 64}))
    assert L.provenance(p)["class"] == L.UNLABELLED                     # file changed after it was recorded
    p.with_suffix(".json").write_text(json.dumps({"io": "hardware"}))
    assert L.provenance(p)["class"] == L.UNLABELLED                     # no csv_sha256: cannot be verified (fail closed)
    p.with_suffix(".json").write_text(json.dumps({"io": "simulation"}))
    assert L.provenance(p)["class"] == L.SYNTHETIC
    p.with_suffix(".json").unlink()
    p.with_name(p.name + ".provenance.json").write_text("{not json")
    assert L.provenance(p)["class"] == L.UNLABELLED                     # corrupt sidecar: no crash, not trusted
    side = p.with_name(p.name + ".provenance.json")
    for body, cls in (({"synthetic": False, "io": "simulation"}, L.SYNTHETIC), ({"synthetic": False, "io": "bench"}, L.UNLABELLED),
                      ({"synthetic": False, "io": "hardware"}, L.HARDWARE), ({"io": "hardware"}, L.SYNTHETIC)):
        side.write_text(json.dumps(body))
        assert L.provenance(p)["class"] == cls, body


def test_analyzer_refuses_to_mix_synthetic_and_hardware(tmp_path):
    import p9_analyze_logs
    d = _synthetic_dir(tmp_path, n_logs=1, n_rel=1, seconds=2)
    shutil.copy(RL_DIR / "p9/evidence/physical/rl_073543_EXCERPT_last40_rows.csv", d / "rl_073543_EXCERPT_last40_rows.csv")
    with pytest.raises(SystemExit, match="refusing to analyse SYNTHETIC"):
        p9_analyze_logs.main(["--dir", str(d), "--out", str(tmp_path / "a"), "--no-identify"])


def t_ok(s):
    import p9_analyze_logs as A
    return bool(A.timing_87([], s)["identified_delay"]["tau_reliable"])


def test_readiness_end_to_end_on_synthetic_pi_logs(tmp_path):
    """#88: the analysis runs on logs in the exact Pi formats + releases and produces identification, the held-out
    prediction check (MAE/RMSE) and the #87 timing, all bannered SYNTHETIC."""
    import p9_analyze_logs
    d = _synthetic_dir(tmp_path)
    out = tmp_path / "a"
    p9_analyze_logs.main(["--dir", str(d), "--out", str(out), "--n-boot", "3"])
    rep = json.loads((out / "run_summary.json").read_text())
    md = (out / "run_summary.md").read_text()
    assert rep["provenance"]["synthetic"] and md.startswith("# P9 log analysis - SYNTHETIC DATA")
    s = json.loads((out / "sysid.json").read_text())
    assert s["provenance"]["label"].startswith("SYNTHETIC") and s["provenance"]["synthetic"] is True
    assert "estimate" in s["release"]
    assert s["balancing"]["alpha_fixed"] and s["balancing"]["estimate"]["d"] == 1
    v = s["reliability"]                       # the verdict is in the file a calibration must point at
    assert v["tau_eff_reliable"] == t_ok(s) and v["not_identifiable_parameters"] == ["b_p"]
    assert all(("reliable" in s["physical"][k]) for k in ("K_t", "R", "J_B", "b_p"))
    assert s["physical"]["b_p"]["reliable"] is False
    assert (s["physical"]["K_t"]["reliable"] is False) == (not v["tau_eff_reliable"])
    pc = s["prediction_check_88"]
    assert len(pc["per_log"]) == 3 and pc["mean"]["identified"]["mae_deg"] > 0 and pc["mean"]["identified"]["rmse_deg"] > 0
    t = rep["timing_87"]
    pooled = t["software_loop"]["pooled_complete_powered_logs"]
    assert pooled["logs"] == 3 and pooled["max"] == pytest.approx(6.0, abs=0.01)
    assert t["end_to_end"]["status"] == "NOT MEASURED" and t["identified_delay"]["steps"] == 1
    assert "3. End-to-end delay" in md and "NOT MEASURED" in md
    meta = json.loads(next((out / "balance_log").glob("*.meta.json")).read_text())
    assert meta["synthetic"] is True and meta["safety_checks_confirmed"] is False


def test_long_delay_log_path_equals_the_simulator_path_at_its_maximum():
    import p9_delay_validate as V
    from p9 import sysid
    a, _ = sysid.synthetic_log(None, seconds=2, seed=50, zero_error_deg=1.0, policy=V.Dither(0.1, 150),
                               overrides=V.overrides(3), name="x")
    b, _ = V.delayed_log(None, 2, 50, V.Dither(0.1, 150), 3, "x")
    assert np.array_equal(a.theta, b.theta) and np.array_equal(a.u, b.u)


def test_timing_flags_unreliable_tau_and_grid_edge():
    import p9_analyze_logs as A
    from p9 import sysid

    def sr(r2, flat, d=1, alpha=80.0):
        return {"balancing": {"estimate": {"d": d, "tau": 2.0, "tau_eff": 1.5}, "ci95": {"tau_eff": [1.4, 1.6]},
                              "delay_profile_rel_sse": {0: 3.0, 1: 1.0, 4: 1.2, 3: 1.01}, "r2": r2, "alpha_fixed": alpha,
                              "tau_profile": {"flat": flat, "min_rise": 0.0 if flat else 0.02}}}
    t = A.timing_87([], sr(0.15, False, d=max(sysid.DELAYS)))
    assert t["identified_delay"]["at_grid_edge"] and not t["identified_delay"]["tau_reliable"]
    md = "\n".join(A.timing_md(t))
    assert "CANNOT SUPPORT" in md and "edge of the search grid" in md and "R2 0.15" in md
    ok = A.timing_87([], sr(0.8, False))["identified_delay"]
    assert ok["tau_reliable"] and ok["tau_eff_s"] == 1.5
    if "tau_eff_validated_interval_s" in ok:                         # present once the validation study exists
        lo, hi = ok["tau_eff_validated_interval_s"]
        assert lo < 1.5 < hi
    flat = A.timing_87([], sr(0.8, True))["identified_delay"]
    assert not flat["tau_reliable"] and "flat" in "; ".join(flat["tau_unreliable_because"])
    free = A.timing_87([], sr(0.8, False, alpha=None))["identified_delay"]
    assert not free["tau_reliable"] and "alpha not fixed" in "; ".join(free["tau_unreliable_because"])


def test_tau_profile_detects_a_flat_fit():
    """Handoff stand-in (strong viscous friction, long tau): the profile is flat - tau cannot be supported. Nominal
    robot: the fit worsens away from the estimate."""
    from p9 import sysid
    from p9.robot_sim import SimIO
    sys.path.insert(0, str(RL_DIR / "scripts"))
    import p9_delay_validate as V
    from p9_sysid_validate import Dither
    out = {}
    for name, truth in (("nominal", None), ("handoff", SimIO(truth=str(RL_DIR / "p9/sim_truth/p9_truth_test_handoff.toml")).truth)):
        logs = [sysid.synthetic_log(truth, seconds=20, seed=s, zero_error_deg=1.0, policy=Dither(0.0, s),
                                    overrides=V.overrides(1), name=f"x{s}")[0] for s in (0, 1, 2, 3)]
        r = sysid.identify(logs, n_boot=2, alpha_fixed=None)
        out[name] = sysid.tau_profile(logs, r)
        assert r["estimate"]["tau_eff"] == pytest.approx(r["estimate"]["tau"] / (1 + r["estimate"]["phi_v"]))
    assert out["handoff"]["flat"] and not out["nominal"]["flat"]


# ======================================================================================================== #82/#84 holds
def test_holds_never_drive_and_need_supply_off(tmp_path):
    io = HeldIO()
    ctrl = TRIALS.FixedController("pd", 3.0, 0.25)
    with pytest.raises(RuntimeError, match="not confirmed"):
        TRIALS.record_holds(io, ctrl, str(tmp_path / "h"), 90.0, out=quiet, inp=lambda _: "yes")

    class Stuck(HeldIO):
        def motor_is_off(self):
            return False
    with pytest.raises(RuntimeError, match="not all off"):
        TRIALS.record_holds(Stuck(), ctrl, str(tmp_path / "h"), 90.0, out=quiet, inp=lambda _: "SUPPLY OFF")
    with pytest.raises(ValueError, match="at least 10"):
        TRIALS.record_holds(io, ctrl, str(tmp_path / "h"), 90.0, samples=5, out=quiet, inp=lambda _: "SUPPLY OFF")
    files = _holds(io, tmp_path / "h", ctrl, [0.0, 5.0, -5.0])
    assert len(files) == 3 and io.motor_is_off()


@pytest.mark.parametrize("ctrl_args", [("pd", 3.0, 0.25, None), ("ppo", None, None, V0)])
def test_holds_meet_82_and_84_with_an_accurate_imu(tmp_path, ctrl_args):
    ctrl = TRIALS.FixedController(*ctrl_args)
    _holds(HeldIO(), tmp_path / "h", ctrl, [0.0, 5.0, -5.0, 4.8])
    holds = T.load_holds(tmp_path / "h")
    c82, c84 = T.check_82(holds), T.check_84(holds)
    assert c82["met"] and c84["met"], (c82, c84)
    assert all(h["provenance"] == L.HARDWARE for h in holds)          # FakeHardware claims hardware


def test_holds_fail_82_with_an_imu_error_and_84_with_a_reversed_command(tmp_path):
    _holds(HeldIO(imu_error_deg=1.4), tmp_path / "h", TRIALS.FixedController("pd", 3.0, 0.25), [0.0, 5.0, -5.0])
    holds = T.load_holds(tmp_path / "h")
    assert not T.check_82(holds)["met"]
    # tamper: flip the logged command of the +5 hold; the sha check and the sign check must both catch it
    p = sorted((tmp_path / "h").glob("holds_*.csv"))[1]
    txt = p.read_text().splitlines()
    hdr = txt[0].split(",")
    ci = hdr.index("command")
    rows = [r.split(",") for r in txt[1:]]
    for r in rows:
        r[ci] = f"{-float(r[ci]):+.4f}"
    p.write_text("\n".join([txt[0]] + [",".join(r) for r in rows]) + "\n")
    c84 = T.check_84(T.load_holds(tmp_path / "h"))
    bad = [r for r in c84["holds"] if r["file"] == p.name][0]
    assert not c84["met"] and not bad["pass"] and bad["expected_sign_share"] < 0.1
    assert any("sha256" in x for x in bad["problems"])


def test_simulated_holds_never_satisfy_82_or_84(tmp_path):
    class SimHeld(HeldIO):
        is_hardware = False
    _holds(SimHeld(), tmp_path / "h", TRIALS.FixedController("pd", 3.0, 0.25), [0.0, 5.0, -5.0])
    holds = T.load_holds(tmp_path / "h")
    assert {h["provenance"] for h in holds} == {L.SYNTHETIC}
    assert not T.check_82(holds)["met"] and not T.check_84(holds)["met"]


# ======================================================================================================== #86/#90/#91/#92 trials
def test_fixed_controller_refuses_missing_or_bad_settings():
    for args in (("pd", None, 0.2), ("pd", 3.0, None), ("pd", -3.0, 0.2), ("pd", float("nan"), 0.2)):
        with pytest.raises(ValueError):
            TRIALS.FixedController(*args)
    with pytest.raises(ValueError, match="--actor"):
        TRIALS.FixedController("ppo", actor_path="missing.npz")
    with pytest.raises(ValueError, match="unknown"):
        TRIALS.FixedController("lqr")


def test_trials_cli_refuses_before_touching_the_driver(tmp_path, monkeypatch):
    monkeypatch.setattr(TRIALS, "HardwareIO", lambda *a, **k: pytest.fail("hardware touched"))
    base = ["trials", "--out", str(tmp_path / "t"), "--gyro", "z+", "--sign", "1", "--controller", "pd", "--kp", "3",
            "--kd", "0.25"]
    with pytest.raises(TRIALS.ApprovalError, match="no safety approval"):
        TRIALS.main(base + ["--approval", str(tmp_path / "none.toml")])
    with pytest.raises(TRIALS.ApprovalError, match="not today"):
        TRIALS.main(base + ["--approval", _approval(tmp_path, date="2026-12-01")])
    with pytest.raises(TRIALS.ApprovalError, match="TTY"):           # pytest's stdin is not a terminal
        TRIALS.main(base + ["--approval", _approval(tmp_path)])
    with pytest.raises(SystemExit):                                   # PD without gains: argparse -> FixedController
        TRIALS.main(base[:-4] + ["--approval", _approval(tmp_path)])


def test_hardware_trials_need_console_and_real_approval(tmp_path):
    ctrl = TRIALS.FixedController("pd", 3.0, 0.25)
    with pytest.raises(TRIALS.ApprovalError, match="console"):
        TRIALS.run_trials(FakeHardware(seed=1), ctrl, AutoAuthorizer(), LEARN.load_approval(_approval(tmp_path)), None,
                          str(tmp_path / "t"), 90.0, n=1, out=quiet)
    with pytest.raises(TRIALS.ApprovalError, match="approval file"):
        TRIALS.run_trials(FakeHardware(seed=1), ctrl, Console(), dict(SIM_APPROVAL), None, str(tmp_path / "t"), 90.0,
                          n=1, out=quiet)
    with pytest.raises(TRIALS.ApprovalError, match="powered"):
        TRIALS.run_trials(SimIO(seed=1), ctrl, AutoAuthorizer(), dict(SIM_APPROVAL, powered_trials=False), None,
                          str(tmp_path / "t"), 90.0, n=1, out=quiet)


def test_wrong_confirmation_stops_with_the_motor_off(tmp_path):
    io = FakeHardware(seed=1)
    done = TRIALS.run_trials(io, TRIALS.FixedController("pd", 3.0, 0.25), Console(answer="GO 99"),
                             LEARN.load_approval(_approval(tmp_path)), _approval(tmp_path), str(tmp_path / "t"), 90.0,
                             n=3, out=quiet)
    assert done == [] and io.motor_is_off() and not list((tmp_path / "t").glob("trial_*.csv"))


def test_limits_are_only_lowered_and_trial_files_are_complete(tmp_path):
    ap = _approval(tmp_path)
    io = FakeHardware(seed=2)
    cfg = dict(LEARN.DEFAULTS, rest_s=0.0)
    recs = TRIALS.run_trials(io, TRIALS.FixedController("ppo", actor_path=V0), Console(), LEARN.load_approval(ap), ap,
                             str(tmp_path / "t"), 90.0, n=2, seconds=1.0, max_duty=0.9, cutoff_deg=18.0, out=quiet, cfg=cfg)
    assert [r["trial"] for r in recs] == [1, 2] and io.motor_is_off()
    r = recs[0]
    assert r["max_duty"] == 0.8 and r["cutoff_deg"] == 15.0                # approval limits win when lower
    assert r["io"] == "hardware" and r["authorization"] == "GO 1" and r["approval"]["sha256"] == CORE.file_sha256(ap)
    assert r["controller"]["actor_sha256"] == CORE.file_sha256(V0)
    lg = L.load(tmp_path / "t" / "trial_00001.csv")
    assert lg.fmt == "learn_trial" and lg.loop_s is not None and np.all(np.abs(lg.u) <= 0.8 + 1e-6)
    recs = TRIALS.run_trials(FakeHardware(seed=2), TRIALS.FixedController("pd", 3.0, 0.25), Console(),
                             LEARN.load_approval(ap), ap, str(tmp_path / "t"), 90.0, n=1, seconds=1.0, max_duty=0.5,
                             out=quiet, cfg=cfg)
    assert recs[0]["max_duty"] == 0.5 and recs[0]["trial"] == 3             # never overwrites earlier trials


def _hw_trials(tmp_path, n_pd, n_ppo, seconds=6.0, kps=None):
    ap = _approval(tmp_path)
    cfg = dict(LEARN.DEFAULTS, rest_s=0.0)
    d = tmp_path / "t"
    for kind, n in (("pd", n_pd), ("ppo", n_ppo)):
        if n == 0:
            continue
        for i in range(n if kps and kind == "pd" else 1):
            if kind == "pd":
                ctrl = TRIALS.FixedController("pd", kps[i] if kps else 12.0, 1.0)
            else:
                ctrl = TRIALS.FixedController("ppo", actor_path=V0)
            TRIALS.run_trials(FakeHardware(seed=4), ctrl, Console(), LEARN.load_approval(ap), ap, str(d), 90.0,
                              n=1 if kps and kind == "pd" else n, seconds=seconds, out=quiet, cfg=cfg)
    return d, ap


def _now():
    return dt.datetime.now(dt.timezone.utc)


REF = "https://example.invalid/89"


def test_trial_checks_count_only_confirmed_hardware_trials(tmp_path):
    before = _now() - dt.timedelta(minutes=5)
    d, ap = _hw_trials(tmp_path, 5, 5)
    A = T.load_approvals([ap])
    trials = T.load_trials([d])
    none = T.check_86(trials, approvals=A)
    assert not none["data_criteria_met"] and all(not r["eligible"] for r in none["runs"])
    with pytest.raises(ValueError, match="reference"):
        T.check_86(trials, before, approvals=A)
    ok = T.check_86(trials, before, REF, approvals=A)
    assert all(r["eligible"] for r in ok["runs"]), [r["why_not"] for r in ok["runs"] if not r["eligible"]]
    assert ok["criteria"]["at_least_10_runs"]["met"] and ok["criteria"]["sampled_100_hz"]["met"]
    assert ok["criteria"]["gyro_rate_logged"]["met"] and ok["criteria"]["both_directions"]["met"]
    rep = T.report_90_91_92(trials, before, REF, tmp_path / "bl", approvals=A)
    assert rep["criteria"]["#90 at least 5 classical (PD) trials, same gains"]["met"]
    assert rep["criteria"]["#91 at least 5 PPO trials under approved conditions, same actor"]["met"]
    comp = rep["comparison_92"]
    assert sum(s["trials"] for s in comp["controllers"].values()) == 10 and comp["baseline_first"] is True
    # without the approval file the trials do not count
    assert not any(r["eligible"] for r in T.check_86(trials, before, REF)["runs"])
    # a tampered CSV stops counting
    p = d / "trial_00001.csv"
    p.write_text(p.read_text() + "\n")
    assert not [r for r in T.check_86(T.load_trials([d]), before, REF, approvals=A)["runs"]
                if r["file"].endswith(p.name)][0]["eligible"]


def test_same_day_trials_before_the_89_confirmation_do_not_count(tmp_path):
    d, ap = _hw_trials(tmp_path, 1, 0, seconds=1.0)
    A = T.load_approvals([ap])
    with pytest.raises(ValueError, match="time zone"):
        T.parse_confirmation(TODAY.isoformat())                         # a date alone is refused
    with pytest.raises(ValueError, match="time zone"):
        T.parse_confirmation(f"{TODAY.isoformat()}T10:00:00")           # naive time refused
    later = _now() + dt.timedelta(minutes=1)                             # confirmed a minute after the trial, same day
    r = T.check_86(T.load_trials([d]), later, REF, approvals=A)["runs"][0]
    assert not r["eligible"] and any("before the #89 confirmation" in w for w in r["why_not"])
    import p9_check_trials
    with pytest.raises(SystemExit):
        p9_check_trials.main(["trials", str(d), "--confirmed-89", TODAY.isoformat(), "--confirmed-89-ref", REF,
                              "--approval", ap, "--out", str(tmp_path / "c")])


def test_trial_checks_fail_closed_on_bad_metadata(tmp_path):
    before = _now() - dt.timedelta(minutes=5)
    d, ap = _hw_trials(tmp_path, 1, 0, seconds=1.0)
    A = T.load_approvals([ap])
    js = d / "trial_00001.json"
    good = json.loads(js.read_text())

    def why(**change):
        m = dict(good)
        for k, v in change.items():
            if v is None:
                m.pop(k, None)
            else:
                m[k] = v
        js.write_text(json.dumps(m))
        r = T.check_86(T.load_trials([d]), before, REF, approvals=A)["runs"][0]
        return "; ".join(r["why_not"])
    assert why() == ""
    assert "no csv_sha256" in why(csv_sha256=None)
    assert "not 'GO 1'" in why(authorization="GO 999")
    assert "Raspberry Pi" in why(device={"model": None})
    assert "synchronised" in why(clock={"ntp_synchronized": None})
    assert "approval dated" in why(local_date="2026-01-01")
    assert "no time zone" in why(started="2099-01-01T10:00:00")
    assert "differ from the reviewed" in why(scripts_sha256=dict(good["scripts_sha256"], **{"p9_trials.py": "0" * 64}))
    assert "exceed the approval" in why(max_duty=0.95)
    js.write_text(json.dumps(good))
    other = _approval(tmp_path, name="other.toml", max_duty=0.7)
    r = T.check_86(T.load_trials([d]), before, REF, approvals=T.load_approvals([other]))["runs"][0]
    assert any("not supplied" in w for w in r["why_not"])


def test_trial_files_duplicated_missing_empty_or_corrupt_are_listed_not_counted(tmp_path):
    before = _now() - dt.timedelta(minutes=5)
    d, ap = _hw_trials(tmp_path, 2, 0, seconds=1.0)
    A = T.load_approvals([ap])
    shutil.copy(d / "trial_00002.csv", d / "trial_00002 copy.csv")         # a Finder copy
    e = tmp_path / "e"
    e.mkdir()
    shutil.copy(d / "trial_00001.csv", e / "trial_00007.csv")              # same content under another name
    shutil.copy(d / "trial_00001.json", e / "trial_00007.json")
    (e / "trial_00008.csv").write_text("")                                 # power cut before the first flush
    (e / "trial_00009.json").write_text(json.dumps({"trial": 9}))          # JSON whose CSV was lost
    (e / "trial_00010.csv").write_text(",".join(TRIALS.TRIAL_COLUMNS) + "\n")   # header only
    (e / "trial_00010.json").write_text(json.dumps(dict(json.loads((d / "trial_00001.json").read_text()), steps=0,
                                                    csv_sha256=CORE.file_sha256(e / "trial_00010.csv"), trial=10)))
    trials = T.load_trials([d, d, e])                                      # the same folder twice
    c = T.check_86(trials, before, REF, approvals=A)
    assert sum(r["eligible"] for r in c["runs"]) == 2                       # only the two real trials
    why = {Path(r["file"]).name: "; ".join(r["why_not"]) for r in c["runs"]}
    assert "copy" in why["trial_00002 copy.csv"] and "duplicate" in why["trial_00007.csv"]
    assert "unreadable" in why["trial_00008.csv"] and "missing" in why["trial_00009.csv"]
    assert "no control steps" in why["trial_00010.csv"]
    rep = T.report_90_91_92(trials, before, REF, tmp_path / "bl", approvals=A)    # must not crash
    assert len(rep["trials"]) == len(trials) and sum(m["eligible"] for m in rep["trials"]) == 2


def test_90_counts_trials_of_the_same_gains_only(tmp_path):
    before = _now() - dt.timedelta(minutes=5)
    d, ap = _hw_trials(tmp_path, 5, 0, seconds=1.0, kps=[10.0, 11.0, 12.0, 13.0, 14.0])
    rep = T.report_90_91_92(T.load_trials([d]), before, REF, approvals=T.load_approvals([ap]))
    crit = rep["criteria"]["#90 at least 5 classical (PD) trials, same gains"]
    assert not crit["met"] and crit["count"] == 1 and len(crit["per_label"]) == 5


def test_simulated_trials_never_count(tmp_path):
    cfg = dict(LEARN.DEFAULTS, rest_s=0.0)
    TRIALS.run_trials(SimIO(seed=1), TRIALS.FixedController("pd", 12.0, 1.0), AutoAuthorizer(), dict(SIM_APPROVAL),
                      None, str(tmp_path / "t"), 90.0, n=2, seconds=1.0, out=quiet, cfg=cfg)
    rows = T.check_86(T.load_trials([tmp_path / "t"]), _now() - dt.timedelta(hours=1), "r")["runs"]
    assert rows and all(not r["eligible"] for r in rows)
    assert all(any("not hardware" in w for w in r["why_not"]) for r in rows)


def test_learning_session_trials_record_the_approval_and_release_files_record_io(tmp_path):
    ap = _approval(tmp_path)
    a = LEARN.load_approval(ap)
    assert a["approval_sha256"] == CORE.file_sha256(ap)
    s = LEARN.Session.create(str(tmp_path / "s"), str(PI_DIR / "p9_v0_learner_init.npz"),
                             {"learn_trial_s": 1.0, "eval_trial_s": 1.0, "rest_s": 0.0})
    LEARN.run_session(s, SimIO(seed=1), AutoAuthorizer(), dict(SIM_APPROVAL, exploration=True), 90.0, 1, out=quiet)
    rec = json.loads((tmp_path / "s" / "trials" / "trial_00001.json").read_text())
    assert rec["approval"]["simulation"] is True and rec["io"] == "simulation"
    io = SimIO(seed=7)
    io.begin_trial(1)
    answers = iter(["SUPPLY OFF", ""])
    LEARN.record_releases(io, str(tmp_path / "rel"), 90.0, n=1, seconds=0.2, out=quiet, inp=lambda _: next(answers))
    assert json.loads((tmp_path / "rel" / "release_01.json").read_text())["io"] == "simulation"
    assert L.provenance(tmp_path / "rel" / "release_01.csv")["class"] == L.SYNTHETIC


# ======================================================================================================== review fixes (Pi side)
def test_negative_or_zero_limits_are_refused_never_ignored(tmp_path, monkeypatch):
    ap = _approval(tmp_path)
    ctrl = TRIALS.FixedController("pd", 3.0, 0.25)
    for kw in ({"max_duty": -0.95}, {"max_duty": 0.0}, {"max_duty": float("nan")}, {"cutoff_deg": 0.0},
               {"cutoff_deg": -5.0}, {"cutoff_deg": 25.0}, {"seconds": 0.0}, {"seconds": 600.0}, {"n": 0}, {"n": 50}):
        io = FakeHardware(seed=1)
        with pytest.raises(ValueError):
            TRIALS.run_trials(io, ctrl, Console(), LEARN.load_approval(ap), ap, str(tmp_path / "t"), 90.0,
                              **dict({"n": 1, "seconds": 1.0}, **kw), out=quiet)
        assert io.motor_is_off()
    assert not (tmp_path / "t").exists() or not list((tmp_path / "t").glob("trial_*"))
    monkeypatch.setattr(TRIALS, "HardwareIO", lambda *a, **k: pytest.fail("hardware touched"))
    base = ["trials", "--out", str(tmp_path / "t"), "--gyro", "z+", "--sign", "1", "--controller", "pd", "--kp", "3",
            "--kd", "0.25", "--approval", ap]
    for extra in (["--max-duty", "-0.95"], ["--max-duty", "0"], ["--cutoff-deg", "0"], ["--seconds", "1000"], ["--n", "0"]):
        with pytest.raises(SystemExit):
            TRIALS.main(base + extra)
    import types
    for bad in (-0.5, 0.0, 1.5, float("nan")):
        with pytest.raises(ValueError):
            LEARN.HardwareIO.set_max_duty(types.SimpleNamespace(pb=types.SimpleNamespace()), bad)


def test_an_interrupted_trial_without_json_is_never_overwritten(tmp_path):
    ap = _approval(tmp_path)
    d = tmp_path / "t"
    d.mkdir()
    (d / "trial_00001.csv").write_text("interrupted trial\n")              # its JSON was never written
    recs = TRIALS.run_trials(FakeHardware(seed=2), TRIALS.FixedController("pd", 3.0, 0.25), Console(),
                             LEARN.load_approval(ap), ap, str(d), 90.0, n=1, seconds=0.5, out=quiet,
                             cfg=dict(LEARN.DEFAULTS, rest_s=0.0))
    assert recs[0]["trial"] == 2 and (d / "trial_00001.csv").read_text() == "interrupted trial\n"


def test_powered_trials_refused_without_a_synchronised_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(TRIALS, "clock_status", lambda: {"ntp_synchronized": None, "utc_offset": "+0000", "timezone": "UTC"})
    ap = _approval(tmp_path)
    io = FakeHardware(seed=1)
    with pytest.raises(TRIALS.ApprovalError, match="synchronised"):
        TRIALS.run_trials(io, TRIALS.FixedController("pd", 3.0, 0.25), Console(), LEARN.load_approval(ap), ap,
                          str(tmp_path / "t"), 90.0, n=1, out=quiet)
    assert io.motor_is_off()


def test_session_stops_on_an_expired_approval_and_on_the_heat_budget(tmp_path):
    ap = _approval(tmp_path)
    cfg = dict(LEARN.DEFAULTS, rest_s=0.0)
    stale = dict(LEARN.load_approval(ap), date=(TODAY - dt.timedelta(days=1)).isoformat())   # e.g. past midnight
    assert TRIALS.run_trials(FakeHardware(seed=1), TRIALS.FixedController("pd", 3.0, 0.25), Console(), stale, ap,
                             str(tmp_path / "t"), 90.0, n=2, seconds=0.5, out=quiet, cfg=cfg) == []
    hot = dict(cfg, heat_budget_duty_s=0.0)
    recs = TRIALS.run_trials(FakeHardware(seed=1), TRIALS.FixedController("pd", 3.0, 0.25), Console(),
                             LEARN.load_approval(ap), ap, str(tmp_path / "h"), 90.0, n=3, seconds=1.0, out=quiet, cfg=hot)
    assert len(recs) == 1 and recs[0]["duty_seconds"] > 0                  # the second trial is refused: cool down


def test_non_finite_controller_output_stops_the_trial(tmp_path):
    class NaNController(TRIALS.FixedController):
        def raw(self, *a):
            return float("nan")
    ap = _approval(tmp_path)
    io = FakeHardware(seed=1)
    recs = TRIALS.run_trials(io, NaNController("pd", 3.0, 0.25), Console(), LEARN.load_approval(ap), ap,
                             str(tmp_path / "t"), 90.0, n=2, seconds=1.0, out=quiet, cfg=dict(LEARN.DEFAULTS, rest_s=0.0))
    assert len(recs) == 1 and recs[0]["end"] == "nonfinite" and recs[0]["steps"] == 0 and io.motor_is_off()


def test_signals_take_the_motor_stop_path():
    with pytest.raises(KeyboardInterrupt):
        TRIALS._stop_on_signal(15, None)


def test_holds_with_unreadable_values_are_reported_not_crashing(tmp_path):
    io = HeldIO()
    _holds(io, tmp_path / "h", TRIALS.FixedController("pd", 3.0, 0.25), [0.0], samples=20)
    p = next((tmp_path / "h").glob("holds_*.csv"))
    p.write_text(p.read_text().replace(p.read_text().splitlines()[3].split(",")[3], "abc", 1))
    h = T.load_holds(tmp_path / "h")[0]
    assert any("unreadable CSV" in x or "does not match" in x for x in h["problems"])
    assert not T.check_82([h])["met"]


def test_analyzer_keeps_unlabelled_logs_out_of_identification(tmp_path):
    import p9_analyze_logs
    d = _synthetic_dir(tmp_path, n_logs=2, n_rel=2, seconds=4)
    for side in d.glob("*.provenance.json"):                               # markers lost when copying
        side.unlink()
    out = tmp_path / "a"
    p9_analyze_logs.main(["--dir", str(d), "--out", str(out), "--n-boot", "2"])
    s = json.loads((out / "sysid.json").read_text())
    assert s["provenance"]["logs_used"] == [] and len(s["provenance"]["excluded_unlabelled"]) == 4
    assert "skipped" in s["balancing"]


def test_tau_rule_validation_uses_fresh_seeds_only():
    """The independent #87 check must not reuse the derivation seeds or reach a reserved range (#66, #80)."""
    sys.path.insert(0, str(RL_DIR / "scripts"))
    import p9_delay_validate as V
    import p9_tau87_validate as T
    T._check_seeds()
    used = {s for st in V.REPEAT_SETS for s in st} | set(V.RELEASE_SEEDS) | set(V.LOG_SEEDS) | set(range(40, 50))
    fresh = {s for st in T.LOG_SETS for s in st} | set(T.RELEASE_SEEDS)
    assert not (fresh & used)
    assert all(t not in ("draw_7", "draw_8") for t, _ in T.jobs())
