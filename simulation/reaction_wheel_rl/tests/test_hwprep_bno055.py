"""BNO055 -> PPO v2 sensor path, offline and motor-disabled: bit-error detection, the provisional mapping, the causal
validator, the six-input observation and the converter. Synthetic fixtures test the software; the recorded-data tests
only READ Yousef's bench files (skipped when they are not present or have changed). Nothing here shows the sensor or
the mapping is ready for powered operation."""
import csv
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hwprep import bno055 as B, controller_io as C, dataio, imu, synthetic as S

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.load(open(ROOT / "configs" / "hwprep_v0.toml", "rb"))
DEG = math.pi / 180
HAVE_V2 = (ROOT / "runs/ppo/v2_main/seed_2/selected.zip").exists()
YOUSEF = Path(os.environ.get("HWPREP_YOUSEF_DIR", ROOT / "../../../Autonomous-Bicycle/Yousef")).resolve()
RECORDED = {"first": ("imu_bench_20261115_075104.csv", "5bd59081f0313f7b008bc27d437e061e9cc43ab3e8c449ef1a8456822bc86415"),
            "repeat": ("imu_bench_repeat_20261115_090305.csv",
                       "0fbd682f5f867176157476abb5283118df2caefbe84556aed0e02564966711d4"),
            "rate": ("imu_rate_test.csv", "62b461f400cdd1f92cbda7c02a19b9f1d5d7ebe35319692c877f367a56b0c87e")}


def recorded(key):
    name, sha = RECORDED[key]
    p = YOUSEF / name
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        pytest.skip(f"recorded file {name} not available (or changed)")
    return p


def flip(value, mask):
    return imu.flip_bits(value, mask)


class Spy:
    """Stand-in controller that records every observation it is given."""
    def __init__(self, out=0.2):
        self.out, self.obs = out, []

    def reset(self):
        pass

    def act(self, obs):
        self.obs.append(np.array(obs, dtype=float))
        return np.array([self.out])


class Encoder:
    def __init__(self, omega=50.0, ok=True):
        self.omega, self.ok = omega, ok

    def read(self, now_s):
        return self.omega, self.ok


@pytest.fixture(scope="module")
def spec():
    return C.spec_for("v2")


def mapping(zero=0.125, sign=1):
    return B.Bno055Mapping(zero, sign)


def gate(spec):
    return C.CommandGate(CFG["command"]["limit"], CFG["command"]["rate_limit_per_step"], spec.history)


def bench(path, pitch, gyro, rate=100.0, valid=None, suspect=None, phase="stationary", synthetic=True):
    """Repeat-style bench CSV (timestamp_ms, phase, valid, suspect, gyro_bytes_hex, ...) from arrays on the 1/16 grid."""
    n = len(pitch)
    valid = np.ones(n, int) if valid is None else valid
    suspect = np.zeros(n, int) if suspect is None else suspect
    rows = []
    for i in range(n):
        gx = float(gyro[i])
        raw = (int(round(gx * 16)) & 0xFFFF).to_bytes(2, "little") + bytes(4)
        rows.append({"phase": phase if isinstance(phase, str) else phase[i], "timestamp_ms": f"{1000 + i * 1000 / rate:.3f}",
                     "read_ms": "9.5", "valid": str(valid[i]), "suspect": str(suspect[i]), "gyro_bytes_hex": raw.hex(),
                     "gyro_x_dps": repr(gx), "gyro_y_dps": "0.0", "gyro_z_dps": "0.0", "heading_deg": "1.0",
                     "roll_deg": "-1.75", "pitch_deg": repr(float(pitch[i])), "cal_system": "0", "cal_gyro": "3",
                     "cal_accel": "3", "error": ""})
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path(str(path) + ".meta.json").write_text(json.dumps({"synthetic": synthetic}))
    return path


def grid(x):
    return np.round(np.asarray(x, float) * 16) / 16


# ---------------------------------------------------------------- offline bit-error detection
def test_bit_errors_at_rest_are_found_with_their_bit():
    x = np.full(20, 0.125)
    x[5], x[10], x[15] = flip(0.125, 0x0080), flip(0.125, 0x8000), flip(0.125, 0x8080)
    assert x[5] == 8.125 and x[10] == -2047.875
    assert imu.find_bit_errors(x) == [(5, 0x0080), (10, 0x8000), (15, 0x8080)]
    g = np.full(9, -0.0625)
    g[4] = flip(-0.0625, 0x0080)                                   # negative values too: -0.0625 -> -8.0625
    assert g[4] == -8.0625 and imu.find_bit_errors(g) == [(4, 0x0080)]


def test_real_8_unit_changes_and_fast_motion_are_not_flagged():
    t = np.arange(0, 2, 0.01)
    assert imu.find_bit_errors(grid(np.r_[np.zeros(20), 8 * np.ones(20)])) == []            # a step that stays
    assert imu.find_bit_errors(grid(np.linspace(0, 40, 50))) == []                          # a ramp through +8
    assert imu.find_bit_errors(grid(30 * np.sin(2 * np.pi * 2 * t))) == []                  # fast real motion
    assert imu.find_bit_errors(grid(600 * np.sin(2 * np.pi * 2 * t))) == []                 # 600 deg/s gyro
    assert imu.find_bit_errors(grid([0.0, 0.0, 7.0, 0.0, 0.0, 9.3, 0.0, 0.0])) == []        # not a bit flip
    assert imu.find_bit_errors([0.0, 0.0, 8.03, 0.0, 0.0]) == []                            # off the 1/16 grid
    # runs of bad readings in a row are found (rows 372-373 of the repeat recording look like this) ...
    assert imu.find_bit_errors([0.0625, 0.0625, 8.125, 8.125, 0.125, 0.125]) == [(2, 0x80), (3, 0x80)]
    # a clean reading between two bad ones is not flagged (rows 67-69 of the first recording: 8.0, 0.0, 8.0)
    assert imu.find_bit_errors([-0.125, -0.125, 8.0, 0.0, 8.0, -0.125, -0.125]) == [(2, 0x80), (4, 0x80)]
    # ... longer runs are not (known limit), and a reading never anchors a run if it is itself flagged
    assert imu.find_bit_errors([0.0625, 0.0625] + [8.125] * 6 + [0.125, 0.125]) == []                 # more than 5
    # rate test rows 459-465: errors and a clean reading mixed; the clean 0.0625 is not flagged, all four 8s are
    assert imu.find_bit_errors([-0.0625, 8.0625, 0.0625, 8.0, 8.0, 8.0, -0.0625]) == [(1, 0x80), (3, 0x80), (4, 0x80), (5, 0x80)]


def test_bit_errors_across_the_heading_wrap():
    jitter = [359.9375, 0.0625, 359.9375, 0.0625, 359.875]
    assert imu.find_bit_errors(jitter, period=360.0) == []
    x = [359.9375, 359.9375, flip(359.9375, 0x0080), 359.9375, 0.0625, flip(0.0625, 0x0080), 359.9375]
    assert x[2] == 367.9375 and x[5] == 8.0625
    assert imu.find_bit_errors(x, period=360.0) == [(2, 0x0080), (5, 0x0080)]


def test_bench_report_compares_logger_flags_and_raw_bytes(tmp_path):
    p = np.full(300, 0.125)
    g = grid(np.random.default_rng(0).normal(0, 0.1, 300))
    p[50] = flip(0.125, 0x0080)                                    # bit 7 in pitch, not flagged by the logger
    g[120] = flip(g[120], 0x8000)                                  # bit 15 in gyro, flagged by the logger
    s = np.zeros(300, int)
    s[120] = 1
    f = bench(tmp_path / "r.csv", p, g, suspect=s)
    rows = list(csv.reader(open(f)))
    k = rows[0].index("gyro_bytes_hex")
    rows[201][k] = "000000000000" if rows[201][rows[0].index("gyro_x_dps")] != "0.0" else "100000000000"
    csv.writer(open(f, "w", newline="")).writerows(rows)
    rep = imu.bench_report(f, CFG)
    assert {(x["row"], x["column"]) for x in rep["suspicious"]} == {(50, "pitch_deg"), (120, "gyro_x_dps")}
    assert rep["logger_suspect"] == {"flagged_by_logger": 1, "also_found_here": 1, "flagged_by_logger_only": [],
                                     "found_here_only": 1}
    assert rep["raw_gyro_bytes"] == {"rows_not_matching_logged_values": 1, "rows_beyond_range_in_raw_bytes": 1}
    assert rep["read_ms"]["median"] == 9.5 and "jitter_std" in rep["phases"][0]["interval_ms"]
    assert rep["data_source"] == "SYNTHETIC test fixture"


# ---------------------------------------------------------------- provisional mapping
def test_mapping_reproduces_yousef_bench_positions():
    m = B.Bno055Mapping(0.06)
    assert math.degrees(m.lean_rad(0.06)) == pytest.approx(0.0, abs=1e-12)
    assert math.degrees(m.lean_rad(19.88)) == pytest.approx(-19.82)            # left
    assert math.degrees(m.lean_rad(-19.44)) == pytest.approx(19.50)            # right
    assert m.lean_rate_rad_s(math.degrees(-0.324)) == pytest.approx(-0.324)    # deg/s in, rad/s out
    assert math.degrees(B.Bno055Mapping(179.5).lean_rad(-179.8)) == pytest.approx(-0.7)   # wrapped, not 359.3
    meta = m.metadata()
    assert meta["positive_lean"] == "right" and meta["mapping_verified"] is False
    assert "PROVISIONAL" in meta["mapping_status"] and "not the mounted bicycle axis" in meta["balancing_axis"]


def test_sign_flips_both_signals_and_mapping_cannot_be_marked_verified():
    a, b = B.Bno055Mapping(0.06, 1), B.Bno055Mapping(0.06, -1)
    assert b.positive_lean == "left"
    assert b.lean_rad(10.0) == pytest.approx(-a.lean_rad(10.0)) and b.lean_rate_rad_s(30) == pytest.approx(-a.lean_rate_rad_s(30))
    for bad in (dict(sign=2), dict(verified=True)):
        with pytest.raises(ValueError):
            B.Bno055Mapping(0.06, **bad)
    with pytest.raises(ValueError):
        B.Bno055Mapping(math.nan)


# ---------------------------------------------------------------- causal validator
def feed(v, samples, now=None):
    return [v.check(s[0], s[1], s[2], s[3], s[4] if len(s) > 4 else 0, None if now is None else now[i])
            for i, s in enumerate(samples)]


def test_validator_accepts_clean_motion_at_100_hz():
    v = B.CausalValidator(mapping(0.0), CFG)
    t = np.arange(0, 3, 0.01)
    lean = 10 * np.sin(2 * np.pi * 1.0 * t)                        # up to 63 deg/s
    pitch, gyro = grid(-lean), grid(10 * 2 * np.pi * np.cos(2 * np.pi * t))
    out = feed(v, [(t[i], 1, pitch[i], gyro[i]) for i in range(t.size)])
    assert [o.kind for o in out[:2]] == ["acquiring"] * 2 and all(o.ok for o in out[2:])   # 3 agreeing samples first
    assert out[50].theta == pytest.approx(math.radians(-pitch[50])) and out[50].theta_dot == pytest.approx(math.radians(gyro[50]))


def test_validator_rejects_each_fault_and_recovers():
    v = B.CausalValidator(mapping(), CFG)
    good = lambda t: (t, 1, 0.125, 0.0)                            # noqa: E731
    cases = [((0.03, 0, 0.125, 0.0), "sensor reported invalid"), ((0.05, 1, 0.125, 0.0, 1), "logger suspect flag"),
             ((0.07, 1, math.nan, 0.0), "non-finite reading"), ((0.09, 1, flip(0.125, 0x8000), 0.0), "outside the sensor range"),
             ((0.11, 1, flip(0.125, 0x0080), 0.0), "lean jump"), ((0.13, 1, 0.125, flip(0.0, 0x8000)), "outside the sensor range"),
             ((0.15, 1, 0.125, 150.0), "gyro jump"), ((0.17, 1, -95.0, 0.0), "lean outside the plausible range")]
    assert [v.check(*good(t)).kind for t in (0.0, 0.01)] == ["acquiring"] * 2 and v.check(*good(0.02)).ok
    for sample, kind in cases:                                     # one fault every 20 ms, a clean sample in between
        r = v.check(*sample)
        assert not r.ok and r.kind == kind, (sample, r)
        assert v.check(*good(sample[0] + 0.01)).ok, kind         # the next clean sample is accepted again
    assert v.check(0.18, 1, 0.125, 0.0).kind == "timestamp not increasing"      # repeated (last sample was 0.18)
    assert v.check(0.17, 1, 0.125, 0.0).kind == "timestamp not increasing"      # backwards
    assert v.check(0.25, 1, 0.125, 0.0).kind == "stale input (gap)"             # 70 ms without a sample
    assert v.check(0.26, 1, 0.125, 0.0).kind == "acquiring"                     # after a gap: re-acquire
    assert v.check(0.27, 1, 0.125, 0.0).ok
    assert v.check(0.28, 1, 0.125, 0.0, now_s=0.31).kind == "stale input (late)"  # used 30 ms after it was taken
    assert v.check(0.29, 1, 0.125, 0.0, now_s=0.295).ok
    assert v.check(math.nan, 1, 0.125, 0.0).kind == "non-finite timestamp"


def warm(v, t0=0.0, dt=0.01, pitch=0.125):
    """Feed acquire_samples clean samples; returns the time of the last one."""
    out = [v.check(t0 + k * dt, 1, pitch, 0.0) for k in range(CFG["bno055_validator"]["acquire_samples"])]
    assert out[-1].ok and not any(o.ok for o in out[:-1])
    return t0 + (len(out) - 1) * dt


def test_two_bit7_errors_in_a_row_are_rejected_at_100_and_50_hz():
    for dt in (0.01, 0.019):                                       # 100 Hz, and Yousef's median read time
        v = B.CausalValidator(mapping(), CFG)
        t = warm(v, dt=dt)
        out = feed(v, [(t + k * dt, 1, 8.125 if k < 3 else 0.125, 0.0) for k in range(1, 7)])
        assert out[0].kind == "lean jump" and not out[1].ok, (dt, out)    # both bad readings rejected ...
        assert [o.ok for o in out[2:]].count(True) >= 1 and not any(o.ok and o.theta < -0.01 for o in out)  # ... never trusted


def test_jump_allowance_does_not_grow_while_samples_are_rejected():
    v = B.CausalValidator(mapping(), CFG)
    t = warm(v)
    out = feed(v, [(t + 0.01 * k, 1, flip(0.125, 0x8000), 0.0) for k in (1, 2, 3)] + [(t + 0.04, 1, 8.125, 0.0)])
    assert [o.kind for o in out] == ["outside the sensor range"] * 3 + ["acquiring"]   # was accepted before the fix
    clean = feed(v, [(t + 0.01 * k, 1, 0.125, 0.0) for k in (5, 6, 7)])
    assert [o.ok for o in clean] == [False, False, True]           # re-acquired after 3 agreeing samples


def test_corrupted_first_sample_and_sample_after_a_gap_are_never_trusted():
    v = B.CausalValidator(mapping(), CFG)
    out = feed(v, [(0.0, 1, 8.125, 0.0)] + [(0.01 * k, 1, 0.125, 0.0) for k in (1, 2, 3)])
    assert [o.ok for o in out] == [False, False, False, True] and out[3].theta == pytest.approx(0.0)
    t = 0.03
    out = feed(v, [(t + 0.05, 1, 0.125, 0.0), (t + 0.06, 1, 8.125, 0.0), (t + 0.07, 1, 0.125, 0.0),
                   (t + 0.08, 1, 0.125, 0.0), (t + 0.09, 1, 0.125, 0.0)])
    assert [o.kind for o in out] == ["stale input (gap)", "acquiring", "acquiring", "acquiring", ""]
    assert not any(o.ok and abs(math.degrees(o.theta)) > 1 for o in out)


def test_dropout_and_recovery():
    v = B.CausalValidator(mapping(), CFG)
    t = warm(v)
    out = feed(v, [(t + 0.01 * k, 0, math.nan, math.nan) for k in (1, 2, 3)] + [(t + 0.04, 1, 8.125, 0.0)]
               + [(t + 0.01 * k, 1, 0.125, 0.0) for k in (5, 6, 7)])
    assert [o.kind for o in out] == ["sensor reported invalid"] * 3 + ["acquiring"] * 3 + [""]


def test_wraparound_near_plus_minus_180_is_continuous():
    v = B.CausalValidator(B.Bno055Mapping(179.5), CFG)            # e.g. a sensor mounted upside down
    pitch = [179.75, 179.875, 179.9375, -179.9375, -179.8125, -179.75]
    out = feed(v, [(0.01 * k, 1, p, 0.0) for k, p in enumerate(pitch)])
    assert [o.ok for o in out] == [False, False, True, True, True, True]
    assert [math.degrees(o.theta) for o in out[2:]] == pytest.approx([-0.4375, -0.5625, -0.6875, -0.75])


def test_known_limits_of_the_causal_checks(spec):
    v = B.CausalValidator(mapping(), CFG)
    t = warm(v)
    out = feed(v, [(t + 0.01, 1, 0.125, flip(0.0, 0x0080)), (t + 0.02, 1, 0.125, 0.0)])
    assert all(o.ok for o in out)       # an 8 deg/s gyro bit-7 error is NOT caught causally (documented limit)
    assert out[0].theta_dot / spec.theta_dot_scale == pytest.approx(math.radians(8) / 5)   # 0.028 of the input scale
    v = B.CausalValidator(mapping(), CFG)
    t = warm(v)
    out = feed(v, [(t + 0.01 * k, 0, 0.125, 0.0) for k in (1, 2)] + [(t + 0.01 * k, 1, 8.125, 0.0) for k in (3, 4, 5)])
    assert out[-1].ok                   # 3 identical bad readings right after a dropout are accepted (documented limit)
    v = B.CausalValidator(mapping(), CFG)
    assert not feed(v, [(0.0, 1, 0.125, 0.0), (0.025, 1, 0.125, 0.0)])[1].ok    # 40 Hz data is stale at 100 Hz


# ---------------------------------------------------------------- six-input observation path (motor disabled)
def test_observation_order_and_scaling_match_training_and_handoff(spec):
    from rwrl import ReactionWheelBalanceEnv
    from rwrl.config import CONFIG_DIR
    from rwrl.rl.train import env_config, load_train_config
    env = ReactionWheelBalanceEnv(config=env_config(load_train_config(CONFIG_DIR / "train_ppo_v2.toml")))
    hs = importlib.util.spec_from_file_location("ppo_v2_inference", ROOT / "hwprep/handoff_example_r2/ppo_v2_inference.py")
    handoff = importlib.util.module_from_spec(hs)
    hs.loader.exec_module(handoff)
    assert spec.layout == ("theta/theta_max", "theta_dot/theta_dot_scale", "omega/omega_scale",
                           "sent_cmd[k-1]", "sent_cmd[k-2]", "sent_cmd[k-3]")
    spy, g = Spy(out=1.0), gate(spec)
    pipe = B.MotorOffPipeline(spy, spec, g, B.CausalValidator(mapping(0.0), CFG), Encoder(50.0))
    outs = [pipe.step({"t_s": 0.01 * k, "pitch_deg": -2.0, "gyro_x_dps": 11.25, "omega_rad_s": 999.0}) for k in range(7)]
    assert [round(o["sent"], 3) for o in outs] == [0.0, 0.0, 0.1, 0.2, 0.3, 0.3, 0.3] and all(o["actuated"] == 0 for o in outs)
    assert [o["kind"] for o in outs[:2]] == ["acquiring"] * 2 and not any(o["latched"] for o in outs)   # start-up: no latch
    th, thd, w = math.radians(2.0), math.radians(11.25), 50.0
    o4 = spy.obs[3]                                                # 4th call: history = sent 0.3, 0.2, 0.1
    expect = [th / spec.theta_max_rad, thd / spec.theta_dot_scale, w / spec.omega_scale, 0.3, 0.2, 0.1]
    assert np.allclose(o4, expect, atol=1e-6)                     # omega from the encoder (50), not the sample (999)
    assert spy.obs[0][3:].tolist() == [0.0, 0.0, 0.0]
    env.a_hist = [0.3, 0.2, 0.1]
    assert np.allclose(o4, env._obs((th, thd, w)), atol=1e-6)      # same as the training environment
    assert np.allclose(o4, handoff.build_observation(th, thd, w, [0.3, 0.2, 0.1]), atol=1e-6)   # and the handoff
    with pytest.raises(ValueError, match="wheel-speed source"):
        B.MotorOffPipeline(Spy(), spec, gate(spec), B.CausalValidator(mapping(), CFG), None)


@pytest.mark.parametrize("bad,kind", [
    ({"pitch_deg": flip(0.125, 0x8000)}, "outside the sensor range"),
    ({"pitch_deg": flip(0.125, 0x0080)}, "lean jump"),
    ({"valid": 0}, "sensor reported invalid"),
    ({"suspect": 1}, "logger suspect flag"),
    ({"gyro_x_dps": math.nan}, "non-finite reading"),
    ({"t_s": 0.06}, "stale input (gap)"),
    ({"now_s": 0.055}, "stale input (late)"),
    ({"wheel": False}, "wheel speed missing or invalid"),
])
def test_invalid_samples_never_reach_the_controller(spec, bad, kind):
    spy, g = Spy(), gate(spec)
    enc = Encoder()
    pipe = B.MotorOffPipeline(spy, spec, g, B.CausalValidator(mapping(), CFG), enc)
    for k in range(3):
        r = pipe.step({"t_s": 0.01 * k, "pitch_deg": 0.125, "gyro_x_dps": 0.0})
        assert r["accepted"] == (k == 2) and not r["latched"]
    calls = len(spy.obs)
    sample = {"t_s": 0.03, "pitch_deg": 0.125, "gyro_x_dps": 0.0, **{k: v for k, v in bad.items() if k not in ("now_s", "wheel")}}
    if "wheel" in bad:
        enc.ok = False
    r = pipe.step(sample, now_s=bad.get("now_s"))
    assert not r["accepted"] and r["kind"] == kind and r["obs"] is None and len(spy.obs) == calls
    assert r["latched"] and r["sent"] == 0.0 and r["actuated"] == 0.0
    enc.ok = True
    r2 = pipe.step({"t_s": sample["t_s"] + 0.01, "pitch_deg": 0.125, "gyro_x_dps": 0.0})
    assert r2["latched"] and r2["sent"] == 0.0 and len(spy.obs) == calls      # stays latched until a person resets
    g.reset()                                                      # after a reset the controller runs again only
    rs = [pipe.step({"t_s": sample["t_s"] + 0.01 * k, "pitch_deg": 0.125, "gyro_x_dps": 0.0}) for k in (2, 3, 4)]
    assert rs[-1]["obs"] is not None and len(spy.obs) > calls      # on clean, accepted samples


def test_wheel_speed_nan_with_ok_flag_is_rejected(spec):
    spy = Spy()
    pipe = B.MotorOffPipeline(spy, spec, gate(spec), B.CausalValidator(mapping(), CFG), Encoder(math.nan, True))
    rs = [pipe.step({"t_s": 0.01 * k, "pitch_deg": 0.125, "gyro_x_dps": 0.0}) for k in range(3)]
    assert rs[-1]["kind"] == "wheel speed missing or invalid" and rs[-1]["latched"] and spy.obs == []


def test_corrupted_first_sample_never_reaches_the_controller(spec):
    spy = Spy()
    pipe = B.MotorOffPipeline(spy, spec, gate(spec), B.CausalValidator(mapping(), CFG), Encoder(0.0))
    rs = [pipe.step({"t_s": 0.0, "pitch_deg": 8.125, "gyro_x_dps": 0.0})]
    rs += [pipe.step({"t_s": 0.01 * k, "pitch_deg": 0.125, "gyro_x_dps": 0.0}) for k in (1, 2, 3, 4)]
    assert len(spy.obs) == 2 and all(abs(o[0]) < 1e-9 for o in spy.obs)        # only the clean lean, never 8 deg
    assert not any(r["latched"] for r in rs)


@pytest.mark.skipif(not HAVE_V2, reason="PPO v2 seed 2 checkpoint not present")
def test_sign_reversed_mapping_mirrors_inputs_and_v2_command(spec):
    ctrl, spec2 = C.load_controller("v2", 2)
    raws = {}
    for sign in (1, -1):
        pipe = B.MotorOffPipeline(ctrl, spec2, gate(spec2), B.CausalValidator(mapping(0.0, sign), CFG), B.MotorOffWheel())
        r = [pipe.step({"t_s": 0.01 * k, "pitch_deg": -2.0, "gyro_x_dps": 5.0}) for k in range(3)][-1]
        raws[sign] = (r["obs"][:2], r["raw"])
    assert np.allclose(raws[-1][0], -raws[1][0])                   # lean and lean rate flip together
    assert raws[1][1] > 0.3 and raws[-1][1] < -0.3                  # +lean asks for a positive command (rwp sign)


@pytest.mark.skipif(not HAVE_V2, reason="PPO v2 seed 2 checkpoint not present")
def test_effect_of_an_undetected_8_deg_s_gyro_error_on_v2(spec):
    ctrl, spec2 = C.load_controller("v2", 2)
    out = {}
    for g in (0.0, 8.0):                                           # bit-7 gyro error passes the causal checks
        o = C.build_observation(spec2, 0.0, math.radians(g), 0.0, [0.0, 0.0, 0.0])
        ctrl.reset()
        out[g] = C.act(ctrl, o)
    assert abs(out[8.0] - out[0.0]) > 0.05                         # not negligible for one control step: a known risk


def test_reversing_only_the_rate_is_detected(tmp_path):
    t = np.arange(0, 9, 0.01)                                      # 0 -> +5 -> 0 -> -5 -> 0, holding 0.5 s at each
    lean = np.interp(t, [0, 1, 2, 2.5, 3.5, 4, 5, 5.5, 6.5, 9], [0, 0, 5, 5, 0, 0, -5, -5, 0, 0])
    rate = np.gradient(lean, t)
    for gyro_sign, diag in ((1, "consistent"), (-1, "opposite sign")):
        f = bench(tmp_path / f"s{gyro_sign}.csv", grid(0.125 - lean), grid(gyro_sign * rate), phase="sweep")
        out = tmp_path / "conv" / f"s{gyro_sign}.csv"
        B.convert_bench_file(f, mapping(0.125), CFG, out)
        rc = imu.rate_consistency(dataio.load(out, "imu_stream"), CFG)
        assert diag in rc["diagnosis"] and rc["segments"] >= 4 and rc["pass"] == (gyro_sign == 1), rc
    flat = bench(tmp_path / "flat.csv", np.full(300, 0.125), np.zeros(300))      # no movement: never "consistent"
    B.convert_bench_file(flat, mapping(0.125), CFG, tmp_path / "conv" / "flat.csv")
    rc = imu.rate_consistency(dataio.load(tmp_path / "conv" / "flat.csv", "imu_stream"), CFG)
    assert not rc["pass"] and "consistent" not in rc["diagnosis"]


# ---------------------------------------------------------------- converter
def test_convert_marks_bad_rows_and_keeps_raw_values(tmp_path):
    p = np.full(200, 0.125)
    g = np.zeros(200)
    p[40] = flip(0.125, 0x8000)
    p[80] = flip(0.125, 0x0080)
    v, s = np.ones(200, int), np.zeros(200, int)
    v[120], s[160] = 0, 1
    src = bench(tmp_path / "src" / "b.csv", p, g, valid=v, suspect=s) if (tmp_path / "src").mkdir() is None else None
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    out = tmp_path / "out" / "b_imu_stream.csv"
    res = B.convert_bench_file(src, mapping(), CFG, out)
    assert res["marked_invalid"] == 4 and hashlib.sha256(src.read_bytes()).hexdigest() == before
    ds = dataio.load(out, "imu_stream")
    assert ds.ok, ds.errors
    rows = list(csv.DictReader(open(out)))
    for i in (40, 80, 120, 160):
        assert rows[i]["valid"] == "0" and rows[i]["theta_rad"] == "" and rows[i]["flag"]
        assert float(rows[i]["raw_pitch_deg"]) == p[i]                # raw value kept, never repaired
    assert rows[0]["valid"] == "1" and float(rows[0]["theta_rad"]) == 0.0
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert meta["mapping_verified"] is False and meta["synthetic"] is True and meta["source_sha256"] == before
    rep = imu.stream_report(ds, CFG)
    assert rep["flagged_invalid"] == 4 and not rep["criteria"]["pass_81"]       # 2 s at 100 Hz: too short for #81
    with pytest.raises(FileExistsError):
        B.convert_bench_file(src, mapping(), CFG, out)
    with pytest.raises(ValueError, match="source folder"):
        B.convert_bench_file(src, mapping(), CFG, src.parent / "x.csv")


def test_cli_bno055_convert_and_replay(tmp_path):
    f = bench(tmp_path / "b.csv", np.full(150, 0.125), np.zeros(150))
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts" / "hwprep.py"), *a],   # noqa: E731
                                    capture_output=True, text=True, cwd=ROOT)
    r = run("bno055-convert", str(f), "--zero-phase", "stationary", "--out", str(tmp_path / "o" / "c.csv"))
    assert r.returncode == 0 and "marked_invalid: 0" in r.stdout and "PROVISIONAL" in r.stdout
    r = run("bno055-replay", str(f), "--pitch-zero", "0.125", "--controller", "lqr_tuned", "--seed", "0")
    assert r.returncode == 0, r.stderr
    assert "controller_calls: 148" in r.stdout and "actuated_nonzero: 0" in r.stdout and "Motor disabled" in r.stdout


# ---------------------------------------------------------------- Yousef's recorded files (read only)
def test_recorded_anomalies():
    rep = imu.bench_report(recorded("repeat"), CFG)
    assert rep["logger_suspect"]["flagged_by_logger"] == 7 and rep["logger_suspect"]["flagged_by_logger_only"] == []
    assert rep["logger_suspect"]["found_here_only"] >= 100
    assert rep["raw_gyro_bytes"] == {"rows_not_matching_logged_values": 0, "rows_beyond_range_in_raw_bytes": 7}
    rest_pitch = [s for s in rep["suspicious"] if s["phase"] == "stationary" and s["column"] == "pitch_deg"]
    assert len(rest_pitch) >= 20 and all(s["value"] == 8.125 for s in rest_pitch)
    assert {372, 373} <= {s["row"] for s in rest_pitch}            # two bad readings in a row (found as a run)
    assert [p["valid_rate_hz"] for p in rep["phases"]] == pytest.approx([39.3, 39.2, 43.5, 25.0], abs=0.1)
    first = imu.bench_report(recorded("first"), CFG)
    assert sum(any("outside the possible range" in r for r in s["reasons"]) for s in first["suspicious"]) == 5
    rate = imu.bench_report(recorded("rate"), CFG)
    assert rate["phases"][0]["valid_rate_hz"] == pytest.approx(98.7, abs=0.05)
    assert sum(s["value"] == 2041.75 for s in rate["suspicious"]) == 3
    for k in RECORDED:                                             # still unchanged
        recorded(k)


def test_recorded_mapping_is_consistent_on_the_slow_sweep(tmp_path):
    f = recorded("repeat")
    m = mapping(B.zero_from_phase(f, "stationary", CFG))
    assert m.pitch_zero_deg == 0.125
    out = tmp_path / "repeat_imu_stream.csv"
    B.convert_bench_file(f, m, CFG, out)
    rows = [r for r in csv.DictReader(open(out)) if r["phase"] == "slow_left_right" and r["valid"] == "1"]
    t = np.array([float(r["t_s"]) for r in rows])
    th = np.array([float(r["theta_rad"]) for r in rows])
    thd = np.array([float(r["theta_dot_rad_s"]) for r in rows])
    integ = np.concatenate([[0], np.cumsum(0.5 * (thd[1:] + thd[:-1]) * np.diff(t))])
    a, b = integ - integ.mean(), th - th.mean()
    scale = float(a @ b / (a @ a))
    assert 0.9 < scale < 1.1                                       # lean change = integrated lean rate (rad, rad/s)
    assert np.corrcoef(np.gradient(th, t), thd)[0, 1] > 0.85      # same sign, same axis


def test_recorded_replay_is_motor_disabled(spec):
    rep = B.replay_bench(recorded("repeat"), mapping(0.125), CFG, Spy(), spec, reset_after_latch=True)
    r = rep["rejected_by_reason"]
    assert r["stale input (slow read)"] > 900                      # 10 kHz bus: most reads take 20-45 ms
    assert r["stale input (slow read)"] + r["stale input (gap)"] > 1000    # about 40 Hz: too slow for 100 Hz
    assert r["outside the sensor range"] >= 1 and r["lean jump"] >= 1
    assert rep["controller_calls"] + rep["rejected"] == rep["samples"]
    assert rep["actuated_nonzero"] == 0 and rep["sent_within_limit"]
    first = B.replay_bench(recorded("first"), mapping(0.125), CFG, Spy(), spec, reset_after_latch=True)
    assert first["rejected_by_reason"]["sensor reported invalid"] >= 1 and first["actuated_nonzero"] == 0


# ---------------------------------------------------------------- freshness: read start vs data availability
class TimedEncoder(Encoder):
    def __init__(self):
        super().__init__(0.0)
        self.asked = []

    def read(self, now_s):
        self.asked.append(now_s)
        return 0.0, True


def warm_avail(v, read=0.002):
    for k in range(3):
        r = v.check(0.01 * k, 1, 0.125, 0.0, t_avail_s=0.01 * k + read)
    assert r.ok
    return 0.02


def test_slow_read_is_stale_even_when_it_starts_on_time():
    v = B.CausalValidator(mapping(), CFG)
    t = warm_avail(v)
    r = v.check(t + 0.01, 1, 0.125, 0.0, t_avail_s=t + 0.01 + 0.045)      # 45 ms read (like Yousef's slow reads)
    assert not r.ok and r.kind == "stale input (slow read)"
    v = B.CausalValidator(mapping(), CFG)                                # the same sample without t_avail (old
    t = warm_avail(v)                                                    # behaviour) was accepted as fresh
    assert v.check(t + 0.01, 1, 0.125, 0.0).ok


def test_late_use_gap_and_timestamp_errors():
    v = B.CausalValidator(mapping(), CFG)
    t = warm_avail(v)
    assert v.check(t + 0.01, 1, 0.125, 0.0, now_s=t + 0.035, t_avail_s=t + 0.012).kind == "stale input (late)"
    assert v.check(t + 0.05, 1, 0.125, 0.0, t_avail_s=t + 0.052).kind == "stale input (gap)"   # no new data 40 ms
    assert v.check(t + 0.06, 1, 0.125, 0.0, now_s=t + 0.061, t_avail_s=t + 0.062).kind == "used before available"
    assert v.check(t + 0.07, 1, 0.125, 0.0, t_avail_s=t + 0.069).kind == "timestamp order error"
    assert v.check(t + 0.08, 1, 0.125, 0.0, t_avail_s=math.nan).kind == "non-finite timestamp"
    assert v.check(t + 0.09, 1, 0.125, 0.0, now_s=math.nan).kind == "non-finite timestamp"


def test_recovery_after_slow_reads_needs_fresh_agreeing_samples():
    v = B.CausalValidator(mapping(), CFG)
    t = warm_avail(v)
    slow = [v.check(t + 0.045 * k, 1, 0.125, 0.0, t_avail_s=t + 0.045 * k + 0.044) for k in (1, 2)]
    assert [r.kind for r in slow] == ["stale input (slow read)"] * 2
    t2 = t + 0.09 + 0.044
    fast = [v.check(t2 + 0.01 * k, 1, 0.125, 0.0, t_avail_s=t2 + 0.01 * k + 0.002) for k in (1, 2, 3)]
    assert [r.kind for r in fast] == ["acquiring", "acquiring", ""]      # re-acquired, not trusted straight away


def test_pipeline_uses_availability_time_and_never_passes_slow_reads(spec):
    spy, enc = Spy(), TimedEncoder()
    pipe = B.MotorOffPipeline(spy, spec, gate(spec), B.CausalValidator(mapping(), CFG), enc)
    rs = [pipe.step({"t_s": 0.01 * k, "t_avail_s": 0.01 * k + 0.003, "pitch_deg": 0.125, "gyro_x_dps": 0.0})
          for k in range(3)]
    assert rs[-1]["accepted"] and enc.asked == [pytest.approx(0.023)]   # wheel speed read when the IMU data arrived
    calls = len(spy.obs)
    r = pipe.step({"t_s": 0.03, "t_avail_s": 0.075, "pitch_deg": 0.125, "gyro_x_dps": 0.0})
    assert r["kind"] == "stale input (slow read)" and r["latched"] and r["sent"] == 0.0 and len(spy.obs) == calls


def test_motor_off_run_rejects_slow_reads_in_contract_files(tmp_path):
    p = S.imu_stream(tmp_path / "s.csv", gaps=(), stale_at=(), nan_at=(), invalid_at=())
    rows = list(csv.reader(open(p)))
    rows[0].insert(1, "t_avail_s")
    for i, r in enumerate(rows[1:], 1):
        t = float(r[0])
        r.insert(1, repr(t + (0.030 if i == 1001 else 0.002)))         # one 30 ms read
    csv.writer(open(p, "w", newline="")).writerows(rows)
    ds = dataio.load(p)
    assert ds.ok and "t_avail" in ds
    log = C.motor_off_run(ds, Spy(), C.spec_for("v2"), gate(C.spec_for("v2")), CFG)
    assert log["latch_reasons"] and "read took 30 ms" in log["latch_reasons"][0]
    assert log["latched"][999] == 0 and log["latched"][1000] == 1


def test_converter_keeps_availability_time(tmp_path):
    f = bench(tmp_path / "b.csv", np.full(50, 0.125), np.zeros(50))        # read_ms column = 9.5
    out = tmp_path / "o" / "c.csv"
    res = B.convert_bench_file(f, mapping(), CFG, out)
    ds = dataio.load(out, "imu_stream")
    assert ds.ok and np.allclose(ds["t_avail"] - ds["t"], 0.0095)
    assert res["meta"]["availability_time"] == "read start + read_ms" and "Neither is" in res["meta"]["clock"]


def test_recorded_repeat_no_slow_read_is_accepted():
    S_ = B.bench_samples(recorded("repeat"))
    v = B.CausalValidator(mapping(), CFG)
    acc = [s for s in S_ if v.check(s["t_s"], s["valid"], s["pitch_deg"], s["gyro_x_dps"], s["suspect"], None,
                                    s["t_avail_s"]).ok]
    assert acc and all(s["t_avail_s"] - s["t_s"] <= 0.020 + 1e-6 for s in acc)   # 27 slow reads passed before
