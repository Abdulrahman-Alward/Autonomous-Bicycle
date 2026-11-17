"""SYNTHETIC fixtures that follow the data contracts, with known answers, for tests and demos.

Every file written here has metadata synthetic = true and source = "hwprep.synthetic". They exercise the software
(including deliberate faults: gaps, stale and invalid samples, unit and sign errors); they say nothing about the
real IMU, motor or prototype. Simulated episodes use seeds from [seeds] synthetic_base (6,600,000) upward, never a
held-out #80 seed.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import SYNTHETIC_LABEL
from .dataio import write

DEG = math.pi / 180


def _meta(**kw):
    return {"synthetic": True, "source": "hwprep.synthetic", "date": "synthetic", "clock": "monotonic",
            "label": SYNTHETIC_LABEL, **kw}


IMU_META = dict(sensor_model="synthetic", filter="synthetic complementary", sample_rate_hz=100.0,
                positive_lean="right", balancing_axis="x (synthetic)", upright_reference="synthetic fixture")


def _times(n, rate, jitter_s, rng):
    t = np.arange(n) / rate + rng.normal(0, jitter_s, n)
    t[0] = 0.0
    return np.maximum.accumulate(t + np.arange(n) * 1e-9)


def imu_stream(path, duration=65.0, rate=100.0, seed=0, gaps=((10.0, 3), (30.0, 1)), stale_at=(45.0,),
               nan_at=(50.0,), invalid_at=(55.0,), bias_deg=0.3, noise_deg=0.2, jitter_ms=0.5):
    """Upright stationary stream with known faults: gaps of k missing samples (seq jumps), a stale interval
    (no samples for 30 ms, seq continuous), a NaN sample and a sample flagged invalid."""
    rng = np.random.default_rng(seed)
    n = int(duration * rate) + 1
    inside = lambda times: [x for x in times if x * rate < n - 5]   # noqa: E731  faults only inside the stream
    gaps = [(tg, k) for tg, k in gaps if tg * rate < n - 5]
    stale_at, nan_at, invalid_at = inside(stale_at), inside(nan_at), inside(invalid_at)
    seq = np.arange(n)
    t = _times(n, rate, jitter_ms * 1e-3, rng)
    drop = np.zeros(n, bool)
    for tg, k in gaps:
        i = int(tg * rate)
        drop[i:i + k] = True
    for ts in stale_at:                                  # a pause: later samples shift by 25 ms, no seq jump
        i = int(ts * rate)
        t[i:] += 0.025
    th = (bias_deg + rng.normal(0, noise_deg, n)) * DEG
    thd = rng.normal(0, 0.02, n)
    valid = np.ones(n)
    for tn in nan_at:
        th[int(tn * rate)] = math.nan
    for tv in invalid_at:
        valid[int(tv * rate)] = 0.0
    keep = ~drop
    cols = {"t": t[keep], "seq": seq[keep], "theta": th[keep], "theta_dot": thd[keep], "valid": valid[keep]}
    return write(path, "imu_stream", cols, _meta(**IMU_META), units={"theta": "deg", "theta_dot": "deg_s"})


def imu_known_angles(path, positions=(0.0, 5.0, -5.0), n_each=15, bias_deg=0.4, noise_deg=0.2, seed=1, rate=100.0):
    rng = np.random.default_rng(seed)
    ref = np.repeat(np.asarray(positions, float), n_each)
    th = ref + bias_deg + rng.normal(0, noise_deg, ref.size)
    t = np.arange(ref.size) / rate
    cols = {"t": t, "seq": np.arange(ref.size), "theta": th * DEG, "theta_dot": rng.normal(0, 0.01, ref.size),
            "valid": np.ones(ref.size), "reference": ref * DEG}
    return write(path, "imu_known_angles", cols, _meta(**IMU_META, reference_instrument="synthetic"),
                 units={"theta": "deg", "theta_dot": "deg_s", "reference": "deg"})


def sweep_profile(rate=100.0, amp_deg=5.0, ramp_s=2.5, hold_s=2.0):
    """theta(t): 0 -> +amp -> 0 -> -amp -> 0 with smooth (cosine) ramps and holds."""
    segs = [(0, 0, hold_s), (0, amp_deg, ramp_s), (amp_deg, amp_deg, hold_s), (amp_deg, 0, ramp_s), (0, 0, hold_s),
            (0, -amp_deg, ramp_s), (-amp_deg, -amp_deg, hold_s), (-amp_deg, 0, ramp_s), (0, 0, hold_s)]
    th = []
    for a, b, d in segs:
        k = np.arange(int(d * rate)) / (d * rate)
        th.append(a + (b - a) * (1 - np.cos(np.pi * k)) / 2)
    th = np.concatenate(th) * DEG
    t = np.arange(th.size) / rate
    return t, th, np.gradient(th, t)


def imu_sweep(path, seed=2, noise_deg=0.05, gyro_noise=0.01, unit_error=False, sign_error=False):
    """Slow sweep; unit_error writes deg/s numbers under a rad_s header, sign_error flips theta_dot."""
    rng = np.random.default_rng(seed)
    t, th, thd = sweep_profile()
    th_m = th + rng.normal(0, noise_deg * DEG, th.size)
    thd_m = thd + rng.normal(0, gyro_noise, th.size)
    if sign_error:
        thd_m = -thd_m
    units = {"theta": "deg", "theta_dot": "deg_s"}
    if unit_error:
        thd_m = thd_m / DEG                  # deg/s numbers ...
        units["theta_dot"] = "rad_s"         # ... labelled rad/s
    cols = {"t": t, "seq": np.arange(t.size), "theta": th_m, "theta_dot": thd_m, "valid": np.ones(t.size)}
    return write(path, "imu_sweep", cols, _meta(**IMU_META), units=units)


def all_imu(folder):
    folder = Path(folder)
    return {"stream": imu_stream(folder / "imu_stream.csv"), "known": imu_known_angles(folder / "imu_known_angles.csv"),
            "sweep": imu_sweep(folder / "imu_sweep.csv"),
            "sweep_unit_error": imu_sweep(folder / "imu_sweep_unit_error.csv", unit_error=True),
            "sweep_sign_error": imu_sweep(folder / "imu_sweep_sign_error.csv", sign_error=True)}


# ---------------------------------------------------------------- #65 / #86 / #87 fixtures
# Synthetic "truth" for the motor fixtures: deliberately different from illustrative_v0 so a fit has to move.
MOTOR_TRUTH = {"K_t": 0.034, "R": 2.6, "I_w": 7.5e-4, "b_w": 3e-5, "tau_c": 3e-3, "deadband": 0.04, "lag_tau": 0.01}
MOTOR_META = dict(body_clamped=True, supply_V=12.0, driver="synthetic", motor="synthetic",
                  driver_zero_duty="brake", sample_rate_hz=100.0)


def _profile(kind, rng, rate=100.0):
    def hold(v, s):
        return np.full(int(s * rate), v)
    if kind == "steps_pos":
        u = np.concatenate([hold(0, .5), hold(.02, 1.5), hold(.06, 1.5), hold(.2, 2), hold(.5, 2), hold(0, 2)])
    elif kind == "steps_neg":
        u = -np.concatenate([hold(0, .5), hold(.03, 1.5), hold(.08, 1.5), hold(.25, 2), hold(.45, 2), hold(0, 2)])
    elif kind == "ramp":
        u = np.concatenate([np.linspace(0, .8, int(4 * rate)), np.linspace(.8, -.8, int(6 * rate)), hold(0, 1)])
    elif kind == "prbs":
        parts, n = [], 0
        while n < 7 * rate:
            k = int(rng.uniform(.3, .8) * rate)
            parts.append(hold(rng.choice([-.6, -.3, .3, .6]), k / rate))
            n += k
        u = np.concatenate(parts)
    elif kind == "reversal":
        u = np.concatenate([hold(.6, 2), hold(-.6, 2), hold(.6, 2), hold(0, 1)])
    elif kind == "spin_down":
        u = hold(0.0, 6)
    else:
        raise ValueError(kind)
    return u


def motor_runs(folder, kinds=("steps_pos", "steps_neg", "ramp", "prbs", "reversal", "spin_down"), seed=3,
               truth=None, noise_w=0.3, noise_i=0.02, suffix=""):
    """Bench runs (body clamped) generated with hwprep.calibration.simulate_bench and a known synthetic truth.
    `suffix` is added to run_id and file name so that several sets can share one folder."""
    from .calibration import illustrative, simulate_bench
    from .dataio import Dataset
    from .contracts import MOTOR_RUN
    truth = {**MOTOR_TRUTH, **(truth or {})}
    rng = np.random.default_rng(seed)
    p = illustrative().with_(**{k: truth[k] for k in ("K_t", "R", "I_w", "b_w", "tau_c")})
    out = []
    for kind in kinds:
        u = _profile(kind, rng)
        t = np.arange(u.size) / 100.0
        w0 = 250.0 if kind == "spin_down" else 0.0
        meta = dict(MOTOR_META, run_id=kind + suffix, test_type="spin_down" if kind == "spin_down" else {"steps": "step"}.get(kind.split("_")[0], kind.split("_")[0]),
                    **({"driver_zero_duty": "coast"} if kind == "spin_down" else {}))
        ds = Dataset(Path(kind), MOTOR_RUN, {"t": t, "cmd": u, "omega": np.full(t.size, w0)}, {}, meta)
        W, I = simulate_bench(p, ds, truth["deadband"], truth["lag_tau"])
        cols = {"t": t, "seq": np.arange(t.size), "cmd": u, "omega": W + rng.normal(0, noise_w, t.size),
                "i": I + rng.normal(0, noise_i, t.size), "v": np.full(t.size, 12.0)}
        if kind == "spin_down":
            cols.pop("i")
        out.append(write(Path(folder) / f"motor_{kind}{suffix}.csv", "motor_run", cols, _meta(**meta)))
    return out


def timing_trials(path, n=25, seed=4, period=0.01):
    rng = np.random.default_rng(seed)
    ts = np.arange(n) * 0.37
    tc = ts + rng.uniform(1.5e-3, 4.5e-3, n)
    tr = tc + rng.uniform(6e-3, 14e-3, n)
    return write(path, "timing_trials", {"trial": np.arange(n), "t_sensor": ts, "t_command": tc, "t_response": tr},
                 _meta(control_period_s=period, method="synthetic"), units={"t_sensor": "ms", "t_command": "ms",
                                                                            "t_response": "ms"})


def calibration_manifest(folder, measured=None):
    """Synthetic manifest (+ optional synthetic measured-parameter file) for the calibration pipeline."""
    folder = Path(folder)
    motor_runs(folder / "runs")
    lines = ["[calibration]", 'name = "synthetic_demo"', 'motor_runs = ["runs/*.csv"]', "approved = false"]
    if measured:
        body = ["[meta]", 'name = "synthetic_measured"', "template = false", ""]
        for k, (v, unit) in measured.items():
            body += [f"[params.{k}]", f"value = {v!r}", f'unit = "{unit}"', 'status = "measured"',
                     'method = "SYNTHETIC"', 'source = "hwprep.synthetic"', 'uncertainty = ""', ""]
        (folder / "measured_params.toml").write_text("\n".join(body))
        lines.append('measured_params = "measured_params.toml"')
    (folder / "manifest.toml").write_text("\n".join(lines) + "\n")
    return folder / "manifest.toml"


# ---------------------------------------------------------------- #90-#92 balancing logs
def _balance_meta(trial_id, controller, order, outcome, safety=True, limit=0.3):
    return _meta(trial_id=trial_id, controller=controller, safety_checks_confirmed=safety, tether="synthetic",
                 start_angle_deg=1.0, outcome=outcome, session_order=order, command_limit=limit)


def crafted_trials(folder):
    """Hand-built logs with known answers: 6.0 s in band then a fall; 4.9 s (near miss); a 6 s run split by a
    50 ms logging gap; constant 12 V x 0.5 A for energy."""
    folder = Path(folder)
    out = {}
    t = np.arange(0, 8.0, 0.01)
    th = np.where(t < 6.0, 2.0, 9.0)
    cmd = np.where(t < 6.0, 0.1, 0.3)
    out["success_6s"] = write(folder / "success_6s.csv", "balance_log",
                              {"t": t, "theta": th * DEG, "cmd": cmd, "i": np.full(t.size, 0.5), "v": np.full(t.size, 12.0)},
                              _balance_meta("success_6s", "lqr_tuned", 1, "fall"), units={"theta": "deg"})
    th2 = np.where(t < 4.9, -3.0, 6.0)
    out["near_miss"] = write(folder / "near_miss.csv", "balance_log", {"t": t, "theta": th2 * DEG, "cmd": cmd},
                             _balance_meta("near_miss", "lqr_tuned", 2, "fall"), units={"theta": "deg"})
    keep = ~((t > 3.0) & (t < 3.05))
    out["gap_split"] = write(folder / "gap_split.csv", "balance_log",
                             {"t": t[keep], "theta": np.full(keep.sum(), 1.0 * DEG), "cmd": cmd[keep]},
                             _balance_meta("gap_split", "lqr_tuned", 3, "success"), units={"theta": "deg"})
    return out


def simulated_trials(folder, family="lqr_tuned", n=5, first_order=1, seed_base=6_600_000, horizon_s=10.0):
    """Closed-loop SIMULATED trials (illustrative simulator, env_default; v2 on its training environment) logged in
    the balance_log format. Seeds from 6,600,000 upward (never a held-out #80 seed)."""
    from rwrl import ReactionWheelBalanceEnv
    from rwrl.config import CONFIG_DIR, load_config
    from rwrl.evaluate import run_episode
    from .controller_io import load_controller
    if family == "v2":
        from rwrl.rl.train import env_config, load_train_config
        cfg = env_config(load_train_config(CONFIG_DIR / "train_ppo_v2.toml"))
    else:
        cfg = load_config(CONFIG_DIR / "env_default.toml")
    env = ReactionWheelBalanceEnv(config=cfg)
    ctrl, _ = load_controller(family)
    out = []
    for k in range(n):
        r = run_episode(env, ctrl, seed_base + k, {"episode_steps": int(horizon_s / env.dt)})
        name = f"{family}_{k}"
        cols = {"t": r.t, "theta": r.theta_meas, "cmd": np.r_[r.action, r.action[-1:]][: r.t.size],
                "omega": r.omega, "i": np.r_[r.current, r.current[-1:]][: r.t.size], "v": np.full(r.t.size, 12.0)}
        out.append(write(Path(folder) / f"{name}.csv", "balance_log", cols,
                         _balance_meta(name, "ppo_v2" if family == "v2" else family, first_order + k,
                                       "fall" if r.terminated else "success", limit=1.0)))
    return out
