"""Log import (exact Pi formats), balance_log conversion for hwprep #92, and the identification on simulator logs."""
import math

import numpy as np
import pytest

from p9 import logs, sysid
from p9.robot_sim import SimIO
from rwrl.config import clean_overrides

HEADERS = {
    "rl_demo": "t_s,lean_deg,rate_rad_s,raw,sent,loop_ms",
    "rl_autotrim": "t_s,lean_deg,rate_rad_s,raw,sent,loop_ms,trim_deg",
    "pd": "t_s,lean_deg,rate_dps,duty",
    "learn_trial": "k,t_s,lean_raw_deg,theta_deg,theta_dot,w_hat,mu,action,sent,reward,loop_ms",
    "release": "k,t_s,lean_raw_deg,theta_deg,theta_dot,sent,loop_ms",
}


def _write(tmp_path, fmt, n=50, name=None):
    cols = HEADERS[fmt].split(",")
    p = tmp_path / (name or f"rl_{fmt}.csv")
    rows = []
    for k in range(n):
        v = {"k": k, "t_s": 0.01 * k, "lean_deg": 0.5, "rate_rad_s": 0.1, "raw": 0.2, "sent": 0.2, "loop_ms": 3.0,
             "trim_deg": 0.0, "rate_dps": 5.7, "duty": 0.2, "lean_raw_deg": 90.5, "theta_deg": 0.5, "theta_dot": 0.1,
             "w_hat": 0.0, "mu": 0.2, "action": 0.2, "reward": 1.0}
        if fmt == "release":
            v["sent"] = 0.0
        rows.append(",".join(str(v[c]) for c in cols))
    p.write_text(HEADERS[fmt] + "\n" + "\n".join(rows) + "\n")
    return p


@pytest.mark.parametrize("fmt", list(HEADERS))
def test_every_pi_format_loads_in_si(tmp_path, fmt):
    lg = logs.load(_write(tmp_path, fmt))
    assert lg.fmt == fmt and lg.t.size == 50 and not lg.issues
    assert lg.theta[0] == pytest.approx(math.radians(0.5))
    assert lg.theta_dot[0] == pytest.approx(0.1 if fmt != "pd" else math.radians(5.7))


def test_unknown_header_refused(tmp_path):
    p = tmp_path / "rl_x.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="unknown log header"):
        logs.load(p)


def test_problems_are_reported_not_repaired(tmp_path):
    p = _write(tmp_path, "rl_demo")
    lines = p.read_text().splitlines()
    lines[10] = lines[9]                                          # repeated timestamp
    lines[20] = lines[20].replace("0.2,0.2", "0.9,0.2")           # raw 0.9 but sent 0.2 with max_duty 1
    p.write_text("\n".join(lines) + "\n")
    lg = logs.load(p, meta={"max_duty": 1.0})
    assert any("non-increasing" in i for i in lg.issues) and any("inconsistent" in i for i in lg.issues)
    assert lg.t.size == 50                                        # nothing dropped


def test_manifest_lists_the_reported_runs():
    from p9 import RL_DIR
    man = logs.load_manifest(RL_DIR / "p9/evidence/physical/hardware_runs_2026-12-10.toml")
    assert [man[k]["reported_seconds"] for k in ("rl_073543.csv", "rl_073948.csv", "rl_075130.csv")] == [22.2, 30.0, 3.5]
    assert man["rl_073948.csv"]["zero_deg"] == 90.32 and man["balance_162437.csv"]["controller"].startswith("pd")


def test_balance_log_conversion_round_trips_through_hwprep(tmp_path):
    from hwprep import dataio
    lg = logs.load(_write(tmp_path, "rl_demo"), meta={"reported_end": "fell", "max_duty": 1.0})
    out = logs.to_balance_log(lg, tmp_path / "bl" / "rl_demo.csv", controller="p9_fit_v0")
    ds = dataio.load(out, "balance_log")
    assert ds.meta["safety_checks_confirmed"] is False and ds.meta["synthetic"] is False
    assert np.allclose(ds["theta"], lg.theta, atol=1e-6) and np.allclose(ds["cmd"], lg.u)


def _clean():
    o = clean_overrides()
    o["actuator"].update(delay_steps=1, delay_steps_max=1)
    o["sensors"].update(imu_lag_tau_max=0.0, gyro_lag_tau_max=0.0)
    return o


def test_hidden_wheel_model_matches_simulator():
    """The model's wheel state from the logged command alone tracks the simulator's true wheel speed."""
    from p9 import V0_ACTOR, pi_module
    from p9.evaluate import NumpyPolicy
    core = pi_module("p9_core")
    io = SimIO(zero_error_deg=1.5, seed=11, per_trial_jitter_deg=0.0, overrides=_clean())   # winds the wheel up
    io.begin_trial(1)
    p, pol, hist, U, W = io.truth, NumpyPolicy(V0_ACTOR), [0.0] * 3, [], []
    for k in range(500):
        lean, thd, _ = io.read()
        a = max(-1.0, min(1.0, pol(core.observation(math.radians(lean - io.zero_true), thd, hist))))
        U.append(a); W.append(io.env.env.x[3] * p.K_t / p.V_s)
        io.drive(a); hist = [a] + hist[:-1]; io.wait_until(0)
    t = 0.01 * np.arange(len(U))
    w, _ = sysid.wheel_state(sysid.effective_command(np.array(U), 1), t, p.R * p.c / p.K_t ** 2, p.I_max * p.R / p.V_s,
                             p.b_w * p.R / p.K_t ** 2, p.tau_c * p.R / (p.K_t * p.V_s))
    assert np.sqrt(np.mean((w - np.array(W)) ** 2)) < 0.002 and np.max(np.abs(W)) > 0.1


def test_release_identifies_gravity_gain_and_balance_point():
    rel = [sysid.synthetic_release(None, seed=40 + i, zero_error_deg=1.0, start_deg=(1.0 if i % 2 == 0 else -1.0),
                                   overrides=_clean()) for i in range(4)]
    tr = rel[0][1]
    r = sysid.identify_release([x[0] for x in rel])
    assert r["estimate"]["theta_e_deg"] == pytest.approx(tr["theta_e_deg"], abs=0.05)
    # a release measures alpha between m g h / a and m g h / J_B (wheel coupling): ~5 % band for P9
    assert 0.93 * tr["alpha"] <= r["estimate"]["alpha"] <= 1.01 * tr["alpha"]


def test_release_refuses_powered_logs():
    lg, _ = sysid.synthetic_log(None, seconds=1.0, seed=1, overrides=_clean())
    with pytest.raises(ValueError, match="not zero"):
        sysid.identify_release([lg])


def test_balancing_identification_with_release_alpha():
    o = _clean()
    logs_ = [sysid.synthetic_log(None, seconds=12, seed=20 + s, zero_error_deg=1.0, overrides=o)[0] for s in range(2)]
    tr = sysid.synthetic_log(None, seconds=0.05, seed=1, overrides=o)[1]
    r = sysid.identify(logs_, n_boot=5, alpha_fixed=tr["alpha"])
    e = r["estimate"]
    assert e["d"] == 1
    assert e["beta"] == pytest.approx(tr["beta"], rel=0.10)
    assert e["tau"] == pytest.approx(tr["tau"], rel=0.15)
    assert e["sat"] == pytest.approx(tr["sat"], rel=0.10)
    assert e["theta_e_deg"] == pytest.approx(1.0, abs=0.3)


def test_too_little_data_refused():
    lg, _ = sysid.synthetic_log(None, seconds=1.0, seed=1, overrides=_clean())
    with pytest.raises(ValueError, match="usable samples"):
        sysid.identify([lg], n_boot=2)


def test_prediction_check_88_prefers_the_identified_model():
    """Held-out comparison (#88): with a 1 deg zero offset unknown to the original model, the identified one wins."""
    import rwrl._rwp  # noqa: F401
    import rwp
    from p9 import RL_DIR
    o = _clean()
    lg = [sysid.synthetic_log(None, seconds=10, seed=30 + s, zero_error_deg=1.0, overrides=o) for s in range(2)]
    orig = sysid.model_from_params(rwp.load(RL_DIR.parent / "reaction_wheel_prototype/params/p9_estimate_v0.toml"))
    r = sysid.compare_models([x[0] for x in lg], orig, alpha_fixed=lg[0][1]["alpha"], n_boot=2)
    assert r["mean"]["identified"]["rmse_deg"] < 0.5 * r["mean"]["original"]["rmse_deg"]
    assert all(row["identified"]["n"] > 50 for row in r["per_log"])
