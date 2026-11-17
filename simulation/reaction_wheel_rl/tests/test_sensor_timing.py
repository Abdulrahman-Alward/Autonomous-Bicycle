"""IMU sample-timing model and experiment t1 (sensor_timing/). Simulation only; no hardware or trained models needed."""
import copy
import json
import math

import numpy as np
import pytest

from rwrl.env import ReactionWheelBalanceEnv, apply_impulse
from sensor_timing import experiment as X
from sensor_timing.model import ImuTimingEnv, hermite, quantise

TC = X.load_config()


def cfg(noise=True):
    c = copy.deepcopy(X.env_cfg(TC))
    if not noise:
        c["sensors"].update(theta_noise_deg=0.0, gyro_noise=0.0, theta_bias_max_deg=0.0, gyro_bias_max=0.0)
    return c


def wrap(timing, noise=True):
    return ImuTimingEnv(ReactionWheelBalanceEnv(config=cfg(noise)), timing)


def lqr(env):
    from rwrl.registry import baseline_specs, make_controller
    inner = env.env if isinstance(env, ImuTimingEnv) else env
    c = make_controller(next(s for s in baseline_specs() if s[0] == "lqr_tuned"), inner)
    return lambda k, o: float(c.act(o)[0])


def run(env, seed=15_900_000, steps=300, opts=None, act=lambda k, o: 0.1 * math.sin(0.05 * k)):
    o = {"delay": 1, "episode_steps": steps, "theta0": 0.02, "push": None, **(opts or {})}
    obs, _ = env.reset(seed=seed, options=o)
    out = [obs]
    for k in range(steps):
        obs, _, term, trunc, _ = env.step([act(k, obs)])
        out.append(obs)
        if term or trunc:
            break
    return np.array(out)


M_EXACT = {"enabled": True, "odr_hz": [100.0, 100.0], "extra_latency_s": 0.0, "quantise": False}


def test_disabled_is_the_unchanged_environment():
    a = run(wrap({"enabled": False}))
    b = run(ReactionWheelBalanceEnv(config=cfg()))
    assert np.array_equal(a, b)


def test_frames_on_the_control_instants_reproduce_the_environment_without_noise():
    o = {"imu_odr_hz": 100.0, "imu_phase_s": 0.0, "theta_bias": 0.0, "gyro_bias": 0.0}
    a = run(wrap(M_EXACT, noise=False), opts=o)
    b = run(ReactionWheelBalanceEnv(config=cfg(noise=False)), opts={"theta_bias": 0.0, "gyro_bias": 0.0})
    assert a.shape == b.shape
    assert np.allclose(a, b, atol=1e-6)


def test_one_period_of_extra_latency_returns_the_previous_instant():
    o = {"imu_odr_hz": 100.0, "imu_phase_s": 0.0, "theta_bias": 0.0, "gyro_bias": 0.0}
    a = run(wrap({**M_EXACT, "extra_latency_s": 0.01}, noise=False), opts=o)
    b = run(ReactionWheelBalanceEnv(config=cfg(noise=False)), opts={"theta_bias": 0.0, "gyro_bias": 0.0})
    assert np.allclose(a[1:, :2], b[:-1, :2], atol=1e-6)      # lean and rate one step old
    assert np.array_equal(a[:, 2:], b[:, 2:])                 # wheel speed and command history unchanged


@pytest.mark.parametrize("f, rep, skip", [(99.26, 0.0074, 0.0), (99.0, 0.0100, 0.0), (101.0, 0.0, 0.0099)])
def test_repeats_and_skips_follow_the_sensor_clock(f, rep, skip):
    env = wrap({**M_EXACT, "odr_hz": [99.0, 101.0]})
    run(env, steps=2000, opts={"imu_odr_hz": f, "theta0": 0.0}, act=lqr(env))
    s = env.timing_summary()
    assert s["requests"] >= 1000
    n = s["requests"]
    assert abs(s["repeat_share"] - rep) <= 1.5 / n
    assert abs(s["skipped_share"] - skip) <= 1.5 / n
    assert 0.0 <= s["max_age_ms"] < 1e3 / f + 1e-6
    assert 3.5 < s["mean_age_ms"] < 6.5


def test_a_repeated_frame_is_bit_identical_including_noise():
    env = wrap({**M_EXACT, "odr_hz": [99.0, 99.0], "quantise": True})
    seen = []
    orig = env._apply

    def rec(obs, t):
        o = orig(obs, t)
        seen.append((env.last_j, o[:2].copy()))
        return o
    env._apply = rec
    run(env, steps=600, opts={"theta0": 0.0}, act=lqr(env))
    reps = [(a, b) for a, b in zip(seen, seen[1:]) if a[0] == b[0]]
    assert len(reps) >= 4
    assert all(np.array_equal(a[1], b[1]) for a, b in reps)
    fresh = [(a, b) for a, b in zip(seen, seen[1:]) if a[0] != b[0]]
    assert sum(np.array_equal(a[1], b[1]) for a, b in fresh) < 0.05 * len(fresh)


def test_frame_noise_does_not_depend_on_the_actions():
    def draws(policy):
        env = wrap({**M_EXACT, "odr_hz": [99.0, 101.0]})
        log = []
        orig = env._noise

        def rec(j):
            v = orig(j)
            log.append((j, tuple(v)))
            return v
        env._noise = rec
        run(env, steps=200, opts={"theta0": 0.0}, act=policy(env))
        return log
    a = draws(lqr)
    b = draws(lambda env: (lambda f: (lambda k, o: f(k, o) + 0.05 * math.sin(0.3 * k)))(lqr(env)))
    n = min(len(a), len(b))
    assert n > 150 and a[:n] == b[:n]


def test_quantisation_is_one_sixteenth_of_a_degree_and_degree_per_second():
    env = wrap({**M_EXACT, "quantise": True})
    obs = run(env, steps=100)
    th_deg = np.degrees(obs[:, 0].astype(float) * env.theta_max)
    rate_dps = np.degrees(obs[:, 1].astype(float) * env.theta_dot_scale)
    assert np.allclose(th_deg * 16, np.round(th_deg * 16), atol=1e-3)
    assert np.allclose(rate_dps * 16, np.round(rate_dps * 16), atol=1e-2)
    assert quantise(0.03) == 0.0 and quantise(0.04) == 0.0625


def test_hermite_is_exact_for_a_cubic_and_hits_the_end_points():
    f = lambda t: 0.3 - 0.2 * t + 1.5 * t ** 2 - 4.0 * t ** 3          # noqa: E731
    df = lambda t: -0.2 + 3.0 * t - 12.0 * t ** 2                       # noqa: E731
    ta, tb = 0.1, 0.11
    for t in np.linspace(ta, tb, 7):
        th, _ = hermite(ta, (f(ta), df(ta)), tb, (f(tb), df(tb)), t)
        assert th == pytest.approx(f(t), abs=1e-12)
    assert hermite(ta, (1.0, 2.0), tb, (3.0, 4.0), tb) == pytest.approx((3.0, 4.0))


def test_a_push_acts_at_the_start_of_its_step():
    env = wrap(M_EXACT, noise=False)
    J = 0.004
    env.reset(seed=15_900_001, options={"delay": 1, "episode_steps": 50, "theta0": 0.0, "theta_dot0": 0.0,
                                         "push": (0.2, J), "theta_bias": 0.0, "gyro_bias": 0.0,
                                         "imu_odr_hz": 100.0, "imu_phase_s": 0.0})
    for _ in range(20):
        env.step([0.0])
    x_before = env.x_prev.copy()
    env.step([0.0])
    ta, xa, tb, xb = env.segments[-1]
    assert np.allclose(xa, apply_impulse(x_before, env.env.p, J))
    assert xa[1] != pytest.approx(x_before[1])


def test_lag_filter_must_be_off():
    c = cfg()
    c["sensors"]["imu_lag_tau_max"] = 0.01
    with pytest.raises(ValueError):
        ImuTimingEnv(ReactionWheelBalanceEnv(config=c), M_EXACT)


@pytest.mark.parametrize("seed", [4_000_100, 4_100_000, 13_000_000, 13_099_999, 14_999_999, 16_000_000, 0])
def test_guarded_and_foreign_seeds_are_refused(seed):
    with pytest.raises(ValueError):
        X.check_seeds([seed])


def test_smoke_and_main_episodes_never_mix():
    with pytest.raises(ValueError):
        X.jobs(TC, seed_base=TC["evaluation"]["seed_base"], episodes=2, smoke=True)
    with pytest.raises(ValueError):
        X.jobs(TC, seed_base=15_900_000, episodes=2)
    main = X.jobs(TC)
    assert len(main) == 3 * 3 * 7 * 200
    assert {j[3] for j in main} == set(range(15_000_000, 15_000_200))


def test_frozen_config_values():
    assert TC["conditions"]["N"] == {"enabled": False}
    assert TC["conditions"]["M"]["odr_hz"] == [99.0, 101.0] and TC["conditions"]["M"]["extra_latency_s"] == 0.0
    assert TC["conditions"]["Mplus"]["extra_latency_s"] == pytest.approx(TC["measured"]["read_ms_max"] / 1e3
                                                                         - TC["measured"]["read_ms_median"] / 1e3)
    assert TC["models"]["v2_s2"].startswith("318b65e4")
    assert TC["meta"]["subject"] == "v2_s2"


def test_freeze_detects_any_change(tmp_path, monkeypatch):
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    monkeypatch.setattr(X, "ROOT", tmp_path)
    monkeypatch.setattr(X, "frozen_files", lambda: [f])
    monkeypatch.setattr(X, "model_paths", lambda r: {})
    monkeypatch.setattr(X, "check_models", lambda tc, r: {})
    fr = tmp_path / "freeze.json"
    X.write_freeze(TC, None, fr)
    X.check_freeze(TC, None, fr)
    with pytest.raises(FileExistsError):
        X.write_freeze(TC, None, fr)
    f.write_text("x = 2\n")
    with pytest.raises(RuntimeError):
        X.check_freeze(TC, None, fr)


def _rows(succ):
    """succ[(cond, delay, ctrl)] = success share over 100 paired episodes."""
    rows = []
    for (cond, d, c), p in succ.items():
        k = int(round(100 * p))
        for i in range(100):
            rows.append({"condition": cond, "delay": d, "controller": c, "seed": 15_000_000 + i,
                         "success": float(i < k), **{m: 0.0 for m in X.METRICS if m != "success"},
                         "imu_repeat_share": 0.0, "imu_skipped_share": 0.0, "imu_mean_age_ms": 0.0,
                         "imu_max_age_ms": 0.0})
    return rows


def _table(m_drop=0.0, mp_drop=0.0, bad=()):
    t = {}
    for c in TC["evaluation"]["controllers"]:
        for d in (1, 2, 3):
            base = 0.9
            t[("N", d, c)] = base
            drop = m_drop if c == "v2_s2" else 0.05 if c in bad else 0.0
            t[("M", d, c)] = base - drop
            t[("Mplus", d, c)] = base - (mp_drop if c == "v2_s2" else 0.0)
    return t


def test_decision_rule():
    assert X.criteria(_rows(_table()), TC)["decision"] == "tolerant"
    assert X.criteria(_rows(_table(m_drop=0.02)), TC)["decision"] == "tolerant"        # exactly at the margin
    assert X.criteria(_rows(_table(m_drop=0.03)), TC)["decision"] == "retrain"
    assert X.criteria(_rows(_table(mp_drop=0.06)), TC)["decision"] == "bound_only"
    r = X.criteria(_rows(_table(bad=("v2_s0",))), TC)                                  # one seed fails A1: 4 of 5 pass
    assert r["A4"]["seeds_meeting_A1"]["v2_s0"] is False and r["A4"]["pass"] is True
    assert r["decision"] == "tolerant"
    r = X.criteria(_rows(_table(bad=("v2_s0", "v2_s1"))), TC)                          # two fail: 3 of 5 < 4
    assert r["A4"]["seeds_meeting_A1"] == {"v2_s0": False, "v2_s1": False, "v2_s2": True, "v2_s3": True, "v2_s4": True}
    assert r["A4"]["pass"] is False and r["decision"] == "retrain"


def test_paired_counts_and_exact_p():
    rows = _rows({("M", 1, "v2_s2"): 0.8, ("N", 1, "v2_s2"): 0.9})
    p = X.paired(rows, "v2_s2", 1, "M", "N")
    assert p["diff"] == pytest.approx(-0.1) and p["only_N"] == 10 and p["only_M"] == 0
    assert p["exact_mcnemar_p_two_sided"] == pytest.approx(2 / 2 ** 10)


def test_run_job_end_to_end_with_a_baseline():
    table = {"cfg": X.env_cfg(TC), "conditions": TC["conditions"], "ctrls": {"lqr_tuned": ("baseline", "lqr_tuned")},
             "horizon_s": 1.0}
    X._init(table)
    rows = [X.run_job((c, 2, "lqr_tuned", 15_900_010)) for c in ("N", "M", "Mplus")]
    assert [r["condition"] for r in rows] == ["N", "M", "Mplus"]
    assert math.isnan(rows[0]["odr_hz"]) and 99.0 <= rows[1]["odr_hz"] <= 101.0
    assert rows[1]["odr_hz"] == rows[2]["odr_hz"]                    # same episode -> same sensor clock draw
    assert rows[0]["imu_requests"] == 0 and rows[1]["imu_requests"] >= 100
    assert rows[2]["imu_mean_age_ms"] > rows[1]["imu_mean_age_ms"] + 5.0
    again = X.run_job(("M", 2, "lqr_tuned", 15_900_010))
    assert json.dumps(again, sort_keys=True) == json.dumps(rows[1], sort_keys=True)
    with pytest.raises(ValueError):
        X.run_job(("M", 2, "lqr_tuned", 4_000_100))
