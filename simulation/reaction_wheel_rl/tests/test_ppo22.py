"""PPO v2.2 sensor-aware retraining (ppo22/). Simulation only; no trained models or hardware needed."""
import copy
import json
import math
import tomllib

import numpy as np
import pytest

from ppo22 import main as P
from ppo22.env import RandomLatencyImuEnv, SensorAwareGymEnv
from rwrl.env import ReactionWheelBalanceEnv
from sensor_timing.model import ImuTimingEnv

MC = P.load_config()
T = P.conditions(MC)["T"]


def toml(name):
    with open(P.ROOT / "configs" / name, "rb") as fh:
        return tomllib.load(fh)


def lqr(inner):
    from rwrl.registry import baseline_specs, make_controller
    c = make_controller(next(s for s in baseline_specs() if s[0] == "lqr_tuned"), inner)
    return lambda o: float(c.act(o)[0])


def roll(env, inner, seed, steps=150, opts=None, perturb=0.0):
    act = lqr(inner)
    obs, info = env.reset(seed=seed, options={"delay": 2, "episode_steps": steps, **(opts or {})})
    out = [obs]
    for k in range(steps):
        obs, _, term, trunc, _ = env.step([act(obs) + perturb * math.sin(0.4 * k)])
        out.append(obs)
        if term or trunc:
            break
    return np.array(out), info


# ---------------------------------------------------------------- configuration (regression against v2 and t1)
def test_only_the_sensor_timing_differs_from_v2():
    v2, v22 = toml("train_ppo_v2.toml"), P.train_config(MC)
    for sec in ("env", "ppo"):
        assert v22[sec] == v2[sec]
    drop = lambda d: {k: v for k, v in d.items() if k != "seeds"}          # noqa: E731
    assert drop(v22["training"]) == drop(v2["training"])
    assert {k: v for k, v in v22["validation"].items() if k != "seed_start"} == \
        {k: v for k, v in v2["validation"].items() if k != "seed_start"}
    assert v22["training"]["seeds"] == [30, 31, 32, 33, 34]
    assert v22["validation"]["seed_start"] == 980_000
    assert P.env_cfg(MC)["observation"]["action_history"] == 3
    assert P.env_cfg(MC)["actuator"]["delay_steps"] == 1 and P.env_cfg(MC)["actuator"]["delay_steps_max"] == 3


def test_selection_rule_is_the_frozen_79_rule():
    r = toml("retrain_v2.toml")["selection"]
    s = MC["selection"]
    for k in ("delays", "success_margin", "ratio", "checks", "episodes"):
        assert s[k] == r[k]


def test_timing_matches_the_t1_measurements():
    t1 = toml("imu_timing_v1.toml")
    assert T["odr_hz"] == t1["model"]["odr_hz"] == t1["conditions"]["M"]["odr_hz"]
    assert T["extra_latency_max_s"] == t1["conditions"]["Mplus"]["extra_latency_s"]
    assert T["extra_latency_max_s"] == t1["model"]["extra_latency_s_bound"]
    assert T["quantise"] is True
    c = P.conditions(MC)
    assert c["N"] == {"enabled": False} and c["M"] == t1["conditions"]["M"] and c["Mplus"] == t1["conditions"]["Mplus"]


def test_training_seeds_are_new():
    used = {0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 21}
    assert not used & set(MC["training"]["seeds"])
    envs = {s * 10_000 + i for s in MC["training"]["seeds"] for i in range(8)}
    assert min(envs) == 300_000 and max(envs) == 340_007


# ---------------------------------------------------------------- the training environment
def test_latency_is_drawn_per_episode_in_range_and_reproducible():
    env = RandomLatencyImuEnv(ReactionWheelBalanceEnv(config=P.env_cfg(MC)), T)
    draws = []
    for s in range(15_950_000, 15_950_040):
        _, info = env.reset(seed=s, options={"delay": 1})
        draws.append(info["imu_timing"]["extra_latency_s"])
    assert all(0.0 <= d <= T["extra_latency_max_s"] for d in draws)
    assert np.std(draws) > 0.001
    _, info = env.reset(seed=15_950_000, options={"delay": 1})
    assert info["imu_timing"]["extra_latency_s"] == draws[0]
    assert "reset" not in vars(env.env)               # the temporary hook is removed


def test_fixed_latency_reproduces_the_frozen_t1_model_exactly():
    cfg = P.env_cfg(MC)
    i1, i2 = ReactionWheelBalanceEnv(config=cfg), ReactionWheelBalanceEnv(config=cfg)
    a, _ = roll(RandomLatencyImuEnv(i1, T), i1, 15_950_001, opts={"imu_extra_s": 0.004})
    b, _ = roll(ImuTimingEnv(i2, {"enabled": True, "odr_hz": T["odr_hz"], "extra_latency_s": 0.004,
                                  "quantise": True}), i2, 15_950_001)
    assert np.array_equal(a, b)


def test_latency_draw_does_not_depend_on_the_actions():
    cfg = P.env_cfg(MC)
    i1, i2 = ReactionWheelBalanceEnv(config=cfg), ReactionWheelBalanceEnv(config=cfg)
    _, a = roll(RandomLatencyImuEnv(i1, T), i1, 15_950_002)
    _, b = roll(RandomLatencyImuEnv(i2, T), i2, 15_950_002, perturb=0.2)
    assert a["imu_timing"] == b["imu_timing"]


def test_gym_env_passes_the_checkers_and_keeps_the_v2_interface():
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3.common.env_checker import check_env as sb3_check
    env = SensorAwareGymEnv(P.env_cfg(MC), T)
    check_env(env, skip_render_check=True)
    sb3_check(SensorAwareGymEnv(P.env_cfg(MC), T), warn=False)
    plain = ReactionWheelBalanceEnv(config=P.env_cfg(MC))
    assert env.observation_space == plain.observation_space and env.observation_space.shape == (6,)
    assert env.action_space == plain.action_space


# ---------------------------------------------------------------- seeds and stage guards
@pytest.mark.parametrize("seed", [4_000_100, 13_000_000, 15_000_000, 15_000_199, 15_500_000, 15_599_999,
                                  14_999_999, 16_000_000, 900_000])
def test_guarded_or_foreign_seeds_are_refused(seed):
    with pytest.raises(ValueError):
        P.check_seeds([seed])


def test_selection_and_development_episodes_are_separate_and_allowed():
    sel = {j[3] for j in P.selection_jobs(MC, "x")}
    dev = {j[3] for j in P.development_jobs(MC, ["a"])}
    assert len(sel) == 100 and len(dev) == 300 and not sel & dev
    P.check_seeds(sel | dev)
    jobs = P.development_jobs(MC, ["a", "b"])
    assert len(jobs) == 3 * 3 * 2 * 200 + 2 * 2 * 100
    bias = [j for j in jobs if j[5]["block"].startswith("bias")]
    assert {j[0] for j in bias} == {"M"} and {j[1] for j in bias} == {1}
    assert {round(math.degrees(j[4]["theta_bias"]), 6) for j in bias} == {2.0, -2.0}


def test_freeze_detects_any_change(tmp_path, monkeypatch):
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(P, "frozen_files", lambda: [f])
    monkeypatch.setattr(P, "v2_paths", lambda r: {})
    monkeypatch.setattr(P, "check_v2", lambda r: {})
    fr = tmp_path / "freeze.json"
    P.write_freeze(MC, None, fr)
    P.check_freeze(None, fr)
    with pytest.raises(FileExistsError):
        P.write_freeze(MC, None, fr)
    f.write_text("x = 2\n")
    with pytest.raises(RuntimeError):
        P.check_freeze(None, fr)


def test_training_refuses_without_reference_and_unknown_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "check_freeze", lambda r: {})
    monkeypatch.setattr(P, "OUT", tmp_path)
    with pytest.raises(RuntimeError):
        P.train_seed(MC, 30, None, runs_dir=tmp_path / "runs")
    (tmp_path / "selection_reference.json").write_text("{}")
    with pytest.raises(ValueError):
        P.train_seed(MC, 2, None, runs_dir=tmp_path / "runs")
    (tmp_path / "runs" / "seed_30").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        P.train_seed(MC, 30, None, runs_dir=tmp_path / "runs")


def test_selection_refuses_a_changed_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "check_freeze", lambda r: {})
    bad = copy.deepcopy(MC["selection"])
    bad["ratio"] = 2.0
    (tmp_path / "selection_reference.json").write_text(json.dumps({"selection": bad, "summary": {}}))
    with pytest.raises(RuntimeError):
        P.run_selection(MC, None, out=tmp_path, runs_dir=tmp_path)


def test_run_job_end_to_end_and_deterministic():
    table = {"cfg": P.env_cfg(MC), "conditions": P.conditions(MC), "ctrls": {"lqr_tuned": ("baseline", "lqr_tuned")},
             "horizon_s": 1.0}
    P._init(table)
    jobs = [(c, 2, "lqr_tuned", 15_950_020, {}, {"block": "delay"}) for c in ("T", "N", "M", "Mplus")]
    jobs.append(("M", 1, "lqr_tuned", 15_950_021, {"theta_bias": math.radians(2.0)}, {"block": "bias+2"}))
    rows = [P.run_job(j) for j in jobs]
    assert [r["condition"] for r in rows] == ["T", "N", "M", "Mplus", "M"]
    assert rows[1]["imu_requests"] == 0 and all(r["imu_requests"] >= 90 for r in rows[2:])
    assert rows[0]["imu_mean_age_ms"] <= rows[3]["imu_mean_age_ms"] + 1e-9
    assert json.dumps(P.run_job(jobs[0]), sort_keys=True) == json.dumps(rows[0], sort_keys=True)
    with pytest.raises(ValueError):
        P.run_job(("T", 1, "lqr_tuned", 15_000_005, {}, {}))


# ---------------------------------------------------------------- the gate
CTRLS = [f"v22_s{s}" for s in range(30, 35)] + [f"v2_s{s}" for s in range(5)] + ["lqr_tuned", "lqg"]
SEL_OK = {str(s): {"fallback": False} for s in range(30, 35)}


def summary(**chg):
    """A synthetic development summary where v2.2 equals v2 except for the changes given as
    {(block, cond, delay, family, metric): value} via keyword 'set'."""
    base = {"success": 0.9, "strong_reversals_per_s": 0.2, "max_window_saturated_frac": 0.2,
            "energy_copper_J": 10.0, "final_omega": 25.0}
    S = {}
    blocks = [("delay", c, d) for c in ("N", "M", "Mplus") for d in (1, 2, 3)]
    blocks += [("bias+2", "M", 1), ("bias-2", "M", 1)]
    for b, c, d in blocks:
        for n in CTRLS:
            v = dict(base)
            if (b, c, d) == ("delay", "M", 3):
                v["strong_reversals_per_s"] = 0.6 if n.startswith("v2_") else 0.3     # v2 fails A3 at delay 3
            S[(b, c, d, n)] = v
    for (b, c, d, fam, m), val in chg.get("set", {}).items():
        for n in CTRLS:
            if n.startswith(fam + "_"):
                S[(b, c, d, n)][m] = val
    return S


def test_gate_candidate_when_robust_and_nominal_hold():
    g = P.gate(summary(), MC, CTRLS, SEL_OK)
    assert g["decision"] == "candidate", g
    assert g["R1"]["v2_a3_per_seed"] == {f"v2_s{s}": False for s in range(5)}


@pytest.mark.parametrize("change, failing", [
    ({("delay", "M", 3, "v22", "strong_reversals_per_s"): 0.6}, "R1"),          # no improvement over v2
    ({("delay", "Mplus", 2, "v22", "success"): 0.87}, "R2"),
    ({("delay", "N", 1, "v22", "success"): 0.87}, "R3"),                      # nominal success sacrificed
    ({("delay", "N", 3, "v22", "max_window_saturated_frac"): 0.23}, "R3"),
    ({("delay", "N", 1, "v22", "energy_copper_J"): 12.5}, "R4"),
    ({("delay", "N", 1, "v22", "final_omega"): 28.0}, "R4"),
    ({("bias-2", "M", 1, "v22", "final_omega"): 28.0}, "R5"),
    ({("bias+2", "M", 1, "v22", "success"): 0.86}, "R5"),
])
def test_gate_rejects_each_failure(change, failing):
    g = P.gate(summary(set=change), MC, CTRLS, SEL_OK)
    assert g[failing]["pass"] is False and g["decision"] == "not_adopted"
    assert all(g[k]["pass"] for k in ("G0", "R1", "R2", "R3", "R4", "R5") if k != failing)


def test_gate_margins_are_inclusive_and_g0_counts_fallbacks():
    g = P.gate(summary(set={("delay", "N", 1, "v22", "success"): 0.88,
                            ("delay", "N", 1, "v22", "energy_copper_J"): 12.0}), MC, CTRLS, SEL_OK)
    assert g["decision"] == "candidate"
    sel = dict(SEL_OK, **{"30": {"fallback": True}, "31": {"fallback": True}})
    assert P.gate(summary(), MC, CTRLS, sel)["G0"]["pass"] is False


def test_r1_needs_a_strict_improvement_over_v2_even_when_every_seed_passes_a3():
    S = summary()
    for n in CTRLS:
        S[("delay", "M", 3, n)]["strong_reversals_per_s"] = 0.45 if n.startswith("v22_") else 0.40
    g = P.gate(S, MC, CTRLS, SEL_OK)
    assert all(g["R1"]["a3_per_seed"].values())
    assert g["R1"]["pass"] is False and g["decision"] == "not_adopted"
