"""Reward options for the reward-ablation experiment (configs/reward_ablation.toml).

* defaults reproduce the original pre-registered reward exactly
* variant B measures lean from the episode's true balance point (reward only)
* variant C scales wheel speed by 50 rad/s
* no variant changes the observation: the policy never sees y_c, theta_eq or other hidden parameters
"""
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

import rwrl
from rwrl.reward import Reward

ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "configs" / "reward_ablation.toml", "rb") as fh:
    ABL = tomllib.load(fh)


def original_reward(cfg, omega_nl, x, a, a_prev, terminated):
    """The pre-registered formula, written out independently."""
    r = cfg["reward"]
    if terminated:
        return 0.0
    cost = ((x[0] / math.radians(r["theta_scale_deg"])) ** 2 + r["w_theta_dot"] * (x[1] / r["theta_dot_scale"]) ** 2
            + r["w_omega"] * (x[3] / omega_nl) ** 2 + r["w_u"] * a * a + r["w_du"] * (a - a_prev) ** 2)
    return r["alive"] + (1 - r["alive"]) * math.exp(-cost)


def env_for(variant, **kw):
    return rwrl.ReactionWheelBalanceEnv(overrides={"reward": ABL["variants"][variant]["reward"]}, **kw)


def test_default_and_variant_A_reproduce_original_reward():
    cfg = rwrl.load_config()
    rng = np.random.default_rng(0)
    for R in (Reward(cfg, 420.0), env_for("A").reward_fn):
        R.set_episode(env_for("A").nominal.with_(y_c=0.002))   # vertical reference ignores y_c
        for _ in range(500):
            x = rng.normal(size=4) * [0.1, 2, 1, 200]
            a, ap = rng.uniform(-1, 1, 2)
            assert R(x, a, ap, False) == pytest.approx(original_reward(cfg, R.omega_nl, x, a, ap, False), rel=1e-15)
    assert env_for("A").reward_fn.omega_nl == env_for("A").omega_scale


def test_variant_B_reference_is_true_balance_point():
    env = env_for("B")
    for seed in range(10):
        env.reset(seed=seed)
        p = env.p
        assert env.reward_fn.theta_ref == pytest.approx(math.atan2(p.y_c, p.h), rel=1e-12)
        x_eq = np.array([env.reward_fn.theta_ref, 0, 0, 0])
        assert env.reward_fn(x_eq, 0.0, 0.0, False) == pytest.approx(1.0)        # max reward at the balance point
        assert env.reward_fn(np.zeros(4), 0.0, 0.0, False) <= 1.0


def test_variant_C_wheel_speed_scale():
    env = env_for("C")
    assert env.reward_fn.omega_nl == 50.0 and env.reward_fn.theta_ref == 0.0
    A = env_for("A").reward_fn
    x = np.array([0, 0, 0, 100.0])
    assert env.reward_fn(x, 0, 0, False) < A(x, 0, 0, False)


def test_unknown_reference_rejected():
    with pytest.raises(ValueError):
        rwrl.ReactionWheelBalanceEnv(overrides={"reward": {"reference": "upright-ish"}})


@pytest.mark.parametrize("seed", [0, 7, 900001])
def test_observations_identical_across_variants(seed):
    """Same seed and actions -> identical observations, states and spaces for A, B and C; only rewards differ."""
    rng = np.random.default_rng(seed)
    actions = rng.uniform(-0.3, 0.3, 200)
    runs = {}
    for v in ("A", "B", "C"):
        env = env_for(v)
        obs, info = env.reset(seed=seed)
        o, x = [obs], [info["true_state"]]
        for a in actions:
            obs, r, term, trunc, inf = env.step([a])
            o.append(obs); x.append(inf["true_state"])
            if term or trunc:
                break
        runs[v] = (np.array(o), np.array(x), env.observation_space)
    for v in ("B", "C"):
        assert np.array_equal(runs[v][0], runs["A"][0]) and np.array_equal(runs[v][1], runs["A"][1])
        assert runs[v][2] == runs["A"][2]


def test_observation_does_not_depend_on_hidden_parameters():
    """The observation is the 5-element sensor vector; changing y_c (and so theta_eq) does not change its layout,
    and the observation at reset is not a function of y_c when the measured state is the same."""
    env = env_for("B")
    assert env.observation_space.shape == (5,)
    o1, _ = env.reset(seed=3, options={"param_overrides": {"y_c": 0.002}})
    o2, _ = env.reset(seed=3, options={"param_overrides": {"y_c": -0.002}})
    assert np.array_equal(o1, o2)
    assert env.reward_fn.theta_ref < 0


def test_variant_overrides_merge_into_training_config():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_ppo import apply_reward_variant
    from rwrl.rl.train import env_config, load_train_config
    for v, ref, scale in (("A", "vertical", 0.0), ("B", "equilibrium", 0.0), ("C", "vertical", 50.0)):
        tc = apply_reward_variant(load_train_config(), v)
        cfg = env_config(tc)
        assert cfg["reward"]["reference"] == ref and cfg["reward"]["omega_scale"] == scale
        assert cfg["sim"]["episode_steps"] == 1000                       # training overrides are kept
        base = env_config(load_train_config())
        for sec in base:                                                 # nothing but the reward changes
            if sec != "reward":
                assert cfg[sec] == base[sec]
