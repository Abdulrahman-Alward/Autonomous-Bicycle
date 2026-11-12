"""Gymnasium / SB3 API compliance, spaces and observation bounds."""
import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import rwrl
from conftest import rollout


def test_gymnasium_env_checker(env):
    check_env(env, skip_render_check=True)


def test_sb3_env_checker(env):
    from stable_baselines3.common.env_checker import check_env as sb3_check
    sb3_check(env, warn=True)


def test_registered_and_makeable():
    rwrl.register()
    e = gym.make(rwrl.ENV_ID)
    obs, _ = e.reset(seed=0)
    assert e.observation_space.contains(obs)


def test_spaces_and_dtypes(env):
    assert env.action_space.shape == (1,) and env.action_space.low[0] == -1 and env.action_space.high[0] == 1
    assert env.observation_space.shape == (5,) and env.observation_space.dtype == np.float32


def test_observations_stay_in_bounds_under_random_and_extreme_actions(env):
    rng = np.random.default_rng(0)
    for seed in range(5):
        acts = rng.choice([-1.0, 1.0, 0.0, 5.0, -7.0], size=600)   # includes out-of-range actions
        out = rollout(env, acts, seed)
        for o in out["obs"]:
            assert env.observation_space.contains(o)
        assert all(0.0 <= r <= 1.0 for r in out["rew"])


def test_no_encoder_drops_wheel_speed_from_observation():
    e = rwrl.ReactionWheelBalanceEnv(overrides={"sensors": {"wheel_speed_sensor": False}})
    obs, _ = e.reset(seed=0)
    assert obs.shape == (4,) and e.observation_space.shape == (4,)


def test_truncation_and_termination(clean_env):
    out = rollout(clean_env, [0.0] * 1000, 0, {"theta0": 0.05})
    assert out["info"][-1]["true_state"][0] >= clean_env.theta_max      # uncontrolled: falls, terminates
    e = rwrl.ReactionWheelBalanceEnv(overrides=rwrl.clean_overrides())
    obs, _ = e.reset(seed=0, options={"theta0": 0.0, "episode_steps": 7})
    n, done = 0, False
    while not done:
        obs, r, term, trunc, _ = e.step([0.0])
        n += 1
        done = term or trunc
    assert n == 7 and trunc and not term
