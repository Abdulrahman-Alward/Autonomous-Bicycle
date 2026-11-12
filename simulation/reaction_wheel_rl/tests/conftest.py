import math

import pytest

import rwrl
from rwrl import clean_overrides

DEG = math.pi / 180


@pytest.fixture
def env():
    """Default environment (full randomisation, sensors, delay 1)."""
    return rwrl.ReactionWheelBalanceEnv()


@pytest.fixture
def clean_env():
    """No noise, bias, quantisation, deadband, randomisation or pushes; delay 1."""
    return rwrl.ReactionWheelBalanceEnv(overrides=clean_overrides())


def rollout(env, actions, seed, options=None):
    obs, info = env.reset(seed=seed, options=options or {})
    out = {"obs": [obs], "rew": [], "x": [info["true_state"]], "info": []}
    for a in actions:
        obs, r, term, trunc, inf = env.step([a])
        out["obs"].append(obs); out["rew"].append(r); out["x"].append(inf["true_state"]); out["info"].append(inf)
        if term or trunc:
            break
    return out
