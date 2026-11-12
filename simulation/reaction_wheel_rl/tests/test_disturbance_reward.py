"""Push impulses conserve the momentum balance; reward cannot favour falling, wheel spin-up or chattering."""
import math

import numpy as np
import pytest

import rwrl
from rwrl.env import apply_impulse
from rwrl.reward import Reward
from conftest import rollout


def test_impulse_adds_exactly_J_to_angular_momentum(clean_env):
    p = clean_env.nominal
    x = np.array([0.01, 0.2, 0.0, 15.0])
    J = 0.004
    y = apply_impulse(x, p, J)
    H = lambda s: p.a * s[1] + p.b * s[3]  # noqa: E731
    assert H(y) - H(x) == pytest.approx(J, rel=1e-12)
    assert y[0] == x[0] and y[2] == x[2]            # positions unchanged by an impulse


def test_push_happens_at_the_scheduled_step(clean_env):
    out = rollout(clean_env, [0.0] * 30, 0, {"theta0": 0.0, "push": (0.2, 0.003)})
    pushes = [k for k, i in enumerate(out["info"]) if i["push"]]
    assert pushes == [20]


def test_reward_properties():
    cfg = rwrl.load_config()
    R = Reward(cfg, omega_nl=420.0)
    x0 = np.zeros(4)
    assert R(x0, 0.0, 0.0, False) == pytest.approx(1.0)
    assert R(x0, 0.0, 0.0, True) == 0.0
    rng = np.random.default_rng(0)
    for _ in range(2000):   # every surviving step is worth at least `alive`, falling is worth 0
        x = rng.normal(size=4) * [0.3, 5, 1, 500]
        r = R(x, rng.uniform(-1, 1), rng.uniform(-1, 1), False)
        assert cfg["reward"]["alive"] <= r <= 1.0
    # monotone: more lean, more wheel speed, more action change -> less reward
    assert R([0.02, 0, 0, 0], 0, 0, False) > R([0.05, 0, 0, 0], 0, 0, False)
    assert R([0, 0, 0, 50], 0, 0, False) > R([0, 0, 0, 300], 0, 0, False)
    assert R(x0, 0.2, 0.2, False) > R(x0, 0.2, -0.8, False)


def test_falling_early_never_beats_surviving(clean_env):
    """Return after surviving k steps is at least alive * k, while termination stops all reward."""
    out = rollout(clean_env, [0.0] * 500, 0, {"theta0": 0.05})
    assert out["rew"][-1] == 0.0
    alive = clean_env.cfg["reward"]["alive"]
    assert all(r >= alive for r in out["rew"][:-1])
