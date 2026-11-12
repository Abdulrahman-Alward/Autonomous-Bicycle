"""Delay FIFO, deadband, lag and action limits."""
import math

import pytest

from rwrl.actuator import Actuator
from conftest import rollout


@pytest.mark.parametrize("d", [0, 1, 2, 3])
def test_delay_fifo(d):
    act = Actuator(0.01)
    act.reset(delay=d, deadband=0.0, lag_tau=0.0)
    seq = [0.1 * k for k in range(1, 9)]
    applied = [act.apply(a) for a in seq]
    assert applied == [0.0] * d + seq[:len(seq) - d]


@pytest.mark.parametrize("d", [0, 1, 2])
def test_env_applies_action_after_delay(clean_env, d):
    acts = [0.3, -0.2, 0.5, 0.1, -0.4, 0.0]
    out = rollout(clean_env, acts, 0, {"theta0": 0.0, "delay": d})
    applied = [i["applied"] for i in out["info"]]
    assert applied == pytest.approx([0.0] * d + acts[:len(acts) - d])


def test_clip_deadband_and_lag():
    act = Actuator(0.01)
    act.reset(delay=0, deadband=0.05, lag_tau=0.0)
    assert act.apply(3.0) == pytest.approx(0.95)       # clipped to 1, then deadband
    assert act.apply(0.03) == 0.0
    assert act.apply(-0.5) == pytest.approx(-0.45)
    act.reset(delay=0, deadband=0.0, lag_tau=0.02)
    y = [act.apply(1.0) for _ in range(200)]
    assert y[0] == pytest.approx(1 - math.exp(-0.5)) and y[-1] == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError):
        act.apply(float("nan"))


def test_env_rejects_non_finite_action(env):
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step([float("nan")])
