"""Low-pass LQR and LQG: stable, observation-only, reproducible, and they reduce noise-driven chattering."""
import inspect

import numpy as np
import pytest

import rwrl
from rwrl.controllers import LQGController, LowPassLQR, LQRController
from rwrl.evaluate import run_episode
from rwrl.tuned import tuned_lqr_weights
from conftest import DEG


@pytest.fixture
def noisy_nominal():
    return rwrl.ReactionWheelBalanceEnv(overrides={"randomize": {"params": False, "y_c_max": 0.0},
                                                   "disturbance": {"push_prob": 0.0}})


def test_lowpass_with_zero_tau_equals_lqr(noisy_nominal):
    w = tuned_lqr_weights()
    o = {"theta0": 2 * DEG, "episode_steps": 300}
    a = run_episode(noisy_nominal, LQRController(noisy_nominal, **w), 5, o)
    b = run_episode(noisy_nominal, LowPassLQR(noisy_nominal, tau_f=0.0, **w), 5, o)
    assert np.array_equal(a.action, b.action)


@pytest.mark.parametrize("make", [lambda e, w: LowPassLQR(e, tau_f=0.02, **w),
                                  lambda e, w: LQGController(e, process_std=0.05, **w)])
def test_filtered_balance_and_reduce_chattering(noisy_nominal, make):
    w = tuned_lqr_weights()
    o = {"theta0": 2 * DEG, "episode_steps": 1000}
    base = [run_episode(noisy_nominal, LQRController(noisy_nominal, **w), s, o) for s in range(5)]
    filt = [run_episode(noisy_nominal, make(noisy_nominal, w), s, o) for s in range(5)]
    assert all(r.metrics["success"] for r in filt)
    tv_b = np.mean([r.metrics["total_variation_per_s"] for r in base])
    tv_f = np.mean([r.metrics["total_variation_per_s"] for r in filt])
    assert tv_f < 0.8 * tv_b


def test_lqg_estimator_stable_and_reset_clears_state(noisy_nominal):
    c = LQGController(noisy_nominal, **tuned_lqr_weights())
    assert c.estimator_radius < 1.0
    o = {"theta0": 2 * DEG, "episode_steps": 200}
    r1 = run_episode(noisy_nominal, c, 9, o)
    r2 = run_episode(noisy_nominal, c, 9, o)
    assert np.array_equal(r1.action, r2.action)


def test_filtered_controllers_use_observation_only(noisy_nominal):
    for c in (LowPassLQR(noisy_nominal), LQGController(noisy_nominal)):
        assert list(inspect.signature(c.act).parameters) == ["obs"]
        held = {type(v).__name__ for v in vars(c).values()}
        assert not {"ReactionWheelBalanceEnv", "StepSimulator", "Params"} & held
