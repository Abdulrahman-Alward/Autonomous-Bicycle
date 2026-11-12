"""LQR / PD baselines: design, observation-only interface, closed-loop behaviour on the nonlinear env."""
import inspect
import math

import numpy as np
import pytest

import rwrl
from rwrl.controllers import LQRController, PDController
from rwrl.evaluate import max_recoverable, run_episode
from rwrl.feasibility import bang_bang_bound
from conftest import DEG


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_lqr_design_is_stable(clean_env, delay):
    c = LQRController(clean_env, design_delay=delay)
    assert c.closed_loop_radius < 1.0
    assert c.K.shape == (1, 3 + delay)


def test_controllers_use_observation_only(clean_env):
    for c in (LQRController(clean_env), PDController(clean_env)):
        assert list(inspect.signature(c.act).parameters) == ["obs"]
        held = [type(v).__name__ for v in vars(c).values()]
        assert not {"ReactionWheelBalanceEnv", "StepSimulator", "Params"} & set(held)


def test_lqr_balances_and_settles_nominal(clean_env):
    r = run_episode(clean_env, LQRController(clean_env), 0, {"theta0": 3 * DEG, "episode_steps": 1000})
    m = r.metrics
    assert m["success"] and m["settle_time"] is not None and m["settle_time"] < 3.0
    assert abs(r.theta[-1]) < 0.1 * DEG and m["final_omega"] < 5.0


def test_lqr_balances_with_noise_bias_and_randomisation(env):
    c = LQRController(env)
    ok = [run_episode(env, c, 2000 + s, {"theta0": 2 * DEG, "episode_steps": 1000}).metrics["success"]
          for s in range(10)]
    assert all(ok)


def test_imu_bias_lqr_wheel_speed_levels_off_pd_runs_away():
    """IMU bias: LQR settles at a constant wheel-speed offset; PD (no wheel feedback) spins up until it falls."""
    e = rwrl.ReactionWheelBalanceEnv(overrides={"randomize": {"params": False, "y_c_max": 0.0},
                                                "disturbance": {"push_prob": 0.0}})
    opts = {"theta0": 1 * DEG, "theta_bias": 1.5 * DEG, "episode_steps": 3000}
    lqr = run_episode(e, LQRController(e), 3, opts)
    assert lqr.metrics["success"]
    w20, w30 = lqr.omega[int(20 / e.dt)], lqr.omega[-1]
    assert abs(w30 - w20) < 0.05 * abs(w30)          # levelled off
    assert abs(w30) < 0.6 * e.nominal.omega_nl       # inside the wheel-speed range
    pd = run_episode(e, PDController(e), 3, opts)
    assert not pd.metrics["success"] and pd.metrics["peak_omega"] > abs(w30)


def test_lqr_reaches_bang_bang_reference_clean(clean_env):
    """Illustrative finding: on clean measurements the saturated LQR recovers almost the bang-bang reference."""
    got = max_recoverable(clean_env, LQRController(clean_env), options={"delay": 1})
    ref = math.degrees(bang_bang_bound(clean_env.nominal, "voltage", 0.0, clean_env.dt))
    assert 0.95 * ref <= got <= ref + 0.05
