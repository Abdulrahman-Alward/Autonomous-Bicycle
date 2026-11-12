"""Regression tests for the two verified bugs found in the post-pilot review (kept separate from reward changes).

1. Learning-rate schedule: SB3 overshoots total_timesteps to the end of the last rollout, so the
   final update ran with progress_remaining < 0 and a NEGATIVE learning rate (pilot final.zip: -7.2e-6).
2. First observation after reset: the encoder estimate reported omega_m = 0 whatever the initial
   wheel speed was.
"""
import math

import numpy as np
import pytest
from stable_baselines3 import PPO

import rwrl
from rwrl.config import load_config
from rwrl.rl.train import linear_schedule, load_train_config, train
from rwrl.sensors import Sensors


# ---------------------------------------------------------------- 1. learning rate
def test_linear_schedule_never_negative():
    s = linear_schedule(3e-4)
    assert s(1.0) == pytest.approx(3e-4) and s(0.5) == pytest.approx(1.5e-4) and s(0.0) == 0.0
    for p in (-1e-9, -0.024, -0.5, -1.0):          # SB3 passes progress_remaining < 0 after overshooting
        assert s(p) == 0.0


def test_learning_rate_nonnegative_through_final_update(tmp_path):
    """A tiny run whose budget is NOT a multiple of the rollout size, so the last update overshoots."""
    tc = load_train_config()
    tc["env"]["overrides"] = {"sim": {"episode_steps": 50}}
    tc["ppo"].update(n_envs=2, vec_env="dummy", n_steps=64, batch_size=64, n_epochs=1)
    tc["training"].update(checkpoint_every=10_000)
    tc["validation"].update(every=10_000, episodes=1, workers=1)
    meta = train(0, 200, tmp_path / "seed_0", tc, "lr")          # rollouts of 128 -> runs to 256
    assert meta["timesteps_done"] == 256 > meta["timesteps_requested"]
    lrs = [lr for _, lr in meta["lr_history"]]
    assert len(lrs) == 2                                         # one entry per update, including the final one
    assert all(lr >= 0.0 for lr in lrs) and meta["min_optimizer_lr"] >= 0.0
    assert lrs[-1] == 0.0                                        # the overshooting update is a no-op, not ascent
    final = PPO.load(tmp_path / "seed_0" / "final.zip", device="cpu")
    assert final.policy.optimizer.param_groups[0]["lr"] >= 0.0


# ---------------------------------------------------------------- 2. first wheel-speed observation
@pytest.mark.parametrize("omega0", [-5.0, -2.3, 0.0, 1.7, 5.0, 37.0])
def test_first_encoder_estimate_reports_initial_speed(omega0):
    cfg = load_config(overrides={"sensors": {"theta_noise_deg": 0.0, "gyro_noise": 0.0}})
    s = Sensors(cfg, gear_ratio=1.0, dt=0.01)
    x0 = [0.0, 0.0, 0.0, omega0]
    s.reset(np.random.default_rng(0), x0, theta_bias=0.0, gyro_bias=0.0)
    assert abs(s.measure(x0)[2] - omega0) <= s.omega_resolution + 1e-12


def test_first_observation_in_env_contains_initial_wheel_speed():
    env = rwrl.ReactionWheelBalanceEnv()
    res = env.sensors.omega_resolution
    seen_nonzero = 0
    for seed in range(20):
        obs, info = env.reset(seed=seed)
        w0 = info["true_state"][3]
        w_meas = float(obs[2]) * env.omega_scale
        assert abs(w_meas - w0) <= res + 1e-6, (seed, w0, w_meas)
        seen_nonzero += abs(w_meas) > 0
    assert seen_nonzero >= 15            # before the fix this was always 0


def test_encoder_estimate_after_first_step_unchanged():
    """The fix only sets the previous count; later estimates are still count differences over one period."""
    cfg = load_config(overrides={"sensors": {"theta_noise_deg": 0.0, "gyro_noise": 0.0}})
    s = Sensors(cfg, gear_ratio=1.0, dt=0.01)
    w = 12.0
    s.reset(np.random.default_rng(0), [0, 0, 0, w], theta_bias=0.0, gyro_bias=0.0)
    s.measure([0, 0, 0, w])
    phi = w * 0.01
    expected = (s.counts(phi) - s.counts(0.0)) * 2 * math.pi / (s.cpr * 0.01)
    assert s.measure([0, 0, phi, w])[2] == pytest.approx(expected)
