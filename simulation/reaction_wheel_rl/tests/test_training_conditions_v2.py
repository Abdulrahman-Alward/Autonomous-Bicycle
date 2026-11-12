"""Training conditions v2 (#78): delay randomisation, 3-command history, actuator lag, optional IMU lag,
oscillation-sensitive metrics - and the original (v1) configuration staying exactly as it was."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import rwrl
from rwrl.compare import (band_share, dominant_freq, high_freq_share, max_window_fraction,
                          provisional_chatter_trip_time, reversals_per_s, strong_reversals_per_s)
from rwrl.rl.train import env_config, load_train_config
from rwrl.sensors import Sensors

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "configs" / "train_ppo_v2.toml"
DT = 0.01


def v2_env():
    return rwrl.ReactionWheelBalanceEnv(config=env_config(load_train_config(V2)))


# ---------------------------------------------------------------- v2 configuration
def test_v2_randomises_delay_over_1_to_3_steps():
    env = v2_env()
    delays = [env.reset(seed=s)[1]["episode"]["delay"] for s in range(300)]
    assert set(delays) == {1, 2, 3}
    assert min(np.bincount(delays)[1:]) > 60                   # roughly uniform (300 episodes)


def test_v2_observation_holds_three_commands_and_matches_pending():
    env = v2_env()
    assert env.observation_space.shape == (6,) and env.H == 3
    obs, info = env.reset(seed=4, options={"delay": 3})
    for a in (0.3, -0.2, 0.1, 0.4):
        obs, *_ = env.step([a])
    assert np.allclose(obs[3:], [0.4, 0.1, -0.2], atol=1e-6)     # the last 3 commands, newest first
    assert env.actuator.pending == pytest.approx([-0.2, 0.1, 0.4])  # exactly the 3 commands still in flight


def test_v2_actuator_lag_illustrative_range():
    env = v2_env()
    lags = [env.reset(seed=s)[1]["episode"]["lag_tau"] for s in range(100)]
    assert 0.0 <= min(lags) and max(lags) <= 0.005 and np.std(lags) > 0


def test_v2_keeps_reward_ppo_and_seeds_of_v1():
    v1, v2 = load_train_config(), load_train_config(V2)
    for sec in ("ppo", "training", "validation"):
        assert v1[sec] == v2[sec]
    c1, c2 = env_config(v1), env_config(v2)
    assert c2["reward"] == {**c1["reward"], "reference": "equilibrium"}      # reward B, otherwise unchanged
    assert c2["randomize"] == c1["randomize"] and c2["disturbance"] == c1["disturbance"] and c2["sim"] == c1["sim"]
    assert "measured_inputs" in v2 and v2["meta"]["status"] == "illustrative"


def test_v1_configuration_unchanged():
    tc = load_train_config()
    c = env_config(tc)
    assert c["actuator"]["delay_steps_max"] == 1 and c["observation"]["action_history"] == 2
    assert c["actuator"]["lag_tau_max"] == 0.0 and c["sensors"]["imu_lag_tau_max"] == 0.0
    assert rwrl.ReactionWheelBalanceEnv(config=c).observation_space.shape == (5,)


def test_saved_v1_run_configs_still_load():
    """run.json of earlier runs has no IMU-lag keys; it must still build the same 5-input environment."""
    run = ROOT / "runs" / "ppo" / "main_rewardB" / "seed_0" / "run.json"
    if not run.exists():
        pytest.skip("main_rewardB run not present")
    cfg = json.loads(run.read_text())["env_config"]
    assert "imu_lag_tau_max" not in cfg["sensors"]
    env = rwrl.ReactionWheelBalanceEnv(config=cfg)
    assert env.observation_space.shape == (5,) and env.sensors.imu_tau == 0.0


# ---------------------------------------------------------------- optional IMU / gyro lag
def test_imu_lag_off_by_default_draws_nothing_extra():
    cfg = rwrl.load_config()
    a, b = Sensors(cfg, 1.0, DT), Sensors(cfg, 1.0, DT)
    ra, rb = np.random.default_rng(1), np.random.default_rng(1)
    a.reset(ra, [0, 0, 0, 0]); b.reset(rb, [0, 0, 0, 0])
    assert a.imu_tau == 0 and a.gyro_tau == 0
    assert ra.uniform() == rb.uniform()                          # same stream position: no extra draws


def test_imu_lag_filters_a_step_like_a_first_order_lag():
    cfg = rwrl.load_config(overrides={"sensors": {"theta_noise_deg": 0.0, "theta_bias_max_deg": 0.0, "gyro_noise": 0.0,
                                                  "gyro_bias_max": 0.0, "imu_lag_tau_max": 0.02}})
    s = Sensors(cfg, 1.0, DT)
    s.reset(np.random.default_rng(3), [0, 0, 0, 0])
    tau = s.imu_tau
    assert 0 < tau <= 0.02
    s.measure([0.0, 0, 0, 0])
    out = [s.measure([0.1, 0, 0, 0])[0] for _ in range(3)]
    k = 1 - math.exp(-DT / tau)
    assert out[0] == pytest.approx(0.1 * k) and out[2] == pytest.approx(0.1 * (1 - (1 - k) ** 3))


# ---------------------------------------------------------------- oscillation-sensitive metrics
t = np.arange(1000) * DT
SQ5 = 0.9 * np.sign(np.sin(2 * np.pi * 5 * t + 0.1))           # 5 Hz bang-bang at +-0.9 (the #77 limit cycle)
SIN15 = 0.9 * np.sin(2 * np.pi * 15 * t)


def test_band_share_sees_5hz_but_not_15hz():
    assert band_share(SQ5, DT) > 0.6 and band_share(SIN15, DT) < 0.05
    assert high_freq_share(np.sin(2 * np.pi * 5 * t), DT) < 0.01          # why the old metric missed it
    assert band_share(np.full(1000, 0.3), DT) == 0.0


def test_dominant_frequency_and_reversals():
    assert dominant_freq(SQ5, DT) == pytest.approx(5.0, abs=0.2)
    assert reversals_per_s(SQ5, DT) == pytest.approx(10.0, abs=0.5)
    assert strong_reversals_per_s(SQ5, DT) == pytest.approx(10.0, abs=0.5)
    noise = 0.05 * np.random.default_rng(0).standard_normal(1000)          # small noise around zero
    assert reversals_per_s(noise, DT) > 20 and strong_reversals_per_s(noise, DT) == 0.0


def test_max_window_fraction():
    flags = np.zeros(500, bool)
    flags[100:160] = True
    assert max_window_fraction(flags, 100) == pytest.approx(0.6)
    assert max_window_fraction(flags[:50], 100) == 0.0


def test_provisional_chatter_diagnostic_is_separate_and_flags_the_limit_cycle():
    assert provisional_chatter_trip_time(SQ5, DT) == pytest.approx(1.0, abs=0.02)
    hold = np.r_[np.full(300, 0.9), np.full(700, -0.2)]                     # strong one-direction recovery
    assert provisional_chatter_trip_time(hold, DT) is None
    import inspect
    src = inspect.getsource(provisional_chatter_trip_time)
    assert "DIAGNOSTIC ONLY" in src and "not independently validated" in src.lower()


def test_episode_metrics_include_new_keys_and_keep_old_ones(clean_env):
    from rwrl.evaluate import run_episode
    from rwrl.registry import baseline_specs, make_controller
    lqr = make_controller(next(s for s in baseline_specs() if s[0] == "lqr_tuned"), clean_env)
    m = run_episode(clean_env, lqr, 0, {"theta0": 0.03}).metrics
    for k in ("action_hf_share", "total_variation_per_s", "saturated_frac", "energy_copper_J",
              "osc_band_share_2_8hz", "dominant_freq_hz", "reversals_per_s", "strong_reversals_per_s",
              "max_window_saturated_frac", "diag_provisional_chatter_trip_s"):
        assert k in m
    assert m["diag_provisional_chatter_trip_s"] is None                    # calm LQR episode: no trip


# ---------------------------------------------------------------- tiny v2 pipeline smoke test (temporary folder)
def test_v2_training_pipeline_smoke(tmp_path):
    """A few hundred PPO steps with the v2 conditions in a temporary folder (nothing is written to runs/):
    6-input policy, new validation columns, non-negative learning rate, and export parity for the 6-input actor."""
    import csv
    import sys
    from stable_baselines3 import PPO
    from rwrl.rl.train import train
    tc = load_train_config(V2)
    tc["env"]["overrides"] = {**tc["env"]["overrides"], "sim": {"episode_steps": 50}}
    tc["ppo"].update(n_envs=2, vec_env="dummy", n_steps=64, batch_size=64, n_epochs=1)
    tc["training"].update(checkpoint_every=10_000)
    tc["validation"].update(every=10_000, episodes=3, workers=1)
    meta = train(0, 128, tmp_path / "seed_0", tc, "v2_smoke")
    assert meta["env_config"]["observation"]["action_history"] == 3
    assert meta["env_config"]["actuator"]["delay_steps_max"] == 3 and meta["min_optimizer_lr"] >= 0
    model = PPO.load(tmp_path / "seed_0" / "final.zip", device="cpu")
    assert model.observation_space.shape == (6,)
    cols = next(csv.reader(open(tmp_path / "seed_0" / "validation.csv")))
    for c in ("mean_osc_band_share_2_8hz", "mean_strong_reversals_per_s", "mean_max_window_saturated_frac",
              "frac_chatter_diag_trips"):
        assert c in cols
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_policy import export
    rep, n, _ = export(tmp_path / "seed_0", "final")
    assert rep["ok"], rep
    assert n == 6 * 64 + 64 + 64 * 64 + 64 + 64 + 1                      # 6 inputs


def test_validation_env_cache_is_per_configuration():
    """Regression: validation used to cache ONE environment for the whole process, so validating a 6-input
    (v2) policy after a 5-input (v1) one in the same process crashed."""
    from rwrl.rl.validation import _worker_env
    e1 = _worker_env(env_config(load_train_config()))
    e2 = _worker_env(env_config(load_train_config(V2)))
    assert e1.observation_space.shape == (5,) and e2.observation_space.shape == (6,)
    assert _worker_env(env_config(load_train_config())) is e1
