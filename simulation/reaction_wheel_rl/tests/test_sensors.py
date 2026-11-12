"""Sensor model: bias, noise level, encoder quantisation."""
import math

import numpy as np
import pytest

import rwrl
from rwrl.config import load_config
from rwrl.sensors import Sensors


def test_encoder_quantisation_and_resolution():
    cfg = load_config(overrides={"sensors": {"theta_noise_deg": 0.0, "gyro_noise": 0.0, "encoder_cpr": 1000}})
    s = Sensors(cfg, gear_ratio=1.0, dt=0.01)
    s.reset(np.random.default_rng(0), [0, 0, 0, 0], theta_bias=0.0, gyro_bias=0.0)
    w_true = 37.3
    phi, meas = 0.0, []
    for _ in range(200):
        phi += w_true * 0.01
        meas.append(s.measure([0, 0, phi, w_true])[2])
    assert s.omega_resolution == pytest.approx(2 * math.pi / (1000 * 0.01))
    assert max(abs(m - w_true) for m in meas) <= s.omega_resolution + 1e-9
    assert np.mean(meas) == pytest.approx(w_true, abs=0.01 * w_true)   # unbiased on average
    assert len(set(np.round(np.array(meas) / s.omega_resolution, 6))) <= 2   # quantised to resolution steps


def test_bias_and_noise_statistics():
    cfg = load_config(overrides={"sensors": {"encoder_cpr": 0}})
    s = Sensors(cfg, 1.0, 0.01)
    s.reset(np.random.default_rng(1), [0, 0, 0, 0], theta_bias=math.radians(1.0), gyro_bias=0.0)
    th = np.array([s.measure([0.0, 0.0, 0.0, 0.0])[0] for _ in range(20000)])
    sigma = math.radians(cfg["sensors"]["theta_noise_deg"])
    assert np.mean(th) == pytest.approx(math.radians(1.0), abs=4 * sigma / math.sqrt(th.size))
    assert np.std(th) == pytest.approx(math.radians(cfg["sensors"]["theta_noise_deg"]), rel=0.03)


def test_episode_bias_within_configured_range():
    e = rwrl.ReactionWheelBalanceEnv()
    lim = math.radians(e.cfg["sensors"]["theta_bias_max_deg"])
    for seed in range(50):
        e.reset(seed=seed)
        assert abs(e.episode["theta_bias"]) <= lim
