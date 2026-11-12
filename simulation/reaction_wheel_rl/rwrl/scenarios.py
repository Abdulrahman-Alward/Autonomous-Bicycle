"""Fixed-seed evaluation scenarios (identical for every controller).

Seeds: every evaluation episode uses a seed >= EVAL_SEED_BASE. Phase 2 RL
training must use seeds below EVAL_SEED_BASE so that evaluation parameter
samples, noise sequences and pushes are never seen in training.

Each scenario is (description, config overrides, list of episodes, horizon in s);
an episode is (seed, reset options, label). Explicit options override the
environment's random draws, so a scenario controls exactly what varies.
"""
from __future__ import annotations

import math

from .config import clean_overrides

EVAL_SEED_BASE = 1_000_000
DEG = math.pi / 180


def _clean_with_sensors():
    """No randomisation/deadband/pushes, but the default sensor model (noise, bias, encoder)."""
    o = clean_overrides()
    del o["sensors"]
    return o


def _merge(a, b):
    out = {k: dict(v) for k, v in a.items()}
    for k, v in b.items():
        out.setdefault(k, {}).update(v)
    return out


def build(quick=False):
    """name -> dict(description, overrides, episodes, horizon_s). quick=True: fewer episodes (smoke runs)."""
    n = (lambda full, small: small if quick else full)  # noqa: E731
    S = {}

    S["E1_initial_lean"] = dict(
        description="Initial lean 0.5-6.0 deg from rest; clean sensors, nominal parameters, 1-step delay",
        overrides=clean_overrides(), horizon_s=10.0,
        episodes=[(EVAL_SEED_BASE + 100 + i, {"theta0": d * DEG}, {"theta0_deg": d})
                  for i, d in enumerate([0.5 * k for k in range(1, 13)])])

    S["E2_sensor_noise"] = dict(
        description="Default IMU noise, random IMU bias (+-1 deg), 1000-CPR encoder; nominal parameters",
        overrides=_clean_with_sensors(), horizon_s=10.0,
        episodes=[(EVAL_SEED_BASE + 200 + 10 * j + i, {"theta0": s * d * DEG}, {"theta0_deg": s * d})
                  for j in range(n(30, 3)) for i, (d, s) in enumerate([(1, 1), (3, -1), (5, 1)])])

    S["E3_imu_bias"] = dict(
        description="Fixed IMU bias -3..+3 deg, 30 s, default noise; nominal parameters",
        overrides=_clean_with_sensors(), horizon_s=30.0,
        episodes=[(EVAL_SEED_BASE + 300 + i, {"theta0": 1 * DEG, "theta_bias": b * DEG}, {"theta_bias_deg": b})
                  for i, b in enumerate([0.5 * k for k in range(-6, 7)])])

    S["E4_delay"] = dict(
        description="Actual delay 0-3 steps (controllers designed for 1); default sensors; nominal parameters",
        overrides=_clean_with_sensors(), horizon_s=10.0,
        episodes=[(EVAL_SEED_BASE + 400 + 100 * d + 10 * j + i, {"theta0": th * DEG, "delay": d},
                   {"delay_steps": d, "theta0_deg": th})
                  for d in range(4) for j in range(n(10, 2)) for i, th in enumerate([2, 4])])

    S["E5_motor_saturation"] = dict(
        description="Driver current limit scaled 0.5-1.5x; 4 deg start (saturates the motor); clean sensors",
        overrides=clean_overrides(), horizon_s=10.0,
        episodes=[(EVAL_SEED_BASE + 500 + i, {"theta0": 4 * DEG, "param_overrides": {"I_max_scale": s}},
                   {"I_max_scale": s}) for i, s in enumerate([0.5, 0.75, 1.0, 1.25, 1.5])])

    S["E6_param_uncertainty"] = dict(
        description="Full default randomisation: parameters +-20 %, friction 0-2x, CoM +-2 mm, deadband, "
                    "sensors; 3 deg start, no pushes",
        overrides={"disturbance": {"push_prob": 0.0}}, horizon_s=10.0,
        episodes=[(EVAL_SEED_BASE + 600 + i, {"theta0": (3 if i % 2 else -3) * DEG}, {"index": i})
                  for i in range(n(200, 10))])

    S["E7_out_of_distribution"] = dict(
        description="Beyond training ranges: parameters +-35 %, friction 0-3x, 2-step delay, 2x noise, "
                    "bias +-2 deg, deadband up to 10 %; 3 deg start",
        overrides={"randomize": {"scale": 0.35, "friction_range": [0.0, 3.0]},
                   "sensors": {"theta_noise_deg": 0.4, "theta_bias_max_deg": 2.0, "gyro_noise": 0.04},
                   "actuator": {"deadband_max": 0.10}, "disturbance": {"push_prob": 0.0}},
        horizon_s=10.0,
        episodes=[(EVAL_SEED_BASE + 700 + i, {"theta0": (3 if i % 2 else -3) * DEG, "delay": 2}, {"index": i})
                  for i in range(n(100, 6))])

    S["E8_push"] = dict(
        description="Body push 0-12 mN m s (both directions) at t = 2 s from upright; default sensors",
        overrides=_clean_with_sensors(), horizon_s=6.0,
        episodes=[(EVAL_SEED_BASE + 800 + i, {"theta0": 0.0, "push": (2.0, s * J / 1000)},
                   {"impulse_mNms": s * J}) for i, (J, s) in enumerate((J, s) for J in range(0, 13) for s in (1, -1))])

    S["E9_long_run_energy"] = dict(
        description="30 s with full default randomisation and pushes: wheel-speed drift and energy",
        overrides={}, horizon_s=30.0,
        episodes=[(EVAL_SEED_BASE + 900 + i, {"theta0": 1 * DEG}, {"index": i}) for i in range(n(30, 3))])
    return S


def resolve_options(options, nominal):
    """Turn scenario-only keys (I_max_scale) into environment reset options."""
    o = dict(options)
    po = dict(o.pop("param_overrides", {}))
    if "I_max_scale" in po:
        po["I_max"] = nominal.I_max * po.pop("I_max_scale")
    if po:
        o["param_overrides"] = po
    return o
