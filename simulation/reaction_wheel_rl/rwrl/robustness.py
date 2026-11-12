"""Robustness and generalisation diagnostics (separate from the frozen E1-E9 suite).

DIAGNOSTIC ONLY: never used for training, tuning or checkpoint selection. Seeds start at
ROBUST_SEED_BASE = 2,000,000, so they are disjoint from training (< 900,000), validation
(900,000-900,199) and E1-E9 (1,000,100-1,000,929). Each scenario has its own block of seeds.

Two groups:
* R*: long-horizon runs (60 s and 120 s) on the training distribution (with pushes), to check
  that wheel speed stays bounded and nothing slowly degrades.
* G*: one factor at a time pushed beyond the training range, on top of the default
  randomisation (no pushes unless the factor is the push itself). G0 is the in-distribution reference.

Structure matches rwrl.scenarios.build(): name -> dict(description, overrides, episodes, horizon_s),
an episode is (seed, reset options, label). ALL VALUES ARE ILLUSTRATIVE.
"""
from __future__ import annotations

ROBUST_SEED_BASE = 2_000_000
NO_PUSH = {"disturbance": {"push_prob": 0.0}}


def _block(k, n, horizon_s, description, overrides, options=None, label=None):
    return dict(description=description, overrides=overrides, horizon_s=horizon_s,
                episodes=[(ROBUST_SEED_BASE + 1000 * k + i, dict(options or {}), {"index": i, **(label or {})})
                          for i in range(n)])


def build(quick=False):
    n = (lambda full: max(2, full // 10) if quick else full)  # noqa: E731
    S = {}
    S["R1_long_60s"] = _block(0, n(50), 60.0, "60 s, training distribution with pushes (wheel speed must stay bounded)", {})
    S["R2_long_120s"] = _block(1, n(30), 120.0, "120 s, training distribution with pushes", {})
    S["G0_reference"] = _block(2, n(50), 10.0, "In-distribution reference: default randomisation, no pushes", NO_PUSH)
    k = 3
    factors = [
        ("G1_params_30pct", 10.0, "Physical parameters +-30 % (training +-20 %)", {"randomize": {"scale": 0.30}}),
        ("G1_params_40pct", 10.0, "Physical parameters +-40 %", {"randomize": {"scale": 0.40}}),
        ("G2_friction_3x", 10.0, "Friction 0-3x nominal (training 0-2x)", {"randomize": {"friction_range": [0.0, 3.0]}}),
        ("G2_friction_4x", 10.0, "Friction 0-4x nominal", {"randomize": {"friction_range": [0.0, 4.0]}}),
        ("G3_com_3mm", 30.0, "CoM offset up to 3 mm (training 2 mm), 30 s", {"randomize": {"y_c_max": 0.003}}),
        ("G3_com_4mm", 30.0, "CoM offset up to 4 mm, 30 s", {"randomize": {"y_c_max": 0.004}}),
        ("G4_noise_2x", 10.0, "IMU and gyro noise 2x", {"sensors": {"theta_noise_deg": 0.4, "gyro_noise": 0.04}}),
        ("G4_noise_4x", 10.0, "IMU and gyro noise 4x", {"sensors": {"theta_noise_deg": 0.8, "gyro_noise": 0.08}}),
        ("G5_bias_2deg", 30.0, "IMU bias up to 2 deg (training 1 deg), 30 s", {"sensors": {"theta_bias_max_deg": 2.0}}),
        ("G5_bias_3deg", 30.0, "IMU bias up to 3 deg, 30 s", {"sensors": {"theta_bias_max_deg": 3.0}}),
    ]
    for name, T, desc, ov in factors:
        S[name] = _block(k, n(50), T, desc, {**NO_PUSH, **ov})
        k += 1
    for d in (2, 3):
        S[f"G6_delay_{d}steps"] = _block(k, n(50), 10.0, f"Command delay {d} steps (training 1)", NO_PUSH,
                                         {"delay": d}, {"delay_steps": d})
        k += 1
    for J in (9, 12):
        S[f"G7_push_{J}mNms"] = _block(k, n(50), 10.0, f"One push of 0-{J} mN m s at 0.5-4 s in every episode (training: "
                                       "0-6, half the episodes)",
                                       {"disturbance": {"push_prob": 1.0, "push_max": J / 1000}})
        k += 1
    return S
