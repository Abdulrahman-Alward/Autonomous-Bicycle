"""PPO v2.2-S: re-selection among the existing v2.2 checkpoints (configs/ppo22s.toml). SIMULATION ONLY, no training.

Separate package so the frozen v2.2 (ppo22/) and t1 (sensor_timing/) code stays unchanged; it reuses their functions.
"""
