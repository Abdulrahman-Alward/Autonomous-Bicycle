"""Environment configuration: TOML file -> nested dict with validation and overrides."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
DEFAULT = CONFIG_DIR / "env_default.toml"
SECTIONS = ("meta", "sim", "init", "sensors", "actuator", "randomize", "disturbance", "reward", "observation")


def _merge(base: dict, over: dict, path="") -> dict:
    for k, v in over.items():
        if k not in base:
            raise KeyError(f"unknown config key {path}{k}")
        if isinstance(v, dict):
            _merge(base[k], v, f"{path}{k}.")
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load a config (default: configs/env_default.toml) and apply nested overrides."""
    with open(Path(path) if path else DEFAULT, "rb") as fh:
        cfg = tomllib.load(fh)
    missing = set(SECTIONS) - set(cfg)
    if missing:
        raise ValueError(f"config is missing sections {sorted(missing)}")
    cfg = _merge(copy.deepcopy(cfg), overrides or {})
    validate(cfg)
    return cfg


def override(cfg: dict, overrides: dict) -> dict:
    """Copy of cfg with nested overrides applied (unknown keys are an error)."""
    out = _merge(copy.deepcopy(cfg), overrides)
    validate(out)
    return out


def validate(cfg: dict) -> None:
    s, a, o = cfg["sim"], cfg["actuator"], cfg["observation"]
    if s["mode"] not in ("voltage", "torque"):
        raise ValueError("sim.mode must be 'voltage' or 'torque'")
    if s["dt"] <= 0 or s["episode_steps"] < 1:
        raise ValueError("sim.dt must be > 0 and sim.episode_steps >= 1")
    if not 0 <= a["delay_steps"] <= a["delay_steps_max"]:
        raise ValueError("need 0 <= actuator.delay_steps <= actuator.delay_steps_max")
    if a["delay_steps_max"] > o["action_history"]:
        raise ValueError("observation.action_history must cover actuator.delay_steps_max "
                         "(otherwise the observation is not Markov)")
    if not 0 <= a["deadband_max"] < 1:
        raise ValueError("actuator.deadband_max must be in [0, 1)")
    r = cfg["reward"]
    if not 0 < r["alive"] <= 1:
        raise ValueError("reward.alive must be in (0, 1]")
    lo, hi = cfg["randomize"]["friction_range"]
    if not 0 <= lo <= hi:
        raise ValueError("randomize.friction_range must satisfy 0 <= lo <= hi")
    if not 0 <= cfg["randomize"]["scale"] < 1 or not 0 <= cfg["randomize"]["supply_scale"] < 1:
        raise ValueError("randomize scales must be in [0, 1)")


def clean_overrides() -> dict:
    """Overrides that remove noise, bias, quantisation, deadband, randomisation and pushes."""
    return {
        "sensors": {"theta_noise_deg": 0.0, "theta_bias_max_deg": 0.0, "gyro_noise": 0.0, "gyro_bias_max": 0.0,
                    "encoder_cpr": 0, "wheel_speed_noise": 0.0},
        "actuator": {"deadband_max": 0.0, "lag_tau_max": 0.0},
        "randomize": {"params": False, "y_c_max": 0.0},
        "disturbance": {"push_prob": 0.0},
        "init": {"theta_dot0_max": 0.0, "omega0_max": 0.0},
    }
