"""Reward variants of the reward-ablation experiment (configs/reward_ablation.toml) as config overrides."""
from __future__ import annotations

import tomllib

from .config import CONFIG_DIR

ABLATION = CONFIG_DIR / "reward_ablation.toml"


def reward_overrides(variant: str | None) -> dict:
    """{'reward': {...}} for variant A, B or C ({} for None)."""
    if not variant:
        return {}
    with open(ABLATION, "rb") as fh:
        variants = tomllib.load(fh)["variants"]
    if variant not in variants:
        raise ValueError(f"unknown reward variant {variant!r}; choose from {sorted(variants)}")
    return {"reward": dict(variants[variant]["reward"])}
