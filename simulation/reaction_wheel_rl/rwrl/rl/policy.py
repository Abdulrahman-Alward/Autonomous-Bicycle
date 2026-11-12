"""RL policies behind the same controller interface as the classical baselines: act(obs) -> float32[1]."""
from __future__ import annotations

import numpy as np

from ..controllers.base import Controller
from .export import extract_actor, forward, load_npz


class PolicyController(Controller):
    """A trained SB3 model, deterministic (Gaussian mean, clipped by SB3 to the action bounds)."""

    def __init__(self, model, name="ppo"):
        self.model, self.name = model, name

    def act(self, obs):
        a, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        return np.asarray(a, dtype=np.float32).reshape(1)

    @classmethod
    def load(cls, path, name="ppo"):
        from stable_baselines3 import PPO
        return cls(PPO.load(path, device="cpu"), name)


class NumpyPolicy(Controller):
    """The exported actor run with numpy only (what an embedded target would run)."""

    def __init__(self, actor: dict, name="ppo_numpy"):
        self.actor, self.name = actor, name

    @classmethod
    def from_model(cls, model, name="ppo_numpy"):
        return cls(extract_actor(model), name)

    @classmethod
    def load(cls, npz_path, name="ppo_numpy"):
        return cls(load_npz(npz_path), name)

    def act(self, obs):
        return forward(self.actor, obs)[0].astype(np.float32)
