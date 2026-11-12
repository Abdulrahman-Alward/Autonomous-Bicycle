"""Controller interface shared by the classical baselines and (in Phase 2) RL policies.

A controller is built from DESIGN information only (nominal parameters, control
period, nominal delay, observation layout). At run time it receives nothing but
the observation vector, i.e. the same measured, noisy, delayed information an RL
policy gets. It never sees the simulator's true state, the episode's sampled
parameters, sensor biases or disturbances.
"""
from __future__ import annotations

import numpy as np


class Controller:
    name = "controller"

    def reset(self):
        """Called at the start of every episode (stateless controllers need nothing)."""

    def act(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class ZeroController(Controller):
    """Always commands zero: the uncontrolled reference."""
    name = "zero"

    def act(self, obs):
        return np.zeros(1, dtype=np.float32)


class ObsLayout:
    """Design-time description of the observation vector of an environment."""

    def __init__(self, env):
        self.theta_scale = env.theta_max
        self.theta_dot_scale = env.theta_dot_scale
        self.omega_scale = env.omega_scale
        self.has_encoder = env.has_encoder
        self.H = env.H
        self.hist0 = 3 if env.has_encoder else 2   # index of a_{k-1}

    def unpack(self, obs):
        th = float(obs[0]) * self.theta_scale
        thd = float(obs[1]) * self.theta_dot_scale
        w = float(obs[2]) * self.omega_scale if self.has_encoder else None
        return th, thd, w, [float(v) for v in obs[self.hist0:self.hist0 + self.H]]
