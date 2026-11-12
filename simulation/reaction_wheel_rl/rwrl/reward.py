"""Reward for the balancing task.

    r = alive + (1 - alive) * exp(-cost)   on every step that does not end in a fall
    r = 0                                  on the step that reaches the lean limit

    cost = ((theta - theta_ref) / theta_s)^2 + w_td (theta_dot / td_s)^2 + w_w (omega / omega_s)^2
           + w_u a^2 + w_du (a - a_prev)^2

Design properties (tested in tests/test_disturbance_reward.py and tests/test_reward_variants.py):
* Every surviving step earns at least `alive` > 0, and falling earns 0 and ends
  the episode, so ending early can never increase the return.
* The wheel-speed term grows with |omega|, so spinning the wheel up is never free.
* The action and action-change terms discourage large and chattering commands.
* The reward uses the TRUE state. This is allowed in simulation (the reward is
  never an input to the controller); observations are measured values.

Reward options (reward-ablation experiment, see configs/reward_ablation.toml). The
defaults reproduce the original pre-registered reward exactly:
* reward.reference = "vertical" (default): theta_ref = 0.
  reward.reference = "equilibrium": theta_ref = the episode's true balance point
  atan(y_c / h) (rwp.dynamics.equilibrium_angle). This uses SIMULATOR-ONLY
  information inside the reward; it is never part of the observation.
* reward.omega_scale = 0 (default): omega_s = nominal no-load speed omega_nl.
  reward.omega_scale > 0: omega_s = that value in rad/s.
"""
from __future__ import annotations

import math

REFERENCES = ("vertical", "equilibrium")


class Reward:
    def __init__(self, cfg: dict, omega_nl: float):
        r = cfg["reward"]
        self.alive = r["alive"]
        self.th_s = math.radians(r["theta_scale_deg"])
        self.w_td, self.td_s = r["w_theta_dot"], r["theta_dot_scale"]
        self.w_w, self.w_u, self.w_du = r["w_omega"], r["w_u"], r["w_du"]
        self.reference = r.get("reference", "vertical")
        if self.reference not in REFERENCES:
            raise ValueError(f"reward.reference must be one of {REFERENCES}")
        scale = r.get("omega_scale", 0.0)
        self.omega_nl = scale if scale > 0 else omega_nl     # wheel-speed normalisation omega_s
        self.theta_ref = 0.0

    def set_episode(self, params):
        """Called by the environment at reset with the episode's TRUE parameters."""
        if self.reference == "equilibrium":
            from ._rwp import rwp  # noqa: F401
            from rwp.dynamics import equilibrium_angle
            self.theta_ref = equilibrium_angle(params)
        else:
            self.theta_ref = 0.0

    def cost(self, x, a, a_prev):
        return (((x[0] - self.theta_ref) / self.th_s) ** 2 + self.w_td * (x[1] / self.td_s) ** 2
                + self.w_w * (x[3] / self.omega_nl) ** 2 + self.w_u * a * a + self.w_du * (a - a_prev) ** 2)

    def __call__(self, x, a, a_prev, terminated):
        if terminated:
            return 0.0
        return self.alive + (1 - self.alive) * math.exp(-self.cost(x, a, a_prev))
