"""PD on lean angle and lean rate only (no wheel-speed feedback, no delay compensation).

Gains default to the theta and theta_dot gains of the nominal LQR, so the
comparison isolates the effect of leaving out wheel-speed feedback: the
wheel speed is then uncontrolled and drifts (e.g. under IMU bias).
"""
from __future__ import annotations

import numpy as np

from .base import Controller, ObsLayout
from .lqr import design


class PDController(Controller):
    name = "pd"

    def __init__(self, env, kp=None, kd=None):
        self.layout = ObsLayout(env)
        if kp is None or kd is None:
            K, _, _ = design(env.nominal, env.mode, env.dt, env.cfg["actuator"]["delay_steps"], env.u_scale)
            kp = K[0, 0] if kp is None else kp
            kd = K[0, 1] if kd is None else kd
        self.kp, self.kd = float(kp), float(kd)

    def act(self, obs):
        th, thd, _, _ = self.layout.unpack(obs)
        return np.array([np.clip(-(self.kp * th + self.kd * thd), -1.0, 1.0)], dtype=np.float32)
