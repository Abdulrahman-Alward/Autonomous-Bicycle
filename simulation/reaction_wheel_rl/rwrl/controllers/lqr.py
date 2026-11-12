"""Discrete-time LQR designed on the NOMINAL linearised model, with delay compensation.

Design state  xi_k = [theta, theta_dot, omega, a_{k-1}, ..., a_{k-d}]   (d = nominal delay)
Plant         z_{k+1} = Ad z_k + Bd a_{k-d}    (ZOH discretisation of rwp.linearize)
Control       a_k = clip(-K xi_k, -1, 1)       (same action units and limits as the RL policy)

The previous actions come from the observation (the policy's own past outputs),
so the controller needs no hidden information. Coulomb friction is left out of
the design model (its smoothed slope at rest is a numerical artefact, see rwp).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from .._rwp import rwp
from .base import Controller, ObsLayout


def design(p, mode, dt, delay, u_scale, q_theta_deg=1.0, q_theta_dot=1.0, q_omega=100.0, r=1.0):
    """Return (K, Ad_aug, Bd_aug). Q weights are 1/scale^2; R = r (action units, limit 1)."""
    A, B = rwp.linearize(p, mode, include_coulomb=False)
    B = B * u_scale                                   # per unit action
    M = expm(np.block([[A, B], [np.zeros((1, 4))]]) * dt)
    Ad, Bd = M[:3, :3], M[:3, 3:]
    n = 3 + delay
    Aa, Ba = np.zeros((n, n)), np.zeros((n, 1))
    Aa[:3, :3] = Ad
    if delay == 0:
        Ba[:3] = Bd
    else:
        Aa[:3, n - 1:n] = Bd                          # a_{k-d} acts now
        Ba[3, 0] = 1.0                                # a_k enters the history
        for j in range(1, delay):
            Aa[3 + j, 3 + j - 1] = 1.0                # shift history
    Q = np.zeros((n, n))
    Q[:3, :3] = np.diag([1 / math.radians(q_theta_deg) ** 2, 1 / q_theta_dot ** 2, 1 / q_omega ** 2])
    R = np.array([[r]])
    P = solve_discrete_are(Aa, Ba, Q, R)
    K = np.linalg.solve(R + Ba.T @ P @ Ba, Ba.T @ P @ Aa)
    return K, Aa, Ba


class LQRController(Controller):
    name = "lqr"

    def __init__(self, env, design_delay=None, **weights):
        if not env.has_encoder:
            raise ValueError("this LQR needs the wheel-speed measurement (sensors.wheel_speed_sensor = true)")
        self.layout = ObsLayout(env)
        self.delay = env.cfg["actuator"]["delay_steps"] if design_delay is None else design_delay
        if self.delay > self.layout.H:
            raise ValueError("design delay exceeds the action history in the observation")
        self.weights = weights
        self.K, self.Aa, self.Ba = design(env.nominal, env.mode, env.dt, self.delay, env.u_scale, **weights)

    @property
    def closed_loop_radius(self):
        return float(np.max(np.abs(np.linalg.eigvals(self.Aa - self.Ba @ self.K))))

    def act(self, obs):
        th, thd, w, hist = self.layout.unpack(obs)
        xi = np.array([th, thd, w] + hist[:self.delay])
        return np.array([np.clip(-(self.K @ xi)[0], -1.0, 1.0)], dtype=np.float32)
