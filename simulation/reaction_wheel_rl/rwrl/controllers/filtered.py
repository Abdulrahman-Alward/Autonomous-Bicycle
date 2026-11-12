"""Filtered LQR baselines: separate "the network learned better control" from "the network filters noise".

LowPassLQR  the tuned LQR acting on first-order low-pass filtered theta, theta_dot, omega
            (time constant tau_f). Simple, but the filter lag is not in the design model.
LQGController  the tuned LQR acting on a steady-state Kalman estimate of [theta, theta_dot, omega]
            from the nominal delay-aware model. Measurement noise comes from the configured sensor
            sigmas; process noise is an input-equivalent disturbance of std `process_std` (in action
            units), tuned on validation seeds. IMU bias is not estimated (it is not separable
            from a CoM offset with these measurements).

Both act on the observation only and keep internal state that reset() clears.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from .._rwp import rwp
from .base import Controller, ObsLayout
from .lqr import design


class LowPassLQR(Controller):
    name = "lqr_lowpass"

    def __init__(self, env, tau_f=0.01, **weights):
        if not env.has_encoder:
            raise ValueError("needs the wheel-speed measurement")
        self.layout = ObsLayout(env)
        self.delay = env.cfg["actuator"]["delay_steps"]
        self.K, _, _ = design(env.nominal, env.mode, env.dt, self.delay, env.u_scale, **weights)
        self.alpha = 1.0 - math.exp(-env.dt / tau_f) if tau_f > 0 else 1.0
        self.tau_f = tau_f
        self.z = None

    def reset(self):
        self.z = None

    def act(self, obs):
        th, thd, w, hist = self.layout.unpack(obs)
        y = np.array([th, thd, w])
        self.z = y if self.z is None else self.z + self.alpha * (y - self.z)
        xi = np.r_[self.z, hist[:self.delay]]
        return np.array([np.clip(-(self.K @ xi)[0], -1.0, 1.0)], dtype=np.float32)


def sensor_noise_cov(env):
    """Measurement noise covariance for [theta, theta_dot, omega] from the configured sensor model."""
    s = env.cfg["sensors"]
    res = env.sensors.omega_resolution
    var_w = res ** 2 / 6 + s["wheel_speed_noise"] ** 2      # count-difference error (triangular, width 2*res)
    return np.diag([math.radians(s["theta_noise_deg"]) ** 2, s["gyro_noise"] ** 2, max(var_w, 1e-6)])


class LQGController(Controller):
    name = "lqg"

    def __init__(self, env, process_std=0.05, **weights):
        if not env.has_encoder:
            raise ValueError("needs the wheel-speed measurement")
        self.layout = ObsLayout(env)
        self.delay = env.cfg["actuator"]["delay_steps"]
        if self.delay + 1 > self.layout.H:
            raise ValueError("LQG needs a_(k-1-delay) in the observation history (action_history >= delay + 1)")
        self.K, _, _ = design(env.nominal, env.mode, env.dt, self.delay, env.u_scale, **weights)
        A, B = rwp.linearize(env.nominal, env.mode, include_coulomb=False)
        B = B * env.u_scale
        M = expm(np.block([[A, B], [np.zeros((1, 4))]]) * env.dt)
        self.Ad, self.Bd = M[:3, :3], M[:3, 3:]
        Rv = sensor_noise_cov(env)
        Qw = process_std ** 2 * (self.Bd @ self.Bd.T) + 1e-12 * np.eye(3)
        P = solve_discrete_are(self.Ad.T, np.eye(3), Qw, Rv)          # predicted covariance
        self.L = P @ np.linalg.inv(P + Rv)                               # update gain (C = I)
        self.process_std = process_std
        self.zhat = None

    @property
    def estimator_radius(self):
        return float(np.max(np.abs(np.linalg.eigvals((np.eye(3) - self.L) @ self.Ad))))

    def reset(self):
        self.zhat = None

    def act(self, obs):
        th, thd, w, hist = self.layout.unpack(obs)
        y = np.array([th, thd, w])
        if self.zhat is None:
            self.zhat = y
        else:
            # predict with the command that acted during the last step: a_(k-1-d) = hist[d]
            pred = self.Ad @ self.zhat + self.Bd[:, 0] * hist[self.delay]
            self.zhat = pred + self.L @ (y - pred)
        xi = np.r_[self.zhat, hist[:self.delay]]
        return np.array([np.clip(-(self.K @ xi)[0], -1.0, 1.0)], dtype=np.float32)
