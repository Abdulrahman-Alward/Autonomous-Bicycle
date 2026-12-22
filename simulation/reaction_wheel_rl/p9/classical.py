"""Classical comparison controllers for P9 (#66): LQR and LQG without a wheel-speed sensor, and PD.

#66 asks for a comparison of the PPO controller with LQR and LQG. The project's existing LQR/LQG
(rwrl/controllers/lqr.py, filtered.py) need a wheel encoder, which P9 does not have. These versions use only what
P9 measures (lean from the BNO055, its gyro rate) and the commands the controller itself sent, exactly the
information P9-fit v0 receives. The design reuses rwrl.controllers.lqr.design unchanged.

Design model   rwp.linearize(p, "voltage") about the upright equilibrium, ZOH-discretised at the control period,
               state z = [theta, theta_dot, omega], input = duty acting after `delay` steps.
Control        a_k = clip(-K [z_hat_k, a_{k-1}, ..., a_{k-d}], -1, 1)   (delay-aware discrete LQR, rwrl design)
P9LQR          z_hat = [measured theta, measured theta_dot, omega_hat]; omega_hat is PREDICTED by the design model
               from the measured lean/rate and the sent commands (open-loop wheel predictor; stable because the
               voltage-mode wheel pole is stable). No sensor noise model.
P9LQG          z_hat from a steady-state Kalman filter on the same model, measuring theta and theta_dot only
               (C = [I2 0]); measurement noise from the configured sensor sigmas, process noise an input-equivalent
               disturbance of std `process_std` (duty units). IMU/gyro lag and zero bias are not modelled.
P9PD           a = clip(sign (kp theta + kd theta_dot), -1, 1): the controller of p9_balance.py (kp, kd in duty per
               rad and duty per rad/s), for reference.

Every controller acts on the P9Env observation only (no simulator truth), through the rwrl Controller interface,
so rwrl.evaluate.run_episode / metrics apply unchanged. Weights are DESIGN choices to be tuned on validation seeds
of the model being evaluated (see p9/compare66.py); nothing here is fitted to hardware.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from rwrl._rwp import rwp
from rwrl.controllers.base import Controller
from rwrl.controllers.lqr import design


def discrete_model(p, mode, dt, u_scale=1.0):
    """(Ad, Bd) of the 3-state linear model, ZOH at dt, input in action units."""
    A, B = rwp.linearize(p, mode, include_coulomb=False)
    B = B * u_scale
    M = expm(np.block([[A, B], [np.zeros((1, 4))]]) * dt)
    return M[:3, :3], M[:3, 3:]


class _P9Linear(Controller):
    """Shared parts: observation unpacking (P9 layout: theta, theta_dot, last H commands), model, LQR gain."""

    def __init__(self, env, design_delay=1, params=None, q_theta_deg=1.0, q_theta_dot=1.0, q_omega=100.0, r=1.0):
        E = getattr(env, "unwrapped", env)
        if E.has_encoder:
            raise ValueError("P9 controllers are for the configuration WITHOUT a wheel-speed sensor")
        self.theta_scale, self.theta_dot_scale, self.H = E.theta_max, E.theta_dot_scale, E.H
        self.delay = int(design_delay)
        if not 0 <= self.delay <= self.H - 1:
            raise ValueError(f"design_delay must be in [0, {self.H - 1}] (the estimator needs a_(k-1-delay) from the "
                             f"{self.H}-command history)")
        self.p = params if params is not None else E.nominal
        self.dt, self.mode = E.dt, E.mode
        self.weights = {"q_theta_deg": q_theta_deg, "q_theta_dot": q_theta_dot, "q_omega": q_omega, "r": r}
        self.K, self.Aa, self.Ba = design(self.p, self.mode, self.dt, self.delay, E.u_scale, **self.weights)
        self.Ad, self.Bd = discrete_model(self.p, self.mode, self.dt, E.u_scale)
        self.z = None

    def reset(self):
        self.z = None

    @property
    def closed_loop_radius(self):
        """Spectral radius of the nominal closed loop with full state (< 1: stable design)."""
        return float(np.max(np.abs(np.linalg.eigvals(self.Aa - self.Ba @ self.K))))

    def _unpack(self, obs):
        th = float(obs[0]) * self.theta_scale
        thd = float(obs[1]) * self.theta_dot_scale
        return th, thd, [float(v) for v in obs[2:2 + self.H]]

    def _estimate(self, th, thd, hist):
        raise NotImplementedError

    def act(self, obs):
        th, thd, hist = self._unpack(obs)
        self.z = self._estimate(th, thd, hist)
        xi = np.r_[self.z, hist[:self.delay]]
        return np.array([np.clip(-(self.K @ xi)[0], -1.0, 1.0)], dtype=np.float32)


class P9LQR(_P9Linear):
    name = "p9_lqr"

    def _estimate(self, th, thd, hist):
        if self.z is None:
            return np.array([th, thd, 0.0])                # wheel at rest at the start of a trial
        zp = self.Ad @ self.z + self.Bd[:, 0] * hist[self.delay]   # a_(k-1-d) drove the last step
        return np.array([th, thd, zp[2]])


class P9LQG(_P9Linear):
    name = "p9_lqg"

    def __init__(self, env, design_delay=1, params=None, process_std=0.05, theta_noise_deg=None, gyro_noise=None,
                 **weights):
        super().__init__(env, design_delay, params, **weights)
        E = getattr(env, "unwrapped", env)
        s = E.cfg["sensors"]
        sn = math.radians(s["theta_noise_deg"] if theta_noise_deg is None else theta_noise_deg)
        gn = s["gyro_noise"] if gyro_noise is None else gyro_noise
        if not (sn > 0 and gn > 0 and process_std > 0):
            raise ValueError("noise levels must be positive")
        self.C = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        Rv = np.diag([sn ** 2, gn ** 2])
        Qw = process_std ** 2 * (self.Bd @ self.Bd.T) + 1e-12 * np.eye(3)
        P = solve_discrete_are(self.Ad.T, self.C.T, Qw, Rv)          # predicted covariance
        self.L = P @ self.C.T @ np.linalg.inv(self.C @ P @ self.C.T + Rv)
        self.process_std = float(process_std)

    @property
    def estimator_radius(self):
        """Spectral radius of the estimator error dynamics (< 1: stable)."""
        return float(np.max(np.abs(np.linalg.eigvals((np.eye(3) - self.L @ self.C) @ self.Ad))))

    def _estimate(self, th, thd, hist):
        y = np.array([th, thd])
        if self.z is None:
            return np.array([th, thd, 0.0])
        zp = self.Ad @ self.z + self.Bd[:, 0] * hist[self.delay]
        return zp + self.L @ (y - self.C @ zp)


class P9PD(Controller):
    name = "p9_pd"

    def __init__(self, env, kp, kd, sign=1.0):
        E = getattr(env, "unwrapped", env)
        self.theta_scale, self.theta_dot_scale = E.theta_max, E.theta_dot_scale
        self.kp, self.kd, self.sign = float(kp), float(kd), float(sign)

    def act(self, obs):
        th = float(obs[0]) * self.theta_scale
        thd = float(obs[1]) * self.theta_dot_scale
        # P9 convention (#84): positive lean -> positive command. rwp: positive duty pushes the body toward -theta,
        # so the corrective sign in the simulator is the same (+lean -> +duty).
        return np.array([np.clip(self.sign * (self.kp * th + self.kd * thd), -1.0, 1.0)], dtype=np.float32)


class ActorController(Controller):
    """A P9 PPO actor (exported .npz, 5 or 6 inputs) behind the Controller interface. Deterministic (mean)."""

    def __init__(self, path, name=None):
        from . import pi_module
        self.actor = pi_module("p9_core").Actor(str(path))
        self.obs_version = self.actor.obs_version
        self.name = name or f"ppo_{self.obs_version}"

    def act(self, obs):
        return np.array([self.actor(obs)], dtype=np.float32)
