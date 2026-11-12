"""Sensor model: IMU tilt estimate, gyro, and motor encoder (all values illustrative).

Noise is drawn from its own random stream with a fixed number of draws per
step, so the noise sequence of an episode depends only on its seed and never
on the controller's actions. Different controllers evaluated with the same
seed therefore see identical sensor noise.

Optional IMU / gyro lag (#78, ILLUSTRATIVE, OFF by default): a first-order low-pass filter on the
measured tilt and tilt rate, with a time constant drawn per episode from U(0, imu_lag_tau_max) and
U(0, gyro_lag_tau_max). It stands in for the lag of a real tilt filter (complementary/Kalman), which
acts like extra delay. With both maxima at 0 (the default) the sensor model is exactly as before and
no extra random numbers are drawn. Real values come from IMU timing measurements (#69, #87).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SensorState:
    theta_bias: float     # rad
    gyro_bias: float      # rad/s
    last_count: int       # encoder count at the previous sample


class Sensors:
    def __init__(self, cfg: dict, gear_ratio: float, dt: float):
        s = cfg["sensors"]
        self.theta_sigma = math.radians(s["theta_noise_deg"])
        self.theta_bias_max = math.radians(s["theta_bias_max_deg"])
        self.gyro_sigma = s["gyro_noise"]
        self.gyro_bias_max = s["gyro_bias_max"]
        self.cpr = int(s["encoder_cpr"])
        self.w_sigma = s["wheel_speed_noise"]
        self.has_encoder = bool(s["wheel_speed_sensor"])
        # .get: configs saved before #78 (e.g. run.json of older runs) have no lag keys -> lag off
        self.imu_lag_max = float(s.get("imu_lag_tau_max", 0.0))
        self.gyro_lag_max = float(s.get("gyro_lag_tau_max", 0.0))
        self.N, self.dt = gear_ratio, dt
        self.state = SensorState(0.0, 0.0, 0)
        self.imu_tau = self.gyro_tau = 0.0

    def counts(self, phi):
        """Encoder counts on the motor shaft (motor angle = N * phi)."""
        return math.floor(self.N * phi * self.cpr / (2 * math.pi))

    def reset(self, rng: np.random.Generator, x0, theta_bias=None, gyro_bias=None):
        """Start an episode in state x0. The wheel is taken to have been turning at its
        initial speed x0[3] for the previous control period, so the first encoder
        estimate reports that speed (previously it always reported 0, whatever x0[3])."""
        self.rng = rng
        tb = rng.uniform(-1, 1) * self.theta_bias_max
        gb = rng.uniform(-1, 1) * self.gyro_bias_max
        self.state = SensorState(tb if theta_bias is None else theta_bias,
                                 gb if gyro_bias is None else gyro_bias,
                                 self.counts(x0[2] - x0[3] * self.dt) if self.cpr else 0)
        # optional lag: extra draws ONLY when enabled, so disabled configs keep their exact noise sequence
        self.imu_tau = rng.uniform(0.0, self.imu_lag_max) if self.imu_lag_max > 0 else 0.0
        self.gyro_tau = rng.uniform(0.0, self.gyro_lag_max) if self.gyro_lag_max > 0 else 0.0
        self.th_f = self.thd_f = None

    def measure(self, x, omega_avg=None):
        """(theta_m, theta_dot_m, omega_m) from the true state x = [theta, theta_dot, phi, omega].

        omega_avg: true average wheel speed over the last control period (used
        when the encoder is ideal); with an encoder the speed comes from counts.
        """
        n = self.rng.standard_normal(3)     # always three draws: action-independent stream
        th = x[0] + self.state.theta_bias + self.theta_sigma * n[0]
        thd = x[1] + self.state.gyro_bias + self.gyro_sigma * n[1]
        if self.cpr:
            c = self.counts(x[2])
            w = (c - self.state.last_count) * 2 * math.pi / (self.cpr * self.N * self.dt)
            self.state.last_count = c
        else:
            w = x[3] if omega_avg is None else omega_avg
        w += self.w_sigma * n[2]
        if self.imu_tau > 0:
            self.th_f = th if self.th_f is None else self.th_f + (th - self.th_f) * (1 - math.exp(-self.dt / self.imu_tau))
            th = self.th_f
        if self.gyro_tau > 0:
            self.thd_f = thd if self.thd_f is None else self.thd_f + (thd - self.thd_f) * (1 - math.exp(-self.dt / self.gyro_tau))
            thd = self.thd_f
        return th, thd, w

    @property
    def omega_resolution(self):
        """Speed resolution of the count-difference estimate, rad/s (0 = ideal)."""
        return 2 * math.pi / (self.cpr * self.N * self.dt) if self.cpr else 0.0
