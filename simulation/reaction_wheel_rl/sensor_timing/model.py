"""Asynchronous IMU sample timing on top of the unchanged training environment (SIMULATION ONLY).

The training environment measures lean and lean rate exactly at every control instant t_k = k * dt, so every
observation is a new measurement with zero age. The BNO055 bench tests over UART (Test U4, 17 Nov 2026) showed
something different:

* the sensor publishes a new frame on its OWN clock, measured at about 99.26 Hz (datasheet: 100 Hz +-1 %), not
  in step with the Pi's 100 Hz requests;
* a request therefore returns the latest published frame, whose age at the request is anywhere between 0 and one
  sensor period, slowly sweeping through that range (the "beat");
* when the sensor is slower than the control loop, a request now and then finds no new frame and returns the
  previous one again: an identical repeat (about 0.74 % of samples at 99.26 Hz; 0.81 % observed under motion);
* Euler angle and gyro come from the same 12-byte frame and showed no relative lag (best fit at 0 samples);
* values are integers with 16 LSB per degree or degree/s;
* busy replies (0xEE 0x07) and slow reads only delay the delivery; with the retry every slot still got a frame.

ImuTimingEnv reproduces this: sensor frames at times phase + j / f_s with f_s drawn per episode, each frame holds
the true lean and lean rate at its own time (cubic Hermite interpolation of the lean between control instants,
linear for the rate), plus the episode's bias, its OWN noise draw (so a repeated frame is bit-identical) and the
1/16 quantisation. The observation at t_k uses the latest frame published at or before t_k - extra_latency_s.
Everything else (wheel speed, action history, dynamics, reward, termination) is the unchanged environment.

What it does NOT model (unknown without the prototype): the absolute delay of the sensor's fusion output against
the true motion, vibration, temperature, mounting and calibration offsets, and the gyro/Euler gain difference
seen on the bench. The sensor noise is the environment's illustrative noise, which is larger than the bench noise.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from rwrl.env import apply_impulse

NOISE_STREAM_TAG = 0xB0055      # separates the per-frame noise stream from the environment's own streams
LSB_PER_UNIT = 16.0             # BNO055: 16 LSB per degree and per degree/s
TIME_EPS = 1e-9                 # s; a frame published exactly at the request time counts as available


def hermite(ta, xa, tb, xb, t):
    """(theta, theta_dot) at time t in [ta, tb] from the states xa, xb = (theta, theta_dot, ...)."""
    h = tb - ta
    u = (t - ta) / h
    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
    th = h00 * xa[0] + h10 * h * xa[1] + h01 * xb[0] + h11 * h * xb[1]
    thd = xa[1] + u * (xb[1] - xa[1])
    return th, thd


def quantise(v):
    return round(v * LSB_PER_UNIT) / LSB_PER_UNIT


class ImuTimingEnv:
    """Wraps a ReactionWheelBalanceEnv; replaces only the lean and lean-rate entries of the observation.

    timing: {"enabled": bool, "odr_hz": [lo, hi], "extra_latency_s": float, "quantise": bool}
    reset options (removed before the inner reset): "imu_odr_hz" and "imu_phase_s" fix the draws (tests only).
    Attribute access falls through to the inner environment (dt, theta_max, episode, nominal, p, ...).
    """

    def __init__(self, env, timing: dict):
        s = env.cfg["sensors"]
        if float(s.get("imu_lag_tau_max", 0.0)) or float(s.get("gyro_lag_tau_max", 0.0)):
            raise ValueError("the timing model replaces the IMU signals; the optional IMU/gyro lag filter must be off")
        self.env = env
        self.enabled = bool(timing["enabled"])
        self.odr = tuple(float(v) for v in timing.get("odr_hz", (100.0, 100.0)))
        self.extra = float(timing.get("extra_latency_s", 0.0))
        self.quant = bool(timing.get("quantise", False))
        if self.enabled and not (0 < self.odr[0] <= self.odr[1]) or self.extra < 0:
            raise ValueError("invalid timing settings")
        self.th_sigma = math.radians(s["theta_noise_deg"])
        self.g_sigma = float(s["gyro_noise"])

    def __getattr__(self, name):
        return getattr(self.env, name)

    # -------------------------------------------------------------- frames
    def _noise(self, j):
        while self._next_j <= j:                      # draws in tick order only: independent of the actions
            self._noise_cache[self._next_j] = self.rng.standard_normal(2)
            self._next_j += 1
        return self._noise_cache[j]

    def _state_at(self, t):
        if t <= 0.0 or not self.segments:
            x0 = self.x0
            return x0[0] + x0[1] * min(t, 0.0), x0[1]
        for ta, xa, tb, xb in reversed(self.segments):
            if ta - TIME_EPS <= t <= tb + TIME_EPS:
                return hermite(ta, xa, tb, xb, min(max(t, ta), tb))
        raise RuntimeError(f"frame time {t:.6f} s is older than the kept history")

    def _frame(self, j):
        if j in self._frames:
            return self._frames[j]
        t = self.phase + j * self.Ts
        th, thd = self._state_at(t)
        n = self._noise(j)
        st = self.env.sensors.state
        thm = th + st.theta_bias + self.th_sigma * n[0]
        thdm = thd + st.gyro_bias + self.g_sigma * n[1]
        if self.quant:
            thm = math.radians(quantise(math.degrees(thm)))
            thdm = math.radians(quantise(math.degrees(thdm)))
        self._frames = {k: v for k, v in self._frames.items() if k >= j - 4}
        self._noise_cache = {k: v for k, v in self._noise_cache.items() if k >= j - 4}
        self._frames[j] = (thm, thdm)
        return self._frames[j]

    def _apply(self, obs, t_now):
        j = math.floor((t_now - self.extra - self.phase + TIME_EPS) / self.Ts)
        thm, thdm = self._frame(j)
        e = self.env
        o = np.array(obs, dtype=np.float32, copy=True)
        o[0] = thm / e.theta_max
        o[1] = thdm / e.theta_dot_scale
        o = np.clip(o, -e.obs_clip, e.obs_clip).astype(np.float32)
        self.stats["requests"] += 1
        self.stats["repeats"] += int(self.last_j is not None and j == self.last_j)
        self.stats["skipped"] += int(self.last_j is not None and j > self.last_j + 1)
        age = t_now - (self.phase + j * self.Ts)
        self.stats["age_sum"] += age
        self.stats["age_max"] = max(self.stats["age_max"], age)
        self.last_j = j
        return o

    # -------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        o = dict(options or {})
        odr_fixed, phase_fixed = o.pop("imu_odr_hz", None), o.pop("imu_phase_s", None)
        obs, info = self.env.reset(seed=seed, options=o)
        self.stats = {"requests": 0, "repeats": 0, "skipped": 0, "age_sum": 0.0, "age_max": 0.0}
        if not self.enabled:
            return obs, info
        ent = int(info["episode"]["entropy"])
        self.rng = np.random.default_rng(np.random.SeedSequence([ent, NOISE_STREAM_TAG]))
        f = self.rng.uniform(*self.odr)               # always drawn, then optionally overridden (stable streams)
        ph = self.rng.uniform(0.0, 1.0)
        self.f = float(odr_fixed) if odr_fixed is not None else f
        self.Ts = 1.0 / self.f
        self.phase = float(phase_fixed) if phase_fixed is not None else ph * self.Ts
        self.x0 = np.array(info["true_state"], dtype=float)
        self.segments = deque(maxlen=4)
        self._frames, self._noise_cache, self.last_j = {}, {}, None
        self._next_j = math.floor((-self.extra - self.Ts - self.phase) / self.Ts) - 1
        self.t_now, self.x_prev = 0.0, self.x0.copy()
        info = dict(info, imu_timing={"odr_hz": self.f, "phase_s": self.phase})
        return self._apply(obs, 0.0), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if not self.enabled:
            return obs, r, term, trunc, info
        xa = self.x_prev
        if info.get("push", 0.0):
            xa = apply_impulse(xa, self.env.p, info["push"])       # the impulse acts at the start of the step
        t_b = self.t_now + self.env.dt
        x_b = np.array(info["true_state"], dtype=float)
        self.segments.append((self.t_now, np.array(xa, dtype=float), t_b, x_b))
        self.t_now, self.x_prev = t_b, x_b
        return self._apply(obs, t_b), r, term, trunc, info

    def timing_summary(self) -> dict:
        s = self.stats
        n = max(s["requests"], 1)
        return {"requests": s["requests"], "repeat_share": s["repeats"] / n, "skipped_share": s["skipped"] / n,
                "mean_age_ms": 1e3 * s["age_sum"] / n, "max_age_ms": 1e3 * s["age_max"]}
