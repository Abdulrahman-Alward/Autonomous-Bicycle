"""Training/selection environment of PPO v2.2: the v2 environment seen through the measured IMU sample timing.

RandomLatencyImuEnv extends the frozen t1 model (sensor_timing.model.ImuTimingEnv, unchanged) with a per-episode
extra delivery latency ~ U(0, extra_latency_max_s), drawn from its own stream derived from the episode entropy (so
it does not depend on the actions and does not shift the sensor-clock or noise streams).
SensorAwareGymEnv is the gymnasium.Env that Stable-Baselines3 trains on.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from rwrl.env import ReactionWheelBalanceEnv
from sensor_timing.model import ImuTimingEnv

LATENCY_STREAM_TAG = 0x1A7E


class RandomLatencyImuEnv(ImuTimingEnv):
    """timing: {"odr_hz": [lo, hi], "extra_latency_max_s": float, "quantise": bool}.
    Reset option "imu_extra_s" fixes the latency (tests only)."""

    def __init__(self, env, timing: dict):
        super().__init__(env, {"enabled": True, "odr_hz": timing["odr_hz"], "extra_latency_s": 0.0,
                               "quantise": timing["quantise"]})
        self.extra_max = float(timing["extra_latency_max_s"])
        if self.extra_max < 0:
            raise ValueError("extra_latency_max_s must be >= 0")

    def reset(self, *, seed=None, options=None):
        o = dict(options or {})
        fixed = o.pop("imu_extra_s", None)
        inner_reset = self.env.reset

        def reset_then_draw(**kw):          # the latency must be known before the parent builds the first frame
            obs, info = inner_reset(**kw)
            rng = np.random.default_rng(np.random.SeedSequence([int(info["episode"]["entropy"]), LATENCY_STREAM_TAG]))
            draw = rng.uniform(0.0, self.extra_max) if self.extra_max > 0 else 0.0
            self.extra = float(fixed) if fixed is not None else float(draw)
            return obs, info

        self.env.reset = reset_then_draw
        try:
            obs, info = super().reset(seed=seed, options=o)
        finally:
            del self.env.reset              # back to the class method
        info["imu_timing"] = {**info["imu_timing"], "extra_latency_s": self.extra}
        return obs, info


class SensorAwareGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict, timing: dict):
        self.inner = ReactionWheelBalanceEnv(config=config)
        self.timed = RandomLatencyImuEnv(self.inner, timing)
        self.observation_space = self.inner.observation_space
        self.action_space = self.inner.action_space

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.timed.reset(seed=seed, options=options)

    def step(self, action):
        return self.timed.step(action)


def make_env(config: dict, timing: dict) -> SensorAwareGymEnv:
    return SensorAwareGymEnv(config, timing)
