"""P9 simulation environment = the unchanged rwrl environment + the P9 observation and extra disturbances.

P9Env wraps rwrl.env.ReactionWheelBalanceEnv (configured from configs/train_p9_fit*.toml) and adds:
* obs "v0": the environment's own 5 inputs (exactly what P9-fit v0 was trained on), or
  obs "v1": those 5 plus w_hat, the command-filter wheel-speed estimate defined in p9/pi/p9_core.py;
* extra body pushes (external angular impulses, N m s) on top of the environment's single optional push:
  random ones (Poisson rate, uniform magnitude) for training, or a fixed list passed in reset options
  ({"pushes": [(t_s, J), ...]}) for evaluation. They use rwrl.env.apply_impulse, the same model as the built-in push.
No rwrl/rwp source file is modified.
"""
from __future__ import annotations

import copy
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import RL_DIR, pi_module

core = pi_module("p9_core")

P9_DEFAULTS = {"obs": "v0", "push_rate_hz": 0.0, "push_max": 0.0, "push_window": [1.0, 1e9],
               "max_duty": 1.0}


def train_config(path):
    from rwrl.rl.train import load_train_config
    return load_train_config(path)


def env_and_p9_config(tc):
    """(rwrl env config, p9 settings) from a training config dict ([p9] section optional)."""
    from rwrl.rl.train import env_config
    p9 = dict(P9_DEFAULTS)
    p9.update(tc.get("p9", {}))
    unknown = set(p9) - set(P9_DEFAULTS) - {"init", "wheel_tau_s", "notes"}
    if unknown:
        raise KeyError(f"unknown [p9] keys {sorted(unknown)}")
    if p9.get("wheel_tau_s", core.WHEEL_TAU_S) != core.WHEEL_TAU_S:
        raise ValueError("wheel_tau_s is fixed by p9_core.WHEEL_TAU_S (part of the v1 observation definition)")
    if p9["obs"] not in ("v0", "v1"):
        raise ValueError("[p9] obs must be 'v0' or 'v1'")
    return env_config(tc), p9


class P9Env(gym.Wrapper):
    def __init__(self, cfg: dict, p9: dict | None = None):
        from rwrl.env import ReactionWheelBalanceEnv
        super().__init__(ReactionWheelBalanceEnv(config=copy.deepcopy(cfg)))
        self.p9 = dict(P9_DEFAULTS, **(p9 or {}))
        self.v1 = self.p9["obs"] == "v1"
        base = self.env.observation_space
        if base.shape[0] != 2 + core.HISTORY or self.env.has_encoder:
            raise ValueError("P9Env needs the P9 configuration: no wheel-speed sensor and a 3-command history")
        n = base.shape[0] + int(self.v1)
        clip = self.env.obs_clip
        self.observation_space = spaces.Box(-clip, clip, (n,), dtype=np.float32)
        self.action_space = self.env.action_space
        self.est = core.WheelSpeedEstimate(core.WHEEL_TAU_S, self.env.dt)
        self.pushes = []

    # -------------------------------------------------------------------------------------------
    def _aug(self, obs):
        if not self.v1:
            return obs
        return np.clip(np.append(obs, np.float32(self.est.value)), -self.env.obs_clip, self.env.obs_clip).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        opts = dict(options or {})
        fixed = opts.pop("pushes", None)
        obs, info = self.env.reset(seed=seed, options=opts)
        self.est.reset(0.0)
        dt, T = self.env.dt, self.env.episode["episode_steps"] * self.env.dt
        if fixed is not None:
            pushes = [(float(t), float(J)) for t, J in fixed]
        else:
            rng = np.random.default_rng(np.random.SeedSequence(self.env.episode["entropy"]).spawn(4)[3])
            pushes, rate = [], float(self.p9["push_rate_hz"])
            lo, hi = self.p9["push_window"]
            t = 0.0
            while rate > 0:
                t += rng.exponential(1.0 / rate)
                if t >= min(T, hi):
                    break
                if t >= lo:
                    pushes.append((t, float(rng.uniform(-1, 1) * self.p9["push_max"])))
        self.pushes = sorted((int(round(t / dt)), J) for t, J in pushes)
        self.push_log = []
        info = dict(info, w_hat=self.est.value, pushes=list(self.pushes))
        return self._aug(obs), info

    def step(self, action):
        from rwrl.env import apply_impulse
        a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        md = float(self.p9["max_duty"])
        a = max(-md, min(md, a))
        J = 0.0
        while self.pushes and self.pushes[0][0] == self.env.k:
            J += self.pushes.pop(0)[1]
        if J:
            self.env.x = apply_impulse(self.env.x, self.env.p, J)
            self.push_log.append((self.env.k * self.env.dt, J))
        obs, r, te, tr, info = self.env.step([a])
        self.est.update(a)
        info = dict(info, w_hat=self.est.value, extra_push=J)
        return self._aug(obs), r, te, tr, info


def make_env(cfg, p9):
    """Picklable factory for SubprocVecEnv."""
    return P9Env(cfg, p9)


def default_config_path(name="train_p9_fit.toml"):
    return RL_DIR / "configs" / name


def nominal_tau_m(params) -> float:
    """Mechanical time constant of the wheel in voltage mode (body held): (I_w + N^2 I_m) R / (K_t N)^2."""
    return (params.I_w + params.N ** 2 * params.I_m) * params.R / (params.K_t * params.N) ** 2


def impulse_to_rate(params, J) -> float:
    """Body angular-rate change [rad/s] caused by an impulse J [N m s] (rwrl.env.apply_impulse)."""
    return params.c * J / params.det


def rate_to_impulse(params, dtheta_dot) -> float:
    return dtheta_dot * params.det / params.c


DEG = math.pi / 180.0
