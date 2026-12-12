"""Simulated stand-in for the real P9 behind the same I/O interface as p9_learn.HardwareIO (PC only, TEST ONLY).

The learner code that will run on the Pi (p9/pi/p9_learn.py) runs unchanged against this: the plant is the rwrl
environment with FIXED "truth" parameters (a hypothetical robot, not the real P9), its sensor model (noise, IMU/gyro
lag, delay, deadband) and a fixed operator zero error for the whole session, as on hardware where the zero is measured
once by hand. The clock is virtual (one control period per wait_until), so a 30-minute session runs in seconds.
"""
from __future__ import annotations

import math

import numpy as np

from .simenv import P9Env, env_and_p9_config, train_config, default_config_path


SEED_BASE = 7_000_000          # P9 robot-simulator episodes: 7,000,000 + seed * 10,000 + trial (registered P9 range)
_HELDOUT = None


def heldout_range():
    """The #80 held-out seed range from configs/compare_v80.toml; never simulated outside its authorised run."""
    global _HELDOUT
    if _HELDOUT is None:
        import tomllib
        from rwrl.config import CONFIG_DIR
        with open(CONFIG_DIR / "compare_v80.toml", "rb") as fh:
            lo, hi = tomllib.load(fh)["seeds"]["heldout_range"]
        _HELDOUT = (int(lo), int(hi))
    return _HELDOUT


def episode_seed(seed, k) -> int:
    """Episode seed of trial k of a SimIO with this seed. Fails closed instead of reaching another registered range.
    (Until 2026-12-12 this was seed * 100,003 + k, which put seeds 40-44 inside the #80 held-out range.)"""
    seed, k = int(seed), int(k)
    if not (0 <= seed < 100 and 0 <= k < 10_000):
        raise ValueError(f"SimIO seed must be in [0, 100) and trial in [0, 10000) (got {seed}, {k})")
    s = SEED_BASE + seed * 10_000 + k
    lo, hi = heldout_range()
    if lo <= s < hi:
        raise RuntimeError(f"episode seed {s:,} is in the #80 held-out range")
    return s


class SimIO:
    is_hardware = False

    def __init__(self, truth=None, zero_error_deg=0.0, zero_true_deg=90.0, seed=0, config=None, per_trial_jitter_deg=0.2,
                 randomize_truth=False, overrides=None):
        """truth: rwp parameter file (path) or Params, or None = a draw from the training distribution
        (seeded, fixed for the session) when randomize_truth, else the nominal estimate."""
        from rwrl._rwp import rwp
        tc = train_config(config or default_config_path())
        cfg, _ = env_and_p9_config(tc)
        cfg["disturbance"]["push_prob"] = 0.0
        cfg["sim"]["episode_steps"] = 10 ** 7
        cfg["sensors"]["theta_bias_max_deg"] = 0.0
        if overrides:
            from rwrl.config import override
            cfg = override(cfg, overrides)
        self.env = P9Env(cfg, {"obs": "v0"})
        rng = np.random.default_rng(seed)
        if truth is None:
            if randomize_truth:
                from rwrl.randomize import sample_params
                truth = sample_params(self.env.env.nominal, cfg, rng)
            else:
                truth = self.env.env.nominal
        elif not hasattr(truth, "K_t"):
            truth = rwp.load(truth)
        self.truth = truth
        self.zero_true, self.zero_error = float(zero_true_deg), float(zero_error_deg)
        self.jitter = float(per_trial_jitter_deg)
        self.seed, self.rng = seed, rng
        self.t, self.u, self.max_duty = 0.0, 0.0, 1.0
        self.motor_off = True
        self.k_trial = 0
        self.obs = None

    # -------------------------------------------------------------------------------- interface used by p9_learn
    def begin_trial(self, k):
        """Operator stands the arm up and releases it (initial lean/rate from the training init distribution)."""
        self.k_trial = k
        bias = math.radians(self.zero_error + self.rng.normal(0.0, self.jitter))
        self.obs, _ = self.env.reset(seed=episode_seed(self.seed, k), options={"params": self.truth, "theta_bias": bias,
                                                                                  "pushes": []})
        self.motor_off = True

    def read(self):
        th = float(self.obs[0]) * self.env.env.theta_max
        thd = float(self.obs[1]) * self.env.env.theta_dot_scale
        lean = self.zero_true + math.degrees(th)
        return lean, thd, (lean, thd, self.t)

    def set_max_duty(self, d):
        self.max_duty = min(1.0, float(d))

    def drive(self, duty):
        self.u = max(-self.max_duty, min(self.max_duty, float(duty)))
        self.motor_off = False

    def stop(self):
        self.u = 0.0
        self.motor_off = True

    def motor_is_off(self):
        return self.motor_off

    def clock(self):
        return self.t

    def wall(self):
        return 1.0e9 + self.t                 # virtual wall clock (rest periods and heat budget)

    def wait_until(self, t):
        self.obs, _, _, _, _ = self.env.step([self.u])
        self.t = max(self.t + self.env.env.dt, t)

    def sleep(self, s):
        self.t += max(0.0, s)


class AutoAuthorizer:
    """SIMULATION ONLY: answers every trial plan with the expected confirmation. p9_learn.run_session refuses it
    whenever the I/O is real hardware."""
    kind = "simulation"

    def authorize(self, plan):
        return f"GO {plan['trial']} (simulation)"


SIM_APPROVAL = {"simulation": True, "powered_trials": True, "exploration": True, "max_duty": 1.0, "cutoff_deg": 20.0}
