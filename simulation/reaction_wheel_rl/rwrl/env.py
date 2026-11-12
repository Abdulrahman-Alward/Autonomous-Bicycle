"""Gymnasium environment: balance the reaction-wheel prototype (physics from #51 rwp).

Observation (float32, clipped to +/- observation.clip):
    [theta_m / theta_max, theta_dot_m / theta_dot_scale, omega_m / omega_nl, a_{k-1}, ..., a_{k-H}]
    measured values (noise, bias, encoder quantisation); omega_m is omitted when
    sensors.wheel_speed_sensor = false. Scales come from the NOMINAL parameter set,
    so an observation means the same thing in every randomised episode.
Action: Box(-1, 1, (1,)): PWM duty in voltage mode, or torque / tau_max_nominal in torque mode.
Termination: |theta_true| >= theta_max (bumper). Truncation: sim.episode_steps.

The true state is only used for dynamics, reward and termination, and is
reported in `info["true_state"]` for logging and evaluation metrics.
Controllers must act on the observation only.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ._rwp import rwp
from .actuator import Actuator
from .config import load_config
from .randomize import sample_params
from .reward import Reward
from .sensors import Sensors

ENV_ID = "rwrl/ReactionWheelBalance-v0"


def apply_impulse(x, p, J):
    """Instantaneous external angular impulse J [N m s] on the body about the pivot.

    Generalised impulse is (J, 0) on (theta, phi), so M * d(q_dot) = (J, 0):
    d(theta_dot) = c J / det, d(omega) = -b J / det. Total momentum a*th' + b*w rises by exactly J.
    """
    x = np.array(x, dtype=float)
    x[1] += p.c * J / p.det
    x[3] -= p.b * J / p.det
    return x


class ReactionWheelBalanceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None, config_path=None, overrides: dict | None = None):
        self.cfg = config if config is not None else load_config(config_path, overrides)
        if config is not None and overrides:
            from .config import override
            self.cfg = override(config, overrides)
        s, o = self.cfg["sim"], self.cfg["observation"]
        self.nominal = rwp.load(s["params"])
        if self.nominal.role == "regression-only":
            raise ValueError("the #28 bicycle set is for regression tests only, not for this environment")
        self.mode, self.dt = s["mode"], s["dt"]
        self.theta_max = self.nominal.theta_max
        self.omega_scale = self.nominal.omega_nl
        self.theta_dot_scale = o["theta_dot_scale"]
        self.u_scale = 1.0 if self.mode == "voltage" else self.nominal.tau_max   # command per unit action
        self.H = int(o["action_history"])
        self.has_encoder = bool(self.cfg["sensors"]["wheel_speed_sensor"])
        n_obs = 2 + int(self.has_encoder) + self.H
        clip = float(o["clip"])
        self.obs_clip = clip
        self.observation_space = spaces.Box(-clip, clip, (n_obs,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.sensors = Sensors(self.cfg, self.nominal.N, self.dt)
        self.actuator = Actuator(self.dt)
        self.reward_fn = Reward(self.cfg, self.omega_scale)
        self.episode = None

    # ------------------------------------------------------------------ helpers
    def _obs(self, meas):
        th, thd, w = meas
        v = [th / self.theta_max, thd / self.theta_dot_scale]
        if self.has_encoder:
            v.append(w / self.omega_scale)
        v += self.a_hist
        return np.clip(np.asarray(v, dtype=np.float32), -self.obs_clip, self.obs_clip)

    def _sample(self, rng, options):
        c, o = self.cfg, options
        params = o.get("params") or sample_params(self.nominal, c, rng["params"])
        if "param_overrides" in o:
            params = params.with_(**o["param_overrides"])
        m = rng["misc"]
        i, a, d = c["init"], c["actuator"], c["disturbance"]
        th0 = m.uniform(-1, 1) * math.radians(i["theta0_max_deg"])
        thd0 = m.uniform(-1, 1) * i["theta_dot0_max"]
        w0 = m.uniform(-1, 1) * i["omega0_max"]
        delay = int(m.integers(a["delay_steps"], a["delay_steps_max"] + 1))
        deadband = m.uniform(0, a["deadband_max"])
        lag = m.uniform(0, a["lag_tau_max"])
        push_draw = m.uniform(), m.uniform(-1, 1) * d["push_max"], m.uniform(*d["push_time"])
        push = (push_draw[2], push_draw[1]) if push_draw[0] < d["push_prob"] else None
        ep = dict(params=params, theta0=th0, theta_dot0=thd0, omega0=w0, delay=delay, deadband=deadband,
                  lag_tau=lag, push=push, theta_bias=None, gyro_bias=None,
                  episode_steps=c["sim"]["episode_steps"])
        for k in ("theta0", "theta_dot0", "omega0", "delay", "deadband", "lag_tau", "push",
                  "theta_bias", "gyro_bias", "episode_steps"):
            if k in o:
                ep[k] = o[k]
        return ep

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # three independent streams derived from the episode seed:
        # parameters, sensor noise (action-independent), everything else
        entropy = int(self.np_random.integers(0, 2 ** 63 - 1))
        ss = np.random.SeedSequence(entropy)
        rng = dict(zip(("params", "noise", "misc"), (np.random.default_rng(s) for s in ss.spawn(3))))
        ep = self._sample(rng, options or {})
        p = ep["params"]
        if abs(ep["theta0"]) >= p.theta_max:
            raise ValueError("initial lean is at or beyond the lean limit")
        self.p = p
        self.reward_fn.set_episode(p)    # reward reference only; never enters the observation
        self.sim = rwp.StepSimulator(p, self.mode, dt=self.dt, max_substep=self.cfg["sim"]["max_substep"])
        self.x = np.array([ep["theta0"], ep["theta_dot0"], 0.0, ep["omega0"]])
        self.actuator.reset(ep["delay"], ep["deadband"], ep["lag_tau"])
        self.sensors.reset(rng["noise"], self.x, ep["theta_bias"], ep["gyro_bias"])
        self.k = 0
        self.push_step = None if ep["push"] is None else int(round(ep["push"][0] / self.dt))
        self.a_hist = [0.0] * self.H
        ep["theta_bias"], ep["gyro_bias"] = self.sensors.state.theta_bias, self.sensors.state.gyro_bias
        ep["entropy"] = entropy          # identifies the episode's random streams (seed-separation checks)
        self.episode = ep
        return self._obs(self.sensors.measure(self.x)), {"true_state": self.x.copy(), "episode": ep}

    def step(self, action):
        if self.episode is None:
            raise RuntimeError("call reset() first")
        a = float(np.asarray(action, dtype=float).reshape(-1)[0])
        if not math.isfinite(a):
            raise ValueError(f"non-finite action {a!r}")
        a = min(1.0, max(-1.0, a))
        a_prev = self.a_hist[0] if self.H else 0.0
        u = self.actuator.apply(a)
        pushed = 0.0
        if self.push_step is not None and self.k == self.push_step:
            pushed = self.episode["push"][1]
            self.x = apply_impulse(self.x, self.p, pushed)
        cmd = u * self.u_scale
        w_start = self.x[3]
        self.x, si = self.sim.step(self.x, cmd)
        if not np.all(np.isfinite(self.x)):
            raise RuntimeError(f"non-finite state {self.x} at step {self.k}")
        self.k += 1
        terminated = bool(si["terminated"])
        reward = self.reward_fn(self.x, a, a_prev, terminated)
        if self.H:
            self.a_hist = [a] + self.a_hist[:-1]
        obs = self._obs(self.sensors.measure(self.x))
        truncated = (not terminated) and self.k >= self.episode["episode_steps"]
        p, i = self.p, si["current"]
        v_term = p.R * i + p.K_t * p.N * w_start           # motor terminal voltage at step start
        info = {"true_state": self.x.copy(), "t": self.k * self.dt, "action": a, "applied": u, "cmd": cmd,
                "tau_m": si["tau_m"], "current": i, "saturated": si["saturated"],
                "beyond_limit": si["beyond_limit"], "push": pushed,
                "p_elec": v_term * i, "p_copper": i * i * p.R}
        return obs, reward, terminated, truncated, info


def register():
    if ENV_ID not in gym.registry:
        gym.register(ENV_ID, entry_point="rwrl.env:ReactionWheelBalanceEnv")
