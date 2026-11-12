"""Two ways to integrate the same dynamics.

simulate()      accurate reference: adaptive DOP853 (rtol 1e-10), integrated
                separately between command breakpoints so torque steps are
                resolved exactly, with an event that stops at the lean limit.
                Used for verification and open-loop scenarios.

StepSimulator   fixed-step RK4 with a zero-order-hold command, for a
                controller or a Gymnasium environment (#52). It is a pure
                function of (state, command); noise, delay, reward and
                randomisation belong in the environment, not here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from . import dynamics, motor
from .linearize import linearize

STATE = ("theta", "theta_dot", "phi", "omega")


@dataclass(frozen=True)
class Schedule:
    """Piecewise-constant command: value[k] applies from times[k] until times[k+1]."""
    times: tuple
    values: tuple

    def __post_init__(self):
        if len(self.times) != len(self.values) or not self.times or self.times[0] != 0:
            raise ValueError("schedule needs matching times/values starting at t = 0")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("schedule times must increase")

    @classmethod
    def constant(cls, value):
        return cls((0.0,), (float(value),))

    @classmethod
    def pulse(cls, value, duration, after=0.0):
        return cls((0.0, float(duration)), (float(value), float(after)))

    @classmethod
    def zoh(cls, values, dt):
        """One value per control period dt."""
        return cls(tuple(k * dt for k in range(len(values))), tuple(float(v) for v in values))

    def __call__(self, t):
        k = np.searchsorted(self.times, t, side="right") - 1
        return np.asarray(self.values)[k] if np.ndim(t) else self.values[int(k)]


@dataclass
class Trajectory:
    """Simulated time series. Every field is SIMULATION output, not measured data."""
    t: np.ndarray
    theta: np.ndarray
    theta_dot: np.ndarray
    phi: np.ndarray
    omega: np.ndarray
    u: np.ndarray              # command (N m in torque mode, duty in voltage mode)
    tau_m: np.ndarray          # applied motor shaft torque, N m
    current: np.ndarray        # A
    tau_lo: np.ndarray         # achievable torque range, N m
    tau_hi: np.ndarray
    saturated: np.ndarray
    beyond_limit: np.ndarray
    energy: np.ndarray         # total mechanical energy, J
    work_motor: np.ndarray     # integral of motor mechanical power, J
    work_friction: np.ndarray  # integral of friction power (<= 0), J
    mode: str
    params: object
    clamped: bool
    terminated: bool           # reached the lean limit
    meta: dict = field(default_factory=dict)

    def to_csv(self, path, scenario="", description=""):
        cols = ["t", "theta", "theta_dot", "omega_f", "phi", "tau_m", "tau_cmd", "current"]
        data = np.c_[self.t, self.theta, self.theta_dot, self.omega, self.phi, self.tau_m, self.u, self.current]
        p = self.params
        with open(path, "w") as fh:
            fh.write("# source: rwp Python physics simulator - SIMULATION, not measured data\n")
            fh.write(f"# parameters: {p.name} (role: {p.role}) - {p.banner}\n")
            fh.write(f"# scenario: {scenario}\n# description: {description}\n")
            fh.write(f"# mode: {self.mode} (tau_cmd column = {'motor torque N m' if self.mode == 'torque' else 'PWM duty'})\n")
            fh.write(f"# body clamped: {self.clamped}\n# theta_stop_deg: {math.degrees(p.theta_max):g}\n")
            fh.write(f"# gear_ratio_N: {p.N:g}\n# wheel_no_load_speed_rad_s: {p.omega_nl:g}\n")
            fh.write(",".join(cols) + "\n")
            np.savetxt(fh, data, delimiter=",", fmt="%.12g")


def simulate(p, x0, command, t_end, mode="torque", *, clamped=False, t_eval=None,
             stop_at_limit=True, rtol=1e-10, atol=1e-12) -> Trajectory:
    """Accurate reference integration.

    command: a Schedule, or a number (constant command).
    t_eval:  output times (default: every solver step).
    """
    motor.check_mode(mode)
    if not isinstance(command, Schedule):
        command = Schedule.constant(command)
    x0 = [float(v) for v in x0]
    if clamped:
        x0[1] = 0.0
    stop = stop_at_limit and not clamped
    if stop and abs(x0[0]) >= p.theta_max:
        raise ValueError("initial lean is at or beyond the lean limit")

    def rhs(t, y, u):
        tau = motor.torque(p, mode, u, y[3])
        thdd, wd = dynamics.accelerations(p, y[0], y[1], y[3], tau, clamped)
        pm, pf = dynamics.power_terms(p, 0.0 if clamped else y[1], y[3], tau)
        return [0.0 if clamped else y[1], thdd, y[3], wd, pm, pf]

    def limit(t, y, u):
        return abs(y[0]) - p.theta_max
    limit.terminal, limit.direction = True, 1

    bps = [t for t in command.times if t < t_end] + [t_end]
    y = np.array(x0 + [0.0, 0.0])
    ts, ys, terminated = [], [], False
    for k in range(len(bps) - 1):
        u = command.values[k]
        s = solve_ivp(rhs, (bps[k], bps[k + 1]), y, method="DOP853", rtol=rtol, atol=atol,
                      args=(u,), events=limit if stop else None, dense_output=t_eval is not None)
        if s.status < 0:
            raise RuntimeError(s.message)
        if t_eval is None:
            seg_t, seg_y = s.t, s.y
        else:
            # each segment owns [start, end); the last one also owns its end point
            te = np.asarray(t_eval, dtype=float)
            last = k == len(bps) - 2 or s.status == 1
            sel = te[(te >= bps[k]) & ((te < s.t[-1]) | (last & (te <= s.t[-1])))]
            seg_t, seg_y = sel, (s.sol(sel) if sel.size else np.empty((6, 0)))
            if s.status == 1 and (sel.size == 0 or sel[-1] < s.t[-1]):
                # terminated: keep the exact event point
                seg_t, seg_y = np.r_[seg_t, s.t[-1]], np.c_[seg_y, s.y[:, -1]]
        ts.append(seg_t)
        ys.append(seg_y)
        y = s.y[:, -1]
        if s.status == 1:
            terminated = True
            break
    t = np.concatenate(ts)
    Y = np.concatenate(ys, axis=1)
    u = np.asarray(command(t), dtype=float)
    outs = [motor.motor_output(p, mode, ui, wi) for ui, wi in zip(u, Y[3])]
    arr = lambda i: np.array([o[i] for o in outs])  # noqa: E731
    thd = Y[1] if not clamped else np.zeros_like(t)
    return Trajectory(t=t, theta=Y[0], theta_dot=thd, phi=Y[2], omega=Y[3], u=u,
                      tau_m=arr(0), current=arr(1), tau_lo=arr(2), tau_hi=arr(3),
                      saturated=arr(4).astype(bool), beyond_limit=arr(5).astype(bool),
                      energy=(0.5 * p.c * Y[3] ** 2 if clamped else dynamics.energy(p, Y[0], Y[1], Y[3])),
                      work_motor=Y[4], work_friction=Y[5], mode=mode, params=p, clamped=clamped,
                      terminated=terminated)


@dataclass
class StepSimulator:
    """Fixed-step RK4 integrator with a zero-order-hold command.

    step(x, u) advances the state by one control period dt using n_sub equal
    RK4 substeps (n_sub = ceil(dt / max_substep)). The default substep of 1 ms
    is checked by tests/test_integrator.py against the reference integrator.
    A substep that is too long for the fastest linearised mode raises an error
    instead of silently producing inaccurate dynamics.
    """
    params: object
    mode: str = "torque"
    dt: float = 0.01
    max_substep: float = 1e-3
    stability_margin: float = 0.5   # require h * max|eigenvalue| <= this

    def __post_init__(self):
        motor.check_mode(self.mode)
        if self.dt <= 0 or self.max_substep <= 0:
            raise ValueError("dt and max_substep must be positive")
        self.n_sub = max(1, math.ceil(self.dt / self.max_substep - 1e-9))
        self.h = self.dt / self.n_sub
        A, _ = linearize(self.params, self.mode)
        self.fastest_rate = float(np.max(np.abs(np.linalg.eigvals(A))))
        if self.h * self.fastest_rate > self.stability_margin:
            raise ValueError(f"substep {self.h:.3g} s too long for the fastest mode "
                             f"({self.fastest_rate:.3g} 1/s); reduce max_substep")

    def step(self, x, u):
        """Return (next state as array [theta, theta_dot, phi, omega], info dict)."""
        p, mode, h = self.params, self.mode, self.h
        f = dynamics.derivatives
        x = tuple(float(v) for v in x)
        out0 = motor.motor_output(p, mode, u, x[3])
        saturated, beyond = out0.saturated, out0.beyond_limit
        for i in range(self.n_sub):
            if i:
                o = motor.motor_output(p, mode, u, x[3])
                saturated |= o.saturated
                beyond |= o.beyond_limit
            k1 = f(p, x, u, mode)
            k2 = f(p, tuple(xi + 0.5 * h * ki for xi, ki in zip(x, k1)), u, mode)
            k3 = f(p, tuple(xi + 0.5 * h * ki for xi, ki in zip(x, k2)), u, mode)
            k4 = f(p, tuple(xi + h * ki for xi, ki in zip(x, k3)), u, mode)
            x = tuple(xi + h / 6 * (a + 2 * b + 2 * c + d) for xi, a, b, c, d in zip(x, k1, k2, k3, k4))
        info = {"tau_m": out0.tau, "current": out0.current, "saturated": saturated,
                "beyond_limit": beyond, "terminated": abs(x[0]) >= p.theta_max}
        return np.array(x), info
