"""DC motor and driver model, in two command modes.

Both modes use the same steady-state DC motor equations (inductance neglected,
i.e. the electrical time constant L/R is assumed much shorter than the
mechanical ones):

    i   = (v - K_t * w_m) / R        terminal voltage v, motor shaft speed w_m = N * omega
    tau = K_t * i                    torque on the rotor (motor shaft)

The driver can apply any voltage in [-V_s, V_s] and limits the current to
[-I_max, I_max]. At shaft speed w_m the achievable current is therefore

    max(-I_max, (-V_s - K_t*w_m)/R)  <=  i  <=  min(I_max, (V_s - K_t*w_m)/R)

* mode "torque": command = requested motor torque [N m] (an ideal
  current-controlled driver): i = clip(tau_cmd / K_t, achievable range).
* mode "voltage": command = PWM duty d in [-1, 1] (averaged voltage d*V_s;
  the driver keeps driving at d = 0, i.e. it brakes rather than coasts):
  i = clip((d*V_s - K_t*w_m)/R, -I_max, I_max).

Wheel speed is never clamped. The speed limit emerges from back-EMF: the
available torque falls to zero at the no-load speed V_s/K_t. If |w_m| exceeds
that, even the full supply voltage cannot stop current flowing against the
motion, so the motor brakes whatever the command, and the current can exceed
I_max because the driver cannot limit it. The flag `beyond_limit` reports this.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

MODES = ("torque", "voltage")


class MotorOut(NamedTuple):
    tau: float          # torque at the motor shaft, N m
    current: float      # A
    tau_lo: float       # achievable torque range at this speed, N m
    tau_hi: float
    saturated: bool     # command not delivered as requested (duty clip, current or voltage limit)
    beyond_limit: bool  # back-EMF forces |i| > I_max (wheel above its no-load speed)


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode


def _current(p, mode, u, omega):
    """(current, lo, hi, target, duty_clipped) for command u at wheel speed omega."""
    emf = p.K_t * p.N * omega
    v_lo = (-p.V_s - emf) / p.R          # current at full negative voltage
    v_hi = (p.V_s - emf) / p.R           # current at full positive voltage
    if mode == "torque":
        target, clipped = u / p.K_t, False
    elif mode == "voltage":
        d = min(1.0, max(-1.0, u))
        target, clipped = (d * p.V_s - emf) / p.R, d != u
    else:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if v_hi < -p.I_max:                  # wheel above no-load speed, forward
        return v_hi, v_hi, v_hi, target, clipped
    if v_lo > p.I_max:                   # wheel above no-load speed, backward
        return v_lo, v_lo, v_lo, target, clipped
    lo, hi = max(-p.I_max, v_lo), min(p.I_max, v_hi)
    return min(hi, max(lo, target)), lo, hi, target, clipped


def motor_output(p, mode: str, u: float, omega: float) -> MotorOut:
    """Full motor output for command u at wheel speed omega (relative to the body)."""
    i, lo, hi, target, clipped = _current(p, mode, u, omega)
    return MotorOut(p.K_t * i, i, p.K_t * lo, p.K_t * hi,
                    clipped or abs(i - target) > 1e-12 * max(1.0, abs(target)),
                    abs(i) > p.I_max * (1 + 1e-12))


def torque(p, mode: str, u: float, omega: float) -> float:
    """Motor shaft torque only (used inside the dynamics)."""
    return p.K_t * _current(p, mode, u, omega)[0]


def torque_envelope(p, omega):
    """Achievable motor torque range (lo, hi) at wheel speed omega; works on arrays."""
    lo, hi = [], []
    for w in np.atleast_1d(np.asarray(omega, dtype=float)):
        _, a, b, _, _ = _current(p, "torque", 0.0, w)
        lo.append(a)
        hi.append(b)
    return p.K_t * np.array(lo), p.K_t * np.array(hi)
