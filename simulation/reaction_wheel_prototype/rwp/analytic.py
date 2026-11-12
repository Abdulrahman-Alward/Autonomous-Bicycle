"""Closed-form references for the tests (Python port of analytic_reference.m, generalised).

Each function states the conditions under which it is exact. They are derived
from the same assumptions as the simulator, so agreement shows the simulator
solves its equations correctly - not that the equations match the prototype.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad


def fall_time(p, theta0, theta1):
    """Exact time to fall from rest at theta0 to theta1.

    Conditions: y_c = 0, no friction, zero motor torque. Then c*omega + b*theta_dot = 0,
    which leaves 0.5*J_eff*theta_dot^2 = m g h (cos theta0 - cos theta), J_eff = det/c.
    The substitution u^2 = cos(theta0) - cos(theta) removes the endpoint singularity.
    """
    us = math.sqrt(math.cos(theta0) - math.cos(theta1))
    integral, _ = quad(lambda u: 1.0 / math.sqrt(1.0 - (math.cos(theta0) - u * u) ** 2), 0.0, us,
                       epsabs=1e-14, epsrel=1e-12)
    return math.sqrt(2.0 * p.J_eff / p.mgh) * integral


def theta_linear(p, t, theta0):
    """Small-angle unforced fall from rest: theta0 cosh(lambda t). Conditions as fall_time()."""
    return theta0 * np.cosh(p.lam * np.asarray(t))


def theta_step(p, t, tau):
    """Small-angle response to constant motor torque tau from upright rest.

    Conditions: y_c = 0, no friction, torque inside the motor limits throughout.
    theta'' = k1 m g h theta - k2 tau  ->  theta = -(k2 tau / lambda^2)(cosh(lambda t) - 1).
    """
    return -(p.k2 * tau / p.lam ** 2) * (np.cosh(p.lam * np.asarray(t)) - 1.0)


def spinup(p, t, clamped=False):
    """Wheel speed for a full positive command from rest, gravity off, no friction.

    Same result in torque mode (command above the limit) and voltage mode (duty 1):
      phase 1  current limit:  omega = kappa N K_t I_max t, until the voltage
               line takes over at omega_x = (V_s - R I_max) / (K_t N)
      phase 2  voltage line:   omega -> omega_nl exponentially, time constant
               T = R / (kappa N^2 K_t^2)
    kappa = a/det with the body free (gravity off), or 1/c with the body clamped.
    """
    t = np.asarray(t, dtype=float)
    kappa = 1.0 / p.c if clamped else p.a / p.det
    w_ss = p.V_s / (p.K_t * p.N)
    w_x = max(0.0, (p.V_s - p.R * p.I_max) / (p.K_t * p.N))
    acc1 = kappa * p.N * p.K_t * p.I_max
    t_x = w_x / acc1 if math.isfinite(acc1) and acc1 > 0 else 0.0
    T = p.R / (kappa * p.N ** 2 * p.K_t ** 2)
    return np.where(t < t_x, acc1 * t, w_ss - (w_ss - w_x) * np.exp(-(t - t_x) / T))


def spinup_constants(p, clamped=False):
    """(t_x, T, omega_ss): end of current-limited phase, time constant, final speed."""
    kappa = 1.0 / p.c if clamped else p.a / p.det
    w_x = max(0.0, (p.V_s - p.R * p.I_max) / (p.K_t * p.N))
    return (w_x / (kappa * p.N * p.K_t * p.I_max), p.R / (kappa * p.N ** 2 * p.K_t ** 2),
            p.V_s / (p.K_t * p.N))
