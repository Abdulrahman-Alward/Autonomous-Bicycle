"""Linearisation about the upright equilibrium (for the LQR baseline in #52).

Reduced state z = [theta - theta_eq, theta_dot, omega]; phi is left out because
it does not enter the dynamics. Input u is the motor torque [N m] in torque
mode, or the PWM duty in voltage mode. Valid while the motor is inside its
current and voltage limits.
"""
from __future__ import annotations

import math

import numpy as np

from . import dynamics


def linearize(p, mode="torque", include_coulomb=True):
    """Analytic (A, B) at theta = theta_eq, theta_dot = omega = 0, u = 0.

    include_coulomb: the smoothed Coulomb term tanh(omega/eps_c) has slope
    tau_c/eps_c at omega = 0, which looks like strong viscous damping. That is
    an artefact of the smoothing (real Coulomb friction sticks at rest), so a
    controller design may want include_coulomb=False.
    """
    th = dynamics.equilibrium_angle(p)
    g_th = p.m * p.g * (p.h * math.cos(th) + p.y_c * math.sin(th))   # dG/dtheta
    if mode == "torque":
        dtau_du, dtau_dw = 1.0, 0.0
    elif mode == "voltage":
        dtau_du, dtau_dw = p.K_t * p.V_s / p.R, -p.K_t ** 2 * p.N / p.R
    else:
        raise ValueError(mode)
    d_phi = p.N * dtau_dw - p.b_w - (p.tau_c / p.eps_c if include_coulomb else 0.0)  # dQ/domega
    bu = p.N * dtau_du
    det = p.det
    A = np.array([
        [0.0, 1.0, 0.0],
        [p.c * g_th / det, -p.c * p.b_p / det, -p.b * d_phi / det],
        [-p.b * g_th / det, p.b * p.b_p / det, p.a * d_phi / det],
    ])
    B = np.array([[0.0], [-p.b * bu / det], [p.a * bu / det]])
    return A, B


def numeric_jacobian(p, mode="torque", eps=1e-6):
    """Central-difference (A, B) of the full nonlinear dynamics, for checking linearize()."""
    th = dynamics.equilibrium_angle(p)
    z0, u0 = np.array([th, 0.0, 0.0]), 0.0

    def f(z, u):
        d = dynamics.derivatives(p, (z[0], z[1], 0.0, z[2]), u, mode)
        return np.array([d[0], d[1], d[3]])

    A = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = eps
        A[:, j] = (f(z0 + e, u0) - f(z0 - e, u0)) / (2 * eps)
    B = ((f(z0, u0 + eps) - f(z0, u0 - eps)) / (2 * eps)).reshape(3, 1)
    return A, B
