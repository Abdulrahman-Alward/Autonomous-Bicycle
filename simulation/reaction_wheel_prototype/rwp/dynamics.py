"""Equations of motion of the reaction-wheel pendulum (physics only).

Same Lagrangian as the #28 reduced-order model (simulation/reduced_order_lean),
with the tyre contact line replaced by the prototype's pivot axis:

    T = 1/2 J_B th'^2 + 1/2 I_w (th' + w)^2 + 1/2 I_m (th' + N w)^2
    V = m g (h cos th + y_c sin th)

    [a b; b c] [th''; w'] = [G(th) + Q_th ; N tau_m + Q_phi]
    a = J_B + I_w + I_m,  b = I_w + N I_m,  c = I_w + N^2 I_m
    G(th)  = m g (h sin th - y_c cos th)

Additions to #28 (both zero in the regression parameter set):
    Q_phi = -b_w w - tau_c tanh(w / eps_c)   wheel/motor friction (internal: acts
                                             between wheel and body, like the motor)
    Q_th  = -b_p th'                         pivot friction (external)

State x = [theta, theta_dot, phi, omega], with phi and omega relative to the
body (what a motor encoder measures). Positive motor torque spins the wheel
toward +omega and pushes the body toward -theta.
"""
from __future__ import annotations

import math

from .motor import torque


def accelerations(p, theta, theta_dot, omega, tau_m, clamped=False):
    """(theta_ddot, omega_dot) for a given motor shaft torque tau_m.

    clamped=True holds the body fixed (bench test with the frame clamped):
    theta_ddot = 0 and the wheel sees only the inertia c.
    """
    q_phi = p.N * tau_m - p.b_w * omega - p.tau_c * math.tanh(omega / p.eps_c)
    if clamped:
        return 0.0, q_phi / p.c
    q_th = p.m * p.g * (p.h * math.sin(theta) - p.y_c * math.cos(theta)) - p.b_p * theta_dot
    return (p.c * q_th - p.b * q_phi) / p.det, (p.a * q_phi - p.b * q_th) / p.det


def derivatives(p, x, u, mode, clamped=False):
    """dx/dt for state x and command u (torque in N m, or PWM duty)."""
    theta, theta_dot, _, omega = x
    thdd, wd = accelerations(p, theta, theta_dot, omega, torque(p, mode, u, omega), clamped)
    return (0.0 if clamped else theta_dot, thdd, omega, wd)


def energy(p, theta, theta_dot, omega):
    """Total mechanical energy (works on arrays)."""
    import numpy as np
    kin = 0.5 * (p.a * theta_dot ** 2 + 2 * p.b * theta_dot * omega + p.c * omega ** 2)
    return kin + p.m * p.g * (p.h * np.cos(theta) + p.y_c * np.sin(theta))


def momentum(p, theta_dot, omega):
    """Angular momentum about the pivot axis, a*theta_dot + b*omega (conserved when gravity and pivot friction are off)."""
    return p.a * theta_dot + p.b * omega


def power_terms(p, theta_dot, omega, tau_m):
    """(motor mechanical power, friction power) - friction power is <= 0."""
    p_motor = p.N * tau_m * omega
    p_fric = -(p.b_w * omega + p.tau_c * math.tanh(omega / p.eps_c)) * omega - p.b_p * theta_dot ** 2
    return p_motor, p_fric


def equilibrium_angle(p):
    """Lean angle where gravity torque is zero (0 when y_c = 0)."""
    return math.atan2(p.y_c, p.h)
