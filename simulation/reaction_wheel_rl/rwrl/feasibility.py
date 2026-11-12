"""Controllability and recoverable-lean bounds for a parameter set.

These are ILLUSTRATIVE numerical findings for a given (illustrative) parameter
set, not universal limits. Each bound states its assumptions:

linear_bound      linearised gravity (sin th ~ th), no friction, full motor torque
                  tau_max available at once and throughout, no delay, perfect state
                  knowledge. Unstable mode s = th' + lam th must satisfy
                  |s| < k2 tau_max / lam  ->  th0 < (k2 tau_max / lam - th_dot0) / lam.
static_bound      nonlinear gravity, from rest: full torque must at least stop the
                  fall at t = 0: sin th0 < k2 tau_max / (k1 m g h).
bang_bang_bound   full nonlinear rwp simulation: zero command during the delay,
                  then the full restoring command held; recoverable if the lean is
                  driven back through zero before the lean limit. Includes friction,
                  back-EMF (torque falls with wheel speed) and the current limit, but
                  assumes perfect knowledge and ideal switching afterwards, so it is
                  an optimistic reference, not a guarantee.
"""
from __future__ import annotations

import math

import numpy as np

from ._rwp import rwp


def controllability(p, mode, include_coulomb=False):
    A, B = rwp.linearize(p, mode, include_coulomb=include_coulomb)
    C = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(3)])
    return {"rank": int(np.linalg.matrix_rank(C)), "eigenvalues": sorted(np.linalg.eigvals(A).real.tolist())}


def linear_bound(p, theta_dot0=0.0):
    q = p.with_(b_w=0.0, tau_c=0.0, b_p=0.0)
    return max(0.0, (q.k2 * q.tau_max / q.lam - theta_dot0) / q.lam)


def static_bound(p):
    return math.asin(min(1.0, p.k2 * p.tau_max / (p.k1 * p.mgh)))


def bang_bang_bound(p, mode="voltage", theta_dot0=0.0, delay_s=0.0, iters=30):
    """Largest recoverable lean [rad] for a start at +theta0 with rate theta_dot0 [rad/s]
    (theta_dot0 > 0 = moving away from upright, i.e. already falling)."""
    full = 1.0 if mode == "voltage" else 10 * p.tau_max     # beyond the limit: motor delivers its maximum

    def recovers(th0):
        cmd = rwp.Schedule((0.0, delay_s), (0.0, full)) if delay_s > 0 else rwp.Schedule.constant(full)
        r = rwp.simulate(p, [th0, theta_dot0, 0.0, 0.0], cmd, 3.0, mode=mode)
        return r.theta.min() < 0.0

    lo, hi = 0.0, p.theta_max * 0.999
    if not recovers(lo + 1e-9):
        return 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if recovers(mid) else (lo, mid)
    return lo


def report(p, mode="voltage", dt=0.01, nominal_delay=1, current_scales=(0.5, 0.75, 1.0, 1.25, 1.5),
           theta_dots=(-0.3, -0.15, 0.0, 0.15, 0.3), delays=(0, 1, 2, 3)):
    """Bounds swept one variable at a time around the nominal point (I_max x1, theta_dot0 = 0, nominal delay)."""
    def row(axis, value, s=1.0, td=0.0, d=nominal_delay):
        q = p.with_(I_max=p.I_max * s)
        return {"axis": axis, "value": value, "I_max_scale": s, "tau_max": q.tau_max, "theta_dot0": td,
                "delay_steps": d,
                "linear_deg (no delay)": math.degrees(linear_bound(q, td)),
                "static_deg (from rest, no delay)": math.degrees(static_bound(q)),
                "bang_bang_deg": math.degrees(bang_bang_bound(q, mode, td, d * dt))}
    rows = [row("I_max_scale", s, s=s) for s in current_scales]
    rows += [row("theta_dot0", td, td=td) for td in theta_dots]
    rows += [row("delay_steps", d, d=d) for d in delays]
    return {"controllability": {m: controllability(p, m) for m in ("voltage", "torque")}, "rows": rows}


def episode_bound(ep, mode="voltage", dt=0.01):
    """Bang-bang reference [deg] for one episode's sampled parameters, start rate and delay.

    The problem is mirrored for negative starts (theta -> -theta also flips the CoM
    offset y_c and the rate). Ignores IMU bias, noise, deadband and pushes, i.e.
    assumes perfect knowledge: a start beyond this bound is unrecoverable for ANY
    controller; a start inside it may still fail for an imperfect one.
    """
    s = 1.0 if ep["theta0"] >= 0 else -1.0
    p = ep["params"]
    q = p.with_(y_c=s * p.y_c)
    return math.degrees(bang_bang_bound(q, mode, s * ep["theta_dot0"], ep["delay"] * dt))
