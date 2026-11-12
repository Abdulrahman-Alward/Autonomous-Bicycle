"""T1, T2, T4: simulator vs closed-form solutions (ports of the #28 checks, on the illustrative prototype)."""
import math

import numpy as np
import pytest

import rwp
from rwp.analytic import spinup_constants
from conftest import DEG, check


def test_T1_unforced_fall_matches_exact_energy_solution(ideal):
    th0 = 2 * DEG
    for deg in (5, 10, 20, 30):
        # the lean-limit event locates the crossing exactly
        q = ideal.with_(theta_max=deg * DEG)
        t_sim = rwp.simulate(q, [th0, 0, 0, 0], 0.0, 3.0).t[-1]
        check(f"T1-{deg:02d}", f"time to fall 2 -> {deg} deg [s]", t_sim, 1e-6, rwp.fall_time(q, th0, deg * DEG))
    p = ideal.with_(theta_max=math.radians(35))
    r = rwp.simulate(p, [th0, 0, 0, 0], 0.0, 3.0)
    mask = r.theta < 5 * DEG
    lin = rwp.theta_linear(p, r.t[mask], th0)
    check("T1-lin", "max rel. difference to small-angle cosh solution, theta < 5 deg",
          float(np.max(np.abs(r.theta[mask] - lin) / lin)), 1e-3)


def test_T2_torque_step_from_upright(ideal):
    p = ideal
    tau = 0.005                                    # N m at the motor, well inside the limits
    tt = np.linspace(0.01, 0.2, 39)
    r = rwp.simulate(p, [0, 0, 0, 0], tau, 0.2, t_eval=np.r_[0.0, tt])
    thdd0 = rwp.accelerations(p, 0.0, 0.0, 0.0, tau)[0]
    check("T2a", "initial lean acceleration = -k2 tau [rad/s^2]", thdd0, 1e-9 * p.k2 * tau, -p.k2 * tau)
    assert thdd0 < 0, "positive motor torque must push the body toward -theta"
    assert not r.saturated.any()
    rel = np.max(np.abs(r.theta[1:] - rwp.theta_step(p, tt, tau)) / np.abs(rwp.theta_step(p, tt, tau)))
    check("T2c", "max rel. difference to small-angle step response, 0.01-0.2 s", rel, 1e-4)


@pytest.mark.parametrize("mode,cmd", [("torque", 10.0), ("voltage", 1.0)])
@pytest.mark.parametrize("clamped", [False, True])
def test_T4_spinup_follows_current_limit_then_back_emf(ideal, mode, cmd, clamped):
    """Gravity off (or body clamped), no friction: analytic two-phase spin-up; speed never exceeds no-load."""
    p = ideal.with_(g=0.0)
    t_x, T, w_ss = spinup_constants(p, clamped)
    t_end = t_x + 6 * T
    t = np.linspace(0, t_end, 801)
    r = rwp.simulate(p, [0, 0, 0, 0], cmd, t_end, mode=mode, clamped=clamped, stop_at_limit=False, t_eval=t)
    tag = f"T4-{mode[0]}{'c' if clamped else 'f'}"
    err = float(np.max(np.abs(r.omega - rwp.spinup(p, r.t, clamped))))
    check(tag, f"{mode} mode, {'clamped' if clamped else 'free'} body: max |omega - analytic| [rad/s]", err, 1e-4)
    assert t_x > 0, "illustrative set should exercise the current-limited phase"
    assert r.omega.max() <= p.omega_nl * (1 + 1e-9)
    assert np.max(np.abs(r.current)) <= p.I_max * (1 + 1e-9)


def test_T4_bicycle_spinup_matches_28(bike):
    """With the regression set the current-limited phase vanishes and the #28 exponential remains."""
    p = bike.with_(g=0.0)
    t_x, T, w_ss = spinup_constants(p)
    assert t_x == 0
    check("T4-bT", "bicycle spin-up time constant = #28 T_motor [s]", T, 1e-12,
          p.w_nl / (p.N * p.k3 * p.tau_max))
    t = np.linspace(0, 3, 301)
    r = rwp.simulate(p, [0, 0, 0, 0], 2 * p.tau_max, 3.0, stop_at_limit=False, t_eval=t)
    check("T4-b", "bicycle: max |omega - #28 analytic spin-up| [rad/s]",
          float(np.max(np.abs(r.omega - w_ss * (1 - np.exp(-t / T))))), 1e-4)
