"""T7, T8: lean-limit event, and accuracy of the fixed-step integrator that #52 will use."""
import math

import numpy as np
import pytest

import rwp
from conftest import DEG, check


def test_T7_lean_limit_event_stops_exactly_at_limit(proto):
    r = rwp.simulate(proto, [2 * DEG, 0, 0, 0], 0.0, 5.0)
    assert r.terminated
    check("T7", "|theta_end| - theta_max at the lean-limit event [rad]", abs(r.theta[-1]) - proto.theta_max, 1e-10)


def random_commands(p, mode, n, seed):
    rng = np.random.default_rng(seed)
    if mode == "torque":
        return rng.uniform(-1.3, 1.3, n) * p.tau_max      # includes saturating commands
    return rng.uniform(-1.2, 1.2, n)                       # includes duty clipping


def run_fixed(p, mode, x0, cmds, dt, max_substep):
    sim = rwp.StepSimulator(p, mode, dt=dt, max_substep=max_substep)
    xs = [np.asarray(x0, float)]
    for u in cmds:
        xs.append(sim.step(xs[-1], u)[0])
    return np.array(xs)


def run_reference(p, mode, x0, cmds, dt):
    t = np.arange(len(cmds) + 1) * dt
    r = rwp.simulate(p, x0, rwp.Schedule.zoh(cmds, dt), t[-1], mode=mode, stop_at_limit=False,
                     t_eval=t, rtol=1e-12, atol=1e-14)
    return np.c_[r.theta, r.theta_dot, r.phi, r.omega]


@pytest.mark.parametrize("mode", ["torque", "voltage"])
def test_T8a_fixed_step_matches_reference_with_saturating_commands(proto, mode):
    """Default settings (dt = 10 ms, 1 ms RK4 substeps), random ZOH commands that hit the limits."""
    p, dt = proto, 0.01
    cmds = random_commands(p, mode, 80, seed=1)
    x0 = [0.5 * DEG, 0, 0, 0]
    xf = run_fixed(p, mode, x0, cmds, dt, 1e-3)
    xr = run_reference(p, mode, x0, cmds, dt)
    # normalise by the range each signal covers (the open-loop body falls, so errors grow with e^(lambda t))
    scale = np.ptp(xr, axis=0)
    err = np.max(np.abs(xf - xr), axis=0) / scale
    check(f"T8a-{mode[0]}", f"{mode} mode: max state error / signal range, default step settings",
          float(err.max()), 1e-6)


def test_T8b_rk4_converges_at_fourth_order(proto):
    """Commands inside the limits (smooth right-hand side): halving the substep cuts the error ~16x."""
    p, dt = proto, 0.01
    rng = np.random.default_rng(2)
    cmds = rng.uniform(-0.3, 0.3, 40) * p.tau_max
    x0 = [0.5 * DEG, 0, 0, 0]
    xr = run_reference(p, "torque", x0, cmds, dt)
    errs = []
    for h in (dt / 2, dt / 4, dt / 8):
        xf = run_fixed(p, "torque", x0, cmds, dt, h)
        errs.append(np.max(np.abs(xf[:, 0] - xr[:, 0])))
    orders = [math.log2(errs[i] / errs[i + 1]) for i in range(2)]
    check("T8b", "observed RK4 convergence order (lean angle)", float(np.mean(orders)), 0.3, 4.0)


def test_T8c_error_vs_control_period(proto):
    """Several control periods with the default 1 ms substep cap all stay accurate."""
    p = proto
    worst = 0.0
    for dt in (0.002, 0.005, 0.01, 0.02):
        n = int(round(0.8 / dt))
        cmds = random_commands(p, "voltage", n, seed=3)
        x0 = [0.5 * DEG, 0, 0, 0]
        xr = run_reference(p, "voltage", x0, cmds, dt)
        xf = run_fixed(p, "voltage", x0, cmds, dt, 1e-3)
        worst = max(worst, float(np.max(np.abs(xf[:, 0] - xr[:, 0])) / np.ptp(xr[:, 0])))
    check("T8c", "worst lean error / range over dt = 2, 5, 10, 20 ms", worst, 1e-6)


def test_T8d_too_long_substep_is_refused(proto):
    with pytest.raises(ValueError, match="too long"):
        rwp.StepSimulator(proto, "torque", dt=0.2, max_substep=0.2)


def test_T8e_step_reports_limits_and_termination(proto):
    sim = rwp.StepSimulator(proto, "torque")
    _, info = sim.step([0, 0, 0, 0], 10 * proto.tau_max)
    assert info["saturated"] and info["tau_m"] == pytest.approx(proto.tau_max)
    x = np.array([proto.theta_max - 1e-4, 1.0, 0, 0])
    _, info = sim.step(x, 0.0)
    assert info["terminated"]
