"""T3, T5, T6, M5: conservation laws and the work-energy balance."""
import numpy as np
import pytest

import rwp
from conftest import DEG, check

# torque profile with steps in both directions (N m at the motor)
PROFILE = rwp.Schedule((0.0, 0.3, 0.8, 1.4), (0.08, -0.06, 0.03, 0.0))
DUTY = rwp.Schedule((0.0, 0.3, 0.8, 1.4), (0.9, -0.7, 0.4, 0.0))


@pytest.mark.parametrize("mode,cmd", [("torque", PROFILE), ("voltage", DUTY)])
def test_T3_momentum_conserved_gravity_off_even_with_wheel_friction(proto, mode, cmd):
    """Motor torque and wheel friction are internal, so a*theta_dot + b*omega stays 0."""
    p = proto.with_(g=0.0, b_p=0.0)            # wheel friction stays ON
    r = rwp.simulate(p, [0, 0, 0, 0], cmd, 2.0, mode=mode, stop_at_limit=False)
    H = rwp.momentum(p, r.theta_dot, r.omega)
    rel = float(np.max(np.abs(H)) / np.max(np.abs(p.b * r.omega)))
    check(f"T3-{mode[0]}", f"{mode} mode: |a th' + b w| / flywheel momentum scale, gravity off", rel, 1e-8)


def test_T5_energy_conserved_unforced_with_com_offset(proto):
    p = proto.with_(b_w=0.0, tau_c=0.0, b_p=0.0, y_c=0.002)
    r = rwp.simulate(p, [2 * DEG, 0, 0, 0], 0.0, 3.0)
    assert r.terminated
    drift = float(np.max(np.abs(r.energy - r.energy[0])) / p.mgh)
    check("T5", "energy drift / (m g h), unforced fall with y_c != 0, no friction", drift, 1e-8)


@pytest.mark.parametrize("mode,cmd", [("torque", PROFILE), ("voltage", DUTY)])
def test_T6_work_energy_balance_with_friction_and_motor(proto, mode, cmd):
    """E(t) - E(0) = motor work + friction work (friction work <= 0)."""
    p = proto.with_(y_c=0.002)
    r = rwp.simulate(p, [1 * DEG, 0, 0, 0], cmd, 2.0, mode=mode, stop_at_limit=False)
    resid = r.energy - r.energy[0] - r.work_motor - r.work_friction
    check(f"T6-{mode[0]}", f"{mode} mode: |dE - W_motor - W_friction| / (m g h)",
          float(np.max(np.abs(resid)) / p.mgh), 1e-8)
    assert np.all(np.diff(r.work_friction) <= 1e-15), "friction must only remove energy"


def test_M5_wheel_above_no_load_speed_is_braked_not_clamped(proto):
    """Start the wheel 30 % above its no-load speed: the dynamics slow it through back-EMF,
    momentum is still conserved, and nothing truncates the state."""
    p = proto.with_(g=0.0, b_p=0.0, b_w=0.0, tau_c=0.0)
    w0 = 1.3 * p.omega_nl
    th_dot0 = -p.b * w0 / p.a                  # zero total momentum
    r = rwp.simulate(p, [0, th_dot0, 0, w0], 0.0, 3.0, mode="torque", stop_at_limit=False)
    assert r.omega[0] == pytest.approx(w0)
    assert np.all(np.diff(r.omega) <= 1e-12) and r.omega[-1] < w0
    assert r.beyond_limit[0] or r.saturated[0]
    H = rwp.momentum(p, r.theta_dot, r.omega)
    check("M5", "over-speed wheel: momentum drift / initial flywheel momentum",
          float(np.max(np.abs(H - H[0])) / (p.b * w0)), 1e-8)
