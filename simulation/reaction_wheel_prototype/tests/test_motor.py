"""M: motor and driver limits in both command modes (static checks of the motor model)."""
import numpy as np
import pytest

from rwp.motor import motor_output, torque, torque_envelope
from conftest import check

SPEEDS = np.linspace(-1.5, 1.5, 61)   # multiples of the no-load speed


@pytest.mark.parametrize("mode,cmds", [("torque", np.linspace(-0.5, 0.5, 41)),
                                       ("voltage", np.linspace(-1.5, 1.5, 41))])
def test_M1_torque_never_outside_achievable_range(proto, mode, cmds):
    p = proto
    worst = 0.0
    for w in SPEEDS * p.omega_nl:
        lo, hi = (v[0] for v in torque_envelope(p, w))
        for u in cmds:
            o = motor_output(p, mode, u, w)
            worst = max(worst, o.tau - hi, lo - o.tau)
            if not o.beyond_limit:
                assert abs(o.current) <= p.I_max * (1 + 1e-12)
    check(f"M1-{mode[0]}", f"{mode} mode: max torque outside achievable range [N m]", max(worst, 0.0), 1e-15)


def test_M2_torque_mode_delivers_commands_inside_limits(proto):
    p = proto
    o = motor_output(p, "torque", 0.5 * p.tau_I, 0.1 * p.omega_nl)
    assert not o.saturated
    check("M2", "torque mode: delivered torque equals command inside limits [N m]", o.tau, 1e-15, 0.5 * p.tau_I)


def test_M3_voltage_mode_dc_motor_relations(proto):
    p = proto
    # zero torque at the no-load speed with full duty
    check("M3a", "voltage mode: torque at no-load speed, duty 1 [N m]", torque(p, "voltage", 1.0, p.omega_nl), 1e-15)
    # duty is clipped to [-1, 1]
    assert torque(p, "voltage", 3.0, 0.5 * p.omega_nl) == torque(p, "voltage", 1.0, 0.5 * p.omega_nl)
    assert motor_output(p, "voltage", 3.0, 0.5 * p.omega_nl).saturated
    # back-EMF braking at duty 0 (driver keeps driving, i.e. brakes)
    w = 0.05 * p.omega_nl
    check("M3b", "voltage mode: duty-0 braking torque equals -K_t^2 N w / R [N m]",
          torque(p, "voltage", 0.0, w), 1e-15, -p.K_t ** 2 * p.N * w / p.R)
    # current limit at stall
    check("M3c", "voltage mode: stall current limited to I_max [A]",
          motor_output(p, "voltage", 1.0, 0.0).current, 1e-12, p.I_max)


def test_M4_above_no_load_speed_motor_brakes_and_is_not_clamped(proto):
    """Beyond the no-load speed the motor cannot drive forward; it brakes. Nothing clamps the speed."""
    p = proto
    for mode, u in (("torque", 1.0), ("voltage", 1.0)):
        fwd = motor_output(p, mode, u, 1.2 * p.omega_nl)
        bwd = motor_output(p, mode, -u, -1.2 * p.omega_nl)
        assert fwd.tau < 0 and bwd.tau > 0 and fwd.tau == -bwd.tau   # brakes, symmetric
        # torque mode: the requested forward torque is not delivered -> saturated.
        # voltage mode: duty 1 is delivered as requested; back-EMF just exceeds it.
        assert fwd.saturated == (mode == "torque")
