"""T9: analytic linearisation vs finite differences, and the open-loop pole."""
import numpy as np
import pytest

import rwp
from conftest import check


@pytest.mark.parametrize("mode", ["torque", "voltage"])
def test_T9a_analytic_matches_numeric_jacobian(proto, mode):
    p = proto.with_(y_c=0.002)                  # non-zero equilibrium angle
    A, B = rwp.linearize(p, mode)
    An, Bn = rwp.numeric_jacobian(p, mode)
    err = max(np.max(np.abs(A - An)) / np.max(np.abs(A)), np.max(np.abs(B - Bn)) / np.max(np.abs(B)))
    check(f"T9a-{mode[0]}", f"{mode} mode: rel. difference analytic vs numeric Jacobian", float(err), 1e-6)


def test_T9b_frictionless_poles(ideal):
    A, _ = rwp.linearize(ideal, "torque")
    ev = np.sort(np.linalg.eigvals(A).real)
    check("T9b+", "unstable pole = sqrt(k1 m g h) [1/s]", ev[-1], 1e-9, ideal.lam)
    check("T9b-", "stable mirror pole = -lambda [1/s]", ev[0], 1e-9, -ideal.lam)
    check("T9b0", "wheel-speed pole (no friction, torque mode) [1/s]", ev[1], 1e-9)
