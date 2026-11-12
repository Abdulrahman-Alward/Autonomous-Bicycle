"""Shared fixtures and a results table printed after the test run (like run_tests.m in #28)."""
from __future__ import annotations

import math

import pytest

import rwp

RESULTS: list[tuple] = []


def check(test_id, description, measured, tolerance, expected=0.0):
    """Record |measured - expected| <= tolerance and assert it."""
    err = abs(measured - expected)
    ok = err <= tolerance
    RESULTS.append((test_id, "PASS" if ok else "FAIL", measured, expected, tolerance, description))
    assert ok, f"{test_id}: {description}: measured {measured:.6g}, expected {expected:.6g}, tol {tolerance:.3g}"


def pytest_terminal_summary(terminalreporter):
    if not RESULTS:
        return
    w = terminalreporter
    w.section("rwp verification checks (measured vs expected)")
    for r in RESULTS:
        w.write_line(f"{r[0]:9s} {r[1]:4s}  measured {r[2]:<13.6g} expected {r[3]:<13.6g} tol {r[4]:<9.3g} {r[5]}")
    w.write_line(f"Numeric checks: {sum(r[1] == 'PASS' for r in RESULTS)} of {len(RESULTS)} passed.")


@pytest.fixture(scope="session")
def proto():
    """Illustrative prototype parameters (NOT prototype data)."""
    return rwp.load("illustrative_v0.toml")


@pytest.fixture(scope="session")
def ideal(proto):
    """Illustrative prototype with friction and CoM offset removed, for exact analytic checks."""
    return proto.with_(b_w=0.0, tau_c=0.0, b_p=0.0, y_c=0.0)


@pytest.fixture(scope="session")
def bike():
    """#28 bicycle parameters - regression tests only."""
    return rwp.load("bicycle_v25.toml")


DEG = math.pi / 180
