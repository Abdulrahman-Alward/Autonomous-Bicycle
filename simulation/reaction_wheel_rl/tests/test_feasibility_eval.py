"""Bounds, metrics, scenario reproducibility and seed separation."""
import math

import numpy as np
import pytest

import rwrl
from rwrl.evaluate import EpisodeResult, metrics, wilson
from rwrl.feasibility import bang_bang_bound, controllability, linear_bound, static_bound
from rwrl.scenarios import EVAL_SEED_BASE, build
from rwrl.suite import run_suite, summarize_suite


@pytest.fixture(scope="module")
def nominal():
    return rwrl.rwp.load("illustrative_v0.toml")


def test_controllable(nominal):
    for mode in ("voltage", "torque"):
        assert controllability(nominal, mode)["rank"] == 3


def test_bounds_consistent_and_scale_with_motor(nominal):
    lin = linear_bound(nominal)
    assert lin == pytest.approx(nominal.k2 * nominal.tau_max / nominal.lam ** 2)
    assert static_bound(nominal) == pytest.approx(lin, rel=0.01)       # small-angle agreement
    assert bang_bang_bound(nominal) <= static_bound(nominal) + 1e-9    # friction/back-EMF only reduce it
    b = [bang_bang_bound(nominal.with_(I_max=nominal.I_max * s)) for s in (0.5, 1.0, 1.5)]
    assert b[0] < b[1] < b[2]
    assert linear_bound(nominal, theta_dot0=0.2) < lin < linear_bound(nominal, theta_dot0=-0.2)
    assert bang_bang_bound(nominal, delay_s=0.02) < bang_bang_bound(nominal)


def test_metrics_on_synthetic_episode():
    t = np.arange(0, 2.01, 0.01)
    th = np.radians(np.where(t < 0.5, 3.0, 0.2))
    n = len(t) - 1
    r = EpisodeResult("x", 0, {}, t, th, th, np.full_like(t, 10.0), np.full(n, 0.5), np.full(n, 0.5),
                      np.full(n, 1.0), np.zeros(n, bool), np.ones(n), np.full(n, 2.0), np.full(n, 1.0), False)
    m = metrics(r, 0.01, 420.0)
    assert m["success"] and m["settle_time"] == pytest.approx(0.5)
    assert m["effort"] == pytest.approx(0.25) and m["total_variation_per_s"] == pytest.approx(0.5 / 2.0)
    assert m["energy_elec_J"] == pytest.approx(2.0 * n * 0.01) and m["peak_omega"] == 10.0


def test_wilson_interval():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson(10, 10)[1] == 1.0


def test_evaluation_seeds_are_separate_from_training():
    for sc in build().values():
        assert all(seed >= EVAL_SEED_BASE for seed, _, _ in sc["episodes"])


def test_suite_is_reproducible():
    from rwrl.controllers import LQRController
    f = {"lqr": LQRController}
    a = summarize_suite(run_suite(f, quick=True, only=["E2_sensor_noise", "E8_push"]))
    b = summarize_suite(run_suite(f, quick=True, only=["E2_sensor_noise", "E8_push"]))
    assert a == b


def test_failure_classification_mirrors_negative_starts():
    from rwrl.feasibility import episode_bound
    nom = rwrl.rwp.load("illustrative_v0.toml").with_(y_c=0.001)
    pos = episode_bound({"theta0": 0.03, "theta_dot0": 0.1, "delay": 1, "params": nom})
    neg = episode_bound({"theta0": -0.03, "theta_dot0": -0.1, "delay": 1, "params": nom.with_(y_c=-0.001)})
    assert pos == pytest.approx(neg, abs=1e-6)        # mirror image -> same bound
