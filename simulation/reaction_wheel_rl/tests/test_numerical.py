"""Numerical stability, and that the environment does not alter the verified rwp dynamics."""
import numpy as np

import rwrl
from conftest import rollout


def test_long_bang_bang_episodes_stay_finite():
    e = rwrl.ReactionWheelBalanceEnv(overrides={"init": {"theta0_max_deg": 0.0}})
    rng = np.random.default_rng(0)
    for seed in range(5):
        out = rollout(e, rng.choice([-1.0, 1.0], 3000), seed)
        assert np.all(np.isfinite(np.array(out["x"])))
        assert np.all(np.isfinite(np.array(out["obs"])))


def test_env_matches_rwp_reference_integration():
    """Clean env, no delay, random ZOH duties: state equals rwp.simulate with the same schedule."""
    e = rwrl.ReactionWheelBalanceEnv(overrides=rwrl.clean_overrides())
    acts = np.random.default_rng(2).uniform(-0.5, 0.5, 60)
    out = rollout(e, acts, 0, {"theta0": 0.005, "delay": 0})
    n = len(out["info"])
    t = np.arange(n + 1) * e.dt
    ref = rwrl.rwp.simulate(e.nominal, [0.005, 0, 0, 0], rwrl.rwp.Schedule.zoh(acts[:n], e.dt), t[-1],
                            mode="voltage", t_eval=t, stop_at_limit=False, rtol=1e-12, atol=1e-14)
    xs = np.array(out["x"])
    assert np.max(np.abs(xs[:, 0] - ref.theta)) / np.ptp(ref.theta) < 1e-6
    assert np.max(np.abs(xs[:, 3] - ref.omega)) / max(np.ptp(ref.omega), 1e-9) < 1e-6
