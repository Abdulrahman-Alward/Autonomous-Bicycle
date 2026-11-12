"""The robustness suite is separate from training, validation and E1-E9, and every scenario is runnable."""
import sys
from pathlib import Path

import pytest

import rwrl
from rwrl.rl.train import load_train_config, training_env_seeds, validation_seeds
from rwrl.robustness import ROBUST_SEED_BASE, build
from rwrl.scenarios import build as build_eval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_seeds_unique_and_separate():
    S = build()
    seeds = [s for sc in S.values() for s, _, _ in sc["episodes"]]
    assert len(seeds) == len(set(seeds)) and min(seeds) >= ROBUST_SEED_BASE
    tc = load_train_config()
    train = {s for seed in tc["training"]["seeds"] for s in training_env_seeds(tc, seed)}
    ev = {s for sc in build_eval().values() for s, _, _ in sc["episodes"]}
    assert not set(seeds) & (train | set(validation_seeds(tc)) | ev)
    assert max(ev) < ROBUST_SEED_BASE


def test_contains_required_diagnostics():
    S = build()
    assert S["R1_long_60s"]["horizon_s"] == 60 and S["R2_long_120s"]["horizon_s"] == 120
    for prefix in ("G1_params", "G2_friction", "G3_com", "G4_noise", "G5_bias", "G6_delay", "G7_push"):
        assert sum(k.startswith(prefix) for k in S) == 2, prefix


@pytest.mark.parametrize("name", list(build(quick=True)))
def test_every_scenario_runs(name):
    from eval_robustness import run_one
    sc = build(quick=True)[name]
    sc = dict(sc, horizon_s=0.5)                        # short smoke episode
    row = run_one((name, sc, ("lqr_tuned", "lqr", {}), sc["episodes"][0]))
    assert row["controller"] == "lqr_tuned" and row["duration_s"] <= 0.5 + 1e-9
    if name.startswith("G6"):
        env = rwrl.ReactionWheelBalanceEnv(overrides=sc["overrides"])
        env.reset(seed=sc["episodes"][0][0], options=sc["episodes"][0][1])
        assert env.episode["delay"] == sc["episodes"][0][2]["delay_steps"]
