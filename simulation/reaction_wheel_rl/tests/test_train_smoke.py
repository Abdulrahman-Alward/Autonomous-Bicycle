"""End-to-end pipeline check on a tiny budget (a few hundred steps; the model learns nothing useful).

Checks reproducibility, saved artefacts, export parity and the comparison script. The comparison
uses E1 only, on an untrained smoke model; its numbers are discarded.
"""
import json
import sys
from pathlib import Path

import pytest
from stable_baselines3 import PPO

from rwrl.rl.train import load_train_config, train

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def smoke_config():
    tc = load_train_config()
    tc["env"]["overrides"] = {"sim": {"episode_steps": 50}}
    tc["ppo"].update(n_envs=2, vec_env="dummy", n_steps=64, batch_size=64, n_epochs=1)
    tc["training"].update(checkpoint_every=128)
    tc["validation"].update(every=128, episodes=2, workers=1)
    return tc


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("runs")
    tc = smoke_config()
    m1 = train(0, 256, base / "a" / "seed_0", tc, "a")
    m2 = train(0, 256, base / "b" / "seed_0", tc, "b")
    return base, m1, m2


def test_artifacts_and_metadata(runs):
    base, m1, _ = runs
    d = base / "a" / "seed_0"
    for f in ("run.json", "progress.csv", "monitor.csv", "validation.csv", "best.zip", "final.zip"):
        assert (d / f).exists(), f
    assert sorted(p.name for p in (d / "checkpoints").iterdir()) == ["step_128.zip", "step_256.zip"]
    meta = json.loads((d / "run.json").read_text())
    for k in ("train_config", "env_config", "versions", "rwrl_source_hash", "rwp_source_hash", "param_file_hash",
              "training_env_seeds", "validation_seeds", "wall_seconds", "steps_per_second_overall"):
        assert k in meta
    assert meta["training_env_seeds"] == [0, 1] and meta["illustrative"] is True
    assert len(meta["validation_history"]) == 2


def test_same_seed_reproduces_parameters(runs):
    base, _, _ = runs
    p1 = PPO.load(base / "a" / "seed_0" / "final.zip").policy.state_dict()
    p2 = PPO.load(base / "b" / "seed_0" / "final.zip").policy.state_dict()
    assert all((p1[k] == p2[k]).all() for k in p1)


def test_export_parity_on_trained_model(runs):
    from export_policy import export
    base, _, _ = runs
    rep, n, macs = export(base / "a" / "seed_0", "best")
    assert rep["ok"], rep
    assert n == 5 * 64 + 64 + 64 * 64 + 64 + 64 + 1 and macs == 5 * 64 + 64 * 64 + 64


def test_comparison_script_runs(runs, tmp_path):
    import eval_policies
    base, _, _ = runs
    eval_policies.main([str(base / "a"), "--quick", "--only", "E1_initial_lean", "--workers", "4",
                        "--out", str(tmp_path / "cmp")])
    text = (tmp_path / "cmp" / "summary.md").read_text()
    assert "ppo_s0" in text and "lqr_tuned" in text and "lqr_lowpass" in text and "lqg" in text
    assert "identical within 1e-3 in every episode: True" in text and "same success/failure outcome" in text
