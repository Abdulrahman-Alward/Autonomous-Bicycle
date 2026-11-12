"""Provisional v2 retraining (#79): frozen selection rule, seed separation, paired episodes, no-overwrite guards,
and the selection/comparison pipeline end to end on a tiny model in a temporary folder."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

import rwrl
from rwrl.rl import devcompare, selection as S
from rwrl.rl.train import env_config, load_train_config, training_env_seeds, validation_seeds
from rwrl.scenarios import EVAL_SEED_BASE

ROOT = Path(__file__).resolve().parents[1]
RC = S.load_retrain_config()
V1_BEST = ROOT / "runs" / "ppo" / "main_rewardB" / "seed_0" / "best.zip"


# ---------------------------------------------------------------- frozen configuration
def test_frozen_rule_values():
    s = RC["selection"]
    assert s["ratio"] == 1.5 and s["success_margin"] == 0.02 and s["delays"] == [1, 2, 3]
    floors = {c["metric"]: c["floor"] for c in s["checks"]}
    assert floors["max_window_saturated_frac"] == 0.05 and floors["strong_reversals_per_s"] == 0.5
    assert set(floors) == {"max_window_saturated_frac", "strong_reversals_per_s", "energy_copper_J", "final_omega"}
    assert "chatter" not in json.dumps(s["checks"])                       # the provisional rule is never a criterion
    assert RC["meta"]["stage"] == "provisional" and RC["meta"]["simulation_only"] is True
    assert RC["training"]["config"] == "train_ppo_v2.toml" and RC["training"]["main_seeds"] == [0, 1, 2, 3, 4]
    assert RC["training"]["pilot_timesteps"] == 200_000 and RC["training"]["main_timesteps"] == 3_000_000


def test_seed_ranges_are_separated():
    tc = load_train_config(ROOT / "configs" / RC["training"]["config"])
    train = {s for seed in RC["training"]["main_seeds"] for s in training_env_seeds(tc, seed)}
    sel, dev = set(S.selection_seeds(RC)), set(S.development_seeds(RC))
    assert sel == set(validation_seeds(tc))                               # selection = training-validation seeds
    assert not (dev & sel) and not (dev & train) and not (sel & train)
    assert max(dev | sel | train) < EVAL_SEED_BASE                         # never E1-E9 / robustness / QA / demos


def test_v2_training_conditions_unchanged_by_retraining_config():
    c = S.v2_env_config(RC)
    assert c["observation"]["action_history"] == 3 and c["actuator"]["delay_steps_max"] == 3
    assert c["actuator"]["lag_tau_max"] == 0.005 and c["reward"]["reference"] == "equilibrium"


def test_selection_hash_detects_any_change():
    rc = copy.deepcopy(RC)
    h = S.selection_hash(rc)
    rc["selection"]["checks"][0]["floor"] = 0.06
    assert S.selection_hash(rc) != h


# ---------------------------------------------------------------- the rule on synthetic summaries
def summ(success=(0.95, 0.95, 0.95), ret=900.0, sat=(0.01, 0.02, 0.02), rev=(0.1, 0.2, 0.2), energy=10.0, omega=20.0,
         chatter=0.0):
    return {str(d): {"episodes": 100, "success": success[i], "return": ret, "max_window_saturated_frac": sat[i],
                     "strong_reversals_per_s": rev[i], "energy_copper_J": energy, "final_omega": omega,
                     "chatter_diag_trip": chatter} for i, d in enumerate((1, 2, 3))}


REF = summ(sat=(0.02, 0.04, 0.10), rev=(0.1, 0.2, 1.0), energy=10.0, omega=20.0)


def test_limits_use_ratio_or_floor():
    lim = {(L["metric"], tuple(L["delays"])): L["limit"] for L in S.limits(REF, RC["selection"])}
    assert lim[("max_window_saturated_frac", (2,))] == pytest.approx(0.06)      # 1.5 x 0.04 > floor 0.05
    assert lim[("max_window_saturated_frac", (3,))] == pytest.approx(0.15)
    assert lim[("strong_reversals_per_s", (2,))] == pytest.approx(0.5)          # floor: 1.5 x 0.2 = 0.3 < 0.5
    assert lim[("strong_reversals_per_s", (3,))] == pytest.approx(1.5)
    assert lim[("energy_copper_J", (1, 2, 3))] == pytest.approx(15.0) and lim[("final_omega", (1, 2, 3))] == pytest.approx(30.0)
    assert ("max_window_saturated_frac", (1,)) not in lim                       # oscillation checked at delays 2-3 only


def test_highest_return_that_passes_both_gates_is_selected():
    c = {"step_100000": summ(ret=950, sat=(0.0, 0.3, 0.4)),          # best return but oscillates -> step 2 fails
         "step_200000": summ(ret=920),
         "step_300000": summ(ret=930, energy=16.0),                  # energy above 1.5 x LQR
         "final": summ(ret=910)}
    d = S.apply_rule(c, REF, RC["selection"])
    assert d["selected"] == "step_200000" and not d["fallback"] and d["n_passing"] == 2


def test_balancing_gate_margin_handles_rounding():
    c = {"a": summ(success=(0.95, 0.95, 0.95), ret=900), "b": summ(success=(0.99, 0.93, 0.97), ret=990),
         "c": summ(success=(0.99, 0.92, 0.99), ret=999)}
    d = S.apply_rule(c, REF, RC["selection"])
    assert d["candidates"]["b"]["step1_balancing"] and not d["candidates"]["c"]["step1_balancing"]
    assert d["selected"] == "b"


def test_fallback_is_flagged_never_hidden():
    c = {"a": summ(ret=900, sat=(0, 0.5, 0.5)), "b": summ(ret=950, rev=(0, 3, 3)), "c": summ(success=(0.5,) * 3, ret=999)}
    d = S.apply_rule(c, REF, RC["selection"])
    assert d["fallback"] and d["selected"] == "b" and d["status"].startswith("FAILED")


def test_tie_breaks_then_chatter_diagnostic_ignored():
    c = {"a": summ(ret=900, success=(0.95, 0.94, 0.95)), "b": summ(ret=900, success=(0.96, 0.96, 0.96), energy=12),
         "c": summ(ret=900, success=(0.96, 0.96, 0.96), energy=11)}
    assert S.apply_rule(c, REF, RC["selection"])["selected"] == "c"
    c2 = {k: copy.deepcopy(v) for k, v in c.items()}
    for v in c2["c"].values():
        v["chatter_diag_trip"] = 1.0
    assert S.apply_rule(c2, REF, RC["selection"])["selected"] == "c"


# ---------------------------------------------------------------- paired episodes for 5- and 6-input policies
def test_policy_width_changes_only_the_observation():
    cfg = S.v2_env_config(RC)
    e5 = rwrl.ReactionWheelBalanceEnv(config=S.config_for_obs_dim(cfg, 5))
    e6 = rwrl.ReactionWheelBalanceEnv(config=S.config_for_obs_dim(cfg, 6))
    assert e5.observation_space.shape == (5,) and e6.observation_space.shape == (6,)
    for s in list(range(50)) + S.development_seeds(RC)[:20]:
        a, b = e5.reset(seed=s, options={"delay": 3})[1]["episode"], e6.reset(seed=s, options={"delay": 3})[1]["episode"]
        assert all(a[k] == b[k] for k in ("entropy", "delay", "lag_tau", "deadband", "push", "theta0", "theta_bias"))
        assert a["params"] == b["params"]
    o = devcompare.condition_options({"name": "C1_v1_conditions", "delay": 1, "lag_tau": 0.0})
    assert e6.reset(seed=950_000, options=o)[1]["episode"]["lag_tau"] == 0.0


# ---------------------------------------------------------------- guards
def _fake_run(tmp_path, name, version):
    sd = tmp_path / name / "seed_0"
    sd.mkdir(parents=True)
    (sd / "run.json").write_text(json.dumps({"train_config": {"meta": {"version": version}}, "wall_seconds": 1}))
    return tmp_path / name


def test_original_runs_are_refused(tmp_path):
    for name in S.PROTECTED_RUNS:
        with pytest.raises(PermissionError):
            S.check_v2_run(_fake_run(tmp_path, name, "v2"))
    with pytest.raises(PermissionError):
        S.check_v2_run(_fake_run(tmp_path, "some_v1_run", None))


def test_reference_required_and_frozen(tmp_path):
    with pytest.raises(FileNotFoundError):
        S.load_reference(RC, tmp_path)
    S.reference_path(tmp_path).write_text(json.dumps({"selection_hash": "changed"}))
    with pytest.raises(RuntimeError, match="must not be adjusted"):
        S.load_reference(RC, tmp_path)
    with pytest.raises(FileExistsError):
        S.make_reference(RC, runs_root=tmp_path, results_root=tmp_path)


def test_reference_refused_after_training_started(tmp_path):
    (tmp_path / "runs" / RC["training"]["pilot_run"] / "seed_0").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="precede training"):
        S.make_reference(RC, runs_root=tmp_path / "runs", results_root=tmp_path / "results")


# ---------------------------------------------------------------- end to end (temporary folder only)
@pytest.mark.skipif(not V1_BEST.exists(), reason="main_rewardB run not present")
def test_selection_and_comparison_pipeline_end_to_end(tmp_path):
    """Reference -> tiny v2 training -> frozen selection -> reselection refused -> comparison (5- and 6-input)."""
    from rwrl.rl.train import train
    rc = copy.deepcopy(RC)
    rc["selection"]["episodes"] = 2
    rc["training"].update(main_run="v2_main", main_seeds=[0], main_timesteps=128)
    tc = load_train_config(ROOT / "configs" / rc["training"]["config"])
    tc["env"]["overrides"] = {**tc["env"]["overrides"], "sim": {"episode_steps": 40}}
    tc["ppo"].update(n_envs=2, vec_env="dummy", n_steps=64, batch_size=64, n_epochs=1)
    tc["training"].update(checkpoint_every=64)
    tc["validation"].update(every=10_000, episodes=2, workers=1)
    runs, res = tmp_path / "runs", tmp_path / "results"
    ref = S.make_reference(rc, runs_root=runs, results_root=res, cfg=env_config(tc))
    assert ref["episode_steps"] == 40 and set(ref["summary"]) == {"1", "2", "3"}
    train(0, 128, runs / "v2_main" / "seed_0", tc, "v2_main")
    rep = S.select_run(runs / "v2_main", rc, results_root=res)
    sd = runs / "v2_main" / "seed_0"
    d = json.loads((sd / "selection.json").read_text())
    assert d["n_candidates"] == 3 and (sd / "selected.zip").read_bytes() == (sd / d["selected_file"]).read_bytes()
    assert rep["seeds"]["seed_0"]["selected"] == d["selected"] and d["label"] == S.LABEL
    with pytest.raises(FileExistsError, match="reselection"):
        S.select_run(runs / "v2_main", rc, results_root=res)
    # the comparison refuses an incomplete or pilot run, then runs once on the "main" run
    with pytest.raises(PermissionError):
        devcompare.compare(runs / "v2_main", rc={**rc, "training": {**rc["training"], "main_timesteps": 10**9}},
                           runs_root=ROOT / "runs" / "ppo", results_root=res)
    out = devcompare.compare(runs / "v2_main", rc=rc, runs_root=ROOT / "runs" / "ppo", results_root=res,
                             seeds=[960_000, 960_001], episode_steps=40)
    assert set(out["groups"]["v1"]) == {f"v1_s{s}" for s in range(5)} and out["groups"]["v2_selected"] == ["v2_selected_s0"]
    assert {"H1", "H2", "H3"} == set(out["hypotheses"]) and "lqg" in out["summary"]
    assert (res / "comparison" / "v2_main" / "report.md").read_text().count("PROVISIONAL") >= 1
    with pytest.raises(FileExistsError):
        devcompare.compare(runs / "v2_main", rc=rc, runs_root=ROOT / "runs" / "ppo", results_root=res,
                           seeds=[960_000], episode_steps=40)
    assert np.isfinite(out["summary"]["v1_s0"]["C4_delay3"]["energy_copper_J"])
