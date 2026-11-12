"""Held-out comparison #80: frozen suites untouched, separated seeds, disclosed exposure, identical episodes for 5- and
6-input policies, baseline invariance, statistics, plant-based hazard label, labels, guards, and a smoke run
in a temporary folder (seeds shifted out of every held-out range).

No test simulates or resets a held-out seed. The held-out guard is installed for the whole test session when this
module is imported (any env.reset with a seed in [seeds] heldout_range raises before the reset happens), and the
guard tests use a synthetic range outside every held-out seed."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

import rwrl
from rwrl import robustness, scenarios
from rwrl.rl import heldout as H
from rwrl.rl.selection import config_for_obs_dim
from rwrl.scenarios import resolve_options

ROOT = Path(__file__).resolve().parents[1]
CC = H.load_compare_config()
BLOCKS = H.build_blocks(CC)                                          # definitions only; no episode is simulated
SMOKE = H.build_blocks(CC, shift=CC["seeds"]["smoke_shift"])         # every simulation in these tests uses these seeds
HAVE_RUNS = all(p.exists() for p in H.policy_paths(CC).values())
HELDOUT = H.heldout_range(CC)
if __import__("multiprocessing").current_process().name == "MainProcess":
    H.install_reset_guard(HELDOUT)                                   # session-wide parent guard (workers get theirs from _init_worker)


# ---------------------------------------------------------------- frozen suites and fresh seeds
def test_fresh_replicas_differ_from_frozen_suites_only_in_seeds():
    for blk, frozen, old, new in (("FE", scenarios.build(False), H.OLD_EVAL_BASE, CC["seeds"]["fresh_eval_base"]),
                                  ("FR", robustness.build(False), H.OLD_ROBUST_BASE, CC["seeds"]["fresh_robust_base"])):
        assert set(BLOCKS[blk]) == set(frozen)
        for name, sc in frozen.items():
            got = BLOCKS[blk][name]
            assert got["horizon_s"] == sc["horizon_s"] and got["cfg"] == H._env_default(sc["overrides"])
            assert [(s - new + old, o, lab) for s, o, lab in got["episodes"]] == sc["episodes"]
    assert [sc["episodes"] for sc in BLOCKS["S"].values()] == [sc["episodes"] for sc in scenarios.build(False).values()]


def test_frozen_suites_unchanged():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tsf", Path(__file__).with_name("test_scenarios_frozen.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.fingerprint(False) == m.FULL                                # E1-E9 untouched by #80


def test_deterministic_scenarios_are_identical_replays():
    """E1 and E5 have no randomness: the fresh seeds replay the seen episodes exactly (so they are not fresh)."""
    assert set(CC["blocks"]["FE"]["deterministic_replays"]) == {"E1_initial_lean", "E5_motor_saturation"}
    for name in CC["blocks"]["FE"]["deterministic_replays"]:
        env = rwrl.ReactionWheelBalanceEnv(config=BLOCKS["FE"][name]["cfg"])
        (s_new, o, _), (s_old, _, _) = SMOKE["FE"][name]["episodes"][0], BLOCKS["S"][name]["episodes"][0]
        trajs = []
        for s in (s_new, s_old):
            obs, _ = env.reset(seed=s, options={**resolve_options(o, env.nominal), "episode_steps": 100})
            xs = [obs]
            for _ in range(100):
                obs, *_ = env.step([0.2])
                xs.append(obs)
            trajs.append(np.array(xs))
        assert np.array_equal(trajs[0], trajs[1])


def test_primary_seeds_are_separated_from_every_other_use():
    prim = H.all_seeds(BLOCKS)
    assert min(prim) >= 4_000_000 and max(prim) < 4_500_000 and all(HELDOUT[0] <= s < HELDOUT[1] for s in prim)
    used = set(range(0, 50_000)) | set(range(900_000, 900_200)) | set(range(950_000, 950_200)) \
        | set(range(1_000_000, 1_001_000)) | set(range(2_000_000, 2_030_000)) | set(range(3_000_000, 3_000_100)) \
        | set(range(3_100_000, 3_100_100))
    assert not prim & used
    for lo in (5_100_000, 7_000_000, 9_000_000, 9_100_000):          # NN2 fresh test, demos
        assert all(not lo <= s < lo + 100_000 for s in prim)
    sb = H.build_blocks(CC, shift=CC["seeds"]["smoke_shift"])
    smoke_primary, smoke_s = H.all_seeds(sb), H.all_seeds(sb, ("S",))
    assert min(smoke_primary) >= 8_000_000 and max(smoke_primary) < 8_500_000      # smoke never touches held-out seeds
    assert min(smoke_s) >= 5_000_000 and max(smoke_s) < 5_001_000                  # below the NN2 blocks (5.1M+)


def test_block_sizes_match_the_plan():
    n = {b: sum(len(sc["episodes"]) for sc in blk.values()) for b, blk in BLOCKS.items()}
    assert n == {"FE": 556, "D": 2400, "FR": 830, "C": 700, "S": 556}
    assert {sc["episodes"][0][1].get("lag_tau") for k, sc in BLOCKS["D"].items() if k.endswith("lag0")} == {0.0}
    assert all("lag_tau" not in sc["episodes"][0][1] for k, sc in BLOCKS["D"].items() if k.endswith("lag_drawn"))


# ---------------------------------------------------------------- identical episodes for every controller
def _episode_draws(env, seed, opts, steps=20):
    _, info = env.reset(seed=seed, options={**resolve_options(opts, env.nominal), "episode_steps": steps})
    e = info["episode"]
    return {k: e[k] for k in ("entropy", "params", "delay", "lag_tau", "deadband", "push", "theta0", "theta_bias", "gyro_bias")}


def test_5_and_6_input_policies_see_identical_episodes_in_every_block():
    for blk in H.PRIMARY_BLOCKS + ("S",):
        for name, sc in SMOKE[blk].items():
            e5 = rwrl.ReactionWheelBalanceEnv(config=config_for_obs_dim(sc["cfg"], 5))
            e6 = rwrl.ReactionWheelBalanceEnv(config=config_for_obs_dim(sc["cfg"], 6))
            assert e5.observation_space.shape == (5,) and e6.observation_space.shape == (6,)
            for seed, opts, _ in sc["episodes"][:2]:
                assert _episode_draws(e5, seed, opts) == _episode_draws(e6, seed, opts), (blk, name)


def test_baselines_identical_with_2_or_3_command_history():
    from rwrl.evaluate import run_episode
    from rwrl.registry import baseline_specs, make_controller
    for blk, sc_name in (("D", "D_delay2_lag_drawn"), ("FE", "E2_sensor_noise"), ("C", "C_push12_delay1"), ("FR", "G4_noise_2x")):
        sc = SMOKE[blk][sc_name]
        seed, opts, _ = sc["episodes"][0]
        for name in ("lqr_tuned", "lqg"):
            acts = []
            for H_ in (2, 3):
                c = copy.deepcopy(sc["cfg"])
                c["observation"]["action_history"] = H_
                env = rwrl.ReactionWheelBalanceEnv(config=c)
                ctrl = make_controller(next(s for s in baseline_specs() if s[0] == name), env)
                acts.append(run_episode(env, ctrl, seed, {**resolve_options(opts, env.nominal), "episode_steps": 300}).action)
            assert seed >= 8_000_000 and np.array_equal(acts[0], acts[1]), (sc_name, name)


# ---------------------------------------------------------------- in / out of distribution labels
@pytest.mark.parametrize("fam,blk,sc,lab,want", [
    ("v1", "D", "D_delay1_lag0", {"delay_steps": 1, "arm": "lag0"}, "in"),
    ("v1", "D", "D_delay1_lag_drawn", {"delay_steps": 1, "arm": "lag_drawn"}, "ood"),
    ("v2", "D", "D_delay3_lag_drawn", {"delay_steps": 3, "arm": "lag_drawn"}, "in"),
    ("v2", "D", "D_delay0_lag0", {"delay_steps": 0, "arm": "lag0"}, "ood"),
    ("v2", "D", "D_delay4_lag0", {"delay_steps": 4, "arm": "lag0"}, "ood"),
    ("lqr_tuned", "D", "D_delay2_lag0", {"delay_steps": 2, "arm": "lag0"}, "ood"),
    ("v2", "FE", "E7_out_of_distribution", {"index": 0}, "ood"),
    ("v1", "FE", "E4_delay", {"delay_steps": 1, "theta0_deg": 2}, "in"),
    ("v1", "FE", "E3_imu_bias", {"theta_bias_deg": 2.5}, "ood"),
    ("v2", "FE", "E1_initial_lean", {"theta0_deg": 5.5}, "ood"),
    ("v2", "FE", "E1_initial_lean", {"theta0_deg": 5.0}, "in"),
    ("v2", "FE", "E8_push", {"impulse_mNms": 12}, "ood"),
    ("v2", "FR", "G6_delay_3steps", {"delay_steps": 3}, "in"),
    ("v1", "FR", "G6_delay_3steps", {"delay_steps": 3}, "ood"),
    ("v2", "FR", "G1_params_30pct", {"index": 0}, "ood"),
    ("v1", "FR", "R1_long_60s", {"index": 0}, "in"),
    ("v2", "C", "C_push12_delay1", {"delay_steps": 1, "push_set": "push12_delay1"}, "ood"),
])
def test_distribution_labels(fam, blk, sc, lab, want):
    assert H.distribution_label(fam, blk, sc, lab) == want


# ---------------------------------------------------------------- statistics
def test_holm_matches_hand_calculation():
    adj = H.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.20})
    assert adj == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.20})


def test_exact_permutation_p():
    assert H.permutation_p_less([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == pytest.approx(1 / 252)
    assert H.permutation_p_less([6, 7, 8, 9, 10], [1, 2, 3, 4, 5]) == pytest.approx(1.0)


def test_newcombe_paired_interval_properties_and_coverage():
    lo, hi = H.newcombe_paired_counts(180, 0, 0, 20, z=1.96)
    assert lo < 0 < hi or (lo <= 0 <= hi)
    l1, h1 = H.newcombe_paired_counts(150, 10, 3, 37, z=1.96)
    l2, h2 = H.newcombe_paired_counts(150, 3, 10, 37, z=1.96)
    assert l1 == pytest.approx(-h2) and h1 == pytest.approx(-l2)        # symmetric in the two controllers
    rng = np.random.default_rng(1)
    p = np.array([0.80, 0.03, 0.07, 0.10])                              # both, ref only, new only, neither
    truth, hit = p[2] - p[1], 0
    for _ in range(2000):
        a, b, c, d = rng.multinomial(200, p)
        lo, hi = H.newcombe_paired_counts(a, b, c, d, z=1.96)
        hit += lo <= truth <= hi
    assert hit / 2000 >= 0.94                                            # at or near the nominal 95 %


def test_bootstrap_noninferiority():
    ok = H.bootstrap_noninferiority(np.zeros(300), 0.02, 2000, 0)
    assert ok["lower95_one_sided"] == 0.0 and ok["p_value"] < 0.001
    bad = H.bootstrap_noninferiority(np.full(300, -0.1), 0.02, 2000, 0)
    assert bad["p_value"] > 0.99


def test_cluster_bootstrap_reflects_seed_variation():
    D = np.zeros((5, 200))
    D[4] = 10.0                                                         # one seed differs: episodes alone hide it
    lo, hi = H.cluster_bootstrap_ci(D, 4000, 0)
    assert lo <= 0.5 and hi >= 5.0
    lo2, hi2 = H.cluster_bootstrap_ci(np.ones((5, 200)), 1000, 0)
    assert lo2 == hi2 == 1.0


# ---------------------------------------------------------------- plant-based hazard label
HZ = {k: CC["blocks"]["C"][k] for k in ("window_s", "near_limit_frac", "near_limit_share", "reversal_level_frac",
                                         "min_current_reversals")}


def test_plant_hazard_label():
    t = np.arange(1000) * 0.01
    osc = 2.0 * np.sign(np.sin(2 * np.pi * 5 * t))                      # 5 Hz full-current oscillation, I_max = 2 A
    hz, onset = H.plant_hazard(osc, 2.0, 0.01, HZ)
    assert hz and onset == pytest.approx(2.0, abs=0.05)
    push = np.r_[np.full(50, 2.0), 2.0 * np.exp(-np.arange(950) / 30.0)]  # one strong push recovery
    assert H.plant_hazard(push, 2.0, 0.01, HZ) == (False, None)
    noise = 0.3 * np.random.default_rng(0).standard_normal(1000)        # small current noise around zero
    assert H.plant_hazard(noise, 2.0, 0.01, HZ) == (False, None)
    import inspect
    assert "action" not in inspect.signature(H.plant_hazard).parameters  # never reads the command


# ---------------------------------------------------------------- guards
def test_secondary_rows_never_enter_confirmatory_analysis():
    with pytest.raises(ValueError, match="secondary"):
        H.evaluate_confirmatory([{"block": "S"}], CC)


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_freeze_guards(tmp_path):
    fz = tmp_path / "freeze.json"
    with pytest.raises(FileNotFoundError):
        H.check_freeze(CC, fz)
    H.write_freeze(CC, fz)
    H.check_freeze(CC, fz)
    with pytest.raises(FileExistsError):
        H.write_freeze(CC, fz)
    changed = tmp_path / "compare_v80.toml"
    changed.write_text(H.COMPARE_CONFIG.read_text().replace("P1b_max_strong_reversals = 0.5", "P1b_max_strong_reversals = 0.6"))
    with pytest.raises(RuntimeError, match="changed"):
        H.check_freeze(CC, fz, config_path=changed)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError, match="once"):
        H.run_all(CC, out_dir=tmp_path / "out", freeze_path=fz, smoke=True)


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_only_frozen_policy_files_are_loaded():
    paths = H.policy_paths(CC)
    assert {p.name for k, p in paths.items() if k.startswith("v1")} == {"best.zip"}
    assert {p.name for k, p in paths.items() if k.startswith("v2")} == {"selected.zip"}
    assert {p.parent.parent.name for p in paths.values()} == {"main_rewardB", "v2_main"}
    t = H.controller_table(CC)
    assert {k: v[1]["obs_dim"] for k, v in t.items() if v[0] == "actor"} == {**{f"v1_s{s}": 5 for s in range(5)},
                                                                            **{f"v2_s{s}": 6 for s in range(5)}}


# ---------------------------------------------------------------- smoke run (temporary folder, shifted seeds)
@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_serial_and_parallel_runs_are_identical():
    table = H.worker_table(CC, H.controller_table(CC))
    blocks = H.build_blocks(CC, shift=CC["seeds"]["smoke_shift"])
    cfgs, jobs = H.build_jobs(blocks, table["ctrls"], ("D", "C"), max_episodes=1, max_steps=120)
    table["cfgs"] = cfgs
    jobs = jobs[::7]
    a = H.run_jobs(jobs, table, workers=1)
    b = H.run_jobs(jobs, table, workers=2)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_smoke_run_end_to_end(tmp_path):
    fz = tmp_path / "freeze.json"
    H.write_freeze(CC, fz)
    res = H.run_all(CC, out_dir=tmp_path / "out", freeze_path=fz, workers=2, smoke=True, smoke_episodes=2,
                    smoke_steps=300, determinism_jobs=12, include_secondary=True)
    out = tmp_path / "out"
    assert res["smoke"] and res["determinism_check"]["mismatches"] == 0
    for b in H.PRIMARY_BLOCKS:
        rows = list(__import__("csv").DictReader(open(out / f"episodes_{b}.csv")))
        assert rows and min(int(r["seed"]) for r in rows) >= 8_000_000            # never a held-out episode
        assert {r["controller"] for r in rows} == {*(f"v1_s{s}" for s in range(5)), *(f"v2_s{s}" for s in range(5)),
                                                   "lqr_tuned", "lqg"}
    assert (out / "secondary_seen" / "episodes_S.csv").exists()
    assert set(res["confirmatory"]) == {"T1", "T2", "T3", "T4", "P1b", "P3"}
    assert all(math.isfinite(res["confirmatory"][t]["p_holm"]) for t in ("T1", "T2", "T3", "T4"))
    assert "by_family" in res["chatter"] and res["episodes"]["S"] > 0
    g = res["summary"]["D"]["D_delay3_lag0"]["groups"]["v2"]
    assert len(g["energy_copper_J"]["per_seed"]) == 5 and "worst" in g["final_omega"]
    first, report = (out / "summary.json").read_text(), (out / "report.md").read_text()
    man = json.loads((out / "manifest.json").read_text())
    assert man["determinism_check"]["mismatches"] == 0 and man["exposure"] == CC["exposure"]
    assert (out / "run_started.json").exists() and all((out / f).exists() for f in ("delay_sweep.png", "success_FE.png"))
    log = [json.loads(x) for x in (tmp_path / CC["run"]["runlog_name"]).read_text().splitlines()]
    assert [e["event"] for e in log] == ["start", "end"] and log[0]["smoke"]
    assert "PROVISIONAL" in report and "Holm" in report and "Exposure of held-out episodes" in report
    assert "Exposure sensitivity analysis" in report and "NOT completely untouched" in report
    with pytest.raises(FileExistsError):
        H.analyze(out, CC)                                                     # the first summary is written once
    re_res, sub = H.reanalyze(out, CC, freeze_path=fz)                         # statistics only from the saved CSVs
    assert re_res["reanalysis"]["matches_first_summary"] and re_res["reanalysis"]["matches_freeze"]
    assert (out / "summary.json").read_text() == first and (out / "report.md").read_text() == report
    assert sub.parent == out and (sub / "summary_reanalysis.json").exists()
    assert set(res["exposure_sensitivity"]["decisions_primary"]) == set(H.DECISIONS)


# ---------------------------------------------------------------- synthetic rows with known answers
def _row(block, scenario, controller, seed, label, **f):
    fam = H.family_of(controller)
    r = {"block": block, "scenario": scenario, "controller": controller, "family": fam,
         "ppo_seed": int(controller.split("_s")[1]) if fam in H.FAMILIES else -1, "seed": seed,
         "dist": H.distribution_label(fam, block, scenario, label), "label": json.dumps(label, sort_keys=True),
         "failure_class": ""}
    r.update({k: 0.0 for k in H.FIELDS})
    r.update(success=1.0, duration=10.0, chatter_trip_s=math.nan, hazard_onset_s=math.nan, fail_time=math.nan)
    r.update(f)
    return r


CTRLS = [*(f"v1_s{s}" for s in range(5)), *(f"v2_s{s}" for s in range(5)), "lqr_tuned", "lqg"]


def _synthetic(v1_power=4.0, v2_power=1.0, v2_rev=0.05, v1_rev=2.0, lqr_power=1.0):
    rows = []
    for sc, sd in BLOCKS["D"].items():
        for seed, _, lab in sd["episodes"][:20]:
            for c in CTRLS:
                fam = H.family_of(c)
                k = int(c[-1]) if fam in H.FAMILIES else 0
                pw = {"v1": v1_power + 0.1 * k, "v2": v2_power + 0.01 * k}.get(fam, lqr_power)
                rv = {"v1": v1_rev, "v2": v2_rev}.get(fam, 0.1)
                rows.append(_row("D", sc, c, seed, lab, energy_per_s=pw, energy_copper_J=10 * pw,
                                 strong_reversals_per_s=rv, final_omega=20.0))
    for sc, sd in BLOCKS["FE"].items():
        for seed, _, lab in sd["episodes"]:
            for c in CTRLS:
                rows.append(_row("FE", sc, c, seed, lab))
    return rows


def test_in_distribution_set_uses_the_labels():
    rows = _synthetic()
    for ref in ("v1", "lqr_tuned"):
        ind = H.in_distribution_episodes(rows, CC, ref)
        assert len(ind) == 359                                            # 379 named minus 8 E3 (|bias| > 1) and 12 E8 (> 6 mNms)
        lab = {(r["scenario"], r["seed"]): json.loads(r["label"]) for r in rows if r["block"] == "FE"}
        assert all(H.distribution_label(f, "FE", sc, lab[(sc, s)]) == "in" for sc, s in ind for f in ("v2", ref))


def test_confirmatory_logic_on_synthetic_rows():
    good = H.evaluate_confirmatory(_synthetic(), CC)
    assert good["T1"]["p_raw"] == pytest.approx(1 / 252) and good["T2"]["p_raw"] == pytest.approx(1 / 252)
    assert all(good[t]["supported"] for t in ("T1", "T2", "T3", "T4"))
    assert good["T3"]["episodes_in_set"] == 359 and good["T3"]["seeds_non_inferior"] == 5
    assert good["P1b"]["met"] and good["P3"]["met"]                           # v2 power 1.0 <= 1.15 x v1 (4.0)
    bad = H.evaluate_confirmatory(_synthetic(v2_power=3.0, v2_rev=3.0), CC)  # v2 not below 0.5 x v1, more reversals
    assert not bad["T1"]["supported"] and not bad["T2"]["supported"] and not bad["P1b"]["met"]
    # P3: v2 power must be <= 1.15 x v1 at delay 1 and wheel speed within LQR + 5
    assert H.evaluate_confirmatory(_synthetic(v1_power=1.0, v2_power=1.1, lqr_power=1.0), CC)["P3"]["met"]
    assert not H.evaluate_confirmatory(_synthetic(v1_power=1.0, v2_power=1.5, lqr_power=1.0), CC)["P3"]["met"]   # 1.54 > 1.15 x 1.2
    rows = _synthetic()
    for r in rows:
        if r["block"] == "FE" and r["family"] == "v2" and r["scenario"] == "E6_param_uncertainty" and r["seed"] % 4 == 0:
            r["success"] = 0.0                                                # v2 fails 50 of 200 E6 episodes
    nf = H.evaluate_confirmatory(rows, CC)
    assert not nf["T3"]["supported"] and not nf["T4"]["supported"] and nf["T3"]["seeds_non_inferior"] == 0


def test_chatter_evaluation_on_synthetic_rows():
    rows = []
    for i in range(40):
        for c in ("v1_s0", "v2_s0", "lqr_tuned"):
            hz = c == "v1_s0" and i < 20                                       # 20 hazard episodes, all v1
            trip = hz and i < 15 or (c == "lqr_tuned" and i == 39)            # 15 detected, 1 false trip
            rows.append(_row("C", "C_delay2", c, 8_400_000 + i, {"delay_steps": 2}, plant_hazard=float(hz),
                             chatter_trip_s=1.5 if trip else math.nan, hazard_onset_s=2.0 if hz else math.nan))
            rows.append(_row("C", "C_delay1", c, 8_400_000 + i, {"delay_steps": 1}, energy_copper_J=10.0))
    out = H.evaluate_chatter(rows, CC)
    pl = out["plant_label"]
    assert (pl["tp"], pl["fn"], pl["fp"]) == (15, 5, 1) and pl["sensitivity"] == pytest.approx(0.75)
    lo, hi = pl["sensitivity_ci95_episode_cluster"]
    assert lo < 0.75 < hi
    assert out["by_family"]["v1"]["tp"] == 15 and out["by_family"]["lqr_tuned"]["fp"] == 1 and out["by_family"]["v2"]["fp"] == 0
    assert out["hazard_episodes_by_family"]["v1"] == 20
    assert out["delay1_including_push_sets"]["fp"] == 0


def test_episode_cluster_interval_is_wider_than_row_count_suggests():
    rows = [_row("C", "C_delay2", c, 8_400_000 + i, {"delay_steps": 2}, plant_hazard=1.0,
                 chatter_trip_s=1.0 if i % 2 else math.nan) for i in range(20) for c in CTRLS]
    lo, hi = H.episode_cluster_rate_ci(rows, lambda r: not math.isnan(r["chatter_trip_s"]), lambda r: True, 4000, 0)
    from rwrl.evaluate import wilson
    wl, wh = wilson(sum(1 for r in rows if not math.isnan(r["chatter_trip_s"])), len(rows))
    assert (hi - lo) > 1.5 * (wh - wl)                                     # 12 copies of an episode are not 12 observations


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_freeze_detects_changed_code_and_models(tmp_path, monkeypatch):
    import shutil
    code = tmp_path / "code.py"
    code.write_text("x = 1\n")
    monkeypatch.setattr(H, "frozen_code_files", lambda: [code])
    runs = tmp_path / "runs"
    for k, p in H.policy_paths(CC).items():
        dst = runs / p.parent.parent.name / p.parent.name / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
    fz = tmp_path / "freeze.json"
    H.write_freeze(CC, fz, runs_root=runs)
    H.check_freeze(CC, fz, runs_root=runs)
    code.write_text("x = 2\n")
    with pytest.raises(RuntimeError, match="code_sha256"):
        H.check_freeze(CC, fz, runs_root=runs)
    code.write_text("x = 1\n")
    victim = runs / "v2_main" / "seed_3" / "selected.zip"
    victim.write_bytes(victim.read_bytes() + b"\0")
    with pytest.raises(RuntimeError, match="policies_sha256"):
        H.check_freeze(CC, fz, runs_root=runs)


def test_freeze_covers_code_parameters_and_configs():
    names = {str(p) for p in H.frozen_code_files()}
    for must in ("rwrl/rl/heldout.py", "rwrl/compare.py", "rwrl/evaluate.py", "rwrl/env.py", "rwrl/controllers/filtered.py",
                 "rwp/plant.py" if any(n.endswith("rwp/plant.py") for n in names) else "rwp/", "params/illustrative_v0.toml",
                 "scripts/eval_controllers_v80.py", "configs/lqr_tuned.toml"):
        assert any(must in n for n in names), must


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_determinism_mismatch_is_detected():
    table = H.worker_table(CC, H.controller_table(CC))
    cfgs, jobs = H.build_jobs(SMOKE, table["ctrls"], ("D",), max_episodes=1, max_steps=60)
    table["cfgs"] = cfgs
    jobs = jobs[:3]
    rows = H.run_jobs(jobs, table, workers=1)
    assert H.determinism_mismatches(jobs, rows, table, 3)[0] == []
    rows[1] = {**rows[1], "energy_copper_J": rows[1]["energy_copper_J"] + 1e-9}
    assert H.determinism_mismatches(jobs, rows, table, 3)[0] == [1]


def test_power_is_total_energy_over_total_time():
    ok = [{"energy_copper_J": 10.0, "duration": 10.0}] * 8                      # 1 J/s while balancing
    fail = [{"energy_copper_J": 8.0, "duration": 0.5}] * 2                     # short failures at 16 J/s
    assert H.power_ratio_of_sums(ok + fail) == pytest.approx(96 / 81)          # 1.19 J/s
    assert np.mean([r["energy_copper_J"] / r["duration"] for r in ok + fail]) == pytest.approx(4.0)   # what we avoid


def test_chatter_clusters_are_seeds_shared_across_delay_scenarios():
    rows = [_row("C", f"C_delay{d}", "v1_s0", 8_400_000 + i, {"delay_steps": d}, plant_hazard=1.0,
                 chatter_trip_s=1.0 if i < 5 else math.nan) for i in range(10) for d in (1, 2, 3, 4, 5)]
    lo, hi = H.episode_cluster_rate_ci(rows, lambda r: not math.isnan(r["chatter_trip_s"]), lambda r: True, 4000, 0)
    lo1, hi1 = H.episode_cluster_rate_ci([r for r in rows if r["scenario"] == "C_delay1"],
                                         lambda r: not math.isnan(r["chatter_trip_s"]), lambda r: True, 4000, 0)
    assert (hi - lo) == pytest.approx(hi1 - lo1, abs=0.05)                     # 5 delays on one seed add no information


# ---------------------------------------------------------------- exposure disclosure (pre-registered)
def test_exposure_list_is_exactly_the_episodes_the_early_tests_touched():
    ex = CC["exposure"]
    touched = {s for b in H.PRIMARY_BLOCKS for sc in BLOCKS[b].values() for s, _, _ in sc["episodes"][:2]}
    assert H.exposed_seeds(CC) == touched and len(touched) == 60          # reset-only case: episodes 0-1 of every scenario
    (cl,) = ex["closed_loop"]
    assert cl["seed"] == BLOCKS[cl["block"]][cl["scenario"]]["episodes"][cl["episode"]][0] == 4_100_000
    assert set(cl["controllers"]) == {"lqr_tuned", "lqg"} and cl["steps"] == 300
    assert {(o["scenario"], o["seed"]) for o in ex["open_loop"]} == {
        (n, BLOCKS["FE"][n]["episodes"][0][0]) for n in ("E1_initial_lean", "E5_motor_saturation")}
    assert {cl["seed"], *(o["seed"] for o in ex["open_loop"])} <= touched
    assert "never used before" not in H.COMPARE_CONFIG.read_text()


def test_exposure_sensitivity_removes_exposed_seeds_and_flags_changed_decisions():
    rows = _synthetic()
    conf, chat = H.evaluate_confirmatory(rows, CC), H.evaluate_chatter(rows, CC)
    es = H.exposure_sensitivity(rows, CC, conf, chat)
    ex = H.exposed_seeds(CC)
    assert es["rows_removed"] == sum(1 for r in rows if r["seed"] in ex)
    assert es["T3_T4_episodes"] == {"primary": 359, "excluded": 343}       # 8 reset directly + 8 sharing a reset seed
    assert es["changed"] == []
    rows = _synthetic()
    for r in rows:                                                         # v2 fails exactly the exposed T3/T4 episodes
        if r["block"] == "FE" and r["family"] == "v2" and r["seed"] in ex:
            r["success"] = 0.0
    conf, chat = H.evaluate_confirmatory(rows, CC), H.evaluate_chatter(rows, CC)
    es = H.exposure_sensitivity(rows, CC, conf, chat)
    assert not conf["T3"]["supported"] and es["decisions_excluding_exposed"]["T3"]
    assert {"T3", "T4"} <= set(es["changed"])
    md = H.report_md({"label": "x", "smoke": True, "determinism_check": {"mismatches": 0}, "exposure": CC["exposure"],
                      "summary": {}, "confirmatory": conf, "chatter": chat, "exposure_sensitivity": es})
    assert "| T3 (Holm p" in md and "| YES |" in md


# ---------------------------------------------------------------- held-out guard (parent and worker processes)
FAKE = (8_900_000, 8_900_010)                                              # synthetic guarded range, never a held-out seed


def _probe_reset(seed):
    """Worker-side probe: create an environment and reset it with the given seed."""
    env = rwrl.ReactionWheelBalanceEnv()
    env.reset(seed=seed)
    return seed


def test_run_job_refuses_heldout_seed_before_any_lookup():
    H._init_worker({"heldout_range": HELDOUT, "authorized": False})        # no cfgs or ctrls: a broken guard -> KeyError
    with pytest.raises(H.HeldoutSeedRefused):
        H.run_job(("D/x", "lqr_tuned", 4_100_000, {}, 10, {}))
    H._init_worker({})                                                     # no range at all: the guard fails closed
    with pytest.raises(H.HeldoutSeedRefused, match="fails closed"):
        H.run_job(("D/x", "lqr_tuned", 8_100_000, {}, 10, {}))
    H._init_worker({"heldout_range": HELDOUT, "authorized": "yes"})        # only the literal True authorizes
    with pytest.raises(H.HeldoutSeedRefused):
        H.run_job(("D/x", "lqr_tuned", 4_100_000, {}, 10, {}))
    H.install_reset_guard(HELDOUT)


def test_worker_processes_refuse_heldout_seeds():
    table = {"heldout_range": HELDOUT, "authorized": False}
    with pytest.raises(H.HeldoutSeedRefused):
        H.run_jobs([("D/x", "lqr_tuned", 4_100_000, {}, 10, {})], table, workers=2)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(1, initializer=H._init_worker,
                                      initargs=({"heldout_range": FAKE, "authorized": False},)) as pool:
        assert pool.apply(_probe_reset, (8_899_999,)) == 8_899_999        # outside the guarded range: allowed
        with pytest.raises(H.HeldoutSeedRefused):                          # env.reset guard inside the worker
            pool.apply(_probe_reset, (8_900_005,))


def test_parent_reset_guard_is_installed_and_fires_before_reset():
    from rwrl.env import ReactionWheelBalanceEnv
    assert getattr(ReactionWheelBalanceEnv.reset, "_heldout_original", None) is not None
    try:
        H.install_reset_guard(FAKE)
        env = ReactionWheelBalanceEnv()
        with pytest.raises(H.HeldoutSeedRefused):
            env.reset(seed=8_900_003)
        env.reset(seed=8_900_010)                                          # upper end is exclusive
    finally:
        H.install_reset_guard(HELDOUT)


def test_only_run_all_authorizes_heldout_seeds():
    import inspect
    src = inspect.getsource(H)
    assert src.count('["authorized"] =') == 1 and 'table["authorized"] = not smoke' in inspect.getsource(H.run_all)
    assert H.worker_table(CC, {})["authorized"] is False


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_smoke_run_refuses_a_shift_that_hits_heldout_seeds(tmp_path, monkeypatch):
    fz = tmp_path / "freeze.json"
    H.write_freeze(CC, fz)
    cc = copy.deepcopy(CC)
    cc["seeds"]["smoke_shift"] = 0                                        # would make the smoke run use held-out seeds
    monkeypatch.setattr(H, "controller_table", lambda *a, **k: pytest.fail("guard bypassed"))
    with pytest.raises(H.HeldoutSeedRefused):
        H.run_all(cc, out_dir=tmp_path / "out", freeze_path=fz, smoke=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_run_log_refuses_a_second_heldout_run(tmp_path, monkeypatch):
    fz = tmp_path / "freeze.json"
    rec = H.write_freeze(CC, fz)
    log = H.runlog_path(CC, fz)
    log.write_text(json.dumps({"event": "start", "smoke": False, "config_sha256": rec["config_sha256"]}) + "\n")
    monkeypatch.setattr(H, "controller_table", lambda *a, **k: pytest.fail("guard bypassed"))
    monkeypatch.setattr(H, "run_jobs", lambda *a, **k: pytest.fail("guard bypassed"))
    with pytest.raises(FileExistsError, match="runs once"):
        H.run_all(CC, out_dir=tmp_path / "out", freeze_path=fz, smoke=False)
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- freeze contents and re-analysis guards
@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_freeze_records_versions_exposure_and_refuses_overwrite(tmp_path):
    fz = tmp_path / "freeze.json"
    rec = H.write_freeze(CC, fz)
    assert set(rec["software"]) == {"python", "numpy", "scipy", "torch", "stable_baselines3", "gymnasium"}
    assert rec["exposed_seeds_sha256"] and "freeze_file_git_ignored" in rec
    saved = json.loads(fz.read_text())
    saved["software"]["numpy"] = "0.0"
    fz2 = tmp_path / "freeze2.json"
    fz2.write_text(json.dumps(saved))
    with pytest.raises(RuntimeError, match="software"):
        H.check_freeze(CC, fz2)


@pytest.mark.skipif(not HAVE_RUNS, reason="trained policies not present")
def test_reanalysis_refuses_changed_config_foreign_freeze_and_incomplete_folders(tmp_path):
    fz = tmp_path / "freeze.json"
    H.write_freeze(CC, fz)
    H.run_all(CC, out_dir=tmp_path / "out", freeze_path=fz, workers=1, smoke=True, smoke_episodes=1, smoke_steps=60,
              determinism_jobs=2, include_secondary=False)
    out = tmp_path / "out"
    changed = tmp_path / "compare_v80.toml"
    changed.write_text(H.COMPARE_CONFIG.read_text().replace("noninferiority_margin = 0.02", "noninferiority_margin = 0.03"))
    with pytest.raises(RuntimeError, match="changed"):
        H.reanalyze(out, CC, freeze_path=fz, config_path=changed)
    fz2 = tmp_path / "other" / "freeze.json"                              # a re-created freeze (different time stamp)
    H.write_freeze(CC, fz2)
    with pytest.raises(RuntimeError, match="different freeze"):
        H.reanalyze(out, CC, freeze_path=fz2)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="not a complete"):
        H.reanalyze(empty, CC, freeze_path=fz)
    assert not [p for p in out.iterdir() if p.name.startswith("reanalysis_")]


# ---------------------------------------------------------------- non-finite inputs
def test_non_finite_statistical_inputs_are_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        H.permutation_p_less([1, 2, math.nan, 4, 5], [6, 7, 8, 9, 10])
    with pytest.raises(ValueError, match="non-finite"):
        H.bootstrap_noninferiority([0.0, math.inf], 0.02, 100, 0)
    with pytest.raises(ValueError, match="non-finite"):
        H.bootstrap_noninferiority([], 0.02, 100, 0)
    with pytest.raises(ValueError, match="non-finite"):
        H.cluster_bootstrap_ci(np.array([[0.0, math.nan]]), 100, 0)
    rows = _synthetic()
    for r in rows:
        if r["scenario"] == "D_delay3_lag0" and r["controller"] == "v2_s1":
            r["energy_copper_J"] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        H.evaluate_confirmatory(rows, CC)
    rows = _synthetic()
    for r in rows:
        if r["scenario"] == "D_delay3_lag0" and r["controller"] == "v1_s0":
            r["energy_copper_J"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        H.evaluate_confirmatory(rows, CC)
    for bad in (math.nan, 0.5):                                              # success must be exactly 0 or 1
        rows = _synthetic()
        for r in rows:
            if r["block"] == "FE" and r["controller"] == "v2_s1" and r["scenario"] == "E6_param_uncertainty":
                r["success"] = bad
        with pytest.raises(ValueError, match="success"):
            H.evaluate_confirmatory(rows, CC)


# ---------------------------------------------------------------- T3/T4 combined rule
def test_per_seed_newcombe_counts_and_bound():
    ref = np.array([1] * 90 + [0] * 10, bool)
    new = np.array([[1] * 85 + [0] * 5 + [1] * 4 + [0] * 6], bool)          # both 85, ref only 5, new only 4, neither 6
    (r,) = H.per_seed_noninferiority(new, ref, 0.02)
    assert (r["both"], r["ref_only"], r["new_only"], r["neither"]) == (85, 5, 4, 6)
    assert r["lower95_one_sided"] == pytest.approx(H.newcombe_paired_counts(85, 5, 4, 6, z=1.645)[0])
    assert r["non_inferior"] == (r["lower95_one_sided"] > -0.02)


def test_combined_rule_needs_bootstrap_and_four_seeds():
    n = 359
    ref = np.ones((1, n), bool)
    new = np.ones((5, n), bool)
    ok = H.noninferiority_test(new, ref, 0.02, 4, 3, 2000, 0)
    assert ok["point_criterion"] and ok["seeds_non_inferior"] == 5
    two_bad = new.copy()
    two_bad[0, :10] = two_bad[1, 10:20] = False                           # two seeds fail 10 different episodes each (-0.028)
    r = H.noninferiority_test(two_bad, ref, 0.02, 4, 3, 2000, 0)
    assert r["point_criterion_bootstrap"] and not r["point_criterion_seeds"] and not r["point_criterion"]
    assert r["seeds_non_inferior"] == 3


def test_t3_per_seed_criterion_is_invariant_to_relabelling_seeds():
    rng = np.random.default_rng(3)
    v1 = rng.random((5, 359)) > 0.03
    v2 = rng.random((5, 359)) > 0.03
    a = H.noninferiority_test(v2, v1, 0.02, 4, 3, 500, 0)
    b = H.noninferiority_test(v2[[3, 0, 4, 1, 2]], v1[[2, 4, 1, 0, 3]], 0.02, 4, 3, 500, 0)
    assert a["seeds_non_inferior"] == b["seeds_non_inferior"]
    assert sorted(x["pairs_non_inferior"] for x in a["per_seed_newcombe"]) == sorted(x["pairs_non_inferior"] for x in b["per_seed_newcombe"])
    assert a["p_value"] == b["p_value"] and a["lower95_one_sided"] == b["lower95_one_sided"]


@pytest.mark.parametrize("shared,n_ref", [(True, 1), (False, 1), (True, 5)])
def test_combined_rule_error_rate_at_the_margin_on_synthetic_nulls(shared, n_ref):
    """HOMOGENEOUS null cases only: true difference exactly -0.02 (the null boundary), 3 % hard episodes for everyone,
    all seeds of a family alike; extra v2 failures either shared by all seeds (the #79 pattern) or independent;
    T4-like (1 reference) and T3-like (5 identical reference seeds). Here the combined rule stays below 5 % at alpha
    0.05 (no Holm). It does NOT control the rate in general: when criterion (b) is not binding (deficit in one v2 seed,
    unequal v1 seeds) it reduces to the bootstrap alone (5-8 % observed; T34_error_rate_note)."""
    rng = np.random.default_rng(21 if shared else 22)
    n, reps, boot_only, combined = 359, 200, 0, 0
    q = 0.02 / 0.97
    for _ in range(reps):
        hard = rng.random(n) < 0.03
        extra = np.repeat((rng.random(n) < q)[None], 5, 0) if shared else rng.random((5, n)) < q
        ref = np.repeat(~hard[None], n_ref, 0)
        r = H.noninferiority_test(~(hard[None] | extra), ref, 0.02, 4, 3, 1000, int(rng.integers(1 << 30)))
        boot_only += r["p_value"] < 0.05 and r["point_criterion_bootstrap"]
        combined += r["p_value"] < 0.05 and r["point_criterion"]
    assert combined / reps <= 0.05
    if shared:
        assert boot_only / reps > combined / reps                          # in this case the per-seed criterion binds


# ---------------------------------------------------------------- chatter evaluability and duration restriction
def test_chatter_verdict_needs_enough_hazard_seeds():
    def rows_with(n_hazard_seeds):
        rows = []
        for i in range(40):
            hz = i < n_hazard_seeds
            rows.append(_row("C", "C_delay2", "v1_s0", 8_400_000 + i, {"delay_steps": 2}, plant_hazard=float(hz),
                             chatter_trip_s=1.5 if hz else math.nan))
            rows.append(_row("C", "C_delay1", "v1_s0", 8_400_000 + i, {"delay_steps": 1}, energy_copper_J=10.0))
        return rows
    few = H.evaluate_chatter(rows_with(5), CC)
    assert few["consistent_with_QA"] == "not evaluable" and few["plant_label"]["sensitivity_clusters"] == 5
    enough = H.evaluate_chatter(rows_with(25), CC)
    assert isinstance(enough["consistent_with_QA"], bool) and enough["plant_label"]["sensitivity_evaluable"]


def test_chatter_matrices_restricted_to_full_windows():
    rows = [_row("C", "C_delay1", "lqr_tuned", 8_400_000, {"delay_steps": 1}, duration=1.5, success=0.0, chatter_trip_s=1.0),
            _row("C", "C_delay1", "lqr_tuned", 8_400_001, {"delay_steps": 1})]
    out = H.evaluate_chatter(rows, CC)
    assert out["delay1_including_push_sets"]["fp"] == 1                    # a trip on a 1.5 s episode counts as false
    assert out["delay1_including_push_sets_duration_ge_window"]["fp"] == 0 and out["rows_shorter_than_window"] == 1


def test_success_only_power_is_reported():
    ok = [{"success": 1.0, "energy_copper_J": 10.0, "duration": 10.0, **{m: 0.0 for m in H.REPORT_METRICS if m != "energy_copper_J"},
           "fail_time": math.nan, "failure_class": "", "drift_slope": 0.0, "plant_hazard": 0.0, "chatter_trip_s": math.nan, "dist": "in"}] * 3
    fail = [{**ok[0], "success": 0.0, "energy_copper_J": 8.0, "duration": 0.5, "fail_time": 0.5}]
    s = H.summarize_rows(ok + fail)
    assert s["power_success_only"] == pytest.approx(1.0) and s["power_ratio_of_sums"] == pytest.approx(38 / 30.5)
