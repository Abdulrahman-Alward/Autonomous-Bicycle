"""Checkpoint selection for the provisional v2 retraining (#79): the frozen rule of configs/retrain_v2.toml.

PROVISIONAL, SIMULATION ONLY, ILLUSTRATIVE PROTOTYPE PARAMETERS.

    make_reference()  tuned LQR on the selection episodes, ONCE, before any v2 training (frozen)
    select_run()      every checkpoint + final.zip of every seed of a v2 run on the same episodes,
                      then apply_rule() -> seed_<s>/selection.json and seed_<s>/selected.zip

Selection episodes are the training-validation seeds forced to each delay. They are never the development
comparison seeds (rwrl.rl.devcompare) or the held-out E1-E9 / robustness seeds.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import shutil
import time
import tomllib
from pathlib import Path

import numpy as np

from ..config import CONFIG_DIR

RETRAIN_CONFIG = CONFIG_DIR / "retrain_v2.toml"
ROOT = CONFIG_DIR.parent
LABEL = "PROVISIONAL - SIMULATION ONLY - ILLUSTRATIVE PROTOTYPE PARAMETERS"
PROTECTED_RUNS = ("main_rewardB", "pilot", "reward_ablation")     # original v1 runs: read only
TOL = 1e-9          # success rates are k/n; avoids 0.95 - 0.02 = 0.9299999... rejecting 0.93

# per-episode metrics kept (the rule uses some; all are reported)
METRICS = ("success", "return", "final_omega", "peak_omega", "rms_theta_deg", "energy_copper_J",
           "saturated_frac", "max_window_saturated_frac", "strong_reversals_per_s", "reversals_per_s",
           "osc_band_share_2_8hz", "dominant_freq_hz", "action_hf_share", "total_variation_per_s", "duration")


# ---------------------------------------------------------------- configuration
def load_retrain_config(path=RETRAIN_CONFIG) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def selection_hash(rc) -> str:
    """Hash of the frozen [selection] table; stored in the reference and checked before every selection."""
    return _hash(rc["selection"])


def selection_seeds(rc) -> list:
    s = rc["selection"]
    return list(range(s["seed_start"], s["seed_start"] + s["episodes"]))


def development_seeds(rc) -> list:
    d = rc["development"]
    return list(range(d["seed_start"], d["seed_start"] + d["episodes"]))


def v2_env_config(rc) -> dict:
    from .train import env_config, load_train_config
    return env_config(load_train_config(CONFIG_DIR / rc["training"]["config"]))


def config_for_obs_dim(cfg, obs_dim) -> dict:
    """The same environment with the command history a policy of obs_dim inputs expects (5 -> 2, 6 -> 3).
    The history length changes only the observation; every random draw of an episode stays identical."""
    c = copy.deepcopy(cfg)
    base = 2 + int(bool(c["sensors"]["wheel_speed_sensor"]))
    if obs_dim < base:
        raise ValueError(f"policy with {obs_dim} inputs does not fit this environment")
    c["observation"]["action_history"] = int(obs_dim - base)
    return c


def _strip_history(cfg) -> dict:
    c = copy.deepcopy(cfg)
    c["observation"].pop("action_history", None)
    return c


# ---------------------------------------------------------------- episodes (worker processes)
_CTRL = {}


def run_job(job) -> dict:
    """job = (env config, controller, seed, reset options, tag); controller = ("actor", actor) or ("baseline", name)."""
    cfg, ctrl, seed, options, tag = job
    from ..evaluate import run_episode
    from .validation import _worker_env
    env = _worker_env(cfg)
    if ctrl[0] == "actor":
        from .policy import NumpyPolicy
        c = NumpyPolicy(ctrl[1])
    else:
        key = (ctrl[1], json.dumps(cfg, sort_keys=True, default=str))
        if key not in _CTRL:
            from ..registry import baseline_specs, make_controller
            _CTRL[key] = make_controller(next(s for s in baseline_specs() if s[0] == ctrl[1]), env)
        c = _CTRL[key]
    m = run_episode(env, c, seed, options).metrics
    row = {**tag, "seed": seed, **{k: float(m[k]) for k in METRICS}}
    row["chatter_diag_trip"] = float(m["diag_provisional_chatter_trip_s"] is not None)   # DIAGNOSTIC ONLY
    return row


def _map(jobs, pool):
    return pool.map(run_job, jobs, chunksize=8) if pool is not None else [run_job(j) for j in jobs]


def selection_jobs(cfg, ctrl, rc, tag, episode_steps=None):
    jobs = []
    for d in rc["selection"]["delays"]:
        o = {"delay": int(d)}
        if episode_steps:
            o["episode_steps"] = int(episode_steps)
        jobs += [(cfg, ctrl, s, o, {**tag, "delay": int(d)}) for s in selection_seeds(rc)]
    return jobs


def per_delay_summary(rows) -> dict:
    """{delay (str): {"episodes": n, metric: mean over that delay's episodes}} (all episodes, failed included)."""
    out = {}
    for d in sorted({int(r["delay"]) for r in rows}):
        rr = [r for r in rows if int(r["delay"]) == d]
        out[str(d)] = {"episodes": len(rr), **{k: float(np.mean([r[k] for r in rr])) for k in METRICS + ("chatter_diag_trip",)}}
    return out


def pooled(summary, metric, delays) -> float:
    n = [summary[str(d)]["episodes"] for d in delays]
    return float(np.dot(n, [summary[str(d)][metric] for d in delays]) / sum(n))


# ---------------------------------------------------------------- the frozen rule
def limits(reference, sel) -> list:
    """Step-2 limits: max(ratio * LQR value, floor) for every check (per delay or pooled)."""
    out = []
    for chk in sel["checks"]:
        groups = [[d] for d in chk["delays"]] if chk["how"] == "per_delay" else [list(chk["delays"])]
        for ds in groups:
            ref = pooled(reference, chk["metric"], ds)
            out.append({"metric": chk["metric"], "delays": ds, "how": chk["how"], "reference": ref,
                        "floor": float(chk["floor"]), "limit": max(sel["ratio"] * ref, float(chk["floor"]))})
    return out


def apply_rule(candidates: dict, reference: dict, sel: dict) -> dict:
    """candidates: name -> per_delay_summary. Returns the decision with every gate value (frozen rule, steps 1-4)."""
    delays = sel["delays"]
    lim = limits(reference, sel)
    worst = {n: min(s[str(d)]["success"] for d in delays) for n, s in candidates.items()}
    best_worst = max(worst.values())
    table = {}
    for n, s in candidates.items():
        checks = []
        for L in lim:
            v = pooled(s, L["metric"], L["delays"])
            checks.append({**L, "value": v, "pass": bool(v <= L["limit"] + TOL)})
        table[n] = {"worst_delay_success": worst[n], "mean_return": pooled(s, "return", delays),
                    "pooled_energy_copper_J": pooled(s, "energy_copper_J", delays),
                    "step1_balancing": bool(worst[n] >= best_worst - sel["success_margin"] - TOL),
                    "step2_oscillation_energy": all(c["pass"] for c in checks), "checks": checks}
    step1 = [n for n in candidates if table[n]["step1_balancing"]]
    passing = [n for n in step1 if table[n]["step2_oscillation_energy"]]
    pool = passing or step1
    rank = lambda n: (table[n]["mean_return"], table[n]["worst_delay_success"], -table[n]["pooled_energy_copper_J"])  # noqa: E731
    chosen = max(pool, key=rank)
    return {"selected": chosen, "fallback": not passing,
            "status": "passed all gates" if passing else "FAILED oscillation/energy gate (fallback: highest return passing step 1)",
            "best_worst_delay_success": best_worst, "n_candidates": len(candidates), "n_step1": len(step1),
            "n_passing": len(passing), "limits": lim, "candidates": table,
            "note": "The provisional chatter rule is reported only and is not part of the rule."}


# ---------------------------------------------------------------- reference (once, before training)
def reference_path(results_root=None) -> Path:
    return Path(results_root or ROOT / "results" / "retrain_v2") / "selection_reference.json"


def make_reference(rc, runs_root=None, results_root=None, pool=None, episode_steps=None, cfg=None) -> dict:
    """cfg: the v2 training environment (default); tests pass a shortened one."""
    runs_root = Path(runs_root or ROOT / "runs" / "ppo")
    path = reference_path(results_root)
    if path.exists():
        raise FileExistsError(f"{path} exists: the reference is frozen and is never recomputed")
    started = [p for r in (rc["training"]["pilot_run"], rc["training"]["main_run"]) for p in (runs_root / r).glob("seed_*")]
    if started:
        raise RuntimeError(f"v2 training has already started ({started[0]}); the reference must precede training")
    cfg = cfg or v2_env_config(rc)
    rows = _map(selection_jobs(cfg, ("baseline", rc["selection"]["reference_controller"]), rc, {}, episode_steps), pool)
    ref = {"label": LABEL, "controller": rc["selection"]["reference_controller"], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "selection_hash": selection_hash(rc), "env_config_hash": _hash(_strip_history(cfg)),
           "seeds": [selection_seeds(rc)[0], selection_seeds(rc)[-1]], "delays": rc["selection"]["delays"],
           "episode_steps": episode_steps or cfg["sim"]["episode_steps"],
           "summary": per_delay_summary(rows), "limits": limits(per_delay_summary(rows), rc["selection"])}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ref, indent=1))
    return ref


def load_reference(rc, results_root=None) -> dict:
    path = reference_path(results_root)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/select_checkpoint.py --reference before training")
    ref = json.loads(path.read_text())
    if ref["selection_hash"] != selection_hash(rc):
        raise RuntimeError("the [selection] table of retrain_v2.toml changed after the reference was frozen; "
                           "the rule must not be adjusted")
    return ref


# ---------------------------------------------------------------- selection of one run
def _candidates(seed_dir):
    c = sorted(seed_dir.glob("checkpoints/step_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
    names = [(p.stem, p) for p in c]
    if (seed_dir / "final.zip").exists():
        names.append(("final", seed_dir / "final.zip"))
    return names


def check_v2_run(run_dir):
    run_dir = Path(run_dir)
    if run_dir.name in PROTECTED_RUNS or any(p in PROTECTED_RUNS for p in run_dir.parts[-3:]):
        raise PermissionError(f"{run_dir} is an original v1 run (read only)")
    seeds = sorted(run_dir.glob("seed_*"))
    if not seeds:
        raise FileNotFoundError(f"no seed_* folders in {run_dir}")
    for sd in seeds:
        meta = json.loads((sd / "run.json").read_text())
        if meta["train_config"].get("meta", {}).get("version") != "v2":
            raise PermissionError(f"{sd} was not trained with the v2 configuration")
        if "wall_seconds" not in meta:
            raise RuntimeError(f"{sd} has not finished training")
    return seeds


def select_run(run_dir, rc, results_root=None, pool=None, episode_steps=None) -> dict:
    """Evaluate every candidate of every seed of a finished v2 run and apply the frozen rule (once per seed)."""
    from stable_baselines3 import PPO
    from .export import extract_actor
    ref = load_reference(rc, results_root)
    if episode_steps is None:
        episode_steps = ref["episode_steps"]
    run_dir = Path(run_dir)
    seeds = check_v2_run(run_dir)
    out_dir = Path(results_root or ROOT / "results" / "retrain_v2") / "selection" / run_dir.name
    for sd in seeds:
        if (sd / "selection.json").exists() or (out_dir / f"{sd.name}_candidates.csv").exists():
            raise FileExistsError(f"{sd.name} of {run_dir.name} has already been selected; reselection is not allowed")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"label": LABEL, "run": run_dir.name, "reference": str(reference_path(results_root)),
              "selection_hash": ref["selection_hash"], "seeds": {}}
    for sd in seeds:
        meta = json.loads((sd / "run.json").read_text())
        cfg = meta["env_config"]
        if _hash(_strip_history(cfg)) != ref["env_config_hash"]:
            raise RuntimeError(f"{sd} environment differs from the frozen reference environment")
        cands, rows = {}, []
        t0 = time.perf_counter()
        for name, path in _candidates(sd):
            actor = extract_actor(PPO.load(path, device="cpu"))
            rr = _map(selection_jobs(config_for_obs_dim(cfg, actor["obs_dim"]), ("actor", actor), rc,
                                     {"candidate": name}, episode_steps), pool)
            rows += rr
            cands[name] = per_delay_summary(rr)
        decision = apply_rule(cands, ref["summary"], rc["selection"])
        best_ts = meta.get("best_timesteps")
        decision.update({"seed_dir": str(sd), "selected_file": "final.zip" if decision["selected"] == "final"
                         else f"checkpoints/{decision['selected']}.zip",
                         "return_only_best_timesteps": best_ts, "eval_seconds": time.perf_counter() - t0,
                         "label": LABEL, "selection_hash": ref["selection_hash"], "summaries": cands})
        shutil.copyfile(sd / decision["selected_file"], sd / "selected.zip")
        (sd / "selection.json").write_text(json.dumps(decision, indent=1))
        with open(out_dir / f"{sd.name}_candidates.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        report["seeds"][sd.name] = {k: decision[k] for k in ("selected", "fallback", "status", "n_candidates",
                                                             "n_step1", "n_passing", "return_only_best_timesteps")}
    (out_dir / "summary.json").write_text(json.dumps(report, indent=1))
    return report
