"""Held-out controller comparison (#80): PPO v1 (5 inputs), PPO v2 (6 inputs), tuned LQR and LQG.

PROVISIONAL, SIMULATION ONLY, ILLUSTRATIVE PROTOTYPE PARAMETERS. Everything is defined in
configs/compare_v80.toml (pre-registered). This module:

* builds the blocks: F-E (new-seed replica of the frozen E1-E9 suite), D (delay sweep, two lag arms),
  F-R (new-seed replica of the frozen robustness suite), C (chatter-diagnostic check), S (secondary:
  original E1-E9 seeds, seen during v2 design). rwrl/scenarios.py and rwrl/robustness.py are only READ;
  held-out seeds are produced by remapping their seeds;
* runs every controller on identical episodes (each PPO policy in the scenario environment with its own
  command-history length; this changes only the observation);
* computes per-episode metrics, a plant-based oscillation-hazard label, statistics, the pre-registered
  confirmatory tests (Holm) and threshold checks, and the chatter-diagnostic evaluation;
* guards: a freeze file must match before a run, a run writes once into a new folder, only the frozen
  policy files are loaded, and no held-out seed is simulated outside an authorized, freeze-checked run
  (checked first in every job, in the parent and in every worker process). Nothing here selects, tunes or
  retrains a model.
* exposure: 60 held-out seeds were touched by an early test version ([exposure] in the configuration); every
  decision is also recomputed without them (sensitivity analysis) and reported side by side.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import itertools
import json
import math
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from ..compare import mcnemar_exact
from ..config import CONFIG_DIR, load_config
from ..evaluate import wilson
from .selection import LABEL, ROOT, config_for_obs_dim

COMPARE_CONFIG = CONFIG_DIR / "compare_v80.toml"
FREEZE_PATH = ROOT / "results" / "compare_v80_freeze.json"     # git-ignored folder: see [run] limits in the configuration
OUT_DIR = ROOT / "results" / "compare_v80"
OLD_EVAL_BASE, OLD_ROBUST_BASE = 1_000_000, 2_000_000
PRIMARY_BLOCKS = ("FE", "D", "FR", "C")
FAMILIES = ("v1", "v2")
BASELINES = ("lqr_tuned", "lqg")

# per-episode numeric fields written to the CSV
FIELDS = ("success", "fail_time", "duration", "energy_copper_J", "energy_per_s", "final_omega", "peak_omega",
          "drift_slope", "saturated_frac", "max_window_saturated_frac", "strong_reversals_per_s", "reversals_per_s",
          "osc_band_share_2_8hz", "dominant_freq_hz", "action_hf_share", "total_variation_per_s", "rms_theta_deg",
          "chatter_trip_s", "plant_hazard", "hazard_onset_s")
REPORT_METRICS = ("energy_copper_J", "energy_per_s", "final_omega", "peak_omega", "saturated_frac",
                  "max_window_saturated_frac", "strong_reversals_per_s", "osc_band_share_2_8hz", "action_hf_share",
                  "total_variation_per_s", "rms_theta_deg")
WORSE_IS_HIGHER = set(REPORT_METRICS)


# ================================================================ configuration, hashing
def load_compare_config(path=COMPARE_CONFIG) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def policy_paths(cc, runs_root=None) -> dict:
    runs_root = Path(runs_root or ROOT / "runs" / "ppo")
    c = cc["controllers"]
    out = {}
    for s in c["seeds"]:
        out[f"v1_s{s}"] = runs_root / c["v1_run"] / f"seed_{s}" / c["v1_file"]
        out[f"v2_s{s}"] = runs_root / c["v2_run"] / f"seed_{s}" / c["v2_file"]
    return out


# ================================================================ blocks
def _remap(episodes, old_base, new_base, span):
    out = []
    for seed, opts, label in episodes:
        if not old_base <= seed < old_base + span:
            raise ValueError(f"seed {seed} outside the expected frozen range")
        out.append((new_base + (seed - old_base), copy.deepcopy(opts), dict(label)))
    return out


def _env_default(overrides):
    return load_config(CONFIG_DIR / "env_default.toml", overrides or {})


def v2_training_config():
    from .train import env_config, load_train_config
    return env_config(load_train_config(CONFIG_DIR / "train_ppo_v2.toml"))


def build_blocks(cc, shift=0) -> dict:
    """{block: {scenario: dict(cfg, episodes=[(seed, options, label)], horizon_s, description)}}.
    shift is added to every seed (smoke tests only, never a held-out episode)."""
    from .. import robustness, scenarios
    sd = cc["seeds"]
    B = {"FE": {}, "D": {}, "FR": {}, "C": {}, "S": {}}
    for name, sc in scenarios.build(False).items():
        eps = _remap(sc["episodes"], OLD_EVAL_BASE, sd["fresh_eval_base"], 1_000_000)
        B["FE"][name] = dict(cfg=_env_default(sc["overrides"]), episodes=eps, horizon_s=sc["horizon_s"],
                             description=sc["description"])
        B["S"][name] = dict(cfg=_env_default(sc["overrides"]), episodes=copy.deepcopy(sc["episodes"]),
                            horizon_s=sc["horizon_s"], description=sc["description"] + " [SEEN during v2 design]")
    for name, sc in robustness.build(False).items():
        eps = _remap(sc["episodes"], OLD_ROBUST_BASE, sd["fresh_robust_base"], 1_000_000)
        B["FR"][name] = dict(cfg=_env_default(sc["overrides"]), episodes=eps, horizon_s=sc["horizon_s"],
                             description=sc["description"])
    d = cc["blocks"]["D"]
    v2cfg = v2_training_config()
    for arm in d["arms"]:
        for dl in d["delays"]:
            opts = {"delay": int(dl), **({"lag_tau": float(arm["lag_tau"])} if "lag_tau" in arm else {})}
            B["D"][f"D_delay{dl}_{arm['name']}"] = dict(
                cfg=copy.deepcopy(v2cfg), horizon_s=10.0,
                description=f"v2 training distribution, delay {dl}, {arm['name']}",
                episodes=[(sd["delay_sweep_base"] + i, dict(opts), {"delay_steps": int(dl), "arm": arm["name"]})
                          for i in range(d["episodes"])])
    c = cc["blocks"]["C"]
    for dl in c["delays"]:
        B["C"][f"C_delay{dl}"] = dict(cfg=_env_default({}), horizon_s=10.0,
                                      description=f"env_default training distribution with pushes, delay {dl}",
                                      episodes=[(sd["chatter_base"] + i, {"delay": int(dl)}, {"delay_steps": int(dl)})
                                                for i in range(c["episodes"])])
    for k, ps in enumerate(c["push_set"]):
        B["C"][f"C_{ps['name']}"] = dict(
            cfg=_env_default({"disturbance": {"push_prob": 1.0, "push_max": float(ps["push_max"])}}), horizon_s=10.0,
            description=f"push recovery, push 0-{ps['push_max'] * 1000:g} mNms in every episode, delay 1",
            episodes=[(sd["chatter_base"] + 10_000 * (k + 1) + i, {"delay": 1}, {"delay_steps": 1, "push_set": ps["name"]})
                      for i in range(ps["episodes"])])
    if shift:
        for blk in B.values():
            for sc in blk.values():
                sc["episodes"] = [(s + shift, o, lab) for s, o, lab in sc["episodes"]]
    return B


def block_fingerprints(blocks) -> dict:
    return {b: _sha_obj({n: (sc["cfg"], sc["episodes"], sc["horizon_s"]) for n, sc in blk.items()})
            for b, blk in blocks.items()}


def all_seeds(blocks, which=PRIMARY_BLOCKS) -> set:
    return {s for b in which for sc in blocks[b].values() for s, _, _ in sc["episodes"]}


# ================================================================ in / out of distribution
def distribution_label(family, block, scenario, label) -> str:
    """'in' (in-distribution / design point) or 'ood' for one episode, following [labels] in compare_v80.toml.
    v1, LQR, LQG: delay 1, no actuator lag, env_default ranges. v2: delays 1-3, lag 0-5 ms, same ranges."""
    if scenario == "E7_out_of_distribution":
        return "ood"                                       # wider ranges and a 2-step delay
    if block == "FR":
        if scenario.startswith(("R1", "R2", "G0")):
            return "in"
        if scenario.startswith("G6"):                      # delay 2 or 3, otherwise in range
            return "in" if family == "v2" else "ood"
        return "ood"                                       # G1-G5, G7: one factor beyond the training range
    delay = int(label.get("delay_steps", 1))
    lag_drawn = block == "D" and label.get("arm") == "lag_drawn"
    ok = (1 <= delay <= 3) if family == "v2" else (delay == 1 and not lag_drawn)
    if scenario == "E1_initial_lean":
        ok = ok and abs(label.get("theta0_deg", 0.0)) <= 5.0        # training initial lean U(-5, 5) deg
    elif scenario == "E3_imu_bias":
        ok = ok and abs(label.get("theta_bias_deg", 0.0)) <= 1.0
    elif scenario == "E5_motor_saturation":
        ok = ok and label.get("I_max_scale", 1.0) == 1.0
    elif scenario == "E8_push":
        ok = ok and abs(label.get("impulse_mNms", 0.0)) <= 6.0
    elif block == "C" and "push_set" in label:
        ok = False                                         # pushes up to 9-12 mNms exceed the training range (6)
    return "in" if ok else "ood"


# ================================================================ plant-based hazard label (chatter check)
def plant_hazard(current, I_max, dt, c) -> tuple:
    """(hazard, onset_s) from the motor current only (never the command): some window_s window with
    |i| >= near_limit_frac*I_max in >= near_limit_share of samples AND >= min_current_reversals sign changes
    between successive samples with |i| >= reversal_level_frac*I_max."""
    i = np.asarray(current, dtype=float)
    w = int(round(c["window_s"] / dt))
    if i.size < w or not np.isfinite(I_max) or I_max <= 0:
        return False, None
    near = (np.abs(i) >= c["near_limit_frac"] * I_max).astype(float)
    pos = np.nonzero(np.abs(i) >= c["reversal_level_frac"] * I_max)[0]
    rev = np.zeros(i.size)
    if pos.size > 1:
        s = np.sign(i[pos])
        rev[pos[1:][s[1:] != s[:-1]]] = 1.0
    cn, cr = np.r_[0.0, np.cumsum(near)], np.r_[0.0, np.cumsum(rev)]
    ok = ((cn[w:] - cn[:-w]) >= c["near_limit_share"] * w - 1e-9) & ((cr[w:] - cr[:-w]) >= c["min_current_reversals"])
    k = np.nonzero(ok)[0]
    return (True, float((k[0] + w) * dt)) if k.size else (False, None)


# ================================================================ held-out guard
class HeldoutSeedRefused(RuntimeError):
    """A held-out seed was about to be simulated outside an authorized, freeze-checked run."""


def heldout_range(cc) -> tuple:
    lo, hi = cc["seeds"]["heldout_range"]
    return int(lo), int(hi)


def exposed_seeds(cc) -> set:
    return {int(s) for s in cc["exposure"]["exposed_seeds"]}


def _check_seed(seed, rng_, authorized, where):
    if rng_ is None:
        raise HeldoutSeedRefused(f"{where}: no held-out range in the worker table (guard fails closed)")
    if rng_[0] <= int(seed) < rng_[1] and authorized is not True:
        raise HeldoutSeedRefused(f"{where}: seed {int(seed):,} is a held-out seed; only an authorized, freeze-checked "
                                 "run (run_all with smoke=False) may simulate it")


def install_reset_guard(rng_):
    """Wrap ReactionWheelBalanceEnv.reset so that a held-out seed raises BEFORE any reset happens (process-wide).
    Installed in every unauthorized worker and by the #80 tests in the parent process."""
    from ..env import ReactionWheelBalanceEnv as E
    orig = getattr(E.reset, "_heldout_original", E.reset)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            _check_seed(seed, rng_, False, "env.reset guard")
        return orig(self, seed=seed, options=options)

    reset._heldout_original = orig
    E.reset = reset


def remove_reset_guard():
    from ..env import ReactionWheelBalanceEnv as E
    E.reset = getattr(E.reset, "_heldout_original", E.reset)


def worker_table(cc, ctrls, cfgs=None) -> dict:
    """Worker table WITHOUT authorization. Only run_all sets 'authorized' (after check_freeze, smoke=False)."""
    return {"ctrls": ctrls, "cfgs": cfgs or {}, "heldout_range": heldout_range(cc), "authorized": False,
            "hazard": {k: cc["blocks"]["C"][k] for k in ("window_s", "near_limit_frac", "near_limit_share",
                                                          "reversal_level_frac", "min_current_reversals")}}


# ================================================================ worker
_TABLE = {}
_ENVS, _BASE = {}, {}


def _init_worker(table):
    _TABLE.clear()
    _TABLE.update(table)
    _ENVS.clear()
    _BASE.clear()
    if table.get("authorized") is True:
        remove_reset_guard()
    elif table.get("heldout_range") is not None:
        install_reset_guard(tuple(table["heldout_range"]))


def run_job(job) -> dict:
    """job = (cfg_key, controller name, seed, options, episode_steps, tag)."""
    _check_seed(job[2], _TABLE.get("heldout_range"), _TABLE.get("authorized"), "run_job")   # first: before any lookup
    cfg_key, cname, seed, options, steps, tag = job
    from ..env import ReactionWheelBalanceEnv
    from ..evaluate import run_episode
    from ..registry import baseline_specs, make_controller
    from ..scenarios import resolve_options
    from ..suite import classify_failure
    from .policy import NumpyPolicy
    cfg = _TABLE["cfgs"][cfg_key]
    ctrl = _TABLE["ctrls"][cname]
    if ctrl[0] == "actor":
        ek = (cfg_key, ctrl[1]["obs_dim"])
        if ek not in _ENVS:
            _ENVS[ek] = ReactionWheelBalanceEnv(config=config_for_obs_dim(cfg, ctrl[1]["obs_dim"]))
        env = _ENVS[ek]
        c = NumpyPolicy(ctrl[1], name=cname)
    else:
        ek = (cfg_key, "baseline")
        if ek not in _ENVS:
            _ENVS[ek] = ReactionWheelBalanceEnv(config=cfg)
        env = _ENVS[ek]
        if (cfg_key, cname) not in _BASE:
            _BASE[(cfg_key, cname)] = make_controller(next(s for s in baseline_specs() if s[0] == ctrl[1]), env)
        c = _BASE[(cfg_key, cname)]
    o = resolve_options(options, env.nominal)
    o["episode_steps"] = int(steps)
    r = run_episode(env, c, seed, o, tag.get("label", {}))
    classify_failure(r, env)
    m = r.metrics
    k = r.t[1:] >= 2.0
    drift = float(np.polyfit(r.t[1:][k], r.omega[1:][k], 1)[0]) if k.sum() > 10 else math.nan
    hz, onset = plant_hazard(r.current, r.episode["params"].I_max, env.dt, _TABLE["hazard"])
    fc = m.get("beyond_ideal_bound")
    row = {**{k2: v for k2, v in tag.items() if k2 != "label"}, "controller": cname, "seed": int(seed),
           "label": json.dumps(tag.get("label", {}), sort_keys=True),
           "failure_class": "" if m["success"] else ("beyond_ideal_bound" if fc is True else
                                                      "controller_limited" if fc is False else "unclassified"),
           "success": float(m["success"]), "fail_time": m["fail_time"] if m["fail_time"] is not None else math.nan,
           "duration": m["duration"], "energy_copper_J": m["energy_copper_J"],
           "energy_per_s": m["energy_copper_J"] / max(m["duration"], 1e-9), "final_omega": m["final_omega"],
           "peak_omega": m["peak_omega"], "drift_slope": drift, "saturated_frac": m["saturated_frac"],
           "max_window_saturated_frac": m["max_window_saturated_frac"],
           "strong_reversals_per_s": m["strong_reversals_per_s"], "reversals_per_s": m["reversals_per_s"],
           "osc_band_share_2_8hz": m["osc_band_share_2_8hz"], "dominant_freq_hz": m["dominant_freq_hz"],
           "action_hf_share": m["action_hf_share"], "total_variation_per_s": m["total_variation_per_s"],
           "rms_theta_deg": m["rms_theta_deg"],
           "chatter_trip_s": m["diag_provisional_chatter_trip_s"] if m["diag_provisional_chatter_trip_s"] is not None else math.nan,
           "plant_hazard": float(hz), "hazard_onset_s": onset if onset is not None else math.nan}
    return row


# ================================================================ jobs
def controller_table(cc, runs_root=None) -> dict:
    from stable_baselines3 import PPO
    from .export import extract_actor
    t = {}
    for name, p in policy_paths(cc, runs_root).items():
        a = extract_actor(PPO.load(p, device="cpu"))
        if a["obs_dim"] != (5 if name.startswith("v1") else 6):
            raise ValueError(f"{name}: unexpected number of inputs {a['obs_dim']}")
        t[name] = ("actor", a)
    for b in cc["controllers"]["baselines"]:
        t[b] = ("baseline", b)
    return t


def family_of(cname) -> str:
    return cname.split("_s")[0] if cname.startswith(("v1_s", "v2_s")) else cname


def build_jobs(blocks, controllers, which, max_episodes=None, max_steps=None):
    cfgs, jobs = {}, []
    for b in which:
        for name, sc in blocks[b].items():
            key = f"{b}/{name}"
            cfgs[key] = sc["cfg"]
            steps = int(round(sc["horizon_s"] / sc["cfg"]["sim"]["dt"]))
            if max_steps:
                steps = min(steps, int(max_steps))
            eps = sc["episodes"][:max_episodes] if max_episodes else sc["episodes"]
            for cname in controllers:
                fam = family_of(cname)
                for seed, opts, lab in eps:
                    tag = {"block": b, "scenario": name, "family": fam,
                           "ppo_seed": int(cname.split("_s")[1]) if fam in FAMILIES else -1,
                           "dist": distribution_label(fam, b, name, lab), "label": lab}
                    jobs.append((key, cname, seed, opts, steps, tag))
    return cfgs, jobs


def run_jobs(jobs, table, workers=8):
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(table,)) as pool:
            return pool.map(run_job, jobs, chunksize=16)
    _init_worker(table)
    return [run_job(j) for j in jobs]


# ================================================================ statistics
def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values for {name: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def _finite(x, what) -> np.ndarray:
    """Every statistical input must be finite and non-empty; anything else stops the analysis (never fails open)."""
    v = np.asarray(x, float)
    if v.size == 0 or not np.all(np.isfinite(v)):
        raise ValueError(f"non-finite or empty statistical input: {what}")
    return v


def permutation_p_less(a, b) -> float:
    """Exact one-sided permutation p for H1: mean(a) < mean(b), over all relabelings of the pooled values."""
    a, b = _finite(a, "permutation a"), _finite(b, "permutation b")
    pooled, na = np.r_[a, b], len(a)
    obs = a.mean() - b.mean()
    cnt = tot = 0
    for idx in itertools.combinations(range(len(pooled)), na):
        mask = np.zeros(len(pooled), bool)
        mask[list(idx)] = True
        cnt += pooled[mask].mean() - pooled[~mask].mean() <= obs + 1e-12
        tot += 1
    return cnt / tot


def bootstrap_noninferiority(diff, margin, B, seed) -> dict:
    """diff: per-episode paired differences (new - reference). One-sided: H1 mean(diff) > -margin.
    p = share of bootstrap means <= -margin (percentile bootstrap); lower = one-sided 95 % bound."""
    d = _finite(diff, "non-inferiority differences")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, (B, d.size))].mean(axis=1)
    return {"n_episodes": int(d.size), "mean_diff": float(d.mean()), "lower95_one_sided": float(np.percentile(means, 5)),
            "p_value": float((np.sum(means <= -margin) + 1) / (B + 1))}


def newcombe_paired_counts(a, b, c, d, z=1.645):
    """Newcombe (1998) method 10 for theta = p_new - p_ref with a = both succeed, b = ref only, c = new only,
    d = both fail. Returns (lower, upper); z = 1.645 gives one-sided 95 % bounds."""
    n = a + b + c + d
    if n == 0:
        return (math.nan, math.nan)
    p_new, p_ref = (a + c) / n, (a + b) / n
    l1, u1 = _wilson_z(a + c, n, z)
    l2, u2 = _wilson_z(a + b, n, z)
    A = (a + b) * (c + d) * (a + c) * (b + d)
    if A == 0:
        phi = 0.0
    elif a * d > b * c:                                   # Newcombe's continuity-corrected phi (method 10)
        phi = max(a * d - b * c - n / 2, 0.0) / math.sqrt(A)
    else:
        phi = (a * d - b * c) / math.sqrt(A)
    theta = p_new - p_ref
    dl = math.sqrt(max((p_new - l1) ** 2 - 2 * phi * (p_new - l1) * (u2 - p_ref) + (u2 - p_ref) ** 2, 0.0))
    du = math.sqrt(max((u1 - p_new) ** 2 - 2 * phi * (u1 - p_new) * (p_ref - l2) + (p_ref - l2) ** 2, 0.0))
    return (max(-1.0, theta - dl), min(1.0, theta + du))


def _wilson_z(k, n, z):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_bootstrap_ci(diff_matrix, B, seed) -> list:
    """diff_matrix[seed, episode] (PPO seed minus baseline on the same episode). Resample seeds, then episodes;
    95 % percentile interval of the mean difference."""
    D = _finite(diff_matrix, "cluster bootstrap differences")
    S, E = D.shape
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for i in range(0, B, 500):
        k = min(500, B - i)
        si = rng.integers(0, S, (k, S))
        ei = rng.integers(0, E, (k, E))
        sub = D[si[:, :, None], ei[:, None, :]]
        out[i:i + k] = sub.mean(axis=(1, 2))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def per_seed_noninferiority_family(new, ref_family, margin, pairs_required, z=1.645) -> list:
    """Each new seed against EVERY seed of a reference family on the same episodes (Newcombe method 10 per pair).
    A new seed is non-inferior if its one-sided 95 % lower bound > -margin against at least pairs_required of the
    reference seeds. Single seed against single seed keeps the comparison fair; using every pairing makes the result
    invariant to relabelling either family's seeds."""
    ref_family = np.asarray(ref_family, bool)
    out = []
    for k, x in enumerate(np.asarray(new, bool)):
        pairs = [per_seed_noninferiority(x[None], ref, margin, z)[0] for ref in ref_family]
        n_ok = sum(p["non_inferior"] for p in pairs)
        out.append({"seed_index": k, "pairs": pairs, "pairs_non_inferior": n_ok, "pairs_required": int(pairs_required),
                    "lower95_one_sided_median_over_pairs": float(np.median([p["lower95_one_sided"] for p in pairs])),
                    "non_inferior": bool(n_ok >= pairs_required)})
    return out


def per_seed_noninferiority(new, ref, margin, z=1.645) -> list:
    """new[seed, episode] (bool) against a binary per-episode reference ref[episode] on the SAME episodes: for each new
    seed the paired 2x2 counts, the Newcombe method-10 interval (continuity-corrected phi) for p_new - p_ref, and
    non_inferior = one-sided 95 % lower bound (z = 1.645) > -margin."""
    new, ref = np.asarray(new, bool), np.asarray(ref, bool)
    out = []
    for k, x in enumerate(new):
        a, b = int((x & ref).sum()), int((~x & ref).sum())
        c, d = int((x & ~ref).sum()), int((~x & ~ref).sum())
        lo, hi = newcombe_paired_counts(a, b, c, d, z)
        out.append({"seed_index": k, "both": a, "ref_only": b, "new_only": c, "neither": d, "diff": (c - b) / max(a + b + c + d, 1),
                    "lower95_one_sided": lo, "non_inferior": bool(math.isfinite(lo) and lo > -margin)})
    return out


def noninferiority_test(new, ref, margin, k_required, pairs_required, B, seed) -> dict:
    """Pre-registered T3/T4 procedure (before Holm).
    new[seed, episode]: success of the 5 v2 seeds; ref[r, episode]: success of the reference seeds (5 v1 seeds for
    T3, one row for LQR in T4), all on the same episodes.
    (i) bootstrap over episodes of mean(new averaged over seeds - ref averaged over seeds): p and one-sided 95 % lower
    bound; criterion (a): lower bound > -margin.
    (ii) per new seed, Newcombe method-10 paired bound against each reference seed; the seed is non-inferior if the
    bound > -margin against at least pairs_required reference seeds (1 of 1 for LQR); criterion (b): at least
    k_required of the new seeds are non-inferior.
    The decision also needs the Holm-adjusted p < alpha (applied by the caller)."""
    new, ref = np.asarray(new, bool), np.asarray(ref, bool)
    if ref.ndim != 2 or new.ndim != 2 or ref.shape[1] != new.shape[1]:
        raise ValueError("new and ref must be [seed, episode] arrays over the same episodes")
    diff = new.mean(axis=0) - ref.mean(axis=0)
    res = bootstrap_noninferiority(diff, margin, B, seed)
    ps = per_seed_noninferiority_family(new, ref, margin, min(int(pairs_required), ref.shape[0]))
    k = sum(x["non_inferior"] for x in ps)
    return {**res, "per_seed_newcombe": ps, "seeds_non_inferior": k, "seeds_required": int(k_required),
            "point_criterion_bootstrap": bool(res["lower95_one_sided"] > -margin),
            "point_criterion_seeds": bool(k >= k_required),
            "point_criterion": bool(res["lower95_one_sided"] > -margin and k >= k_required)}


# ================================================================ summaries
def _nanmed(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    return float(np.median(v)) if v else math.nan


def _rows_index(rows):
    return {(r["block"], r["scenario"], r["controller"], int(r["seed"])): r for r in rows}


def summarize_rows(rr) -> dict:
    ok = [r for r in rr if r["success"]]
    k, n = len(ok), len(rr)
    out = {"episodes": n, "successes": k, "success_rate": k / n if n else math.nan, "success_ci95": list(wilson(k, n)),
           "all_episode_mean": {m: float(np.nanmean([r[m] for r in rr])) for m in REPORT_METRICS},
           "power_ratio_of_sums": power_ratio_of_sums(rr),
           "power_success_only": power_ratio_of_sums(ok),
           "success_only_median": {m: _nanmed([r[m] for r in ok]) for m in REPORT_METRICS},
           "failure_time_median_s": _nanmed([r["fail_time"] for r in rr if not r["success"]]),
           "failures_by_class": {c: sum(1 for r in rr if r["failure_class"] == c)
                                 for c in ("beyond_ideal_bound", "controller_limited", "unclassified")},
           "drift_slope_abs_median": _nanmed([abs(r["drift_slope"]) for r in ok]),
           "plant_hazard_rate": float(np.mean([r["plant_hazard"] for r in rr])) if n else math.nan,
           "diag_chatter_trips": int(sum(1 for r in rr if not math.isnan(r["chatter_trip_s"]))),
           "in_distribution_share": float(np.mean([r["dist"] == "in" for r in rr])) if n else math.nan}
    return out


def summarize_all(rows, cc) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["block"], {}).setdefault(r["scenario"], {}).setdefault(r["controller"], []).append(r)
    B, seed = cc["statistics"]["bootstrap_resamples"], cc["statistics"]["bootstrap_seed"]
    S = {}
    for blk, scs in by.items():
        S[blk] = {}
        for sc, per in scs.items():
            ctrl = {c: summarize_rows(rr) for c, rr in per.items()}
            groups, paired = {}, {}
            idx = {c: {int(r["seed"]): r for r in rr} for c, rr in per.items()}
            eps = sorted(idx[next(iter(idx))])
            for fam in FAMILIES:
                names = sorted(c for c in per if family_of(c) == fam)
                if not names:
                    continue
                g = {"seeds": names, "success_rate": _seed_stats([ctrl[c]["success_rate"] for c in names], higher_better=True)}
                for m in REPORT_METRICS:
                    g[m] = _seed_stats([ctrl[c]["all_episode_mean"][m] for c in names], higher_better=False)
                g["power_ratio_of_sums"] = _seed_stats([ctrl[c]["power_ratio_of_sums"] for c in names], higher_better=False)
                g["power_success_only"] = _seed_stats([ctrl[c]["power_success_only"] for c in names], higher_better=False)
                groups[fam] = g
                for base in BASELINES:
                    if base not in per:
                        continue
                    per_seed, ok_b, ok_c = [], 0, 0
                    for c in names:
                        b_ = sum(1 for e in eps if idx[base][e]["success"] and not idx[c][e]["success"])
                        c_ = sum(1 for e in eps if idx[c][e]["success"] and not idx[base][e]["success"])
                        both = [e for e in eps if idx[c][e]["success"] and idx[base][e]["success"]]
                        p = mcnemar_exact(c_, b_)
                        per_seed.append({"controller": c, "ppo_only_success": c_, "baseline_only_success": b_,
                                         "mcnemar_p": p,
                                         "energy_diff_both_succeed_median_J": float(np.median(
                                             [idx[c][e]["energy_copper_J"] - idx[base][e]["energy_copper_J"] for e in both])) if both else math.nan,
                                         "energy_diff_all_episodes_mean_J": float(np.mean(
                                             [idx[c][e]["energy_copper_J"] - idx[base][e]["energy_copper_J"] for e in eps]))})
                    dm_s = np.array([[idx[c][e]["success"] - idx[base][e]["success"] for e in eps] for c in names])
                    dm_e = np.array([[idx[c][e]["energy_copper_J"] - idx[base][e]["energy_copper_J"] for e in eps] for c in names])
                    paired[f"{fam}_vs_{base}"] = {
                        "per_seed": per_seed,
                        "seeds_significant_ppo_better": sum(1 for x in per_seed if x["mcnemar_p"] < 0.05 and x["ppo_only_success"] > x["baseline_only_success"]),
                        "seeds_significant_ppo_worse": sum(1 for x in per_seed if x["mcnemar_p"] < 0.05 and x["ppo_only_success"] < x["baseline_only_success"]),
                        "success_diff_mean": float(dm_s.mean()), "success_diff_cluster_ci95": cluster_bootstrap_ci(dm_s, B, seed),
                        "energy_diff_all_episodes_mean_J": float(dm_e.mean()),
                        "energy_diff_cluster_ci95_J": cluster_bootstrap_ci(dm_e, B, seed)}
            S[blk][sc] = {"controllers": ctrl, "groups": groups, "paired": paired}
    return S


def _seed_stats(v, higher_better):
    v = np.asarray(v, float)
    return {"per_seed": [float(x) for x in v], "mean": float(v.mean()), "median": float(np.median(v)),
            "min": float(v.min()), "max": float(v.max()), "worst": float(v.min() if higher_better else v.max())}


# ================================================================ pre-registered tests
def power_ratio_of_sums(rr) -> float:
    """Copper energy per second balanced: total copper energy / total episode time over the episodes.
    (A mean of per-episode ratios is dominated by short failed episodes, about 0.5 s at about 16 J/s.)"""
    T = sum(r["duration"] for r in rr)
    return float(sum(r["energy_copper_J"] for r in rr) / T) if T > 0 else math.nan


def in_distribution_episodes(rows, cc, ref_family) -> list:
    """(scenario, seed) of F-E episodes in the named in-distribution scenarios (plus E4 at the listed delays)
    that are labelled in-distribution for BOTH v2 and the reference family (labels from distribution_label)."""
    fe = cc["blocks"]["FE"]
    out = []
    for r in rows:
        if r["block"] != "FE" or r["controller"] != "v2_s0":
            continue
        lab = json.loads(r["label"])
        named = r["scenario"] in fe["in_distribution_set"] or (
            r["scenario"] == "E4_delay" and lab.get("delay_steps") in fe["in_distribution_E4_delays"])
        if named and distribution_label("v2", "FE", r["scenario"], lab) == "in" \
                and distribution_label(ref_family, "FE", r["scenario"], lab) == "in":
            out.append((r["scenario"], int(r["seed"])))
    return sorted(out)


def evaluate_confirmatory(rows, cc) -> dict:
    """T1-T4 with Holm, plus threshold checks P1b and P3. Uses PRIMARY rows only (blocks D and FE).
    Every constant comes from compare_v80.toml ([confirmatory], [thresholds])."""
    if any(r["block"] not in PRIMARY_BLOCKS for r in rows):
        raise ValueError("secondary (seen) rows must never enter the confirmatory analysis")
    st, cf, th = cc["statistics"], cc["confirmatory"], cc["thresholds"]
    margin, em, seeds = cf["noninferiority_margin"], cf["energy_metric"], cc["controllers"]["seeds"]
    idx = _rows_index(rows)

    def seed_means(block, sc, fam, metric):
        if metric == "power_ratio_of_sums":
            return [power_ratio_of_sums([r for r in rows if r["block"] == block and r["scenario"] == sc
                                         and r["controller"] == f"{fam}_s{s}"]) for s in seeds]
        return [float(np.mean([r[metric] for r in rows if r["block"] == block and r["scenario"] == sc
                               and r["controller"] == f"{fam}_s{s}"])) for s in seeds]

    def base_mean(sc, name, metric):
        rr = [r for r in rows if r["scenario"] == sc and r["controller"] == name]
        return power_ratio_of_sums(rr) if metric == "power_ratio_of_sums" else float(np.mean([r[metric] for r in rr]))

    out, pv = {}, {}
    sc = cf["condition_T1_T2"]
    e1, e2 = seed_means("D", sc, "v1", em), seed_means("D", sc, "v2", em)
    f = cf["T1_energy_factor"]
    if min(_finite(e1, "T1 v1 power").min(), _finite(e2, "T1 v2 power").min()) <= 0:
        raise ValueError("T1: power must be positive for the log-scale test")
    # log scale: H0 log(v2) and log(f * v1) exchangeable (a scale shift); H1 v2 smaller
    pv["T1"] = permutation_p_less(np.log(e2), np.log(f) + np.log(e1))
    out["T1"] = {"condition": sc, "metric": em, "v1_seed_means": e1, "v2_seed_means": e2, "p_raw": pv["T1"],
                 "point_criterion": bool(np.median(e2) <= f * np.median(e1))}
    r1, r2 = seed_means("D", sc, "v1", "strong_reversals_per_s"), seed_means("D", sc, "v2", "strong_reversals_per_s")
    pv["T2"] = permutation_p_less(r2, r1)
    out["T2"] = {"condition": sc, "v1_seed_means": r1, "v2_seed_means": r2, "p_raw": pv["T2"],
                 "point_criterion": bool(np.median(r2) < np.median(r1))}

    def succ(fam_or_ctrl, ind):
        names = [f"{fam_or_ctrl}_s{k}" for k in seeds] if fam_or_ctrl in FAMILIES else [fam_or_ctrl]
        v = np.array([[float(idx[("FE", a, c, s)]["success"]) for a, s in ind] for c in names])
        if not np.all((v == 0.0) | (v == 1.0)):
            raise ValueError("non-finite or invalid success value (must be exactly 0 or 1) in the non-inferiority set")
        return v == 1.0

    for t, ref in (("T3", "v1"), ("T4", "lqr_tuned")):
        ind = in_distribution_episodes(rows, cc, ref)
        if len({s for _, s in ind}) != len(ind):
            raise ValueError(f"{t}: the non-inferiority set must have distinct episode seeds")
        new, R = succ("v2", ind), succ(ref, ind)
        res = noninferiority_test(new, R, margin, cf["seeds_required_k_of_5"], cf["reference_pairs_required"],
                                  st["bootstrap_resamples"], st["bootstrap_seed"])
        pv[t] = res["p_value"]
        out[t] = {**res, "reference": ref, "reference_seeds": int(R.shape[0]), "episodes_in_set": len(ind),
                  "p_raw": res["p_value"]}
    adj = holm(pv)
    for t in pv:
        out[t]["p_holm"] = adj[t]
        out[t]["supported"] = bool(adj[t] < st["alpha"] and out[t]["point_criterion"])

    p1b = []
    for dl in th["P1b_delays"]:
        for arm in [a["name"] for a in cc["blocks"]["D"]["arms"]]:
            sc = f"D_delay{dl}_{arm}"
            lqr_e = base_mean(sc, "lqr_tuned", em)
            for k, (rev, en) in enumerate(zip(seed_means("D", sc, "v2", "strong_reversals_per_s"), seed_means("D", sc, "v2", em))):
                _finite([rev, en, lqr_e], f"P1b {sc}")
                p1b.append({"condition": sc, "seed": seeds[k], "strong_reversals_per_s": rev, "energy": en, "lqr_energy": lqr_e,
                            "met": bool(rev <= th["P1b_max_strong_reversals"] and en <= th["P1b_max_energy_ratio_lqr"] * lqr_e)})
    out["P1b"] = {"metric": em, "checks": p1b, "met": all(x["met"] for x in p1b)}
    sc = th["P3_condition"]
    pe1, pe2 = float(np.mean(seed_means("D", sc, "v1", em))), float(np.mean(seed_means("D", sc, "v2", em)))
    w2 = float(np.median(seed_means("D", sc, "v2", "final_omega")))
    wl = base_mean(sc, "lqr_tuned", "final_omega")
    _finite([pe1, pe2, w2, wl], "P3")
    out["P3"] = {"condition": sc, "metric": em, "v1_power_mean_over_seeds": pe1, "v2_power_mean_over_seeds": pe2,
                 "v2_median_seed_final_omega": w2, "lqr_final_omega": wl,
                 "met": bool(pe2 <= th["P3_max_energy_ratio_v1"] * pe1 and w2 <= wl + th["P3_max_wheel_speed_excess"])}
    return out


# ================================================================ chatter diagnostic check
def episode_cluster_rate_ci(rows, num, den, B, seed) -> list:
    """95 % interval of sum(num)/sum(den) resampling episode SEEDS with all their rows (every controller and every
    delay scenario that reuses the seed), so 12 controllers x 5 delays on one seed are never 60 independent observations."""
    keys = sorted({int(r["seed"]) for r in rows})        # the C delay scenarios reuse the same seeds: cluster by seed
    if not keys:
        return [math.nan, math.nan]
    pos = {k: i for i, k in enumerate(keys)}
    n_num, n_den = np.zeros(len(keys)), np.zeros(len(keys))
    for r in rows:
        i = pos[int(r["seed"])]
        n_num[i] += bool(num(r)); n_den[i] += bool(den(r))
    if n_den.sum() == 0:
        return [math.nan, math.nan]
    rng = np.random.default_rng(seed)
    ii = rng.integers(0, len(keys), (B, len(keys)))
    d = n_den[ii].sum(axis=1)
    rate = np.where(d > 0, n_num[ii].sum(axis=1) / np.maximum(d, 1), np.nan)
    return [float(np.nanpercentile(rate, 2.5)), float(np.nanpercentile(rate, 97.5))]


def cluster_count(rows, den) -> int:
    """Number of distinct episode seeds with at least one row in the denominator."""
    return len({int(r["seed"]) for r in rows if den(r)})


def evaluate_chatter(rows, cc) -> dict:
    c, st = cc["blocks"]["C"], cc["statistics"]
    B, bs = st["bootstrap_resamples"], st["bootstrap_seed"]
    rr = [r for r in rows if r["block"] == "C"]
    lqr_d1 = [r["energy_copper_J"] for r in rr if r["scenario"] == "C_delay1" and r["controller"] == "lqr_tuned"]
    e_thr = c["energy_label_factor"] * float(np.median(lqr_d1)) if lqr_d1 else math.nan
    trip = lambda r: not math.isnan(r["chatter_trip_s"])  # noqa: E731
    plant = lambda r: r["plant_hazard"] > 0.5  # noqa: E731
    energy = lambda r: r["energy_copper_J"] > e_thr  # noqa: E731

    kmin = int(c["min_clusters_for_verdict"])

    def cm(sub, label):
        tp = sum(1 for r in sub if label(r) and trip(r)); fn = sum(1 for r in sub if label(r) and not trip(r))
        fp = sum(1 for r in sub if not label(r) and trip(r)); tn = sum(1 for r in sub if not label(r) and not trip(r))
        ns, nf = cluster_count(sub, label), cluster_count(sub, lambda r: not label(r))
        return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "sensitivity": tp / (tp + fn) if tp + fn else math.nan,
                "sensitivity_ci95_episode_cluster": episode_cluster_rate_ci(sub, lambda r: label(r) and trip(r), label, B, bs),
                "sensitivity_clusters": ns, "sensitivity_evaluable": ns >= kmin,
                "false_trip_rate": fp / (fp + tn) if fp + tn else math.nan,
                "false_trip_ci95_episode_cluster": episode_cluster_rate_ci(sub, lambda r: trip(r) and not label(r),
                                                                           lambda r: not label(r), B, bs),
                "false_trip_clusters": nf, "false_trip_evaluable": nf >= kmin}

    d1 = [r for r in rr if json.loads(r["label"]).get("delay_steps") == 1]
    full = lambda sub: [r for r in sub if r["duration"] >= c["window_s"] - 1e-9]  # noqa: E731
    out = {"energy_label_threshold_J": e_thr, "plant_label": cm(rr, plant), "energy_label": cm(rr, energy),
           "delay1_including_push_sets": cm(d1, plant),
           "plant_label_duration_ge_window": cm(full(rr), plant),
           "delay1_including_push_sets_duration_ge_window": cm(full(d1), plant),
           "rows_shorter_than_window": len(rr) - len(full(rr)),
           "by_family": {f: cm([r for r in rr if r["family"] == f], plant) for f in sorted({r["family"] for r in rr})},
           "by_scenario": {s: cm([r for r in rr if r["scenario"] == s], plant) for s in sorted({r["scenario"] for r in rr})},
           "hazard_episodes_by_family": {f: sum(1 for r in rr if r["family"] == f and plant(r)) for f in sorted({r["family"] for r in rr})},
           "min_clusters_for_verdict": kmin}
    tt = [r["chatter_trip_s"] for r in rr if plant(r) and trip(r)]
    on = [r["hazard_onset_s"] for r in rr if plant(r) and trip(r)]
    out["trip_time_s_median"] = float(np.median(tt)) if tt else math.nan
    out["hazard_onset_s_median"] = float(np.median(on)) if on else math.nan
    out["latency_note"] = ("Trip times use a 1 s window and hazard onsets a 2 s window, so trip minus onset is biased "
                           "negative by up to 1 s; both are reported separately.")
    pl, dd = out["plant_label"], out["delay1_including_push_sets"]
    sl, fu = pl["sensitivity_ci95_episode_cluster"][0], dd["false_trip_ci95_episode_cluster"][1]
    if not (pl["sensitivity_evaluable"] and dd["false_trip_evaluable"]) or not (math.isfinite(sl) and math.isfinite(fu)):
        out["consistent_with_QA"] = "not evaluable"
    else:
        out["consistent_with_QA"] = bool(sl >= c["sensitivity_lower_bound_min"] and fu <= c["false_trip_upper_bound_max"])
    out["evaluability_note"] = (f"A verdict needs >= {kmin} distinct episode seeds with hazard rows (sensitivity) and with "
                                f"rows without hazard at delay 1 (false trips): {pl['sensitivity_clusters']} and "
                                f"{dd['false_trip_clusters']} here.")
    out["note"] = ("Criteria were informed by the #77 QA result (not blind). The plant label uses motor current, which in "
                   "voltage mode is close to a clipped function of the command, so it is not fully independent of the rule; "
                   "its thresholds are not validated. The rule stays PROVISIONAL whatever the result; hardware validation "
                   "only through a team-approved, protected procedure (#89).")
    return out


# ================================================================ freeze and run
def frozen_code_files() -> list:
    """Every file whose content defines the evaluation: rwrl code, rwp simulator code and parameter files,
    the evaluation script, and the configurations it reads."""
    from .._rwp import RWP_DIR
    rw = ROOT / "rwrl"
    return sorted([*rw.rglob("*.py"), *(RWP_DIR / "rwp").glob("*.py"), *(RWP_DIR / "params").glob("*.toml"),
                   ROOT / "scripts" / "eval_controllers_v80.py",
                   *[CONFIG_DIR / n for n in ("env_default.toml", "train_ppo_v2.toml", "lqr_tuned.toml", "filtered_tuned.toml",
                                              "selection_frozen.toml", "retrain_v2.toml")]])


def _rel(p):
    p = Path(p)
    for base in (ROOT, ROOT.parent):
        if p.is_relative_to(base):
            return str(p.relative_to(base))
    return str(p)


def software_versions() -> dict:
    """Library versions that can change results; frozen and re-checked before a run."""
    import gymnasium
    import scipy
    import stable_baselines3
    import torch
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
            "stable_baselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__}


def freeze_record(cc, config_path=COMPARE_CONFIG, runs_root=None) -> dict:
    from .. import robustness, scenarios
    blocks = build_blocks(cc)
    return {"label": LABEL, "config": str(Path(config_path).name), "config_sha256": sha256_file(config_path),
            "policies_sha256": {k: sha256_file(p) for k, p in policy_paths(cc, runs_root).items()},
            "code_sha256": {_rel(p): sha256_file(p) for p in frozen_code_files() if "__pycache__" not in str(p)},
            "software": software_versions(),
            "frozen_suite_fingerprints": {"E1_E9": _sha_obj(scenarios.build(False)), "robustness": _sha_obj(robustness.build(False))},
            "block_fingerprints": block_fingerprints(blocks),
            "episodes_per_block": {b: sum(len(sc["episodes"]) for sc in blk.values()) for b, blk in blocks.items()},
            "exposed_seeds_sha256": _sha_obj(sorted(exposed_seeds(cc)))}


def _git_head():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _uncommitted(files) -> int | None:
    """Number of frozen files whose content is not in the git HEAD commit (untracked, staged or modified)."""
    import subprocess
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *map(str, files)], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout
        return sum(1 for line in out.splitlines() if line.strip())
    except Exception:  # noqa: BLE001
        return None


def _git_ignored(path) -> bool | None:
    import subprocess
    try:
        return subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode == 0
    except Exception:  # noqa: BLE001
        return None


def write_freeze(cc, path=FREEZE_PATH, config_path=COMPARE_CONFIG, runs_root=None) -> dict:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: the evaluation is already frozen")
    rec = {**freeze_record(cc, config_path, runs_root), "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "git_head": _git_head(), "frozen_files_not_committed": _uncommitted(frozen_code_files() + [Path(config_path)]),
           "freeze_file_git_ignored": _git_ignored(path),
           "note": ("Only a commit (or another immutable record) of this file and the frozen files protects against "
                    "deleting and recreating the freeze; the default location is in a git-ignored folder.")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as fh:                           # exclusive create: never overwrites
        fh.write(json.dumps(rec, indent=1))
    return rec


def freeze_diff(cc, path=FREEZE_PATH, config_path=COMPARE_CONFIG, runs_root=None) -> tuple:
    """(saved freeze record, changed keys, changed sub-keys) against the current state; raises if no freeze exists."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: freeze the evaluation (--freeze) before running it")
    saved = json.loads(path.read_text())
    now = freeze_record(cc, config_path, runs_root)
    diff = [k for k in now if now[k] != saved.get(k)]
    detail = {k: sorted(set(now[k]) ^ set(saved.get(k) or {}) | {x for x in now[k] if now[k].get(x) != (saved.get(k) or {}).get(x)})
              for k in diff if isinstance(now[k], dict)}
    return saved, diff, detail


def check_freeze(cc, path=FREEZE_PATH, config_path=COMPARE_CONFIG, runs_root=None) -> dict:
    saved, diff, detail = freeze_diff(cc, path, config_path, runs_root)
    if diff:
        raise RuntimeError(f"the frozen evaluation changed since it was frozen: {diff} {detail}")
    return saved


def provenance() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "versions": software_versions(),
            "git_head": _git_head()}


def runlog_path(cc, freeze_path=FREEZE_PATH) -> Path:
    return Path(freeze_path).with_name(cc["run"]["runlog_name"])


def _runlog_read(path) -> list:
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _runlog_append(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


CSV_COLS = ["block", "scenario", "controller", "family", "ppo_seed", "seed", "dist", "label", "failure_class", *FIELDS]


def _write_csv(path, rows):
    with open(path, "x", newline="") as fh:              # exclusive create
        w = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_rows(path) -> list:
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            r = dict(r)
            r["seed"], r["ppo_seed"] = int(r["seed"]), int(r["ppo_seed"])
            for k in FIELDS:
                r[k] = float(r[k])
            rows.append(r)
    return rows


def determinism_mismatches(jobs, rows, table, k, seed=0) -> tuple:
    """Re-run k randomly chosen jobs serially in this process; indices whose rows differ in any field."""
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(jobs), size=min(k, len(jobs)), replace=False).tolist())
    _init_worker(table)
    return [i for i in pick if json.dumps(run_job(jobs[i]), sort_keys=True, default=str) != json.dumps(rows[i], sort_keys=True, default=str)], pick


DECISIONS = ("T1", "T2", "T3", "T4", "P1b", "P3", "chatter_consistent_with_QA")


def _decisions(conf, chat) -> dict:
    d = {t: conf[t]["supported"] for t in ("T1", "T2", "T3", "T4")}
    d.update(P1b=conf["P1b"]["met"], P3=conf["P3"]["met"], chatter_consistent_with_QA=chat["consistent_with_QA"])
    return d


def exposure_sensitivity(rows, cc, conf, chat) -> dict:
    """Pre-registered sensitivity analysis: every row whose seed is an exposed seed is removed (all primary blocks);
    summaries, T1-T4 (Holm within the reduced set), P1b, P3 and the chatter criteria are recomputed."""
    ex = exposed_seeds(cc)
    kept = [r for r in rows if int(r["seed"]) not in ex]
    conf_x, chat_x = evaluate_confirmatory(kept, cc), evaluate_chatter(kept, cc)
    a, b = _decisions(conf, chat), _decisions(conf_x, chat_x)
    per_block = {blk: {"rows_removed": sum(1 for r in rows if r["block"] == blk and int(r["seed"]) in ex),
                       "rows_kept": sum(1 for r in kept if r["block"] == blk)} for blk in PRIMARY_BLOCKS}
    return {"excluded_seeds": len(ex), "rows_removed": len(rows) - len(kept), "per_block": per_block,
            "T3_T4_episodes": {"primary": conf["T3"]["episodes_in_set"], "excluded": conf_x["T3"]["episodes_in_set"]},
            "decisions_primary": a, "decisions_excluding_exposed": b,
            "changed": [k for k in DECISIONS if a[k] != b[k]],
            "p_holm": {t: {"primary": conf[t]["p_holm"], "excluding_exposed": conf_x[t]["p_holm"]} for t in ("T1", "T2", "T3", "T4")},
            "confirmatory": conf_x, "chatter": chat_x, "summary": summarize_all(kept, cc),
            "note": "The primary result is the reported outcome; a decision listed in 'changed' is exposure-sensitive."}


def _analysis(out, cc) -> dict:
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    rows = [r for b in PRIMARY_BLOCKS for r in read_rows(out / f"episodes_{b}.csv")]
    fe = cc["blocks"]["FE"]
    conf, chat = evaluate_confirmatory(rows, cc), evaluate_chatter(rows, cc)
    return {**manifest, "fe_notes": {k: fe[k] for k in ("deterministic_replays", "noise_only", "reported_separately")},
            "summary": summarize_all(rows, cc), "confirmatory": conf, "chatter": chat,
            "exposure_sensitivity": exposure_sensitivity(rows, cc, conf, chat)}


def analyze(out_dir, cc) -> dict:
    """FIRST analysis of a run, from the saved episode CSVs (no simulation). Writes summary.json once."""
    out = Path(out_dir)
    result = _analysis(out, cc)
    with open(out / "summary.json", "x") as fh:           # never overwrites the first summary
        fh.write(json.dumps(result, indent=1, default=float))
    sec = out / "secondary_seen" / "episodes_S.csv"
    if sec.exists():
        with open(out / "secondary_seen" / "summary_S.json", "x") as fh:
            fh.write(json.dumps({"label": LABEL + " - SECONDARY, SEEN DURING v2 DESIGN, NO CONFIRMATORY USE",
                                 "summary": summarize_all(read_rows(sec), cc)}, indent=1, default=float))
    return result


def reanalyze(out_dir=OUT_DIR, cc=None, freeze_path=FREEZE_PATH, config_path=COMPARE_CONFIG, runs_root=None) -> tuple:
    """--from-saved: re-check the freeze, check that the saved run belongs to it, recompute every statistic from the
    saved CSVs and write them into a NEW reanalysis_<time>/ folder. The first summary and report are never touched."""
    cc = cc or load_compare_config(config_path)
    out = Path(out_dir)
    for f in ("manifest.json", "summary.json", *(f"episodes_{b}.csv" for b in PRIMARY_BLOCKS)):
        if not (out / f).exists():
            raise FileNotFoundError(f"{out / f} missing: not a complete #80 run folder")
    saved, diff, detail = freeze_diff(cc, freeze_path, config_path, runs_root)
    if diff:
        raise RuntimeError(f"re-analysis refused: the frozen evaluation changed since it was frozen: {diff} {detail}")
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest.get("freeze") != saved:
        raise RuntimeError("re-analysis refused: the saved run was made under a different freeze record")
    res = _analysis(out, cc)
    res["reanalysis"] = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "matches_freeze": True,
                         "matches_first_summary": _strip_reanalysis(res) == _strip_reanalysis(json.loads((out / "summary.json").read_text()))}
    sub = out / f"reanalysis_{time.strftime('%Y%m%d_%H%M%S')}"
    sub.mkdir()
    (sub / "summary_reanalysis.json").write_text(json.dumps(res, indent=1, default=float))
    return res, sub


def _strip_reanalysis(res) -> str:
    return json.dumps({k: v for k, v in res.items() if k != "reanalysis"}, sort_keys=True, default=float)


def run_all(cc=None, out_dir=OUT_DIR, freeze_path=FREEZE_PATH, config_path=COMPARE_CONFIG, runs_root=None, workers=8,
            smoke=False, smoke_episodes=2, smoke_steps=150, determinism_jobs=24, include_secondary=None) -> dict:
    """Run every block once; episode rows are written before any analysis. smoke=True: seeds shifted out of every
    held-out range, few short episodes, and the held-out guard stays active."""
    cc = cc or load_compare_config(config_path)
    frozen = check_freeze(cc, freeze_path, config_path, runs_root)
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists: the held-out evaluation runs once")
    log = runlog_path(cc, freeze_path)
    if not smoke and any(e.get("event") == "start" and not e.get("smoke") and e.get("config_sha256") == frozen["config_sha256"]
                         for e in _runlog_read(log)):
        raise FileExistsError(f"{log} already records a held-out run of this configuration: the evaluation runs once")
    blocks = build_blocks(cc, shift=cc["seeds"]["smoke_shift"] if smoke else 0)
    lo, hi = heldout_range(cc)
    if smoke and any(lo <= s < hi for s in all_seeds(blocks, PRIMARY_BLOCKS + ("S",))):
        raise HeldoutSeedRefused("smoke run would touch a held-out seed")
    table = worker_table(cc, controller_table(cc, runs_root))
    table["authorized"] = not smoke                       # the only place a held-out seed is authorized
    sec = cc["blocks"]["S"]["enabled"] if include_secondary is None else include_secondary
    kw = dict(max_episodes=smoke_episodes, max_steps=smoke_steps) if smoke else {}
    out.mkdir(parents=True)                               # before any simulation: a crash leaves a trace
    started = {"event": "start", "at": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": smoke, "out_dir": str(out),
               "config_sha256": frozen["config_sha256"], "provenance": provenance()}
    (out / "run_started.json").write_text(json.dumps(started, indent=1, default=str))
    _runlog_append(log, started)
    t0 = time.perf_counter()
    cfgs, jobs = build_jobs(blocks, table["ctrls"], PRIMARY_BLOCKS, **kw)
    table["cfgs"] = cfgs
    rows = run_jobs(jobs, table, workers)
    t_primary = time.perf_counter() - t0
    for b in PRIMARY_BLOCKS:
        _write_csv(out / f"episodes_{b}.csv", [r for r in rows if r["block"] == b])
    mism, pick = determinism_mismatches(jobs, rows, table, determinism_jobs)
    manifest = {"label": LABEL, "smoke": smoke, "freeze": frozen, "provenance": provenance(), "seconds_primary": t_primary,
                "exposure": cc["exposure"],
                "episodes": {b: sum(1 for r in rows if r["block"] == b) for b in PRIMARY_BLOCKS},
                "determinism_check": {"jobs_rerun_serially": len(pick), "mismatches": len(mism)}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    if mism:
        _runlog_append(log, {"event": "determinism_failure", "at": time.strftime("%Y-%m-%d %H:%M:%S"), "out_dir": str(out),
                             "mismatches": len(mism)})
        print("\n" + "=" * 78 + f"\nDETERMINISM CHECK FAILED: {len(mism)} of {len(pick)} re-run episodes differ.\n"
              f"Rows are kept in {out}; no analysis was written.\n" + "=" * 78, file=sys.stderr)
        raise RuntimeError(f"determinism check failed for {len(mism)} of {len(pick)} re-run episodes; rows kept in {out}")
    if sec:
        cfgs_s, jobs_s = build_jobs(blocks, table["ctrls"], ("S",), **kw)
        table["cfgs"] = cfgs_s
        sec_rows = run_jobs(jobs_s, table, workers)
        (out / "secondary_seen").mkdir()
        _write_csv(out / "secondary_seen" / "episodes_S.csv", sec_rows)
        manifest["episodes"]["S"] = len(sec_rows)
    manifest["seconds_total"] = time.perf_counter() - t0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    res = analyze(out, cc)
    with open(out / "report.md", "x") as fh:
        fh.write(report_md(res))
    plot_summary(res, out)
    _runlog_append(log, {"event": "end", "at": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": smoke, "out_dir": str(out),
                         "config_sha256": frozen["config_sha256"]})
    return res


# ================================================================ report and plots (from saved results)
def _fmt(x, nd=3):
    if isinstance(x, str):
        return x
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _exposure_lines(ex) -> list:
    L = ["## Exposure of held-out episodes (disclosed before the run)", "",
         "The primary seeds were not used for any training, selection, tuning or analysis decision, but they are NOT "
         "completely untouched: an early version of the #80 tests simulated or reset some of them. No value from those "
         "episodes was printed, stored or used.", ""]
    for c in ex.get("closed_loop", []):
        L.append(f"- Closed loop: seed {c['seed']:,} ({c['block']} {c['scenario']}, episode {c['episode']}), "
                 f"{' and '.join(c['controllers'])}, {c['steps']} of {c['of_steps']} steps; {c['observed']}.")
    for c in ex.get("open_loop", []):
        L.append(f"- Open loop: seed {c['seed']:,} ({c['block']} {c['scenario']}, episode {c['episode']}), constant command "
                 f"{c['command']}, {c['steps']} steps; {c['observed']}.")
    L += [f"- Reset only: {ex.get('reset_only', '')}.",
          f"- Exposed seeds in total: {len(ex.get('exposed_seeds', []))}. Handling: {ex.get('handling', '')}.", ""]
    return L


def report_md(res) -> str:
    S, C, X = res["summary"], res["confirmatory"], res["chatter"]
    E = res.get("exposure_sensitivity", {})
    det = res["determinism_check"]
    L = ["# Held-out controller comparison (#80)", "", f"**{res['label']}**", ""]
    if det.get("mismatches"):
        L += [f"**DETERMINISM CHECK FAILED: {det['mismatches']} of {det['jobs_rerun_serially']} re-run episodes differ.**", ""]
    if "reanalysis" in res:
        L += [f"Re-analysis from saved rows at {res['reanalysis']['at']}; matches the freeze record: "
              f"{res['reanalysis']['matches_freeze']}; identical to the first summary: {res['reanalysis']['matches_first_summary']}.", ""]
    L += _exposure_lines(res.get("exposure", {}))
    L += ["Primary blocks use the held-out seeds above. Secondary results on seen seeds are in `secondary_seen/` and never "
          "enter a test.", f"Smoke run: {res['smoke']}. Determinism check: {det}.", "",
          "## Pre-registered confirmatory tests (Holm, one-sided, alpha 0.05)", "",
          "| Test | Raw p | Holm p | Point criterion | Seeds non-inferior | Supported |", "|---|---|---|---|---|---|"]
    for t in ("T1", "T2", "T3", "T4"):
        k = f"{C[t]['seeds_non_inferior']} of 5 (need {C[t]['seeds_required']})" if t in ("T3", "T4") else "-"
        pc = (f"bootstrap {C[t]['point_criterion_bootstrap']}, seeds {C[t]['point_criterion_seeds']}" if t in ("T3", "T4")
              else str(C[t]["point_criterion"]))
        L.append(f"| {t} | {_fmt(C[t]['p_raw'], 4)} | {_fmt(C[t]['p_holm'], 4)} | {pc} | {k} | {C[t]['supported']} |")
    L += ["", "T3/T4: no nominal 5 % error rate is claimed (see T34_error_rate_note in the configuration). T3 per-seed "
              "criterion (b): each v2 seed against each v1 seed (>= 3 of 5 pairings) for T3, against LQR for T4.",
          f"Threshold P1b met: {C['P1b']['met']} ({sum(x['met'] for x in C['P1b']['checks'])}/{len(C['P1b']['checks'])} seed-conditions). "
          f"Threshold P3 met: {C['P3']['met']}.", ""]
    if E:
        L += ["## Exposure sensitivity analysis (pre-registered)", "",
              f"Rows whose seed is one of the {E['excluded_seeds']} exposed seeds removed: {E['rows_removed']} rows "
              f"(per block: " + ", ".join(f"{b} {v['rows_removed']}" for b, v in E["per_block"].items()) + "). "
              f"T3/T4 set: {E['T3_T4_episodes']['primary']} -> {E['T3_T4_episodes']['excluded']} episodes.", "",
              "| Decision | Primary | Excluding exposed seeds | Exposure-sensitive |", "|---|---|---|---|"]
        for k in DECISIONS:
            a, b = E["decisions_primary"][k], E["decisions_excluding_exposed"][k]
            extra = f" (Holm p {_fmt(E['p_holm'][k]['primary'], 4)} / {_fmt(E['p_holm'][k]['excluding_exposed'], 4)})" if k in E["p_holm"] else ""
            L.append(f"| {k}{extra} | {a} | {b} | {'YES' if k in E['changed'] else 'no'} |")
        L += ["", E["note"], ""]
    for blk in PRIMARY_BLOCKS:
        if blk not in S:
            continue
        L += [f"## Block {blk}", "", "| Scenario | Controller group | Success (seed min-max or CI) | Mean energy per episode J (all ep.; favours short failures) "
              "| Power J/s (total E / total t, all ep.) | Power J/s (successful ep.) | Final wheel speed | Worst 1 s sat. | Strong rev./s | 2-8 Hz | >10 Hz |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for sc0, d in S[blk].items():
            sc = sc0 + (" [replay of seen episodes]" if blk == "FE" and sc0 in res.get("fe_notes", {}).get("deterministic_replays", []) else
                        " [noise-only refresh]" if blk == "FE" and sc0 in res.get("fe_notes", {}).get("noise_only", []) else
                        " [reported separately; OOD]" if blk == "FE" and sc0 in res.get("fe_notes", {}).get("reported_separately", []) else "")
            for fam, g in d["groups"].items():
                L.append(f"| {sc} | {fam} (median seed; worst) | {_fmt(g['success_rate']['median'])} [{_fmt(g['success_rate']['min'])}-{_fmt(g['success_rate']['max'])}] "
                         f"| {_fmt(g['energy_copper_J']['median'], 2)} ({_fmt(g['energy_copper_J']['worst'], 2)}) | {_fmt(g['power_ratio_of_sums']['median'], 2)} "
                         f"({_fmt(g['power_ratio_of_sums']['worst'], 2)}) | {_fmt(g['power_success_only']['median'], 2)} "
                         f"| {_fmt(g['final_omega']['median'], 1)} ({_fmt(g['final_omega']['worst'], 1)}) | {_fmt(g['max_window_saturated_frac']['median'])} "
                         f"| {_fmt(g['strong_reversals_per_s']['median'], 2)} | {_fmt(g['osc_band_share_2_8hz']['median'])} | {_fmt(g['action_hf_share']['median'])} |")
            for b in BASELINES:
                if b in d["controllers"]:
                    s = d["controllers"][b]
                    m = s["all_episode_mean"]
                    L.append(f"| {sc} | {b} | {_fmt(s['success_rate'])} [{_fmt(s['success_ci95'][0])}-{_fmt(s['success_ci95'][1])}] "
                             f"| {_fmt(m['energy_copper_J'], 2)} | {_fmt(s['power_ratio_of_sums'], 2)} | {_fmt(s['power_success_only'], 2)} "
                             f"| {_fmt(m['final_omega'], 1)} | {_fmt(m['max_window_saturated_frac'])} | {_fmt(m['strong_reversals_per_s'], 2)} "
                             f"| {_fmt(m['osc_band_share_2_8hz'])} | {_fmt(m['action_hf_share'])} |")
        L.append("")
    pl, d1 = X["plant_label"], X["delay1_including_push_sets"]
    L += ["## Provisional chatter diagnostic (block C, plant-based ground truth)", "",
          f"Sensitivity {_fmt(pl['sensitivity'])} (95 % episode-cluster interval {_fmt(pl['sensitivity_ci95_episode_cluster'][0])}-"
          f"{_fmt(pl['sensitivity_ci95_episode_cluster'][1])}; {pl['tp']} of {pl['tp'] + pl['fn']} hazard rows; "
          f"{pl['sensitivity_clusters']} hazard seeds). Delay 1 including push sets: {d1['fp']} false trips of "
          f"{d1['fp'] + d1['tn']} rows without hazard (upper 95 % {_fmt(d1['false_trip_ci95_episode_cluster'][1])}; "
          f"{d1['false_trip_clusters']} seeds). Consistent with QA: {X['consistent_with_QA']}.", "", X["evaluability_note"], "",
          "| Rows | Hazard rows | Detected | Hazard seeds | False trips / rows without hazard | Seeds without hazard |", "|---|---|---|---|---|---|"]
    for name, m in [*((f"family {f}", m) for f, m in X["by_family"].items()),
                    ("all, duration >= window", X["plant_label_duration_ge_window"]),
                    ("delay 1 incl. push sets, duration >= window", X["delay1_including_push_sets_duration_ge_window"])]:
        L.append(f"| {name} | {m['tp'] + m['fn']} | {m['tp']} | {m['sensitivity_clusters']} | {m['fp']} / {m['fp'] + m['tn']} | {m['false_trip_clusters']} |")
    L += ["", f"Rows shorter than the hazard window (cannot be labelled hazardous): {X['rows_shorter_than_window']}.", "",
          X["latency_note"], "", X["note"], ""]
    return "\n".join(L) + "\n"


def plot_summary(res, out_dir) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..plots import BANNER
    out_dir = Path(out_dir)
    S = res["summary"]
    files = []
    if "D" in S:
        delays = sorted({int(k.split("_")[1][5:]) for k in S["D"]})
        arms = sorted({k.split("_", 2)[2] for k in S["D"]})
        panels = [("success_rate", "success rate"), ("power_ratio_of_sums", "copper power, total E / total t [J/s]"),
                  ("strong_reversals_per_s", "strong reversals [1/s]"), ("max_window_saturated_frac", "worst 1 s saturated share"),
                  ("final_omega", "final |wheel speed| [rad/s]"), ("osc_band_share_2_8hz", "2-8 Hz share")]
        fig, axs = plt.subplots(len(arms), len(panels), figsize=(4 * len(panels), 3.6 * len(arms)), squeeze=False)
        for i, arm in enumerate(arms):
            for j, (m, lab) in enumerate(panels):
                ax = axs[i, j]
                for fam, col in (("v1", "C3"), ("v2", "C0")):
                    med = [S["D"][f"D_delay{d}_{arm}"]["groups"][fam][m]["median"] for d in delays]
                    lo = [S["D"][f"D_delay{d}_{arm}"]["groups"][fam][m]["min"] for d in delays]
                    hi = [S["D"][f"D_delay{d}_{arm}"]["groups"][fam][m]["max"] for d in delays]
                    ax.plot(delays, med, "o-", color=col, label=f"PPO {fam} (median, seed range)")
                    ax.fill_between(delays, lo, hi, color=col, alpha=0.2)
                for b, col in (("lqr_tuned", "k"), ("lqg", "m")):
                    cs = [S["D"][f"D_delay{d}_{arm}"]["controllers"][b] for d in delays]
                    v = [c[m] if m in ("success_rate", "power_ratio_of_sums") else c["all_episode_mean"][m] for c in cs]
                    ax.plot(delays, v, "s--", color=col, label=b)
                ax.axvspan(0.5, 3.5, color="0.9", zorder=0)
                ax.set_title(f"{lab} ({arm})", fontsize=9)
                ax.set_xlabel("delay [control steps] (grey: v2 training range)")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"Delay sweep (block D, held-out seeds; exposure disclosed in the report)\n{LABEL}\n{BANNER}", color="firebrick", fontsize=9)
        fig.tight_layout()
        files.append(out_dir / "delay_sweep.png")
        fig.savefig(files[-1], dpi=100)
        plt.close(fig)
    for blk in ("FE", "FR"):
        if blk not in S:
            continue
        scs = list(S[blk])
        fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(scs)), 4.5))
        x = np.arange(len(scs))
        for k, (fam, col) in enumerate((("v1", "C3"), ("v2", "C0"))):
            g = [S[blk][sc]["groups"][fam]["success_rate"] for sc in scs]
            med = np.array([v["median"] for v in g])
            ax.errorbar(x + (k - 1.5) * 0.15, med, yerr=[med - [v["min"] for v in g], [v["max"] for v in g] - med],
                        fmt="o", color=col, capsize=2, label=f"PPO {fam} (median, seed range)")
        for k, (b, col) in enumerate((("lqr_tuned", "k"), ("lqg", "m"))):
            ax.plot(x + (k + 0.5) * 0.15, [S[blk][sc]["controllers"][b]["success_rate"] for sc in scs], "s", color=col, label=b)
        ax.set_xticks(x, scs, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("success rate")
        ax.legend(fontsize=7)
        ax.set_title(f"Block {blk} (held-out seeds; exposure disclosed in the report)\n{LABEL}\n{BANNER}", color="firebrick", fontsize=8)
        fig.tight_layout()
        files.append(out_dir / f"success_{blk}.png")
        fig.savefig(files[-1], dpi=100)
        plt.close(fig)
    return files
