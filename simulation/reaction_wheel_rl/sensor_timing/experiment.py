"""IMU sample-timing tolerance experiment t1 (configs/imu_timing_v1.toml). SIMULATION ONLY.

Steps: --freeze (before any episode) -> --run (once). The run refuses if the config, this package, the runner
script, the environment sources or any model file changed since the freeze, or if results already exist.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "imu_timing_v1.toml"
OUT = ROOT / "results" / "imu_timing_v1"
FREEZE = OUT / "freeze.json"
GUARDED = [(4_000_000, 4_420_000, "#80 held-out"), (13_000_000, 13_100_000, "v2.1 held-out")]
METRICS = ("success", "energy_copper_J", "final_omega", "strong_reversals_per_s", "max_window_saturated_frac",
           "saturated_frac", "total_variation_per_s", "rms_theta_deg", "return")
LABEL = "SIMULATION ONLY - illustrative prototype parameters; bench-measured IMU timing only (not bicycle data)"


def load_config(path=CONFIG) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def env_cfg(tc):
    from rwrl.rl.train import env_config, load_train_config
    return env_config(load_train_config(ROOT / "configs" / tc["evaluation"]["train_config"]))


def check_seeds(seeds, allow_smoke=False):
    for s in seeds:
        for lo, hi, what in GUARDED:
            if lo <= int(s) < hi:
                raise ValueError(f"seed {int(s):,} is in the {what} range; this experiment never uses it")
        if int(s) < 15_000_000 or int(s) >= 16_000_000:
            raise ValueError(f"seed {int(s):,} is outside this experiment's range 15,000,000-15,999,999")


# ---------------------------------------------------------------- freeze
def frozen_files() -> list:
    files = [CONFIG, ROOT / "scripts" / "imu_timing_v1.py", ROOT / "configs" / "train_ppo_v2.toml",
             ROOT / "configs" / "env_default.toml"]
    files += sorted((ROOT / "sensor_timing").glob("*.py"))
    files += sorted((ROOT / "rwrl").rglob("*.py"))
    files += sorted((ROOT.parent / "reaction_wheel_prototype" / "rwp").rglob("*.py"))
    files += sorted((ROOT.parent / "reaction_wheel_prototype" / "params").glob("*.toml"))
    return files


def model_paths(runs_root) -> dict:
    return {f"v2_s{s}": Path(runs_root) / f"seed_{s}" / "selected.zip" for s in range(5)}


def check_models(tc, runs_root) -> dict:
    out = {}
    for name, p in model_paths(runs_root).items():
        h = sha256(p)
        if h != tc["models"][name]:
            raise RuntimeError(f"{p}: sha256 {h} differs from the pinned {tc['models'][name]}")
        out[name] = str(p)
    return out


def freeze_record(tc, runs_root) -> dict:
    return {"files": {str(p.relative_to(ROOT.parent)): sha256(p) for p in frozen_files()},
            "models": {k: sha256(p) for k, p in model_paths(runs_root).items()}}


def write_freeze(tc, runs_root, path=FREEZE):
    check_models(tc, runs_root)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: the protocol is frozen once")
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), **freeze_record(tc, runs_root), "label": LABEL}
    path.write_text(json.dumps(rec, indent=1))
    return rec


def check_freeze(tc, runs_root, path=FREEZE) -> dict:
    saved = json.loads(Path(path).read_text())
    now = freeze_record(tc, runs_root)
    diff = [k for k in set(saved["files"]) | set(now["files"]) if saved["files"].get(k) != now["files"].get(k)]
    diff += [k for k in saved["models"] if saved["models"][k] != now["models"].get(k)]
    if diff:
        raise RuntimeError(f"changed since the freeze: {sorted(diff)}")
    return saved


# ---------------------------------------------------------------- jobs and workers
def jobs(tc, seed_base=None, episodes=None, controllers=None, smoke=False):
    e = tc["evaluation"]
    base = e["seed_base"] if seed_base is None else seed_base
    n = e["episodes"] if episodes is None else episodes
    seeds = [base + i for i in range(n)]
    check_seeds(seeds)
    if not smoke and base != e["seed_base"]:
        raise ValueError("the main run uses the frozen seed base only")
    if smoke and base == e["seed_base"]:
        raise ValueError("smoke checks never use the main episodes")
    return [(cond, int(d), c, s) for cond in tc["conditions"] for d in e["delays"]
            for c in (controllers or e["controllers"]) for s in seeds]


def controller_table(tc, runs_root) -> dict:
    from stable_baselines3 import PPO
    from rwrl.rl.export import extract_actor
    t = {}
    for name, p in check_models(tc, runs_root).items():
        a = extract_actor(PPO.load(p, device="cpu"))
        if a["obs_dim"] != 6:
            raise ValueError(f"{name}: {a['obs_dim']} inputs, expected 6")
        t[name] = ("actor", a)
    t["lqr_tuned"] = ("baseline", "lqr_tuned")
    t["lqg"] = ("baseline", "lqg")
    return t


_W = {}


def _init(table):
    from rwrl.rl.heldout import install_reset_guard
    _W.clear()
    _W.update(table)
    install_reset_guard((4_000_000, 4_420_000))          # #80 guard, fails closed for its held-out range


def run_job(job) -> dict:
    cond, delay, cname, seed = job
    check_seeds([seed])
    from rwrl.env import ReactionWheelBalanceEnv
    from rwrl.evaluate import run_episode
    from rwrl.registry import baseline_specs, make_controller
    from rwrl.rl.policy import NumpyPolicy
    from .model import ImuTimingEnv
    key = (cond, cname)
    if key not in _W.setdefault("_envs", {}):
        inner = ReactionWheelBalanceEnv(config=_W["cfg"])
        env = ImuTimingEnv(inner, _W["conditions"][cond])
        kind, obj = _W["ctrls"][cname]
        if kind == "actor":
            ctrl = NumpyPolicy(obj, name=cname)
        else:
            ctrl = make_controller(next(s for s in baseline_specs() if s[0] == obj), inner)
        _W["_envs"][key] = (env, ctrl)
    env, ctrl = _W["_envs"][key]
    steps = int(round(_W["horizon_s"] / _W["cfg"]["sim"]["dt"]))
    r = run_episode(env, ctrl, seed, {"delay": delay, "episode_steps": steps}, {"delay": delay})
    m = r.metrics
    ts = env.timing_summary()
    row = {"condition": cond, "delay": delay, "controller": cname, "seed": int(seed),
           **{k: float(m[k]) for k in METRICS},
           "fail_time": m["fail_time"] if m["fail_time"] is not None else math.nan,
           "odr_hz": float(getattr(env, "f", math.nan)) if env.enabled else math.nan,
           **{f"imu_{k}": float(v) for k, v in ts.items()}}
    return row


def run_jobs(job_list, table, workers=8):
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(table,)) as pool:
            return pool.map(run_job, job_list, chunksize=8)
    _init(table)
    return [run_job(j) for j in job_list]


def table_for(tc, runs_root, horizon_s=None) -> dict:
    return {"cfg": env_cfg(tc), "conditions": tc["conditions"], "ctrls": controller_table(tc, runs_root),
            "horizon_s": float(horizon_s or tc["evaluation"]["horizon_s"])}


# ---------------------------------------------------------------- analysis
def summarise(rows) -> dict:
    out = {}
    for r in rows:
        out.setdefault((r["condition"], r["delay"], r["controller"]), []).append(r)
    return {k: {"episodes": len(v), **{m: float(np.mean([x[m] for x in v])) for m in METRICS},
                "imu_repeat_share": float(np.mean([x["imu_repeat_share"] for x in v])),
                "imu_skipped_share": float(np.mean([x["imu_skipped_share"] for x in v])),
                "imu_mean_age_ms": float(np.mean([x["imu_mean_age_ms"] for x in v])),
                "imu_max_age_ms": float(np.max([x["imu_max_age_ms"] for x in v]))}
            for k, v in out.items()}


def paired(rows, ctrl, delay, a, b) -> dict:
    """Success of condition a vs b for one controller and delay on the same episodes (discordant pairs)."""
    sa = {r["seed"]: r["success"] for r in rows if (r["condition"], r["delay"], r["controller"]) == (a, delay, ctrl)}
    sb = {r["seed"]: r["success"] for r in rows if (r["condition"], r["delay"], r["controller"]) == (b, delay, ctrl)}
    if set(sa) != set(sb):
        raise ValueError("unpaired episodes")
    only_a = sum(1 for s in sa if sa[s] > sb[s])
    only_b = sum(1 for s in sa if sb[s] > sa[s])
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return {"n": len(sa), "diff": (sum(sa.values()) - sum(sb.values())) / len(sa), "only_" + a: only_a,
            "only_" + b: only_b, "exact_mcnemar_p_two_sided": p}


def criteria(rows, tc) -> dict:
    S, c, subj = summarise(rows), tc["criteria"], tc["meta"]["subject"]
    delays = tc["evaluation"]["delays"]
    v2 = [n for n in tc["evaluation"]["controllers"] if n.startswith("v2_s")]

    def succ(cond, d, n):
        return S[(cond, d, n)]["success"]

    def a1(n):
        return all(succ("M", d, n) >= succ("N", d, n) - c["A1_margin"] - 1e-12 for d in delays)

    res = {"A1": {"pass": a1(subj), "per_delay": {d: {"N": succ("N", d, subj), "M": succ("M", d, subj),
                                                      "paired": paired(rows, subj, d, "M", "N")} for d in delays}},
           "A2": {"pass": all(succ("Mplus", d, subj) >= succ("N", d, subj) - c["A2_margin"] - 1e-12 for d in delays),
                  "per_delay": {d: {"N": succ("N", d, subj), "Mplus": succ("Mplus", d, subj),
                                    "paired": paired(rows, subj, d, "Mplus", "N")} for d in delays}}}
    checks = []
    for d in c["A3_delays"]:
        for chk in c["A3_checks"]:
            ref = S[("N", d, subj)][chk["metric"]]
            lim = max(c["A3_ratio"] * ref, chk["floor"])
            val = S[("M", d, subj)][chk["metric"]]
            checks.append({"delay": d, "metric": chk["metric"], "N": ref, "limit": lim, "M": val, "pass": val <= lim})
    res["A3"] = {"pass": all(x["pass"] for x in checks), "checks": checks}
    per = {n: a1(n) for n in v2}
    res["A4"] = {"pass": sum(per.values()) >= c["A4_min_seeds"], "seeds_meeting_A1": per}
    res["B_supporting"] = {f"delay{d}": {"N": succ("N", d, subj) - succ("N", d, "lqr_tuned"),
                                         "M": succ("M", d, subj) - succ("M", d, "lqr_tuned")} for d in delays}
    if res["A1"]["pass"] and res["A2"]["pass"] and res["A3"]["pass"] and res["A4"]["pass"]:
        res["decision"] = "tolerant"
    elif res["A1"]["pass"] and res["A3"]["pass"] and res["A4"]["pass"]:
        res["decision"] = "bound_only"
    else:
        res["decision"] = "retrain"
    res["decision_text"] = tc["decision"][res["decision"]]
    return res


def provenance() -> dict:
    from rwrl.rl.heldout import software_versions
    return {"python": sys.version.split()[0], "platform": platform.platform(), "versions": software_versions()}
