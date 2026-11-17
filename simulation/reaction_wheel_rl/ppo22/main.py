"""PPO v2.2 sensor-aware retraining: freeze -> LQR selection reference -> training -> selection -> development.

SIMULATION ONLY. Every stage checks the freeze and refuses to run twice. Frozen v2 models are only read.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import shutil
import time
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "ppo22_main.toml"
T1_CONFIG = ROOT / "configs" / "imu_timing_v1.toml"
OUT = ROOT / "results" / "ppo_v22"
RUNS = ROOT / "runs" / "ppo" / "v22_main"
FREEZE = OUT / "freeze.json"
LABEL = "SIMULATION ONLY - illustrative prototype parameters; bench-measured IMU timing only (not bicycle data)"
FAM, REF = "v22", "v2"
EXP_RANGE = (15_100_000, 16_000_000)
GUARDED = [(4_000_000, 4_420_000, "#80 held-out"), (13_000_000, 13_100_000, "v2.1 held-out"),
           (15_000_000, 15_100_000, "t1 evaluation"), (15_500_000, 15_600_000, "v2.2 reserved held-out")]
SEL_METRICS = ("success", "return", "final_omega", "peak_omega", "rms_theta_deg", "energy_copper_J",
               "saturated_frac", "max_window_saturated_frac", "strong_reversals_per_s", "reversals_per_s",
               "osc_band_share_2_8hz", "dominant_freq_hz", "action_hf_share", "total_variation_per_s", "duration")


def load_config(path=CONFIG) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_seeds(seeds):
    for s in seeds:
        s = int(s)
        for lo, hi, what in GUARDED:
            if lo <= s < hi:
                raise ValueError(f"seed {s:,} is in the {what} range; v2.2 never uses it")
        if not EXP_RANGE[0] <= s < EXP_RANGE[1]:
            raise ValueError(f"seed {s:,} is outside the v2.2 evaluation range")


def train_config(mc):
    from rwrl.rl.train import load_train_config
    t = mc["training"]
    return load_train_config(ROOT / "configs" / t["train_config"],
                             {"training": {"seeds": list(t["seeds"]), "checkpoint_every": t["checkpoint_every"]},
                              "validation": {"seed_start": t["validation_seed_start"]}})


def env_cfg(mc):
    from rwrl.rl.train import env_config
    return env_config(train_config(mc))


def conditions(mc) -> dict:
    """Timing per condition. "T" = the v2.2 training distribution; N, M, Mplus are t1's frozen conditions."""
    with open(T1_CONFIG, "rb") as fh:
        t1 = tomllib.load(fh)
    t = mc["timing"]
    return {"T": {"random_latency": True, "odr_hz": t["odr_hz"], "extra_latency_max_s": t["extra_latency_max_s"],
                  "quantise": t["quantise"]}, **t1["conditions"]}


def make_timed(inner, timing):
    from sensor_timing.model import ImuTimingEnv
    from .env import RandomLatencyImuEnv
    return RandomLatencyImuEnv(inner, timing) if timing.get("random_latency") else ImuTimingEnv(inner, timing)


# ---------------------------------------------------------------- freeze
def frozen_files() -> list:
    f = [CONFIG, T1_CONFIG, ROOT / "scripts" / "ppo22_main.py"]
    f += [ROOT / "configs" / n for n in ("train_ppo_v2.toml", "env_default.toml", "retrain_v2.toml")]
    f += sorted((ROOT / "ppo22").glob("*.py")) + sorted((ROOT / "sensor_timing").glob("*.py"))
    f += sorted((ROOT / "rwrl").rglob("*.py"))
    f += sorted((ROOT.parent / "reaction_wheel_prototype" / "rwp").rglob("*.py"))
    f += sorted((ROOT.parent / "reaction_wheel_prototype" / "params").glob("*.toml"))
    return f


def v2_paths(runs_root) -> dict:
    return {f"{REF}_s{s}": Path(runs_root) / f"seed_{s}" / "selected.zip" for s in range(5)}


def check_v2(runs_root) -> dict:
    with open(T1_CONFIG, "rb") as fh:
        pins = tomllib.load(fh)["models"]
    for name, p in v2_paths(runs_root).items():
        if sha256(p) != pins[name]:
            raise RuntimeError(f"{p} differs from the pinned frozen v2 model")
    return {k: str(p) for k, p in v2_paths(runs_root).items()}


def freeze_record(runs_root) -> dict:
    return {"files": {str(p.relative_to(ROOT.parent)): sha256(p) for p in frozen_files()},
            "v2_models": {k: sha256(p) for k, p in v2_paths(runs_root).items()}}


def write_freeze(mc, runs_root, path=FREEZE):
    check_v2(runs_root)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: frozen once")
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), **freeze_record(runs_root), "label": LABEL}
    path.write_text(json.dumps(rec, indent=1))
    return rec


def check_freeze(runs_root, path=FREEZE) -> dict:
    saved, now = json.loads(Path(path).read_text()), freeze_record(runs_root)
    diff = sorted(k for k in set(saved["files"]) | set(now["files"]) if saved["files"].get(k) != now["files"].get(k))
    diff += [k for k in saved["v2_models"] if saved["v2_models"][k] != now["v2_models"].get(k)]
    if diff:
        raise RuntimeError(f"changed since the freeze: {diff}")
    return saved


# ---------------------------------------------------------------- worker
_W = {}


def _init(table):
    from rwrl.rl.heldout import install_reset_guard
    _W.clear()
    _W.update(table)
    install_reset_guard((4_000_000, 4_420_000))


def run_job(job) -> dict:
    """job = (condition, delay, controller, seed, extra reset options, tag)."""
    cond, delay, cname, seed, extra, tag = job
    check_seeds([seed])
    from rwrl.env import ReactionWheelBalanceEnv
    from rwrl.evaluate import run_episode
    from rwrl.registry import baseline_specs, make_controller
    from rwrl.rl.policy import NumpyPolicy
    envs = _W.setdefault("_envs", {})
    if cond not in envs:
        inner = ReactionWheelBalanceEnv(config=_W["cfg"])
        envs[cond] = (inner, make_timed(inner, _W["conditions"][cond]))
    inner, env = envs[cond]
    kind, obj = _W["ctrls"][cname]
    if kind == "actor":
        ctrl = NumpyPolicy(obj, name=cname)
    else:
        bc = _W.setdefault("_base", {})
        if (cond, obj) not in bc:
            bc[(cond, obj)] = make_controller(next(s for s in baseline_specs() if s[0] == obj), inner)
        ctrl = bc[(cond, obj)]
    steps = int(round(_W["horizon_s"] / _W["cfg"]["sim"]["dt"]))
    r = run_episode(env, ctrl, seed, {"delay": int(delay), "episode_steps": steps, **extra}, {})
    m = r.metrics
    return {**tag, "condition": cond, "delay": int(delay), "controller": cname, "seed": int(seed),
            **{k: float(m[k]) for k in SEL_METRICS},
            "chatter_diag_trip": float(m["diag_provisional_chatter_trip_s"] is not None),
            **{f"imu_{k}": float(v) for k, v in env.timing_summary().items()}}


def run_jobs(jobs, table, workers=8):
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(table,)) as pool:
            return pool.map(run_job, jobs, chunksize=8)
    _init(table)
    return [run_job(j) for j in jobs]


def actor(path):
    from stable_baselines3 import PPO
    from rwrl.rl.export import extract_actor
    a = extract_actor(PPO.load(path, device="cpu"))
    if a["obs_dim"] != 6:
        raise ValueError(f"{path}: {a['obs_dim']} inputs, expected 6 (v2 interface)")
    return a


def _write_csv(path, rows):
    with open(path, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- selection reference (before training)
def selection_jobs(mc, cname, tag=None):
    s = mc["selection"]
    seeds = [s["seed_base"] + i for i in range(s["episodes"])]
    check_seeds(seeds)
    return [("T", d, cname, sd, {}, tag or {}) for d in s["delays"] for sd in seeds]


def make_reference(mc, runs_root, workers=8, out=OUT):
    check_freeze(runs_root)
    p = Path(out) / "selection_reference.json"
    if p.exists():
        raise FileExistsError(f"{p} exists: the reference is computed once, before training")
    if RUNS.exists() and any(RUNS.iterdir()):
        raise RuntimeError("training output already exists; the reference must come first")
    from rwrl.rl.selection import per_delay_summary
    table = {"cfg": env_cfg(mc), "conditions": conditions(mc), "ctrls": {"lqr_tuned": ("baseline", "lqr_tuned")},
             "horizon_s": 10.0}
    rows = run_jobs(selection_jobs(mc, "lqr_tuned"), table, workers)
    ref = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "selection": mc["selection"],
           "summary": per_delay_summary(rows), "label": LABEL}
    p.write_text(json.dumps(ref, indent=1))
    return ref


# ---------------------------------------------------------------- training
def train_seed(mc, seed, runs_root, runs_dir=RUNS):
    import rwrl.rl.train as T
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from .env import make_env
    check_freeze(runs_root)
    if not (Path(OUT) / "selection_reference.json").exists():
        raise RuntimeError("the LQR selection reference must exist before training")
    if seed not in mc["training"]["seeds"]:
        raise ValueError(f"seed {seed} is not in the frozen design")
    out = Path(runs_dir) / f"seed_{seed}"
    if out.exists():
        raise FileExistsError(f"{out} exists: every seed is trained once")
    timing = conditions(mc)["T"]

    def make_vec_env(cfg, n_envs, kind):
        fns = [lambda c=copy.deepcopy(cfg), t=dict(timing): make_env(c, t) for _ in range(n_envs)]
        return SubprocVecEnv(fns, start_method="spawn") if kind == "subproc" else DummyVecEnv(fns)

    T.make_vec_env = make_vec_env                    # this process only; rwrl files unchanged
    meta = T.train(seed, int(mc["training"]["timesteps"]), out, train_config(mc), run_name="v22_main")
    if meta["timesteps_done"] != mc["training"]["executed_steps_per_seed"]:
        raise RuntimeError(f"executed {meta['timesteps_done']} steps, "
                           f"expected {mc['training']['executed_steps_per_seed']}")
    (out / "timing.json").write_text(json.dumps({"training_timing": timing, "label": LABEL,
                                                 "note": "best.zip and validation.csv use the plain environment "
                                                         "(fresh samples) and are not used for selection"}, indent=1))
    return meta


# ---------------------------------------------------------------- selection
def candidates(seed_dir):
    d = Path(seed_dir)
    ck = sorted(d.glob("checkpoints/step_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
    return [(p.stem, p) for p in ck] + [("final", d / "final.zip")]


def run_selection(mc, runs_root, workers=8, runs_dir=RUNS, out=OUT):
    from rwrl.rl.selection import apply_rule, per_delay_summary
    check_freeze(runs_root)
    p = Path(out) / "selection.json"
    if p.exists():
        raise FileExistsError(f"{p} exists: selection runs once")
    ref = json.loads((Path(out) / "selection_reference.json").read_text())
    if ref["selection"] != mc["selection"]:
        raise RuntimeError("the selection table changed after the reference was made")
    ctrls, jobs = {}, []
    for s in mc["training"]["seeds"]:
        for name, path in candidates(Path(runs_dir) / f"seed_{s}"):
            key = f"s{s}/{name}"
            ctrls[key] = ("actor", actor(path))
            jobs += selection_jobs(mc, key, {"train_seed": s, "candidate": name})
    table = {"cfg": env_cfg(mc), "conditions": conditions(mc), "ctrls": ctrls, "horizon_s": 10.0}
    rows = run_jobs(jobs, table, workers)
    _write_csv(Path(out) / "selection_episodes.csv", rows)
    res = {}
    for s in mc["training"]["seeds"]:
        cands = {r: per_delay_summary([x for x in rows if x["controller"] == f"s{s}/{r}"])
                 for r, _ in candidates(Path(runs_dir) / f"seed_{s}")}
        dec = apply_rule(cands, ref["summary"], mc["selection"])
        src = dict(candidates(Path(runs_dir) / f"seed_{s}"))[dec["selected"]]
        dst = Path(runs_dir) / f"seed_{s}" / "selected.zip"
        shutil.copyfile(src, dst)
        dec["selected_path"], dec["selected_sha256"] = str(dst.relative_to(ROOT)), sha256(dst)
        (Path(runs_dir) / f"seed_{s}" / "selection.json").write_text(json.dumps(dec, indent=1))
        res[str(s)] = {k: dec[k] for k in ("selected", "fallback", "status", "best_worst_delay_success",
                                           "n_candidates", "n_step1", "n_passing", "selected_sha256")}
    p.write_text(json.dumps({"label": LABEL, "seeds": res}, indent=1))
    return res


# ---------------------------------------------------------------- development
def development_jobs(mc, controllers):
    d = mc["development"]
    seeds = [d["seed_base"] + i for i in range(d["episodes"])]
    bseeds = [d["bias_seed_base"] + i for i in range(d["bias_episodes"])]
    check_seeds(seeds + bseeds)
    jobs = [(c, k, n, s, {}, {"block": "delay"}) for c in ("N", "M", "Mplus") for k in d["delays"]
            for n in controllers for s in seeds]
    for b in d["bias_deg"]:
        jobs += [("M", 1, n, s, {"theta_bias": math.radians(b)}, {"block": f"bias{b:+g}"})
                 for n in controllers for s in bseeds]
    return jobs


def development_controllers(mc, runs_root, runs_dir=RUNS) -> dict:
    sel = json.loads((Path(OUT) / "selection.json").read_text())["seeds"]
    t = {}
    for s in mc["training"]["seeds"]:
        p = Path(runs_dir) / f"seed_{s}" / "selected.zip"
        if sha256(p) != sel[str(s)]["selected_sha256"]:
            raise RuntimeError(f"{p} changed after selection")
        t[f"{FAM}_s{s}"] = ("actor", actor(p))
    for k, p in check_v2(runs_root).items():
        t[k] = ("actor", actor(p))
    t["lqr_tuned"], t["lqg"] = ("baseline", "lqr_tuned"), ("baseline", "lqg")
    return t


def summarise(rows) -> dict:
    g = {}
    for r in rows:
        key = (r["block"], r["condition"], r["delay"], r["controller"])
        g.setdefault(key, []).append(r)
    return {k: {"episodes": len(v), **{m: float(np.mean([x[m] for x in v])) for m in SEL_METRICS}}
            for k, v in g.items()}


def gate(S, mc, controllers, sel=None) -> dict:
    g, delays = mc["gate"], mc["development"]["delays"]
    v22 = [c for c in controllers if c.startswith(FAM + "_")]
    v2 = [c for c in controllers if c.startswith(REF + "_")]

    def val(block, cond, d, c, m):
        return S[(block, cond, d, c)][m]

    def fam(block, cond, d, cs, m, how):
        v = [val(block, cond, d, c, m) for c in cs]
        return float(np.mean(v)) if how == "mean" else float(np.median(v))

    eps = 1e-9
    out = {}
    sel = sel if sel is not None else json.loads((Path(OUT) / "selection.json").read_text())["seeds"]
    n_ok = sum(not s["fallback"] for s in sel.values())
    out["G0"] = {"pass": n_ok >= g["G0_min_selected"], "selected_without_fallback": n_ok}

    def a3(c):
        ok = True
        for d in (2, 3):
            for m, floor in (("strong_reversals_per_s", 0.5), ("max_window_saturated_frac", 0.05)):
                ok &= val("delay", "M", d, c, m) <= max(1.5 * val("delay", "N", d, c, m), floor) + eps
        return bool(ok)

    per = {c: a3(c) for c in v22}
    r1b = (fam("delay", "M", 3, v22, "strong_reversals_per_s", "median"),
           fam("delay", "M", 3, v2, "strong_reversals_per_s", "median"))
    out["R1"] = {"pass": sum(per.values()) >= g["R1_min_seeds"] and r1b[0] < r1b[1],
                 "a3_per_seed": per, "v2_a3_per_seed": {c: a3(c) for c in v2},
                 "median_reversals_M_delay3": {"v22": r1b[0], "v2": r1b[1]}}
    r2 = {f"{cond}_d{d}": (fam("delay", cond, d, v22, "success", "mean"), fam("delay", cond, d, v2, "success", "mean"))
          for cond in ("M", "Mplus") for d in delays}
    out["R2"] = {"pass": all(a >= b - g["R2_margin"] - eps for a, b in r2.values()), "v22_vs_v2": r2}
    r3s = {f"d{d}": (fam("delay", "N", d, v22, "success", "mean"), fam("delay", "N", d, v2, "success", "mean"))
           for d in delays}
    r3o = {f"{m}_d{d}": (fam("delay", "N", d, v22, m, "median"), fam("delay", "N", d, v2, m, "median"), mg)
           for d in (2, 3) for m, mg in (("strong_reversals_per_s", g["R3_reversal_margin"]),
                                          ("max_window_saturated_frac", g["R3_saturation_margin"]))}
    out["R3"] = {"pass": all(a >= b - g["R3_margin"] - eps for a, b in r3s.values())
                 and all(a <= b + mg + eps for a, b, mg in r3o.values()), "success": r3s, "oscillation": r3o}
    e = (fam("delay", "N", 1, v22, "energy_copper_J", "median"), fam("delay", "N", 1, v2, "energy_copper_J", "median"))
    w = (fam("delay", "N", 1, v22, "final_omega", "median"), fam("delay", "N", 1, v2, "final_omega", "median"))
    out["R4"] = {"pass": e[0] <= g["R4_energy_ratio"] * e[1] + eps and w[0] <= g["R4_wheel_ratio"] * w[1] + eps,
                 "energy_copper_J": e, "final_omega": w}
    r5 = {}
    for b in mc["development"]["bias_deg"]:
        blk = f"bias{b:+g}"
        r5[blk] = {"success": (fam(blk, "M", 1, v22, "success", "mean"), fam(blk, "M", 1, v2, "success", "mean")),
                   "final_omega": (fam(blk, "M", 1, v22, "final_omega", "median"),
                                   fam(blk, "M", 1, v2, "final_omega", "median"))}
    out["R5"] = {"pass": all(v["success"][0] >= v["success"][1] - g["R5_margin"] - eps and
                             v["final_omega"][0] <= g["R5_wheel_ratio"] * v["final_omega"][1] + eps
                             for v in r5.values()), "per_sign": r5}
    ok = all(out[k]["pass"] for k in ("G0", "R1", "R2", "R3", "R4", "R5"))
    out["decision"] = "candidate" if ok else "not_adopted"
    out["decision_text"] = mc["decision"][out["decision"]]
    return out


def paired(rows, cond, d, a, b, block="delay") -> dict:
    """Success of controller a vs b on the same episodes (discordant pairs, exact two-sided McNemar p)."""
    def pick(c):
        return {r["seed"]: r["success"] for r in rows
                if (r["block"], r["condition"], r["delay"], r["controller"]) == (block, cond, d, c)}
    sa, sb = pick(a), pick(b)
    if set(sa) != set(sb):
        raise ValueError("unpaired episodes")
    oa, ob = sum(sa[s] > sb[s] for s in sa), sum(sb[s] > sa[s] for s in sa)
    n = oa + ob
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(oa, ob) + 1)) / 2 ** n) if n else 1.0
    return {"diff": (sum(sa.values()) - sum(sb.values())) / len(sa), "only_a": oa, "only_b": ob, "p": p}


def run_development(mc, runs_root, workers=8, out=OUT):
    check_freeze(runs_root)
    for n in ("development_episodes.csv", "development.json"):
        if (Path(out) / n).exists():
            raise FileExistsError(f"{Path(out) / n} exists: the development evaluation runs once")
    ctrls = development_controllers(mc, runs_root)
    table = {"cfg": env_cfg(mc), "conditions": conditions(mc), "ctrls": ctrls, "horizon_s": 10.0}
    jobs = development_jobs(mc, list(ctrls))
    t0 = time.time()
    rows = run_jobs(jobs, table, workers)
    wall = time.time() - t0
    _write_csv(Path(out) / "development_episodes.csv", rows)
    import random
    sub = random.Random(22).sample(range(len(jobs)), mc["development"]["determinism_jobs"])
    again = run_jobs([jobs[i] for i in sub], table, 1)
    mism = [i for i, r in zip(sub, again) if json.dumps(r, sort_keys=True) != json.dumps(rows[i], sort_keys=True)]
    S = summarise(rows)
    res = {"label": LABEL, "episodes": len(rows), "wall_seconds": wall,
           "determinism": {"rerun": len(sub), "mismatches": len(mism)},
           "gate": gate(S, mc, list(ctrls)),
           "vs_v2_s2": {c: {f"{cond}_d{d}": paired(rows, cond, d, c, "v2_s2") for cond in ("N", "M", "Mplus")
                            for d in mc["development"]["delays"]} for c in ctrls if c.startswith(FAM + "_")},
           "summary": {"|".join(map(str, k)): v for k, v in sorted(S.items(), key=lambda kv: str(kv[0]))}}
    with open(Path(out) / "development.json", "x") as fh:
        fh.write(json.dumps(res, indent=1, default=float))
    return res
