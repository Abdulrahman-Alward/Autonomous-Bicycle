"""PPO v2.2-S: freeze -> selection (once) -> development evaluation with the unchanged v2.2 gate (once).

SIMULATION ONLY. No training. Candidates, frozen v2 models and the original v2.2 selections are only read.
"""
from __future__ import annotations

import csv
import json
import random
import time
import tomllib
from pathlib import Path

import numpy as np

from ppo22 import main as P

ROOT = P.ROOT
CONFIG = ROOT / "configs" / "ppo22s.toml"
OUT = ROOT / "results" / "ppo_v22s"
FREEZE = OUT / "freeze.json"
V22_SELECTION = ROOT / "results" / "ppo_v22" / "selection.json"
LABEL = P.LABEL


def load_config(path=CONFIG) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def gate_config(sc) -> dict:
    """The UNCHANGED v2.2 gate, with this experiment's development episodes and decision texts."""
    return {"gate": P.load_config()["gate"], "development": sc["development"], "decision": sc["decision"]}


# ---------------------------------------------------------------- files and freeze
def candidate_paths(sc) -> dict:
    out = {}
    for s in sc["candidates"]["seeds"]:
        d = ROOT / sc["candidates"]["run"] / f"seed_{s}"
        ck = sorted(d.glob("checkpoints/step_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
        for p in ck + [d / "final.zip"]:
            out[f"s{s}/{p.stem}"] = p
        if sum(k.startswith(f"s{s}/") for k in out) != sc["candidates"]["per_seed"]:
            raise RuntimeError(f"seed {s}: expected {sc['candidates']['per_seed']} candidates")
    return out


def original_paths(sc) -> dict:
    run = ROOT / sc["candidates"]["run"]
    return {f"orig22_s{s}": run / f"seed_{s}" / "selected.zip" for s in sc["candidates"]["seeds"]}


def check_originals(sc) -> dict:
    rec = json.loads(V22_SELECTION.read_text())["seeds"]
    for name, p in original_paths(sc).items():
        if P.sha256(p) != rec[name.split("_s")[1]]["selected_sha256"]:
            raise RuntimeError(f"{p} differs from the v2.2 selection record")
    return original_paths(sc)


def frozen_files() -> list:
    f = [CONFIG, ROOT / "scripts" / "ppo22s.py", P.CONFIG, P.T1_CONFIG, V22_SELECTION]
    f += [ROOT / "configs" / n for n in ("train_ppo_v2.toml", "env_default.toml")]
    f += sorted((ROOT / "ppo22s").glob("*.py")) + sorted((ROOT / "ppo22").glob("*.py"))
    f += sorted((ROOT / "sensor_timing").glob("*.py")) + sorted((ROOT / "rwrl").rglob("*.py"))
    f += sorted((ROOT.parent / "reaction_wheel_prototype" / "rwp").rglob("*.py"))
    f += sorted((ROOT.parent / "reaction_wheel_prototype" / "params").glob("*.toml"))
    return f


def freeze_record(sc, runs_root) -> dict:
    return {"files": {str(p.relative_to(ROOT.parent)): P.sha256(p) for p in frozen_files()},
            "candidates": {k: P.sha256(p) for k, p in candidate_paths(sc).items()},
            "v2_models": {k: P.sha256(p) for k, p in P.v2_paths(runs_root).items()},
            "v22_original_selected": {k: P.sha256(p) for k, p in original_paths(sc).items()}}


def write_freeze(sc, runs_root, path=FREEZE):
    P.check_v2(runs_root)
    check_originals(sc)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: frozen once")
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), **freeze_record(sc, runs_root), "label": LABEL}
    path.write_text(json.dumps(rec, indent=1))
    return rec


def check_freeze(sc, runs_root, path=FREEZE) -> dict:
    saved, now = json.loads(Path(path).read_text()), freeze_record(sc, runs_root)
    diff = []
    for part in ("files", "candidates", "v2_models", "v22_original_selected"):
        diff += [f"{part}:{k}" for k in set(saved[part]) | set(now[part]) if saved[part].get(k) != now[part].get(k)]
    if diff:
        raise RuntimeError(f"changed since the freeze: {sorted(diff)}")
    return saved


# ---------------------------------------------------------------- selection
def selection_jobs(sc, controllers):
    s = sc["selection"]
    seeds = [s["seed_base"] + i for i in range(s["episodes"])]
    bseeds = [s["bias_seed_base"] + i for i in range(s["bias_episodes"])]
    P.check_seeds(seeds + bseeds)
    jobs = [(c, d, n, sd, {}, {"block": "delay"}) for c in s["conditions"] for d in s["delays"]
            for n in controllers for sd in seeds]
    for b in s["bias_deg"]:
        jobs += [("M", 1, n, sd, {"theta_bias": float(np.radians(b))}, {"block": f"bias{b:+g}"})
                 for n in controllers for sd in bseeds]
    return jobs


def selection_summary(rows) -> dict:
    """controller -> {key: {metric: mean}} with keys N1..N3, T1..T3, bias+2, bias-2."""
    g = {}
    for r in rows:
        key = f"{r['condition']}{r['delay']}" if r["block"] == "delay" else r["block"]
        g.setdefault(r["controller"], {}).setdefault(key, []).append(r)
    return {c: {k: {m: float(np.mean([x[m] for x in v])) for m in P.SEL_METRICS} for k, v in d.items()}
            for c, d in g.items()}


def candidate_checks(s, v2med, g, sel) -> dict:
    """All step-2 checks of one candidate summary s against the v2 medians (gate margins and ratios g)."""
    eps = 1e-9
    c = {}
    for d in (2, 3):
        for m, floor in (("strong_reversals_per_s", 0.5), ("max_window_saturated_frac", 0.05)):
            c[f"S-A3 T{d} {m}"] = s[f"T{d}"][m] <= max(1.5 * s[f"N{d}"][m], floor) + eps
    c["S-R1b T3 reversals < v2med"] = s["T3"]["strong_reversals_per_s"] < v2med["T3"]["strong_reversals_per_s"]
    for d in sel["delays"]:
        c[f"S-R2 T{d} success"] = s[f"T{d}"]["success"] >= v2med[f"T{d}"]["success"] - g["R2_margin"] - eps
        c[f"S-R3 N{d} success"] = s[f"N{d}"]["success"] >= v2med[f"N{d}"]["success"] - g["R3_margin"] - eps
    for d in (2, 3):
        c[f"S-R3 N{d} reversals"] = (s[f"N{d}"]["strong_reversals_per_s"]
                                     <= v2med[f"N{d}"]["strong_reversals_per_s"] + g["R3_reversal_margin"] + eps)
        c[f"S-R3 N{d} saturation"] = (s[f"N{d}"]["max_window_saturated_frac"]
                                      <= v2med[f"N{d}"]["max_window_saturated_frac"] + g["R3_saturation_margin"] + eps)
    c["S-R4 N1 energy"] = s["N1"]["energy_copper_J"] <= g["R4_energy_ratio"] * v2med["N1"]["energy_copper_J"] + eps
    c["S-R4 N1 wheel"] = s["N1"]["final_omega"] <= g["R4_wheel_ratio"] * v2med["N1"]["final_omega"] + eps
    for b in sel["bias_deg"]:
        k = f"bias{b:+g}"
        c[f"S-R5 {k} success"] = s[k]["success"] >= v2med[k]["success"] - g["R5_margin"] - eps
        c[f"S-R5 {k} wheel"] = s[k]["final_omega"] <= g["R5_wheel_ratio"] * v2med[k]["final_omega"] + eps
    return c


def _step(name):
    return 10 ** 9 if name == "final" else int(name.split("_")[1])


def apply_rule(summ, sc, gate) -> dict:
    sel = sc["selection"]
    v2 = [f"{P.REF}_s{s}" for s in range(5)]
    keys = list(summ[v2[0]])
    v2med = {k: {m: float(np.median([summ[c][k][m] for c in v2])) for m in P.SEL_METRICS} for k in keys}
    out = {"v2_median": v2med, "seeds": {}}
    for seed in sc["candidates"]["seeds"]:
        cands = sorted((c for c in summ if c.startswith(f"s{seed}/")), key=lambda c: _step(c.split("/")[1]))
        worst = {c: min(summ[c][f"{x}{d}"]["success"] for x in sel["conditions"] for d in sel["delays"]) for c in cands}
        best = max(worst.values())
        table = {}
        for c in cands:
            ok1 = worst[c] >= best - sel["step1_margin"] - 1e-9
            checks = candidate_checks(summ[c], v2med, gate, sel)
            table[c.split("/")[1]] = {"worst_success": worst[c], "step1": ok1, "step2": all(checks.values()),
                                      "failed_checks": [k for k, v in checks.items() if not v],
                                      "T3_reversals": summ[c]["T3"]["strong_reversals_per_s"],
                                      "N1_energy": summ[c]["N1"]["energy_copper_J"]}
        passing = [n for n, t in table.items() if t["step1"] and t["step2"]]
        def rank(n):
            return table[n]["T3_reversals"], -table[n]["worst_success"], table[n]["N1_energy"], _step(n)
        chosen = min(passing, key=rank) if passing else None
        out["seeds"][str(seed)] = {"selected": chosen, "rejected": chosen is None,
                                   "n_step1": sum(t["step1"] for t in table.values()),
                                   "n_passing": len(passing), "best_worst_success": best, "candidates": table}
    return out


def run_selection(sc, runs_root, workers=8, out=OUT):
    check_freeze(sc, runs_root)
    p = Path(out) / "selection.json"
    if p.exists() or (Path(out) / "selection_episodes.csv").exists():
        raise FileExistsError("selection runs once")
    ctrls = {k: ("actor", P.actor(path)) for k, path in candidate_paths(sc).items()}
    ctrls.update({k: ("actor", P.actor(path)) for k, path in P.check_v2(runs_root).items()})
    table = {"cfg": P.env_cfg(P.load_config()), "conditions": P.conditions(P.load_config()), "ctrls": ctrls,
             "horizon_s": 10.0}
    t0 = time.time()
    rows = P.run_jobs(selection_jobs(sc, list(ctrls)), table, workers)
    P._write_csv(Path(out) / "selection_episodes.csv", rows)
    res = apply_rule(selection_summary(rows), sc, P.load_config()["gate"])
    paths = candidate_paths(sc)
    for s, r in res["seeds"].items():
        if r["selected"]:
            src = paths[f"s{s}/{r['selected']}"]
            r["selected_path"], r["selected_sha256"] = str(src.relative_to(ROOT)), P.sha256(src)
    res.update({"label": LABEL, "episodes": len(rows), "wall_seconds": time.time() - t0})
    with open(p, "x") as fh:
        fh.write(json.dumps(res, indent=1, default=float))
    return res


# ---------------------------------------------------------------- development (unchanged v2.2 gate)
def development_controllers(sc, runs_root) -> dict:
    sel = json.loads((Path(OUT) / "selection.json").read_text())["seeds"]
    frozen = json.loads(FREEZE.read_text())["candidates"]
    t = {}
    for s, r in sel.items():
        if r["selected"]:
            key = f"s{s}/{r['selected']}"
            p = candidate_paths(sc)[key]
            if P.sha256(p) != frozen[key] or P.sha256(p) != r["selected_sha256"]:
                raise RuntimeError(f"{p} changed after selection")
            t[f"{P.FAM}_s{s}"] = ("actor", P.actor(p))
    for k, p in P.check_v2(runs_root).items():
        t[k] = ("actor", P.actor(p))
    for k, p in check_originals(sc).items():
        t[k] = ("actor", P.actor(p))
    t["lqr_tuned"], t["lqg"] = ("baseline", "lqr_tuned"), ("baseline", "lqg")
    return t


def run_development(sc, runs_root, workers=8, out=OUT):
    check_freeze(sc, runs_root)
    for n in ("development_episodes.csv", "development.json"):
        if (Path(out) / n).exists():
            raise FileExistsError(f"{Path(out) / n} exists: the development evaluation runs once")
    sel = json.loads((Path(out) / "selection.json").read_text())["seeds"]
    gc = gate_config(sc)
    if not any(r["selected"] for r in sel.values()):
        g = {"G0": {"pass": False, "selected_without_fallback": 0}, "decision": "not_adopted",
             "decision_text": gc["decision"]["not_adopted"]}
        res = {"label": LABEL, "episodes": 0, "gate": g}
        with open(Path(out) / "development.json", "x") as fh:
            fh.write(json.dumps(res, indent=1))
        return res
    ctrls = development_controllers(sc, runs_root)
    table = {"cfg": P.env_cfg(P.load_config()), "conditions": P.conditions(P.load_config()), "ctrls": ctrls,
             "horizon_s": 10.0}
    jobs = P.development_jobs(gc, list(ctrls))
    t0 = time.time()
    rows = P.run_jobs(jobs, table, workers)
    wall = time.time() - t0
    P._write_csv(Path(out) / "development_episodes.csv", rows)
    sub = random.Random(2022).sample(range(len(jobs)), sc["development"]["determinism_jobs"])
    again = P.run_jobs([jobs[i] for i in sub], table, 1)
    mism = [i for i, r in zip(sub, again) if json.dumps(r, sort_keys=True) != json.dumps(rows[i], sort_keys=True)]
    S = P.summarise(rows)
    g = P.gate(S, gc, list(ctrls), {s: {"fallback": r["rejected"]} for s, r in sel.items()})
    d = sc["development"]["delays"]
    new = [c for c in ctrls if c.startswith(P.FAM + "_")]
    res = {"label": LABEL, "episodes": len(rows), "wall_seconds": wall,
           "determinism": {"rerun": len(sub), "mismatches": len(mism)}, "gate": g,
           "vs_v2_s2": {c: {f"{x}_d{k}": P.paired(rows, x, k, c, "v2_s2") for x in ("N", "M", "Mplus") for k in d}
                        for c in new},
           "vs_original_v22": {c: {f"{x}_d{k}": P.paired(rows, x, k, c, "orig22_s" + c.split("_s")[1])
                                   for x in ("N", "M", "Mplus") for k in d} for c in new},
           "summary": {"|".join(map(str, k)): v for k, v in sorted(S.items(), key=lambda kv: str(kv[0]))}}
    with open(Path(out) / "development.json", "x") as fh:
        fh.write(json.dumps(res, indent=1, default=float))
    return res
