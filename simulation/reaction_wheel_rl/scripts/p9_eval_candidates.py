"""Evaluate continuation candidates against the frozen P9-fit v0 on the frozen suite configs/p9_eval_v1.toml and apply
its pre-registered decision rule. SIMULATION ONLY (estimated parameters).

    python scripts/p9_eval_candidates.py --runs runs/ppo/p9_fit_v1 runs/ppo/p9_fit_v0c [--workers 8]

Each run directory holds seed_*/export/best_actor.npz (the checkpoint chosen by VALIDATION return during training).
Outputs: runs/p9_eval_v1/{<policy>.json, results.json, results.md}, and configs/p9_eval_v1.FROZEN.json (hashes of
the protocol files, written once before the first evaluation and checked on every later run).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))

from p9 import V0_ACTOR, pi_module  # noqa: E402
from p9 import evaluate as E  # noqa: E402

SPEC_PATH = RL / "configs/p9_eval_v1.toml"
FROZEN = RL / "configs/p9_eval_v1.FROZEN.json"
PROTOCOL_FILES = ["configs/p9_eval_v1.toml", "p9/evaluate.py", "p9/simenv.py", "p9/pi/p9_core.py", "configs/train_p9_fit.toml"]
OUT = RL / "runs/p9_eval_v1"


def sha(p):
    return pi_module("p9_core").file_sha256(str(RL / p))


def check_freeze():
    hashes = {p: sha(p) for p in PROTOCOL_FILES}
    if not FROZEN.exists():
        FROZEN.write_text(json.dumps({
            "written": dt.datetime.now().isoformat(timespec="seconds"), "sha256": hashes,
            "note": ("Written before the first candidate evaluation. configs/p9_eval_v1.toml (mtime 21:38) predates the "
                     "first training run (run.json 21:44). p9/evaluate.py was edited at 21:49 to add one import line "
                     "(rwrl._rwp path setup); no metric or suite changed.")}, indent=1))
        return hashes, "frozen now"
    rec = json.loads(FROZEN.read_text())["sha256"]
    bad = [p for p in PROTOCOL_FILES if rec.get(p) != hashes[p]]
    if bad:
        raise SystemExit(f"protocol files changed since the freeze: {bad} - refusing to evaluate")
    return hashes, "matches freeze"


def val_return(run_dir: Path):
    rows = list(csv.DictReader(open(run_dir / "validation.csv")))
    return max(float(r["mean_return"]) for r in rows) if rows else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    hashes, freeze_status = check_freeze()
    spec = E.load_suite(SPEC_PATH)
    pols = {"v0": Path(V0_ACTOR)}
    meta = {}
    for rd in a.runs:
        for sd in sorted(Path(rd).glob("seed_*")):
            p = sd / "export/best_actor.npz"
            if not p.exists():
                raise SystemExit(f"missing {p}")
            name = f"{Path(rd).name}/{sd.name}"
            pols[name] = p
            meta[name] = {"run": Path(rd).name, "seed_dir": sd.name, "validation_best_return": val_return(sd),
                          "actor_sha256": pi_module("p9_core").file_sha256(str(p))}
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for name, path in pols.items():
            t0 = time.time()
            r = E.evaluate(spec, path, pool)
            res[name] = r
            (OUT / (name.replace("/", "__") + ".json")).write_text(json.dumps(r, default=_js))
            print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    out = analyse(spec, res, meta)
    out["freeze"] = {"status": freeze_status, "sha256": hashes}
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=_js))
    (OUT / "results.md").write_text(report_md(out))
    print((OUT / "results.md").read_text())


def _js(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def _paired(base_rows, cand_rows, key):
    b = {r["seed"]: r for r in base_rows}
    c = {r["seed"]: r for r in cand_rows}
    seeds = sorted(set(b) & set(c))
    assert len(seeds) == len(base_rows) == len(cand_rows), "unpaired episodes"
    return np.array([key(b[s]) for s in seeds], float), np.array([key(c[s]) for s in seeds], float)


def analyse(spec, res, meta):
    D = spec["decision"]
    base = res["v0"]
    summ = {n: {s: E.summarize(rows) for s, rows in r.items()} for n, r in res.items()}
    levels = {n: E.by_level(r["push_levels"]) for n, r in res.items()}
    decisions = {}
    for n in res:
        if n == "v0":
            continue
        c = res[n]
        x, y = _paired(base["release60"], c["release60"], lambda r: float(r["survived"]))
        A = E.paired_bootstrap(x, y)
        x2, y2 = _paired(base["push_levels"], c["push_levels"], lambda r: float(r["pushes"][0]["recovered"]) if r["pushes"] else 0.0)
        B = E.paired_bootstrap(x2, y2)
        worst_level = min(levels[n][J]["recovered"] - levels["v0"][J]["recovered"] for J in levels["v0"])
        xd, yd = _paired(base["release60"], c["release60"], lambda r: r["duration_s"])
        dur = E.paired_bootstrap(xd, yd)
        g1 = summ[n]["release60"]["sat_frac_mean"] <= summ["v0"]["release60"]["sat_frac_mean"] + D["guard_sat"]
        g2 = summ[n]["release60"]["osc_2_8hz_mean"] <= summ["v0"]["release60"]["osc_2_8hz_mean"] + D["guard_osc"]
        g3 = summ[n]["handoff10"]["survival"] >= summ["v0"]["handoff10"]["survival"] - D["guard_handoff10"]
        xr, yr = _paired(base["push_random60"], c["push_random60"], lambda r: float(r["survived"]))
        decisions[n] = {"A_release60_survival_diff": A, "A": A[1] > 0,
                        "B_push_recovered_diff": B, "B_worst_level_diff": worst_level,
                        "B": B[1] > 0 and worst_level >= -D["level_tolerance"],
                        "G1": bool(g1), "G2": bool(g2), "G3": bool(g3),
                        "release60_duration_diff_s": dur, "push_random60_survival_diff": E.paired_bootstrap(xr, yr)}
        decisions[n]["passes"] = bool(decisions[n]["A"] and decisions[n]["B"] and g1 and g2 and g3)
    groups = {}
    for n in decisions:
        groups.setdefault(n.split("/")[0], []).append(n)
    verdict = {}
    for g, names in groups.items():
        k = sum(decisions[n]["passes"] for n in names)
        ok = k >= D["min_seeds_passing"]
        named = max((n for n in names if decisions[n]["passes"]), key=lambda n: meta[n]["validation_best_return"]) if ok else None
        verdict[g] = {"seeds_passing": k, "of": len(names), "qualifies": ok, "named_policy": named,
                      "repeatability": _repeat(summ, names)}
    return {"summary": summ, "levels": levels, "decisions": decisions, "verdict": verdict, "meta": meta,
            "spec": str(SPEC_PATH)}


def _repeat(summ, names):
    """Spread over the training seeds (repeatability of the training procedure)."""
    out = {}
    for suite, key in (("release60", "survival"), ("release60", "median_duration_s"), ("push_levels", "push_recovered"),
                       ("push_random60", "survival"), ("handoff10", "survival")):
        v = [summ[n][suite][key] for n in names]
        out[f"{suite}.{key}"] = {"min": float(min(v)), "max": float(max(v)), "values": [float(x) for x in v]}
    return out


def report_md(o):
    S, Dd, V = o["summary"], o["decisions"], o["verdict"]
    names = list(S)
    L = ["# P9 continuation candidates vs frozen P9-fit v0 (frozen suite p9_eval_v1, SIMULATION ONLY)", "",
         f"Protocol freeze: {o['freeze']['status']}.", "",
         "## Long-horizon balancing and disturbance recovery", "",
         "| Policy | release60 survival (60 s) | release60 median s | push_levels recovered | recovery s median / p90 | "
         "push max lean deg (median) | overshoots | push_random60 survival | handoff10 full 10 s | sat. share (release60) | "
         "2-8 Hz share | final w median |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r, p, pr, h = S[n]["release60"], S[n]["push_levels"], S[n]["push_random60"], S[n]["handoff10"]
        L.append(f"| {n} | {r['survival']:.3f} | {r['median_duration_s']:.1f} | {p['push_recovered']:.3f} | "
                 f"{_f(p['recovery_s_median'])} / {_f(p['recovery_s_p90'])} | {p['push_max_lean_median']:.1f} | "
                 f"{p['push_overshoots_mean']:.2f} | {pr['survival']:.3f} | {h['survival']:.3f} | {r['sat_frac_mean']:.3f} | "
                 f"{r['osc_2_8hz_mean']:.3f} | {r['final_w_median']:.2f} |")
    L += ["", "## Push recovery by size (fraction recovered within 2 deg and held 1 s)", "",
          "| Policy | " + " | ".join(f"{J:g} N m s" for J in o["levels"]["v0"]) + " |", "|---|" + "---|" * len(o["levels"]["v0"])]
    for n in names:
        L.append(f"| {n} | " + " | ".join(f"{o['levels'][n][J]['recovered']:.2f}" for J in o["levels"]["v0"]) + " |")
    L += ["", "## Pre-registered decision (paired on identical seeds; CI95 by bootstrap)", "",
          "| Candidate | A: release60 survival diff [CI95] | B: push recovered diff [CI95] | worst level diff | G1 sat | G2 osc | G3 handoff10 | passes |",
          "|---|---|---|---|---|---|---|---|"]
    for n, d in Dd.items():
        a, b = d["A_release60_survival_diff"], d["B_push_recovered_diff"]
        L.append(f"| {n} | {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] | "
                 f"{d['B_worst_level_diff']:+.3f} | {d['G1']} | {d['G2']} | {d['G3']} | **{d['passes']}** |")
    L += ["", "## Verdict per training configuration", ""]
    for g, v in V.items():
        L.append(f"- **{g}**: {v['seeds_passing']}/{v['of']} seeds pass -> "
                 + (f"qualifies; named policy (highest validation return): `{v['named_policy']}`" if v["qualifies"] else "does NOT qualify; v0 stays the reference"))
        for k, r in v["repeatability"].items():
            L.append(f"  - {k}: {', '.join(f'{x:.3f}' for x in r['values'])}")
    L += ["", "A qualifying candidate replaces v0 only as the SIMULATION reference. On the robot it must still win the "
          "operator-authorised hardware A/B evaluation of p9_learn.py; v0 stays deployed until then.", ""]
    return "\n".join(L)


def _f(x):
    return "-" if x is None else f"{x:.2f}"


if __name__ == "__main__":
    main()
