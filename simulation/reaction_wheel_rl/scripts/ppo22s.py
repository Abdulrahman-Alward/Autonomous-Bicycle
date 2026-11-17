"""PPO v2.2-S re-selection of the existing v2.2 checkpoints (configs/ppo22s.toml). SIMULATION ONLY, no training.

    RUNS=<original checkout>/simulation/reaction_wheel_rl/runs/ppo/v2_main      # frozen v2 models, read only
    .venv/bin/python scripts/ppo22s.py --runs-root $RUNS --smoke      # code check: 2 candidates, 2 s, smoke seeds
    .venv/bin/python scripts/ppo22s.py --runs-root $RUNS --freeze     # once, before any episode
    .venv/bin/python scripts/ppo22s.py --runs-root $RUNS --select     # once
    .venv/bin/python scripts/ppo22s.py --runs-root $RUNS --develop    # once; unchanged v2.2 gate
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from ppo22 import main as P  # noqa: E402
from ppo22s import main as S  # noqa: E402


def smoke(sc, runs_root):
    cands = S.candidate_paths(sc)
    names = ["s30/step_100000", "s34/final"]
    ctrls = {n: ("actor", P.actor(cands[n])) for n in names}
    ctrls.update({k: ("actor", P.actor(p)) for k, p in P.check_v2(runs_root).items()})
    base = P.load_config()["development"]["smoke_seed_base"]
    jobs = [(c, d, n, base + i, {}, {"block": "delay"}) for c in ("N", "T") for d in (1, 2, 3) for n in ctrls
            for i in range(2)]
    jobs += [("M", 1, n, base + 5, {"theta_bias": math.radians(b)}, {"block": f"bias{b:+g}"})
             for n in ctrls for b in (2.0, -2.0)]
    rows = P.run_jobs(jobs, {"cfg": P.env_cfg(P.load_config()), "conditions": P.conditions(P.load_config()),
                             "ctrls": ctrls, "horizon_s": 2.0}, 4)
    summ = S.selection_summary(rows)
    res = S.apply_rule(summ, {**sc, "candidates": {**sc["candidates"], "seeds": [30, 34]}}, P.load_config()["gate"])
    print(f"smoke: {len(rows)} episodes of 2 s on smoke seeds; rule output (not a result):")
    for s, r in res["seeds"].items():
        print(f"  seed {s}: selected {r['selected']}, passing {r['n_passing']}, "
              f"failed checks {[t['failed_checks'][:3] for t in r['candidates'].values()]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--smoke", "--freeze", "--check-freeze", "--select", "--develop"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sc = S.load_config()
    print(S.LABEL)
    if a.smoke:
        smoke(sc, a.runs_root)
    elif a.freeze:
        rec = S.write_freeze(sc, a.runs_root)
        print(f"frozen {len(rec['files'])} files, {len(rec['candidates'])} candidates, {len(rec['v2_models'])} v2 "
              f"models, {len(rec['v22_original_selected'])} original v2.2 selections -> {S.FREEZE}")
    elif a.check_freeze:
        S.check_freeze(sc, a.runs_root)
        print("freeze matches")
    elif a.select:
        res = S.run_selection(sc, a.runs_root, a.workers)
        print(f"{res['episodes']} selection episodes in {res['wall_seconds']:.0f} s")
        print(json.dumps({s: {k: r[k] for k in ("selected", "rejected", "n_step1", "n_passing")}
                          for s, r in res["seeds"].items()}, indent=1))
    else:
        res = S.run_development(sc, a.runs_root, a.workers)
        if res["episodes"]:
            print(f"{res['episodes']} episodes in {res['wall_seconds']:.0f} s; determinism mismatches "
                  f"{res['determinism']['mismatches']} of {res['determinism']['rerun']}")
        print("decision:", res["gate"]["decision"], "-", res["gate"]["decision_text"])


if __name__ == "__main__":
    main()
