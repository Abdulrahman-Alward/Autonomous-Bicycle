"""IMU sample-timing tolerance of the frozen PPO v2 policies (configs/imu_timing_v1.toml). SIMULATION ONLY.

    RUNS=<original checkout>/simulation/reaction_wheel_rl/runs/ppo/v2_main
    .venv/bin/python scripts/imu_timing_v1.py --runs-root $RUNS --smoke
    .venv/bin/python scripts/imu_timing_v1.py --runs-root $RUNS --freeze        # once, before the run
    .venv/bin/python scripts/imu_timing_v1.py --runs-root $RUNS --run           # once; writes results/imu_timing_v1/

--smoke uses its own seeds (15,900,000+), 3 episodes of 2 s, and writes nothing. --run refuses unless the freeze
record matches exactly and refuses to overwrite earlier results. The models are only read; their sha256 must equal
the values pinned in the config.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from sensor_timing import experiment as X  # noqa: E402


def smoke(tc, runs_root, workers):
    table = X.table_for(tc, runs_root, horizon_s=2.0)
    jl = X.jobs(tc, seed_base=tc["evaluation"]["smoke_seed_base"], episodes=3, smoke=True)
    t0 = time.time()
    rows = X.run_jobs(jl, table, workers)
    S = X.summarise(rows)
    print(X.LABEL)
    print(f"smoke: {len(rows)} episodes in {time.time() - t0:.1f} s (2 s each, seeds 15,900,000+, not a result)")
    for k in sorted(S):
        s = S[k]
        print(f"  {k[0]:5s} d{k[1]} {k[2]:9s} success {s['success']:.2f}  repeats {s['imu_repeat_share']:.4f} "
              f"skipped {s['imu_skipped_share']:.4f} age mean {s['imu_mean_age_ms']:.2f} "
              f"max {s['imu_max_age_ms']:.2f} ms")


def run(tc, runs_root, workers):
    out = X.OUT
    X.check_freeze(tc, runs_root)
    for name in ("episodes.csv", "summary.json"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} exists: the evaluation is run once")
    table = X.table_for(tc, runs_root)
    jl = X.jobs(tc)
    t0 = time.time()
    with open(out / "runlog.txt", "x") as fh:
        fh.write(f"started {time.strftime('%Y-%m-%d %H:%M:%S')}: {len(jl)} episodes\n")
    rows = X.run_jobs(jl, table, workers)
    wall = time.time() - t0
    with open(out / "episodes.csv", "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rnd = random.Random(20261117)
    sub = rnd.sample(range(len(jl)), tc["evaluation"]["determinism_jobs"])
    again = X.run_jobs([jl[i] for i in sub], table, 1)
    mism = [jl[i] for i, r in zip(sub, again) if json.dumps(r, sort_keys=True) != json.dumps(rows[i], sort_keys=True)]
    S = X.summarise(rows)
    res = {"label": X.LABEL, "wall_seconds": wall, "episodes": len(rows), "provenance": X.provenance(),
           "determinism": {"rerun_jobs": len(sub), "mismatches": [list(m) for m in mism]},
           "summary": {f"{k[0]}|d{k[1]}|{k[2]}": v for k, v in sorted(S.items())},
           "criteria": X.criteria(rows, tc)}
    with open(out / "summary.json", "x") as fh:
        fh.write(json.dumps(res, indent=1, default=float))
    with open(out / "runlog.txt", "a") as fh:
        fh.write(f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}: {wall:.0f} s, determinism mismatches {len(mism)}\n")
    print(X.LABEL)
    print(f"{len(rows)} episodes in {wall:.0f} s; determinism mismatches {len(mism)} of {len(sub)}")
    print("decision:", res["criteria"]["decision"], "-", res["criteria"]["decision_text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True, help="folder with seed_0..seed_4/selected.zip of v2_main (read only)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--check-freeze", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tc = X.load_config()
    if a.smoke:
        smoke(tc, a.runs_root, a.workers)
    elif a.freeze:
        rec = X.write_freeze(tc, a.runs_root)
        print(f"frozen {len(rec['files'])} files and {len(rec['models'])} models -> {X.FREEZE}")
    elif a.check_freeze:
        X.check_freeze(tc, a.runs_root)
        print("freeze matches")
    else:
        run(tc, a.runs_root, a.workers)


if __name__ == "__main__":
    main()
