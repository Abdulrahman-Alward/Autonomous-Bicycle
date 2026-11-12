"""Development comparison, v1 vs v2 PPO with tuned LQR and LQG (#79). PROVISIONAL, SIMULATION ONLY.

    .venv/bin/python scripts/compare_v1_v2.py runs/ppo/v2_main          # -> results/retrain_v2/comparison/v2_main/
    .venv/bin/python scripts/compare_v1_v2.py runs/ppo/v2_main --plot   # figure from the saved results (no simulation)

Runs ONCE, only on the complete main v2 run after scripts/select_checkpoint.py has selected every seed.
It uses the development seeds of configs/retrain_v2.toml, never the selection seeds or E1-E9, and its
results are never used to tune, retrain or reselect a model. The held-out evaluation is #80.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from rwrl.rl.devcompare import compare, plot  # noqa: E402
from rwrl.rl.selection import ROOT  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--plot", action="store_true", help="plot saved results only (no simulation)")
    a = ap.parse_args(argv)
    if a.plot:
        print(f"wrote {plot(ROOT / 'results' / 'retrain_v2' / 'comparison' / Path(a.run_dir).name)}")
        return
    pool = mp.get_context("spawn").Pool(a.workers) if a.workers > 1 else None
    try:
        res = compare(a.run_dir, pool=pool)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    print(json.dumps(res["hypotheses"], indent=1))


if __name__ == "__main__":
    main()
