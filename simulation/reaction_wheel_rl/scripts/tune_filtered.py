"""Tune the filtered baselines on the VALIDATION seeds (900000..), never on E1-E9.

The low-pass time constant and the LQG process-noise level are chosen by mean
episode return on the same validation episodes that select the PPO checkpoint,
using the tuned LQR weights. Writes configs/filtered_tuned.toml.

    .venv/bin/python scripts/tune_filtered.py [--episodes 100] [--workers 8] [--skip-lqg]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl.rl.train import env_config, load_train_config, validation_seeds  # noqa: E402
from rwrl.tuned import tuned_lqr_weights  # noqa: E402
from rwrl.variants import reward_overrides  # noqa: E402

GRID = {"lowpass": ("tau_f", [0.0, 0.005, 0.01, 0.02, 0.04]),
        "lqg": ("process_std", [0.01, 0.02, 0.05, 0.1, 0.2, 0.5])}
_ENV = None


def _job(args):
    cfg, spec, seed = args
    global _ENV
    from rwrl import ReactionWheelBalanceEnv
    from rwrl.evaluate import run_episode
    from rwrl.registry import make_controller
    if _ENV is None:
        _ENV = ReactionWheelBalanceEnv(config=cfg)
    m = run_episode(_ENV, make_controller(spec, _ENV), seed).metrics
    return m["return"], m["success"], m["total_variation_per_s"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-lqg", action="store_true")
    ap.add_argument("--out", default=str(HERE / "configs" / "filtered_tuned.toml"))
    ap.add_argument("--reward-variant", help="score with reward A, B or C (configs/reward_ablation.toml)")
    ap.add_argument("--lqr-weights", help="LQR weights file (default configs/lqr_tuned.toml)")
    a = ap.parse_args(argv)
    tc = load_train_config()
    tc["env"]["overrides"] = {**tc["env"].get("overrides", {}), **reward_overrides(a.reward_variant)}
    cfg = env_config(tc)
    seeds = validation_seeds(tc)[:a.episodes] if a.episodes else validation_seeds(tc)
    w = tuned_lqr_weights(a.lqr_weights) if a.lqr_weights else tuned_lqr_weights()
    best = {}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for kind, (param, values) in GRID.items():
            if kind == "lqg" and a.skip_lqg:
                continue
            ctrl_kind = "lqr_lowpass" if kind == "lowpass" else "lqg"
            rows = []
            for v in values:
                spec = (kind, ctrl_kind, {**w, param: v})
                res = pool.map(_job, [(cfg, spec, s) for s in seeds])
                ret, succ, tv = (float(np.mean([r[i] for r in res])) for i in range(3))
                rows.append((ret, succ, v))
                print(f"{kind:8s} {param}={v:<6g} mean return {ret:7.1f}  success {succ:.2f}  action TV {tv:5.1f}/s",
                      flush=True)
            ret, succ, v = max(rows, key=lambda r: (r[0], r[1]))
            best[kind] = (param, v, ret, succ)
    lines = ["# Filtered-baseline settings tuned by scripts/tune_filtered.py on VALIDATION seeds",
             f"# {seeds[0]}..{seeds[-1]} (training distribution), scored by mean return. Never tuned on E1-E9.",
             f"# LQR weights: {w}", f"# reward variant: {a.reward_variant or 'original (A)'}"]
    for kind, (param, v, ret, succ) in best.items():
        lines += [f"[{kind}]", f"{param} = {v}", f"# validation: mean return {ret:.1f}, success {succ:.2f}"]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
