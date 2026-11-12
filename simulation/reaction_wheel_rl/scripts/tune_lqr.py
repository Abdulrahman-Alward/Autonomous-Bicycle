"""Tune the LQR weights on TRAINING seeds with the same reward the RL policy will optimise.

Fairness: the RL policy (Phase 2) is trained on the default randomised
environment with seeds below EVAL_SEED_BASE. The LQR gets the same chance:
its Q weights are chosen on that distribution (seeds 0..n-1), never on the
evaluation seeds. Score = mean episode return (ties: success rate).

    .venv/bin/python scripts/tune_lqr.py            # writes configs/lqr_tuned.toml
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl import ReactionWheelBalanceEnv  # noqa: E402
from rwrl.controllers import LQRController  # noqa: E402
from rwrl.evaluate import run_episode  # noqa: E402
from rwrl.scenarios import EVAL_SEED_BASE  # noqa: E402
from rwrl.variants import reward_overrides  # noqa: E402

GRID = {"q_theta_deg": [1.0, 2.0, 3.0, 5.0], "q_theta_dot": [0.5, 1.0, 2.0], "q_omega": [50.0, 100.0, 200.0]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", default=str(HERE / "configs" / "lqr_tuned.toml"))
    ap.add_argument("--reward-variant", help="score with reward A, B or C (configs/reward_ablation.toml)")
    a = ap.parse_args(argv)
    assert a.episodes < EVAL_SEED_BASE
    env = ReactionWheelBalanceEnv(overrides=reward_overrides(a.reward_variant))
    rows = []
    for vals in itertools.product(*GRID.values()):
        w = dict(zip(GRID, vals))
        ctrl = LQRController(env, **w)
        res = [run_episode(env, ctrl, seed, {"episode_steps": 1000}) for seed in range(a.episodes)]
        ret = float(np.mean([r.metrics["return"] for r in res]))
        succ = float(np.mean([r.metrics["success"] for r in res]))
        rows.append((ret, succ, w))
        print(f"{w}  success {succ:.2f}  mean return {ret:.1f}")
    ret, succ, best = max(rows, key=lambda r: (r[0], r[1]))
    Path(a.out).write_text(
        "# LQR weights tuned by scripts/tune_lqr.py on TRAINING seeds 0..{n} of the default (illustrative)\n"
        "# environment, scored by mean episode return. Never tuned on evaluation seeds.\n"
        "# reward variant: {v}\n"
        "[lqr]\n".format(n=a.episodes - 1, v=a.reward_variant or "original (A)")
        + "".join(f"{k} = {v}\n" for k, v in best.items())
        + f"# training-seed score: mean return {ret:.1f} of max 1000, success rate {succ:.2f}\n")
    print(f"best {best}: mean return {ret:.1f}, success {succ:.2f} -> {a.out}")


if __name__ == "__main__":
    main()
