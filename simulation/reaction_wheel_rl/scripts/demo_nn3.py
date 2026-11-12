"""NN3 - AI Balancing Controller: quick demo of a TRAINED PPO policy vs the tuned LQR (no training).

    python scripts/demo_nn3.py                       # 5 episodes, PPO seed 0 vs tuned LQR, printed table
    python scripts/demo_nn3.py --model-seed 3 --episodes 10 --plot nn3_demo.png

Loads runs/ppo/main_rewardB/seed_<k>/best.zip (the checkpoint chosen on validation data) and runs it and the
tuned LQR on the same new simulated episodes (random parameters, sensor noise and bias, a push in some
episodes). Demo seeds start at 7,000,000: they were never used for training, validation, E1-E9 or the
robustness suite. Nothing is written unless --plot is given.
SIMULATION ONLY - illustrative parameters - not evidence that the real prototype will balance.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl import ReactionWheelBalanceEnv  # noqa: E402
from rwrl.evaluate import run_episode  # noqa: E402
from rwrl.registry import baseline_specs, make_controller  # noqa: E402
from rwrl.rl.policy import PolicyController  # noqa: E402

DEMO_SEED_BASE = 7_000_000


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-seed", type=int, default=0, choices=range(5), help="which of the 5 trained policies")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--plot", help="save a plot of the first episode to this file")
    a = ap.parse_args(argv)
    run_dir = HERE / "runs" / "ppo" / "main_rewardB" / f"seed_{a.model_seed}"
    run = json.loads((run_dir / "run.json").read_text())
    env = ReactionWheelBalanceEnv(config=run["env_config"])          # the exact training environment (10 s)
    ppo = PolicyController.load(run_dir / "best.zip", name=f"PPO (seed {a.model_seed})")
    lqr = make_controller(next(s for s in baseline_specs() if s[0] == "lqr_tuned"), env)
    lqr.name = "tuned LQR"
    print("NN3 demo - SIMULATION ONLY (illustrative parameters)")
    print(f"policy: {run_dir.relative_to(HERE)}/best.zip (selected at {run['best_timesteps']:,} training steps)\n")
    print(f"{'episode':>8} {'controller':>14} {'balanced':>9} {'time [s]':>9} {'max lean':>9} {'final |w|':>10} "
          f"{'energy [J]':>11} {'jitter':>7}")
    first = {}
    for i in range(a.episodes):
        seed = DEMO_SEED_BASE + i
        for c in (ppo, lqr):
            r = run_episode(env, c, seed)
            m = r.metrics
            if i == 0:
                first[c.name] = r
            print(f"{seed:>8} {c.name:>14} {'yes' if m['success'] else 'FELL':>9} {m['duration']:9.1f} "
                  f"{m['max_abs_theta_deg']:8.2f}° {m['final_omega']:8.1f}/s {m['energy_copper_J']:11.1f} "
                  f"{m['total_variation_per_s']:7.1f}")
    print("\nbalanced = stayed inside the 15° limit for the whole episode; final |w| = wheel speed over the last "
          "second (rad/s);\nenergy = motor copper loss; jitter = how much the command changes per second.")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
        fig.suptitle(f"NN3 demo, episode {DEMO_SEED_BASE} - SIMULATION ONLY (illustrative parameters)", fontsize=10)
        for (name, r), col in zip(first.items(), ("C1", "k")):
            ax[0].plot(r.t, np.degrees(r.theta), color=col, label=name)
            ax[1].plot(r.t, r.omega, color=col)
            ax[2].plot(r.t[1:], r.action, color=col, lw=0.8)
        ax[0].set_ylabel("lean [deg]")
        ax[1].set_ylabel("wheel speed [rad/s]")
        ax[2].set_ylabel("PWM command")
        ax[2].set_xlabel("time [s]")
        ax[0].legend()
        for x in ax:
            x.grid(alpha=0.3)
        fig.savefig(a.plot, dpi=110)
        print(f"plot saved to {a.plot}")


if __name__ == "__main__":
    main()
