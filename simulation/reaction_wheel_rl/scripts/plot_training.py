"""Learning curves and PPO diagnostics for a training run (all seeds found in the run folder).

    .venv/bin/python scripts/plot_training.py runs/ppo/pilot      # -> runs/ppo/pilot/plots/
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl.plots import BANNER  # noqa: E402


def read_csv(path):
    if not Path(path).exists():
        return {}
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    cols = {}
    for r in rows:
        for k, v in r.items():
            try:
                cols.setdefault(k, []).append(float(v) if v not in ("", None) else np.nan)
            except ValueError:
                cols.setdefault(k, []).append(np.nan)
    return {k: np.array(v) for k, v in cols.items()}


def series(progress, key):
    x, y = progress.get("time/total_timesteps"), progress.get(key)
    if x is None or y is None:
        return None
    m = np.isfinite(x) & np.isfinite(y)
    return (x[m], y[m]) if m.any() else None


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    seeds = sorted(run.glob("seed_*"))
    if not seeds:
        sys.exit(f"no seed_* folders in {run}")
    out = run / "plots"
    out.mkdir(exist_ok=True)
    data = {s.name: (read_csv(s / "progress.csv"), read_csv(s / "validation.csv")) for s in seeds}

    # learning curves
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    fig.suptitle(f"Learning curves: {run.name}\n{BANNER}", color="firebrick", fontsize=9)
    for k, (name, (prog, val)) in enumerate(data.items()):
        c = f"C{k}"
        for i, key, lab in ((0, "rollout/ep_rew_mean", "training episode return (stochastic policy)"),
                            (1, "rollout/ep_len_mean", "training episode length [steps]")):
            s = series(prog, key)
            if s:
                ax[0, i].plot(*s, color=c, label=name)
            ax[0, i].set_title(lab, fontsize=9)
        if val:
            ax[1, 0].plot(val["timesteps"], val["mean_return"], "o-", color=c, label=name)
            ax[1, 1].plot(val["timesteps"], val["success_rate"], "o-", color=c, label=name)
    ax[1, 0].set_title("validation mean return (deterministic, 100 validation seeds; max 1000)", fontsize=9)
    ax[1, 1].set_title("validation success rate", fontsize=9)
    ax[1, 1].set_ylim(-0.02, 1.02)
    for x in ax.ravel():
        x.grid(alpha=0.3)
        x.set_xlabel("timesteps")
        x.legend(fontsize=7)
    fig.savefig(out / "learning_curves.png", dpi=110)
    plt.close(fig)

    # PPO diagnostics
    keys = [("train/approx_kl", "approx KL"), ("train/clip_fraction", "clip fraction"),
            ("train/std", "policy action std"), ("train/explained_variance", "explained variance"),
            ("train/value_loss", "value loss"), ("train/entropy_loss", "entropy loss"),
            ("train/learning_rate", "learning rate"), ("time/fps", "throughput [steps/s]")]
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), constrained_layout=True)
    fig.suptitle(f"PPO diagnostics: {run.name}\n{BANNER}", color="firebrick", fontsize=9)
    for j, (key, title) in enumerate(keys):
        x = ax.ravel()[j]
        for k, (name, (prog, _)) in enumerate(data.items()):
            s = series(prog, key)
            if s:
                x.plot(*s, color=f"C{k}", label=name)
        x.set_title(title, fontsize=9)
        x.grid(alpha=0.3)
        if key == "train/value_loss":
            x.set_yscale("log")
    ax[0, 0].legend(fontsize=7)
    fig.savefig(out / "ppo_diagnostics.png", dpi=110)
    plt.close(fig)

    # validation behaviour
    vk = [("mean_final_omega", "mean final |wheel speed| [rad/s]"), ("p95_peak_omega", "p95 peak |wheel speed| [rad/s]"),
          ("mean_action_tv", "mean action total variation [1/s]"), ("mean_saturated_frac", "mean saturated fraction"),
          ("mean_copper_J", "mean copper energy per 10 s episode [J]"), ("mean_rms_theta_deg", "mean RMS lean [deg]")]
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), constrained_layout=True)
    fig.suptitle(f"Validation behaviour: {run.name}\n{BANNER}", color="firebrick", fontsize=9)
    for j, (key, title) in enumerate(vk):
        x = ax.ravel()[j]
        for k, (name, (_, val)) in enumerate(data.items()):
            if val and key in val:
                x.plot(val["timesteps"], val[key], "o-", color=f"C{k}", label=name)
        x.set_title(title, fontsize=9)
        x.grid(alpha=0.3)
        x.set_xlabel("timesteps")
    ax[0, 0].legend(fontsize=7)
    fig.savefig(out / "validation_behaviour.png", dpi=110)
    plt.close(fig)
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
