"""Frozen checkpoint selection for the provisional v2 retraining (#79). PROVISIONAL, SIMULATION ONLY.

    .venv/bin/python scripts/select_checkpoint.py --reference              # ONCE, before any v2 training
    .venv/bin/python scripts/select_checkpoint.py runs/ppo/v2_pilot        # select every seed of a finished v2 run
    .venv/bin/python scripts/select_checkpoint.py runs/ppo/v2_pilot --show # print a saved selection (no simulation)
    .venv/bin/python scripts/select_checkpoint.py runs/ppo/v2_pilot --plot # selection plot from saved results

The rule, thresholds and episodes are in configs/retrain_v2.toml ([selection]); they are frozen, and the
script refuses to run if that table changed after the LQR reference was created, refuses original v1 runs,
and refuses to reselect a seed that already has a selection.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from rwrl.rl.selection import (LABEL, ROOT, load_reference, load_retrain_config, make_reference,  # noqa: E402
                               reference_path, select_run)


def show(run_dir):
    print(LABEL)
    for sd in sorted(Path(run_dir).glob("seed_*")):
        p = sd / "selection.json"
        if not p.exists():
            print(f"{sd.name}: not selected yet")
            continue
        d = json.loads(p.read_text())
        print(f"\n{sd.name}: selected {d['selected']} - {d['status']} "
              f"({d['n_passing']}/{d['n_candidates']} candidates pass both gates; return-only best.zip at "
              f"{d['return_only_best_timesteps']:,} steps)")
        print(f"  {'candidate':>14} {'worst succ':>10} {'return':>7} {'copper J':>8}  step1 step2  failed checks")
        for name, c in d["candidates"].items():
            failed = [f"{x['metric']}@{'/'.join(map(str, x['delays']))} {x['value']:.3g}>{x['limit']:.3g}"
                      for x in c["checks"] if not x["pass"]]
            mark = "*" if name == d["selected"] else " "
            print(f" {mark}{name:>14} {c['worst_delay_success']:>10.2f} {c['mean_return']:>7.1f} {c['pooled_energy_copper_J']:>8.2f}"
                  f"  {'pass' if c['step1_balancing'] else 'FAIL':>5} {'pass' if c['step2_oscillation_energy'] else 'FAIL':>5}  "
                  f"{'; '.join(failed) or '-'}")


def plot(run_dir, results_root=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rwrl.plots import BANNER
    rc = load_retrain_config()
    ref = load_reference(rc, results_root)
    seeds = [sd for sd in sorted(Path(run_dir).glob("seed_*")) if (sd / "selection.json").exists()]
    panels = [("success", "success rate", None), ("energy_copper_J", "copper energy [J]", "energy_copper_J"),
              ("max_window_saturated_frac", "1 s window saturated share", "max_window_saturated_frac"),
              ("strong_reversals_per_s", "strong reversals [1/s]", "strong_reversals_per_s"),
              ("final_omega", "final |wheel speed| [rad/s]", "final_omega"), ("return", "mean return", None)]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for sd in seeds:
        d = json.loads((sd / "selection.json").read_text())
        names = list(d["summaries"])
        x = [int(n.split("_")[1]) if n != "final" else json.loads((sd / "run.json").read_text())["timesteps_done"] for n in names]
        for ax, (m, lab, _) in zip(axs.flat, panels):
            for k, dl in enumerate(rc["selection"]["delays"]):
                ax.plot(x, [d["summaries"][n][str(dl)][m] for n in names], marker=".", color=f"C{k}", label=f"{sd.name} delay {dl}")
            sel = names.index(d["selected"])
            ax.axvline(x[sel], color="k", ls=":", lw=1)
    for ax, (m, lab, _) in zip(axs.flat, panels):
        for k, dl in enumerate(rc["selection"]["delays"]):
            ax.axhline(ref["summary"][str(dl)][m], color=f"C{k}", ls="--", lw=0.8)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("training steps")
    axs.flat[0].legend(fontsize=7)
    fig.suptitle(f"Checkpoint selection, {Path(run_dir).name} (dashed: tuned LQR reference; dotted: selected)\n"
                 f"{LABEL}\n{BANNER}", color="firebrick", fontsize=9)
    fig.tight_layout()
    out = Path(results_root or ROOT / "results" / "retrain_v2") / "selection" / Path(run_dir).name / "selection.png"
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--reference", action="store_true", help="create the frozen tuned-LQR reference (once, before training)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    rc = load_retrain_config()
    if a.show or a.plot:
        if not a.run_dir:
            ap.error("run_dir required")
        if a.show:
            show(a.run_dir)
        if a.plot:
            plot(a.run_dir)
        return
    pool = mp.get_context("spawn").Pool(a.workers) if a.workers > 1 else None
    try:
        if a.reference:
            ref = make_reference(rc, pool=pool)
            print(f"{LABEL}\nfrozen reference written to {reference_path()} (selection hash {ref['selection_hash']})")
            for L in ref["limits"]:
                print(f"  {L['metric']:>26} delays {L['delays']}: LQR {L['reference']:.4g} -> limit {L['limit']:.4g}")
        elif a.run_dir:
            rep = select_run(a.run_dir, rc, pool=pool)
            print(json.dumps(rep, indent=1))
            show(a.run_dir)
        else:
            ap.error("give a run_dir or --reference")
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
