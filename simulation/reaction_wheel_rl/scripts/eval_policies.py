"""Compare trained PPO seeds with all classical baselines on the frozen E1-E9 suite (held-out seeds).

    .venv/bin/python scripts/eval_policies.py runs/ppo/main           # every seed_*/best.zip in the run
    .venv/bin/python scripts/eval_policies.py runs/ppo/main --quick   # fewer episodes (smoke run)
    .venv/bin/python scripts/eval_policies.py --baselines-only

Every controller gets identical episodes (seeds, noise, parameters, pushes), the same observation,
action limits, control rate and delay. Model selection never uses these results: best.zip was chosen
on validation seeds during training. Output: results/comparison/<run>/ (summary.md, summary.json,
paired.json, episodes.csv, plots). Results are SIMULATION with ILLUSTRATIVE parameters.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl.compare import across_seeds, paired_bootstrap, paired_success  # noqa: E402
from rwrl.plots import BANNER, plot_episodes, plot_sweep  # noqa: E402
from rwrl.registry import baseline_specs, make_controller  # noqa: E402
from rwrl.scenarios import build  # noqa: E402
from rwrl.suite import summarize_suite  # noqa: E402

REFERENCES = ("lqr_tuned", "lqr_lowpass", "lqg")
PAIRED_METRICS = ("total_variation_per_s", "action_hf_share", "energy_copper_J", "final_omega", "rms_theta_deg")


def _suite_job(args):
    spec, quick, only = args
    from rwrl.suite import run_suite
    res = run_suite({spec[0]: lambda env: make_controller(spec, env)}, quick=quick, only=only)
    for per in res.values():          # drop the Params objects to keep results light to transfer
        for r in per[spec[0]]:
            r.episode = {k: v for k, v in r.episode.items() if k != "params"}
    return spec[0], res


def rl_specs(run_dir, which, numpy_check):
    specs = []
    for sd in sorted(Path(run_dir).glob("seed_*")):
        path = sd / f"{which}.zip"
        if not path.exists():
            continue
        s = sd.name.split("_")[1]
        specs.append((f"ppo_s{s}", "ppo_sb3", {"path": str(path)}))
        if numpy_check and not any(x[1] == "ppo_numpy" for x in specs):
            npz = sd / "export" / "actor.npz"
            if not npz.exists():
                from export_policy import export
                export(sd, which)
            specs.append((f"ppo_s{s}_numpy", "ppo_numpy", {"npz": str(npz)}))
    return specs


def write_report(summary, paired, scen, specs, path, numpy_parity):
    names = [s[0] for s in specs]
    ppo = [n for n in names if n.startswith("ppo_s") and not n.endswith("_numpy")]
    L = ["# PPO vs classical baselines on the frozen E1-E9 suite (ILLUSTRATIVE)", "", BANNER, "",
         "Identical episodes for every controller. PPO checkpoints were selected on validation seeds only.",
         f"PPO seeds: {', '.join(ppo) or 'none'}. Baselines: {', '.join(n for n in names if not n.startswith('ppo'))}.",
         "Medians over successful episodes; failures split into beyond the model's ideal bound / controller-limited.", ""]
    if numpy_parity:
        L += [f"Numpy-export check: {numpy_parity}", ""]
    cols = ["success (95% CI)", "fail: beyond / ctrl", "RMS lean", "final |w|", "p95 peak |w|", "action TV/s",
            "HF share", "saturated", "copper J"]
    for sc, per in summary.items():
        L += [f"## {sc}", "", scen[sc]["description"], "", "| controller | " + " | ".join(cols) + " |",
              "|---" * (len(cols) + 1) + "|"]
        for c in names:
            s = per.get(c)
            if s is None:
                continue
            g = lambda k, q="median": f"{s[k][q]:.3g}" if s[k] else "-"  # noqa: E731
            lo, hi = s["success_ci95"]
            L.append(f"| {c} | {s['successes']}/{s['episodes']} ({lo:.2f}-{hi:.2f}) | "
                     f"{s['failures_beyond_ideal_bound']} / {s['failures_controller_limited']} | {g('rms_theta_deg')} | "
                     f"{g('final_omega')} | {g('peak_omega', 'p95')} | {g('total_variation_per_s')} | "
                     f"{g('action_hf_share')} | {g('saturated_frac')} | {g('energy_copper_J')} |")
        if ppo:
            agg = across_seeds([per[c]["success_rate"] for c in ppo])
            L.append(f"\nPPO success rate across {agg['n_seeds']} seeds: mean {agg['mean']:.3f}, std {agg['std']:.3f}, "
                     f"worst {agg['min']:.3f}, best {agg['max']:.3f}")
            for ref in REFERENCES:
                if ref not in per:
                    continue
                rows = [paired[sc][c][ref] for c in ppo]
                ao = sum(r["success"]["a_only"] for r in rows)
                bo = sum(r["success"]["b_only"] for r in rows)
                sig = sum(r["success"]["p_value"] < 0.05 for r in rows)
                tv = [r["metrics"].get("total_variation_per_s") for r in rows]
                tv = [x["median_diff"] for x in tv if x]
                L.append(f"- vs {ref}: episodes only PPO survives {ao}, only {ref} survives {bo} (summed over seeds; "
                         f"{sig} seed(s) with McNemar p < 0.05); median action-TV difference "
                         f"{np.mean(tv) if tv else float('nan'):+.3g}/s (mean over seeds)")
        L.append("")
    path.write_text("\n".join(L) + "\n")


def plots(res, names, out):
    from rwrl import ReactionWheelBalanceEnv
    env = ReactionWheelBalanceEnv()
    p = env.nominal
    kw = dict(theta_max=p.theta_max, omega_nl=p.omega_nl, i_max=p.I_max)
    ppo = [n for n in names if n.startswith("ppo_s") and not n.endswith("_numpy")]
    base = [n for n in names if not n.startswith("ppo")]

    def sweep(sc, key, ylabel, fname, f):
        if sc not in res:
            return
        any_c = next(iter(res[sc].values()))
        xs = sorted({r.label[key] for r in any_c})
        val = lambda c, x: float(np.mean([f(r) for r in res[sc][c] if r.label[key] == x]))  # noqa: E731
        series = {c: [val(c, x) for x in xs] for c in base}
        if ppo:
            series[f"ppo (mean of {len(ppo)} seeds)"] = [float(np.mean([val(c, x) for c in ppo])) for x in xs]
        plot_sweep(xs, series, key, ylabel, sc, out / fname)

    ok = lambda r: float(r.metrics["success"])  # noqa: E731
    sweep("E1_initial_lean", "theta0_deg", "success", "E1_success_vs_theta0.png", ok)
    sweep("E3_imu_bias", "theta_bias_deg", "final |wheel speed| [rad/s]", "E3_wheel_vs_bias.png",
          lambda r: r.metrics["final_omega"])
    sweep("E4_delay", "delay_steps", "success rate", "E4_success_vs_delay.png", ok)
    sweep("E5_motor_saturation", "I_max_scale", "success", "E5_success_vs_current.png", ok)
    sweep("E8_push", "impulse_mNms", "success", "E8_success_vs_push.png", ok)
    show = ([ppo[0]] if ppo else []) + [c for c in ("lqr_tuned", "lqr_lowpass", "lqg") if c in base]
    for sc, pick, title in (("E3_imu_bias", lambda r: r.label["theta_bias_deg"] == 2.0, "E3: IMU bias +2 deg"),
                            ("E8_push", lambda r: r.label["impulse_mNms"] == 6, "E8: 6 mN m s push at 2 s"),
                            ("E9_long_run_energy", lambda r: r.label["index"] == 0, "E9: first episode")):
        if sc in res and show:
            eps = [next(r for r in res[sc][c] if pick(r)) for c in show]
            plot_episodes(eps, title, out / f"{sc[:2]}_episode.png", **kw)

    success_overview({sc: {c: [bool(r.metrics["success"]) for r in res[sc][c]] for c in base + ppo} for sc in res},
                     base + ppo, out)


def success_overview(succ, show_c, out):
    """succ: {scenario: {controller: [success bools]}} -> success_overview.png (95 % Wilson CI)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rwrl.evaluate import wilson
    scs = list(succ)
    fig, ax = plt.subplots(figsize=(12, 4.8), constrained_layout=True)
    fig.suptitle(f"Success rate per scenario (95% Wilson CI)\n{BANNER}", color="firebrick", fontsize=9)
    w = 0.8 / max(len(show_c), 1)
    for k, c in enumerate(show_c):
        rates, lo, hi = [], [], []
        for sc in scs:
            n, s = len(succ[sc][c]), sum(succ[sc][c])
            l, h = wilson(s, n)
            # clamp: at s = n the Wilson bound can round to just below 1, giving a tiny negative error bar
            rates.append(s / n); lo.append(max(0.0, s / n - l)); hi.append(max(0.0, h - s / n))
        ax.bar(np.arange(len(scs)) + k * w, rates, w, yerr=[lo, hi], label=c, color=f"C{k}", capsize=2)
    ax.set_xticks(np.arange(len(scs)) + 0.4 - w / 2)
    ax.set_xticklabels([s[:2] for s in scs])
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=4)
    ax.grid(alpha=0.3, axis="y")
    fig.savefig(out / "success_overview.png", dpi=110)
    plt.close(fig)


def numpy_parity_text(pairs):
    """pairs: list of (success_sb3, success_numpy, return_sb3, return_numpy) for the same episodes."""
    n = len(pairs)
    same_success = sum(a == b for a, b, _, _ in pairs)
    dmax = max((abs(x - y) for _, _, x, y in pairs), default=0.0)
    return (f"same success/failure outcome in {same_success}/{n} episodes; max |return difference| {dmax:.3g} "
            f"(per-step action parity is checked to 1e-6 by export_policy.py; float32 rounding accumulates slightly "
            f"over long closed-loop episodes); identical within 1e-3 in every episode: "
            f"{all(a == b and abs(x - y) < 1e-3 for a, b, x, y in pairs)}")


def from_saved(out):
    """Rebuild summary.md (with the detailed numpy-parity line) and success_overview.png from saved files.
    No episode is simulated again."""
    summary = json.loads((out / "summary.json").read_text())
    paired = json.loads((out / "paired.json").read_text())
    with open(out / "episodes.csv") as fh:
        rows = list(csv.DictReader(fh))
    names = list(dict.fromkeys(r["controller"] for r in rows))
    scen = build(False)
    np_names = [n for n in names if n.endswith("_numpy")]
    parity = None
    if np_names:
        sb = np_names[0][: -len("_numpy")]
        key = lambda r: (r["scenario"], r["seed"], tuple(v for k, v in r.items() if k.startswith("label_")))  # noqa: E731
        a = {key(r): r for r in rows if r["controller"] == sb}
        b = {key(r): r for r in rows if r["controller"] == np_names[0]}
        parity = f"{np_names[0]} vs {sb}: " + numpy_parity_text(
            [(a[k]["success"], b[k]["success"], float(a[k]["return"]), float(b[k]["return"])) for k in a])
    write_report(summary, paired, scen, [(n,) for n in names], out / "summary.md", parity)
    ppo = [n for n in names if n.startswith("ppo_s") and not n.endswith("_numpy")]
    base = [n for n in names if not n.startswith("ppo")]
    succ = {sc: {c: [r["success"] == "True" for r in rows if r["scenario"] == sc and r["controller"] == c]
                 for c in base + ppo} for sc in summary}
    success_overview(succ, base + ppo, out)
    print(f"rebuilt {out / 'summary.md'} and success_overview.png from saved results (no new episodes)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--model", default="best", choices=["best", "final"])
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-numpy-check", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    ap.add_argument("--from-saved", help="rebuild report and overview plot from a results folder (no simulation)")
    a = ap.parse_args(argv)
    if a.from_saved:
        return from_saved(Path(a.from_saved))
    if not a.baselines_only and not a.run_dir:
        ap.error("give a run directory or --baselines-only")
    specs = baseline_specs()
    if not a.baselines_only:
        rl = rl_specs(a.run_dir, a.model, not a.no_numpy_check)
        if not rl:
            ap.error(f"no seed_*/{a.model}.zip in {a.run_dir}")
        specs = rl + specs
    name = "baselines" if a.baselines_only else Path(a.run_dir).name
    out = Path(a.out) if a.out else HERE / "results" / "comparison" / name
    out.mkdir(parents=True, exist_ok=True)
    scen = build(a.quick)
    jobs = [(s, a.quick, a.only) for s in specs]
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        done = dict(pool.map(_suite_job, jobs))
    res = {sc: {n: done[n][sc][n] for n in done} for sc in next(iter(done.values()))}
    names = [s[0] for s in specs]
    summary = summarize_suite(res)
    paired = {}
    for sc, per in res.items():
        paired[sc] = {}
        for c in names:
            if not c.startswith("ppo"):
                continue
            paired[sc][c] = {ref: {"success": paired_success(per[c], per[ref]),
                                   "metrics": {m: paired_bootstrap(per[c], per[ref], m) for m in PAIRED_METRICS}}
                             for ref in REFERENCES if ref in per}
    numpy_parity = None
    np_names = [n for n in names if n.endswith("_numpy")]
    if np_names:
        n_np = np_names[0]
        sb = n_np[: -len("_numpy")]
        numpy_parity = f"{n_np} vs {sb}: " + numpy_parity_text(
            [(r1.metrics["success"], r2.metrics["success"], r1.metrics["return"], r2.metrics["return"])
             for sc in res for r1, r2 in zip(res[sc][sb], res[sc][n_np])])
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "paired.json").write_text(json.dumps(paired, indent=1, default=str))
    write_report(summary, paired, scen, specs, out / "summary.md", numpy_parity)
    rows = [{"scenario": sc, "controller": c, "seed": r.seed, **{f"label_{k}": v for k, v in r.label.items()},
             **r.metrics} for sc, per in res.items() for c, eps in per.items() for r in eps]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(out / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    plots(res, names, out)
    for sc, per in summary.items():
        print(sc, {c: f"{s['successes']}/{s['episodes']}" for c, s in per.items()})
    if numpy_parity:
        print(numpy_parity)
    print(f"report: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
