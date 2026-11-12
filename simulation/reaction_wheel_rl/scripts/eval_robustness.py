"""Robustness and generalisation diagnostics (rwrl/robustness.py) for the main PPO seeds and all baselines.

    .venv/bin/python scripts/eval_robustness.py runs/ppo/main_rewardB     # -> results/robustness/main_rewardB/

DIAGNOSTIC ONLY (seeds >= 2,000,000): never used for training, tuning or checkpoint selection.
PPO runs through the exported numpy actor of best.zip (parity with SB3 deterministic inference is
verified by scripts/export_policy.py and tests/test_rl_policy.py). Physical metrics only.
ALL RESULTS ARE ILLUSTRATIVE (simulation, illustrative parameters).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl.evaluate import wilson  # noqa: E402
from rwrl.robustness import build  # noqa: E402

DRIFT_T0 = 2.0
_ENVS = {}


def _env(name, overrides):
    if name not in _ENVS:
        from rwrl import ReactionWheelBalanceEnv
        _ENVS[name] = ReactionWheelBalanceEnv(overrides=overrides)
    return _ENVS[name]


def run_one(job):
    sc_name, sc, spec, ep = job
    from rwrl.evaluate import run_episode
    from rwrl.registry import make_controller
    from rwrl.scenarios import resolve_options
    env = _env(sc_name, sc["overrides"])
    name, kind, kw = spec
    if kind == "actor":
        from rwrl.rl.policy import NumpyPolicy
        ctrl = NumpyPolicy(kw["actor"])
    else:
        ctrl = make_controller(spec, env)
    seed, opts, label = ep
    o = resolve_options(opts, env.nominal)
    o["episode_steps"] = int(round(sc["horizon_s"] / env.dt))
    r = run_episode(env, ctrl, seed, o, label)
    m, t, w = r.metrics, r.t, r.omega
    k = t >= DRIFT_T0
    return {"scenario": sc_name, "controller": name, "seed": seed, "success": bool(m["success"]),
            "duration_s": m["duration"], "final_omega": m["final_omega"], "peak_omega": m["peak_omega"],
            "drift_slope": float(np.polyfit(t[k], w[k], 1)[0]) if k.sum() > 10 else math.nan,
            "saturated_frac": m["saturated_frac"], "copper_J": m["energy_copper_J"], "tv_per_s": m["total_variation_per_s"],
            "hf_share": m["action_hf_share"], "rms_theta_deg": m["rms_theta_deg"],
            "omega_trace": np.abs(w[::50]).astype(np.float32).tolist()}


def _med(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    return float(np.median(v)) if v else math.nan


def summarize(rows, horizon):
    ok = [r for r in rows if r["success"]]
    lo, hi = wilson(len(ok), len(rows))
    return {"episodes": len(rows), "successes": len(ok), "success_rate": len(ok) / len(rows), "ci95": [lo, hi],
            "mean_survival_frac": float(np.mean([r["duration_s"] for r in rows])) / horizon,
            "final_omega_median": _med([r["final_omega"] for r in ok]),
            "final_omega_p90": float(np.percentile([r["final_omega"] for r in ok], 90)) if ok else math.nan,
            "peak_omega_max": float(max(r["peak_omega"] for r in rows)),
            "abs_drift_median": _med([abs(r["drift_slope"]) for r in ok]),
            "saturated_median": _med([r["saturated_frac"] for r in ok]),
            "copper_J_per_10s_median": _med([10 * r["copper_J"] / r["duration_s"] for r in ok]),
            "tv_median": _med([r["tv_per_s"] for r in ok]), "hf_share_median": _med([r["hf_share"] for r in ok])}


def specs_for(run_dir, which):
    from stable_baselines3 import PPO
    from rwrl.registry import baseline_specs
    from rwrl.rl.export import extract_actor
    specs = []
    for sd in sorted(Path(run_dir).glob("seed_*")):
        if (sd / f"{which}.zip").exists():
            specs.append((f"ppo_s{sd.name.split('_')[1]}", "actor",
                          {"actor": extract_actor(PPO.load(sd / f"{which}.zip", device="cpu"))}))
    return specs + baseline_specs()


def plot(out, summ, scen, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rwrl.plots import BANNER
    ppo = [c for c in names if c.startswith("ppo_s")]
    base = [c for c in names if not c.startswith("ppo_s")]
    scs = list(scen)
    fig, ax = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
    fig.suptitle(f"Robustness diagnostics (seeds >= 2,000,000; never used for selection)\n{BANNER}", color="firebrick",
                 fontsize=9)
    x = np.arange(len(scs))
    for key, a, ylab in (("success_rate", ax[0], "success rate"), ("final_omega_median", ax[1],
                                                                       "median final |wheel speed| [rad/s] (successes)")):
        if ppo:
            v = np.array([[summ[s][c][key] for s in scs] for c in ppo])
            m = np.nanmean(v, 0)
            # clamp: when all seeds agree, the mean can exceed the max by one rounding step
            a.errorbar(x, m, yerr=[np.clip(m - np.nanmin(v, 0), 0, None), np.clip(np.nanmax(v, 0) - m, 0, None)],
                       fmt="o-", color="k", lw=2, capsize=3, label=f"PPO (mean, min-max over {len(ppo)} seeds)")
        for i, c in enumerate(base):
            a.plot(x, [summ[s][c][key] for s in scs], ".--", color=f"C{i}", label=c)
        a.set_xticks(x)
        a.set_xticklabels(scs, rotation=35, ha="right", fontsize=8)
        a.set_ylabel(ylab)
        a.grid(alpha=0.3)
    ax[0].set_ylim(-0.02, 1.02)
    ax[0].legend(fontsize=7, ncol=3)
    fig.savefig(out / "robustness_overview.png", dpi=110)
    plt.close(fig)


def plot_long(out, rows, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rwrl.plots import BANNER
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    fig.suptitle(f"Long runs: |wheel speed| in successful episodes (median, band 10-90 %)\n{BANNER}", color="firebrick",
                 fontsize=9)
    for a, sc in zip(axs, ("R1_long_60s", "R2_long_120s")):
        for i, c in enumerate(names):
            tr = [r["omega_trace"] for r in rows if r["scenario"] == sc and r["controller"] == c and r["success"]]
            if not tr:
                continue
            T = np.array(tr)
            t = np.arange(T.shape[1]) * 0.5
            a.plot(t, np.median(T, 0), color=f"C{i}", lw=1.2, label=c)
            if c in ("ppo_s0", "lqr_tuned"):
                a.fill_between(t, np.percentile(T, 10, 0), np.percentile(T, 90, 0), color=f"C{i}", alpha=0.12)
        a.set_title(sc, fontsize=9)
        a.set_xlabel("time [s]")
        a.set_ylabel("|wheel speed| [rad/s]")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.savefig(out / "long_runs_wheel_speed.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--model", default="best", choices=["best", "final"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else HERE / "results" / "robustness" / Path(a.run_dir).name
    out.mkdir(parents=True, exist_ok=True)
    scen = build(a.quick)
    specs = specs_for(a.run_dir, a.model)
    names = [s[0] for s in specs]
    print("controllers:", names, flush=True)
    jobs = [(sn, sc, spec, ep) for sn, sc in scen.items() for spec in specs for ep in sc["episodes"]]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(run_one, jobs, chunksize=2)
    summ = {sn: {c: summarize([r for r in rows if r["scenario"] == sn and r["controller"] == c], sc["horizon_s"])
                 for c in names} for sn, sc in scen.items()}
    ppo = [c for c in names if c.startswith("ppo_s")]
    L = ["# Robustness and generalisation diagnostics (ILLUSTRATIVE simulation)", "",
         f"PPO: {a.model}.zip of {', '.join(ppo)} (numpy export). Seeds >= 2,000,000, separate from training, "
         "validation and E1-E9; never used for selection or tuning.",
         "Wheel-speed, energy and smoothness columns: successful episodes, median.", ""]
    for sn, sc in scen.items():
        L += [f"## {sn}", "", f"{sc['description']} ({len(sc['episodes'])} episodes x {sc['horizon_s']:.0f} s)", "",
              "| controller | success (95% CI) | survival | final abs omega med / p90 | max peak omega | abs drift rad/s^2 | "
              "saturated | copper J per 10 s | TV /s | HF share |", "|---" * 10 + "|"]
        for c in names:
            s = summ[sn][c]
            L.append(f"| {c} | {s['successes']}/{s['episodes']} ({s['ci95'][0]:.2f}-{s['ci95'][1]:.2f}) | "
                     f"{s['mean_survival_frac']:.2f} | {s['final_omega_median']:.1f} / {s['final_omega_p90']:.1f} | "
                     f"{s['peak_omega_max']:.0f} | {s['abs_drift_median']:.3f} | {s['saturated_median']:.3f} | "
                     f"{s['copper_J_per_10s_median']:.1f} | {s['tv_median']:.1f} | {s['hf_share_median']:.2f} |")
        if ppo:
            v = [summ[sn][c]["success_rate"] for c in ppo]
            L.append(f"\nPPO success over seeds: mean {np.mean(v):.3f}, std {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}, "
                     f"worst {min(v):.3f}")
        L.append("")
    (out / "summary.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps({"summary": summ, "model": a.model, "illustrative": True,
                                                  "scenarios": {k: {kk: v[kk] for kk in ("description", "horizon_s")}
                                                                for k, v in scen.items()}}, indent=1))
    with open(out / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "omega_trace"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    traces = [r for r in rows if r["scenario"].startswith("R")]
    np.savez_compressed(out / "long_run_traces.npz", **{f"{r['scenario']}|{r['controller']}|{r['seed']}|{int(r['success'])}":
                                                       np.array(r["omega_trace"], dtype=np.float32) for r in traces})
    plot_long(out, rows, names)
    plot(out, summ, scen, names)
    print(f"wrote {out}/summary.md", flush=True)


if __name__ == "__main__":
    main()
