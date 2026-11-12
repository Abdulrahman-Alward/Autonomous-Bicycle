"""Evaluate the classical baselines on the fixed-seed scenario suite (E1-E9).

    .venv/bin/python scripts/eval_baselines.py            # full suite -> results/baseline/
    .venv/bin/python scripts/eval_baselines.py --quick    # fewer episodes (smoke run)
    .venv/bin/python scripts/eval_baselines.py --only E3_imu_bias E8_push

Controllers act on observations only (same information, delay and limits as a
future RL policy). Results are SIMULATION with ILLUSTRATIVE parameters.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl.controllers import LQRController, PDController  # noqa: E402
from rwrl.plots import BANNER, plot_episodes, plot_sweep  # noqa: E402
from rwrl.scenarios import build  # noqa: E402
from rwrl.suite import run_suite, summarize_suite  # noqa: E402
from rwrl.tuned import tuned_lqr_weights  # noqa: E402


def named(name, factory):
    def f(env):
        c = factory(env)
        c.name = name
        return c
    return f


def controllers():
    w = tuned_lqr_weights()
    c = {"lqr_tuned": named("lqr_tuned", lambda e: LQRController(e, **w))} if w else {}
    c["lqr_default"] = named("lqr_default", LQRController)
    c["pd"] = named("pd", PDController)
    return c


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def write_report(summary, scen, path, weights):
    L = ["# Classical baseline evaluation (ILLUSTRATIVE)", "", BANNER, "",
         "Controllers act on the measured observation only (no true state), with the environment's delay and",
         "motor limits. Statistics over successful episodes: median (p95 for peak wheel speed).",
         f"Tuned LQR weights (training seeds only): {weights or 'none, default weights only'}.", ""]
    cols = ["success (95% CI)", "settle s", "RMS lean deg", "peak wheel rad/s (p95)", "final wheel rad/s",
            "effort", "action TV /s", "saturated", "copper J"]
    for sc, per in summary.items():
        L += [f"## {sc}", "", scen[sc]["description"], "",
              "| controller | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for c, s in per.items():
            g = lambda k, q="median": fmt(s[k][q]) if s[k] else "-"  # noqa: E731
            lo, hi = s["success_ci95"]
            L.append(f"| {c} | {s['successes']}/{s['episodes']} ({lo:.2f}-{hi:.2f}) | {g('settle_time')} | "
                     f"{g('rms_theta_deg')} | {g('peak_omega', 'p95')} | {g('final_omega')} | {g('effort')} | "
                     f"{g('total_variation_per_s')} | {g('saturated_frac')} | {g('energy_copper_J')} |")
        fails = {c: s["failures"] for c, s in per.items() if s["failures"]}
        for c, s in per.items():
            if s["failures"]:
                L.append(f"\n{c}: {len(s['failures'])} failures = {s['failures_beyond_ideal_bound']} beyond the "
                         f"ideal bang-bang bound (unrecoverable for any controller) + "
                         f"{s['failures_controller_limited']} controller-limited + "
                         f"{s['failures_unclassified']} not classified (upright starts with pushes)")
        for c, f in fails.items():
            shown = ", ".join("{" + ", ".join(f"{k}={fmt(v)}" for k, v in x.items()
                                              if k not in ("seed", "beyond_ideal_bound")) + "}"
                              for x in f[:8])
            L.append(f"\n{c} failures ({len(f)}): {shown}{' ...' if len(f) > 8 else ''}")
        L.append("")
    path.write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default=str(HERE / "results" / "baseline"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scen = build(a.quick)
    res = run_suite(controllers(), quick=a.quick, only=a.only)
    summary = summarize_suite(res)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_report(summary, scen, out / "summary.md", tuned_lqr_weights())
    rows = [{"scenario": sc, "controller": c, "seed": r.seed, **{f"label_{k}": v for k, v in r.label.items()},
             **r.metrics} for sc, per in res.items() for c, eps in per.items() for r in eps]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(out / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    make_plots(res, out)
    for sc, per in summary.items():
        print(sc, {c: f"{s['successes']}/{s['episodes']}" for c, s in per.items()})
    print(f"report: {out / 'summary.md'}")


def make_plots(res, out):
    from rwrl import ReactionWheelBalanceEnv
    env = ReactionWheelBalanceEnv()
    p = env.nominal
    kw = dict(theta_max=p.theta_max, omega_nl=p.omega_nl, i_max=p.I_max)

    def sweep(sc, key, metric, xlabel, ylabel, fname, transform=None):
        if sc not in res:
            return
        transform = transform or (lambda r: r.metrics[metric])
        per = res[sc]
        xs = sorted({r.label[key] for r in next(iter(per.values()))})
        series = {}
        for c, eps in per.items():
            series[c] = [float(np.mean([transform(r) for r in eps if r.label[key] == x])) for x in xs]
        plot_sweep(xs, series, xlabel, ylabel, f"{sc}", out / fname)

    if "E1_initial_lean" in res:
        names = list(res["E1_initial_lean"])
        for th in (3.0, 5.5):
            eps = [next(r for r in res["E1_initial_lean"][c] if r.label["theta0_deg"] == th) for c in names]
            plot_episodes(eps, f"E1: start at {th} deg, clean sensors, nominal parameters",
                          out / f"E1_episode_{str(th).replace('.', 'p')}deg.png", **kw)
        sweep("E1_initial_lean", "theta0_deg", "success", "initial lean [deg]", "success",
              "E1_success_vs_theta0.png", lambda r: float(r.metrics["success"]))
    sweep("E3_imu_bias", "theta_bias_deg", "final_omega", "IMU bias [deg]",
          "final |wheel speed| [rad/s] (failed runs: speed at failure)", "E3_wheel_speed_vs_bias.png")
    sweep("E3_imu_bias", "theta_bias_deg", "success", "IMU bias [deg]", "success (30 s)",
          "E3_success_vs_bias.png", lambda r: float(r.metrics["success"]))
    sweep("E4_delay", "delay_steps", "success", "actual delay [steps]", "success rate",
          "E4_success_vs_delay.png", lambda r: float(r.metrics["success"]))
    sweep("E4_delay", "delay_steps", "total_variation_per_s", "actual delay [steps]", "action total variation [1/s]",
          "E4_smoothness_vs_delay.png")
    sweep("E5_motor_saturation", "I_max_scale", "success", "current limit (x nominal)", "success from 4 deg",
          "E5_success_vs_current_limit.png", lambda r: float(r.metrics["success"]))
    sweep("E8_push", "impulse_mNms", "success", "push impulse [mN m s]", "success",
          "E8_success_vs_push.png", lambda r: float(r.metrics["success"]))
    if "E3_imu_bias" in res:
        names = list(res["E3_imu_bias"])
        eps = [next(r for r in res["E3_imu_bias"][c] if r.label["theta_bias_deg"] == 2.0) for c in names]
        plot_episodes(eps, "E3: IMU bias +2 deg for 30 s (wheel-speed drift)", out / "E3_episode_bias2deg.png", **kw)
    if "E9_long_run_energy" in res:
        names = list(res["E9_long_run_energy"])
        eps = [res["E9_long_run_energy"][c][0] for c in names]
        plot_episodes(eps, "E9: 30 s, full randomisation and a push (first seed)", out / "E9_episode.png", **kw)


if __name__ == "__main__":
    main()
