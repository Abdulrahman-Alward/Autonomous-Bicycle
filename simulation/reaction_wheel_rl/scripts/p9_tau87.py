"""#87: why the identified motor response time (wheel time constant tau) varies so much between log sets.

    python scripts/p9_tau87.py --workers 6           # ~5 min; writes p9/evidence/simulation/tau_identifiability.{json,md}
    python scripts/p9_tau87.py --report-only

Simulation only, with known truth (same simulated robots, sensor model and seeds as scripts/p9_delay_validate.py,
true delay 1 step, alpha fixed from 10 motor-off releases). Three studies:
1. repeatability: 10 log sets per robot with a 30-draw bootstrap - spread of tau, of the effective time constant
   tau_eff = tau / (1 + phi_v) and of the friction/current-limit estimates, and whether the bootstrap interval
   contains the truth (coverage);
2. causes: the same robots with one effect removed at a time (sensor noise, viscous wheel friction, Coulomb friction)
   or with more data / a dithered command;
3. profile: tau held at multiples of its true value, everything else refitted - how much the fit worsens (a flat
   profile means the logs cannot tell those tau values apart).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))
sys.path.insert(0, str(RL / "scripts"))

from p9 import sysid  # noqa: E402

OUT = RL / "p9" / "evidence" / "simulation" / "tau_identifiability"
TRUTHS = ("nominal", "handoff_stand_in", "draw_7", "draw_8")
VARIANTS = ("baseline", "no_sensor_noise", "no_viscous_friction", "no_coulomb_friction", "dither_0.10", "three_times_data")
CAUSE_TRUTHS = ("nominal", "handoff_stand_in")
CAUSE_SETS = 5
PROFILE_MULT = (0.33, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0)
N_BOOT = 30
R2_OK = 0.5                 # the analyzer's rule: tau_eff is reported as reliable only if R2 >= 0.5 and the profile is not flat


def truth_of(name, variant="baseline"):
    from p9.robot_sim import SimIO
    if name == "nominal":
        p = SimIO().truth
    elif name == "handoff_stand_in":
        p = SimIO(truth=str(RL / "p9/sim_truth/p9_truth_test_handoff.toml")).truth
    else:
        p = SimIO(randomize_truth=True, seed=int(name.split("_")[1])).truth
    if variant == "no_viscous_friction":
        p = p.with_(b_w=0.0)
    elif variant == "no_coulomb_friction":
        p = p.with_(tau_c=0.0)
    return p


def overrides(variant):
    import p9_delay_validate as V
    o = V.overrides(1)
    if variant == "no_sensor_noise":
        o["sensors"].update(gyro_noise=0.0, theta_noise_deg=0.0)
    return o


def alpha_for(truth):
    import p9_delay_validate as V
    from p9_sysid_validate import realistic
    rel = [sysid.synthetic_release(truth, seed=s, zero_error_deg=1.0, start_deg=(1.0 if i % 2 == 0 else -1.0),
                                   overrides=realistic())[0] for i, s in enumerate(V.RELEASE_SEEDS)]
    return sysid.identify_release(rel)["estimate"]["alpha"]


def logs_for(truth, seeds, variant):
    from p9_sysid_validate import Dither
    std = 0.10 if variant == "dither_0.10" else 0.0
    logs, tr = [], None
    for s in seeds:
        lg, tr = sysid.synthetic_log(truth, seconds=20, seed=s, zero_error_deg=1.0, policy=Dither(std, (100 + s) if std else s),
                                     overrides=overrides(variant), name=f"tau87_{s}")
        logs.append(lg)
    return logs, tr


def tau_eff(p):
    return p["tau"] / (1.0 + p["phi_v"])


def _ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v.size else [math.nan, math.nan]


def job(args):
    """One identification. kind: repeat (bootstrap) | cause (point estimate) | profile."""
    kind, tname, variant, seeds = args
    import p9_delay_validate as V  # noqa: F401  (path set-up for the worker)
    truth = truth_of(tname, variant)
    alpha = alpha_for(truth)
    logs, tr = logs_for(truth, seeds, variant)
    tr_eff = tr["tau"] / (1.0 + tr["phi_v"])
    r = sysid.identify(logs, n_boot=N_BOOT if kind == "repeat" else 2, alpha_fixed=alpha)
    e = r["estimate"]
    row = {"kind": kind, "truth": tname, "variant": variant, "log_seeds": list(seeds), "seconds": sum(len(x.t) for x in logs) / 100.0,
           "r2": r["r2"], "excitation": r["excitation_share"], "d_hat": int(e["d"]), "at_bound": r["at_bound"],
           "true": {k: tr[k] for k in ("tau", "phi_v", "phi_c", "sat", "beta")}, "true_tau_eff": tr_eff,
           "est": {k: e[k] for k in ("tau", "phi_v", "phi_c", "sat", "beta")}, "est_tau_eff": tau_eff(e),
           "tau_rel_error": e["tau"] / tr["tau"] - 1.0, "tau_eff_rel_error": tau_eff(e) / tr_eff - 1.0}
    if kind == "repeat":
        ci_t, ci_e = r["ci95"]["tau"], _ci([tau_eff(b) for b in r["boot"]])
        row.update(tau_ci95=ci_t, tau_eff_ci95=ci_e, tau_ci_covers=bool(ci_t[0] <= tr["tau"] <= ci_t[1]),
                   tau_eff_ci_covers=bool(ci_e[0] <= tr_eff <= ci_e[1]), identifiable_flag_tau=bool(r["identifiable"]["tau"]),
                   tau_profile=sysid.tau_profile(logs, r))
        row["reliable"] = bool(r["r2"] >= R2_OK and not row["tau_profile"]["flat"])
    if kind == "profile":
        row["profile"] = profile(logs, alpha, e, tr["tau"])
    return row


def profile(logs, alpha, est, tau_true):
    """SSE with tau held at multiples of the TRUE tau, (phi_c, phi_v, sat) and the linear part refitted."""
    from scipy.optimize import least_squares
    sysid.FIXED_ALPHA = alpha
    try:
        data = [sysid._Data(lg) for lg in logs]
        d, db = int(est["d"]), float(est["deadband"])
        keys = ("phi_c", "phi_v", "sat")
        lo = np.array([sysid.BOUNDS[k][0] for k in keys])
        hi = np.array([sysid.BOUNDS[k][1] for k in keys])

        def sse(tau, x):
            X, y = sysid._design(data, {"tau": tau, "phi_c": x[0], "phi_v": x[1], "sat": x[2]}, d, db)
            return sysid._project(X, y)[1]
        out, x0 = [], np.clip(np.array([est[k] for k in keys]), lo + 1e-6, hi - 1e-6)
        for m in PROFILE_MULT:
            tau = m * tau_true
            sol = least_squares(lambda x: sse(tau, x), x0, bounds=(lo, hi), diff_step=0.01, max_nfev=60)
            r = sse(tau, sol.x)
            out.append({"tau_mult": m, "sse": float(r @ r), "phi_v": float(sol.x[1]), "phi_c": float(sol.x[0]),
                        "sat": float(sol.x[2]), "tau_eff": tau / (1.0 + sol.x[1])})
        best = min(o["sse"] for o in out)
        for o in out:
            o["sse_rel"] = o["sse"] / best
        return out
    finally:
        sysid.FIXED_ALPHA = None


def jobs():
    import p9_delay_validate as V
    J = [("repeat", t, "baseline", tuple(s)) for t in TRUTHS for s in V.REPEAT_SETS]
    for t in CAUSE_TRUTHS:
        for v in VARIANTS[1:]:
            for i in range(CAUSE_SETS):
                seeds = (V.REPEAT_SETS[i] + V.REPEAT_SETS[i + 5] + V.REPEAT_SETS[(i + 1) % 5]
                         if v == "three_times_data" else V.REPEAT_SETS[i])
                J.append(("cause", t, v, tuple(seeds)))
    J += [("profile", t, "baseline", tuple(V.REPEAT_SETS[0])) for t in TRUTHS]
    return J


def stats(v):
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "max_abs": float(np.abs(v).max())}


def summarize(rows):
    S = {"repeat": {}, "cause": {}, "profile": {}}
    for t in TRUTHS:
        rr = [r for r in rows if r["kind"] == "repeat" and r["truth"] == t]
        if not rr:
            continue
        S["repeat"][t] = {"sets": len(rr), "tau_rel_error": stats([r["tau_rel_error"] for r in rr]),
                          "tau_eff_rel_error": stats([r["tau_eff_rel_error"] for r in rr]),
                          "phi_v_est": stats([r["est"]["phi_v"] for r in rr]), "phi_v_true": rr[0]["true"]["phi_v"],
                          "phi_c_est": stats([r["est"]["phi_c"] for r in rr]), "phi_c_true": rr[0]["true"]["phi_c"],
                          "sat_est": stats([r["est"]["sat"] for r in rr]), "sat_true": rr[0]["true"]["sat"],
                          "true_tau": rr[0]["true"]["tau"], "true_tau_eff": rr[0]["true_tau_eff"],
                          "r2": stats([r["r2"] for r in rr]),
                          "tau_ci_coverage": sum(r["tau_ci_covers"] for r in rr), "tau_eff_ci_coverage": sum(r["tau_eff_ci_covers"] for r in rr),
                          "tau_ci_rel_width": stats([(r["tau_ci95"][1] - r["tau_ci95"][0]) / r["est"]["tau"] for r in rr]),
                          "tau_eff_ci_rel_width": stats([(r["tau_eff_ci95"][1] - r["tau_eff_ci95"][0]) / r["est_tau_eff"] for r in rr]),
                          "any_friction_or_limit_at_bound": sum(any(r["at_bound"][k] for k in ("phi_v", "phi_c", "sat")) for r in rr),
                          "flag_tau_identifiable": sum(r["identifiable_flag_tau"] for r in rr),
                          "profile_flat": sum(r["tau_profile"]["flat"] for r in rr),
                          "profile_min_rise": stats([r["tau_profile"]["min_rise"] for r in rr]),
                          "reliable_sets": sum(r["reliable"] for r in rr)}
    rel_rows = [r for r in rows if r["kind"] == "repeat" and r["reliable"]]
    unrel_rows = [r for r in rows if r["kind"] == "repeat" and not r["reliable"]]
    S["rule"] = {"definition": f"alpha fixed from releases, R2 >= {R2_OK}, tau profile not flat "
                               f"(SSE rise >= {sysid.TAU_PROFILE_FLAT:.1%} at tau x0.5 and x2)",
                 "reliable": {"sets": len(rel_rows), "tau_eff_rel_error": stats([r["tau_eff_rel_error"] for r in rel_rows]) if rel_rows else None},
                 "unreliable": {"sets": len(unrel_rows), "tau_eff_rel_error": stats([r["tau_eff_rel_error"] for r in unrel_rows]) if unrel_rows else None}}
    for t in CAUSE_TRUTHS:
        for v in VARIANTS:
            if v == "baseline":
                rr = [r for r in rows if r["kind"] == "repeat" and r["truth"] == t][:CAUSE_SETS]
            else:
                rr = [r for r in rows if r["kind"] == "cause" and r["truth"] == t and r["variant"] == v]
            if rr:
                S["cause"].setdefault(t, {})[v] = {"sets": len(rr), "tau_rel_error": stats([r["tau_rel_error"] for r in rr]),
                                                   "tau_eff_rel_error": stats([r["tau_eff_rel_error"] for r in rr]),
                                                   "r2": stats([r["r2"] for r in rr])}
    for r in rows:
        if r["kind"] == "profile":
            S["profile"][r["truth"]] = r["profile"]
    return S


def pct(x):
    return f"{100 * x:+.0f} %"


def md(rep) -> str:
    S = rep["summary"]
    L = ["# #87 wheel time constant (tau, tau_eff): identifiability in simulation", "",
         "SYNTHETIC: simulator logs with known truth, not hardware evidence. True delay 1 step, alpha fixed from 10 motor-off "
         "releases, 4 balancing logs of up to 20 s per identification (same robots, sensor model and seeds as "
         "`delay_validation.md`). tau = wheel time constant without friction (R c / K_t^2); tau_eff = tau / (1 + phi_v), the "
         "wheel's small-signal time constant including viscous friction (the effective time constant: neither the motor-only "
         "time constant tau nor the end-to-end delay, which is a separate quantity and not measured); phi_v and phi_c = viscous and Coulomb wheel "
         "friction, sat = current limit, all in the model's normalised units.", "",
         "## 1. Repeatability over 10 log sets (30-draw bootstrap per set)", "",
         "| Robot | True tau s | tau error median (min to max) | True tau_eff s | tau_eff error median (min to max) | phi_v true / estimates | "
         "phi_c true / estimates | R2 | Bootstrap CI95 contains true tau | ... contains true tau_eff | Sets with a friction or limit "
         "estimate at its bound |", "|" + "---|" * 11]
    for t, v in S["repeat"].items():
        L.append(f"| {t} | {v['true_tau']:.2f} | {pct(v['tau_rel_error']['median'])} ({pct(v['tau_rel_error']['min'])} to "
                 f"{pct(v['tau_rel_error']['max'])}) | {v['true_tau_eff']:.2f} | {pct(v['tau_eff_rel_error']['median'])} "
                 f"({pct(v['tau_eff_rel_error']['min'])} to {pct(v['tau_eff_rel_error']['max'])}) | {v['phi_v_true']:.3f} / "
                 f"{v['phi_v_est']['min']:.3f}-{v['phi_v_est']['max']:.3f} | {v['phi_c_true']:.3f} / {v['phi_c_est']['min']:.3f}-"
                 f"{v['phi_c_est']['max']:.3f} | {v['r2']['min']:.2f}-{v['r2']['max']:.2f} | {v['tau_ci_coverage']}/{v['sets']} "
                 f"| {v['tau_eff_ci_coverage']}/{v['sets']} | {v['any_friction_or_limit_at_bound']}/{v['sets']} |")
    L += ["", "Reliability rule used by scripts/p9_analyze_logs.py: " + S["rule"]["definition"] + ". The threshold and "
          "the error band below were derived from these same log sets; their independent check on new seeds and robots is "
          "`tau_rule_validation.md`.", "",
          "| Robot | Sets classed reliable | Sets with a flat tau profile | Profile SSE rise, min over x0.5 / x2 (min to max) |",
          "|---|---|---|---|"]
    for t, v in S["repeat"].items():
        L.append(f"| {t} | {v['reliable_sets']}/{v['sets']} | {v['profile_flat']}/{v['sets']} | "
                 f"{100 * v['profile_min_rise']['min']:.2f} % to {100 * v['profile_min_rise']['max']:.2f} % |")
    for k in ("reliable", "unreliable"):
        x = S["rule"][k]
        if x["tau_eff_rel_error"]:
            L.append(f"\n{k.capitalize()} fits ({x['sets']} sets): tau_eff error {pct(x['tau_eff_rel_error']['min'])} to "
                     f"{pct(x['tau_eff_rel_error']['max'])} (median {pct(x['tau_eff_rel_error']['median'])}).")
    L += ["", "## 2. Causes: one effect removed at a time (5 log sets each; baseline = the first 5 sets above)", "",
          "| Robot | Condition | tau error median (min to max) | tau_eff error median (min to max) | R2 |", "|---|---|---|---|---|"]
    for t, by in S["cause"].items():
        for v, x in by.items():
            L.append(f"| {t} | {v} | {pct(x['tau_rel_error']['median'])} ({pct(x['tau_rel_error']['min'])} to "
                     f"{pct(x['tau_rel_error']['max'])}) | {pct(x['tau_eff_rel_error']['median'])} ({pct(x['tau_eff_rel_error']['min'])} "
                     f"to {pct(x['tau_eff_rel_error']['max'])}) | {x['r2']['min']:.2f}-{x['r2']['max']:.2f} |")
    L += ["", "## 3. Profile: fit with tau held at a multiple of its true value (log set 0-3; everything else refitted)", "",
          "| Robot | " + " | ".join(f"tau x{m:g}" for m in PROFILE_MULT) + " |", "|" + "---|" * (len(PROFILE_MULT) + 1)]
    for t, prof in S["profile"].items():
        L.append(f"| {t} | " + " | ".join(f"SSE x{o['sse_rel']:.4f}, phi_v {o['phi_v']:.2f}" for o in prof) + " |")
    L += ["", "SSE relative to the best point on the profile. A ratio close to 1 over a wide range of tau means the logs "
          "cannot tell those values apart."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    if a.report_only:
        rep = json.loads(OUT.with_suffix(".json").read_text())
    else:
        J = jobs()
        if a.workers > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(a.workers) as pool:
                rows = pool.map(job, J, chunksize=1)
        else:
            rows = [job(j) for j in J]
        rep = {"synthetic": True, "n_boot": N_BOOT, "rows": rows, "summary": summarize(rows)}
        OUT.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=float))
    OUT.with_suffix(".md").write_text(md(rep))
    print(md(rep))


if __name__ == "__main__":
    main()
