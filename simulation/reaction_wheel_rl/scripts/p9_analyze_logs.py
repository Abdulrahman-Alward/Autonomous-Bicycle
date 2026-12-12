"""Analyse P9 hardware logs exactly as the Raspberry Pi wrote them (no editing, no resampling).

    python scripts/p9_analyze_logs.py --dir LOGDIR [--manifest p9/evidence/physical/hardware_runs_2026-12-10.toml]
                                      [--out OUTDIR] [--no-identify]

LOGDIR may hold rl_*.csv (p9_rl_run.py), balance_*.csv (p9_balance.py), trial_*.csv (p9_learn.py sessions) and
release_*.csv (p9_learn.py release, motor off). Writes to OUTDIR (default LOGDIR/analysis):
  run_summary.{json,md}     timing, 5 s target, saturation, wheel-speed estimate (w_hat) wind-up, balance point,
                            cross-check of every value the console transcript reported against the file
  balance_log/              each complete run converted to the hwprep balance_log v0 contract, plus the #92 metrics
                            computed by hwprep.balance (trials stay EXCLUDED from #92 counts: no #89 sign-off exists
                            for the 2026-12-10 runs, and the converter never asserts one)
  sysid.{json,md}           identification (only with >= 3 s of balancing data; alpha from releases when present),
                            every value labelled IDENTIFIED / CAD-ESTIMATE, plus the accuracy validated in simulation
Nothing is written into the parameter files: proposing an update is a separate, reviewed step.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))

from p9 import logs as L, sysid  # noqa: E402

DEFAULT_MANIFEST = RL / "p9/evidence/physical/hardware_runs_2026-12-10.toml"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-identify", action="store_true")
    ap.add_argument("--n-boot", type=int, default=100)
    a = ap.parse_args(argv)
    out = Path(a.out or Path(a.dir) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    runs = L.load_dir(a.dir, a.manifest if a.manifest and Path(a.manifest).exists() else None)
    if not runs:
        raise SystemExit(f"no rl_/balance_/trial_/release_ CSV files in {a.dir}")
    man = L.load_manifest(a.manifest) if a.manifest and Path(a.manifest).exists() else {}
    summaries = []
    for lg in runs:
        if lg.fmt == "unreadable":
            summaries.append({"log": lg.name, "format": "unreadable", "issues": lg.issues})
            continue
        if lg.fmt == "release":
            summaries.append({"log": lg.name, "format": "release", "rows": int(lg.t.size), "issues": lg.issues,
                              "motor_off": bool(np.all(lg.u == 0)), "sha256": lg.sha256[:16]})
            continue
        summaries.append(sysid.run_summary(lg))
    missing = sorted(k for k, m in man.items() if "excerpt_of" not in m and k not in {lg.name for lg in runs})
    rep = {"directory": str(Path(a.dir).resolve()), "manifest": a.manifest, "runs": summaries,
           "manifest_logs_not_found": missing}
    # hwprep balance_log conversion + #92 metrics (complete balancing runs only)
    full = [lg for lg in runs if lg.fmt in ("rl_demo", "rl_autotrim", "pd", "learn_trial") and not lg.excerpt
            and lg.t.size > 10]
    if full:
        import tomllib as _t
        from hwprep import balance, dataio
        cfg = _t.load(open(RL / "configs/hwprep_v0.toml", "rb"))
        trials = []
        for lg in full:
            path = L.to_balance_log(lg, out / "balance_log" / (Path(lg.name).stem + ".csv"))
            trials.append(balance.trial_metrics(dataio.load(path, "balance_log"), cfg))
        comp = balance.compare(trials, cfg)
        (out / "balance_log" / "report_92.md").write_text(balance.report_md(comp, trials))
        rep["hwprep_92"] = {"trials": trials, "comparison": comp}
    # identification
    if not a.no_identify:
        rep["sysid"] = identify_all(runs, out, a.n_boot)
    (out / "run_summary.json").write_text(json.dumps(rep, indent=1, default=_js))
    (out / "run_summary.md").write_text(summary_md(rep))
    print((out / "run_summary.md").read_text())
    print(f"written to {out}")


def identify_all(runs, out, n_boot):
    res = {}
    rel = [lg for lg in runs if lg.fmt == "release" and lg.t.size > 10]
    bal = [lg for lg in runs if lg.fmt in ("rl_demo", "rl_autotrim", "learn_trial") and not lg.excerpt
           and lg.t.size >= 300]
    if rel:
        try:
            res["release"] = sysid.identify_release(rel)
        except ValueError as e:
            res["release"] = {"error": str(e)}
    if not bal:
        res["balancing"] = {"skipped": "no complete balancing log with >= 3 s at 100 Hz (excerpts are not usable)"}
    else:
        af = res.get("release", {}).get("estimate", {}).get("alpha")
        try:
            r = sysid.identify(bal, n_boot=n_boot, alpha_fixed=af)
            r.pop("boot_raw", None)
            res["balancing"] = {k: v for k, v in r.items() if k != "boot"}
            res["physical"] = sysid.physical(r)
            if af is None:
                res["balancing"]["warning_alpha"] = ("alpha NOT fixed by motor-off releases: in the simulation check "
                                                     "alpha and tau were then off by up to ~100 % - do not use them")
            import rwrl._rwp  # noqa: F401
            import rwp
            orig = sysid.model_from_params(rwp.load(RL.parent / "reaction_wheel_prototype/params/p9_estimate_v0.toml"))
            res["prediction_check_88"] = sysid.compare_models(bal, orig, alpha_fixed=af)
        except ValueError as e:
            res["balancing"] = {"error": str(e)}
    val = RL / "p9/evidence/simulation/sysid_validation.json"
    if val.exists():
        res["validated_accuracy_in_simulation"] = json.loads(val.read_text())["summary"]
    (out / "sysid.json").write_text(json.dumps(res, indent=1, default=_js))
    return res


def _js(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _f(x, fmt="{:.2f}"):
    try:
        return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else fmt.format(x)
    except (TypeError, ValueError):
        return str(x)


def summary_md(rep):
    Lines = ["# P9 hardware log analysis", "", f"Directory: `{rep['directory']}`", ""]
    if rep["manifest_logs_not_found"]:
        Lines += [f"Logs named in the run manifest but NOT found: {', '.join(rep['manifest_logs_not_found'])}", ""]
    Lines += ["| Log | Format | Rows | Duration s (reported) | End (reported / inferred) | Longest in +-5 deg s | Max lean deg | "
              "Saturated share | Longest saturated s | w_hat at end | Loop ms mean / max | Issues |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["runs"]:
        if r.get("format") in ("unreadable", "release"):
            Lines.append(f"| {r['log']} | {r['format']} | {r.get('rows', '-')} | | | | | | | | | {'; '.join(r.get('issues', []))} |")
            continue
        lp = r.get("loop_ms", {})
        dur = f"{_f(r['duration_s'])} ({_f(r.get('reported_seconds'), '{}')})"
        if r.get("duration_matches_report") is False:
            dur += " MISMATCH"
        Lines.append(f"| {r['log']}{' (excerpt)' if r['excerpt'] else ''} | {r['format']} | {r['rows']} | {dur} | "
                     f"{r.get('reported_end') or '-'} / {r['end_inferred']} | {_f(r['longest_within_5deg_s'])} | "
                     f"{_f(r['max_abs_lean_deg'], '{:.1f}')} | {_f(r['sat_share'])} | {_f(r['longest_saturated_s'])} | "
                     f"{_f(r['w_hat_final'])} | {_f(lp.get('mean'), '{:.1f}')} / {_f(lp.get('max'), '{:.1f}')} | "
                     f"{'; '.join(r['issues']) or '-'} |")
    Lines += ["", "Excerpts are every-50th-row or last-rows extracts from a chat; durations, saturation and w_hat from them "
              "are indicative only (w_hat needs every sample).", ""]
    bp = [r for r in rep["runs"] if isinstance(r.get("balance_point"), dict) and r["balance_point"].get("theta_e_deg") is not None]
    if bp:
        Lines += ["## Balance point relative to the operator's zero (model-free regression, IDENTIFIED)", "",
                  "| Log | Balance point deg | CI95 | Windows |", "|---|---|---|---|"]
        for r in bp:
            b = r["balance_point"]
            Lines.append(f"| {r['log']} | {b['theta_e_deg']:+.2f} | {b['ci95'][0]:+.2f} to {b['ci95'][1]:+.2f} | {b['windows']} |")
        Lines.append("")
    if "hwprep_92" in rep:
        c = rep["hwprep_92"]["comparison"]
        Lines += ["## hwprep balance_log / #92 metrics", "",
                  f"Converted {len(rep['hwprep_92']['trials'])} runs to balance_log v0. Excluded from #92 counts (no #89 "
                  f"safety confirmation recorded): {', '.join(c['excluded_no_safety_confirmation']) or 'none'}.",
                  "See balance_log/report_92.md.", ""]
    s = rep.get("sysid")
    if s:
        Lines += ["## System identification", ""]
        if "release" in s and "estimate" in s["release"]:
            e, ci = s["release"]["estimate"], s["release"]["ci95"]
            Lines.append(f"Motor-off releases ({s['release']['releases']}): alpha = {e['alpha']:.1f} 1/s^2 "
                         f"(CI95 {ci['alpha'][0]:.1f}-{ci['alpha'][1]:.1f}), balance point {e['theta_e_deg']:+.2f} deg. IDENTIFIED.")
        b = s.get("balancing", {})
        if "estimate" in b:
            e, ci = b["estimate"], b["ci95"]
            Lines += ["", f"Balancing logs ({b['samples']} samples, R2 {b['r2']:.2f}, excitation {b['excitation_share']:.2f}, "
                      f"alpha {'fixed from releases' if b.get('alpha_fixed') else 'FREE - unreliable'}):", "",
                      "| Quantity | Estimate | Bootstrap CI95 | Basis |", "|---|---|---|---|"]
            for k in ("alpha", "beta", "tau", "sat", "phi_c", "phi_v", "theta_e_deg", "c_p"):
                if k == "alpha" and b.get("alpha_fixed"):
                    Lines.append(f"| alpha | {e[k]:.4g} | fixed | IDENTIFIED (motor-off releases) |")
                    continue
                basis = {"c_p": "NOT IDENTIFIABLE (absorbs sensor lag)", "phi_c": "POORLY IDENTIFIABLE (~2x)",
                         "phi_v": "POORLY IDENTIFIABLE"}.get(k, "IDENTIFIED")
                Lines.append(f"| {k} | {e[k]:.4g} | {ci[k][0]:.4g} - {ci[k][1]:.4g} | {basis} |")
            Lines.append(f"| delay steps | {e['d']} | profile {b['delay_profile_rel_sse']} | IDENTIFIED |")
            for w in (b.get("warning"), b.get("warning_alpha")):
                if w:
                    Lines.append(f"\nWARNING: {w}")
            ph = s.get("physical", {})
            if ph:
                Lines += ["", "| Physical | Median | CI95 | Unit | Basis |", "|---|---|---|---|---|"]
                for k in ("J_pivot_a", "J_B", "K_t", "R", "omega_nl", "I_max", "b_w", "tau_c", "b_p"):
                    v = ph[k]
                    Lines.append(f"| {k} | {v['median']:.4g} | {v['ci95'][0]:.4g} - {v['ci95'][1]:.4g} | {v['unit']} | {v['basis']} |")
                Lines.append("\nNot identifiable from these logs: " + "; ".join(ph["not_identifiable_from_these_logs"]))
        else:
            Lines.append(f"Balancing identification: {b.get('skipped') or b.get('error')}")
        pc = s.get("prediction_check_88")
        if pc and "mean" in pc:
            Lines += ["", f"### Prediction check (#88): lean {pc['horizon_s']:.1f} s ahead on held-out logs (leave one log out)", "",
                      "| Held-out log | Original (CAD estimate) MAE / RMSE deg | Identified MAE / RMSE deg | Samples |",
                      "|---|---|---|---|"]
            for r in pc["per_log"]:
                Lines.append(f"| {r['held_out']} | {r['original']['mae_deg']:.3f} / {r['original']['rmse_deg']:.3f} | "
                             f"{r['identified']['mae_deg']:.3f} / {r['identified']['rmse_deg']:.3f} | {r['identified']['n']} |")
            Lines.append(f"| mean | {pc['mean']['original']['mae_deg']:.3f} / {pc['mean']['original']['rmse_deg']:.3f} | "
                         f"{pc['mean']['identified']['mae_deg']:.3f} / {pc['mean']['identified']['rmse_deg']:.3f} | |")
            Lines.append("\nOriginal = p9_estimate_v0.toml (CAD/catalogue ESTIMATES, balance point at the operator's zero). "
                         "Identified = fitted to the other logs (IDENTIFIED). Neither is a measured parameter set.")
        elif pc:
            Lines.append(f"\nPrediction check (#88): {pc.get('skipped')}")
        if "validated_accuracy_in_simulation" in s:
            Lines += ["", "Accuracy of this method in simulation (worst case over 4 truths): see "
                      "p9/evidence/simulation/sysid_validation.md. Bootstrap intervals under-cover; use those bands."]
    return "\n".join(Lines) + "\n"


if __name__ == "__main__":
    main()
