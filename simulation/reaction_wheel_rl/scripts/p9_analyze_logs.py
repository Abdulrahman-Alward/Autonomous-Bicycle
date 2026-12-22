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
  run_summary timing_87     #87: software loop time per run and pooled, sample intervals, the identified command delay
                            with its simulation-validated accuracy; end-to-end delay is reported as NOT MEASURED
Provenance (#88): every log is classed SYNTHETIC / HARDWARE / UNLABELLED (p9/logs.py provenance). SYNTHETIC logs are
never analysed together with other logs (the run is refused), and a synthetic analysis is bannered on every output.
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
    ap.add_argument("--allow-unlabelled", action="store_true",
                    help="also identify from UNLABELLED logs (no sidecar, not in a run manifest); off by default (#88)")
    a = ap.parse_args(argv)
    out = Path(a.out or Path(a.dir) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    runs = L.load_dir(a.dir, a.manifest if a.manifest and Path(a.manifest).exists() else None)
    if not runs:
        raise SystemExit(f"no rl_/balance_/trial_/release_ CSV files in {a.dir}")
    man = L.load_manifest(a.manifest) if a.manifest and Path(a.manifest).exists() else {}
    prov = provenance_check(runs)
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
    rep = {"directory": str(Path(a.dir).resolve()), "manifest": a.manifest, "provenance": prov, "runs": summaries,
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
        used = [lg for lg in runs if a.allow_unlabelled or prov["per_log"][lg.name]["class"] != L.UNLABELLED]
        rep["sysid"] = identify_all(used, out, a.n_boot)
        # every identification records the evidence classes it was made from (#88 calibration provenance)
        rep["sysid"]["provenance"] = {
            "classes": sorted({prov["per_log"][lg.name]["class"] for lg in used}),
            "logs_used": sorted(lg.name for lg in used),
            "excluded_unlabelled": sorted(lg.name for lg in runs if lg not in used),
            "synthetic": prov["synthetic"],
            "label": ("SYNTHETIC - simulator logs, not hardware evidence" if prov["synthetic"] else
                      "HARDWARE logs only" if {prov["per_log"][lg.name]["class"] for lg in used} == {L.HARDWARE} else
                      "includes UNLABELLED logs - not usable for calibration")}
        # the verdict travels with the file a calibration must point at (p9/compare66.params_info checks it)
        rep["sysid"]["reliability"] = reliability_88(rep["sysid"], timing_87(runs, rep["sysid"]).get("identified_delay"))
        (out / "sysid.json").write_text(json.dumps(rep["sysid"], indent=1, default=_js))
    rep["timing_87"] = timing_87(runs, rep.get("sysid"))
    (out / "run_summary.json").write_text(json.dumps(rep, indent=1, default=_js))
    (out / "run_summary.md").write_text(summary_md(rep))
    print((out / "run_summary.md").read_text())
    print(f"written to {out}")


def provenance_check(runs) -> dict:
    """#88: refuse to mix synthetic and other logs; report the class of every log."""
    per = {lg.name: lg.meta.get("provenance", {"class": L.UNLABELLED, "basis": "not loaded by load_dir"}) for lg in runs}
    classes = sorted({v["class"] for v in per.values()})
    if L.SYNTHETIC in classes and len(classes) > 1:
        syn = sorted(k for k, v in per.items() if v["class"] == L.SYNTHETIC)
        other = sorted(k for k, v in per.items() if v["class"] != L.SYNTHETIC)
        raise SystemExit(f"refusing to analyse SYNTHETIC logs ({', '.join(syn)}) together with non-synthetic logs "
                         f"({', '.join(other)}): put them in separate directories")
    return {"classes": classes, "synthetic": classes == [L.SYNTHETIC],
            "unlabelled": sorted(k for k, v in per.items() if v["class"] == L.UNLABELLED), "per_log": per}


def _stats_ms(x):
    x = np.asarray(x, float)
    return {"n": int(x.size), "mean": float(x.mean()), "p50": float(np.percentile(x, 50)), "p99": float(np.percentile(x, 99)),
            "max": float(x.max())}


LOOP_DEFINITION = {"rl_demo": "IMU read start to motor command written (p9_rl_run.py)",
                   "rl_autotrim": "IMU read start to motor command written (p9_rl_run.py)",
                   "learn_trial": "IMU read start to command written and reward computed (p9_learn.py, p9_trials.py)",
                   "release": "IMU read only, motor off (p9_learn.py release)",
                   "pd": "not logged by p9_balance.py"}


def timing_87(runs, sysid_res=None) -> dict:
    """#87, three quantities kept apart: software loop time (measured, from the logs), the command delay as seen in the
    lean response (identified, with its accuracy from simulation), and the end-to-end delay (not measured here)."""
    per, pool, intervals = [], [], []
    for lg in runs:
        if lg.fmt in ("unreadable",) or lg.t.size < 2:
            continue
        d = np.diff(lg.t) * 1e3
        row = {"log": lg.name, "format": lg.fmt, "excerpt": lg.excerpt, "loop_definition": LOOP_DEFINITION.get(lg.fmt, "?"),
               "sample_interval_ms": None if lg.excerpt else _stats_ms(d)}
        if lg.loop_s is not None and lg.loop_s.size:
            ls = lg.loop_s * 1e3
            row["loop_ms"] = _stats_ms(ls)
            row["loop_over_10ms"] = int(np.sum(ls > 10.0))
            if not lg.excerpt and lg.fmt in ("rl_demo", "rl_autotrim", "learn_trial"):
                pool.append(ls)
                intervals.append(d)
        per.append(row)
    out = {"software_loop": {"per_log": per, "basis": "MEASURED: timed by the Pi scripts around the loop body"},
           "end_to_end": {"status": "NOT MEASURED", "why": "the logs time the software loop only; the time from a real "
                          "lean change to the wheel torque responding needs an external reference (#87 timing trials)"}}
    if pool:
        allp = np.concatenate(pool)
        out["software_loop"]["pooled_complete_powered_logs"] = dict(_stats_ms(allp), logs=len(pool),
                                                                    over_10ms=int(np.sum(allp > 10.0)))
        out["software_loop"]["pooled_sample_interval_ms"] = _stats_ms(np.concatenate(intervals))
    else:
        out["software_loop"]["pooled_complete_powered_logs"] = None
        out["software_loop"]["note"] = ("no complete powered log with loop_ms: excerpts only, so the full maximum is unknown"
                                        if any(r["excerpt"] for r in per) else "no powered log with loop_ms")
    b = (sysid_res or {}).get("balancing", {})
    if "estimate" in b:
        prof = b["delay_profile_rel_sse"]
        d = int(b["estimate"]["d"])
        runner = sorted(v for k, v in prof.items() if int(k) != d)[0] if len(prof) > 1 else None
        prof_t = b.get("tau_profile") or {}
        why = []
        if not b.get("alpha_fixed"):
            why.append("alpha not fixed by motor-off releases")
        if b["r2"] < TAU_R2_OK:
            why.append(f"fit R2 {b['r2']:.2f} < {TAU_R2_OK}")
        if prof_t.get("flat", True):
            why.append("tau profile is flat: the fit is as good at half and at twice the estimate" if prof_t else
                       "tau profile not computed")
        out["identified_delay"] = {"steps": d, "ms": 10.0 * d, "runner_up_sse_ratio": runner,
                                   "at_grid_edge": d == max(sysid.DELAYS), "basis": "IDENTIFIED from the balancing logs",
                                   "tau_motor_response_s": b["estimate"]["tau"], "fit_r2": b["r2"],
                                   "tau_eff_s": b["estimate"].get("tau_eff"), "tau_eff_bootstrap_ci95": b["ci95"].get("tau_eff"),
                                   "tau_profile": prof_t, "tau_reliable": not why, "tau_unreliable_because": why,
                                   "alpha_fixed_from_releases": bool(b.get("alpha_fixed"))}
        tv = RL / "p9/evidence/simulation/tau_identifiability.json"
        if tv.exists() and out["identified_delay"]["tau_eff_s"]:
            rule = json.loads(tv.read_text()).get("summary", {}).get("rule") or {}
            band = (rule.get("reliable" if not why else "unreliable") or {}).get("tau_eff_rel_error")
            if band:
                x = out["identified_delay"]["tau_eff_s"]
                out["identified_delay"]["tau_eff_validated_interval_s"] = [x / (1.0 + band["max"]), x / (1.0 + band["min"])]
                out["identified_delay"]["tau_eff_validated_band"] = {"rel_error_min": band["min"], "rel_error_max": band["max"],
                                                                     "file": "p9/evidence/simulation/tau_identifiability.md"}
        iv = RL / "p9/evidence/simulation/tau_rule_validation.json"
        if iv.exists() and not why:                    # how that interval did on fresh seeds and robots (independent check)
            g = json.loads(iv.read_text()).get("summary", {}).get("groups", {}).get("all") or {}
            if g.get("accepted"):
                out["identified_delay"]["tau_eff_independent_check"] = {
                    "interval_contained_truth": g["validated_interval_coverage_accepted"],
                    "accepted_error_min": g["accepted_tau_eff_error"]["min"],
                    "accepted_error_max": g["accepted_tau_eff_error"]["max"],
                    "file": "p9/evidence/simulation/tau_rule_validation.md"}
    else:
        out["identified_delay"] = {"status": "not identified", "why": b.get("skipped") or b.get("error") or "identification not run"}
    val = RL / "p9/evidence/simulation/delay_validation.json"
    if val.exists():
        v = json.loads(val.read_text())
        out["validated_in_simulation"] = {"file": "p9/evidence/simulation/delay_validation.md", "delay": v["summary"],
                                          "tau_repeatability": {k: x["tau_rel_error"] for k, x in v.get("tau_repeatability", {}).items()}}
    return out


TAU_R2_OK = 0.5     # with the profile check: rule derived in tau_identifiability.md, checked in tau_rule_validation.md
TAU_DERIVED = ("K_t", "R", "omega_nl", "I_max", "b_w", "tau_c")      # physical values computed from tau
ALPHA_DERIVED = ("J_B", "J_pivot_a")                                 # computed from alpha
NOT_IDENTIFIABLE = ("b_p",)


def reliability_88(sres, idd) -> dict:
    """Which identified physical values may be used for a calibration. Fail closed: without a balancing
    identification, or when the #87 rule rejects tau_eff, nothing derived from tau is usable; without motor-off
    releases nothing derived from alpha is; a delay at the edge of the search grid also invalidates tau. The physical
    entries concerned are marked in place ("reliable": false)."""
    phys = sres.get("physical") or {}
    if not idd:
        unrel, reasons = list(TAU_DERIVED + ALPHA_DERIVED), ["no balancing identification"]
    else:
        unrel, reasons = [], list(idd.get("tau_unreliable_because") or [])
        if not idd.get("tau_reliable"):
            unrel += TAU_DERIVED
        if not idd.get("alpha_fixed_from_releases"):
            unrel += ALPHA_DERIVED
        if idd.get("at_grid_edge"):
            unrel += [k for k in TAU_DERIVED if k not in unrel]
            reasons.append("delay estimate at the edge of the search grid (tau is then wrong as well)")
    for k, v in phys.items():
        if isinstance(v, dict) and k in unrel + list(NOT_IDENTIFIABLE):
            v["reliable"] = False
            v["basis"] = "NOT RELIABLE from these logs (" + ("; ".join(reasons) or "not identifiable") + "): " + v["basis"]
        elif isinstance(v, dict) and "median" in v:
            v["reliable"] = True
    return {"tau_eff_reliable": bool(idd and idd.get("tau_reliable")), "reasons": reasons,
            "alpha_fixed_from_releases": bool(idd and idd.get("alpha_fixed_from_releases")),
            "delay_at_grid_edge": bool(idd and idd.get("at_grid_edge")),
            "unreliable_parameters": sorted(set(unrel)), "not_identifiable_parameters": list(NOT_IDENTIFIABLE),
            "note": "identified values are never measurements; usable ones are IDENTIFIED with the accuracy stated"}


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
            res["balancing"]["tau_profile"] = sysid.tau_profile(bal, r)      # can these logs tell tau values apart?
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


def _indep(c):
    if not c:
        return ""
    n, m = c["interval_contained_truth"]
    return (f" In an independent simulation check (new seeds and robots) this interval contained the true value in {n} "
            f"of {m} accepted cases, and accepted errors ranged {100 * c['accepted_error_min']:+.0f} % to "
            f"{100 * c['accepted_error_max']:+.0f} %.")


def timing_md(t):
    Lines = ["## #87 timing (three separate quantities)", "",
             "1. Software loop time - MEASURED by the Pi scripts. Definition per format: " +
             "; ".join(f"{k}: {v}" for k, v in LOOP_DEFINITION.items()) + ".", ""]
    rows = [r for r in t["software_loop"]["per_log"] if "loop_ms" in r]
    if rows:
        Lines += ["| Log | n | mean ms | p99 ms | max ms | > 10 ms | sample interval median / max ms |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            lp, si = r["loop_ms"], r["sample_interval_ms"]
            Lines.append(f"| {r['log']}{' (excerpt)' if r['excerpt'] else ''} | {lp['n']} | {lp['mean']:.2f} | {lp['p99']:.2f} | "
                         f"{lp['max']:.2f} | {r['loop_over_10ms']} | "
                         f"{'-' if si is None else format(si['p50'], '.1f') + ' / ' + format(si['max'], '.1f')} |")
    pooled = t["software_loop"].get("pooled_complete_powered_logs")
    if pooled:
        si = t["software_loop"]["pooled_sample_interval_ms"]
        Lines += ["", f"Pooled over {pooled['logs']} complete powered logs: n {pooled['n']}, mean {pooled['mean']:.2f} ms, "
                  f"p99 {pooled['p99']:.2f} ms, max {pooled['max']:.2f} ms, {pooled['over_10ms']} loops over the 10 ms period; "
                  f"sample interval median {si['p50']:.1f} ms, max {si['max']:.1f} ms."]
    else:
        Lines += ["", f"Pooled: {t['software_loop'].get('note')}."]
    idd = t["identified_delay"]
    Lines += ["", "2. Command delay seen in the lean response - IDENTIFIED (not measured): "]
    if "steps" in idd:
        Lines[-1] += (f"{idd['steps']} control steps ({idd['ms']:.0f} ms at 100 Hz); runner-up SSE ratio "
                      f"{'-' if idd['runner_up_sse_ratio'] is None else format(idd['runner_up_sse_ratio'], '.3f')}.")
        te = idd.get("tau_eff_s")
        if te is not None:
            ci = idd.get("tau_eff_bootstrap_ci95") or [math.nan, math.nan]
            vi = idd.get("tau_eff_validated_interval_s")
            Lines.append(f"Motor response time (wheel time constant with viscous friction, tau_eff) - IDENTIFIED: {te:.3f} s; "
                         f"bootstrap CI95 {ci[0]:.3f}-{ci[1]:.3f} s (sensor noise only: in simulation it contained the truth in "
                         f"only 5-9 of 10 log sets per robot)" + (f"; interval from the error range of the simulation study "
                         f"{vi[0]:.3f}-{vi[1]:.3f} s" if vi else "") + "." + _indep(idd.get("tau_eff_independent_check")) +
                         " This is the wheel time constant including viscous friction, not the motor-only time constant "
                         "and not the end-to-end delay. The separate tau and viscous friction are not identifiable from "
                         "balancing logs and are not reported as results. SIMULATION accuracy only: no hardware reference exists.")
        if not idd["tau_reliable"]:
            Lines.append("WARNING: these logs CANNOT SUPPORT a reliable motor response time ("
                         + "; ".join(idd["tau_unreliable_because"]) + "). Report it as not determined.")
        if idd["at_grid_edge"]:
            Lines.append("WARNING: the delay is at the edge of the search grid; the true delay may be longer (in simulation a "
                         "true delay of 5 steps was reported as 4 with a very wrong tau).")
    else:
        Lines[-1] += f"{idd['status']} ({idd['why']})."
    v = t.get("validated_in_simulation")
    if v:
        Lines.append("Accuracy of the method in simulation: " + ", ".join(
            f"true delay {d}{'' if x['inside_grid'] else ' (outside the search grid)'}: {x['delay_correct']}/{x['identified']} correct"
            for d, x in v["delay"].items()) +
            ". Error of tau (not reported: it trades off with friction) over 10 log sets at delay 1: " + ", ".join(
            f"{k} {100 * x['min']:+.0f} to {100 * x['max']:+.0f} %" for k, x in v["tau_repeatability"].items()) +
            f" (see {v['file']}).")
    Lines += ["", f"3. End-to-end delay (lean change to wheel torque) - {t['end_to_end']['status']}: {t['end_to_end']['why']}.", ""]
    return Lines


def summary_md(rep):
    Lines = ["# P9 hardware log analysis", ""]
    pv = rep.get("provenance", {})
    if pv.get("synthetic"):
        Lines = ["# P9 log analysis - SYNTHETIC DATA", "", "**SYNTHETIC: every log here came from the simulator. This is a "
                 "pipeline check, NOT hardware evidence, and must not be cited as a prototype result.**", ""]
    Lines += [f"Directory: `{rep['directory']}`", ""]
    if pv:
        Lines += [f"Provenance: {', '.join(pv['classes'])}" + (f"; UNLABELLED (no sidecar, not in a run manifest): "
                                                                f"{', '.join(pv['unlabelled'])}" if pv["unlabelled"] else ""), ""]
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
            for k in ("alpha", "beta", "tau_eff", "tau", "sat", "phi_c", "phi_v", "theta_e_deg", "c_p"):
                if k == "alpha" and b.get("alpha_fixed"):
                    Lines.append(f"| alpha | {e[k]:.4g} | fixed | IDENTIFIED (motor-off releases) |")
                    continue
                basis = {"c_p": "NOT IDENTIFIABLE (absorbs sensor lag)", "phi_c": "POORLY IDENTIFIABLE (~2x)",
                         "phi_v": "NOT IDENTIFIABLE separately from tau", "tau": "NOT IDENTIFIABLE separately from phi_v",
                         "tau_eff": "IDENTIFIED if reliable (see the #87 timing section)"}.get(k, "IDENTIFIED")
                if k not in e:
                    continue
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
            Lines += ["", "Accuracy of this method in simulation (worst case over 4 truths, one log set each): see "
                      "p9/evidence/simulation/sysid_validation.md; the spread over 10 log sets is in "
                      "p9/evidence/simulation/delay_validation.md. Bootstrap intervals under-cover; use those bands."]
    if rep.get("timing_87"):
        Lines += [""] + timing_md(rep["timing_87"])
    return "\n".join(Lines) + "\n"


if __name__ == "__main__":
    main()
