"""Balancing-trial analysis for #90-#92 (controller comparison), from BALANCE_LOG files.

#73 (Yousef) owns the primary balance-test analysis; this module computes the same target independently as a
CROSS-CHECK and adds the controller-side metrics (saturation, energy, command reversals) and the per-controller
comparison #92 asks for. Target (#67, #73, #92): lean within +-5 deg for at least 5 CONTINUOUS seconds.

The provisional chatter rule is evaluated offline as a DIAGNOSTIC only: it failed its #80 false-trip criterion and is
not a validated safety stop. Nothing here runs a trial: logs come from the approved #89 procedure.
"""
from __future__ import annotations

import math

import numpy as np

from . import UNVALIDATED_SAFETY
from .dataio import Dataset

DEG = math.pi / 180


def longest_in_band(t, theta_deg, band_deg, max_gap_s) -> tuple:
    """(longest continuous seconds within +-band, start time). Continuity breaks when the lean leaves the band, a
    sample is missing (interval > max_gap_s) or not finite."""
    ok = np.isfinite(theta_deg) & (np.abs(theta_deg) <= band_deg)
    best, best_start, start = 0.0, math.nan, None
    for k in range(t.size):
        if ok[k] and start is not None and t[k] - t[k - 1] > max_gap_s:
            start = None                                       # a logging gap: we cannot claim the lean stayed in
        if ok[k]:
            if start is None:
                start = k
            dur = t[k] - t[start]
            if dur > best:
                best, best_start = dur, t[start]
        else:
            start = None
    return float(best), float(best_start)


def trial_metrics(ds: Dataset, cfg: dict) -> dict:
    from rwrl.compare import provisional_chatter_trip_time
    b = cfg["balance"]
    t, th = ds["t"], ds["theta"] / DEG
    period = float(np.median(np.diff(t)))
    limit = float(ds.meta.get("command_limit", cfg["command"]["limit"]))
    longest, start = longest_in_band(t, th, b["band_deg"], b["max_gap_periods"] * period)
    u = ds["cmd"]
    fin = np.isfinite(u)
    m = {"trial_id": ds.meta.get("trial_id"), "controller": ds.meta.get("controller"), "outcome": ds.meta.get("outcome"),
         "safety_checks_confirmed": ds.meta.get("safety_checks_confirmed") is True,
         "session_order": ds.meta.get("session_order"), "synthetic": ds.synthetic,
         "duration_s": float(t[-1] - t[0]), "longest_within_band_s": longest, "longest_start_s": start,
         "success": bool(longest >= b["target_continuous_s"] - 1e-9),
         "rms_lean_deg": float(np.sqrt(np.nanmean(th ** 2))), "max_abs_lean_deg": float(np.nanmax(np.abs(th))),
         "saturation_share": float(np.mean(np.abs(u[fin]) >= b["saturation_level"] * limit)) if fin.any() else math.nan,
         "command_limit": limit,
         "command_reversals_per_s": float(np.sum(np.diff(np.sign(u[fin & (np.abs(u) >= 0.5 * limit)])) != 0)
                                          / max(t[-1] - t[0], 1e-9))}
    if "i" in ds and "v" in ds:
        # motor terminal power = (duty x supply voltage) x motor current; net (braking returns energy, so it can be < 0)
        p = u * ds["v"] * ds["i"]
        ok = np.isfinite(p)
        m["electrical_energy_J"] = float(np.trapezoid(p[ok], t[ok])) if ok.sum() > 1 else math.nan
        m["mean_abs_current_A"] = float(np.nanmean(np.abs(ds["i"])))
        m["charge_As"] = float(np.trapezoid(np.abs(ds["i"][ok]), t[ok])) if ok.sum() > 1 else math.nan
    if "omega" in ds:
        m["final_abs_wheel_speed_rad_s"] = float(np.abs(ds["omega"][np.isfinite(ds["omega"])][-1]))
        m["max_abs_wheel_speed_rad_s"] = float(np.nanmax(np.abs(ds["omega"])))
    trip = provisional_chatter_trip_time(np.where(fin, u / limit, 0.0), period)
    m["chatter_diagnostic_trip_s"] = trip if trip is not None else math.nan
    m["chatter_diagnostic_note"] = "diagnostic only (unvalidated)"
    return m


def compare(trials: list, cfg: dict) -> dict:
    """#92: per controller, how many trials met the target, with a 95 % Wilson interval; protocol checks."""
    from rwrl.evaluate import wilson
    b = cfg["balance"]
    excluded = [x["trial_id"] for x in trials if not x["safety_checks_confirmed"]]
    use = [x for x in trials if x["safety_checks_confirmed"]]
    out = {"target": f"|lean| <= {b['band_deg']:g} deg for >= {b['target_continuous_s']:g} continuous s",
           "excluded_no_safety_confirmation": excluded, "controllers": {}}
    for c in sorted({x["controller"] for x in use}):
        rows = [x for x in use if x["controller"] == c]
        k = sum(x["success"] for x in rows)
        out["controllers"][c] = {
            "trials": len(rows), "successes": k, "success_ci95": list(wilson(k, len(rows))),
            "enough_trials": len(rows) >= b["min_trials_per_controller"],
            "median_longest_s": float(np.median([x["longest_within_band_s"] for x in rows])),
            "median_rms_lean_deg": float(np.median([x["rms_lean_deg"] for x in rows])),
            "median_saturation_share": float(np.nanmedian([x["saturation_share"] for x in rows])),
            "median_energy_J": float(np.nanmedian([x.get("electrical_energy_J", math.nan) for x in rows])),
            "chatter_diagnostic_trips": int(sum(math.isfinite(x["chatter_diagnostic_trip_s"]) for x in rows)),
            "trial_ids": [x["trial_id"] for x in rows]}
    base = [x["session_order"] for x in use if not str(x["controller"]).startswith(("ppo", "v1", "v2"))]
    ppo = [x["session_order"] for x in use if str(x["controller"]).startswith(("ppo", "v1", "v2"))]
    out["baseline_first"] = (None if not ppo else bool(base and None not in base + ppo and max(base) < min(ppo)))
    out["synthetic"] = any(x["synthetic"] for x in trials)
    out["safety_note"] = UNVALIDATED_SAFETY
    return out


def cross_check_73(trials: list, reported: dict, tol_s=0.05) -> dict:
    """Compare our longest-continuous time with the value #73 reports for the same trial (trial_id -> seconds)."""
    rows = []
    for x in trials:
        if x["trial_id"] in reported:
            d = x["longest_within_band_s"] - float(reported[x["trial_id"]])
            rows.append({"trial_id": x["trial_id"], "ours_s": x["longest_within_band_s"],
                         "reported_73_s": float(reported[x["trial_id"]]), "difference_s": d, "agree": abs(d) <= tol_s})
    return {"rows": rows, "all_agree": all(r["agree"] for r in rows), "missing_in_73": [x["trial_id"] for x in trials
                                                                                        if x["trial_id"] not in reported]}


def report_md(comp: dict, trials: list) -> str:
    L = ["# Balancing trials report (#90, #91, #92)", ""]
    if comp["synthetic"]:
        L += ["**SYNTHETIC TEST DATA - NOT A HARDWARE RESULT**", ""]
    L += [f"Target: {comp['target']}. Primary analysis: #73; this report is the controller-side comparison and "
          "cross-check.", f"Baseline tested before PPO: {comp['baseline_first']}.",
          f"Trials excluded because the safety checks were not confirmed: {comp['excluded_no_safety_confirmation'] or 'none'}.",
          "", "| Controller | Trials | Met the target | 95 % interval | Enough trials (>= 5) | Median longest (s) | "
              "Median RMS lean (deg) | Median saturated share | Median energy (J) | Chatter diagnostic trips |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c, s in comp["controllers"].items():
        L.append(f"| {c} | {s['trials']} | {s['successes']} | {s['success_ci95'][0]:.2f}-{s['success_ci95'][1]:.2f} | "
                 f"{s['enough_trials']} | {s['median_longest_s']:.2f} | {s['median_rms_lean_deg']:.2f} | "
                 f"{s['median_saturation_share']:.3f} | {s['median_energy_J']:.1f} | {s['chatter_diagnostic_trips']} |")
    L += ["", "| Trial | Controller | Outcome (team label) | Longest within band (s) | Met | Max lean (deg) | Duration (s) |",
          "|---|---|---|---|---|---|---|"]
    for x in trials:
        L.append(f"| {x['trial_id']} | {x['controller']} | {x['outcome']} | {x['longest_within_band_s']:.2f} | "
                 f"{x['success']} | {x['max_abs_lean_deg']:.1f} | {x['duration_s']:.1f} |")
    L += ["", comp["safety_note"], ""]
    return "\n".join(L) + "\n"
