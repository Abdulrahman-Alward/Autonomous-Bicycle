"""Acceptance checks for #86 (motor data) and #65 (simulator calibration).

These checks only report which success criteria the available files meet. They never create data, never fill in
missing values and never call a simulator calibrated unless every criterion is met with real, approved data.

#86: at least 10 motor runs in both directions, PWM command and wheel speed sampled at 100 Hz or faster, in a format
     the calibration pipeline can load.
#65: measured mass, centre of mass, inertias and flywheel properties with their sources; the #86 motor runs; loop
     delay and motor response time from at least 20 trials (#87); the calibrated model checked on runs not used for
     calibration, with wheel-speed MAE and RMSE next to the illustrative model.
"""
from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

import numpy as np

from .dataio import load

MIN_RUNS = 10
MIN_RATE_HZ = 100.0
RATE_TOLERANCE = 0.02            # a run counts as 100 Hz if its median sample period is at most 2 % longer than 10 ms
MIN_TIMING_TRIALS = 20
MOVING_CMD = 0.1                 # |command| above this counts as driving the wheel in that direction
MOVING_OMEGA = 2.0               # rad/s; |wheel speed| above this counts as moving
# Accepted test types for REAL bench runs. "prbs" is accepted by the file loader only for synthetic software tests.
TEST_TYPES = ("step", "ramp", "reversal", "hold", "spin_down")
MIN_HOLD_S = 1.0                 # a command held this long counts as a steady segment for the sign check

# #65 "measured mass, centre-of-mass position, inertias and flywheel properties" (rwp parameter names)
REQUIRED_MEASURED = {"m": "body mass", "h": "pivot to centre of mass", "y_c": "centre-of-mass offset",
                     "J_pivot": "body inertia about the pivot", "I_w": "flywheel inertia", "I_m": "motor rotor inertia"}
# Flywheel friction may be measured or estimated from the clamped spin-down runs (then its source is the run list).
FLYWHEEL_FRICTION = {"b_w": "flywheel viscous friction", "tau_c": "flywheel Coulomb friction"}


def _criterion(ok, detail):
    return {"met": bool(ok), "detail": detail}


def describe_run(ds) -> dict:
    """Sample rate, directions driven and sign agreement of one loaded motor run."""
    row = {"file": ds.path.name, "run_id": ds.meta.get("run_id"), "test_type": ds.meta.get("test_type"),
           "valid": ds.ok, "errors": list(ds.errors), "synthetic": ds.synthetic,
           "body_clamped": ds.meta.get("body_clamped") is True}
    if ds.ok:
        empty = [k for k in ("run_id", "test_type", "source", "date", "clock", "driver", "motor", "supply_V",
                             "sample_rate_hz") if ds.meta.get(k) in ("", None)]
        if empty:
            row["errors"].append(f"metadata values empty: {empty}")
        tt = ds.meta.get("test_type")
        if tt not in (None, "") and tt not in TEST_TYPES and not (ds.synthetic and tt == "prbs"):
            row["errors"].append(f"test_type {ds.meta['test_type']!r} is not one of {TEST_TYPES}")
        if ds.meta.get("driver_zero_duty") not in ("brake", "coast"):
            row["errors"].append("driver_zero_duty must be 'brake' or 'coast'")
        if "t" not in ds or ds["t"].size < 2:
            row["errors"].append("fewer than 2 samples")
        row["valid"] = not row["errors"]
    if not row["valid"]:
        return row
    t, u, w = ds["t"], ds["cmd"], ds["omega"]
    dt = float(np.median(np.diff(t)))
    row.update(samples=int(t.size), duration_s=float(t[-1] - t[0]), rate_hz=1.0 / dt if dt > 0 else math.nan,
               max_gap_s=float(np.max(np.diff(t))), meta_rate_hz=ds.meta.get("sample_rate_hz"))
    try:
        stated = float(ds.meta["sample_rate_hz"])
        if abs(stated - row["rate_hz"]) > 0.05 * stated:
            row["warnings"] = [f"metadata says {stated:g} Hz, timestamps give {row['rate_hz']:.1f} Hz"]
    except (TypeError, ValueError):
        row["errors"].append("sample_rate_hz is not a number")
        row["valid"] = False
    row["positive"] = bool(np.any((u > MOVING_CMD) & (w > MOVING_OMEGA)))
    row["negative"] = bool(np.any((u < -MOVING_CMD) & (w < -MOVING_OMEGA)))
    row.update(sign_check(t, u, w))
    return row


def sign_check(t, u, w) -> dict:
    """Does a positive command give a positive wheel speed? Uses the end of every command held for at least
    MIN_HOLD_S (the wheel has settled there); a run without such holds (for example a slow ramp) uses the sign of
    the correlation between command and wheel speed. Returns sign_ok = None when the run drives nothing."""
    cuts = np.r_[0, np.nonzero(np.abs(np.diff(u)) > 1e-9)[0] + 1, u.size]
    agree = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if t[b - 1] - t[a] >= MIN_HOLD_S and abs(u[a]) > MOVING_CMD:
            ws = float(np.mean(w[a + int(0.7 * (b - a)):b]))
            if abs(ws) > MOVING_OMEGA:
                agree.append(np.sign(ws) == np.sign(u[a]))
    if agree:
        return {"sign_method": f"{len(agree)} held segments", "sign_ok": bool(np.mean(agree) > 0.5)}
    driven = np.abs(u) > MOVING_CMD
    if driven.sum() > 10 and np.std(u[driven]) > 0 and np.std(w[driven]) > 0:
        c = float(np.corrcoef(u[driven], w[driven])[0, 1])
        return {"sign_method": f"correlation {c:.2f}", "sign_ok": bool(c > 0)}
    return {"sign_method": "no driven segment", "sign_ok": None}


def check_motor_runs(paths) -> dict:
    """#86 success criteria for a list of motor_run files."""
    rows = [describe_run(load(p, "motor_run")) for p in sorted(map(Path, paths))]
    valid = [r for r in rows if r["valid"]]
    ids = [r["run_id"] for r in valid]
    pos = [r["run_id"] for r in valid if r.get("positive")]
    neg = [r["run_id"] for r in valid if r.get("negative")]
    slow = [r["run_id"] for r in valid if not r.get("rate_hz", 0) >= MIN_RATE_HZ / (1 + RATE_TOLERANCE)]
    flipped = [r["run_id"] for r in valid if r.get("sign_ok") is False]
    unclamped = [r["run_id"] for r in valid if not r["body_clamped"]]
    synthetic = [r["run_id"] for r in valid if r["synthetic"]]
    crit = {
        "files_valid": _criterion(rows and len(valid) == len(rows),
                                  f"{len(valid)} of {len(rows)} files load without errors"),
        "unique_run_ids": _criterion(len(set(ids)) == len(ids), "every run has its own run_id"),
        "at_least_10_runs": _criterion(len(valid) >= MIN_RUNS, f"{len(valid)} valid runs (need {MIN_RUNS})"),
        "both_directions": _criterion(pos and neg, f"{len(pos)} runs drive the wheel forward, {len(neg)} backward"),
        "sampled_100_hz": _criterion(valid and not slow, "every run at 100 Hz or faster"
                                     + (f"; too slow: {slow}" if slow else "")),
        "sign_convention": _criterion(not flipped, "positive command gives positive wheel speed"
                                      + (f"; opposite sign in: {flipped}" if flipped else "")),
        "body_clamped": _criterion(valid and not unclamped, "metadata body_clamped = true"
                                   + (f"; missing in: {unclamped}" if unclamped else "")),
        "real_data": _criterion(valid and not synthetic, "synthetic = false in every metadata file"
                                + (f"; synthetic: {len(synthetic)} runs" if synthetic else "")),
    }
    return {"issue": "#86", "runs": rows, "criteria": crit, "pass_86": all(c["met"] for c in crit.values()),
            "note": "Synthetic files can test this check but never satisfy #86." if synthetic else ""}


def _manifest(path):
    p = Path(path)
    return p.parent, tomllib.loads(p.read_text())["calibration"]


def check_65(manifest_path, report=None) -> dict:
    """#65 success criteria from a calibration manifest and, if available, the pipeline report (dict, or the
    folder written by `hwprep.py calibrate`)."""
    from .calibration import load_measured
    from .timing import trials_report
    base, man = _manifest(manifest_path)
    crit, details = {}, {}

    measured, m_err = {}, []
    if man.get("measured_params"):
        measured, m_err, _ = load_measured(base / man["measured_params"])
    missing = [f"{k} ({d})" for k, d in REQUIRED_MEASURED.items() if k not in measured]
    friction = [f"{k} ({d})" for k, d in FLYWHEEL_FRICTION.items() if k not in measured]
    crit["measured_parameters"] = _criterion(not m_err and not missing,
                                             "mass, centre of mass, inertias and flywheel inertia with method and source"
                                             + (f"; errors: {m_err}" if m_err else "")
                                             + (f"; missing: {missing}" if missing else ""))
    details["flywheel_friction_from_runs"] = friction

    files = sorted({p for g in man.get("motor_runs", []) for p in base.glob(g)})
    runs = check_motor_runs(files) if files else None
    crit["motor_runs_86"] = _criterion(runs and runs["pass_86"], "#86 criteria met" if runs and runs["pass_86"] else
                                       ("no motor runs found" if not runs else
                                        "not met: " + ", ".join(k for k, c in runs["criteria"].items() if not c["met"])))
    details["motor_runs"] = runs

    tpath = base / man["timing_trials"] if man.get("timing_trials") else None
    if tpath and tpath.exists():
        ds = load(tpath, "timing_trials")
        if ds.ok:
            t = trials_report(ds, MIN_TIMING_TRIALS)
            has_response = "command_to_response" in t
            crit["timing_87"] = _criterion(t["pass_87"] and has_response and not ds.synthetic,
                                           f"{t['trials']} trials (need {MIN_TIMING_TRIALS}); "
                                           f"motor response time {'logged' if has_response else 'NOT logged (t_response)'}; "
                                           f"{'synthetic' if ds.synthetic else 'real'} data")
            details["timing"] = t
        else:
            crit["timing_87"] = _criterion(False, f"invalid timing file: {ds.errors}")
    else:
        crit["timing_87"] = _criterion(False, "no timing_trials file in the manifest")

    if isinstance(report, (str, Path)):
        rp = Path(report) / "report.json"
        report = json.loads(rp.read_text()) if rp.exists() else None
    if report:
        v = report["validation_errors"]
        real = not report["synthetic_inputs"] and report["approved"]
        crit["validated_on_unseen_runs"] = _criterion(
            real and "illustrative" in v and "candidate" in v,
            f"wheel-speed RMSE on validation runs: illustrative {v['illustrative']['omega_rmse']:.3g}, "
            f"candidate {v['candidate']['omega_rmse']:.3g} rad/s"
            + ("" if real else " (synthetic or unapproved inputs: software test only)"))
    else:
        crit["validated_on_unseen_runs"] = _criterion(False, "calibration not run yet")
    ok = all(c["met"] for c in crit.values())
    return {"issue": "#65", "criteria": crit, "details": details, "pass_65": ok,
            "status": "calibrated (all #65 criteria met with real, approved data)" if ok else
                      "NOT calibrated: the simulator still uses the illustrative parameters"}


def summary_lines(result) -> list:
    """Plain-text criterion table for the CLI and reports."""
    L = [f"{result['issue']}: {'all criteria met' if result.get('pass_86', result.get('pass_65')) else 'not complete'}"]
    for k, c in result["criteria"].items():
        L.append(f"  [{'met' if c['met'] else 'NOT met'}] {k}: {c['detail']}")
    return L
