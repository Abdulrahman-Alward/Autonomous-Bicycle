"""Simulator calibration preparation for #65 (#85 parameters, #86 motor data, #88 calibrate and validate).

Pipeline (scripts/hwprep.py calibrate <manifest>):
  1. validate the measured-parameter file (#85) and every motor-run file (#86) against the contracts;
  2. split runs into calibration and validation BY RUN (never by sample);
  3. describe each run (steps: dead time, rise time, steady state; deadband bracket; spin-down);
  4. estimate the motor and wheel parameters that were not measured, by least squares on the CALIBRATION runs,
     simulating the clamped bench with rwp's own motor and dynamics equations and rwrl's actuator model;
  5. predict the VALIDATION runs with the illustrative parameters and with the candidate, and report MAE and RMSE;
  6. write a CANDIDATE parameter file (every value labelled measured / datasheet / CAD / estimated / illustrative)
     into a new output folder. It never touches rwp/params/ or any frozen configuration, and a candidate is only
     called "calibrated" when the input files are real (synthetic = false) and approved.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import tomllib
from pathlib import Path

import numpy as np

from .contracts import MEASURED_STATUSES
from .dataio import Dataset, load

FIT_NAMES = ("K_t", "R", "I_w", "b_w", "tau_c", "deadband", "lag_tau")
BOUNDS = {"K_t": (1e-3, 1.0), "R": (0.05, 50.0), "I_w": (1e-6, 0.1), "b_w": (0.0, 1e-2), "tau_c": (0.0, 0.1),
          "deadband": (0.0, 0.5), "lag_tau": (0.0, 0.2)}
POSITIVE = ("m", "J_pivot", "I_w", "I_m", "N", "V_s", "K_t", "R", "I_max", "theta_max")


def illustrative():
    from rwrl._rwp import rwp
    return rwp.load("illustrative_v0.toml")


# ---------------------------------------------------------------- #85 measured parameters
def load_measured(path) -> tuple[dict, list, list]:
    """(entries with a value, errors, warnings). Empty values are 'not measured' and keep the illustrative value."""
    from rwrl._rwp import rwp
    units = rwp.params.UNITS
    doc = tomllib.loads(Path(path).read_text())
    errors, warnings, out = [], [], {}
    if doc.get("meta", {}).get("template") is True:
        warnings.append("this is the empty template (meta.template = true)")
    for k, e in doc.get("params", {}).items():
        if k not in units:
            errors.append(f"{k}: unknown parameter")
            continue
        if e.get("value", "") in ("", None):
            continue
        try:
            v = float(e["value"])
        except (TypeError, ValueError):
            errors.append(f"{k}: value {e['value']!r} is not a number")
            continue
        if e.get("unit") != units[k]:
            errors.append(f"{k}: unit {e.get('unit')!r}, expected {units[k]!r}")
        if e.get("status") not in MEASURED_STATUSES:
            errors.append(f"{k}: status {e.get('status')!r} must be one of {MEASURED_STATUSES}")
        if not e.get("method") or not e.get("source"):
            errors.append(f"{k}: method and source are required")
        if not math.isfinite(v) and not (k == "I_max" and v == math.inf):
            errors.append(f"{k}: value not finite")
        elif k in POSITIVE and v <= 0:
            errors.append(f"{k}: must be positive")
        elif v < 0 and k not in ("y_c",):
            errors.append(f"{k}: must not be negative")
        out[k] = {**e, "value": v}
    if {"m", "h", "J_pivot"} <= set(out):
        m, h, J = out["m"]["value"], out["h"]["value"], out["J_pivot"]["value"]
        if J < m * h * h:
            errors.append(f"J_pivot {J:.4g} < m h^2 = {m * h * h:.4g}: impossible (parallel-axis lower bound)")
    if "theta_max" in out and not 0 < out["theta_max"]["value"] <= 45:
        errors.append("theta_max must be in (0, 45] deg")
    return out, errors, warnings


# ---------------------------------------------------------------- #86 runs: description
def split_runs(datasets: list) -> dict:
    """Calibration / validation BY RUN: metadata 'split' wins; otherwise every third run (sorted by run_id, from
    the second) is validation. Both sets must be non-empty; a run is never in both."""
    ids = sorted(ds.meta["run_id"] for ds in datasets)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate run_id")
    split = {}
    for i, rid in enumerate(ids):
        ds = next(d for d in datasets if d.meta["run_id"] == rid)
        split[rid] = ds.meta.get("split") or ("validation" if i % 3 == 1 else "calibration")
        if split[rid] not in ("calibration", "validation"):
            raise ValueError(f"{rid}: split {split[rid]!r}")
    if set(split.values()) != {"calibration", "validation"}:
        raise ValueError("need at least one calibration and one validation run")
    return split


def step_analysis(ds: Dataset, min_step=0.01) -> list:
    """For every command step: dead time (first DETECTABLE speed change, so it includes detection latency),
    63 % rise time, steady speed and current."""
    t, u, w = ds["t"], ds["cmd"], ds["omega"]
    cur = ds["i"] if "i" in ds else None
    noise = float(np.std(np.diff(w))) / math.sqrt(2) + 1e-9
    steps = np.nonzero(np.abs(np.diff(u)) > min_step)[0] + 1
    out = []
    for j, k in enumerate(steps):
        end = steps[j + 1] if j + 1 < len(steps) else t.size
        if end - k < 20:
            continue
        w0 = float(np.mean(w[max(0, k - 5):k]))
        tail = slice(k + int(0.7 * (end - k)), end)
        wss = float(np.mean(w[tail]))
        dw = wss - w0
        moved = np.nonzero(np.abs(w[k:end] - w0) > max(4 * noise, 0.05 * abs(dw)))[0]
        r63 = np.nonzero(np.abs(w[k:end] - w0) >= 0.632 * abs(dw))[0]
        out.append({"t_s": float(t[k]), "cmd_from": float(u[k - 1]), "cmd_to": float(u[k]),
                    "dead_time_s": float(t[k + moved[0]] - t[k]) if moved.size else math.nan,
                    "rise_63_s": float(t[k + r63[0]] - t[k]) if (r63.size and abs(dw) > 4 * noise) else math.nan,
                    "omega_ss": wss, "current_ss": float(np.mean(cur[tail])) if cur is not None else math.nan})
    return out


def breakaway_bracket(datasets: list, still_rad_s=2.0) -> dict:
    """Largest |cmd| at which the wheel stayed (almost) still and smallest |cmd| at which it moved, from steady
    segments. This BREAKAWAY range combines the driver deadband and Coulomb friction; the deadband itself comes from
    the model fit."""
    still, moving = [], []
    for ds in datasets:
        for s in step_analysis(ds):
            (moving if abs(s["omega_ss"]) > still_rad_s else still).append(abs(s["cmd_to"]))
    lo = max(still) if still else 0.0
    hi = min([m for m in moving if m > lo], default=math.nan)
    return {"still_max": lo, "moving_min": hi, "estimate": (lo + hi) / 2 if math.isfinite(hi) else math.nan}


# ---------------------------------------------------------------- clamped-bench model (rwp + rwrl actuator)
def simulate_bench(p, ds: Dataset, deadband=0.0, lag_tau=0.0):
    """Wheel speed and current for the recorded command, body clamped. Uses rwp.torque / rwp.accelerations(clamped)
    and rwrl.actuator.Actuator (deadband, lag; no delay: dead time is measured separately in #87). Spin-down runs
    (power removed, driver coasting) have zero motor torque."""
    from rwrl._rwp import rwp
    from rwrl.actuator import Actuator
    t, u = ds["t"], ds["cmd"]
    coast = ds.meta.get("test_type") == "spin_down"
    vs = ds["v"] if "v" in ds else None
    dts = np.diff(t, append=t[-1] + np.median(np.diff(t)))
    act = Actuator(float(np.median(dts)))
    act.reset(delay=0, deadband=deadband, lag_tau=lag_tau)
    w = float(ds["omega"][0])
    W, I = np.empty(t.size), np.empty(t.size)
    pk = p
    for k in range(t.size):
        if vs is not None and math.isfinite(vs[k]):
            pk = p.with_(V_s=float(vs[k])) if abs(vs[k] - pk.V_s) > 1e-3 else pk
        d = act.apply(float(u[k]))
        W[k] = w
        if coast:
            I[k] = 0.0
            tq = lambda om: 0.0  # noqa: E731
        else:
            I[k] = rwp.motor_output(pk, "voltage", d, w).current
            tq = lambda om, d=d: rwp.torque(pk, "voltage", d, om)  # noqa: E731
        h = dts[k]
        f = lambda om: rwp.accelerations(pk, 0.0, 0.0, om, tq(om), clamped=True)[1]  # noqa: E731
        k1 = f(w); k2 = f(w + 0.5 * h * k1); k3 = f(w + 0.5 * h * k2); k4 = f(w + h * k3)
        w = w + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return W, I


def _apply(base, names, x):
    vals = dict(zip(names, x))
    p = base.with_(**{k: v for k, v in vals.items() if k in ("K_t", "R", "I_w", "b_w", "tau_c")})
    return p, vals.get("deadband", 0.0), vals.get("lag_tau", 0.0)


def fit_motor(base, runs: list, fit: tuple, actuator0=(0.0, 0.0), sigma_w=1.0, sigma_i=0.05) -> dict:
    """Least squares over the named parameters on the calibration runs (wheel speed, and current when logged)."""
    from scipy.optimize import least_squares
    names = tuple(n for n in FIT_NAMES if n in fit)
    x0 = np.array([getattr(base, n) if n not in ("deadband", "lag_tau") else
                   (actuator0[0] if n == "deadband" else actuator0[1]) for n in names], float)
    lo = np.array([BOUNDS[n][0] for n in names]); hi = np.array([BOUNDS[n][1] for n in names])
    x0 = np.clip(x0, lo + 1e-12, hi - 1e-12)
    scale = np.maximum(np.abs(x0), np.array([1e-4 if n in ("b_w", "tau_c") else 1e-2 for n in names]))

    def resid(x):
        p, db, lag = _apply(base, names, x)
        r = []
        for ds in runs:
            W, I = simulate_bench(p, ds, db, lag)
            r.append((W - ds["omega"]) / sigma_w)
            if "i" in ds and ds.meta.get("test_type") != "spin_down":
                ok = np.isfinite(ds["i"])
                r.append((I[ok] - ds["i"][ok]) / sigma_i)
        r = np.concatenate(r)
        return np.where(np.isfinite(r), r, 1e3)

    t0 = time.perf_counter()
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=scale, max_nfev=200 * len(names))
    J = sol.jac
    dof = max(1, sol.fun.size - len(names))
    free = np.array([not (np.isclose(v, a) or np.isclose(v, b)) for v, a, b in zip(sol.x, lo, hi)])
    se = np.full(len(names), math.nan)                         # parameters at a bound: no standard error
    if free.any():
        Jf = J[:, free]
        cov = np.linalg.pinv(Jf.T @ Jf) * (2 * sol.cost / dof)
        se[free] = np.sqrt(np.clip(np.diag(cov), 0, None))
    return {"names": names, "values": dict(zip(names, map(float, sol.x))), "std_error": dict(zip(names, map(float, se))),
            "at_bound": [n for n, v, a, b in zip(names, sol.x, lo, hi) if np.isclose(v, a) or np.isclose(v, b)],
            "success": bool(sol.success), "message": sol.message, "seconds": time.perf_counter() - t0,
            "residual_rms": float(np.sqrt(np.mean(sol.fun ** 2))),
            "not_identifiable": [n for n, v, a, b in zip(names, sol.x, lo, hi) if np.isclose(v, a) or np.isclose(v, b)],
            "identifiability_note": "A parameter at a bound is not identified by these runs (for example actuator lag "
                                    "much shorter than the wheel's mechanical time constant): use #87 timing instead."}


def errors(p, runs: list, deadband=0.0, lag_tau=0.0) -> dict:
    """MAE and RMSE of wheel speed (rad/s) and current (A) per run and pooled."""
    per, ew, ei = {}, [], []
    for ds in runs:
        W, I = simulate_bench(p, ds, deadband, lag_tau)
        e = W - ds["omega"]
        row = {"omega_mae": float(np.mean(np.abs(e))), "omega_rmse": float(np.sqrt(np.mean(e ** 2)))}
        ew.append(e)
        if "i" in ds and ds.meta.get("test_type") != "spin_down":
            ok = np.isfinite(ds["i"])
            ec = I[ok] - ds["i"][ok]
            row.update(current_mae=float(np.mean(np.abs(ec))), current_rmse=float(np.sqrt(np.mean(ec ** 2))))
            ei.append(ec)
        per[ds.meta["run_id"]] = row
    e, c = np.concatenate(ew), (np.concatenate(ei) if ei else np.array([]))
    return {"per_run": per, "omega_mae": float(np.mean(np.abs(e))), "omega_rmse": float(np.sqrt(np.mean(e ** 2))),
            "current_mae": float(np.mean(np.abs(c))) if c.size else math.nan,
            "current_rmse": float(np.sqrt(np.mean(c ** 2))) if c.size else math.nan}


# ---------------------------------------------------------------- pipeline
def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_pipeline(manifest_path, out_dir) -> dict:
    """See module docstring. Refuses an existing output folder, invalid inputs, and unapproved real data."""
    mpath = Path(manifest_path)
    man = tomllib.loads(mpath.read_text())["calibration"]
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists: every calibration writes a new folder")
    base_dir = mpath.parent
    files = sorted({p for g in man["motor_runs"] for p in base_dir.glob(g)})
    runs = [load(p, "motor_run") for p in files]
    problems = {str(ds.path.name): ds.errors for ds in runs if ds.errors}
    measured, m_err, m_warn = load_measured(base_dir / man["measured_params"]) if man.get("measured_params") else ({}, [], [])
    if problems or m_err:
        raise ValueError(f"invalid inputs: runs {problems}; measured parameters {m_err}")
    if not runs:
        raise ValueError("no motor runs matched")
    synthetic = any(ds.synthetic for ds in runs)
    if not synthetic and man.get("approved") is not True:
        raise PermissionError("real data must be approved first (set approved = true in the manifest after review)")
    if any(ds.meta.get("body_clamped") is not True for ds in runs):
        raise ValueError("every motor run must have body_clamped = true")
    split = split_runs(runs)
    cal = [ds for ds in runs if split[ds.meta["run_id"]] == "calibration"]
    val = [ds for ds in runs if split[ds.meta["run_id"]] == "validation"]

    ill = illustrative()
    base = ill.with_(**{k: (math.radians(v["value"]) if k == "theta_max" else v["value"]) for k, v in measured.items()})
    fit = tuple(n for n in man.get("fit", FIT_NAMES)
                if n not in measured or measured[n]["status"] not in ("measured", "datasheet"))
    db = breakaway_bracket(cal)
    a0 = (db["estimate"] if math.isfinite(db["estimate"]) else 0.0, 0.0)
    res = fit_motor(base, cal, fit, actuator0=a0)
    cand, c_db, c_lag = _apply(base, res["names"], [res["values"][n] for n in res["names"]])
    err_ill, err_cand = errors(ill, val), errors(cand, val, c_db, c_lag)

    status = {}
    for k in ("m", "h", "y_c", "J_pivot", "I_w", "I_m", "N", "V_s", "K_t", "R", "I_max", "b_w", "tau_c", "b_p", "theta_max"):
        if k in measured:
            status[k] = (measured[k]["status"], f"{measured[k]['method']}; {measured[k]['source']}")
        elif k in res["values"]:
            status[k] = ("estimated", f"least squares on calibration runs {sorted(d.meta['run_id'] for d in cal)}")
        else:
            status[k] = ("illustrative", "not measured: illustrative_v0 value kept")
    label = ("SYNTHETIC DEMO - NOT A CALIBRATION" if synthetic else "CANDIDATE CALIBRATION - REQUIRES REVIEW BEFORE USE")
    out.mkdir(parents=True)
    toml = _candidate_toml(cand, status, label, man.get("name", "candidate"), synthetic, c_db, c_lag, res)
    (out / "candidate_params.toml").write_text(toml)
    from rwrl._rwp import rwp
    reloaded = rwp.load(out / "candidate_params.toml")                     # must be a valid rwp parameter file
    report = {"label": label, "synthetic_inputs": synthetic, "approved": bool(man.get("approved")),
              "inputs": {str(ds.path.name): _sha(ds.path) for ds in runs},
              "split": split, "measured": {k: v["value"] for k, v in measured.items()}, "measured_warnings": m_warn,
              "fitted": res, "breakaway_bracket": db,
              "values": {k: (math.degrees(getattr(cand, k)) if k == "theta_max" else getattr(cand, k)) for k in status},
              "steps": {ds.meta["run_id"]: step_analysis(ds) for ds in runs},
              "validation_errors": {"illustrative": err_ill, "candidate": err_cand},
              "status": {k: s for k, (s, _) in status.items()}, "candidate_role": reloaded.role,
              "note": "Estimated values come from the calibration runs only; MAE/RMSE are on validation runs never "
                      "used for fitting. The candidate is not used by any simulator configuration until approved (#78)."}
    from .acceptance import check_65
    acc = check_65(mpath, report)
    report["timing_87"] = acc["details"].get("timing")
    report["acceptance_65"] = {"pass_65": acc["pass_65"], "status": acc["status"], "criteria": acc["criteria"]}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    (out / "report.md").write_text(report_md(report))
    return report


def _candidate_toml(p, status, label, name, synthetic, deadband, lag, res) -> str:
    from rwrl._rwp import rwp
    units = rwp.params.UNITS
    role = "prototype" if all(s != "illustrative" for s, _ in status.values()) and not synthetic else "prototype-illustrative"
    rwp_status = {"estimated": "calc"}                       # rwp has no 'estimated' status: calc + source says so
    L = [f"# {label}", "# Generated by hwprep.calibration. Do not edit by hand; do not copy into rwp/params/ without review.",
         "", "[meta]", f'name = "{name}"', f'role = "{role}"', f'description = "{label}"', ""]
    for k in units:
        v = getattr(p, k)
        if k == "theta_max":
            v = math.degrees(v)
        s, src = status.get(k, ("model", "model constant (illustrative_v0)"))
        if k in ("g", "eps_c"):
            s, src = "model", "model constant (illustrative_v0)"
        L += [f"[params.{k}]", f"value = {v!r}", f'unit = "{units[k]}"', f'status = "{rwp_status.get(s, s)}"',
              f'source = "{("ESTIMATED: " if s == "estimated" else "") + src.replace(chr(34), chr(39))}"', ""]
    L += ["[actuator_estimates]", f"deadband = {deadband!r}", f"lag_tau_s = {lag!r}",
          'note = "for configs/env_default.toml actuator.deadband_max / lag_tau_max; delay comes from #87 timing"', ""]
    return "\n".join(L)


def report_md(r) -> str:
    v = r["validation_errors"]
    L = [f"# Simulator calibration report (#65 / #88)", "", f"**{r['label']}**", "",
         f"Inputs: {len(r['inputs'])} motor runs; split by run: "
         f"{sum(1 for s in r['split'].values() if s == 'calibration')} calibration, "
         f"{sum(1 for s in r['split'].values() if s == 'validation')} validation.", "",
         "## Parameters", "", "| Parameter | Value | Status | Std. error |", "|---|---|---|---|"]
    ni = set(r["fitted"].get("not_identifiable", []))
    for k, s in r["status"].items():
        se = r["fitted"]["std_error"].get(k, "")
        st = "NOT IDENTIFIED (at a bound)" if k in ni else s
        L.append(f"| {k} | {r['values'][k]:.5g} | {st} | {se if se == '' else f'{se:.2g}'} |")
    for k in ("deadband", "lag_tau"):
        if k in r["fitted"]["values"]:
            st = "NOT IDENTIFIED (at a bound)" if k in ni else "estimated"
            L.append(f"| {k} (actuator) | {r['fitted']['values'][k]:.4g} | {st} | {r['fitted']['std_error'][k]:.2g} |")
    b = r["breakaway_bracket"]
    L += ["", f"Breakaway command (deadband plus Coulomb friction, from steady segments): wheel still up to "
              f"{b['still_max']:.3g}, moving from {b['moving_min']:.3g}."]
    L += ["", r["fitted"]["identifiability_note"], "", f"Fit: {r['fitted']['message']} (residual RMS {r['fitted']['residual_rms']:.3g}; parameters at a bound: "
          f"{r['fitted']['at_bound'] or 'none'}).", "",
          "## Prediction errors on the validation runs (not used for fitting)", "",
          "| Model | Wheel speed MAE (rad/s) | Wheel speed RMSE (rad/s) | Current MAE (A) | Current RMSE (A) |",
          "|---|---|---|---|---|"]
    for name, e in v.items():
        L.append(f"| {name} | {e['omega_mae']:.3g} | {e['omega_rmse']:.3g} | {e['current_mae']:.3g} | {e['current_rmse']:.3g} |")
    t = r.get("timing_87")
    if t:
        L += ["", "## Loop delay and motor response time (#87)", "",
              f"{t['trials']} trials; sensor to command: mean {t['sensor_to_command']['mean_ms']:.3g} ms, "
              f"max {t['sensor_to_command']['max_ms']:.3g} ms."]
        if "command_to_response" in t:
            c, e = t["command_to_response"], t["end_to_end"]
            L.append(f"Command to motor response: mean {c['mean_ms']:.3g} ms, max {c['max_ms']:.3g} ms. "
                     f"End to end: mean {e['mean_ms']:.3g} ms, max {e['max_ms']:.3g} ms "
                     f"(at most {t['delay_steps']['max_steps']} control steps).")
    acc = r.get("acceptance_65")
    if acc:
        L += ["", "## #65 success criteria", "", f"**{acc['status']}**", "", "| Criterion | Met | Detail |", "|---|---|---|"]
        L += [f"| {k} | {'yes' if c['met'] else 'no'} | {c['detail']} |" for k, c in acc["criteria"].items()]
    L += ["", r["note"], ""]
    return "\n".join(L) + "\n"
