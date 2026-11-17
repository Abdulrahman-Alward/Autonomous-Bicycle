"""IMU stream checks for #81 (rate, gaps, stale, invalid and corrupted samples) and #82 (tilt accuracy, lean-rate
units and sign), plus static noise and bias against the simulator's assumptions. Pure analysis of contract files.
`bench_report` checks the quality of a raw sensor-frame bench file; it never turns sensor axes into a lean angle."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .dataio import Dataset

DEG = math.pi / 180
# what the simulator assumes (configs/env_default.toml, illustrative) - compared, never changed here
SIM_ASSUMPTIONS = {"theta_noise_deg": 0.2, "theta_bias_max_deg": 1.0, "gyro_noise_rad_s": 0.02, "gyro_bias_max_rad_s": 0.01}


def find_spikes(x, jump, period=None) -> np.ndarray:
    """Indices of isolated one-sample spikes: the sample differs from BOTH neighbours by more than `jump` while the
    two neighbours agree within jump/2. A ramp, a step or smooth fast motion is never a spike. `period` (for example
    360 for angles in degrees) compares angles across the wrap, so 179.9 -> -179.9 is a 0.2 deg change.
    Non-finite samples are never reported. Limits: two corrupted samples in a row, a spike in the first or last
    sample and alternation at the sampling rate are not told apart; the range check covers the first two cases."""
    x = np.asarray(x, float)
    if x.size < 3:
        return np.array([], int)

    def dist(u, v):
        d = u - v
        return np.abs((d + period / 2) % period - period / 2) if period else np.abs(d)
    a, b, c = x[:-2], x[1:-1], x[2:]
    hit = (dist(b, a) > jump) & (dist(b, c) > jump) & (dist(c, a) <= jump / 2)
    return np.nonzero(hit)[0] + 1


BIT_MASKS = {0x0080: "bit 7", 0x8000: "bit 15", 0x8080: "bits 7 and 15"}


def find_bit_errors(x, tol=1.0, period=None, max_run=5) -> list:
    """(index, mask) of readings that look like a flipped top bit of a register byte (bit 7 and/or bit 15 of the
    16-bit value; BNO055 default units have 16 LSB per deg or deg/s, so bit 7 is 8 units and bit 15 is 2048).

    It looks at windows of up to `max_run` readings between two outer readings that agree within `tol`. Each reading
    inside must either agree with both outer readings (clean) or agree with both after flipping bit 7, bit 15 or both
    (suspected error); otherwise the window says nothing. Wider windows are checked first, so in 8.0, 0.0, 8.0 between
    two readings near 0 the 0.0 is seen as clean and the two 8.0 as errors. A reading already found to be an error is
    never used as an outer reading.

    A real step (the outer readings differ), fast motion (no two outer readings agree) and readings off the 1/16 grid
    are never reported. This finds a PATTERN; it does not prove the cause and never changes the value. Errors during
    fast motion, and more than `max_run` in a row, are missed."""
    x = np.asarray(x, float)
    n = x.size
    if n < 3:
        return []

    def dist(u, v):
        d = u - v
        return abs((d + period / 2) % period - period / 2) if period else abs(d)
    with np.errstate(invalid="ignore"):
        raw = np.round(x * 16)
        on_grid = np.isfinite(x) & (np.abs(x * 16 - raw) < 1e-3) & (np.abs(raw) <= 32768)
        code = np.where(on_grid, raw, 0).astype(np.int64) & 0xFFFF
        flipped = {}
        for mask in BIT_MASKS:
            f = code ^ mask
            flipped[mask] = np.where(on_grid, np.where(f & 0x8000, f - 0x10000, f) / 16.0, np.nan)
    status = {}                                 # index -> mask (suspected error) or 0 (resolved as clean)
    for L in range(max_run, 0, -1):             # widest windows first
        for lo in range(0, n - L - 1):
            hi = lo + L + 1
            a, c = x[lo], x[hi]
            if status.get(lo) or status.get(hi) or not (np.isfinite(a) and np.isfinite(c) and dist(a, c) <= tol):
                continue
            marks = {}
            for k in range(lo + 1, hi):
                if np.isfinite(x[k]) and dist(x[k], a) <= tol and dist(x[k], c) <= tol:
                    marks[k] = 0
                    continue
                m = next((m for m in BIT_MASKS if on_grid[k] and dist(flipped[m][k], a) <= tol
                          and dist(flipped[m][k], c) <= tol), 0) if on_grid[k] else 0
                if not m:
                    break
                marks[k] = m
            else:
                if any(marks.values()) and all(status.get(k, v) == v for k, v in marks.items()):
                    status.update(marks)
                    status.setdefault(lo, 0)
                    status.setdefault(hi, 0)
    return sorted((k, m) for k, m in status.items() if m)


def flip_bits(value, mask):
    """The value with `mask` flipped in its 16-bit code (16 LSB per unit); None if not on that grid. A hint only."""
    raw = value * 16
    if not math.isfinite(raw) or abs(raw - round(raw)) > 1e-3 or abs(raw) > 32768:
        return None
    r = (int(round(raw)) & 0xFFFF) ^ mask
    return (r - 0x10000 if r & 0x8000 else r) / 16


def _stream_spikes(ds: Dataset, c: dict, usable) -> list:
    """Spikes among the usable samples only (finite and not flagged), so a missing neighbour cannot hide one."""
    jumps = {"theta": c["spike_jump_deg"] * DEG}
    jumps.update({k: c["spike_jump_deg_s"] * DEG for k in ("theta_dot", "gx", "gy", "gz")})
    idx = np.nonzero(usable)[0]
    out = []
    for q, jump in jumps.items():
        if q in ds:
            out += [{"t_s": float(ds["t"][idx[j]]), "quantity": q, "value_si": float(ds[q][idx[j]]), "index": int(idx[j])}
                    for j in find_spikes(ds[q][idx], jump)]
    return sorted(out, key=lambda s: s["index"])


def stream_report(ds: Dataset, cfg: dict) -> dict:
    """#81: sample rate, jitter, gaps and missing samples, stale intervals, invalid samples."""
    c = cfg["imu"]
    t = ds["t"]
    period = 1.0 / c["nominal_rate_hz"]
    d = np.diff(t)
    n = int(t.size)
    duration = float(t[-1] - t[0]) if n > 1 else 0.0
    rate = (n - 1) / duration if duration > 0 else math.nan
    gap_idx = np.nonzero(d > c["gap_factor"] * period)[0]
    gaps = [{"t_s": float(t[i]), "interval_s": float(d[i]), "missing_estimate": int(round(d[i] / period)) - 1}
            for i in gap_idx]
    seq_missing = []
    if "seq" in ds and np.all(np.isfinite(ds["seq"])):
        ds_ = np.diff(ds["seq"])
        seq_missing = [{"after_seq": int(ds["seq"][i]), "missing": int(ds_[i] - 1)} for i in np.nonzero(ds_ > 1)[0]]
    stale = int(np.sum(d > c["stale_periods"] * period))
    bad_value = ~np.isfinite(ds["theta"]) | ~np.isfinite(ds["theta_dot"])
    flagged = (ds["valid"] < 0.5) if "valid" in ds else np.zeros(n, bool)
    spikes = _stream_spikes(ds, c, ~bad_value & ~flagged)
    spiked = np.zeros(n, bool)
    spiked[[s["index"] for s in spikes]] = True
    rate_ok = bool(abs(rate / c["nominal_rate_hz"] - 1) <= c["rate_tolerance"]) if math.isfinite(rate) else False
    rep = {"samples": n, "duration_s": duration, "mean_rate_hz": rate,
           "interval_ms": {"median": float(np.median(d) * 1e3) if d.size else math.nan,
                           "jitter_std": float(np.std(d) * 1e3) if d.size else math.nan,
                           "p99": float(np.percentile(d, 99) * 1e3) if d.size else math.nan,
                           "max": float(np.max(d) * 1e3) if d.size else math.nan},
           "gaps": gaps, "missing_by_time_estimate": int(sum(g["missing_estimate"] for g in gaps)),
           "missing_by_seq": seq_missing, "missing_by_seq_total": int(sum(m["missing"] for m in seq_missing)),
           "stale_intervals": stale, "non_finite_samples": int(bad_value.sum()), "flagged_invalid": int(flagged.sum()),
           "spikes": spikes, "spike_samples": int(spiked.sum()),
           "usable_fraction": float(np.mean(~bad_value & ~flagged & ~spiked)) if n else 0.0,
           "criteria": {"duration_ok": duration >= c["min_duration_s"], "rate_ok": rate_ok,
                        "missing_identified": True}}
    rep["criteria"]["pass_81"] = bool(rep["criteria"]["duration_ok"] and rep["criteria"]["rate_ok"])
    rep["continuous"] = bool(stale == 0 and not gaps)
    return rep


def tilt_accuracy(ds: Dataset, cfg: dict) -> dict:
    """#82: at each reference position, mean of >= N valid readings within tolerance of the reference."""
    c = cfg["imu"]
    th, ref = ds["theta"] / DEG, ds["reference"] / DEG
    ok = np.isfinite(th) & np.isfinite(ref)
    if "valid" in ds:
        ok &= ds["valid"] > 0.5
    out = {}
    for pos in c["positions_deg"]:
        m = ok & (np.abs(ref - pos) <= 0.25)
        n = int(m.sum())
        mean = float(np.mean(th[m])) if n else math.nan
        err = mean - float(np.mean(ref[m])) if n else math.nan
        out[f"{pos:+g}"] = {"n": n, "mean_deg": mean, "reference_deg": float(np.mean(ref[m])) if n else math.nan,
                            "error_deg": err, "std_deg": float(np.std(th[m])) if n else math.nan,
                            "pass": bool(n >= c["min_readings_per_position"] and abs(err) <= c["tilt_tolerance_deg"])}
    return {"positions": out, "pass_82": all(v["pass"] for v in out.values()), "tolerance_deg": c["tilt_tolerance_deg"]}


def rate_consistency(ds: Dataset, cfg: dict) -> dict:
    """#82 lean-rate check on a slow sweep: theta_dot should equal d(theta)/dt (scale 1, same sign).
    A scale near 57.3 or 1/57.3 means a deg/s versus rad/s mix-up; a negative scale means a sign error."""
    c = cfg["imu"]
    t, th, thd = ds["t"], ds["theta"], ds["theta_dot"]
    ok = np.isfinite(t) & np.isfinite(th) & np.isfinite(thd)
    t, th, thd = t[ok], th[ok], thd[ok]
    k = max(1, int(round(0.05 / np.median(np.diff(t)))))            # 50 ms moving average before differentiating
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    ths = np.convolve(th, ker, mode="same")
    deriv = np.gradient(ths, t)
    thd_s = np.convolve(thd, ker, mode="same")
    edge = slice(2 * k, -2 * k or None)
    deriv, thd_s, raw = deriv[edge], thd_s[edge], thd[edge]
    moving = np.abs(deriv) > c["moving_rate_threshold_deg_s"] * DEG
    still = np.abs(deriv) < 0.2 * DEG
    rep = {"moving_samples": int(moving.sum()), "still_samples": int(still.sum())}
    if moving.sum() < 20:
        return {**rep, "pass": False, "diagnosis": "not enough movement in the sweep"}
    corr = float(np.corrcoef(thd_s[moving], deriv[moving])[0, 1])
    bias = float(np.mean(raw[still])) if still.any() else math.nan
    # scale from INTEGRATED rate against the change of tilt over each movement segment: unlike a regression on a
    # differentiated (noisy) angle, this is not biased toward zero by angle noise
    te, the = t[edge], ths[edge]
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (raw[1:] + raw[:-1] - 2 * (bias if math.isfinite(bias) else 0.0))
                                             * np.diff(te))])
    idx = np.nonzero(moving)[0]
    max_pause = max(1, int(round(0.3 / np.median(np.diff(te)))))      # merge runs split by < 0.3 s of slow motion
    segs = np.split(idx, np.nonzero(np.diff(idx) > max_pause)[0] + 1)
    segs = [(s[0], s[-1]) for s in segs if s.size > 5 and abs(the[s[-1]] - the[s[0]]) >= 1.0 * DEG]
    d_th = np.array([the[b] - the[a] for a, b in segs])
    d_in = np.array([integ[b] - integ[a] for a, b in segs])
    scale = float(np.sum(d_in * d_th) / np.sum(d_th ** 2)) if d_th.size else math.nan
    rep["segments"] = int(d_th.size)
    if not d_th.size:                       # without a tilt segment the scale is unknown: never call that consistent
        return {**rep, "scale": math.nan, "correlation": corr, "pass": False,
                "diagnosis": "no tilt segment of at least 1 deg: scale and sign not checked"}
    diag = "consistent"
    if scale < 0:
        diag = "theta_dot has the opposite sign of d(theta)/dt"
    elif abs(scale / (180 / math.pi) - 1) < 0.15:
        diag = "theta_dot is about 57.3x too large: probably deg/s labelled as rad/s"
    elif abs(scale * (180 / math.pi) - 1) < 0.15:
        diag = "theta_dot is about 57.3x too small: probably rad/s labelled as deg/s"
    elif abs(scale - 1) > c["rate_scale_tolerance"]:
        diag = f"theta_dot scale {scale:.3f} differs from 1 by more than {c['rate_scale_tolerance']:.0%}"
    return {**rep, "scale": scale, "correlation": corr, "stationary_bias_rad_s": bias, "diagnosis": diag,
            "pass": bool(diag == "consistent" and corr > 0.9)}


def static_noise(ds: Dataset) -> dict:
    """Noise and bias of an upright, stationary log, next to the simulator's (illustrative) assumptions."""
    th, thd = ds["theta"], ds["theta_dot"]
    ok = np.isfinite(th) & np.isfinite(thd)
    t = ds["t"][ok]
    drift = float(np.polyfit(t - t[0], th[ok], 1)[0]) if ok.sum() > 10 else math.nan
    return {"theta_mean_deg": float(np.mean(th[ok]) / DEG), "theta_std_deg": float(np.std(th[ok]) / DEG),
            "theta_drift_deg_per_min": drift / DEG * 60, "theta_dot_mean_rad_s": float(np.mean(thd[ok])),
            "theta_dot_std_rad_s": float(np.std(thd[ok])), "simulator_assumptions": SIM_ASSUMPTIONS,
            "note": "Differences from the simulator's assumptions feed #65; they are not pass/fail."}


# ---------------------------------------------------------------- bench recordings in the SENSOR frame
BENCH_TIME = {"timestamp_ms": 1e-3, "t_ms": 1e-3, "timestamp_s": 1.0, "t_s": 1.0, "timestamp_us": 1e-6, "t_us": 1e-6,
              "t_start_s": 1.0}                 # t_start_s: read start in the diagnostic logger (pi_tools/)
BENCH_NOTE = ("Sensor-frame bench recording: roll, pitch and gyro axes are NOT the bicycle's lean or lean rate. It "
              "can show sample rate, missing readings, suspicious readings and calibration status, but it meets no "
              "#64, #81 or #82 criterion. Those need the mounted IMU, the verified axis mapping and controller-logged "
              "readings.")


def bit15_hypothesis(value):
    """The value IF bit 15 of the 16-bit register had flipped (BNO055 default units: 16 LSB per deg or deg/s).
    Only a hint for the person checking the logging code: it is a hypothesis, and no reading is ever repaired with
    it. None if the value is not on the 1/16 grid."""
    return flip_bits(value, 0x8000)


def _num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def bench_report(path, cfg: dict) -> dict:
    """Quality check of a raw IMU bench CSV in the sensor frame (for example Yousef's BNO055 bench test). Per phase:
    sample rate, missing readings (valid = 0), timing gaps and suspicious readings; plus calibration status and the
    pauses between phases. Reads the file only: it never changes, repairs or drops readings, and never turns sensor
    axes into a lean angle. A `<file>.meta.json` with "synthetic" marks test fixtures; without one the file is
    reported as a recorded file."""
    c = cfg["imu"]
    path = Path(path)
    mp = path.with_name(path.name + ".meta.json")
    meta = json.loads(mp.read_text()) if mp.exists() else None
    synthetic = None if meta is None else bool(meta.get("synthetic", True))
    rep = {"file": path.name, "synthetic": synthetic,
           "data_source": ("recorded file (no metadata file)" if meta is None else
                           "SYNTHETIC test fixture" if synthetic else "recorded file (metadata says synthetic = false)"),
           "note": BENCH_NOTE, "errors": [], "warnings": []}
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    rep["samples"] = len(rows)
    if not rows:
        rep["errors"].append("no samples (header only)")
        return rep
    cols = list(rows[0].keys())
    tcol = next((k for k in BENCH_TIME if k in cols), None)
    if tcol is None:
        rep["errors"].append(f"no timestamp column (expected one of {list(BENCH_TIME)})")
        return rep
    angles = [k for k in cols if k.endswith("_deg")]
    rates = [k for k in cols if k.endswith("_dps") or k.endswith("_deg_s")]
    cals = [k for k in cols if k.startswith("cal_")]
    vcol = "valid" if "valid" in cols else "acq_ok" if "acq_ok" in cols else None
    if vcol is None:
        rep["warnings"].append("no valid column: every row is treated as a reading")

    t_all = np.array([_num(r[tcol]) for r in rows]) * BENCH_TIME[tcol]
    bad_t = ~np.isfinite(t_all)
    if bad_t.any():
        rep["errors"].append(f"{int(bad_t.sum())} rows with a missing or non-finite timestamp (left out of the timing)")
    rows = [r for r, b in zip(rows, bad_t) if not b]
    t = t_all[~bad_t]
    if t.size == 0:
        return rep
    d = np.diff(t)
    if np.any(d < 0):
        rep["errors"].append(f"time goes backwards {int(np.sum(d < 0))} times (clock must be monotonic)")
    if np.any(d == 0):
        rep["warnings"].append(f"{int(np.sum(d == 0))} repeated timestamps")
    valid = np.array([(r.get(vcol, "1") if vcol else "1") == "1" for r in rows])
    phase = [r.get("phase") or "all" for r in rows]
    vals = {k: np.array([_num(r[k]) for r in rows]) for k in angles + rates}
    empty = {k: int(np.sum(valid & ~np.isfinite(v))) for k, v in vals.items()}
    if any(empty.values()):
        rep["warnings"].append(f"rows with valid = 1 but an empty or non-finite value (counted as missing): "
                               f"{ {k: n for k, n in empty.items() if n} }")
    period = 1.0 / c["nominal_rate_hz"]
    rep.update(columns={"time": tcol, "angles_deg": angles, "rates_deg_s": rates, "calibration": cals},
               monotonic=bool(np.all(d > 0)), duration_s=float(t[-1] - t[0]), valid=int(valid.sum()),
               invalid=int((~valid).sum()), empty_values=empty)
    # timing: a pause where the phase changes is part of the test; a long interval inside a phase is a gap
    long_ = np.nonzero(d > c["gap_factor"] * period)[0]
    rep["phase_pauses"] = [{"t_s": float(t[i + 1]), "interval_ms": float(d[i] * 1e3), "from": phase[i],
                            "to": phase[i + 1]} for i in long_ if phase[i] != phase[i + 1]]
    rep["gaps"] = [{"t_s": float(t[i + 1]), "interval_ms": float(d[i] * 1e3), "phase": phase[i],
                    "missing_estimate": max(1, int(round(d[i] / period)) - 1)} for i in long_ if phase[i] == phase[i + 1]]
    breaks = np.r_[0, long_ + 1, t.size]
    rep["longest_continuous_s"] = float(max(t[b - 1] - t[a] for a, b in zip(breaks[:-1], breaks[1:])))
    # suspicious readings among the valid, finite values: isolated jumps, and values the sensor cannot produce
    suspects = {}
    for k, x in vals.items():
        is_angle = k in angles
        ok = np.nonzero(valid & np.isfinite(x))[0]
        jump = c["spike_jump_deg"] if is_angle else c["spike_jump_deg_s"]
        limit = c["bench_angle_limit_deg"] if is_angle else c["bench_rate_limit_dps"]
        for j in find_spikes(x[ok], jump, 360.0 if is_angle else None):
            suspects.setdefault((int(ok[j]), k), []).append(f"isolated jump of more than {jump:g} from both neighbours")
        for i in ok[np.abs(x[ok]) > limit]:
            suspects.setdefault((int(i), k), []).append(f"outside the possible range +-{limit:g}")
        for j, mask in find_bit_errors(x[ok], c["bit_error_tol"], 360.0 if is_angle else None, c["bit_error_max_run"]):
            suspects.setdefault((int(ok[j]), k), []).append(f"{BIT_MASKS[mask]} pattern")
    rep["suspicious"] = []
    for (i, k), why in sorted(suspects.items()):
        x = vals[k]
        ok = np.nonzero(valid & np.isfinite(x))[0]
        pos = int(np.searchsorted(ok, i))
        nb = [float(x[ok[pos - 1]]) if pos > 0 else None, float(x[ok[pos + 1]]) if pos + 1 < ok.size else None]
        mask = next((m for m, n in BIT_MASKS.items() if f"{n} pattern" in why), 0x8000)
        rep["suspicious"].append({"row": i, "t_s": float(t[i]), "timestamp": rows[i][tcol], "phase": phase[i],
                                  "column": k, "value": float(x[i]), "neighbours": nb, "reasons": why,
                                  "bit_hypothesis": BIT_MASKS[mask], "if_flipped": flip_bits(float(x[i]), mask)})
    rep["suspicious_by_column"] = {k: sum(s["column"] == k for s in rep["suspicious"]) for k in vals}
    rep["suspicious_rows"] = len({s["row"] for s in rep["suspicious"]})
    if "suspect" in cols:                  # the logger's own flag, compared with what this check finds
        logger = {i for i, r in enumerate(rows) if r.get("suspect") == "1"}
        mine = {s["row"] for s in rep["suspicious"]}
        rep["logger_suspect"] = {"flagged_by_logger": len(logger), "also_found_here": len(logger & mine),
                                 "flagged_by_logger_only": sorted(logger - mine),
                                 "found_here_only": len(mine - logger)}
    raw_col = "gyro_bytes_hex" if "gyro_bytes_hex" in cols else "raw_hex" if "raw_hex" in cols else None
    if raw_col and all(f"gyro_{a}_dps" in cols for a in "xyz"):
        mism = beyond = 0
        for r, ok_ in zip(rows, valid):
            if not ok_:
                continue
            try:
                b = bytes.fromhex(r[raw_col])
                dec = [int.from_bytes(b[n:n + 2], "little", signed=True) / 16 for n in (0, 2, 4)]
            except ValueError:
                mism += 1
                continue
            mism += any(abs(v - _num(r[f"gyro_{a}_dps"])) > 1e-9 or not math.isfinite(_num(r[f"gyro_{a}_dps"]))
                        for v, a in zip(dec, "xyz"))
            beyond += any(abs(v) > c["bench_rate_limit_dps"] for v in dec)
        rep["raw_gyro_bytes"] = {"rows_not_matching_logged_values": mism, "rows_beyond_range_in_raw_bytes": beyond}
    if "read_ms" in cols:
        rd = np.array([_num(r["read_ms"]) for r in rows])
        rd = rd[np.isfinite(rd)]
        if rd.size:
            rep["read_ms"] = {"median": float(np.median(rd)), "p95": float(np.percentile(rd, 95)),
                              "max": float(np.max(rd))}
    rep["phases"] = []
    for p in dict.fromkeys(phase):
        idx = np.array([i for i, q in enumerate(phase) if q == p])
        tp, tv = t[idx], t[idx[valid[idx]]]
        dur = float(tp[-1] - tp[0])
        dp = np.diff(tp)
        row = {"phase": p, "rows": int(idx.size), "valid": int(valid[idx].sum()), "invalid": int((~valid[idx]).sum()),
               "duration_s": dur, "rate_hz": (idx.size - 1) / dur if dur > 0 else math.nan,
               "valid_rate_hz": (tv.size - 1) / float(tv[-1] - tv[0]) if tv.size > 1 and tv[-1] > tv[0] else math.nan,
               "interval_ms": {"median": float(np.median(dp) * 1e3), "jitter_std": float(np.std(dp) * 1e3),
                               "max": float(np.max(dp) * 1e3)} if dp.size else {},
               "gaps": sum(g["phase"] == p for g in rep["gaps"]),
               "suspicious": sum(s["phase"] == p for s in rep["suspicious"])}
        for k in cals:
            v = [rows[i][k] for i in idx if valid[i] and rows[i][k] != ""]
            row[k] = {x: v.count(x) for x in sorted(set(v))}
        rep["phases"].append(row)
    vr = [ph["valid_rate_hz"] for ph in rep["phases"] if math.isfinite(ph["valid_rate_hz"])]
    rep["valid_rate_range_hz"] = [min(vr), max(vr)] if vr else []
    return rep


def bench_summary(rep, max_listed=20) -> list:
    """Plain-text summary of bench_report for the CLI."""
    L = [f"{rep['file']}: {rep['samples']} rows; {rep['data_source']}"]
    L += [f"  error: {e}" for e in rep["errors"]] + [f"  warning: {w}" for w in rep["warnings"]]
    if "phases" not in rep:
        return L
    L.append(f"  {rep['valid']} valid, {rep['invalid']} missing (valid = 0), {rep['duration_s']:.1f} s, "
             f"longest stretch without a gap {rep['longest_continuous_s']:.1f} s")
    for ph in rep["phases"]:
        cal = "; ".join(f"{k} {ph[k]}" for k in rep["columns"]["calibration"])
        L.append(f"  {ph['phase']:15s} {ph['valid']:4d}/{ph['rows']:<4d} valid  {ph['valid_rate_hz']:5.1f} Hz  "
                 f"max interval {ph['interval_ms'].get('max', math.nan):5.1f} ms  gaps {ph['gaps']}  "
                 f"suspicious {ph['suspicious']}  {cal}")
    for g in rep["phase_pauses"]:
        L.append(f"  pause between phases: {g['interval_ms']:.0f} ms ({g['from']} -> {g['to']})")
    L.append(f"  suspicious readings: {len(rep['suspicious'])} in {rep['suspicious_rows']} rows; by column "
             f"{ {k: n for k, n in rep['suspicious_by_column'].items() if n} }")
    if "logger_suspect" in rep:
        ls = rep["logger_suspect"]
        L.append(f"  logger suspect flag: {ls['flagged_by_logger']} rows, {ls['also_found_here']} also found here; "
                 f"{ls['found_here_only']} rows found here only")
    if "raw_gyro_bytes" in rep:
        rb = rep["raw_gyro_bytes"]
        L.append(f"  raw gyro bytes: {rb['rows_not_matching_logged_values']} rows differ from the logged values; "
                 f"{rb['rows_beyond_range_in_raw_bytes']} rows are already out of range in the raw bytes")
    if "read_ms" in rep:
        L.append(f"  read time per sample: median {rep['read_ms']['median']:.1f} ms, p95 {rep['read_ms']['p95']:.1f} ms, "
                 f"max {rep['read_ms']['max']:.1f} ms")
    for s in rep["suspicious"][:max_listed]:
        nb = ", ".join("-" if v is None else f"{v:g}" for v in s["neighbours"])
        hint = ("" if s["if_flipped"] is None else
                f"; hypothesis only: {s['if_flipped']:g} if {s['bit_hypothesis']} had flipped")
        L.append(f"  suspicious {s['column']} = {s['value']:g} at {s['timestamp']} ({s['phase']}): "
                 f"{'; '.join(s['reasons'])}; neighbours {nb}{hint}")
    if len(rep["suspicious"]) > max_listed:
        L.append(f"  ... {len(rep['suspicious']) - max_listed} more (use --json for the full list)")
    L.append("  " + rep["note"])
    return L
