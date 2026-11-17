"""Sensor, control-loop and actuation timing for #87: per-trial latencies, mean and maximum, the same in control
steps, loop-period jitter, and a PROPOSED delay range for the training conditions (#78 decides, not this code)."""
from __future__ import annotations

import math

import numpy as np

from .dataio import Dataset


def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), "mean_ms": float(np.mean(x) * 1e3), "std_ms": float(np.std(x) * 1e3),
            "p95_ms": float(np.percentile(x, 95) * 1e3), "max_ms": float(np.max(x) * 1e3), "min_ms": float(np.min(x) * 1e3)}


def trials_report(ds: Dataset, min_trials: int = 20) -> dict:
    dt = float(ds.meta["control_period_s"])
    sc = ds["t_command"] - ds["t_sensor"]
    rep = {"control_period_s": dt, "trials": int(sc.size), "enough_trials": bool(sc.size >= min_trials),
           "sensor_to_command": _stats(sc)}
    neg = int(np.sum(sc < 0))
    if "t_response" in ds:
        cr = ds["t_response"] - ds["t_command"]
        e2e = ds["t_response"] - ds["t_sensor"]
        neg += int(np.sum(cr < 0))
        rep.update(command_to_response=_stats(cr), end_to_end=_stats(e2e))
        ref = e2e
    else:
        ref = sc
    rep["negative_latencies"] = neg                     # clock or logging error: must be 0
    ok = ref[np.isfinite(ref)]
    if ok.size:
        steps = np.ceil(ok / dt - 1e-9).astype(int)
        rep["delay_steps"] = {"mean": float(np.mean(ok) / dt), "max_steps": int(steps.max()),
                              "histogram": {int(k): int(v) for k, v in zip(*np.unique(steps, return_counts=True))}}
        lo = max(1, int(math.floor(np.mean(ok) / dt)))
        rep["proposed_training_delay_range_steps"] = [lo, int(steps.max()) + 1]
        rep["proposal_note"] = ("PROPOSAL for #78 only: [floor(mean), max + 1 margin] in control steps of "
                                f"{dt * 1e3:g} ms. The current v2 range is 1-3 steps; any change needs approval.")
    rep["pass_87"] = bool(rep["enough_trials"] and neg == 0 and ok.size >= min_trials)
    return rep


def loop_jitter(t, period_s) -> dict:
    """Control-loop period statistics from the timestamps of a command log or IMU stream."""
    d = np.diff(np.asarray(t, float))
    return {"period_s": period_s, "mean_ms": float(np.mean(d) * 1e3), "std_ms": float(np.std(d) * 1e3),
            "p99_ms": float(np.percentile(d, 99) * 1e3), "max_ms": float(np.max(d) * 1e3),
            "late_share": float(np.mean(d > 1.5 * period_s)), "late_over_2_periods": int(np.sum(d > 2 * period_s))}
