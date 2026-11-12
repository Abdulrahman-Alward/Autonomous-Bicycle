"""Paired statistics for controller comparisons on identical episodes (same seeds, same noise).

* Success: exact two-sided McNemar test on discordant pairs (A succeeds / B fails and vice versa).
* Continuous metrics: paired bootstrap 95 % CI of the median per-episode difference (A - B),
  over episodes where both controllers succeed.
* RL seeds: every training seed is reported; aggregates are mean, std and worst seed.
"""
from __future__ import annotations

import math

import numpy as np


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value; b = A ok & B fail, c = A fail & B ok."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_success(res_a, res_b) -> dict:
    key = lambda r: (r.seed, tuple(sorted(r.label.items())))  # noqa: E731
    sb = {key(r): r.metrics["success"] for r in res_b}
    pairs = [(r.metrics["success"], sb[key(r)]) for r in res_a if key(r) in sb]
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    return {"pairs": len(pairs), "a_only": b, "b_only": c, "p_value": mcnemar_exact(b, c)}


def paired_bootstrap(res_a, res_b, metric, n_boot=2000, seed=0) -> dict | None:
    key = lambda r: (r.seed, tuple(sorted(r.label.items())))  # noqa: E731
    mb = {key(r): r for r in res_b}
    d = [r.metrics[metric] - mb[key(r)].metrics[metric] for r in res_a
         if key(r) in mb and r.metrics["success"] and mb[key(r)].metrics["success"]
         and r.metrics[metric] is not None and mb[key(r)].metrics[metric] is not None]
    if len(d) < 3:
        return None
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.median(d[rng.integers(0, len(d), (n_boot, len(d)))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": int(len(d)), "median_diff": float(np.median(d)), "ci95": (float(lo), float(hi))}


def across_seeds(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n_seeds": int(v.size)}


def high_freq_share(action, dt, f_cut=10.0) -> float:
    """Fraction of the action's (mean-removed) spectral energy above f_cut Hz: a chattering measure."""
    a = np.asarray(action, dtype=float)
    if a.size < 8:
        return 0.0
    spec = np.abs(np.fft.rfft(a - a.mean())) ** 2
    f = np.fft.rfftfreq(a.size, dt)
    tot = spec.sum()
    return float(spec[f > f_cut].sum() / tot) if tot > 0 else 0.0


# ---------------------------------------------------------------- oscillation-sensitive metrics (#78)
# The delay-induced limit cycle found in #77 sits at about 4.5-6 Hz, below the 10 Hz cutoff of
# high_freq_share, so that metric cannot see it. These metrics target it directly.
STRONG_LEVEL = 0.5     # |command| at which the illustrative driver reaches its current limit at standstill


def band_share(action, dt, f_lo=2.0, f_hi=8.0) -> float:
    """Fraction of the action's (mean-removed) spectral energy between f_lo and f_hi Hz."""
    a = np.asarray(action, dtype=float)
    if a.size < 8 or np.ptp(a) < 1e-12:          # (near-)constant command: no oscillation (avoids rounding noise)
        return 0.0
    spec = np.abs(np.fft.rfft(a - a.mean())) ** 2
    f = np.fft.rfftfreq(a.size, dt)
    tot = spec[1:].sum()
    return float(spec[(f >= f_lo) & (f <= f_hi)].sum() / tot) if tot > 0 else 0.0


def dominant_freq(action, dt) -> float:
    """Frequency [Hz] with the most spectral energy (0 for a constant command)."""
    a = np.asarray(action, dtype=float)
    if a.size < 8 or np.allclose(a, a.mean()):
        return 0.0
    spec = np.abs(np.fft.rfft(a - a.mean()))
    f = np.fft.rfftfreq(a.size, dt)
    return float(f[1:][np.argmax(spec[1:])])


def reversals_per_s(action, dt) -> float:
    """Sign changes of the command per second (exact zeros are skipped)."""
    s = np.sign(np.asarray(action, dtype=float))
    s = s[s != 0]
    if s.size < 2:
        return 0.0
    return float(np.sum(s[1:] != s[:-1]) / (len(action) * dt))


def strong_reversals_per_s(action, dt, level=STRONG_LEVEL) -> float:
    """Direction changes between successive STRONG excursions (|command| >= level) per second.
    A bang-bang oscillation between about +-0.9 counts every half-period; small noise around zero does not."""
    a = np.asarray(action, dtype=float)
    s = np.sign(a[np.abs(a) >= level])
    if s.size < 2:
        return 0.0
    return float(np.sum(s[1:] != s[:-1]) / (len(a) * dt))


def max_window_fraction(flags, window) -> float:
    """Largest fraction of True values in any run of `window` consecutive samples."""
    x = np.asarray(flags, dtype=float)
    if x.size == 0:
        return 0.0
    if x.size <= window:
        return float(x.mean())
    c = np.r_[0.0, np.cumsum(x)]
    return float(np.max(c[window:] - c[:-window]) / window)


def provisional_chatter_trip_time(action, dt, window_s=1.0, level=STRONG_LEVEL, min_fraction=0.30, min_reversals=6):
    """DIAGNOSTIC ONLY - the PROVISIONAL chatter rule of docs/hardware_safety_test_plan.md, section 3a.
    Not independently validated; never used as a pass/fail safety criterion. Returns the time [s] at which the
    rule would first trip (|command| >= level in >= min_fraction of a rolling window AND >= min_reversals command
    sign changes in that window), or None."""
    a = np.asarray(action, dtype=float)
    w = int(round(window_s / dt))
    if a.size < w:
        return None
    strong = np.r_[0, np.cumsum(np.abs(a) >= level)]
    s = np.sign(a)
    rev = np.r_[0, 0, np.cumsum((s[1:] * s[:-1]) < 0)]
    for k in range(w, a.size + 1):
        if strong[k] - strong[k - w] >= min_fraction * w and rev[k] - rev[k - w + 1] >= min_reversals:
            return k * dt
    return None
