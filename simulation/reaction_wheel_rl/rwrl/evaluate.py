"""Run controllers on the environment and compute metrics.

Any object with reset() and act(obs) -> action can be evaluated, so the Phase 2
RL policy goes through exactly the same code, seeds and scenarios as the
classical baselines.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .compare import (band_share, dominant_freq, high_freq_share, max_window_fraction,
                      provisional_chatter_trip_time, reversals_per_s, strong_reversals_per_s)

SETTLE_DEG = 1.0   # settling band on the true lean; 0.5 deg is inside the noise-driven jitter


@dataclass
class EpisodeResult:
    controller: str
    seed: int
    label: dict
    t: np.ndarray
    theta: np.ndarray        # true lean, rad
    theta_meas: np.ndarray   # measured lean (bias + noise), rad
    omega: np.ndarray        # true wheel speed, rad/s
    action: np.ndarray
    applied: np.ndarray
    current: np.ndarray
    saturated: np.ndarray
    reward: np.ndarray
    p_elec: np.ndarray
    p_copper: np.ndarray
    terminated: bool
    episode: dict = field(repr=False, default_factory=dict)
    metrics: dict = field(default_factory=dict)


def run_episode(env, controller, seed, options=None, label=None) -> EpisodeResult:
    obs, info = env.reset(seed=seed, options=options or {})
    controller.reset()
    x0 = info["true_state"]
    t, th, thm, w, act, app, cur, sat, rew, pe, pc = ([] for _ in range(11))
    t.append(0.0); th.append(x0[0]); thm.append(float(obs[0]) * env.theta_max); w.append(x0[3])
    terminated = truncated = False
    while not (terminated or truncated):
        a = controller.act(obs)
        obs, r, terminated, truncated, inf = env.step(a)
        x = inf["true_state"]
        t.append(inf["t"]); th.append(x[0]); thm.append(float(obs[0]) * env.theta_max); w.append(x[3])
        act.append(inf["action"]); app.append(inf["applied"]); cur.append(inf["current"])
        sat.append(inf["saturated"]); rew.append(r); pe.append(inf["p_elec"]); pc.append(inf["p_copper"])
    res = EpisodeResult(getattr(controller, "name", type(controller).__name__), seed, label or {},
                        np.array(t), np.array(th), np.array(thm), np.array(w), np.array(act), np.array(app),
                        np.array(cur), np.array(sat, dtype=bool), np.array(rew), np.array(pe), np.array(pc),
                        bool(terminated), episode=env.episode)
    res.metrics = metrics(res, env.dt, env.omega_scale)
    return res


def metrics(r: EpisodeResult, dt: float, omega_scale: float) -> dict:
    T = r.t[-1]
    th_deg = np.degrees(np.abs(r.theta))
    outside = np.nonzero(th_deg > SETTLE_DEG)[0]
    if r.terminated:
        settle = None
    elif outside.size == 0:
        settle = 0.0
    elif outside[-1] < len(r.t) - 1:
        settle = float(r.t[outside[-1] + 1])
    else:
        settle = None
    half = r.t >= T / 2
    last = r.t >= T - 1.0
    a = r.action
    return {
        "success": not r.terminated,
        "fail_time": float(T) if r.terminated else None,
        "duration": float(T),
        "settle_time": settle,
        "max_abs_theta_deg": float(th_deg.max()),
        "rms_theta_deg": float(np.sqrt(np.mean(np.degrees(r.theta[half]) ** 2))),
        "peak_omega": float(np.abs(r.omega).max()),
        "peak_omega_frac": float(np.abs(r.omega).max() / omega_scale),
        "final_omega": float(np.mean(np.abs(r.omega[last]))),
        "effort": float(np.mean(a ** 2)) if a.size else 0.0,
        "total_variation_per_s": float(np.sum(np.abs(np.diff(np.r_[0.0, a]))) / T) if a.size else 0.0,
        "saturated_frac": float(np.mean(r.saturated)) if r.saturated.size else 0.0,
        "action_hf_share": high_freq_share(a, dt),
        # oscillation-sensitive metrics (#78): the delay-induced limit cycle sits at about 4.5-6 Hz
        "osc_band_share_2_8hz": band_share(a, dt, 2.0, 8.0),
        "dominant_freq_hz": dominant_freq(a, dt),
        "reversals_per_s": reversals_per_s(a, dt),
        "strong_reversals_per_s": strong_reversals_per_s(a, dt),
        "max_window_saturated_frac": max_window_fraction(r.saturated, int(round(1.0 / dt))),
        # DIAGNOSTIC ONLY: provisional, not independently validated chatter rule (safety plan, section 3a)
        "diag_provisional_chatter_trip_s": provisional_chatter_trip_time(a, dt),
        "energy_elec_J": float(np.sum(r.p_elec) * dt),
        "energy_copper_J": float(np.sum(r.p_copper) * dt),
        "return": float(np.sum(r.reward)),
    }


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for k successes out of n."""
    if n == 0:
        return (math.nan, math.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(results) -> dict:
    n = len(results)
    ok = [r for r in results if r.metrics["success"]]
    out = {"episodes": n, "successes": len(ok), "success_rate": len(ok) / n if n else math.nan,
           "success_ci95": wilson(len(ok), n)}

    def stat(key, pool):
        v = [r.metrics[key] for r in pool if r.metrics[key] is not None]
        return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(np.max(v))} if v else None

    for key in ("settle_time", "rms_theta_deg", "max_abs_theta_deg", "peak_omega", "final_omega", "effort",
                "total_variation_per_s", "action_hf_share", "saturated_frac", "energy_copper_J",
                "osc_band_share_2_8hz", "strong_reversals_per_s", "max_window_saturated_frac"):
        out[key] = stat(key, ok)
    out["diag_provisional_chatter_trips"] = sum(r.metrics.get("diag_provisional_chatter_trip_s") is not None for r in results)
    fails = [r for r in results if not r.metrics["success"]]
    out["failures"] = [dict(seed=r.seed, **r.label, fail_time=r.metrics["fail_time"],
                            beyond_ideal_bound=r.metrics.get("beyond_ideal_bound")) for r in fails]
    out["failures_beyond_ideal_bound"] = sum(r.metrics.get("beyond_ideal_bound") is True for r in fails)
    out["failures_controller_limited"] = sum(r.metrics.get("beyond_ideal_bound") is False for r in fails)
    out["failures_unclassified"] = sum(r.metrics.get("beyond_ideal_bound") is None for r in fails)
    return out


def max_recoverable(env, controller, theta_dot0=0.0, options=None, hi_deg=14.0, iters=12, steps=500):
    """Largest initial lean [deg] the controller recovers from (stays inside the limit for `steps`), by bisection.

    Deterministic only with a clean environment (no noise or randomisation); options are passed to reset().
    """
    lo, hi = 0.0, hi_deg
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        o = dict(options or {}, theta0=math.radians(mid), theta_dot0=theta_dot0, omega0=0.0, episode_steps=steps)
        lo, hi = (mid, hi) if run_episode(env, controller, 0, o).metrics["success"] else (lo, mid)
    return lo
