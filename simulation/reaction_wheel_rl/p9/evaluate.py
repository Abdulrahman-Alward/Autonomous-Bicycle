"""Evaluate P9 policies in simulation: long-horizon balancing and recovery from external pushes.

All numbers produced here are SIMULATION results with ESTIMATED P9 parameters (p9_estimate_v0.toml); they are not
hardware evidence. Policies are compared on identical seeds (paired), so differences are not seed noise.

Per-episode metrics (true simulator state; theta measured from the episode's true balance point theta_eq):
  survived, duration_s, max_lean_deg, sat_frac (|command| >= 0.98 of the duty limit), motor_limited_frac (rwp
  current/voltage limit active), final_w (mean |omega|/omega_nl over the last 1 s), peak_w, osc_2_8hz (share of command
  power at 2-8 Hz, rwrl.compare.band_share), strong_reversals_per_s.
Per push (pushes given in the reset options):
  recovered   the lean returned inside +-2 deg of theta_eq and stayed there for 1 s before the next push / the end
  recovery_s  time from the push to the start of that 1 s window (None if not recovered)
  max_lean_deg after the push (3 s window), overshoots (sign changes of the lean beyond +-0.5 deg in 3 s),
  sat_frac_2s (saturated share of the 2 s after the push)
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import pi_module
from .simenv import P9Env, env_and_p9_config, train_config

core = pi_module("p9_core")

SETTLE_DEG, SETTLE_HOLD_S, POST_WIN_S, OVERSHOOT_DEG = 2.0, 1.0, 3.0, 0.5
# 2 deg band: P9-fit v0 wanders about +-1-2 deg while balancing (hardware excerpt rl_073543, simulation), so a 1 deg
# band would score normal jitter as "not recovered".


class NumpyPolicy:
    """Deterministic exported actor (p9_core.Actor). obs_version 'v0' or 'v1' follows the input count."""

    def __init__(self, path, name=None):
        self.actor = core.Actor(str(path))
        self.obs = self.actor.obs_version
        self.name = name or Path(path).stem

    def __call__(self, obs):
        return self.actor(obs)


@dataclass
class Episode:
    seed: int
    theta: np.ndarray        # true lean minus theta_eq, deg
    w: np.ndarray            # omega / omega_nl (true)
    w_hat: np.ndarray
    sent: np.ndarray
    motor_limited: np.ndarray
    terminated: bool
    pushes: list
    dt: float
    metrics: dict = field(default_factory=dict)


def run_episode(env: P9Env, policy, seed: int, options=None, max_duty=1.0) -> Episode:
    import rwrl._rwp  # noqa: F401  (puts rwp on sys.path)
    from rwp.dynamics import equilibrium_angle
    obs, info = env.reset(seed=seed, options=options)
    th_eq = equilibrium_angle(env.env.p)
    pushes = [(k * env.env.dt, J) for k, J in info["pushes"]]
    TH, W, WH, U, ML = [], [], [], [], []
    ret = 0.0
    while True:
        a = max(-max_duty, min(max_duty, float(policy(obs))))
        obs, r, te, tr, inf = env.step([a])
        x = inf["true_state"]
        TH.append(math.degrees(x[0] - th_eq)); W.append(x[3] / env.env.omega_scale); WH.append(inf["w_hat"])
        U.append(a); ML.append(bool(inf["saturated"])); ret += r
        if te or tr:
            break
    ep = Episode(seed, np.array(TH), np.array(W), np.array(WH), np.array(U), np.array(ML), bool(te), pushes, env.env.dt)
    ep.metrics = episode_metrics(ep, max_duty)
    ep.metrics["return"] = ret
    return ep


def push_metrics(ep: Episode, t_push: float, t_next: float) -> dict:
    dt, th = ep.dt, ep.theta
    k0 = int(round(t_push / dt))
    k_end = min(len(th), int(round(t_next / dt)))
    hold = int(round(SETTLE_HOLD_S / dt))
    seg = np.abs(th[k0:k_end])
    rec = None
    inside = seg < SETTLE_DEG
    if inside.size >= hold:
        # first index i where inside[i:i+hold] is all True
        c = np.convolve(inside.astype(int), np.ones(hold, int), "valid")
        idx = np.nonzero(c == hold)[0]
        if idx.size:
            rec = float(idx[0] * dt)
    win = th[k0:min(len(th), k0 + int(round(POST_WIN_S / dt)))]
    s = np.sign(np.where(np.abs(win) > OVERSHOOT_DEG, win, 0.0))
    s = s[s != 0]
    sat = np.abs(ep.sent[k0:min(len(th), k0 + int(round(2.0 / dt)))]) >= 0.98
    return {"recovered": rec is not None, "recovery_s": rec, "max_lean_deg": float(np.abs(win).max()) if win.size else math.nan,
            "overshoots": int(np.sum(s[1:] != s[:-1])) if s.size > 1 else 0,
            "sat_frac_2s": float(sat.mean()) if sat.size else math.nan, "fell_before_end": ep.terminated and k_end >= len(th)}


def episode_metrics(ep: Episode, max_duty=1.0) -> dict:
    from rwrl.compare import band_share, strong_reversals_per_s
    dt, n = ep.dt, len(ep.theta)
    last = max(1, int(round(1.0 / dt)))
    m = {"survived": not ep.terminated, "duration_s": n * dt, "max_lean_deg": float(np.abs(ep.theta).max()),
         "sat_frac": float(np.mean(np.abs(ep.sent) >= 0.98 * max_duty)), "motor_limited_frac": float(ep.motor_limited.mean()),
         "final_w": float(np.abs(ep.w[-last:]).mean()), "peak_w": float(np.abs(ep.w).max()),
         "osc_2_8hz": float(band_share(ep.sent, dt, 2.0, 8.0)), "strong_reversals_per_s": float(strong_reversals_per_s(ep.sent, dt)),
         "rms_lean_deg": float(np.sqrt(np.mean(ep.theta[n // 2:] ** 2)))}
    pm = []
    for i, (t, J) in enumerate(ep.pushes):
        t_next = ep.pushes[i + 1][0] if i + 1 < len(ep.pushes) else n * dt
        if t < n * dt:
            pm.append(dict(t=t, J=J, **push_metrics(ep, t, t_next)))
    m["pushes"] = pm
    return m


# ---------------------------------------------------------------------------------------------------------------- suites
def load_suite(path) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def suite_jobs(spec: dict):
    """Expand a suite spec into (name, seed, options, overrides) jobs; deterministic."""
    jobs = []
    for name, s in spec["suites"].items():
        rng = np.random.default_rng(s["seed_start"])
        n = int(s["episodes"])
        for i in range(n):
            seed = int(s["seed_start"] + i)
            opts = {}
            if s.get("bias_max_deg", None) is not None:
                b = float(rng.uniform(-1, 1) * s["bias_max_deg"])
                opts["theta_bias"] = math.radians(b)
            if "push_levels" in s:
                lvl = s["push_levels"][i % len(s["push_levels"])]
                sign = 1.0 if (i // len(s["push_levels"])) % 2 == 0 else -1.0
                opts["pushes"] = [(float(s["push_time_s"]), sign * float(lvl))]
            elif s.get("push_rate_hz", 0) > 0:
                t, P = 0.0, []
                while True:
                    t += rng.exponential(1.0 / s["push_rate_hz"])
                    if t >= s["seconds"] - 2.0:
                        break
                    if t >= 1.0:
                        P.append((t, float(rng.uniform(-1, 1) * s["push_max"])))
                opts["pushes"] = P
            else:
                opts["pushes"] = []
            jobs.append((name, seed, opts))
    return jobs


_ENV_CACHE = {}


def _env_for(suite_name, spec, obs):
    key = (suite_name, obs)
    if key not in _ENV_CACHE:
        s = spec["suites"][suite_name]
        tc = train_config(Path(spec["base_config"]) if Path(spec["base_config"]).is_absolute()
                          else Path(__file__).resolve().parents[1] / "configs" / spec["base_config"])
        cfg, _ = env_and_p9_config(tc)
        cfg = dict(cfg)
        cfg["sim"] = dict(cfg["sim"], episode_steps=int(round(s["seconds"] / cfg["sim"]["dt"])))
        cfg["disturbance"] = dict(cfg["disturbance"], push_prob=0.0)          # pushes only from the suite spec
        cfg["sensors"] = dict(cfg["sensors"], theta_bias_max_deg=float(s.get("env_bias_max_deg", cfg["sensors"]["theta_bias_max_deg"])))
        _ENV_CACHE[key] = P9Env(cfg, {"obs": obs})
    return _ENV_CACHE[key]


def _run_job(args):
    spec, policy_path, (name, seed, opts) = args
    pol = NumpyPolicy(policy_path)
    env = _env_for(name, spec, pol.obs)
    ep = run_episode(env, pol, seed, dict(opts), max_duty=float(spec.get("max_duty", 1.0)))
    return name, seed, ep.metrics


def evaluate(spec: dict, policy_path, pool=None, suites=None):
    jobs = [j for j in suite_jobs(spec) if suites is None or j[0] in suites]
    args = [(spec, str(policy_path), j) for j in jobs]
    rows = pool.map(_run_job, args, chunksize=4) if pool is not None else [_run_job(a) for a in args]
    out = {}
    for name, seed, m in rows:
        out.setdefault(name, []).append(dict(seed=seed, **m))
    return out


def summarize(rows: list) -> dict:
    a = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    P = [p for r in rows for p in r["pushes"]]
    s = {"episodes": len(rows), "survival": float(a("survived").mean()), "median_duration_s": float(np.median(a("duration_s"))),
         "reach_30s": float(np.mean(a("duration_s") >= 30.0 - 1e-9)), "max_lean_deg_median": float(np.median(a("max_lean_deg"))),
         "sat_frac_mean": float(a("sat_frac").mean()), "motor_limited_frac_mean": float(a("motor_limited_frac").mean()),
         "final_w_median": float(np.median(a("final_w"))), "osc_2_8hz_mean": float(a("osc_2_8hz").mean()),
         "strong_reversals_per_s_mean": float(a("strong_reversals_per_s").mean())}
    if P:
        rec = [p for p in P if p["recovered"]]
        s.update({"pushes": len(P), "push_recovered": len(rec) / len(P),
                  "recovery_s_median": float(np.median([p["recovery_s"] for p in rec])) if rec else None,
                  "recovery_s_p90": float(np.percentile([p["recovery_s"] for p in rec], 90)) if rec else None,
                  "push_max_lean_median": float(np.median([p["max_lean_deg"] for p in P])),
                  "push_overshoots_mean": float(np.mean([p["overshoots"] for p in P])),
                  "push_sat_frac_2s_mean": float(np.nanmean([p["sat_frac_2s"] for p in P]))})
    return s


def by_level(rows: list) -> dict:
    out = {}
    for r in rows:
        for p in r["pushes"]:
            out.setdefault(round(abs(p["J"]), 6), []).append(p)
    res = {}
    for J, P in sorted(out.items()):
        rec = [p for p in P if p["recovered"]]
        res[J] = {"n": len(P), "recovered": len(rec) / len(P),
                  "recovery_s_median": float(np.median([p["recovery_s"] for p in rec])) if rec else None,
                  "max_lean_median": float(np.median([p["max_lean_deg"] for p in P])),
                  "overshoots_mean": float(np.mean([p["overshoots"] for p in P])),
                  "sat_frac_2s_mean": float(np.nanmean([p["sat_frac_2s"] for p in P]))}
    return res


def paired_bootstrap(x, y, n_boot=10_000, seed=0, stat=np.mean):
    """CI95 of stat(y - x) over paired episodes (same seeds). Returns (estimate, lo, hi)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = y - x
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    bs = stat(d[idx], axis=1)
    return float(stat(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def episode_score(r) -> float:
    """Per-episode score for paired tests: balanced seconds, plus push recoveries (0/1 each) when pushes exist."""
    return r["duration_s"]
