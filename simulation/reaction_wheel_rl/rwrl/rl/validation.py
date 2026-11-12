"""Validation episodes on the TRAINING distribution with validation seeds (never the E1-E9 suite).

Runs the exported numpy actor in worker processes; this module deliberately
imports neither torch nor stable-baselines3 so workers start quickly.
"""
from __future__ import annotations

import json

import numpy as np

_ENVS = {}   # one environment per distinct configuration (a single cached env broke when configs changed in-process)


def _worker_env(cfg):
    key = json.dumps(cfg, sort_keys=True, default=str)
    if key not in _ENVS:
        from ..env import ReactionWheelBalanceEnv
        _ENVS[key] = ReactionWheelBalanceEnv(config=cfg)
    return _ENVS[key]


def run_one(args):
    cfg, actor, seed = args
    from ..evaluate import run_episode
    from .policy import NumpyPolicy
    r = run_episode(_worker_env(cfg), NumpyPolicy(actor), seed)
    m = r.metrics
    row = {k: m[k] for k in ("success", "return", "final_omega", "peak_omega", "total_variation_per_s",
                             "saturated_frac", "energy_copper_J", "rms_theta_deg", "duration",
                             "osc_band_share_2_8hz", "strong_reversals_per_s", "max_window_saturated_frac")}
    row["chatter_diag_trip"] = m["diag_provisional_chatter_trip_s"] is not None   # provisional rule, diagnostic only
    return row


def aggregate(rows) -> dict:
    a = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731
    return {"episodes": len(rows), "success_rate": float(a("success").mean()), "mean_return": float(a("return").mean()),
            "mean_final_omega": float(a("final_omega").mean()), "p95_peak_omega": float(np.percentile(a("peak_omega"), 95)),
            "mean_action_tv": float(a("total_variation_per_s").mean()),
            "mean_saturated_frac": float(a("saturated_frac").mean()),
            "mean_copper_J": float(a("energy_copper_J").mean()), "mean_rms_theta_deg": float(a("rms_theta_deg").mean()),
            "mean_duration_s": float(a("duration").mean()),
            # oscillation-sensitive metrics (#78); the chatter count is a DIAGNOSTIC of the provisional rule only
            "mean_osc_band_share_2_8hz": float(a("osc_band_share_2_8hz").mean()),
            "mean_strong_reversals_per_s": float(a("strong_reversals_per_s").mean()),
            "mean_max_window_saturated_frac": float(a("max_window_saturated_frac").mean()),
            "frac_chatter_diag_trips": float(a("chatter_diag_trip").mean())}


def validate(actor, cfg, seeds, pool=None) -> dict:
    jobs = [(cfg, actor, s) for s in seeds]
    rows = pool.map(run_one, jobs) if pool is not None else [run_one(j) for j in jobs]
    return aggregate(rows)
