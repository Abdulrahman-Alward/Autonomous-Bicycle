"""Run the scenario suite for several controllers on identical episodes."""
from __future__ import annotations

import math

from .env import ReactionWheelBalanceEnv
from .evaluate import run_episode, summarize
from .feasibility import episode_bound
from .scenarios import build, resolve_options


def run_suite(controller_factories: dict, quick=False, only=None, config_path=None):
    """controller_factories: name -> f(env) -> controller. Returns {scenario: {controller: [EpisodeResult]}}."""
    out = {}
    for name, sc in build(quick).items():
        if only and name not in only:
            continue
        env = ReactionWheelBalanceEnv(config_path=config_path, overrides=sc["overrides"])
        steps = int(round(sc["horizon_s"] / env.dt))
        out[name] = {}
        for cname, factory in controller_factories.items():
            ctrl = factory(env)            # design-time information only
            res = []
            for seed, opts, label in sc["episodes"]:
                o = resolve_options(opts, env.nominal)
                o["episode_steps"] = steps
                r = run_episode(env, ctrl, seed, o, label)
                classify_failure(r, env)
                res.append(r)
            out[name][cname] = res
    return out


def summarize_suite(results):
    return {sc: {c: summarize(r) for c, r in per.items()} for sc, per in results.items()}


def classify_failure(r, env):
    """For a failed episode that started leaning, record whether ANY controller could have recovered.

    beyond_ideal_bound = True: the start exceeds the bang-bang reference for that episode's
    parameters, rate and delay (unrecoverable even with perfect knowledge).
    False: recoverable in principle, so the failure is due to the controller (or to bias,
    noise, deadband and pushes, which the bound ignores). Only these can be improved by RL.
    """
    r.metrics["ideal_bound_deg"] = r.metrics["beyond_ideal_bound"] = None
    if r.metrics["success"] or r.episode["theta0"] == 0 or r.episode.get("push"):
        return
    b = episode_bound(r.episode, env.mode, env.dt)
    r.metrics["ideal_bound_deg"] = b
    r.metrics["beyond_ideal_bound"] = abs(math.degrees(r.episode["theta0"])) > b
