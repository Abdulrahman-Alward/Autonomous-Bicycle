"""Evaluate the reward-ablation experiment (variants A, B, C) on VALIDATION seeds only.

    .venv/bin/python scripts/eval_reward_ablation.py            # -> results/reward_ablation/

Never runs the held-out E1-E9 suite. Every controller runs the same episodes (same seeds, so the
same randomised parameters, noise, bias and pushes):
  * validation set: 100 x 10 s episodes, seeds 900000-900099 (training distribution)
  * drift check:    100 x 30 s episodes, seeds 900100-900199 (training distribution, longer)

Controllers: PPO variants A, B, C (final.zip = primary, best.zip = secondary), the 200k pilot
(best and final, for the learning-rate-bug comparison) and the classical baselines with their
controllers unchanged (tuned LQR, low-pass LQR, LQG). PPO runs through the exported numpy actor
(parity with SB3 deterministic inference verified by scripts/export_policy.py and tests).

Physical metrics do not depend on any reward. Returns are reported separately under each
reward function (A, B and C), computed from the same trajectories, and labelled as such.
ALL RESULTS ARE ILLUSTRATIVE (simulation only, illustrative parameters).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl.compare import mcnemar_exact  # noqa: E402
from rwrl.config import override  # noqa: E402
from rwrl.evaluate import wilson  # noqa: E402
from rwrl.reward import Reward  # noqa: E402
from rwrl.rl.train import env_config, load_train_config, validation_seeds  # noqa: E402
from rwrl.scenarios import EVAL_SEED_BASE  # noqa: E402

ABLATION = tomllib.loads((HERE / "configs" / "reward_ablation.toml").read_text())
VARIANTS = ("A", "B", "C")
OMEGA_HIGH = 200.0           # rad/s: report the share of episodes ending above this wheel speed
DRIFT_T0 = 2.0               # s: drift slope fitted from here to the end (after the initial recovery)


# ---------------------------------------------------------------- episode runner (worker side)
class RewardProbe:
    """Thin wrapper that scores every step under the A, B and C reward functions (true state, same trajectory)."""

    def __init__(self, env):
        self.env = env
        self.rewards = {v: Reward(override(env.cfg, {"reward": ABLATION["variants"][v]["reward"]}), env.omega_scale)
                        for v in VARIANTS}

    def __getattr__(self, k):
        return getattr(self.env, k)

    def reset(self, **kw):
        out = self.env.reset(**kw)
        for R in self.rewards.values():
            R.set_episode(self.env.p)
        self.a_prev, self.ret = 0.0, {v: 0.0 for v in VARIANTS}
        return out

    def step(self, action):
        obs, r, term, trunc, inf = self.env.step(action)
        for v, R in self.rewards.items():
            self.ret[v] += R(inf["true_state"], inf["action"], self.a_prev, term)
        self.a_prev = inf["action"]
        return obs, r, term, trunc, inf


_ENVS = {}


def _env(cfg_key, cfg):
    if cfg_key not in _ENVS:
        from rwrl.env import ReactionWheelBalanceEnv
        _ENVS[cfg_key] = RewardProbe(ReactionWheelBalanceEnv(config=cfg))
    return _ENVS[cfg_key]


def _controller(spec, env):
    name, kind, kw = spec
    if kind == "actor":
        from rwrl.rl.policy import NumpyPolicy
        c = NumpyPolicy(kw["actor"])
        c.name = name
        return c
    from rwrl.registry import make_controller
    return make_controller(spec, env)


def run_one(job):
    set_name, cfg, spec, seed = job
    from rwrl.evaluate import run_episode
    env = _env(set_name, cfg)
    ctrl = _controller(spec, env.env)
    r = run_episode(env, ctrl, seed)
    m = r.metrics
    p, ep = r.episode["params"], r.episode
    t, w = r.t, r.omega
    k = t >= DRIFT_T0
    slope = float(np.polyfit(t[k], w[k], 1)[0]) if k.sum() > 10 else math.nan
    half = t >= t[-1] / 2
    row = {"set": set_name, "controller": spec[0], "seed": seed, "success": bool(m["success"]),
           "duration_s": m["duration"], "fail_time_s": m["fail_time"], "final_omega": m["final_omega"],
           "peak_omega": m["peak_omega"], "drift_slope": slope, "rms_theta_deg": m["rms_theta_deg"],
           "mean_theta_deg_2nd_half": float(np.degrees(np.mean(r.theta[half]))),
           "theta_eq_deg": math.degrees(math.atan2(p.y_c, p.h)), "theta_bias_deg": math.degrees(ep["theta_bias"]),
           "tv_per_s": m["total_variation_per_s"], "hf_share": m["action_hf_share"],
           "saturated_frac": m["saturated_frac"], "copper_J": m["energy_copper_J"], "elec_J": m["energy_elec_J"],
           "env_return": m["return"], **{f"return_{v}": env.ret[v] for v in VARIANTS},
           "omega_trace": np.abs(w[::10]).astype(np.float32).tolist()}
    return row


# ---------------------------------------------------------------- aggregation
def _med(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(v)) if v else math.nan


def _pct(v, q):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.percentile(v, q)) if v else math.nan


def lean_fit(rows):
    """Least squares over successful episodes: mean true lean = a*theta_eq + b*bias + c (LQR leans fully: a ~ 1)."""
    ok = [r for r in rows if r["success"]]
    if len(ok) < 5:
        return {"lean_fraction": math.nan, "bias_coef": math.nan}
    X = np.array([[r["theta_eq_deg"], r["theta_bias_deg"], 1.0] for r in ok])
    y = np.array([r["mean_theta_deg_2nd_half"] for r in ok])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"lean_fraction": float(coef[0]), "bias_coef": float(coef[1])}


def summarize(rows):
    n, ok = len(rows), [r for r in rows if r["success"]]
    lo, hi = wilson(len(ok), n)
    fails = [r for r in rows if not r["success"]]
    s = {"episodes": n, "successes": len(ok), "success_rate": len(ok) / n, "ci95": (lo, hi),
         "mean_duration_s": float(np.mean([r["duration_s"] for r in rows])),
         "median_fail_time_s": _med([r["fail_time_s"] for r in fails]),
         "final_omega_median": _med([r["final_omega"] for r in ok]), "final_omega_p90": _pct([r["final_omega"] for r in ok], 90),
         "share_final_omega_gt_200": float(np.mean([r["final_omega"] > OMEGA_HIGH for r in ok])) if ok else math.nan,
         "abs_drift_median": _med([abs(r["drift_slope"]) for r in ok]),
         "abs_drift_p90": _pct([abs(r["drift_slope"]) for r in ok], 90),
         "peak_omega_p95": _pct([r["peak_omega"] for r in rows], 95),
         "saturated_frac_median": _med([r["saturated_frac"] for r in ok]),
         "saturated_frac_mean_all": float(np.mean([r["saturated_frac"] for r in rows])),
         "copper_J_median": _med([r["copper_J"] for r in ok]), "tv_median": _med([r["tv_per_s"] for r in ok]),
         "hf_share_median": _med([r["hf_share"] for r in ok]), "rms_theta_median": _med([r["rms_theta_deg"] for r in ok]),
         **lean_fit(rows),
         **{f"mean_return_{v}": float(np.mean([r[f"return_{v}"] for r in rows])) for v in VARIANTS}}
    return s


def paired(rows_a, rows_b):
    sb = {r["seed"]: r["success"] for r in rows_b}
    b = sum(1 for r in rows_a if r["success"] and not sb[r["seed"]])
    c = sum(1 for r in rows_a if not r["success"] and sb[r["seed"]])
    return {"a_only": b, "b_only": c, "p_value": mcnemar_exact(b, c)}


# ---------------------------------------------------------------- learning-rate evidence
def lr_evidence(run_dir):
    import torch
    from stable_baselines3 import PPO
    out = {}
    pilot = HERE / "runs" / "ppo" / "pilot" / "seed_0"
    if pilot.exists():
        out["pilot"] = {f: PPO.load(pilot / f"{f}.zip", device="cpu").policy.optimizer.param_groups[0]["lr"]
                        for f in ("best", "final")}
    for v in VARIANTS:
        d = run_dir / v / "seed_0"
        if not (d / "final.zip").exists():
            continue
        run = json.loads((d / "run.json").read_text())
        final = PPO.load(d / "final.zip", device="cpu")
        ckpts = sorted((d / "checkpoints").glob("step_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
        last = PPO.load(ckpts[-1], device="cpu")
        same = all(torch.equal(a, b) for a, b in zip(final.policy.state_dict().values(), last.policy.state_dict().values()))
        out[v] = {"timesteps_requested": run["timesteps_requested"], "timesteps_done": run["timesteps_done"],
                  "updates": len(run["lr_history"]), "min_optimizer_lr": run["min_optimizer_lr"],
                  "last_update_lr": run["lr_history"][-1][1], "final_zip_lr": final.policy.optimizer.param_groups[0]["lr"],
                  "last_checkpoint": ckpts[-1].name,
                  "final_weights_equal_last_checkpoint": bool(same)}
    return out


# ---------------------------------------------------------------- main
def controller_specs(run_dir, include_best=True):
    from stable_baselines3 import PPO
    from rwrl.registry import baseline_specs
    from rwrl.rl.export import extract_actor
    specs = []
    for v in VARIANTS:
        for which in (("final", "best") if include_best else ("final",)):
            path = run_dir / v / "seed_0" / f"{which}.zip"
            if path.exists():
                specs.append((f"ppo_{v}_{which}", "actor", {"actor": extract_actor(PPO.load(path, device="cpu"))}))
    pilot = HERE / "runs" / "ppo" / "pilot" / "seed_0"
    for which in ("best", "final"):
        if (pilot / f"{which}.zip").exists():
            specs.append((f"pilot_{which}", "actor", {"actor": extract_actor(PPO.load(pilot / f"{which}.zip", device="cpu"))}))
    keep = {"lqr_tuned", "lqr_lowpass", "lqg"}
    specs += [s for s in baseline_specs() if s[0] in keep]
    return specs


def fmt(x, d=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def write_report(out, summ, pairs, lr, sets):
    L = ["# Reward ablation (A / B / C), validation seeds only",
         "", "**ILLUSTRATIVE: simulation with illustrative parameters. Not evidence of real-world performance.**",
         "Deviation from the pre-registered plan: see configs/reward_ablation.toml. E1-E9 were not run.",
         "One training seed (0) per variant, 1M steps each: differences between variants are single-seed results.", ""]
    for set_name, info in sets.items():
        L += [f"## {set_name}: {info}", "",
              "Physical metrics (reward-independent). Wheel-speed, smoothness, saturation and energy columns: "
              "successful episodes only (median unless stated). lean frac = fitted share of the true balance point "
              "the controller leans to (1 = fully).", "",
              "| controller | success (95% CI) | mean survival s | median fail s | final abs omega med / p90 | "
              "share > 200 rad/s | abs drift rad/s^2 med / p90 | peak omega p95 | saturated med | copper J med | "
              "TV /s med | HF share med | rms lean deg | lean frac |",
              "|---" * 14 + "|"]
        for c, s in summ[set_name].items():
            L.append(f"| {c} | {s['successes']}/{s['episodes']} ({fmt(s['ci95'][0])}-{fmt(s['ci95'][1])}) | "
                     f"{fmt(s['mean_duration_s'], 1)} | {fmt(s['median_fail_time_s'], 1)} | "
                     f"{fmt(s['final_omega_median'], 1)} / {fmt(s['final_omega_p90'], 1)} | "
                     f"{fmt(s['share_final_omega_gt_200'])} | {fmt(s['abs_drift_median'])} / {fmt(s['abs_drift_p90'])} | "
                     f"{fmt(s['peak_omega_p95'], 0)} | {fmt(s['saturated_frac_median'], 3)} | {fmt(s['copper_J_median'], 1)} | "
                     f"{fmt(s['tv_median'], 1)} | {fmt(s['hf_share_median'])} | {fmt(s['rms_theta_median'])} | "
                     f"{fmt(s['lean_fraction'])} |")
        L += ["", "Mean episode return of each controller under each reward function "
              "(same trajectories; reward A = original pre-registered, B = equilibrium-aware, C = omega/50):", "",
              "| controller | return under reward A | under reward B | under reward C |", "|---|---|---|---|"]
        for c, s in summ[set_name].items():
            L.append(f"| {c} | {fmt(s['mean_return_A'], 1)} | {fmt(s['mean_return_B'], 1)} | {fmt(s['mean_return_C'], 1)} |")
        L += ["", "Paired success (exact McNemar; a_only = first succeeds, second fails):", ""]
        for k, v in pairs[set_name].items():
            L.append(f"* {k}: {v['a_only']} vs {v['b_only']}, p = {v['p_value']:.3g}")
        L.append("")
    L += ["## Learning-rate fix", "", "```", json.dumps(lr, indent=1), "```", ""]
    (out / "summary.md").write_text("\n".join(L))


def plot_traces(out, rows_by, set_name, controllers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rwrl.plots import BANNER
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for i, c in enumerate(controllers):
        traces = [r["omega_trace"] for r in rows_by[c] if r["success"]]
        if not traces:
            continue
        T = np.array(traces)
        t = np.arange(T.shape[1]) * 0.1
        ax.plot(t, np.median(T, 0), color=f"C{i}", label=f"{c} (median, n={len(traces)})")
        ax.fill_between(t, np.percentile(T, 10, 0), np.percentile(T, 90, 0), color=f"C{i}", alpha=0.12)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("|wheel speed| [rad/s]")
    ax.set_title(f"{set_name}: wheel speed in successful episodes (band: 10-90 %)\n{BANNER}", color="firebrick", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(out / f"omega_{set_name}.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs" / "ppo" / ABLATION["experiment"]["run_name"]))
    ap.add_argument("--out", default=str(HERE / "results" / "reward_ablation"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=None, help="limit episodes per set (smoke tests)")
    a = ap.parse_args(argv)
    run_dir, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tc = load_train_config()
    base = env_config(tc)                                     # training env, reward A (dynamics identical for all)
    d = ABLATION["drift_check"]
    val_seeds = validation_seeds(tc)
    drift_seeds = list(range(d["seed_start"], d["seed_start"] + d["episodes"]))
    if a.episodes:
        val_seeds, drift_seeds = val_seeds[: a.episodes], drift_seeds[: a.episodes]
    assert max(val_seeds + drift_seeds) < EVAL_SEED_BASE and not set(val_seeds) & set(drift_seeds)
    sets = {"validation_10s": (base, val_seeds), "drift_30s": (override(base, {"sim": {"episode_steps": d["episode_steps"]}}), drift_seeds)}
    specs = controller_specs(run_dir)
    names = [s[0] for s in specs]
    print("controllers:", names, flush=True)

    jobs = [(sn, cfg, spec, s) for sn, (cfg, seeds) in sets.items() for spec in specs for s in seeds]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(run_one, jobs, chunksize=4)

    summ, pairs, rows_by_set = {}, {}, {}
    for sn in sets:
        by = {c: [r for r in rows if r["set"] == sn and r["controller"] == c] for c in names}
        rows_by_set[sn] = by
        for c, rs in by.items():           # the probe's reward A must equal the environment's own reward
            assert all(abs(r["return_A"] - r["env_return"]) < 1e-9 for r in rs), c
        summ[sn] = {c: summarize(rs) for c, rs in by.items()}
        pp = {}
        for x, y in (("ppo_B_final", "ppo_A_final"), ("ppo_C_final", "ppo_A_final"), ("ppo_B_final", "ppo_C_final"),
                     ("ppo_A_final", "lqr_tuned"), ("ppo_B_final", "lqr_tuned"), ("ppo_C_final", "lqr_tuned"),
                     ("ppo_A_final", "pilot_final"), ("pilot_best", "pilot_final")):
            if x in by and y in by:
                pp[f"{x} vs {y}"] = paired(by[x], by[y])
        pairs[sn] = pp
        plot_traces(out, by, sn, [c for c in names if c.endswith("_final") and c.startswith("ppo")] + ["pilot_final", "lqr_tuned"])

    lr = lr_evidence(run_dir)
    info = {"validation_10s": f"{len(val_seeds)} x 10 s, seeds {val_seeds[0]}-{val_seeds[-1]}",
            "drift_30s": f"{len(drift_seeds)} x 30 s, seeds {drift_seeds[0]}-{drift_seeds[-1]}"}
    write_report(out, summ, pairs, lr, info)
    (out / "summary.json").write_text(json.dumps({"sets": info, "summary": summ, "paired": pairs, "learning_rate": lr,
                                                  "illustrative": True, "e1_e9_run": False}, indent=1, default=str))
    keys = [k for k in rows[0] if k != "omega_trace"]
    with open(out / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}/summary.md", flush=True)


if __name__ == "__main__":
    main()
