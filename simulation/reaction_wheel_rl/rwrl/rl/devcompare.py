"""Development comparison for the provisional v2 retraining (#79): v1 vs v2 PPO, tuned LQR and LQG.

PROVISIONAL, SIMULATION ONLY, ILLUSTRATIVE PROTOTYPE PARAMETERS.

Runs ONCE on a finished, already-selected main v2 run, on the development seeds of configs/retrain_v2.toml
(never the selection seeds, never E1-E9 or the robustness suite). Its results are never used to tune,
retrain or reselect any model. Every controller runs on exactly the same episodes: each policy gets the
environment with its own command-history length (5 or 6 inputs), which leaves every random draw unchanged.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from ..compare import mcnemar_exact
from ..evaluate import wilson
from .selection import (LABEL, METRICS, ROOT, _map, check_v2_run, config_for_obs_dim, development_seeds,
                        load_retrain_config)

SUMMARY_METRICS = ("return", "final_omega", "peak_omega", "rms_theta_deg", "energy_copper_J", "saturated_frac",
                   "max_window_saturated_frac", "strong_reversals_per_s", "osc_band_share_2_8hz", "dominant_freq_hz",
                   "total_variation_per_s", "action_hf_share", "chatter_diag_trip")


def condition_options(cond, episode_steps=None) -> dict:
    o = {k: v for k, v in cond.items() if k != "name"}
    if "delay" in o:
        o["delay"] = int(o["delay"])
    if episode_steps:
        o["episode_steps"] = int(episode_steps)
    return o


def build_jobs(controllers, cfg, rc, seeds=None, episode_steps=None):
    """controllers: name -> ("actor", actor) or ("baseline", name); cfg: the v2 environment of the run."""
    seeds = seeds if seeds is not None else development_seeds(rc)
    jobs = []
    for name, ctrl in controllers.items():
        c = config_for_obs_dim(cfg, ctrl[1]["obs_dim"]) if ctrl[0] == "actor" else cfg   # baselines: run environment
        for cond in rc["development"]["conditions"]:
            o = condition_options(cond, episode_steps)
            jobs += [(c, ctrl, s, o, {"controller": name, "condition": cond["name"]}) for s in seeds]
    return jobs


def summarize(rows) -> dict:
    out = {}
    for (ctrl, cond) in sorted({(r["controller"], r["condition"]) for r in rows}):
        rr = [r for r in rows if r["controller"] == ctrl and r["condition"] == cond]
        k = int(sum(r["success"] for r in rr))
        out.setdefault(ctrl, {})[cond] = {"episodes": len(rr), "successes": k, "success_rate": k / len(rr),
                                          "success_ci95": wilson(k, len(rr)),
                                          **{m: float(np.mean([r[m] for r in rr])) for m in SUMMARY_METRICS}}
    return out


def _paired(rows, a, b, cond):
    """Episode-paired comparison of controller groups a and b (lists of names, matched by position)."""
    idx = {(r["controller"], r["condition"], r["seed"]): r for r in rows}
    pairs = [(idx[(x, cond, s)], idx[(y, cond, s)]) for x, y in zip(a, b)
             for s in sorted({r["seed"] for r in rows}) if (x, cond, s) in idx and (y, cond, s) in idx]
    bb = sum(1 for p, q in pairs if p["success"] and not q["success"])
    cc = sum(1 for p, q in pairs if q["success"] and not p["success"])
    d = np.array([p["energy_copper_J"] - q["energy_copper_J"] for p, q in pairs if p["success"] and q["success"]])
    out = {"pairs": len(pairs), "a_only_success": bb, "b_only_success": cc, "mcnemar_p": mcnemar_exact(bb, cc)}
    if d.size >= 3:
        rng = np.random.default_rng(0)
        boots = np.median(d[rng.integers(0, d.size, (2000, d.size))], axis=1)
        out["energy_median_diff_J"] = float(np.median(d))
        out["energy_median_diff_ci95"] = [float(x) for x in np.percentile(boots, [2.5, 97.5])]
    return out


def hypotheses(summ, v1, v2, selection) -> dict:
    """Evaluate the pre-registered hypotheses of retrain_v2.toml exactly as written (no other tests)."""
    med = lambda names, cond, m: float(np.median([summ[n][cond][m] for n in names]))  # noqa: E731
    pool = lambda names, cond, m: float(np.mean([summ[n][cond][m] for n in names]))   # noqa: E731
    h1 = {"v1_median_window_sat": med(v1, "C4_delay3", "max_window_saturated_frac"),
          "v2_median_window_sat": med(v2, "C4_delay3", "max_window_saturated_frac"),
          "v1_median_energy_J": med(v1, "C4_delay3", "energy_copper_J"),
          "v2_median_energy_J": med(v2, "C4_delay3", "energy_copper_J")}
    h1["supported"] = bool(h1["v2_median_window_sat"] < h1["v1_median_window_sat"]
                           and h1["v2_median_energy_J"] < h1["v1_median_energy_J"])
    h2 = {"v1_pooled_success": pool(v1, "C1_v1_conditions", "success_rate"),
          "v2_pooled_success": pool(v2, "C1_v1_conditions", "success_rate"),
          "v1_pooled_energy_J": pool(v1, "C1_v1_conditions", "energy_copper_J"),
          "v2_pooled_energy_J": pool(v2, "C1_v1_conditions", "energy_copper_J")}
    h2["supported"] = bool(h2["v2_pooled_success"] >= h2["v1_pooled_success"] - 0.02 - 1e-9
                           and h2["v2_pooled_energy_J"] <= 1.2 * h2["v1_pooled_energy_J"])
    n_ok = sum(1 for s in selection.values() if not s["fallback"])
    h3 = {"seeds_passing_without_fallback": n_ok, "seeds": len(selection), "supported": bool(n_ok >= 3)}
    return {"H1": h1, "H2": h2, "H3": h3}


def compare(run_dir, rc=None, runs_root=None, results_root=None, pool=None, seeds=None, episode_steps=None,
            require_main=True) -> dict:
    from stable_baselines3 import PPO
    from .export import extract_actor
    rc = rc or load_retrain_config()
    run_dir = Path(run_dir)
    runs_root = Path(runs_root or ROOT / "runs" / "ppo")
    sds = check_v2_run(run_dir)
    if require_main:
        want = {f"seed_{s}" for s in rc["training"]["main_seeds"]}
        if run_dir.name != rc["training"]["main_run"] or {p.name for p in sds} != want:
            raise PermissionError("the development comparison runs only on the complete main v2 run")
        short = [p.name for p in sds if json.loads((p / "run.json").read_text())["timesteps_done"] < rc["training"]["main_timesteps"]]
        if short:
            raise PermissionError(f"seeds {short} did not finish the main training budget")
    missing = [p.name for p in sds if not (p / "selection.json").exists()]
    if missing:
        raise RuntimeError(f"select checkpoints first (frozen rule): {missing} have no selection.json")
    out = Path(results_root or ROOT / "results" / "retrain_v2") / "comparison" / run_dir.name
    if out.exists():
        raise FileExistsError(f"{out} exists: the development comparison runs once")
    cfg = json.loads((sds[0] / "run.json").read_text())["env_config"]
    load = lambda p: ("actor", extract_actor(PPO.load(p, device="cpu")))  # noqa: E731
    ctrls, v1, v2, v2b, selection = {}, [], [], [], {}
    for sd in sds:
        s = sd.name.split("_")[1]
        ctrls[f"v2_selected_s{s}"] = load(sd / "selected.zip"); v2.append(f"v2_selected_s{s}")
        ctrls[f"v2_best_s{s}"] = load(sd / "best.zip"); v2b.append(f"v2_best_s{s}")
        selection[sd.name] = json.loads((sd / "selection.json").read_text())
    for sd in sorted((runs_root / rc["development"]["v1_run"]).glob("seed_*")):
        s = sd.name.split("_")[1]
        ctrls[f"v1_s{s}"] = load(sd / "best.zip"); v1.append(f"v1_s{s}")      # read only
    for b in rc["development"]["baselines"]:
        ctrls[b] = ("baseline", b)
    t0 = time.perf_counter()
    rows = _map(build_jobs(ctrls, cfg, rc, seeds, episode_steps), pool)
    summ = summarize(rows)
    conds = [c["name"] for c in rc["development"]["conditions"]]
    n = min(len(v1), len(v2))
    paired = {c: {"v2_selected_vs_v1": _paired(rows, v2[:n], v1[:n], c),
                  "v2_selected_vs_lqr_tuned": _paired(rows, v2, ["lqr_tuned"] * len(v2), c)} for c in conds}
    result = {"label": LABEL, "run": run_dir.name, "seeds": [min(r["seed"] for r in rows), max(r["seed"] for r in rows)],
              "conditions": rc["development"]["conditions"], "groups": {"v1": v1, "v2_selected": v2, "v2_best": v2b},
              "summary": summ, "paired": paired, "hypotheses": hypotheses(summ, v1, v2, selection),
              "selection": {k: {"selected": v["selected"], "fallback": v["fallback"]} for k, v in selection.items()},
              "eval_seconds": time.perf_counter() - t0,
              "note": "Development comparison, run once; never used to tune, retrain or reselect. Not the held-out evaluation (#80)."}
    out.mkdir(parents=True)
    with open(out / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "report.md").write_text(report_md(result))
    return result


def report_md(res) -> str:
    L = [f"# Development comparison: v1 vs v2 PPO ({res['run']})", "", f"**{res['label']}**", "", res["note"], ""]
    for c in [c["name"] for c in res["conditions"]]:
        L += [f"## {c}", "", "| Controller | Success (95% CI) | Copper J | Final wheel speed rad/s | 1 s window saturated share "
              "| Strong reversals /s | 2-8 Hz share | Chatter diagnostic trips |", "|---|---|---|---|---|---|---|---|"]
        for name, per in res["summary"].items():
            s = per[c]
            lo, hi = s["success_ci95"]
            L.append(f"| {name} | {s['success_rate']:.3f} ({lo:.3f}-{hi:.3f}) | {s['energy_copper_J']:.2f} | {s['final_omega']:.1f} "
                     f"| {s['max_window_saturated_frac']:.3f} | {s['strong_reversals_per_s']:.2f} | {s['osc_band_share_2_8hz']:.3f} "
                     f"| {s['chatter_diag_trip']:.3f} |")
        L.append("")
    L += ["## Pre-registered hypotheses", ""]
    for k, h in res["hypotheses"].items():
        L.append(f"- **{k}**: {'supported' if h['supported'] else 'not supported'} - "
                 + ", ".join(f"{a} = {b:.4g}" if isinstance(b, float) and not math.isnan(b) else f"{a} = {b}"
                             for a, b in h.items() if a != "supported"))
    L += ["", "The chatter diagnostic is the provisional, not independently validated rule of the safety plan (section 3a); "
          "it is reported only."]
    return "\n".join(L) + "\n"


def plot(result_dir) -> Path:
    """Comparison figure from a saved summary.json (no simulation)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..plots import BANNER
    result_dir = Path(result_dir)
    res = json.loads((result_dir / "summary.json").read_text())
    S, G = res["summary"], res["groups"]
    conds = [c["name"] for c in res["conditions"]]
    x = np.arange(len(conds))
    panels = [("success_rate", "success rate"), ("energy_copper_J", "copper energy per episode [J]"),
              ("final_omega", "final |wheel speed| [rad/s]"), ("max_window_saturated_frac", "worst 1 s saturated share"),
              ("strong_reversals_per_s", "strong command reversals [1/s]"), ("osc_band_share_2_8hz", "2-8 Hz command share")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (m, lab) in zip(axs.flat, panels):
        for k, (g, col) in enumerate((("v1", "C3"), ("v2_selected", "C0"), ("v2_best", "C9"))):
            v = np.array([[S[n][c][m] for c in conds] for n in G[g]])
            off = (k - 1) * 0.12
            ax.errorbar(x + off, np.median(v, 0), yerr=[np.median(v, 0) - v.min(0), v.max(0) - np.median(v, 0)],
                        fmt="o", color=col, capsize=3, label=f"{g} (median, seed min-max)")
        for b, mk in (("lqr_tuned", "k_"), ("lqg", "m_")):
            ax.plot(x, [S[b][c][m] for c in conds], mk, ms=18, mew=2, label=b)
        ax.set_xticks(x, [c.replace("_", "\n", 1) for c in conds], fontsize=8)
        ax.set_title(lab, fontsize=10)
    axs.flat[0].legend(fontsize=7)
    fig.suptitle(f"Development comparison, v1 vs v2 PPO ({res['run']}, seeds {res['seeds'][0]}-{res['seeds'][1]})\n"
                 f"{LABEL}\n{BANNER}", color="firebrick", fontsize=9)
    fig.tight_layout()
    out = result_dir / "comparison.png"
    fig.savefig(out, dpi=110)
    return out
