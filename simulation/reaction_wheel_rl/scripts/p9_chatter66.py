"""#66: why the P9-fit PPO policies trip the PROVISIONAL chatter rule - a DEVELOPMENT-stage diagnosis.

    python scripts/p9_chatter66.py --tuned results/p9_compare66/tuned_DEVELOPMENT_cad_estimate.json --workers 6
    python scripts/p9_chatter66.py --report-only        # rebuild the .md from the saved .json

What it does (no threshold is changed; the rule is evaluated exactly as docs/hardware_safety_test_plan.md section 3a):
- runs every controller on the SAME development episodes of p9/compare66.py (seeds 6.05M-6.10M; the held-out range
  6.10M-6.20M is never used) at delays 1-3, both scenarios;
- per episode: command reversals (all, strong-only), command frequency content, amplitude, saturation, the two parts of
  the chatter rule separately, lean motion (is the LEAN oscillating?), wheel-speed drift, copper power, and the fall mode;
- fairness checks: the PPO actors see exactly the deployed observation; LQR/LQG also run with UNTUNED default weights
  (so the comparison does not hinge on the tuning budget); where trips happen relative to the 10 s training episode length.
Output: p9/evidence/simulation/chatter66_DEVELOPMENT.{json,md}. Simulation only (CAD-estimate model, inductance neglected).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))

from p9 import compare66 as C  # noqa: E402

OUT = RL / "p9" / "evidence" / "simulation" / "chatter66_DEVELOPMENT"
STAGE = "development"                          # fixed: this script never evaluates the held-out stage
RULE = dict(window_s=1.0, level=0.5, min_fraction=0.30, min_reversals=6)     # section 3a, unchanged
DEFAULT_LQ = [{"kind": "lqr", "name": "p9_lqr_untuned"}, {"kind": "lqg", "name": "p9_lqg_untuned"}]


# ------------------------------------------------------------------------------------------------- per-episode metrics
def rule_components(a, dt):
    """The two conditions of the chatter rule, separately, over every 1 s window (same indexing as
    rwrl.compare.provisional_chatter_trip_time), plus the same window count restricted to reversals BETWEEN strong
    samples (to test whether tiny sign flips around zero are what trips it)."""
    w = int(round(RULE["window_s"] / dt))
    n = a.size
    if n < w:
        return None
    strong = np.abs(a) >= RULE["level"]
    cs = np.r_[0, np.cumsum(strong)]
    s = np.sign(a)
    rev = np.r_[0, 0, np.cumsum((s[1:] * s[:-1]) < 0)]
    ks = np.arange(w, n + 1)
    sf = (cs[ks] - cs[ks - w]) / w
    rc = rev[ks] - rev[ks - w + 1]
    A, B = sf >= RULE["min_fraction"], rc >= RULE["min_reversals"]
    both = A & B
    idx = np.nonzero(strong)[0]
    ch = np.nonzero(np.sign(a[idx][1:]) != np.sign(a[idx][:-1]))[0]
    p, q = idx[ch], idx[ch + 1]                                  # a strong reversal spans samples p -> q
    src = np.zeros(ks.size)
    if p.size:
        src = ((p[None, :] >= (ks - w)[:, None]) & (q[None, :] < ks[:, None])).sum(1)
    flips = np.nonzero((s[1:] * s[:-1]) < 0)[0]
    small = np.maximum(np.abs(a[flips]), np.abs(a[flips + 1])) < 0.1 if flips.size else np.zeros(0, bool)
    return {"trip_s": float(ks[both][0] * dt) if both.any() else None,
            "max_strong_frac": float(sf.max()), "max_reversals_1s": int(rc.max()), "median_reversals_1s": float(np.median(rc)),
            "share_windows_strong_cond": float(A.mean()), "share_windows_reversal_cond": float(B.mean()),
            "share_windows_both": float(both.mean()), "max_strong_only_reversals_1s": int(src.max()),
            "share_windows_both_strong_only": float((A & (src >= RULE["min_reversals"])).mean()),
            "small_flip_share": float(small.mean()) if small.size else 0.0}


def band_energy(x, dt, edges):
    x = np.asarray(x, float)
    if x.size < 16 or np.ptp(x) < 1e-12:
        return {f"{lo:g}-{hi:g}Hz": 0.0 for lo, hi in edges}
    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(x.size, dt)
    tot = spec[1:].sum()
    return {f"{lo:g}-{hi:g}Hz": float(spec[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in edges}


def lean_hf_rms_deg(th_deg, dt, f_lo=3.0):
    x = np.asarray(th_deg, float) - np.mean(th_deg)
    if x.size < 16:
        return 0.0
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, dt)
    X[f < f_lo] = 0
    return float(np.sqrt(np.mean(np.fft.irfft(X, x.size) ** 2)))


def episode_diag(res, E) -> dict:
    from rwrl.compare import dominant_freq
    dt, a = E.dt, np.asarray(res.action, float)
    t = res.t[1:]
    th = np.degrees(res.theta[1:])
    om = np.abs(res.omega[1:]) / E.omega_scale
    m = {"success": not res.terminated, "duration_s": float(res.t[-1])}
    m.update(rule_components(a, dt) or {})
    m.update({"reversals_per_s": float(np.sum(np.sign(a[1:]) * np.sign(a[:-1]) < 0) / res.t[-1]),
              "cmd_dominant_hz": dominant_freq(a, dt), "cmd_rms": float(np.sqrt(np.mean(a ** 2))),
              "cmd_abs_p95": float(np.percentile(np.abs(a), 95)), "cmd_strong_share": float(np.mean(np.abs(a) >= 0.5)),
              "cmd_at_limit_share": float(np.mean(np.abs(a) >= 0.98)), "current_limited_share": float(np.mean(res.saturated)),
              "copper_W": float(np.mean(res.p_copper)), "elec_W": float(np.mean(res.p_elec))})
    m["cmd_band_share"] = band_energy(a, dt, [(0, 2), (2, 8), (8, 25), (25, 50.01)])
    keep = (t >= 2.0) & (t <= t[-1] - (0.5 if res.terminated else 0.0))       # after the start transient, before a fall
    if keep.sum() >= 100:
        m.update({"lean_rms_deg": float(np.sqrt(np.mean(th[keep] ** 2))), "lean_dominant_hz": dominant_freq(th[keep], dt),
                  "lean_above3hz_rms_deg": lean_hf_rms_deg(th[keep], dt),
                  "lean_band_share": band_energy(th[keep], dt, [(0, 2), (2, 8), (8, 50.01)])})
    if res.t[-1] >= 4.0:
        sl = np.polyfit(t, om, 1)[0]
        m["wheel_drift_per_10s"] = float(sl * 10.0)
    m["final_omega_frac"] = float(np.mean(om[t >= t[-1] - 1.0]))
    m["peak_omega_frac"] = float(om.max())
    if res.terminated:
        last = t >= t[-1] - 0.5
        rev_last = int(np.sum(np.sign(a[last][1:]) * np.sign(a[last][:-1]) < 0))
        lim = float(np.mean(np.abs(a[last]) >= 0.98))
        w_fail = float(np.mean(om[t >= t[-1] - 0.3]))
        mode = ("wheel speed near its limit, command pinned" if w_fail >= 0.6 and lim >= 0.8 and rev_last == 0 else
                "command pinned, wheel speed below 0.6" if lim >= 0.8 and rev_last == 0 else
                "command reversing at the fall" if rev_last >= 3 else "other")
        m["fall"] = {"time_s": float(t[-1]), "omega_frac": w_fail, "cmd_at_limit_last_0.5s": lim,
                     "reversals_last_0.5s": rev_last, "mode": mode}
    return m


# --------------------------------------------------------------------------------------------------- fairness checks
def obs_equivalence(spec, delay, seed, steps=600) -> dict:
    """The 5-input v0 actor in the harness reads v1_obs[:5]; check this equals the plain P9 v0 observation
    (the deployed p9_rl_run.py inputs) along a real closed-loop trajectory."""
    from p9.classical import ActorController
    from p9.simenv import P9Env
    e1 = C.make_env(spec, delay, 10.0)
    cfg = copy.deepcopy(e1.unwrapped.cfg) if hasattr(e1.unwrapped, "cfg") else None
    if cfg is None:
        return {"checked": False, "why": "env config not exposed"}
    e0 = P9Env(cfg, {"obs": "v0"})
    pol = [c for c in spec["controllers"]["ppo"] if "v0" in c["name"]][0]
    act = ActorController(C._rel(pol["policy"]))
    opts = C.scenario_options(spec, "push10", seed)
    o1, _ = e1.reset(seed=seed, options=dict(opts))
    o0, _ = e0.reset(seed=seed, options=dict(opts))
    worst, n = 0.0, 0
    for _ in range(steps):
        worst = max(worst, float(np.max(np.abs(o1[:5] - o0))))
        a = act.act(o0)
        o1, _, t1, r1, _ = e1.step(a)
        o0, _, t0, r0, _ = e0.step(a)
        n += 1
        if t1 or r1 or t0 or r0:
            break
    return {"checked": True, "delay": delay, "seed": seed, "steps": n, "max_abs_diff": worst}


# ------------------------------------------------------------------------------------- hardware comparison (decimated)
HW_EXCERPT = RL / "p9" / "evidence" / "physical" / "rl_073543_EXCERPT_every50th_row.csv"


def decimated_stats(cmd, every=50, t_max_steps=2200) -> dict:
    """The only statistics the hardware excerpt supports (one row per 0.5 s): share of samples with |command| >= 0.5,
    share at the limit, and the share of consecutive 0.5 s samples whose command sign differs."""
    a = np.asarray(cmd, float)[:t_max_steps:every]
    ch = np.sign(a[1:]) * np.sign(a[:-1]) < 0
    return {"n": int(a.size), "strong_share": float(np.mean(np.abs(a) >= 0.5)), "at_limit_share": float(np.mean(np.abs(a) >= 0.98)),
            "sign_change_share": float(ch.mean()) if ch.size else None}


def hardware_comparison(spec, tuned, params_path, n=20) -> dict:
    """v0 on hardware (run rl_073543, first 22 s, every 50th row as pasted) against the same statistics of simulated
    development episodes, decimated identically (release30, nominal delay, first 22 s)."""
    import csv
    import rwrl._rwp  # noqa: F401
    import rwp
    rows = list(csv.DictReader(open(HW_EXCERPT)))
    hw = decimated_stats([float(r["sent"]) for r in rows], every=1, t_max_steps=len(rows))
    out = {"hardware_rl_073543": dict(hw, source=HW_EXCERPT.name, max_duty=1.0,
                                      note="one log, decimated excerpt pasted into the chat; not the full 100 Hz log")}
    env = C.make_env(spec, spec["conditions"]["nominal_delay"], 22.0, params_path)
    seeds = C.episode_seeds(spec, STAGE, "release30")[:n]
    for cs in C.controllers_for(spec, tuned):
        if cs["kind"] == "pd":
            continue
        ctrl = C.build_controller(cs, env, params=rwp.load(params_path))
        st = []
        for seed in seeds:
            res = C.run_episode(env, ctrl, seed, C.scenario_options(spec, "release30", seed))
            if res.action.size >= 2200:            # only episodes that lasted the full 22 s, as the hardware run did
                st.append(decimated_stats(res.action))
        out[cs["name"]] = {"episodes_22s": len(st), **{k: (float(np.median([x[k] for x in st])) if st else None,
                                                          float(np.min([x[k] for x in st])) if st else None,
                                                          float(np.max([x[k] for x in st])) if st else None)
                                                      for k in ("strong_share", "at_limit_share", "sign_change_share")}}
    return out


# -------------------------------------------------------------------------------------------------------- running
def _cell(args):
    spec, d, suite, cs, params_path = args
    import rwrl._rwp  # noqa: F401
    import rwp
    env = C.make_env(spec, d, spec["scenarios"][suite]["seconds"], params_path)
    ctrl = C.build_controller(cs, env, params=rwp.load(params_path))
    rows = []
    for seed in C.episode_seeds(spec, STAGE, suite):
        res = C.run_episode(env, ctrl, seed, C.scenario_options(spec, suite, seed))
        m = episode_diag(res, env.unwrapped)
        m.update(controller=cs["name"], delay=d, suite=suite, seed=seed)
        rows.append(m)
    return rows


def _med(rows, key, sub=None):
    v = [(r.get(key) or {}).get(sub) if sub else r.get(key) for r in rows]
    v = [x for x in v if isinstance(x, (int, float))]
    return float(np.median(v)) if v else None


def summarize(rows) -> dict:
    out = {}
    for r in rows:
        out.setdefault(r["controller"], {}).setdefault(str(r["delay"]), {}).setdefault(r["suite"], []).append(r)
    summ = {}
    for c, by_d in out.items():
        for d, by_s in by_d.items():
            for s, rr in by_s.items():
                trips = [r["trip_s"] for r in rr if r.get("trip_s") is not None]
                falls = [r["fall"]["mode"] for r in rr if "fall" in r]
                summ.setdefault(c, {}).setdefault(d, {})[s] = {
                    "episodes": len(rr), "successes": sum(r["success"] for r in rr), "chatter_trips": len(trips),
                    "trip_time_median_s": float(np.median(trips)) if trips else None,
                    "trips_within_first_10s": sum(t <= 10.0 for t in trips),
                    "trips_strong_only_count": sum(r.get("share_windows_both_strong_only", 0) > 0 for r in rr),
                    "fall_modes": {m: falls.count(m) for m in sorted(set(falls))},
                    **{k: _med(rr, k) for k in ("reversals_per_s", "max_reversals_1s", "median_reversals_1s",
                                                "max_strong_only_reversals_1s", "max_strong_frac", "share_windows_both",
                                                "small_flip_share", "cmd_dominant_hz", "cmd_rms", "cmd_abs_p95",
                                                "cmd_strong_share", "cmd_at_limit_share", "current_limited_share",
                                                "copper_W", "elec_W", "lean_rms_deg", "lean_dominant_hz",
                                                "lean_above3hz_rms_deg", "wheel_drift_per_10s", "final_omega_frac",
                                                "peak_omega_frac")},
                    "cmd_above_8hz_share": _sum2(rr, "cmd_band_share", ("8-25Hz", "25-50.01Hz")),
                    "cmd_2_8hz_share": _med(rr, "cmd_band_share", "2-8Hz"),
                    "lean_2_8hz_share": _med(rr, "lean_band_share", "2-8Hz")}
    return summ


def _sum2(rows, key, subs):
    v = [sum((r.get(key) or {}).get(s, 0.0) for s in subs) for r in rows if r.get(key)]
    return float(np.median(v)) if v else None


def run(tuned_path, workers):
    spec = C.load_protocol()
    pinfo = C.params_info(spec["model"]["params"])
    tuned = json.loads(Path(tuned_path).read_text())
    if tuned.get("params_sha256") and tuned["params_sha256"] != pinfo["sha256"]:
        raise SystemExit("tuned weights were made for a different parameter file")
    ctrls = C.controllers_for(spec, tuned) + DEFAULT_LQ
    jobs = [(spec, d, s, cs, pinfo["path"]) for d in spec["conditions"]["delays"] for s in spec["scenarios"] for cs in ctrls]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            cells = pool.map(_cell, jobs, chunksize=1)
    else:
        cells = [_cell(j) for j in jobs]
    rows = [r for c in cells for r in c]
    seeds = sorted({r["seed"] for r in rows})
    lo, hi = C.RANGES_66["heldout"]
    assert not any(lo <= s < hi for s in seeds), "held-out seed used"
    fair = {"observation_equivalence": [obs_equivalence(spec, d, C.episode_seeds(spec, STAGE, "push10")[0])
                                        for d in spec["conditions"]["delays"]],
            "training_conditions": {"episode_s": 10.0, "delay_steps": "1-3 (randomised per episode)",
                                    "randomize_scale": 0.30, "theta_bias_max_deg": 1.5,
                                    "source": "configs/train_p9_fit.toml"},
            "lq_weights": {"tuned": tuned.get("weights"), "untuned": "class defaults: q_omega 100, r 1, process_std 0.05"}}
    hwc = hardware_comparison(spec, tuned, pinfo["path"])
    return {"stage": STAGE, "banner": "DEVELOPMENT - diagnosis only, NOT the #66 held-out comparison",
            "params": pinfo, "rule": RULE, "seed_range": [seeds[0], seeds[-1]], "episodes": len(rows),
            "fairness": fair, "hardware_comparison": hwc, "summaries": summarize(rows), "rows": rows}


# --------------------------------------------------------------------------------------------------------- report
def _f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def md(rep) -> str:
    S = rep["summaries"]
    names = list(S)
    L = [f"# #66 chatter diagnosis - {rep['banner']}", "",
         f"Model: CAD estimate `{Path(rep['params']['path']).name}` (sha256 {rep['params']['sha256'][:16]}), not calibrated. "
         f"Simulator: motor inductance neglected, so the current follows the command instantly. Development seeds "
         f"{rep['seed_range'][0]}-{rep['seed_range'][1]} only ({rep['episodes']} episodes); the held-out range is not used. "
         f"Chatter rule unchanged: |command| >= {RULE['level']} in >= {RULE['min_fraction']:.0%} of a "
         f"{RULE['window_s']:g} s window AND >= {RULE['min_reversals']} sign reversals in it.", ""]
    for d in ("1", "2", "3"):
        L += [f"## Delay {d} step{'s' if d != '1' else ''}" + (" (nominal)" if d == "1" else ""), "",
              "| Controller | Suite | Success | Chatter trips | Median trip s | Reversals /s | Max reversals in 1 s "
              "| Max strong-only reversals in 1 s | Strong share (abs >= 0.5) | At limit share | Cmd dominant Hz | Cmd energy > 8 Hz "
              "| Lean RMS deg | Lean > 3 Hz RMS deg | Wheel drift /10 s | Final wheel speed | Copper W |",
              "|" + "---|" * 17]
        for c in names:
            for s, v in S[c].get(d, {}).items():
                L.append(f"| {c} | {s} | {v['successes']}/{v['episodes']} | {v['chatter_trips']} | {_f(v['trip_time_median_s'])} "
                         f"| {_f(v['reversals_per_s'], 1)} | {_f(v['max_reversals_1s'], 0)} | {_f(v['max_strong_only_reversals_1s'], 0)} "
                         f"| {_f(v['cmd_strong_share'])} | {_f(v['cmd_at_limit_share'])} | {_f(v['cmd_dominant_hz'], 1)} "
                         f"| {_f(v['cmd_above_8hz_share'])} | {_f(v['lean_rms_deg'])} | {_f(v['lean_above3hz_rms_deg'], 3)} "
                         f"| {_f(v['wheel_drift_per_10s'])} | {_f(v['final_omega_frac'])} | {_f(v['copper_W'], 1)} |")
        L.append("")
    L += ["Medians over episodes. All values are SIMULATED (development seeds, CAD-estimate model); copper power is the "
          "simulator's I^2 R without motor inductance, not a measured loss, and wind-up is a property of these simulated "
          "runs. Wheel speed as a share of no-load speed. Lean measured from 2 s after the start to 0.5 s "
          "before a fall. 'Strong-only reversals' counts only sign changes between successive samples with |command| >= 0.5.", "",
          "## Fall modes (failed episodes)", "", "| Controller | Delay | Suite | Falls by mode |", "|---|---|---|---|"]
    for c in names:
        for d, by in S[c].items():
            for s, v in by.items():
                if v["fall_modes"]:
                    L.append(f"| {c} | {d} | {s} | " + "; ".join(f"{k}: {n}" for k, n in v["fall_modes"].items()) + " |")
    L += ["", "## Where the trips happen", "", "| Controller | Delay | Suite | Trips | Trips in the first 10 s (training length) "
          "| Episodes that also trip when counting only strong reversals |", "|---|---|---|---|---|---|"]
    for c in names:
        for d, by in S[c].items():
            for s, v in by.items():
                if v["chatter_trips"]:
                    L.append(f"| {c} | {d} | {s} | {v['chatter_trips']} | {v['trips_within_first_10s']} | {v['trips_strong_only_count']} |")
    F = rep["fairness"]
    L += ["", "## Fairness checks", ""]
    for o in F["observation_equivalence"]:
        L.append(f"- Observation, delay {o.get('delay')}: harness v0 input vs deployed v0 observation over {o.get('steps')} "
                 f"closed-loop steps, max abs difference {o.get('max_abs_diff')}" if o.get("checked") else f"- {o}")
    L += [f"- PPO training conditions: {F['training_conditions']}",
          f"- LQR/LQG: development-tuned weights {F['lq_weights']['tuned']}; also run untuned ({F['lq_weights']['untuned']}).", ""]
    H = rep.get("hardware_comparison")
    if H:
        hw = H["hardware_rl_073543"]
        L += ["## v0 on hardware against simulation, decimated identically (0.5 s samples, first 22 s)", "",
              "| Source | Samples or episodes | abs command >= 0.5 | At limit | Sign differs between successive 0.5 s samples |",
              "|---|---|---|---|---|",
              f"| Hardware rl_073543 (excerpt, max_duty {hw['max_duty']}) | {hw['n']} samples | {hw['strong_share']:.2f} "
              f"| {hw['at_limit_share']:.2f} | {hw['sign_change_share']:.2f} |"]
        for k, v in H.items():
            if k == "hardware_rl_073543":
                continue
            f = lambda x: "-" if x[0] is None else f"{x[0]:.2f} ({x[1]:.2f}-{x[2]:.2f})"  # noqa: E731
            L.append(f"| Simulation {k}, release30, delay 1 | {v['episodes_22s']} episodes lasting 22 s | {f(v['strong_share'])} "
                     f"| {f(v['at_limit_share'])} | {f(v['sign_change_share'])} |")
        L += ["", "Simulation: median (min-max) over episodes. Hardware: the every-50th-row excerpt of rl_073543 (45 rows, "
              "0-22.0 s); a second excerpt holds its last 40 rows at 100 Hz (21.78-22.17 s, all at -1.000) and shares the "
              "22.000 s row with the first (85 rows, 84 unique samples); it is not used in these 0.5 s statistics. Samples "
              "0.5 s apart cannot show high-frequency chatter, continuous saturation or wind-up (P9 has no wheel-speed "
              "sensor), and the 1 s chatter rule cannot be evaluated on them; that needs the full 100 Hz log from the Pi.", ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tuned", default=str(RL / "results" / "p9_compare66" / "tuned_DEVELOPMENT_cad_estimate.json"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--hardware-only", action="store_true", help="add/refresh only the hardware comparison in the saved .json")
    a = ap.parse_args(argv)
    if a.report_only:
        rep = json.loads(OUT.with_suffix(".json").read_text())
    elif a.hardware_only:
        rep = json.loads(OUT.with_suffix(".json").read_text())
        spec = C.load_protocol()
        rep["hardware_comparison"] = hardware_comparison(spec, json.loads(Path(a.tuned).read_text()),
                                                         C.params_info(spec["model"]["params"])["path"])
        OUT.with_suffix(".json").write_text(json.dumps(rep, separators=(",", ":"), default=float))
    else:
        rep = run(a.tuned, a.workers)
        OUT.with_suffix(".json").write_text(json.dumps(rep, separators=(",", ":"), default=float))
    OUT.with_suffix(".md").write_text(md(rep))
    print(md(rep))


if __name__ == "__main__":
    main()
