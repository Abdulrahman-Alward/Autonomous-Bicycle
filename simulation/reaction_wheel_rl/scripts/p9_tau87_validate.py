"""#87: independent check of the tau_eff reliability rule on fresh seeds and robots it was not derived from.

    python scripts/p9_tau87_validate.py --workers 6    # ~5 min; writes p9/evidence/simulation/tau_rule_validation.{json,md}
    python scripts/p9_tau87_validate.py --report-only

The rule and its error band were set in scripts/p9_tau87.py (tau_identifiability.json) and are NOT changed here: every
case goes through the analyzer's own timing_87 (alpha fixed by releases, fit R2 >= 0.5, tau profile not flat), which
also attaches the interval built from that band. Simulation only, with known truth.

Independence from the derivation study:
- balancing-log seeds 24-39, 54-57, 92-99 and release seeds 70-79: SimIO seeds no earlier P9 identification study used
  (those used 0-23, 40-53, 60-69, 80-91). Episode seeds are 7,000,000 + seed * 10,000 + trial, inside the registered
  P9 robot-simulator range; the #66 ranges (6,000,000-6,199,999) and the #80 held-out range are never reached.
- robots: 12 new draws from the training randomisation (parameter-sampling RNG seeds 87001-87012, used only to draw
  parameters), and 4 hand-made stress robots (high friction, weak motor, both, intermediate) not used before.
True delay 1 step and the same sensor model as the derivation study (other delays are outside this check).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))
sys.path.insert(0, str(RL / "scripts"))

from p9 import sysid  # noqa: E402

OUT = RL / "p9" / "evidence" / "simulation" / "tau_rule_validation"
RULE_FILE = RL / "p9" / "evidence" / "simulation" / "tau_identifiability.json"
LOG_SETS = ((24, 25, 26, 27), (28, 29, 30, 31), (32, 33, 34, 35), (36, 37, 38, 39), (54, 55, 56, 57),
            (92, 93, 94, 95), (96, 97, 98, 99))
RELEASE_SEEDS = tuple(range(70, 80))
USED_BEFORE = set(range(0, 24)) | set(range(40, 54)) | set(range(60, 70)) | set(range(80, 92))
DRAW_SEEDS = tuple(range(87001, 87013))
DRAW_SETS = 3                       # log sets per random draw
STRESS = {                          # multipliers on the nominal estimate; none of these robots was used before
    "high_friction": {"b_w": 4.0, "tau_c": 3.0},
    "weak_motor": {"K_t": 0.55, "R": 2.0},
    "weak_motor_high_friction": {"K_t": 0.55, "R": 2.0, "b_w": 4.0, "tau_c": 3.0},
    "intermediate": {"K_t": 0.75, "R": 1.4, "b_w": 2.0, "tau_c": 1.5},
}
STRESS_SETS = len(LOG_SETS)
N_BOOT = 30
GROSS = 0.30                        # a "reliable" estimate more than 30 % off is counted as a gross error as well


def _check_seeds():
    flat = [s for st in LOG_SETS for s in st] + list(RELEASE_SEEDS)
    assert len(flat) == len(set(flat)), "a seed is reused"
    assert not (set(flat) & USED_BEFORE), "a seed of the derivation studies is reused"
    from p9.robot_sim import episode_seed
    for s in flat:                       # fails closed on any registered held-out range
        episode_seed(s, 0)
        e = episode_seed(s, 9_999)
        assert not (6_000_000 <= e < 6_200_000) and not (4_000_000 <= e < 4_500_000)


def nominal_and_cfg():
    from p9.robot_sim import SimIO
    from p9.simenv import default_config_path, env_and_p9_config, train_config
    io = SimIO()
    cfg, _ = env_and_p9_config(train_config(default_config_path()))
    return io.truth, cfg


def truth_of(name):
    nominal, cfg = nominal_and_cfg()
    if name.startswith("draw_"):
        from rwrl.randomize import sample_params
        return sample_params(nominal, cfg, np.random.default_rng(int(name.split("_")[1])))
    m = STRESS[name]
    return nominal.with_(**{k: getattr(nominal, k) * v for k, v in m.items()})


def alpha_for(truth):
    from p9_sysid_validate import realistic
    rel = [sysid.synthetic_release(truth, seed=s, zero_error_deg=1.0, start_deg=(1.0 if i % 2 == 0 else -1.0),
                                   overrides=realistic())[0] for i, s in enumerate(RELEASE_SEEDS)]
    return sysid.identify_release(rel)["estimate"]["alpha"]


def job(args):
    tname, seeds = args
    import p9_analyze_logs as A
    import p9_delay_validate as V
    from p9_sysid_validate import Dither
    truth = truth_of(tname)
    row = {"truth": tname, "log_seeds": list(seeds)}
    try:
        alpha = alpha_for(truth)
        logs, tr = [], None
        for s in seeds:
            lg, tr = sysid.synthetic_log(truth, seconds=20, seed=s, zero_error_deg=1.0, policy=Dither(0.0, s),
                                         overrides=V.overrides(1), name=f"val87_{s}")
            logs.append(lg)
        row["seconds"] = sum(len(x.t) for x in logs) / 100.0
        r = sysid.identify(logs, n_boot=N_BOOT, alpha_fixed=alpha)
        r.pop("boot_raw", None)
        bal = {k: v for k, v in r.items() if k != "boot"}
        bal["tau_profile"] = sysid.tau_profile(logs, r)
        t = A.timing_87([], {"balancing": bal})["identified_delay"]       # the analyzer's own rule and interval
    except Exception as ex:                                             # a failed identification reports nothing
        row.update(failed=f"{type(ex).__name__}: {ex}", accepted=False)
        return row
    true_eff = tr["tau"] / (1.0 + tr["phi_v"])
    est = t["tau_eff_s"]
    ci = t.get("tau_eff_bootstrap_ci95") or [math.nan, math.nan]
    vi = t.get("tau_eff_validated_interval_s")
    row.update(true={k: tr[k] for k in ("tau", "phi_v", "phi_c", "sat", "beta")}, true_tau_eff=true_eff,
               est_tau_eff=est, tau_eff_rel_error=est / true_eff - 1.0, tau_rel_error=r["estimate"]["tau"] / tr["tau"] - 1.0,
               r2=r["r2"], d_hat=int(r["estimate"]["d"]), profile_min_rise=bal["tau_profile"]["min_rise"],
               flat=bal["tau_profile"]["flat"], accepted=bool(t["tau_reliable"]), why=t["tau_unreliable_because"],
               boot_ci95=ci, boot_covers=bool(ci[0] <= true_eff <= ci[1]), validated_interval=vi,
               validated_covers=None if vi is None else bool(vi[0] <= true_eff <= vi[1]))
    return row


def jobs():
    J = []
    for i, s in enumerate(DRAW_SEEDS):
        for k in range(DRAW_SETS):
            J.append((f"draw_{s}", LOG_SETS[(i + k) % len(LOG_SETS)]))
    for name in STRESS:
        for k in range(STRESS_SETS):
            J.append((name, LOG_SETS[k]))
    return J


def _q(v):
    v = np.asarray(v, float)
    if not v.size:
        return None
    return {"n": int(v.size), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}


def group_summary(rr):
    ok = [r for r in rr if "failed" not in r]
    acc = [r for r in ok if r["accepted"]]
    rej = [r for r in ok if not r["accepted"]]
    return {"cases": len(rr), "failed_identifications": len(rr) - len(ok), "accepted": len(acc), "rejected": len(rej),
            "accepted_tau_eff_error": _q([r["tau_eff_rel_error"] for r in acc]),
            "rejected_tau_eff_error": _q([r["tau_eff_rel_error"] for r in rej]),
            "accepted_outside_validated_interval": sum(not r["validated_covers"] for r in acc),
            "accepted_gross_error": sum(abs(r["tau_eff_rel_error"]) > GROSS for r in acc),
            "rejected_within_10pct": sum(abs(r["tau_eff_rel_error"]) <= 0.10 for r in rej),
            "validated_interval_coverage_accepted": [sum(bool(r["validated_covers"]) for r in acc), len(acc)],
            "bootstrap_ci_coverage_accepted": [sum(r["boot_covers"] for r in acc), len(acc)],
            "bootstrap_ci_coverage_all": [sum(r["boot_covers"] for r in ok), len(ok)],
            "reasons_rejected": _reasons(rej)}


def _reasons(rej):
    out = {}
    for r in rej:
        for w in r["why"]:
            k = "R2 < 0.5" if w.startswith("fit R2") else ("flat profile" if "flat" in w else w)
            out[k] = out.get(k, 0) + 1
    return out


def summarize(rows):
    rule = json.loads(RULE_FILE.read_text())["summary"]["rule"]
    groups = {"random draws (training distribution)": [r for r in rows if r["truth"].startswith("draw_")]}
    for name in STRESS:
        groups[name] = [r for r in rows if r["truth"] == name]
    groups["all"] = rows
    return {"rule": rule["definition"], "band_from_derivation": rule["reliable"]["tau_eff_rel_error"],
            "groups": {k: group_summary(v) for k, v in groups.items()}}


def pct(x):
    return f"{100 * x:+.0f} %"


def md(rep) -> str:
    S = rep["summary"]
    b = S["band_from_derivation"]
    L = ["# #87 tau_eff reliability rule: independent check (simulation)", "",
         "SYNTHETIC: simulator logs with known truth, not hardware evidence. Rule and thresholds unchanged from "
         "`tau_identifiability.md` (" + S["rule"] + "); the reported interval uses the error band found there "
         f"({pct(b['min'])} to {pct(b['max'])}). Fresh balancing-log seeds (24-39, 54-57, 92-99), fresh release seeds "
         "(70-79), robots not used before: 12 draws from the training randomisation and 4 stress robots "
         "(multipliers on the nominal estimate: " + "; ".join(f"{k}: " + ", ".join(f"{p} x{v:g}" for p, v in m.items())
                                                              for k, m in STRESS.items()) +
         "). True delay 1 step. Each case: 10 releases + 4 balancing logs of up to 20 s, 30-draw bootstrap.", "",
         "| Robots | Cases | Accepted | Rejected | Accepted: tau_eff error median (min to max) | Accepted outside the reported interval | "
         "Accepted with error > 30 % | Reported-interval coverage (accepted) | Bootstrap CI95 coverage (accepted / all) | "
         "Rejected: tau_eff error (min to max) | Rejected although within 10 % | Rejection reasons |",
         "|" + "---|" * 12]
    for g, x in S["groups"].items():
        a, rj = x["accepted_tau_eff_error"], x["rejected_tau_eff_error"]
        L.append(f"| {g} | {x['cases']}" + (f" ({x['failed_identifications']} failed)" if x["failed_identifications"] else "") +
                 f" | {x['accepted']} | {x['rejected']} | " +
                 (f"{pct(a['median'])} ({pct(a['min'])} to {pct(a['max'])})" if a else "-") +
                 f" | {x['accepted_outside_validated_interval']} | {x['accepted_gross_error']} | "
                 f"{x['validated_interval_coverage_accepted'][0]}/{x['validated_interval_coverage_accepted'][1]} | "
                 f"{x['bootstrap_ci_coverage_accepted'][0]}/{x['bootstrap_ci_coverage_accepted'][1]} / "
                 f"{x['bootstrap_ci_coverage_all'][0]}/{x['bootstrap_ci_coverage_all'][1]} | " +
                 (f"{pct(rj['min'])} to {pct(rj['max'])}" if rj else "-") +
                 f" | {x['rejected_within_10pct']} | " + (", ".join(f"{k}: {v}" for k, v in x["reasons_rejected"].items()) or "-") + " |")
    L += ["", "Accepted = the analyzer reports tau_eff as reliable. \"Outside the reported interval\" = accepted, but the true "
          "tau_eff lies outside the interval the analyzer prints from the derivation band: these are the cases wrongly "
          "classified as reliable at the stated accuracy. A rejection reason is counted once per failed condition.", "",
          "## Cases", "", "| Robot | Log seeds | True tau_eff s | Estimate s | Error | R2 | Profile rise | Accepted | "
          "Reported interval s | Contains truth |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        if "failed" in r:
            L.append(f"| {r['truth']} | {r['log_seeds'][0]}-{r['log_seeds'][-1]} | - | - | - | - | - | no (identification "
                     f"failed: {r['failed'][:60]}) | - | - |")
            continue
        vi = r["validated_interval"]
        L.append(f"| {r['truth']} | {r['log_seeds'][0]}-{r['log_seeds'][-1]} | {r['true_tau_eff']:.3f} | {r['est_tau_eff']:.3f} | "
                 f"{pct(r['tau_eff_rel_error'])} | {r['r2']:.2f} | {100 * r['profile_min_rise']:.2f} % | "
                 f"{'yes' if r['accepted'] else 'no'} | " + (f"{vi[0]:.3f}-{vi[1]:.3f}" if vi else "-") + " | " +
                 ("-" if r["validated_covers"] is None else ("yes" if r["validated_covers"] else "NO")) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    if a.report_only:
        rep = json.loads(OUT.with_suffix(".json").read_text())
    else:
        _check_seeds()
        J = jobs()
        if a.workers > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(a.workers) as pool:
                rows = pool.map(job, J, chunksize=1)
        else:
            rows = [job(j) for j in J]
        rep = {"synthetic": True, "n_boot": N_BOOT, "rule_file_sha256": _sha(RULE_FILE), "rows": rows,
               "summary": summarize(rows)}
        OUT.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=float))
    OUT.with_suffix(".md").write_text(md(rep))
    print(md(rep))


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
