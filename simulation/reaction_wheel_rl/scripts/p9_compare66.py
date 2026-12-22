"""#66: P9-fit (PPO) vs P9 LQR and LQG on identical scenarios (SIMULATION). See p9/compare66.py for the guards.

    python scripts/p9_compare66.py tune    --out results/p9_compare66/tuned_DEV.json   [--protocol P] [--params F]
    python scripts/p9_compare66.py develop --tuned T.json --out results/p9_compare66/development
    python scripts/p9_compare66.py freeze  --tuned T.json
    python scripts/p9_compare66.py final   --tuned T.json --out results/p9_compare66/heldout

`freeze` writes p9/evidence/compare66/FREEZE.json once (refused if it exists). `final` is the ONE-TIME held-out
comparison: it refuses to run unless the protocol is AGREED by the team and frozen, nothing changed since the freeze
(protocol, #66 code, simulator and rwp sources, base configuration, model file, tuned weights, policies), the model is
a reviewed calibration from a HARDWARE-only #88 analysis, and p9/evidence/compare66/FINAL_STARTED.json does not exist.
That lock is created before the first held-out episode, so an interrupted final cannot be repeated.
`develop` never touches the held-out seeds and labels everything DEVELOPMENT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))

from p9 import compare66 as C  # noqa: E402


def _js(x):
    import numpy as np
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return str(x)


def report_md(title, banner, res, crit, spec):
    L = [f"# {title}", "", f"**{banner}**", "",
         f"Model: `{res['params']['path']}` (sha256 {res['params']['sha256'][:16]}, "
         f"{'CAD ESTIMATE - not calibrated' if res['params']['is_cad_estimate'] else 'role ' + res['params']['role']}). "
         f"Protocol status: {spec['meta']['status']}; criteria status: {spec['criteria']['status']}.", "",
         "| Controller | Delay | Suite | Success (CI95) | Median s | Wheel drift (final, share of no-load) median | "
         "Current-limited share mean | Command at limit mean | Power W mean | Total variation /s | Strong reversals /s mean | "
         "2-8 Hz share mean | Chatter trips |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, by_d in res["summaries"].items():
        for d, by_s in by_d.items():
            for suite, s in by_s.items():
                L.append(f"| {name} | {d} | {suite} | {s['successes']}/{s['episodes']} ({s['success_ci95'][0]:.2f}-"
                         f"{s['success_ci95'][1]:.2f}) | {s['median_duration_s']:.1f} | {s['final_omega_frac']['median']:.3f} | "
                         f"{s['saturated_frac']['mean']:.3f} | {s['command_at_limit_frac']['mean']:.3f} | "
                         f"{s['energy_elec_J_per_s']['mean']:.2f} | {s['total_variation_per_s']['mean']:.2f} | "
                         f"{s['strong_reversals_per_s']['mean']:.2f} | {s['osc_band_share_2_8hz']['mean']:.2f} | "
                         f"{s['chatter_trips']} |")
    L += ["", f"## Retained #66 conditions ({crit['status']} definitions)", "",
          "| PPO controller | No sustained oscillation (all delays) | No chatter stop at the nominal delay |", "|---|---|---|"]
    for name, c in crit["per_controller"].items():
        L.append(f"| {name} | {c['no_sustained_oscillation']} | {c['no_chatter_stop_nominal_delay']} |")
    L += ["", "Simulation results. Wheel drift, current limit and energy come from the simulator's true state; the "
          "controllers saw only the observation (lean, gyro rate, their own commands).", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tune", "develop", "freeze", "final"])
    ap.add_argument("--protocol", default=str(C.PROTOCOL_DEFAULT))
    ap.add_argument("--params", default=None, help="tune/develop only: model file (default: the protocol's)")
    ap.add_argument("--tuned", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=1, help="worker processes (results are identical)")
    a = ap.parse_args(argv)
    spec = C.load_protocol(a.protocol)
    if a.mode == "tune":
        if not a.out:
            ap.error("--out is required")
        t = C.tune(spec, a.params, workers=a.workers)
        t["stage"] = "tuning"
        if t["is_cad_estimate"]:
            t["note"] = "DEVELOPMENT ONLY: tuned on the CAD estimate, not on a calibrated model"
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(t, indent=1, default=_js))
        print(json.dumps(t["weights"], indent=1, default=_js))
    elif a.mode == "develop":
        if not a.out:
            ap.error("--out is required")
        tuned = json.loads(Path(a.tuned).read_text()) if a.tuned else None
        ctrls = C.controllers_for(spec, tuned)
        res = C.evaluate(spec, "development", ctrls, a.params, workers=a.workers)
        crit = C.check_criteria(spec, res["summaries"])
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        rec = {"stage": "development", "banner": "DEVELOPMENT RUN - machinery check only, NOT the #66 held-out comparison",
               "params": res["params"], "summaries": res["summaries"], "criteria": crit, "tuned": a.tuned}
        (out / "summary.json").write_text(json.dumps(rec, indent=1, default=_js))
        (out / "summary.md").write_text(report_md("P9 #66 comparison - DEVELOPMENT", rec["banner"], res, crit, spec))
        print((out / "summary.md").read_text())
    elif a.mode == "freeze":
        if not a.tuned:
            ap.error("--tuned is required")
        print(json.dumps(C.freeze(spec, a.tuned), indent=1))
    else:
        if not (a.tuned and a.out):
            ap.error("--tuned and --out are required")
        token = C.start_final(spec, a.tuned, a.out)          # all guards, then the lock, before any episode
        tuned = json.loads(Path(a.tuned).read_text())
        res = C.evaluate(spec, "heldout", C.controllers_for(spec, tuned), workers=a.workers, final_token=token)
        crit = C.check_criteria(spec, res["summaries"])
        out = Path(a.out)
        out.mkdir(parents=True)
        rec = {"stage": "heldout", "banner": "ONE-TIME HELD-OUT COMPARISON (#66)", "params": res["params"],
               "summaries": res["summaries"], "criteria": crit, "freeze": str(C.REGISTRY_DIR / C.FREEZE_NAME)}
        (out / "summary.json").write_text(json.dumps(rec, indent=1, default=_js))
        (out / "summary.md").write_text(report_md("P9 #66 held-out comparison", rec["banner"], res, crit, spec))
        print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
