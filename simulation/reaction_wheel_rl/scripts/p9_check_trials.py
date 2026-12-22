"""Check P9 hold and trial files against the #82, #84, #86, #90, #91 and #92 success criteria (see p9/trial_checks.py).

    python scripts/p9_check_trials.py holds  HOLDS_DIR [--out DIR]
    python scripts/p9_check_trials.py trials TRIALS_DIR [TRIALS_DIR ...] --approval approval_DATE.toml [...] \\
           --confirmed-89 2026-12-22T10:15:00Z --confirmed-89-ref URL [--out DIR]

--confirmed-89 is the exact time of the team's #89 confirmation with its time zone (the GitHub comment time); a date
alone is refused because trials made earlier the same day must not count. --approval: the approval file(s) the trials
recorded (their sha256 must match). Without these no trial counts: the report lists every trial with the reasons.
Writes DIR/check_holds.{json,md} or DIR/check_trials.{json,md} (+ DIR/balance_log/ for #92); the default DIR is
results/p9_checks/ (outside the evidence folders, so generated files never mix with the copied evidence).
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

from p9 import trial_checks as T  # noqa: E402


def _js(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return None                     # per-sample arrays are not repeated in the report
    return str(x)


def _f(x, fmt="{:+.2f}"):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else fmt.format(x)


def holds_md(c82, c84, synthetic):
    L = ["# P9 motor-off holds: #82 tilt accuracy and #84 correction direction", ""]
    if synthetic:
        L += ["**SYNTHETIC holds (simulator): a check of the software, NOT hardware evidence.**", ""]
    L += [f"## #82 - {'MET' if c82['met'] else 'NOT MET'}", "", c82["criterion"] + ". " + c82["note"] + ".", "",
          "| Hold | Position | Reference deg | Readings | Mean logged deg | Error deg | Pass | Provenance | Problems |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in c82["holds"]:
        L.append(f"| {r['file']} | {_f(r['position'], '{:+g}')} | {_f(r['ref_deg'])} | {r['n']} | {_f(r['mean_theta_deg'])} | "
                 f"{_f(r['error_deg'])} | {r['pass']} | {r['provenance']} | {'; '.join(r['problems']) or '-'} |")
    L += ["", "Positions: " + ", ".join(f"{p}: {v['holds']} holds, {'all pass' if v['all_pass'] else 'not met'}"
                                         for p, v in c82["positions"].items()), "",
          f"## #84 - {'MET' if c84['met'] else 'NOT MET'}", "", "Expected: " + c84["expected"] + ".", "",
          "| Hold | Side | Reference deg | Mean logged deg | Median command | Expected-sign share | Motor sign | Pass | Problems |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in c84["holds"]:
        L.append(f"| {r['file']} | {r['side']} | {_f(r['ref_deg'])} | {_f(r['mean_theta_deg'])} | {_f(r['median_command'], '{:+.3f}')} | "
                 f"{r['expected_sign_share']:.2f} | {r['motor_sign']} | {r['pass']} | {'; '.join(r['problems']) or '-'} |")
    return "\n".join(L) + "\n"


def trials_md(c86, rep):
    L = ["# P9 trials: #86 data, #90 / #91 controlled trials, #92 balancing target", "",
         f"#89 confirmation: {rep['confirmed_89'] or 'NOT GIVEN - no trial counts'} {rep['confirmed_89_ref']}", "",
         f"## #86 data criteria - {'MET' if c86['data_criteria_met'] else 'NOT MET'}", ""]
    for k, v in c86["criteria"].items():
        L.append(f"- {k}: {'met' if v['met'] else 'NOT met'} ({v['detail']})")
    L += ["", c86["note"], "", "## #90 / #91", ""]
    for k, v in rep["criteria"].items():
        L.append(f"- {k}: {'met' if v['met'] else 'NOT met'}" + (f" (largest same-controller count {v['count']}; per controller "
                 f"{v.get('per_label') or {}})" if "count" in v else ""))
    L += ["", "| Trial | Controller | Eligible | End | Duration s | Longest within +-5 deg s | RMS lean deg | Max lean deg | "
          "Why not counted |", "|---|---|---|---|---|---|---|---|---|"]
    for m in rep["trials"]:
        L.append(f"| {m['file']} | {m['controller']} | {m['eligible']} | {m.get('end')} | {_f(m.get('duration_s'), '{:.2f}')} | "
                 f"{_f(m.get('longest_within_band_s'), '{:.2f}')} | {_f(m.get('rms_lean_deg'), '{:.2f}')} | "
                 f"{_f(m.get('max_abs_lean_deg'), '{:.1f}')} | {'; '.join(m['why_not']) or '-'} |")
    comp = rep.get("comparison_92")
    if comp:
        L += ["", f"## #92 - {comp['target']}", "", "| Controller | Trials | Met target | CI95 | Median longest s | Enough trials |",
              "|---|---|---|---|---|---|"]
        for c, s in comp["controllers"].items():
            L.append(f"| {c} | {s['trials']} | {s['successes']} | {s['success_ci95'][0]:.2f}-{s['success_ci95'][1]:.2f} | "
                     f"{s['median_longest_s']:.2f} | {s['enough_trials']} |")
        L.append(f"\nExcluded (not eligible): {', '.join(comp['excluded_no_safety_confirmation']) or 'none'}. "
                 f"Baseline before PPO: {comp['baseline_first']}.")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["holds", "trials"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--confirmed-89", default=None,
                    help="time of the team's #89 safety confirmation, ISO 8601 with time zone (e.g. 2026-12-22T10:15:00Z)")
    ap.add_argument("--confirmed-89-ref", default="", help="link to that confirmation (required with the time)")
    ap.add_argument("--approval", action="append", default=[], help="an approval file the trials recorded (repeatable)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out or RL / "results" / "p9_checks" / a.what)
    out.mkdir(parents=True, exist_ok=True)
    if a.what == "holds":
        holds = [h for d in a.dirs for h in T.load_holds(d)]
        if not holds:
            raise SystemExit("no holds_*.csv found")
        c82, c84 = T.check_82(holds), T.check_84(holds)
        syn = any(h["provenance"] == T.L.SYNTHETIC for h in holds)
        (out / "check_holds.json").write_text(json.dumps({"synthetic": syn, "82": c82, "84": c84}, indent=1, default=_js))
        (out / "check_holds.md").write_text(holds_md(c82, c84, syn))
        print((out / "check_holds.md").read_text())
        return
    conf = None
    if a.confirmed_89:
        if not a.confirmed_89_ref.strip():
            ap.error("--confirmed-89 needs --confirmed-89-ref (the link to the team's #89 confirmation)")
        try:
            conf = T.parse_confirmation(a.confirmed_89)
        except ValueError as e:
            ap.error(str(e))
    trials = T.load_trials(a.dirs)
    approvals = T.load_approvals(a.approval)
    if not trials:
        raise SystemExit("no trial_*.csv found")
    c86 = T.check_86(trials, conf, a.confirmed_89_ref, approvals)
    rep = T.report_90_91_92(trials, conf, a.confirmed_89_ref, out / "balance_log", approvals)
    (out / "check_trials.json").write_text(json.dumps({"86": c86, "90_91_92": rep}, indent=1, default=_js))
    (out / "check_trials.md").write_text(trials_md(c86, rep))
    print((out / "check_trials.md").read_text())


if __name__ == "__main__":
    main()
