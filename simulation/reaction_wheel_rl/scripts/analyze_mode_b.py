"""Mode B evidence analyzer: READ-ONLY, offline. Checks existing motor-disconnected Mode B run folders.

    python3 scripts/analyze_mode_b.py --run live_runs/B1
    python3 scripts/analyze_mode_b.py --run live_runs/B1 --run live_runs/B2 --run live_runs/B3 --json b_report.json

Each check is PASS, FAIL or INDETERMINATE (missing evidence is never a pass). The run folders are only read: every
file is hashed before and after, and the JSON report is refused inside a run folder or over an existing file.
The target of 1,000 PPO calls (10 s) over up to three runs is the #89 PROPOSAL: PROVISIONAL, NOT TEAM-APPROVED.
Exit code: 0 provisional target met, 1 safety failure, 2 evidence invalid or missing, 3 faults, insufficient
inference data or unconfirmed timing, 4 usage error. See docs/mode_b_evidence.md. Nothing here approves any
powered operation.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from hwprep import mode_b_evidence as M  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help=f"a Mode B run folder (1 to {M.MAX_RUNS})")
    ap.add_argument("--json", help="also write the full result as JSON to this NEW file (outside the run folders)")
    ap.add_argument("--config", default=str(HERE / "configs" / "hwprep_v0.toml"))
    a = ap.parse_args(argv)
    runs = [Path(r).resolve() for r in a.run]
    if not 1 <= len(runs) <= M.MAX_RUNS:
        print(f"give 1 to {M.MAX_RUNS} --run folders (got {len(runs)})", file=sys.stderr)
        return 4
    missing = [str(r) for r in runs if not r.is_dir()]
    if missing:
        print(f"not a folder: {missing}", file=sys.stderr)
        return 4
    out = Path(a.json).resolve() if a.json else None
    if out is not None:
        if out.exists():
            print(f"{out} exists; the report is never written over an existing file", file=sys.stderr)
            return 4
        if any(r == out or r in out.parents for r in runs):
            print("the JSON report must not be written inside a run folder (the evidence stays untouched)",
                  file=sys.stderr)
            return 4
    cfg = tomllib.load(open(a.config, "rb"))
    try:
        res = M.analyze(runs, cfg)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 4
    print(M.format_report(res))
    if out is not None:
        with open(out, "x", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1, default=str)
        print(f"\nJSON report: {out}")
    return M.exit_code(res)


if __name__ == "__main__":
    raise SystemExit(main())
