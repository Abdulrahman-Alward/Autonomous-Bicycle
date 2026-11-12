"""Held-out controller comparison (#80): PPO v1, PPO v2, tuned LQR and LQG. PROVISIONAL, SIMULATION ONLY.

    .venv/bin/python scripts/eval_controllers_v80.py --dry-run       # blocks, seeds, labels, exposure, fingerprints (no simulation)
    .venv/bin/python scripts/eval_controllers_v80.py --freeze        # record config/model/code/version hashes (once, before the run)
    .venv/bin/python scripts/eval_controllers_v80.py --check-freeze  # compare the current state with the freeze record
    .venv/bin/python scripts/eval_controllers_v80.py --run           # the full held-out evaluation (once; needs approval)
    .venv/bin/python scripts/eval_controllers_v80.py --from-saved    # re-analysis from saved rows into a new reanalysis_<time>/ folder

Everything is pre-registered in configs/compare_v80.toml. --run refuses to start unless the freeze record matches
exactly, refuses an existing results/compare_v80/ folder or a run log that already records a run, and writes its
report and plots once. --from-saved re-checks the freeze and never overwrites the first summary or report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from rwrl.rl import heldout as H  # noqa: E402


def dry_run(cc):
    blocks = H.build_blocks(cc)
    ex = H.exposed_seeds(cc)
    print(H.LABEL)
    print("controllers:", ", ".join(f"{k} -> {v.relative_to(HERE)}" for k, v in H.policy_paths(cc).items()),
          "+", ", ".join(cc["controllers"]["baselines"]))
    for b, blk in blocks.items():
        seeds = [s for sc in blk.values() for s, _, _ in sc["episodes"]]
        tag = "SECONDARY (seen during v2 design)" if b == "S" else "primary (held-out seeds; exposure disclosed in [exposure])"
        n_ex = sum(1 for s in seeds if s in ex)
        print(f"\nblock {b}: {tag}; {len(blk)} scenarios, {len(seeds)} episodes per controller, seeds {min(seeds):,}-{max(seeds):,}"
              + (f"; {n_ex} episodes use an exposed seed" if b != "S" else ""))
        for name, sc in blk.items():
            lab = {f: sorted({H.distribution_label(f, b, name, e[2]) for e in sc["episodes"]}) for f in ("v1", "v2", "lqr_tuned")}
            print(f"  {name:28s} {len(sc['episodes']):4d} ep  {sc['horizon_s']:5.0f} s  v1 {'/'.join(lab['v1']):6s} "
                  f"v2 {'/'.join(lab['v2']):6s} LQR/LQG {'/'.join(lab['lqr_tuned']):6s}  {sc['description'][:70]}")
    n = sum(len(sc["episodes"]) for b in H.PRIMARY_BLOCKS for sc in blocks[b].values())
    print(f"\nprimary episodes per controller: {n}; controllers: {2 * len(cc['controllers']['seeds']) + len(cc['controllers']['baselines'])}")
    print(f"exposed seeds (sensitivity analysis excludes them): {len(ex)}; handling: {cc['exposure']['handling']}")
    print("block fingerprints:", json.dumps(H.block_fingerprints(blocks)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--check-freeze", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--from-saved", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    cc = H.load_compare_config()
    if a.dry_run:
        dry_run(cc)
    elif a.freeze:
        rec = H.write_freeze(cc)
        print(f"frozen: {H.FREEZE_PATH} (config sha256 {rec['config_sha256'][:16]}...; git-ignored: {rec['freeze_file_git_ignored']}; "
              f"frozen files not committed: {rec['frozen_files_not_committed']})")
    elif a.check_freeze:
        H.check_freeze(cc)
        print("freeze record matches: configuration, models, code, library versions and scenarios unchanged")
    elif a.run:
        res = H.run_all(cc, workers=a.workers)          # writes CSVs, manifest, summary.json, report.md and plots once
        print(json.dumps({k: res["confirmatory"][k].get("supported", res["confirmatory"][k].get("met"))
                          for k in ("T1", "T2", "T3", "T4", "P1b", "P3")}, indent=1))
        print("exposure-sensitive decisions:", res["exposure_sensitivity"]["changed"] or "none")
    elif a.from_saved:
        res, sub = H.reanalyze(H.OUT_DIR, cc)           # every statistic recomputed from the saved episode CSVs (no simulation)
        (sub / "report_reanalysis.md").write_text(H.report_md(res))
        print("wrote", sub, [str(p) for p in H.plot_summary(res, sub)])


if __name__ == "__main__":
    main()
