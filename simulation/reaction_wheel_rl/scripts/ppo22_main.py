"""PPO v2.2 sensor-aware retraining (configs/ppo22_main.toml). SIMULATION ONLY.

    RUNS=<original checkout>/simulation/reaction_wheel_rl/runs/ppo/v2_main      # frozen v2 models, read only
    .venv/bin/python scripts/ppo22_main.py --runs-root $RUNS --smoke          # code check in a temp folder
    .venv/bin/python scripts/ppo22_main.py --runs-root $RUNS --freeze         # once, before everything else
    .venv/bin/python scripts/ppo22_main.py --runs-root $RUNS --reference      # LQR selection reference, before training
    .venv/bin/python scripts/ppo22_main.py --runs-root $RUNS --train all      # seeds 30-34, each once
    .venv/bin/python scripts/ppo22_main.py --runs-root $RUNS --select         # frozen #79 rule on distribution T, once
    .venv/bin/python scripts/ppo22_main.py --runs-root $RUNS --develop        # development evaluation and gate, once
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from ppo22 import main as P  # noqa: E402


def smoke(mc, runs_root):
    import rwrl.rl.train as T
    from stable_baselines3.common.vec_env import DummyVecEnv
    from ppo22.env import make_env
    timing = P.conditions(mc)["T"]
    T.make_vec_env = lambda cfg, n, kind: DummyVecEnv([lambda: make_env(cfg, timing) for _ in range(n)])
    tc = P.train_config(mc)
    tc["ppo"].update(n_envs=2, vec_env="dummy", n_steps=256)
    tc["validation"]["every"] = 10 ** 9
    with tempfile.TemporaryDirectory() as d:
        meta = T.train(99, 1024, Path(d) / "seed_99", tc, run_name="v22_smoke")
        a = P.actor(Path(d) / "seed_99" / "final.zip")
    print(f"smoke training: {meta['timesteps_done']} steps in {meta['wall_seconds']:.1f} s (temp folder, deleted)")
    ctrls = {"smoke_actor": ("actor", a), "v2_s2": ("actor", P.actor(P.check_v2(runs_root)["v2_s2"])),
             "lqr_tuned": ("baseline", "lqr_tuned")}
    base = mc["development"]["smoke_seed_base"]
    jobs = [(c, d, n, base + i, {}, {"block": "delay"}) for c in ("T", "N", "M", "Mplus") for d in (1, 3)
            for n in ctrls for i in range(2)]
    jobs += [("M", 1, n, base + 10, {"theta_bias": 0.035}, {"block": "bias+2"}) for n in ctrls]
    rows = P.run_jobs(jobs, {"cfg": P.env_cfg(mc), "conditions": P.conditions(mc), "ctrls": ctrls,
                             "horizon_s": 2.0}, 4)
    for r in rows[:: max(1, len(rows) // 12)]:
        print(f"  {r['block']:7s} {r['condition']:5s} d{r['delay']} {r['controller']:11s} success {r['success']:.0f} "
              f"age {r['imu_mean_age_ms']:.2f} ms repeats {r['imu_repeat_share']:.3f}")
    print(f"smoke: {len(rows)} episodes of 2 s on seeds {base:,}+ (not a result)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--smoke", "--freeze", "--check-freeze", "--reference", "--select", "--develop"):
        g.add_argument(f, action="store_true")
    g.add_argument("--train", help="a seed number or 'all'")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    mc = P.load_config()
    print(P.LABEL)
    if a.smoke:
        smoke(mc, a.runs_root)
    elif a.freeze:
        rec = P.write_freeze(mc, a.runs_root)
        print(f"frozen {len(rec['files'])} files and {len(rec['v2_models'])} v2 models -> {P.FREEZE}")
    elif a.check_freeze:
        P.check_freeze(a.runs_root)
        print("freeze matches")
    elif a.reference:
        ref = P.make_reference(mc, a.runs_root, a.workers)
        print(json.dumps({d: {k: round(v, 4) for k, v in s.items()} for d, s in ref["summary"].items()}, indent=1))
    elif a.train:
        seeds = mc["training"]["seeds"] if a.train == "all" else [int(a.train)]
        for s in seeds:
            t0 = time.time()
            meta = P.train_seed(mc, s, a.runs_root)
            print(f"seed {s}: {meta['timesteps_done']} steps in {time.time() - t0:.0f} s", flush=True)
    elif a.select:
        print(json.dumps(P.run_selection(mc, a.runs_root, a.workers), indent=1))
    else:
        res = P.run_development(mc, a.runs_root, a.workers)
        print(f"{res['episodes']} episodes in {res['wall_seconds']:.0f} s; determinism mismatches "
              f"{res['determinism']['mismatches']} of {res['determinism']['rerun']}")
        print("decision:", res["gate"]["decision"], "-", res["gate"]["decision_text"])


if __name__ == "__main__":
    main()
