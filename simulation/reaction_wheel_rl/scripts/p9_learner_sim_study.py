"""What can p9_learn.py achieve in a realistic hardware budget? Simulated robots, the learner's default settings.

For each starting policy {v0 (6-input, w_hat column zero = exactly v0), v1 candidate} and each simulated robot
(parameters drawn from the training distribution, operator zero error 1.5 deg + 0.2 deg jitter per trial):
  1. one learning session of 60 trials (learning 20 s, A/B evaluation 30 s, rest 30 s, eval_pairs 3, ...) - about one
     hour of robot time on the real P9;
  2. the starting policy and the session's final incumbent are tested on the same robot, 40 paired 60 s trials.
SIMULATION ONLY; robot-simulator seeds 7,0xx,xxx (registered P9 range, never #80 held-out seeds).

    python scripts/p9_learner_sim_study.py [--trials 60] [--robots 3] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import shutil
import sys
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))

INITS = {"v0": "p9/pi/p9_v0_learner_init_obs6.npz", "v1_seed11": "runs/ppo/p9_fit_v1/seed_11/learner_init_best.npz"}
OUT = RL / "runs/p9_learner_sim_study"


def test_policy(actor_path, truth, seed, n=40, seconds=60.0):
    from p9 import pi_module
    from p9.robot_sim import SimIO
    core = pi_module("p9_core")
    act = core.Actor(str(actor_path))
    io = SimIO(truth=truth, zero_error_deg=1.5, seed=seed, per_trial_jitter_deg=0.2)
    durs = []
    for k in range(n):
        io.begin_trial(k)
        hist, w = [0.0] * 3, core.WheelSpeedEstimate()
        t = 0.0
        for step in range(int(seconds / core.DT)):
            lean, thd, _ = io.read()
            th = math.radians(lean - 90.0)                    # as on the robot: lean minus the measured zero (90 deg)
            if abs(math.degrees(th)) > 20.0:
                break
            o = core.observation(th, thd, hist, w.value if act.obs_dim == 6 else None)
            u = act(o)
            io.drive(u)
            w.update(io.u)
            hist = [u] + hist[:-1]
            io.wait_until(0)
            t = (step + 1) * core.DT
        io.stop()
        durs.append(t)
    return durs


def one(args):
    init_name, robot = args
    from p9 import pi_module
    from p9.robot_sim import SIM_APPROVAL, AutoAuthorizer, SimIO
    L = pi_module("p9_learn")
    truth = SimIO(randomize_truth=True, seed=10 + robot).truth
    sdir = OUT / f"{init_name}_robot{robot}"
    shutil.rmtree(sdir, ignore_errors=True)
    sess = L.Session.create(str(sdir), str(RL / INITS[init_name]), {})
    io = SimIO(truth=truth, zero_error_deg=1.5, seed=20 + robot, per_trial_jitter_deg=0.2)
    n = L.run_session(sess, io, AutoAuthorizer(), SIM_APPROVAL, zero_deg=90.0, max_trials=TRIALS, out=lambda *a: None)
    st = sess.state
    evals = []
    p = sdir / "evaluations.csv"
    if p.exists():
        import csv
        evals = [r["action"] for r in csv.DictReader(open(p))]
    start = sdir / "actors" / "v0000.npz"
    final = sdir / "actors" / f"v{st['incumbent']:04d}.npz"
    d0 = test_policy(start, truth, seed=40 + robot)
    d1 = d0 if st["incumbent"] == 0 else test_policy(final, truth, seed=40 + robot)
    learn_steps = int(sum(1 for _ in open(sdir / "trials.csv")) - 1)
    return {"init": init_name, "robot": robot, "trials": n, "updates": st["updates"], "ab_rounds": evals,
            "final_incumbent": st["incumbent"], "learning_stopped": st["learning_stopped"],
            "start_mean_s": float(np.mean(d0)), "final_mean_s": float(np.mean(d1)),
            "start_full60": float(np.mean(np.array(d0) >= 60 - 1e-6)), "final_full60": float(np.mean(np.array(d1) >= 60 - 1e-6)),
            "paired_diff_s": float(np.mean(np.array(d1) - np.array(d0))),
            "trial_rows": learn_steps}


TRIALS = 60


def main(argv=None):
    global TRIALS
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--robots", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    TRIALS = a.trials
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(i, r) for i in INITS for r in range(a.robots)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = pool.map(one, jobs)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    L = ["| Start | Robot | Trials | PPO updates | A/B outcomes | Final incumbent | Mean balance s (start -> final, 40 x 60 s) | "
         "Full 60 s (start -> final) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['init']} | {r['robot']} | {r['trials']} | {r['updates']} | {', '.join(r['ab_rounds']) or '-'} | "
                 f"v{r['final_incumbent']:04d} | {r['start_mean_s']:.1f} -> {r['final_mean_s']:.1f} | "
                 f"{r['start_full60']:.2f} -> {r['final_full60']:.2f} |")
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
