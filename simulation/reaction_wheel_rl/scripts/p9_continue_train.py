"""Continue PPO training from P9-fit v0 in simulation (warm start with actor, critic and Adam state).

    .venv/bin/python scripts/p9_continue_train.py --config configs/train_p9_fit_v1.toml --obs v1 --seed 10 \
        --timesteps 2e6 --run-name p9_fit_v1

Output: runs/ppo/<run-name>/seed_<s>/ with run.json (config, provenance, warm-start check), progress.csv, monitor.csv,
validation.csv, checkpoints/, best.zip (highest mean validation return), final.zip, export/{best,final}_actor.npz
(+ parity), learner_init_best.npz (numpy learner checkpoint for the Pi). Simulation only; parameters are estimates.
P9-fit v0 itself (runs/ppo/p9_fit_v0) is only read.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def validate(actor_path, cfg, p9, seeds, pool):
    from p9.evaluate import NumpyPolicy, run_episode
    from p9.simenv import P9Env
    rows = pool.map(_val_one, [(str(actor_path), cfg, p9, s) for s in seeds])
    a = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    return {"episodes": len(rows), "success_rate": float(a("survived").mean()), "mean_return": float(a("return").mean()),
            "mean_duration_s": float(a("duration_s").mean()), "mean_final_w": float(a("final_w").mean()),
            "mean_sat_frac": float(a("sat_frac").mean()), "mean_osc_2_8hz": float(a("osc_2_8hz").mean())}


def _val_one(args):
    from p9.evaluate import NumpyPolicy, run_episode
    from p9.simenv import P9Env
    path, cfg, p9, seed = args
    pol = NumpyPolicy(path)
    ep = run_episode(P9Env(cfg, dict(p9, obs=pol.obs)), pol, seed, None, max_duty=float(p9["max_duty"]))
    return {k: ep.metrics[k] for k in ("survived", "return", "duration_s", "final_w", "sat_frac", "osc_2_8hz")}


def export(model, out_npz, env_obs_dim):
    """Export the deterministic actor and check parity with SB3 predict on random observations."""
    import torch
    from rwrl.rl.export import extract_actor, forward, save_npz
    a = extract_actor(model)
    save_npz(a, out_npz)
    X = np.random.default_rng(0).uniform(-5, 5, (5000, env_obs_dim)).astype(np.float32)
    sb3, _ = model.predict(X, deterministic=True)
    return {"max_abs_diff_vs_predict": float(np.max(np.abs(sb3 - forward(a, X))))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--obs", choices=["v0", "v1"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=float, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--init", default=None, help="SB3 zip to continue from (default: [p9] init = P9-fit v0 best.zip)")
    a = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    from rwrl.rl.train import build_model, check_seed_separation, provenance, training_env_seeds, validation_seeds
    from p9.simenv import env_and_p9_config, make_env, train_config
    from p9 import warmstart, P9_DIR, pi_module
    import hashlib

    tc = train_config(HERE / a.config if not Path(a.config).is_absolute() else Path(a.config))
    tc.setdefault("p9", {})["obs"] = a.obs
    check_seed_separation(tc, [a.seed])
    cfg, p9 = env_and_p9_config(tc)
    init = Path(a.init) if a.init else HERE / p9["init"]
    out = HERE / "runs" / "ppo" / a.run_name / f"seed_{a.seed}"
    if (out / "final.zip").exists():
        raise SystemExit(f"{out} already has final.zip - refusing to overwrite a finished run")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "export").mkdir(exist_ok=True)

    n = tc["ppo"]["n_envs"]
    venv = VecMonitor(SubprocVecEnv([partial(make_env, cfg, p9) for _ in range(n)], start_method="spawn"),
                      str(out / "monitor.csv"))
    model = build_model(tc, venv, a.seed, log_dir=out)
    src = PPO.load(init, device="cpu")
    info = warmstart.transfer(src, model)
    check = warmstart.verify_transfer(src, model)
    if max(check.values()) > 1e-5:
        raise SystemExit(f"warm start does not reproduce the source policy: {check}")
    print(f"warm start from {init.name}: {info}, max diff {check}", flush=True)

    def h(paths):
        g = hashlib.sha256()
        for p in sorted(paths):
            g.update(p.name.encode()); g.update(p.read_bytes())
        return g.hexdigest()[:16]

    meta = {"run": a.run_name, "seed": a.seed, "obs": a.obs, "timesteps_requested": int(a.timesteps), "train_config": tc,
            "env_config": cfg, "p9": p9, "init": str(init.relative_to(HERE)), "init_sha256": hashlib.sha256(init.read_bytes()).hexdigest(),
            "warm_start": info, "warm_start_check": check, "training_env_seeds": training_env_seeds(tc, a.seed),
            "validation_seeds": [validation_seeds(tc)[0], validation_seeds(tc)[-1]], **provenance(cfg),
            "p9_source_hash": h(list(P9_DIR.glob("*.py")) + [P9_DIR / "pi" / "p9_core.py"]),
            "wheel_tau_s": pi_module("p9_core").WHEEL_TAU_S, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "SIMULATION ONLY - estimated P9 parameters"}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))

    pool = mp.get_context("spawn").Pool(int(tc["validation"]["workers"]))
    vseeds = validation_seeds(tc)
    history, best = [], [None]
    obs_dim = model.observation_space.shape[0]

    def do_validate(step):
        tmp = out / "export" / "_val_actor.npz"
        export(model, tmp, obs_dim)
        res = {"timesteps": step, **validate(tmp, cfg, p9, vseeds, pool)}
        history.append(res)
        new = not (out / "validation.csv").exists()
        with open(out / "validation.csv", "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(res))
            if new:
                w.writeheader()
            w.writerow(res)
        key = (res["mean_return"], res["success_rate"])
        if best[0] is None or key > best[0][0]:
            best[0] = (key, step)
            model.save(out / "best.zip")
        print(f"  [{step:>8d}] val success {res['success_rate']:.2f} return {res['mean_return']:.0f} "
              f"dur {res['mean_duration_s']:.1f}s |w| {res['mean_final_w']:.2f} sat {res['mean_sat_frac']:.2f}", flush=True)

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_ckpt = tc["training"]["checkpoint_every"]
            self.next_val = tc["validation"]["every"]

        def _on_step(self):
            if self.num_timesteps >= self.next_ckpt:
                self.model.save(out / "checkpoints" / f"step_{self.num_timesteps}.zip")
                self.next_ckpt += tc["training"]["checkpoint_every"]
            if self.num_timesteps >= self.next_val:
                do_validate(self.num_timesteps)
                self.next_val += tc["validation"]["every"]
            return True

    do_validate(0)                       # the warm-started model = v0 (step 0 reference on the new conditions)
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(a.timesteps), callback=CB(), progress_bar=False, reset_num_timesteps=True)
    wall = time.perf_counter() - t0
    model.save(out / "final.zip")
    if not history or history[-1]["timesteps"] != model.num_timesteps:
        do_validate(model.num_timesteps)
    venv.close()
    pool.close(); pool.join()
    (out / "export" / "_val_actor.npz").unlink(missing_ok=True)
    par = {}
    for which in ("best", "final"):
        m = PPO.load(out / f"{which}.zip", device="cpu")
        par[which] = export(m, out / "export" / f"{which}_actor.npz", obs_dim)
        np.savez(out / f"learner_init_{which}.npz", **warmstart.numpy_learner_state(m))
    meta.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "timesteps_done": int(model.num_timesteps),
                 "wall_seconds": wall, "steps_per_second": model.num_timesteps / wall, "best_timesteps": best[0][1],
                 "validation_history": history, "export_parity": par})
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"done: {model.num_timesteps} steps in {wall:.0f} s; best at {best[0][1]}", flush=True)


if __name__ == "__main__":
    main()
