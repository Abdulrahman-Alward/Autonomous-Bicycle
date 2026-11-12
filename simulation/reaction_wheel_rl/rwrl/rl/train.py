"""PPO training on the reaction-wheel environment with reproducible seeding, checkpoints and validation.

Output per run and training seed (runs/ppo/<run>/seed_<s>/):
    run.json         full configuration, seeds, versions and source hashes, throughput
    progress.csv     SB3 training diagnostics (rollout/train/time keys)
    monitor.csv      per-episode training returns and lengths (VecMonitor)
    validation.csv   validation results at every validation point
    checkpoints/     step_<n>.zip every training.checkpoint_every steps
    best.zip         highest mean validation return (tie-break: success rate)
    final.zip        model at the end of training
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from ..config import CONFIG_DIR, load_config
from ..scenarios import EVAL_SEED_BASE
from .export import extract_actor
from .validation import validate

RWRL_DIR = Path(__file__).resolve().parents[1]
ROOT = RWRL_DIR.parent
TRAIN_CONFIG = CONFIG_DIR / "train_ppo.toml"


def load_train_config(path=TRAIN_CONFIG, overrides=None) -> dict:
    with open(path, "rb") as fh:
        tc = tomllib.load(fh)
    for sec, vals in (overrides or {}).items():
        for k, v in vals.items():
            if k not in tc[sec]:
                raise KeyError(f"unknown training config key {sec}.{k}")
            tc[sec][k] = v
    return tc


def env_config(tc) -> dict:
    return load_config(CONFIG_DIR / tc["env"]["config"], tc["env"].get("overrides", {}))


def training_env_seeds(tc, seed):
    n, stride = tc["ppo"]["n_envs"], tc["training"]["env_seed_stride"]
    return [seed * stride + i for i in range(n)]


def validation_seeds(tc):
    v = tc["validation"]
    return list(range(v["seed_start"], v["seed_start"] + v["episodes"]))


def check_seed_separation(tc, seeds):
    """Training env seeds, validation seeds and evaluation seeds must be disjoint."""
    train = {s for seed in seeds for s in training_env_seeds(tc, seed)}
    val = set(validation_seeds(tc))
    if train & val:
        raise ValueError("training and validation seeds overlap")
    if max(train | val) >= EVAL_SEED_BASE:
        raise ValueError(f"training/validation seeds must be below EVAL_SEED_BASE = {EVAL_SEED_BASE}")
    if tc["ppo"]["n_envs"] > tc["training"]["env_seed_stride"]:
        raise ValueError("n_envs must not exceed env_seed_stride (seeds of different runs would overlap)")


def _hash_files(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def provenance(cfg) -> dict:
    import gymnasium
    import stable_baselines3
    import torch
    from .._rwp import RWP_DIR
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
                     "gymnasium": gymnasium.__version__},
        "rwrl_source_hash": _hash_files(list(RWRL_DIR.rglob("*.py"))),
        "rwp_source_hash": _hash_files(list((RWP_DIR / "rwp").glob("*.py"))),
        "param_file_hash": _hash_files([RWP_DIR / "params" / cfg["sim"]["params"]]),
        "illustrative": True,
    }


def make_vec_env(cfg, n_envs, kind):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from ..env import ReactionWheelBalanceEnv
    fns = [lambda c=copy.deepcopy(cfg): ReactionWheelBalanceEnv(config=c) for _ in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method="spawn") if kind == "subproc" else DummyVecEnv(fns)
    return venv


def linear_schedule(lr):
    """Linear decay lr -> 0, clamped at 0.

    SB3 finishes the last rollout even when it passes total_timesteps, so the final
    update runs with progress_remaining < 0. Without the clamp that update used a
    negative learning rate (gradient ascent); found in the 200k pilot (final.zip lr = -7.2e-6).
    """
    def schedule(progress_remaining):
        return lr * max(progress_remaining, 0.0)
    return schedule


def build_model(tc, venv, seed, log_dir=None):
    import torch
    from stable_baselines3 import PPO
    p = tc["ppo"]
    torch.set_num_threads(int(p["torch_threads"]))
    lr = p["learning_rate"]
    schedule = linear_schedule(lr) if p["lr_schedule"] == "linear" else lr
    act = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[p["activation"]]
    model = PPO("MlpPolicy", venv, n_steps=p["n_steps"], batch_size=p["batch_size"], n_epochs=p["n_epochs"],
                learning_rate=schedule, gamma=p["gamma"], gae_lambda=p["gae_lambda"], clip_range=p["clip_range"],
                ent_coef=p["ent_coef"], vf_coef=p["vf_coef"], max_grad_norm=p["max_grad_norm"],
                target_kl=p["target_kl"], seed=seed, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=list(p["net_arch"]), vf=list(p["net_arch"])),
                                   activation_fn=act, log_std_init=p["log_std_init"]))
    # PPO(seed=...) re-seeds the envs with seed + i; replace with the documented stride scheme.
    venv.seed(training_env_seeds(tc, seed)[0])
    if log_dir is not None:
        from stable_baselines3.common.logger import configure
        model.set_logger(configure(str(log_dir), ["csv"]))
    return model


def _callback_class():
    from stable_baselines3.common.callbacks import BaseCallback

    class TrainingMonitor(BaseCallback):
        """Checkpoints and validation at fixed timestep intervals; keeps best.zip by validation return."""

        def __init__(self, out, tc, cfg, workers):
            super().__init__()
            self.out, self.tc, self.cfg, self.workers = Path(out), tc, cfg, workers
            self.next_ckpt = tc["training"]["checkpoint_every"]
            self.next_val = tc["validation"]["every"]
            self.best = None
            self.val_seconds = 0.0
            self.history = []
            self.lr_history = []     # (timesteps, optimizer lr actually used by the update that just ran)

        def _optimizer_lr(self):
            return float(self.model.policy.optimizer.param_groups[0]["lr"])

        def _on_training_start(self):
            (self.out / "checkpoints").mkdir(parents=True, exist_ok=True)
            self.pool = mp.get_context("spawn").Pool(self.workers) if self.workers > 1 else None

        def _on_rollout_start(self):
            # called before every rollout; from the second one on, the previous update has run
            if self.num_timesteps > 0:
                self.lr_history.append((self.num_timesteps, self._optimizer_lr()))

        def _on_step(self):
            if self.num_timesteps >= self.next_ckpt:
                self.model.save(self.out / "checkpoints" / f"step_{self.num_timesteps}.zip")
                self.next_ckpt += self.tc["training"]["checkpoint_every"]
            if self.num_timesteps >= self.next_val:
                self.validate()
                self.next_val += self.tc["validation"]["every"]
            return True

        def validate(self):
            t0 = time.perf_counter()
            res = validate(extract_actor(self.model), self.cfg, validation_seeds(self.tc), self.pool)
            self.val_seconds += time.perf_counter() - t0
            res = {"timesteps": self.num_timesteps, **res}
            self.history.append(res)
            for k, v in res.items():
                if k != "timesteps":
                    self.logger.record(f"validation/{k}", v)
            path = self.out / "validation.csv"
            new = not path.exists()
            with open(path, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(res))
                if new:
                    w.writeheader()
                w.writerow(res)
            key = (res["mean_return"], res["success_rate"])
            if self.best is None or key > self.best[0]:
                self.best = (key, self.num_timesteps)
                self.model.save(self.out / "best.zip")
            print(f"  [{self.num_timesteps:>8d}] validation: success {res['success_rate']:.2f}, "
                  f"return {res['mean_return']:.1f}, final |w| {res['mean_final_omega']:.1f} rad/s, "
                  f"TV {res['mean_action_tv']:.1f}/s, saturated {res['mean_saturated_frac']:.3f}", flush=True)

        def _on_training_end(self):
            self.lr_history.append((self.num_timesteps, self._optimizer_lr()))   # after the final update
            if not self.history or self.history[-1]["timesteps"] != self.num_timesteps:
                self.validate()
            if self.pool is not None:
                self.pool.close()
                self.pool.join()

    return TrainingMonitor


def train(seed, timesteps, out_dir, tc=None, run_name="run"):
    """Train one seed. Returns the run summary (also written to run.json)."""
    from stable_baselines3.common.vec_env import VecMonitor
    tc = tc or load_train_config()
    check_seed_separation(tc, [seed])
    cfg = env_config(tc)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    venv = VecMonitor(make_vec_env(cfg, tc["ppo"]["n_envs"], tc["ppo"]["vec_env"]), str(out / "monitor.csv"))
    model = build_model(tc, venv, seed, log_dir=out)
    meta = {"run": run_name, "seed": seed, "timesteps_requested": int(timesteps), "train_config": tc,
            "env_config": cfg, "training_env_seeds": training_env_seeds(tc, seed),
            "validation_seeds": [validation_seeds(tc)[0], validation_seeds(tc)[-1]],
            "eval_seed_base": EVAL_SEED_BASE, **provenance(cfg), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    cb = _callback_class()(out, tc, cfg, int(tc["validation"]["workers"]))
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(timesteps), callback=cb, progress_bar=False)
    wall = time.perf_counter() - t0
    model.save(out / "final.zip")
    venv.close()
    meta.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "timesteps_done": int(model.num_timesteps),
                 "wall_seconds": wall, "validation_seconds": cb.val_seconds,
                 "steps_per_second_overall": model.num_timesteps / wall,
                 "steps_per_second_excluding_validation": model.num_timesteps / max(wall - cb.val_seconds, 1e-9),
                 "best_timesteps": cb.best[1] if cb.best else None, "validation_history": cb.history,
                 "lr_history": cb.lr_history, "min_optimizer_lr": min(lr for _, lr in cb.lr_history)})
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    return meta
