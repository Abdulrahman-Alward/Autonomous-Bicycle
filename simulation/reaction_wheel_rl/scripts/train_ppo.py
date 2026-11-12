"""Train PPO on the reaction-wheel environment (illustrative parameters; simulation only).

    .venv/bin/python scripts/train_ppo.py --pilot --seeds 0 --run-name pilot        # 200k-step pilot
    .venv/bin/python scripts/train_ppo.py --seeds 0 1 2 3 4 --run-name main         # full budget (Checkpoint B)
    .venv/bin/python scripts/train_ppo.py --reward-variant B --seeds 0 --timesteps 1e6 --run-name reward_ablation/B
    .venv/bin/python scripts/train_ppo.py --config configs/train_ppo_v2.toml --seeds 0 --pilot --run-name v2_pilot   # #78/#79

Each seed is trained in turn into runs/ppo/<run-name>/seed_<s>/ (see rwrl/rl/train.py).
--reward-variant applies the reward overrides of configs/reward_ablation.toml (variant A = original reward).
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from rwrl.rl.train import check_seed_separation, load_train_config, train  # noqa: E402

ABLATION = HERE / "configs" / "reward_ablation.toml"


def apply_reward_variant(tc, variant):
    """Merge a reward variant's overrides into the training config's environment overrides."""
    with open(ABLATION, "rb") as fh:
        variants = tomllib.load(fh)["variants"]
    if variant not in variants:
        raise SystemExit(f"unknown reward variant {variant!r}; choose from {sorted(variants)}")
    ov = dict(tc["env"].get("overrides", {}))
    ov["reward"] = {**ov.get("reward", {}), **variants[variant]["reward"]}
    tc["env"]["overrides"] = ov
    tc["env"]["reward_variant"] = variant
    return tc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--timesteps", type=float)
    ap.add_argument("--pilot", action="store_true", help="use training.pilot_timesteps")
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--out", default=str(HERE / "runs" / "ppo"))
    ap.add_argument("--reward-variant", help="A, B or C from configs/reward_ablation.toml")
    ap.add_argument("--config", default=str(HERE / "configs" / "train_ppo.toml"),
                    help="training configuration (default: the original v1 file; v2: configs/train_ppo_v2.toml)")
    a = ap.parse_args(argv)
    tc = load_train_config(a.config)
    if a.reward_variant:
        tc = apply_reward_variant(tc, a.reward_variant)
    seeds = a.seeds if a.seeds is not None else tc["training"]["seeds"]
    steps = a.timesteps or (tc["training"]["pilot_timesteps"] if a.pilot else tc["training"]["total_timesteps"])
    check_seed_separation(tc, seeds)
    run_dir = Path(a.out) / a.run_name
    if any((run_dir / f"seed_{s}").exists() for s in seeds):
        ap.error(f"{run_dir} already has some of these seeds; choose another --run-name")
    for s in seeds:
        print(f"=== run {a.run_name}, training seed {s}, {int(steps):,} steps ===", flush=True)
        meta = train(s, steps, run_dir / f"seed_{s}", tc, a.run_name)
        print(json.dumps({k: meta[k] for k in ("timesteps_done", "wall_seconds", "validation_seconds",
                                               "steps_per_second_overall", "steps_per_second_excluding_validation",
                                               "best_timesteps")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
