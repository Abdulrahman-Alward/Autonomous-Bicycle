"""Training, validation and evaluation seeds (and the random streams they produce) are disjoint."""
import numpy as np
import pytest
from gymnasium.utils import seeding

import rwrl
from rwrl.rl.train import check_seed_separation, load_train_config, training_env_seeds, validation_seeds
from rwrl.scenarios import EVAL_SEED_BASE, build


def entropies(seed, k):
    g, _ = seeding.np_random(seed)
    return [int(g.integers(0, 2 ** 63 - 1)) for _ in range(k)]


def test_seed_ranges_disjoint():
    tc = load_train_config()
    seeds = tc["training"]["seeds"]
    check_seed_separation(tc, seeds)
    train = {s for seed in seeds for s in training_env_seeds(tc, seed)}
    val = set(validation_seeds(tc))
    ev = {s for sc in build().values() for s, _, _ in sc["episodes"]}
    assert not (train & val) and not (train & ev) and not (val & ev)
    assert max(train | val) < EVAL_SEED_BASE <= min(ev)


def test_overlapping_configuration_is_rejected():
    tc = load_train_config()
    tc["validation"]["seed_start"] = 10_000          # collides with training seed 1, env 0
    with pytest.raises(ValueError):
        check_seed_separation(tc, [1])


def test_episode_entropy_matches_replica():
    env = rwrl.ReactionWheelBalanceEnv()
    env.reset(seed=123)
    got = [env.episode["entropy"]]
    for _ in range(4):
        env.reset()
        got.append(env.episode["entropy"])
    assert got == entropies(123, 5)


def test_random_streams_do_not_collide():
    """Every episode stream of a 3M-step run (worst case: 30-step episodes) vs every validation/eval episode."""
    tc = load_train_config()
    per_env = 15_000
    train = set()
    for seed in tc["training"]["seeds"]:
        for s in training_env_seeds(tc, seed):
            train.update(entropies(s, per_env))
    val = {entropies(s, 1)[0] for s in validation_seeds(tc)}
    ev = {entropies(s, 1)[0] for sc in build().values() for s, _, _ in sc["episodes"]}
    assert len(train) == per_env * 5 * tc["ppo"]["n_envs"]
    assert not (train & val) and not (train & ev) and not (val & ev)


def drift_check_seeds():
    import tomllib
    from pathlib import Path
    with open(Path(__file__).resolve().parents[1] / "configs" / "reward_ablation.toml", "rb") as fh:
        d = tomllib.load(fh)["drift_check"]
    return list(range(d["seed_start"], d["seed_start"] + d["episodes"]))


def test_drift_check_seeds_disjoint_from_training_validation_and_eval():
    """The 30 s wheel-speed drift check (reward ablation) uses its own validation-block seeds."""
    tc = load_train_config()
    drift = set(drift_check_seeds())
    train = {s for seed in tc["training"]["seeds"] for s in training_env_seeds(tc, seed)}
    ev = {s for sc in build().values() for s, _, _ in sc["episodes"]}
    assert not (drift & train) and not (drift & set(validation_seeds(tc))) and not (drift & ev)
    assert max(drift) < EVAL_SEED_BASE
    per_env = 15_000
    streams = set()
    for seed in tc["training"]["seeds"]:
        for s in training_env_seeds(tc, seed):
            streams.update(entropies(s, per_env))
    assert not streams & {entropies(s, 1)[0] for s in drift}


def test_training_seeds_give_independent_initialisation_and_streams():
    """Seeds 0-4: different initial network weights, disjoint env seeds and different first episodes."""
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
    from rwrl.rl.train import build_model, env_config
    tc = load_train_config()
    tc["ppo"].update(n_envs=2, vec_env="dummy")
    cfg = env_config(tc)
    weights, first = [], []
    for seed in tc["training"]["seeds"]:
        venv = DummyVecEnv([lambda: rwrl.ReactionWheelBalanceEnv(config=cfg)] * 2)
        model = build_model(tc, venv, seed)
        weights.append(torch.cat([p.detach().flatten() for p in model.policy.parameters()]))
        first.append(entropies(training_env_seeds(tc, seed)[0], 1)[0])
    for i in range(len(weights)):
        for j in range(i + 1, len(weights)):
            assert not torch.equal(weights[i], weights[j])
    assert len(set(first)) == len(first)
