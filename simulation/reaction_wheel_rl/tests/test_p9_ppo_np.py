"""Numpy PPO used on the Pi: gradients against finite differences, exact save/restore, SB3-equivalent warm start."""
import numpy as np
import pytest

from p9 import PI_DIR, pi_module

M = pi_module("p9_ppo_np")


def _state(obs_dim=5, seed=0):
    rng = np.random.default_rng(seed)
    s = {}
    for p in ("p", "v"):
        s[p + "W0"] = rng.normal(0, 0.5, (8, obs_dim)); s[p + "b0"] = rng.normal(0, 0.1, 8)
        s[p + "W1"] = rng.normal(0, 0.5, (8, 8)); s[p + "b1"] = rng.normal(0, 0.1, 8)
        s[p + "W2"] = rng.normal(0, 0.5, (1, 8)); s[p + "b2"] = rng.normal(0, 0.1, 1)
    s["log_std"] = np.array([-1.0])
    return s


def _loss(ppo, obs, act, logp_old, A, ret):
    """The loss whose gradient PPO.update applies (one full batch, advantages already normalised)."""
    mu = ppo.actor.forward(obs)[0]
    ls = ppo.P["log_std"][0]
    z = (act - mu) / np.exp(ls)
    logp = -0.5 * z ** 2 - ls - 0.5 * M.LOG2PI
    ratio = np.exp(logp - logp_old)
    pg = -np.mean(np.minimum(ratio * A, np.clip(ratio, 1 - ppo.clip, 1 + ppo.clip) * A))
    v = ppo.critic.forward(obs)[0]
    return pg + ppo.vf * np.mean((v - ret) ** 2)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    n = 64
    ppo = M.PPO(_state(), epochs=1, batch_size=n, target_kl=None, max_grad_norm=1e9)
    obs = rng.normal(0, 1, (n, 5))
    mu = ppo.actor.forward(obs)[0]
    act = mu + 0.3 * rng.normal(size=n)
    logp_old = ppo.evaluate(obs, act)[0] + rng.normal(0, 0.05, n)       # ratios near 1, some clipped
    adv, ret = rng.normal(size=n), rng.normal(size=n)
    A = (adv - adv.mean()) / (adv.std() + 1e-8)
    captured = {}
    ppo._step = lambda G, value_only: captured.update({k: v.copy() for k, v in G.items()})
    ppo.rng = np.random.default_rng(0)
    ppo.update(obs, act, logp_old, adv, ret)
    G = captured
    eps = 1e-6
    for k in ("pW0", "pb1", "pW2", "vW1", "vb2", "log_std"):
        flat = ppo.P[k].reshape(-1)
        for i in rng.choice(flat.size, size=min(5, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps; lp = _loss(ppo, obs, act, logp_old, A, ret)
            flat[i] = old - eps; lm = _loss(ppo, obs, act, logp_old, A, ret)
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            assert G[k].reshape(-1)[i] == pytest.approx(num, rel=1e-4, abs=1e-7), k


def test_state_round_trip_is_exact():
    rng = np.random.default_rng(2)
    a = M.PPO(_state(6), epochs=2, batch_size=32, seed=5)
    obs = rng.normal(size=(100, 6)); act = rng.normal(size=100)
    logp, val = a.evaluate(obs, act)
    a.update(obs, act, logp, rng.normal(size=100), rng.normal(size=100))
    b = M.PPO(a.state(), epochs=2, batch_size=32)
    assert b.t == a.t
    for k in M.PARAM_KEYS:
        assert np.array_equal(a.P[k], b.P[k]) and np.array_equal(a.m[k], b.m[k]) and np.array_equal(a.v[k], b.v[k])
    # continuing from the restored state gives exactly the same next update (RNG state restored too)
    a.update(obs, act, logp, np.ones(100), np.zeros(100))
    b.update(obs, act, logp, np.ones(100), np.zeros(100))
    for k in M.PARAM_KEYS:
        assert np.array_equal(a.P[k], b.P[k])


def test_separate_gradient_clipping_keeps_actor_step():
    """A huge critic error must not shrink the actor step (joint clipping did, in the handoff's sessions)."""
    rng = np.random.default_rng(3)
    ppo = M.PPO(_state(), epochs=1, batch_size=64, target_kl=None)
    obs = rng.normal(size=(64, 5)); act = rng.normal(size=64)
    logp = ppo.evaluate(obs, act)[0]
    before = ppo.P["pW0"].copy()
    ppo.update(obs, act, logp, rng.normal(size=64), 1e4 * np.ones(64))
    assert np.abs(ppo.P["pW0"] - before).max() > 0.5 * ppo.lr


def test_v0_learner_init_has_training_optimizer_state():
    s = dict(np.load(PI_DIR / "p9_v0_learner_init.npz", allow_pickle=False))
    assert int(s["adam_t"]) == 58560                              # SB3 Adam step count of best.zip
    p = M.PPO(s)
    assert p.obs_dim == 5 and p.std == pytest.approx(np.exp(-1.887), rel=0.01)
