"""Deterministic seeding, and sensor noise that does not depend on the controller's actions."""
import numpy as np

from conftest import rollout


def test_same_seed_same_episode(env):
    acts = np.random.default_rng(1).uniform(-1, 1, 300)
    a, b = rollout(env, acts, 42), rollout(env, acts, 42)
    assert np.array_equal(np.array(a["obs"]), np.array(b["obs"]))
    assert a["rew"] == b["rew"]
    assert a["info"][0]["true_state"].tolist() == b["info"][0]["true_state"].tolist()


def test_different_seeds_differ(env):
    acts = np.zeros(50)
    a, b = rollout(env, acts, 1), rollout(env, acts, 2)
    assert not np.array_equal(np.array(a["obs"][:5]), np.array(b["obs"][:5]))


def test_episode_settings_do_not_depend_on_actions(env):
    env.reset(seed=7)
    ep1 = dict(env.episode)
    rollout(env, np.ones(100), 7)
    ep2 = dict(env.episode)
    for k in ("theta0", "theta_dot0", "omega0", "delay", "deadband", "push", "theta_bias", "gyro_bias"):
        assert ep1[k] == ep2[k]
    assert ep1["params"] == ep2["params"]


def test_tilt_noise_sequence_is_identical_for_different_controllers(env):
    """measured - true lean (bias + noise) must be the same whatever the actions are."""
    def err(actions):
        out = rollout(env, actions, 11)
        n = min(len(out["obs"]), 60)
        return np.array([out["obs"][k][0] * env.theta_max - out["x"][k][0] for k in range(n)])
    e1 = err(np.zeros(60))
    e2 = err(np.random.default_rng(3).uniform(-1, 1, 60))
    n = min(len(e1), len(e2))
    assert np.allclose(e1[:n], e2[:n], atol=1e-6)   # float32 observation rounding
