"""P9-fit v0 integration: frozen files unchanged, exported actor parity, observation layouts, warm start."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from p9 import PI_DIR, RL_DIR, V0_ACTOR, pi_module

core = pi_module("p9_core")


def _sums():
    for line in (RL_DIR / "p9/SHA256SUMS_v0.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            h, rest = line.split(None, 1)
            yield h, rest.split("    #")[0].strip()


# Listed in SHA256SUMS_v0.txt but deliberately NOT committed (generated training by-products, and a zip holding a
# pickle that must never be loaded); kept in the 2026-12-12 backup. They are checked whenever present.
NOT_COMMITTED = ("/checkpoints/", "/final.zip", "/monitor.csv", "/progress.csv", "P9_85_mass_props.zip")


def test_frozen_v0_files_unchanged():
    sums = list(_sums())
    missing = [p for _, p in sums if not (RL_DIR / p).exists()]
    assert all(any(x in p for x in NOT_COMMITTED) for p in missing), f"frozen P9-fit v0 files missing: {missing}"
    bad = [p for h, p in sums if (RL_DIR / p).exists() and hashlib.sha256((RL_DIR / p).read_bytes()).hexdigest() != h]
    assert not bad, f"frozen P9-fit v0 files changed: {bad}"


def test_exported_actor_matches_test_vectors():
    tv = json.loads((RL_DIR / "runs/ppo/p9_fit_v0/seed_0/export/test_vectors.json").read_text())
    a = core.Actor(V0_ACTOR)
    assert a.obs_dim == 5 and a.obs_version == "v0"
    for o, u in zip(tv["obs"], tv["act"]):
        assert abs(a(np.array(o, np.float32)) - float(np.ravel(u)[0])) < 1e-5     # clipped, as sent to the motor


def test_demo_script_actor_equals_core_actor(monkeypatch):
    import sys
    import types
    for name in ("serial", "gpiozero"):                           # Pi-only modules: only the Actor class is used here
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.Serial = stub.PWMOutputDevice = stub.DigitalOutputDevice = object
            monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.syspath_prepend(str(PI_DIR))                       # the demo imports its sibling p9_balance
    demo = pi_module("p9_rl_run")
    a, d = core.Actor(V0_ACTOR), demo.Actor(str(PI_DIR / "p9_fit_actor.npz"))
    rng = np.random.default_rng(0)
    for _ in range(200):
        o = rng.uniform(-2, 2, 5).astype(np.float32)
        assert abs(a(o) - float(d(o))) < 1e-5


def test_observation_layouts():
    o5 = core.observation(math.radians(2.0), 0.5, [0.1, -0.2, 0.3])
    o6 = core.observation(math.radians(2.0), 0.5, [0.1, -0.2, 0.3], w_hat=0.4)
    assert o5.shape == (5,) and o6.shape == (6,)
    assert np.allclose(o5, o6[:5]) and o6[5] == pytest.approx(0.4)
    assert o5[0] == pytest.approx(2.0 / 20.0, rel=1e-6)          # theta / 20 deg


def test_wheel_speed_estimate_is_first_order_lowpass():
    w = core.WheelSpeedEstimate()
    for _ in range(100):                                          # 1 s of full duty = one time constant
        w.update(1.0)
    assert w.value == pytest.approx(1 - math.exp(-1.0), abs=0.01)


def test_obs6_learner_init_is_exactly_v0():
    PPO = pi_module("p9_ppo_np").PPO
    load = lambda p: dict(np.load(p, allow_pickle=False))  # noqa: E731
    a5, a6 = PPO(load(PI_DIR / "p9_v0_learner_init.npz")), PPO(load(PI_DIR / "p9_v0_learner_init_obs6.npz"))
    assert a5.obs_dim == 5 and a6.obs_dim == 6
    rng = np.random.default_rng(1)
    for _ in range(100):
        o = rng.uniform(-2, 2, 5)
        for w in (-0.9, 0.0, 0.7):
            assert a6.mean(np.append(o, w)) == pytest.approx(a5.mean(o), abs=1e-9)
            assert a6.value(np.append(o, w)) == pytest.approx(a5.value(o), abs=1e-9)
    v0 = core.Actor(V0_ACTOR)                                     # and the learner's actor is the deployed v0
    o = rng.uniform(-1, 1, 5)
    assert a5.mean(o) == pytest.approx(v0.mean(o.astype(np.float32)), abs=1e-5)


def test_p9env_v1_appends_wheel_estimate():
    from p9.simenv import P9Env, default_config_path, env_and_p9_config, train_config
    cfg, _ = env_and_p9_config(train_config(default_config_path()))
    env = P9Env(cfg, {"obs": "v1"})
    obs, info = env.reset(seed=123)
    assert obs.shape == (6,)
    for _ in range(50):
        obs, *_ , info = env.step(np.array([0.5]))
    assert obs[5] == pytest.approx(info["w_hat"], abs=1e-6)
    assert info["w_hat"] == pytest.approx(0.5 * (1 - math.exp(-0.5)), abs=1e-6)   # 0.5 duty for 0.5 s, tau 1 s
