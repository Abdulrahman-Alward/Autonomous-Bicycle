"""PolicyController / NumpyPolicy interface, and exact parity of the export with SB3 deterministic inference."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import rwrl
from rwrl.rl.export import c_header, extract_actor, forward, load_npz, save_npz
from rwrl.rl.policy import NumpyPolicy, PolicyController
from rwrl.rl.train import build_model, load_train_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_policy import TOL, c_parity, parity  # noqa: E402


@pytest.fixture
def model():
    """Untrained PPO with the training architecture (no learning happens in these tests)."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    tc = load_train_config()
    venv = DummyVecEnv([rwrl.ReactionWheelBalanceEnv])
    return build_model(tc, venv, seed=0)


def test_policy_controller_interface(model):
    env = rwrl.ReactionWheelBalanceEnv()
    obs, _ = env.reset(seed=0)
    c = PolicyController(model)
    a = c.act(obs)
    assert a.shape == (1,) and a.dtype == np.float32 and -1 <= a[0] <= 1
    assert np.array_equal(a, c.act(obs))                                    # deterministic
    n = NumpyPolicy.from_model(model)
    assert n.act(obs).shape == (1,) and n.act(obs).dtype == np.float32


def test_export_matches_sb3_predict(model):
    rep = parity(model, rwrl.ReactionWheelBalanceEnv(), n_random=5000)
    assert rep["ok"], rep
    for k in ("random", "boundary", "rollout"):
        assert rep[k]["max_abs_diff_vs_predict"] <= TOL


def test_clipping_matches_when_mean_is_out_of_range(model):
    """Force the Gaussian mean far outside [-1, 1]: SB3 clips; the export must clip identically."""
    with torch.no_grad():
        model.policy.action_net.bias.fill_(3.0)
    rep = parity(model, rwrl.ReactionWheelBalanceEnv(), n_random=2000)
    assert rep["random"]["fraction_clipped"] > 0.9
    assert rep["ok"], rep
    obs = np.zeros((1, 5), np.float32)
    assert forward(extract_actor(model), obs)[0, 0] == pytest.approx(1.0)
    assert forward(extract_actor(model), obs, clip=False)[0, 0] > 1.5


def test_exporter_refuses_unsupported_structures(model):
    model.policy._squash_output = True          # backing field of the read-only property
    with pytest.raises(ValueError, match="squash"):
        extract_actor(model)
    model.policy._squash_output = False
    model.policy.mlp_extractor.policy_net = torch.nn.Sequential(torch.nn.Linear(5, 64), torch.nn.LayerNorm(64))
    with pytest.raises(ValueError, match="unsupported layer"):
        extract_actor(model)


def test_npz_roundtrip(model, tmp_path):
    actor = extract_actor(model)
    save_npz(actor, tmp_path / "a.npz")
    back = load_npz(tmp_path / "a.npz")
    X = np.random.default_rng(0).uniform(-5, 5, (100, 5)).astype(np.float32)
    assert np.array_equal(forward(actor, X), forward(back, X))
    assert back["activations"] == ["tanh", "tanh"]


@pytest.mark.skipif(not (shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")), reason="no C compiler")
def test_c_header_matches(model, tmp_path):
    actor = extract_actor(model)
    X = np.random.default_rng(3).uniform(-5, 5, (50, 5)).astype(np.float32)
    Y = model.predict(X, deterministic=True)[0]
    (tmp_path / "policy_weights.h").write_text(c_header(actor, X, Y))
    assert c_parity(tmp_path / "policy_weights.h", 50, 5, 1) <= TOL
