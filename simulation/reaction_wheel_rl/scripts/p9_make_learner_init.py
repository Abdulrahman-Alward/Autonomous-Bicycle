"""Build the Raspberry Pi learner's starting checkpoint from an SB3 model (default: P9-fit v0 best.zip).

    .venv/bin/python scripts/p9_make_learner_init.py                       # -> p9/pi/p9_v0_learner_init.npz (5 inputs)
    .venv/bin/python scripts/p9_make_learner_init.py --obs v1 --out p9/pi/p9_v0_learner_init_obs6.npz
        (v0 with an extra w_hat input whose weights are zero: the same function as v0, ready to learn to use w_hat)

The checkpoint holds actor, critic, log std AND the Adam optimizer state of the SB3 model, so learning on the robot
continues from v0's optimizer state. Checks (printed and stored in <out>.json): numpy mean / value / log-prob vs SB3
on 2,000 random observations and on Abdulrahman's parity_ref.npz, and equality with his p9_ft_init.npz (which has
no optimizer state). The source model is only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(HERE / "runs/ppo/p9_fit_v0/seed_0/best.zip"))
    ap.add_argument("--obs", choices=["v0", "v1"], default="v0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    from stable_baselines3 import PPO as SB3PPO
    from p9 import warmstart, pi_module
    ppo_np = pi_module("p9_ppo_np")
    src = SB3PPO.load(a.model, device="cpu")
    model = src
    if a.obs == "v1" and src.observation_space.shape[0] == 5:
        from gymnasium import spaces
        from stable_baselines3.common.vec_env import DummyVecEnv
        import gymnasium as gym

        class Dummy(gym.Env):
            observation_space = spaces.Box(-5, 5, (6,), np.float32)
            action_space = src.action_space

        tgt = SB3PPO("MlpPolicy", DummyVecEnv([Dummy]), device="cpu", learning_rate=src.learning_rate,
                     policy_kwargs=src.policy_kwargs)
        info = warmstart.transfer(src, tgt)
        print("expanded to 6 inputs:", info, warmstart.verify_transfer(src, tgt))
        model = tgt
    st = warmstart.numpy_learner_state(model)
    out = Path(a.out) if a.out else HERE / "p9/pi" / ("p9_v0_learner_init.npz" if a.obs == "v0" else "p9_v0_learner_init_obs6.npz")
    np.savez(out, **st)
    learner = ppo_np.PPO(dict(np.load(out)))
    n = learner.obs_dim
    X = np.random.default_rng(1).uniform(-3, 3, (2000, n)).astype(np.float32)
    with torch.no_grad():
        dist = model.policy.get_distribution(torch.as_tensor(X))
        mu = dist.distribution.mean.numpy()[:, 0]
        val = model.policy.predict_values(torch.as_tensor(X)).numpy()[:, 0]
        acts = mu + 0.1
        lp = dist.log_prob(torch.as_tensor(acts[:, None], dtype=torch.float32)).numpy()
    lp_np, v_np = learner.evaluate(X, acts)
    mu_np = learner.actor.forward(X.astype(np.float64))[0]
    rep = {"model": str(Path(a.model).relative_to(HERE)) if Path(a.model).is_relative_to(HERE) else a.model,
           "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(), "obs_dim": n,
           "adam_t": int(st["adam_t"]), "log_std": float(st["log_std"][0]),
           "max_abs_diff_mean": float(np.abs(mu - mu_np).max()), "max_abs_diff_value": float(np.abs(val - v_np).max()),
           "max_abs_diff_logp": float(np.abs(lp - lp_np).max())}
    ref = HERE / "p9/pi/reference/parity_ref.npz"
    if ref.exists() and n == 5:
        r = np.load(ref)
        lp2, v2 = learner.evaluate(r["obs"], r["a"][:, 0])
        rep["parity_ref"] = {"mean": float(np.abs(learner.actor.forward(r["obs"].astype(np.float64))[0] - r["mu"][:, 0]).max()),
                             "value": float(np.abs(v2 - r["v"][:, 0]).max()), "logp": float(np.abs(lp2 - r["logp"]).max())}
    ft = HERE / "p9/pi/reference/p9_ft_init.npz"
    if ft.exists() and n == 5:
        f = np.load(ft)
        rep["equals_handoff_p9_ft_init"] = float(max(np.abs(f[k].astype(np.float64) - st[k]).max() for k in f.files))
    rep["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
