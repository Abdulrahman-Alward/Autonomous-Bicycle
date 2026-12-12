"""p9_ppo_np.py - PPO (clipped surrogate, GAE, Adam) in plain numpy, for learning ON the Raspberry Pi between trials.

Same network and loss as the Stable-Baselines3 model it continues from: actor 5|6-64-64-1 tanh with a
state-independent log std, critic 5|6-64-64-1 tanh, clip 0.2, vf_coef 0.5, per-minibatch advantage normalisation,
KL early stop checked per minibatch before the optimizer step (as SB3). Differences to SB3, on purpose:
* gradient norm clipping (0.5) is applied to the actor and to the critic SEPARATELY: on the robot the reward differs
  from the simulator's, and with joint clipping a large critic error shrinks the actor update to almost nothing
  (found in Abdulrahman's simulated sessions, 2026-12-10);
* the full learner state (parameters, Adam moments and step, RNG state) is saved, so training resumes exactly after a
  reboot.
Based on Abdulrahman's p9_ppo_np.py (5_onrobot_learning_UNVERIFIED, 2026-12-10); that file is kept unchanged in
pi/reference/.
"""
from __future__ import annotations

import json

import numpy as np

LOG2PI = np.log(2 * np.pi)
PARAM_KEYS = ("pW0", "pb0", "pW1", "pb1", "pW2", "pb2", "vW0", "vb0", "vW1", "vb1", "vW2", "vb2", "log_std")


class MLP:
    """2-hidden-layer tanh MLP with manual backprop. Parameters live in a shared dict under a prefix."""

    def __init__(self, P, prefix):
        self.P, self.k = P, prefix

    def forward(self, x):
        P, k = self.P, self.k
        h0 = np.tanh(x @ P[k + "W0"].T + P[k + "b0"])
        h1 = np.tanh(h0 @ P[k + "W1"].T + P[k + "b1"])
        y = h1 @ P[k + "W2"].T + P[k + "b2"]
        return y[:, 0], (x, h0, h1)

    def backward(self, dy, cache, G):
        P, k = self.P, self.k
        x, h0, h1 = cache
        dy = dy[:, None]
        G[k + "W2"] += dy.T @ h1
        G[k + "b2"] += dy.sum(0)
        dz1 = (dy @ P[k + "W2"]) * (1 - h1 ** 2)
        G[k + "W1"] += dz1.T @ h0
        G[k + "b1"] += dz1.sum(0)
        dz0 = (dz1 @ P[k + "W1"]) * (1 - h0 ** 2)
        G[k + "W0"] += dz0.T @ x
        G[k + "b0"] += dz0.sum(0)


class PPO:
    def __init__(self, state, lr=1e-4, clip=0.2, vf_coef=0.5, max_grad_norm=0.5, gamma=0.995, lam=0.95,
                 epochs=10, batch_size=256, target_kl=0.03, log_std_min=-3.0, log_std_max=None, seed=0):
        missing = [k for k in PARAM_KEYS if k not in state]
        if missing:
            raise ValueError(f"checkpoint is missing {missing}")
        self.P = {k: np.array(state[k], dtype=np.float64) for k in PARAM_KEYS}
        self.obs_dim = int(self.P["pW0"].shape[1])
        if self.P["vW0"].shape[1] != self.obs_dim:
            raise ValueError("actor and critic input sizes differ")
        self.actor, self.critic = MLP(self.P, "p"), MLP(self.P, "v")
        self.lr, self.clip, self.vf, self.mgn = float(lr), clip, vf_coef, max_grad_norm
        self.gamma, self.lam, self.epochs, self.bs, self.tkl = gamma, lam, epochs, batch_size, target_kl
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        b = state.get("adam_betas", np.array([0.9, 0.999]))
        self.b1, self.b2 = float(b[0]), float(b[1])
        self.eps = float(state.get("adam_eps", 1e-5))
        self.t = int(state.get("adam_t", 0))
        self.m = {k: np.array(state.get("adam_m_" + k, np.zeros_like(v)), np.float64) for k, v in self.P.items()}
        self.v = {k: np.array(state.get("adam_v_" + k, np.zeros_like(v)), np.float64) for k, v in self.P.items()}
        self.rng = np.random.default_rng(seed)
        if "rng_state" in state:
            self.rng.bit_generator.state = json.loads(str(state["rng_state"]))
        self.clamp_log_std()

    def clamp_log_std(self):
        lo = self.log_std_min if self.log_std_min is not None else -np.inf
        hi = self.log_std_max if self.log_std_max is not None else np.inf
        self.P["log_std"] = np.clip(self.P["log_std"], lo, hi)

    # ---------------- acting ----------------
    @property
    def std(self) -> float:
        return float(np.exp(self.P["log_std"][0]))

    def mean(self, obs) -> float:
        return float(self.actor.forward(np.asarray(obs, np.float64)[None])[0][0])

    def sample(self, mu: float) -> float:
        return float(mu + self.std * self.rng.standard_normal())

    def evaluate(self, obs, act):
        """(log_prob, value) for a batch, after the fact (keeps the 100 Hz loop light)."""
        obs = np.asarray(obs, np.float64)
        mu = self.actor.forward(obs)[0]
        ls = self.P["log_std"][0]
        z = (np.asarray(act, np.float64) - mu) / np.exp(ls)
        return -0.5 * z ** 2 - ls - 0.5 * LOG2PI, self.critic.forward(obs)[0]

    def value(self, obs) -> float:
        return float(self.critic.forward(np.asarray(obs, np.float64)[None])[0][0])

    # ---------------- learning ----------------
    def gae(self, rew, val, done_term, last_val):
        """done_term[i]: step i ended in a terminal failure (no bootstrap). last_val[i]: bootstrap value after step i
        when an episode was cut without failure (time limit), else None. Consecutive episodes in one buffer."""
        n = len(rew)
        adv = np.zeros(n)
        g = 0.0
        for i in reversed(range(n)):
            if done_term[i]:
                g = 0.0
                delta = rew[i] - val[i]
            elif last_val[i] is not None:
                g = 0.0
                delta = rew[i] + self.gamma * last_val[i] - val[i]
            else:
                delta = rew[i] + self.gamma * val[i + 1] - val[i]
            g = delta + self.gamma * self.lam * g
            adv[i] = g
        return adv, adv + np.asarray(val)

    def update(self, obs, act, logp_old, adv, ret, value_only=False):
        obs = np.asarray(obs, np.float64)
        act = np.asarray(act, np.float64)
        logp_old, adv, ret = (np.asarray(x, np.float64) for x in (logp_old, adv, ret))
        n = len(obs)
        st = {"kl": 0.0, "clipfrac": 0.0, "pg_loss": 0.0, "v_loss": 0.0, "epochs": 0, "steps": 0, "early_stop": False}
        for ep in range(self.epochs):
            idx = self.rng.permutation(n)
            for s in range(0, n, self.bs):
                b = idx[s:s + self.bs]
                if len(b) < 2:
                    continue
                G = {k: np.zeros_like(v) for k, v in self.P.items()}
                v, vc = self.critic.forward(obs[b])
                self.critic.backward(self.vf * 2 * (v - ret[b]) / len(b), vc, G)
                st["v_loss"] = float(np.mean((v - ret[b]) ** 2))
                if not value_only:
                    mu, ac = self.actor.forward(obs[b])
                    ls = self.P["log_std"][0]
                    std = np.exp(ls)
                    z = (act[b] - mu) / std
                    logp = -0.5 * z ** 2 - ls - 0.5 * LOG2PI
                    lr_ = logp - logp_old[b]
                    kl = float(np.mean((np.exp(lr_) - 1) - lr_))
                    st["kl"] = kl
                    if self.tkl and kl > 1.5 * self.tkl:          # SB3: stop before this minibatch's step
                        st["early_stop"] = True
                        st["epochs"] = ep + 1
                        return st
                    ratio = np.exp(lr_)
                    A = adv[b]
                    A = (A - A.mean()) / (A.std() + 1e-8)
                    s1, s2 = ratio * A, np.clip(ratio, 1 - self.clip, 1 + self.clip) * A
                    use = s1 <= s2                                   # gradient only through the unclipped branch
                    dlogp = -(A * ratio * use) / len(b)
                    self.actor.backward(dlogp * z / std, ac, G)      # d logp / d mu = z / std
                    G["log_std"] += np.array([np.sum(dlogp * (z ** 2 - 1))])
                    st["pg_loss"] = float(-np.mean(np.minimum(s1, s2)))
                    st["clipfrac"] = float(np.mean(np.abs(ratio - 1) > self.clip))
                self._step(G, value_only)
                st["steps"] += 1
            st["epochs"] = ep + 1
        return st

    def _step(self, G, value_only):
        groups = [[k for k in self.P if k.startswith("v")]]
        if not value_only:
            groups.append([k for k in self.P if not k.startswith("v")])
        self.t += 1
        for keys in groups:
            norm = np.sqrt(sum(float(np.sum(G[k] ** 2)) for k in keys))
            sc = min(1.0, self.mgn / (norm + 1e-6))
            for k in keys:
                g = G[k] * sc
                self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
                self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
                mh = self.m[k] / (1 - self.b1 ** self.t)
                vh = self.v[k] / (1 - self.b2 ** self.t)
                self.P[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)
        self.clamp_log_std()

    # ---------------- saving ----------------
    def state(self) -> dict:
        d = {k: v.copy() for k, v in self.P.items()}
        d["adam_t"] = np.array(self.t)
        d["adam_betas"] = np.array([self.b1, self.b2])
        d["adam_eps"] = np.array(self.eps)
        for k in self.P:
            d["adam_m_" + k] = self.m[k].copy()
            d["adam_v_" + k] = self.v[k].copy()
        d["rng_state"] = np.array(json.dumps(self.rng.bit_generator.state))
        return d

    def actor_arrays(self) -> dict:
        """Deterministic actor in the format p9_rl_run.py / p9_core.Actor load."""
        P = self.P
        return {"W0": P["pW0"].astype(np.float32), "b0": P["pb0"].astype(np.float32),
                "W1": P["pW1"].astype(np.float32), "b1": P["pb1"].astype(np.float32),
                "out_W": P["pW2"].astype(np.float32), "out_b": P["pb2"].astype(np.float32),
                "activations": np.array(["tanh", "tanh"]), "low": np.array([-1.0], np.float32),
                "high": np.array([1.0], np.float32)}
