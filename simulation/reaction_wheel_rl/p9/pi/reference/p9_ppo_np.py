"""p9_ppo_np.py - PPO (clipped surrogate, GAE, Adam) in plain numpy, for fine-tuning ON the Pi.

Same network and loss as the Stable-Baselines3 model it continues from:
actor 5-64-64-1 tanh (Gaussian, state-independent log_std), critic 5-64-64-1 tanh,
clip 0.2, vf_coef 0.5, max_grad_norm 0.5 (per network), per-minibatch advantage normalisation, KL early stop.
"""
import numpy as np

LOG2PI = np.log(2 * np.pi)


class MLP:
    """3-layer tanh MLP with manual backprop. Parameters live in a shared dict under a prefix."""

    def __init__(self, P, prefix):
        self.P, self.k = P, prefix

    def forward(self, x):
        P, k = self.P, self.k
        z0 = x @ P[k + "W0"].T + P[k + "b0"]; h0 = np.tanh(z0)
        z1 = h0 @ P[k + "W1"].T + P[k + "b1"]; h1 = np.tanh(z1)
        y = h1 @ P[k + "W2"].T + P[k + "b2"]
        return y[:, 0], (x, h0, h1)

    def backward(self, dy, cache, G):
        P, k = self.P, self.k
        x, h0, h1 = cache
        dy = dy[:, None]
        G[k + "W2"] += dy.T @ h1; G[k + "b2"] += dy.sum(0)
        dz1 = (dy @ P[k + "W2"]) * (1 - h1 ** 2)
        G[k + "W1"] += dz1.T @ h0; G[k + "b1"] += dz1.sum(0)
        dz0 = (dz1 @ P[k + "W1"]) * (1 - h0 ** 2)
        G[k + "W0"] += dz0.T @ x; G[k + "b0"] += dz0.sum(0)


class PPO:
    def __init__(self, params, lr=1e-4, clip=0.2, vf_coef=0.5, max_grad_norm=0.5, gamma=0.995, lam=0.95,
                 epochs=10, batch_size=256, target_kl=0.03, log_std_min=-3.0, seed=0):
        self.P = {k: np.array(v, dtype=np.float64) for k, v in params.items() if not k.startswith("adam_")}
        self.actor, self.critic = MLP(self.P, "p"), MLP(self.P, "v")
        self.lr, self.clip, self.vf, self.mgn = lr, clip, vf_coef, max_grad_norm
        self.gamma, self.lam, self.epochs, self.bs, self.tkl = gamma, lam, epochs, batch_size, target_kl
        self.log_std_min = log_std_min
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.t = 0
        if "adam_t" in params:                       # resume optimiser state
            self.t = int(params["adam_t"])
            for k in self.P:
                self.m[k] = np.array(params["adam_m_" + k], np.float64)
                self.v[k] = np.array(params["adam_v_" + k], np.float64)
        self.rng = np.random.default_rng(seed)

    # ---------------- acting ----------------
    def act(self, obs, deterministic=False):
        x = np.asarray(obs, np.float64)[None]
        mu = self.actor.forward(x)[0][0]
        val = self.critic.forward(x)[0][0]
        std = float(np.exp(self.P["log_std"][0]))
        a = mu if deterministic else mu + std * self.rng.standard_normal()
        logp = -0.5 * ((a - mu) / std) ** 2 - self.P["log_std"][0] - 0.5 * LOG2PI
        return float(a), float(logp), float(val), float(mu)

    def value(self, obs):
        return float(self.critic.forward(np.asarray(obs, np.float64)[None])[0][0])

    # ---------------- learning ----------------
    def gae(self, rew, val, done_term, last_val):
        """rew/val per step; done_term[i]=True if step i ended in a fall (no bootstrap);
        last_val[i] = bootstrap value after step i when an episode was cut by the time limit, else None."""
        n = len(rew); adv = np.zeros(n); g = 0.0
        for i in reversed(range(n)):
            if done_term[i]:
                nv, g = 0.0, 0.0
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
        obs = np.asarray(obs, np.float64); act = np.asarray(act, np.float64)
        logp_old = np.asarray(logp_old, np.float64); adv = np.asarray(adv); ret = np.asarray(ret)
        n = len(obs); stats = {"kl": 0.0, "clipfrac": 0.0, "pg_loss": 0.0, "v_loss": 0.0, "epochs": 0}
        for ep in range(self.epochs):
            idx = self.rng.permutation(n); kls = []
            for s in range(0, n, self.bs):
                b = idx[s:s + self.bs]
                if len(b) < 2:
                    continue
                G = {k: np.zeros_like(v) for k, v in self.P.items()}
                # critic
                v, vc = self.critic.forward(obs[b])
                dv = self.vf * 2 * (v - ret[b]) / len(b)
                self.critic.backward(dv, vc, G)
                stats["v_loss"] = float(np.mean((v - ret[b]) ** 2))
                # actor
                if not value_only:
                    mu, ac = self.actor.forward(obs[b])
                    ls = self.P["log_std"][0]; std = np.exp(ls)
                    z = (act[b] - mu) / std
                    logp = -0.5 * z ** 2 - ls - 0.5 * LOG2PI
                    ratio = np.exp(logp - logp_old[b])
                    A = adv[b]; A = (A - A.mean()) / (A.std() + 1e-8)
                    s1, s2 = ratio * A, np.clip(ratio, 1 - self.clip, 1 + self.clip) * A
                    use = s1 <= s2                             # gradient flows only through the unclipped branch
                    dlogp = -(A * ratio * use) / len(b)
                    self.actor.backward(dlogp * z / std, ac, G)            # d logp / d mu = z / std
                    G["log_std"] += np.array([np.sum(dlogp * (z ** 2 - 1))])
                    stats["pg_loss"] = float(-np.mean(np.minimum(s1, s2)))
                    stats["clipfrac"] = float(np.mean(np.abs(ratio - 1) > self.clip))
                    lr_ = logp - logp_old[b]
                    kls.append(float(np.mean((np.exp(lr_) - 1) - lr_)))
                self._step(G, value_only)
            stats["epochs"] = ep + 1
            if kls:
                stats["kl"] = float(np.mean(kls))
                if self.tkl and stats["kl"] > 1.5 * self.tkl:
                    break
        return stats

    def _step(self, G, value_only):
        # actor (p*, log_std) and critic (v*) are separate networks: clip their gradients separately, so a large
        # critic error (e.g. the real-robot reward differs from the simulator's) cannot freeze the actor update
        groups = [[k for k in self.P if k.startswith("v")]]
        if not value_only:
            groups.append([k for k in self.P if not k.startswith("v")])
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-5
        for keys in groups:
          norm = np.sqrt(sum(float(np.sum(G[k] ** 2)) for k in keys))
          sc = min(1.0, self.mgn / (norm + 1e-6))
          for k in keys:
            g = G[k] * sc
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh, vh = self.m[k] / (1 - b1 ** self.t), self.v[k] / (1 - b2 ** self.t)
            self.P[k] -= self.lr * mh / (np.sqrt(vh) + eps)
        self.P["log_std"] = np.maximum(self.P["log_std"], self.log_std_min)

    # ---------------- saving ----------------
    def state(self):
        d = {k: v.astype(np.float32) for k, v in self.P.items()}
        d["adam_t"] = np.array(self.t)
        for k in self.P:
            d["adam_m_" + k] = self.m[k].astype(np.float32); d["adam_v_" + k] = self.v[k].astype(np.float32)
        return d

    def export_actor(self, path):
        """Deterministic actor in the format p9_rl_run.py loads."""
        P = self.P
        np.savez(path, W0=P["pW0"].astype(np.float32), b0=P["pb0"].astype(np.float32),
                 W1=P["pW1"].astype(np.float32), b1=P["pb1"].astype(np.float32),
                 out_W=P["pW2"].astype(np.float32), out_b=P["pb2"].astype(np.float32),
                 activations=np.array(["tanh", "tanh"]), low=np.array([-1.0], np.float32),
                 high=np.array([1.0], np.float32))
