"""Continue training from P9-fit v0: copy its actor, critic, log std AND Adam optimizer state into a new SB3 model.

For observation v1 (6 inputs) the extra input column of the first actor and critic layers is set to zero, and the
matching Adam moments are zero. The new model therefore computes EXACTLY the v0 function at the start (the extra input
is ignored until training gives it weight); verify_transfer() checks this numerically.

Also writes the numpy learner checkpoint used on the Raspberry Pi (p9_ppo_np format, see p9/pi/p9_ppo_np.py):
actor pW0..pb2, critic vW0..vb2, log_std, Adam m/v/t - so on-robot learning resumes from v0's optimizer state too.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np

# SB3 ActorCriticPolicy (net_arch pi=[64,64], vf=[64,64], separate) parameter names -> numpy learner names
SB3_TO_NP = {
    "mlp_extractor.policy_net.0.weight": "pW0", "mlp_extractor.policy_net.0.bias": "pb0",
    "mlp_extractor.policy_net.2.weight": "pW1", "mlp_extractor.policy_net.2.bias": "pb1",
    "action_net.weight": "pW2", "action_net.bias": "pb2",
    "mlp_extractor.value_net.0.weight": "vW0", "mlp_extractor.value_net.0.bias": "vb0",
    "mlp_extractor.value_net.2.weight": "vW1", "mlp_extractor.value_net.2.bias": "vb1",
    "value_net.weight": "vW2", "value_net.bias": "vb2",
    "log_std": "log_std",
}
FIRST_LAYERS = ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight")


def _expand(t, name, n_new):
    """Pad the input dimension (columns) of a first-layer weight with zeros."""
    import torch
    if name not in FIRST_LAYERS or t.shape[-1] == n_new:
        return t.clone()
    pad = torch.zeros(t.shape[0], n_new - t.shape[1], dtype=t.dtype)
    return torch.cat([t, pad], dim=1)


def transfer(src, dst):
    """Copy parameters and Adam state from SB3 model src into dst (same architecture, dst obs dim >= src obs dim)."""
    import torch
    n_src = src.observation_space.shape[0]
    n_dst = dst.observation_space.shape[0]
    if n_dst < n_src:
        raise ValueError("cannot shrink the observation")
    sp = dict(src.policy.named_parameters())
    dp = dict(dst.policy.named_parameters())
    if set(sp) != set(dp):
        raise ValueError(f"architecture mismatch: {sorted(set(sp) ^ set(dp))}")
    with torch.no_grad():
        for name, p in dp.items():
            new = _expand(sp[name].data, name, n_dst)
            if new.shape != p.shape:
                raise ValueError(f"{name}: shape {tuple(new.shape)} != {tuple(p.shape)}")
            p.copy_(new)
    # Adam state: torch keys the state by parameter position in the optimizer's param list
    so, do = src.policy.optimizer, dst.policy.optimizer
    s_names = {id(p): n for n, p in src.policy.named_parameters()}
    d_names = {id(p): n for n, p in dst.policy.named_parameters()}
    s_params = [p for g in so.param_groups for p in g["params"]]
    d_params = [p for g in do.param_groups for p in g["params"]]
    if [s_names[id(p)] for p in s_params] != [d_names[id(p)] for p in d_params]:
        raise ValueError("optimizer parameter order differs")
    sd = so.state_dict()
    new_state = {}
    for i, p in enumerate(d_params):
        st = sd["state"].get(i)
        if st is None:
            continue
        name = d_names[id(p)]
        new_state[i] = {k: (_expand(v, name, n_dst) if torch.is_tensor(v) and v.dim() == 2 else
                            (v.clone() if torch.is_tensor(v) else v)) for k, v in st.items()}
    dsd = do.state_dict()
    dsd["state"] = new_state
    do.load_state_dict(dsd)
    dst.num_timesteps = 0
    return {"src_obs_dim": n_src, "dst_obs_dim": n_dst, "adam_entries": len(new_state),
            "adam_step": float(next(iter(new_state.values()))["step"]) if new_state else 0.0}


def verify_transfer(src, dst, n=2000, seed=0) -> dict:
    """Max |difference| of mean action, value and log-prob between src and dst on random observations
    (dst gets the same first inputs plus random extra inputs, which must have no effect)."""
    import torch
    rng = np.random.default_rng(seed)
    ns, nd = src.observation_space.shape[0], dst.observation_space.shape[0]
    X = rng.uniform(-3, 3, (n, nd)).astype(np.float32)
    with torch.no_grad():
        ds = src.policy.get_distribution(torch.as_tensor(X[:, :ns]))
        dd = dst.policy.get_distribution(torch.as_tensor(X))
        a = ds.distribution.mean
        vs = src.policy.predict_values(torch.as_tensor(X[:, :ns]))
        vd = dst.policy.predict_values(torch.as_tensor(X))
        lps = ds.log_prob(a)
        lpd = dd.log_prob(a)
    return {"mean": float((ds.distribution.mean - dd.distribution.mean).abs().max()),
            "value": float((vs - vd).abs().max()), "log_prob": float((lps - lpd).abs().max())}


def numpy_learner_state(model) -> dict:
    """Actor, critic, log std and Adam state of an SB3 model in the p9_ppo_np checkpoint format (float64 copies)."""
    import torch
    names = {id(p): n for n, p in model.policy.named_parameters()}
    params = [p for g in model.policy.optimizer.param_groups for p in g["params"]]
    st = model.policy.optimizer.state_dict()["state"]
    out = {}
    t = 0
    for i, p in enumerate(params):
        k = SB3_TO_NP[names[id(p)]]
        out[k] = p.detach().cpu().numpy().astype(np.float64)
        s = st.get(i)
        if s is not None:
            out["adam_m_" + k] = s["exp_avg"].cpu().numpy().astype(np.float64)
            out["adam_v_" + k] = s["exp_avg_sq"].cpu().numpy().astype(np.float64)
            t = int(float(s["step"]))
        else:
            out["adam_m_" + k] = np.zeros_like(out[k])
            out["adam_v_" + k] = np.zeros_like(out[k])
    out["adam_t"] = np.array(t)
    lr = model.policy.optimizer.param_groups[0]
    out["adam_betas"] = np.array(lr["betas"], dtype=np.float64)
    out["adam_eps"] = np.array(lr["eps"], dtype=np.float64)
    return out


def sb3_zip_members(path):
    with zipfile.ZipFile(path) as z:
        return z.namelist()


def load_optimizer_state(path):
    import torch
    with zipfile.ZipFile(path) as z:
        return torch.load(io.BytesIO(z.read("policy.optimizer.pth")), map_location="cpu", weights_only=False)
