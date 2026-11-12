"""Export the deterministic PPO actor to plain arrays (numpy .npz, JSON metadata, C header).

SB3's deterministic inference for this policy is, step by step:

    1. obs -> float32 tensor, flattened by FlattenExtractor (no normalisation)
    2. latent = mlp_extractor.policy_net(obs)        Linear / activation layers
    3. mean   = action_net(latent)                   Linear
    4. DiagGaussian mode() = mean                    (deterministic=True)
    5. clip(mean, action_space.low, action_space.high)   (squash_output=False)

extract_actor() checks every assumption above on the actual model and refuses
anything else (other extractors, unsupported layers, squashed outputs,
non-Gaussian distributions), so the exported forward pass is not just "a
generic MLP" but this exact computation. Parity is verified in tests and by
scripts/export_policy.py.
"""
from __future__ import annotations

import json

import numpy as np

ACTIVATIONS = {"Tanh": "tanh", "ReLU": "relu"}


def extract_actor(model) -> dict:
    import torch.nn as nn
    from stable_baselines3.common.distributions import DiagGaussianDistribution
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.torch_layers import FlattenExtractor
    from gymnasium import spaces

    pol = model.policy
    if not isinstance(pol, ActorCriticPolicy):
        raise ValueError(f"unsupported policy class {type(pol).__name__}")
    if pol.squash_output:
        raise ValueError("squashed-output policies are not supported by this exporter")
    if not isinstance(pol.action_dist, DiagGaussianDistribution):
        raise ValueError(f"unsupported action distribution {type(pol.action_dist).__name__}")
    extractor = pol.pi_features_extractor if hasattr(pol, "pi_features_extractor") else pol.features_extractor
    if not isinstance(extractor, FlattenExtractor):
        raise ValueError(f"unsupported features extractor {type(extractor).__name__}")
    if not isinstance(pol.observation_space, spaces.Box) or len(pol.observation_space.shape) != 1:
        raise ValueError("observation space must be a 1-D Box")
    if not isinstance(pol.action_space, spaces.Box):
        raise ValueError("action space must be a Box")
    layers, acts, pending = [], [], None
    for m in pol.mlp_extractor.policy_net:
        if isinstance(m, nn.Linear):
            if pending is not None:
                raise ValueError("two consecutive Linear layers without activation are not supported")
            pending = (m.weight.detach().cpu().numpy().astype(np.float32),
                       m.bias.detach().cpu().numpy().astype(np.float32))
        elif type(m).__name__ in ACTIVATIONS:
            if pending is None:
                raise ValueError("activation without a preceding Linear layer")
            layers.append(pending)
            acts.append(ACTIVATIONS[type(m).__name__])
            pending = None
        else:
            raise ValueError(f"unsupported layer {type(m).__name__} in policy_net")
    if pending is not None:
        raise ValueError("policy_net ends with a Linear layer without activation (unexpected for SB3)")
    an = pol.action_net
    if not isinstance(an, nn.Linear):
        raise ValueError("action_net must be a single Linear layer")
    out = (an.weight.detach().cpu().numpy().astype(np.float32), an.bias.detach().cpu().numpy().astype(np.float32))
    return {"layers": layers, "activations": acts, "out": out,
            "low": pol.action_space.low.astype(np.float32), "high": pol.action_space.high.astype(np.float32),
            "obs_dim": int(pol.observation_space.shape[0]), "act_dim": int(pol.action_space.shape[0])}


def save_npz(actor: dict, path):
    arrays = {"low": actor["low"], "high": actor["high"], "out_W": actor["out"][0], "out_b": actor["out"][1]}
    for i, (W, b) in enumerate(actor["layers"]):
        arrays[f"W{i}"], arrays[f"b{i}"] = W, b
    arrays["activations"] = np.array(actor["activations"])
    np.savez(path, **arrays)


def load_npz(path) -> dict:
    d = np.load(path, allow_pickle=False)
    n = sum(1 for k in d.files if k.startswith("W"))
    return {"layers": [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)], "activations": [str(a) for a in d["activations"]],
            "out": (d["out_W"], d["out_b"]), "low": d["low"], "high": d["high"],
            "obs_dim": int(d["W0"].shape[1]), "act_dim": int(d["out_W"].shape[0])}


def forward(actor: dict, obs, clip=True):
    """Exported forward pass in float32 (mean action; clipped like SB3 predict when clip=True)."""
    x = np.asarray(obs, dtype=np.float32).reshape(-1, actor["obs_dim"])
    for (W, b), a in zip(actor["layers"], actor["activations"]):
        x = x @ W.T + b
        x = np.tanh(x) if a == "tanh" else np.maximum(x, 0.0)
    y = x @ actor["out"][0].T + actor["out"][1]
    return np.clip(y, actor["low"], actor["high"]) if clip else y


def c_header(actor: dict, test_obs, test_act) -> str:
    """Self-contained C header: weights, a reference forward pass and test vectors (no hardware code)."""
    def arr(name, a):
        flat = ", ".join(f"{float(v):.9e}f" for v in np.asarray(a, dtype=np.float32).ravel())
        return f"static const float {name}[{a.size}] = {{{flat}}};\n"
    L = ["/* Exported PPO actor (deterministic mean action, clipped). Generated by rwrl.rl.export.",
         " * ILLUSTRATIVE: trained in simulation with illustrative parameters; not validated on hardware. */",
         "#ifndef RWRL_POLICY_H", "#define RWRL_POLICY_H", "#include <math.h>", ""]
    dims = [actor["obs_dim"]] + [W.shape[0] for W, _ in actor["layers"]]
    L.append(f"#define RWRL_OBS_DIM {actor['obs_dim']}")
    L.append(f"#define RWRL_ACT_DIM {actor['act_dim']}")
    L.append(f"#define RWRL_N_HIDDEN {len(actor['layers'])}")
    L.append(f"#define RWRL_MAX_WIDTH {max(dims)}")
    for i, (W, b) in enumerate(actor["layers"]):
        L.append(arr(f"rwrl_W{i}", W) + arr(f"rwrl_b{i}", b).rstrip())
    L.append(arr("rwrl_out_W", actor["out"][0]) + arr("rwrl_out_b", actor["out"][1]).rstrip())
    L.append(arr("rwrl_low", actor["low"]) + arr("rwrl_high", actor["high"]).rstrip())
    L.append("static const int rwrl_dims[RWRL_N_HIDDEN + 1] = {" + ", ".join(map(str, dims)) + "};")
    L.append("static const int rwrl_act[RWRL_N_HIDDEN] = {" +
             ", ".join("0" if a == "tanh" else "1" for a in actor["activations"]) + "};  /* 0 tanh, 1 relu */")
    wptr = ", ".join(f"rwrl_W{i}" for i in range(len(actor["layers"])))
    bptr = ", ".join(f"rwrl_b{i}" for i in range(len(actor["layers"])))
    L += [f"static const float *const rwrl_Ws[RWRL_N_HIDDEN] = {{{wptr}}};",
          f"static const float *const rwrl_bs[RWRL_N_HIDDEN] = {{{bptr}}};", "",
          "static inline void rwrl_policy(const float *obs, float *act) {",
          "    float a[RWRL_MAX_WIDTH], b[RWRL_MAX_WIDTH];",
          "    int i, j, l, n_in = RWRL_OBS_DIM;",
          "    for (i = 0; i < n_in; i++) a[i] = obs[i];",
          "    for (l = 0; l < RWRL_N_HIDDEN; l++) {",
          "        int n_out = rwrl_dims[l + 1];",
          "        for (j = 0; j < n_out; j++) {",
          "            float s = rwrl_bs[l][j];",
          "            for (i = 0; i < n_in; i++) s += rwrl_Ws[l][j * n_in + i] * a[i];",
          "            b[j] = rwrl_act[l] == 0 ? tanhf(s) : (s > 0.0f ? s : 0.0f);",
          "        }",
          "        for (j = 0; j < n_out; j++) a[j] = b[j];",
          "        n_in = n_out;",
          "    }",
          "    for (j = 0; j < RWRL_ACT_DIM; j++) {",
          "        float s = rwrl_out_b[j];",
          "        for (i = 0; i < n_in; i++) s += rwrl_out_W[j * n_in + i] * a[i];",
          "        act[j] = s < rwrl_low[j] ? rwrl_low[j] : (s > rwrl_high[j] ? rwrl_high[j] : s);",
          "    }",
          "}", ""]
    test_obs, test_act = np.asarray(test_obs, np.float32), np.asarray(test_act, np.float32)
    L.append(f"#define RWRL_N_TEST {len(test_obs)}")
    L.append(arr("rwrl_test_obs", test_obs) + arr("rwrl_test_act", test_act).rstrip())
    L += ["#endif", ""]
    return "\n".join(L)


def metadata(actor: dict, env, extra=None) -> str:
    """JSON describing how to build the observation and interpret the action (all settings illustrative)."""
    lay = ["theta_m / theta_max", "theta_dot_m / theta_dot_scale"]
    if env.has_encoder:
        lay.append("omega_m / omega_nl")
    lay += [f"a_(k-{i + 1})" for i in range(env.H)]
    meta = {"status": "illustrative - simulation-trained, not validated on hardware",
            "forward": "x -> [Linear -> act] x N -> Linear -> clip(low, high)",
            "activations": actor["activations"], "hidden": [int(W.shape[0]) for W, _ in actor["layers"]],
            "observation_layout": lay, "observation_clip": env.obs_clip,
            "scales": {"theta_max_rad": env.theta_max, "theta_dot_scale": env.theta_dot_scale,
                       "omega_nl_rad_s": env.omega_scale},
            "action": {"mode": env.mode, "meaning": "PWM duty" if env.mode == "voltage" else "torque / tau_max_nominal",
                       "u_scale": env.u_scale, "low": actor["low"].tolist(), "high": actor["high"].tolist()},
            "control_period_s": env.dt, "nominal_delay_steps": env.cfg["actuator"]["delay_steps"],
            "parameter_set": env.nominal.name, "parameter_role": env.nominal.role}
    meta.update(extra or {})
    return json.dumps(meta, indent=1)
