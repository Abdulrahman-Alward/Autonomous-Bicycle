"""Export a trained PPO actor and verify it reproduces SB3's deterministic inference.

    .venv/bin/python scripts/export_policy.py runs/ppo/pilot/seed_0 [--model best]

Writes <seed dir>/export/: actor.npz, actor.json (metadata + parity report),
policy_weights.h (C header: weights, reference forward pass, test vectors),
test_vectors.json. No hardware deployment code.

Parity checks (numpy export vs SB3 model.predict(deterministic=True)):
  1. 10,000 random observations uniformly inside the observation bounds
  2. boundary observations (every coordinate at +-clip and 0)
  3. observations from real episodes run with the policy
  4. the pre-clip mean equals SB3's distribution mean, and clipping matches
  5. the C header compiled with the system C compiler (if available) on the test vectors
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from rwrl import ReactionWheelBalanceEnv  # noqa: E402
from rwrl.rl.export import c_header, extract_actor, forward, metadata, save_npz  # noqa: E402

TOL = 1e-6


def parity(model, env, n_random=10_000, seed=0) -> dict:
    import torch
    rng = np.random.default_rng(seed)
    lo, hi = env.observation_space.low, env.observation_space.high
    actor = extract_actor(model)
    sets = {"random": rng.uniform(lo, hi, (n_random, lo.size)).astype(np.float32)}
    corners = np.array(list(itertools.product(*[(l, 0.0, h) for l, h in zip(lo, hi)])), dtype=np.float32)
    sets["boundary"] = corners
    from rwrl.rl.policy import PolicyController
    obs = []
    for s in range(3):
        o, _ = env.reset(seed=50 + s)
        ctrl = PolicyController(model)
        for _ in range(400):
            obs.append(o)
            o, _, term, trunc, _ = env.step(ctrl.act(o))
            if term or trunc:
                break
    sets["rollout"] = np.array(obs, dtype=np.float32)
    report = {}
    for name, X in sets.items():
        sb3, _ = model.predict(X, deterministic=True)
        ours = forward(actor, X)
        with torch.no_grad():
            mean = model.policy.get_distribution(torch.as_tensor(X)).distribution.mean.numpy()
        ours_raw = forward(actor, X, clip=False)
        report[name] = {"n": int(len(X)),
                        "max_abs_diff_vs_predict": float(np.max(np.abs(sb3 - ours))),
                        "max_abs_diff_premean": float(np.max(np.abs(mean - ours_raw))),
                        "fraction_clipped": float(np.mean(np.abs(ours_raw) > 1.0))}
    report["ok"] = all(v["max_abs_diff_vs_predict"] <= TOL and v["max_abs_diff_premean"] <= TOL
                       for k, v in report.items() if isinstance(v, dict))
    return report


def c_parity(header_path, n_test, obs_dim, act_dim):
    """Compile a tiny program that runs rwrl_policy on the header's test vectors; returns max |diff| or None."""
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        return None
    src = f"""#include <stdio.h>
#include <math.h>
#include "{Path(header_path).name}"
int main(void) {{
    float act[RWRL_ACT_DIM]; double worst = 0.0; int k, j;
    for (k = 0; k < RWRL_N_TEST; k++) {{
        rwrl_policy(&rwrl_test_obs[k * RWRL_OBS_DIM], act);
        for (j = 0; j < RWRL_ACT_DIM; j++) {{
            double d = fabs((double)act[j] - (double)rwrl_test_act[k * RWRL_ACT_DIM + j]);
            if (d > worst) worst = d;
        }}
    }}
    printf("%.9g\\n", worst);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(header_path, d)
        (Path(d) / "main.c").write_text(src)
        exe = Path(d) / "parity"
        subprocess.run([cc, "-O2", "-std=c99", "-o", str(exe), str(Path(d) / "main.c"), "-lm"], check=True,
                       capture_output=True)
        return float(subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout)


def export(seed_dir, which="best", n_test=100):
    from stable_baselines3 import PPO
    seed_dir = Path(seed_dir)
    run = json.loads((seed_dir / "run.json").read_text())
    env = ReactionWheelBalanceEnv(config=run["env_config"])
    model = PPO.load(seed_dir / f"{which}.zip", device="cpu")
    actor = extract_actor(model)
    out = seed_dir / "export"
    out.mkdir(exist_ok=True)
    save_npz(actor, out / "actor.npz")
    rng = np.random.default_rng(1)
    tv_obs = rng.uniform(env.observation_space.low, env.observation_space.high, (n_test, actor["obs_dim"])).astype(np.float32)
    tv_obs[: min(10, n_test), 0] = np.linspace(-5, 5, min(10, n_test))   # include saturating inputs
    tv_act = model.predict(tv_obs, deterministic=True)[0].astype(np.float32)
    (out / "policy_weights.h").write_text(c_header(actor, tv_obs, tv_act))
    (out / "test_vectors.json").write_text(json.dumps({"obs": tv_obs.tolist(), "act": tv_act.tolist()}))
    rep = parity(model, env)
    rep["c_header_max_abs_diff"] = c_parity(out / "policy_weights.h", n_test, actor["obs_dim"], actor["act_dim"])
    if rep["c_header_max_abs_diff"] is not None:
        rep["ok"] = rep["ok"] and rep["c_header_max_abs_diff"] <= TOL
    n_params = sum(W.size + b.size for W, b in actor["layers"]) + actor["out"][0].size + actor["out"][1].size
    macs = sum(W.size for W, _ in actor["layers"]) + actor["out"][0].size
    (out / "actor.json").write_text(metadata(actor, env, {
        "source_model": str(seed_dir / f"{which}.zip"), "run": run["run"], "training_seed": run["seed"],
        "parameters": int(n_params), "multiply_accumulates": int(macs), "float32_bytes": int(4 * n_params),
        "parity": rep, "tolerance": TOL}))
    return rep, n_params, macs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("seed_dir")
    ap.add_argument("--model", default="best", choices=["best", "final"])
    a = ap.parse_args(argv)
    rep, n, macs = export(a.seed_dir, a.model)
    print(json.dumps(rep, indent=1))
    print(f"actor: {n} parameters ({4 * n} bytes float32), {macs} multiply-accumulates per step")
    if not rep["ok"]:
        sys.exit("PARITY FAILED")
    print(f"exported to {Path(a.seed_dir) / 'export'} (parity OK)")


if __name__ == "__main__":
    main()
