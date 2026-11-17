"""#66 deployment prerequisites, SOFTWARE ONLY: observation schemas, PPO v2 export with parity checks, a
hardware-independent inference interface (motor always disabled), a timing benchmark on the development machine,
and a check that the frozen policies and #79/#80 evidence are unchanged.

Exports go to a NEW folder (default results/hwprep/export_v2/, git-ignored); the trained checkpoints are only read.
Every exported file is marked simulation-only and disabled for physical motor control.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

from . import SIM_ONLY_MODEL
from .controller_io import CommandGate, act, build_observation, load_controller, spec_for

ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / "results" / "hwprep" / "export_v2"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _export_script():
    spec = importlib.util.spec_from_file_location("rwrl_export_policy", ROOT / "scripts" / "export_policy.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def observation_schemas() -> dict:
    """The exact input layouts and normalisation of the trained controllers (read from the training environments)."""
    out = {f: spec_for(f).as_dict() for f in ("v1", "v2")}
    out["note"] = ("Constants are those the policies were TRAINED with (illustrative parameter set). They must not be "
                   "changed to measured values without retraining (#78/#79): the observation would change meaning.")
    out["wheel_speed_requirement"] = wheel_speed_requirement()
    return out


def wheel_speed_requirement() -> dict:
    v1, v2 = spec_for("v1"), spec_for("v2")
    return {"required_by": [f for f, s in (("PPO v1", v1), ("PPO v2", v2), ("LQR/LQG", v1)) if s.wheel_speed_input],
            "signal": "wheel speed RELATIVE TO THE BODY (what a motor encoder measures), rad/s, sign: + = the "
                      "direction a positive command accelerates the wheel",
            "normalisation": f"omega / {v1.omega_scale:.1f} rad/s (nominal no-load speed of the illustrative motor)",
            "rate": "every control period (100 Hz), timestamped with the tilt sample",
            "simulated_sensor": "encoder 1000 counts per motor revolution, speed from the count difference (illustrative)",
            "if_absent": "no trained controller can run without it; a no-encoder variant exists only as a simulator "
                         "option (sensors.wheel_speed_sensor = false) and would need its own training and evaluation",
            "status": "UNRESOLVED: no encoder or speed sensor has been selected"}


def export_v2(out_dir=EXPORT_DIR, seeds=(0, 1, 2, 3, 4), n_test=100) -> dict:
    """Export the frozen v2 policies (selected.zip) as numpy .npz, C header and test vectors, with parity checks
    against SB3. Refuses an existing output folder. Verifies that every source checkpoint is unchanged."""
    from stable_baselines3 import PPO
    from rwrl import ReactionWheelBalanceEnv
    from rwrl.config import CONFIG_DIR
    from rwrl.rl.export import c_header, extract_actor, metadata, save_npz
    from rwrl.rl.train import env_config, load_train_config
    ex = _export_script()
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists: exports are written once into a new folder")
    env = ReactionWheelBalanceEnv(config=env_config(load_train_config(CONFIG_DIR / "train_ppo_v2.toml")))
    results = {}
    for s in seeds:
        src = ROOT / "runs" / "ppo" / "v2_main" / f"seed_{s}" / "selected.zip"
        h0 = _sha(src)
        model = PPO.load(src, device="cpu")
        actor = extract_actor(model)
        d = out / f"seed_{s}"
        d.mkdir(parents=True)
        save_npz(actor, d / "actor.npz")
        rng = np.random.default_rng(1)
        tv_obs = rng.uniform(env.observation_space.low, env.observation_space.high, (n_test, actor["obs_dim"])).astype(np.float32)
        tv_obs[: min(10, n_test), 0] = np.linspace(-5, 5, min(10, n_test))
        tv_act = model.predict(tv_obs, deterministic=True)[0].astype(np.float32)
        (d / "policy_weights.h").write_text(f"/* {SIM_ONLY_MODEL} */\n" + c_header(actor, tv_obs, tv_act))
        (d / "test_vectors.json").write_text(json.dumps({"obs": tv_obs.tolist(), "act": tv_act.tolist()}))
        rep = ex.parity(model, env)
        rep["c_header_max_abs_diff"] = ex.c_parity(d / "policy_weights.h", n_test, actor["obs_dim"], actor["act_dim"])
        if rep["c_header_max_abs_diff"] is not None:
            rep["ok"] = rep["ok"] and rep["c_header_max_abs_diff"] <= ex.TOL
        (d / "actor.json").write_text(metadata(actor, env, {
            "label": SIM_ONLY_MODEL, "simulation_only": True, "motor_control_enabled": False,
            "source_model": str(src.relative_to(ROOT)), "source_sha256": h0, "family": "v2", "training_seed": s,
            "parity": rep, "tolerance": ex.TOL}))
        results[s] = {"parity_ok": bool(rep["ok"]), "max_abs_diff": max(v["max_abs_diff_vs_predict"] for v in rep.values()
                                                                         if isinstance(v, dict)),
                      "c_header_max_abs_diff": rep["c_header_max_abs_diff"], "source_unchanged": _sha(src) == h0}
    (out / "README.txt").write_text(f"{SIM_ONLY_MODEL}\nExported by hwprep.inference.export_v2 from runs/ppo/v2_main/"
                                    "seed_*/selected.zip (read only). Not for physical motor control.\n")
    return results


class SimOnlyController:
    """Hardware-independent inference interface: measured tilt, lean rate and wheel speed in SI units in, gated
    command out. The motor is always disabled (actuated = 0); there is no way to enable it here."""

    def __init__(self, family="lqr_tuned", seed=0, limit=0.3, rate_limit=0.1, motor_enabled=False):
        self.gate = CommandGate(limit, rate_limit, 0, motor_enabled=motor_enabled)   # refuses motor_enabled=True
        self.ctrl, self.spec = load_controller(family, seed)
        self.gate = CommandGate(limit, rate_limit, self.spec.history)
        self.label = SIM_ONLY_MODEL

    def reset(self):
        self.ctrl.reset()
        self.gate.reset()

    def step(self, theta_rad, theta_dot_rad_s, omega_rad_s, input_ok=True, reason=""):
        raw = math.nan
        if input_ok and not self.gate.latched:
            try:
                raw = act(self.ctrl, build_observation(self.spec, theta_rad, theta_dot_rad_s, omega_rad_s, self.gate.history))
            except ValueError as e:
                input_ok, reason = False, str(e)
        return self.gate.step(raw, input_ok, reason)


def benchmark(families=("lqr_tuned", "lqg", "v1", "v2"), n=5000) -> dict:
    """Per-step latency of observation + controller + gate on THIS development machine (not the target)."""
    out = {"machine": platform.platform(), "processor": platform.processor() or platform.machine(),
           "note": "development hardware only; the target computer has not been selected", "n": n}
    rng = np.random.default_rng(0)
    th = rng.uniform(-0.05, 0.05, n); thd = rng.uniform(-0.5, 0.5, n); w = rng.uniform(-50, 50, n)
    for f in families:
        c = SimOnlyController(f, limit=1.0, rate_limit=2.0)
        for k in range(50):
            c.step(th[k], thd[k], w[k])
        c.reset()
        ts = np.empty(n)
        for k in range(n):
            t0 = time.perf_counter_ns()
            c.step(th[k], thd[k], w[k])
            ts[k] = time.perf_counter_ns() - t0
        out[f] = {"mean_us": float(ts.mean() / 1e3), "p99_us": float(np.percentile(ts, 99) / 1e3),
                  "max_us": float(ts.max() / 1e3), "share_of_10ms_period_p99": float(np.percentile(ts, 99) / 1e7)}
    return out


def preservation_check() -> dict:
    """Read-only: #80 freeze still matches (policies, code, configs, versions), #80 outputs match their recorded
    checksums, and each v2 selected.zip is byte-identical to the checkpoint its selection.json names."""
    from rwrl.rl import heldout as H
    rep = {}
    try:
        H.check_freeze(H.load_compare_config())
        rep["freeze_matches"] = True
    except Exception as e:  # noqa: BLE001
        rep["freeze_matches"], rep["freeze_error"] = False, str(e)[:300]
    ck = ROOT / "results" / "compare_v80_outputs_sha256_at_completion.txt"
    if ck.exists():
        lines = [x.split() for x in ck.read_text().splitlines() if x.strip()]
        rep["v80_outputs_checked"] = len(lines)
        rep["v80_outputs_unchanged"] = all(_sha(ROOT / p) == h for h, p in lines)
    else:
        rep["v80_outputs_unchanged"] = None
    same = []
    for s in range(5):
        d = ROOT / "runs" / "ppo" / "v2_main" / f"seed_{s}"
        j = json.loads((d / "selection.json").read_text())
        name = Path(j["selected_file"]).name
        src = d / name if (d / name).exists() else d / "checkpoints" / name
        same.append(_sha(d / "selected.zip") == _sha(src))
    rep["v2_selected_equals_recorded_checkpoint"] = all(same)
    rep["ok"] = bool(rep["freeze_matches"] and rep["v80_outputs_unchanged"] is not False and all(same))
    return rep
