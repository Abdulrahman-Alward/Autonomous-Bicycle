"""PPO v2 - Synthetic Simulation-Trained Reaction-Wheel Controller.
SOFTWARE INTEGRATION ONLY - NOT HARDWARE VALIDATED.

Standalone inference example (needs only Python 3 and NumPy). It loads the exported actor, builds the six-input
observation exactly as in training, runs the policy, and passes the command through a software gate whose motor
output is ALWAYS DISABLED: this file contains no hardware code and never drives a motor.

    python3 examples/ppo_v2_inference.py --selftest      # check against the packaged test vectors (expect PASS)
    python3 examples/ppo_v2_inference.py --demo          # a few example steps with synthetic sensor values
    python3 examples/ppo_v2_inference.py --once --theta-deg 1.0 --theta-dot 0.0 --omega 0.0
                                                         # one command for your own sensor values

Integration on a real controller must go through the team's approved safety procedure (#89).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

try:
    import numpy as np
except ImportError:                      # the only dependency
    raise SystemExit("NumPy is missing. Install it with:  python3 -m pip install numpy   (see QUICKSTART.md)")

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
LABEL = "PPO v2 - Synthetic Simulation-Trained Reaction-Wheel Controller | Software Integration Only - Not Hardware Validated"

# Observation normalisation used in TRAINING (illustrative parameter set). Do not change them without retraining.
THETA_MAX_RAD = 0.2617993877991494      # 15 deg
THETA_DOT_SCALE_RAD_S = 5.0
OMEGA_SCALE_RAD_S = 419.5804195804196   # nominal no-load wheel speed of the illustrative motor (12 V / 0.0286 V s/rad)
OBS_CLIP = 5.0
HISTORY = 3                             # previous commands in the observation (newest first)
CONTROL_PERIOD_S = 0.01                 # 100 Hz


class Policy:
    """Deterministic actor: tanh MLP 6 -> 64 -> 64 -> 1, output clipped to [-1, 1] (float32 throughout)."""

    def __init__(self, npz_path=PKG / "model" / "ppo_v2_actor_weights.npz"):
        d = np.load(npz_path, allow_pickle=False)
        n = sum(1 for k in d.files if k.startswith("W"))
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)]
        self.acts = [str(a) for a in d["activations"]]
        self.out = (d["out_W"], d["out_b"])
        self.low, self.high = d["low"], d["high"]
        if self.layers[0][0].shape[1] != 6:
            raise ValueError("expected a 6-input policy")

    def __call__(self, obs) -> float:
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        for (W, b), a in zip(self.layers, self.acts):
            x = x @ W.T + b
            x = np.tanh(x) if a == "tanh" else np.maximum(x, 0.0)
        y = x @ self.out[0].T + self.out[1]
        return float(np.clip(y, self.low, self.high)[0, 0])


def build_observation(theta_rad, theta_dot_rad_s, omega_rad_s, history) -> np.ndarray:
    """[theta/theta_max, theta_dot/5, omega/419.58, u_{k-1}, u_{k-2}, u_{k-3}], clipped to +-5, float32.
    theta: measured lean (rad, upright = 0, + = the lean side that needs a POSITIVE command);
    theta_dot: lean rate (rad/s, the time derivative of theta);
    omega: wheel speed RELATIVE TO THE BODY (rad/s, + = the direction a positive command accelerates the wheel);
    history: the last three commands sent, newest first (zeros at start)."""
    vals = (theta_rad, theta_dot_rad_s, omega_rad_s)
    if not all(v is not None and math.isfinite(v) for v in vals):
        raise ValueError("missing or non-finite sensor value")
    if len(history) != HISTORY:
        raise ValueError("history must hold exactly 3 previous commands")
    v = [theta_rad / THETA_MAX_RAD, theta_dot_rad_s / THETA_DOT_SCALE_RAD_S, omega_rad_s / OMEGA_SCALE_RAD_S, *history]
    return np.clip(np.asarray(v, dtype=np.float32), -OBS_CLIP, OBS_CLIP)


class SoftwareGate:
    """Clamp, rate limit and latched safe state. motor_enabled is fixed to False: actuated() always returns 0.
    The limits are PROPOSALS for the team's safety review, not approved values."""

    motor_enabled = False

    def __init__(self, limit=0.3, rate_limit=0.1):
        self.limit, self.rate_limit = limit, rate_limit
        self.reset()

    def reset(self):
        self.prev, self.latched, self.history = 0.0, False, [0.0] * HISTORY

    def step(self, raw, input_ok=True) -> float:
        if not input_ok or raw is None or not math.isfinite(raw):
            self.latched = True
        if self.latched:
            sent = 0.0
        else:
            u = max(-self.limit, min(self.limit, raw))
            sent = self.prev + max(-self.rate_limit, min(self.rate_limit, u - self.prev))
        self.prev = sent
        self.history = [sent] + self.history[:-1]       # history = the command actually SENT, newest first
        return sent

    @staticmethod
    def actuated() -> float:
        return 0.0                                      # no motor output exists in this example


def selftest() -> bool:
    pol = Policy()
    tv = json.loads((PKG / "verification" / "test_vectors.json").read_text())
    obs, ref = np.asarray(tv["obs"], np.float32), np.asarray(tv["act"], np.float32).reshape(-1)
    got = np.array([pol(o) for o in obs], np.float32)
    err = float(np.max(np.abs(got - ref)))
    ok = err <= float(tv.get("tolerance", 1e-6))
    print(f"{LABEL}\nself-test: {len(obs)} vectors, max |difference| = {err:.3g} -> {'PASS' if ok else 'FAIL'}")
    return ok


def once(theta_deg, theta_dot, omega):
    """One policy call for user-supplied sensor values (zero command history), motor disabled."""
    pol = Policy()
    obs = build_observation(math.radians(theta_deg), theta_dot, omega, [0.0] * HISTORY)
    raw = pol(obs)
    print(LABEL)
    print(f"inputs: theta {theta_deg} deg, theta_dot {theta_dot} rad/s, omega {omega} rad/s, history [0, 0, 0]")
    print("normalised observation:", " ".join(f"{v:.6f}" for v in obs))
    print(f"command (signed PWM duty, -1..1): {raw:.6f}   [motor output disabled: nothing is sent]")


def demo():
    pol, gate = Policy(), SoftwareGate()
    print(LABEL, "\nmotor enabled:", gate.motor_enabled, "\n")
    print(" k  theta[deg]  theta_dot[rad/s]  omega[rad/s]   raw command  sent (gated)  actuated")
    for k, deg in enumerate([0.0, 1.0, 2.0, 2.0, -1.0, -2.0]):
        obs = build_observation(math.radians(deg), 0.0, 0.0, gate.history)
        raw = pol(obs)
        sent = gate.step(raw)
        print(f"{k:2d}  {deg:10.1f}  {0.0:16.2f}  {0.0:12.1f}  {raw:12.3f}  {sent:12.3f}  {gate.actuated():8.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--demo", action="store_true")
    g.add_argument("--once", action="store_true", help="one command for the values given with --theta-deg, --theta-dot, --omega")
    ap.add_argument("--theta-deg", type=float, default=0.0, help="measured lean in DEGREES (converted to rad)")
    ap.add_argument("--theta-dot", type=float, default=0.0, help="lean rate in rad/s")
    ap.add_argument("--omega", type=float, default=0.0, help="wheel speed relative to the body in rad/s")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if a.once:
        once(a.theta_deg, a.theta_dot, a.omega)
    else:
        demo()
