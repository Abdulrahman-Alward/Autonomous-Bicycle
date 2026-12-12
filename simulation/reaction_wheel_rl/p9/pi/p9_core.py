"""p9_core.py - numpy-only definitions shared by the Raspberry Pi scripts and the offline (PC) tools.

One place defines what the P9 policies see, so simulation, training and the Pi cannot drift apart:

* observation v0 (P9-fit v0, 5 inputs):  [theta/0.349, theta_dot/5, u(k-1), u(k-2), u(k-3)]
* observation v1 (6 inputs):             v0 + [w_hat]
  w_hat = first-order low-pass of the SENT duty with time constant WHEEL_TAU_S. In the simulator's voltage-mode
  motor model the wheel speed relative to its no-load speed settles at about the applied duty, so w_hat is a
  dimensionless wheel-speed ESTIMATE (omega / omega_nl). It is an estimate from commands, not a measurement:
  P9 has no wheel-speed sensor. Simulation check (p9/docs/P9_CONTINUAL_LEARNING.md): correlation with the true
  simulated wheel speed 0.996 (median over 60 randomised episodes).

The 5-input Actor computes exactly what 3_deployment/demo_exact_30s_run/p9_rl_run.py computed in the 30 s run.
"""
from __future__ import annotations

import math

import numpy as np

THETA_SCALE = math.radians(20.0)   # training normalisation (nominal theta_max of p9_estimate_v0)
THETA_DOT_SCALE = 5.0              # rad/s
OBS_CLIP = 5.0
HISTORY = 3
DT = 0.01                          # 100 Hz control period
WHEEL_TAU_S = 1.0                  # time constant of the w_hat filter; FIXED part of observation v1 - never change
                                   # it for an existing v1 policy (plausible motor range 0.43-1.65 s in simulation)
OBS_DIMS = {5: "v0", 6: "v1"}

# robot reward = reward variant B with observable quantities only (see robot_reward)
R_ALIVE, R_TH, R_WTD, R_TDS, R_WW, R_WU, R_WDU = 0.5, math.radians(3.0), 0.1, 5.0, 0.5, 0.01, 0.05


class WheelSpeedEstimate:
    """w_hat(k+1) = w_hat(k) + alpha * (sent(k) - w_hat(k)), alpha = 1 - exp(-dt / tau). Starts at 0 (wheel at rest)."""

    def __init__(self, tau: float = WHEEL_TAU_S, dt: float = DT):
        if not tau > 0 or not dt > 0:
            raise ValueError("tau and dt must be positive")
        self.tau, self.dt = float(tau), float(dt)
        self.alpha = 1.0 - math.exp(-self.dt / self.tau)
        self.value = 0.0

    def reset(self, value: float = 0.0) -> float:
        self.value = float(value)
        return self.value

    def update(self, sent: float) -> float:
        self.value += self.alpha * (float(sent) - self.value)
        return self.value


def observation(theta: float, theta_dot: float, hist, w_hat: float | None = None) -> np.ndarray:
    """Policy input (float32, clipped to +-OBS_CLIP). theta in rad (lean minus zero), theta_dot in rad/s,
    hist = last HISTORY commands actually sent, newest first. w_hat given -> 6 inputs (v1), else 5 (v0)."""
    v = [theta / THETA_SCALE, theta_dot / THETA_DOT_SCALE, *hist]
    if w_hat is not None:
        v.append(w_hat)
    return np.clip(np.asarray(v, dtype=np.float32), -OBS_CLIP, OBS_CLIP)


def robot_reward(theta: float, theta_dot: float, sent: float, sent_prev: float, w_hat: float, fell: bool) -> float:
    """Reward variant B computed from what the robot can observe.

    Differences to the simulator's reward B (which uses simulator-only truth): theta is measured from the operator's
    zero (not the true balance point) and the wheel-speed term uses w_hat instead of the true wheel speed.
    The wheel term is what makes holding a biased zero costly: a constant zero error forces the wheel to accelerate,
    w_hat grows, and the reward falls long before the wheel saturates (the failure mode of the 22 s runs).
    0 on the step that ends in a fall."""
    if fell:
        return 0.0
    cost = ((theta / R_TH) ** 2 + R_WTD * (theta_dot / R_TDS) ** 2 + R_WW * w_hat * w_hat
            + R_WU * sent * sent + R_WDU * (sent - sent_prev) ** 2)
    return R_ALIVE + (1.0 - R_ALIVE) * math.exp(-cost)


class Actor:
    """Deterministic actor from an exported .npz (W0, b0, W1, b1, out_W, out_b, activations); 5 or 6 inputs.

    Same float32 arithmetic as the demo script's Actor (x -> act(W x + b) ... -> out_W x + out_b -> clip(-1, 1))."""

    def __init__(self, path_or_arrays):
        d = np.load(path_or_arrays, allow_pickle=False) if isinstance(path_or_arrays, (str, bytes)) or hasattr(
            path_or_arrays, "__fspath__") else path_or_arrays
        files = d.files if hasattr(d, "files") else list(d)
        n = sum(1 for k in files if k.startswith("W") and k[1:].isdigit())
        self.layers = [(np.asarray(d[f"W{i}"], np.float32), np.asarray(d[f"b{i}"], np.float32)) for i in range(n)]
        self.acts = [str(a) for a in d["activations"]]
        self.out = (np.asarray(d["out_W"], np.float32), np.asarray(d["out_b"], np.float32))
        self.obs_dim = int(self.layers[0][0].shape[1])
        if self.obs_dim not in OBS_DIMS:
            raise ValueError(f"expected a 5-input (v0) or 6-input (v1) policy, got {self.obs_dim} inputs")
        self.obs_version = OBS_DIMS[self.obs_dim]

    def mean(self, obs) -> float:
        """Pre-clip mean action."""
        x = np.asarray(obs, dtype=np.float32)
        for (W, b), a in zip(self.layers, self.acts):
            x = W @ x + b
            x = np.tanh(x) if a == "tanh" else np.maximum(x, 0.0)
        return float((self.out[0] @ x + self.out[1])[0])

    def __call__(self, obs) -> float:
        return float(np.clip(self.mean(obs), -1.0, 1.0))


def file_sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()
