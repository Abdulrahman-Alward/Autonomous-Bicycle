"""Controller-side interface for #83/#84 (motor disabled) and #66: observation normalisation exactly as in training,
a command gate (clamp, rate limit, latched safe state, history of the commands actually sent), motor-off runs on
recorded tilt, and correction-direction checks.

Sign convention (rwp/dynamics.py): a positive command spins the wheel toward +omega and pushes the body toward
-theta. A positive lean therefore needs a POSITIVE command. The physical side that counts as positive lean is fixed
by the IMU metadata (positive_lean, seen from behind) and must be documented before the #72/#84 session.

No motor is ever driven from here: CommandGate refuses motor_enabled=True and always reports actuated = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import SIM_ONLY_MODEL

DEG = math.pi / 180


class MotorEnableRefused(RuntimeError):
    """Raised when anything asks this software to drive a motor."""


# ---------------------------------------------------------------- observation (unchanged from training)
@dataclass(frozen=True)
class ObservationSpec:
    family: str
    obs_dim: int
    history: int
    theta_max_rad: float          # normalisation constants of the TRAINED policies (nominal illustrative set)
    theta_dot_scale: float
    omega_scale: float
    clip: float
    wheel_speed_input: bool
    layout: tuple

    def as_dict(self):
        return {**self.__dict__, "layout": list(self.layout), "note": SIM_ONLY_MODEL}


def spec_for(family: str) -> ObservationSpec:
    """Read the constants from the training environments themselves (v1: env_default, 5 inputs; v2:
    configs/train_ppo_v2.toml, 6 inputs), so they can never drift from what the policies were trained on."""
    from rwrl import ReactionWheelBalanceEnv
    from rwrl.config import CONFIG_DIR, load_config
    if family in ("v1", "lqr_tuned", "lqg"):
        env = ReactionWheelBalanceEnv(config=load_config(CONFIG_DIR / "env_default.toml"))
    elif family == "v2":
        from rwrl.rl.train import env_config, load_train_config
        env = ReactionWheelBalanceEnv(config=env_config(load_train_config(CONFIG_DIR / "train_ppo_v2.toml")))
    else:
        raise ValueError(f"unknown controller family {family!r}")
    H = env.H
    layout = ("theta/theta_max", "theta_dot/theta_dot_scale") + (("omega/omega_scale",) if env.has_encoder else ()) \
        + tuple(f"sent_cmd[k-{i + 1}]" for i in range(H))
    return ObservationSpec(family, int(env.observation_space.shape[0]), int(H), float(env.theta_max),
                           float(env.theta_dot_scale), float(env.omega_scale), float(env.obs_clip),
                           bool(env.has_encoder), layout)


def build_observation(spec: ObservationSpec, theta_rad, theta_dot_rad_s, omega_rad_s, history) -> np.ndarray:
    """Normalised observation in the trained layout. history = the most recent SENT commands, newest first."""
    vals = [theta_rad, theta_dot_rad_s] + ([omega_rad_s] if spec.wheel_speed_input else [])
    if not all(v is not None and math.isfinite(v) for v in vals):
        raise ValueError("observation input is missing or not finite")
    if len(history) < spec.history:
        raise ValueError(f"need {spec.history} previous commands, got {len(history)}")
    v = [theta_rad / spec.theta_max_rad, theta_dot_rad_s / spec.theta_dot_scale]
    if spec.wheel_speed_input:
        v.append(omega_rad_s / spec.omega_scale)
    v += [float(h) for h in history[:spec.history]]
    return np.clip(np.asarray(v, dtype=np.float32), -spec.clip, spec.clip)


# ---------------------------------------------------------------- command gate
@dataclass
class GateOut:
    raw: float
    sent: float
    actuated: float
    latched: bool
    reason: str
    clamped: bool
    rate_limited: bool


class CommandGate:
    """Clamp to +-limit, limit the change per step, latch to 0 on invalid input or output (until reset()).
    Keeps the history of SENT commands for the next observation. The motor is always disabled."""

    def __init__(self, limit: float, rate_limit: float, history: int, motor_enabled: bool = False):
        if motor_enabled:
            raise MotorEnableRefused("this software never drives a motor; powered tests need the approved #89 "
                                     "procedure and a separate, reviewed implementation")
        if not 0 < limit <= 1 or not rate_limit > 0:
            raise ValueError("limit must be in (0, 1] and rate_limit > 0")
        self.limit, self.rate_limit, self.H = float(limit), float(rate_limit), int(history)
        self.motor_enabled = False
        self.reset()

    def reset(self):
        """Explicit operator reset: clears the latch and the command history."""
        self.latched, self.reason, self.prev = False, "", 0.0
        self.history = [0.0] * self.H

    def _latch(self, reason):
        self.latched, self.reason = True, reason

    def latch(self, reason: str):
        """Latch to the safe state from outside the input path (for example the loop watchdog). Only reset() clears
        it. Latching never sends anything: the next step() returns 0."""
        if not self.latched:
            self._latch(reason)

    def step(self, raw, input_ok: bool = True, input_reason: str = "") -> GateOut:
        clamped = rate_limited = False
        if not self.latched and not input_ok:
            self._latch(input_reason or "invalid input")
        if not self.latched and (raw is None or not math.isfinite(raw)):
            self._latch("non-finite controller output")
        if self.latched:
            sent = 0.0                                    # safe state: immediately 0, not rate limited
        else:
            u = min(1.0, max(-1.0, float(raw)))
            u2 = min(self.limit, max(-self.limit, u))
            clamped = u2 != float(raw)
            d = min(self.rate_limit, max(-self.rate_limit, u2 - self.prev))
            rate_limited = abs((self.prev + d) - u2) > 1e-12
            sent = self.prev + d
        self.prev = sent
        self.history = [sent] + self.history[:-1] if self.H else []
        return GateOut(float(raw) if raw is not None else math.nan, sent, 0.0, self.latched, self.reason,
                       clamped, rate_limited)


# ---------------------------------------------------------------- controllers (read-only loading)
def load_controller(family: str, seed: int = 0):
    """(controller, spec). LQR/LQG from the registry on the v1 layout; PPO v1/v2 as the numpy actor extracted
    read-only from the frozen checkpoints (v1 best.zip, v2 selected.zip). SIMULATION-ONLY models."""
    spec = spec_for(family)
    if family in ("lqr_tuned", "lqg"):
        from rwrl import ReactionWheelBalanceEnv
        from rwrl.config import CONFIG_DIR, load_config
        from rwrl.registry import baseline_specs, make_controller
        env = ReactionWheelBalanceEnv(config=load_config(CONFIG_DIR / "env_default.toml"))
        ctrl = make_controller(next(s for s in baseline_specs() if s[0] == family), env)
    else:
        from stable_baselines3 import PPO
        from rwrl.rl.export import extract_actor
        from rwrl.rl.policy import NumpyPolicy
        from rwrl.rl.selection import ROOT
        path = ROOT / "runs" / "ppo" / ("main_rewardB" if family == "v1" else "v2_main") / f"seed_{seed}" / \
            ("best.zip" if family == "v1" else "selected.zip")
        actor = extract_actor(PPO.load(path, device="cpu"))
        if actor["obs_dim"] != spec.obs_dim:
            raise ValueError(f"{path}: {actor['obs_dim']} inputs, expected {spec.obs_dim}")
        ctrl = NumpyPolicy(actor, name=f"{family}_s{seed}")
    ctrl.reset()
    return ctrl, spec


def act(ctrl, obs) -> float:
    return float(np.asarray(ctrl.act(obs)).reshape(-1)[0])


# ---------------------------------------------------------------- motor-off run on recorded tilt (#83)
def motor_off_run(ds, ctrl, spec: ObservationSpec, gate: CommandGate, cfg: dict) -> dict:
    """Feed every IMU sample through observation -> controller -> gate, with the motor disabled and the wheel
    stationary (omega = 0 is the TRUE wheel speed when the motor is off). Returns COMMAND_LOG columns (SI)."""
    period = 1.0 / cfg["imu"]["nominal_rate_hz"]
    stale_after = cfg["imu"]["stale_periods"] * period
    t, th, thd = ds["t"], ds["theta"], ds["theta_dot"]
    valid = ds["valid"] if "valid" in ds else np.ones_like(t)
    t_avail = ds["t_avail"] if "t_avail" in ds else None      # end of the read, when known
    cols = {k: [] for k in ("t", "seq", "theta", "theta_dot", "raw", "sent", "actuated", "latched")}
    reasons = []
    ctrl.reset()
    gate.reset()
    for k in range(t.size):
        ok, why = True, ""
        if k and t[k] - t[k - 1] > stale_after:
            ok, why = False, f"stale input at t={t[k]:.3f} s (interval {1e3 * (t[k] - t[k - 1]):.0f} ms)"
        elif t_avail is not None and not (math.isfinite(t_avail[k]) and t[k] - 1e-9 <= t_avail[k] <= t[k] + stale_after):
            ok, why = False, (f"stale input at t={t[k]:.3f} s (read took {1e3 * (t_avail[k] - t[k]):.0f} ms)"
                              if math.isfinite(t_avail[k]) and t_avail[k] >= t[k] else
                              f"invalid availability time at t={t[k]:.3f} s")
        elif not (math.isfinite(th[k]) and math.isfinite(thd[k])):
            ok, why = False, f"non-finite input at t={t[k]:.3f} s"
        elif valid[k] < 0.5:
            ok, why = False, f"sensor flagged invalid at t={t[k]:.3f} s"
        raw = math.nan
        if ok and not gate.latched:
            raw = act(ctrl, build_observation(spec, th[k], thd[k], 0.0, gate.history))
        o = gate.step(raw, ok, why)
        if o.latched and (not reasons or reasons[-1] != o.reason):
            reasons.append(o.reason)
        for key, val in (("t", t[k]), ("seq", k), ("theta", th[k]), ("theta_dot", thd[k]), ("raw", o.raw),
                         ("sent", o.sent), ("actuated", o.actuated), ("latched", float(o.latched))):
            cols[key].append(val)
    out = {k: np.asarray(v, dtype=float) for k, v in cols.items()}
    out["latch_reasons"] = reasons
    return out


def command_report(log: dict, limit: float, angles_deg=None) -> dict:
    """#83: commands finite, within the limit, never actuated; saturation and latch summary; per-angle table."""
    raw, sent = log["raw"], log["sent"]
    act_ = np.isfinite(raw)
    rep = {"samples": int(raw.size), "controller_outputs": int(act_.sum()),
           "all_sent_finite": bool(np.all(np.isfinite(sent))),
           "within_limit": bool(np.all(np.abs(sent) <= limit + 1e-12)),
           "never_actuated": bool(np.all(log["actuated"] == 0.0)),
           "raw_saturated_share": float(np.mean(np.abs(raw[act_]) >= 0.999)) if act_.any() else math.nan,
           "clamped_share": float(np.mean(np.abs(raw[act_]) > limit + 1e-12)) if act_.any() else math.nan,
           "latched_samples": int(np.sum(log["latched"] > 0.5)), "latch_reasons": log.get("latch_reasons", [])}
    if angles_deg is not None:
        th = log["theta"] / DEG
        table = []
        for a in angles_deg:
            m = act_ & (np.abs(th - a) <= 0.5)
            table.append({"angle_deg": a, "n": int(m.sum()),
                          "raw_median": float(np.median(raw[m])) if m.any() else math.nan,
                          "sent_median": float(np.median(sent[m])) if m.any() else math.nan})
        rep["by_angle"] = table
    rep["pass_83"] = bool(rep["all_sent_finite"] and rep["within_limit"] and rep["never_actuated"]
                          and rep["controller_outputs"] > 0)
    return rep


# ---------------------------------------------------------------- correction direction (#84)
def expected_direction_table(positive_lean: str) -> str:
    """The table to sign off BEFORE the #72/#84 motor-off session."""
    other = {"right": "left", "left": "right"}[positive_lean]
    return "\n".join([
        "| Physical lean (seen from behind) | theta sign | Expected command sign | Expected wheel acceleration | Effect on the body |",
        "|---|---|---|---|---|",
        f"| {positive_lean} | + | + | toward +omega | pushed back toward upright (-theta) |",
        f"| {other} | - | - | toward -omega | pushed back toward upright (+theta) |",
        "| upright (0) | 0 | about 0 (small offsets from the controller are allowed) | none | none |",
        "", "Convention: rwp/dynamics.py (positive motor torque spins the wheel toward +omega and pushes the body "
        "toward -theta). The wheel direction for a positive command (#55) and the IMU sign (#70/#75) must be "
        "confirmed by their owners; the powered direction check belongs to safety Gate 1 (#89)."])


def direction_check(ctrl, spec: ObservationSpec, angles_deg) -> dict:
    """Static check: lean held at each angle (rate 0, wheel stopped, zero history). Expected sign(cmd) = sign(theta)."""
    rows = []
    for a in angles_deg:
        ctrl.reset()
        u = act(ctrl, build_observation(spec, a * DEG, 0.0, 0.0, [0.0] * spec.history))
        exp = 0 if abs(a) < 1e-9 else int(math.copysign(1, a))
        rows.append({"angle_deg": a, "command": u, "expected_sign": exp,
                     "pass": True if exp == 0 else bool(np.sign(u) == exp)})
    return {"rows": rows, "pass_84": all(r["pass"] for r in rows)}


def direction_from_log(log: dict, min_angle_deg=1.0, max_rate_deg_s=5.0) -> dict:
    """From a motor-off log of a manual tilt: share of held samples (|theta| >= 1 deg, slow) whose controller
    output has the sign of theta, separately for each lean side."""
    th, thd, raw = log["theta"] / DEG, log["theta_dot"] / DEG, log["raw"]
    ok = np.isfinite(raw) & (np.abs(thd) <= max_rate_deg_s)
    res = {}
    for side, m in (("positive", ok & (th >= min_angle_deg)), ("negative", ok & (th <= -min_angle_deg))):
        n = int(m.sum())
        share = float(np.mean(np.sign(raw[m]) == np.sign(th[m]))) if n else math.nan
        res[side] = {"samples": n, "correct_sign_share": share, "pass": bool(n > 0 and share >= 0.99)}
    res["pass_84"] = bool(res["positive"]["pass"] and res["negative"]["pass"])
    return res
