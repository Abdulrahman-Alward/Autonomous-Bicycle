"""Provisional BNO055 -> PPO v2 sensor adapter. OFFLINE AND MOTOR-DISABLED ONLY.

What it does
- `Bno055Mapping`: turns raw sensor-frame readings into lean and lean rate with Yousef's bench mapping
      lean_rad        = sign * radians(wrap(pitch_zero_deg - pitch_deg))
      lean_rate_rad_s = sign * radians(gyro_x_dps)
  sign = +1 is right lean positive (seen from behind), as Yousef proposed. sign = -1 flips BOTH signals together;
  there is no way to flip only one of them.
- `CausalValidator`: real-time style checks that use only the current and past samples (what a live controller
  could do). Every rejected sample is reported with its reason.
- `MotorOffPipeline`: IMU sample -> validator -> PPO observation -> controller -> the existing CommandGate. Wheel
  speed comes from a separate source (the encoder; with the motor off the wheel is at rest) and the command history
  is the gate's SENT commands. A rejected sample never reaches the controller: the gate latches the command to 0.
- `convert_bench_file`: writes an `imu_stream` contract file from a raw bench CSV, keeping the raw columns and
  marking every flagged row valid = 0 with an empty lean (no repair).

What it does NOT do
- It does not establish the physical mapping. The mapping comes from a breadboard bench test. It is not a verified
  bicycle-frame measurement until the IMU is mounted (#70/#75) and the correction direction is checked with the
  motor direction (#84). `Bno055Mapping` refuses verified=True.
- It never drives a motor (CommandGate refuses motor_enabled) and the validator thresholds are PROPOSALS for the
  team's safety review (#89), not approved values.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import controller_io as C
from .imu import BENCH_TIME, _num, bench_report

MAPPING_STATUS = ("PROVISIONAL bench mapping (BNO055 on a breadboard, IMUPLUS_MODE; Yousef, 2026-11-15). "
                  "Not a verified bicycle-frame measurement.")


def wrap_deg(d):
    """Angle difference wrapped to [-180, 180)."""
    return (d + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Bno055Mapping:
    pitch_zero_deg: float          # sensor pitch when upright; measure it again for every setup
    sign: int = 1                  # +1: right lean positive (provisional); -1 flips lean AND lean rate
    source: str = "Yousef bench test, breadboard with a forward arrow, IMUPLUS_MODE"
    verified: bool = False

    def __post_init__(self):
        if self.sign not in (1, -1):
            raise ValueError("sign must be +1 or -1")
        if not math.isfinite(self.pitch_zero_deg):
            raise ValueError("pitch_zero_deg must be a measured, finite value")
        if self.verified:
            raise ValueError("the physical mapping cannot be marked verified here: it needs the mounted IMU "
                             "(#70/#75) and the correction-direction check with the motor direction (#84)")

    @property
    def positive_lean(self) -> str:
        return "right" if self.sign == 1 else "left"

    def lean_rad(self, pitch_deg):
        return self.sign * np.radians(wrap_deg(self.pitch_zero_deg - np.asarray(pitch_deg, float)))

    def lean_rate_rad_s(self, gyro_x_dps):
        return self.sign * np.radians(np.asarray(gyro_x_dps, float))

    def metadata(self) -> dict:
        return {"positive_lean": self.positive_lean, "mapping_status": MAPPING_STATUS, "mapping_verified": False,
                "mapping": f"lean = {self.sign:+d} * radians(wrap({self.pitch_zero_deg:g} - pitch_deg)); "
                           f"lean_rate = {self.sign:+d} * radians(gyro_x_dps)",
                "balancing_axis": "PROVISIONAL: sensor pitch with gyro X (breadboard), not the mounted bicycle axis",
                "upright_reference": f"pitch_zero_deg = {self.pitch_zero_deg:g} (bench, not the bicycle upright)"}


# ---------------------------------------------------------------- causal (real-time style) validation
@dataclass
class Verdict:
    ok: bool
    kind: str = ""                 # short reason category, for counting
    detail: str = ""
    theta: float = math.nan
    theta_dot: float = math.nan

    @property
    def reason(self) -> str:
        return f"{self.kind}: {self.detail}" if self.kind else ""


class CausalValidator:
    """Checks one sample at a time using only the current and earlier samples. Thresholds come from the
    [bno055_validator] section of configs/hwprep_v0.toml and are PROPOSALS (#89).

    Rejects: non-finite or non-increasing timestamps; a gap since the previous sample, or a sample older than the
    stale limit when it is used; valid = 0; the logger's suspect flag; non-finite values; raw values outside the
    sensor range; a lean outside the plausible range; and a change from the last ACCEPTED sample that is faster than
    a bicycle can lean or than the gyro can change.

    The jump check only uses a RECENT reference (accepted no more than the stale limit ago), so its allowance cannot
    grow during a dropout. Without a recent reference (at start, or after a gap, a dropout or rejected samples) the
    validator re-acquires: a sample is accepted only when `acquire_samples` consecutive samples pass every other
    check and agree with each other within the same step limits. A rejected sample is never used as the reference.
    This cannot catch everything: for example identical bad readings repeated for `acquire_samples` samples in a row
    right after a dropout, or an 8 deg/s gyro error, still pass.

    Timing. t_s is when the sensor read STARTED and t_avail_s when it FINISHED, i.e. when the data became available
    to the program (if t_avail_s is not given, t_s is used for both, as before). Neither is the moment the sensor
    produced the values; that is not visible over I2C. Because the first bytes were read at about t_s, part of the
    sample is at least (use time - t_s) old when it is used, so freshness is judged on that:
      - "stale input (slow read)": the read itself took longer than the stale limit;
      - "stale input (late)": the sample is used more than the stale limit after its read started;
      - "stale input (gap)": no new data became available for longer than the stale limit.
    The jump and acquisition checks use t_s, the best available estimate of when the values were read."""

    def __init__(self, mapping: Bno055Mapping, cfg: dict):
        self.m = mapping
        v = cfg["bno055_validator"]
        self.period = 1.0 / cfg["imu"]["nominal_rate_hz"]
        self.stale_s = cfg["imu"]["stale_periods"] * self.period
        self.pitch_limit = v["pitch_limit_deg"]
        self.gyro_limit = v["gyro_limit_dps"]
        self.lean_limit = math.radians(v["lean_limit_deg"])
        self.max_lean_rate = math.radians(v["max_lean_rate_deg_s"])
        self.lean_margin = math.radians(v["lean_step_margin_deg"])
        self.max_gyro_accel = v["max_gyro_accel_dps_s"]
        self.gyro_margin = v["gyro_step_margin_dps"]
        self.acquire = int(v["acquire_samples"])
        self.eps = 1e-6                          # 1 us tolerance on time comparisons (floating-point timestamps)
        self.reset()

    def reset(self):
        self.last_t = None                      # read start of the last sample received (accepted or not)
        self.last_avail = None                  # when the last received sample became available
        self.ref = None                         # (t, theta, gyro_dps) of the last ACCEPTED sample
        self.chain = []                         # consecutive samples that passed the value checks (re-acquisition)
        self.ever_accepted = False

    def _steps_ok(self, a, b):
        """b = (t, theta, gyro) is within the lean and gyro step limits of a."""
        dt = b[0] - a[0]
        return (dt > 0 and abs(b[1] - a[1]) <= self.max_lean_rate * dt + self.lean_margin
                and abs(b[2] - a[2]) <= self.max_gyro_accel * dt + self.gyro_margin)

    def check(self, t_s, valid=1, pitch_deg=math.nan, gyro_x_dps=math.nan, suspect=0, now_s=None,
              t_avail_s=None) -> Verdict:
        prev_t, prev_avail = self.last_t, self.last_avail
        if not math.isfinite(t_s) or (t_avail_s is not None and not math.isfinite(t_avail_s)) or \
                (now_s is not None and not math.isfinite(now_s)):
            self.chain = []
            return Verdict(False, "non-finite timestamp")
        t_av = t_s if t_avail_s is None else t_avail_s
        if t_av < t_s - self.eps:
            self.chain = []
            return Verdict(False, "timestamp order error", f"data available before its read started at t={t_s:.3f} s")
        use = t_av if now_s is None else now_s
        if use < t_av - self.eps:
            return Verdict(False, "used before available", f"used {1e3 * (t_av - use):.1f} ms before the read finished")
        self.last_t = t_s if prev_t is None else max(prev_t, t_s)
        self.last_avail = t_av if prev_avail is None else max(prev_avail, t_av)
        if prev_t is not None and t_s <= prev_t:
            return Verdict(False, "timestamp not increasing", f"t={t_s:.3f} s")
        timing = None
        if t_av - t_s > self.stale_s + self.eps:          # checked first: a slow read also makes a gap
            timing = Verdict(False, "stale input (slow read)", f"the read took {1e3 * (t_av - t_s):.0f} ms "
                                                                f"(started at t={t_s:.3f} s)")
        elif prev_avail is not None and t_av - prev_avail > self.stale_s + self.eps:
            timing = Verdict(False, "stale input (gap)",
                             f"{1e3 * (t_av - prev_avail):.0f} ms without new data before t={t_av:.3f} s")
        elif use - t_s > self.stale_s + self.eps:
            timing = Verdict(False, "stale input (late)", f"used {1e3 * (use - t_s):.0f} ms after its read started")
        bad = None
        if not valid:
            bad = Verdict(False, "sensor reported invalid", f"t={t_s:.3f} s")
        elif suspect:
            bad = Verdict(False, "logger suspect flag", f"t={t_s:.3f} s")
        elif not (math.isfinite(pitch_deg) and math.isfinite(gyro_x_dps)):
            bad = Verdict(False, "non-finite reading", f"t={t_s:.3f} s")
        elif abs(pitch_deg) > self.pitch_limit or abs(gyro_x_dps) > self.gyro_limit:
            bad = Verdict(False, "outside the sensor range", f"t={t_s:.3f} s")
        else:
            th, thd = float(self.m.lean_rad(pitch_deg)), float(self.m.lean_rate_rad_s(gyro_x_dps))
            if abs(th) > self.lean_limit:
                bad = Verdict(False, "lean outside the plausible range", f"{math.degrees(th):.1f} deg at t={t_s:.3f} s")
        if bad is not None:
            self.chain = []
            return timing or bad
        cur = (t_s, th, gyro_x_dps)
        recent = timing is None and self.ref is not None and t_s - self.ref[0] <= self.stale_s + self.eps
        if recent:
            dt = t_s - self.ref[0]
            if abs(th - self.ref[1]) > self.max_lean_rate * dt + self.lean_margin:
                self.chain = []
                return Verdict(False, "lean jump", f"{math.degrees(th - self.ref[1]):+.1f} deg in {1e3 * dt:.0f} ms "
                                                    f"at t={t_s:.3f} s")
            if abs(gyro_x_dps - self.ref[2]) > self.max_gyro_accel * dt + self.gyro_margin:
                self.chain = []
                return Verdict(False, "gyro jump", f"{gyro_x_dps - self.ref[2]:+.1f} deg/s in {1e3 * dt:.0f} ms "
                                                    f"at t={t_s:.3f} s")
        else:                                   # re-acquire: build a chain of agreeing consecutive samples
            self.chain = self.chain + [cur] if self.chain and self._steps_ok(self.chain[-1], cur) and \
                cur[0] - self.chain[-1][0] <= self.stale_s + self.eps else [cur]
            if timing is not None:
                return timing
            if len(self.chain) < self.acquire:
                return Verdict(False, "acquiring", f"{len(self.chain)} of {self.acquire} agreeing samples at t={t_s:.3f} s")
        self.ref, self.chain, self.ever_accepted = cur, [cur], True
        return Verdict(True, "", "", th, thd)


# ---------------------------------------------------------------- motor-disabled pipeline
class MotorOffWheel:
    """Wheel-speed source while the motor is disabled: the wheel is at rest, so omega = 0 is the true value.
    This is NOT an encoder reading; the real source is Abdullah's encoder (#55, #58)."""
    label = "motor disabled: wheel at rest (not an encoder reading)"

    def read(self, now_s):
        return 0.0, True


class MotorOffPipeline:
    """IMU sample -> CausalValidator -> PPO observation -> controller -> CommandGate (motor always disabled).
    Observation order (PPO v2, from the training environment): theta/theta_max, theta_dot/theta_dot_scale,
    omega/omega_scale, sent[k-1], sent[k-2], sent[k-3]. Only theta and theta_dot come from the IMU.
    Any rejected sample latches the gate, except while the validator first acquires the sensor at start-up: then the
    command is held at 0 and the controller is not called."""

    def __init__(self, ctrl, spec: C.ObservationSpec, gate: C.CommandGate, validator: CausalValidator, wheel=None):
        if spec.wheel_speed_input and wheel is None:
            raise ValueError("PPO v2 needs a separate wheel-speed source; the IMU does not measure it")
        self.ctrl, self.spec, self.gate, self.v, self.wheel = ctrl, spec, gate, validator, wheel
        self.ctrl.reset()
        self.gate.reset()
        self.v.reset()

    def step(self, sample: dict, now_s=None) -> dict:
        t_av = sample.get("t_avail_s")
        v = self.v.check(sample["t_s"], sample.get("valid", 1), sample.get("pitch_deg", math.nan),
                         sample.get("gyro_x_dps", math.nan), sample.get("suspect", 0), now_s, t_av)
        use = now_s if now_s is not None else (t_av if t_av is not None else sample["t_s"])
        ok, kind, reason = v.ok, v.kind, v.reason
        omega = 0.0
        if ok and self.spec.wheel_speed_input:
            omega, w_ok = self.wheel.read(use)
            if not (w_ok and omega is not None and math.isfinite(omega)):
                ok, kind, reason = False, "wheel speed missing or invalid", "wheel speed missing or invalid"
        obs, raw = None, math.nan
        if ok and not self.gate.latched:
            obs = C.build_observation(self.spec, v.theta, v.theta_dot, omega, self.gate.history)
            raw = C.act(self.ctrl, obs)
        if kind == "acquiring" and not self.v.ever_accepted and not self.gate.latched:
            o = self.gate.step(0.0)               # start-up: hold 0 without calling the controller, no latch
        else:
            o = self.gate.step(raw, ok, reason)
        return {"t_s": sample["t_s"], "accepted": ok, "kind": kind, "reason": reason, "theta": v.theta, "theta_dot": v.theta_dot,
                "obs": obs, "raw": o.raw, "sent": o.sent, "actuated": o.actuated, "latched": o.latched,
                "latch_reason": o.reason}


# ---------------------------------------------------------------- bench files
def _rows(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{Path(path).name}: no samples")
    tcol = next((k for k in BENCH_TIME if k in rows[0]), None)
    missing = [k for k in ("pitch_deg", "gyro_x_dps") if k not in rows[0]]
    if tcol is None or missing:
        raise ValueError(f"{Path(path).name}: needs a timestamp column and pitch_deg, gyro_x_dps (missing: "
                         f"{missing or 'timestamp'})")
    return rows, tcol


def availability_source(path) -> str:
    """Where the end-of-read time comes from in a bench CSV."""
    cols = _rows(path)[0][0]
    return ("t_end_s column (diagnostic logger)" if "t_end_s" in cols else
            "read start + read_ms" if "read_ms" in cols else "unknown: the read start is used (as before)")


def bench_samples(path):
    """Samples of a raw bench CSV as dicts (t_s = read start, t_avail_s = read end or None, valid, pitch_deg,
    gyro_x_dps, suspect, phase). Read only. `valid` comes from a `valid` column, or `acq_ok` (diagnostic logger)."""
    rows, tcol = _rows(path)
    out = []
    for r in rows:
        t = _num(r[tcol]) * BENCH_TIME[tcol]
        t_av = _num(r["t_end_s"]) if "t_end_s" in r else (t + _num(r["read_ms"]) / 1000 if "read_ms" in r else None)
        ok = r.get("valid", r.get("acq_ok", "1")) == "1"
        out.append({"t_s": t, "t_avail_s": t_av if (t_av is not None and math.isfinite(t_av)) else None,
                    "valid": int(ok), "pitch_deg": _num(r["pitch_deg"]), "gyro_x_dps": _num(r["gyro_x_dps"]),
                    "suspect": int(r.get("suspect", "0") == "1"), "phase": r.get("phase") or "all"})
    return out


def zero_from_phase(path, phase="stationary", cfg=None) -> float:
    """Median pitch of the clean readings in one phase (bench zero, NOT the bicycle upright reference)."""
    flagged = set()
    if cfg is not None:
        flagged = {s["row"] for s in bench_report(path, cfg).get("suspicious", []) if s["column"] == "pitch_deg"}
    p = [s["pitch_deg"] for i, s in enumerate(bench_samples(path)) if s["phase"] == phase and s["valid"]
         and not s["suspect"] and i not in flagged and math.isfinite(s["pitch_deg"]) and abs(s["pitch_deg"]) <= 180]
    if not p:
        raise ValueError(f"no clean readings in phase {phase!r}")
    return float(np.median(p))


def convert_bench_file(path, mapping: Bno055Mapping, cfg: dict, out) -> dict:
    """Write an imu_stream file (t_s, seq, theta_rad, theta_dot_rad_s, valid) plus the raw columns, from a raw
    bench CSV. Rows that are invalid, flagged by the logger, non-finite, out of range or flagged by the offline
    check (bench_report) get valid = 0 and an EMPTY lean: the raw values stay in raw_pitch_deg / raw_gyro_x_dps and
    the reason in `flag`. Nothing is repaired. Refuses to overwrite a file or to write next to the source."""
    src, out = Path(path).resolve(), Path(out).resolve()
    if out.exists() or Path(str(out) + ".meta.json").exists():
        raise FileExistsError(f"{out} exists; every conversion writes a new file")
    if out.parent == src.parent:
        raise ValueError("write the converted file into another folder; the source folder stays untouched")
    rep = bench_report(src, cfg)
    if rep["errors"]:
        raise ValueError(f"{src.name}: {rep['errors']}")
    offline = {}
    for s in rep["suspicious"]:
        if s["column"] in ("pitch_deg", "gyro_x_dps"):
            offline.setdefault(s["row"], []).append(f"{s['column']}: {'; '.join(s['reasons'])}")
    v = cfg["bno055_validator"]
    samples = bench_samples(src)
    has_avail = any(s["t_avail_s"] is not None for s in samples)
    lines, n_bad = [], 0
    for i, s in enumerate(samples):
        why = []
        if not s["valid"]:
            why.append("sensor reported invalid")
        if s["suspect"]:
            why.append("logger suspect flag")
        if not (math.isfinite(s["pitch_deg"]) and math.isfinite(s["gyro_x_dps"])):
            why.append("non-finite reading")
        elif abs(s["pitch_deg"]) > v["pitch_limit_deg"] or abs(s["gyro_x_dps"]) > v["gyro_limit_dps"]:
            why.append("outside the sensor range")
        why += offline.get(i, [])
        th = thd = ""
        if not why:
            th = repr(float(mapping.lean_rad(s["pitch_deg"])))
            thd = repr(float(mapping.lean_rate_rad_s(s["gyro_x_dps"])))
        n_bad += bool(why)
        lines.append([repr(s["t_s"])] + ([repr(s["t_avail_s"]) if s["t_avail_s"] is not None else ""]
                                          if has_avail else []) + [i, th, thd, 0 if why else 1, s["phase"],
                      "" if not math.isfinite(s["pitch_deg"]) else repr(s["pitch_deg"]),
                      "" if not math.isfinite(s["gyro_x_dps"]) else repr(s["gyro_x_dps"]), " | ".join(why)])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s"] + (["t_avail_s"] if has_avail else []) + ["seq", "theta_rad", "theta_dot_rad_s", "valid",
                    "phase", "raw_pitch_deg", "raw_gyro_x_dps", "flag"])
        w.writerows(lines)
    t = np.array([s["t_s"] for s in samples])
    meta = {"contract": "imu_stream", "contract_version": "v0", "synthetic": bool(rep["synthetic"]),
            "source": f"converted by hwprep bno055-convert from {src.name}", "source_kind": rep["data_source"],
            "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "date": "",
            "clock": "Raspberry Pi monotonic clock. t_s = read start; t_avail_s = read end (when the data became "
                     "available), if known. Neither is the sensor's own measurement time.",
            "availability_time": availability_source(src), "sensor_model": "BNO055 (Adafruit)",
            "filter": "BNO055 IMUPLUS fusion pitch; raw gyro X",
            "sample_rate_hz": float(1.0 / np.median(np.diff(t))) if t.size > 1 else math.nan,
            "rows_marked_invalid": n_bad,
            "valid_flags": "OFFLINE checks that also look at later samples; a live controller cannot do this. "
                           "Use bno055-replay for the causal (real-time style) checks.", **mapping.metadata()}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))
    return {"out": str(out), "rows": len(samples), "marked_invalid": n_bad, "meta": meta}


def replay_bench(path, mapping: Bno055Mapping, cfg: dict, ctrl, spec, reset_after_latch=False) -> dict:
    """Feed a raw bench CSV through the motor-disabled pipeline, one sample per control step, in recorded time.
    Every sample is checked by the validator. With reset_after_latch=True the gate is reset after each latch so the
    whole file is exercised (an OFFLINE analysis option, not an operating mode: a real latch needs a person)."""
    gate = C.CommandGate(cfg["command"]["limit"], cfg["command"]["rate_limit_per_step"], spec.history)
    pipe = MotorOffPipeline(ctrl, spec, gate, CausalValidator(mapping, cfg), MotorOffWheel())
    reasons, first_latch, controller_calls, sent, latches, actuated = {}, None, 0, [], 0, 0
    for s in bench_samples(path):
        r = pipe.step(s)
        if not r["accepted"]:
            reasons[r["kind"]] = reasons.get(r["kind"], 0) + 1
        controller_calls += r["obs"] is not None
        actuated += r["actuated"] != 0.0
        sent.append(r["sent"])
        if r["latched"]:
            if first_latch is None:
                first_latch = {"t_s": r["t_s"], "reason": r["latch_reason"]}
            if reset_after_latch:
                latches += 1
                gate.reset()
    sent = np.array(sent)
    return {"file": Path(path).name, "samples": len(sent), "rejected_by_reason": reasons,
            "rejected": int(sum(reasons.values())), "controller_calls": controller_calls,
            "first_latch": first_latch, "latches_with_reset": latches if reset_after_latch else None,
            "sent_within_limit": bool(np.all(np.abs(sent) <= cfg["command"]["limit"] + 1e-12)),
            "actuated_nonzero": int(actuated), "mapping": mapping.metadata(), "wheel_speed": MotorOffWheel.label,
            "availability_time": availability_source(path)}
