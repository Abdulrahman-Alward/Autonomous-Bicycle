"""BNO055 UART frames -> PPO v2 input pipeline, MOTOR DISABLED. Software integration only; tested offline.

The live acquisition (pi_tools/bno055_uart_diag.py, Test U4) delivers one 12-byte frame per 10 ms slot: gyro X/Y/Z
and Euler heading/roll/pitch, 16 LSB per deg/s or degree, plus the read start and end times on the Pi's monotonic
clock. This module turns those frames into PPO v2's six inputs and passes them through the existing command gate:

    frame -> decode (pi_tools logger, unchanged) -> provisional mapping (Bno055Mapping) -> UartFrameValidator
          -> observation in the trained layout (controller_io.build_observation) -> policy -> CommandGate (motor off)

The six PPO v2 inputs and where each comes from here:
    1 lean theta / 0.2618         IMU: Euler pitch through the provisional bench mapping
    2 lean rate / 5.0             IMU: gyro X through the same mapping
    3 wheel speed / 419.58        NOT the IMU: needs the motor encoder (#55/#58). The default source is UNAVAILABLE,
                                  so the controller is never called. "Motor disabled, wheel at rest" can be chosen
                                  explicitly for motor-off replays; every record then says the value is ASSUMED.
    4-6 last three SENT commands  the gate's own history (after clamp and rate limit)

Timing, measured on the bench and handled here:
    * every frame has t_start (request sent) and t_end (data available); the sensor does not report when it
      measured the values, so freshness is judged from t_start (the data is at least that old);
    * busy replies (0xEE 0x07) are retried once by the reader (as in U4); a frame that still fails is an error;
    * the sensor updates at about 99.3 Hz, so about 0.7 % of reads return the previous frame again. A frame
      identical to the previous one is treated as NO NEW DATA: its values may be used again only while the time
      since that frame was FIRST read is within the stale limit (2 control periods, safety plan section 3). The
      third identical frame in a row is therefore rejected as stale. Without a frame counter, a genuinely unchanged
      reading cannot be told apart from a stale one, so this rule also trips on a perfectly still sensor now and
      then (Test U4: 22 times in 10 min still, never in 2 min of motion). That cost is reported, not hidden, and
      it is UNRESOLVED (see docs/uart_link.md, safety review).

Any rejected sample latches the gate to 0 (existing behaviour), except while the sensor is first acquired.
Nothing here can drive a motor: CommandGate refuses motor_enabled and always reports actuated = 0.
The validator thresholds and the repeated-frame rule are PROPOSALS for the team's safety review (#89).
"""
from __future__ import annotations

import csv
import importlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import controller_io as C
from .bno055 import CausalValidator, MotorOffWheel, Verdict

PI_TOOLS = Path(__file__).resolve().parents[1] / "pi_tools"
INPUT_SOURCES = ("theta: IMU Euler pitch (provisional mapping)", "theta_dot: IMU gyro X (provisional mapping)",
                 "omega: wheel-speed source (see omega_source)", "sent_cmd[k-1..k-3]: CommandGate history")


def pi_tool(name: str):
    """Import a pi_tools module (standalone Pi scripts; bno055_uart_diag imports the logger by plain name)."""
    if str(PI_TOOLS) not in sys.path:
        sys.path.insert(0, str(PI_TOOLS))
    return importlib.import_module(name)


# ---------------------------------------------------------------- frames and wheel-speed sources
@dataclass
class UartFrame:
    t_start: float                 # monotonic s, request sent
    t_end: float                   # monotonic s, data available (after a retry, if any)
    raw: bytes | None              # 12 data bytes, or None when the read failed
    attempts: int = 1
    error: str = ""
    suspect: int = 0               # the logger's causal bit-pattern flag (kept from the I2C work; conservative)
    confirm: str = ""              # result of the re-read after a flag (live source only), "" = no re-read


class UnavailableWheel:
    """No wheel-speed measurement exists yet (encoder: #55/#58). PPO v2 cannot run without it."""
    label = "unavailable: no wheel-speed source (encoder not connected)"
    assumed = False

    def read(self, now_s):
        return None, False


class AssumedWheelAtRest(MotorOffWheel):
    """Motor disabled, so the wheel is taken to be at rest. An ASSUMPTION for motor-off replays, never a reading."""
    label = "ASSUMED 0 rad/s: motor disabled, wheel taken to be at rest (not an encoder reading)"
    assumed = True


# ---------------------------------------------------------------- frame sources
class RecordedUartSource:
    """Frames from a bno055_uart_diag CSV (read only), in recorded order."""

    def __init__(self, path):
        with open(path, newline="") as fh:
            self.rows = list(csv.DictReader(fh))
        need = {"t_start_s", "t_end_s", "acq_ok", "raw_hex"}
        if not self.rows or not need <= set(self.rows[0]):
            raise ValueError(f"{Path(path).name}: not a UART diagnostic recording (needs {sorted(need)})")
        self.path = Path(path)

    def frames(self):
        for r in self.rows:
            ok = r["acq_ok"] == "1" and len(r["raw_hex"]) == 24
            yield UartFrame(float(r["t_start_s"]), float(r["t_end_s"]), bytes.fromhex(r["raw_hex"]) if ok else None,
                            int(r.get("attempts") or 1), r.get("error") or r.get("first_error") or "",
                            int(r.get("suspect", "0") == "1")), r.get("phase", "")


class UartProtocolSource:
    """Live frames from an open BnoUart (pi_tools/bno055_uart_diag.py), one 12-byte read with one retry after
    0xEE 0x07, exactly as in Test U4. `dev` only needs read(register, size). Never writes to the sensor.

    Transmission check after a bit-pattern flag (confirm_by_reread, default on). The flag was built for the bit-7
    errors seen over I2C. Over UART the corruption it can stand for is a transmission error, which the Pi's mini
    UART cannot detect (no parity, no framing detection). A transmission error is random and does not repeat, so a
    flagged frame is read ONCE more in the same slot:
      * identical 12 bytes  -> the same bytes arrived twice, so a random transmission error is unlikely: the flag
        is cleared (recorded in `confirm`). This is additional evidence, NOT proof that the value is correct (a
        wrong value stored in the sensor reads back the same) or fresh (both reads can return an old frame); the
        frame still goes through every other check of the validator, including the freshness rules;
      * different bytes or a failed re-read -> the flag stays and the frame is rejected (fail-closed). A different
        frame can also mean the sensor published new data in between; it is still not accepted.
    It cannot detect a wrong value that is stored in the sensor itself (no UART evidence of that: 0 such errors in
    the 72,000 Test U4 frames and every startup register correct). The re-read is counted in t_end (the data is
    used after it), so the stale checks see the extra time."""

    def __init__(self, dev, clock, sleep, retry_overrun=True, confirm_by_reread=True):
        self.U, self.L = pi_tool("bno055_uart_diag"), pi_tool("bno055_diag_logger")
        self.clock, self.record = clock, {}
        self.read_data = self.U.data_reader(dev.read, retry_overrun, sleep, self.record)
        self.flags = self.L.AnomalyFlags()
        self.confirm_by_reread = bool(confirm_by_reread)

    def read(self) -> UartFrame:
        t0 = self.clock()
        try:
            raw = bytes(self.read_data())
            err = ""
        except Exception as exc:                       # noqa: BLE001 - every failure becomes an invalid frame
            raw, err = None, f"{type(exc).__name__}: {exc}"
        attempts, first_error = int(self.record.get("attempts", 1)), self.record.get("first_error", "")
        suspect, confirm = 0, ""
        if raw is not None:
            if len(raw) != self.L.DATA_LEN:
                raw, err = None, f"wrong length {len(raw)}"
            else:
                flags = self.flags.check(self.L.decode(raw))
                suspect = int(bool(flags))
                if suspect and self.confirm_by_reread:
                    try:
                        again = bytes(self.read_data())
                    except Exception as exc:               # noqa: BLE001
                        again, why = None, f"{type(exc).__name__}: {exc}"
                    if again == raw:
                        suspect, confirm = 0, f"flag {flags} cleared: identical re-read (not a transmission error)"
                    else:
                        confirm = (f"flag {flags} kept: re-read failed ({why})" if again is None else
                                   f"flag {flags} kept: re-read returned different bytes")
        t1 = self.clock()
        return UartFrame(t0, t1, raw, attempts, err or first_error, suspect, confirm)


# ---------------------------------------------------------------- validation with repeated-frame handling
class UartFrameValidator(CausalValidator):
    """CausalValidator plus the UART frame rules: a failed read is invalid; an identical repeated frame is no new
    data and may be re-used only while (use time - FIRST read start of that frame) <= the stale limit."""

    def reset(self):
        super().reset()
        self.last_raw, self.last_first_t, self.last_verdict = None, None, None
        self.repeats_reused = self.repeats_rejected = 0

    def check_frame(self, f: UartFrame, now_s=None) -> tuple:
        """(Verdict, repeated: bool)."""
        L = pi_tool("bno055_diag_logger")
        if f.raw is None:
            self.last_raw = self.last_verdict = None
            v = self.check(f.t_start, 0, math.nan, math.nan, 0, now_s, f.t_end)
            return Verdict(False, "UART read failed", f.error or "no data", v.theta, v.theta_dot), False
        if self.last_raw is not None and f.raw == self.last_raw:
            use = f.t_end if now_s is None else now_s
            if not (math.isfinite(f.t_start) and self.last_t is not None and f.t_start > self.last_t):
                return Verdict(False, "timestamp not increasing", f"t={f.t_start:.3f} s"), True
            self.last_t = f.t_start
            self.last_avail = max(self.last_avail, f.t_end) if self.last_avail is not None else f.t_end
            age = use - self.last_first_t
            prev = self.last_verdict
            if prev is not None and not prev.ok:          # a repeat of a rejected frame keeps that verdict (at
                return Verdict(False, prev.kind, "repeated frame (no new data)"), True    # start-up: "acquiring")
            if prev is not None and prev.ok and age <= self.stale_s + self.eps:
                self.repeats_reused += 1
                if self.ref is not None:                  # same values, read again now: the next new frame is
                    self.ref = (f.t_start, self.ref[1], self.ref[2])   # compared with a recent reference
                    self.chain = [self.ref]                # (only shortens the jump allowance, never widens it)
                return Verdict(True, "", "repeated frame re-used", prev.theta, prev.theta_dot), True
            self.repeats_rejected += 1
            self.chain = []
            return Verdict(False, "stale input (repeated frame)",
                           f"same frame for {1e3 * age:.0f} ms since it was first read"), True
        vals = L.decode(f.raw)                          # gyro x, y, z (dps), heading, roll, pitch (deg)
        v = self.check(f.t_start, 1, vals[5], vals[0], f.suspect, now_s, f.t_end)
        self.last_raw, self.last_first_t, self.last_verdict = f.raw, f.t_start, v
        return v, False


# ---------------------------------------------------------------- pipeline and live loop
@dataclass
class Record:
    t_start: float
    t_end: float
    use_s: float
    attempts: int
    error: str
    repeated: bool
    accepted: bool
    kind: str
    reason: str
    theta: float
    theta_dot: float
    omega: float
    omega_assumed: bool
    obs: list | None
    raw_cmd: float
    sent: float
    actuated: float
    latched: bool
    latch_reason: str
    extra: dict = field(default_factory=dict)


class UartMotorOffPipeline:
    """UART frame -> validator -> six PPO v2 inputs -> policy -> CommandGate. Motor always disabled.
    The wheel-speed source is REQUIRED (no default that pretends a reading exists)."""

    def __init__(self, ctrl, spec: C.ObservationSpec, gate: C.CommandGate, validator: UartFrameValidator, wheel):
        if wheel is None:
            raise ValueError("pass a wheel-speed source explicitly (UnavailableWheel until the encoder exists)")
        if gate.motor_enabled:
            raise C.MotorEnableRefused("motor must stay disabled")
        self.ctrl, self.spec, self.gate, self.v, self.wheel = ctrl, spec, gate, validator, wheel
        self.reset()

    def reset(self):
        """Operator reset after a latch: gate, validator and controller start again from scratch (the sensor is
        re-acquired before the controller is called). Never automatic in operation."""
        self.ctrl.reset()
        self.gate.reset()
        self.v.reset()

    def step(self, f: UartFrame, now_s=None) -> Record:
        v, repeated = self.v.check_frame(f, now_s)
        use = f.t_end if now_s is None else now_s
        ok, kind, reason = v.ok, v.kind, v.reason
        omega = math.nan
        if ok and self.spec.wheel_speed_input:
            w, w_ok = self.wheel.read(use)
            if not (w_ok and w is not None and math.isfinite(w)):
                ok, kind, reason = False, "wheel speed unavailable", f"wheel speed: {self.wheel.label}"
            else:
                omega = float(w)
        obs, raw = None, math.nan
        if ok and not self.gate.latched:
            o = C.build_observation(self.spec, v.theta, v.theta_dot, omega, self.gate.history)
            obs, raw = [float(x) for x in o], C.act(self.ctrl, o)
        if kind == "acquiring" and not self.v.ever_accepted and not self.gate.latched:
            g = self.gate.step(0.0)                       # start-up: hold 0, controller not called, no latch
        else:
            g = self.gate.step(raw, ok, reason)
        return Record(f.t_start, f.t_end, use, f.attempts, f.error, repeated, ok, kind, reason, v.theta, v.theta_dot,
                      omega, bool(getattr(self.wheel, "assumed", False)), obs, g.raw, g.sent, g.actuated, g.latched,
                      g.reason, {"confirm": f.confirm} if f.confirm else {})


def run_live_loop(source, pipe: UartMotorOffPipeline, clock, sleep, seconds: float, period: float = 0.01) -> list:
    """Fixed monotonic deadlines (as the U4 logger): one frame per period, never catching up with a burst of reads.
    `source.read()` returns a UartFrame. Motor disabled throughout. Returns one Record per slot used."""
    out, start, k = [], clock(), 0
    n = int(round(seconds / period))
    while k < n:
        due = start + k * period
        now = clock()
        if now < due:
            sleep(due - now)
        elif now - due >= period:                         # a whole slot was missed: skip ahead, record it
            missed = int((now - due) // period)
            k += missed
            if k >= n:
                break
            continue
        f = source.read()
        rec = pipe.step(f, clock())
        rec.extra["slot"] = k
        out.append(rec)
        k += 1
    return out


def replay_recording(path, mapping, cfg: dict, ctrl, spec, wheel, reset_after_latch=False) -> dict:
    """Feed a UART recording through the pipeline in recorded time (use time = end of each read). Each recorded
    phase is a separate run (the logger pauses between phases), so the pipeline starts again at a phase change.
    reset_after_latch is an OFFLINE analysis option so the whole file is exercised; a real latch needs a person."""
    gate = C.CommandGate(cfg["command"]["limit"], cfg["command"]["rate_limit_per_step"], spec.history)
    pipe = UartMotorOffPipeline(ctrl, spec, gate, UartFrameValidator(mapping, cfg), wheel)
    src = RecordedUartSource(path)
    kinds, latches, calls, sent, actuated, ages, retried = {}, [], 0, [], 0, [], 0
    per_phase, reused, rejected_rep, current = {}, 0, 0, None
    for f, phase in src.frames():
        if phase != current:
            if current is not None:
                pipe.reset()
            current = phase
        r = pipe.step(f)
        reused += r.repeated and r.accepted
        rejected_rep += r.repeated and r.kind == "stale input (repeated frame)"
        ph = per_phase.setdefault(phase or "all", {"samples": 0, "accepted": 0, "latches": 0})
        ph["samples"] += 1
        ph["accepted"] += r.accepted
        retried += r.attempts > 1
        if not r.accepted:
            kinds[r.kind] = kinds.get(r.kind, 0) + 1
        if r.obs is not None:
            calls += 1
            ages.append(1e3 * (r.use_s - (pipe.v.last_first_t if r.repeated else r.t_start)))
        actuated += r.actuated != 0.0
        sent.append(r.sent)
        if r.latched:
            latches.append({"t_s": r.t_start, "phase": phase, "reason": r.latch_reason})
            ph["latches"] += 1
            if not reset_after_latch:
                break
            pipe.reset()
    sent = np.array(sent)
    a = np.array(ages) if ages else None
    return {"file": Path(path).name, "samples_processed": len(sent), "samples_in_file": len(src.rows),
            "rejected_by_kind": kinds, "controller_calls": calls,
            "repeated_frames_reused": reused, "repeated_frames_rejected": rejected_rep,
            "retried_reads": retried, "latches": len(latches), "first_latches": latches[:10],
            "latches_by_reason": _count(x["reason"].split(":")[0] for x in latches), "per_phase": per_phase,
            "data_age_at_use_ms": None if a is None else {"median": float(np.median(a)), "max": float(np.max(a))},
            "sent_within_limit": bool(np.all(np.abs(sent) <= cfg["command"]["limit"] + 1e-12)),
            "actuated_nonzero": int(actuated), "wheel_speed": wheel.label,
            "wheel_speed_assumed": bool(getattr(wheel, "assumed", False)), "inputs": list(INPUT_SOURCES),
            "mapping": mapping.metadata(), "reset_after_latch": bool(reset_after_latch),
            "note": "OFFLINE replay of a bench recording; not live hardware validation. Motor disabled."}


def _count(items) -> dict:
    out = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return out
