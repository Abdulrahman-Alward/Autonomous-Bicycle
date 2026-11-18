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
import hashlib
import importlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import controller_io as C, dataio
from .bno055 import MAPPING_STATUS, CausalValidator, MotorOffWheel, Verdict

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
    seq: int = -1                  # slot counter from the acquisition (gaps = missing slots); -1 = unknown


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
                            int(r.get("suspect", "0") == "1"), "", int(r["seq"]) if r.get("seq") else -1), \
                r.get("phase", "")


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
        self.seq = 0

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
        self.seq += 1
        return UartFrame(t0, t1, raw, attempts, err or first_error, suspect, confirm, self.seq - 1)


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
            if prev is not None and not prev.ok and age <= self.stale_s + self.eps:
                # a repeat of a rejected frame keeps that verdict (at start-up: "acquiring", no latch) ...
                return Verdict(False, prev.kind, "repeated frame (no new data)"), True
            if prev is not None and not prev.ok:          # ... but not beyond the stale limit: a sensor that stalls
                self.repeats_rejected += 1                # during acquisition is stale, never "acquiring" forever
                self.chain = []
                return Verdict(False, "stale input (repeated frame)",
                               f"same frame for {1e3 * age:.0f} ms since it was first read (during acquisition)"), True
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
        extra = {"seq": f.seq, "imu_ok": v.ok, "imu_reason": v.reason,
                 "first_t": self.v.last_first_t if repeated and self.v.last_first_t is not None else f.t_start}
        if f.confirm:
            extra["confirm"] = f.confirm
        return Record(f.t_start, f.t_end, use, f.attempts, f.error, repeated, ok, kind, reason, v.theta, v.theta_dot,
                      omega, bool(getattr(self.wheel, "assumed", False)), obs, g.raw, g.sent, g.actuated, g.latched,
                      g.reason, extra)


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


def replay_recording(path, mapping, cfg: dict, ctrl, spec, wheel, reset_after_latch=False, out_dir=None,
                     controller_name="controller") -> dict:
    """Feed a UART recording through the pipeline in recorded time (use time = end of each read). Each recorded
    phase is a separate run (the logger pauses between phases), so the pipeline starts again at a phase change.
    reset_after_latch is an OFFLINE analysis option so the whole file is exercised; a real latch needs a person."""
    gate = C.CommandGate(cfg["command"]["limit"], cfg["command"]["rate_limit_per_step"], spec.history)
    pipe = UartMotorOffPipeline(ctrl, spec, gate, UartFrameValidator(mapping, cfg), wheel)
    src = RecordedUartSource(path)
    kinds, latches, calls, sent, actuated, ages, retried = {}, [], 0, [], 0, [], 0
    per_phase, reused, rejected_rep, current, by_phase = {}, 0, 0, None, {}
    for f, phase in src.frames():
        if phase != current:
            if current is not None:
                pipe.reset()
            current = phase
        r = pipe.step(f)
        by_phase.setdefault(phase or "all", []).append(r)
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
    written = []
    if out_dir is not None:
        out_dir = Path(out_dir)
        src_meta = dataio.meta_path(path)
        synthetic = bool(json.loads(src_meta.read_text()).get("synthetic", True)) if src_meta.exists() else True
        for ph, recs in by_phase.items():
            info = f"replay of {Path(path).name}, phase {ph} (OFFLINE, motor disabled)"
            written.append(str(write_layer_b(recs, out_dir / f"imu_stream_{ph}.csv", mapping, cfg, wheel, info,
                                             synthetic, source_sha256=_sha(path))))
            written.append(str(write_command_log(recs, out_dir / f"command_log_{ph}.csv", mapping, cfg,
                                                 controller_name, info, synthetic)))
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
            "written": written,
            "note": "OFFLINE replay of a bench recording; not live hardware validation. Motor disabled."}


def _count(items) -> dict:
    out = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return out


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fresh_or_new(path):
    path = Path(path)
    if path.exists() or dataio.meta_path(path).exists():
        raise FileExistsError(f"{path} exists; every run writes new files")
    return path


# ---------------------------------------------------------------- the #71 contract files (Layer A in, Layer B out)
STREAM_UNITS = {"theta": "rad", "theta_dot": "rad_s", "age": "ms"}       # Layer B units used by every writer
COMMAND_UNITS = {"theta": "rad", "theta_dot": "rad_s"}


def stream_row(r) -> tuple:
    """(SI values, flag text) of one imu_stream v1 row. IMU validity and wheel-speed availability are kept apart:
    `valid` is the IMU checks only; `omega_ok` says whether a wheel speed existed."""
    ok = bool(r.extra.get("imu_ok", r.accepted))
    om = float(r.omega)
    reason = r.extra.get("imu_reason") or r.reason
    row = {"t": r.t_start, "seq": float(r.extra.get("seq", -1)), "t_avail": r.t_end,
           "theta": float(r.theta) if ok else math.nan, "theta_dot": float(r.theta_dot) if ok else math.nan,
           "valid": float(ok), "attempts": float(r.attempts), "repeated": float(r.repeated),
           "stale": float(reason.startswith("stale input")), "age": r.use_s - r.extra.get("first_t", r.t_start),
           "omega": om, "omega_ok": float(math.isfinite(om))}
    return row, ("" if ok else reason)


def command_row(r) -> dict:
    """One command_log row: what the gate would have sent. Refuses any record with an actuated command."""
    if r.actuated != 0.0:
        raise C.MotorEnableRefused("a record shows an actuated command; this software never drives a motor")
    called = r.obs is not None
    return {"t": r.t_start, "seq": float(r.extra.get("seq", -1)),
            "theta": float(r.theta) if called else math.nan, "theta_dot": float(r.theta_dot) if called else math.nan,
            "raw": float(r.raw_cmd), "sent": float(r.sent), "actuated": float(r.actuated), "latched": float(r.latched)}


def stream_columns(records) -> tuple:
    """(numeric columns in SI, text columns) of imu_stream v1 rows from pipeline records."""
    rows = [stream_row(r) for r in records]
    cols = {k: np.array([row[k] for row, _ in rows], float) for k in rows[0][0]} if rows else {}
    if rows and np.all(cols["seq"] < 0):
        del cols["seq"]
    return cols, {"flag": [f for _, f in rows]}


def layer_b_meta(mapping, cfg: dict, wheel, source: str, synthetic: bool, sample_rate_hz: float, **extra) -> dict:
    stale_s = cfg["imu"]["stale_periods"] / cfg["imu"]["nominal_rate_hz"]
    return {"synthetic": bool(synthetic), "source": source, "date": "",
            "clock": "Raspberry Pi monotonic clock (time.monotonic) of the acquisition; t = read start, t_avail = "
                     "data available. The sensor's own measurement time is unknown.",
            "sensor_model": "BNO055", "filter": "BNO055 IMUPLUS fusion pitch; gyro X",
            "sample_rate_hz": sample_rate_hz, **mapping.metadata(),
            "transport": "uart", "mapping_verified": False, "mapping_status": MAPPING_STATUS,
            "omega_source": wheel.label, "omega_assumed": bool(getattr(wheel, "assumed", False)),
            "stale_limit_s": stale_s,
            "stale_limit_status": "provisional (#89): 2 control periods from the safety plan, not yet reviewed",
            "repeated_meaning": "identical 12 data bytes; NOT confirmed stale sensor data",
            "stale_meaning": "rejected by a freshness rule; a rule outcome, not confirmed stale sensor data",
            **extra}


def command_log_meta(mapping, cfg: dict, controller: str, source: str, synthetic: bool) -> dict:
    return {"synthetic": bool(synthetic), "source": source, "date": "",
            "clock": "Raspberry Pi monotonic clock of the acquisition", "controller": controller,
            "command_limit": cfg["command"]["limit"], "rate_limit_per_step": cfg["command"]["rate_limit_per_step"],
            "motor_enabled": False, **mapping.metadata()}


def write_layer_b(records, path, mapping, cfg: dict, wheel, source: str, synthetic: bool, **extra_meta):
    """imu_stream v1 file (#71 Layer B) from pipeline records. Never overwrites."""
    path = _fresh_or_new(path)
    cols, text = stream_columns(records)
    d = np.diff(cols["t"])
    meta = layer_b_meta(mapping, cfg, wheel, source, synthetic,
                        float(1.0 / np.median(d)) if d.size else math.nan, **extra_meta)
    return dataio.write(path, "imu_stream", cols, meta, units=STREAM_UNITS, text=text, version="v1")


def write_command_log(records, path, mapping, cfg: dict, controller: str, source: str, synthetic: bool):
    """command_log file (#83) from the same records: what the gate would have sent; actuated is always 0."""
    path = _fresh_or_new(path)
    rows = [command_row(r) for r in records]
    cols = {k: np.array([row[k] for row in rows], float) for k in rows[0]}
    if np.all(cols["seq"] < 0):
        del cols["seq"]
    return dataio.write(path, "command_log", cols, command_log_meta(mapping, cfg, controller, source, synthetic),
                        units=COMMAND_UNITS)


def load_frames(path):
    """Read a Layer A file (imu_frame) and cross-check every raw frame against its decoded columns."""
    ds = dataio.load(path, "imu_frame")
    raw = ds.text.get("raw_hex")
    if raw is None:
        ds.errors.append("text column raw_hex missing")
        return ds
    L = pi_tool("bno055_diag_logger")
    names = ("gyro_x", "gyro_y", "gyro_z", "heading", "roll", "pitch")
    ok = ds["acq_ok"] > 0.5
    bad_len = mismatch = 0
    for i, h in enumerate(raw):
        if not ok[i]:
            continue
        if len(h) != 2 * L.DATA_LEN:
            bad_len += 1
            continue
        vals = np.radians(L.decode(bytes.fromhex(h)))
        got = [ds[n][i] if n in ds else math.nan for n in names]
        if any(math.isfinite(g) and abs(g - v) > 1e-9 for g, v in zip(got, vals)):
            mismatch += 1
    if bad_len:
        ds.errors.append(f"{bad_len} rows with acq_ok = 1 but raw_hex is not 12 bytes")
    if mismatch:
        ds.errors.append(f"{mismatch} rows whose decoded columns differ from raw_hex")
    return ds
