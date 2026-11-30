"""Motor-disabled live IMU-to-PPO integration run on the Raspberry Pi (Modes A and B). NO MOTOR OUTPUT EXISTS.

This module has no GPIO, PWM or motor-driver code. Commands are computed, gated and logged; the gate refuses
motor_enabled and every record must show actuated = 0, or the run stops. It needs numpy and the repository only
(no torch, Stable-Baselines3, gymnasium or simulator).

Mode A (default): wheel speed UNAVAILABLE. Live UART acquisition, start-up checks, validation, timing, the
    watchdog and the logs are exercised. PPO is never called (the gate latches at the first usable sample, because
    PPO v2 cannot run without wheel speed).
Mode B: wheel speed ASSUMED 0 rad/s, ONLY with the motor physically disconnected and the wheel at rest. Adds the
    six-input observation, numpy inference of the frozen PPO v2 seed 2, the command limits and the fail-closed
    latch. The assumption is logged in every file. Requires --confirm-motor-disconnected and a typed
    confirmation.

Mid-run resets are disabled (#89 decision): every reset request is refused and logged, and the gate, validator and
controller are left as they are. A latch therefore ends the useful inference part of a run; IMU rows are still logged
until the operator ends the session (q or Ctrl+C) or the time runs out. Latches, watchdog events and refused resets
are also shown on the operator's terminal through an optional notify hook, which must not block (the CLI queues the
text for a separate writer thread).

Reused, not duplicated: the UART protocol, start-up and status checks (pi_tools/bno055_uart_diag.py and
bno055_diag_logger.py), the frame source, validator and pipeline (hwprep/uart_link.py), the command gate
(hwprep/controller_io.py) and the #71 contract writers (hwprep/dataio.py). Thresholds are the existing ones; the
known stationary false-positive latches (docs/uart_link.md) are expected and must not be worked around.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import controller_io as C, dataio
from .bno055 import Bno055Mapping
from .uart_link import (COMMAND_UNITS, STREAM_UNITS, AssumedWheelAtRest, UartFrameValidator, UartMotorOffPipeline,
                        UartProtocolSource, UnavailableWheel, command_log_meta, command_row, layer_b_meta, pi_tool,
                        stream_row)

LABEL = "MOTOR DISABLED - software integration run - not hardware validation of the controller"
# frozen PPO v2 seed 2 export, Release ppo-v2-synthetic-seed2 (model/ppo_v2_actor_weights.npz); never modified
SEED2_NPZ_SHA256 = "a721e7dbeb3f86c9ca4689de58dc894938cc646d9ad16272ac5e79c9d6932aae"
SEED2_CHECKPOINT_SHA256 = "318b65e492324f3395c2fabade0ee9a6cc7a90f071ec163be2c29efe4b891e23"
# the trained observation layout (configs/train_ppo_v2.toml via rwrl); equality with spec_for("v2") is tested
V2_SPEC = C.ObservationSpec("v2", 6, 3, 0.2617993877991494, 5.0, 419.5804195804196, 5.0, True,
                            ("theta/theta_max", "theta_dot/theta_dot_scale", "omega/omega_scale",
                             "sent_cmd[k-1]", "sent_cmd[k-2]", "sent_cmd[k-3]"))
MODES = {
    "A": {"wheel": "unavailable", "controller": "not run",
          "validates": ["live UART acquisition and start-up checks", "frame validation and freshness rules",
                        "loop timing and the watchdog", "#71 logs (Layer A, Layer B, command log)",
                        "fail-closed latching when wheel speed is missing"],
          "does_not_validate": ["PPO inference or commands", "wheel-speed sensing", "motor direction or response",
                                "closed-loop behaviour", "the mounted lean axis, sign and zero"]},
    "B": {"wheel": "ASSUMED 0 rad/s (motor physically disconnected, wheel at rest)", "controller": "PPO v2 seed 2",
          "validates": ["everything in Mode A", "the six-input observation from live readings",
                        "numpy inference of the frozen seed 2 and its timing on the Pi",
                        "command clamp, rate limit and fail-closed latch (mid-run resets are refused)"],
          "does_not_validate": ["wheel-speed sensing (0 is an assumption, not a reading)",
                                "motor direction, response or actuator delay", "closed-loop behaviour or balancing",
                                "the mounted lean axis, sign and zero (provisional, breadboard)"]},
}
# operator aid for the upright reference (not a safety limit): 2 s of readings must be valid, still and steady
ZERO = {"seconds": 2.0, "min_valid_share": 0.9, "max_pitch_range_deg": 0.5, "max_abs_gyro_dps": 2.0}
WATCHDOG_PERIODS = 2          # safety plan: control loop late by more than 2 periods -> motor off (here: latch)
RESET_POLICY = ("none (#89): every mid-run reset request is refused and logged; a latch stays until the run ends, "
                "so it ends the useful inference part of the run")
LATCH_NOTE = {"A": "command held at 0; Mode A never runs PPO; IMU logging continues until the run ends",
              "B": "command held at 0 and PPO is not run again in this run; IMU logging continues. Resets are "
                   "disabled (#89): end the session with q + Enter or Ctrl+C"}
FORBIDDEN_IMPORTS = ("RPi", "gpiozero", "pigpio", "lgpio", "smbus", "spidev", "pwmio", "pulseio", "board",
                     "busio", "digitalio")


class StartupFailed(RuntimeError):
    def __init__(self, report):
        super().__init__(report.get("diagnosis", "start-up failed"))
        self.report = report


class ZeroFailed(RuntimeError):
    def __init__(self, info):
        super().__init__(info.get("reason", "zero measurement failed"))
        self.info = info


class ConfirmationMissing(RuntimeError):
    pass


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- numpy-only seed 2
def load_seed2_actor(npz_path, expected_sha256=SEED2_NPZ_SHA256) -> dict:
    """The frozen seed 2 actor from the Release export, read only. Refuses any file with a different hash."""
    h = sha256(npz_path)
    if h != expected_sha256:
        raise ValueError(f"{npz_path}: sha256 {h} is not the frozen PPO v2 seed 2 export ({expected_sha256})")
    d = np.load(npz_path, allow_pickle=False)
    n = sum(1 for k in d.files if k.startswith("W"))
    actor = {"layers": [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)], "activations": [str(a) for a in d["activations"]],
             "out": (d["out_W"], d["out_b"]), "low": d["low"], "high": d["high"],
             "obs_dim": int(d["W0"].shape[1]), "act_dim": int(d["out_W"].shape[0]), "sha256": h}
    if actor["obs_dim"] != V2_SPEC.obs_dim or actor["act_dim"] != 1 or set(actor["activations"]) - {"tanh"}:
        raise ValueError(f"{npz_path}: not a 6-input, 1-output tanh actor")
    return actor


def forward(actor: dict, obs) -> np.ndarray:
    """Deterministic action in float32, clipped to the action bounds (the math of rwrl.rl.export.forward)."""
    x = np.asarray(obs, dtype=np.float32).reshape(-1, actor["obs_dim"])
    for (W, b), a in zip(actor["layers"], actor["activations"]):
        x = np.tanh(x @ W.T + b)
    y = x @ actor["out"][0].T + actor["out"][1]
    return np.clip(y, actor["low"], actor["high"])


class NumpyActor:
    name = "PPO v2 seed 2 (numpy)"

    def __init__(self, actor, clock=time.perf_counter):
        self.actor, self.clock, self.inference_ms = actor, clock, []

    def reset(self):
        pass

    def act(self, obs):
        t0 = self.clock()
        out = forward(self.actor, obs)[0].astype(np.float32)
        self.inference_ms.append(1e3 * (self.clock() - t0))
        return out


class NoController:
    """Mode A: PPO is never run. Calling it is a software error and stops the run (fail-closed)."""
    name = "none (Mode A)"

    def reset(self):
        pass

    def act(self, obs):
        raise RuntimeError("Mode A never runs the controller")


# ---------------------------------------------------------------- start-up (the proven U4 sequence)
def startup(port_path, port_factory, clock, sleep) -> tuple:
    """Open (with retries), configure page 0 + IMUPLUS, verify the start-up registers and the system status. Exactly
    the functions bno055_uart_diag.py uses. Fails closed: any failure closes the port and raises StartupFailed."""
    U, L = pi_tool("bno055_uart_diag"), pi_tool("bno055_diag_logger")
    try:
        sensor, tries = L.open_with_retry(U.opener(port_factory, sleep), port_path, None, sleep)
    except L.OpenFailed as exc:
        raise StartupFailed({"ok": False, "stage": "open", "open_attempts": exc.tries,
                             "diagnosis": f"could not open the sensor in {len(exc.tries)} attempts; last: {exc}"})
    check = L.verify_startup(sensor, clock, sleep)
    status = U.check_status(sensor, clock, sleep)
    report = {"ok": bool(check["ok"] and status["ok"]), "stage": "checks", "setup_steps": sensor.steps,
              "open_attempts": tries, "setup_overrun_retries": list(sensor.setup_overrun_log),
              "startup_check": check, "status_check": status,
              "diagnosis": check["diagnosis"] + ("" if status["ok"] else "; status NOT ok: "
                                                 + "; ".join(status["problems"]))}
    if not report["ok"]:
        try:
            sensor.dev.port.close()
        except Exception:                                 # noqa: BLE001
            pass
        raise StartupFailed(report)
    return sensor, report


# ---------------------------------------------------------------- run files
FRAME_COLUMNS = ("seq", "t_sched", "t_start", "t_end", "read", "late", "skipped", "acq_ok", "attempts", "gyro_x",
                 "gyro_y", "gyro_z", "heading", "roll", "pitch", "suspect", "same_as_prev")
FRAME_UNITS = {"gyro_x": "dps", "gyro_y": "dps", "gyro_z": "dps", "heading": "deg", "roll": "deg", "pitch": "deg"}
STREAM_COLUMNS = ("t", "seq", "t_avail", "theta", "theta_dot", "valid", "attempts", "repeated", "stale", "age",
                  "omega", "omega_ok")
COMMAND_COLUMNS = ("t", "seq", "theta", "theta_dot", "raw", "sent", "actuated", "latched", "called", "infer", "t_cmd")
# command_log v1: the three new columns come after the v0 ones, so every v0 column keeps its name, unit and position
PROVENANCE_BASIS = ("software-reported code path: 'serial' means the normal pyserial path was used; it is NOT "
                    "independent proof that the data came from a physical sensor or a Raspberry Pi")


def _device_model():
    """The board model the kernel reports (/proc/device-tree/model on a Raspberry Pi), or None. Non-sensitive."""
    try:
        return Path("/proc/device-tree/model").read_bytes().rstrip(b"\x00").decode("ascii", "replace").strip() or None
    except OSError:
        return None


def input_provenance(port: str, injected: bool, device_model=_device_model) -> dict:
    """Which code path supplied the sensor data. A software fact about this run, never proof of hardware."""
    if injected:
        return {"input_source": "injected", "synthetic": True, "provenance_basis": PROVENANCE_BASIS,
                "input_detail": "a port_factory was supplied by the caller (mock, test or replay): SYNTHETIC data",
                "device_model": None, "serial_device": None, "serial_device_resolved": None}
    return {"input_source": "serial", "synthetic": False, "provenance_basis": PROVENANCE_BASIS,
            "input_detail": f"normal path: pyserial opened {port} through pi_tools/bno055_uart_diag.open_uart",
            "device_model": device_model(), "serial_device": port,
            "serial_device_resolved": os.path.realpath(port)}


class RunFiles:
    """A NEW run folder (never reused): imu_frame.csv, imu_stream.csv, command_log.csv (each with metadata), an
    events.csv audit log and run_summary.json. Rows are written as they happen."""

    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=False)      # FileExistsError: earlier evidence is never touched
        self.frames = self.stream = self.commands = None
        self._ev = open(self.dir / "events.csv", "x", newline="")
        self._ew = csv.writer(self._ev)
        self._ew.writerow(["t_s", "slot", "kind", "detail"])
        self._ev.flush()

    def event(self, t, slot, kind, detail=""):
        self._ew.writerow([repr(float(t)), slot, kind, detail])
        self._ev.flush()

    def write_summary(self, summary: dict):
        tmp = self.dir / "run_summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=1, default=str))
        os.replace(tmp, self.dir / "run_summary.json")

    def close(self, **final):
        for w in (self.frames, self.stream, self.commands):
            if w is not None:
                w.close(**final)
        if not self._ev.closed:
            self._ev.close()


def frame_row(L, f, slot_due, late_s, skipped, prev_raw) -> tuple:
    vals = L.decode(f.raw) if f.raw is not None else [math.nan] * 6
    row = {"seq": f.seq, "t_sched": slot_due, "t_start": f.t_start, "t_end": f.t_end,
           "read": f.t_end - f.t_start, "late": late_s, "skipped": skipped, "acq_ok": float(f.raw is not None),
           "attempts": f.attempts, "suspect": f.suspect,
           "same_as_prev": float(f.raw is not None and f.raw == prev_raw)}
    for k, v in zip(("gyro_x", "gyro_y", "gyro_z", "heading", "roll", "pitch"), vals):
        row[k] = math.radians(v)
    return row, {"raw_hex": f.raw.hex() if f.raw is not None else "", "error": f.error}


# ---------------------------------------------------------------- operator-guided upright reference
def measure_zero(source, clock, sleep, files, L, input_fn, period=0.01) -> tuple:
    """PROVISIONAL upright reference: the operator holds the sensor upright and still; 2 s of readings must be valid,
    steady (pitch range <= 0.5 deg) and still (|gyro| <= 2 deg/s); zero = their median pitch; the operator accepts it.
    These are aids for a consistent procedure, not safety limits. Not the mounted bicycle upright (#70/#75)."""
    input_fn("Hold the sensor UPRIGHT and STILL (motor disconnected), then press Enter to measure the zero "
             "(a PROVISIONAL bench reference, not a bicycle calibration): ")
    n = int(round(ZERO["seconds"] / period))
    pitch, gyro, valid, prev, start = [], [], 0, None, clock()
    for k in range(n):
        due = start + k * period
        now = clock()
        if now < due:
            sleep(due - now)
        f = source.read()
        row, text = frame_row(L, f, due, clock() - due, 0, prev)
        files.frames.write(row, {**text, "phase": "zero"})
        prev = f.raw if f.raw is not None else prev
        if f.raw is not None and not f.suspect:
            v = L.decode(f.raw)
            pitch.append(v[5])
            gyro.append(max(abs(v[0]), abs(v[1]), abs(v[2])))
            valid += 1
    info = {"method": "measured: median pitch over 2 s, operator-confirmed", "samples": n, "valid": valid,
            "criteria": ZERO, "status": "PROVISIONAL (breadboard/bench reference, not the mounted bicycle upright)"}
    if valid < ZERO["min_valid_share"] * n:
        raise ZeroFailed({**info, "reason": f"only {valid} of {n} readings were valid"})
    rng, gmax = max(pitch) - min(pitch), max(gyro)
    info.update(pitch_range_deg=rng, max_abs_gyro_dps=gmax)
    if rng > ZERO["max_pitch_range_deg"] or gmax > ZERO["max_abs_gyro_dps"]:
        raise ZeroFailed({**info, "reason": f"not still enough (pitch range {rng:.3f} deg, max gyro {gmax:.2f} deg/s)"})
    zero = float(np.median(pitch))
    info["pitch_zero_deg"] = zero
    if input_fn(f"Upright pitch = {zero:.4f} deg (PROVISIONAL). Type yes to accept: ").strip().lower() != "yes":
        raise ZeroFailed({**info, "reason": "the operator did not accept the zero"})
    return zero, info


# ---------------------------------------------------------------- the live session
class LiveSession:
    """Fixed 10 ms deadlines. Per slot: read one frame, run the existing pipeline, log three rows. Watchdog: a slot
    started more than 2 periods late latches the gate; missed slots are skipped and logged. Operator commands:
    'q' = stop; 'r' = reset request, always REFUSED and logged (#89: no mid-run resets; the latch stays).
    notify(text), if given, shows latches, watchdog events and refused resets on the terminal. It must return at once
    (the CLI only queues the text); if it raises, the failure is counted and logged and the run carries on unchanged."""

    def __init__(self, mode, source, mapping, cfg, files, clock, sleep, commands, controller, L, period=0.01,
                 notify=None):
        self.mode, self.source, self.files, self.clock, self.sleep = mode, source, files, clock, sleep
        self.commands, self.ctrl, self.L, self.period, self.notify = commands, controller, L, period, notify
        self.wheel = AssumedWheelAtRest() if mode == "B" else UnavailableWheel()
        self.gate = C.CommandGate(cfg["command"]["limit"], cfg["command"]["rate_limit_per_step"], V2_SPEC.history)
        self.pipe = UartMotorOffPipeline(controller, V2_SPEC, self.gate, UartFrameValidator(mapping, cfg), self.wheel)
        self.stats = {"slots_planned": 0, "slots_run": 0, "missed_slots": 0, "watchdog_events": 0, "latches": [],
                      "resets": 0, "resets_refused": 0, "notify_failures": 0, "controller_calls": 0, "imu_valid": 0,
                      "repeated": 0, "stale": 0, "rejected_by_kind": {}, "retried_reads": 0, "max_abs_sent": 0.0,
                      "actuated_nonzero": 0, "read_ms": [], "late_ms": [], "decision_ms": []}
        self.status, self.stop_requested = "running", False

    def _notify(self, t, slot, text):
        """Show a safety message on the terminal. Never changes the run: a failing hook is counted and logged."""
        if self.notify is None:
            return
        try:
            self.notify(text)
        except Exception as exc:                          # noqa: BLE001 - the display is an aid, not a control path
            self.stats["notify_failures"] += 1
            self.files.event(t, slot, "notify_failed", f"{type(exc).__name__}: {exc}")

    def _operator(self, slot):
        for raw in self.commands():
            cmd = raw.strip().lower()
            now = self.clock()
            if cmd == "q":
                self.stop_requested = True
                self.files.event(now, slot, "operator_stop", "q")
            elif cmd == "r":                              # #89: no mid-run resets; nothing is reset or cleared
                state = f"latch kept: {self.gate.reason}" if self.gate.latched else "not latched"
                self.stats["resets_refused"] += 1
                self.files.event(now, slot, "operator_reset_refused",
                                 f"refused: mid-run resets are disabled (#89); {state}")
                self._notify(now, slot, f"[slot {slot}] RESET REFUSED: mid-run resets are disabled (#89); {state}. "
                                        "End the session with q + Enter or Ctrl+C.")
            elif cmd:
                self.files.event(now, slot, "operator_unknown", cmd)

    def run(self, seconds: float):
        n = int(round(seconds / self.period))
        self.stats["slots_planned"] = n
        start, k, prev_raw, was_latched = self.clock(), 0, None, False
        while k < n:
            self._operator(k)
            if self.stop_requested:
                self.status = "stopped_by_operator"
                return
            due = start + k * self.period
            now = self.clock()
            if now < due:
                self.sleep(due - now)
                now = self.clock()
            skipped = 0
            if now - due >= self.period:                  # whole slots missed: never catch up, record them
                skipped = int((now - due) // self.period)
                self.stats["missed_slots"] += skipped
                self.files.event(now, k, "missed_slots", f"{skipped} slot(s), {1e3 * (now - due):.1f} ms late")
                if now - due > WATCHDOG_PERIODS * self.period:
                    self.stats["watchdog_events"] += 1
                    msg = f"watchdog: control loop {1e3 * (now - due):.1f} ms late (limit {WATCHDOG_PERIODS} periods)"
                    already = self.gate.reason if self.gate.latched else ""
                    self.gate.latch(msg)
                    detail = msg + (f"; already latched: {already}" if already else "")
                    self.files.event(now, k, "watchdog", detail)
                    self._notify(now, k, f"[slot {k}] WATCHDOG: {detail}")
                k += skipped
                if k >= n:
                    break
                due = start + k * self.period
            late = now - due
            f = self.source.read()
            n_timed = len(getattr(self.ctrl, "inference_ms", ()))
            rec = self.pipe.step(f, self.clock())
            t_cmd = self.clock()                          # the command for this slot is decided here
            self._log(k, due, late, skipped, f, rec, prev_raw, n_timed, t_cmd)
            if rec.latched and not was_latched:
                self.stats["latches"].append({"slot": k, "reason": rec.latch_reason})
                t_ev = self.clock()
                self.files.event(t_ev, k, "latch", rec.latch_reason)
                self._notify(t_ev, k, f"[slot {k}] LATCH: {rec.latch_reason} -- {LATCH_NOTE[self.mode]}")
            was_latched = rec.latched
            prev_raw = f.raw if f.raw is not None else prev_raw
            k += 1
        self.status = "completed"

    def _log(self, k, due, late, skipped, f, rec, prev_raw, n_timed=0, t_cmd=math.nan):
        row, text = frame_row(self.L, f, due, late, skipped, prev_raw)
        self.files.frames.write(row, {**text, "phase": "run"})
        srow, flag = stream_row(rec)
        self.files.stream.write(srow, {"flag": flag})
        crow = command_row(rec)                           # raises if anything shows an actuated command
        called = rec.obs is not None                      # set only where the pipeline calls the controller
        timed = getattr(self.ctrl, "inference_ms", None)
        new = (len(timed) - n_timed) if timed is not None else 0
        if timed is not None and new != int(called):      # one timing record per call, never more or fewer
            raise RuntimeError(f"controller timing records ({new}) do not match the call ({called}) at slot {k}")
        infer_s = timed[-1] / 1e3 if (called and timed is not None) else math.nan
        crow.update(called=float(called), infer=infer_s, t_cmd=t_cmd)
        self.files.commands.write(crow)
        s = self.stats
        s["slots_run"] += 1
        s["controller_calls"] += rec.obs is not None
        s["imu_valid"] += int(srow["valid"])
        s["repeated"] += int(srow["repeated"])
        s["stale"] += int(srow["stale"])
        s["retried_reads"] += f.attempts > 1
        if not srow["valid"]:
            kind = flag.split(":")[0]
            s["rejected_by_kind"][kind] = s["rejected_by_kind"].get(kind, 0) + 1
        s["max_abs_sent"] = max(s["max_abs_sent"], abs(rec.sent))
        s["actuated_nonzero"] += rec.actuated != 0.0
        s["read_ms"].append(1e3 * (f.t_end - f.t_start))
        s["late_ms"].append(1e3 * late)
        s["decision_ms"].append(1e3 * (t_cmd - due))

    def summary(self) -> dict:
        s = dict(self.stats)
        for key in ("read_ms", "late_ms"):
            v = s.pop(key)
            s[key] = {"median": float(np.median(v)), "max": float(np.max(v))} if v else None
        d = [x for x in s.pop("decision_ms") if math.isfinite(x)]
        # slot start (t_sched) to the decided command: acquisition + validation + inference + gate, before logging
        s["decision_ms"] = ({"median": float(np.median(d)), "p95": float(np.percentile(d, 95)),
                             "p99": float(np.percentile(d, 99)), "max": float(np.max(d)), "rows": len(d)}
                            if d else None)
        inf = getattr(self.ctrl, "inference_ms", [])
        # the same per-call values as the command_log infer column
        s["inference_ms"] = ({"median": float(np.median(inf)), "max": float(np.max(inf)), "calls": len(inf),
                              "p95": float(np.percentile(inf, 95)), "p99": float(np.percentile(inf, 99))}
                             if inf else None)
        s["latched_at_end"] = self.gate.latched
        return s


# ---------------------------------------------------------------- orchestration with fail-closed shutdown
def run_live(mode, seconds, out_dir, cfg, port="/dev/serial0", port_factory=None, model=None, pitch_zero=None,
             sign=1, confirm_motor_disconnected=False, clock=time.monotonic, sleep=time.sleep, input_fn=input,
             commands=None, label="live", notify=None) -> dict:
    """One motor-disabled live run. Returns the summary (also written to run_summary.json). Never raises for a run
    failure: the status says what happened. Raises before anything else only for invalid arguments or a missing
    Mode B confirmation, and FileExistsError if the output folder exists. notify: see LiveSession."""
    if mode not in MODES:
        raise ValueError("mode must be 'A' or 'B'")
    actor = None
    if mode == "B":
        if not confirm_motor_disconnected:
            raise ConfirmationMissing("Mode B needs --confirm-motor-disconnected")
        if model is None:
            raise ValueError("Mode B needs --model (the frozen seed 2 export, ppo_v2_actor_weights.npz)")
        actor = load_seed2_actor(model)
        typed = input_fn("Mode B assumes wheel speed 0. Is the motor PHYSICALLY DISCONNECTED and the wheel at rest? "
                         "Type MOTOR DISCONNECTED to continue: ")
        if typed.strip() != "MOTOR DISCONNECTED":
            raise ConfirmationMissing("Mode B was not confirmed")
    files = RunFiles(out_dir)
    L = pi_tool("bno055_diag_logger")
    U = pi_tool("bno055_uart_diag")
    prov = input_provenance(port, injected=port_factory is not None)
    port_factory = port_factory or U.open_uart
    commands = commands or (lambda: [])
    pmeta = {"synthetic": prov["synthetic"], "input_source": prov["input_source"],
             "provenance_basis": prov["provenance_basis"]}
    summary = {"label": LABEL, "run": label, "mode": mode, "mode_scope": MODES[mode], "seconds_requested": seconds,
               "status": "starting", "started_monotonic": clock(), "port": port, "baud": U.BAUD,
               "motor_output": "none: no GPIO/PWM/driver code; gate refuses motor_enabled; actuated always 0",
               "assumptions": ([f"wheel speed {MODES['B']['wheel']}; not measured"] if mode == "B" else
                               ["no wheel speed: the controller is not run"])
               + ["upright reference PROVISIONAL (bench/hand-held, not a bicycle calibration)",
                  "lean axis, sign and zero from the breadboard mapping, not verified on the bicycle"],
               "thresholds": {"stale_limit_s": cfg["imu"]["stale_periods"] / cfg["imu"]["nominal_rate_hz"],
                              "stale_status": "provisional (#89)", "watchdog_periods": WATCHDOG_PERIODS,
                              "command_limit": cfg["command"]["limit"],
                              "rate_limit_per_step": cfg["command"]["rate_limit_per_step"]},
               "known_limitation": "on a still sensor, chance repeats trip the stale rule (U4: about 2 per minute, "
                                   "A1: about 6 per minute; docs/uart_link.md); each latch ends the useful "
                                   "inference part of the run",
               "reset_policy": RESET_POLICY,
               "model": None if actor is None else {"file": str(model), "sha256": actor["sha256"], "verified": True,
                                                    "source_checkpoint_sha256": SEED2_CHECKPOINT_SHA256},
               "software": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
               "provenance": prov, "summary_schema": 2}
    files.write_summary(summary)
    sensor, session = None, None
    try:
        files.event(clock(), -1, "start", f"mode {mode}; wheel speed {MODES[mode]['wheel']}; motor output: none")
        sensor, report = startup(port, port_factory, clock, sleep)
        summary["startup"] = report
        summary["kernel_counters_start"] = U.uart_counters(sensor.dev.port)
        files.event(clock(), -1, "startup_ok", report["diagnosis"])
        source = UartProtocolSource(sensor.dev, clock, sleep, retry_overrun=True)
        files.frames = dataio.IncrementalWriter(
            files.dir / "imu_frame.csv", "imu_frame", FRAME_COLUMNS,
            {"interface": "uart", "port": port, "baud": U.BAUD, "clock": "time.monotonic()", "rate_hz_target": 100.0,
             "retry_overrun": True, "source": f"live run {label}, mode {mode}", "label": LABEL, **pmeta},
            units=FRAME_UNITS, text=("raw_hex", "error", "phase"), version="v1")
        if pitch_zero is None:
            zero, zinfo = measure_zero(source, clock, sleep, files, L, input_fn)
        else:
            zero, zinfo = float(pitch_zero), {"method": "operator-supplied value", "pitch_zero_deg": float(pitch_zero),
                                              "status": "PROVISIONAL (not the mounted bicycle upright)"}
        summary["zero"] = zinfo
        files.event(clock(), -1, "zero", f"{zero:.4f} deg ({zinfo['method']}); PROVISIONAL, not a bicycle "
                                          "calibration")
        mapping = Bno055Mapping(zero, sign)
        controller = NumpyActor(actor) if mode == "B" else NoController()
        wheel = AssumedWheelAtRest() if mode == "B" else UnavailableWheel()
        src = f"live run {label}, mode {mode} (MOTOR DISABLED)"
        files.stream = dataio.IncrementalWriter(
            files.dir / "imu_stream.csv", "imu_stream", STREAM_COLUMNS,
            {**layer_b_meta(mapping, cfg, wheel, src, False, 100.0, mode=mode, label=LABEL), **pmeta},
            units=STREAM_UNITS, text=("flag",), version="v1")
        files.commands = dataio.IncrementalWriter(
            files.dir / "command_log.csv", "command_log", COMMAND_COLUMNS,
            {**command_log_meta(mapping, cfg, controller.name, src, False), "mode": mode, "label": LABEL,
             "omega_source": wheel.label, "omega_assumed": bool(getattr(wheel, "assumed", False)),
             "sent_meaning": "what the gate would have sent; no motor output exists (actuated is always 0)",
             "called_meaning": "1 = the controller was evaluated in this slot (recorded at the call, not inferred "
                               "from the output); 0 = not evaluated",
             "infer_meaning": "measured duration of that numpy forward pass (perf_counter); not a motor or "
                              "end-to-end delay",
             "t_cmd_meaning": "monotonic time the slot's command was decided, before logging; t_cmd - t_sched = "
                              "acquisition + validation + inference + gate", **pmeta},
            units=COMMAND_UNITS, version="v1")
        session = LiveSession(mode, source, mapping, cfg, files, clock, sleep, commands, controller, L, notify=notify)
        summary["status"] = "running"
        files.write_summary(summary)
        session.run(seconds)
        summary["status"] = session.status
    except StartupFailed as exc:
        summary.update(status="startup_failed", startup=exc.report)
    except ZeroFailed as exc:
        summary.update(status="zero_failed", zero=exc.info)
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
    except Exception as exc:                              # noqa: BLE001 - every failure ends the run, recorded
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        if session is not None:
            summary["session"] = session.summary()
        if sensor is not None:
            try:
                summary["kernel_counters_end"] = U.uart_counters(sensor.dev.port)
                sensor.dev.port.close()
            except Exception as exc:                      # noqa: BLE001
                summary["close_error"] = f"{type(exc).__name__}: {exc}"
        files.event(clock(), -1, "end", summary["status"])
        files.close(status=summary["status"])
        summary["ended_monotonic"] = clock()
        summary["files"] = sorted(p.name for p in files.dir.iterdir())
        files.write_summary(summary)
    return summary
