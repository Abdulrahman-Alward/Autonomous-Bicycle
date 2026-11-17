#!/usr/bin/env python3
"""BNO055 diagnostic logger for the I2C A/B bench test (Raspberry Pi 4, sensor on the bench, no bicycle).

It reads the gyro and Euler registers (0x14-0x1F) in ONE 12-byte transaction on a fixed 100 Hz schedule, reads the
calibration status about once per second in a separate transaction, and saves every sample with its timing, the
12 raw bytes, the decoded values and simple anomaly flags. Flagged readings are kept exactly as received.

It only reads the sensor. It does not import any controller code and never drives a motor.

Columns (one row per scheduled sample):
  phase, seq           phase name and sample number (counts every attempt, also failed ones)
  t_sched_s            when the sample was scheduled (time.monotonic, seconds from the start of the recording)
  t_start_s, t_end_s   when the 12-byte read started and finished. t_end_s is when the data became available to
                       the program. Neither is the moment the sensor produced the values: that is not visible
                       over I2C.
  read_ms              t_end_s - t_start_s
  late_ms              how late the read started compared with its schedule
  skipped              schedule slots skipped after this sample because the loop fell behind
  acq_ok               1 = the I2C read completed without an exception. It does NOT mean the values are correct.
  error                exception type and message when acq_ok = 0
  raw_hex              the 12 bytes exactly as received (gyro X/Y/Z, heading, roll, pitch; little-endian int16)
  gyro_*_dps, heading_deg, roll_deg, pitch_deg   decoded values (raw / 16)
  suspect, flags       1 and the reasons when a reading looks implausible (outside the sensor range, or a jump that
                       a flip of bit 7 or bit 15 would undo). Indicators only; the offline check
                       (hwprep.py imu-bench) looks at both neighbours and is the one to use for results.
  same_as_prev         1 = the 12 bytes are identical to the previous successful read
  cal_read, cal_ms, cal_error, cal_sys, cal_gyro, cal_accel, cal_mag   calibration status (about once per second)

Before recording, it reads the startup registers (chip ID, page, operating mode, units) 5 times per attempt with
timestamps and records only if one complete attempt is all as expected (see verify_startup). The result is saved in
the metadata, or in a separate startup report when the check fails or with --startup-only.

Usage (see BNO055_TEST_A.md):
  python3 bno055_diag_logger.py --bus 1 --label A --startup-only   # startup check only
  python3 bno055_diag_logger.py --bus 1 --label A --smoke          # 20 s check
  python3 bno055_diag_logger.py --bus 1 --label A                  # 10 min still + 2 min slow tilt
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- BNO055 registers (Bosch datasheet BST-BNO055-DS000-12,
# revision 1.2: register map section 4.3, rotation-angle table page 31, operating-mode switching table 3-6)
ADDRESS = 0x28                 # Adafruit breakout default (the datasheet lists 0x29 as default, 0x28 as alternative)
REG_CHIP_ID, CHIP_ID = 0x00, 0xA0
REG_PAGE_ID = 0x07
REG_DATA = 0x14                # GYR_DATA_X_LSB; 0x14-0x19 gyro X/Y/Z, 0x1A-0x1F heading, roll, pitch (section 4.3)
DATA_LEN = 12
REG_CALIB_STAT = 0x35          # SYS <7:6>, GYR <5:4>, ACC <3:2>, MAG <1:0> (section 4.3.54)
REG_UNIT_SEL, UNIT_SEL_EXPECTED = 0x3B, 0x80   # dps, degrees, Android orientation - same as Yousef's recordings
REG_OPR_MODE, IMUPLUS = 0x3D, 0x08             # IMU fusion mode (OPR_MODE xxxx1000b); fusion output rate 100 Hz
LSB_PER_UNIT = 16.0            # 1 dps = 16 LSB and 1 degree = 16 LSB (datasheet unit tables, section 3.6)

CHANNELS = ("gyro_x_dps", "gyro_y_dps", "gyro_z_dps", "heading_deg", "roll_deg", "pitch_deg")
# values outside these cannot be real readings: the largest gyro range is +-2000 dps, and the Euler ranges are from
# the rotation-angle table (page 31)
LIMITS = {"gyro_x_dps": (-2000.0, 2000.0), "gyro_y_dps": (-2000.0, 2000.0), "gyro_z_dps": (-2000.0, 2000.0),
          "heading_deg": (0.0, 360.0), "roll_deg": (-90.0, 90.0), "pitch_deg": (-180.0, 180.0)}
BIT_MASKS = {0x0080: "bit7", 0x8000: "bit15", 0x8080: "bit7+15"}
FLAG_TOL = 1.0                 # deg or dps

COLUMNS = ["phase", "seq", "t_sched_s", "t_start_s", "t_end_s", "read_ms", "late_ms", "skipped", "acq_ok", "error",
           "raw_hex", *CHANNELS, "suspect", "flags", "same_as_prev",
           "cal_read", "cal_ms", "cal_error", "cal_sys", "cal_gyro", "cal_accel", "cal_mag"]

DEFAULT_PHASES = [("stationary", 600.0, "Keep the board flat and completely still."),
                  ("slow_tilt", 120.0, "Tilt slowly left and right (a few seconds per tilt), then back to flat.")]
SMOKE_PHASES = [("smoke", 20.0, "Keep the board flat and still.")]

# proposed targets for the A/B comparison - not proof of reliability, and not approved for any control use
TARGETS = {"min_rate_hz": 99.0, "max_interval_ms": 20.0, "p99_interval_ms": 12.0, "max_late_share": 0.01,
           "p99_read_ms": 8.0, "acq_errors": 0, "suspect_samples": 0, "skipped_slots": 0}


# ---------------------------------------------------------------- decoding and checks (no hardware needed)
def decode(raw: bytes) -> list:
    """12 bytes -> six values in dps / degrees (signed little-endian int16, 16 LSB per unit)."""
    if len(raw) != DATA_LEN:
        raise ValueError(f"expected {DATA_LEN} bytes, got {len(raw)}")
    return [v / LSB_PER_UNIT for v in struct.unpack("<6h", bytes(raw))]


def calib_fields(byte: int) -> tuple:
    """CALIB_STAT -> (sys, gyro, accel, mag), each 0..3 (3 = fully calibrated)."""
    return (byte >> 6) & 3, (byte >> 4) & 3, (byte >> 2) & 3, byte & 3


def _flip(value: float, mask: int) -> float:
    r = (int(round(value * LSB_PER_UNIT)) & 0xFFFF) ^ mask
    return (r - 0x10000 if r & 0x8000 else r) / LSB_PER_UNIT


def _dist(a: float, b: float, angle: bool) -> float:
    d = a - b
    return abs((d + 180.0) % 360.0 - 180.0) if angle else abs(d)


class AnomalyFlags:
    """Simple causal indicators per sample. A bit-pattern flag needs the two previous clean readings of that channel
    to agree (a quiet signal); a change that the next reading confirms is treated as a real change. This misses
    errors during fast motion and can flag a real one-sample 8-unit change; the offline check is the reference."""

    def __init__(self):
        self.clean = {c: [] for c in CHANNELS}    # last two unflagged values per channel
        self.prev = {c: None for c in CHANNELS}   # previous value, flagged or not

    def check(self, values: list) -> list:
        flags = []
        for c, v in zip(CHANNELS, values):
            lo, hi = LIMITS[c]
            angle = c.endswith("_deg")
            bad = False
            if not lo <= v <= hi:
                flags.append(f"{c}:out_of_range")
                bad = True
            else:
                hist = self.clean[c]
                quiet = len(hist) == 2 and _dist(hist[0], hist[1], angle) <= FLAG_TOL
                confirmed = self.prev[c] is not None and _dist(v, self.prev[c], angle) <= FLAG_TOL
                if quiet and not confirmed and _dist(v, hist[1], angle) > FLAG_TOL:
                    m = next((m for m in BIT_MASKS if _dist(_flip(v, m), hist[1], angle) <= FLAG_TOL), None)
                    if m:
                        flags.append(f"{c}:{BIT_MASKS[m]}_pattern")
                        bad = True
            if not bad:
                self.clean[c] = (self.clean[c] + [v])[-2:]
            self.prev[c] = v
        return flags


# ---------------------------------------------------------------- acquisition loop (hardware passed in as functions)
def run_phase(phase, seconds, read_data, read_cal, writer, clock, sleep, t0, seq0=0, period=0.01, cal_every=1.0,
              flags=None, state=None):
    """Read samples on fixed monotonic deadlines for `seconds`. read_data() -> 12 bytes, read_cal() -> int; both
    may raise. Writes one CSV row per attempt and returns the phase statistics."""
    flags = flags or AnomalyFlags()
    state = state if state is not None else {"prev_raw": None, "last_cal": -math.inf}
    rows = []
    start = clock()
    k, seq = 0, seq0
    while True:
        sched = start + k * period
        now = clock()
        if now < sched:
            sleep(sched - now)
        t_start = clock()
        if t_start - start >= seconds:
            break
        raw, values, err, row_flags, same = b"", [""] * 6, "", [], ""
        try:
            raw = bytes(read_data())
            values = decode(raw)
        except Exception as exc:                  # noqa: BLE001 - any failure is recorded, not hidden
            err = f"{type(exc).__name__}: {exc}"
        t_end = clock()
        ok = not err
        if ok:
            row_flags = flags.check(values)
            same = int(raw == state["prev_raw"])
            state["prev_raw"] = raw
        cal = {"cal_read": 0, "cal_ms": "", "cal_error": "", "cal_sys": "", "cal_gyro": "", "cal_accel": "",
               "cal_mag": ""}
        if t_end - state["last_cal"] >= cal_every:
            state["last_cal"] = t_end
            c0 = clock()
            try:
                cs = calib_fields(int(read_cal()))
                cal.update(cal_sys=cs[0], cal_gyro=cs[1], cal_accel=cs[2], cal_mag=cs[3])
            except Exception as exc:              # noqa: BLE001
                cal["cal_error"] = f"{type(exc).__name__}: {exc}"
            cal.update(cal_read=1, cal_ms=round((clock() - c0) * 1000, 3))
        k += 1
        skipped = 0
        behind = clock() - (start + k * period)
        if behind > period:                      # fell behind by more than a whole period: skip to the next slot
            skipped = int(behind // period)
            k += skipped
        row = {"phase": phase, "seq": seq, "t_sched_s": round(sched - t0, 6), "t_start_s": round(t_start - t0, 6),
               "t_end_s": round(t_end - t0, 6), "read_ms": round((t_end - t_start) * 1000, 3),
               "late_ms": round((t_start - sched) * 1000, 3), "skipped": skipped, "acq_ok": int(ok), "error": err,
               "raw_hex": raw.hex(), **dict(zip(CHANNELS, values)), "suspect": int(bool(row_flags)) if ok else "",
               "flags": ";".join(row_flags), "same_as_prev": same, **cal}
        writer(row)
        rows.append(row)
        seq += 1
    return summarize(phase, rows), seq


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else math.nan


def summarize(phase, rows) -> dict:
    ok = [r for r in rows if r["acq_ok"]]
    t = [r["t_start_s"] for r in rows]
    iv = [(b - a) * 1000 for a, b in zip(t, t[1:])]
    dur = (t[-1] - t[0]) if len(t) > 1 else 0.0
    moving_same = sum(1 for a, b in zip(ok, ok[1:]) if b["same_as_prev"] == 1
                      and max(abs(b[c]) for c in CHANNELS[:3]) > 2.0)
    s = {"phase": phase, "samples": len(rows), "acq_errors": len(rows) - len(ok),
         "suspect_samples": sum(1 for r in ok if r["suspect"]),
         "flags": sorted({f for r in ok for f in r["flags"].split(";") if f}),
         "rate_hz": (len(rows) - 1) / dur if dur > 0 else math.nan,
         "interval_ms": {"median": _pct(iv, 0.5), "p99": _pct(iv, 0.99), "max": max(iv) if iv else math.nan},
         "late_share": sum(1 for r in rows if r["late_ms"] > 2.0) / len(rows) if rows else math.nan,
         "skipped_slots": sum(r["skipped"] for r in rows),
         "read_ms": {"median": _pct([r["read_ms"] for r in rows], 0.5), "p99": _pct([r["read_ms"] for r in rows], 0.99),
                     "max": max((r["read_ms"] for r in rows), default=math.nan)},
         "same_as_prev": sum(1 for r in ok if r["same_as_prev"] == 1), "same_as_prev_while_moving": moving_same,
         "cal_reads": sum(r["cal_read"] for r in rows), "cal_errors": sum(1 for r in rows if r["cal_error"])}
    s["targets"] = check_targets(s)
    return s


def check_targets(s) -> dict:
    """Compare a phase summary with the PROPOSED targets (a smoke test is too short to judge the error targets)."""
    T = TARGETS
    return {"rate": s["rate_hz"] >= T["min_rate_hz"],
            "max_interval": s["interval_ms"]["max"] <= T["max_interval_ms"],
            "p99_interval": s["interval_ms"]["p99"] <= T["p99_interval_ms"],
            "late_starts": s["late_share"] <= T["max_late_share"],
            "read_time": s["read_ms"]["p99"] <= T["p99_read_ms"],
            "acq_errors": s["acq_errors"] <= T["acq_errors"],
            "suspect": s["suspect_samples"] <= T["suspect_samples"],
            "skipped": s["skipped_slots"] <= T["skipped_slots"]}


def summary_lines(s) -> list:
    tg = s["targets"]
    met = lambda k: "ok" if tg[k] else "NOT met"     # noqa: E731
    return [f"{s['phase']}: {s['samples']} samples, {s['rate_hz']:.1f} Hz [{met('rate')}]",
            f"  intervals median {s['interval_ms']['median']:.2f} ms, p99 {s['interval_ms']['p99']:.2f} ms "
            f"[{met('p99_interval')}], max {s['interval_ms']['max']:.2f} ms [{met('max_interval')}]; "
            f"late starts {100 * s['late_share']:.1f}% [{met('late_starts')}]; skipped slots {s['skipped_slots']}",
            f"  read time median {s['read_ms']['median']:.2f} ms, p99 {s['read_ms']['p99']:.2f} ms [{met('read_time')}], "
            f"max {s['read_ms']['max']:.2f} ms",
            f"  I2C errors {s['acq_errors']} [{met('acq_errors')}]; suspect samples {s['suspect_samples']} "
            f"[{met('suspect')}] {s['flags'][:6]}",
            f"  identical to previous read: {s['same_as_prev']} (while moving: {s['same_as_prev_while_moving']}); "
            f"calibration reads {s['cal_reads']}, errors {s['cal_errors']}",
            "  (targets are proposals for this bench test only)"]


# ---------------------------------------------------------------- Raspberry Pi side (not used by the unit tests)
class Sensor:
    """read(register, size) -> bytes, and reapply(): select page 0 and set IMUPLUS mode again."""

    def __init__(self, read, reapply):
        self.read, self.reapply = read, reapply


def open_sensor(bus_number: int, address: int) -> Sensor:
    """Open the I2C bus and put the BNO055 in IMUPLUS mode with the Adafruit driver (as in Yousef's logger). The
    driver's init resets the sensor, selects page 0 and sets NDOF mode; its mode setter writes CONFIG, waits 20 ms,
    writes the new mode and waits 10 ms, without checking the result. That is why verify_startup() checks it.
    Bus 1 can use board.I2C(); any bus works with adafruit-extended-bus."""
    import adafruit_bno055
    from adafruit_bus_device.i2c_device import I2CDevice
    try:
        from adafruit_extended_bus import ExtendedI2C
        i2c = ExtendedI2C(bus_number)
    except ImportError:
        if bus_number != 1:
            raise SystemExit("bus %d needs the adafruit-extended-bus package: pip3 install adafruit-extended-bus"
                             % bus_number)
        import board
        i2c = board.I2C()
    sensor = adafruit_bno055.BNO055_I2C(i2c, address=address)
    sensor.mode = adafruit_bno055.IMUPLUS_MODE
    time.sleep(1.0)
    device = I2CDevice(i2c, address)

    def read(register: int, size: int = 1) -> bytes:
        buf = bytearray(size)
        with device as dev:
            dev.write_then_readinto(bytes([register]), buf)
        return bytes(buf)

    def reapply():
        with device as dev:
            dev.write(bytes([REG_PAGE_ID, 0x00]))          # page 0 (PAGE_ID can be written in any mode)
        sensor.mode = adafruit_bno055.IMUPLUS_MODE         # driver: CONFIG, 20 ms, IMUPLUS, 10 ms
    return Sensor(read, reapply)


# Expected startup registers (raw bytes). OPR_MODE bits 7:4 are reserved; the full byte is checked so that a
# corrupted top bit cannot be hidden by masking. UNIT_SEL 0x80 is also the reset default (register map 4.2.1), so it
# confirms the orientation format, not that the sensor was configured.
STARTUP_REGISTERS = (("chip_id", REG_CHIP_ID, CHIP_ID), ("page_id", REG_PAGE_ID, 0x00),
                     ("opr_mode", REG_OPR_MODE, IMUPLUS), ("unit_sel", REG_UNIT_SEL, UNIT_SEL_EXPECTED))
STARTUP = {"rounds": 5, "interval_s": 0.05, "attempts": 3, "settle_s": 1.0}


OPEN = {"attempts": 3, "wait_s": 1.0}


class OpenFailed(Exception):
    def __init__(self, tries):
        super().__init__(tries[-1]["error"] if tries else "no attempt")
        self.tries = tries


def open_with_retry(open_fn, bus, address, sleep, attempts=None, wait=None):
    """Open the sensor, trying again (up to `attempts` times) if the driver's setup fails. The Adafruit driver reads
    the chip ID once and raises on any mismatch, so one bad read would otherwise end the run before verify_startup()
    can look. Every failed try is returned for the report. The full startup verification still has to pass."""
    attempts = attempts or OPEN["attempts"]
    wait = OPEN["wait_s"] if wait is None else wait
    tries = []
    for k in range(1, attempts + 1):
        try:
            return open_fn(bus, address), tries
        except (OSError, RuntimeError, ValueError) as exc:
            tries.append({"attempt": k, "error": f"{type(exc).__name__}: {exc}"})
            if k < attempts:
                sleep(wait)
    raise OpenFailed(tries)


def startup_check(read) -> dict:
    """One round: read the four startup registers once (raw bytes, no masking)."""
    got = {name: read(reg)[0] for name, reg, _ in STARTUP_REGISTERS}
    bad = {n: (f"{got[n]:#04x}", f"{want:#04x}") for n, _, want in STARTUP_REGISTERS if got[n] != want}
    return {"registers": {k: f"{v:#04x}" for k, v in got.items()}, "ok": not bad, "mismatch": bad}


def _classify(values, expected) -> str:
    """'ok', 'persistent 0x..' (the same wrong value in every read), 'no successful reads' or 'inconsistent'."""
    good = [v for v in values if v is not None]
    if not good:
        return "no successful reads"
    if len(good) == len(values) and all(v == expected for v in good):
        return "ok"
    if len(good) == len(values) and len(set(good)) == 1:
        return f"persistent {good[0]:#04x}"
    return "inconsistent"


def _hint(value, expected) -> str:
    x = value ^ expected
    return {0x80: "differs from the expected value only in bit 7"}.get(x, "")


def verify_startup(sensor: Sensor, clock, sleep, rounds=None, interval=None, attempts=None, settle=None) -> dict:
    """Read the startup registers `rounds` times per attempt, with timestamps. An attempt passes only when EVERY read
    is as expected. A failed attempt is followed by another attempt (re-reading only), up to `attempts` in total.
    Only when page_id or opr_mode reads the same wrong value in every read of an attempt (and the chip ID is right)
    are page 0 and IMUPLUS applied again, at most once. Nothing is corrected silently: every read, every action and
    the result are returned for the report. If no attempt passes, the caller must not record."""
    rounds = rounds or STARTUP["rounds"]
    interval = STARTUP["interval_s"] if interval is None else interval
    attempts = attempts or STARTUP["attempts"]
    settle = STARTUP["settle_s"] if settle is None else settle
    t0 = clock()
    out = {"attempts": [], "reinit_done": False, "ok": False, "warnings": []}
    for a in range(1, attempts + 1):
        reads, by_reg = [], {n: [] for n, _, _ in STARTUP_REGISTERS}
        for r in range(1, rounds + 1):
            for name, reg, want in STARTUP_REGISTERS:
                t = clock()
                try:
                    v, err = read_byte(sensor, reg), ""
                except Exception as exc:              # noqa: BLE001 - record the failure, it counts as a bad read
                    v, err = None, f"{type(exc).__name__}: {exc}"
                by_reg[name].append(v)
                reads.append({"attempt": a, "round": r, "register": name, "t_s": round(t - t0, 4),
                              "value": "" if v is None else f"{v:#04x}", "expected": f"{want:#04x}",
                              "error": err, "hint": "" if v is None or v == want else _hint(v, want)})
            if r < rounds:
                sleep(interval)
        result = {n: _classify(by_reg[n], want) for n, _, want in STARTUP_REGISTERS}
        att = {"attempt": a, "result": result, "ok": all(c == "ok" for c in result.values()), "reads": reads,
               "action": ""}
        out["attempts"].append(att)
        if att["ok"]:
            out["ok"] = True
            break
        fixable = [n for n in ("page_id", "opr_mode") if result[n].startswith("persistent")]
        if fixable and result["chip_id"] == "ok" and not out["reinit_done"] and a < attempts:
            out["reinit_done"] = True
            att["action"] = f"{', '.join(fixable)} wrong in every read: selected page 0 and set IMUPLUS mode again (once)"
            try:
                sensor.reapply()
            except Exception as exc:                  # noqa: BLE001 - the next attempt will show the result
                att["action"] += f"; the write failed: {type(exc).__name__}: {exc}"
            sleep(settle)
    first = out["attempts"][0]["result"]
    if out["ok"] and len(out["attempts"]) > 1:
        out["warnings"].append(f"verified only on attempt {len(out['attempts'])}; attempt 1 gave {first}")
    if out["reinit_done"]:
        out["warnings"].append("the IMUPLUS mode/page setting did not hold after the driver set it; it was applied "
                               "again once" + (" and then verified" if out["ok"] else ", without success"))
    out["diagnosis"] = ("verified: every startup read was as expected" if out["ok"] and not out["warnings"] else
                        "verified after a retry (see warnings)" if out["ok"] else
                        "NOT verified: " + "; ".join(f"{n} {c}" for n, c in out["attempts"][-1]["result"].items()
                                                     if c != "ok"))
    out["registers"] = out["attempts"][-1]["reads"][-len(STARTUP_REGISTERS):]
    return out


def read_byte(sensor: Sensor, register: int) -> int:
    return sensor.read(register, 1)[0]


def startup_lines(v) -> list:
    L = [f"startup check: {v['diagnosis']}"]
    for att in v["attempts"]:
        L.append(f"  attempt {att['attempt']}: " + ", ".join(f"{n} {c}" for n, c in att["result"].items()))
        odd = [r for r in att["reads"] if r["error"] or r["value"] != r["expected"]]
        for r in odd[:12]:
            L.append(f"    t={r['t_s']:.3f} s round {r['round']} {r['register']} = {r['value'] or r['error']}"
                     f" (expected {r['expected']}){' - ' + r['hint'] if r['hint'] else ''}")
        if len(odd) > 12:
            L.append(f"    ... {len(odd) - 12} more in the startup report")
        if att["action"]:
            L.append(f"  action: {att['action']}")
    L += [f"  WARNING: {w}" for w in v["warnings"]]
    return L


CONFIG_PATHS = ("/boot/firmware/config.txt", "/boot/config.txt")    # current Raspberry Pi OS first, then older


def config_i2c_lines(paths=CONFIG_PATHS) -> dict:
    """I2C lines of the first readable config.txt, with the [section] each line is in (a line under [cm4] or [pi5]
    does not apply to a Pi 4). Commented-out lines are kept and marked, so a disabled setting is visible too."""
    for cfg in paths:
        try:
            text = Path(cfg).read_text(errors="replace")
        except OSError:
            continue
        section, lines = "all", []
        for raw in text.splitlines():
            line = raw.strip()
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
            elif "i2c" in line.lower():
                lines.append(f"[{section}] {line}" + ("   (commented out)" if line.startswith("#") else ""))
        return {"config_txt": cfg, "config_i2c_lines": lines}
    return {"config_txt": "not found", "config_i2c_lines": []}


def environment(bus_number: int) -> dict:
    """Best-effort, read-only description of the Pi setup for the report."""
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "kernel": platform.release()}
    for path, key in (("/proc/device-tree/model", "model"), ("/etc/os-release", "os_release")):
        try:
            text = Path(path).read_text(errors="replace").strip("\x00\n")
            env[key] = text if key == "model" else next((l.split("=", 1)[1].strip('"') for l in text.splitlines()
                                                          if l.startswith("PRETTY_NAME=")), "")
        except OSError:
            env[key] = "unknown"
    env.update(config_i2c_lines(CONFIG_PATHS))
    adapters = {}
    for d in sorted(Path("/sys/bus/i2c/devices").glob("i2c-*")):
        try:
            name = (d / "name").read_text().strip()
        except OSError:
            name = "?"
        node = os.path.realpath(d / "of_node") if (d / "of_node").exists() else ""
        adapters[d.name] = {"name": name, "of_node": node}
    env["i2c_adapters"] = adapters
    env["bus_used"] = bus_number
    try:
        from importlib.metadata import PackageNotFoundError, version
        pk = {}
        for p in ("adafruit-blinka", "adafruit-circuitpython-bno055", "adafruit-circuitpython-busdevice",
                  "adafruit-extended-bus"):
            try:
                pk[p] = version(p)
            except PackageNotFoundError:
                pk[p] = "not installed"
        env["packages"] = pk
    except ImportError:
        pass
    return env


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bus", type=int, required=True, help="I2C bus number N of /dev/i2c-N (Test A: 1)")
    ap.add_argument("--label", required=True, help="test name for the file, for example A or B")
    ap.add_argument("--address", type=lambda s: int(s, 0), default=ADDRESS)
    ap.add_argument("--smoke", action="store_true", help="20 s still check only")
    ap.add_argument("--startup-only", action="store_true", help="only check the startup registers and save the report")
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    report = Path(a.out) / f"bno055_diag_{a.label}_startup_{stamp}.json"

    def save_startup(info):
        report.write_text(json.dumps({"script": Path(__file__).name, "label": a.label, "bus": a.bus,
                                      "address": f"{a.address:#04x}", "started": stamp, **info,
                                      "environment": environment(a.bus)}, indent=1, default=str))
        print(f"startup report saved: {report}")
    try:
        sensor, open_tries = open_with_retry(open_sensor, a.bus, a.address, time.sleep)
    except OpenFailed as exc:
        save_startup({"ok": False, "open_attempts": exc.tries,
                      "diagnosis": f"could not open the sensor in {len(exc.tries)} attempts; last: {exc}"})
        raise SystemExit(f"could not open the sensor ({exc}); nothing recorded")
    for t in open_tries:
        print(f"WARNING: opening the sensor failed on try {t['attempt']} ({t['error']}); tried again")
    check = verify_startup(sensor, time.monotonic, time.sleep)
    check["open_attempts"] = open_tries
    print("\n".join(startup_lines(check)))
    if not check["ok"] or a.startup_only:
        save_startup({"startup_check": check, "ok": check["ok"], "diagnosis": check["diagnosis"],
                      "open_attempts": open_tries})
        if not check["ok"]:
            raise SystemExit("startup configuration could not be verified consistently; nothing recorded")
        return
    base = Path(a.out) / f"bno055_diag_{a.label}_{'smoke_' if a.smoke else ''}{stamp}"
    meta = {"script": Path(__file__).name, "label": a.label, "bus": a.bus, "address": f"{a.address:#04x}",
            "rate_hz_target": a.rate, "started": stamp, "synthetic": False, "clock": "time.monotonic()",
            "startup_check": check, "environment": environment(a.bus), "targets_proposed": TARGETS,
            "note": "acq_ok = 1 only means the I2C read completed. t_end_s is when the data became available "
                    "to the program, not when the sensor measured it.", "phases": [], "completed": False,
            "stopped": ""}
    phases = SMOKE_PHASES if a.smoke else DEFAULT_PHASES
    t0 = time.monotonic()
    seq, state, flags = 0, {"prev_raw": None, "last_cal": -math.inf}, AnomalyFlags()
    try:
        with open(str(base) + ".csv", "x", newline="") as fh:
            w = csv.DictWriter(fh, COLUMNS)
            w.writeheader()
            last_flush = [time.monotonic()]

            def write(row):
                w.writerow(row)
                if time.monotonic() - last_flush[0] > 1.0:
                    fh.flush()
                    last_flush[0] = time.monotonic()
            for name, seconds, instruction in phases:
                input(f"\n{name} ({seconds:.0f} s): {instruction}\nPress Enter to start. ")
                s, seq = run_phase(name, seconds, lambda: sensor.read(REG_DATA, DATA_LEN),
                                   lambda: sensor.read(REG_CALIB_STAT)[0],
                                   write, time.monotonic, time.sleep, t0, seq, 1.0 / a.rate, 1.0, flags, state)
                fh.flush()
                meta["phases"].append(s)
                print("\n".join(summary_lines(s)))
            meta["completed"] = True
    except KeyboardInterrupt:
        meta["stopped"] = "stopped by the user (Ctrl+C)"
        print("\nstopped by the user; the data so far is saved")
    except Exception as exc:                      # noqa: BLE001 - keep the metadata, then show the error
        meta["stopped"] = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:                                      # the metadata is written whatever happened
        Path(str(base) + ".csv.meta.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"\nsaved {base}.csv and {base}.csv.meta.json")


if __name__ == "__main__":
    main()
