#!/usr/bin/env python3
"""BNO055 UART diagnostic for the bench test (Raspberry Pi 4, sensor on the bench, no bicycle).

It talks to the BNO055 over its UART interface, which does not use I2C at all, and runs the same startup check and
the same 100 Hz recording as bno055_diag_logger.py (that file must be in the same folder; its checks, CSV columns
and summaries are reused unchanged, so the results can be compared with Test A and Test B).

It only reads the sensor and sets its mode. It does not import any controller code and never drives a motor.

Differences from the I2C logger, on purpose:
  * It does not use the Adafruit driver. The driver's setup reads ACC_Config, changes the range bits and writes the
    byte back, so a wrong read would be written into the sensor. This script writes only two registers:
    PAGE_ID = 0, then OPR_MODE = CONFIG and OPR_MODE = IMUPLUS. Everything else is only read.
  * One 12-byte read (0x14-0x1F: gyro and Euler angles together) per sample, on fixed 10 ms deadlines and with no
    sleep added. The Adafruit driver reads OPR_MODE before every euler or gyro value, so it needs two UART
    exchanges per value, and it waits up to 0.1 s for a reply and retries up to 3 times without reporting it.
  * Every UART reply is checked: a read must come back as 0xBB <length> <data> with the requested length. A status
    reply (0xEE <code>), a missing or short reply, a wrong header or bytes that arrive unasked are recorded as
    errors with the bytes received. Nothing is retried silently and no value is changed. Only a 0xEE 0x07 reply
    (BUS_OVER_RUN_ERROR, which carries no value) is asked again: in setup and in the startup and status checks at
    most twice, printed as a WARNING and saved; in a recording only with --retry-overrun, once, shown in the CSV
    (attempts, first_error).
  * It records the kernel's counters for the serial port (received characters, FIFO and buffer overruns) before
    and after each phase, to show whether the Pi's UART itself lost characters.
  * Before recording it also checks the system status: SYS_STATUS must be 5 (fusion running) and SYS_ERR 0.

UART settings (Bosch datasheet BST-BNO055-DS000-18 rev 1.8, section 4.7): 115200 bps, 8N1. Register write:
0xAA 0x00 <reg> <len> <data...>, reply 0xEE 0x01 on success. Register read: 0xAA 0x01 <reg> <len>, reply
0xBB <len> <data...>, or 0xEE <status> on failure.

Usage (see BNO055_TEST_UART.md):
  python3 bno055_uart_diag.py --label U --startup-only   # startup check only
  python3 bno055_uart_diag.py --label U --smoke          # 20 s check
  python3 bno055_uart_diag.py --label U --smoke --retry-overrun   # 20 s check, one recorded retry after 0xEE 0x07
  python3 bno055_uart_diag.py --label U                  # 10 min still + 2 min slow tilt
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import struct
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bno055_diag_logger as L                     # noqa: E402 - same folder, reused unchanged

PORT = "/dev/serial0"          # primary UART on GPIO14/15 (Raspberry Pi documentation, "Configure UARTs")
BAUD = 115200                  # datasheet 4.7
TIMEOUT_S = 0.1                # per reply part; the datasheet gives a 30 ms character timeout on the sensor side
START, CMD_WRITE, CMD_READ = 0xAA, 0x00, 0x01
ACK, READ_OK, WRITE_SUCCESS = 0xEE, 0xBB, 0x01
STATUS_NAMES = {0x01: "WRITE_SUCCESS", 0x02: "READ_FAIL", 0x03: "WRITE_FAIL", 0x04: "REGMAP_INVALID_ADDRESS",
                0x05: "REGMAP_WRITE_DISABLED", 0x06: "WRONG_START_BYTE", 0x07: "BUS_OVER_RUN_ERROR",
                0x08: "MAX_LENGTH_ERROR", 0x09: "MIN_LENGTH_ERROR", 0x0A: "RECEIVE_CHARACTER_TIMEOUT"}

CONFIG_MODE = 0x00
REG_PWR_MODE = 0x3E            # 0 = normal (reset value)
REG_ST_RESULT = 0x36           # bits 3:0 = MCU, GYR, MAG, ACC self-test, 1 = passed (reset 0x0F)
REG_SYS_STATUS = 0x39          # 5 = sensor fusion algorithm running
REG_SYS_ERR = 0x3A             # 0 = no error
SYS_STATUS_TEXT = {0: "system idle", 1: "system error", 2: "initializing peripherals", 3: "system initialization",
                   4: "executing selftest", 5: "sensor fusion algorithm running",
                   6: "system running without fusion algorithm"}
SYS_ERR_TEXT = {0: "no error", 1: "peripheral initialization error", 2: "system initialization error",
                3: "self test result failed", 4: "register map value out of range",
                5: "register map address out of range", 6: "register map write error",
                7: "BNO low power mode not available for selected operation mode",
                8: "accelerometer power mode not available", 9: "fusion algorithm configuration error",
                10: "sensor configuration error"}
SWITCH = {"to_config_s": 0.025, "from_config_s": 0.02}   # datasheet table 3-6: 19 ms and 7 ms, plus a margin
STATUS_ROUNDS, STATUS_INTERVAL_S = 3, 0.05

# --retry-overrun (off by default): after a 0xEE 0x07 reply to the data read, ask once more after this delay. Test U
# showed 0xEE 0x07 in bursts of 3-6 samples, about every 1.47 s, while the read time before and after a burst was up
# to about 5.5 ms; the retry checks whether a second request a moment later is answered. It is written to the CSV.
OVERRUN_STATUS = 0x07
RETRY_DELAY_S = 0.001
# Startup and status checks (always on): a 0xEE 0x07 reply to a register read is asked again at most this many times,
# and every such reply is logged and reported. Test U2 failed its startup check only because of 6 such replies.
CHECK_OVERRUN_RETRIES = 2
EXTRA_COLUMNS = ["attempts", "first_error"]       # appended after the logger's columns

# Kernel receive counters of the open port (Linux ioctl TIOCGICOUNT, include/uapi/asm-generic/ioctls.h; struct
# serial_icounter_struct, include/uapi/linux/serial.h: 20 ints, the first 11 named below). Read-only, no root.
TIOCGICOUNT = 0x545D
ICOUNT_FIELDS = ("cts", "dsr", "rng", "dcd", "rx", "tx", "frame", "overrun", "parity", "brk", "buf_overrun")
COUNTER_CHANGE_FIELDS = ("rx", "tx", "frame", "overrun", "parity", "brk", "buf_overrun")


# ---------------------------------------------------------------- UART protocol (the port is passed in)
class UartError(OSError):
    """A UART exchange that did not give a valid reply. kind is a short name used for the error counts."""
    kind = "uart_error"


class StatusReply(UartError):
    kind = "status_reply"

    def __init__(self, op, register, status):
        self.status = status
        super().__init__(f"{op} {register:#04x}: sensor replied 0xEE {status:#04x} "
                         f"{STATUS_NAMES.get(status, 'unknown status')}")


class NoReply(UartError):
    kind = "no_reply"


class BadFrame(UartError):
    kind = "bad_frame"


class BnoUart:
    """Register access over the BNO055 UART protocol. `port` needs write(bytes), read(n) -> bytes (returns fewer
    bytes on timeout, as pyserial does), reset_input_buffer() and in_waiting."""

    def __init__(self, port):
        self.port = port
        self.stray_bytes = 0         # bytes that were waiting before a command was sent (not asked for)

    def _send(self, cmd: bytes):
        waiting = self.port.in_waiting
        if waiting:
            self.stray_bytes += waiting
            self.port.reset_input_buffer()
        self.port.write(cmd)

    def _take(self, n: int, got: bytes, what: str) -> bytes:
        part = bytes(self.port.read(n))
        if len(part) < n:
            raise NoReply(f"{what}: expected {n} more byte(s), got {len(part)}; received {(got + part).hex() or '-'}")
        return part

    def read(self, register: int, size: int = 1) -> bytes:
        self._send(bytes([START, CMD_READ, register, size]))
        what = f"read {register:#04x} x{size}"
        head = self._take(2, b"", what)
        if head[0] == ACK:
            raise StatusReply("read", register, head[1])
        if head[0] != READ_OK:
            raise BadFrame(f"{what}: unexpected reply header {head.hex()}")
        if head[1] != size:
            extra = bytes(self.port.read(head[1])) if 0 < head[1] <= 128 else b""
            raise BadFrame(f"{what}: reply length {head[1]} instead of {size}; received {(head + extra).hex()}")
        return self._take(size, head, what)

    def write(self, register: int, data: bytes):
        data = bytes(data)
        self._send(bytes([START, CMD_WRITE, register, len(data)]) + data)
        what = f"write {register:#04x}"
        head = self._take(2, b"", what)
        if head[0] != ACK:
            raise BadFrame(f"{what}: unexpected reply header {head.hex()}")
        if head[1] != WRITE_SUCCESS:
            raise StatusReply("write", register, head[1])


# ---------------------------------------------------------------- setup and checks
def set_imuplus(dev, sleep):
    """CONFIG -> IMUPLUS. OPR_MODE (0x3D) exists only on page 0 (on page 1 that address is reserved, datasheet
    table 4-3), so page 0 must already be selected. `dev` needs write(register, data)."""
    dev.write(L.REG_OPR_MODE, [CONFIG_MODE])
    sleep(SWITCH["to_config_s"])
    dev.write(L.REG_OPR_MODE, [L.IMUPLUS])
    sleep(SWITCH["from_config_s"])


def _reask(call, op: str, register: int, sleep, clock, log: list, retries: int = None, delay: float = None):
    """Run call() (one register read or write). A 0xEE 0x07 (BUS_OVER_RUN_ERROR) reply carries no value and means
    the request was not done; it is asked again after `delay`, at most `retries` times, and every such reply is
    appended to `log`. Any other error, and 0xEE 0x07 on the last try, is raised (fail closed). Used only for setup
    and for the startup and status checks, never for the recording (see data_reader)."""
    retries = CHECK_OVERRUN_RETRIES if retries is None else retries
    delay = RETRY_DELAY_S if delay is None else delay
    for k in range(retries + 1):
        try:
            return call()
        except StatusReply as exc:
            if exc.status != OVERRUN_STATUS or k == retries:
                raise
            log.append({"op": op, "register": f"{register:#04x}", "try": k + 1, "t_monotonic": round(clock(), 4),
                        "error": f"{type(exc).__name__}: {exc}"})
            sleep(delay)


def overrun_retrying(read, sleep, clock, log: list, retries: int = None, delay: float = None):
    """read(register, size) that re-asks 0xEE 0x07 (see _reask). The value finally returned is checked by the caller
    exactly as before. Test U2: in all 6 cases the next request, 0.6-1.7 ms after a 0xEE 0x07, was answered with
    the correct value."""
    def read_checked(register: int, size: int = 1) -> bytes:
        return _reask(lambda: read(register, size), "read", register, sleep, clock, log, retries, delay)
    return read_checked


class Reasking:
    """BnoUart-like read/write that re-ask 0xEE 0x07 (see _reask) and log it. Writes are only PAGE_ID and OPR_MODE
    with fixed values, so writing again after a rejected write is safe; the startup check reads both back."""

    def __init__(self, dev: BnoUart, sleep, clock, log: list):
        self.dev, self.log = dev, log
        self.read = overrun_retrying(dev.read, sleep, clock, log)
        self.write = lambda register, data: _reask(lambda: dev.write(register, data), "write", register, sleep,
                                                   clock, log)


def configure(dev: BnoUart, sleep, log: list = None, clock=time.monotonic) -> list:
    """Select page 0, check the chip ID, then CONFIG -> IMUPLUS. Returns the steps done (for the report). Raises on
    any failed step, like the Adafruit driver does on a wrong chip ID.
    PAGE_ID (0x07) is at the same address on both pages, but the chip ID (0x00) and OPR_MODE (0x3D) are only on page
    0 (datasheet 4.2: page 0 is selected at power-on; on page 1, 0x00-0x06 and 0x20-0x4F are reserved). So page 0 is
    selected first: a sensor left on page 1 (for example by a program stopped during its setup) would otherwise
    read as a wrong chip ID on every attempt. The page read before the write is kept in the report.
    A 0xEE 0x07 reply is asked again (Reasking) and appended to `log`: in Test U3, 3 of 5 openings failed only
    because of such a reply during setup."""
    log = [] if log is None else log
    io = Reasking(dev, sleep, clock, log)
    steps = []
    page = io.read(L.REG_PAGE_ID)[0]
    steps.append(f"page_id before setup {page:#04x}")
    io.write(L.REG_PAGE_ID, [0x00])
    chip = io.read(L.REG_CHIP_ID)[0]
    steps.append(f"chip_id {chip:#04x}")
    if chip != L.CHIP_ID:
        raise RuntimeError(f"bad chip id ({chip:#x} != {L.CHIP_ID:#x})")
    set_imuplus(io, sleep)
    steps.append("wrote PAGE_ID 0x00, OPR_MODE 0x00, OPR_MODE 0x08")
    if log:
        steps.append(f"busy replies 0xEE 0x07 asked again during setup: {len(log)}")
    return steps


def make_sensor(dev: BnoUart, sleep, clock=time.monotonic) -> L.Sensor:
    """The Sensor used for the startup and status checks: its reads (and the one-time re-init writes) re-ask
    0xEE 0x07 and log it in s.overrun_log. Recording reads use s.dev.read directly."""
    log = []
    io = Reasking(dev, sleep, clock, log)

    def reapply():
        io.write(L.REG_PAGE_ID, [0x00])
        set_imuplus(io, sleep)
    s = L.Sensor(io.read, reapply)
    s.dev, s.overrun_log, s.setup_overrun_log = dev, log, []
    return s


def overrun_note(entries: list, where: str) -> str:
    ops = Counter(f"{e.get('op', 'read')} {e['register']}" for e in entries)
    return (f"the sensor answered 0xEE 0x07 (BUS_OVER_RUN_ERROR, no value) {len(entries)} time(s) during the {where} "
            f"({', '.join(f'{r} x{n}' for r, n in sorted(ops.items()))}); each such request was asked again, at most "
            f"{CHECK_OVERRUN_RETRIES} times, and only the value finally returned was checked")


def open_uart(port_path: str, timeout: float = TIMEOUT_S):
    try:
        import serial                               # pyserial (installed with Adafruit Blinka)
    except ImportError:
        raise SystemExit("this script needs the pyserial package: pip3 install pyserial") from None
    return serial.Serial(port_path, baudrate=BAUD, bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                         stopbits=serial.STOPBITS_ONE, timeout=timeout, write_timeout=1.0)


def opener(port_factory, sleep, settle=1.0):
    """open_fn for L.open_with_retry: open the port, configure the sensor, wait `settle` seconds."""
    def open_fn(port_path, _address):
        port = port_factory(port_path)
        try:
            dev = BnoUart(port)
            setup_log = []
            steps = configure(dev, sleep, setup_log)
        except Exception:
            try:
                port.close()
            except Exception:                         # noqa: BLE001
                pass
            raise
        sleep(settle)
        sensor = make_sensor(dev, sleep)
        sensor.steps, sensor.setup_overrun_log = steps, setup_log
        return sensor
    return open_fn


def check_status(sensor: L.Sensor, clock, sleep, rounds=STATUS_ROUNDS, interval=STATUS_INTERVAL_S) -> dict:
    """Read PWR_MODE, ST_RESULT, SYS_STATUS and SYS_ERR `rounds` times. Required for recording: SYS_STATUS 5 and
    SYS_ERR 0 in every read. PWR_MODE other than 0 or a failed self-test bit is a warning."""
    regs = (("pwr_mode", REG_PWR_MODE), ("st_result", REG_ST_RESULT), ("sys_status", REG_SYS_STATUS),
            ("sys_err", REG_SYS_ERR))
    t0, reads = clock(), []
    for r in range(1, rounds + 1):
        for name, reg in regs:
            t = clock()
            try:
                v, err = sensor.read(reg, 1)[0], ""
            except Exception as exc:                  # noqa: BLE001 - recorded, counts as a failed read
                v, err = None, f"{type(exc).__name__}: {exc}"
            reads.append({"round": r, "register": name, "t_s": round(t - t0, 4),
                          "value": "" if v is None else f"{v:#04x}", "error": err})
        if r < rounds:
            sleep(interval)
    vals = {n: [int(x["value"], 16) if x["value"] else None for x in reads if x["register"] == n] for n, _ in regs}
    problems, warnings = [], []
    if not all(v == 5 for v in vals["sys_status"]):
        problems.append("sys_status " + ", ".join("error" if v is None else
                                                   f"{v:#04x} ({SYS_STATUS_TEXT.get(v, 'unknown')})"
                                                   for v in vals["sys_status"]))
    if not all(v == 0 for v in vals["sys_err"]):
        problems.append("sys_err " + ", ".join("error" if v is None else f"{v:#04x} ({SYS_ERR_TEXT.get(v, 'unknown')})"
                                                for v in vals["sys_err"]))
    if any(v is None or v != 0 for v in vals["pwr_mode"]):
        warnings.append("pwr_mode " + ", ".join("error" if v is None else f"{v:#04x}" for v in vals["pwr_mode"]))
    if any(v is None or (v & 0x0F) != 0x0F for v in vals["st_result"]):
        warnings.append("st_result " + ", ".join("error" if v is None else f"{v:#04x}" for v in vals["st_result"])
                        + " (bits 3:0 = MCU, GYR, MAG, ACC self-test; 1 = passed)")
    return {"ok": not problems, "problems": problems, "warnings": warnings, "reads": reads}


def status_lines(st) -> list:
    head = "status check: " + ("ok (SYS_STATUS 5, SYS_ERR 0)" if st["ok"] else "NOT ok: " + "; ".join(st["problems"]))
    return [head] + [f"  WARNING: {w}" for w in st["warnings"]]


# ---------------------------------------------------------------- Raspberry Pi side (read-only environment)
BOOT_FILES = {"config": ("/boot/firmware/config.txt", "/boot/config.txt"),
              "cmdline": ("/boot/firmware/cmdline.txt", "/boot/cmdline.txt")}
CONFIG_WORDS = ("uart", "serial", "-bt", "krnbt", "core_freq", "i2c")


def config_uart_lines(paths=BOOT_FILES["config"]) -> dict:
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
            elif any(w in line.lower() for w in CONFIG_WORDS):
                lines.append(f"[{section}] {line}" + ("   (commented out)" if line.startswith("#") else ""))
        return {"config_txt": cfg, "config_lines": lines}
    return {"config_txt": "not found", "config_lines": []}


def cmdline_console(paths=BOOT_FILES["cmdline"]) -> dict:
    for p in paths:
        try:
            words = Path(p).read_text(errors="replace").split()
        except OSError:
            continue
        return {"cmdline_txt": p, "console_entries": [w for w in words if w.startswith("console=")]}
    return {"cmdline_txt": "not found", "console_entries": []}


def uart_environment(port_path: str) -> dict:
    env = L.environment(0)
    env.pop("bus_used", None)
    env.pop("config_i2c_lines", None)
    env.update(config_uart_lines())
    env.update(cmdline_console())
    env["port"] = port_path
    env["port_target"] = os.path.realpath(port_path) if os.path.exists(port_path) else "missing"
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            env.setdefault("packages", {})["pyserial"] = version("pyserial")
        except PackageNotFoundError:
            env.setdefault("packages", {})["pyserial"] = "not installed"
    except ImportError:
        pass
    return env


def uart_counters(port) -> dict:
    """The kernel's counters for the open serial port. 'rx'/'tx' count characters; 'overrun' counts hardware
    receive-FIFO overruns and 'buf_overrun' characters dropped because the kernel buffer was full. The Pi's mini UART
    (/dev/ttyS0) cannot detect framing or parity errors (Raspberry Pi documentation, "Configure UARTs"), so 'frame'
    and 'parity' stay 0 there whatever happens. Returns {"unavailable": reason} if the port does not support it."""
    try:
        import fcntl
        raw = fcntl.ioctl(port.fileno(), TIOCGICOUNT, bytes(80))
        return dict(zip(ICOUNT_FIELDS, struct.unpack("20i", raw)))
    except Exception as exc:                          # noqa: BLE001 - reported, not fatal
        return {"unavailable": f"{type(exc).__name__}: {exc}"}


def counter_change(before: dict, after: dict) -> dict:
    if "unavailable" in before or "unavailable" in after:
        return {"unavailable": after.get("unavailable") or before.get("unavailable")}
    return {k: after[k] - before[k] for k in COUNTER_CHANGE_FIELDS}


def data_reader(read, retry_overrun: bool, sleep, record: dict):
    """read_data() for L.run_phase: one 12-byte read with read(register, size) (the plain BnoUart.read). With
    retry_overrun, a 0xEE 0x07 (BUS_OVER_RUN_ERROR) reply is followed by exactly one more request after
    RETRY_DELAY_S. Any other error, and a failed second request, is raised as usual. `record` receives attempts and
    first_error for the CSV row, so no retry is hidden."""
    def read_data():
        record.update(attempts=1, first_error="")
        try:
            return read(L.REG_DATA, L.DATA_LEN)
        except StatusReply as exc:
            if not (retry_overrun and exc.status == OVERRUN_STATUS):
                raise
            record.update(attempts=2, first_error=f"{type(exc).__name__}: {exc}")
            sleep(RETRY_DELAY_S)
            return read(L.REG_DATA, L.DATA_LEN)
    return read_data


def error_kind(text: str) -> str:
    """'StatusReply: read 0x14: sensor replied 0xEE 0x07 BUS_OVER_RUN_ERROR' -> 'StatusReply 0xEE 0x07
    BUS_OVER_RUN_ERROR'; other errors -> their type name."""
    kind = text.split(":", 1)[0]
    return f"{kind} {text.split('replied ', 1)[1]}" if kind == "StatusReply" and "replied " in text else kind


def uart_phase_stats(rows) -> dict:
    """Retries, the longest run of samples without data, and the longest time between two good samples."""
    good_t = [r["t_end_s"] for r in rows if r["acq_ok"]]
    gaps = [(b - a) * 1000 for a, b in zip(good_t, good_t[1:])]
    run = longest = 0
    for r in rows:
        run = 0 if r["acq_ok"] else run + 1
        longest = max(longest, run)
    retried = [r for r in rows if r["attempts"] == 2]
    return {"retried": len(retried), "retry_recovered": sum(1 for r in retried if r["acq_ok"]),
            "longest_failed_run": longest,
            "max_gap_between_good_samples_ms": round(max(gaps), 3) if gaps else None}


def uart_stats_lines(u) -> list:
    gap = u["max_gap_between_good_samples_ms"]
    lines = [f"  UART: retried {u['retried']} (recovered {u['retry_recovered']}); longest run of failed samples "
             f"{u['longest_failed_run']}; longest gap between good samples "
             + ("-" if gap is None else f"{gap:.1f} ms")]
    ch = u["kernel_counter_change"]
    if "unavailable" in ch:
        lines.append(f"  kernel UART counters: unavailable ({ch['unavailable']})")
    else:
        lines.append("  kernel UART counters during the phase: "
                     + ", ".join(f"{k} +{ch[k]}" for k in COUNTER_CHANGE_FIELDS)
                     + " (the mini UART ttyS0 cannot detect frame or parity errors)")
    return lines


# ---------------------------------------------------------------- main
def main(argv=None, port_factory=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="test name for the file, for example U")
    ap.add_argument("--port", default=PORT, help="serial device (default /dev/serial0)")
    ap.add_argument("--smoke", action="store_true", help="20 s still check only")
    ap.add_argument("--startup-only", action="store_true", help="only run the startup and status checks")
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--retry-overrun", action="store_true",
                    help="after a 0xEE 0x07 reply to a data read, ask once more after 1 ms (recorded in the CSV)")
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    port_factory = port_factory or open_uart

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    report = Path(a.out) / f"bno055_uart_{a.label}_startup_{stamp}.json"
    head = {"script": Path(__file__).name, "interface": "uart", "label": a.label, "port": a.port, "baud": BAUD,
            "started": stamp, "check_overrun_retries": CHECK_OVERRUN_RETRIES, "retry_overrun": a.retry_overrun,
            "retry_delay_s": RETRY_DELAY_S if a.retry_overrun else None}

    def save_startup(info):
        report.write_text(json.dumps({**head, **info, "environment": uart_environment(a.port)}, indent=1,
                                     default=str))
        print(f"startup report saved: {report}")

    try:
        sensor, open_tries = L.open_with_retry(opener(port_factory, time.sleep), a.port, None, time.sleep)
    except L.OpenFailed as exc:
        save_startup({"ok": False, "open_attempts": exc.tries,
                      "diagnosis": f"could not open the sensor in {len(exc.tries)} attempts; last: {exc}"})
        raise SystemExit(f"could not open the sensor ({exc}); nothing recorded")
    for t in open_tries:
        print(f"WARNING: opening the sensor failed on try {t['attempt']} ({t['error']}); tried again")
    print("setup: " + "; ".join(sensor.steps))
    if sensor.setup_overrun_log:
        print("WARNING: " + overrun_note(sensor.setup_overrun_log, "setup"))
    check = L.verify_startup(sensor, time.monotonic, time.sleep)
    check["open_attempts"] = open_tries
    check["setup_overrun_retries"] = list(sensor.setup_overrun_log)
    check["overrun_retries"] = list(sensor.overrun_log)
    if check["overrun_retries"]:
        check["warnings"].append(overrun_note(check["overrun_retries"], "startup check"))
        check["diagnosis"] += " (busy replies 0xEE 0x07 were asked again, see warnings)"
    print("\n".join(L.startup_lines(check)))
    n_before = len(sensor.overrun_log)
    status = check_status(sensor, time.monotonic, time.sleep)
    status["overrun_retries"] = sensor.overrun_log[n_before:]
    if status["overrun_retries"]:
        status["warnings"].append(overrun_note(status["overrun_retries"], "status check"))
    print("\n".join(status_lines(status)))
    ok = check["ok"] and status["ok"]
    diagnosis = check["diagnosis"] + ("" if status["ok"] else "; status NOT ok: " + "; ".join(status["problems"]))
    if not ok or a.startup_only:
        save_startup({"ok": ok, "diagnosis": diagnosis, "setup_steps": sensor.steps, "startup_check": check,
                      "status_check": status, "open_attempts": open_tries, "stray_bytes": sensor.dev.stray_bytes,
                      "kernel_counters": uart_counters(sensor.dev.port)})
        if not ok:
            raise SystemExit("startup could not be verified; nothing recorded")
        return

    base = Path(a.out) / f"bno055_uart_{a.label}_{'smoke_' if a.smoke else ''}{stamp}"
    meta = {**head, "rate_hz_target": a.rate, "synthetic": False, "clock": "time.monotonic()",
            "setup_steps": sensor.steps, "startup_check": check, "status_check": status,
            "environment": uart_environment(a.port), "targets_proposed": L.TARGETS,
            "note": "Columns: those of bno055_diag_logger.py, then attempts (2 = one retry after 0xEE 0x07, only "
                    "with --retry-overrun) and first_error (the reply that was retried). acq_ok = 1 means a "
                    "complete, well-formed UART reply (0xBB, right length) was received; it does not mean the "
                    "values are correct. t_end_s is when the data became available to the program (after a retry, "
                    "if any), not when the sensor measured it.",
            "kernel_counters_at_start": uart_counters(sensor.dev.port),
            "phases": [], "error_kinds": {}, "stray_bytes": 0, "completed": False, "stopped": ""}
    phases = L.SMOKE_PHASES if a.smoke else L.DEFAULT_PHASES
    t0 = time.monotonic()
    seq, state, flags, kinds = 0, {"prev_raw": None, "last_cal": -math.inf}, L.AnomalyFlags(), Counter()
    record = {"attempts": 1, "first_error": ""}
    read_data = data_reader(sensor.dev.read, a.retry_overrun, time.sleep, record)
    try:
        with open(str(base) + ".csv", "x", newline="") as fh:
            w = csv.DictWriter(fh, L.COLUMNS + EXTRA_COLUMNS)
            w.writeheader()
            last_flush = [time.monotonic()]
            phase_rows = []

            def write(row):
                row.update(record)
                if row["error"]:
                    kinds[error_kind(row["error"])] += 1
                if row["first_error"]:
                    kinds["retried after " + error_kind(row["first_error"])] += 1
                if row["cal_error"]:
                    kinds["cal " + error_kind(row["cal_error"])] += 1
                w.writerow(row)
                phase_rows.append(row)
                if time.monotonic() - last_flush[0] > 1.0:
                    fh.flush()
                    last_flush[0] = time.monotonic()
            for name, seconds, instruction in phases:
                input(f"\n{name} ({seconds:.0f} s): {instruction}\nPress Enter to start. ")
                phase_rows.clear()
                before = uart_counters(sensor.dev.port)
                s, seq = L.run_phase(name, seconds, read_data, lambda: sensor.dev.read(L.REG_CALIB_STAT)[0],
                                     write, time.monotonic, time.sleep, t0, seq, 1.0 / a.rate, 1.0, flags, state)
                after = uart_counters(sensor.dev.port)
                fh.flush()
                s["uart"] = {**uart_phase_stats(phase_rows), "kernel_counters_before": before,
                             "kernel_counters_after": after, "kernel_counter_change": counter_change(before, after)}
                meta["phases"].append(s)
                print("\n".join(line.replace("I2C errors", "UART read errors") for line in L.summary_lines(s)))
                print("\n".join(uart_stats_lines(s["uart"])))
            meta["completed"] = True
    except KeyboardInterrupt:
        meta["stopped"] = "stopped by the user (Ctrl+C)"
        print("\nstopped by the user; the data so far is saved")
    except Exception as exc:                          # noqa: BLE001 - keep the metadata, then show the error
        meta["stopped"] = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        meta["error_kinds"] = dict(kinds)
        meta["stray_bytes"] = sensor.dev.stray_bytes
        Path(str(base) + ".csv.meta.json").write_text(json.dumps(meta, indent=1, default=str))
        if kinds:
            print("error types: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
        print(f"\nsaved {base}.csv and {base}.csv.meta.json")


if __name__ == "__main__":
    main()
