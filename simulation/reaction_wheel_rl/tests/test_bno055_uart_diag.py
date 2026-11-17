"""Tests for pi_tools/bno055_uart_diag.py with a MOCKED serial port that answers in the BNO055 UART protocol
(datasheet section 4.7). No Raspberry Pi, no serial port and no BNO055 are used, so these tests say nothing about
the real UART error rate or timing; they only check the script's protocol handling, checks and file output."""
import csv
import importlib.util
import json
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "pi_tools" / "bno055_uart_diag.py"
_spec = importlib.util.spec_from_file_location("bno055_uart_diag", SRC)
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)
L = U.L

TRUE_VALUES = [0.0625, 0.0, -0.0625, 10.0, -1.75, 0.125]


class FakePort:
    """A BNO055 behind a UART. `fault(cmd, reply)` may return a different reply (bytes) for any command.
    page=1 starts on register page 1, where every address except PAGE_ID (0x07) reaches a separate set of registers
    (datasheet 4.2.2: 0x00-0x06 and 0x20-0x4F are reserved there; reserved reads give 0x00 here)."""

    def __init__(self, fault=None, ignore_mode_writes=False, sys_status=None, sys_err=0, page=0):
        self.regs = {0x00: 0xA0, 0x07: page, 0x3B: 0x80, 0x3D: 0x00, 0x3E: 0x00, 0x36: 0x0F, 0x35: 0xFC}
        self.page1 = {}
        self.rx, self.sent, self.fault = bytearray(), [], fault
        self.ignore_mode_writes, self.sys_status, self.sys_err = ignore_mode_writes, sys_status, sys_err
        self.closed = False

    @property
    def in_waiting(self):
        return len(self.rx)

    def reset_input_buffer(self):
        self.rx.clear()

    def close(self):
        self.closed = True

    def _value(self, reg):
        if self.regs[0x07] == 1 and reg != 0x07:
            return self.page1.get(reg, 0x00)
        if reg == 0x39:
            return self.sys_status if self.sys_status is not None else (5 if self.regs[0x3D] & 0x0F else 0)
        if reg == 0x3A:
            return self.sys_err
        if 0x14 <= reg < 0x20:
            raw = struct.pack("<6h", *(round(v * 16) for v in TRUE_VALUES))
            return raw[reg - 0x14]
        return self.regs.get(reg, 0x00)

    def write(self, cmd):
        cmd = bytes(cmd)
        self.sent.append(cmd)
        if cmd[0] != 0xAA:
            return
        if cmd[1] == 0x00:
            reg, n, data = cmd[2], cmd[3], cmd[4:]
            target = self.page1 if self.regs[0x07] == 1 and reg != 0x07 else self.regs
            if not (reg == 0x3D and self.ignore_mode_writes and target is self.regs):
                for i in range(n):
                    target[reg + i] = data[i]
            reply = bytes([0xEE, 0x01])
        else:
            reg, n = cmd[2], cmd[3]
            reply = bytes([0xBB, n]) + bytes(self._value(reg + i) for i in range(n))
        if self.fault:
            reply = self.fault(cmd, reply)
        self.rx += reply

    def read(self, n):
        out = bytes(self.rx[:n])
        del self.rx[:n]
        return out


def writes(port):
    return [(c[2], c[4]) for c in port.sent if c[1] == 0x00]


def no_sleep(_):
    pass


# ---------------------------------------------------------------- protocol
def test_read_and_write_frames_follow_the_datasheet():
    port = FakePort()
    dev = U.BnoUart(port)
    assert dev.read(0x00) == b"\xa0"
    assert port.sent[-1] == bytes([0xAA, 0x01, 0x00, 0x01])
    dev.write(0x3D, [0x08])
    assert port.sent[-1] == bytes([0xAA, 0x00, 0x3D, 0x01, 0x08])
    assert port.regs[0x3D] == 0x08
    raw = dev.read(0x14, 12)
    assert port.sent[-1] == bytes([0xAA, 0x01, 0x14, 0x0C])
    assert L.decode(raw) == TRUE_VALUES


def test_status_replies_are_errors_with_their_datasheet_name():
    dev = U.BnoUart(FakePort(fault=lambda cmd, r: bytes([0xEE, 0x07]) if cmd[1] == 0x01 else r))
    with pytest.raises(U.StatusReply, match="BUS_OVER_RUN_ERROR") as e:
        dev.read(0x14, 12)
    assert e.value.status == 0x07 and isinstance(e.value, OSError)
    dev = U.BnoUart(FakePort(fault=lambda cmd, r: bytes([0xEE, 0x03]) if cmd[1] == 0x00 else r))
    with pytest.raises(U.StatusReply, match="WRITE_FAIL"):
        dev.write(0x3D, [0x08])


@pytest.mark.parametrize("size, reply, err, text", [
    (1, b"", U.NoReply, "got 0"),
    (12, bytes([0xBB, 0x0C, 1, 2, 3, 4, 5]), U.NoReply, "expected 12 more byte.s., got 5; received bb0c0102030405"),
    (1, bytes([0x55, 0x01]), U.BadFrame, "unexpected reply header 5501"),
    (1, bytes([0xBB, 0x02, 0xA0, 0x00]), U.BadFrame, "reply length 2 instead of 1; received bb02a000"),
])
def test_missing_short_and_malformed_replies_are_errors_with_the_bytes(size, reply, err, text):
    dev = U.BnoUart(FakePort(fault=lambda cmd, r: reply))
    with pytest.raises(err, match=text):
        dev.read(0x00, size)


def test_bytes_that_arrive_unasked_are_counted_and_dropped():
    port = FakePort()
    dev = U.BnoUart(port)
    port.rx += b"\x00\xff\x13"
    assert dev.read(0x00) == b"\xa0"
    assert dev.stray_bytes == 3


# ---------------------------------------------------------------- setup and checks
def test_setup_selects_page_0_first_and_writes_only_page_and_mode():
    port = FakePort()
    steps = U.configure(U.BnoUart(port), no_sleep)
    assert writes(port) == [(0x07, 0x00), (0x3D, 0x00), (0x3D, 0x08)]
    assert [c[2] for c in port.sent if c[1] == 0x01] == [0x07, 0x00]    # page (for the report), then chip ID
    assert steps[:2] == ["page_id before setup 0x00", "chip_id 0xa0"]
    assert port.page1 == {}


def test_sensor_left_on_page_1_is_set_up_on_page_0_and_reported():
    # Before the fix the chip ID was read on page 1 (a reserved address), so every attempt failed with "bad chip id"
    port = FakePort(page=1)
    steps = U.configure(U.BnoUart(port), no_sleep)
    assert steps[:2] == ["page_id before setup 0x01", "chip_id 0xa0"]
    assert port.regs[0x07] == 0x00 and port.regs[0x3D] == 0x08 and port.page1 == {}


def test_reapply_selects_page_0_before_the_mode_writes():
    port = FakePort()
    sensor = U.make_sensor(U.BnoUart(port), no_sleep)
    port.regs[0x07], port.regs[0x3D] = 0x01, 0x08                       # page 1 selected, mode unknown to us
    sensor.reapply()
    assert writes(port) == [(0x07, 0x00), (0x3D, 0x00), (0x3D, 0x08)]
    assert port.regs[0x07] == 0x00 and port.regs[0x3D] == 0x08 and port.page1 == {}


def test_wrong_chip_id_stops_before_any_mode_write_and_is_retried():
    port = FakePort()
    port.regs[0x00] = 0x20
    with pytest.raises(RuntimeError, match="bad chip id"):
        U.configure(U.BnoUart(port), no_sleep)
    assert writes(port) == [(0x07, 0x00)]                                # only the page select
    made = []

    def factory(path):
        made.append(FakePort())
        if len(made) == 1:
            made[0].regs[0x00] = 0x20
        return made[-1]
    sensor, tries = L.open_with_retry(U.opener(factory, no_sleep, settle=0), "/dev/serial0", None, no_sleep)
    assert len(tries) == 1 and "bad chip id" in tries[0]["error"] and made[0].closed and not made[1].closed


def test_status_check_needs_fusion_running_and_no_system_error():
    port = FakePort()
    sensor = U.make_sensor(U.BnoUart(port), no_sleep)
    U.configure(sensor.dev, no_sleep)
    st = U.check_status(sensor, lambda: 0.0, no_sleep)
    assert st["ok"] and not st["warnings"]
    bad = FakePort(sys_status=1, sys_err=8)
    s2 = U.make_sensor(U.BnoUart(bad), no_sleep)
    st = U.check_status(s2, lambda: 0.0, no_sleep)
    assert not st["ok"]
    assert any("system error" in p for p in st["problems"])
    assert any("accelerometer power mode not available" in p for p in st["problems"])


def test_status_check_warns_on_failed_self_test_or_power_mode():
    port = FakePort()
    port.regs[0x36], port.regs[0x3E] = 0x0B, 0x01
    sensor = U.make_sensor(U.BnoUart(port), no_sleep)
    U.configure(sensor.dev, no_sleep)
    st = U.check_status(sensor, lambda: 0.0, no_sleep)
    assert st["ok"] and len(st["warnings"]) == 2


# ---------------------------------------------------------------- whole program with the mocked port
def _fast(monkeypatch, smoke_s=0.3):
    monkeypatch.setitem(L.STARTUP, "interval_s", 0.0)
    monkeypatch.setitem(L.STARTUP, "settle_s", 0.0)
    monkeypatch.setattr(L, "SMOKE_PHASES", [("smoke", smoke_s, "still")])
    monkeypatch.setattr("builtins.input", lambda *_: "")


def _run(tmp_path, port, *flags):
    ports = []

    def factory(path):
        ports.append(port)
        return port
    U.main(["--label", "T", "--out", str(tmp_path), *flags], port_factory=factory)
    return ports


def test_healthy_sensor_passes_startup_only_and_records_nothing(tmp_path, monkeypatch):
    _fast(monkeypatch)
    _run(tmp_path, FakePort(), "--startup-only")
    reps = list(tmp_path.glob("bno055_uart_T_startup_*.json"))
    assert len(reps) == 1 and not list(tmp_path.glob("*.csv"))
    rep = json.loads(reps[0].read_text())
    assert rep["ok"] and rep["interface"] == "uart" and rep["baud"] == 115200
    assert rep["startup_check"]["diagnosis"].startswith("verified")
    assert rep["status_check"]["ok"] and "chip_id 0xa0" in rep["setup_steps"]


def test_mode_that_does_not_take_fails_closed_with_one_reapply(tmp_path, monkeypatch):
    _fast(monkeypatch)
    port = FakePort(ignore_mode_writes=True)
    with pytest.raises(SystemExit, match="nothing recorded"):
        _run(tmp_path, port, "--smoke")
    assert not list(tmp_path.glob("*.csv"))
    rep = json.loads(next(tmp_path.glob("bno055_uart_T_startup_*.json")).read_text())
    assert not rep["ok"] and rep["startup_check"]["reinit_done"]
    assert "opr_mode persistent 0x00" in rep["diagnosis"] and "system idle" in rep["diagnosis"]
    assert writes(port).count((0x3D, 0x08)) == 2                        # setup + one reapply, no more


def test_bit7_errors_over_uart_would_not_be_hidden(tmp_path, monkeypatch):
    _fast(monkeypatch)
    n = [0]

    def flip_page(cmd, reply):
        if cmd[1] == 0x01 and cmd[2] == 0x07:
            n[0] += 1
            if n[0] % 2:
                return reply[:2] + bytes([reply[2] | 0x80])
        return reply
    with pytest.raises(SystemExit):
        _run(tmp_path, FakePort(fault=flip_page), "--startup-only")
    rep = json.loads(next(tmp_path.glob("bno055_uart_T_startup_*.json")).read_text())
    assert "page_id inconsistent" in rep["diagnosis"]


def test_system_error_fails_closed_with_its_meaning(tmp_path, monkeypatch):
    _fast(monkeypatch)
    with pytest.raises(SystemExit):
        _run(tmp_path, FakePort(sys_status=1, sys_err=8), "--smoke")
    rep = json.loads(next(tmp_path.glob("bno055_uart_T_startup_*.json")).read_text())
    assert rep["startup_check"]["ok"] and not rep["status_check"]["ok"]
    assert "accelerometer power mode not available" in rep["diagnosis"]


def test_open_failure_is_retried_and_reported(tmp_path, monkeypatch):
    _fast(monkeypatch)
    monkeypatch.setitem(L.OPEN, "wait_s", 0.0)

    def factory(path):
        raise PermissionError(13, "Permission denied", path)
    with pytest.raises(SystemExit, match="could not open"):
        U.main(["--label", "T", "--out", str(tmp_path)], port_factory=factory)
    rep = json.loads(next(tmp_path.glob("bno055_uart_T_startup_*.json")).read_text())
    assert len(rep["open_attempts"]) == 3 and "Permission denied" in rep["open_attempts"][0]["error"]


def test_smoke_recording_uses_the_logger_columns_and_counts_error_types(tmp_path, monkeypatch):
    _fast(monkeypatch)
    n = [0]

    def sometimes_overrun(cmd, reply):
        if cmd[1] == 0x01 and cmd[2] == 0x14:
            n[0] += 1
            if n[0] % 7 == 0:
                return bytes([0xEE, 0x07])
        return reply
    _run(tmp_path, FakePort(fault=sometimes_overrun), "--smoke")
    data = next(tmp_path.glob("bno055_uart_T_smoke_*.csv"))
    rows = list(csv.DictReader(open(data)))
    assert list(rows[0].keys()) == L.COLUMNS + ["attempts", "first_error"] and len(rows) >= 10
    assert {r["attempts"] for r in rows} == {"1"} and not any(r["first_error"] for r in rows)
    good = [r for r in rows if r["acq_ok"] == "1"]
    bad = [r for r in rows if r["acq_ok"] == "0"]
    assert bad and all(r["error"].startswith("StatusReply: read 0x14: sensor replied 0xEE 0x07") for r in bad)
    assert all(L.decode(bytes.fromhex(r["raw_hex"])) == TRUE_VALUES for r in good)
    meta = json.loads(Path(str(data) + ".meta.json").read_text())
    assert meta["completed"] and meta["interface"] == "uart"
    assert meta["error_kinds"] == {"StatusReply 0xEE 0x07 BUS_OVER_RUN_ERROR": len(bad)}
    assert meta["phases"][0]["acq_errors"] == len(bad) and not meta["retry_overrun"]
    u = meta["phases"][0]["uart"]
    assert u["retried"] == 0 and u["longest_failed_run"] == 1
    assert "unavailable" in u["kernel_counter_change"]                  # the mocked port has no file descriptor


def test_each_sample_is_one_12_byte_exchange_with_no_retry(tmp_path, monkeypatch):
    # The Adafruit driver needs 2 exchanges per value (OPR_MODE, then the data) and retries silently; this script
    # sends exactly one data command per CSV row, also when the reply is an error.
    _fast(monkeypatch)
    n = [0]

    def every_third_fails(cmd, reply):
        if cmd[1] == 0x01 and cmd[2] == 0x14:
            n[0] += 1
            if n[0] % 3 == 0:
                return b"" if n[0] % 2 else bytes([0xEE, 0x07])
        return reply
    port = FakePort(fault=every_third_fails)
    _run(tmp_path, port, "--smoke")
    rows = list(csv.DictReader(open(next(tmp_path.glob("bno055_uart_T_smoke_*.csv")))))
    data_cmds = [c for c in port.sent if c[:2] == b"\xaa\x01" and c[2] == 0x14]
    assert len(data_cmds) == len(rows) == n[0] and all(c == bytes([0xAA, 0x01, 0x14, 0x0C]) for c in data_cmds)
    errs = [r["error"].split(":", 1)[0] for r in rows if r["acq_ok"] == "0"]
    assert errs and set(errs) == {"NoReply", "StatusReply"} and len(errs) == n[0] // 3
    first = port.sent.index(data_cmds[0])
    other = [c for c in port.sent[first:] if c[2] != 0x14]
    assert other and all(c == bytes([0xAA, 0x01, 0x35, 0x01]) for c in other)   # only CALIB_STAT, once a second
    assert len(other) == sum(int(r["cal_read"]) for r in rows)


def test_serial_port_is_opened_115200_8n1_with_timeouts(monkeypatch):
    import sys
    import types
    got = {}
    fake = types.SimpleNamespace(EIGHTBITS=8, PARITY_NONE="N", STOPBITS_ONE=1,      # pyserial 3.5 values
                                 Serial=lambda *a, **k: got.update(args=a, kwargs=k) or "port")
    monkeypatch.setitem(sys.modules, "serial", types.ModuleType("serial"))
    for k, v in vars(fake).items():
        setattr(sys.modules["serial"], k, v)
    assert U.open_uart("/dev/serial0") == "port"
    assert got["args"] == ("/dev/serial0",)
    assert got["kwargs"] == {"baudrate": 115200, "bytesize": 8, "parity": "N", "stopbits": 1, "timeout": 0.1,
                             "write_timeout": 1.0}


# ---------------------------------------------------------------- --retry-overrun and kernel counters
def _smoke_rows(tmp_path):
    data = next(tmp_path.glob("bno055_uart_T*_smoke_*.csv"))
    return list(csv.DictReader(open(data))), json.loads(Path(str(data) + ".meta.json").read_text())


def _data_cmds(port):
    return [c for c in port.sent if c[:2] == b"\xaa\x01" and c[2] == 0x14]


def test_retry_overrun_asks_once_more_and_records_it(tmp_path, monkeypatch):
    _fast(monkeypatch)
    n, failed = [0], []

    def every_fifth_overruns(cmd, reply):          # the retry is the next command, which is answered
        if cmd[1] == 0x01 and cmd[2] == 0x14:
            n[0] += 1
            if n[0] % 5 == 0:
                failed.append(n[0])
                return bytes([0xEE, 0x07])
        return reply
    port = FakePort(fault=every_fifth_overruns)
    _run(tmp_path, port, "--smoke", "--retry-overrun")
    rows, meta = _smoke_rows(tmp_path)
    retried = [r for r in rows if r["attempts"] == "2"]
    assert failed and len(retried) == len(failed) and len(_data_cmds(port)) == len(rows) + len(failed)
    assert all(r["acq_ok"] == "1" and r["error"] == "" and L.decode(bytes.fromhex(r["raw_hex"])) == TRUE_VALUES
               and r["first_error"] == "StatusReply: read 0x14: sensor replied 0xEE 0x07 BUS_OVER_RUN_ERROR"
               for r in retried)
    assert meta["retry_overrun"] and meta["retry_delay_s"] == U.RETRY_DELAY_S
    assert meta["error_kinds"] == {"retried after StatusReply 0xEE 0x07 BUS_OVER_RUN_ERROR": len(failed)}
    u = meta["phases"][0]["uart"]
    assert u["retried"] == u["retry_recovered"] == len(failed) and u["longest_failed_run"] == 0
    assert meta["phases"][0]["acq_errors"] == 0


def test_failed_retry_is_an_error_and_shows_both_replies(tmp_path, monkeypatch):
    _fast(monkeypatch)
    n = [0]

    def overrun_twice_every_seventh(cmd, reply):
        if cmd[1] == 0x01 and cmd[2] == 0x14:
            n[0] += 1
            if n[0] % 7 in (0, 1) and n[0] > 1:
                return bytes([0xEE, 0x07])
        return reply
    _run(tmp_path, FakePort(fault=overrun_twice_every_seventh), "--smoke", "--retry-overrun")
    rows, meta = _smoke_rows(tmp_path)
    bad = [r for r in rows if r["acq_ok"] == "0"]
    assert bad and all(r["attempts"] == "2" and "0xEE 0x07" in r["first_error"] and "0xEE 0x07" in r["error"]
                       for r in bad)
    u = meta["phases"][0]["uart"]
    assert u["retried"] == len(bad) and u["retry_recovered"] == 0


def test_retry_overrun_does_not_retry_other_errors(tmp_path, monkeypatch):
    _fast(monkeypatch)
    n = [0]

    def every_fourth(cmd, reply):
        if cmd[1] == 0x01 and cmd[2] == 0x14:
            n[0] += 1
            if n[0] % 4 == 0:
                return b"" if n[0] % 8 else bytes([0xEE, 0x02])  # no reply, or READ_FAIL
        return reply
    port = FakePort(fault=every_fourth)
    _run(tmp_path, port, "--smoke", "--retry-overrun")
    rows, meta = _smoke_rows(tmp_path)
    assert len(_data_cmds(port)) == len(rows) and {r["attempts"] for r in rows} == {"1"}
    assert set(meta["error_kinds"]) == {"NoReply", "StatusReply 0xEE 0x02 READ_FAIL"}


class ReplayU2:
    """fault() that answers 0xEE 0x07 at the same startup-check reads as Test U2 (attempt 1: opr_mode rounds 1 and 4;
    attempt 2: page_id round 4; attempt 3: page_id rounds 3, 4, 5), counted as reads of the check, not requests:
    a request right after a 0xEE 0x07 for the same register is a re-ask of the same read and is answered."""
    FAIL = {2, 14, 33, 49, 53, 57}          # index in the 60 reads of verify_startup (5 rounds x 4 registers x 3)

    def __init__(self, then=None):
        self.started, self.n, self.last_failed, self.then = False, -1, None, then

    def __call__(self, cmd, reply):
        if cmd[:2] == b"\xaa\x00" and cmd[2] == 0x3D and cmd[4] == 0x08:
            self.started = True                         # setup finished; the next reads are the startup check
            return reply
        if not self.started or cmd[1] != 0x01:
            return reply
        if self.last_failed == cmd[2]:                  # re-ask of the read that just got 0xEE 0x07
            self.last_failed = None
            return self.then(cmd, reply) if self.then else reply
        self.n += 1
        self.last_failed = None
        if self.n in self.FAIL:
            self.last_failed = cmd[2]
            return bytes([0xEE, 0x07])
        return reply


def test_u2_startup_failure_is_reproduced_without_reasking(tmp_path, monkeypatch):
    _fast(monkeypatch)
    monkeypatch.setattr(U, "CHECK_OVERRUN_RETRIES", 0)
    with pytest.raises(SystemExit, match="nothing recorded"):
        _run(tmp_path, FakePort(fault=ReplayU2()), "--startup-only")
    rep = json.loads(next(tmp_path.glob("bno055_uart_T_startup_*.json")).read_text())
    assert rep["diagnosis"] == "NOT verified: page_id inconsistent"
    errs = [r for a in rep["startup_check"]["attempts"] for r in a["reads"] if r["error"]]
    assert [(r["attempt"], r["round"], r["register"]) for r in errs] == [
        (1, 1, "opr_mode"), (1, 4, "opr_mode"), (2, 4, "page_id"), (3, 3, "page_id"), (3, 4, "page_id"),
        (3, 5, "page_id")]
    assert all("0xEE 0x07 BUS_OVER_RUN_ERROR" in r["error"] for r in errs)


def test_u2_startup_passes_when_busy_replies_are_asked_again_and_reported(tmp_path, monkeypatch, capsys):
    _fast(monkeypatch)
    _run(tmp_path, FakePort(fault=ReplayU2()), "--startup-only")
    rep = json.loads(next(tmp_path.glob("bno055_uart_T_startup_*.json")).read_text())
    sc = rep["startup_check"]
    assert rep["ok"] and len(sc["attempts"]) == 1 and sc["attempts"][0]["ok"]
    # attempt 1 now passes, so the later U2 failure positions (attempts 2 and 3) are never reached
    assert [e["register"] for e in sc["overrun_retries"]] == ["0x3d", "0x3d"]
    assert all(e["try"] == 1 and "0xEE 0x07" in e["error"] for e in sc["overrun_retries"])
    assert "asked again" in sc["diagnosis"] and any("0xEE 0x07" in w and "2 time(s)" in w for w in sc["warnings"])
    assert rep["check_overrun_retries"] == 2 and rep["status_check"]["overrun_retries"] == []
    assert "WARNING: the sensor answered 0xEE 0x07" in capsys.readouterr().out


def test_a_wrong_value_after_a_reasked_busy_reply_still_fails(tmp_path, monkeypatch):
    _fast(monkeypatch)

    def bit7(cmd, reply):
        return reply[:2] + bytes([reply[2] | 0x80])
    with pytest.raises(SystemExit, match="nothing recorded"):
        _run(tmp_path, FakePort(fault=ReplayU2(then=bit7)), "--startup-only")
    rep = json.loads(next(tmp_path.glob("bno055_uart_T_startup_*.json")).read_text())
    assert not rep["ok"] and "opr_mode" in str(rep["startup_check"]["attempts"][0]["result"])
    bad = [r for r in rep["startup_check"]["attempts"][0]["reads"] if r["value"] == "0x88"]
    assert len(bad) == 2                                                  # the re-asked opr_mode reads, not hidden


def test_busy_replies_are_asked_again_at_most_twice_then_fail_closed():
    port = FakePort(fault=lambda cmd, r: bytes([0xEE, 0x07]) if cmd[1] == 0x01 and cmd[2] == 0x07 else r)
    log, slept = [], []
    read = U.overrun_retrying(U.BnoUart(port).read, slept.append, lambda: 1.0, log)
    with pytest.raises(U.StatusReply, match="0xEE 0x07"):
        read(0x07)
    assert len([c for c in port.sent if c[2] == 0x07]) == 3 and len(log) == 2 and slept == [0.001, 0.001]
    assert read(0x00) == b"\xa0" and len(log) == 2                       # other registers unaffected


@pytest.mark.parametrize("reply, err", [(b"", U.NoReply), (bytes([0xEE, 0x02]), U.StatusReply),
                                        (bytes([0x55, 0x01]), U.BadFrame)])
def test_checks_never_reask_other_errors(reply, err):
    port = FakePort(fault=lambda cmd, r: reply if cmd[1] == 0x01 else r)
    log = []
    with pytest.raises(err):
        U.overrun_retrying(U.BnoUart(port).read, no_sleep, lambda: 0.0, log)(0x07)
    assert len(port.sent) == 1 and log == []


def test_recording_reads_do_not_use_the_check_reasks(tmp_path, monkeypatch):
    _fast(monkeypatch)
    n = [0]

    def every_third_data_or_cal_read(cmd, reply):
        if cmd[1] == 0x01 and cmd[2] in (0x14, 0x35):
            n[0] += 1
            if n[0] % 3 == 0:
                return bytes([0xEE, 0x07])
        return reply
    port = FakePort(fault=every_third_data_or_cal_read)
    _run(tmp_path, port, "--smoke")
    rows, meta = _smoke_rows(tmp_path)
    first = port.sent.index(_data_cmds(port)[0])
    later = port.sent[first:]
    assert len([c for c in later if c[2] == 0x14]) == len(rows)
    assert len([c for c in later if c[2] == 0x35]) == sum(int(r["cal_read"]) for r in rows)
    assert meta["phases"][0]["uart"]["retried"] == 0


def busy_once(*targets):
    """fault() answering 0xEE 0x07 once to each (op, register) in targets, op 0x01 = read, 0x00 = write."""
    left = list(targets)

    def fault(cmd, reply):
        key = (cmd[1], cmd[2])
        if key in left:
            left.remove(key)
            return bytes([0xEE, 0x07])
        return reply
    return fault


def test_u3r_open_failures_are_asked_again_during_setup_and_reported(tmp_path, monkeypatch, capsys):
    # Test U3R: opening failed on try 1 (read 0x00 -> 0xEE 0x07) and try 2 (write 0x07 -> 0xEE 0x07)
    _fast(monkeypatch)
    made = []

    def factory(path):
        made.append(FakePort(fault=busy_once((0x01, 0x00), (0x00, 0x07))))
        return made[-1]
    U.main(["--label", "T", "--out", str(tmp_path), "--startup-only"], port_factory=factory)
    rep = json.loads(next(tmp_path.glob("bno055_uart_T_startup_*.json")).read_text())
    assert len(made) == 1 and rep["ok"] and rep["open_attempts"] == []
    log = rep["startup_check"]["setup_overrun_retries"]
    assert [(e["op"], e["register"]) for e in log] == [("write", "0x07"), ("read", "0x00")]   # setup order
    assert rep["setup_steps"][-1] == "busy replies 0xEE 0x07 asked again during setup: 2"
    assert made[0].regs[0x07] == 0x00 and made[0].regs[0x3D] == 0x08
    out = capsys.readouterr().out
    assert "WARNING: the sensor answered 0xEE 0x07" in out and "during the setup (read 0x00 x1, write 0x07 x1)" in out


def test_setup_write_busy_three_times_still_fails_the_opening():
    port = FakePort(fault=lambda cmd, r: bytes([0xEE, 0x07]) if cmd[:3] == bytes([0xAA, 0x00, 0x3D]) else r)
    log = []
    with pytest.raises(U.StatusReply, match="write 0x3d"):
        U.configure(U.BnoUart(port), no_sleep, log)
    assert len([c for c in port.sent if c[:3] == bytes([0xAA, 0x00, 0x3D])]) == 3 and len(log) == 2


def test_wrong_chip_id_after_a_busy_reply_still_stops_setup():
    port = FakePort(fault=busy_once((0x01, 0x00)))
    port.regs[0x00] = 0x20
    log = []
    with pytest.raises(RuntimeError, match="bad chip id"):
        U.configure(U.BnoUart(port), no_sleep, log)
    assert [e["register"] for e in log] == ["0x00"] and writes(port) == [(0x07, 0x00)]


def test_reinit_writes_are_asked_again_and_logged():
    port = FakePort(fault=busy_once((0x00, 0x07)))
    sensor = U.make_sensor(U.BnoUart(port), no_sleep)
    sensor.reapply()
    assert writes(port) == [(0x07, 0x00), (0x07, 0x00), (0x3D, 0x00), (0x3D, 0x08)]   # rejected, then sent again
    assert [(e["op"], e["register"]) for e in sensor.overrun_log] == [("write", "0x07")]


def test_kernel_counters_are_read_with_tiocgicount(monkeypatch):
    import fcntl
    calls = []
    values = list(range(1, 21))

    def fake_ioctl(fd, request, buf):
        calls.append((fd, request, len(buf)))
        return struct.pack("20i", *values)
    monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)

    class Port:
        def fileno(self):
            return 7
    c = U.uart_counters(Port())
    assert calls == [(7, 0x545D, 80)]
    assert c == dict(zip(("cts", "dsr", "rng", "dcd", "rx", "tx", "frame", "overrun", "parity", "brk",
                          "buf_overrun"), values))
    later = {**c, "rx": c["rx"] + 28000, "overrun": c["overrun"] + 2}
    ch = U.counter_change(c, later)
    assert ch["rx"] == 28000 and ch["overrun"] == 2 and ch["buf_overrun"] == 0 and "cts" not in ch
    assert "unavailable" in U.uart_counters(FakePort())
    assert "unavailable" in U.counter_change({"unavailable": "x"}, later)


def test_phase_stats_find_the_longest_failed_run_and_data_gap():
    rows = [{"acq_ok": ok, "t_end_s": i * 0.01, "attempts": 1} for i, ok in
            enumerate([1, 1, 0, 0, 0, 1, 0, 1, 1])]
    u = U.uart_phase_stats(rows)
    assert u["longest_failed_run"] == 3 and u["max_gap_between_good_samples_ms"] == pytest.approx(40.0)
    assert U.error_kind("NoReply: read 0x14 x12: expected 2 more byte(s), got 0; received -") == "NoReply"


# ---------------------------------------------------------------- environment and scope
def test_uart_config_and_console_lines_are_read_with_sections(tmp_path):
    cfg = tmp_path / "config.txt"
    cfg.write_text("dtparam=i2c_arm=on\n[pi5]\ndtoverlay=uart0-pi5\n[all]\nenable_uart=1\n#dtoverlay=disable-bt\n")
    out = U.config_uart_lines((str(tmp_path / "missing.txt"), str(cfg)))
    assert out["config_lines"] == ["[all] dtparam=i2c_arm=on", "[pi5] dtoverlay=uart0-pi5", "[all] enable_uart=1",
                                   "[all] #dtoverlay=disable-bt   (commented out)"]
    cmd = tmp_path / "cmdline.txt"
    cmd.write_text("console=serial0,115200 console=tty1 root=PARTUUID=x rootwait\n")
    assert U.cmdline_console((str(cmd),))["console_entries"] == ["console=serial0,115200", "console=tty1"]


def test_uart_script_is_standalone_and_never_drives_anything():
    src = SRC.read_text()
    imports = {line.split()[1].split(".")[0] for line in src.splitlines()
               if line.startswith(("import ", "from ")) or line.strip().startswith("import serial")}
    assert imports <= {"__future__", "argparse", "csv", "json", "math", "os", "struct", "sys", "time", "collections",
                       "datetime", "pathlib", "bno055_diag_logger", "serial"}
    for word in ("hwprep", "motor", "pwm", "RPi.GPIO", "gpiozero", "torch", "adafruit_bno055"):
        assert word not in src.replace("never drives a motor", "")


def test_missing_pyserial_gives_an_install_message(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_serial(name, *a, **k):
        if name == "serial":
            raise ModuleNotFoundError("No module named 'serial'")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_serial)
    with pytest.raises(SystemExit, match="pip3 install pyserial"):
        U.open_uart("/dev/serial0")
