"""Tests for pi_tools/bno055_diag_logger.py with a MOCKED sensor and a fake clock. No Raspberry Pi and no BNO055 are
used, so these tests say nothing about the real acquisition rate or error rate; they only check the logger's logic."""
import csv
import importlib.util
import json
import math
import struct
import tomllib
from pathlib import Path

import pytest

from hwprep import bno055 as B, imu

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.load(open(ROOT / "configs" / "hwprep_v0.toml", "rb"))
SRC = ROOT / "pi_tools" / "bno055_diag_logger.py"
_spec = importlib.util.spec_from_file_location("bno055_diag_logger", SRC)
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


class Clock:
    def __init__(self):
        self.t = 500.0

    def __call__(self):
        return self.t

    def sleep(self, d):
        self.t += max(0.0, d)


class FakeBNO:
    """Scripted 12-byte reads. values(i) gives the six true values; slow, errors, flips and frozen change sample i."""

    def __init__(self, clock, values=None, read_s=0.002, slow=None, errors=(), flips=None, frozen=(), cal=0b11111100):
        self.c, self.i, self.last = clock, 0, None
        self.values = values or (lambda i: [0.0625 * (i % 4), 0.0, -0.0625, 10.0 + 0.0625 * (i % 2), -1.75, 0.125])
        self.read_s, self.slow, self.errors = read_s, slow or {}, set(errors)
        self.flips, self.frozen, self.cal, self.cal_reads = flips or {}, set(frozen), cal, 0

    def read_data(self):
        i = self.i
        self.i += 1
        self.c.t += self.slow.get(i, self.read_s)
        if i in self.errors:
            raise OSError(121, "Remote I/O error")
        if i in self.frozen and self.last is not None:
            return self.last
        codes = [int(round(v * 16)) & 0xFFFF for v in self.values(i)]
        for ch, mask in self.flips.get(i, []):
            codes[ch] ^= mask
        self.last = struct.pack("<6H", *codes)
        return self.last

    def read_cal(self):
        self.c.t += 0.0004
        self.cal_reads += 1
        return self.cal


def run(dev, clock, seconds=3.0, phase="stationary"):
    rows = []
    s, _ = L.run_phase(phase, seconds, dev.read_data, dev.read_cal, rows.append, clock, clock.sleep, clock.t)
    return rows, s


def test_decoding_and_calibration_bits_follow_the_datasheet():
    raw = struct.pack("<6h", 16, -16, 32, 5760, -1440, 2880)        # 16 LSB per dps / degree
    assert L.decode(raw) == [1.0, -1.0, 2.0, 360.0, -90.0, 180.0]
    with pytest.raises(ValueError):
        L.decode(raw[:11])
    assert L.calib_fields(0b11100100) == (3, 2, 1, 0)                  # SYS, GYR, ACC, MAG
    assert (L.REG_DATA, L.DATA_LEN, L.REG_CALIB_STAT, L.REG_UNIT_SEL, L.REG_OPR_MODE, L.IMUPLUS) == \
        (0x14, 12, 0x35, 0x3B, 0x3D, 0x08)


def test_fixed_deadlines_and_calibration_about_once_per_second():
    c = Clock()
    dev = FakeBNO(c)
    rows, s = run(dev, c)
    assert len(rows) == 300 and s["rate_hz"] == pytest.approx(100.0, rel=1e-3)
    sched = [r["t_sched_s"] for r in rows]
    assert all(abs((b - a) - 0.01) < 1e-6 for a, b in zip(sched, sched[1:]))    # fixed 10 ms slots, no drift
    assert all(r["read_ms"] == pytest.approx(2.0) and r["late_ms"] < 0.5 for r in rows)
    cal = [r for r in rows if r["cal_read"]]
    assert len(cal) == 3 and dev.cal_reads == 3 and cal[0]["cal_sys"] == 3 and cal[0]["cal_mag"] == 0
    assert all(r["cal_sys"] == "" for r in rows if not r["cal_read"])
    assert all(r["t_end_s"] - r["t_start_s"] == pytest.approx(0.002) for r in rows)
    assert all(s["targets"].values())


def test_slow_reads_are_timed_and_skip_schedule_slots():
    c = Clock()
    rows, s = run(FakeBNO(c, slow={100: 0.045}), c)
    r = rows[100]
    assert r["read_ms"] == pytest.approx(45.0) and r["skipped"] == 3
    assert rows[101]["t_sched_s"] - r["t_sched_s"] == pytest.approx(0.04)
    assert s["skipped_slots"] == 3 and not s["targets"]["skipped"] and not s["targets"]["max_interval"]


def test_i2c_errors_are_recorded_separately_from_plausibility():
    c = Clock()
    rows, s = run(FakeBNO(c, errors={50}), c)
    e = rows[50]
    assert e["acq_ok"] == 0 and e["error"].startswith("OSError") and e["raw_hex"] == "" and e["suspect"] == ""
    assert rows[51]["acq_ok"] == 1 and s["acq_errors"] == 1 and s["suspect_samples"] == 0


def test_bit_errors_are_flagged_but_never_repaired():
    c = Clock()
    flips = {120: [(5, 0x0080)], 200: [(1, 0x8000)], 250: [(3, 0x0080)]}   # pitch bit 7, gyro Y bit 15, heading bit 7
    rows, s = run(FakeBNO(c, flips=flips), c)
    assert rows[120]["pitch_deg"] == 8.125 and "pitch_deg:bit7_pattern" in rows[120]["flags"]
    assert struct.unpack("<6h", bytes.fromhex(rows[120]["raw_hex"]))[5] == 130   # the received bytes, unchanged
    assert rows[200]["gyro_y_dps"] == -2048.0 and "gyro_y_dps:out_of_range" in rows[200]["flags"]
    assert "heading_deg:bit7_pattern" in rows[250]["flags"]
    assert rows[121]["suspect"] == 0 and rows[201]["suspect"] == 0
    assert s["suspect_samples"] == 3 and rows[120]["acq_ok"] == 1          # acq_ok says nothing about plausibility


def test_real_steps_and_fast_motion():
    c = Clock()
    step = lambda i: [0.0, 0.0, 0.0, 10.0, -1.75, 0.125 if i < 100 else 8.125]          # noqa: E731
    rows, _ = run(FakeBNO(c, values=step), c)
    assert rows[100]["suspect"] == 1                    # a real one-sample 8-unit step is flagged as possible (limit)
    assert all(r["suspect"] == 0 for r in rows[101:])  # but the next reading confirms it, so it is not flagged again
    c = Clock()
    ramp = lambda i: [60.0 * math.cos(i / 20), 0.0, 0.0, 10.0, -1.75, round(30 * math.sin(i / 20) * 16) / 16]  # noqa: E731
    rows, s = run(FakeBNO(c, values=ramp), c)
    assert s["suspect_samples"] == 0


def test_repeated_outputs_are_counted():
    c = Clock()
    moving = lambda i: [5.0 + 0.0625 * i, 0.0, 0.0, 10.0, -1.75, 0.125 + 0.0625 * (i % 8)]     # noqa: E731
    rows, s = run(FakeBNO(c, values=moving, frozen={30, 31, 90}), c)
    assert [rows[i]["same_as_prev"] for i in (29, 30, 31, 32, 90)] == [0, 1, 1, 0, 1]
    assert s["same_as_prev"] == 3 and s["same_as_prev_while_moving"] == 3


def test_startup_check_refuses_wrong_mode_or_units():
    good = {0x00: 0xA0, 0x07: 0x00, 0x3D: 0x08, 0x3B: 0x80}
    assert L.startup_check(lambda reg, n=1: bytes([good[reg]]))["ok"]
    bad = {**good, 0x3B: 0x00}                                           # Windows orientation would flip pitch
    res = L.startup_check(lambda reg, n=1: bytes([bad[reg]]))
    assert not res["ok"] and "unit_sel" in res["mismatch"]


def test_logger_csv_works_with_the_offline_check_and_causal_replay(tmp_path):
    c = Clock()
    dev = FakeBNO(c, flips={150: [(5, 0x0080)]}, slow={220: 0.045}, errors={260})
    f = tmp_path / "bno055_diag_A_test.csv"
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, L.COLUMNS)
        w.writeheader()
        L.run_phase("stationary", 3.0, dev.read_data, dev.read_cal, w.writerow, c, c.sleep, c.t)
    Path(str(f) + ".meta.json").write_text(json.dumps({"synthetic": True}))
    rep = imu.bench_report(f, CFG)
    assert rep["columns"]["time"] == "t_start_s" and rep["invalid"] == 1 and rep["data_source"] == "SYNTHETIC test fixture"
    assert any(x["row"] == 150 and x["column"] == "pitch_deg" for x in rep["suspicious"])
    assert rep["logger_suspect"]["flagged_by_logger_only"] == [] and rep["raw_gyro_bytes"]["rows_not_matching_logged_values"] == 0
    samples = B.bench_samples(f)
    assert samples[0]["t_avail_s"] - samples[0]["t_s"] == pytest.approx(0.002) and samples[260]["valid"] == 0
    v = B.CausalValidator(B.Bno055Mapping(0.125), CFG)
    kinds = [v.check(s["t_s"], s["valid"], s["pitch_deg"], s["gyro_x_dps"], s["suspect"], None, s["t_avail_s"]).kind
             for s in samples]
    assert kinds[220] == "stale input (slow read)" and kinds[260] == "sensor reported invalid"
    assert kinds[150] in ("logger suspect flag", "lean jump")


def test_logger_is_standalone_and_never_drives_anything():
    src = SRC.read_text()
    for banned in ("import hwprep", "from hwprep", "rwrl", "stable_baselines", "torch", "CommandGate"):
        assert banned not in src
    assert "never drives a motor" in src and "acq_ok = 1 only means the I2C read completed" in src
    with pytest.raises(SystemExit):
        L.main([])                                                       # --bus and --label are required


# ---------------------------------------------------------------- Pi-side helpers and main() with a mocked sensor
def test_config_lines_keep_sections_and_commented_settings(tmp_path):
    cfg = tmp_path / "config.txt"
    cfg.write_text("dtparam=i2c_arm=on\n#dtparam=i2c_arm_baudrate=10000\n[cm4]\notg_mode=1\n[pi5]\ndtparam=i2c_arm_baudrate=400000\n"
                   "[all]\ndtparam=i2c_arm_baudrate=100000\n")
    got = L.config_i2c_lines((str(tmp_path / "missing.txt"), str(cfg)))
    assert got["config_txt"] == str(cfg)
    assert got["config_i2c_lines"] == ["[all] dtparam=i2c_arm=on",
                                       "[all] #dtparam=i2c_arm_baudrate=10000   (commented out)",
                                       "[pi5] dtparam=i2c_arm_baudrate=400000", "[all] dtparam=i2c_arm_baudrate=100000"]
    assert L.config_i2c_lines((str(tmp_path / "nope.txt"),)) == {"config_txt": "not found", "config_i2c_lines": []}


def fake_registers():
    """A mocked BNO055: startup registers, calibration status and changing 12-byte data reads."""
    regs = {0x00: 0xA0, 0x07: 0x00, 0x3D: 0x08, 0x3B: 0x80, 0x35: 0xFC}
    n = [0]

    def read(register, size=1):
        if register == L.REG_DATA:
            n[0] += 1
            return struct.pack("<6h", n[0] % 4, 0, -1, 160, -28, 2)
        return bytes([regs[register]])
    return read


def test_main_end_to_end_with_mocked_sensor(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "open_sensor", lambda bus, address: L.Sensor(fake_registers(), lambda: None))
    monkeypatch.setattr(L, "SMOKE_PHASES", [("smoke", 0.2, "still")])
    monkeypatch.setattr(L, "STARTUP", {**L.STARTUP, "interval_s": 0.0, "settle_s": 0.0})
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    out = tmp_path / "new_folder"                                       # does not exist yet
    L.main(["--bus", "1", "--label", "A", "--smoke", "--out", str(out)])
    csvs = list(out.glob("bno055_diag_A_smoke_*.csv"))
    assert len(csvs) == 1
    meta = json.loads(Path(str(csvs[0]) + ".meta.json").read_text())
    assert meta["completed"] is True and meta["stopped"] == "" and meta["bus"] == 1 and meta["synthetic"] is False
    assert meta["startup_check"]["ok"] and meta["phases"][0]["phase"] == "smoke" and meta["phases"][0]["samples"] > 5
    assert len(meta["startup_check"]["attempts"][0]["reads"]) == 20 and not meta["startup_check"]["warnings"]
    assert not list(out.glob("*startup*.json"))                         # the startup report is in the metadata
    rows = list(csv.DictReader(open(csvs[0])))
    assert rows[0]["acq_ok"] == "1" and len(rows[0]["raw_hex"]) == 24 and rows[0]["cal_read"] == "1"


def test_metadata_is_written_even_when_the_run_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "SMOKE_PHASES", [("smoke", 0.2, "still")])
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    monkeypatch.setattr(L, "open_sensor", lambda bus, address: L.Sensor(fake_registers(), lambda: None))
    monkeypatch.setattr(L, "STARTUP", {**L.STARTUP, "interval_s": 0.0, "settle_s": 0.0})
    monkeypatch.setattr(L, "run_phase", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    with pytest.raises(RuntimeError):
        L.main(["--bus", "1", "--label", "A", "--smoke", "--out", str(tmp_path)])
    meta = json.loads(next(tmp_path.glob("*.meta.json")).read_text())
    assert meta["completed"] is False and meta["stopped"] == "error: RuntimeError: disk full"
    monkeypatch.setattr(L, "run_phase", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    L.main(["--bus", "1", "--label", "B", "--smoke", "--out", str(tmp_path)])
    meta = json.loads(next(tmp_path.glob("bno055_diag_B_*.meta.json")).read_text())
    assert meta["completed"] is False and "Ctrl+C" in meta["stopped"]


def test_startup_failure_records_no_data_but_saves_the_startup_report(tmp_path, monkeypatch):
    regs = {0x00: 0xA0, 0x07: 0x00, 0x3D: 0x00, 0x3B: 0x80}                 # stays in CONFIG mode
    monkeypatch.setattr(L, "open_sensor", lambda bus, address: L.Sensor(lambda r, n=1: bytes([regs[r]]), lambda: None))
    monkeypatch.setattr(L, "STARTUP", {**L.STARTUP, "interval_s": 0.0, "settle_s": 0.0})
    with pytest.raises(SystemExit, match="could not be verified consistently"):
        L.main(["--bus", "1", "--label", "A", "--smoke", "--out", str(tmp_path)])
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].name.startswith("bno055_diag_A_startup_") and not list(tmp_path.glob("*.csv"))
    rep = json.loads(files[0].read_text())
    assert rep["ok"] is False and "opr_mode persistent 0x00" in rep["diagnosis"] and rep["startup_check"]["reinit_done"]


# ---------------------------------------------------------------- startup verification (Yousef's first Pi run)
REG_NAMES = {0x00: "chip_id", 0x07: "page_id", 0x3D: "opr_mode", 0x3B: "unit_sel"}
GOOD = {"chip_id": 0xA0, "page_id": 0x00, "opr_mode": 0x08, "unit_sel": 0x80}


class ScriptedRegs:
    """Mocked startup registers. script[name](i) gives the i-th read of that register (a value or an exception);
    after reapply() the `after` script is used instead. Records reapply() calls; nothing is ever corrected here."""

    def __init__(self, script=None, after=None, reapply_error=None):
        self.n = {k: 0 for k in GOOD}
        self.script, self.after, self.reinit, self.reapply_error = script or {}, after or {}, 0, reapply_error

    def read(self, reg, size=1):
        name = REG_NAMES[reg]
        i = self.n[name]
        self.n[name] += 1
        table = self.after if self.reinit and name in self.after else self.script
        v = table[name](i) if name in table else GOOD[name]
        if isinstance(v, Exception):
            raise v
        return bytes([v])

    def reapply(self):
        self.reinit += 1
        if self.reapply_error:
            raise self.reapply_error


def verify(regs):
    c = Clock()
    return L.verify_startup(L.Sensor(regs.read, regs.reapply), c, c.sleep, interval=0.05, settle=1.0)


def test_yousefs_exact_failure_once_is_reported_and_reread_not_corrected():
    # first round: page_id 0x80, opr_mode 0x00 (as on Yousef's Pi); later reads are as expected
    regs = ScriptedRegs({"page_id": lambda i: 0x80 if i == 0 else 0x00, "opr_mode": lambda i: 0x00 if i == 0 else 0x08})
    v = verify(regs)
    a1 = v["attempts"][0]
    assert a1["result"] == {"chip_id": "ok", "page_id": "inconsistent", "opr_mode": "inconsistent", "unit_sel": "ok"}
    assert v["ok"] and len(v["attempts"]) == 2 and regs.reinit == 0 and not v["reinit_done"]
    page = [r for r in a1["reads"] if r["register"] == "page_id"]
    assert page[0]["value"] == "0x80" and "only in bit 7" in page[0]["hint"]      # recorded as read, with a hint
    assert [r["t_s"] for r in page] == pytest.approx([0.0, 0.05, 0.10, 0.15, 0.20])
    assert any("verified only on attempt 2" in w for w in v["warnings"])
    assert any("round 1 page_id = 0x80" in line for line in L.startup_lines(v))


def test_yousefs_exact_failure_persistent_fails_closed_after_one_reinit():
    regs = ScriptedRegs({"page_id": lambda i: 0x80, "opr_mode": lambda i: 0x00})
    v = verify(regs)
    assert not v["ok"] and regs.reinit == 1 and len(v["attempts"]) == 3
    assert v["diagnosis"] == "NOT verified: page_id persistent 0x80; opr_mode persistent 0x00"
    assert "set IMUPLUS mode again (once)" in v["attempts"][0]["action"] and v["attempts"][1]["action"] == ""


def test_config_mode_that_one_reinit_fixes_is_reported():
    regs = ScriptedRegs({"opr_mode": lambda i: 0x00}, after={"opr_mode": lambda i: 0x08})
    v = verify(regs)
    assert v["ok"] and regs.reinit == 1 and v["attempts"][0]["result"]["opr_mode"] == "persistent 0x00"
    assert any("did not hold" in w for w in v["warnings"]) and v["diagnosis"] == "verified after a retry (see warnings)"


def test_inconsistent_reads_never_trigger_writes_and_fail_closed():
    regs = ScriptedRegs({"page_id": lambda i: 0x80 if i % 2 else 0x00})
    v = verify(regs)
    assert not v["ok"] and regs.reinit == 0 and len(v["attempts"]) == 3
    assert v["diagnosis"] == "NOT verified: page_id inconsistent"


def test_wrong_chip_units_and_reserved_bits_are_not_hidden():
    for script, expect in (({"chip_id": lambda i: 0x00}, "chip_id persistent 0x00"),
                           ({"unit_sel": lambda i: 0x00}, "unit_sel persistent 0x00")):
        regs = ScriptedRegs(script)
        v = verify(regs)
        assert not v["ok"] and regs.reinit == 0 and expect in v["diagnosis"]   # never rewritten by the logger
    regs = ScriptedRegs({"opr_mode": lambda i: 0x88})                         # bit 7 set: not masked away
    v = verify(regs)
    assert not v["ok"] and "opr_mode persistent 0x88" in v["diagnosis"]


def test_read_errors_and_failed_reinit_are_recorded():
    regs = ScriptedRegs({"page_id": lambda i: OSError(121, "Remote I/O error") if i == 1 else 0x00})
    v = verify(regs)
    assert v["ok"] and v["attempts"][0]["result"]["page_id"] == "inconsistent"
    assert any(r["error"].startswith("OSError") for r in v["attempts"][0]["reads"])
    regs = ScriptedRegs({"opr_mode": lambda i: 0x00}, reapply_error=OSError(121, "Remote I/O error"))
    v = verify(regs)
    assert not v["ok"] and regs.reinit == 1 and "the write failed: OSError" in v["attempts"][0]["action"]


def test_startup_only_and_open_failure_save_a_report(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "STARTUP", {**L.STARTUP, "interval_s": 0.0, "settle_s": 0.0})
    monkeypatch.setattr(L, "OPEN", {**L.OPEN, "wait_s": 0.0})
    monkeypatch.setattr(L, "open_sensor", lambda bus, address: L.Sensor(fake_registers(), lambda: None))
    L.main(["--bus", "1", "--label", "A", "--startup-only", "--out", str(tmp_path)])
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].suffix == ".json" and json.loads(files[0].read_text())["ok"] is True

    def broken(bus, address):
        raise RuntimeError("bad chip id (0x00 != 0xa0)")
    monkeypatch.setattr(L, "open_sensor", broken)
    out = tmp_path / "fail"
    with pytest.raises(SystemExit, match="could not open the sensor"):
        L.main(["--bus", "1", "--label", "A", "--smoke", "--out", str(out)])
    rep = json.loads(next(out.glob("*startup*.json")).read_text())
    assert rep["ok"] is False and "bad chip id" in rep["diagnosis"] and not list(out.glob("*.csv"))
    assert len(rep["open_attempts"]) == 3                                # bounded: tried 3 times, then stopped


# ---------------------------------------------------------------- full program runs with Yousef's readings (mocked)
def _fast(monkeypatch):
    monkeypatch.setattr(L, "STARTUP", {**L.STARTUP, "interval_s": 0.0, "settle_s": 0.0})
    monkeypatch.setattr(L, "OPEN", {**L.OPEN, "wait_s": 0.0})
    monkeypatch.setattr(L, "SMOKE_PHASES", [("smoke", 0.2, "still")])
    monkeypatch.setattr("builtins.input", lambda prompt="": "")


def yousef_sensor(persistent):
    """Startup registers as on Yousef's Pi (CHIP_ID 0xA0, PAGE_ID 0x80, OPR_MODE 0x00, UNIT_SEL 0x80): in the first
    round only, or in every read; data reads as in fake_registers()."""
    data = fake_registers()
    n = {"page": 0, "mode": 0}

    def read(reg, size=1):
        if reg == L.REG_PAGE_ID:
            n["page"] += 1
            return bytes([0x80 if persistent or n["page"] == 1 else 0x00])
        if reg == L.REG_OPR_MODE:
            n["mode"] += 1
            return bytes([0x00 if persistent or n["mode"] == 1 else 0x08])
        return data(reg, size)
    return L.Sensor(read, lambda: None)


def test_yousefs_readings_once_do_not_block_the_smoke_test(tmp_path, monkeypatch):
    _fast(monkeypatch)
    monkeypatch.setattr(L, "open_sensor", lambda bus, address: yousef_sensor(False))
    L.main(["--bus", "1", "--label", "A", "--smoke", "--out", str(tmp_path)])
    csvs = list(tmp_path.glob("bno055_diag_A_smoke_*.csv"))
    assert len(csvs) == 1
    meta = json.loads(Path(str(csvs[0]) + ".meta.json").read_text())
    st = meta["startup_check"]
    assert st["ok"] and len(st["attempts"]) == 2 and any("attempt 2" in w for w in st["warnings"])
    bad = [r for r in st["attempts"][0]["reads"] if r["value"] != r["expected"]]
    assert {(r["register"], r["value"]) for r in bad} == {("page_id", "0x80"), ("opr_mode", "0x00")}


def test_yousefs_readings_every_time_fail_closed_with_a_report(tmp_path, monkeypatch):
    _fast(monkeypatch)
    monkeypatch.setattr(L, "open_sensor", lambda bus, address: yousef_sensor(True))
    with pytest.raises(SystemExit, match="could not be verified consistently"):
        L.main(["--bus", "1", "--label", "A", "--smoke", "--out", str(tmp_path)])
    assert not list(tmp_path.glob("*.csv"))
    rep = json.loads(next(tmp_path.glob("bno055_diag_A_startup_*.json")).read_text())
    assert rep["diagnosis"] == "NOT verified: page_id persistent 0x80; opr_mode persistent 0x00"
    assert rep["startup_check"]["reinit_done"] and len(rep["startup_check"]["attempts"]) == 3


def test_one_failed_driver_setup_is_retried_and_reported(tmp_path, monkeypatch):
    _fast(monkeypatch)
    calls = []

    def flaky(bus, address):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bad chip id (0x20 != 0xa0)")              # 0xa0 with bit 7 flipped
        return L.Sensor(fake_registers(), lambda: None)
    monkeypatch.setattr(L, "open_sensor", flaky)
    L.main(["--bus", "1", "--label", "A", "--smoke", "--out", str(tmp_path)])
    meta = json.loads(next(tmp_path.glob("*.csv.meta.json")).read_text())
    assert len(calls) == 2 and meta["startup_check"]["ok"]
    assert meta["startup_check"]["open_attempts"] == [{"attempt": 1, "error": "RuntimeError: bad chip id (0x20 != 0xa0)"}]


# ---------------------------------------------------------------- open_sensor bus selection (stub Adafruit modules)
import sys
import types


def _stub_adafruit(monkeypatch, with_extended=True):
    """Replace the Adafruit modules with small stubs, so open_sensor() can be checked without a Pi."""
    calls = {"extended": [], "board": 0, "writes": [], "modes": []}
    regs = {0x00: 0xA0, 0x07: 0x00, 0x3D: 0x08, 0x3B: 0x80}

    class Bus:
        def __init__(self, bus):
            self.bus = bus

    class ExtendedI2C(Bus):
        def __init__(self, bus):
            calls["extended"].append(bus)
            super().__init__(bus)

    class I2CDevice:
        def __init__(self, i2c, address):
            self.i2c, self.address = i2c, address

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def write_then_readinto(self, out, buf):
            buf[0] = regs[out[0]]

        def write(self, data):
            calls["writes"].append(bytes(data))

    class BNO055_I2C:
        def __init__(self, i2c, address=0x28):
            self.i2c, self._mode = i2c, None

        @property
        def mode(self):
            return self._mode

        @mode.setter
        def mode(self, m):
            calls["modes"].append(m)
            self._mode = m

    def board_i2c():
        calls["board"] += 1
        return Bus(1)
    monkeypatch.setitem(sys.modules, "adafruit_bno055", types.SimpleNamespace(BNO055_I2C=BNO055_I2C, IMUPLUS_MODE=0x08))
    monkeypatch.setitem(sys.modules, "adafruit_bus_device", types.ModuleType("adafruit_bus_device"))
    monkeypatch.setitem(sys.modules, "adafruit_bus_device.i2c_device", types.SimpleNamespace(I2CDevice=I2CDevice))
    monkeypatch.setitem(sys.modules, "board", types.SimpleNamespace(I2C=board_i2c))
    monkeypatch.setitem(sys.modules, "adafruit_extended_bus",
                        types.SimpleNamespace(ExtendedI2C=ExtendedI2C) if with_extended else None)
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    return calls


def test_open_sensor_uses_the_requested_bus_for_test_b(monkeypatch):
    calls = _stub_adafruit(monkeypatch)
    s = L.open_sensor(3, 0x28)                                           # the i2c3 bus number found on the Pi
    assert calls["extended"] == [3] and calls["board"] == 0 and calls["modes"] == [0x08]
    assert s.read(0x00)[0] == 0xA0 and L.verify_startup(s, Clock(), Clock().sleep, interval=0.0, settle=0.0)["ok"]
    s.reapply()
    assert calls["writes"] == [bytes([0x07, 0x00])] and calls["modes"] == [0x08, 0x08]


def test_bus_other_than_1_needs_the_extended_bus_package(monkeypatch):
    calls = _stub_adafruit(monkeypatch, with_extended=False)
    with pytest.raises(SystemExit, match="adafruit-extended-bus"):
        L.open_sensor(3, 0x28)                                           # never falls back to bus 1
    assert calls["board"] == 0
    L.open_sensor(1, 0x28)                                               # Test A path without the package
    assert calls["board"] == 1
