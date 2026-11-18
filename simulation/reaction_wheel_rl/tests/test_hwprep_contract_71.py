"""#71 IMU-to-controller data contract: imu_frame (Layer A) and imu_stream v1 (Layer B), backward compatibility with
imu_stream v0, the Layer B and command-log writers, and a read-only round trip of the Test U4 recording. SOFTWARE
TESTS ONLY (synthetic data, mocks, a recorded bench file); nothing here validates hardware or the bicycle mapping."""
import csv
import hashlib
import json
import math
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hwprep import bno055 as B, contracts, controller_io as C, dataio, imu, synthetic as S, uart_link as U

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.load(open(ROOT / "configs" / "hwprep_v0.toml", "rb"))
U4 = ROOT / "pi_tools/test_results/test_U4/bno055_uart_U4_20261117_112400.csv"
U4_SHA = "3ba17ee861ec4d7c46a75bac0ee8844da0ede84b9bc46d0f3b6f58abd0cdd48e"
HAVE_V2 = (ROOT / "runs/ppo/v2_main/seed_2/selected.zip").exists()
MAP = B.Bno055Mapping(0.0, 1)
V0_COLUMNS = ["t", "seq", "t_avail", "theta", "theta_dot", "valid", "ax", "ay", "az", "gx", "gy", "gz"]


def raw(gx=0.0, pitch=0.0):
    return struct.pack("<6h", round(gx * 16), 0, 0, 0, 0, round(pitch * 16))


class Mock:
    name = "mock"

    def __init__(self):
        self.calls = 0

    def reset(self):
        pass

    def act(self, obs):
        self.calls += 1
        return np.array([0.05], dtype=np.float32)


def records(wheel, frames):
    spec = C.spec_for("v2")
    gate = C.CommandGate(CFG["command"]["limit"], CFG["command"]["rate_limit_per_step"], spec.history)
    ctrl = Mock()
    p = U.UartMotorOffPipeline(ctrl, spec, gate, U.UartFrameValidator(MAP, CFG), wheel)
    return [p.step(f) for f in frames], ctrl


def scenario():
    """5 distinct frames, 1 reused repeat, 1 stale repeat (third identical), then a failed read."""
    fr = [U.UartFrame(0.01 * k, 0.01 * k + 0.0022, raw(0.0, 1.0 + 0.0625 * (k % 2)), seq=k) for k in range(5)]
    same = fr[-1].raw
    fr += [U.UartFrame(0.05, 0.0522, same, attempts=2, seq=5), U.UartFrame(0.06, 0.0622, same, seq=6),
           U.UartFrame(0.07, 0.0722, None, 2, "StatusReply: 0xEE 0x07", seq=7)]
    return fr


# ---------------------------------------------------------------- contract definitions and compatibility
def test_imu_stream_v1_adds_only_optional_columns_and_v0_files_stay_valid(tmp_path):
    c = contracts.IMU_STREAM
    assert c.version == "v1" and c.accepted_versions == ("v0", "v1")
    assert [f.name for f in c.fields[:12]] == V0_COLUMNS
    assert all(not f.required for f in c.fields[12:])
    cols = {"t": np.arange(5) * 0.01, "theta": np.zeros(5), "theta_dot": np.zeros(5), "valid": np.ones(5)}
    p = dataio.write(tmp_path / "v0.csv", "imu_stream", cols, S._meta(**S.IMU_META))
    ds = dataio.load(p)
    assert json.loads(dataio.meta_path(p).read_text())["contract_version"] == "v0"
    assert ds.ok and not any("contract_version" in w for w in ds.warnings)


def test_known_angle_and_sweep_contracts_keep_the_v0_columns():
    for c in (contracts.IMU_KNOWN_ANGLES, contracts.IMU_SWEEP):
        assert [f.name for f in c.fields][:12] == V0_COLUMNS and c.version == "v0"
        assert not {"repeated", "stale", "omega", "omega_ok"} & {f.name for f in c.fields}


def test_v1_requires_its_metadata_when_writing_and_loading(tmp_path):
    cols = {"t": np.arange(3) * 0.01, "theta": np.zeros(3), "theta_dot": np.zeros(3)}
    with pytest.raises(ValueError):
        dataio.write(tmp_path / "a.csv", "imu_stream", cols, S._meta(**S.IMU_META), version="v1")
    p = dataio.write(tmp_path / "b.csv", "imu_stream", cols, S._meta(**S.IMU_META))
    m = json.loads(dataio.meta_path(p).read_text())
    m["contract_version"] = "v1"
    dataio.meta_path(p).write_text(json.dumps(m))
    ds = dataio.load(p)
    assert not ds.ok and any("omega_source" in e for e in ds.errors) and any("stale_limit_status" in e
                                                                             for e in ds.errors)
    m["contract_version"] = "v7"
    dataio.meta_path(p).write_text(json.dumps(m))
    assert any("contract_version 'v7'" in w for w in dataio.load(p).warnings)
    with pytest.raises(ValueError):
        dataio.write(tmp_path / "c.csv", "imu_stream", cols, S._meta(**S.IMU_META), version="v9")


def test_text_columns_round_trip_and_are_checked(tmp_path):
    cols = {"t": np.arange(3) * 0.01, "theta": np.zeros(3), "theta_dot": np.zeros(3)}
    p = dataio.write(tmp_path / "a.csv", "imu_stream", cols, S._meta(**S.IMU_META), text={"flag": ["", "x, y", ""]})
    ds = dataio.load(p)
    assert ds.text["flag"] == ["", "x, y", ""] and not any("unrecognised" in w for w in ds.warnings)
    with pytest.raises(ValueError):
        dataio.write(tmp_path / "b.csv", "imu_stream", cols, S._meta(**S.IMU_META), text={"note": ["", "", ""]})
    with pytest.raises(ValueError):
        dataio.write(tmp_path / "c.csv", "imu_stream", cols, S._meta(**S.IMU_META), text={"flag": [""]})


def test_contract_docs_show_versions_and_v1_metadata():
    md = contracts.markdown()
    assert "## `imu_frame` v1" in md and "## `imu_stream` v1" in md and "## `imu_sweep` v0" in md
    assert "Also required in v1 files: `transport`" in md and "Accepted versions: v0, v1" in md
    assert "not proof that the sensor stopped" in md and "not confirmed stale sensor data" in md
    assert (ROOT / "docs/data_contracts_v0.md").read_text() == md          # the committed doc is regenerated


# ---------------------------------------------------------------- Layer A (imu_frame)
def _frame_file(tmp_path, rows, meta=None):
    p = tmp_path / "frames.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "t_start_s", "t_end_s", "acq_ok", "attempts", "gyro_x_dps", "pitch_deg", "raw_hex", "error"])
        w.writerows(rows)
    dataio.meta_path(p).write_text(json.dumps(meta or {"interface": "uart", "port": "/dev/serial0", "baud": 115200,
                                                        "clock": "time.monotonic()", "rate_hz_target": 100.0,
                                                        "retry_overrun": True, "synthetic": True}))
    return p


def test_layer_a_frames_are_cross_checked_against_their_raw_bytes(tmp_path):
    good = [[k, 0.01 * k, 0.01 * k + 0.002, 1, 1, 0.5, 1.0, raw(0.5, 1.0).hex(), ""] for k in range(3)]
    assert U.load_frames(_frame_file(tmp_path, good)).ok
    bad = [r[:] for r in good]
    bad[1][6] = 2.0                                                          # decoded pitch disagrees with the bytes
    bad[2][7] = "abcd"                                                       # not 12 bytes
    (tmp_path / "b").mkdir()
    ds = U.load_frames(_frame_file(tmp_path / "b", bad))
    assert any("differ from raw_hex" in e for e in ds.errors) and any("not 12 bytes" in e for e in ds.errors)


def test_layer_a_needs_monotonic_time_and_its_metadata(tmp_path):
    rows = [[0, 0.02, 0.022, 1, 1, 0.0, 1.0, raw(0, 1.0).hex(), ""], [1, 0.01, 0.012, 1, 1, 0.0, 1.0,
                                                                        raw(0, 1.0).hex(), ""]]
    ds = U.load_frames(_frame_file(tmp_path, rows, {"interface": "uart"}))
    assert any("backwards" in e for e in ds.errors) and any("'baud' missing" in e for e in ds.errors)


# ---------------------------------------------------------------- Layer B writer
def test_layer_b_separates_identical_values_from_stale_and_wheel_availability(tmp_path):
    recs, _ = records(U.AssumedWheelAtRest(), scenario())
    p = U.write_layer_b(recs, tmp_path / "s.csv", MAP, CFG, U.AssumedWheelAtRest(), "unit test", True)
    ds = dataio.load(p)
    assert ds.ok, ds.errors
    assert ds.meta["contract_version"] == "v1" and ds.meta["mapping_verified"] is False
    assert "provisional" in ds.meta["stale_limit_status"] and ds.meta["stale_limit_s"] == pytest.approx(0.02)
    assert ds.meta["omega_assumed"] is True and "ASSUMED" in ds.meta["omega_source"]
    assert list(ds["repeated"]) == [0, 0, 0, 0, 0, 1, 1, 0]
    assert list(ds["valid"]) == [0, 0, 1, 1, 1, 1, 0, 0]                     # acquiring x2; reused repeat is valid
    assert list(ds["stale"]) == [0, 0, 0, 0, 0, 0, 1, 0]                     # only the rule outcome is "stale"
    assert list(ds["attempts"]) == [1, 1, 1, 1, 1, 2, 1, 2]
    assert ds.units["age"] == "ms"                                           # written in ms, loaded in SI (s)
    assert ds["age"][5] == pytest.approx(0.0122) and ds["age"][6] == pytest.approx(0.0222)   # from the FIRST read
    assert np.isnan(ds["theta"][6]) and np.isnan(ds["theta"][7]) and math.isfinite(ds["theta"][5])
    assert ds.text["flag"][6].startswith("stale input (repeated frame)") and "UART read failed" in ds.text["flag"][7]
    assert ds.text["flag"][4] == "" and list(ds["seq"]) == list(range(8))


def test_unavailable_wheel_keeps_imu_rows_valid_but_never_calls_the_controller(tmp_path):
    recs, ctrl = records(U.UnavailableWheel(), scenario()[:5])
    p = U.write_layer_b(recs, tmp_path / "s.csv", MAP, CFG, U.UnavailableWheel(), "unit test", True)
    ds = dataio.load(p)
    assert ds.ok and ctrl.calls == 0
    assert list(ds["valid"]) == [0, 0, 1, 1, 1] and list(ds["omega_ok"]) == [0] * 5
    assert ds.meta["omega_assumed"] is False and ds.meta["omega_source"].startswith("unavailable")
    q = U.write_command_log(recs, tmp_path / "c.csv", MAP, CFG, "mock", "unit test", True)
    cl = dataio.load(q)
    assert cl.ok and np.all(cl["sent"] == 0) and np.all(cl["actuated"] == 0) and cl.meta["motor_enabled"] is False


def test_writers_never_overwrite_and_refuse_an_actuated_record(tmp_path):
    recs, _ = records(U.AssumedWheelAtRest(), scenario()[:5])
    U.write_layer_b(recs, tmp_path / "s.csv", MAP, CFG, U.AssumedWheelAtRest(), "t", True)
    with pytest.raises(FileExistsError):
        U.write_layer_b(recs, tmp_path / "s.csv", MAP, CFG, U.AssumedWheelAtRest(), "t", True)
    recs[-1].actuated = 0.1
    with pytest.raises(C.MotorEnableRefused):
        U.write_command_log(recs, tmp_path / "c.csv", MAP, CFG, "mock", "t", True)


# ---------------------------------------------------------------- Test U4 round trip (read only)
def _u4():
    if not U4.exists() or hashlib.sha256(U4.read_bytes()).hexdigest() != U4_SHA:
        pytest.skip("Test U4 recording not available (or changed)")
    return U4


def test_u4_is_a_valid_layer_a_file():
    ds = U.load_frames(_u4())
    assert ds.ok and len(ds["t_start"]) == 72000
    assert not any("unrecognised" in w for w in ds.warnings)


@pytest.mark.skipif(not HAVE_V2, reason="frozen v2 seed 2 not present")
def test_u4_replay_round_trip_through_layer_b_and_the_81_check(tmp_path):
    p = _u4()
    ctrl, spec = C.load_controller("v2", 2)
    m = B.Bno055Mapping(B.zero_from_phase(p, "stationary", CFG), 1)
    r = U.replay_recording(p, m, CFG, ctrl, spec, U.AssumedWheelAtRest(), True, out_dir=tmp_path / "out",
                           controller_name="v2 seed 2")
    assert len(r["written"]) == 4
    st = dataio.load(tmp_path / "out/imu_stream_stationary.csv")
    ti = dataio.load(tmp_path / "out/imu_stream_slow_tilt.csv")
    assert st.ok and ti.ok and st.meta["synthetic"] is False
    assert int(st["valid"].sum()) == 59930 and int(ti["valid"].sum()) == 11992
    assert int(st["stale"].sum()) == 22 and int(ti["stale"].sum()) == 0
    assert int(st["repeated"].sum()) == 1235 and int(ti["repeated"].sum()) == 102
    assert int(((st["repeated"] == 1) & (st["valid"] == 1)).sum()) > 1000            # identical is not stale
    assert np.nanmax(st["age"][st["valid"] == 1]) <= 0.020 + 1e-9                   # every used frame: <= 20 ms
    rep = imu.stream_report(st, CFG)
    assert rep["samples"] == 60000 and rep["missing_by_seq_total"] == 0 and rep["flagged_invalid"] == 70
    for ph in ("stationary", "slow_tilt"):
        cl = dataio.load(tmp_path / f"out/command_log_{ph}.csv")
        assert cl.ok and np.all(cl["actuated"] == 0) and np.all(np.abs(cl["sent"]) <= CFG["command"]["limit"] + 1e-9)


@pytest.mark.skipif(not HAVE_V2, reason="frozen v2 seed 2 not present")
def test_cli_uart_replay_writes_the_contract_files(tmp_path):
    p = tmp_path / "rec.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "seq", "t_start_s", "t_end_s", "acq_ok", "raw_hex", "attempts", "error", "suspect",
                    "pitch_deg", "gyro_x_dps"])
        for k in range(20):
            pitch = 1.0 + 0.0625 * (k % 2)
            w.writerow(["stationary", k, 0.01 * k, 0.01 * k + 0.002, 1, raw(0.0, pitch).hex(), 1, "", 0, pitch, 0.0])
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "scripts/hwprep.py"), "uart-replay", str(p), "--zero-phase", "stationary",
           "--out", str(out), "--json"]
    res = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout)
    assert res["controller_calls"] == 0 and len(res["written"]) == 2 and res["latches"] == 1
    ds = dataio.load(out / "imu_stream_stationary.csv")                    # stops at the first latch (no reset)
    assert ds.ok and list(ds["valid"]) == [0, 0, 1] and int(ds["omega_ok"].sum()) == 0
