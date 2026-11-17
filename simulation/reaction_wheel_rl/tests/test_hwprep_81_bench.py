"""#81 suspicious-reading detection and the sensor-frame bench check, on SYNTHETIC files. The fault pattern copies the
real BNO055 bench log of 2026-11-15 (single readings near +-2040 with valid = 1); no real values are used. These
tests check the software only."""
import csv
import hashlib
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

from hwprep import dataio, imu, synthetic as S

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.load(open(ROOT / "configs" / "hwprep_v0.toml", "rb"))
HEADER = ["timestamp_ms", "phase", "valid", "roll_deg", "pitch_deg", "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
          "cal_system", "cal_gyro", "cal_accel"]
PHASES = ("stationary", "tilt_left", "fast_rotation")


def flipped(value):
    """What a reading on the BNO055 1/16 grid becomes when bit 15 of its register flips (used to BUILD fixtures)."""
    r = (int(round(value * 16)) & 0xFFFF) ^ 0x8000
    return (r - 0x10000 if r & 0x8000 else r) / 16


def bench_file(path, seconds=8.0, rate=99.0, spikes=(), invalid=(), pause_s=1.0, seed=0, synthetic=True):
    """Phases of smooth sensor-frame motion on the 1/16 grid; fast_rotation reaches about 600 deg/s.
    spikes: (phase, row, column) get bit 15 flipped; invalid: (phase, row) become valid = 0 with empty values.
    Writes a metadata file with synthetic = true unless synthetic is None."""
    rng = np.random.default_rng(seed)
    rows, t = [], 23_000.0
    for p, phase in enumerate(PHASES):
        n = int(seconds * rate)
        k = np.arange(n) / rate
        amp = (0.0, 12.0, 4.0)[p]
        roll = np.round((-1.6 + amp * np.sin(2 * np.pi * 0.25 * k)) * 16) / 16
        rate_x = np.round((amp * 2 * np.pi * 0.25 * np.cos(2 * np.pi * 0.25 * k) * (10 if p == 2 else 1)
                           + rng.normal(0, 0.5, n)) * 16) / 16
        rate_z = np.round((600 * np.sin(2 * np.pi * 2 * k) if p == 2 else np.zeros(n)) * 16) / 16
        for i in range(n):
            vals = {"roll_deg": roll[i], "pitch_deg": 0.125, "gyro_x_dps": rate_x[i], "gyro_y_dps": 0.0625,
                    "gyro_z_dps": rate_z[i]}
            for sp, si, col in spikes:
                if sp == phase and si == i:
                    vals[col] = flipped(vals[col])
            row = {"timestamp_ms": f"{t:.3f}", "phase": phase, "valid": "1", "cal_system": "2", "cal_gyro": "3",
                   "cal_accel": "1", **{c: repr(float(v)) for c, v in vals.items()}}
            if (phase, i) in invalid:
                row = {**{c: "" for c in HEADER}, "timestamp_ms": f"{t:.3f}", "phase": phase, "valid": "0"}
            rows.append(row)
            t += 1000.0 / rate
        t += pause_s * 1000.0
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, HEADER)
        w.writeheader()
        w.writerows(rows)
    if synthetic is not None:
        Path(str(path) + ".meta.json").write_text(json.dumps({"synthetic": synthetic}))
    return path


def edit(path, fn):
    rows = list(csv.reader(open(path)))
    fn(rows)
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)


# ---------------------------------------------------------------- the detector itself
def test_find_spikes_flags_isolated_jumps_only():
    t = np.arange(0, 2, 0.01)
    assert list(imu.find_spikes([0.0, 0.1, 0.2, -2042.0, 0.3, 0.4], 10.0)) == [3]
    assert imu.find_spikes(45 * np.sin(2 * np.pi * 2 * t), 10.0).size == 0                    # fast real motion
    assert imu.find_spikes(45 * 2 * np.pi * 2 * np.cos(2 * np.pi * 2 * t), 200.0).size == 0   # its rate, 565 deg/s
    assert imu.find_spikes(3000 * t, 10.0).size == 0                                          # very fast ramp
    assert imu.find_spikes(np.r_[np.zeros(50), 30 * np.ones(50)], 10.0).size == 0             # a step
    assert imu.find_spikes([0.0, 0.1, np.nan, 0.2, 0.3], 10.0).size == 0                      # a missing value
    assert imu.find_spikes([0.0, 1.0], 10.0).size == 0


def test_angle_wraparound_is_not_a_spike():
    jitter = [179.8, 179.9, -179.9, 179.9, 179.8, -179.7]
    assert imu.find_spikes(jitter, 10.0).size > 0                     # without the wrap it would be flagged
    assert imu.find_spikes(jitter, 10.0, period=360.0).size == 0
    assert list(imu.find_spikes([5.9375, 5.9375, -2042.0625, 5.9375, 5.9375], 10.0, period=360.0)) == [2]


# ---------------------------------------------------------------- bench check
def test_bench_report_finds_suspicious_readings_and_keeps_missing_rows_separate(tmp_path):
    spikes = [("tilt_left", 300, "roll_deg"), ("fast_rotation", 100, "gyro_x_dps"), ("fast_rotation", 500, "gyro_y_dps")]
    invalid = [("stationary", 50), ("fast_rotation", 200), ("fast_rotation", 201), ("fast_rotation", 101)]
    f = bench_file(tmp_path / "b.csv", spikes=spikes, invalid=invalid)
    before = hashlib.sha256(f.read_bytes()).hexdigest()
    rep = imu.bench_report(f, CFG)
    assert not rep["errors"] and rep["monotonic"]
    assert [(s["phase"], s["column"]) for s in rep["suspicious"]] == [(p, c) for p, _, c in spikes]
    for s in rep["suspicious"]:
        assert "outside the possible range" in " ".join(s["reasons"]) and "isolated jump" in s["reasons"][0]
        # the bit pattern is only named when the neighbours agree (not during fast motion); the hint is always bit 15
        assert s["bit_hypothesis"] == "bit 15" and abs(s["if_flipped"] - np.mean(s["neighbours"])) < 5
    # the spike next to a missing row is still found: neighbours are the nearest valid readings
    assert rep["invalid"] == 4 and [ph["invalid"] for ph in rep["phases"]] == [1, 0, 3]
    assert all(abs(ph["valid_rate_hz"] - 99.0) < 1.0 for ph in rep["phases"])
    assert all(ph["rate_hz"] > 98.5 for ph in rep["phases"])
    # the 1 s pauses between phases are reported as pauses, not as dropped samples
    assert [round(g["interval_ms"] / 100) for g in rep["phase_pauses"]] == [10, 10] and rep["gaps"] == []
    assert 7.9 < rep["longest_continuous_s"] < 8.1
    assert rep["phases"][0]["cal_system"] == {"2": 791}
    assert "NOT the bicycle's lean" in rep["note"] and "theta" not in json.dumps(rep)
    assert hashlib.sha256(f.read_bytes()).hexdigest() == before       # the file is only read
    vals = [float(r["gyro_x_dps"]) for r in csv.DictReader(open(f)) if r["gyro_x_dps"]]
    assert rep["suspicious"][1]["value"] in vals                     # reported as recorded, never repaired


def test_fast_motion_and_clean_files_have_no_suspicious_readings(tmp_path):
    rep = imu.bench_report(bench_file(tmp_path / "clean.csv"), CFG)
    assert rep["suspicious"] == [] and rep["invalid"] == 0 and rep["gaps"] == []
    assert max(abs(float(r["gyro_z_dps"])) for r in csv.DictReader(open(tmp_path / "clean.csv"))) > 550


def test_range_check_catches_what_the_jump_test_cannot(tmp_path):
    f = bench_file(tmp_path / "r.csv")

    def two_in_a_row_and_first_row(rows):
        k = rows[0].index("gyro_x_dps")
        for i in (1, 400, 401):
            rows[i][k] = repr(flipped(float(rows[i][k])))
    edit(f, two_in_a_row_and_first_row)
    rep = imu.bench_report(f, CFG)
    assert len(rep["suspicious"]) == 3
    assert all("outside the possible range +-2000" in s["reasons"] for s in rep["suspicious"])
    assert rep["suspicious"][0]["reasons"] == ["outside the possible range +-2000"]   # first row: no left neighbour


def test_within_phase_gaps_timestamps_and_empty_values(tmp_path):
    f = bench_file(tmp_path / "t.csv", pause_s=0.0)                  # no pauses: phases follow each other
    edit(f, lambda rows: [rows.pop(i) for i in (303, 302, 301)])    # three readings dropped inside the first phase
    rep = imu.bench_report(f, CFG)
    assert rep["phase_pauses"] == [] and len(rep["gaps"]) == 1 and rep["gaps"][0]["missing_estimate"] == 3
    assert rep["gaps"][0]["phase"] == "stationary"

    def faults(rows):
        rows[10][0] = rows[9][0]                                     # repeated timestamp
        rows[20][3] = ""                                             # valid = 1 but roll missing
        rows[30][0] = "nan"                                          # non-finite timestamp
    edit(f, faults)
    rep = imu.bench_report(f, CFG)
    assert any("repeated timestamps" in w for w in rep["warnings"])
    assert any("non-finite timestamp" in e for e in rep["errors"])
    assert rep["empty_values"]["roll_deg"] == 1

    edit(f, lambda rows: rows[40].__setitem__(0, "1.000"))         # time goes backwards
    assert any("backwards" in e for e in imu.bench_report(f, CFG)["errors"])


def test_data_source_label_and_bad_files(tmp_path):
    assert imu.bench_report(bench_file(tmp_path / "s.csv"), CFG)["data_source"] == "SYNTHETIC test fixture"
    rec = imu.bench_report(bench_file(tmp_path / "r.csv", synthetic=None), CFG)
    assert rec["synthetic"] is None and rec["data_source"] == "recorded file (no metadata file)"
    empty = tmp_path / "empty.csv"
    empty.write_text(",".join(HEADER) + "\n")
    assert imu.bench_report(empty, CFG)["errors"] == ["no samples (header only)"]
    nots = tmp_path / "no_time.csv"
    nots.write_text("phase,roll_deg\nx,1.0\n")
    assert "no timestamp column" in imu.bench_report(nots, CFG)["errors"][0]
    novalid = tmp_path / "novalid.csv"
    novalid.write_text("timestamp_ms,roll_deg\n" + "".join(f"{1000 + 10 * i},1.0\n" for i in range(20)))
    assert "no valid column" in imu.bench_report(novalid, CFG)["warnings"][0]


# ---------------------------------------------------------------- #81 stream check (contract files)
def test_stream_report_counts_corrupted_samples_as_unusable(tmp_path):
    p = S.imu_stream(tmp_path / "s.csv")
    base = imu.stream_report(dataio.load(p), CFG)
    assert base["spikes"] == [] and base["spike_samples"] == 0
    k = None

    def spike(rows):
        nonlocal k
        k = rows[0].index("theta_dot_deg_s")
        rows[2001][k] = repr(float(rows[2001][k]) - 2048.0)          # a corrupted reading with valid = 1
    edit(p, spike)
    ds = dataio.load(p)
    assert ds.ok                                                     # passes the plausibility range of the contract...
    rep = imu.stream_report(ds, CFG)
    assert [s["quantity"] for s in rep["spikes"]] == ["theta_dot"] and rep["spike_samples"] == 1   # ...but is reported
    assert math.isclose(rep["usable_fraction"], base["usable_fraction"] - 1 / rep["samples"])


def test_stream_spike_next_to_a_missing_sample_is_found(tmp_path):
    p = S.imu_stream(tmp_path / "s.csv", nan_at=(20.0,), invalid_at=())

    def spike(rows):
        k, th = rows[0].index("theta_dot_deg_s"), rows[0].index("theta_deg")
        i = next(j for j, r in enumerate(rows[1:], 1) if r[th] == "nan")
        rows[i][k] = "nan"                                           # the whole sample is missing
        rows[i + 1][k] = repr(float(rows[i + 1][k]) - 2048.0)        # the sample right after it
    edit(p, spike)
    rep = imu.stream_report(dataio.load(p), CFG)
    assert rep["spike_samples"] == 1 and rep["non_finite_samples"] == 1


def test_cli_imu_bench(tmp_path):
    f = bench_file(tmp_path / "b.csv", spikes=[("tilt_left", 10, "roll_deg")])
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "hwprep.py"), "imu-bench", str(f)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "suspicious roll_deg" in r.stdout and "hypothesis only" in r.stdout
    assert "SYNTHETIC test fixture" in r.stdout and "NOT the bicycle's lean" in r.stdout
