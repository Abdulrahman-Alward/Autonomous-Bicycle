"""#86 motor-data acceptance check on SYNTHETIC files: run count, both directions, 100 Hz, sign convention, body
clamped, real data, metadata completeness, the blank template and the CLI. These tests check the software only."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hwprep import acceptance as A, synthetic as S

ROOT = Path(__file__).resolve().parents[1]
REAL_KINDS = ("steps_pos", "steps_neg", "ramp", "reversal", "spin_down")
TEMPLATE = ROOT / "docs" / "templates" / "motor_run_TEMPLATE.csv"


def runs(folder, sets=2, kinds=REAL_KINDS):
    out = []
    for k in range(sets):
        out += S.motor_runs(folder, kinds=kinds, seed=10 + k, suffix=f"_{k}")
    return out


def mark_real(paths):
    for p in paths:
        m = Path(str(p) + ".meta.json")
        doc = json.loads(m.read_text())
        doc["synthetic"] = False
        m.write_text(json.dumps(doc))
    return paths


def edit_csv(path, fn):
    rows = list(csv.reader(open(path)))
    header, body = rows[0], rows[1:]
    header, body = fn(header, body)
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows([header] + body)


def test_synthetic_runs_meet_everything_except_real_data(tmp_path):
    res = A.check_motor_runs(runs(tmp_path))
    c = res["criteria"]
    assert [k for k, v in c.items() if not v["met"]] == ["real_data"]
    assert not res["pass_86"] and "never satisfy" in res["note"]
    assert all(r["rate_hz"] == pytest.approx(100.0) for r in res["runs"])


def test_ten_real_runs_in_both_directions_pass(tmp_path):
    res = A.check_motor_runs(mark_real(runs(tmp_path)))
    assert res["pass_86"], A.summary_lines(res)
    assert "6 runs drive the wheel forward, 6 backward" in res["criteria"]["both_directions"]["detail"]


def test_too_few_runs_and_one_direction(tmp_path):
    few = A.check_motor_runs(mark_real(runs(tmp_path / "few", sets=1)))
    assert not few["criteria"]["at_least_10_runs"]["met"]
    one = A.check_motor_runs(mark_real(runs(tmp_path / "one", sets=10, kinds=("steps_pos",))))
    assert one["criteria"]["at_least_10_runs"]["met"] and not one["criteria"]["both_directions"]["met"]


def test_slow_sampling_is_refused(tmp_path):
    paths = mark_real(runs(tmp_path))
    edit_csv(paths[0], lambda h, b: (h, b[::2]))                          # 50 Hz
    res = A.check_motor_runs(paths)
    assert not res["criteria"]["sampled_100_hz"]["met"] and "steps_pos_0" in res["criteria"]["sampled_100_hz"]["detail"]
    assert any("timestamps give 50.0 Hz" in w for r in res["runs"] for w in r.get("warnings", []))


def test_reversed_sign_is_detected(tmp_path):
    paths = mark_real(runs(tmp_path))

    def flip(h, b):
        k = h.index("omega_rad_s")
        for row in b:
            row[k] = repr(-float(row[k]))
        return h, b
    for p in paths[:2]:                                                   # a forward and a backward step run
        edit_csv(p, flip)
    res = A.check_motor_runs(paths)
    d = res["criteria"]["sign_convention"]
    assert not d["met"] and "steps_pos_0" in d["detail"] and "steps_neg_0" in d["detail"]


def test_pwm_counts_and_rpm_units_are_accepted(tmp_path):
    paths = mark_real(runs(tmp_path))

    def to_pwm_rpm(h, b):
        kc, kw = h.index("cmd_duty"), h.index("omega_rad_s")
        for row in b:
            row[kc] = repr(round(float(row[kc]) * 255))
            row[kw] = repr(float(row[kw]) * 60 / (2 * 3.141592653589793))
        h[kc], h[kw] = "cmd_pwm", "omega_rpm"
        return h, b
    edit_csv(paths[0], to_pwm_rpm)
    m = Path(str(paths[0]) + ".meta.json")
    doc = json.loads(m.read_text())
    doc["pwm_full_scale"] = 255
    m.write_text(json.dumps(doc))
    assert A.check_motor_runs(paths)["pass_86"]


def test_incomplete_metadata_and_real_prbs_are_refused(tmp_path):
    paths = mark_real(runs(tmp_path) + S.motor_runs(tmp_path, kinds=("prbs",), suffix="_x"))
    m = Path(str(paths[0]) + ".meta.json")
    doc = json.loads(m.read_text())
    doc.update(run_id="step_a", source="", driver_zero_duty="off")
    m.write_text(json.dumps(doc))
    res = A.check_motor_runs(paths)
    errs = {r["run_id"]: " ".join(r["errors"]) for r in res["runs"]}
    assert "metadata values empty: ['source']" in errs["step_a"] and "driver_zero_duty" in errs["step_a"]
    assert "'prbs' is not one of" in errs["prbs_x"]                      # rapidly alternating commands: synthetic only
    assert not res["criteria"]["files_valid"]["met"] and not res["pass_86"]


def test_body_must_be_clamped(tmp_path):
    paths = mark_real(runs(tmp_path))
    m = Path(str(paths[3]) + ".meta.json")
    doc = json.loads(m.read_text())
    doc["body_clamped"] = False
    m.write_text(json.dumps(doc))
    assert not A.check_motor_runs(paths)["criteria"]["body_clamped"]["met"]


def test_blank_template_is_complete_but_never_accepted():
    from hwprep.contracts import MOTOR_RUN
    meta = json.loads(Path(str(TEMPLATE) + ".meta.json").read_text())
    assert set(MOTOR_RUN.meta_required) <= set(meta) and meta["synthetic"] is False
    header = TEMPLATE.read_text().strip().split(",")
    assert {"t_s", "cmd_duty", "omega_rad_s"} <= set(header)
    res = A.check_motor_runs([TEMPLATE])
    err = " ".join(res["runs"][0]["errors"])
    assert "fewer than 2 samples" in err and "metadata values empty" in err and not res["pass_86"]


def test_cli_reports_criteria_and_exit_code(tmp_path):
    paths = runs(tmp_path)
    cmd = [sys.executable, str(ROOT / "scripts" / "hwprep.py"), "motor-data", *map(str, paths)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1 and "[NOT met] real_data" in r.stdout and "[met] at_least_10_runs" in r.stdout
    mark_real(paths)
    assert subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).returncode == 0
