"""#65 (#85-#88) calibration preparation on SYNTHETIC fixtures with a known truth: measured-parameter entry, run
validation and split, step analysis, least-squares estimation, MAE/RMSE on validation runs, candidate file, run-once
and approval guards, timing analysis (#87). These tests check the software, not the prototype."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hwprep import calibration as K, dataio, synthetic as S, timing

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs" / "measured_params_template.toml"
PARAMS_DIR = ROOT.parent / "reaction_wheel_prototype" / "params"


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("cal")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PARAMS_DIR.glob("*")}
    m = S.calibration_manifest(d, measured={"I_m": (1.0e-5, "kg m^2"), "N": (1.0, "-")})
    rep = K.run_pipeline(m, d / "out")
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PARAMS_DIR.glob("*")}
    return d, m, rep, before, after


def test_template_is_empty_and_complete():
    from rwrl._rwp import rwp
    entries, errors, warnings = K.load_measured(TEMPLATE)
    assert entries == {} and errors == [] and any("template" in w for w in warnings)
    keys = set(__import__("tomllib").loads(TEMPLATE.read_text())["params"])
    assert keys == set(rwp.params.UNITS) - {"g", "eps_c"}                  # every physical parameter, no model constants


def test_measured_entries_are_validated(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text('[params.m]\nvalue = 0.9\nunit = "g"\nstatus = "measured"\nmethod = "scale"\nsource = "x"\n'
                 '[params.R]\nvalue = -1\nunit = "ohm"\nstatus = "guess"\nmethod = ""\nsource = ""\n'
                 '[params.h]\nvalue = 0.1\nunit = "m"\nstatus = "CAD"\nmethod = "cad"\nsource = "x"\n'
                 '[params.J_pivot]\nvalue = 0.001\nunit = "kg m^2"\nstatus = "measured"\nmethod = "period"\nsource = "x"\n')
    _, errors, _ = K.load_measured(p)
    text = " ".join(errors)
    assert "unit 'g'" in text and "status 'guess'" in text and "method and source" in text and "positive" in text
    assert "parallel-axis" in text                                     # J_pivot < m h^2 is impossible


def test_split_is_by_run_and_never_overlaps(demo):
    _, _, rep, _, _ = demo
    s = rep["split"]
    assert set(s.values()) == {"calibration", "validation"} and len(s) == 6
    runs = [dataio.load(p, "motor_run") for p in sorted((demo[0] / "runs").glob("*.csv"))]
    with pytest.raises(ValueError):
        K.split_runs(runs[:1])
    runs[0].meta["split"] = "validation"
    assert K.split_runs(runs)[runs[0].meta["run_id"]] == "validation"   # metadata wins


def test_step_analysis_on_known_steps(demo):
    ds = dataio.load(demo[0] / "runs" / "motor_steps_pos.csv", "motor_run")
    steps = K.step_analysis(ds)
    up = [s for s in steps if s["cmd_to"] > s["cmd_from"]]
    assert len(steps) == 5 and [s["cmd_to"] for s in up] == [0.02, 0.06, 0.2, 0.5]
    assert up[-1]["omega_ss"] > up[-2]["omega_ss"] > 10 and abs(up[0]["omega_ss"]) < 2   # 0.02 is below the deadband


def test_estimation_recovers_the_synthetic_truth(demo):
    _, _, rep, _, _ = demo
    v, truth = rep["fitted"]["values"], S.MOTOR_TRUTH
    for k in ("K_t", "R", "I_w"):
        assert v[k] == pytest.approx(truth[k], rel=0.03), k
    assert v["deadband"] == pytest.approx(truth["deadband"], abs=0.005)
    assert v["tau_c"] == pytest.approx(truth["tau_c"], rel=0.1)
    assert "lag_tau" in rep["fitted"]["not_identifiable"]               # 10 ms lag cannot be seen in these runs
    e = rep["validation_errors"]
    assert e["candidate"]["omega_rmse"] < 0.05 * e["illustrative"]["omega_rmse"]
    assert set(e["candidate"]["per_run"]) == {k for k, s in rep["split"].items() if s == "validation"}


def test_statuses_and_candidate_file(demo):
    d, _, rep, before, after = demo
    st = rep["status"]
    assert st["I_m"] == "measured" and st["K_t"] == "estimated" and st["m"] == "illustrative"
    assert rep["label"] == "SYNTHETIC DEMO - NOT A CALIBRATION" and rep["candidate_role"] == "prototype-illustrative"
    from rwrl._rwp import rwp
    p = rwp.load(d / "out" / "candidate_params.toml")
    assert p.status["K_t"] == "calc" and "ESTIMATED" in p.source["K_t"] and p.status["m"] == "illustrative"
    assert "actuator_estimates" in p.extra
    assert before == after                                              # rwp/params/ untouched, nothing added
    md = (d / "out" / "report.md").read_text()
    assert "MAE" in md and "RMSE" in md and "NOT IDENTIFIED" in md and "SYNTHETIC" in md


def test_pipeline_guards(demo, tmp_path):
    d, m, _, _, _ = demo
    with pytest.raises(FileExistsError):
        K.run_pipeline(m, d / "out")                                    # never overwrites an earlier result
    real = tmp_path / "real"
    man = S.calibration_manifest(real)
    for meta in (real / "runs").glob("*.meta.json"):
        doc = json.loads(meta.read_text())
        doc["synthetic"] = False
        meta.write_text(json.dumps(doc))
    with pytest.raises(PermissionError):
        K.run_pipeline(man, real / "out")                               # real data must be approved first
    meta = real / "runs" / "motor_ramp.csv.meta.json"
    doc = json.loads(meta.read_text())
    doc["body_clamped"] = False
    meta.write_text(json.dumps(doc))
    man.write_text(man.read_text().replace("approved = false", "approved = true"))
    with pytest.raises(ValueError, match="body_clamped"):
        K.run_pipeline(man, real / "out2")
    (real / "runs" / "motor_ramp.csv").write_text("t_s,cmd_duty\n0,0\n")
    with pytest.raises(ValueError, match="invalid inputs"):
        K.run_pipeline(man, real / "out3")


def test_measured_values_are_not_refitted(tmp_path):
    man = S.calibration_manifest(tmp_path, measured={"K_t": (0.034, "N m/A")})
    rep = K.run_pipeline(man, tmp_path / "out")
    assert "K_t" not in rep["fitted"]["values"] and rep["status"]["K_t"] == "measured"
    assert rep["fitted"]["values"]["R"] == pytest.approx(S.MOTOR_TRUTH["R"], rel=0.03)


# ---------------------------------------------------------------- #87 timing
def test_timing_trials(tmp_path):
    rep = timing.trials_report(dataio.load(S.timing_trials(tmp_path / "t.csv")))
    assert rep["pass_87"] and rep["trials"] == 25 and rep["negative_latencies"] == 0
    e = rep["end_to_end"]
    assert 7.5 < e["mean_ms"] < 18.5 and e["max_ms"] <= 18.5 and rep["delay_steps"]["max_steps"] == 2
    assert rep["proposed_training_delay_range_steps"] == [1, 3] and "PROPOSAL" in rep["proposal_note"]
    few = timing.trials_report(dataio.load(S.timing_trials(tmp_path / "f.csv", n=10)))
    assert not few["pass_87"] and not few["enough_trials"]


def test_timing_detects_clock_errors(tmp_path):
    p = S.timing_trials(tmp_path / "t.csv")
    rows = p.read_text().splitlines()
    cells = rows[3].split(",")
    cells[2] = str(float(cells[1]) - 1.0)                               # command before the sensor sample
    rows[3] = ",".join(cells)
    p.write_text("\n".join(rows) + "\n")
    rep = timing.trials_report(dataio.load(p))
    assert rep["negative_latencies"] == 1 and not rep["pass_87"]


def test_loop_jitter():
    t = np.cumsum(np.r_[0, np.full(99, 0.01), 0.03, np.full(50, 0.01)])
    j = timing.loop_jitter(t, 0.01)
    assert j["late_over_2_periods"] == 1 and j["max_ms"] == pytest.approx(30)


# ---------------------------------------------------------------- #65 acceptance (all criteria together)
def _real_inputs(folder, measured=True, response=True, approved=True):
    """10 runs, timing trials and (optionally) the required measured parameters, all flagged as real. The numbers are
    still SYNTHETIC: this tests the software path for real data, it is not a calibration."""
    from hwprep import acceptance as A
    runs = []
    for k in range(2):
        runs += S.motor_runs(folder / "runs", kinds=("steps_pos", "steps_neg", "ramp", "reversal", "spin_down"),
                             seed=20 + k, suffix=f"_{k}")
    tpath = S.timing_trials(folder / "timing_trials.csv")
    if not response:
        rows = [r.split(",")[:3] for r in tpath.read_text().splitlines()]
        tpath.write_text("\n".join(",".join(r) for r in rows) + "\n")
    for p in runs + [tpath]:
        m = Path(str(p) + ".meta.json")
        doc = json.loads(m.read_text())
        doc["synthetic"] = False
        m.write_text(json.dumps(doc))
    lines = ["[calibration]", 'name = "software_test"', 'motor_runs = ["runs/*.csv"]',
             'timing_trials = "timing_trials.csv"', f"approved = {'true' if approved else 'false'}"]
    if measured:
        ill = K.illustrative()
        vals = {k: getattr(ill, k) for k in A.REQUIRED_MEASURED}
        vals["I_w"] = S.MOTOR_TRUTH["I_w"]
        body = ["[meta]", "template = false", ""]
        for k, v in vals.items():
            body += [f"[params.{k}]", f"value = {v!r}", f'unit = "{__import__("rwrl._rwp", fromlist=["rwp"]).rwp.params.UNITS[k]}"',
                     'status = "measured"', 'method = "SOFTWARE TEST"', 'source = "test_hwprep_65"', ""]
        (folder / "measured_params.toml").write_text("\n".join(body))
        lines.append('measured_params = "measured_params.toml"')
    (folder / "manifest.toml").write_text("\n".join(lines) + "\n")
    return folder / "manifest.toml"


def test_check_65_reports_every_missing_input(tmp_path):
    from hwprep import acceptance as A
    man = S.calibration_manifest(tmp_path)                                # synthetic runs only, nothing measured
    res = A.check_65(man)
    c = res["criteria"]
    assert not res["pass_65"] and res["status"].startswith("NOT calibrated")
    assert not any(v["met"] for v in c.values())
    assert "m (body mass)" in c["measured_parameters"]["detail"] and "no timing_trials" in c["timing_87"]["detail"]
    assert "real_data" in c["motor_runs_86"]["detail"] and c["validated_on_unseen_runs"]["detail"] == "calibration not run yet"


def test_check_65_needs_the_motor_response_time(tmp_path):
    from hwprep import acceptance as A
    res = A.check_65(_real_inputs(tmp_path, response=False))
    assert not res["criteria"]["timing_87"]["met"] and "NOT logged" in res["criteria"]["timing_87"]["detail"]
    assert res["criteria"]["measured_parameters"]["met"] and res["criteria"]["motor_runs_86"]["met"]


def test_synthetic_pipeline_report_includes_timing_and_criteria(tmp_path):
    man = S.calibration_manifest(tmp_path, measured={"I_m": (1.0e-5, "kg m^2")})
    S.timing_trials(tmp_path / "timing_trials.csv")
    man.write_text(man.read_text() + 'timing_trials = "timing_trials.csv"\n')
    rep = K.run_pipeline(man, tmp_path / "out")
    assert rep["timing_87"]["trials"] == 25 and not rep["acceptance_65"]["pass_65"]
    md = (tmp_path / "out" / "report.md").read_text()
    assert "## Loop delay and motor response time (#87)" in md and "## #65 success criteria" in md
    assert "NOT calibrated" in md and "SYNTHETIC DEMO - NOT A CALIBRATION" in md


def test_all_criteria_met_only_with_real_approved_complete_inputs(tmp_path):
    from hwprep import acceptance as A
    man = _real_inputs(tmp_path)
    assert not A.check_65(man)["pass_65"]                                  # not validated yet
    rep = K.run_pipeline(man, tmp_path / "out")
    acc = rep["acceptance_65"]
    assert acc["pass_65"], acc["criteria"]
    assert A.check_65(man, tmp_path / "out")["pass_65"]                    # same answer from the saved report
    assert rep["label"] == "CANDIDATE CALIBRATION - REQUIRES REVIEW BEFORE USE"
    v = rep["validation_errors"]
    assert v["candidate"]["omega_rmse"] < v["illustrative"]["omega_rmse"]
