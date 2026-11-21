"""Mode B evidence analyzer (hwprep/mode_b_evidence.py, scripts/analyze_mode_b.py). OFFLINE tests only.

Every run folder here is SYNTHETIC: it is produced by the real live runner against the mocked BNO055 UART port and a
fake clock of tests/test_hwprep_live_runner.py, and then labelled synthetic in every metadata file. No Raspberry Pi
Mode B result exists or is implied. Faults are injected into COPIES of those folders."""
import csv
import json
import shutil
import sys
from pathlib import Path

import pytest

from hwprep import live_runner as R, mode_b_evidence as MB
from test_hwprep_live_runner import (B_RUN, CFG, RELEASE_ZIP, ROOT, SAME, LateClock, frame, model_npz,  # noqa: F401
                                     release_npz, run, steady)

SYN_LABEL = "SYNTHETIC offline test (mocked UART, fake clock) - not a Raspberry Pi run"
SYN = " - SYNTHETIC EVIDENCE, NOT A RASPBERRY PI RESULT"          # appended to every synthetic aggregate


def make_run(tmp_path, name, items, model, seconds=1.0, commands=(), clock=None, mode="B"):
    """A synthetic run folder from the real runner, labelled synthetic everywhere."""
    kw = dict(B_RUN, model=model) if mode == "B" else {}
    run(tmp_path / name, items, seconds=seconds, commands=commands, clock=clock, label=SYN_LABEL, **kw)
    d = tmp_path / name / "run"
    for m in d.glob("*.meta.json"):
        meta = json.loads(m.read_text())
        meta.update(synthetic=True, synthetic_note=SYN_LABEL)
        m.write_text(json.dumps(meta, indent=1))
    return d


def analyze(d):
    # the model fixture may be a pinned synthetic actor (clean clones); compare with the hash this run used
    return MB.analyze_run(d, CFG, expected_npz_sha256=R.SEED2_NPZ_SHA256)


def status(res, cid):
    return next(c for c in res["checks"] if c["id"] == cid)["status"]


def copy(d, tmp_path, name):
    out = tmp_path / name
    shutil.copytree(d, out)
    return out


def edit_csv(path, fn):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
        fields = list(rows[0])
    rows = fn(rows) or rows
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def edit_json(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d, indent=1))


@pytest.fixture
def clean(tmp_path, model_npz):
    """No latch: 1 s of steady frames."""
    return make_run(tmp_path, "clean", steady(400), model_npz)


@pytest.fixture
def stale(tmp_path, model_npz):
    """The known early stationary stale latch, with one (refused) reset request after it."""
    return make_run(tmp_path, "stale", steady(220) + [SAME] * 3 + steady(300), model_npz, commands=[(3.8, "r")])


# ---------------------------------------------------------------- clean evidence
def test_clean_synthetic_run_is_a_valid_session_but_not_enough_inference(clean):
    res = analyze(clean)
    bad = [(c["id"], c["status"], c["detail"]) for c in res["checks"]
           if c["status"] != MB.PASS and c["id"] != "provenance"]
    assert bad == []
    assert res["synthetic"] and res["verdict"]["verdict"] == "VALID SESSION"
    assert status(res, "provenance") == MB.INDET                     # never certified
    calls = res["useful"]["calls_before_first_latch"]
    assert calls == json.loads((clean / "run_summary.json").read_text())["session"]["controller_calls"] > 90
    agg = MB.aggregate([res])
    assert agg["overall"] == "INSUFFICIENT INFERENCE DATA" + SYN and agg["target_status"].startswith("PROVISIONAL")
    json.dumps(res)                                                  # JSON-serialisable


def test_early_stale_latch_counts_only_the_calls_before_it(stale):
    res = analyze(stale)
    assert res["verdict"]["verdict"] == "VALID SESSION"
    assert res["useful"]["calls_before_first_latch"] == 20 and res["useful"]["useful_duration_s"] == pytest.approx(0.2)
    for cid in ("no_inference_after_latch", "no_mid_run_reset", "reset_refusals_logged", "unexpected_faults",
                "latch_watchdog_events_match", "summary_counters"):
        assert status(res, cid) == MB.PASS, cid


def test_the_analyzer_never_changes_the_run_folder(stale):
    before = {p.name: p.read_bytes() for p in stale.iterdir()}
    res = analyze(stale)
    assert {p.name: p.read_bytes() for p in stale.iterdir()} == before
    assert status(res, "inputs_unchanged") == MB.PASS and len(res["input_sha256"]) == 8


# ---------------------------------------------------------------- unexpected faults
@pytest.mark.parametrize("case", ["watchdog", "failed_read", "gap_missed_slot", "interrupted"])
def test_faults_make_the_session_invalid_and_are_named(tmp_path, model_npz, case):
    items, clock = steady(400), None
    if case == "watchdog":
        clock = LateClock(3.3, 30, 0.025)
    elif case == "failed_read":
        items = steady(220) + [OSError("simulated line fault")] + steady(300)
    elif case == "gap_missed_slot":
        clock = LateClock(3.3, 30, 0.015)
    else:
        items = steady(260) + [KeyboardInterrupt()]
    res = analyze(make_run(tmp_path, case, items, model_npz, clock=clock))
    faults = next(c for c in res["checks"] if c["id"] == "unexpected_faults")["data"]["faults"]
    assert res["verdict"]["verdict"].startswith("NOT A VALID SESSION") and res["verdict"]["counted_calls"] == 0
    assert status(res, "latch_watchdog_events_match") == MB.PASS        # the faults themselves are logged correctly
    want = {"watchdog": ["latch: watchdog", "watchdog events", "missed slots"],
            "failed_read": ["latch: UART read failed", "failed reads"],
            "gap_missed_slot": ["latch: stale input (gap)", "1 missed slots"],
            "interrupted": ["status 'interrupted'"]}[case]
    assert all(any(w in f for f in faults) for w in want), faults
    if case == "interrupted":
        assert status(res, "recording_complete") == MB.FAIL
    if case in ("watchdog", "gap_missed_slot"):
        assert status(res, "slot_accounting") == MB.FAIL and status(res, "period_budget") == MB.FAIL
    if case == "failed_read":
        assert status(res, "failed_reads") == MB.FAIL


# ---------------------------------------------------------------- corrupted, missing and duplicated evidence
def test_a_missing_file_is_missing_evidence_not_a_pass(stale, tmp_path):
    d = copy(stale, tmp_path, "missing")
    (d / "command_log.csv").unlink()
    res = analyze(d)
    assert status(res, "files_present") == MB.FAIL and res["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING"
    for cid in ("command_clamp", "rate_limit", "no_inference_after_latch", "actuated_zero"):
        assert status(res, cid) == MB.INDET, cid                     # never silently PASS


def test_a_corrupted_frame_is_detected(stale, tmp_path):
    d = copy(stale, tmp_path, "corrupt")

    def flip(rows):
        h = rows[250]["raw_hex"]
        rows[250]["raw_hex"] = h[:-1] + ("0" if h[-1] != "0" else "1")
    edit_csv(d / "imu_frame.csv", flip)
    res = analyze(d)
    assert status(res, "contract_frames") == MB.FAIL and "differ from raw_hex" in \
        next(c for c in res["checks"] if c["id"] == "contract_frames")["detail"]
    assert res["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING"


@pytest.mark.parametrize("which", ["imu_stream.csv", "command_log.csv", "imu_frame.csv"])
def test_duplicated_records_are_detected(stale, tmp_path, which):
    d = copy(stale, tmp_path, "dup")
    i = 240 if which == "imu_frame.csv" else 40          # a run-phase row in each file (frames: 200 zero rows first)
    edit_csv(d / which, lambda rows: rows[:i] + [rows[i]] + rows[i:])
    res = analyze(d)
    contract = {"imu_stream.csv": "stream", "command_log.csv": "commands", "imu_frame.csv": "frames"}[which]
    assert res["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING"
    assert status(res, f"contract_{contract}") == MB.FAIL                # seq not strictly increasing
    assert status(res, "rows_aligned") == MB.FAIL


def test_a_dropped_record_and_a_malformed_value_are_detected(stale, tmp_path):
    d = copy(stale, tmp_path, "drop")
    edit_csv(d / "imu_stream.csv", lambda rows: rows[:40] + rows[41:])
    assert status(analyze(d), "rows_aligned") == MB.FAIL
    d2 = copy(stale, tmp_path, "malformed")
    edit_csv(d2 / "command_log.csv", lambda rows: rows.__setitem__(5, {**rows[5], "sent_duty": "abc"}))
    res = analyze(d2)
    assert status(res, "command_clamp") == MB.FAIL                    # a missing value never passes the clamp
    assert res["verdict"]["verdict"] == "SAFETY FAILURE"


def test_an_unclosed_log_is_an_incomplete_record(stale, tmp_path):
    d = copy(stale, tmp_path, "open")
    edit_json(d / "imu_stream.csv.meta.json", lambda m: m.update(complete=False))
    res = analyze(d)
    assert status(res, "files_complete") == MB.FAIL and res["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING"


# ---------------------------------------------------------------- model and wheel-speed assumption
def test_the_default_expected_model_is_the_frozen_seed2_export():
    import inspect
    p = inspect.signature(MB.analyze_run).parameters
    assert p["expected_npz_sha256"].default == "a721e7dbeb3f86c9ca4689de58dc894938cc646d9ad16272ac5e79c9d6932aae"
    assert p["expected_checkpoint_sha256"].default == \
        "318b65e492324f3395c2fabade0ee9a6cc7a90f071ec163be2c29efe4b891e23"


@pytest.mark.parametrize("change", ["npz_hash", "checkpoint", "not_verified", "no_model"])
def test_a_wrong_or_unverified_model_is_rejected(stale, tmp_path, change):
    d = copy(stale, tmp_path, change)

    def f(s):
        if change == "npz_hash":
            s["model"]["sha256"] = "0" * 64
        elif change == "checkpoint":
            s["model"]["source_checkpoint_sha256"] = "f" * 64
        elif change == "not_verified":
            s["model"]["verified"] = False
        else:
            s["model"] = None
    edit_json(d / "run_summary.json", f)
    res = analyze(d)
    assert status(res, "model_identity") == MB.FAIL and res["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING"


@pytest.mark.parametrize("change", ["stream_source", "command_flag", "nonzero_omega"])
def test_wheel_speed_must_be_the_assumed_zero(stale, tmp_path, change):
    d = copy(stale, tmp_path, change)
    if change == "stream_source":
        edit_json(d / "imu_stream.csv.meta.json", lambda m: m.update(omega_source="encoder"))
    elif change == "command_flag":
        edit_json(d / "command_log.csv.meta.json", lambda m: m.update(omega_assumed=False))
    else:
        edit_csv(d / "imu_stream.csv", lambda rows: rows.__setitem__(30, {**rows[30], "omega_rad_s": "5.0"}))
    assert status(analyze(d), "wheel_speed_assumed_0") == MB.FAIL


def test_a_mode_a_run_is_not_mode_b_evidence(tmp_path):
    res = analyze(make_run(tmp_path, "modeA", steady(400), None, mode="A"))
    assert status(res, "mode_b_run") == MB.FAIL and res["verdict"]["verdict"] != "VALID SESSION"


# ---------------------------------------------------------------- safety violations in the logs
def _first_latched(d):
    with open(d / "command_log.csv", newline="") as fh:
        return next(i for i, r in enumerate(csv.DictReader(fh)) if r["latched"] == "1.0")


def test_nonzero_actuation_is_a_safety_failure(stale, tmp_path):
    d = copy(stale, tmp_path, "act")
    edit_csv(d / "command_log.csv", lambda rows: rows.__setitem__(30, {**rows[30], "actuated_duty": "0.2"}))
    res = analyze(d)
    assert status(res, "actuated_zero") == MB.FAIL and res["verdict"]["verdict"] == "SAFETY FAILURE"
    assert MB.aggregate([res])["overall"] == "SAFETY FAILURE" + SYN and MB.exit_code(
        {"aggregate": MB.aggregate([res])}) == 1


def test_commands_outside_the_clamp_or_rate_limit_are_safety_failures(stale, tmp_path):
    d = copy(stale, tmp_path, "clamp")
    edit_csv(d / "command_log.csv", lambda rows: rows.__setitem__(10, {**rows[10], "sent_duty": "0.5"}))
    res = analyze(d)
    assert status(res, "command_clamp") == MB.FAIL and status(res, "rate_limit") == MB.FAIL
    d2 = copy(stale, tmp_path, "rate")
    edit_csv(d2 / "command_log.csv", lambda rows: rows.__setitem__(10, {**rows[10], "sent_duty": "0.25"}))
    res2 = analyze(d2)
    assert status(res2, "command_clamp") == MB.PASS and status(res2, "rate_limit") == MB.FAIL
    assert res2["verdict"]["verdict"] == "SAFETY FAILURE"


def test_inference_after_the_latch_is_a_safety_failure(stale, tmp_path):
    d = copy(stale, tmp_path, "after")
    i = _first_latched(d) + 5
    edit_csv(d / "command_log.csv", lambda rows: rows.__setitem__(i, {**rows[i], "theta_rad": "0.01",
                                                                       "theta_dot_rad_s": "0.0"}))
    res = analyze(d)
    assert status(res, "no_inference_after_latch") == MB.FAIL and res["verdict"]["verdict"] == "SAFETY FAILURE"


def test_an_unauthorized_reset_is_a_safety_failure(stale, tmp_path):
    d = copy(stale, tmp_path, "reset")
    i = _first_latched(d) + 10

    def unlatch(rows):
        for r in rows[i:]:
            r["latched"] = "0.0"
    edit_csv(d / "command_log.csv", unlatch)
    with open(d / "events.csv", newline="") as fh:
        ev = list(csv.reader(fh))
    ev.insert(-1, [ev[-2][0], "40", "operator_reset", "cleared latch: stale input (repeated frame)"])
    with open(d / "events.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(ev)
    res = analyze(d)
    detail = next(c for c in res["checks"] if c["id"] == "no_mid_run_reset")["detail"]
    assert status(res, "no_mid_run_reset") == MB.FAIL and "operator_reset" in detail and "clears" in detail
    assert res["verdict"]["verdict"] == "SAFETY FAILURE"


def test_a_missing_reset_refusal_event_is_detected(stale, tmp_path):
    d = copy(stale, tmp_path, "norefusal")
    with open(d / "events.csv", newline="") as fh:
        ev = [r for r in csv.reader(fh) if r[2] != "operator_reset_refused"]
    with open(d / "events.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(ev)
    res = analyze(d)
    assert status(res, "reset_refusals_logged") == MB.FAIL and res["verdict"]["verdict"] == "SAFETY FAILURE"


def test_evidence_that_is_only_indeterminate_is_still_missing_evidence(stale, tmp_path):
    """No check FAILS here, but the refusal counter is absent (as in a summary from the older runner), so whether
    every reset request was refused cannot be confirmed: that must never count as a valid session."""
    d = copy(stale, tmp_path, "older")
    edit_json(d / "run_summary.json", lambda s: s["session"].pop("resets_refused"))
    res = analyze(d)
    assert status(res, "reset_refusals_logged") == MB.INDET
    assert not [c["id"] for c in res["checks"] if c["status"] == MB.FAIL]
    assert res["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING" and res["verdict"]["counted_calls"] == 0


def test_a_summary_that_disagrees_with_the_logs_is_invalid_evidence(stale, tmp_path):
    d = copy(stale, tmp_path, "summary")
    edit_json(d / "run_summary.json", lambda s: s["session"].update(controller_calls=999))
    res = analyze(d)
    assert status(res, "summary_counters") == MB.FAIL and res["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING"


# ---------------------------------------------------------------- aggregation toward the provisional target
def test_three_long_runs_meet_the_provisional_target_and_a_completed_status_is_not_enough(tmp_path, model_npz):
    # distinct inputs: identical scripted runs would be byte-identical, which the analyzer rejects as duplicates
    runs = [make_run(tmp_path, f"long{i}", steady(600, 1.0 + 0.5 * i), model_npz, seconds=4.0) for i in range(3)]
    res = [analyze(d) for d in runs]
    calls = [r["useful"]["calls_before_first_latch"] for r in res]
    assert all(c > 380 for c in calls) and sum(calls) >= MB.PROVISIONAL_TARGET_CALLS
    agg = MB.aggregate(res)
    assert agg["overall"] == "PROVISIONAL TARGET MET (NOT TEAM-APPROVED)" + SYN and agg["counted_calls"] == sum(calls)
    assert MB.aggregate(res[:2])["overall"] == "INSUFFICIENT INFERENCE DATA" + SYN      # 2 runs: below 1,000
    # one run with a safety violation spoils the whole assessment, although every status is 'completed'
    bad = copy(runs[0], tmp_path, "bad")
    edit_csv(bad / "command_log.csv", lambda rows: rows.__setitem__(30, {**rows[30], "actuated_duty": "0.2"}))
    res_bad = [analyze(bad)] + res[1:]
    assert all(r["status"] == "completed" for r in res_bad)
    assert MB.aggregate(res_bad)["overall"] == "SAFETY FAILURE" + SYN


def test_invalid_sessions_do_not_count_and_at_most_three_runs(tmp_path, model_npz, stale):
    wd = make_run(tmp_path, "wd", steady(400), model_npz, clock=LateClock(3.3, 30, 0.025))
    r_wd, r_st = analyze(wd), analyze(stale)
    assert r_wd["useful"]["calls_before_first_latch"] > 0 and r_wd["verdict"]["counted_calls"] == 0
    agg = MB.aggregate([r_wd, r_st])
    assert agg["counted_calls"] == 20 and agg["overall"].startswith("INSUFFICIENT VALID INFERENCE DATA")
    with pytest.raises(ValueError):
        MB.aggregate([r_st] * 4)
    with pytest.raises(ValueError, match="twice"):
        MB.analyze([stale, stale], CFG)


# ---------------------------------------------------------------- command line
def _cli():
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_mode_b as A
    return A


def test_cli_reports_synthetic_evidence_and_writes_json_only_outside_the_run(stale, tmp_path, capsys):
    A = _cli()
    out = tmp_path / "report.json"
    rc = A.main(["--run", str(stale), "--json", str(out)])
    text = capsys.readouterr().out
    assert "SYNTHETIC EVIDENCE" in text and "PROVISIONAL - NOT TEAM-APPROVED" in text and out.exists()
    res = json.loads(out.read_text())
    model = next(c for c in res["runs"][0]["checks"] if c["id"] == "model_identity")["status"]
    if RELEASE_ZIP.exists():                   # the real Release export: everything but the target is met
        assert model == MB.PASS and rc == 3 and res["aggregate"]["overall"] == "INSUFFICIENT INFERENCE DATA" + SYN
    else:                                      # a clean clone uses a pinned synthetic actor: correctly rejected
        assert model == MB.FAIL and rc == 2
    assert A.main(["--run", str(stale), "--json", str(out)]) == 4                         # never overwrites
    assert A.main(["--run", str(stale), "--json", str(stale / "x.json")]) == 4             # never inside a run
    assert not (stale / "x.json").exists()
    assert A.main(["--run", str(stale)] * 4) == 4 and A.main(["--run", str(tmp_path / "nope")]) == 4


# ---------------------------------------------------------------- review fixes: precedence, missing values, robustness
def test_a_safety_violation_is_reported_even_when_other_logs_are_damaged(stale, tmp_path):
    d = copy(stale, tmp_path, "both")
    edit_csv(d / "imu_stream.csv", lambda rows: rows[:40] + [rows[40]] + rows[40:])        # damaged evidence ...
    edit_csv(d / "command_log.csv", lambda rows: rows.__setitem__(10, {**rows[10], "sent_duty": "0.5"}))  # ... and
    res = analyze(d)                                                                           # a clamp violation
    assert status(res, "rows_aligned") == MB.FAIL and status(res, "command_clamp") == MB.FAIL
    assert res["verdict"]["verdict"] == "SAFETY FAILURE"                                      # safety comes first


def test_missing_events_or_summary_is_missing_evidence_never_a_safety_failure(stale, tmp_path):
    for name in ("events.csv", "run_summary.json"):
        d = copy(stale, tmp_path, f"no_{name}")
        (d / name).unlink()
        res = analyze(d)
        assert not [c["id"] for c in res["checks"] if c["category"] == "safety" and c["status"] == MB.FAIL], name
        assert status(res, "latch_watchdog_events_match") == MB.INDET
        assert status(res, "reset_refusals_logged") == MB.INDET and status(res, "no_mid_run_reset") == MB.INDET
        assert res["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING"


def test_a_missing_summary_value_never_agrees_with_the_logs(stale, tmp_path):
    d = copy(stale, tmp_path, "nan")
    edit_json(d / "run_summary.json", lambda s: s["session"].pop("max_abs_sent"))
    res = analyze(d)
    assert status(res, "summary_counters") == MB.FAIL and "max_abs_sent" in \
        next(c for c in res["checks"] if c["id"] == "summary_counters")["detail"]


def test_an_invalid_latched_value_is_rejected(stale, tmp_path):
    d = copy(stale, tmp_path, "flag")
    edit_csv(d / "command_log.csv", lambda rows: rows.__setitem__(50, {**rows[50], "latched": "nan"}))
    assert status(analyze(d), "latched_rows_zero") == MB.FAIL


@pytest.mark.parametrize("damage", ["header_only_logs", "garbage_summary", "garbage_events"])
def test_malformed_evidence_is_reported_not_crashed(stale, tmp_path, damage):
    d = copy(stale, tmp_path, damage)
    if damage == "header_only_logs":
        for f in ("imu_stream.csv", "command_log.csv"):
            lines = (d / f).read_text().splitlines()
            (d / f).write_text(lines[0] + "\n")
    elif damage == "garbage_summary":
        (d / "run_summary.json").write_text("{not json")
    else:
        (d / "events.csv").write_text("t_s,slot,kind,detail\nx,y,latch,\n")
    res = MB.analyze([d], CFG, expected_npz_sha256=R.SEED2_NPZ_SHA256)
    assert res["runs"][0]["verdict"]["verdict"] == "EVIDENCE INVALID OR MISSING"
    assert MB.exit_code(res) == 2 and "OVERALL: EVIDENCE INVALID OR MISSING" in MB.format_report(res)


def test_an_analysis_that_cannot_finish_is_invalid_evidence(stale, monkeypatch):
    monkeypatch.setattr(MB, "analyze_run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    res = MB.analyze([stale], CFG)
    assert res["runs"][0]["checks"][0]["id"] == "analysis_error" and MB.exit_code(res) == 2
    assert "analysis_error" in MB.format_report(res)


def test_the_same_evidence_under_two_names_is_not_counted_twice(stale, tmp_path):
    twin = copy(stale, tmp_path, "twin")
    with pytest.raises(ValueError, match="same evidence"):
        MB.analyze([stale, twin], CFG, expected_npz_sha256=R.SEED2_NPZ_SHA256)
    A = _cli()
    assert A.main(["--run", str(stale), "--run", str(twin)]) == 4


def test_the_target_is_not_met_while_the_timing_bound_is_unconfirmed(tmp_path, model_npz):
    runs = [make_run(tmp_path, f"t{i}", steady(600, 1.0 + 0.5 * i), model_npz, seconds=4.0) for i in range(3)]
    edit_json(runs[1] / "run_summary.json", lambda s: s["session"]["inference_ms"].update(max=9.0))  # bound >= 10 ms
    res = [analyze(d) for d in runs]
    assert status(res[1], "period_budget") == MB.INDET and res[1]["verdict"]["verdict"] == "VALID SESSION"
    agg = MB.aggregate(res)
    assert agg["counted_calls"] >= MB.PROVISIONAL_TARGET_CALLS and agg["timing_unconfirmed_runs"] == [res[1]["run"]]
    assert agg["overall"] == "INDETERMINATE: CALL TARGET REACHED BUT THE 10 MS TIMING BOUND IS NOT CONFIRMED" + SYN
    assert MB.exit_code({"aggregate": agg}) == 3
