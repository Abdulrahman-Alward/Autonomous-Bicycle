"""#90-#92 balancing analysis on SYNTHETIC logs (hand-built with known answers, and closed-loop simulator episodes on
seeds 6,600,000+): the +-5 deg / 5 continuous s target, gaps, energy, saturation, per-controller comparison, protocol
checks and the #73 cross-check. These tests check the software; no physical trial is run."""
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hwprep import balance as B, dataio, synthetic as S

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.load(open(ROOT / "configs" / "hwprep_v0.toml", "rb"))


@pytest.fixture(scope="module")
def crafted(tmp_path_factory):
    files = S.crafted_trials(tmp_path_factory.mktemp("bal"))
    return {k: B.trial_metrics(dataio.load(p), CFG) for k, p in files.items()}


def test_target_and_continuity(crafted):
    assert crafted["success_6s"]["success"] and crafted["success_6s"]["longest_within_band_s"] == pytest.approx(5.99)
    assert not crafted["near_miss"]["success"] and crafted["near_miss"]["longest_within_band_s"] == pytest.approx(4.89)
    g = crafted["gap_split"]
    assert not g["success"] and g["longest_within_band_s"] < 5.0                 # a logging gap breaks continuity
    t = np.arange(0, 7, 0.01)
    th = np.full(t.size, 1.0)
    th[300] = math.nan
    assert B.longest_in_band(t, th, 5.0, 0.02)[0] < 5.0                           # an invalid sample breaks it too


def test_energy_and_saturation(crafted):
    m = crafted["success_6s"]
    assert m["electrical_energy_J"] == pytest.approx(0.1 * 12 * 0.5 * 6.0 + 0.3 * 12 * 0.5 * 2.0, rel=0.02)
    assert m["saturation_share"] == pytest.approx(0.25, abs=0.01) and m["charge_As"] == pytest.approx(4.0, rel=0.01)
    assert m["chatter_diagnostic_note"] == "diagnostic only (unvalidated)"


def test_comparison_protocol_and_report(crafted, tmp_path):
    trials = list(crafted.values())
    ppo = dict(trials[0], trial_id="p1", controller="ppo_v2", session_order=0)            # PPO BEFORE the baseline
    unsafe = dict(trials[0], trial_id="u1", safety_checks_confirmed=False)
    comp = B.compare(trials + [ppo, unsafe], CFG)
    assert comp["baseline_first"] is False and comp["excluded_no_safety_confirmation"] == ["u1"]
    s = comp["controllers"]["lqr_tuned"]
    assert (s["trials"], s["successes"], s["enough_trials"]) == (3, 1, False)
    lo, hi = s["success_ci95"]
    assert lo < 1 / 3 < hi
    md = B.report_md(comp, trials)
    assert "SYNTHETIC" in md and "#73" in md and "NOT a validated safety stop" in md


def test_cross_check_with_73(crafted):
    trials = list(crafted.values())
    rep = B.cross_check_73(trials, {"success_6s": 5.99, "near_miss": 5.2})
    assert not rep["all_agree"] and rep["missing_in_73"] == ["gap_split"]
    assert [r["agree"] for r in rep["rows"]] == [True, False]


def test_simulated_closed_loop_logs(tmp_path):
    files = S.simulated_trials(tmp_path, "lqr_tuned", n=3)
    trials = [B.trial_metrics(dataio.load(p), CFG) for p in files]
    assert all(dataio.load(p).synthetic for p in files)
    for x in trials:
        assert x["success"] == (x["outcome"] == "success" or x["longest_within_band_s"] >= 5.0)
        assert x["duration_s"] == pytest.approx(10.0, abs=0.02) and math.isfinite(x["electrical_energy_J"])
