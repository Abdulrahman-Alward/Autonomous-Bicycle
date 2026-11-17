"""PPO v2.2-S re-selection (ppo22s/). Simulation only; no training, no hardware."""
import copy
import json

import pytest

from ppo22 import main as P
from ppo22s import main as S

SC = S.load_config()
GATE = P.load_config()["gate"]
METRICS = P.SEL_METRICS


# ---------------------------------------------------------------- frozen design
def test_gate_is_the_unchanged_v22_gate():
    gc = S.gate_config(SC)
    assert gc["gate"] == P.load_config()["gate"]
    assert set(gc["decision"]) == {"candidate", "not_adopted"}


def test_development_has_the_v22_structure_on_new_episodes():
    d, d22 = SC["development"], P.load_config()["development"]
    for k in ("episodes", "delays", "bias_episodes", "bias_deg", "determinism_jobs"):
        assert d[k] == d22[k]
    assert d["seed_base"] != d22["seed_base"] and d["bias_seed_base"] != d22["bias_seed_base"]


def _seeds():
    s, d = SC["selection"], SC["development"]
    sel = set(range(s["seed_base"], s["seed_base"] + s["episodes"])) | \
        set(range(s["bias_seed_base"], s["bias_seed_base"] + s["bias_episodes"]))
    dev = set(range(d["seed_base"], d["seed_base"] + d["episodes"])) | \
        set(range(d["bias_seed_base"], d["bias_seed_base"] + d["bias_episodes"]))
    return sel, dev


def test_selection_and_development_episodes_are_fresh_and_separate():
    sel, dev = _seeds()
    assert not sel & dev
    P.check_seeds(sel | dev)                                     # never t1, reserved held-out, #80 or v2.1 seeds
    m22 = P.load_config()
    used = set(range(m22["selection"]["seed_base"], m22["selection"]["seed_base"] + 100))
    used |= set(range(m22["development"]["seed_base"], m22["development"]["seed_base"] + 200))
    used |= set(range(m22["development"]["bias_seed_base"], m22["development"]["bias_seed_base"] + 100))
    used |= set(range(m22["development"]["smoke_seed_base"], m22["development"]["smoke_seed_base"] + 100))
    assert not (sel | dev) & used
    assert all(not 15_500_000 <= s < 15_600_000 for s in sel | dev)


def test_selection_jobs_cover_n_t_and_bias():
    jobs = S.selection_jobs(SC, ["a", "b"])
    assert len(jobs) == 2 * (2 * 3 * 100 + 2 * 50)
    assert {(j[0], j[1]) for j in jobs if j[5]["block"] == "delay"} == {(c, d) for c in "NT" for d in (1, 2, 3)}
    bias = [j for j in jobs if j[5]["block"] != "delay"]
    assert {j[0] for j in bias} == {"M"} and {j[5]["block"] for j in bias} == {"bias+2", "bias-2"}


@pytest.mark.skipif(not (P.ROOT / "runs/ppo/v22_main/seed_30/final.zip").exists(), reason="v2.2 runs not present")
def test_there_are_155_candidates_and_the_originals_match_their_record():
    c = S.candidate_paths(SC)
    assert len(c) == 155 and sum(k.endswith("/final") for k in c) == 5
    S.check_originals(SC)


# ---------------------------------------------------------------- the rule
def summ_entry(over=None):
    """A candidate/v2 summary: keys N1-3, T1-3, bias+2, bias-2 with plain values; over[(key, metric)] = value."""
    base = {"success": 0.9, "strong_reversals_per_s": 0.2, "max_window_saturated_frac": 0.2, "energy_copper_J": 10.0,
            "final_omega": 25.0, "return": 900.0}
    s = {k: {m: base.get(m, 0.0) for m in METRICS} for k in ("N1", "N2", "N3", "T1", "T2", "T3", "bias+2", "bias-2")}
    s["T3"]["strong_reversals_per_s"] = 0.45
    for (k, m), v in (over or {}).items():
        s[k][m] = v
    return s


def summary(cands):
    out = {f"v2_s{i}": summ_entry() for i in range(5)}
    for i in range(5):
        out[f"v2_s{i}"]["T3"]["strong_reversals_per_s"] = 0.6        # v2 median 0.6 at T3
    out.update(cands)
    return out


def one_seed_sc():
    sc = copy.deepcopy(SC)
    sc["candidates"]["seeds"] = [30]
    return sc


def test_rule_ranks_by_lowest_delay3_oscillation_among_passing():
    c = {"s30/step_100000": summ_entry({("T3", "strong_reversals_per_s"): 0.40}),
         "s30/step_200000": summ_entry({("T3", "strong_reversals_per_s"): 0.30}),
         "s30/final": summ_entry({("T3", "strong_reversals_per_s"): 0.35})}
    r = S.apply_rule(summary(c), one_seed_sc(), GATE)["seeds"]["30"]
    assert r["selected"] == "step_200000" and r["n_passing"] == 3 and not r["rejected"]


@pytest.mark.parametrize("over, check", [
    ({("T3", "strong_reversals_per_s"): 0.61}, "S-R1b"),                       # not below the v2 median
    ({("T3", "strong_reversals_per_s"): 0.55, ("N3", "strong_reversals_per_s"): 0.3}, "S-A3"),
    ({("T2", "success"): 0.87}, "S-R2 T2"),
    ({("N1", "success"): 0.87}, "S-R3 N1"),
    ({("N3", "max_window_saturated_frac"): 0.23}, "S-R3 N3 saturation"),
    ({("N2", "strong_reversals_per_s"): 0.26}, "S-R3 N2 reversals"),
    ({("N1", "energy_copper_J"): 12.1}, "S-R4 N1 energy"),
    ({("N1", "final_omega"): 27.6}, "S-R4 N1 wheel"),
    ({("bias-2", "final_omega"): 27.6}, "S-R5 bias-2 wheel"),
    ({("bias+2", "success"): 0.86}, "S-R5 bias+2 success"),
])
def test_each_check_excludes_a_candidate(over, check):
    c = {"s30/step_100000": summ_entry({("T3", "strong_reversals_per_s"): 0.1, **over}),
         "s30/final": summ_entry()}
    r = S.apply_rule(summary(c), one_seed_sc(), GATE)["seeds"]["30"]
    assert r["selected"] == "final"
    assert any(f.startswith(check) for f in r["candidates"]["step_100000"]["failed_checks"]), \
        r["candidates"]["step_100000"]["failed_checks"]


def test_step1_balancing_and_no_fallback():
    c = {"s30/step_100000": summ_entry({("T3", "strong_reversals_per_s"): 0.1, ("N3", "success"): 0.87}),
         "s30/final": summ_entry({("T1", "success"): 0.95, ("N1", "success"): 0.95, ("N2", "success"): 0.95,
                                    ("N3", "success"): 0.95, ("T2", "success"): 0.95, ("T3", "success"): 0.95})}
    r = S.apply_rule(summary(c), one_seed_sc(), GATE)["seeds"]["30"]
    assert r["candidates"]["step_100000"]["step1"] is False and r["selected"] == "final"
    bad = {"s30/final": summ_entry({("N1", "energy_copper_J"): 50.0})}
    r = S.apply_rule(summary(bad), one_seed_sc(), GATE)["seeds"]["30"]
    assert r["rejected"] is True and r["selected"] is None


def test_ties_go_to_higher_success_then_lower_energy_then_earlier():
    c = {"s30/step_300000": summ_entry(), "s30/step_200000": summ_entry(), "s30/step_100000": summ_entry(
        {("N1", "energy_copper_J"): 11.0})}
    assert S.apply_rule(summary(c), one_seed_sc(), GATE)["seeds"]["30"]["selected"] == "step_200000"


# ---------------------------------------------------------------- the gate sees only the re-selected family
def test_original_v22_controllers_do_not_enter_the_gate():
    from test_ppo22 import CTRLS, SEL_OK, summary as dev_summary
    S22 = dev_summary()
    for (b, c, d, n), v in list(S22.items()):
        if n.startswith("v22_"):
            S22[(b, c, d, "orig22_" + n.split("_")[1])] = {**v, "energy_copper_J": 99.0, "success": 0.1}
    ctrls = CTRLS + [f"orig22_s{s}" for s in range(30, 35)]
    assert P.gate(S22, S.gate_config(SC), ctrls, SEL_OK)["decision"] == "candidate"


# ---------------------------------------------------------------- guards
def test_freeze_detects_changed_candidates(tmp_path, monkeypatch):
    f, ck = tmp_path / "a.py", tmp_path / "c.zip"
    f.write_text("x\n")
    ck.write_bytes(b"1")
    monkeypatch.setattr(S, "ROOT", tmp_path)
    monkeypatch.setattr(S, "frozen_files", lambda: [f])
    monkeypatch.setattr(S, "candidate_paths", lambda sc: {"s30/final": ck})
    monkeypatch.setattr(S, "original_paths", lambda sc: {})
    monkeypatch.setattr(S, "check_originals", lambda sc: {})
    monkeypatch.setattr(P, "v2_paths", lambda r: {})
    monkeypatch.setattr(P, "check_v2", lambda r: {})
    monkeypatch.setattr(S.P, "ROOT", tmp_path)
    fr = tmp_path / "freeze.json"
    rec = S.write_freeze(SC, None, fr)
    assert list(rec["candidates"]) == ["s30/final"]
    S.check_freeze(SC, None, fr)
    with pytest.raises(FileExistsError):
        S.write_freeze(SC, None, fr)
    ck.write_bytes(b"2")
    with pytest.raises(RuntimeError):
        S.check_freeze(SC, None, fr)


def test_originals_must_match_the_v22_record(tmp_path, monkeypatch):
    z = tmp_path / "selected.zip"
    z.write_bytes(b"x")
    rec = tmp_path / "selection.json"
    rec.write_text(json.dumps({"seeds": {"30": {"selected_sha256": "0" * 64}}}))
    monkeypatch.setattr(S, "V22_SELECTION", rec)
    monkeypatch.setattr(S, "original_paths", lambda sc: {"orig22_s30": z})
    with pytest.raises(RuntimeError):
        S.check_originals(SC)


def test_development_with_no_selected_seed_is_not_adopted_without_simulation(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "check_freeze", lambda sc, r: {})
    (tmp_path / "selection.json").write_text(json.dumps({"seeds": {str(s): {"selected": None, "rejected": True}
                                                                   for s in range(30, 35)}}))
    res = S.run_development(SC, None, out=tmp_path)
    assert res["gate"]["decision"] == "not_adopted" and res["episodes"] == 0
    with pytest.raises(FileExistsError):
        S.run_development(SC, None, out=tmp_path)


def test_selection_runs_once(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "check_freeze", lambda sc, r: {})
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(FileExistsError):
        S.run_selection(SC, None, out=tmp_path)


def test_anchor_is_the_median_of_the_five_v2_policies():
    s = summary({"s30/final": summ_entry({("N1", "energy_copper_J"): 13.0})})
    for i, e in enumerate((8.0, 9.0, 10.0, 20.0, 30.0)):          # median 10 -> limit 12; mean 15.4, max 30
        s[f"v2_s{i}"]["N1"]["energy_copper_J"] = e
    r = S.apply_rule(s, one_seed_sc(), GATE)
    assert r["v2_median"]["N1"]["energy_copper_J"] == 10.0
    assert r["seeds"]["30"]["rejected"] is True


def test_step1_uses_the_timing_condition_too():
    c = {"s30/step_100000": summ_entry({("T3", "success"): 0.85}), "s30/final": summ_entry()}
    r = S.apply_rule(summary(c), one_seed_sc(), GATE)["seeds"]["30"]
    assert r["candidates"]["step_100000"]["step1"] is False and r["candidates"]["final"]["step1"] is True
