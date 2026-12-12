"""p9_learn.py safeguards and session mechanics, exercised in simulation (no hardware is touched)."""
import csv
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pytest

from p9 import PI_DIR, pi_module
from p9.robot_sim import SIM_APPROVAL, AutoAuthorizer, SimIO

L = pi_module("p9_learn")
INIT = str(PI_DIR / "p9_v0_learner_init.npz")
FAST = {"min_steps": 300, "min_trials": 2, "eval_pairs": 1, "learn_trial_s": 2.0, "eval_trial_s": 2.0, "rest_s": 0.0,
        "epochs": 2, "batch_size": 128}


def _approval(tmp_path, **over):
    a = {"inspected_by": "A", "approved_by": "B", "date": dt.date.today().isoformat(),
         "wheel_turns_freely_no_scraping": True, "collet_and_wheel_retention_checked": True,
         "motor_mount_firm_not_heat_softened": True, "wiring_and_driver_checked": True, "supply_current_limit_A": 3.0,
         "emergency_stop_tested": True, "clear_area_and_catch_ready": True, "powered_trials": True, "exploration": False,
         "max_duty": 0.8, "cutoff_deg": 15.0}
    a.update(over)
    lines = ["[approval]"]
    for k, v in a.items():
        lines.append(f"{k} = " + ("true" if v is True else "false" if v is False else json.dumps(v)))
    p = tmp_path / "approval.toml"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


class FakeHardware(SimIO):
    """Simulator that CLAIMS to be hardware: every hardware-only safeguard must engage."""
    is_hardware = True


class MotorStuckOn(SimIO):
    def motor_is_off(self):
        return False


# ------------------------------------------------------------------------------------------------ approval / authorizer
def test_missing_approval_refused():
    with pytest.raises(L.ApprovalError, match="no safety approval"):
        L.load_approval(None)


def test_template_is_refused():
    with pytest.raises(L.ApprovalError):
        L.load_approval(str(PI_DIR / "SAFETY_APPROVAL_TEMPLATE.toml"))


def test_valid_approval_accepted(tmp_path):
    a = L.load_approval(_approval(tmp_path))
    assert a["max_duty"] == 0.8 and a["powered_trials"] is True


@pytest.mark.parametrize("over,msg", [({"date": "2020-01-01"}, "not today"), ({"supply_current_limit_A": 8.0}, "current"),
                                      ({"wheel_turns_freely_no_scraping": False}, "scraping"), ({"approved_by": " "}, "empty"),
                                      ({"max_duty": 1.5}, "max_duty"), ({"powered_trials": False}, "powered_trials")])
def test_approval_problems_refused(tmp_path, over, msg):
    with pytest.raises(L.ApprovalError, match=msg):
        L.load_approval(_approval(tmp_path, **over))


def test_console_authorizer_needs_exact_go():
    auth = L.ConsoleAuthorizer(inp=lambda _: "GO 3", out=lambda *_: None, require_tty=False)
    assert auth.authorize({"trial": 3}) == "GO 3"
    assert auth.authorize({"trial": 4}) is None
    auth2 = L.ConsoleAuthorizer(inp=lambda _: "go 4", out=lambda *_: None, require_tty=False)
    assert auth2.authorize({"trial": 4}) is None


def test_console_authorizer_refuses_without_tty(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    with pytest.raises(L.ApprovalError, match="TTY"):
        L.ConsoleAuthorizer()


def test_hardware_refuses_auto_authorizer(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    with pytest.raises(L.ApprovalError, match="console"):
        L.run_session(s, FakeHardware(seed=1), AutoAuthorizer(), L.load_approval(_approval(tmp_path)), 90.0, 1,
                      out=lambda *_: None)


def test_hardware_refuses_simulation_approval(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    auth = L.ConsoleAuthorizer(inp=lambda _: "GO 1", out=lambda *_: None, require_tty=False)
    with pytest.raises(L.ApprovalError, match="approval"):
        L.run_session(s, FakeHardware(seed=1), auth, SIM_APPROVAL, 90.0, 1, out=lambda *_: None)


def test_exploration_needs_approval(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    msgs = []
    n = L.run_session(s, SimIO(seed=1), AutoAuthorizer(), dict(SIM_APPROVAL, exploration=False), 90.0, 3, out=msgs.append)
    assert n == 0 and any("exploration = false" in m for m in msgs)


def test_declined_authorization_stops_with_motor_off(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    io = SimIO(seed=1)

    class No:
        kind = "simulation"

        def authorize(self, plan):
            return None
    assert L.run_session(s, io, No(), SIM_APPROVAL, 90.0, 3, out=lambda *_: None) == 0
    assert io.motor_is_off()


# ------------------------------------------------------------------------------------------------------------ session
def test_trials_are_saved_and_motor_stopped(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    io = SimIO(seed=2, zero_error_deg=0.5)
    n = L.run_session(s, io, AutoAuthorizer(), SIM_APPROVAL, 90.0, 3, out=lambda *_: None)
    assert n == 3 and io.motor_is_off()
    rows = list(csv.DictReader(open(tmp_path / "s/trials.csv")))
    assert len(rows) == 3
    for k in range(1, 4):
        base = tmp_path / f"s/trials/trial_{k:05d}"
        assert base.with_suffix(".csv").exists() and base.with_suffix(".json").exists()
        meta = json.loads(base.with_suffix(".json").read_text())
        assert meta["csv_sha256"] == pi_module("p9_core").file_sha256(str(base.with_suffix(".csv")))


def test_limits_are_the_stricter_of_config_and_approval(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    io = SimIO(seed=3)
    L.run_session(s, io, AutoAuthorizer(), dict(SIM_APPROVAL, max_duty=0.3), 90.0, 1, out=lambda *_: None)
    d = np.loadtxt(tmp_path / "s/trials/trial_00001.csv", delimiter=",", skiprows=1)
    assert np.max(np.abs(d[:, 8])) <= 0.3 + 1e-9                  # 'sent' column


def test_update_refuses_when_motor_not_off(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    L.run_session(s, SimIO(seed=4), AutoAuthorizer(), SIM_APPROVAL, 90.0, 1, out=lambda *_: None)
    with pytest.raises(RuntimeError, match="motor is not off"):
        s.update(MotorStuckOn(seed=4))


def test_buffer_is_on_policy_only(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    L.run_session(s, SimIO(seed=5), AutoAuthorizer(), SIM_APPROVAL, 90.0, 1, out=lambda *_: None)
    assert s.load_buffer() is not None
    s.state["learner_version"] += 7                               # data now belongs to an older policy
    assert s.load_buffer() is None and not os.path.exists(s._buffer_path())


def test_learning_updates_and_resume(tmp_path):
    path = str(tmp_path / "s")
    s = L.Session.create(path, INIT, FAST)
    L.run_session(s, SimIO(seed=6), AutoAuthorizer(), SIM_APPROVAL, 90.0, 6, out=lambda *_: None)
    assert s.state["updates"] >= 1
    s2 = L.Session(path)                                          # e.g. after a reboot
    assert s2.state == s.state
    v = s2.state["learner_version"]
    for k in ("pW0", "vW0", "log_std"):
        assert np.array_equal(s2.ppo.P[k], s.ppo.P[k])
    assert s2.ppo.t == s.ppo.t and v == s.state["learner_version"]


def _round(s, inc, cand):
    s.state.update(phase="evaluate", candidate=s.state["next_version"] - 1,
                   eval_results=[{"arm": "inc", "score": x} for x in inc] + [{"arm": "cand", "score": x} for x in cand],
                   eval_queue=[])
    return s.decide()


def test_promote_and_rollback(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    s.propose(INIT)
    inc0, cand = s.state["incumbent"], s.state["candidate"]
    assert _round(s, [10, 11], [20, 21]) == "promote" and s.state["incumbent"] == cand
    s.propose(INIT)
    lr = s.state["lr"]
    assert _round(s, [20, 21], [5, 6]) == "rollback"
    assert s.state["incumbent"] == cand and s.state["learner_version"] == cand and s.state["lr"] == pytest.approx(lr / 2)
    s.propose(INIT)
    assert _round(s, [20, 21], [20.5, 21]) == "inconclusive" and s.state["incumbent"] == cand
    assert inc0 != cand


def test_repeated_rollbacks_stop_learning(tmp_path):
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    for _ in range(int(s.cfg["max_rollbacks"])):
        s.propose(INIT)
        _round(s, [20, 21], [1, 2])
    assert s.state["learning_stopped"] and s.next_trial() is None


def test_refuses_to_overwrite_session(tmp_path):
    L.Session.create(str(tmp_path / "s"), INIT, FAST)
    with pytest.raises(FileExistsError):
        L.Session.create(str(tmp_path / "s"), INIT, FAST)


def test_release_recorder_never_drives(tmp_path):
    io = SimIO(seed=7)
    io.begin_trial(1)                                             # the simulator needs an episode; hardware does not
    driven = []
    io.drive = lambda d: driven.append(d)
    answers = iter(["SUPPLY OFF", "", ""])
    files = L.record_releases(io, str(tmp_path / "rel"), 90.0, n=2, seconds=0.3, out=lambda *_: None,
                              inp=lambda _: next(answers))
    assert len(files) == 2 and not driven and io.motor_is_off()
    from p9 import logs
    lg = logs.load(files[0])
    assert lg.fmt == "release" and np.all(lg.u == 0)


def test_release_recorder_needs_supply_off_confirmation(tmp_path):
    io = SimIO(seed=7)
    io.begin_trial(1)
    with pytest.raises(RuntimeError, match="not confirmed"):
        L.record_releases(io, str(tmp_path / "rel"), 90.0, n=1, out=lambda *_: None, inp=lambda _: "yes")


def test_simulator_seeds_never_reach_the_heldout_range():
    from p9 import robot_sim
    lo, hi = robot_sim.heldout_range()
    for seed in range(100):
        for k in (0, 1, 999, 9999):
            assert not lo <= robot_sim.episode_seed(seed, k) < hi
    with pytest.raises(ValueError):
        robot_sim.episode_seed(100, 0)


def test_ab_round_between_v0_and_a_6_input_candidate(tmp_path):
    """Session from v0 (5 inputs), propose a 6-input candidate: the A/B trials run each policy with its own inputs."""
    from p9 import RL_DIR
    cand = RL_DIR / "runs/ppo/p9_fit_v1/seed_11/learner_init_best.npz"
    if not cand.exists():
        pytest.skip("trained candidate not present (runs/ is not in git)")
    s = L.Session.create(str(tmp_path / "s"), INIT, FAST)
    v = s.propose(str(cand))
    n = L.run_session(s, SimIO(seed=9), AutoAuthorizer(), dict(SIM_APPROVAL, exploration=False), 90.0, 2,
                      out=lambda *_: None)
    assert n == 2 and s.state["phase"] == "collect"                  # one pair, then decide()
    dims = sorted(json.loads((tmp_path / f"s/trials/trial_{k:05d}.json").read_text())["obs_dim"] for k in (1, 2))
    assert dims == [5, 6] and v == 1
    assert list(csv.DictReader(open(tmp_path / "s/evaluations.csv")))[0]["candidate"] == "1"
