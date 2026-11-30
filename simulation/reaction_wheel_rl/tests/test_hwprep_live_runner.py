"""Motor-disabled live runner (hwprep/live_runner.py, scripts/live_motor_off.py). OFFLINE tests only: a mocked BNO055
UART port (the real protocol and start-up code run against it), a fake clock, scripted operator input, recorded
Test U4 frames and the frozen PPO v2 seed 2. Nothing here runs on the Raspberry Pi or validates hardware."""
import ast
import csv
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import pytest

from hwprep import controller_io as C, dataio, live_runner as R, uart_link as U
from test_bno055_uart_diag import FakePort

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.load(open(ROOT / "configs" / "hwprep_v0.toml", "rb"))
U4 = ROOT / "pi_tools/test_results/test_U4/bno055_uart_U4_20261117_112400.csv"
CKPT = ROOT / "runs/ppo/v2_main/seed_2/selected.zip"
RELEASE_ZIP = Path(os.environ.get("HWPREP_SEED2_RELEASE_ZIP", ROOT / "../../../Autonomous-Bicycle/simulation/"
                                  "reaction_wheel_rl/results/handoff/ppo_v2_seed2_2026-11-12_r2/"
                                  "PPO_v2_seed2_software_integration_handoff_2026-11-12_r2.zip")).resolve()


def frame(gx=0.0, pitch=1.0, gy=0.0, gz=0.0):
    return struct.pack("<6h", *(round(v * 16) for v in (gx, gy, gz, 0.0, -1.0, pitch)))


def steady(n, pitch=1.0):
    return [frame(0.0, pitch + 0.0625 * (k % 2)) for k in range(n)]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += max(0.0, s)


class LivePort(FakePort):
    """FakePort whose data reads (0x14, 12 bytes) return scripted items and advance the fake clock:
    bytes = a frame; "busy" = 0xEE 0x07; ("slow", bytes, seconds); an exception instance = raised."""

    def __init__(self, clock, items, read_s=0.0022, **kw):
        super().__init__(fault=self._fault, **kw)
        self.clock, self.items, self.read_s, self.i = clock, list(items), read_s, 0

    def _fault(self, cmd, reply):
        if not (cmd[1] == 0x01 and cmd[2] == 0x14 and cmd[3] == 12):
            return reply
        item = self.items[min(self.i, len(self.items) - 1)]
        self.i += 1
        self.clock.now += self.read_s
        if isinstance(item, BaseException):
            raise item
        if item == "busy":
            return bytes([0xEE, 0x07])
        if isinstance(item, tuple):
            self.clock.now += item[2]
            item = item[1]
        return bytes([0xBB, 12]) + item


class Script:
    """Scripted operator: answers prompts in order; commands become available at given fake times."""

    def __init__(self, clock, answers=("", "yes"), commands=()):
        self.clock, self.answers, self.cmds, self.prompts = clock, list(answers), list(commands), []

    def input(self, prompt=""):
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else ""

    def commands(self):
        due = [c for t, c in self.cmds if t <= self.clock.now]
        self.cmds = [(t, c) for t, c in self.cmds if t > self.clock.now]
        return due


class LateClock(Clock):
    """A scheduler stall: the sleep that starts slot `at` (counted from the first sleep after `armed_after`) wakes
    `extra` seconds late, while the read itself is normal."""

    def __init__(self, armed_after, at, extra):
        super().__init__()
        self.armed_after, self.at, self.extra, self.n = armed_after, at, extra, 0

    def sleep(self, s):
        super().sleep(s)
        if self.now >= self.armed_after:
            self.n += 1
            if self.n == self.at:
                self.now += self.extra


def run(tmp_path, items, mode="A", seconds=1.0, answers=("", "yes"), commands=(), port_kw=None, clock=None, **kw):
    clock = clock or Clock()
    port = LivePort(clock, items, **(port_kw or {}))
    sc = Script(clock, answers, commands)
    s = R.run_live(mode, seconds, tmp_path / "run", CFG, port_factory=lambda p: port, clock=clock, sleep=clock.sleep,
                   input_fn=sc.input, commands=sc.commands, **kw)
    return s, port, sc


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def events(tmp_path):
    return [(r["kind"], r["detail"]) for r in rows(tmp_path / "run/events.csv")]


# the sensor, stream and command records (#71 Layer A, Layer B, command log) and their metadata
RECORD_FILES = ("imu_frame.csv", "imu_frame.csv.meta.json", "imu_stream.csv", "imu_stream.csv.meta.json",
                "command_log.csv", "command_log.csv.meta.json")


class StepPerf:
    """Deterministic stand-in for perf_counter in NumpyActor: every reading is 0.125 ms after the previous one, so
    each measured inference is exactly 0.125 ms and two runs on the same input write identical files."""

    def __init__(self, step_s=0.000125):
        self.n, self.step = 0, step_s

    def __call__(self):
        self.n += 1
        return self.n * self.step


@pytest.fixture
def fixed_inference_clock(monkeypatch):
    clock = StepPerf()
    monkeypatch.setattr(R.NumpyActor.__init__, "__defaults__", (clock,))
    return clock


class Notes:
    """A terminal stand-in for the notify hook: records (fake time, text) of every message."""

    def __init__(self, clock, fail=False):
        self.clock, self.fail, self.msgs = clock, fail, []

    def __call__(self, text):
        if self.fail:
            raise OSError("terminal gone")
        self.msgs.append((self.clock.now, text))


@pytest.fixture(scope="module")
def release_npz(tmp_path_factory):
    if not RELEASE_ZIP.exists():
        pytest.skip("seed 2 Release package not available locally")
    d = tmp_path_factory.mktemp("release")
    with zipfile.ZipFile(RELEASE_ZIP) as z:
        z.extract("PPO_v2_controller_handoff/model/ppo_v2_actor_weights.npz", d)
        z.extract("PPO_v2_controller_handoff/verification/test_vectors.json", d)
    return d / "PPO_v2_controller_handoff/model/ppo_v2_actor_weights.npz"


@pytest.fixture
def model_npz(request, tmp_path, monkeypatch):
    """The real Release export when available; otherwise a synthetic 6-64-64-1 actor whose hash is pinned for this
    test only, so the Mode B safety logic is tested on every clone. Equivalence tests use `release_npz` instead."""
    if RELEASE_ZIP.exists():
        return request.getfixturevalue("release_npz")
    rng = np.random.default_rng(3)
    arrays = {"W0": rng.normal(0, 0.3, (64, 6)), "b0": np.zeros(64), "W1": rng.normal(0, 0.2, (64, 64)),
              "b1": np.zeros(64), "out_W": rng.normal(0, 0.2, (1, 64)), "out_b": np.zeros(1),
              "low": np.array([-1.0]), "high": np.array([1.0])}
    p = tmp_path / "synthetic_actor.npz"
    np.savez(p, **{k: v.astype(np.float32) for k, v in arrays.items()}, activations=np.array(["tanh", "tanh"]))
    monkeypatch.setattr(R, "SEED2_NPZ_SHA256", R.sha256(p))
    monkeypatch.setattr(R.load_seed2_actor, "__defaults__", (R.sha256(p),))
    return p


# ---------------------------------------------------------------- numpy-only seed 2: equivalence with the frozen model
def test_release_export_matches_the_frozen_checkpoint_and_its_test_vectors(release_npz):
    a = R.load_seed2_actor(release_npz)
    tv = json.loads((release_npz.parents[1] / "verification/test_vectors.json").read_text())
    obs = np.array(tv["obs"], np.float32)
    want = np.array(tv["act"], np.float32).reshape(len(obs), -1)
    assert len(obs) >= 10 and np.max(np.abs(R.forward(a, obs) - want)) <= float(tv["tolerance"])
    if not CKPT.exists() or hashlib.sha256(CKPT.read_bytes()).hexdigest() != R.SEED2_CHECKPOINT_SHA256:
        pytest.skip("frozen checkpoint not present")
    from stable_baselines3 import PPO
    model = PPO.load(CKPT, device="cpu")
    rng = np.random.default_rng(71)
    o = rng.uniform(-5, 5, (4000, 6)).astype(np.float32)
    o[:2000, :3] *= 0.05                                         # also the small-signal region near upright
    sb3, _ = model.predict(o, deterministic=True)
    assert np.max(np.abs(R.forward(a, o) - sb3)) <= 1e-6


def test_numpy_forward_is_the_rwrl_export_forward():
    if not CKPT.exists():
        pytest.skip("frozen checkpoint not present")
    from stable_baselines3 import PPO
    from rwrl.rl.export import extract_actor, forward
    act = extract_actor(PPO.load(CKPT, device="cpu"))
    o = np.random.default_rng(1).uniform(-5, 5, (500, 6)).astype(np.float32)
    assert np.array_equal(R.forward(act, o), forward(act, o))


def test_a_different_or_malformed_model_file_is_refused(tmp_path, release_npz):
    bad = tmp_path / "x.npz"
    bad.write_bytes(release_npz.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="not the frozen"):
        R.load_seed2_actor(bad)
    d = dict(np.load(release_npz))
    d["W0"] = np.zeros((64, 5), np.float32)
    np.savez(tmp_path / "y.npz", **d)
    with pytest.raises(ValueError, match="6-input"):
        R.load_seed2_actor(tmp_path / "y.npz", expected_sha256=R.sha256(tmp_path / "y.npz"))


def test_observation_spec_is_the_trained_one():
    assert R.V2_SPEC == C.spec_for("v2")


def test_live_runner_imports_no_heavy_or_hardware_output_modules():
    code = ("import sys; sys.path.insert(0, %r); import hwprep.live_runner; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & {'torch', 'stable_baselines3', 'gymnasium', "
            "'scipy', 'rwrl', 'rwp', 'RPi', 'gpiozero', 'pigpio', 'lgpio', 'board'}))" % str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"
    for p in (ROOT / "hwprep/live_runner.py", ROOT / "scripts/live_motor_off.py"):
        tree = ast.parse(p.read_text())
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not names & set(R.FORBIDDEN_IMPORTS), names
        assert "motor_enabled=True" not in p.read_text()


# ---------------------------------------------------------------- Mode B guards (before anything touches the port)
@pytest.mark.parametrize("kw, answers, err", [
    ({}, ("MOTOR DISCONNECTED",), R.ConfirmationMissing),
    ({"confirm_motor_disconnected": True}, ("MOTOR DISCONNECTED",), ValueError),          # no model
    ({"confirm_motor_disconnected": True, "model": "M"}, ("motor disconnected",), R.ConfirmationMissing),
])
def test_mode_b_needs_flag_model_and_typed_confirmation(tmp_path, model_npz, kw, answers, err):
    if kw.get("model") == "M":
        kw = {**kw, "model": model_npz}
    opened = []
    with pytest.raises(err):
        R.run_live("B", 1.0, tmp_path / "run", CFG, port_factory=lambda p: opened.append(p),
                   input_fn=lambda p="": answers[0], **kw)
    assert opened == [] and not (tmp_path / "run").exists()


def test_existing_output_folder_is_never_reused(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        run(tmp_path, steady(10))


# ---------------------------------------------------------------- start-up and zero
def test_startup_failure_stops_before_any_data(tmp_path):
    s, port, _ = run(tmp_path, steady(10), port_kw={"sys_status": 1})
    assert s["status"] == "startup_failed" and s["startup"]["stage"] == "checks" and port.closed
    assert not (tmp_path / "run/imu_frame.csv").exists() and json.loads(
        (tmp_path / "run/run_summary.json").read_text())["status"] == "startup_failed"


def test_sensor_that_never_opens_is_reported(tmp_path):
    clock = Clock()
    port = LivePort(clock, steady(10))
    port.regs[0x00] = 0x11                                      # wrong chip ID on every try
    s = R.run_live("A", 1.0, tmp_path / "run", CFG, port_factory=lambda p: port, clock=clock, sleep=clock.sleep,
                   input_fn=lambda p="": "")
    assert s["status"] == "startup_failed" and s["startup"]["stage"] == "open"
    assert len(s["startup"]["open_attempts"]) >= 2


def test_zero_is_measured_from_a_still_upright_hold_and_confirmed(tmp_path):
    s, _, sc = run(tmp_path, steady(400, pitch=2.0))
    z = s["zero"]
    assert s["status"] == "completed" and z["pitch_zero_deg"] == pytest.approx(2.03125, abs=0.04)
    assert "PROVISIONAL" in z["status"] and "UPRIGHT" in sc.prompts[0]
    fr = rows(tmp_path / "run/imu_frame.csv")
    assert sum(r["phase"] == "zero" for r in fr) == 200 and sum(r["phase"] == "run" for r in fr) == 100


@pytest.mark.parametrize("items, answers, why", [
    ([frame(5.0, 1.0)] * 400, ("", "yes"), "not still enough"),
    ([frame(0.0, 1.0 + 0.1 * k) for k in range(400)], ("", "yes"), "not still enough"),
    (["busy", "busy"] * 300, ("", "yes"), "valid"),
    (steady(400), ("", "no"), "did not accept"),
])
def test_zero_refuses_motion_bad_data_or_no_confirmation(tmp_path, items, answers, why):
    s, _, _ = run(tmp_path, items, answers=answers)
    assert s["status"] == "zero_failed" and why in s["zero"]["reason"]
    assert not (tmp_path / "run/imu_stream.csv").exists()


def test_supplied_zero_skips_the_measurement_but_stays_provisional(tmp_path):
    s, _, sc = run(tmp_path, steady(200), pitch_zero=1.5, answers=())
    assert s["status"] == "completed" and s["zero"]["method"] == "operator-supplied value"
    assert "PROVISIONAL" in s["zero"]["status"] and sc.prompts == []


# ---------------------------------------------------------------- Mode A
def test_mode_a_logs_live_data_without_running_the_controller(tmp_path):
    s, _, _ = run(tmp_path, steady(250) + ["busy"] + steady(200))
    sess = s["session"]
    assert s["status"] == "completed" and sess["slots_run"] == 100 and sess["controller_calls"] == 0
    assert sess["latches"][0]["reason"] == "wheel speed: " + U.UnavailableWheel.label and sess["actuated_nonzero"] == 0
    assert sess["imu_valid"] >= 97
    st = dataio.load(tmp_path / "run/imu_stream.csv")
    cl = dataio.load(tmp_path / "run/command_log.csv")
    fa = U.load_frames(tmp_path / "run/imu_frame.csv")
    assert st.ok and cl.ok and fa.ok, (st.errors, cl.errors, fa.errors)
    assert st.meta["omega_source"].startswith("unavailable") and st.meta["mode"] == "A" and st.meta["complete"]
    assert np.all(cl["sent"] == 0) and np.all(cl["actuated"] == 0) and int(st["omega_ok"].sum()) == 0
    assert any(r["attempts"] == "2.0" for r in rows(tmp_path / "run/imu_frame.csv"))   # the busy reply was retried


# ---------------------------------------------------------------- Mode B
def test_mode_b_runs_seed2_on_live_inputs_and_logs_the_assumption(tmp_path, model_npz):
    items = steady(200) + [frame(3.0 * math.sin(k / 15), 1.0 + 2.0 * math.sin(k / 30)) for k in range(400)]
    s, _, _ = run(tmp_path, items, mode="B", seconds=2.0, answers=("MOTOR DISCONNECTED", "", "yes"),
                  model=model_npz, confirm_motor_disconnected=True)
    sess = s["session"]
    assert s["status"] == "completed" and sess["controller_calls"] >= 190 and sess["actuated_nonzero"] == 0
    assert sess["max_abs_sent"] <= CFG["command"]["limit"] + 1e-12 and sess["inference_ms"]["calls"] >= 190
    assert s["model"]["sha256"] == R.sha256(model_npz) and s["model"]["verified"]
    st = dataio.load(tmp_path / "run/imu_stream.csv")
    cl = dataio.load(tmp_path / "run/command_log.csv")
    assert st.ok and cl.ok and st.meta["omega_assumed"] is True and "ASSUMED" in st.meta["omega_source"]
    a = R.load_seed2_actor(model_npz)
    hist, checked = [0.0, 0.0, 0.0], 0
    for th, thd, raw, sent in zip(cl["theta"], cl["theta_dot"], cl["raw"], cl["sent"]):
        if math.isfinite(th):                                 # the controller was called on this row
            o = C.build_observation(R.V2_SPEC, th, thd, 0.0, hist)
            assert raw == pytest.approx(float(R.forward(a, o)[0, 0]), abs=1e-6)   # inputs logged with 9 decimals
            checked += 1
        hist = [sent] + hist[:-1]                             # the gate history holds every SENT command
    assert checked == sess["controller_calls"]
    assert np.all(np.abs(cl["sent"]) <= CFG["command"]["limit"] + 1e-9) and np.all(cl["actuated"] == 0)


# ---------------------------------------------------------------- safety events
def test_repeated_frames_latch_and_a_reset_request_is_refused(tmp_path, model_npz):
    same = frame(0.0, 1.0)
    items = steady(200) + steady(20) + [same, same, same] + steady(300)
    s, _, _ = run(tmp_path, items, mode="B", seconds=1.5, answers=("MOTOR DISCONNECTED", "", "yes"),
                  model=model_npz, confirm_motor_disconnected=True, commands=[(3.6, "r")])
    ev = events(tmp_path)
    latch = [d for k, d in ev if k == "latch"]
    assert latch and latch[0].startswith("stale input (repeated frame)")
    assert ("operator_reset_refused", f"refused: mid-run resets are disabled (#89); latch kept: {latch[0]}") in ev
    sess = s["session"]
    assert sess["resets"] == 0 and sess["resets_refused"] == 1 and sess["latched_at_end"] and len(sess["latches"]) == 1
    st = dataio.load(tmp_path / "run/imu_stream.csv")
    assert int(st["stale"].sum()) >= 1 and int(st["repeated"].sum()) >= 2
    cl = rows(tmp_path / "run/command_log.csv")
    after = cl[cl.index(next(r for r in cl if r["latched"] == "1.0")):]
    assert all(r["latched"] == "1.0" and r["sent_duty"] == "0.0" and r["theta_rad"] == "nan" for r in after)


def test_mode_a_reset_requests_are_refused_and_q_stops(tmp_path):
    s, _, _ = run(tmp_path, steady(600), seconds=3.0, pitch_zero=1.0, answers=(), commands=[(1.6, "r"), (2.5, "q")])
    ev = events(tmp_path)
    assert ("operator_reset_refused", "refused: mid-run resets are disabled (#89); latch kept: wheel speed: "
            + U.UnavailableWheel.label) in ev
    assert not any(k == "operator_reset" for k, _ in ev) and s["session"]["resets"] == 0
    assert s["status"] == "stopped_by_operator" and ("operator_stop", "q") in ev
    s2, _, _ = run(tmp_path / "b", steady(200), seconds=0.5, pitch_zero=1.0, answers=(), commands=[(0.0, "r")])
    assert ("operator_reset_refused", "refused: mid-run resets are disabled (#89); not latched") in events(tmp_path / "b")
    assert s2["session"]["resets_refused"] == 1


def test_watchdog_latches_on_a_scheduler_stall_of_more_than_two_periods(tmp_path, model_npz):
    clock = LateClock(armed_after=3.3, at=30, extra=0.025)                   # wakes 25 ms late, read is normal
    s, _, _ = run(tmp_path, steady(600), mode="B", seconds=1.0, answers=("MOTOR DISCONNECTED", "", "yes"),
                  model=model_npz, confirm_motor_disconnected=True, clock=clock)
    sess = s["session"]
    assert sess["watchdog_events"] == 1 and sess["missed_slots"] == 2
    assert sess["latches"][0]["reason"].startswith("watchdog: control loop 25.0 ms late")
    ev = events(tmp_path)
    assert ("watchdog", sess["latches"][0]["reason"]) in ev and any(k == "missed_slots" for k, _ in ev)
    assert sess["slots_run"] + sess["missed_slots"] == 100
    cl = rows(tmp_path / "run/command_log.csv")
    assert all(r["sent_duty"] == "0.0" for r in cl[cl.index(next(r for r in cl if r["latched"] == "1.0")):])


def test_a_slow_read_latches_first_and_the_watchdog_still_reports(tmp_path, model_npz):
    items = steady(200) + steady(30) + [("slow", frame(0.0, 1.125), 0.035)] + steady(300)     # a NEW frame
    s, _, _ = run(tmp_path, items, mode="B", seconds=1.0, answers=("MOTOR DISCONNECTED", "", "yes"),
                  model=model_npz, confirm_motor_disconnected=True)
    sess = s["session"]
    assert sess["latches"][0]["reason"].startswith("stale input (slow read)")
    assert sess["watchdog_events"] == 1 and sess["missed_slots"] == 2
    wd = [d for k, d in events(tmp_path) if k == "watchdog"]
    assert wd[0].startswith("watchdog: control loop 27.2 ms late") and "already latched: stale input" in wd[0]


def test_one_missed_slot_is_logged_without_a_watchdog_latch(tmp_path):
    items = steady(30) + [("slow", frame(0.0, 1.125), 0.019)] + steady(300)       # 21 ms read: 1 slot lost
    s, _, _ = run(tmp_path, items, seconds=1.0, pitch_zero=1.0, answers=())
    assert s["session"]["watchdog_events"] == 0 and s["session"]["missed_slots"] == 1


def test_ctrl_c_keeps_every_row_and_reports_interrupted(tmp_path):
    items = steady(200) + steady(50) + [KeyboardInterrupt()]
    try:
        s, _, _ = run(tmp_path, items)
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C escaped the runner instead of a fail-closed shutdown")
    assert s["status"] == "interrupted" and s["session"]["slots_run"] == 50
    st = dataio.load(tmp_path / "run/imu_stream.csv")
    assert st.ok and len(st["t"]) == 50 and st.meta["complete"] and st.meta["status"] == "interrupted"
    assert json.loads((tmp_path / "run/run_summary.json").read_text())["status"] == "interrupted"


def test_unexpected_exception_fails_closed_with_logs_and_traceback(tmp_path, monkeypatch):
    real, n = R.stream_row, {"i": 0}

    def boom(rec):
        n["i"] += 1
        if n["i"] == 40:
            raise RuntimeError("simulated software fault")
        return real(rec)
    monkeypatch.setattr(R, "stream_row", boom)
    s, port, _ = run(tmp_path, steady(400))
    assert s["status"] == "failed" and "simulated software fault" in s["error"] and "Traceback" in s["traceback"]
    assert port.closed and s["session"]["slots_run"] == 39
    assert dataio.load(tmp_path / "run/command_log.csv").meta["complete"]


def test_an_actuated_record_stops_the_run(tmp_path, monkeypatch):
    real = U.UartMotorOffPipeline.step

    def step(self, f, now_s=None):
        r = real(self, f, now_s)
        r.actuated = 0.2
        return r
    monkeypatch.setattr(U.UartMotorOffPipeline, "step", step)
    s, _, _ = run(tmp_path, steady(400))
    assert s["status"] == "failed" and "MotorEnableRefused" in s["error"]


# ---------------------------------------------------------------- recorded Test U4 frames
def _u4(n0, n):
    if not U4.exists():
        pytest.skip("Test U4 recording not available")
    with open(U4, newline="") as fh:
        r = [x for i, x in enumerate(csv.DictReader(fh)) if n0 <= i < n0 + n]
    return [bytes.fromhex(x["raw_hex"]) for x in r]


def test_u4_still_frames_reproduce_the_known_stationary_latch_in_mode_b(tmp_path, model_npz):
    """Rows 200-440 of U4 contain the first still-board stale latch of the replay (row ~227): it must latch again."""
    items = _u4(0, 200) + _u4(200, 300)
    s, _, _ = run(tmp_path, items, mode="B", seconds=3.0, answers=("MOTOR DISCONNECTED", "", "yes"),
                  model=model_npz, confirm_motor_disconnected=True)
    sess = s["session"]
    assert s["status"] == "completed" and sess["latches"][0]["reason"].startswith("stale input (repeated frame)")
    assert sess["actuated_nonzero"] == 0 and sess["resets"] == 0 and sess["controller_calls"] > 0


def test_u4_tilt_frames_in_mode_a(tmp_path):
    items = _u4(0, 200) + _u4(60000, 500)
    s, _, _ = run(tmp_path, items, seconds=5.0)
    assert s["status"] == "completed" and s["session"]["imu_valid"] >= 495 and s["session"]["controller_calls"] == 0


# ---------------------------------------------------------------- command line
def test_cli_refuses_mode_b_without_confirmation_and_shows_help(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "scripts/live_motor_off.py"), "--help"], capture_output=True,
                         text=True, check=True).stdout
    assert "--confirm-motor-disconnected" in out and "r + Enter   is refused" in out
    sys.path.insert(0, str(ROOT / "scripts"))
    import live_motor_off as M

    class Con:
        def input(self, p=""):
            return "MOTOR DISCONNECTED"

        def commands(self):
            return []
    assert M.main(["--out", str(tmp_path / "x"), "--mode", "B"], console=Con()) == 2
    assert not (tmp_path / "x").exists()


def test_incremental_writer_refuses_existing_files_and_marks_completion(tmp_path):
    from hwprep import synthetic as S
    w = dataio.IncrementalWriter(tmp_path / "a.csv", "imu_stream", ("t", "theta", "theta_dot"), S._meta(**S.IMU_META),
                                 units={"theta": "deg"}, flush_every=2)
    assert json.loads(dataio.meta_path(tmp_path / "a.csv").read_text())["complete"] is False
    for k in range(5):
        w.write({"t": 0.01 * k, "theta": math.radians(k), "theta_dot": 0.0})
    w.close(status="done")
    ds = dataio.load(tmp_path / "a.csv")
    assert ds.ok and ds.meta["rows"] == 5 and ds.meta["complete"] and ds.meta["status"] == "done"
    assert np.allclose(ds["theta"], np.radians(np.arange(5)))
    with pytest.raises(FileExistsError):
        dataio.IncrementalWriter(tmp_path / "a.csv", "imu_stream", ("t", "theta", "theta_dot"), S._meta(**S.IMU_META))
    with pytest.raises(ValueError):
        dataio.IncrementalWriter(tmp_path / "b.csv", "imu_stream", ("t", "nope"), S._meta(**S.IMU_META))
    with pytest.raises(ValueError):
        dataio.IncrementalWriter(tmp_path / "c.csv", "imu_stream", ("t",), S._meta(**S.IMU_META), version="v1")


# ---------------------------------------------------------------- publication review: reset, assumptions, labels, exits
def _calls(tmp_path):
    return [(float(r["t_s"]), r["theta_rad"] != "nan", r["latched"]) for r in rows(tmp_path / "run/command_log.csv")]


def test_a_reset_request_after_a_latch_leaves_every_record_unchanged(tmp_path, model_npz, fixed_inference_clock):
    """A refused reset must not touch the gate, validator or controller: the frame, stream and command records are
    byte-identical to the same run without any request. (Re-acquisition after a pipeline reset is still covered by
    the offline pipeline tests in test_hwprep_uart_link.py; the live runner no longer resets.)"""
    same = frame(0.0, 1.0)
    items = steady(200) + steady(20) + [same, same, same] + steady(300)
    b = dict(mode="B", seconds=1.5, answers=("MOTOR DISCONNECTED", "", "yes"), model=model_npz,
             confirm_motor_disconnected=True)
    run(tmp_path / "plain", items, **b)
    s, _, _ = run(tmp_path / "asked", items, commands=[(3.3, "r"), (3.6, "r"), (3.61, "r"), (4.0, "r")], **b)
    for name in RECORD_FILES:
        assert (tmp_path / "asked/run" / name).read_bytes() == (tmp_path / "plain/run" / name).read_bytes(), name
    assert s["session"]["resets_refused"] == 4 and s["session"]["resets"] == 0
    details = [d for k, d in events(tmp_path / "asked") if k == "operator_reset_refused"]
    assert details[0].endswith("not latched") and all("latch kept: stale input" in d for d in details[1:])


def test_a_stalled_sensor_stays_latched_whatever_the_operator_types(tmp_path, model_npz):
    same = frame(0.0, 1.0)
    items = steady(200) + steady(20) + [same] * 400                     # the sensor stalls and never recovers
    s, _, _ = run(tmp_path, items, mode="B", seconds=1.5, answers=("MOTOR DISCONNECTED", "", "yes"), model=model_npz,
                  confirm_motor_disconnected=True, commands=[(3.6, "r"), (4.0, "r")])
    sess = s["session"]
    assert sess["resets"] == 0 and sess["resets_refused"] == 2 and len(sess["latches"]) == 1
    assert sess["latches"][0]["reason"].startswith("stale input (repeated frame)") and sess["latched_at_end"]
    t_latch = float(next(r["t_s"] for r in rows(tmp_path / "run/events.csv") if r["kind"] == "latch"))
    assert not any(c[1] for c in _calls(tmp_path) if c[0] >= t_latch)    # no inference after the latch
    assert all(r["sent_duty"] == "0.0" for r in rows(tmp_path / "run/command_log.csv")
               if float(r["t_s"]) >= t_latch)


def test_mode_b_logs_the_zero_wheel_speed_assumption_everywhere(tmp_path, model_npz):
    s, _, _ = run(tmp_path, steady(500), mode="B", answers=("MOTOR DISCONNECTED", "", "yes"), model=model_npz,
                  confirm_motor_disconnected=True)
    assert any("ASSUMED 0 rad/s" in a for a in s["assumptions"]) and "ASSUMED" in s["mode_scope"]["wheel"]
    st, cl = dataio.load(tmp_path / "run/imu_stream.csv"), dataio.load(tmp_path / "run/command_log.csv")
    assert st.meta["omega_assumed"] is True and cl.meta["omega_assumed"] is True
    assert "ASSUMED" in cl.meta["omega_source"] and int(st["omega_ok"].sum()) == s["session"]["imu_valid"]
    assert any(k == "start" and "ASSUMED 0 rad/s" in d for k, d in events(tmp_path))


def test_the_upright_reference_is_labelled_provisional_everywhere(tmp_path):
    s, _, sc = run(tmp_path, steady(400))
    assert "not a bicycle calibration" in sc.prompts[0] and "PROVISIONAL" in s["zero"]["status"]
    assert any(k == "zero" and "PROVISIONAL, not a bicycle calibration" in d for k, d in events(tmp_path))
    assert any("PROVISIONAL" in a for a in s["assumptions"])
    st = dataio.load(tmp_path / "run/imu_stream.csv")
    assert st.meta["mapping_verified"] is False and "not the bicycle upright" in st.meta["upright_reference"]


@pytest.mark.parametrize("case", ["A_completed", "B_completed", "interrupted", "failed", "stopped", "reset"])
def test_every_exit_path_stays_motor_disabled(tmp_path, model_npz, monkeypatch, case):
    b = dict(mode="B", answers=("MOTOR DISCONNECTED", "", "yes"), model=model_npz, confirm_motor_disconnected=True)
    same = frame(0.0, 1.0)
    if case == "A_completed":
        s, _, _ = run(tmp_path, steady(400))
    elif case == "B_completed":
        s, _, _ = run(tmp_path, steady(400), **b)
    elif case == "interrupted":
        s, _, _ = run(tmp_path, steady(260) + [KeyboardInterrupt()], **b)
    elif case == "failed":
        monkeypatch.setattr(R.NumpyActor, "act", lambda self, o: (_ for _ in ()).throw(RuntimeError("boom")))
        s, _, _ = run(tmp_path, steady(400), **b)
    elif case == "stopped":
        s, _, _ = run(tmp_path, steady(600), seconds=3.0, commands=[(3.6, "q")], **b)
    else:
        s, _, _ = run(tmp_path, steady(220) + [same] * 3 + steady(400), seconds=1.5, commands=[(3.6, "r")], **b)
    assert s["motor_output"].startswith("none") and s["session"]["actuated_nonzero"] == 0
    cl = rows(tmp_path / "run/command_log.csv")
    assert cl and all(r["actuated_duty"] == "0.0" for r in cl)
    assert all(abs(float(r["sent_duty"])) <= CFG["command"]["limit"] + 1e-9 for r in cl)
    assert json.loads((tmp_path / "run/run_summary.json").read_text())["status"] == s["status"]
    assert dataio.load(tmp_path / "run/command_log.csv").meta["complete"]


# ---------------------------------------------------------------- #89: latches shown at once, no mid-run resets
B_RUN = dict(mode="B", answers=("MOTOR DISCONNECTED", "", "yes"), confirm_motor_disconnected=True)
SAME = frame(0.0, 1.0)
# every latch reason the live loop can produce: (mode, run frames after the 200 zero frames, clock, expected reason).
# Not reachable live and covered by the validator tests instead: "stale input (late)" (a frame is used as soon as it
# is read), "timestamp not increasing" (monotonic clock), "non-finite reading" (int16 frames are always finite).
LATCH_CASES = {
    "stale_repeated_frame": ("B", steady(20) + [SAME] * 3 + steady(300), None, "stale input (repeated frame)"),
    "uart_read_failed": ("B", steady(20) + [OSError("simulated line fault")] + steady(300), None, "UART read failed"),
    "slow_read": ("B", steady(20) + [("slow", frame(0.0, 1.125), 0.035)] + steady(300), None,
                  "stale input (slow read)"),
    "gap": ("B", steady(400), (3.3, 30, 0.015), "stale input (gap)"),
    "watchdog": ("B", steady(400), (3.3, 30, 0.025), "watchdog: control loop"),
    "lean_jump": ("B", steady(20) + [frame(0.0, 25.0)] + steady(300), None, "lean jump"),
    "gyro_jump": ("B", steady(20) + [frame(500.0, 1.0)] + steady(300), None, "gyro jump"),
    "outside_sensor_range": ("B", steady(20) + [frame(2040.0, 1.0)] * 2 + steady(300), None,
                             "outside the sensor range"),
    "implausible_lean": ("B", steady(20) + [frame(0.0, 100.0)] + steady(300), None, "lean outside the plausible range"),
    "logger_suspect_flag": ("B", steady(20) + [frame(8.0, 1.0), frame(0.0, 1.0)] + steady(300), None,
                            "logger suspect flag"),
    "non_finite_controller_output": ("B", steady(400), None, "non-finite controller output"),
    "wheel_speed_unavailable": ("A", steady(400), None, "wheel speed: " + U.UnavailableWheel.label),
}


@pytest.mark.parametrize("case", sorted(LATCH_CASES))
def test_every_latch_reason_is_shown_at_once_and_holds_zero_to_the_end(tmp_path, model_npz, monkeypatch, case):
    mode, items, late, reason = LATCH_CASES[case]
    clock = LateClock(*late) if late else Clock()
    notes = Notes(clock)
    if case == "non_finite_controller_output":
        # a NaN from the forward pass itself, so the real (timed) NumpyActor.act still runs
        monkeypatch.setattr(R, "forward", lambda actor, obs: np.array([[np.nan]], dtype=np.float32))
    kw = dict(B_RUN, model=model_npz) if mode == "B" else {}
    s, _, _ = run(tmp_path, steady(200) + items, seconds=1.0, clock=clock, notify=notes, **kw)
    sess = s["session"]
    assert s["status"] == "completed" and sess["latches"][0]["reason"].startswith(reason), sess["latches"]
    slot, full = sess["latches"][0]["slot"], sess["latches"][0]["reason"]
    latch_ev = next(r for r in rows(tmp_path / "run/events.csv") if r["kind"] == "latch")
    shown = [(t, m) for t, m in notes.msgs if " LATCH: " in m]
    assert len(shown) == 1 and shown[0][1].startswith(f"[slot {slot}] LATCH: {full} -- ")
    assert shown[0][0] == float(latch_ev["t_s"])                     # same clock reading as the logged event
    assert shown[0][1].endswith(R.LATCH_NOTE[mode])
    if case == "watchdog":                     # shown at the slot where the lateness was found, before the latch row
        wd_ev = next(r for r in rows(tmp_path / "run/events.csv") if r["kind"] == "watchdog")
        wd = [(t, m) for t, m in notes.msgs if " WATCHDOG: " in m]
        assert len(wd) == 1 and wd[0] == (float(wd_ev["t_s"]), f"[slot {wd_ev['slot']}] WATCHDOG: {wd_ev['detail']}")
        assert wd[0][0] <= shown[0][0]
    cl = rows(tmp_path / "run/command_log.csv")
    first = cl.index(next(r for r in cl if r["latched"] == "1.0"))
    assert all(r["latched"] == "1.0" and r["sent_duty"] == "0.0" for r in cl[first:])
    assert all(r["theta_rad"] == "nan" for r in cl[first + 1:])         # no inference after the latching row
    assert all(r["actuated_duty"] == "0.0" for r in cl) and sess["actuated_nonzero"] == 0
    assert sess["latched_at_end"] and len(sess["latches"]) == 1 and sess["notify_failures"] == 0


def test_refused_resets_are_shown_and_a_later_watchdog_is_still_reported(tmp_path, model_npz):
    clock = Clock()
    notes = Notes(clock)
    items = steady(230) + [("slow", frame(0.0, 1.125), 0.035)] + steady(300)
    s, _, _ = run(tmp_path, items, seconds=1.0, clock=clock, notify=notes, model=model_npz,
                  commands=[(3.8, "r")], **B_RUN)                       # latch at about 3.67 s
    texts = [m for _, m in notes.msgs]
    assert [m.split(": ")[0].split("] ")[1] for m in texts] == ["LATCH", "WATCHDOG", "RESET REFUSED"]
    assert "already latched: stale input (slow read)" in texts[1]
    assert "latch kept: stale input (slow read)" in texts[2] and texts[2].endswith("q + Enter or Ctrl+C.")
    assert s["session"]["resets_refused"] == 1 and s["session"]["latched_at_end"]


def test_a_failing_terminal_never_changes_the_run_or_its_records(tmp_path, model_npz, fixed_inference_clock):
    items = steady(220) + [SAME] * 3 + steady(300)
    b = dict(B_RUN, seconds=1.5, model=model_npz)
    run(tmp_path / "plain", items, **b)
    clock = Clock()
    s, _, _ = run(tmp_path / "broken", items, clock=clock, notify=Notes(clock, fail=True), commands=[(3.6, "r")], **b)
    for name in RECORD_FILES:
        assert (tmp_path / "broken/run" / name).read_bytes() == (tmp_path / "plain/run" / name).read_bytes(), name
    sess = s["session"]
    assert s["status"] == "completed" and sess["notify_failures"] == 2 and sess["latched_at_end"]
    assert [d for k, d in events(tmp_path / "broken") if k == "notify_failed"] == ["OSError: terminal gone"] * 2


@pytest.mark.parametrize("mode", ["A", "B"])
def test_without_reset_requests_the_terminal_hook_changes_no_file(tmp_path, model_npz, mode, fixed_inference_clock):
    items = steady(220) + [SAME] * 3 + steady(300)
    kw = dict(B_RUN, model=model_npz) if mode == "B" else {}
    run(tmp_path / "plain", items, seconds=1.5, **kw)
    clock = Clock()
    run(tmp_path / "shown", items, seconds=1.5, clock=clock, notify=Notes(clock), **kw)
    for name in RECORD_FILES + ("events.csv",):
        assert (tmp_path / "shown/run" / name).read_bytes() == (tmp_path / "plain/run" / name).read_bytes(), name


def test_ctrl_c_or_q_after_a_latch_ends_the_session_fail_closed(tmp_path, model_npz):
    items = steady(220) + [SAME] * 3 + steady(30) + [KeyboardInterrupt()]
    clock = Clock()
    notes = Notes(clock)
    s, port, _ = run(tmp_path / "c", items, seconds=1.5, clock=clock, notify=notes, model=model_npz, **B_RUN)
    assert s["status"] == "interrupted" and port.closed and s["session"]["latched_at_end"]
    assert any(" LATCH: stale input (repeated frame)" in m for _, m in notes.msgs)
    for name in ("imu_frame.csv", "imu_stream.csv", "command_log.csv"):
        assert dataio.load(tmp_path / "c/run" / name).meta["status"] == "interrupted"
    s2, _, _ = run(tmp_path / "q", steady(220) + [SAME] * 3 + steady(300), seconds=1.5, model=model_npz,
                   commands=[(3.6, "q")], **B_RUN)
    assert s2["status"] == "stopped_by_operator" and s2["session"]["latched_at_end"]
    for s_ in (s, s2):
        assert s_["session"]["actuated_nonzero"] == 0 and s_["reset_policy"] == R.RESET_POLICY


def _cli():
    sys.path.insert(0, str(ROOT / "scripts"))
    import live_motor_off as M
    return M


def test_console_notify_never_waits_for_a_slow_terminal():
    M = _cli()
    release = threading.Event()

    class SlowTerminal:
        def __init__(self):
            self.text = []

        def write(self, s):
            release.wait(5)
            self.text.append(s)

        def flush(self):
            pass
    out = SlowTerminal()
    con = M.Console(stream=io.StringIO(""), out=out)
    queued = threading.Event()

    def send():                               # in a helper thread, so a blocking notify fails fast instead of hanging
        for i in range(200):
            con.notify(f"msg {i}")
        queued.set()
    t0 = time.perf_counter()
    threading.Thread(target=send, daemon=True).start()
    ok = queued.wait(1.0)
    elapsed = time.perf_counter() - t0
    release.set()
    assert ok and elapsed < 0.5                # 200 messages queued while the terminal is stuck
    con.drain(5)
    assert "".join(out.text).count("msg ") == 200


def test_console_reports_a_broken_terminal_through_notify():
    M = _cli()

    class Broken:
        def write(self, s):
            raise OSError("terminal gone")

        def flush(self):
            pass
    con = M.Console(stream=io.StringIO(""), out=Broken())
    con.notify("first")
    con.drain(2)
    with pytest.raises(RuntimeError, match="terminal output failed"):
        con.notify("second")


def test_cli_shows_the_latch_on_the_terminal(tmp_path):
    """End to end through scripts/live_motor_off.py (real clock, mocked port): Mode A latches at once on the missing
    wheel speed, the message reaches the terminal, and r is refused."""
    M = _cli()
    out = io.StringIO()
    con = M.Console(stream=io.StringIO("\nyes\n"), out=out)
    con_cmds = iter([[], [], [], ["r"]])
    con.commands = lambda: next(con_cmds, [])
    port = LivePort(Clock(), steady(400))
    rc = M.main(["--out", str(tmp_path / "cli"), "--seconds", "0.3"], port_factory=lambda p: port, console=con)
    text = out.getvalue()
    assert rc == 0 and " LATCH: wheel speed: " in text and " RESET REFUSED: " in text
    ev = rows(tmp_path / "cli/events.csv")
    assert any(r["kind"] == "operator_reset_refused" for r in ev)


# ---------------------------------------------------------------- command_log v1: called flag, per-call timing, t_cmd
def _cmd(tmp_path):
    return rows(tmp_path / "run/command_log.csv")


@pytest.mark.parametrize("case", sorted(LATCH_CASES))
def test_the_called_flag_is_exact_in_every_latch_scenario(tmp_path, model_npz, monkeypatch, case):
    mode, items, late, _ = LATCH_CASES[case]
    if case == "non_finite_controller_output":
        monkeypatch.setattr(R, "forward", lambda actor, obs: np.array([[np.nan]], dtype=np.float32))
    kw = dict(B_RUN, model=model_npz) if mode == "B" else {}
    s, _, _ = run(tmp_path, steady(200) + items, seconds=1.0, clock=LateClock(*late) if late else Clock(), **kw)
    cl = _cmd(tmp_path)
    called = [r["called"] for r in cl]
    assert set(called) <= {"0.0", "1.0"}
    first = next(i for i, r in enumerate(cl) if r["latched"] == "1.0")
    # recorded at the call: exactly the rows whose controller inputs were logged
    assert all((r["called"] == "1.0") == (r["theta_rad"] != "nan") for r in cl)
    assert all(r["called"] == "0.0" for r in cl[first + 1:])                  # never after the latch
    assert called.count("1.0") == s["session"]["controller_calls"]
    inf = s["session"]["inference_ms"]
    assert (inf or {}).get("calls", 0) == called.count("1.0")
    if case == "non_finite_controller_output":                               # the call happened; its output failed
        assert cl[first]["called"] == "1.0" and cl[first]["raw_duty"] == "nan" and cl[first]["sent_duty"] == "0.0"
        assert cl[first]["infer_ms"] != "nan"
    if mode == "A":
        assert called.count("1.0") == 0 and all(r["infer_ms"] == "nan" for r in cl)
    assert all(r["actuated_duty"] == "0.0" for r in cl) and s["session"]["actuated_nonzero"] == 0


def test_per_call_inference_time_is_the_measured_duration(tmp_path, model_npz, fixed_inference_clock):
    s, _, _ = run(tmp_path, steady(220) + [SAME] * 3 + steady(300), seconds=1.5, model=model_npz, **B_RUN)
    cl = _cmd(tmp_path)
    timed = [float(r["infer_ms"]) for r in cl if r["called"] == "1.0"]
    assert timed and all(v == pytest.approx(0.125, abs=1e-9) for v in timed)          # the fake perf_counter step
    assert all(r["infer_ms"] == "nan" for r in cl if r["called"] == "0.0")
    inf = s["session"]["inference_ms"]
    assert inf["calls"] == len(timed) == 20
    for k in ("median", "max", "p95", "p99"):
        assert inf[k] == pytest.approx(0.125, abs=1e-9), k


def test_decision_time_follows_the_read_and_adds_no_time_to_the_loop(tmp_path, model_npz):
    s, _, _ = run(tmp_path, steady(400), seconds=1.0, model=model_npz, **B_RUN)
    fr = [r for r in rows(tmp_path / "run/imu_frame.csv") if r["phase"] == "run"]
    cl = _cmd(tmp_path)
    t_sched = np.array([float(r["t_sched_s"]) for r in fr])
    t_end = np.array([float(r["t_end_s"]) for r in fr])
    t_cmd = np.array([float(r["t_cmd_s"]) for r in cl])
    assert np.allclose(np.diff(t_sched), 0.01, atol=1e-9)                     # the 10 ms schedule is unchanged
    assert np.all(t_cmd >= t_end - 1e-9) and np.all(np.diff(t_cmd) > 0)
    dec = s["session"]["decision_ms"]
    assert dec["rows"] == len(cl) == 100
    assert dec["max"] == pytest.approx(float(np.max((t_cmd - t_sched) * 1e3)), abs=1e-6)
    assert s["session"]["missed_slots"] == 0 and s["session"]["watchdog_events"] == 0


def test_a_call_without_its_timing_record_fails_the_run_closed(tmp_path, model_npz, monkeypatch):
    monkeypatch.setattr(R.NumpyActor, "act", lambda self, o: np.float32(0.0))   # a call that records no timing
    s, _, _ = run(tmp_path, steady(400), seconds=1.0, model=model_npz, **B_RUN)
    assert s["status"] == "failed" and "timing records (0) do not match the call (True)" in s["error"]
    assert all(r["actuated_duty"] == "0.0" for r in _cmd(tmp_path))


def test_the_measurements_do_not_load_the_loop(tmp_path, model_npz):
    """Wall-clock cost of a whole slot (read, validation, inference, gate, logging) on this computer, with the fake
    clock. Loose bound: far below the 10 ms period. Not a Raspberry Pi measurement."""
    t0 = time.perf_counter()
    s, _, _ = run(tmp_path, steady(1200), seconds=10.0, model=model_npz, **B_RUN)
    per_slot_ms = 1e3 * (time.perf_counter() - t0) / s["session"]["slots_run"]
    assert s["session"]["slots_run"] == 1000 and per_slot_ms < 2.0, per_slot_ms


# ---------------------------------------------------------------- input provenance
def test_injected_input_is_marked_synthetic_everywhere(tmp_path, model_npz):
    s, _, _ = run(tmp_path, steady(400), seconds=1.0, model=model_npz, **B_RUN)
    p = s["provenance"]
    assert p["input_source"] == "injected" and p["synthetic"] is True
    assert "NOT independent proof" in p["provenance_basis"]
    assert p["device_model"] is None and s["summary_schema"] == 2
    for f in ("imu_frame", "imu_stream", "command_log"):
        m = json.loads((tmp_path / f"run/{f}.csv.meta.json").read_text())
        assert m["synthetic"] is True and m["input_source"] == "injected" and "NOT independent" in m["provenance_basis"]
    cl = dataio.load(tmp_path / "run/command_log.csv")
    assert cl.ok and cl.meta["contract_version"] == "v1"


def test_the_serial_code_path_is_recorded_but_never_called_proof(tmp_path, model_npz, monkeypatch):
    """The normal path (no port_factory): open_uart is replaced by the mock port, so this is still synthetic data
    that the runner reports as 'serial' - exactly why the record says it is not proof of hardware."""
    clock = Clock()
    port = LivePort(clock, steady(400))
    monkeypatch.setattr(R.pi_tool("bno055_uart_diag"), "open_uart", lambda p: port)
    sc = Script(clock, ("MOTOR DISCONNECTED", "", "yes"))
    s = R.run_live("B", 1.0, tmp_path / "run", CFG, clock=clock, sleep=clock.sleep, input_fn=sc.input,
                   commands=sc.commands, model=model_npz, confirm_motor_disconnected=True)
    p = s["provenance"]
    assert s["status"] == "completed" and p["input_source"] == "serial" and p["synthetic"] is False
    assert p["serial_device"] == "/dev/serial0" and "NOT independent proof" in p["provenance_basis"]
    assert "device_model" in p and "serial_device_resolved" in p
    m = json.loads((tmp_path / "run/command_log.csv.meta.json").read_text())
    assert m["input_source"] == "serial" and m["synthetic"] is False


def test_provenance_records_the_board_model_when_the_kernel_reports_one():
    p = R.input_provenance("/dev/serial0", injected=False, device_model=lambda: "Raspberry Pi 4 Model B Rev 1.5")
    assert p["device_model"] == "Raspberry Pi 4 Model B Rev 1.5" and p["input_source"] == "serial"
    assert set(p) == {"input_source", "synthetic", "provenance_basis", "input_detail", "device_model",
                      "serial_device", "serial_device_resolved"}                  # nothing else (no host or user)
    q = R.input_provenance("/dev/serial0", injected=True, device_model=lambda: "should not be read")
    assert q["synthetic"] is True and q["device_model"] is None


# ---------------------------------------------------------------- compatibility of the earlier format
def test_v0_command_logs_stay_valid_and_new_writers_choose_v1_only_on_request(tmp_path):
    cols = {"t": np.arange(3) * 0.01, "theta": np.zeros(3), "theta_dot": np.zeros(3), "raw": np.zeros(3),
            "sent": np.zeros(3), "actuated": np.zeros(3), "latched": np.zeros(3)}
    meta = {"synthetic": True, "source": "unit test", "date": "", "clock": "test", "controller": "none",
            "command_limit": 0.3, "rate_limit_per_step": 0.1, "motor_enabled": False}
    p = dataio.write(tmp_path / "v0.csv", "command_log", cols, meta)               # the default stays v0
    ds = dataio.load(p)
    assert ds.ok and ds.meta["contract_version"] == "v0" and not any("contract_version" in w for w in ds.warnings)
    assert not ({"called", "infer", "t_cmd"} & set(ds.si))
    with pytest.raises(ValueError, match="needs metadata"):
        dataio.write(tmp_path / "v1.csv", "command_log", cols, meta, version="v1")  # v1 needs the provenance keys
