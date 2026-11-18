"""BNO055 UART frames -> PPO v2 input pipeline (hwprep/uart_link.py), motor disabled. SOFTWARE TESTS ONLY: mocks,
synthetic frames and a read-only replay of the Test U4 bench recording. None of this is live hardware validation."""
import csv
import hashlib
import math
import struct
import tomllib
from pathlib import Path

import numpy as np
import pytest

from hwprep import bno055 as B, controller_io as C, uart_link as U

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.load(open(ROOT / "configs" / "hwprep_v0.toml", "rb"))
U4 = ROOT / "pi_tools/test_results/test_U4/bno055_uart_U4_20261117_112400.csv"
U4_SHA = "3ba17ee861ec4d7c46a75bac0ee8844da0ede84b9bc46d0f3b6f58abd0cdd48e"
HAVE_V2 = (ROOT / "runs/ppo/v2_main/seed_2/selected.zip").exists()
MAP = B.Bno055Mapping(0.0, 1)


def frame_bytes(gx=0.0, pitch=0.0, gy=0.0, gz=0.0, heading=0.0, roll=0.0):
    return struct.pack("<6h", *(round(v * 16) for v in (gx, gy, gz, heading, roll, pitch)))


def F(t, pitch=0.0, gx=0.0, read=0.0022, raw=None, attempts=1, error="", ok=True):
    return U.UartFrame(t, t + read, (raw or frame_bytes(gx, pitch)) if ok else None, attempts, error)


class Counting:
    """Mock controller: records every observation it is called with."""
    name = "mock"

    def __init__(self, out=0.05):
        self.calls, self.out = [], out

    def reset(self):
        pass

    def act(self, obs):
        self.calls.append(np.array(obs))
        return np.array([self.out], dtype=np.float32)


@pytest.fixture(scope="module")
def spec():
    return C.spec_for("v2")


def pipe(spec, wheel=None, ctrl=None):
    ctrl = ctrl or Counting()
    gate = C.CommandGate(CFG["command"]["limit"], CFG["command"]["rate_limit_per_step"], spec.history)
    return U.UartMotorOffPipeline(ctrl, spec, gate, U.UartFrameValidator(MAP, CFG),
                                  wheel if wheel is not None else U.AssumedWheelAtRest()), ctrl


def run(p, frames):
    return [p.step(f) for f in frames]


def steady(n, t0=0.0, pitch=1.0, gx=0.0, dpitch=0.0625):
    """n distinct frames at 100 Hz (pitch changes by one LSB each time, so no frame repeats)."""
    return [F(t0 + 0.01 * k, pitch + dpitch * (k % 2), gx) for k in range(n)]


# ---------------------------------------------------------------- the six inputs
def test_observation_is_the_trained_six_input_layout(spec):
    p, ctrl = pipe(spec)
    recs = run(p, steady(6, pitch=2.0, gx=-3.0))
    used = [r for r in recs if r.obs is not None]
    assert len(used) == 4 and len(used[0].obs) == 6 == spec.obs_dim
    r = used[-1]
    hist = [x.sent for x in reversed(recs[-4:-1])]
    exp = C.build_observation(spec, MAP.lean_rad(2.0 + 0.0625 * (5 % 2)), MAP.lean_rate_rad_s(-3.0), 0.0, hist)
    assert np.allclose(r.obs, exp)
    assert r.obs[2] == 0.0 and r.omega_assumed is True
    assert spec.layout[2] == "omega/omega_scale" and len(U.INPUT_SOURCES) == 4


def test_without_a_wheel_speed_source_the_controller_is_never_called(spec):
    p, ctrl = pipe(spec, wheel=U.UnavailableWheel())
    recs = run(p, steady(20))
    assert ctrl.calls == []
    assert all(r.sent == 0.0 and r.actuated == 0.0 for r in recs)
    first = next(r for r in recs if r.latched)
    assert first.kind == "wheel speed unavailable" and "encoder" in first.latch_reason


def test_a_wheel_source_must_be_given_and_the_motor_cannot_be_enabled(spec):
    gate = C.CommandGate(0.3, 0.1, 3)
    with pytest.raises(ValueError):
        U.UartMotorOffPipeline(Counting(), spec, gate, U.UartFrameValidator(MAP, CFG), None)
    with pytest.raises(C.MotorEnableRefused):
        C.CommandGate(0.3, 0.1, 3, motor_enabled=True)
    gate.motor_enabled = True
    with pytest.raises(C.MotorEnableRefused):
        U.UartMotorOffPipeline(Counting(), spec, gate, U.UartFrameValidator(MAP, CFG), U.UnavailableWheel())


# ---------------------------------------------------------------- repeated frames (no new data)
def test_one_repeat_is_reused_and_the_second_is_stale(spec):
    p, ctrl = pipe(spec)
    fr = steady(5)
    same = fr[-1].raw
    recs = run(p, fr + [F(0.05, raw=same), F(0.06, raw=same)])
    assert recs[5].repeated and recs[5].accepted and recs[5].theta == recs[4].theta
    assert recs[6].repeated and not recs[6].accepted and recs[6].kind == "stale input (repeated frame)"
    assert recs[6].latched and recs[6].sent == 0.0
    assert "22 ms" in recs[6].reason or "2" in recs[6].reason


def test_repeat_age_is_counted_from_the_first_read_of_that_frame(spec):
    p, _ = pipe(spec)
    fr = steady(5)
    recs = run(p, fr + [F(0.04 + 0.0175, raw=fr[-1].raw, read=0.002)])   # used 19.5 ms after the first read
    assert recs[-1].accepted
    p, _ = pipe(spec)
    recs = run(p, fr + [F(0.04 + 0.0185, raw=fr[-1].raw, read=0.002)])   # 20.5 ms
    assert not recs[-1].accepted and recs[-1].kind == "stale input (repeated frame)"


def test_after_a_reused_repeat_the_next_new_frame_is_accepted_directly(spec):
    """Regression: the reference must not age out because of the repeat (it caused needless re-acquisition)."""
    p, _ = pipe(spec)
    fr = steady(5)
    recs = run(p, fr + [F(0.05, raw=fr[-1].raw, read=0.0024), F(0.0603, pitch=1.0625)])
    assert recs[-1].accepted and recs[-1].kind == "" and not recs[-1].repeated


def test_a_repeat_during_start_up_acquisition_does_not_latch(spec):
    p, ctrl = pipe(spec)
    a = F(0.0, pitch=1.0)
    recs = run(p, [a, F(0.01, raw=a.raw), F(0.02, pitch=1.0625), F(0.03, pitch=1.0), F(0.04, pitch=1.0625)])
    assert not any(r.latched for r in recs)
    assert recs[1].kind == "acquiring" and recs[-1].accepted


def test_a_genuinely_still_sensor_trips_the_rule_after_two_missed_periods(spec):
    """Known cost of the rule without a frame counter: identical frames for 3 slots are treated as stale."""
    p, _ = pipe(spec)
    fr = steady(5)
    recs = run(p, fr + [F(0.05, raw=fr[-1].raw), F(0.06, raw=fr[-1].raw)])
    assert [r.accepted for r in recs[-2:]] == [True, False]


# ---------------------------------------------------------------- errors, retries, timing
def test_failed_read_is_rejected_with_its_error_and_latches(spec):
    p, ctrl = pipe(spec)
    recs = run(p, steady(5) + [F(0.05, ok=False, attempts=2, error="StatusReply: 0xEE 0x07")])
    assert recs[-1].kind == "UART read failed" and "0xEE 0x07" in recs[-1].reason and recs[-1].latched
    n = len(ctrl.calls)
    run(p, steady(3, t0=0.06))
    assert len(ctrl.calls) == n                              # latched: no controller calls until a reset


def test_a_retried_read_inside_the_slot_is_accepted(spec):
    p, _ = pipe(spec)
    recs = run(p, steady(5) + [F(0.05, pitch=1.0625, attempts=2, read=0.0063)])
    assert recs[-1].accepted and recs[-1].attempts == 2


def test_a_slow_read_beyond_the_stale_limit_is_rejected(spec):
    p, _ = pipe(spec)
    recs = run(p, steady(5) + [F(0.05, pitch=1.0625, read=0.025)])
    assert not recs[-1].accepted and recs[-1].kind.startswith("stale input")


def test_operator_reset_restarts_acquisition_before_the_controller_runs(spec):
    p, ctrl = pipe(spec)
    run(p, steady(5) + [F(0.05, ok=False)])
    p.reset()
    recs = run(p, steady(3, t0=0.06))
    assert [r.kind for r in recs] == ["acquiring", "acquiring", ""] and not any(r.latched for r in recs)


# ---------------------------------------------------------------- live frame source (mocked port) and loop
class MockDev:
    """Only read(register, size); no write method, so any attempt to configure the sensor would fail."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def read(self, register, size=1):
        self.requests.append((register, size))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_protocol_source_retries_once_after_busy_and_reports_errors():
    Ud = U.pi_tool("bno055_uart_diag")
    busy = Ud.StatusReply("read", 0x14, 0x07)
    t = iter(np.arange(0, 1, 0.001))
    dev = MockDev([frame_bytes(1.0, 2.0), busy, frame_bytes(1.0, 2.0625), busy, busy, b"\x00" * 5,
                   Ud.NoReply("read 0x14 x12: expected 12 more byte(s), got 0")])
    src = U.UartProtocolSource(dev, clock=lambda: float(next(t)), sleep=lambda s: None)
    a, b, c, d, e = (src.read() for _ in range(5))
    assert a.raw is not None and a.attempts == 1
    assert b.raw is not None and b.attempts == 2 and "0xEE 0x07" in b.error
    assert c.raw is None and c.attempts == 2 and "StatusReply" in c.error
    assert d.raw is None and "wrong length" in d.error
    assert e.raw is None and "NoReply" in e.error
    assert {r for r in dev.requests} == {(0x14, 12)}                 # only the data registers are read


def test_live_loop_keeps_deadlines_skips_missed_slots_and_never_actuates(spec):
    now = [0.0]
    clock = lambda: now[0]                                             # noqa: E731

    def sleep(s):
        now[0] += s

    class Src:
        k = 0

        def read(self):
            t0 = now[0]
            now[0] += 0.0022 if self.k != 7 else 0.0350               # one very slow read (3.5 slots)
            self.k += 1
            return U.UartFrame(t0, now[0], frame_bytes(0.0, 1.0 + 0.0625 * (self.k % 2)))
    p, ctrl = pipe(spec)
    recs = U.run_live_loop(Src(), p, clock, sleep, seconds=0.2, period=0.01)
    slots = [r.extra["slot"] for r in recs]
    assert slots[:8] == list(range(8)) and 9 not in slots and slots[-1] == 19
    assert all(r.actuated == 0.0 for r in recs)
    slow = recs[7]
    assert not slow.accepted and slow.kind.startswith("stale input") and slow.latched


# ---------------------------------------------------------------- recorded data (read only)
def test_recorded_source_needs_a_uart_recording(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("t_s,pitch_deg\n0,1\n")
    with pytest.raises(ValueError):
        U.RecordedUartSource(p)


def test_phase_change_starts_a_new_run(spec, tmp_path):
    p = tmp_path / "two_phases.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "t_start_s", "t_end_s", "acq_ok", "raw_hex", "attempts", "error", "suspect"])
        for ph, t0 in (("a", 0.0), ("b", 60.0)):
            for k in range(10):
                t = t0 + 0.01 * k
                w.writerow([ph, t, t + 0.002, 1, frame_bytes(0.0, 1.0 + 0.0625 * (k % 2)).hex(), 1, "", 0])
    r = U.replay_recording(p, MAP, CFG, Counting(), C.spec_for("v2"), U.AssumedWheelAtRest(), True)
    assert r["latches"] == 0 and r["rejected_by_kind"] == {"acquiring": 4}


def _u4():
    if not U4.exists() or hashlib.sha256(U4.read_bytes()).hexdigest() != U4_SHA:
        pytest.skip("Test U4 recording not available (or changed)")
    return U4


@pytest.mark.skipif(not HAVE_V2, reason="frozen v2 seed 2 not present")
def test_u4_replay_with_the_frozen_v2_seed2(spec):
    """Offline replay of the 12-minute bench recording through the full motor-disabled path."""
    p = _u4()
    ctrl, sp = C.load_controller("v2", 2)
    m = B.Bno055Mapping(B.zero_from_phase(p, "stationary", CFG), 1)
    r = U.replay_recording(p, m, CFG, ctrl, sp, U.AssumedWheelAtRest(), reset_after_latch=True)
    assert r["samples_processed"] == 72000 and r["retried_reads"] == 2178
    assert r["repeated_frames_reused"] == 1313 and r["repeated_frames_rejected"] == 22
    assert r["latches_by_reason"] == {"stale input (repeated frame)": 22, "logger suspect flag": 2}
    assert r["per_phase"]["slow_tilt"]["latches"] == 2                # only the two known false bit-pattern flags
    assert r["controller_calls"] == 71922 and r["sent_within_limit"] and r["actuated_nonzero"] == 0
    assert r["data_age_at_use_ms"]["max"] < 20.0 and r["wheel_speed_assumed"] is True
    r = U.replay_recording(p, m, CFG, ctrl, sp, U.UnavailableWheel())
    assert r["controller_calls"] == 0 and r["actuated_nonzero"] == 0 and r["latches"] == 1


@pytest.mark.skipif(not HAVE_V2, reason="frozen v2 seed 2 not present")
def test_cli_uart_replay_defaults_to_no_wheel_speed(tmp_path):
    import json
    import subprocess
    import sys
    p = tmp_path / "rec.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "t_start_s", "t_end_s", "acq_ok", "raw_hex", "attempts", "error", "suspect",
                    "pitch_deg", "gyro_x_dps"])                   # the decoded columns real recordings also have
        for k in range(20):
            pitch = 1.0 + 0.0625 * (k % 2)
            w.writerow(["stationary", 0.01 * k, 0.01 * k + 0.002, 1, frame_bytes(0.0, pitch).hex(), 1, "", 0, pitch,
                        0.0])
    cmd = [sys.executable, str(ROOT / "scripts/hwprep.py"), "uart-replay", str(p), "--zero-phase", "stationary",
           "--json"]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout)
    assert out["controller_calls"] == 0 and out["wheel_speed_assumed"] is False and out["actuated_nonzero"] == 0
    out = json.loads(subprocess.run(cmd + ["--assume-wheel-at-rest"], capture_output=True, text=True, check=True,
                                    cwd=ROOT).stdout)
    assert out["controller_calls"] == 18 and out["wheel_speed_assumed"] is True and out["latches"] == 0


# ---------------------------------------------------------------- transmission check after a bit-pattern flag
class TimedDev(MockDev):
    """Each register read takes 2 ms of (fake) time."""

    def __init__(self, replies):
        super().__init__(replies)
        self.now = 0.0

    def read(self, register, size=1):
        self.now += 0.002
        return super().read(register, size)


def _flag_source(replies, confirm=True):
    dev = TimedDev(replies)
    return U.UartProtocolSource(dev, clock=lambda: dev.now, sleep=lambda s: None, confirm_by_reread=confirm), dev


QUIET = [frame_bytes(0.0, 1.0), frame_bytes(0.0625, 1.0)]       # two agreeing quiet gyro readings
JUMP = frame_bytes(8.0, 1.0)                                    # gyro x 0.0625 -> 8.0: the logger's bit-7 pattern


def test_flagged_frame_with_an_identical_reread_is_cleared_and_recorded():
    src, dev = _flag_source(QUIET + [JUMP, JUMP])
    frames = [src.read() for _ in range(3)]
    f = frames[-1]
    assert f.suspect == 0 and "cleared" in f.confirm and "gyro_x_dps:bit7_pattern" in f.confirm
    assert len(dev.requests) == 4 and f.attempts == 1
    assert f.t_end - f.t_start == pytest.approx(0.004)          # both reads count in the frame's read time
    assert frames[0].t_end - frames[0].t_start == pytest.approx(0.002)


def test_flagged_frame_with_a_different_reread_stays_rejected_and_latches(spec):
    src, dev = _flag_source(QUIET + [JUMP, frame_bytes(0.0625, 1.0)])
    f = [src.read() for _ in range(3)][-1]
    assert f.suspect == 1 and "different bytes" in f.confirm
    p, ctrl = pipe(spec)
    recs = run(p, steady(5) + [U.UartFrame(0.05, 0.0545, f.raw, 1, "", f.suspect, f.confirm)])
    assert not recs[-1].accepted and recs[-1].kind == "logger suspect flag" and recs[-1].latched
    assert recs[-1].extra["confirm"] == f.confirm                # the event stays visible in the record


def test_flagged_frame_with_a_failed_reread_stays_rejected():
    Ud = U.pi_tool("bno055_uart_diag")
    src, _ = _flag_source(QUIET + [JUMP, Ud.NoReply("read 0x14 x12: expected 12 more byte(s), got 0")])
    f = [src.read() for _ in range(3)][-1]
    assert f.suspect == 1 and "re-read failed" in f.confirm and "NoReply" in f.confirm


def test_without_the_check_the_flag_is_kept_and_nothing_is_read_again():
    src, dev = _flag_source(QUIET + [JUMP], confirm=False)
    f = [src.read() for _ in range(3)][-1]
    assert f.suspect == 1 and f.confirm == "" and len(dev.requests) == 3


def test_unflagged_frames_are_read_once(spec):
    src, dev = _flag_source(QUIET + [frame_bytes(0.125, 1.0)])
    frames = [src.read() for _ in range(3)]
    assert all(f.suspect == 0 and f.confirm == "" for f in frames) and len(dev.requests) == 3


def test_a_cleared_frame_still_passes_through_every_other_check(spec):
    """A confirmed value is a real value, but the physical jump and freshness checks still apply."""
    p, _ = pipe(spec)
    big = U.UartFrame(0.05, 0.0545, frame_bytes(400.0, 1.0), 1, "", 0, "flag cleared: identical re-read")
    recs = run(p, steady(5) + [big])
    assert not recs[-1].accepted and recs[-1].kind == "gyro jump"


def test_a_sensor_that_stalls_during_acquisition_latches_as_stale(spec):
    """A repeat during start-up is tolerated once, but not beyond the stale limit: never 'acquiring' forever."""
    p, ctrl = pipe(spec)
    a = F(0.0, pitch=1.0)
    recs = run(p, [a] + [F(0.01 * k, raw=a.raw) for k in range(1, 5)])
    assert recs[1].kind == "acquiring" and not recs[1].latched
    stale = next(r for r in recs if r.kind.startswith("stale input"))
    assert stale.latched and "during acquisition" in stale.reason and ctrl.calls == []
