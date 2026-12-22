#!/usr/bin/env python3
"""p9_trials.py - fixed-controller trials (#86, #90, #91) and motor-off holds (#82, #84) on the P9 pendulum.

Uses the safety machinery of p9_learn.py unchanged (approval file, per-trial "GO n" typed at an interactive terminal,
guards, motor stopped on every exit path, HardwareIO with the BNO055 gyro).

  holds   UNPOWERED. Never drives the motor: the driver stays disabled, the operator switches the MOTOR SUPPLY OFF and
          types "SUPPLY OFF". The operator holds the arm still at a reference angle read on an inclinometer; the
          controller runs on the live readings and its command is LOGGED, NOT SENT. Serves #82 (tilt accuracy at
          0, +5, -5 deg) and #84 (correction direction with the motor disabled).
  trials  POWERED. Only with a safety approval file dated today (p9_learn.py load_approval: every inspection item
          confirmed, powered_trials = true, supply current limit <= 5 A) and the operator typing "GO n" before each
          trial. A fixed controller - PD (#90) or a frozen PPO actor (#91), deterministic, no exploration, no learning.
          Logs every control step at 100 Hz with the BNO055 gyro rate (#86).

  python3 p9_trials.py holds  --out holds_DATE --gyro z+ --sign 1 --controller pd --kp 3.0 --kd 0.25 [--zero Z]
  python3 p9_trials.py holds  --out holds_DATE --gyro z+ --sign 1 --controller ppo --actor p9_fit_actor.npz [--zero Z]
  python3 p9_trials.py trials --out trials_DATE --sign 1 --gyro z+ --approval approval_DATE.toml \\
                              --controller pd --kp K --kd K [--n 5] [--seconds 30] [--zero Z]
  python3 p9_trials.py trials ... --controller ppo --actor p9_fit_actor.npz

Files: trial_NNNNN.csv uses the p9_learn.py trial columns (k, t_s, lean_raw_deg, theta_deg, theta_dot, w_hat, mu,
action, sent, reward, loop_ms; theta_dot = gyro rate in rad/s, mu = controller output before any limit) + .json
(controller, actor sha256, approval file sha256 and its fields, zero, limits, end reason, io). holds_NN.csv + .json.
Analysis on the PC: scripts/p9_check_trials.py.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import math
import os
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import p9_core as core  # noqa: E402
from p9_learn import (DEFAULTS, ApprovalError, ConsoleAuthorizer, HardwareIO, atomic_json, load_approval,  # noqa: E402
                      measure_zero, now_iso)

TRIAL_COLUMNS = ["k", "t_s", "lean_raw_deg", "theta_deg", "theta_dot", "w_hat", "mu", "action", "sent", "reward", "loop_ms"]
HOLD_COLUMNS = ["k", "t_s", "lean_raw_deg", "theta_deg", "theta_dot", "ref_deg", "command", "motor_output", "sent", "loop_ms"]
SCRIPTS = ("p9_trials.py", "p9_learn.py", "p9_core.py", "p9_balance.py", "p9_rl_run.py")
MAX_TRIAL_S = 60.0          # longest powered trial this script runs
MAX_TRIALS_PER_RUN = 20
TECHNICAL_ENDS = ("imu_error", "imu_stale", "overrun", "nonfinite", "error")   # stops not caused by the controller


def check_limit(name, v, hi):
    """A requested limit must be a finite number in (0, hi]: a negative or zero value is refused, never 'not given'."""
    if v is None:
        return None
    v = float(v)
    if not (math.isfinite(v) and 0.0 < v <= hi):
        raise ValueError(f"{name} must be in (0, {hi:g}], got {v!r}")
    return v


def _arg_limit(name, hi):
    def f(s):
        try:
            return check_limit(name, float(s), hi)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
    return f


def _arg_int(name, lo, hi):
    def f(s):
        v = int(s)
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"{name} must be in [{lo}, {hi}]")
        return v
    return f


def clock_status() -> dict:
    """Is the Pi clock synchronised (systemd timedatectl)? A Pi has no battery clock: without network time the trial
    times cannot be compared with the team's #89 confirmation."""
    sync = None
    try:
        r = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"], capture_output=True, text=True,
                           timeout=5)
        sync = {"yes": True, "no": False}.get(r.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    now = _dt.datetime.now().astimezone()
    return {"ntp_synchronized": sync, "utc_offset": now.strftime("%z"), "timezone": now.tzname()}


def device_info() -> dict:
    model = None
    try:
        with open("/proc/device-tree/model", "rb") as fh:
            model = fh.read().replace(b"\x00", b"").decode(errors="replace").strip()
    except OSError:
        pass
    return {"model": model, "hostname": socket.gethostname()}


def _stop_on_signal(signum, frame):
    """SIGTERM / SIGHUP (e.g. the SSH session dropping) -> the same path as Ctrl+C, so the motor is stopped."""
    raise KeyboardInterrupt(f"signal {signum}")


def install_signal_handlers():
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _stop_on_signal)


def scripts_sha256():
    return {f: core.file_sha256(os.path.join(HERE, f)) for f in SCRIPTS if os.path.exists(os.path.join(HERE, f))}


class FixedController:
    """PD or a frozen PPO actor. command() returns the controller output in the P9 convention (#84: positive lean ->
    positive command, before the motor sign), clipped to [-1, 1]; the duty limit is applied by the caller."""

    def __init__(self, kind, kp=None, kd=None, actor_path=None):
        self.kind = kind
        if kind == "pd":
            if kp is None or kd is None:
                raise ValueError("PD needs --kp and --kd (duty per rad, duty per rad/s): no default gains")
            if not (math.isfinite(kp) and math.isfinite(kd)) or kp <= 0 or kd < 0:
                raise ValueError("PD gains: kp > 0 and kd >= 0 (the sign convention is fixed; the wiring sign is --sign)")
            self.kp, self.kd, self.actor, self.obs_dim = float(kp), float(kd), None, 5
        elif kind == "ppo":
            if not actor_path or not os.path.exists(actor_path):
                raise ValueError("PPO needs --actor with an exported actor .npz")
            self.actor = core.Actor(actor_path)
            self.actor_path, self.obs_dim = os.path.abspath(actor_path), self.actor.obs_dim
        else:
            raise ValueError(f"unknown controller {kind!r}")

    def describe(self) -> dict:
        if self.kind == "pd":
            return {"kind": "pd", "label": f"pd_kp{self.kp:g}_kd{self.kd:g}", "kp": self.kp, "kd": self.kd,
                    "units": "duty per rad, duty per rad/s"}
        return {"kind": "ppo", "label": f"ppo_{self.actor.obs_version}_{core.file_sha256(self.actor_path)[:8]}",
                "actor": self.actor_path, "actor_sha256": core.file_sha256(self.actor_path), "obs_dim": self.obs_dim,
                "deterministic": True}

    def raw(self, th, thd, hist, w_hat) -> float:
        if self.kind == "pd":
            return self.kp * th + self.kd * thd
        return self.actor.mean(core.observation(th, thd, hist, w_hat if self.obs_dim == 6 else None))


def _next_index(out_dir, prefix):
    """Next free number: ANY existing file of that number (csv, json, tmp) counts, so an interrupted trial whose JSON
    was never written is not overwritten."""
    nums = [int(f[len(prefix):len(prefix) + 5]) for f in os.listdir(out_dir)
            if f.startswith(prefix) and f[len(prefix):len(prefix) + 5].isdigit()]
    return max(nums, default=0) + 1


def heat_used(out_dir, window_s, now=None) -> float:
    """Duty-seconds of the trials in out_dir that started within the last window_s seconds (motor heating)."""
    import json
    now = time.time() if now is None else now
    used = 0.0
    for f in os.listdir(out_dir) if os.path.isdir(out_dir) else []:
        if f.startswith("trial_") and f.endswith(".json"):
            try:
                with open(os.path.join(out_dir, f)) as fh:
                    m = json.load(fh)
                if now - float(m.get("start_epoch_s", 0.0)) < window_s:
                    used += float(m.get("duty_seconds", 0.0))
            except (OSError, ValueError, TypeError):
                continue
    return used


def approval_record(approval, path):
    keep = ("inspected_by", "approved_by", "date", "supply_current_limit_A", "max_duty", "cutoff_deg", "powered_trials",
            "exploration", "emergency_stop_tested")
    rec = {k: approval.get(k) for k in keep}
    rec["file"] = approval.get("approval_file") or (os.path.abspath(path) if path else None)
    rec["sha256"] = approval.get("approval_sha256") or (core.file_sha256(path) if path and os.path.exists(path) else None)
    rec["simulation"] = bool(approval.get("simulation"))
    return rec


# ---------------------------------------------------------------------------------------------------------- trials
def run_fixed_trial(io, ctrl, k_trial, out_dir, zero_deg, limits, seconds, authorization, approval_rec, cfg=DEFAULTS):
    """One powered trial of a fixed controller. Same guards as p9_learn.py trials. Motor stopped in every exit path."""
    cutoff, max_duty = limits["cutoff_deg"], limits["max_duty"]
    base = os.path.join(out_dir, f"trial_{k_trial:05d}")
    fh = open(base + ".csv", "x", newline="")       # exclusive: an existing trial file is never overwritten
    w = csv.writer(fh)
    w.writerow(TRIAL_COLUMNS)
    est = core.WheelSpeedEstimate()
    hist = [0.0] * core.HISTORY
    end, sat_run, over_run, stale_n, last_raw, n, heat = "time", 0, 0, 0, None, 0, 0.0
    t_start = io.clock()
    nxt = t_start
    io.begin_trial(k_trial)
    started, start_epoch = now_iso(), time.time()
    local_date = _dt.date.today().isoformat()
    try:
        for k in range(int(round(seconds / core.DT))):
            nxt += core.DT
            t0 = io.clock()
            try:
                lean, thd, raw_imu = io.read()
            except (IOError, OSError) as e:
                end = f"imu_error: {e}"
                break
            stale_n = stale_n + 1 if raw_imu == last_raw else 0
            last_raw = raw_imu
            if stale_n >= cfg["stale_reads"]:
                end = "imu_stale"
                break
            if not (math.isfinite(lean) and math.isfinite(thd)):
                end = "nonfinite"
                break
            th = math.radians(((lean - zero_deg) + 180.0) % 360.0 - 180.0)
            if abs(math.degrees(th)) > cutoff:
                end = "fell"
                break
            mu = ctrl.raw(th, thd, hist, est.value)
            if not math.isfinite(mu):
                end = "nonfinite"
                break
            act = max(-1.0, min(1.0, mu))
            sent = max(-max_duty, min(max_duty, act))
            io.drive(sent)
            heat += abs(sent) * core.DT
            prev = hist[0]
            hist = [sent] + hist[:-1]
            est.update(sent)
            r = core.robot_reward(th, thd, sent, prev, est.value, False)
            loop_ms = 1e3 * (io.clock() - t0)
            w.writerow([k, f"{t0 - t_start:.3f}", f"{lean:.3f}", f"{math.degrees(th):.3f}", f"{thd:.4f}",
                        f"{est.value:+.4f}", f"{mu:+.4f}", f"{act:+.4f}", f"{sent:+.4f}", f"{r:.5f}", f"{loop_ms:.2f}"])
            n += 1
            if k % 100 == 0:
                fh.flush()
            sat_run = sat_run + 1 if abs(sent) >= 0.98 * max_duty else 0
            over_run = over_run + 1 if loop_ms > cfg["overrun_ms"] else 0
            if abs(est.value) > cfg["w_guard"]:
                end = "wheel_guard"
                break
            if sat_run * core.DT > cfg["sat_guard_s"]:
                end = "sat_guard"
                break
            if over_run >= cfg["overrun_steps"]:
                end = "overrun"
                break
            io.wait_until(nxt)
    except KeyboardInterrupt:
        end = "operator_stop"
    except Exception as e:                          # unexpected: still stop and save
        end = f"error: {type(e).__name__}: {e}"
    finally:
        io.stop()
        fh.flush()
        os.fsync(fh.fileno())
        fh.close()
    rec = {"kind": "fixed_controller_trial", "trial": k_trial, "controller": ctrl.describe(), "started": started,
           "start_epoch_s": round(start_epoch, 3), "ended": now_iso(), "local_date": local_date,
           "clock": clock_status(), "device": device_info() if io.is_hardware else {"model": "simulation"},
           "seconds": round(n * core.DT, 2), "steps": n, "end": end, "zero_deg": zero_deg, "max_duty": max_duty,
           "cutoff_deg": cutoff, "sign": getattr(io, "sign", None), "duty_seconds": round(heat, 2),
           "rate_source": "gyro (HardwareIO: BNO055 gyro, rad/s)" if io.is_hardware else "simulator gyro model",
           "authorization": authorization, "approval": approval_rec,
           "io": "hardware" if io.is_hardware else "simulation", "csv_sha256": core.file_sha256(base + ".csv"),
           "scripts_sha256": scripts_sha256()}
    atomic_json(base + ".json", rec)
    return rec


def run_trials(io, ctrl, authorizer, approval, approval_path, out_dir, zero_deg, n=5, seconds=30.0, max_duty=None,
               cutoff_deg=None, out=print, cfg=DEFAULTS):
    """n authorised fixed-controller trials. Real hardware needs the console authorizer and a real approval file."""
    if io.is_hardware:
        if getattr(authorizer, "kind", None) != "console":
            raise ApprovalError("real hardware needs the interactive console authorizer")
        if not approval or approval.get("simulation"):
            raise ApprovalError("real hardware needs a safety approval file")
        clk = clock_status()
        if clk["ntp_synchronized"] is not True:
            raise ApprovalError("the Pi clock is not confirmed synchronised (timedatectl NTPSynchronized is not 'yes'): "
                                "trial times could not be checked against the #89 confirmation. Connect the Pi to the "
                                "network and wait for time synchronisation")
    if not approval.get("powered_trials"):
        raise ApprovalError("approval does not allow powered trials")
    cutoff_deg = check_limit("cutoff_deg", cutoff_deg, 20.0)
    max_duty = check_limit("max_duty", max_duty, 1.0)
    seconds = check_limit("seconds", seconds, MAX_TRIAL_S)
    if not 1 <= int(n) <= MAX_TRIALS_PER_RUN:
        raise ValueError(f"n must be in [1, {MAX_TRIALS_PER_RUN}]")
    limits = {"cutoff_deg": min(float(approval["cutoff_deg"]), cutoff_deg if cutoff_deg is not None else math.inf,
                                cfg["cutoff_deg"]),
              "max_duty": min(float(approval["max_duty"]), max_duty if max_duty is not None else math.inf, cfg["max_duty"])}
    check_limit("effective cutoff_deg", limits["cutoff_deg"], 20.0)
    check_limit("effective max_duty", limits["max_duty"], 1.0)
    io.set_max_duty(limits["max_duty"])
    os.makedirs(out_dir, exist_ok=True)
    arec = approval_record(approval, approval_path)
    done = []
    for i in range(n):
        if done:
            out(f"rest {cfg['rest_s']:.0f} s (wheel spin-down, motor cooling) ...")
            io.sleep(cfg["rest_s"])
        if io.is_hardware and str(approval.get("date")) != _dt.date.today().isoformat():
            out(f"the approval is dated {approval.get('date')}, not today - stopped, motor off")
            break
        used = heat_used(out_dir, cfg["heat_window_s"])
        if used > cfg["heat_budget_duty_s"]:
            out(f"motor heat budget used ({used:.0f} duty-s in {cfg['heat_window_s']:.0f} s) - let it cool, stopping")
            break
        k = _next_index(out_dir, "trial_")
        plan = {"trial": k, "controller": ctrl.describe()["label"], "exploration": "off (fixed controller)",
                "duration limit s": seconds, "max duty": limits["max_duty"], "cutoff deg": limits["cutoff_deg"],
                "zero deg": round(zero_deg, 2)}
        ans = authorizer.authorize(plan)
        if ans is None:
            out("not authorised - stopped, motor off")
            break
        if io.is_hardware:
            for s in ("3", "2", "1"):
                out(s)
                io.sleep(1.0)
            out("GO - release gently")
        rec = run_fixed_trial(io, ctrl, k, out_dir, zero_deg, limits, seconds, ans, arec, cfg)
        out(f"trial {k} ({rec['controller']['label']}): {rec['seconds']:.1f} s, end {rec['end']}")
        done.append(rec)
        if rec["end"].startswith(TECHNICAL_ENDS):
            out(f"technical stop ({rec['end']}) - stopped; the trial was saved. Fix the cause before continuing.")
            break
    io.stop()
    return done


# ----------------------------------------------------------------------------------------------------------- holds
def record_holds(io, ctrl, out_dir, zero_deg, max_duty=1.0, samples=200, out=print, inp=input):
    """UNPOWERED #82/#84 holds. drive() is never called; the driver outputs are checked off before every sample."""
    io.stop()
    if not io.motor_is_off():
        raise RuntimeError("motor driver outputs are not all off - refusing to record")
    if inp('Type exactly "SUPPLY OFF" once the motor power supply is switched off: ').strip() != "SUPPLY OFF":
        raise RuntimeError("not confirmed - nothing recorded")
    if samples < 10:
        raise ValueError("need at least 10 samples per hold (#82)")
    os.makedirs(out_dir, exist_ok=True)
    s0 = inp("Hold the arm at the ZERO pose (where the zero was measured) and read the inclinometer. "
             "Inclinometer reading in deg: ").strip()
    try:
        incl_zero = float(s0)
    except ValueError:
        raise RuntimeError(f"not a number: {s0!r} - nothing recorded") from None
    done = []
    while True:
        s = inp("Inclinometer reading for the next hold in deg (about the zero reading, +5 and -5 from it), "
                "q = finish: ").strip().lower()
        if s == "q":
            break
        try:
            incl = float(s)
        except ValueError:
            out(f"not a number: {s!r}")
            continue
        ref = incl - incl_zero
        inp(f"Hold the arm STILL at {ref:+.2f} deg from the zero pose. Enter = record {samples} readings...")
        i = _next_index(out_dir, "holds_")
        base = os.path.join(out_dir, f"holds_{i:05d}")
        est = core.WheelSpeedEstimate()
        hist = [0.0] * core.HISTORY
        rows, t0, sign, started = [], io.clock(), getattr(io, "sign", 1), now_iso()
        for k in range(samples):
            io.wait_until(t0 + k * core.DT)
            if not io.motor_is_off():
                io.stop()
                raise RuntimeError("motor driver outputs are not all off - stopped")
            ts = io.clock()
            lean, thd, _ = io.read()
            th = math.radians(((lean - zero_deg) + 180.0) % 360.0 - 180.0)
            cmd = max(-1.0, min(1.0, ctrl.raw(th, thd, hist, est.value)))
            lim = max(-max_duty, min(max_duty, cmd))
            hist = [lim] + hist[:-1]                 # the controller runs as in a trial; its output is not sent
            est.update(lim)
            rows.append([k, f"{ts - t0:.3f}", f"{lean:.3f}", f"{math.degrees(th):.3f}", f"{thd:.4f}", f"{ref:.3f}",
                         f"{cmd:+.4f}", f"{sign * lim:+.4f}", "0.0000", f"{1e3 * (io.clock() - ts):.2f}"])
        with open(base + ".csv.tmp", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(HOLD_COLUMNS)
            w.writerows(rows)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(base + ".csv.tmp", base + ".csv")
        mean_th = sum(float(r[3]) for r in rows) / len(rows)
        rec = {"kind": "motor_off_hold", "hold": i, "io": "hardware" if io.is_hardware else "simulation",
               "started": started, "clock": clock_status(), "zero_deg": zero_deg, "inclinometer_at_zero_deg": incl_zero,
               "inclinometer_deg": incl, "ref_deg": ref, "samples": len(rows), "controller": ctrl.describe(),
               "sign": sign, "max_duty_for_command": max_duty, "supply_off_confirmed": True,
               "motor_off_checked_every_sample": True, "never_driven": True,
               "csv_sha256": core.file_sha256(base + ".csv"), "scripts_sha256": scripts_sha256()}
        atomic_json(base + ".json", rec)
        out(f"  saved {base}.csv: mean theta {mean_th:+.2f} deg vs reference {ref:+.2f} deg")
        done.append(base + ".csv")
    io.stop()
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("holds", "trials"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--gyro", required=True, choices=[f"{x}{s}" for x in "xyz" for s in "+-"])
        p.add_argument("--controller", required=True, choices=["pd", "ppo"])
        p.add_argument("--kp", type=float); p.add_argument("--kd", type=float); p.add_argument("--actor")
        p.add_argument("--zero", type=float, default=None)
        p.add_argument("--sign", type=int, choices=[1, -1], required=True)
        if name == "trials":
            p.add_argument("--approval", required=True)
            p.add_argument("--n", type=_arg_int("--n", 1, MAX_TRIALS_PER_RUN), default=5)
            p.add_argument("--seconds", type=_arg_limit("--seconds", MAX_TRIAL_S), default=30.0)
            p.add_argument("--max-duty", type=_arg_limit("--max-duty", 1.0), default=None)
            p.add_argument("--cutoff-deg", type=_arg_limit("--cutoff-deg", 20.0), default=None)
        else:
            p.add_argument("--samples", type=_arg_int("--samples", 10, 2000), default=200)
    a = ap.parse_args(argv)
    install_signal_handlers()
    try:
        ctrl = FixedController(a.controller, a.kp, a.kd, a.actor)      # refuses bad gains / missing actor first
    except ValueError as e:
        ap.error(str(e))
    if a.cmd == "trials":
        approval = load_approval(a.approval)                          # refuses before touching the motor driver
        authorizer = ConsoleAuthorizer()
        io = HardwareIO(a.sign, a.gyro)
        try:
            zero = a.zero if a.zero is not None else measure_zero(io)
            run_trials(io, ctrl, authorizer, approval, a.approval, a.out, zero, a.n, a.seconds, a.max_duty, a.cutoff_deg)
        finally:
            io.stop()
    else:
        io = HardwareIO(a.sign, a.gyro)                               # the motor is never driven
        try:
            zero = a.zero if a.zero is not None else measure_zero(io)
            record_holds(io, ctrl, a.out, zero, samples=a.samples)
        finally:
            io.stop()


if __name__ == "__main__":
    main()
