#!/usr/bin/env python3
"""p9_learn.py - continual PPO learning on the P9 pendulum, across trials, sessions and reboots (numpy only).

POWERED OPERATION IS OFF BY DEFAULT. A session drives the motor only when ALL of these hold:
  1. a safety approval file (--approval, template p9/docs/SAFETY_APPROVAL_TEMPLATE.toml) dated TODAY, with every
     inspection item confirmed and powered_trials = true; learning trials (exploration noise) also need
     exploration = true;
  2. an interactive terminal; and
  3. for EVERY trial, the operator types the exact confirmation shown (e.g. "GO 7"). Anything else stops the session.
Without these the script can still create sessions, show status, export policies and run the PC simulation.

Commands
  python3 p9_learn.py init    --session S --init p9_v0_learner_init.npz      # new session from P9-fit v0
  python3 p9_learn.py propose --session S --candidate other_learner_init.npz  # queue a hardware A/B test (e.g. v1)
  python3 p9_learn.py status  --session S
  python3 p9_learn.py run     --session S --sign 1 --gyro z+ --approval SAFETY_APPROVAL.toml [--zero 90.3]
  python3 p9_learn.py export  --session S --which incumbent|learner --out actor.npz

What a session does (state in S/, every write atomic, so Ctrl+C, a crash or a reboot loses at most the trial in progress)
  * Learning trial: stochastic current policy (mean + exploration noise). Step data -> S/trials/; transitions -> S/buffer.npz.
  * PPO update: only when the buffer holds >= min_steps fresh on-policy steps from >= min_trials trials of the CURRENT
    policy version; runs between trials with the motor stopped and both driver enables low (checked). Older data is
    never reused (on-policy). The first update(s) after init train the critic only (robot reward != simulator reward).
  * Promotion: after every eval_every updates the new version (candidate) is compared with the incumbent (best) in
    interleaved deterministic trials (A B B A ...). Promote if the candidate balances longer by >= promote_margin_s
    (mean) and not worse in median; ROLL BACK (learner := incumbent incl. optimizer state, learning rate halved, buffer
    cleared) if it is worse by >= regress_margin_s; otherwise keep learning from the candidate, incumbent unchanged.
    max_rollbacks consecutive rollbacks stop learning for operator review.
  * Every trial is saved (step CSV + JSON metadata with sha256), including aborted ones.
Guards in every trial (motor off immediately): |lean| > cutoff, |w_hat| > w_guard (wheel-speed estimate), command at
the duty limit continuously for > sat_guard_s, IMU read error or stale data, loop overrun, Ctrl+C. The cutoff and the
duty limit can only be lowered from the approval values, never raised.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import p9_core as core  # noqa: E402
from p9_ppo_np import PPO  # noqa: E402

SCHEMA = "p9_learn_session v1"
DEFAULTS = {
    "lr": 1e-4, "lr_min": 1e-5, "epochs": 10, "batch_size": 256, "target_kl": 0.02, "gamma": 0.995, "lam": 0.95,
    "clip": 0.2, "max_grad_norm": 0.5, "critic_warmup": 1, "max_explore_std": 0.15,
    "min_steps": 4096, "min_trials": 3, "eval_every": 1, "eval_pairs": 3,
    "promote_margin_s": 2.0, "regress_margin_s": 2.0, "max_rollbacks": 3,
    "learn_trial_s": 20.0, "eval_trial_s": 30.0, "rest_s": 30.0,
    "cutoff_deg": 20.0, "max_duty": 1.0, "w_guard": 0.85, "sat_guard_s": 1.5, "overrun_ms": 25.0, "overrun_steps": 5,
    "stale_reads": 10, "heat_window_s": 600.0, "heat_budget_duty_s": 240.0,
}
APPROVAL_REQUIRED = {
    "inspected_by": str, "approved_by": str, "date": (str, _dt.date),
    "wheel_turns_freely_no_scraping": bool, "collet_and_wheel_retention_checked": bool,
    "motor_mount_firm_not_heat_softened": bool, "wiring_and_driver_checked": bool,
    "supply_current_limit_A": (int, float), "emergency_stop_tested": bool, "clear_area_and_catch_ready": bool,
    "powered_trials": bool, "exploration": bool, "max_duty": (int, float), "cutoff_deg": (int, float),
}


# ------------------------------------------------------------------------------------------------------------ utilities
def atomic_write_bytes(path, data: bytes):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
    except OSError:
        pass


def atomic_json(path, obj):
    atomic_write_bytes(path, (json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n").encode())


def atomic_npz(path, **arrays):
    import io
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    atomic_write_bytes(path, buf.getvalue())


def append_csv(path, row: dict):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())


def now_iso():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def load_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


# ------------------------------------------------------------------------------------------------------------ approval
class ApprovalError(RuntimeError):
    pass


def load_approval(path, today=None) -> dict:
    """Read and check the safety approval file. Raises ApprovalError with every problem found."""
    try:
        import tomllib                                    # Python >= 3.11 (Raspberry Pi OS Bookworm)
    except ImportError:
        try:
            import tomli as tomllib                       # older Python: pip install tomli
        except ImportError:
            raise ApprovalError("cannot read the approval file: needs Python >= 3.11 or the 'tomli' package") from None
    if not path or not os.path.exists(path):
        raise ApprovalError("no safety approval file - powered operation stays disabled")
    with open(path, "rb") as fh:
        a = tomllib.load(fh).get("approval", {})
    problems = []
    for k, typ in APPROVAL_REQUIRED.items():
        if k not in a:
            problems.append(f"missing {k}")
        elif not isinstance(a[k], typ) or (isinstance(a[k], bool) and typ in ((int, float),)):
            problems.append(f"{k} has the wrong type")
    if problems:
        raise ApprovalError("; ".join(problems))
    for k in ("inspected_by", "approved_by"):
        if not a[k].strip():
            problems.append(f"{k} is empty")
    for k in ("wheel_turns_freely_no_scraping", "collet_and_wheel_retention_checked", "motor_mount_firm_not_heat_softened",
              "wiring_and_driver_checked", "emergency_stop_tested", "clear_area_and_catch_ready", "powered_trials"):
        if a[k] is not True:
            problems.append(f"{k} is not confirmed")
    try:
        d = a["date"] if isinstance(a["date"], _dt.date) else _dt.date.fromisoformat(a["date"])
    except ValueError:
        raise ApprovalError(f"date {a['date']!r} is not a valid YYYY-MM-DD date") from None
    if d != (today or _dt.date.today()):
        problems.append(f"approval is dated {d}, not today")
    if not 0 < a["supply_current_limit_A"] <= 5.0:
        problems.append("supply_current_limit_A must be in (0, 5] A")
    if not 0 < a["max_duty"] <= 1.0:
        problems.append("max_duty must be in (0, 1]")
    if not 0 < a["cutoff_deg"] <= 20.0:
        problems.append("cutoff_deg must be in (0, 20]")
    if problems:
        raise ApprovalError("; ".join(problems))
    # which file approved the trials (recorded in every trial's metadata, so the evidence can be traced to it)
    return dict(a, date=str(d), approval_file=os.path.abspath(path), approval_sha256=core.file_sha256(path))


class ConsoleAuthorizer:
    """Per-trial confirmation typed by the operator. The only authorizer accepted with real hardware."""
    kind = "console"

    def __init__(self, inp=input, out=print, require_tty=True):
        if require_tty and not sys.stdin.isatty():
            raise ApprovalError("powered trials need an interactive terminal (stdin is not a TTY)")
        self.inp, self.out = inp, out

    def authorize(self, plan: dict) -> str | None:
        self.out("\n" + "=" * 70)
        for k, v in plan.items():
            self.out(f"  {k:<22} {v}")
        need = f"GO {plan['trial']}"
        self.out(f"Hands clear of the wheel, arm held upright, wheel STOPPED, supply current-limited.")
        ans = self.inp(f"Type '{need}' to run this powered trial (anything else stops): ").strip()
        return ans if ans == need else None


# ------------------------------------------------------------------------------------------------------------ hardware
class HardwareIO:
    """BNO055 (UART) + BTS7960 through Abdulrahman's p9_balance.py, exactly as the 30 s demo used them."""
    is_hardware = True

    def __init__(self, sign: int, gyro: str):
        import p9_balance as pb
        from p9_rl_run import gyro as read_gyro
        self.pb, self.read_gyro = pb, read_gyro
        self.sign = int(sign)
        self.ax, self.gs = gyro[0], (1.0 if gyro[1] == "+" else -1.0)
        self.imu = pb.BNO055UART()
        self.imu.start()
        self.motor = pb.Motor()
        self.motor.stop()

    def read(self):
        gx, gy, _ = self.imu.gravity()
        lean = math.degrees(math.atan2(gx, gy))
        g = self.read_gyro(self.imu)
        return lean, self.gs * g[self.ax], (gx, gy, g["x"], g["y"], g["z"])

    def set_max_duty(self, d):
        d = float(d)
        if not (math.isfinite(d) and 0.0 < d <= 1.0):  # a negative limit would invert p9_balance.Motor's clamp
            raise ValueError(f"max duty must be in (0, 1], got {d!r}")
        self.pb.MAX_DUTY = d                          # p9_balance.Motor clamps to this as well

    def drive(self, duty: float):
        self.motor.set(self.sign * duty)

    def stop(self):
        self.motor.stop()

    def motor_is_off(self) -> bool:
        m = self.motor
        return m.r.value == 0 and m.l.value == 0 and not m.en_r.value and not m.en_l.value

    def begin_trial(self, k: int):
        pass

    clock = staticmethod(time.monotonic)

    @staticmethod
    def wait_until(t):
        dt = t - time.monotonic()
        if dt > 0:
            time.sleep(dt)

    @staticmethod
    def sleep(s):
        time.sleep(max(0.0, s))


# ------------------------------------------------------------------------------------------------------------ session
class Session:
    def __init__(self, path):
        self.dir = path
        self.meta = json.load(open(os.path.join(path, "session.json")))
        if self.meta.get("schema") != SCHEMA:
            raise RuntimeError(f"{path}: not a {SCHEMA} session")
        self.cfg = dict(DEFAULTS, **self.meta["config"])
        self.state = json.load(open(os.path.join(path, "state.json")))
        self.ppo = self._load_learner(self.state["learner_version"], self.state["lr"])
        self.wall = time.time                 # persisted times (rest, heat budget); the simulator substitutes its clock

    # ---- creation ----
    @staticmethod
    def create(path, init_npz, overrides=None, note=""):
        if os.path.exists(os.path.join(path, "session.json")):
            raise FileExistsError(f"{path} already holds a session (use run/status)")
        cfg = dict(DEFAULTS, **(overrides or {}))
        unknown = set(overrides or {}) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown settings {sorted(unknown)}")
        for sub in ("ckpt", "actors", "trials"):
            os.makedirs(os.path.join(path, sub), exist_ok=True)
        st = load_npz(init_npz)
        ppo = PPO(st, lr=cfg["lr"], log_std_max=math.log(cfg["max_explore_std"]))
        Session._write_ckpt(path, 0, ppo)
        meta = {"schema": SCHEMA, "created": now_iso(), "init": os.path.abspath(init_npz),
                "init_sha256": core.file_sha256(init_npz), "obs_dim": ppo.obs_dim, "config": cfg, "note": note,
                "wheel_tau_s": core.WHEEL_TAU_S}
        atomic_json(os.path.join(path, "session.json"), meta)
        state = {"learner_version": 0, "incumbent": 0, "next_version": 1, "lr": cfg["lr"], "updates": 0,
                 "critic_updates_done": 0, "phase": "collect", "candidate": None, "eval_queue": [], "eval_results": [],
                 "rollbacks_in_row": 0, "trials": 0, "learning_stopped": False, "updates_since_eval": 0,
                 "last_trial_end": 0.0, "heat_log": [], "history": [f"{now_iso()} created from {os.path.basename(init_npz)}"]}
        atomic_json(os.path.join(path, "state.json"), state)
        return Session(path)

    @staticmethod
    def _write_ckpt(path, version, ppo):
        atomic_npz(os.path.join(path, "ckpt", f"v{version:04d}.npz"), **ppo.state())
        atomic_npz(os.path.join(path, "actors", f"v{version:04d}.npz"), **ppo.actor_arrays())

    def _load_learner(self, version, lr):
        st = load_npz(os.path.join(self.dir, "ckpt", f"v{version:04d}.npz"))
        st.pop("rng_state", None)             # fresh exploration noise per (version, trials so far), not a replay
        c = self.cfg
        seed = [int(version), int(getattr(self, "state", {}).get("trials", 0))]
        return PPO(st, lr=lr, clip=c["clip"], max_grad_norm=c["max_grad_norm"], gamma=c["gamma"], lam=c["lam"],
                   epochs=c["epochs"], batch_size=c["batch_size"], target_kl=c["target_kl"],
                   log_std_max=math.log(c["max_explore_std"]), seed=seed)

    def actor(self, version):
        return core.Actor(os.path.join(self.dir, "actors", f"v{version:04d}.npz"))

    def save_state(self):
        atomic_json(os.path.join(self.dir, "state.json"), self.state)

    def log(self, msg):
        line = f"{now_iso()} {msg}"
        with open(os.path.join(self.dir, "events.log"), "a") as fh:
            fh.write(line + "\n")
        print(msg, flush=True)

    # ---- candidate from outside (e.g. the simulation-trained v1) ----
    def propose(self, cand_npz):
        st = load_npz(cand_npz)
        ppo = PPO(st, lr=self.state["lr"], log_std_max=math.log(self.cfg["max_explore_std"]))
        v = self.state["next_version"]
        self._write_ckpt(self.dir, v, ppo)
        self.state.update(next_version=v + 1, candidate=v, phase="evaluate", eval_queue=self._schedule(v),
                          eval_results=[])
        self.state["history"].append(f"{now_iso()} proposed v{v:04d} from {os.path.basename(cand_npz)} "
                                     f"(sha256 {core.file_sha256(cand_npz)[:16]})")
        self.save_state()
        return v

    def _schedule(self, cand):
        q = []
        for i in range(int(self.cfg["eval_pairs"])):
            q += (["inc", "cand"] if i % 2 == 0 else ["cand", "inc"])
        return q

    # ---- buffer ----
    def _buffer_path(self):
        return os.path.join(self.dir, "buffer.npz")

    def load_buffer(self):
        p = self._buffer_path()
        if not os.path.exists(p):
            return None
        b = load_npz(p)
        if int(b["version"]) != self.state["learner_version"]:
            self.log(f"discarding buffer of v{int(b['version']):04d} (learner is v{self.state['learner_version']:04d}): on-policy only")
            os.remove(p)
            return None
        return b

    def add_to_buffer(self, tr):
        b = self.load_buffer()
        new = {k: tr[k] for k in ("obs", "act", "logp", "val", "rew", "term", "boot", "boot_val")}
        if b is not None:
            new = {k: np.concatenate([b[k], new[k]]) for k in new}
            n_tr = int(b["n_trials"]) + 1
        else:
            n_tr = 1
        atomic_npz(self._buffer_path(), version=np.array(self.state["learner_version"]), n_trials=np.array(n_tr), **new)
        return len(new["rew"]), n_tr

    # ---- learning ----
    def ready_to_update(self):
        b = self.load_buffer()
        if b is None:
            return False, 0, 0
        n, t = len(b["rew"]), int(b["n_trials"])
        return (n >= self.cfg["min_steps"] and t >= self.cfg["min_trials"]), n, t

    def update(self, io=None):
        """PPO update on the fresh buffer. Motor must be off (checked when io is given)."""
        if io is not None:
            io.stop()
            if not io.motor_is_off():
                raise RuntimeError("motor is not off - refusing to run a PPO update")
        b = self.load_buffer()
        boot = [float(v) if f else None for v, f in zip(b["boot_val"], b["boot"])]
        adv, ret = self.ppo.gae(b["rew"], b["val"], b["term"].astype(bool), boot)
        value_only = self.state["critic_updates_done"] < self.cfg["critic_warmup"]
        t0 = time.time()
        stats = self.ppo.update(b["obs"], b["act"], b["logp"], adv, ret, value_only=value_only)
        v = self.state["next_version"]
        self._write_ckpt(self.dir, v, self.ppo)
        os.remove(self._buffer_path())
        st = self.state
        st["updates"] += 1
        if value_only:
            st["critic_updates_done"] += 1
        st.update(learner_version=v, next_version=v + 1)
        row = {"time": now_iso(), "update": st["updates"], "version": v, "steps": len(b["rew"]),
               "trials": int(b["n_trials"]), "value_only": int(value_only), "lr": self.ppo.lr,
               "kl": round(stats["kl"], 6), "clipfrac": round(stats["clipfrac"], 4), "v_loss": round(stats["v_loss"], 5),
               "epochs": stats["epochs"], "early_stop": int(stats["early_stop"]), "std": round(self.ppo.std, 5),
               "seconds": round(time.time() - t0, 2), "mean_reward": round(float(np.mean(b["rew"])), 5)}
        append_csv(os.path.join(self.dir, "updates.csv"), row)
        if not value_only:
            st["updates_since_eval"] += 1
            if st["updates_since_eval"] >= self.cfg["eval_every"]:
                st.update(candidate=v, phase="evaluate", eval_queue=self._schedule(v), eval_results=[],
                          updates_since_eval=0)
        st["history"].append(f"{now_iso()} update {st['updates']} -> v{v:04d} ({'critic only' if value_only else 'actor+critic'})")
        self.save_state()
        self.log(f"update {st['updates']}: v{v:04d}, {row['steps']} steps from {row['trials']} trials, kl {row['kl']}, "
                 f"{'critic only' if value_only else 'actor+critic'}, {row['seconds']} s")
        return row

    def decide(self):
        """Promotion / rollback after an A/B evaluation round."""
        st, c = self.state, self.cfg
        R = st["eval_results"]
        inc = np.array([r["score"] for r in R if r["arm"] == "inc"])
        cand = np.array([r["score"] for r in R if r["arm"] == "cand"])
        mi, mc = float(inc.mean()), float(cand.mean())
        prev_inc = st["incumbent"]
        if mc - mi >= c["promote_margin_s"] and np.median(cand) >= np.median(inc):
            action = "promote"
            st["incumbent"] = st["candidate"]
            st["rollbacks_in_row"] = 0
            st["learner_version"] = st["candidate"]
        elif mi - mc >= c["regress_margin_s"]:
            action = "rollback"
            st["rollbacks_in_row"] += 1
            st["lr"] = max(c["lr_min"], st["lr"] * 0.5)
            st["learner_version"] = st["incumbent"]
            if os.path.exists(self._buffer_path()):
                os.remove(self._buffer_path())
            if st["rollbacks_in_row"] >= c["max_rollbacks"]:
                st["learning_stopped"] = True
        else:
            action = "inconclusive"
            st["learner_version"] = st["candidate"]
        row = {"time": now_iso(), "incumbent": prev_inc,
               "candidate": st["candidate"], "inc_scores": " ".join(f"{x:.2f}" for x in inc),
               "cand_scores": " ".join(f"{x:.2f}" for x in cand), "inc_mean": round(mi, 3), "cand_mean": round(mc, 3),
               "action": action, "lr_after": st["lr"]}
        append_csv(os.path.join(self.dir, "evaluations.csv"), row)
        st["history"].append(f"{now_iso()} A/B v{st['candidate']:04d} vs incumbent: {mc:.2f} vs {mi:.2f} s -> {action}")
        cand_v = st["candidate"]
        st.update(phase="collect", candidate=None, eval_queue=[], eval_results=[])
        self.ppo = self._load_learner(st["learner_version"], st["lr"])
        self.save_state()
        self.log(f"A/B v{cand_v:04d}: candidate {mc:.2f} s vs incumbent {mi:.2f} s -> {action.upper()}"
                 + (" - learning stopped after repeated rollbacks, operator review needed" if st["learning_stopped"] else ""))
        return action

    # ---- one trial ----
    def next_trial(self):
        st = self.state
        if st["phase"] == "evaluate" and st["eval_queue"]:
            arm = st["eval_queue"][0]
            v = st["candidate"] if arm == "cand" else st["incumbent"]
            return {"kind": "eval", "arm": arm, "version": v}
        if st["learning_stopped"]:
            return None
        return {"kind": "learn", "arm": None, "version": st["learner_version"]}

    def run_trial(self, io, plan, zero_deg, limits, authorization_text):
        """Run one powered trial. Returns the trial record. The motor is stopped in every exit path."""
        st, c = self.state, self.cfg
        k_trial = st["trials"] + 1
        learn = plan["kind"] == "learn"
        actor = None if learn else self.actor(plan["version"])
        ppo = self.ppo if learn else None
        obs_dim = ppo.obs_dim if learn else actor.obs_dim
        T = c["learn_trial_s"] if learn else c["eval_trial_s"]
        cutoff, max_duty = limits["cutoff_deg"], limits["max_duty"]
        base = os.path.join(self.dir, "trials", f"trial_{k_trial:05d}")
        fh = open(base + ".csv", "w", newline="")
        w = csv.writer(fh)
        w.writerow(["k", "t_s", "lean_raw_deg", "theta_deg", "theta_dot", "w_hat", "mu", "action", "sent", "reward", "loop_ms"])
        est = core.WheelSpeedEstimate()
        hist = [0.0] * core.HISTORY
        O, A, R, MU = [], [], [], []
        end, sat_run, over_run, stale_n, last_raw, heat = "time", 0, 0, 0, None, 0.0
        t_start = io.clock()
        nxt = t_start
        io.begin_trial(k_trial)
        try:
            for k in range(int(round(T / core.DT))):
                nxt += core.DT
                t0 = io.clock()
                try:
                    lean, thd, raw = io.read()
                except (IOError, OSError) as e:
                    end = f"imu_error: {e}"
                    break
                stale_n = stale_n + 1 if raw == last_raw else 0
                last_raw = raw
                if stale_n >= c["stale_reads"]:
                    end = "imu_stale"
                    break
                th = math.radians(((lean - zero_deg) + 180.0) % 360.0 - 180.0)
                if abs(math.degrees(th)) > cutoff:
                    end = "fell"
                    break
                obs = core.observation(th, thd, hist, est.value if obs_dim == 6 else None)
                if learn:
                    mu = ppo.mean(obs)
                    act = ppo.sample(mu)
                else:
                    mu = actor.mean(obs)
                    act = mu
                sent = max(-max_duty, min(max_duty, act))
                io.drive(sent)
                heat += abs(sent) * core.DT
                prev = hist[0]
                hist = [sent] + hist[:-1]
                est.update(sent)
                r = core.robot_reward(th, thd, sent, prev, est.value, False)
                O.append(obs); A.append(act); R.append(r); MU.append(mu)
                loop_ms = 1e3 * (io.clock() - t0)
                w.writerow([k, f"{t0 - t_start:.3f}", f"{lean:.3f}", f"{math.degrees(th):.3f}", f"{thd:.4f}",
                            f"{est.value:+.4f}", f"{mu:+.4f}", f"{act:+.4f}", f"{sent:+.4f}", f"{r:.5f}", f"{loop_ms:.2f}"])
                if k % 100 == 0:
                    fh.flush()
                sat_run = sat_run + 1 if abs(sent) >= 0.98 * max_duty else 0
                over_run = over_run + 1 if loop_ms > c["overrun_ms"] else 0
                if abs(est.value) > c["w_guard"]:
                    end = "wheel_guard"
                    break
                if sat_run * core.DT > c["sat_guard_s"]:
                    end = "sat_guard"
                    break
                if over_run >= c["overrun_steps"]:
                    end = "overrun"
                    break
                io.wait_until(nxt)
        except KeyboardInterrupt:
            end = "operator_stop"
        except Exception as e:                       # unexpected: still stop, save, and end the session
            end = f"error: {type(e).__name__}: {e}"
        finally:
            io.stop()
            boot_obs = None
            if end == "time" and learn and O:
                try:                                 # observation after the last command, for the value bootstrap
                    lean, thd2, _ = io.read()
                    th2 = math.radians(((lean - zero_deg) + 180.0) % 360.0 - 180.0)
                    boot_obs = core.observation(th2, thd2, hist, est.value if obs_dim == 6 else None)
                except Exception:
                    boot_obs = core.observation(th, thd, hist, est.value if obs_dim == 6 else None)
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
        n = len(R)
        dur = n * core.DT
        terminal = end in ("fell", "wheel_guard", "sat_guard")
        if terminal and n:
            R[-1] = 0.0                               # the step that led to the failure earns 0 (reward B convention)
        rec = {"trial": k_trial, "kind": plan["kind"], "arm": plan["arm"], "version": plan["version"],
               "started": now_iso(), "seconds": round(dur, 2), "steps": n, "end": end, "zero_deg": zero_deg,
               "max_duty": max_duty, "cutoff_deg": cutoff, "duty_seconds": round(heat, 2),
               "mean_reward": round(float(np.mean(R)), 5) if n else None, "authorization": authorization_text,
               "io": "hardware" if io.is_hardware else "simulation", "obs_dim": obs_dim,
               "approval": getattr(self, "approval_rec", None), "csv_sha256": core.file_sha256(base + ".csv")}
        atomic_json(base + ".json", rec)
        append_csv(os.path.join(self.dir, "trials.csv"), {k: rec[k] for k in (
            "trial", "kind", "arm", "version", "started", "seconds", "steps", "end", "zero_deg", "max_duty", "cutoff_deg",
            "duty_seconds", "mean_reward", "io")})
        st["trials"] = k_trial
        st["last_trial_end"] = self.wall()
        st["heat_log"] = [h for h in st["heat_log"] if self.wall() - h[0] < c["heat_window_s"]] + [[self.wall(), heat]]
        # learning data: only complete learning trials of the current version (failures and time limits)
        if learn and n and (terminal or end == "time"):
            O_ = np.array(O, np.float64)
            logp, val = ppo.evaluate(O_, np.array(A))
            term = np.zeros(n, bool)
            boot = np.zeros(n, bool)
            boot_val = np.zeros(n)
            if terminal:
                term[-1] = True
            else:
                boot[-1] = True
                boot_val[-1] = ppo.value(boot_obs)
            steps, trials = self.add_to_buffer({"obs": O_, "act": np.array(A), "logp": logp, "val": val,
                                                "rew": np.array(R), "term": term, "boot": boot, "boot_val": boot_val})
            rec["buffer"] = f"{steps} steps / {trials} trials"
        elif not learn and (terminal or end == "time"):
            st["eval_queue"] = st["eval_queue"][1:]
            st["eval_results"].append({"arm": plan["arm"], "version": plan["version"], "score": dur, "end": end,
                                       "trial": k_trial})
        elif not learn:
            rec["note"] = "evaluation trial not counted (ended for a reason that is not the policy's); it will be repeated"
        self.save_state()
        return rec

    def heat_used(self):
        c = self.cfg
        return sum(h[1] for h in self.state["heat_log"] if self.wall() - h[0] < c["heat_window_s"])

    def status(self) -> str:
        st = self.state
        ok, n, t = self.ready_to_update()
        return (f"session {self.dir}\n  learner v{st['learner_version']:04d}  incumbent v{st['incumbent']:04d}  "
                f"phase {st['phase']}  candidate {st['candidate']}\n  updates {st['updates']} (critic-only {st['critic_updates_done']})"
                f"  trials {st['trials']}  lr {st['lr']:.1e}  rollbacks in a row {st['rollbacks_in_row']}"
                f"{'  LEARNING STOPPED' if st['learning_stopped'] else ''}\n  buffer {n} steps / {t} trials "
                f"(update at >= {self.cfg['min_steps']} / {self.cfg['min_trials']})  eval queue {st['eval_queue']}")


# ------------------------------------------------------------------------------------------------------------ run loop
def run_session(sess: Session, io, authorizer, approval: dict, zero_deg: float, max_trials=None, inp=input, out=print):
    """Trial loop. Real hardware needs the console authorizer and a valid approval (checked here, not by the caller)."""
    if io.is_hardware:
        if getattr(authorizer, "kind", None) != "console":
            raise ApprovalError("real hardware needs the interactive console authorizer")
        if not approval or approval.get("simulation"):
            raise ApprovalError("real hardware needs a safety approval file")
    c = sess.cfg
    sess.wall = getattr(io, "wall", time.time)
    limits = {"cutoff_deg": min(c["cutoff_deg"], float(approval["cutoff_deg"])),
              "max_duty": min(c["max_duty"], float(approval["max_duty"]))}
    io.set_max_duty(limits["max_duty"])
    sess.approval_rec = {k: approval.get(k) for k in ("inspected_by", "approved_by", "date", "supply_current_limit_A",
                                                      "max_duty", "cutoff_deg", "powered_trials", "exploration")}
    sess.approval_rec.update(file=approval.get("approval_file"), sha256=approval.get("approval_sha256"),
                             simulation=bool(approval.get("simulation")))
    done = 0
    while max_trials is None or done < max_trials:
        plan = sess.next_trial()
        if plan is None:
            out("learning stopped (repeated rollbacks): review the session before continuing")
            break
        if plan["kind"] == "learn" and not approval.get("exploration"):
            out("next trial is a LEARNING trial (exploration noise) but the approval has exploration = false - stopping")
            break
        if sess.heat_used() > c["heat_budget_duty_s"]:
            out(f"motor heat budget used ({sess.heat_used():.0f} duty-s in {c['heat_window_s']:.0f} s) - let it cool, stopping")
            break
        rest = c["rest_s"] - (sess.wall() - sess.state["last_trial_end"])
        if rest > 0:
            out(f"rest {rest:.0f} s (wheel spin-down, motor cooling) ...")
            io.sleep(rest)
        p = {"trial": sess.state["trials"] + 1, "type": plan["kind"] + (f" ({plan['arm']})" if plan["arm"] else ""),
             "policy version": f"v{plan['version']:04d}", "exploration": "ON" if plan["kind"] == "learn" else "off",
             "duration limit s": c["learn_trial_s"] if plan["kind"] == "learn" else c["eval_trial_s"],
             "max duty": limits["max_duty"], "cutoff deg": limits["cutoff_deg"], "zero deg": round(zero_deg, 2)}
        ans = authorizer.authorize(p)
        if ans is None:
            out("not authorised - session stopped, motor off")
            break
        if io.is_hardware:
            for s in ("3", "2", "1"):
                out(s)
                io.sleep(1.0)
            out("GO - release gently")
        rec = sess.run_trial(io, plan, zero_deg, limits, ans)
        out(f"trial {rec['trial']} ({rec['kind']}, v{rec['version']:04d}): {rec['seconds']:.1f} s, end {rec['end']}"
            + (f", buffer {rec['buffer']}" if "buffer" in rec else ""))
        done += 1
        if rec["end"].startswith("error"):
            out("unexpected error - session stopped; the trial was saved. Fix the cause before continuing.")
            break
        if sess.state["phase"] == "evaluate" and not sess.state["eval_queue"]:
            sess.decide()
        ok, _, _ = sess.ready_to_update()
        if ok and sess.state["phase"] == "collect":
            sess.update(io)
    io.stop()
    return done


def measure_zero(io, out=print, inp=input):
    """Motor off. Operator holds the arm at its balance point; average 100 readings (as the demo script)."""
    io.stop()
    inp("Motor OFF. Hold the arm at its balance point, keep it still. Enter = measure zero...")
    vals = [io.read()[0] for _ in range(100)]
    ref = vals[0]
    z = (sum(((v - ref) + 180) % 360 - 180 for v in vals) / len(vals) + ref + 180) % 360 - 180
    out(f"zero = {z:.2f} deg")
    return z


RELEASE_COLUMNS = ["k", "t_s", "lean_raw_deg", "theta_deg", "theta_dot", "sent", "loop_ms"]


def record_releases(io, out_dir, zero, n=10, seconds=2.5, stop_deg=15.0, out=print, inp=input):
    """UNPOWERED calibration: motor-off releases for system identification (p9/sysid.py identify_release).
    The operator switches the MOTOR SUPPLY OFF, holds the arm near upright, presses Enter and lets go, then catches it
    before the stop. The driver is held disabled throughout and drive() is never called. Each release is written as
    release_<n>.csv (+ .json) as soon as it ends."""
    io.stop()
    if not io.motor_is_off():
        raise RuntimeError("motor driver outputs are not all off - refusing to record")
    if inp('Type exactly "SUPPLY OFF" once the motor power supply is switched off: ').strip() != "SUPPLY OFF":
        raise RuntimeError("not confirmed - nothing recorded")
    os.makedirs(out_dir, exist_ok=True)
    done = []
    for i in range(1, n + 1):
        if inp(f"[{i}/{n}] Hold the arm still about 1-2 deg from upright (alternate sides). Enter = start, then let go; "
               f"q = finish: ").strip().lower() == "q":
            break
        if not io.motor_is_off():
            raise RuntimeError("motor driver outputs are not all off - stopped")
        rows, t0, k = [], io.clock(), 0
        while True:
            tick = t0 + k * core.DT
            io.wait_until(tick)
            ts = io.clock()
            lean, rate, _ = io.read()
            theta = math.radians(lean - zero)
            rows.append([k, ts - t0, lean, math.degrees(theta), rate, 0.0, (io.clock() - ts) * 1e3])
            k += 1
            if abs(math.degrees(theta)) > stop_deg or ts - t0 >= seconds:
                break
        base = os.path.join(out_dir, f"release_{i:02d}")
        with open(base + ".csv.tmp", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(RELEASE_COLUMNS)
            w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(base + ".csv.tmp", base + ".csv")
        meta = {"kind": "motor_off_release", "io": "hardware" if io.is_hardware else "simulation",
                "zero_deg": zero, "rows": len(rows), "stop_deg": stop_deg,
                "wall_time": _dt.datetime.now().isoformat(timespec="seconds"), "supply_off_confirmed": True,
                "csv_sha256": core.file_sha256(base + ".csv"),
                "scripts_sha256": {f: core.file_sha256(os.path.join(HERE, f)) for f in ("p9_learn.py", "p9_core.py", "p9_balance.py")
                                   if os.path.exists(os.path.join(HERE, f))}}
        atomic_json(base + ".json", meta)
        out(f"  saved {base}.csv ({len(rows)} rows, final lean {rows[-1][3]:+.1f} deg)")
        done.append(base + ".csv")
    io.stop()
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--session", required=True); p.add_argument("--init", required=True)
    p.add_argument("--note", default="")
    for k in ("lr", "min_steps", "min_trials", "eval_pairs", "max_explore_std", "learn_trial_s", "eval_trial_s", "rest_s"):
        p.add_argument("--" + k.replace("_", "-"), type=type(DEFAULTS[k]), default=None)
    p = sub.add_parser("propose"); p.add_argument("--session", required=True); p.add_argument("--candidate", required=True)
    p = sub.add_parser("status"); p.add_argument("--session", required=True)
    p = sub.add_parser("export"); p.add_argument("--session", required=True)
    p.add_argument("--which", choices=["incumbent", "learner"], default="incumbent"); p.add_argument("--out", required=True)
    p = sub.add_parser("run"); p.add_argument("--session", required=True)
    p.add_argument("--sign", type=int, choices=[1, -1], required=True)
    p.add_argument("--gyro", required=True, choices=[f"{x}{s}" for x in "xyz" for s in "+-"])
    p.add_argument("--approval", required=True); p.add_argument("--zero", type=float, default=None)
    p.add_argument("--max-trials", type=int, default=None)
    p = sub.add_parser("release", help="UNPOWERED: record motor-off releases for system identification")
    p.add_argument("--out", required=True); p.add_argument("--gyro", required=True, choices=[f"{x}{s}" for x in "xyz" for s in "+-"])
    p.add_argument("--n", type=int, default=10); p.add_argument("--zero", type=float, default=None)
    a = ap.parse_args(argv)
    import signal

    def _stop_on_signal(signum, frame):              # SSH drop / kill -> same path as Ctrl+C: the motor is stopped
        raise KeyboardInterrupt(f"signal {signum}")
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _stop_on_signal)
    if a.cmd == "init":
        ov = {k: getattr(a, k) for k in ("lr", "min_steps", "min_trials", "eval_pairs", "max_explore_std",
                                        "learn_trial_s", "eval_trial_s", "rest_s") if getattr(a, k) is not None}
        s = Session.create(a.session, a.init, ov, a.note)
        print(s.status())
    elif a.cmd == "propose":
        s = Session(a.session)
        print(f"queued A/B evaluation of v{s.propose(a.candidate):04d} against v{s.state['incumbent']:04d}")
    elif a.cmd == "status":
        print(Session(a.session).status())
    elif a.cmd == "export":
        s = Session(a.session)
        v = s.state["incumbent"] if a.which == "incumbent" else s.state["learner_version"]
        np.savez(a.out, **load_npz(os.path.join(s.dir, "actors", f"v{v:04d}.npz")))
        print(f"wrote v{v:04d} to {a.out}")
    elif a.cmd == "release":
        io = HardwareIO(1, a.gyro)                          # sign is irrelevant: the motor is never driven
        try:
            zero = a.zero if a.zero is not None else measure_zero(io)
            record_releases(io, a.out, zero, a.n)
        finally:
            io.stop()
    elif a.cmd == "run":
        approval = load_approval(a.approval)                # refuses before touching the motor driver
        authorizer = ConsoleAuthorizer()
        s = Session(a.session)
        print(s.status())
        io = HardwareIO(a.sign, a.gyro)
        try:
            zero = a.zero if a.zero is not None else measure_zero(io)
            run_session(s, io, authorizer, approval, zero, a.max_trials)
        finally:
            io.stop()
        print(s.status())


if __name__ == "__main__":
    main()
