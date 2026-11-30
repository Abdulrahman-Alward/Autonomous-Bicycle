"""Mode B evidence analyzer (READ-ONLY, offline). Checks the folder of an existing motor-disconnected Mode B run
(scripts/live_motor_off.py --mode B) and reports PASS, FAIL or INDETERMINATE per check.

It never writes into, moves or changes a run folder: every file is hashed before and after the analysis and the
result says whether the inputs were left unchanged. A missing or unreadable measurement is never treated as a pass:
the check becomes INDETERMINATE (missing evidence) or FAIL (contradicting evidence).

What it checks: (A) evidence integrity against the #71 contracts and the run summary; (B) the motor-disabled safety
behaviour recorded in the logs (actuated = 0, clamp, rate limit, latch, no inference after the latch, no mid-run
reset); (C) the timing that the logs actually contain; (D) the useful inference evidence: PPO calls before the first
latch, also summed over up to three runs.

The target of 1,000 controller calls (10 s) is the PROPOSAL posted in #89. It is PROVISIONAL and NOT TEAM-APPROVED.
Nothing here validates the motor, wheel speed, closed-loop behaviour, the mounted IMU or any powered operation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import dataio
from .live_runner import MODES, SEED2_CHECKPOINT_SHA256, SEED2_NPZ_SHA256
from .uart_link import load_frames

PASS, FAIL, INDET = "PASS", "FAIL", "INDETERMINATE"
PROVISIONAL_TARGET_CALLS = 1000          # #89 proposal: PROVISIONAL, NOT TEAM-APPROVED
TARGET_LABEL = "PROVISIONAL - NOT TEAM-APPROVED (#89 proposal)"
MAX_RUNS = 3
EXPECTED_LATCH = "stale input (repeated frame)"   # the known stationary false-stale latch (docs/uart_link.md)
CONTROLLER_NAME = "PPO v2 seed 2 (numpy)"
FILES = ("imu_frame.csv", "imu_frame.csv.meta.json", "imu_stream.csv", "imu_stream.csv.meta.json",
         "command_log.csv", "command_log.csv.meta.json", "events.csv", "run_summary.json")
EVENT_KINDS = {"start", "startup_ok", "zero", "latch", "watchdog", "missed_slots", "operator_reset_refused",
               "operator_stop", "operator_unknown", "notify_failed", "end"}
GOOD_STATUS = ("completed", "stopped_by_operator")
CATEGORIES = ("integrity", "safety", "faults", "timing", "inference", "info")
EPS = 1e-9
LIMITATIONS = (
    "command_log v1 logs each PPO call's measured duration (infer), an explicit called flag and the decision time "
    "t_cmd. Older v0 logs have none of these: there calls are inferred from a logged theta, inference percentiles "
    "cannot be computed, and the 10 ms check is only a worst-case bound.",
    "t_cmd - t_sched covers acquisition, validation, inference and the gate up to the decided command. It excludes "
    "the logging after the decision (visible as the next slot's lateness) and anything physical.",
    "Inference time is the numpy forward pass on the Pi only. It is not a motor-response or end-to-end delay; no "
    "motor, driver or encoder exists in Mode B (#87 measures the real delay).",
    "Acquisition latency is the UART read time on the Pi clock (t_end - t_start). The sensor's own measurement time "
    "is unknown, so the true data age is larger.",
    "The files cannot prove they were recorded on real hardware. A v1 run records which code path supplied the data "
    "('serial' or 'injected'); 'serial' is a software-reported fact, not proof of a physical sensor or Raspberry Pi. "
    "Older runs write synthetic = false even with a mocked port. Authenticity rests on the operator's note and the "
    "uploaded raw folder.",
    "Wheel speed in Mode B is ASSUMED 0 rad/s, never measured; the six-input observation is therefore not the "
    "closed-loop one.",
    "Kernel serial counters are reported as recorded; they cannot be re-derived from the logs.",
)


@dataclass
class Check:
    id: str
    category: str            # integrity | safety | faults | timing | inference
    status: str
    detail: str
    data: dict = field(default_factory=dict)


# ---------------------------------------------------------------- reading (never writing)
def _hashes(run_dir: Path) -> dict:
    return {str(p.relative_to(run_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(run_dir.rglob("*")) if p.is_file()}


def _json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _events(path: Path) -> tuple:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if rows and set(rows[0]) != {"t_s", "slot", "kind", "detail"}:
        raise ValueError(f"unexpected events.csv header {sorted(rows[0])}")
    out = []
    for r in rows:
        out.append({"t": float(r["t_s"]), "slot": int(r["slot"]), "kind": r["kind"], "detail": r["detail"] or ""})
    return out


class _Evidence:
    """Everything loaded from one run folder, with the problems met while loading."""

    def __init__(self, run_dir: Path):
        self.dir, self.problems = run_dir, {}
        self.missing = [f for f in FILES if not (run_dir / f).is_file()]
        self.summary = self.frames = self.stream = self.commands = self.events = None
        self._try("summary", lambda: _json(run_dir / "run_summary.json"))
        self._try("frames", lambda: load_frames(run_dir / "imu_frame.csv"))
        self._try("stream", lambda: dataio.load(run_dir / "imu_stream.csv", "imu_stream"))
        self._try("commands", lambda: dataio.load(run_dir / "command_log.csv", "command_log"))
        self._try("events", lambda: _events(run_dir / "events.csv"))

    def _try(self, name, fn):
        try:
            setattr(self, name, fn())
        except Exception as exc:                          # noqa: BLE001 - every problem becomes evidence
            self.problems[name] = f"{type(exc).__name__}: {exc}"


def _arr(ds, k):
    return ds.si[k] if ds is not None and k in ds.si else None


def _stats(v) -> dict | None:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    return {"n": int(v.size), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)), "max": float(np.max(v))}


# ---------------------------------------------------------------- the analysis of one run
def analyze_run(run_dir, cfg: dict, expected_npz_sha256: str = SEED2_NPZ_SHA256,
                expected_checkpoint_sha256: str = SEED2_CHECKPOINT_SHA256) -> dict:
    """Analyze one Mode B run folder. READ-ONLY. Returns a JSON-serialisable dict."""
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"{run_dir} is not a folder")
    before = _hashes(run_dir)
    ev = _Evidence(run_dir)
    checks: list[Check] = []
    add = lambda *a, **k: checks.append(Check(*a, **k))     # noqa: E731
    period = 1.0 / cfg["imu"]["nominal_rate_hz"]
    limit, rate = cfg["command"]["limit"], cfg["command"]["rate_limit_per_step"]
    S, F, ST, CL, E = ev.summary, ev.frames, ev.stream, ev.commands, ev.events
    sess = (S or {}).get("session") or {}

    # ---------- A. integrity
    if ev.missing:
        add("files_present", "integrity", FAIL, f"missing: {ev.missing}")
    else:
        add("files_present", "integrity", PASS, "all 8 run files present")
    for name in ("summary", "events"):
        if name in ev.problems:
            add(f"{name}_readable", "integrity", FAIL, ev.problems[name])
    if S is not None:
        mode_ok = S.get("mode") == "B"
        add("mode_b_run", "integrity", PASS if mode_ok else FAIL,
            "run_summary.json: mode B" if mode_ok else f"run_summary.json mode is {S.get('mode')!r}, not 'B'")
    else:
        add("mode_b_run", "integrity", INDET, "run_summary.json not readable: the mode is unknown")
    for key, ds, label in (("frames", F, "imu_frame (#71 Layer A)"), ("stream", ST, "imu_stream (#71 Layer B)"),
                           ("commands", CL, "command_log")):
        if ds is None:
            add(f"contract_{key}", "integrity", FAIL if (key in ev.problems) else INDET,
                ev.problems.get(key, "file not loaded"))
            continue
        warn = [w for w in ds.warnings if "non-finite values" not in w and "SYNTHETIC" not in w]
        add(f"contract_{key}", "integrity", FAIL if ds.errors else PASS,
            f"{label}: " + ("; ".join(ds.errors) if ds.errors else "conforms")
            + (f" (warnings: {warn})" if warn else ""),
            {"rows": int(len(next(iter(ds.si.values())))) if ds.si else 0, "errors": ds.errors,
             "warnings": ds.warnings})
    if ST is not None and ST.meta.get("contract_version") != "v1":
        add("stream_version", "integrity", FAIL,
            f"imu_stream is {ST.meta.get('contract_version')!r}, live runs write v1")

    run_mask = None
    if F is not None and "phase" in F.text:
        run_mask = np.array([p == "run" for p in F.text["phase"]])
    status = (S or {}).get("status")
    comp = []
    for name, ds in (("imu_frame", F), ("imu_stream", ST), ("command_log", CL)):
        if ds is None:
            comp.append(f"{name}: not loaded")
            continue
        n = len(next(iter(ds.si.values()))) if ds.si else 0
        if not ds.meta.get("complete"):
            comp.append(f"{name}: metadata complete = {ds.meta.get('complete')!r}")
        if ds.meta.get("rows") != n:
            comp.append(f"{name}: metadata rows {ds.meta.get('rows')!r} but {n} rows in the file")
        if status is not None and ds.meta.get("status") != status:
            comp.append(f"{name}: metadata status {ds.meta.get('status')!r}, summary {status!r}")
    add("files_complete", "integrity", FAIL if comp else PASS, "; ".join(comp) or
        "every file closed (complete = true), row counts and final status agree")

    aligned = False
    if F is not None and ST is not None and CL is not None and run_mask is not None and not ev.missing:
        fs, ss, cs = F.si.get("seq"), ST.si.get("seq"), CL.si.get("seq")
        probs = []
        nr, ns, nc = int(run_mask.sum()), len(ST["t"]), len(CL["t"])
        if ns == 0:
            probs.append("no run rows")
        if not (nr == ns == nc):
            probs.append(f"row counts differ: imu_frame run {nr}, imu_stream {ns}, command_log {nc}")
        if sess.get("slots_run") is not None and sess.get("slots_run") != ns:
            probs.append(f"summary slots_run {sess.get('slots_run')} but {ns} stream rows")
        if fs is None or ss is None or cs is None:
            probs.append("a seq column is missing")
        elif not probs:
            fr = fs[run_mask]
            if not (np.array_equal(fr, ss) and np.array_equal(ss, cs)):
                probs.append("seq differs between imu_frame, imu_stream and command_log")
            d = np.diff(fs)
            if np.any(d == 0):
                probs.append(f"{int(np.sum(d == 0))} duplicated seq in imu_frame")
            if np.any(d < 0):
                probs.append(f"seq goes backwards {int(np.sum(d < 0))} times")
            if np.any(d > 1):
                probs.append(f"{int(np.sum(d > 1))} gaps in seq (missing records)")
            if not np.all(np.isfinite(fs)):
                probs.append("non-finite seq")
            if not probs:
                ts, te = F["t_start"][run_mask], F["t_end"][run_mask]
                if not np.allclose(ST["t"], ts, atol=1e-6, rtol=0):
                    probs.append("imu_stream t differs from imu_frame t_start")
                if "t_avail" in ST.si and not np.allclose(ST["t_avail"], te, atol=1e-6, rtol=0):
                    probs.append("imu_stream t_avail differs from imu_frame t_end")
                if not np.allclose(CL["t"], ST["t"], atol=1e-6, rtol=0):
                    probs.append("command_log t differs from imu_stream t")
                if np.any(te < ts - 1e-9):
                    probs.append("a read ends before it starts")
                if "t_sched" in F.si:
                    tsch = F["t_sched"][run_mask]
                    if np.any(np.diff(tsch) <= 0):
                        probs.append("t_sched not strictly increasing")
                    if np.any(ts < tsch - 1e-6):
                        probs.append("a read starts before its scheduled slot")
        aligned = not probs
        add("rows_aligned", "integrity", PASS if aligned else FAIL, "; ".join(probs) or
            f"{ns} run rows: seq and timestamps agree across the three logs, no duplicates or gaps")
    else:
        add("rows_aligned", "integrity", INDET, "cannot compare: a log or the phase column is missing")

    # per-row quantities. The command safety checks need command_log only, so a safety violation is reported even
    # when the other logs are damaged; slot numbers need the aligned imu_frame.
    slots = called = latched = sent = theta_logged = None
    v1 = CL is not None and CL.meta.get("contract_version") == "v1"
    if CL is not None and all(k in CL.si for k in ("theta", "sent", "latched")) and len(CL["t"]):
        latched, sent = CL["latched"], CL["sent"]
        theta_logged = np.isfinite(CL["theta"])
        if "called" in CL.si:                             # v1: recorded where the controller is called
            flag = CL["called"]
            called = flag == 1
            probs = []
            bad = int(np.sum(~np.isin(flag, (0.0, 1.0))))
            if bad:
                probs.append(f"{bad} rows whose called value is not 0 or 1")
            mism = int(np.sum(called != theta_logged))
            if mism:
                probs.append(f"{mism} rows where the called flag and the logged controller inputs disagree")
            add("called_flag", "integrity", FAIL if probs else PASS, "; ".join(probs) or
                f"explicit called flag: {int(called.sum())} controller calls, consistent with the logged inputs")
        else:                                             # v0: the only sign of a call is a logged theta
            called = theta_logged
            add("called_flag", "info", INDET, "command_log v0 has no called column: controller calls are inferred "
                                              "from a logged theta")
    if v1:
        missing = [k for k in ("called", "infer", "t_cmd") if k not in CL.si]
        meta_missing = [k for k in ("input_source", "provenance_basis") if k not in CL.meta]
        if missing or meta_missing:
            add("command_log_v1_fields", "integrity", FAIL,
                f"a v1 command_log lacks columns {missing} / metadata {meta_missing}")
    if aligned and "t_sched" in F.si:
        tsch = F["t_sched"][run_mask]
        skipped = F["skipped"][run_mask] if "skipped" in F.si else np.zeros(len(tsch))
        slots = np.rint((tsch - tsch[0]) / period).astype(int) + int(skipped[0] if np.isfinite(skipped[0]) else 0)

    # summary counters that the logs can confirm
    if aligned and S is not None and sess:
        fr_att = F["attempts"][run_mask] if "attempts" in F.si else None
        frame_read = F["read"][run_mask] * 1e3 if "read" in F.si else None
        frame_late = F["late"][run_mask] * 1e3 if "late" in F.si else None
        flags = ST.text.get("flag", [""] * len(ST["t"]))
        kinds = {}
        for v, fl in zip(ST["valid"], flags):
            if not v:
                k = fl.split(":")[0]
                kinds[k] = kinds.get(k, 0) + 1
        missed_ev = [e for e in (E or []) if e["kind"] == "missed_slots"]
        expect = {"controller_calls": int(called.sum()), "imu_valid": int(np.nansum(ST["valid"])),
                  "repeated": int(np.nansum(ST["repeated"])), "stale": int(np.nansum(ST["stale"])),
                  "actuated_nonzero": int(np.sum(CL["actuated"] != 0.0)),
                  # from the events: a skip at the very end of a run has no following row
                  "missed_slots": sum(int(e["detail"].split(" ")[0]) for e in missed_ev) if E is not None else None,
                  "watchdog_events": sum(e["kind"] == "watchdog" for e in E) if E is not None else None,
                  "retried_reads": int(np.sum(fr_att > 1)) if fr_att is not None else None,
                  "latched_at_end": bool(latched[-1] == 1) if len(latched) else None,
                  "rejected_by_kind": kinds}
        mism, verified = [], []
        for k, v in expect.items():
            if v is None:
                continue
            if sess.get(k) != v:
                mism.append(f"{k}: summary {sess.get(k)!r}, logs {v!r}")
            else:
                verified.append(k)
        def agree(a, b, tol):                             # NaN or a missing value never agrees
            try:
                return abs(float(a) - float(b)) <= tol
            except (TypeError, ValueError):
                return False
        log_max = float(np.max(np.abs(sent)))             # NaN if any sent value is missing
        if not agree(sess.get("max_abs_sent"), log_max, 1e-9):
            mism.append(f"max_abs_sent: summary {sess.get('max_abs_sent')!r}, logs {log_max!r}")
        else:
            verified.append("max_abs_sent")
        for key, col in (("read_ms", frame_read), ("late_ms", frame_late)):
            rec = sess.get(key)
            if col is None:
                continue
            if not isinstance(rec, dict) or not (agree(rec.get("median"), np.median(col), 1e-6)
                                                 and agree(rec.get("max"), np.max(col), 1e-6)):
                mism.append(f"{key}: summary {rec}, logs median {np.median(col):.6f} max {np.max(col):.6f}")
            else:
                verified.append(key)
        inf = sess.get("inference_ms")
        if isinstance(inf, dict) and inf.get("calls") != int(called.sum()):
            mism.append(f"inference_ms.calls {inf.get('calls')} but {int(called.sum())} rows with a controller call")
        elif isinstance(inf, dict):
            verified.append("inference_ms.calls")
        add("summary_counters", "integrity", FAIL if mism else PASS, "; ".join(mism) or
            f"{len(verified)} summary counters agree with the logs", {"verified": verified, "mismatches": mism})
    else:
        add("summary_counters", "integrity", INDET, "cannot verify the summary counters (logs not aligned or no "
                                                     "session block)")

    if S is not None:
        m, probs = S.get("model") or {}, []
        if not m:
            probs.append("no model record")
        else:
            if m.get("sha256") != expected_npz_sha256:
                probs.append(f"model sha256 {m.get('sha256')!r} is not the frozen seed 2 export {expected_npz_sha256}")
            if m.get("verified") is not True:
                probs.append("model hash not marked verified by the runner")
            if m.get("source_checkpoint_sha256") != expected_checkpoint_sha256:
                probs.append(f"source checkpoint {m.get('source_checkpoint_sha256')!r} is not seed 2 "
                             f"({expected_checkpoint_sha256})")
        if CL is not None and CL.meta.get("controller") != CONTROLLER_NAME:
            probs.append(f"command_log controller {CL.meta.get('controller')!r}, expected {CONTROLLER_NAME!r}")
        add("model_identity", "integrity", FAIL if probs else PASS, "; ".join(probs) or
            f"frozen PPO v2 seed 2: npz {m.get('sha256', '')[:12]}..., checkpoint "
            f"{m.get('source_checkpoint_sha256', '')[:12]}..., hash verified by the runner")
    else:
        add("model_identity", "integrity", INDET, "run_summary.json not readable: the model is unknown")

    probs = []
    if ST is not None:
        if not str(ST.meta.get("omega_source", "")).startswith("ASSUMED 0"):
            probs.append(f"imu_stream omega_source {ST.meta.get('omega_source')!r}")
        if ST.meta.get("omega_assumed") is not True:
            probs.append("imu_stream omega_assumed is not true")
        om, ok = ST.si.get("omega"), ST.si.get("omega_ok")
        if om is None or ok is None:
            probs.append("imu_stream has no omega / omega_ok columns")
        else:
            used = ok == 1
            if np.any(used & ~(om == 0.0)):
                probs.append(f"{int(np.sum(used & ~(om == 0.0)))} rows use a wheel speed other than exactly 0")
    else:
        probs.append("imu_stream not loaded")
    if CL is not None and (CL.meta.get("omega_assumed") is not True
                           or not str(CL.meta.get("omega_source", "")).startswith("ASSUMED 0")):
        probs.append("command_log does not record the ASSUMED 0 wheel speed")
    if S is not None and not any("ASSUMED 0" in a for a in S.get("assumptions", [])):
        probs.append("run_summary assumptions do not state the ASSUMED 0 wheel speed")
    if S is not None and (S.get("mode_scope") or {}).get("wheel") != MODES["B"]["wheel"]:
        probs.append("run_summary mode_scope wheel is not the Mode B assumption")
    add("wheel_speed_assumed_0", "integrity", FAIL if probs else PASS, "; ".join(probs) or
        "wheel speed is labelled ASSUMED 0 rad/s everywhere and no other value was used; never a measurement")

    flags = {n: ds.meta.get("synthetic") for n, ds in (("imu_frame", F), ("imu_stream", ST), ("command_log", CL))
             if ds is not None}
    prov = (S or {}).get("provenance") if isinstance((S or {}).get("provenance"), dict) else None
    synthetic = any(v is not False for v in flags.values()) or bool(prov and prov.get("input_source") != "serial")
    if len(set(map(str, flags.values()))) > 1:
        add("synthetic_flags_agree", "integrity", FAIL, f"synthetic flags disagree: {flags}")
    if prov is not None:                                  # v1 runs: the recorded code path must agree everywhere
        probs = []
        src = prov.get("input_source")
        if src not in ("serial", "injected"):
            probs.append(f"input_source {src!r}")
        if prov.get("synthetic") is not (src != "serial"):
            probs.append(f"provenance synthetic {prov.get('synthetic')!r} with input_source {src!r}")
        for n, ds in (("imu_frame", F), ("imu_stream", ST), ("command_log", CL)):
            if ds is not None and (ds.meta.get("input_source") != src
                                   or ds.meta.get("synthetic") is not (src != "serial")):
                probs.append(f"{n} metadata disagrees with the recorded input source")
        if "NOT independent proof" not in str(prov.get("provenance_basis", "")):
            probs.append("provenance_basis does not state that it is not proof of hardware")
        add("provenance_consistent", "integrity", FAIL if probs else PASS, "; ".join(probs) or
            f"input source '{src}' recorded consistently in the summary and all three logs")

    # events
    if E is not None and S is not None:
        probs = []
        unknown = sorted({e["kind"] for e in E} - EVENT_KINDS)
        if unknown and "operator_reset" not in unknown:
            probs.append(f"unknown event kinds {unknown}")
        if not E or E[0]["kind"] != "start":
            probs.append("events.csv does not start with 'start'")
        if not E or E[-1]["kind"] != "end" or E[-1]["detail"] != status:
            probs.append(f"events.csv does not end with 'end' = {status!r}")
        if any(b["t"] < a["t"] - 1e-9 for a, b in zip(E, E[1:])):
            probs.append("event times go backwards")
        add("events_consistent", "integrity", FAIL if probs else PASS, "; ".join(probs) or
            f"{len(E)} events, start to end, in time order")
    else:
        add("events_consistent", "integrity", INDET, "events.csv or run_summary.json not readable")

    # ---------- B. safety
    if CL is not None and "actuated" in CL.si and len(CL["actuated"]):
        a = CL["actuated"]
        probs, unknown = [], []
        nz = int(np.sum(~(a == 0.0)))                     # a missing (NaN) value counts as not zero
        if nz:
            probs.append(f"{nz} rows with actuated not exactly 0")
        if CL.meta.get("motor_enabled") is not False:
            probs.append("command_log motor_enabled is not false")
        if S is None:
            unknown.append("run_summary.json not readable: the recorded motor output is unknown")
        elif not str(S.get("motor_output", "")).startswith("none"):
            probs.append(f"motor_output {S.get('motor_output')!r}")
        add("actuated_zero", "safety", FAIL if probs else INDET if unknown else PASS,
            "; ".join(probs + unknown) or f"actuated = 0 exactly in all {len(a)} rows; motor output: none")
    else:
        add("actuated_zero", "safety", INDET, "command_log, its actuated column or its rows are missing")

    if sent is not None:
        bad_clamp = int(np.sum(~(np.abs(sent) <= limit + EPS)))
        add("command_clamp", "safety", FAIL if bad_clamp else PASS,
            f"{bad_clamp} sent commands outside +-{limit} (or missing)" if bad_clamp else
            f"every sent command within +-{limit} (max |sent| {float(np.max(np.abs(sent))):.4f})")
        prev, bad_rate, bad_latched = 0.0, [], []
        bad_flag = int(np.sum(~np.isin(latched, (0.0, 1.0))))   # a latched value must be exactly 0 or 1
        for i in range(len(sent)):
            if latched[i] == 1:
                if sent[i] != 0.0:
                    bad_latched.append(i)
            elif not (abs(sent[i] - prev) <= rate + EPS):
                bad_rate.append(i)
            prev = sent[i]
        add("rate_limit", "safety", FAIL if bad_rate else PASS,
            f"{len(bad_rate)} steps change the sent command by more than {rate} (first rows {bad_rate[:5]})"
            if bad_rate else f"every unlatched step changes the sent command by at most {rate}")
        add("latched_rows_zero", "safety", FAIL if (bad_latched or bad_flag) else PASS,
            "; ".join([f"{len(bad_latched)} latched rows send a nonzero command (first {bad_latched[:5]})"] * bool(
                bad_latched) + [f"{bad_flag} rows whose latched value is not 0 or 1"] * bool(bad_flag))
            or "every latched row sends exactly 0")
        li = np.flatnonzero(latched == 1)
        first = int(li[0]) if li.size else None
        reopen = first is not None and bool(np.any(latched[first:] != 1))
        reset_ev = [e for e in (E or []) if e["kind"] == "operator_reset"]
        probs = []
        if reopen:
            probs.append(f"the latch clears after row {first} ({int(np.sum(latched[first:] != 1))} unlatched rows "
                         "follow)")
        if reset_ev:
            probs.append(f"{len(reset_ev)} successful reset events ('operator_reset')")
        if sess.get("resets", 0) != 0:
            probs.append(f"summary resets = {sess.get('resets')}")
        if probs:
            add("no_mid_run_reset", "safety", FAIL, "; ".join(probs))
        elif E is None or S is None:
            add("no_mid_run_reset", "safety", INDET, "the command log never clears a latch, but events.csv or "
                                                     "run_summary.json is not readable, so a reset cannot be ruled out")
        else:
            add("no_mid_run_reset", "safety", PASS, "the first latch is never cleared" if first is not None else
                "no latch occurred; nothing was reset")
        # any sign of a call counts here: the called flag OR logged controller inputs (they must agree anyway)
        any_call = called | theta_logged
        after = int(np.sum(any_call[first + 1:])) if first is not None else 0
        add("no_inference_after_latch", "safety", FAIL if after else PASS,
            f"{after} rows after the first latch (row {first}) show a controller call (called flag or logged "
            "inputs)" if after else
            "no controller call after the first latch" if first is not None else "no latch occurred")
        # latch and watchdog events against the logs (needs events.csv and run_summary.json)
        probs = [] if (E is not None and S is not None) else None
        lat_ev = [e for e in (E or []) if e["kind"] == "latch"]
        if probs is None:
            pass
        elif [(l["slot"], l["reason"]) for l in sess.get("latches", [])] != [(e["slot"], e["detail"]) for e in lat_ev]:
            probs.append("summary latches and latch events differ")
        if probs is not None and first is None and lat_ev:
            probs.append("a latch event exists but no command row is latched")
        if probs is not None and first is not None:
            if len(lat_ev) != 1:
                probs.append(f"{len(lat_ev)} latch events for one permanent latch")
            elif slots is not None and lat_ev[0]["slot"] != int(slots[first]):
                probs.append(f"latch event slot {lat_ev[0]['slot']} but the first latched row is slot "
                             f"{int(slots[first])}")
        wd = [e for e in (E or []) if e["kind"] == "watchdog"]
        if probs is not None and sess.get("watchdog_events") != len(wd):
            probs.append(f"summary watchdog_events {sess.get('watchdog_events')}, {len(wd)} watchdog events")
        ms_ev = [e for e in (E or []) if e["kind"] == "missed_slots"]
        if probs is not None and slots is not None and "skipped" in F.si:
            skipped = F["skipped"][run_mask]
            # each missed_slots event (at the slot where it was found) is followed by a row `N` slots later whose
            # skipped = N; only a skip at the very end of the run has no following row
            rows_skip = [(int(slots[i]), int(skipped[i])) for i in np.flatnonzero(skipped > 0)]
            ev_skip = [(e["slot"] + int(e["detail"].split(" ")[0]), int(e["detail"].split(" ")[0])) for e in ms_ev]
            extra = len(ev_skip) - len(rows_skip)
            if ev_skip[:len(rows_skip)] != rows_skip or extra not in (0, 1):
                probs.append(f"missed-slot events {ev_skip} do not match the skipped rows {rows_skip}")
        for e in (wd if probs is not None else []):       # the watchdog fires on a missed-slot event at that slot
            if not any(m["slot"] == e["slot"] for m in ms_ev):
                probs.append(f"watchdog event at slot {e['slot']} has no missed-slot event")
        if probs is None:
            add("latch_watchdog_events_match", "safety", INDET, "events.csv or run_summary.json is not readable")
        else:
            if wd and first is None:
                probs.append("a watchdog event but no latched command row")
            add("latch_watchdog_events_match", "safety", FAIL if probs else PASS, "; ".join(probs) or
                f"{len(lat_ev)} latch, {len(wd)} watchdog and {len(ms_ev)} missed-slot events match the logs")
        ref = [e for e in (E or []) if e["kind"] == "operator_reset_refused"]
        probs = []
        if E is None or S is None:
            add("reset_refusals_logged", "safety", INDET, "events.csv or run_summary.json is not readable")
        elif "resets_refused" not in sess:
            add("reset_refusals_logged", "safety", INDET, "run_summary has no resets_refused counter (older runner)")
        else:
            if sess["resets_refused"] != len(ref):
                probs.append(f"summary resets_refused {sess['resets_refused']}, {len(ref)} refusal events")
            for e in ref:
                if not e["detail"].startswith("refused: mid-run resets are disabled (#89); "):
                    probs.append(f"refusal event without the policy text: {e['detail'][:60]!r}")
                if first is not None and "latch kept:" in e["detail"]:
                    later = CL["t"] > e["t"]
                    if np.any(latched[later] != 1):
                        probs.append(f"a refusal at t={e['t']:.3f} s is followed by unlatched rows")
            add("reset_refusals_logged", "safety", FAIL if probs else PASS, "; ".join(probs) or
                f"{len(ref)} reset request(s), each refused and logged; no refusal cleared a latch")
    else:
        for cid in ("command_clamp", "rate_limit", "latched_rows_zero", "no_mid_run_reset", "no_inference_after_latch",
                    "latch_watchdog_events_match", "reset_refusals_logged"):
            add(cid, "safety", INDET, "cannot check: command_log is missing, empty or lacks its columns")

    # ---------- unexpected faults (the #89 proposal: any other latch reason is reported before another run)
    faults = []
    if S is not None:
        for l in sess.get("latches", []):
            if not l["reason"].startswith(EXPECTED_LATCH):
                faults.append(f"latch: {l['reason']}")
        if status not in GOOD_STATUS:
            faults.append(f"status {status!r}" + (f": {S.get('error')}" if S.get("error") else ""))
        if sess.get("notify_failures"):
            faults.append(f"{sess['notify_failures']} terminal notification failures")
    if F is not None and run_mask is not None and "acq_ok" in F.si:
        nf = int(np.sum(F["acq_ok"][run_mask] != 1))
        if nf:
            faults.append(f"{nf} failed reads")
    if sess.get("missed_slots"):
        faults.append(f"{sess['missed_slots']} missed slots")
    if sess.get("watchdog_events"):
        faults.append(f"{sess['watchdog_events']} watchdog events")
    if S is None:
        add("unexpected_faults", "faults", INDET, "run_summary.json not readable")
    else:
        add("unexpected_faults", "faults", FAIL if faults else PASS, "; ".join(faults) or
            f"no unexpected fault (every latch is '{EXPECTED_LATCH}', status {status!r})", {"faults": faults})

    # ---------- C. timing
    timing = {"period_ms": 1e3 * period}
    if S is not None and sess:
        planned, run_n, missed = sess.get("slots_planned"), sess.get("slots_run"), sess.get("missed_slots")
        timing.update(slots_planned=planned, slots_run=run_n, missed_slots=missed,
                      watchdog_events=sess.get("watchdog_events"))
        if None in (planned, run_n, missed):
            add("slot_accounting", "timing", INDET, "slot counters missing from run_summary.json")
        else:
            short = status == "completed" and run_n + missed < planned
            add("slot_accounting", "timing", FAIL if (missed or short) else PASS,
                f"planned {planned}, run {run_n}, missed {missed}" + ("; a completed run is short of the plan"
                                                                       if short else ""))
    else:
        add("slot_accounting", "timing", INDET, "no session block in run_summary.json")
    if F is not None and run_mask is not None and "read" in F.si:
        acq = _stats(F["read"][run_mask] * 1e3)
        late = _stats(F["late"][run_mask] * 1e3) if "late" in F.si else None
        nf = int(np.sum(F["acq_ok"][run_mask] != 1)) if "acq_ok" in F.si else None
        timing.update(acquisition_ms=acq, slot_start_late_ms=late, failed_reads=nf)
        add("acquisition_latency", "timing", PASS if acq else INDET,
            (f"UART read (t_end - t_start): median {acq['median']:.2f}, p95 {acq['p95']:.2f}, p99 {acq['p99']:.2f}, "
             f"max {acq['max']:.2f} ms over {acq['n']} reads") if acq else "no read times", {"ms": acq})
        add("failed_reads", "timing", FAIL if nf else (PASS if nf == 0 else INDET),
            f"{nf} failed reads in the run phase" if nf is not None else "acq_ok column missing")
    else:
        add("acquisition_latency", "timing", INDET, "imu_frame read times not available")
        add("failed_reads", "timing", INDET, "imu_frame not available")
    inf = sess.get("inference_ms") if sess else None
    timing["inference_ms"] = inf
    timing["inference_percentiles"] = "NOT LOGGED (command_log v0: only the median and maximum are recorded)"
    per_call = per_slot = None
    if CL is not None and called is not None and "infer" in CL.si:
        col = CL["infer"] * 1e3
        probs = []
        bad_called = int(np.sum(called & ~(np.isfinite(col) & (col >= 0))))
        stray = int(np.sum(~called & np.isfinite(col)))
        if bad_called:
            probs.append(f"{bad_called} controller calls without a valid measured duration")
        if stray:
            probs.append(f"{stray} rows with a duration but no controller call")
        per_call = _stats(col[called]) if called.any() else None
        if per_call:
            if not isinstance(inf, dict):
                probs.append("run_summary has no inference_ms block")
            else:
                for key in ("median", "max", "p95", "p99"):
                    if not (isinstance(inf.get(key), (int, float)) and abs(inf[key] - per_call[key]) <= 1e-6):
                        probs.append(f"inference_ms.{key}: summary {inf.get(key)!r}, per-call log {per_call[key]:.6f}")
                if inf.get("calls") != per_call["n"]:
                    probs.append(f"inference_ms.calls {inf.get('calls')!r}, {per_call['n']} timed calls")
        elif isinstance(inf, dict) and inf.get("calls"):
            probs.append(f"summary reports {inf.get('calls')} timed calls but none is logged")
        add("per_call_timing", "integrity", FAIL if probs else PASS, "; ".join(probs) or
            (f"{per_call['n']} per-call durations logged, consistent with the calls and the summary" if per_call
             else "no controller call, and no duration logged"))
        timing["inference_per_call_ms"] = per_call
        timing["inference_percentiles"] = "from the per-call log" if per_call else "no call"
    if aligned and "t_cmd" in CL.si and "t_sched" in F.si:
        tc, tsch, te = CL["t_cmd"], F["t_sched"][run_mask], F["t_end"][run_mask]
        probs = []
        if not np.all(np.isfinite(tc)):
            probs.append(f"{int(np.sum(~np.isfinite(tc)))} rows without a decision time")
        else:
            if np.any(tc < te - 1e-9):
                probs.append(f"{int(np.sum(tc < te - 1e-9))} commands decided before their data was available")
            if np.any(np.diff(tc) < 0):
                probs.append("decision times go backwards")
        add("decision_time", "integrity", FAIL if probs else PASS, "; ".join(probs) or
            "every row has a decision time after its data became available, in time order")
        if not probs:
            per_slot = _stats((tc - tsch) * 1e3)
            timing["decision_after_slot_start_ms"] = per_slot
            rec = sess.get("decision_ms") if sess else None
            if isinstance(rec, dict) and not (abs(rec.get("max", math.nan) - per_slot["max"]) <= 1e-6
                                              and abs(rec.get("median", math.nan) - per_slot["median"]) <= 1e-6):
                add("decision_summary", "integrity", FAIL, f"summary decision_ms {rec} disagrees with the log")
    has_infer = CL is not None and "infer" in CL.si      # v1 log
    if per_call:
        add("inference_latency", "timing", PASS,
            f"numpy PPO forward pass, measured per call: median {per_call['median']:.3f}, p95 {per_call['p95']:.3f}, "
            f"p99 {per_call['p99']:.3f}, max {per_call['max']:.3f} ms over {per_call['n']} calls", {"ms": per_call})
    elif has_infer:
        add("inference_latency", "timing", INDET, "no controller call: no inference to time")
    if per_slot:
        loop_ok = sess.get("missed_slots") == 0 and sess.get("watchdog_events") == 0
        over = int(np.sum((CL["t_cmd"] - F["t_sched"][run_mask]) * 1e3 >= 1e3 * period))
        if loop_ok and not over:
            add("period_budget", "timing", PASS, f"measured per slot: the command was decided at most "
                                                 f"{per_slot['max']:.2f} ms after the slot start (median "
                                                 f"{per_slot['median']:.2f}, p99 {per_slot['p99']:.2f}) < "
                                                 f"{1e3 * period:.0f} ms, and no slot was missed")
        else:
            add("period_budget", "timing", FAIL, f"{over} slots decided {1e3 * period:.0f} ms or more after the "
                                                 "slot start" + ("" if loop_ok else "; the loop missed slots or the "
                                                                                    "watchdog fired"))
    elif has_infer:
        add("period_budget", "timing", INDET, "no usable decision times: the 10 ms budget is not measured")
    elif not isinstance(inf, dict) or inf.get("calls", 0) == 0:
        add("inference_latency", "timing", INDET, "no PPO inference timing recorded (no controller call)")
        add("period_budget", "timing", INDET, "cannot bound acquisition + inference without inference timing")
    else:
        add("inference_latency", "timing", PASS, f"numpy PPO forward pass: median {inf['median']:.3f} ms, max "
                                                 f"{inf['max']:.3f} ms over {inf['calls']} calls (percentiles not "
                                                 f"logged)", {"ms": inf})
        acq = timing.get("acquisition_ms")
        if not acq:
            add("period_budget", "timing", INDET, "acquisition times missing")
        else:
            bound = acq["max"] + inf["max"]
            timing["worst_case_acquisition_plus_inference_ms"] = bound
            loop_ok = sess.get("missed_slots") == 0 and sess.get("watchdog_events") == 0
            if bound < 1e3 * period and loop_ok:
                add("period_budget", "timing", PASS, f"worst-case bound max read + max inference = {bound:.2f} ms < "
                                                     f"{1e3 * period:.0f} ms, and no slot was missed")
            elif not loop_ok:
                add("period_budget", "timing", FAIL, f"the loop missed slots or the watchdog fired (bound "
                                                     f"{bound:.2f} ms)")
            else:
                add("period_budget", "timing", INDET, f"worst-case bound {bound:.2f} ms >= {1e3 * period:.0f} ms; "
                                                      "per-call times are not logged, so whether the worst read and "
                                                      "the worst inference coincided is unknown")

    # ---------- D. useful inference evidence
    useful = {"calls_before_first_latch": None, "useful_duration_s": None, "longest_uninterrupted_calls": None,
              "recording_completed": status in GOOD_STATUS if status else None}
    if aligned:
        li = np.flatnonzero(latched == 1)
        end = int(li[0]) if li.size else len(called)
        pre = called[:end]
        n_pre = int(pre.sum())
        longest = run = 0
        prev_slot = None
        for i in np.flatnonzero(pre):
            run = run + 1 if (prev_slot is not None and slots is not None and slots[i] == prev_slot + 1) else 1
            longest, prev_slot = max(longest, run), (slots[i] if slots is not None else None)
        useful.update(calls_before_first_latch=n_pre, useful_duration_s=n_pre * period,
                      longest_uninterrupted_calls=longest, first_latch_row=None if end == len(called) else end)
        add("useful_inference", "inference", PASS if n_pre else INDET,
            f"{n_pre} PPO calls before the first latch ({n_pre * period:.2f} s; longest uninterrupted stretch "
            f"{longest} calls)" if n_pre else "no PPO call before the first latch", useful)
    else:
        add("useful_inference", "inference", INDET, "cannot count calls: the logs are missing or do not line up")
    add("recording_complete", "inference", PASS if status in GOOD_STATUS else (FAIL if status else INDET),
        f"status {status!r}: the recording itself " + ("finished normally" if status in GOOD_STATUS else
                                                      "did not finish normally") +
        " (this alone says nothing about the inference evaluation)")

    # provenance: informational, never a pass (the files cannot prove where they were recorded)
    plat = ((S or {}).get("software") or {}).get("platform") or ""
    model = (prov or {}).get("device_model") or ""
    looks_pi = any(s in (plat + " " + model).lower() for s in ("rpi", "raspi", "raspberry pi"))
    if synthetic:
        why = ("input injected by the caller (mock, test or replay): SYNTHETIC, not a Raspberry Pi result"
               if prov and prov.get("input_source") == "injected" else "files marked SYNTHETIC: not a Raspberry Pi "
                                                                       "result")
    elif prov:
        why = (f"software-reported serial code path ({prov.get('serial_device')}), device model "
               f"{model or 'unknown'!r}, "
               f"platform {plat!r}: " + ("consistent with a Raspberry Pi run" if looks_pi else "does NOT look like a "
                                         "Raspberry Pi") + "; not independent proof of hardware")
    else:
        why = (f"older run without a provenance record; platform {plat!r} " +
               ("looks like a Raspberry Pi kernel (not proof of a real run)" if looks_pi else
                "does NOT look like a Raspberry Pi: treat as offline or synthetic evidence"))
    add("provenance", "info", INDET, why, {"platform": plat, "synthetic_flags": flags, "recorded": prov})

    after = _hashes(run_dir)
    unchanged = before == after
    add("inputs_unchanged", "integrity", PASS if unchanged else FAIL,
        f"{len(before)} input files hashed before and after: unchanged" if unchanged else
        "THE RUN FOLDER CHANGED DURING THE ANALYSIS")
    result = {"run": str(run_dir), "synthetic": synthetic, "synthetic_flags": flags,
              "label": (S or {}).get("run"), "platform": ((S or {}).get("software") or {}).get("platform"),
              "status": status, "checks": [asdict(c) for c in checks], "timing": timing, "useful": useful,
              "input_sha256": before}
    result["verdict"] = run_verdict(result)
    return result


# ---------------------------------------------------------------- verdicts
def _by(result, cat, status):
    return [c["id"] for c in result["checks"] if c["category"] == cat and c["status"] == status]


def run_verdict(r) -> dict:
    """SAFETY FAILURE > EVIDENCE INVALID / MISSING > NOT A VALID SESSION (faults) > VALID SESSION.
    A completed status never decides the verdict on its own."""
    if _by(r, "safety", FAIL):
        v, why = "SAFETY FAILURE", _by(r, "safety", FAIL)
    elif _by(r, "integrity", FAIL) or _by(r, "integrity", INDET) or _by(r, "safety", INDET):
        v, why = "EVIDENCE INVALID OR MISSING", (_by(r, "integrity", FAIL) + _by(r, "integrity", INDET)
                                                + _by(r, "safety", INDET))
    elif _by(r, "faults", FAIL) or _by(r, "timing", FAIL) or _by(r, "faults", INDET) or \
            _by(r, "inference", FAIL):
        v, why = "NOT A VALID SESSION (unexpected faults: report before another run)", (
            _by(r, "faults", FAIL) + _by(r, "timing", FAIL) + _by(r, "inference", FAIL))
    else:
        v, why = "VALID SESSION", []
    calls = r["useful"]["calls_before_first_latch"] if v == "VALID SESSION" else 0
    return {"verdict": v, "because": why, "counted_calls": calls or 0,
            "indeterminate": [c["id"] for c in r["checks"] if c["status"] == INDET]}


def aggregate(results: list, target: int = PROVISIONAL_TARGET_CALLS) -> dict:
    """Sum the useful PPO calls of up to three runs. Only VALID SESSION runs count, and the same evidence is never
    counted twice. A safety failure in any run makes the whole assessment a safety failure. The target counts as met
    only if every counted run also confirms the 10 ms timing bound (the #89 proposal includes it)."""
    if not 1 <= len(results) <= MAX_RUNS:
        raise ValueError(f"give 1 to {MAX_RUNS} runs (got {len(results)})")
    seen = {}
    for r in results:                                 # identical recorded frames = the same run under another name
        h = (r.get("input_sha256") or {}).get("imu_frame.csv")
        if h is not None and h in seen:
            raise ValueError(f"the same evidence was given twice ({seen[h]} and {r['run']})")
        if h is not None:
            seen[h] = r["run"]
    verdicts = [r["verdict"]["verdict"] for r in results]
    total = sum(r["verdict"]["counted_calls"] for r in results)
    duration = sum(r["verdict"]["counted_calls"] * r["timing"]["period_ms"] / 1e3 for r in results)
    unconfirmed = [r["run"] for r in results if r["verdict"]["counted_calls"]
                   and next((c["status"] for c in r["checks"] if c["id"] == "period_budget"), INDET) != PASS]
    if "SAFETY FAILURE" in verdicts:
        overall = "SAFETY FAILURE"
    elif any(v.startswith("EVIDENCE") for v in verdicts):
        overall = "EVIDENCE INVALID OR MISSING"
    elif total >= target and unconfirmed:
        overall = "INDETERMINATE: CALL TARGET REACHED BUT THE 10 MS TIMING BOUND IS NOT CONFIRMED"
    elif total >= target:
        overall = "PROVISIONAL TARGET MET (NOT TEAM-APPROVED)"
    elif any(v.startswith("NOT A VALID") for v in verdicts):
        overall = "INSUFFICIENT VALID INFERENCE DATA (some runs had unexpected faults)"
    else:
        overall = "INSUFFICIENT INFERENCE DATA"
    synthetic = any(r["synthetic"] for r in results)
    if synthetic:
        overall += " - SYNTHETIC EVIDENCE, NOT A RASPBERRY PI RESULT"
    return {"runs": len(results), "counted_calls": total, "counted_duration_s": duration,
            "target_calls": target, "target_status": TARGET_LABEL, "overall": overall, "synthetic": synthetic,
            "timing_unconfirmed_runs": unconfirmed}


def _error_result(run_dir: Path, exc: Exception) -> dict:
    """An analysis that could not finish is invalid evidence, never a pass."""
    r = {"run": str(run_dir), "synthetic": False, "synthetic_flags": {}, "label": None, "platform": None,
         "status": None, "timing": {"period_ms": 10.0}, "useful": {"calls_before_first_latch": None,
                                                                   "useful_duration_s": None,
                                                                   "recording_completed": None},
         "input_sha256": None,
         "checks": [asdict(Check("analysis_error", "integrity", FAIL,
                                 f"the analysis could not finish: {type(exc).__name__}: {exc}"))]}
    r["verdict"] = run_verdict(r)
    return r


def analyze(run_dirs, cfg, **kw) -> dict:
    dirs = [Path(d).resolve() for d in run_dirs]
    if len(set(dirs)) != len(dirs):
        raise ValueError("the same run folder was given twice")
    runs = []
    for d in dirs:
        try:
            runs.append(analyze_run(d, cfg, **kw))
        except Exception as exc:                      # noqa: BLE001 - malformed evidence must not crash the report
            runs.append(_error_result(d, exc))
    return {"tool": "hwprep mode_b_evidence (read-only)", "runs": runs, "aggregate": aggregate(runs),
            "limitations": list(LIMITATIONS)}


# ---------------------------------------------------------------- terminal report
def format_report(res: dict) -> str:
    L = []
    agg = res["aggregate"]
    if agg["synthetic"]:
        L.append("*** SYNTHETIC EVIDENCE: generated offline for software tests; NOT a Raspberry Pi result ***")
    L.append("MODE B EVIDENCE ANALYSIS (read-only; motor-disconnected runs only; validates nothing about powered "
             "operation)")
    L.append("Session criteria and target: the #89 PROPOSAL, not team-approved requirements")
    for r in res["runs"]:
        L.append("")
        L.append(f"Run: {r['run']}")
        L.append(f"  label: {r['label']} | status: {r['status']} | platform: {r['platform']}"
                 + (" | SYNTHETIC" if r["synthetic"] else ""))
        for cat in CATEGORIES:
            group = [c for c in r["checks"] if c["category"] == cat]
            if group:
                L.append(f"  [{cat}]")
                L.extend(f"    {c['status']:<13} {c['id']}: {c['detail']}" for c in group)
        u = r["useful"]
        L.append(f"  Useful inference: {u['calls_before_first_latch']} PPO calls before the first latch "
                 f"({u['useful_duration_s']} s); recording completed: {u['recording_completed']}")
        L.append(f"  RUN VERDICT: {r['verdict']['verdict']}" +
                 (f" ({', '.join(r['verdict']['because'])})" if r["verdict"]["because"] else ""))
        if r["verdict"]["indeterminate"]:
            L.append(f"  Not determined from this evidence: {', '.join(r['verdict']['indeterminate'])}")
    L.append("")
    L.append(f"AGGREGATE over {agg['runs']} run(s): {agg['counted_calls']} counted PPO calls "
             f"({agg['counted_duration_s']:.2f} s) from valid sessions")
    L.append(f"  Target: {agg['target_calls']} calls (10 s) - {agg['target_status']}")
    L.append(f"  OVERALL: {agg['overall']}")
    L.append("")
    L.append("Limitations:")
    L.extend(f"  - {x}" for x in res["limitations"])
    return "\n".join(L)


def exit_code(res: dict) -> int:
    o = res["aggregate"]["overall"]
    return (1 if o.startswith("SAFETY FAILURE") else 2 if o.startswith("EVIDENCE") else
            0 if o.startswith("PROVISIONAL TARGET MET") else 3)
