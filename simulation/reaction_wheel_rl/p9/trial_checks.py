"""Success-criteria checks for the P9 hold and trial files written by p9/pi/p9_trials.py (and p9_learn.py trials).

#82  At 0, +5 and -5 deg, the mean of at least 10 controller-logged readings per position is within 1 deg of the
     reference.                                                                            -> check_82(holds)
#84  Both lean directions produce the expected corrective response with the motor disabled; the expected
     directions were documented before testing (#84 comment of 2026-12-12: positive lean -> positive command,
     negative lean -> negative command, before the motor sign).                            -> check_84(holds)
#86  (revised 2026-12-13) At least 10 motor runs covering both directions, logged at 100 Hz or faster (PWM command,
     lean and gyro rate) in a format the calibration loads; powered runs only after the #89 confirmation.
                                                                                           -> check_86(trials, ...)
#90  At least five controlled trials of a classical controller; balancing duration and tilt performance reported.
#91  At least five controlled trials of PPO under approved safety conditions; balancing performance recorded.
#92  Per controller, how many trials kept |lean| <= 5 deg for >= 5 continuous s (hwprep.balance, unchanged).
                                                                                           -> report_90_91_92(...)
Only HARDWARE evidence counts. A trial is eligible for #86/#90/#91/#92 only if ALL of these hold (each failure is
listed as a reason; nothing is silently dropped):
- the CSV and its .json both exist, the CSV is readable with at least 2 samples, its sha256 is recorded and matches,
  and no other file in the input has the same content (duplicates count once);
- io = "hardware", the device is a Raspberry Pi, and the Pi clock was NTP-synchronised;
- it started (time zone aware) at or after the timestamp of the team's #89 confirmation, given by the caller as an ISO
  8601 time with time zone plus the link to it (a date alone cannot order trials made earlier the same day);
- the approval file it recorded is supplied to the checker, has the recorded sha256, is dated the trial's local date,
  allows powered trials, is not a simulation approval, and its limits cover the trial's limits;
- the operator authorisation is exactly "GO <this trial's number>";
- the Pi scripts that ran have the sha256 of the reviewed versions in this repository (p9/pi).
Trials that ended in a technical stop (sensor error, overrun, non-finite reading, software error) are listed and
count as motor runs for #86, but not as controller outcomes for #90/#91/#92. Synthetic files can test these checks but
never satisfy them. These checks make tampering and mistakes evident; they cannot prove where a file came from.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import math
import re
import tomllib
from pathlib import Path

import numpy as np

from . import logs as L
from . import PI_DIR

NOMINAL_82 = (0.0, 5.0, -5.0)
TOL_82_DEG = 1.0
MIN_READINGS_82 = 10
ASSIGN_82_DEG = 1.5            # a hold belongs to a nominal position if its reference is within this of it
MIN_LEAN_84_DEG = 2.0          # holds with |reference| >= this test the correction direction
SIGN_SHARE_84 = 0.9            # share of the hold's samples whose command has the expected sign
DIRECTIONS_DEFINED_84 = _dt.date(2026, 12, 12)   # #84 comment defining the expected directions
MIN_RUNS_86 = 10
RATE_TOLERANCE = 0.02          # as hwprep.acceptance: 100 Hz if the median period is at most 2 % above 10 ms
MOVING_CMD = 0.1               # as hwprep.acceptance: |command| above this drives the wheel in that direction
MIN_TRIALS_90_91 = 5


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REVIEWED_SCRIPTS = ("p9_trials.py", "p9_core.py", "p9_learn.py")
TECHNICAL_ENDS = ("imu_error", "imu_stale", "overrun", "nonfinite", "error")
TRIAL_NAME = re.compile(r"^trial_\d{5}$")
HOLD_NAME = re.compile(r"^holds_\d{5}$")


def parse_confirmation(s) -> _dt.datetime:
    """The #89 confirmation time: ISO 8601 WITH a time zone (e.g. the GitHub comment time 2026-12-22T10:15:00Z)."""
    try:
        t = _dt.datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except ValueError:
        t = None
    if t is None or t.tzinfo is None or len(str(s).strip()) <= 10:
        raise ValueError(f"#89 confirmation {s!r}: give the exact time with a time zone, e.g. 2026-12-22T10:15:00Z "
                         "(the GitHub comment time); a date alone cannot order trials made earlier the same day")
    return t


def _aware(s) -> _dt.datetime | None:
    try:
        t = _dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo is not None else None


def _date(s) -> _dt.date | None:
    try:
        return _dt.datetime.fromisoformat(str(s)).date()
    except (TypeError, ValueError):
        try:
            return _dt.date.fromisoformat(str(s)[:10])
        except (TypeError, ValueError):
            return None


# ------------------------------------------------------------------------------------------------------------- holds
def _read_json(path):
    try:
        return json.loads(Path(path).read_text()), None
    except (OSError, ValueError) as e:
        return {}, f"unreadable .json ({type(e).__name__})"


def load_holds(directory) -> list:
    out, seen = [], {}
    d = Path(directory)
    csvs = {p.stem for p in d.glob("holds_*.csv")}
    for js in sorted(d.glob("holds_*.json")):
        if js.stem not in csvs and HOLD_NAME.match(js.stem):
            out.append({"file": js.stem + ".csv", "meta": {}, "provenance": L.UNLABELLED, "n": 0, "ref_deg": math.nan,
                        "mean_theta_deg": math.nan, "std_theta_deg": math.nan, "command": np.zeros(0),
                        "theta": np.zeros(0), "date": None, "problems": ["the .csv is missing (only its .json exists)"]})
    for p in sorted(d.glob("holds_*.csv")):
        if not HOLD_NAME.match(p.stem):
            continue                                  # copies such as "holds_00001 copy.csv" are not hold files
        js = p.with_suffix(".json")
        problems = []
        meta, err = _read_json(js) if js.exists() else ({}, None)
        if err:
            problems.append(err)
        try:
            with open(p, newline="") as fh:
                rows = list(csv.DictReader(fh))
            th = np.array([float(r["theta_deg"]) for r in rows]) if rows else np.zeros(0)
            cmd = np.array([float(r["command"]) for r in rows]) if rows else np.zeros(0)
            sent = np.array([float(r["sent"]) for r in rows]) if rows else np.zeros(0)
            ref_csv = float(rows[0]["ref_deg"]) if rows else math.nan
        except (OSError, KeyError, TypeError, ValueError) as e:
            problems.append(f"unreadable CSV ({type(e).__name__}: {e})")
            rows, th, cmd, sent, ref_csv = [], np.zeros(0), np.zeros(0), np.zeros(0), math.nan
        sha = _sha(p)
        if sha in seen:
            problems.append(f"duplicate of {seen[sha]}")
        seen.setdefault(sha, p.name)
        if not js.exists():
            problems.append("no .json metadata")
        elif meta.get("csv_sha256") != sha:
            problems.append("csv_sha256 missing or does not match the file")
        if not rows:
            problems.append("no samples")
        prov = L.provenance(p)["class"]
        if np.any(sent != 0.0):
            problems.append("a sample has a non-zero sent command (holds must never drive)")
        out.append({"file": p.name, "meta": meta, "provenance": prov, "problems": problems, "n": int(th.size),
                    "ref_deg": float(meta.get("ref_deg", ref_csv)),
                    "mean_theta_deg": float(th.mean()) if th.size else math.nan,
                    "std_theta_deg": float(th.std()) if th.size else math.nan, "command": cmd, "theta": th,
                    "date": _date(meta.get("started"))})
    return out


def check_82(holds) -> dict:
    rows, by_pos = [], {p: [] for p in NOMINAL_82}
    for h in holds:
        pos = min(NOMINAL_82, key=lambda q: abs(h["ref_deg"] - q))
        assigned = abs(h["ref_deg"] - pos) <= ASSIGN_82_DEG
        err = h["mean_theta_deg"] - h["ref_deg"]
        ok = (assigned and h["n"] >= MIN_READINGS_82 and abs(err) <= TOL_82_DEG and not h["problems"]
              and h["provenance"] == L.HARDWARE and h["meta"].get("never_driven") is True)
        row = {"file": h["file"], "position": pos if assigned else None, "ref_deg": h["ref_deg"], "n": h["n"],
               "mean_theta_deg": h["mean_theta_deg"], "error_deg": err, "pass": bool(ok), "provenance": h["provenance"],
               "problems": h["problems"]}
        rows.append(row)
        if assigned:
            by_pos[pos].append(row)
    per_pos = {f"{p:+g}": {"holds": len(r), "all_pass": bool(r) and all(x["pass"] for x in r)} for p, r in by_pos.items()}
    met = all(v["all_pass"] for v in per_pos.values())
    return {"issue": "#82", "criterion": f"mean of >= {MIN_READINGS_82} readings within {TOL_82_DEG} deg of the "
            "reference at 0, +5 and -5 deg (every hold at a position must pass: no selection)", "holds": rows,
            "positions": per_pos, "met": met,
            "note": "reference = inclinometer reading minus the inclinometer reading at the zero pose; "
                    "controller reading = theta (lean minus the operator's zero) as logged"}


def check_84(holds) -> dict:
    rows, sides = [], {"+": [], "-": []}
    for h in holds:
        if abs(h["ref_deg"]) < MIN_LEAN_84_DEG:
            continue
        side = "+" if h["ref_deg"] > 0 else "-"
        lean_sign = np.sign(h["mean_theta_deg"])
        want = 1.0 if side == "+" else -1.0
        c = h["command"]
        share = float(np.mean(np.sign(c) == want)) if c.size else 0.0
        problems = list(h["problems"])
        if lean_sign != want:
            problems.append("logged lean has the opposite sign to the reference")
        if h["meta"].get("never_driven") is not True or h["meta"].get("motor_off_checked_every_sample") is not True:
            problems.append("hold metadata does not confirm the motor was disabled throughout")
        if h["date"] is None or h["date"] <= DIRECTIONS_DEFINED_84:
            problems.append(f"hold not dated after the directions were documented ({DIRECTIONS_DEFINED_84})")
        ok = share >= SIGN_SHARE_84 and not problems and h["provenance"] == L.HARDWARE
        row = {"file": h["file"], "side": side, "ref_deg": h["ref_deg"], "mean_theta_deg": h["mean_theta_deg"],
               "median_command": float(np.median(c)) if c.size else math.nan, "expected_sign_share": share,
               "motor_sign": h["meta"].get("sign"), "pass": bool(ok), "provenance": h["provenance"], "problems": problems}
        rows.append(row)
        sides[side].append(row)
    per = {s: {"holds": len(r), "all_pass": bool(r) and all(x["pass"] for x in r)} for s, r in sides.items()}
    return {"issue": "#84", "expected": "positive lean -> positive controller command; negative -> negative (before the "
            f"motor sign; documented {DIRECTIONS_DEFINED_84})", "holds": rows, "sides": per,
            "met": all(v["all_pass"] for v in per.values())}


# ------------------------------------------------------------------------------------------------------------ trials
def load_trials(directories) -> list:
    """trial_NNNNN.csv + .json from p9_trials.py (or p9_learn.py session trials). Every file is listed: unreadable,
    empty, orphaned (.json without .csv) and duplicated files carry problems instead of crashing or vanishing."""
    out, seen_dirs, seen_sha = [], set(), {}
    for d in directories:
        d = Path(d).resolve()
        if d in seen_dirs:
            continue                                   # the same folder given twice is read once
        seen_dirs.add(d)
        csvs = {p.stem for p in d.glob("trial_*.csv")}
        for js in sorted(d.glob("trial_*.json")):
            if TRIAL_NAME.match(js.stem) and js.stem not in csvs:
                meta, _ = _read_json(js)
                out.append({"file": str(d / (js.stem + ".csv")), "meta": meta, "log": None,
                            "problems": ["the .csv is missing (only its .json exists)"]})
        for p in sorted(d.glob("trial_*.csv")):
            if not TRIAL_NAME.match(p.stem):
                out.append({"file": str(p), "meta": {}, "log": None,
                            "problems": ["not a trial file name (trial_NNNNN.csv): a copy?"]})
                continue
            js = p.with_suffix(".json")
            meta, err = _read_json(js) if js.exists() else ({}, None)
            problems = [err] if err else []
            sha = _sha(p)
            if sha in seen_sha:
                problems.append(f"duplicate of {seen_sha[sha]} (same content)")
            seen_sha.setdefault(sha, str(p))
            try:
                lg = L.load(p)
            except (ValueError, IndexError) as e:
                out.append({"file": str(p), "meta": meta, "log": None, "problems": problems + [f"unreadable: {e}"]})
                continue
            lg.meta["provenance"] = L.provenance(p)
            out.append({"file": str(p), "meta": meta, "log": lg, "problems": problems + list(lg.issues)})
    return out


def load_approvals(paths) -> dict:
    """Approval files given to the checker, keyed by sha256. Parsed on the laptop: no 'dated today' check here (the trial's
    own date is compared instead)."""
    out = {}
    for p in paths or []:
        p = Path(p)
        rec = {"file": str(p), "problems": []}
        try:
            with open(p, "rb") as fh:
                doc = tomllib.load(fh)
            a = doc.get("approval", {})                       # exactly as p9_learn.load_approval reads it
        except (OSError, tomllib.TOMLDecodeError) as e:
            rec["problems"].append(f"unreadable approval file ({type(e).__name__})")
            a = {}
        rec.update(date=str(a.get("date", "")), powered_trials=a.get("powered_trials") is True,
                   simulation=a.get("simulation") is True, max_duty=a.get("max_duty"), cutoff_deg=a.get("cutoff_deg"))
        out[_sha(p)] = rec
    return out


def reviewed_scripts() -> dict:
    return {f: _sha(PI_DIR / f) for f in REVIEWED_SCRIPTS}


def controller_label(meta) -> str:
    c = meta.get("controller")
    if isinstance(c, dict):
        return c.get("label", c.get("kind", "unknown"))
    if meta.get("kind") in ("learn", "eval"):            # p9_learn.py session trial
        return f"ppo_session_v{int(meta.get('version', -1)):04d}" + ("_learning" if meta["kind"] == "learn" else "")
    return "unknown"


def technical_stop(meta) -> bool:
    return str(meta.get("end", "")).startswith(TECHNICAL_ENDS)


def eligibility(tr, confirmed_89: _dt.datetime | None, approvals: dict | None = None) -> list:
    """Reasons a trial does NOT count as approved hardware evidence (empty list = eligible)."""
    m, why = tr["meta"], [x for x in tr["problems"] if x]
    if tr["log"] is None:
        return why or ["unreadable"]
    if not m:
        why.append("no .json metadata")
    if m.get("io") != "hardware":
        why.append(f"io = {m.get('io')!r}, not hardware")
    if not m.get("csv_sha256"):
        why.append("no csv_sha256 recorded: the file cannot be checked")
    elif m["csv_sha256"] != tr["log"].sha256:
        why.append("csv_sha256 does not match the file")
    if tr["log"].t.size < 2 or not int(m.get("steps", 0) or 0) > 0:
        why.append("no control steps recorded")
    if not str((m.get("device") or {}).get("model") or "").startswith("Raspberry Pi"):
        why.append("not recorded on a Raspberry Pi (device model missing)")
    if (m.get("clock") or {}).get("ntp_synchronized") is not True:
        why.append("Pi clock not recorded as synchronised: the trial time cannot be trusted")
    started = _aware(m.get("started"))
    if confirmed_89 is None:
        why.append("no #89 confirmation time given")
    elif started is None:
        why.append(f"start time {m.get('started')!r} has no time zone")
    elif started < confirmed_89:
        why.append(f"started {m.get('started')} is before the #89 confirmation ({confirmed_89.isoformat()})")
    ap = m.get("approval")
    if not isinstance(ap, dict) or not ap.get("sha256") or ap.get("simulation"):
        why.append("no real safety approval file recorded in the trial metadata")
    else:
        if ap.get("powered_trials") is not True:
            why.append("the recorded approval does not allow powered trials")
        f = (approvals or {}).get(ap["sha256"])
        if f is None:
            why.append("the approval file it recorded was not supplied to the checker (or differs from it)")
        else:
            if f["problems"]:
                why += f["problems"]
            if f["date"] != str(m.get("local_date")):
                why.append(f"approval dated {f['date']} but the trial ran on {m.get('local_date')}")
            if not f["powered_trials"] or f["simulation"]:
                why.append("the approval file does not allow powered hardware trials")
            try:
                if float(m.get("max_duty")) > float(f["max_duty"]) or float(m.get("cutoff_deg")) > float(f["cutoff_deg"]):
                    why.append("trial limits exceed the approval")
            except (TypeError, ValueError):
                why.append("trial or approval limits missing")
    if str(m.get("authorization", "")).strip() != f"GO {m.get('trial')}":
        why.append(f"authorisation {m.get('authorization')!r} is not 'GO {m.get('trial')}'")
    ran = m.get("scripts_sha256") or {}
    bad = [f for f, h in reviewed_scripts().items() if ran.get(f) != h]
    if bad:
        why.append("Pi script(s) differ from the reviewed versions in this repository: " + ", ".join(bad))
    if L.UNLABELLED == (tr["log"].meta.get("provenance") or {}).get("class"):
        why.append("provenance unclear (sidecar missing or does not match)")
    return why


def _require_ref(confirmed_89, ref):
    if confirmed_89 is not None and not str(ref or "").strip():
        raise ValueError("a #89 confirmation time needs the reference (link) to the team's confirmation")
    if confirmed_89 is not None and (not isinstance(confirmed_89, _dt.datetime) or confirmed_89.tzinfo is None):
        raise ValueError("the #89 confirmation must be a time zone aware datetime (see parse_confirmation)")


def check_86(trials, confirmed_89=None, confirmed_89_ref="", approvals=None) -> dict:
    _require_ref(confirmed_89, confirmed_89_ref)
    rows, elig = [], []
    for tr in trials:
        why = eligibility(tr, confirmed_89, approvals)
        lg = tr["log"]
        row = {"file": tr["file"], "eligible": not why, "why_not": why, "end": tr["meta"].get("end")}
        if lg is not None and lg.t.size > 1:
            dt = float(np.median(np.diff(lg.t)))
            u = lg.u
            row.update(rate_hz=1.0 / dt if dt > 0 else math.nan, samples=int(lg.t.size),
                       positive=bool(np.any(u > MOVING_CMD)), negative=bool(np.any(u < -MOVING_CMD)),
                       gyro_rate=tr["meta"].get("io") == "hardware" and lg.fmt == "learn_trial",
                       loadable=not lg.issues)
        rows.append(row)
        if not why:
            elig.append(row)
    slow = [r["file"] for r in elig if not r.get("rate_hz", 0) >= 100.0 / (1 + RATE_TOLERANCE)]
    nogyro = [r["file"] for r in elig if not r.get("gyro_rate")]
    bad = [r["file"] for r in elig if not r.get("loadable")]
    pos = sum(r.get("positive", False) for r in elig)
    neg = sum(r.get("negative", False) for r in elig)
    crit = {"at_least_10_runs": {"met": len(elig) >= MIN_RUNS_86, "detail": f"{len(elig)} eligible hardware runs (need {MIN_RUNS_86})"},
            "both_directions": {"met": pos > 0 and neg > 0, "detail": f"{pos} runs command forward, {neg} backward (|duty| > {MOVING_CMD})"},
            "sampled_100_hz": {"met": bool(elig) and not slow, "detail": "every eligible run at 100 Hz or faster" + (f"; too slow: {slow}" if slow else "")},
            "gyro_rate_logged": {"met": bool(elig) and not nogyro, "detail": "theta_dot from the BNO055 gyro (HardwareIO)" + (f"; missing: {nogyro}" if nogyro else "")},
            "loadable_by_calibration": {"met": bool(elig) and not bad, "detail": "p9/logs.py loads every run without issues" + (f"; issues: {bad}" if bad else "")}}
    return {"issue": "#86 (revised 2026-12-13)", "runs": rows, "criteria": crit, "data_criteria_met": all(c["met"] for c in crit.values()),
            "note": "The revised #86 also needs the motor and wheel dynamics identified with validated accuracy and stated "
                    "uncertainty: run scripts/p9_analyze_logs.py on these runs plus the motor-off releases."}


def report_90_91_92(trials, confirmed_89=None, confirmed_89_ref="", out_dir=None, approvals=None) -> dict:
    """#90/#91 per-controller trial reports and the #92 counts (hwprep.balance) for eligible controller outcomes only.
    Counts are per controller LABEL (same PD gains / same actor file): trials of different gains are not pooled."""
    from hwprep import balance, dataio
    _require_ref(confirmed_89, confirmed_89_ref)

    from . import RL_DIR
    cfg = tomllib.load(open(RL_DIR / "configs/hwprep_v0.toml", "rb"))
    out_dir = Path(out_dir) if out_dir else None
    rows, metrics = [], []
    far = _dt.datetime.max.replace(tzinfo=_dt.timezone.utc)
    order = sorted((tr for tr in trials if tr["log"] is not None), key=lambda tr: _aware(tr["meta"].get("started")) or far)
    for i, tr in enumerate(order):
        why = eligibility(tr, confirmed_89, approvals)
        label = controller_label(tr["meta"])
        if label.endswith("_learning"):
            why = why + ["learning trial (exploration noise): not a controlled trial of a fixed controller"]
        if technical_stop(tr["meta"]):
            why = why + [f"technical stop ({tr['meta'].get('end')}): a motor run for #86, not a controller outcome"]
        lg = tr["log"]
        lg.meta["reported_end"] = tr["meta"].get("end", "unknown")
        lg.meta["max_duty"] = tr["meta"].get("max_duty", 1.0)
        if out_dir is not None and lg.t.size >= 2:
            name = f"{i:03d}_{Path(tr['file']).parent.name}_{Path(tr['file']).stem}.csv"   # unique across folders
            path = L.to_balance_log(lg, out_dir / name, controller=label, trial_id=name[:-4],
                                    safety_checks_confirmed=not why, session_order=i)
            m = balance.trial_metrics(dataio.load(path, "balance_log"), cfg)
        else:
            m = {"duration_s": float(lg.t[-1] - lg.t[0]) if lg.t.size > 1 else 0.0}
        m.update(file=tr["file"], controller=label, eligible=not why, why_not=why, end=tr["meta"].get("end"),
                 started=tr["meta"].get("started"))
        metrics.append(m)
        rows.append(m)
    for tr in trials:                                 # unreadable / orphaned files are listed too
        if tr["log"] is None:
            rows.append({"file": tr["file"], "controller": controller_label(tr["meta"]), "eligible": False,
                         "why_not": eligibility(tr, confirmed_89, approvals), "end": tr["meta"].get("end")})
    comp = balance.compare([m for m in metrics if "success" in m], cfg) if out_dir is not None and metrics else None
    ok = [m for m in rows if m["eligible"]]
    per_label = {}
    for m in ok:
        per_label[m["controller"]] = per_label.get(m["controller"], 0) + 1
    pd = {k: v for k, v in per_label.items() if k.startswith("pd")}
    ppo = {k: v for k, v in per_label.items() if k.startswith("ppo")}
    best_pd = max(pd.values(), default=0)
    best_ppo = max(ppo.values(), default=0)
    res = {"confirmed_89": confirmed_89.isoformat() if confirmed_89 else None, "confirmed_89_ref": confirmed_89_ref,
           "trials": rows, "comparison_92": comp, "eligible_per_controller": per_label,
           "criteria": {"#90 at least 5 classical (PD) trials, same gains": {"met": best_pd >= MIN_TRIALS_90_91, "count": best_pd, "per_label": pd},
                        "#91 at least 5 PPO trials under approved conditions, same actor": {"met": best_ppo >= MIN_TRIALS_90_91, "count": best_ppo, "per_label": ppo},
                        "#92 counts reported per controller": {"met": bool(comp and comp["controllers"]) and best_pd >= MIN_TRIALS_90_91
                                                               and best_ppo >= MIN_TRIALS_90_91}}}
    return res
