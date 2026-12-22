"""Import P9 hardware logs exactly as the Raspberry Pi scripts write them, validate them, and convert them.

Formats (detected from the header):
  rl_demo       p9_rl_run.py (30 s demo version):   t_s, lean_deg, rate_rad_s, raw, sent, loop_ms
  rl_autotrim   p9_rl_run.py (later --trim version): ... + trim_deg   (lean_deg already has the trim subtracted)
  pd            p9_balance.py run:                   t_s, lean_deg, rate_dps, duty
  learn_trial   p9_learn.py trial:                   k, t_s, lean_raw_deg, theta_deg, theta_dot, w_hat, mu, action, sent, reward, loop_ms
All columns are converted to SI: t (s), theta (rad, lean minus the operator's zero), theta_dot (rad/s), u (sent duty),
loop_s (s, when logged). Nothing is resampled or filled: gaps and anomalies are reported, never repaired.
"""
from __future__ import annotations

import csv
import hashlib
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMATS = {
    "rl_demo": ["t_s", "lean_deg", "rate_rad_s", "raw", "sent", "loop_ms"],
    "rl_autotrim": ["t_s", "lean_deg", "rate_rad_s", "raw", "sent", "loop_ms", "trim_deg"],
    "pd": ["t_s", "lean_deg", "rate_dps", "duty"],
    "learn_trial": ["k", "t_s", "lean_raw_deg", "theta_deg", "theta_dot", "w_hat", "mu", "action", "sent", "reward", "loop_ms"],
    "release": ["k", "t_s", "lean_raw_deg", "theta_deg", "theta_dot", "sent", "loop_ms"],
}


@dataclass
class RunLog:
    name: str
    fmt: str
    t: np.ndarray
    theta: np.ndarray            # rad
    theta_dot: np.ndarray        # rad/s
    u: np.ndarray                # sent duty (after the duty limit)
    raw: np.ndarray | None       # policy output before the duty limit (rl formats)
    loop_s: np.ndarray | None
    meta: dict = field(default_factory=dict)
    sha256: str = ""
    excerpt: bool = False        # True for the chat excerpts (not the original files)
    issues: list = field(default_factory=list)


def detect(header):
    h = [c.strip() for c in header]
    for name, cols in FORMATS.items():
        if h == cols:
            return name
    raise ValueError(f"unknown log header {h}")


def load(path, meta=None, excerpt=False) -> RunLog:
    p = Path(path)
    data = p.read_bytes()
    rows = list(csv.reader(data.decode("utf-8-sig").splitlines()))
    if not rows:
        raise ValueError("empty file (no header)")
    fmt = detect(rows[0])
    body = [r for r in rows[1:] if r and any(x.strip() for x in r)]
    A = np.array([[float(x) for x in r] for r in body], float) if body else np.zeros((0, len(rows[0])))
    col = {c: A[:, i] for i, c in enumerate(rows[0])}
    if fmt in ("rl_demo", "rl_autotrim"):
        log = RunLog(p.name, fmt, col["t_s"], np.radians(col["lean_deg"]), col["rate_rad_s"], col["sent"], col["raw"],
                     col["loop_ms"] / 1e3)
    elif fmt == "pd":
        # p9_balance.py logs the rate in deg/s (gyro when --gyro is given, else differentiated lean)
        log = RunLog(p.name, fmt, col["t_s"], np.radians(col["lean_deg"]), np.radians(col["rate_dps"]), col["duty"], None, None)
    elif fmt == "release":
        log = RunLog(p.name, fmt, col["t_s"], np.radians(col["theta_deg"]), col["theta_dot"], col["sent"], None,
                     col["loop_ms"] / 1e3)
    else:
        log = RunLog(p.name, fmt, col["t_s"], np.radians(col["theta_deg"]), col["theta_dot"], col["sent"], col["mu"],
                     col["loop_ms"] / 1e3)
    log.meta = dict(meta or {})
    log.sha256 = hashlib.sha256(data).hexdigest()
    log.excerpt = excerpt
    log.issues = validate(log)
    return log


def validate(log: RunLog) -> list:
    """Problems that matter for the analysis (reported, not repaired)."""
    out = []
    n = log.t.size
    if n < 2:
        return ["fewer than 2 rows"]
    d = np.diff(log.t)
    if np.any(d <= 0):
        out.append(f"{int(np.sum(d <= 0))} non-increasing timestamps")
    for k, v in (("theta", log.theta), ("theta_dot", log.theta_dot), ("u", log.u)):
        if not np.all(np.isfinite(v)):
            out.append(f"{int(np.sum(~np.isfinite(v)))} non-finite {k}")
    if np.any(np.abs(log.u) > 1.0 + 1e-9):
        out.append("sent duty outside [-1, 1]")
    md = log.meta.get("max_duty")
    if isinstance(md, (int, float)) and np.any(np.abs(log.u) > md + 1e-3):
        out.append(f"sent duty above the reported max_duty {md}")
    if log.raw is not None and isinstance(md, (int, float)) and log.fmt.startswith("rl"):
        if np.max(np.abs(np.clip(log.raw, -md, md) - log.u)) > 2e-3:
            out.append("sent != clip(raw, max_duty) (log columns inconsistent)")
    if not log.excerpt:
        med = float(np.median(d))
        gaps = int(np.sum(d > 1.5 * med))
        if gaps:
            out.append(f"{gaps} intervals > 1.5 x median ({med * 1e3:.1f} ms): missed control periods")
    return out


def load_manifest(path) -> dict:
    with open(path, "rb") as fh:
        m = tomllib.load(fh)
    d = m.get("defaults", {})
    return {r["log"]: dict(d, **r) for r in m.get("run", [])}


SYNTHETIC, HARDWARE, UNLABELLED = "SYNTHETIC", "HARDWARE", "UNLABELLED"


def provenance(path, manifest_entry=None) -> dict:
    """Where a log came from (#88: synthetic evidence is never mixed with hardware evidence).
    SYNTHETIC   any simulation marker: <file>.provenance.json with synthetic = true (written by write_synthetic), the
                p9_learn.py trial/release sidecar <stem>.json with io = "simulation", or a manifest entry synthetic = true
    HARDWARE    the sidecar says io = "hardware" (p9_learn.py with the real driver), or the run is in a hardware run
                manifest (the 2026-12-10 rl_/balance_ logs: those scripts write no sidecar)
    UNLABELLED  neither: reported as such, never counted as hardware evidence by the #92/#86 checkers"""
    import json
    p = Path(path)
    marks, basis = [], []
    side = p.with_name(p.name + ".provenance.json")
    if side.exists():
        try:
            d = json.loads(side.read_text())
        except ValueError:
            d = {"synthetic": False, "io": "unreadable"}           # cannot be trusted either way -> UNLABELLED
            basis.append(f"{side.name} unreadable")
        io = str(d.get("io", "")).lower()
        if d.get("synthetic", True) is not False or io == "simulation":
            marks.append(SYNTHETIC)
        else:
            marks.append(HARDWARE if io == "hardware" else UNLABELLED)
        basis.append(side.name)
    js = p.with_suffix(".json")
    if js.exists():
        try:
            d = json.loads(js.read_text())
        except ValueError:
            d = {}
        io = str(d.get("io", "")).lower()
        if io in ("simulation", "hardware"):
            marks.append(SYNTHETIC if io == "simulation" else HARDWARE)
            basis.append(f"{js.name} io={io}")
            if not d.get("csv_sha256"):
                if io == "hardware":                                  # fail closed: an unverifiable file is not hardware
                    marks.append(UNLABELLED)
                    basis.append(f"{js.name} has no csv_sha256")
            elif d["csv_sha256"] != hashlib.sha256(p.read_bytes()).hexdigest():
                marks.append(UNLABELLED)
                basis.append(f"{js.name} csv_sha256 does not match the file")
    if manifest_entry:
        if manifest_entry.get("synthetic") is True:
            marks.append(SYNTHETIC)
            basis.append("manifest synthetic = true")
        else:
            marks.append(HARDWARE)
            basis.append("run manifest")
    if SYNTHETIC in marks:
        cls = SYNTHETIC
    elif UNLABELLED in marks or not marks:
        cls = UNLABELLED
    else:
        cls = HARDWARE
    return {"class": cls, "basis": "; ".join(basis) or "no sidecar, not in a run manifest"}


def write_synthetic(log: "RunLog", path, fmt=None, source="p9.sysid synthetic") -> Path:
    """Write a simulated RunLog in the exact column layout and number format of a Pi script, and ALWAYS mark it
    SYNTHETIC with <file>.provenance.json (there is deliberately no way to write an unmarked synthetic log)."""
    import json
    fmt = fmt or log.fmt
    p = Path(path)
    t, th, thd, u = log.t, np.degrees(log.theta), log.theta_dot, log.u
    loop = (log.loop_s * 1e3) if log.loop_s is not None else np.full(t.size, 4.0)
    rows = []
    if fmt in ("rl_demo", "rl_autotrim"):                       # p9_rl_run.py
        raw = log.raw if log.raw is not None else u
        for i in range(t.size):
            r = [f"{t[i]:.3f}", f"{th[i]:.3f}", f"{thd[i]:.3f}", f"{raw[i]:+.3f}", f"{u[i]:+.3f}", f"{loop[i]:.2f}"]
            rows.append(r + (["0.000"] if fmt == "rl_autotrim" else []))
    elif fmt == "pd":                                           # p9_balance.py
        rows = [[f"{t[i]:.3f}", f"{th[i]:.3f}", f"{math.degrees(thd[i]):.2f}", f"{u[i]:.3f}"] for i in range(t.size)]
    elif fmt == "learn_trial":                                  # p9_learn.py trial
        from .sysid import lowpass_w
        w, _ = lowpass_w(u, t, 1.0)
        rows = [[i, f"{t[i]:.3f}", f"{th[i] + 90.0:.3f}", f"{th[i]:.3f}", f"{thd[i]:.4f}", f"{w[i]:+.4f}", f"{u[i]:+.4f}",
                 f"{u[i]:+.4f}", f"{u[i]:+.4f}", "0.00000", f"{loop[i]:.2f}"] for i in range(t.size)]
    elif fmt == "release":                                      # p9_learn.py release
        rows = [[i, f"{t[i]:.6f}", f"{th[i] + 90.0:.6f}", f"{th[i]:.6f}", f"{thd[i]:.6f}", "0.000000", f"{loop[i]:.6f}"]
                for i in range(t.size)]
    else:
        raise ValueError(f"unknown format {fmt!r}")
    with open(p, "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(FORMATS[fmt])
        w_.writerows(rows)
    p.with_name(p.name + ".provenance.json").write_text(json.dumps(
        {"synthetic": True, "io": "simulation", "source": source, "format": fmt,
         "csv_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}, indent=1))
    return p


def load_dir(directory, manifest=None) -> list:
    """Every rl_*.csv / balance_*.csv / trial_*.csv / release_*.csv in a directory, with manifest metadata where the name
    matches, and its provenance (SYNTHETIC / HARDWARE / UNLABELLED) in meta["provenance"]."""
    man = load_manifest(manifest) if manifest else {}
    for name, m in list(man.items()):          # excerpts carry their run's metadata (without the reported duration)
        for ex in m.get("excerpts", []):
            man.setdefault(ex, {k: v for k, v in m.items() if k not in ("reported_seconds", "excerpts")} | {"excerpt_of": name})
    logs = []
    for p in sorted(Path(directory).glob("*.csv")):
        if not (p.name.startswith(("rl_", "balance_", "trial_", "release_"))):
            continue
        prov = provenance(p, man.get(p.name))
        try:
            lg = load(p, man.get(p.name), excerpt="EXCERPT" in p.name)
        except ValueError as e:
            lg = RunLog(p.name, "unreadable", *(np.zeros(0),) * 4, None, None, issues=[str(e)])
        lg.meta["provenance"] = prov
        logs.append(lg)
    return logs


def to_balance_log(log: RunLog, out_path, controller=None, trial_id=None, safety_checks_confirmed=False,
                   session_order=None):
    """Write a hwprep balance_log v0 file (+ .meta.json) so `scripts/hwprep.py balance` (#92) can analyse the run.
    safety_checks_confirmed stays False unless the caller has the team's written #89 confirmation for that trial;
    hwprep then EXCLUDES the trial from the #92 counts, as the contract requires."""
    from hwprep import dataio
    synthetic = (log.meta.get("provenance") or {}).get("class") == SYNTHETIC or log.meta.get("synthetic") is True
    meta = {"synthetic": bool(synthetic), "source": f"{log.name} (sha256 {log.sha256[:16]}) converted by p9/logs.py",
            "date": str(log.meta.get("date", "unknown")), "clock": "Raspberry Pi time.time() relative to the start",
            "trial_id": trial_id or Path(log.name).stem, "controller": controller or log.meta.get("controller", "unknown"),
            "safety_checks_confirmed": bool(safety_checks_confirmed), "tether": "none (software cutoff only)",
            "start_angle_deg": float(np.degrees(log.theta[0])), "outcome": log.meta.get("reported_end", "unknown"),
            "command_limit": float(log.meta["max_duty"]) if isinstance(log.meta.get("max_duty"), (int, float)) else 1.0,
            "excerpt": log.excerpt}
    if session_order is not None:
        meta["session_order"] = int(session_order)
    return dataio.write(out_path, "balance_log", {"t": log.t, "theta": log.theta, "theta_dot": log.theta_dot, "cmd": log.u},
                        meta, units={"t": "s", "theta": "deg", "theta_dot": "rad_s", "cmd": "duty"})


DEG = math.pi / 180.0
