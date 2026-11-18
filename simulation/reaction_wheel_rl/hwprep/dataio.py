"""Load, validate and write contract files (CSV + `<file>.meta.json`). Everything is converted to SI on load."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contracts import CONTRACTS, Contract, to_si


@dataclass
class Dataset:
    path: Path
    contract: Contract
    si: dict                      # quantity -> float array in SI units
    units: dict                   # quantity -> unit token found in the header
    meta: dict
    text: dict = field(default_factory=dict)  # text column -> list of strings (contract text_columns only)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def synthetic(self) -> bool:
        return bool(self.meta.get("synthetic", True))

    def __getitem__(self, k):
        return self.si[k]

    def __contains__(self, k):
        return k in self.si


def meta_path(path) -> Path:
    p = Path(path)
    return p.with_name(p.name + ".meta.json")


def _find_column(header, f):
    hits = [(u, f"{f.name}_{u}" if u else f.name) for u in f.units if (f"{f.name}_{u}" if u else f.name) in header]
    return hits


def load(path, contract: Contract | str | None = None) -> Dataset:
    """Read a contract CSV and its metadata. Never raises on data problems: they are listed in errors/warnings."""
    path = Path(path)
    mp = meta_path(path)
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    if contract is None:
        contract = meta.get("contract")
    if contract is None or (isinstance(contract, str) and contract not in CONTRACTS):
        raise ValueError(f"{path.name}: unknown data contract {contract!r} (no metadata file, or not one of "
                         f"{sorted(CONTRACTS)})")
    c = CONTRACTS[contract] if isinstance(contract, str) else contract
    ds = Dataset(path, c, {}, {}, meta)
    if not mp.exists():
        ds.errors.append(f"metadata file {mp.name} missing")
    version = meta.get("contract_version")
    for k in c.meta_required + tuple(c.meta_required_by_version.get(version, ())):
        if k not in meta:
            ds.errors.append(f"metadata key {k!r} missing")
    if meta and meta.get("contract") not in (None, c.name):
        ds.errors.append(f"metadata says contract {meta.get('contract')!r}, expected {c.name!r}")
    if meta and version not in (None,) + tuple(c.accepted_versions):
        ds.warnings.append(f"contract_version {version!r} (this software reads {', '.join(c.accepted_versions)})")
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        ds.errors.append("empty file")
        return ds
    header, body = [h.strip() for h in rows[0]], rows[1:]
    if len(set(header)) != len(header):
        ds.errors.append("duplicate column names")
    known = set()
    for f in c.fields:
        hits = _find_column(header, f)
        if len(hits) > 1:
            ds.errors.append(f"{f.name}: several unit variants present {[h for _, h in hits]}")
            continue
        if not hits:
            if f.required:
                ds.errors.append(f"required column {f.name} missing (accepted: {[f'{f.name}_{u}' if u else f.name for u in f.units]})")
            continue
        unit, col = hits[0]
        known.add(col)
        j = header.index(col)
        vals = np.array([_num(r[j]) if j < len(r) else math.nan for r in body], dtype=float)
        ds.units[f.name] = unit
        ds.si[f.name] = vals                      # converted below, once the time base is known
    for name in c.text_columns:
        if name in header:
            j = header.index(name)
            ds.text[name] = [r[j] if j < len(r) else "" for r in body]
            known.add(name)
    extra = [h for h in header if h not in known]
    if extra:
        ds.warnings.append(f"unrecognised columns ignored: {extra}")
    tname = next((f.name for f in c.fields if f.name in ("t", "t_start")), None)
    dt = None
    if tname and tname in ds.si:
        t = to_si(ds.units[tname], ds.si[tname])
        ds.si[tname] = t
        d = np.diff(t)
        if not np.all(np.isfinite(t)):
            ds.errors.append("non-finite timestamps")
        elif np.any(d < 0):
            ds.errors.append(f"time goes backwards {int(np.sum(d < 0))} times (clock must be monotonic)")
        elif np.any(d == 0):
            ds.warnings.append(f"{int(np.sum(d == 0))} repeated timestamps")
        dt = float(np.median(d)) if d.size else None
    for f in c.fields:
        if f.name not in ds.si or f.name == tname:
            continue
        try:
            ds.si[f.name] = to_si(ds.units[f.name], ds.si[f.name], meta, dt)
        except ValueError as e:
            ds.errors.append(f"{f.name}: {e}")
            continue
        v = ds.si[f.name]
        n_nan = int(np.sum(~np.isfinite(v)))
        if n_nan:
            ds.warnings.append(f"{f.name}: {n_nan} non-finite values")
        bad = np.isfinite(v) & ((v < f.lo - 1e-12) | (v > f.hi + 1e-12))
        if np.any(bad):
            ds.errors.append(f"{f.name}: {int(bad.sum())} values outside the plausible range {f.lo:g}..{f.hi:g} (SI)")
    if "seq" in ds.si:
        s = ds.si["seq"]
        if np.all(np.isfinite(s)):
            d = np.diff(s)
            if np.any(d <= 0):
                ds.errors.append("seq not strictly increasing")
    if meta.get("synthetic") is True:
        ds.warnings.append("SYNTHETIC data: tests the software only")
    return ds


def _num(x):
    x = x.strip()
    if x == "" or x.lower() in ("nan", "na", "null", "none"):
        return math.nan
    try:
        return float(x)
    except ValueError:
        return math.nan


def write(path, contract: Contract | str, columns: dict, meta: dict, units: dict | None = None,
          text: dict | None = None, version: str | None = None):
    """Write a contract file from SI columns (converted to the requested unit tokens; default: first accepted).
    `text` holds the contract's text columns (lists of strings), written after the numeric columns.
    `version` defaults to the contract's EARLIEST accepted version, so existing writers are unchanged; a newer
    version must be asked for, and then its extra metadata is required here already."""
    c = CONTRACTS[contract] if isinstance(contract, str) else contract
    version = version or c.accepted_versions[0]
    if version not in c.accepted_versions:
        raise ValueError(f"{c.name} has no version {version!r} (accepted: {c.accepted_versions})")
    missing = [k for k in c.meta_required_by_version.get(version, ()) if k not in meta]
    if missing:
        raise ValueError(f"{c.name} {version} needs metadata {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    units = units or {}
    cols, names = [], []
    for f in c.fields:
        if f.name not in columns:
            continue
        u = units.get(f.name, f.units[0])
        if u in ("pwm", "counts"):
            raise ValueError("write() emits SI-convertible units only")
        factor = to_si(u, 1.0)
        cols.append(np.asarray(columns[f.name], dtype=float) / float(factor))
        names.append(f"{f.name}_{u}" if u else f.name)
    n = len(cols[0])
    tcols = [(k, list(v)) for k, v in (text or {}).items()]
    for k, v in tcols:
        if k not in c.text_columns:
            raise ValueError(f"{k!r} is not a text column of {c.name}")
        if len(v) != n:
            raise ValueError(f"text column {k!r} has {len(v)} rows, expected {n}")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(names + [k for k, _ in tcols])
        for i in range(n):
            w.writerow([_fmt(col[i]) for col in cols] + [v[i] for _, v in tcols])
    m = {"contract": c.name, "contract_version": version, **meta}
    meta_path(path).write_text(json.dumps(m, indent=1))
    return path


def _fmt(x):
    if not math.isfinite(x):
        return "nan"
    return repr(round(float(x), 9))
