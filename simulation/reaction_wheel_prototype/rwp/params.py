"""Parameter sets: loading, validation, provenance and derived coefficients.

Every parameter in a TOML file carries a value, a unit, a status and a source.
The status says how far the value can be trusted:

    measured      measured on the physical prototype
    datasheet     manufacturer datasheet
    CAD           computed by CAD from the design
    calc          calculated from other values
    model         modelling or numerical choice (not a physical property)
    regression    value that only maps the #28 model into this simulator
    illustrative  placeholder; NOT prototype data

The file's [meta] role says what the whole set may be used for:

    prototype               values describe the real prototype
    prototype-illustrative  placeholder prototype values (the current state)
    regression-only         #28 bicycle values, for regression tests only
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

STATUSES = ("measured", "datasheet", "CAD", "calc", "model", "regression", "illustrative")
ROLES = ("prototype", "prototype-illustrative", "regression-only")

# name -> unit expected in the TOML file
UNITS = {
    "g": "m/s^2", "m": "kg", "h": "m", "y_c": "m", "J_pivot": "kg m^2",
    "I_w": "kg m^2", "I_m": "kg m^2", "N": "-",
    "V_s": "V", "K_t": "N m/A", "R": "ohm", "I_max": "A",
    "b_w": "N m s/rad", "tau_c": "N m", "eps_c": "rad/s", "b_p": "N m s/rad",
    "theta_max": "deg",
}

PARAMS_DIR = Path(__file__).resolve().parent.parent / "params"


@dataclass(frozen=True)
class Params:
    """Physical parameters (SI units; theta_max in rad) plus derived coefficients.

    Coordinates: theta = lean of the body about the pivot axis from vertical,
    phi = wheel angle relative to the body, omega = dphi/dt. The motor rotor
    turns at N*omega relative to the body.
    """
    g: float
    m: float          # total mass, kg
    h: float          # pivot-to-CoM distance along the upright line, m
    y_c: float        # CoM offset perpendicular to the upright line, m
    J_pivot: float    # inertia of the whole assembly about the pivot (wheel and rotor rigid), kg m^2
    I_w: float        # wheel spin inertia, kg m^2
    I_m: float        # motor rotor spin inertia, kg m^2
    N: float          # gear ratio motor:wheel (1 = direct drive)
    V_s: float        # supply voltage, V
    K_t: float        # torque constant = back-EMF constant, N m/A (V s/rad)
    R: float          # motor terminal resistance, ohm
    I_max: float      # driver current limit, A (inf = none)
    b_w: float        # viscous wheel friction, N m s/rad (on omega, at the wheel)
    tau_c: float      # Coulomb wheel friction, N m (at the wheel)
    eps_c: float      # tanh smoothing scale of the Coulomb term, rad/s
    b_p: float        # viscous pivot friction, N m s/rad
    theta_max: float  # lean limit, rad
    name: str = "unnamed"
    role: str = "prototype-illustrative"
    status: dict = field(default_factory=dict, compare=False, repr=False)
    source: dict = field(default_factory=dict, compare=False, repr=False)
    extra: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        for f in fields(self):
            if f.type == "float" and not isinstance(getattr(self, f.name), (int, float)):
                raise TypeError(f"{f.name} must be a number")
        for k in ("m", "h", "J_pivot", "I_w", "N", "V_s", "K_t", "R", "I_max", "eps_c", "theta_max"):
            if not getattr(self, k) > 0:
                raise ValueError(f"{k} must be positive (got {getattr(self, k)})")
        for k in ("g", "I_m", "b_w", "tau_c", "b_p"):
            if getattr(self, k) < 0:
                raise ValueError(f"{k} must not be negative (got {getattr(self, k)})")
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}; expected one of {ROLES}")
        # Body inertia without the spin inertias, which enter through their own
        # kinetic-energy terms (same bookkeeping as params_v25.m).
        J_B = self.J_pivot - self.I_w - self.I_m
        if J_B <= 0:
            raise ValueError("J_pivot must exceed I_w + I_m")
        a = J_B + self.I_w + self.I_m
        b = self.I_w + self.N * self.I_m
        c = self.I_w + self.N ** 2 * self.I_m
        det = a * c - b * b
        if det <= 0:
            raise ValueError("mass matrix is not positive definite")
        d = {
            "J_B": J_B, "a": a, "b": b, "c": c, "det": det,
            "k1": c / det, "k2": b * self.N / det, "k3": a * self.N / det, "k4": b / det,
            "mgh": self.m * self.g * self.h,
            "J_eff": det / c,                           # lean inertia with zero motor torque
            "tau_stall": self.K_t * self.V_s / self.R,  # motor shaft, N m
            "tau_I": self.K_t * self.I_max,             # current-limited torque, N m
            "w_nl": self.V_s / self.K_t,                # motor no-load speed, rad/s
        }
        d["tau_max"] = min(d["tau_stall"], d["tau_I"])
        d["omega_nl"] = d["w_nl"] / self.N              # wheel no-load speed (relative), rad/s
        d["lam"] = math.sqrt(d["k1"] * d["mgh"]) if d["mgh"] > 0 else 0.0
        object.__setattr__(self, "_d", d)

    def __getattr__(self, key):
        # derived coefficients: p.a, p.k1, p.lam, ...
        d = self.__dict__.get("_d")
        if d is not None and key in d:
            return d[key]
        raise AttributeError(key)

    @property
    def derived(self) -> dict:
        return dict(self._d)

    def with_(self, **changes) -> "Params":
        """Copy with some values changed (e.g. friction off for an analytic test)."""
        return replace(self, **changes)

    @property
    def banner(self) -> str:
        if self.role == "regression-only":
            return "REGRESSION-ONLY PARAMETERS (#28 bicycle V2.5) - NOT THE PROTOTYPE"
        if self.role == "prototype-illustrative" or "illustrative" in self.status.values():
            return "SIMULATION - ILLUSTRATIVE PARAMETERS - NOT PROTOTYPE DATA"
        return "SIMULATION - prototype parameters (see status of each value)"

    def describe(self) -> str:
        rows = [f"Parameter set: {self.name}  (role: {self.role})", self.banner, ""]
        rows.append(f"{'name':10s} {'value':>14s}  {'unit':10s} {'status':12s} source")
        for k, unit in UNITS.items():
            v = getattr(self, k)
            if k == "theta_max":
                v = math.degrees(v)
            rows.append(f"{k:10s} {v:14.6g}  {unit:10s} {self.status.get(k, '?'):12s} {self.source.get(k, '')}")
        d = self._d
        rows += ["", "Derived (calc):",
                 f"  mgh = {d['mgh']:.4g} N m/rad, unstable pole lambda = {d['lam']:.4g} 1/s "
                 f"(time constant {1 / d['lam'] if d['lam'] else math.inf:.3g} s)",
                 f"  motor: stall torque {d['tau_stall']:.4g} N m, current-limited torque {d['tau_I']:.4g} N m, "
                 f"no-load {d['w_nl']:.4g} rad/s ({d['w_nl'] * 30 / math.pi:.0f} rpm)",
                 f"  wheel no-load speed {d['omega_nl']:.4g} rad/s; max wheel torque {self.N * d['tau_max']:.4g} N m; "
                 f"static hold angle asin(N*tau_max/mgh) = "
                 f"{math.degrees(math.asin(min(1.0, self.N * d['tau_max'] / d['mgh']))):.2f} deg"]
        return "\n".join(rows)


def load(path: str | Path) -> Params:
    """Load and validate a TOML parameter set. Every parameter needs value, unit, status, source."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PARAMS_DIR / path
    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    meta = doc.get("meta", {})
    entries = doc.get("params", {})
    missing = set(UNITS) - set(entries)
    unknown = set(entries) - set(UNITS)
    if missing or unknown:
        raise ValueError(f"{path.name}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    values, status, source = {}, {}, {}
    for k, e in entries.items():
        for req in ("value", "unit", "status", "source"):
            if req not in e:
                raise ValueError(f"{path.name}: parameter {k!r} has no {req!r}")
        if e["unit"] != UNITS[k]:
            raise ValueError(f"{path.name}: {k} unit {e['unit']!r}, expected {UNITS[k]!r}")
        if e["status"] not in STATUSES:
            raise ValueError(f"{path.name}: {k} status {e['status']!r} not in {STATUSES}")
        values[k] = float(e["value"])
        status[k], source[k] = e["status"], e["source"]
    values["theta_max"] = math.radians(values["theta_max"])
    role = meta.get("role", "")
    if role == "prototype" and "illustrative" in status.values():
        raise ValueError(f"{path.name}: role 'prototype' but some values are still illustrative")
    return Params(**values, name=meta.get("name", path.stem), role=role, status=status, source=source,
                  extra={k: v for k, v in doc.items() if k not in ("meta", "params")})
