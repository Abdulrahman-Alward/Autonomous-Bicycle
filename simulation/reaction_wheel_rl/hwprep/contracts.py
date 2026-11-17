"""Data contracts (version 0, PROPOSED) for every file the hardware work will hand to the controller side.

A file is a CSV with one header row and one run per file, plus a metadata sidecar `<file>.meta.json`.
Column names carry their unit: `<quantity>_<unit>` (for example `theta_deg`, `gyro_rad_s`, `i_A`); columns without a
unit (`seq`, `valid`) use the bare name. Several units are accepted per quantity and converted to SI on load.
Timestamps come from ONE monotonic clock (not wall-clock time).

These contracts are proposals to agree with the owners of the data (#71 Yousef, #57/#58 Abdullah, #85-#87); they do
not change anybody's task. Values in examples and fixtures are synthetic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

VERSION = "v0"

# unit token -> (SI unit, factor to SI)
UNITS = {
    "s": ("s", 1.0), "ms": ("s", 1e-3), "us": ("s", 1e-6),
    "rad": ("rad", 1.0), "deg": ("rad", math.pi / 180),
    "rad_s": ("rad/s", 1.0), "deg_s": ("rad/s", math.pi / 180), "rpm": ("rad/s", 2 * math.pi / 60),
    "m_s2": ("m/s^2", 1.0), "g": ("m/s^2", 9.80665),
    "A": ("A", 1.0), "mA": ("A", 1e-3),
    "V": ("V", 1.0),
    "duty": ("-", 1.0),          # signed duty fraction in [-1, 1] (+ = the controller's positive command)
    "pwm": ("-", None),          # raw signed PWM counts; needs meta "pwm_full_scale" (counts at duty 1)
    "counts": ("rad/s", None),   # encoder counts per sample; needs meta "encoder_cpr" and the sample period
    "": ("-", 1.0),              # dimensionless (seq, valid, flags)
}


@dataclass(frozen=True)
class Field:
    name: str
    units: tuple                 # accepted unit tokens; the first is the preferred one
    required: bool = True
    lo: float = -math.inf        # plausibility range in SI units (outside -> error)
    hi: float = math.inf
    desc: str = ""


@dataclass(frozen=True)
class Contract:
    name: str
    issues: str
    owner: str
    description: str
    fields: tuple
    meta_required: tuple
    nominal_rate_hz: float | None = None
    notes: tuple = field(default_factory=tuple)

    def field(self, name) -> Field:
        return next(f for f in self.fields if f.name == name)


COMMON_META = ("contract", "contract_version", "synthetic", "source", "date", "clock")

T = Field("t", ("s", "ms", "us"), desc="monotonic timestamp of the sample")
SEQ = Field("seq", ("",), required=False, lo=0, desc="sample counter, +1 per sample (gaps = missing samples)")
T_AVAIL = Field("t_avail", ("s", "ms", "us"), required=False,
                desc="when the sample became available to the controller (end of the sensor read), same clock as t; "
                     "not the moment the sensor measured it")

IMU_STREAM = Contract(
    "imu_stream", "#71, #81, #82", "Yousef (#68-#71)",
    "Live or recorded tilt stream as delivered to the controller.",
    (T, SEQ, T_AVAIL,
     Field("theta", ("deg", "rad"), lo=-math.pi / 2, hi=math.pi / 2, desc="calibrated lean, upright = 0, sign per meta positive_lean"),
     Field("theta_dot", ("deg_s", "rad_s"), lo=-50.0, hi=50.0, desc="lean rate about the balancing axis, same sign as theta"),
     Field("valid", ("",), required=False, lo=0, hi=1, desc="1 = sample usable, 0 = sensor reported a fault"),
     Field("ax", ("m_s2", "g"), required=False), Field("ay", ("m_s2", "g"), required=False),
     Field("az", ("m_s2", "g"), required=False),
     Field("gx", ("rad_s", "deg_s"), required=False), Field("gy", ("rad_s", "deg_s"), required=False),
     Field("gz", ("rad_s", "deg_s"), required=False)),
    COMMON_META + ("sensor_model", "filter", "sample_rate_hz", "positive_lean", "balancing_axis", "upright_reference"),
    100.0,
    ("positive_lean: 'right' or 'left' as seen from BEHIND the prototype; theta > 0 for that lean.",
     "theta_dot must be the time derivative of theta (same sign); state its unit in the header.",
     "t is when the read started; t_avail (optional) is when it finished. A sample whose data was already older "
     "than the stale limit when it became available is not used."))

IMU_KNOWN_ANGLES = Contract(
    "imu_known_angles", "#69, #82", "Yousef (#69)",
    "Readings held at known reference angles (at least 10 per position: 0, +5, -5 deg).",
    IMU_STREAM.fields + (Field("reference", ("deg", "rad"), lo=-math.pi / 2, hi=math.pi / 2,
                               desc="reference angle from the fixture or inclinometer"),),
    IMU_STREAM.meta_required + ("reference_instrument",), 100.0)

IMU_SWEEP = Contract(
    "imu_sweep", "#82", "Yousef (#69)",
    "Slow manual tilt 0 -> +5 -> 0 -> -5 -> 0 deg (lean-rate unit and sign check).",
    IMU_STREAM.fields, IMU_STREAM.meta_required, 100.0)

COMMAND_LOG = Contract(
    "command_log", "#83, #84", "controller side (malhuwaivi-lab)",
    "Controller commands computed from measured tilt with the MOTOR DISABLED.",
    (T, SEQ, Field("theta", ("deg", "rad")), Field("theta_dot", ("deg_s", "rad_s")),
     Field("raw", ("duty",), lo=-1.0, hi=1.0, desc="controller output before the gate"),
     Field("sent", ("duty",), lo=-1.0, hi=1.0, desc="gated command (what would be sent; 0 when latched)"),
     Field("actuated", ("duty",), lo=0.0, hi=0.0, desc="command reaching the driver: always 0 (motor disabled)"),
     Field("latched", ("",), lo=0, hi=1)),
    COMMON_META + ("controller", "command_limit", "rate_limit_per_step", "motor_enabled"), 100.0)

MOTOR_RUN = Contract(
    "motor_run", "#62, #86, #88", "Abdullah (#62/#63) via #86",
    "Bench motor run with the BODY CLAMPED: command, wheel speed, current, supply voltage.",
    (T, SEQ,
     Field("cmd", ("duty", "pwm"), lo=-1.0, hi=1.0, desc="signed command; positive = controller's positive command"),
     Field("omega", ("rad_s", "rpm", "counts"), lo=-2000.0, hi=2000.0, desc="wheel speed relative to the body"),
     Field("i", ("A", "mA"), required=False, lo=-50.0, hi=50.0, desc="motor current"),
     Field("v", ("V",), required=False, lo=0.0, hi=60.0, desc="supply voltage at the driver")),
    COMMON_META + ("run_id", "test_type", "body_clamped", "supply_V", "driver", "motor", "driver_zero_duty",
                   "sample_rate_hz"),
    100.0,
    ("test_type: step, ramp, reversal, hold or spin_down (spin_down: power removed, driver coasting). Real bench "
     "runs use steps, slow ramps, single reversals and spin-downs only, never rapidly alternating commands; the "
     "value prbs exists only for synthetic software tests.",
     "driver_zero_duty: 'brake' or 'coast' (what the driver does at duty 0).",
     "optional meta 'split': 'calibration' or 'validation' (otherwise assigned by run_id, never by sample)."))

TIMING_TRIAL = Contract(
    "timing_trials", "#87", "measurement (#87) with Yousef and Abdullah",
    "One row per timing trial: when the sensor sampled, when the controller produced the command, when the driver "
    "output / motor current responded.",
    (Field("trial", ("",), lo=0),
     Field("t_sensor", ("s", "ms", "us"), desc="time the IMU sample was taken"),
     Field("t_command", ("s", "ms", "us"), desc="time the controller emitted the command for that sample"),
     Field("t_response", ("s", "ms", "us"), required=False, desc="time the driver output or current first responded")),
    COMMON_META + ("control_period_s", "method"), None,
    ("At least 20 trials (#87). All three times from the same clock or with a stated, measured offset.",))

BALANCE_LOG = Contract(
    "balance_log", "#73, #90, #91, #92", "Yousef (#73) logs; controller side compares controllers",
    "One powered balancing attempt (only under the approved #89 procedure).",
    (T, SEQ, Field("theta", ("deg", "rad"), lo=-math.pi / 2, hi=math.pi / 2),
     Field("theta_dot", ("deg_s", "rad_s"), required=False),
     Field("cmd", ("duty", "pwm"), lo=-1.0, hi=1.0),
     Field("omega", ("rad_s", "rpm"), required=False),
     Field("i", ("A", "mA"), required=False, desc="signed MOTOR current"),
     Field("v", ("V",), required=False, desc="supply voltage at the driver")),
    COMMON_META + ("trial_id", "controller", "safety_checks_confirmed", "tether", "start_angle_deg", "outcome"),
    100.0,
    ("outcome: 'success', 'fall', 'safe_stop' or 'aborted' as labelled by the test team.",))

CONTRACTS = {c.name: c for c in (IMU_STREAM, IMU_KNOWN_ANGLES, IMU_SWEEP, COMMAND_LOG, MOTOR_RUN, TIMING_TRIAL, BALANCE_LOG)}

# Prototype mass properties and constants (#85): entered in configs/measured_params_template.toml, not CSV.
MEASURED_STATUSES = ("measured", "datasheet", "CAD")


def to_si(token: str, values, meta=None, dt=None):
    """Convert values in unit token to SI. pwm needs meta['pwm_full_scale']; counts needs meta['encoder_cpr'] and dt."""
    import numpy as np
    v = np.asarray(values, dtype=float)
    if token not in UNITS:
        raise ValueError(f"unknown unit {token!r}")
    if token == "pwm":
        fs = float((meta or {}).get("pwm_full_scale", "nan"))
        if not fs > 0:
            raise ValueError("unit 'pwm' needs metadata pwm_full_scale > 0")
        return v / fs
    if token == "counts":
        cpr = float((meta or {}).get("encoder_cpr", "nan"))
        if not cpr > 0 or dt is None:
            raise ValueError("unit 'counts' needs metadata encoder_cpr > 0 and the sample period")
        return v * 2 * math.pi / cpr / dt
    return v * UNITS[token][1]


def markdown() -> str:
    """Human-readable contract tables (docs/data_contracts_v0.md is generated from this)."""
    L = [f"# Data contracts {VERSION} (PROPOSED, to be agreed with the data owners)", "",
         "Generated from `hwprep/contracts.py`. One CSV per run with a header row; column names carry their unit "
         "(`<quantity>_<unit>`); a metadata sidecar `<file>.meta.json` holds the listed keys. Timestamps come from one "
         "monotonic clock. Converted to SI on load.", "",
         "Common metadata: " + ", ".join(f"`{k}`" for k in COMMON_META) + " (`synthetic` must be false for real data).", ""]
    for c in CONTRACTS.values():
        L += [f"## `{c.name}` ({c.issues}; data from {c.owner})", "", c.description, "",
              f"Nominal rate: {c.nominal_rate_hz:g} Hz." if c.nominal_rate_hz else "One row per trial.", "",
              "| Column | Accepted units | Required | Plausible range (SI) | Meaning |", "|---|---|---|---|---|"]
        for f in c.fields:
            names = ", ".join(f"`{f.name}_{u}`" if u else f"`{f.name}`" for u in f.units)
            rng = "" if (f.lo == -math.inf and f.hi == math.inf) else f"{f.lo:g} to {f.hi:g}"
            L.append(f"| {f.name} | {names} | {'yes' if f.required else 'no'} | {rng} | {f.desc} |")
        extra = [k for k in c.meta_required if k not in COMMON_META]
        L += ["", "Metadata: " + ", ".join(f"`{k}`" for k in extra) + "."]
        L += [f"- {n}" for n in c.notes] + [""]
    return "\n".join(L) + "\n"
