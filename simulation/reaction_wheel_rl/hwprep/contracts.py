"""Data contracts (PROPOSED) for every file the hardware work will hand to the controller side.

Versions: every contract is v0, except the two IMU-to-controller contracts of #71: `imu_frame` (v1, new) and
`imu_stream` (v1; v0 files stay valid, the v1 columns are optional and the v1 metadata is required only in v1 files).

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
    "dps": ("rad/s", math.pi / 180),      # degrees per second, as the BNO055 logger names its gyro columns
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
    version: str = "v0"                                   # what write() records
    accepted_versions: tuple = ("v0",)                    # what load() reads without a warning
    meta_required_by_version: dict = field(default_factory=dict)   # extra keys required in files of that version
    text_columns: tuple = ()                              # columns kept as text (not parsed, not unit-converted)

    def field(self, name) -> Field:
        return next(f for f in self.fields if f.name == name)


COMMON_META = ("contract", "contract_version", "synthetic", "source", "date", "clock")

T = Field("t", ("s", "ms", "us"), desc="monotonic timestamp of the sample")
SEQ = Field("seq", ("",), required=False, lo=0, desc="sample counter, +1 per sample (gaps = missing samples)")
T_AVAIL = Field("t_avail", ("s", "ms", "us"), required=False,
                desc="when the sample became available to the controller (end of the sensor read), same clock as t; "
                     "not the moment the sensor measured it")

IMU_V1_META = ("transport", "mapping_verified", "mapping_status", "omega_source", "stale_limit_s",
               "stale_limit_status")

IMU_STREAM = Contract(
    "imu_stream", "#71, #81, #82", "Yousef (#68-#71); v1 rows are written by the controller side from imu_frame",
    "Lean and lean rate as the controller uses them (Layer B of the #71 agreement), one row per control slot.",
    (T, SEQ, T_AVAIL,
     Field("theta", ("deg", "rad"), lo=-math.pi / 2, hi=math.pi / 2,
           desc="lean, upright = 0, sign per meta positive_lean (PROVISIONAL until mounting and #84); "
                "empty when valid = 0"),
     Field("theta_dot", ("deg_s", "rad_s"), lo=-50.0, hi=50.0,
           desc="lean rate about the balancing axis, same sign as theta (PROVISIONAL axis); empty when valid = 0"),
     Field("valid", ("",), required=False, lo=0, hi=1,
           desc="1 = usable IMU sample: passed every IMU check on the controller side; 0 = not used (sensor "
                "fault, failed read, stale, out of range, flagged). Wheel-speed availability is separate (omega_ok). "
                "In v0 files: 0 = sensor reported a fault"),
     Field("ax", ("m_s2", "g"), required=False), Field("ay", ("m_s2", "g"), required=False),
     Field("az", ("m_s2", "g"), required=False),
     Field("gx", ("rad_s", "deg_s"), required=False), Field("gy", ("rad_s", "deg_s"), required=False),
     Field("gz", ("rad_s", "deg_s"), required=False),
     Field("attempts", ("",), required=False, lo=1, hi=2,
           desc="v1: UART requests for this frame (2 = one retry after a busy reply)"),
     Field("repeated", ("",), required=False, lo=0, hi=1,
           desc="v1: the 12 data bytes equal the previous frame's. A FACT about the bytes, not proof that the sensor "
                "stopped: a still, quantised signal also repeats by chance"),
     Field("stale", ("",), required=False, lo=0, hi=1,
           desc="v1: rejected by a freshness rule (slow read, gap, late use, or a repeated frame first read longer "
                "ago than the stale limit). A rule outcome, not confirmed stale sensor data"),
     Field("age", ("ms", "s"), required=False, lo=0.0,
           desc="v1: time from the read start of the frame's FIRST read to its use (the sensor's own measurement "
                "time is unknown, so the true age is larger)"),
     Field("omega", ("rad_s", "rpm"), required=False,
           desc="v1: wheel speed used by the controller (NOT from the IMU); empty when unavailable"),
     Field("omega_ok", ("",), required=False, lo=0, hi=1,
           desc="v1: 1 = a wheel-speed value was available (see meta omega_source; it may be an ASSUMED value)")),
    COMMON_META + ("sensor_model", "filter", "sample_rate_hz", "positive_lean", "balancing_axis", "upright_reference"),
    100.0,
    ("positive_lean: 'right' or 'left' as seen from BEHIND the prototype; theta > 0 for that lean.",
     "theta_dot must be the time derivative of theta (same sign); state its unit in the header.",
     "t is when the read started; t_avail (optional) is when it finished. A sample whose data was already older "
     "than the stale limit when it became available is not used.",
     "v1 metadata: transport ('uart' or 'i2c'); mapping_verified (false until the IMU is mounted (#70/#75) and the "
     "direction is checked (#84)); mapping_status (text); omega_source ('unavailable', 'encoder' or an ASSUMED "
     "value, stated as such); stale_limit_s and stale_limit_status ('provisional (#89)' until the safety review).",
     "v1 text column `flag`: the reason a row is not usable (empty when valid = 1)."),
    version="v1", accepted_versions=("v0", "v1"), meta_required_by_version={"v1": IMU_V1_META},
    text_columns=("flag",))

IMU_STREAM_V0_FIELDS = IMU_STREAM.fields[:12]       # t ... gz: the v0 columns (known-angle and sweep files keep them)

IMU_FRAME = Contract(
    "imu_frame", "#71", "Yousef (#68-#71): the Raspberry Pi acquisition (pi_tools/bno055_uart_diag.py)",
    "Raw BNO055 frames as acquired, one row per 10 ms control slot (Layer A of the #71 agreement). Sensor frame, "
    "not the bicycle frame: nothing here says which axis is the lean.",
    (SEQ,
     Field("t_sched", ("s",), required=False, desc="scheduled start of the slot (monotonic)"),
     Field("t_start", ("s",), desc="request sent (monotonic); the data is at least this old"),
     Field("t_end", ("s",), desc="data available to the program, after a retry if any (monotonic)"),
     Field("read", ("ms",), required=False, lo=0.0, desc="t_end - t_start"),
     Field("late", ("ms",), required=False, desc="start delay after t_sched"),
     Field("skipped", ("",), required=False, lo=0, desc="slots skipped before this one"),
     Field("acq_ok", ("",), lo=0, hi=1, desc="1 = complete, well-formed reply (0xBB, 12 bytes); NOT a check of "
                                            "the values"),
     Field("attempts", ("",), required=False, lo=1, hi=2, desc="2 = one retry after 0xEE 0x07"),
     Field("gyro_x", ("dps", "deg_s", "rad_s"), required=False, lo=-2000 * math.pi / 180, hi=2000 * math.pi / 180),
     Field("gyro_y", ("dps", "deg_s", "rad_s"), required=False, lo=-2000 * math.pi / 180, hi=2000 * math.pi / 180),
     Field("gyro_z", ("dps", "deg_s", "rad_s"), required=False, lo=-2000 * math.pi / 180, hi=2000 * math.pi / 180),
     Field("heading", ("deg", "rad"), required=False, lo=0.0, hi=2 * math.pi),
     Field("roll", ("deg", "rad"), required=False, lo=-math.pi / 2, hi=math.pi / 2),
     Field("pitch", ("deg", "rad"), required=False, lo=-math.pi, hi=math.pi),
     Field("suspect", ("",), required=False, lo=0, hi=1, desc="the logger's bit-pattern screen (a hint, not proof)"),
     Field("same_as_prev", ("",), required=False, lo=0, hi=1,
           desc="12 bytes equal the previous frame's (identical values, not confirmed stale data)"),
     Field("cal_read", ("",), required=False, lo=0, hi=1), Field("cal", ("ms",), required=False),
     Field("cal_sys", ("",), required=False), Field("cal_gyro", ("",), required=False),
     Field("cal_accel", ("",), required=False), Field("cal_mag", ("",), required=False)),
    ("interface", "port", "baud", "clock", "rate_hz_target", "retry_overrun"),
    100.0,
    ("raw_hex (text): the 12 data bytes of registers 0x14-0x1F as hex: gyro X, Y, Z, heading, roll, pitch, signed "
     "little-endian 16-bit, 16 LSB per deg/s or degree (UNIT_SEL 0x80). Empty when acq_ok = 0.",
     "error / first_error (text): the failed reply, and the busy reply that was retried.",
     "The sensor publishes on its own clock (about 99.3 Hz measured, 100 Hz +-1 % datasheet); it does not report "
     "when it measured the values.",
     "This is the format of the Test U4 recordings; their metadata comes from the logger, so the common metadata "
     "keys are not required here."),
    version="v1", accepted_versions=("v1",),
    text_columns=("raw_hex", "error", "first_error", "flags", "phase", "cal_error"))

IMU_KNOWN_ANGLES = Contract(
    "imu_known_angles", "#69, #82", "Yousef (#69)",
    "Readings held at known reference angles (at least 10 per position: 0, +5, -5 deg).",
    IMU_STREAM_V0_FIELDS + (Field("reference", ("deg", "rad"), lo=-math.pi / 2, hi=math.pi / 2,
                               desc="reference angle from the fixture or inclinometer"),),
    IMU_STREAM.meta_required + ("reference_instrument",), 100.0)

IMU_SWEEP = Contract(
    "imu_sweep", "#82", "Yousef (#69)",
    "Slow manual tilt 0 -> +5 -> 0 -> -5 -> 0 deg (lean-rate unit and sign check).",
    IMU_STREAM_V0_FIELDS, IMU_STREAM.meta_required, 100.0)

COMMAND_LOG = Contract(
    "command_log", "#83, #84", "controller side (malhuwaivi-lab)",
    "Controller commands computed from measured tilt with the MOTOR DISABLED.",
    (T, SEQ, Field("theta", ("deg", "rad")), Field("theta_dot", ("deg_s", "rad_s")),
     Field("raw", ("duty",), lo=-1.0, hi=1.0, desc="controller output before the gate"),
     Field("sent", ("duty",), lo=-1.0, hi=1.0, desc="gated command (what would be sent; 0 when latched)"),
     Field("actuated", ("duty",), lo=0.0, hi=0.0, desc="command reaching the driver: always 0 (motor disabled)"),
     Field("latched", ("",), lo=0, hi=1),
     Field("called", ("",), required=False, lo=0, hi=1,
           desc="v1: 1 = the controller was evaluated in this slot (its output may still be rejected, for example "
                "a non-finite output that latches the gate); 0 = not evaluated (acquiring, latched, or no "
                "controller). Recorded where the call happens, not inferred from the output"),
     Field("infer", ("ms",), required=False, lo=0.0,
           desc="v1: measured duration of that controller evaluation (the numpy forward pass, perf_counter on the "
                "computer running the loop); empty when called = 0. Not a motor-response or end-to-end delay"),
     Field("t_cmd", ("s",), required=False,
           desc="v1: monotonic time at which the slot's command was decided (after acquisition, validation, "
                "inference and the gate; before logging), same clock as t")),
    COMMON_META + ("controller", "command_limit", "rate_limit_per_step", "motor_enabled"), 100.0,
    ("v1 metadata: input_source ('serial' = the normal serial-port code path, 'injected' = a port supplied by the "
     "caller, for example a mock: SYNTHETIC) and provenance_basis (a software-reported code path, NOT independent "
     "proof of physical hardware).",
     "v0 files (no called, infer, t_cmd) stay valid; there a controller call can only be inferred from a logged "
     "theta."),
    version="v1", accepted_versions=("v0", "v1"), meta_required_by_version={"v1": ("input_source",
                                                                                   "provenance_basis")})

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

CONTRACTS = {c.name: c for c in (IMU_FRAME, IMU_STREAM, IMU_KNOWN_ANGLES, IMU_SWEEP, COMMAND_LOG, MOTOR_RUN,
                                  TIMING_TRIAL, BALANCE_LOG)}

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
    L = [f"# Data contracts (PROPOSED, to be agreed with the data owners)", "",
         "Generated from `hwprep/contracts.py`. One CSV per run with a header row; column names carry their unit "
         "(`<quantity>_<unit>`); a metadata sidecar `<file>.meta.json` holds the listed keys. Timestamps come from one "
         "monotonic clock. Converted to SI on load.", "",
         "Common metadata: " + ", ".join(f"`{k}`" for k in COMMON_META) + " (`synthetic` must be false for real data).", ""]
    for c in CONTRACTS.values():
        L += [f"## `{c.name}` {c.version} ({c.issues}; data from {c.owner})", "", c.description, "",
              f"Nominal rate: {c.nominal_rate_hz:g} Hz." if c.nominal_rate_hz else "One row per trial.", "",
              "| Column | Accepted units | Required | Plausible range (SI) | Meaning |", "|---|---|---|---|---|"]
        for f in c.fields:
            names = ", ".join(f"`{f.name}_{u}`" if u else f"`{f.name}`" for u in f.units)
            rng = "" if (f.lo == -math.inf and f.hi == math.inf) else f"{f.lo:g} to {f.hi:g}"
            L.append(f"| {f.name} | {names} | {'yes' if f.required else 'no'} | {rng} | {f.desc} |")
        extra = [k for k in c.meta_required if k not in COMMON_META]
        L += ["", "Metadata: " + ", ".join(f"`{k}`" for k in extra) + "."]
        for v, keys in c.meta_required_by_version.items():
            L += [f"Also required in {v} files: " + ", ".join(f"`{k}`" for k in keys) + "."]
        if len(c.accepted_versions) > 1:
            L += [f"Accepted versions: {', '.join(c.accepted_versions)} (files of an earlier version stay valid)."]
        if c.text_columns:
            L += ["Text columns (kept as text): " + ", ".join(f"`{k}`" for k in c.text_columns) + "."]
        L += [f"- {n}" for n in c.notes] + [""]
    return "\n".join(L) + "\n"
