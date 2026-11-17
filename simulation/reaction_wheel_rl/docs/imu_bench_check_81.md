# IMU bench check and suspicious readings (#81)

**Status: #81 is not complete.** #81 needs the controller to log live tilt readings at about 100 Hz for at least
60 s, with missing samples identified. That needs the IMU mounted on the bicycle (#70, #75), the verified axis
mapping (#69) and the readings connected to the controller (#71). This note covers the part I could do now: finding
bad readings in real IMU data.

## What I added

- `hwprep/imu.py` `find_spikes`: finds a single reading that jumps far from both neighbours while the neighbours
  agree. Ramps, steps and smooth fast motion are never flagged. Angles are compared across the +-180 deg wrap.
- The #81 stream check (`hwprep.py imu`) lists these readings under `spikes` and no longer counts them as usable.
  It looks only at usable samples, so a missing neighbour cannot hide a spike.
- `hwprep.py imu-bench FILE.csv ...`: a quality check for raw bench files in the sensor frame. For each phase it
  reports the sample rate, missing readings (`valid = 0`), gaps inside the phase and suspicious readings. It also
  reports the calibration status and the pauses between phases (those are part of the test, not dropped samples).
  A reading is suspicious when it is an isolated jump, or when it is outside what the sensor can produce (an angle
  beyond +-360 deg, a rate beyond +-2000 deg/s, the largest BNO055 gyro range; to be confirmed against Yousef's sensor settings).
- It reads the file only. It never repairs, changes or drops a reading, and never turns roll, pitch or gyro axes into
  a lean angle. A file without a `<file>.meta.json` is reported as a recorded file; test fixtures carry
  `"synthetic": true` and are reported as SYNTHETIC.
- Thresholds are in `configs/hwprep_v0.toml` (`spike_jump_deg`, `spike_jump_deg_s`, `bench_angle_limit_deg`,
  `bench_rate_limit_dps`).
- `tests/test_hwprep_81_bench.py`: 10 tests on synthetic files.

**Limits of the jump test.** Two bad readings in a row, a bad first or last reading, and a value that alternates
every sample (for example +-12 deg at 50 Hz) are not told apart from real data by the jump test. The range check
catches the first two when the values are beyond the sensor range. Alternation at the sample rate is flagged, which
is acceptable for a bicycle lean but should be kept in mind for vibration tests.

## Yousef's BNO055 bench recording (2026-11-15)

Yousef shared two files from a bench test without the bicycle (`IMUPLUS_MODE`). They are not in the repository.

```
.venv/bin/python scripts/hwprep.py imu-bench <path>/imu_bench_20261115_075104.csv <path>/imu_bench_20261115_075017.csv
```

| Check | Result |
|---|---|
| Rows | 4,723 in six 8 s phases (49 s in total); 4,705 valid, 18 with `valid = 0` |
| Valid sample rate per phase | 96.6 to 98.7 Hz (matches Yousef's figures) |
| Timing | timestamps increase; longest stretch without a gap is 8 s; pauses of 1,070 ms and 20 to 31 ms between phases; 12 gaps of 15 to 28 ms inside phases (about one missed reading each) |
| Suspicious readings | 5, each with `valid = 1`, each an isolated jump and outside the sensor range (table below) |
| Calibration status | `cal_gyro` mostly 3; `cal_accel` 0 to 1 (2 in only a few rows); `cal_system` switches between 0 and 2 throughout |
| Second file (`075017`) | header only, no data |

| Timestamp (ms) | Phase | Column | Value | Neighbours | Value if bit 15 had flipped |
|---|---|---|---|---|---|
| 40816.202 | tilt_right | roll_deg | -2042.06 | 5.94, 5.94 | 5.94 |
| 41501.008 | tilt_right | gyro_y_dps | -2035.06 | 11.63, 15.50 | 12.94 |
| 63568.518 | fast_rotation | gyro_x_dps | -2044.00 | 5.81, 1.69 | 4.00 |
| 65987.328 | return_upright | gyro_x_dps | 2034.38 | -14.00, -13.00 | -13.63 |
| 66715.530 | return_upright | gyro_x_dps | -2035.63 | 13.25, 14.13 | 12.38 |

**What they indicate.** A roll change of about 2,048 deg within 10 ms and back, or a rate beyond the gyro's range,
is not real motion. So these are bad readings that the logging marked as valid. In all five, flipping bit 15 of the
16-bit value gives a number close to the neighbours. **That is a hypothesis about the cause, not a confirmed
mechanism.** It needs checking in the reading and logging code (for example I2C read errors or the conversion of the
two register bytes to a signed value). The software only reports the hypothetical value; it never uses it to repair
data.

**What this recording cannot show.** It is in the sensor frame, so it says nothing about the bicycle's lean angle,
lean rate, sign or upright reference. No phase is 60 s long, and the controller did not log it. It meets no #64,
#81 or #82 criterion. It is fine for preliminary sensor-quality checks: sample rate, missing and bad readings,
calibration status and noise.

## Interface to PPO v2

PPO v2 has six inputs: lean angle `theta` (rad, divided by 0.2618), lean rate `theta_dot` (rad/s, divided by 5.0),
wheel speed (rad/s, from the encoder, not the IMU) and the last three sent commands. Each input is clipped to +-5.
The controller runs at 100 Hz.

The existing `imu_stream` contract can provide both IMU signals: `theta` and `theta_dot` in degrees or radians,
converted to SI on load, with `t`, `seq` and `valid`. Its metadata already asks for `balancing_axis`,
`positive_lean` and `upright_reference`. **No interface change is needed**, so the PPO v2 handoff, its normalisation,
weights and commands stay as they are. What is missing is the axis mapping, which only Yousef can supply after
mounting. I have not assumed one.

Yousef's current file does not load as `imu_stream` yet:

- `timestamp_ms` would become `t_ms`, and `seq` should be added.
- `theta_deg` and `theta_dot_deg_s` come from the mapped lean axis after mounting.
- Gyro units are written as `deg_s`, not `dps`.
- The `<file>.meta.json` metadata file is needed.

Extra columns such as `phase` and `cal_*` are allowed; the loader ignores them with a warning.

## Handling bad readings before they reach the controller (proposal for the team's safety review, #89)

I fed one corrupted lean-rate reading through the existing motor-off path in simulation (motor disabled). Both PPO
v2 and LQR asked for the full negative command (-1.0) for that step. The rate limit of 0.1 per step cut the command
that would have been sent to one 0.1 dip, followed by a ripple of about 0.1 for five steps. The gate did not latch,
because nothing marked the reading as bad.

| Reading | How to recognise it on the controller (causal, no future samples) | Proposed action |
|---|---|---|
| Missing | `valid = 0`, NaN, or no new sample this cycle | Do not use it. The existing gate latches the command to 0 (safety plan, section 3). |
| Late or stale | sample older than 2 control periods (20 ms at 100 Hz) | Latch, as in the safety plan and `stale_periods = 2`. |
| Out of range | outside the sensor range or the lean limits | Treat as invalid and latch (the safety plan already lists "out of range"; the gate does not check range yet). |
| Suspicious jump | differs from the last accepted reading by more than a set threshold | Treat as missing. If several readings in a row are rejected, latch. |

Two points for the team: the live controller cannot use the "both neighbours" test because it has no next sample,
so it needs the causal checks above. And at the bench rate of 5 bad readings in 49 s, latching on each one would stop
the motor about every 10 s, so the cause should be fixed on the IMU side, not only filtered. I have not changed the
command gate, the safety rules or the PPO v2 handoff.

## What I need from Yousef

- The axis mapping after mounting: which sensor axis is the lean axis, and the sign for left and right lean.
- A check of the reading and logging code for the 5 suspicious readings.
- Gyro units: the file header says deg/s (`_dps`), and the #68 comment says rad/s.
- The calibration procedure and saved offsets, given that `cal_accel` and `cal_system` stay low.
- A clean repeat recording of at least 60 s at about 100 Hz. After mounting, it should be in the `imu_stream` format
  (`docs/data_contracts_v0.md`).
