# BNO055 to PPO v2 sensor path (offline, motor disabled)

> The UART frame path (Test U4 format, repeated-frame rule, live loop) is in [uart_link.md](uart_link.md).

**Status: software preparation only.** There is no assembled bicycle prototype. Nothing here is approved for powered
operation. The lean mapping is a provisional bench mapping from Yousef's breadboard test. It is not a verified
bicycle-frame measurement.

## What I built

| Part | File | What it does |
|---|---|---|
| Offline anomaly check | `hwprep/imu.py` (`bench_report`, `find_bit_errors`) | Reads a raw bench CSV and reports missing rows, gaps, out-of-range values, isolated jumps and bit-error patterns. Compares its findings with the logger's `suspect` flag and the raw gyro bytes. Never changes a value. |
| Provisional mapping | `hwprep/bno055.py` (`Bno055Mapping`) | `lean = sign * radians(wrap(pitch_zero - pitch))`, `lean_rate = sign * radians(gyro_x_dps)`. `sign = +1` is right lean positive; `-1` flips both signals together. It refuses to be marked verified. |
| Causal validator | `hwprep/bno055.py` (`CausalValidator`) | Checks each sample using only the current and earlier samples, as a live controller would. |
| Motor-off pipeline | `hwprep/bno055.py` (`MotorOffPipeline`) | IMU sample -> validator -> six-input observation -> controller -> existing `CommandGate` (motor always disabled). |
| Converter | `hwprep/bno055.py` (`convert_bench_file`) | Writes an `imu_stream` file. Flagged rows get `valid = 0` and an empty lean; the raw values and the reason stay in extra columns. |
| CLI | `scripts/hwprep.py` | `imu-bench`, `bno055-convert`, `bno055-replay`. |
| Tests | `tests/test_hwprep_bno055.py`, `tests/test_hwprep_81_bench.py` | Synthetic fixtures for every case. Recorded-data tests only read Yousef's files and skip if the files are missing or changed. |

## The six PPO v2 inputs

The order and scaling come from the training environment (`rwrl/env.py`, `configs/train_ppo_v2.toml`) and are not
changed:

| # | Input | Scale | Source |
|---|---|---|---|
| 1 | lean angle theta (rad) | / 0.2618 (15 deg) | IMU, through the provisional mapping and the validator |
| 2 | lean rate theta_dot (rad/s) | / 5.0 | IMU gyro X, through the same mapping and validator |
| 3 | wheel speed relative to the body (rad/s) | / 419.58 | the motor encoder (Abdullah, #55/#58); with the motor off the wheel is at rest, so the replay uses 0 and says so |
| 4-6 | last three SENT commands, newest first | none | the `CommandGate` history (after clamp and rate limit), not the IMU |

All inputs are clipped to +-5. A test checks that the pipeline's observation equals both the training
environment's `_obs` and the handoff's `build_observation` for the same values.

The existing `imu_stream` contract already accepts `theta_rad` and `theta_dot_rad_s`, so there is no interface
change. The converter fills its metadata (`positive_lean`, `balancing_axis`, `upright_reference`) with the
provisional values and adds `mapping_verified: false`.

## Offline detection and causal validation are different

**Offline (`bench_report`, used by the converter)** can look at the samples before and after a reading. It flags:
- values outside what the sensor can produce (angle beyond +-360 deg, gyro beyond +-2000 deg/s);
- isolated jumps (more than 10 deg or 200 deg/s from both agreeing neighbours);
- the **bit pattern**: a reading that differs from two agreeing neighbours (within 1 unit), where flipping bit 7
  (8 units) and/or bit 15 (2048 units) of its 16-bit code puts it back between them. A step that stays, a ramp,
  fast motion and values off the 1/16 grid are never flagged.

The test looks at windows of up to 5 readings between two outer readings that agree. Each reading inside must either
agree with them (clean) or agree after a bit flip (suspected error). Wider windows are checked first, so a clean
reading between two bad ones is not flagged, and a known bad reading is never used as an outer reading. This finds
several bad readings in a row, for example pitch 8.125 twice at rest (rows 372-373 of the repeat recording), and
mixed groups such as rate-test rows 460-464 (8.06, 0.06, 8.0, 8.0, 8.0, where the 0.06 is clean).

The bit pattern is a finding, not a proven cause. A short change of exactly 8 units that comes
straight back is reported as a suspected bit error. It is flagged, never removed or repaired. The converter's
`valid` flags use these offline checks, which look at later samples too; its metadata says so. For the real-time
view use `bno055-replay`.

**Causal (`CausalValidator`)** sees only the past. It rejects:
- non-finite, repeated or backwards timestamps;
- a gap of more than 2 control periods (20 ms) since the previous sample, or a sample older than that when used;
- `valid = 0`, the logger's `suspect` flag and non-finite values;
- values outside the sensor range, and a lean beyond 90 deg (a plausibility check only);
- a lean change from the last accepted sample faster than 200 deg/s plus 1 deg. In 40 PPO v2 seed 2 episodes under
  its training conditions, the lean rate never went above 105 deg/s.
- a gyro change faster than 10,000 deg/s per second plus 20 deg/s. Yousef's first recording reaches about
  8,500 deg/s per second during real hand tremor.

The jump check only uses a **recent** reference, accepted at most 20 ms earlier. Without one (at start, or after a
gap, a dropout or rejected samples), the validator **re-acquires**: it accepts a sample only after 3 samples in a
row pass every other check and agree with each other within the same step limits. Before this rule:
- a corrupted first sample was trusted;
- the jump allowance grew while samples were rejected (40 ms gave 9 deg, so an 8 deg error passed);
- a bad reading right after a gap was compared with an old reference and could pass.

A rejected sample is never used as the reference. In the pipeline, any rejected sample makes the existing gate latch
the command to 0 until a person resets it, and the controller is not called for that sample. The one exception is
start-up, before the sensor has ever been accepted: the command is held at 0 without a latch. All time comparisons
allow 1 us for floating-point timestamps.

## Sample timing and freshness

Each sample has two times on the Pi's monotonic clock:
- `t_s`: when the I2C read **started**;
- `t_avail_s`: when it **finished**, i.e. when the data became available to the program. The diagnostic logger
  writes it as `t_end_s`. For Yousef's repeat recording it is `t_s + read_ms`. For older files without either, it
  is unknown and `t_s` is used, as before.

Neither is the moment the sensor produced the values; that is not visible over I2C. The first bytes are read at
about `t_s`, so part of the sample is at least (use time - `t_s`) old when the controller uses it. The validator
therefore rejects:
- a read that took longer than the stale limit ("stale input (slow read)");
- a sample used more than the stale limit after its read started ("stale input (late)");
- no new data available for longer than the stale limit ("stale input (gap)");
- data that claims to be available before its read started, or used before it was available.

Before this change, the start of the read was treated as the moment the data became available. A 45 ms read that
started on time was accepted as fresh. In the repeat recording, 27 accepted samples had reads longer than 20 ms; now
there are none. The jump and re-acquisition checks still use `t_s`. The `imu_stream` contract has an optional
`t_avail` column, so older files stay valid, and the motor-off replay (`controller_io.motor_off_run`) applies the
same slow-read check when the column is present. The stale limit (2 control periods, 20 ms) stays a proposal.

## Known limits

- The offline bit test misses bad readings during fast motion and more than 5 in a row.
- An 8 deg/s gyro bit-7 error is **not** caught by the causal checks. It changes the lean-rate input by only 0.028,
  but PPO v2 is sensitive to lean rate: at upright it changes the requested command from 0.05 to 0.40 (to -0.30
  for -8 deg/s). The gate's rate limit and clamp bound what would be sent, but the error itself goes undetected.
  This is the strongest reason to fix the read errors at the source.
- Three identical bad readings in a row right after a dropout are accepted by the re-acquisition rule.
- At 40 Hz (Yousef's repeat recording), most samples arrive more than 20 ms apart and are rejected as stale. That is
  correct for a 100 Hz controller.
- The wheel-speed source must report its own freshness through its `ok` flag. The pipeline rejects a missing or
  non-finite value, but it cannot tell a frozen encoder from a real one.
- A lean beyond the trained range (15 deg) is a valid measurement, so it reaches the controller. The safety plan's
  15 deg stop rule is not implemented here.

## Still proposals, not implemented behaviour (team review, #89)

- All validator thresholds (`[bno055_validator]` in `configs/hwprep_v0.toml`), and the existing command limit and
  rate limit.
- Latching on every rejected sample. The safety plan asks for this for stale or invalid input. Whether a single
  rejected sample should instead be skipped (hold the last value for one period) is a team decision.
- The lean safety limit (15 deg) and the other safe-stop rules in the safety plan. The validator's 90 deg check is
  not a safety limit.
- Any powered use. `CommandGate` refuses `motor_enabled = True`.

## Results on Yousef's recordings (read only)

| File | Rows | Rate | Suspicious readings (rows) | Logger `suspect` |
|---|---|---|---|---|
| `imu_bench_20261115_075104.csv` | 4,723 (18 with `valid = 0`) | 96.6-98.7 Hz | 47 (47) | no column |
| `imu_bench_repeat_20261115_090305.csv` | 3,551 | 25.0-43.5 Hz | 190 (145) | 7 rows, all also found here |
| `imu_rate_test.csv` | 987 | 98.7 Hz | 21 (21) | no column |

In the repeat recording:
- The 7 logger-flagged gyro values are already wrong in the logged raw bytes. The logger computes its values from
  those same bytes, so this only rules out decoding and CSV problems. It cannot tell an error on the bus from a
  wrong value in the sensor's registers.
- At rest, pitch reads 8.125 instead of 0.125 in 26 rows (bit 7).
- The read time per sample is 19.6 ms (median) to 46 ms (95th percentile), which explains the low rate.
- On the slow sweep, the mapped lean and the integrated gyro agree (scale about 0.99), so the mapping is
  consistent in sign and units.

That supports the formula, not the physical side.

## How to run it (in `simulation/reaction_wheel_rl`)

```
.venv/bin/python scripts/hwprep.py imu-bench <Yousef>/imu_bench_repeat_20261115_090305.csv
.venv/bin/python scripts/hwprep.py bno055-convert <Yousef>/imu_bench_repeat_20261115_090305.csv --zero-phase stationary --out <new folder>/repeat_imu_stream.csv
.venv/bin/python scripts/hwprep.py imu <new folder>/repeat_imu_stream.csv
.venv/bin/python scripts/hwprep.py bno055-replay <Yousef>/imu_bench_repeat_20261115_090305.csv --zero-phase stationary --reset-after-latch
```

`--reset-after-latch` resets the gate after every latch so the whole file is checked. It is an offline analysis
option, not an operating mode. `--zero-phase stationary` uses the bench resting pitch, not a bicycle upright
reference.

## What still depends on others

- **Yousef:** fix the read errors (bit 7 and bit 15) and reach about 100 Hz. Then a ±5° reference check, saved
  calibration offsets, and the stream format (#69, #71).
- **Abdullah:** wheel-speed source and its sign, and the motor direction for a positive command (#55, #58, #86).
- **Prototype:** mounting, the axis and zero on the bicycle, the left/right check and the motor-off direction
  session (#70, #75, #72, #84). Only after that can the mapping be called verified.
