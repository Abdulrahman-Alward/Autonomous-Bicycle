# Data contracts (PROPOSED, to be agreed with the data owners)

Generated from `hwprep/contracts.py`. One CSV per run with a header row; column names carry their unit (`<quantity>_<unit>`); a metadata sidecar `<file>.meta.json` holds the listed keys. Timestamps come from one monotonic clock. Converted to SI on load.

Common metadata: `contract`, `contract_version`, `synthetic`, `source`, `date`, `clock` (`synthetic` must be false for real data).

## `imu_frame` v1 (#71; data from Yousef (#68-#71): the Raspberry Pi acquisition (pi_tools/bno055_uart_diag.py))

Raw BNO055 frames as acquired, one row per 10 ms control slot (Layer A of the #71 agreement). Sensor frame, not the bicycle frame: nothing here says which axis is the lean.

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| t_sched | `t_sched_s` | no |  | scheduled start of the slot (monotonic) |
| t_start | `t_start_s` | yes |  | request sent (monotonic); the data is at least this old |
| t_end | `t_end_s` | yes |  | data available to the program, after a retry if any (monotonic) |
| read | `read_ms` | no | 0 to inf | t_end - t_start |
| late | `late_ms` | no |  | start delay after t_sched |
| skipped | `skipped` | no | 0 to inf | slots skipped before this one |
| acq_ok | `acq_ok` | yes | 0 to 1 | 1 = complete, well-formed reply (0xBB, 12 bytes); NOT a check of the values |
| attempts | `attempts` | no | 1 to 2 | 2 = one retry after 0xEE 0x07 |
| gyro_x | `gyro_x_dps`, `gyro_x_deg_s`, `gyro_x_rad_s` | no | -34.9066 to 34.9066 |  |
| gyro_y | `gyro_y_dps`, `gyro_y_deg_s`, `gyro_y_rad_s` | no | -34.9066 to 34.9066 |  |
| gyro_z | `gyro_z_dps`, `gyro_z_deg_s`, `gyro_z_rad_s` | no | -34.9066 to 34.9066 |  |
| heading | `heading_deg`, `heading_rad` | no | 0 to 6.28319 |  |
| roll | `roll_deg`, `roll_rad` | no | -1.5708 to 1.5708 |  |
| pitch | `pitch_deg`, `pitch_rad` | no | -3.14159 to 3.14159 |  |
| suspect | `suspect` | no | 0 to 1 | the logger's bit-pattern screen (a hint, not proof) |
| same_as_prev | `same_as_prev` | no | 0 to 1 | 12 bytes equal the previous frame's (identical values, not confirmed stale data) |
| cal_read | `cal_read` | no | 0 to 1 |  |
| cal | `cal_ms` | no |  |  |
| cal_sys | `cal_sys` | no |  |  |
| cal_gyro | `cal_gyro` | no |  |  |
| cal_accel | `cal_accel` | no |  |  |
| cal_mag | `cal_mag` | no |  |  |

Metadata: `interface`, `port`, `baud`, `rate_hz_target`, `retry_overrun`.
Text columns (kept as text): `raw_hex`, `error`, `first_error`, `flags`, `phase`, `cal_error`.
- raw_hex (text): the 12 data bytes of registers 0x14-0x1F as hex: gyro X, Y, Z, heading, roll, pitch, signed little-endian 16-bit, 16 LSB per deg/s or degree (UNIT_SEL 0x80). Empty when acq_ok = 0.
- error / first_error (text): the failed reply, and the busy reply that was retried.
- The sensor publishes on its own clock (about 99.3 Hz measured, 100 Hz +-1 % datasheet); it does not report when it measured the values.
- This is the format of the Test U4 recordings; their metadata comes from the logger, so the common metadata keys are not required here.

## `imu_stream` v1 (#71, #81, #82; data from Yousef (#68-#71); v1 rows are written by the controller side from imu_frame)

Lean and lean rate as the controller uses them (Layer B of the #71 agreement), one row per control slot.

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| t_avail | `t_avail_s`, `t_avail_ms`, `t_avail_us` | no |  | when the sample became available to the controller (end of the sensor read), same clock as t; not the moment the sensor measured it |
| theta | `theta_deg`, `theta_rad` | yes | -1.5708 to 1.5708 | lean, upright = 0, sign per meta positive_lean (PROVISIONAL until mounting and #84); empty when valid = 0 |
| theta_dot | `theta_dot_deg_s`, `theta_dot_rad_s` | yes | -50 to 50 | lean rate about the balancing axis, same sign as theta (PROVISIONAL axis); empty when valid = 0 |
| valid | `valid` | no | 0 to 1 | 1 = usable IMU sample: passed every IMU check on the controller side; 0 = not used (sensor fault, failed read, stale, out of range, flagged). Wheel-speed availability is separate (omega_ok). In v0 files: 0 = sensor reported a fault |
| ax | `ax_m_s2`, `ax_g` | no |  |  |
| ay | `ay_m_s2`, `ay_g` | no |  |  |
| az | `az_m_s2`, `az_g` | no |  |  |
| gx | `gx_rad_s`, `gx_deg_s` | no |  |  |
| gy | `gy_rad_s`, `gy_deg_s` | no |  |  |
| gz | `gz_rad_s`, `gz_deg_s` | no |  |  |
| attempts | `attempts` | no | 1 to 2 | v1: UART requests for this frame (2 = one retry after a busy reply) |
| repeated | `repeated` | no | 0 to 1 | v1: the 12 data bytes equal the previous frame's. A FACT about the bytes, not proof that the sensor stopped: a still, quantised signal also repeats by chance |
| stale | `stale` | no | 0 to 1 | v1: rejected by a freshness rule (slow read, gap, late use, or a repeated frame first read longer ago than the stale limit). A rule outcome, not confirmed stale sensor data |
| age | `age_ms`, `age_s` | no | 0 to inf | v1: time from the read start of the frame's FIRST read to its use (the sensor's own measurement time is unknown, so the true age is larger) |
| omega | `omega_rad_s`, `omega_rpm` | no |  | v1: wheel speed used by the controller (NOT from the IMU); empty when unavailable |
| omega_ok | `omega_ok` | no | 0 to 1 | v1: 1 = a wheel-speed value was available (see meta omega_source; it may be an ASSUMED value) |

Metadata: `sensor_model`, `filter`, `sample_rate_hz`, `positive_lean`, `balancing_axis`, `upright_reference`.
Also required in v1 files: `transport`, `mapping_verified`, `mapping_status`, `omega_source`, `stale_limit_s`, `stale_limit_status`.
Accepted versions: v0, v1 (files of an earlier version stay valid).
Text columns (kept as text): `flag`.
- positive_lean: 'right' or 'left' as seen from BEHIND the prototype; theta > 0 for that lean.
- theta_dot must be the time derivative of theta (same sign); state its unit in the header.
- t is when the read started; t_avail (optional) is when it finished. A sample whose data was already older than the stale limit when it became available is not used.
- v1 metadata: transport ('uart' or 'i2c'); mapping_verified (false until the IMU is mounted (#70/#75) and the direction is checked (#84)); mapping_status (text); omega_source ('unavailable', 'encoder' or an ASSUMED value, stated as such); stale_limit_s and stale_limit_status ('provisional (#89)' until the safety review).
- v1 text column `flag`: the reason a row is not usable (empty when valid = 1).

## `imu_known_angles` v0 (#69, #82; data from Yousef (#69))

Readings held at known reference angles (at least 10 per position: 0, +5, -5 deg).

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| t_avail | `t_avail_s`, `t_avail_ms`, `t_avail_us` | no |  | when the sample became available to the controller (end of the sensor read), same clock as t; not the moment the sensor measured it |
| theta | `theta_deg`, `theta_rad` | yes | -1.5708 to 1.5708 | lean, upright = 0, sign per meta positive_lean (PROVISIONAL until mounting and #84); empty when valid = 0 |
| theta_dot | `theta_dot_deg_s`, `theta_dot_rad_s` | yes | -50 to 50 | lean rate about the balancing axis, same sign as theta (PROVISIONAL axis); empty when valid = 0 |
| valid | `valid` | no | 0 to 1 | 1 = usable IMU sample: passed every IMU check on the controller side; 0 = not used (sensor fault, failed read, stale, out of range, flagged). Wheel-speed availability is separate (omega_ok). In v0 files: 0 = sensor reported a fault |
| ax | `ax_m_s2`, `ax_g` | no |  |  |
| ay | `ay_m_s2`, `ay_g` | no |  |  |
| az | `az_m_s2`, `az_g` | no |  |  |
| gx | `gx_rad_s`, `gx_deg_s` | no |  |  |
| gy | `gy_rad_s`, `gy_deg_s` | no |  |  |
| gz | `gz_rad_s`, `gz_deg_s` | no |  |  |
| reference | `reference_deg`, `reference_rad` | yes | -1.5708 to 1.5708 | reference angle from the fixture or inclinometer |

Metadata: `sensor_model`, `filter`, `sample_rate_hz`, `positive_lean`, `balancing_axis`, `upright_reference`, `reference_instrument`.

## `imu_sweep` v0 (#82; data from Yousef (#69))

Slow manual tilt 0 -> +5 -> 0 -> -5 -> 0 deg (lean-rate unit and sign check).

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| t_avail | `t_avail_s`, `t_avail_ms`, `t_avail_us` | no |  | when the sample became available to the controller (end of the sensor read), same clock as t; not the moment the sensor measured it |
| theta | `theta_deg`, `theta_rad` | yes | -1.5708 to 1.5708 | lean, upright = 0, sign per meta positive_lean (PROVISIONAL until mounting and #84); empty when valid = 0 |
| theta_dot | `theta_dot_deg_s`, `theta_dot_rad_s` | yes | -50 to 50 | lean rate about the balancing axis, same sign as theta (PROVISIONAL axis); empty when valid = 0 |
| valid | `valid` | no | 0 to 1 | 1 = usable IMU sample: passed every IMU check on the controller side; 0 = not used (sensor fault, failed read, stale, out of range, flagged). Wheel-speed availability is separate (omega_ok). In v0 files: 0 = sensor reported a fault |
| ax | `ax_m_s2`, `ax_g` | no |  |  |
| ay | `ay_m_s2`, `ay_g` | no |  |  |
| az | `az_m_s2`, `az_g` | no |  |  |
| gx | `gx_rad_s`, `gx_deg_s` | no |  |  |
| gy | `gy_rad_s`, `gy_deg_s` | no |  |  |
| gz | `gz_rad_s`, `gz_deg_s` | no |  |  |

Metadata: `sensor_model`, `filter`, `sample_rate_hz`, `positive_lean`, `balancing_axis`, `upright_reference`.

## `command_log` v1 (#83, #84; data from controller side (malhuwaivi-lab))

Controller commands computed from measured tilt with the MOTOR DISABLED.

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| theta | `theta_deg`, `theta_rad` | yes |  |  |
| theta_dot | `theta_dot_deg_s`, `theta_dot_rad_s` | yes |  |  |
| raw | `raw_duty` | yes | -1 to 1 | controller output before the gate |
| sent | `sent_duty` | yes | -1 to 1 | gated command (what would be sent; 0 when latched) |
| actuated | `actuated_duty` | yes | 0 to 0 | command reaching the driver: always 0 (motor disabled) |
| latched | `latched` | yes | 0 to 1 |  |
| called | `called` | no | 0 to 1 | v1: 1 = the controller was evaluated in this slot (its output may still be rejected, for example a non-finite output that latches the gate); 0 = not evaluated (acquiring, latched, or no controller). Recorded where the call happens, not inferred from the output |
| infer | `infer_ms` | no | 0 to inf | v1: measured duration of that controller evaluation (the numpy forward pass, perf_counter on the computer running the loop); empty when called = 0. Not a motor-response or end-to-end delay |
| t_cmd | `t_cmd_s` | no |  | v1: monotonic time at which the slot's command was decided (after acquisition, validation, inference and the gate; before logging), same clock as t |

Metadata: `controller`, `command_limit`, `rate_limit_per_step`, `motor_enabled`.
Also required in v1 files: `input_source`, `provenance_basis`.
Accepted versions: v0, v1 (files of an earlier version stay valid).
- v1 metadata: input_source ('serial' = the normal serial-port code path, 'injected' = a port supplied by the caller, for example a mock: SYNTHETIC) and provenance_basis (a software-reported code path, NOT independent proof of physical hardware).
- v0 files (no called, infer, t_cmd) stay valid; there a controller call can only be inferred from a logged theta.

## `motor_run` v0 (#62, #86, #88; data from Abdullah (#62/#63) via #86)

Bench motor run with the BODY CLAMPED: command, wheel speed, current, supply voltage.

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| cmd | `cmd_duty`, `cmd_pwm` | yes | -1 to 1 | signed command; positive = controller's positive command |
| omega | `omega_rad_s`, `omega_rpm`, `omega_counts` | yes | -2000 to 2000 | wheel speed relative to the body |
| i | `i_A`, `i_mA` | no | -50 to 50 | motor current |
| v | `v_V` | no | 0 to 60 | supply voltage at the driver |

Metadata: `run_id`, `test_type`, `body_clamped`, `supply_V`, `driver`, `motor`, `driver_zero_duty`, `sample_rate_hz`.
- test_type: step, ramp, reversal, hold or spin_down (spin_down: power removed, driver coasting). Real bench runs use steps, slow ramps, single reversals and spin-downs only, never rapidly alternating commands; the value prbs exists only for synthetic software tests.
- driver_zero_duty: 'brake' or 'coast' (what the driver does at duty 0).
- optional meta 'split': 'calibration' or 'validation' (otherwise assigned by run_id, never by sample).

## `timing_trials` v0 (#87; data from measurement (#87) with Yousef and Abdullah)

One row per timing trial: when the sensor sampled, when the controller produced the command, when the driver output / motor current responded.

One row per trial.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| trial | `trial` | yes | 0 to inf |  |
| t_sensor | `t_sensor_s`, `t_sensor_ms`, `t_sensor_us` | yes |  | time the IMU sample was taken |
| t_command | `t_command_s`, `t_command_ms`, `t_command_us` | yes |  | time the controller emitted the command for that sample |
| t_response | `t_response_s`, `t_response_ms`, `t_response_us` | no |  | time the driver output or current first responded |

Metadata: `control_period_s`, `method`.
- At least 20 trials (#87). All three times from the same clock or with a stated, measured offset.

## `balance_log` v0 (#73, #90, #91, #92; data from Yousef (#73) logs; controller side compares controllers)

One powered balancing attempt (only under the approved #89 procedure).

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| theta | `theta_deg`, `theta_rad` | yes | -1.5708 to 1.5708 |  |
| theta_dot | `theta_dot_deg_s`, `theta_dot_rad_s` | no |  |  |
| cmd | `cmd_duty`, `cmd_pwm` | yes | -1 to 1 |  |
| omega | `omega_rad_s`, `omega_rpm` | no |  |  |
| i | `i_A`, `i_mA` | no |  | signed MOTOR current |
| v | `v_V` | no |  | supply voltage at the driver |

Metadata: `trial_id`, `controller`, `safety_checks_confirmed`, `tether`, `start_angle_deg`, `outcome`.
- outcome: 'success', 'fall', 'safe_stop' or 'aborted' as labelled by the test team.

