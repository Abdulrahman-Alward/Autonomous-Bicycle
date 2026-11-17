# Data contracts v0 (PROPOSED, to be agreed with the data owners)

Generated from `hwprep/contracts.py`. One CSV per run with a header row; column names carry their unit (`<quantity>_<unit>`); a metadata sidecar `<file>.meta.json` holds the listed keys. Timestamps come from one monotonic clock. Converted to SI on load.

Common metadata: `contract`, `contract_version`, `synthetic`, `source`, `date`, `clock` (`synthetic` must be false for real data).

## `imu_stream` (#71, #81, #82; data from Yousef (#68-#71))

Live or recorded tilt stream as delivered to the controller.

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| t_avail | `t_avail_s`, `t_avail_ms`, `t_avail_us` | no |  | when the sample became available to the controller (end of the sensor read), same clock as t; not the moment the sensor measured it |
| theta | `theta_deg`, `theta_rad` | yes | -1.5708 to 1.5708 | calibrated lean, upright = 0, sign per meta positive_lean |
| theta_dot | `theta_dot_deg_s`, `theta_dot_rad_s` | yes | -50 to 50 | lean rate about the balancing axis, same sign as theta |
| valid | `valid` | no | 0 to 1 | 1 = sample usable, 0 = sensor reported a fault |
| ax | `ax_m_s2`, `ax_g` | no |  |  |
| ay | `ay_m_s2`, `ay_g` | no |  |  |
| az | `az_m_s2`, `az_g` | no |  |  |
| gx | `gx_rad_s`, `gx_deg_s` | no |  |  |
| gy | `gy_rad_s`, `gy_deg_s` | no |  |  |
| gz | `gz_rad_s`, `gz_deg_s` | no |  |  |

Metadata: `sensor_model`, `filter`, `sample_rate_hz`, `positive_lean`, `balancing_axis`, `upright_reference`.
- positive_lean: 'right' or 'left' as seen from BEHIND the prototype; theta > 0 for that lean.
- theta_dot must be the time derivative of theta (same sign); state its unit in the header.
- t is when the read started; t_avail (optional) is when it finished. A sample whose data was already older than the stale limit when it became available is not used.

## `imu_known_angles` (#69, #82; data from Yousef (#69))

Readings held at known reference angles (at least 10 per position: 0, +5, -5 deg).

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| t_avail | `t_avail_s`, `t_avail_ms`, `t_avail_us` | no |  | when the sample became available to the controller (end of the sensor read), same clock as t; not the moment the sensor measured it |
| theta | `theta_deg`, `theta_rad` | yes | -1.5708 to 1.5708 | calibrated lean, upright = 0, sign per meta positive_lean |
| theta_dot | `theta_dot_deg_s`, `theta_dot_rad_s` | yes | -50 to 50 | lean rate about the balancing axis, same sign as theta |
| valid | `valid` | no | 0 to 1 | 1 = sample usable, 0 = sensor reported a fault |
| ax | `ax_m_s2`, `ax_g` | no |  |  |
| ay | `ay_m_s2`, `ay_g` | no |  |  |
| az | `az_m_s2`, `az_g` | no |  |  |
| gx | `gx_rad_s`, `gx_deg_s` | no |  |  |
| gy | `gy_rad_s`, `gy_deg_s` | no |  |  |
| gz | `gz_rad_s`, `gz_deg_s` | no |  |  |
| reference | `reference_deg`, `reference_rad` | yes | -1.5708 to 1.5708 | reference angle from the fixture or inclinometer |

Metadata: `sensor_model`, `filter`, `sample_rate_hz`, `positive_lean`, `balancing_axis`, `upright_reference`, `reference_instrument`.

## `imu_sweep` (#82; data from Yousef (#69))

Slow manual tilt 0 -> +5 -> 0 -> -5 -> 0 deg (lean-rate unit and sign check).

Nominal rate: 100 Hz.

| Column | Accepted units | Required | Plausible range (SI) | Meaning |
|---|---|---|---|---|
| t | `t_s`, `t_ms`, `t_us` | yes |  | monotonic timestamp of the sample |
| seq | `seq` | no | 0 to inf | sample counter, +1 per sample (gaps = missing samples) |
| t_avail | `t_avail_s`, `t_avail_ms`, `t_avail_us` | no |  | when the sample became available to the controller (end of the sensor read), same clock as t; not the moment the sensor measured it |
| theta | `theta_deg`, `theta_rad` | yes | -1.5708 to 1.5708 | calibrated lean, upright = 0, sign per meta positive_lean |
| theta_dot | `theta_dot_deg_s`, `theta_dot_rad_s` | yes | -50 to 50 | lean rate about the balancing axis, same sign as theta |
| valid | `valid` | no | 0 to 1 | 1 = sample usable, 0 = sensor reported a fault |
| ax | `ax_m_s2`, `ax_g` | no |  |  |
| ay | `ay_m_s2`, `ay_g` | no |  |  |
| az | `az_m_s2`, `az_g` | no |  |  |
| gx | `gx_rad_s`, `gx_deg_s` | no |  |  |
| gy | `gy_rad_s`, `gy_deg_s` | no |  |  |
| gz | `gz_rad_s`, `gz_deg_s` | no |  |  |

Metadata: `sensor_model`, `filter`, `sample_rate_hz`, `positive_lean`, `balancing_axis`, `upright_reference`.

## `command_log` (#83, #84; data from controller side (malhuwaivi-lab))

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

Metadata: `controller`, `command_limit`, `rate_limit_per_step`, `motor_enabled`.

## `motor_run` (#62, #86, #88; data from Abdullah (#62/#63) via #86)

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

## `timing_trials` (#87; data from measurement (#87) with Yousef and Abdullah)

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

## `balance_log` (#73, #90, #91, #92; data from Yousef (#73) logs; controller side compares controllers)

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

