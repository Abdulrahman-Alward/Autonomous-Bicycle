# BNO055 IMU: UART setup and bench results

This guide reproduces the U4 bench setup for the autonomous bicycle project. It covers the Adafruit BNO055 and Raspberry Pi 4. The logger reads sensor data; it does not drive a motor.

## Wiring

Power off the Pi before changing wires. The numbers below are physical pins on the Raspberry Pi header.

| Raspberry Pi 4 | Adafruit BNO055 |
| --- | --- |
| Pin 1 — 3.3 V | `VIN` |
| Pin 9 — ground | `GND` |
| Pin 8 — `TXD` (GPIO14) | `SCL` |
| Pin 10 — `RXD` (GPIO15) | `SDA` |

On the sensor, jumper `PS1` to `VIN` to select UART. Leave `PS0` unconnected. See the [Adafruit wiring guide](https://learn.adafruit.com/adafruit-bno055-absolute-orientation-sensor/python-circuitpython#python-computer-wiring-uart).

![Adafruit's UART wiring diagram for a Raspberry Pi and BNO055](https://cdn-learn.adafruit.com/assets/assets/000/090/659/medium640/sensors_RPI_BNO055_UART_bb.jpg?1587771794=)

*Reference diagram: Adafruit. Use the pin table above for the project's wiring, which used physical pin 9 for ground.*

### Bench setup photos

These photos show the breadboard and wiring work during setup and manual tilt checks. They are progress photos; use the pin table above to reproduce the verified UART wiring.

![Close-up of the Adafruit BNO055 breakout on the breadboard during wiring](images/bno055-uart/bno055-breadboard.jpg)

*BNO055 breakout mounted on the bench breadboard during wiring.*

![Raspberry Pi 4 GPIO header with jumper wires connected during bench setup](images/bno055-uart/raspberry-pi-header.jpg)

*Raspberry Pi GPIO header and jumper leads during setup.*

![Manual tilt check with the BNO055 attached to the breadboard](images/bno055-uart/manual-tilt-check.jpg)

*Manual tilt check on the bench before installing the sensor on the prototype.*

## Dependencies and startup

- Raspberry Pi OS with the UART hardware enabled and the serial login shell disabled. The tested interface was `/dev/serial0` at `115200` baud, `8N1`. Verify the device with `ls -l /dev/serial0` and pin functions with `pinctrl get 14-15`.
- Python 3 and `pyserial`. For a new Python environment, run `python3 -m venv .venv`, then `.venv/bin/python -m pip install pyserial`. The tested account was in `dialout` and ran the logger without `sudo`.
- Keep `bno055_uart_diag.py` and `bno055_diag_logger.py` in the same folder. Close other programs using `/dev/serial0` before starting.

From the folder containing both scripts:

```bash
.venv/bin/python -u bno055_uart_diag.py --label U4 --startup-only
.venv/bin/python -u bno055_uart_diag.py --label U4 --smoke --retry-overrun
```

Proceed to the smoke test only if startup verification and the system status check pass. Startup selects IMU fusion mode (`IMUPLUS`) and checks the chip ID, register page, mode, units and system status. An unrecovered startup failure stops acquisition and saves a JSON report.

The U4 recording used the command below. Press Enter at each prompt: first hold the board still for 10 minutes, then tilt it slowly by hand for 2 minutes and return it to flat. Run on the bench with motors disconnected.

```bash
.venv/bin/python -u bno055_uart_diag.py --label U4 --retry-overrun 2>&1 | tee testU4_full_terminal.txt
```

## Upright reference and axes

With the sensor held still in the chosen upright pose, record the median raw `pitch_deg` as `pitch_zero_deg` and the stationary median `gyro_x_dps` as `gyro_x_bias_dps`. Keep the offsets with the setup notes. The raw logger records calibration status and does not apply these offsets to its CSV. An upright offset is separate from the BNO055's internal calibration status.

The bench orientation used positive lean to the right, seen from behind. Raw pitch decreased for a right lean, while gyro X was positive during rightward motion. The proposed conversion is:

```python
lean_rad = radians(pitch_zero_deg - pitch_deg)
lean_rate_rad_s = radians(gyro_x_dps - gyro_x_bias_dps)
```

These mappings are provisional. Recheck the mounting orientation, stationary reference and signs after mounting ([#70](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/issues/70), [#75](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/issues/75)).

## Controller interface — proposed in #71

| Layer | Fields and units |
| --- | --- |
| `imu_frame` | Sequence number; scheduled, start and data-available times in Pi monotonic seconds relative to the recording origin; `acq_ok`, `attempts`, `error` and `first_error`; 12 raw bytes in `raw_hex`; gyro X/Y/Z in °/s and heading/roll/pitch in degrees. |
| `imu_stream` v1 | Controller-side lean in radians, lean rate in radians/second, read timestamps, and quality fields: `valid`, `attempts`, `repeated`, `stale`, `age` and `flag`. This is a proposed interface, not a stream emitted directly by the logger. |

`t_end_s` is when the data became available to the Pi, after any retry. The sensor's measurement timestamp is unavailable. Use a common clock and time origin when calculating frame age. An identical payload alone does not show that the data is stale. The proposed 20 ms freshness limit remains subject to [#89](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/issues/89). Wheel speed is a separate encoder input, not an IMU field.

The controller teammate reports offline mocks and a U4 replay in [#71](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/issues/71). A1 has now completed a 60-second live Mode A run on the Pi with no motor or reaction wheel connected. All 6,000 run slots were logged; 5,985 stream rows were accepted and 15 were rejected by acquisition/freshness rules. All sent and actuated outputs remained zero, with no PPO calls. See [the A1 review and original logs](A1_RESULTS.md). The results await teammate review in #71.

## Test U4 results and limitations

The [U4 branch](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/tree/data/bno055-uart-u4) contains both scripts and [testU4_results.zip](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/data/bno055-uart-u4/testU4_results.zip) (CSV, metadata, terminal log and flagged sample details).

| Metric | Stationary, 600 s | Slow tilt, 120 s |
| --- | ---: | ---: |
| Completed data reads | 60,000 | 12,000 |
| Polling rate | 100 Hz | 100 Hz |
| Skipped slots / failed data reads | 0 / 0 | 0 / 0 |
| Busy replies recovered by one retry | 1,816 | 362 |
| Longest gap between successful reads | 17.6 ms | 14.4 ms |
| Calibration-status read errors | 40 | 3 |
| Flagged samples | 0 | 2 |

Earlier I²C bench recordings showed isolated spikes. The UART logger used one retry after 1 ms for `BUS_OVER_RUN_ERROR`, recovering all 2,178 busy data requests in U4. The two movement flags remain in the archive: neighboring values suggest normal motion, but that does not independently prove the flagged readings are correct. Calibration-status read errors are separate from gyro and angle data reads. A 100 Hz polling schedule does not guarantee 100 distinct sensor updates per second. Reference-angle accuracy, bicycle mounting, live controller input and powered balance performance are outside the U4 result.
