# A1 live IMU input integration — Mode A

Completed on the Raspberry Pi on 18 November 2026 using the BNO055 UART setup from U4. The operator confirmed an IMU-only setup: no motor or reaction wheel connected. The run used a provisional stationary bench reference, not mounted bicycle calibration. The operator was instructed to keep the sensor still; physical handling during the run has not been independently verified.

[Original results ZIP](live_A1_results.zip) contains the eight A1 files unchanged, plus the terminal log and environment record.

## Verified from the logs

- Startup/status checks passed; the 2-second zero reference used 200 valid frames, pitch range 0 degrees and maximum absolute gyro 0.375 degrees/s. Accepted pitch zero: -3.0625 degrees.
- All 6,000 run slots produced acquired frames over the 60-second scheduled run: no acquisition failures, suspect raw frames, missed slots or watchdog events. The raw frame CSV has 6,200 rows including the 200 zero-reference frames.
- Frame, stream and command sequence numbers match for all 6,000 run rows.
- 188 run reads required retries; all were acquired successfully.
- The stream accepted 5,985 rows (99.75%). Fifteen were rejected: seven by the repeated-frame freshness rule and eight during acquisition/re-acquisition of agreeing samples. All rows were retained.
- 136 payloads were repeated. A repeated payload is not independent proof of stale sensor data.
- Maximum read time: 7.543 ms; maximum logged loop lateness: 3.445 ms.
- Exactly one gate latch: slot 2, wheel speed unavailable. No operator resets.
- All 6,000 command rows have sent_duty = 0 and actuated_duty = 0. PPO/controller calls = 0.

## Scope and traceability

This checks live delivery to the controller input path, validation/freshness processing and command gating for #71. It does not validate PPO inference, correction direction (#72/#84), encoder speed, mounted axes or powered balancing. The 20 ms freshness threshold remains provisional pending #89.

Python 3.13.5; NumPy 2.5.5; /dev/serial0 at 115200 baud. Source was downloaded as the feature/hardware-prep branch ZIP, not a Git clone, so no git log output is available. The downloaded source ZIP SHA-256 recorded by the operator is:

```text
7eb4c67189ce391aca029026dda547675aec8a97a07c14f60531fc49f84214e1
```

The source commit is not established from that hash alone. Results are submitted for teammate review; the issue remains open pending that review.
