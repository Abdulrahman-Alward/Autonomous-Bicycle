# Live IMU-to-PPO run, motor disabled (operator checklist)

`scripts/live_motor_off.py` runs the BNO055 UART acquisition and the controller input path together on the
Raspberry Pi for a fixed time (default 60 s). Code: `hwprep/live_runner.py`. Tests: `tests/test_hwprep_live_runner.py`.

> **No motor output exists in this software.** There is no GPIO, PWM or driver code; the command gate refuses to
> enable a motor; every logged command must show `actuated = 0`, or the run stops. The software has been tested
> offline only (mocked serial port, recorded Test U4 frames). It has not been run on the Pi, and it approves nothing
> for powered operation.

## What each mode can and cannot show

| | Mode A (default) | Mode B |
|---|---|---|
| Wheel speed | unavailable (no encoder) | **assumed 0 rad/s**, logged as an assumption in every file |
| PPO v2 | never called | frozen seed 2, numpy only, from the Release export (hash checked) |
| Validates | live UART acquisition and start-up checks; frame validation and freshness rules; loop timing and the watchdog; the #71 logs; fail-closed latching | everything in Mode A, plus the six-input observation from live readings, seed 2 inference and its timing on the Pi, and the command clamp, rate limit, latch and operator reset |
| Does not validate | PPO commands, wheel speed, motor direction or response, closed-loop behaviour, the mounted lean axis, sign and zero | wheel-speed sensing (0 is an assumption), motor direction, response and actuator delay, closed-loop behaviour or balancing, the mounted lean axis, sign and zero |
| Requires | nothing extra | `--model ppo_v2_actor_weights.npz`, `--confirm-motor-disconnected`, and typing `MOTOR DISCONNECTED` |

The upright reference is **provisional**. It comes from a hand-held or breadboard position, not from the mounted
bicycle.

## Checklist

**Before the run**
1. **Motor:** physically disconnected from the driver or its power, with the wheel at rest. Mode B is only allowed in
   this state.
2. **Pi:** the repository is cloned, and `python3 -c "import numpy, serial"` works.
3. **Sensor:** it is on `/dev/serial0` exactly as in Test U4, with no wiring or configuration changes.
4. **Mode B only:** copy `model/ppo_v2_actor_weights.npz` from the
   [model Release](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2).
   The runner refuses any file whose hash differs.

**Run** (in `simulation/reaction_wheel_rl`, with a new output folder each time)

```
python3 scripts/live_motor_off.py --out live_runs/A1
python3 scripts/live_motor_off.py --out live_runs/B1 --mode B --model ppo_v2_actor_weights.npz --confirm-motor-disconnected
```

1. **Start-up:** the start-up and status checks run first, as in Test U4. Any failure stops the run before any data
   is recorded.
2. **Upright reference:** when asked, hold the sensor upright and still and press Enter.
   - The runner takes 2 s of readings. They must be valid, steady (pitch range at most 0.5°) and still (gyro at most
     2 °/s).
   - Then type `yes` to accept the value.
   - If the readings are not still enough, nothing is recorded. Repeat the run.
3. **During the run:**
   - Type `r` + Enter to reset after a latch. The reset is logged, and the sensor is re-acquired before the
     controller runs again.
   - Type `q` + Enter to stop.
   - Ctrl+C also stops, and every row written so far is kept.

**Expected behaviour, not a fault**
- **Mode A:** the gate latches at the first usable sample with "wheel speed unavailable", and stays latched. IMU rows
  are still validated and logged.
- **Still sensor:** chance repeats trip the stale rule about twice per minute (Test U4: 22 times in 10 min, never
  during motion). This is a known, unresolved limitation, and the rule is kept. Reset with `r` and note it.
- **Watchdog:** a loop more than 2 periods (20 ms) late latches the gate. Missed slots are skipped and logged, never
  caught up.

## Output (one new folder per run, never overwritten)

| File | Content |
|---|---|
| `imu_frame.csv` | Layer A (`imu_frame` v1): every frame, zero phase and run, raw bytes, timing, retries |
| `imu_stream.csv` | Layer B (`imu_stream` v1): lean, lean rate, validity, repeated, stale, age, wheel-speed availability, reason |
| `command_log.csv` | raw and sent command, `actuated` (always 0), latched |
| `events.csv` | start-up, zero, latches, watchdog, missed slots, operator resets and stops, end |
| `run_summary.json` | status, mode and its scope, model hash, zero, counts, timing, kernel serial counters, any error with traceback |

Rows are written as they happen; the metadata shows `complete` and the final status. A status of `interrupted`,
`stopped_by_operator`, `startup_failed`, `zero_failed` or `failed` still leaves every file readable.

## What to send back after a run

- The whole run folder.
- A note of what was done during the run (held still, tilted by hand and how far) and any reset.
