# Live IMU-to-PPO run, motor disabled (operator checklist)

`scripts/live_motor_off.py` runs the BNO055 UART acquisition and the controller input path together on the
Raspberry Pi for a fixed time (default 60 s). Code: `hwprep/live_runner.py`. Tests: `tests/test_hwprep_live_runner.py`.

> **No motor output exists in this software.** There is no GPIO, PWM or driver code; the command gate refuses to
> enable a motor; every logged command must show `actuated = 0`, or the run stops. It approves nothing for powered
> operation.
>
> **Live status.**
> - **Mode A** ran once on the Raspberry Pi: run A1 by Yousef on 2026-11-18, 60 s, IMU only, with the code at commit
>   `e3e3306` (6,000 of 6,000 slots, 0 failed reads, 0 watchdog events, PPO never called). Evidence: `A1_RESULTS.md`
>   and `live_A1_results.zip` on branch `data/bno055-uart-u4`.
> - **Mode B has never been run live.** PPO inference on the Pi is untested.
> - The terminal notifications and the no-reset policy below were added after A1 and are tested offline only (mocked
>   serial port, recorded Test U4 frames).

## What each mode can and cannot show

| | Mode A (default) | Mode B |
|---|---|---|
| Wheel speed | unavailable (no encoder) | **assumed 0 rad/s**, logged as an assumption in every file |
| PPO v2 | never called | frozen seed 2, numpy only, from the Release export (hash checked) |
| Validates | live UART acquisition and start-up checks; frame validation and freshness rules; loop timing and the watchdog; the #71 logs; fail-closed latching | everything in Mode A, plus the six-input observation from live readings, seed 2 inference and its timing on the Pi, and the command clamp, rate limit and fail-closed latch (mid-run resets are refused) |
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
   - Every latch, watchdog event and refused reset is shown on the terminal at once, with its slot and reason, for
     example `[slot 1293] LATCH: stale input (repeated frame): ...`.
   - **Mid-run resets are disabled (#89).** Typing `r` + Enter is refused and logged; the latch stays, and nothing
     is reset.
   - **A latch ends the useful inference part of the run.** After it, the command is held at 0 and PPO is not run
     again; IMU rows are still logged. End the session with `q` + Enter or Ctrl+C, or let the time run out. Every
     row written so far is kept either way.
   - To collect more inference data, start a **new run** in a new output folder (start-up and upright reference
     again).

**Expected behaviour, not a fault**
- **Mode A:** the gate latches at the first usable sample with "wheel speed unavailable", and stays latched. IMU rows
  are still validated and logged until the run ends.
- **Still sensor:** chance repeats trip the stale rule (Test U4: 22 times in 10 min, about 2 per minute; A1: about 6
  per minute; never during motion). This is a known, unresolved limitation, and the rule is kept. In Mode B the first
  such latch ends inference for that run. On a still sensor that is on average 10-30 s after the start, but it can be
  within seconds (U4: 2.3 s; A1: 12.9 s); gentle hand motion makes it much less likely. Note the time and what was
  being done.
- **Watchdog:** a loop more than 2 periods (20 ms) late latches the gate. Missed slots are skipped and logged, never
  caught up.

**Any other latch reason** (watchdog, UART read failed, slow read, gap, jump, flag, range, non-finite output) is not
expected: end the session, keep the folder and report it before another run.

**Useful inference data versus a completed session.** A run can have `status: completed` (the full time elapsed)
with only a short inference part, because the first latch ends inference. The useful part is the time from the first
controller call to the first latch; `run_summary.json` gives the controller calls and the inference timing, and
`events.csv` the latch time.

## Output (one new folder per run, never overwritten)

| File | Content |
|---|---|
| `imu_frame.csv` | Layer A (`imu_frame` v1): every frame, zero phase and run, raw bytes, timing, retries |
| `imu_stream.csv` | Layer B (`imu_stream` v1): lean, lean rate, validity, repeated, stale, age, wheel-speed availability, reason |
| `command_log.csv` | `command_log` v1: raw and sent command, `actuated` (always 0), latched, `called` (the controller was evaluated in that slot), `infer_ms` (measured duration of that call), `t_cmd_s` (when the command was decided) |
| `events.csv` | start-up, zero, latches, watchdog, missed slots, refused reset requests, operator stops, end |
| `run_summary.json` | status, mode and its scope, model hash, zero, counts, timing (including per-call inference percentiles and the slot-start-to-decision time), input provenance (`serial` or `injected`; not proof of hardware), kernel serial counters, any error with traceback |

Rows are written as they happen; the metadata shows `complete` and the final status. A status of `interrupted`,
`stopped_by_operator`, `startup_failed`, `zero_failed` or `failed` still leaves every file readable.

## What to send back after a run

- The whole run folder.
- A note of what was done during the run (held still, tilted by hand and how far), when each latch was shown, and
  how the session was ended (`q`, Ctrl+C or time).

The returned folders can be checked offline, read-only, with the [Mode B evidence analyzer](mode_b_evidence.md).
