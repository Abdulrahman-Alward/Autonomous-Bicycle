# BNO055 UART to PPO v2 input path (motor disabled)

**Status: software integration only, tested offline.** It was tested with mocks, synthetic frames and a read-only
replay of the Test U4 bench recording. Its IMU input path ran live once, in the motor-disabled Mode A run A1 on the
Raspberry Pi (2026-11-18); PPO has not run live (Mode B). It is not approved for powered operation. The lean
mapping is the provisional breadboard mapping (`docs/bno055_adapter.md`).

Code: `hwprep/uart_link.py`. Tests: `tests/test_hwprep_uart_link.py`. CLI: `scripts/hwprep.py uart-replay`.
Live motor-disabled run on the Pi (Modes A and B, operator checklist): [live_motor_off.md](live_motor_off.md).

## Path

```
UART frame (pi_tools/bno055_uart_diag.py protocol, one retry after 0xEE 0x07)
  -> decode (pi_tools/bno055_diag_logger.py, unchanged)
  -> provisional mapping (lean = -pitch from the zero, lean rate = gyro X)
  -> UartFrameValidator (existing causal checks + repeated-frame rule)
  -> six PPO v2 inputs (controller_io.build_observation, the trained layout)
  -> frozen PPO v2 seed 2 (numpy actor, read only)
  -> CommandGate (clamp 0.3, rate limit 0.1 per step, latch; motor always disabled, actuated = 0)
```

| # | PPO v2 input | Source here | Status |
|---|---|---|---|
| 1 | lean / 0.2618 rad | Euler pitch through the provisional mapping | bench mapping, not a bicycle-frame measurement |
| 2 | lean rate / 5.0 rad/s | gyro X through the same mapping | bench mapping; a 4 % gyro-vs-Euler gain difference is still unexplained |
| 3 | wheel speed / 419.58 rad/s | **no source exists** (encoder: #55/#58) | default `UnavailableWheel`: the controller is never called. `--assume-wheel-at-rest` gives an ASSUMED 0 for motor-off replays only, labelled in every record |
| 4-6 | last three sent commands | CommandGate history | as in the existing pipeline |

## #71 data contract (proposed, awaiting agreement)

The agreement has two layers, defined in `hwprep/contracts.py` and listed in
[data_contracts_v0.md](data_contracts_v0.md).

**`imu_frame` v1 (Layer A)** is what the Raspberry Pi acquisition delivers: one row per 10 ms slot, in the Test U4
format. It holds:
- the sample counter;
- the scheduled, request and data-available times on the Pi's monotonic clock;
- the read status and retries;
- the 12 raw bytes (`raw_hex`) and their decoded values in deg/s and degrees.

`uart_link.load_frames` checks every raw frame against its decoded columns.

**`imu_stream` v1 (Layer B)** is what the controller uses, written by `uart_link.write_layer_b`. It holds lean (rad),
lean rate (rad/s), the read times, and these quality columns:

| Column | Meaning |
|---|---|
| `valid` | the IMU checks only |
| `attempts` | 2 = one retry after a busy reply |
| `repeated` | identical bytes: a fact about the data, **not** confirmed stale data |
| `stale` | rejected by a freshness rule: a rule outcome, **not** confirmed stale data |
| `age` | from the frame's first read |
| `omega`, `omega_ok` | wheel speed, separate from the IMU |
| `flag` | the reason a row is not usable |

The v1 metadata states:
- `transport = uart`;
- `mapping_verified = false`, with the provisional axis, sign and zero;
- `omega_source` (unavailable, or an ASSUMED value);
- `stale_limit_s = 0.02`, with `stale_limit_status = provisional (#89)`.

**Compatibility.** v0 `imu_stream` files stay valid:
- the new columns are optional;
- the v1 metadata is required only in v1 files;
- `dataio.write` keeps writing v0 unless v1 is requested.

`uart-replay --out DIR` writes Layer B and a `command_log` per recorded phase.

**Provisional until mounting (#70/#75) and the direction check (#84):**
- the lean axis (sensor pitch and gyro X);
- the upright zero (bench resting pitch);
- the positive lean direction (right, seen from behind).

**Provisional until the safety review (#89):** the 20 ms freshness limit.

## Timing rules

- **Freshness clock.** Every frame carries its read start and end on the Pi's monotonic clock. The sensor does not
  report when it measured the values, so freshness is judged from the read start.
- **Busy replies.** A busy reply is retried once, as in U4. A frame that still fails is invalid, and the gate latches.
- **Slow and late reads.** A read longer than the stale limit (2 control periods, 20 ms), a gap without new data, or
  a sample used too late is rejected. This is the existing validator.
- **Repeated frames.** A frame identical to the previous one is **no new data**. Its values may be used again only
  while the time since that frame was *first* read is within the stale limit. One repeat (about 0.7 % of reads at
  the sensor's ~99.3 Hz) is therefore used again, and a third identical frame in a row is rejected. That matches the
  safety plan rule "stale: two missed control periods".
- **Live loop.** The loop uses fixed 10 ms deadlines. It never catches up with a burst of reads; a missed slot is
  skipped.

## Results

### Software tests (`tests/test_hwprep_uart_link.py`, 24 tests; contract: `tests/test_hwprep_contract_71.py`, 13 tests)

The tests cover:
- the six-input layout;
- that no wheel-speed source means no controller call;
- that the motor cannot be enabled;
- the repeated-frame rule, with age measured from the first read;
- a repeat during start-up, which does not latch;
- failed, retried and slow reads;
- operator reset;
- the live frame source with a mocked port (it only reads registers 0x14-0x1F, with one retry), and the re-read
  after a bit-pattern flag;
- the live loop deadlines and skipped slots;
- the CLI;
- the U4 replay.

Fifteen deliberate code faults (10 in the pipeline, 5 in the re-read check) were each caught by the tests.

### Offline replay of Test U4

The replay used the frozen v2 seed 2, the assumed wheel at rest, and a reset after each latch for analysis only.
It covered 72,000 frames: 10 min still, then 2 min of hand tilt.

| | Still (60,000) | Tilt (12,000) |
|---|---|---|
| Controller calls | 59,930 | 11,992 |
| Repeated frames re-used / rejected as stale | 1,313 re-used in total; 22 rejected, all in the still part | — |
| Latches | 22, all "stale input (repeated frame)" | 2, both the logger's bit-pattern flag |

- **Data age when used:** median 2.2 ms, maximum 15.9 ms.
- **Retried reads:** 2,178, all used.
- **Commands:** all within the 0.3 limit; 0 actuated.
- **Without a wheel-speed source:** 0 controller calls.

## Safety review of the U4 replay latches (2026-11-18)

### 22 stale-frame latches (still board)

**Most likely not data faults, but false positives the software cannot avoid with the 12-byte frame. They are
UNRESOLVED: on a still sensor the path latches about twice per minute (U4 replay: the first latch after 2.3 s).**

- **The count matches chance:** 22 observed, 21.6 expected. Each ~1.35 s update cycle has one genuinely stale
  repeat, and a still, rounded signal otherwise repeats by chance 1.3 % of the time.
- **Where they fall:** 14 runs sit right after a busy burst, where that one stale repeat happens, plus a chance
  repeat. The other 8 are pure chance.
- **The reads were normal:** no errors, no late reads.
- **The values kept changing:** they resumed with 1-5 LSB of noise.
- **No long runs:** the longest run was 4 frames.

A frozen sensor would repeat forever, and in real time the software cannot tell the two apart. The statistics fit
chance repeats but cannot prove that no single run was a real stall. The rule therefore stays as it is
(fail-closed, two missed control periods), and every one of these latches remains in the logs. No software-only
correction is justified:
- a longer limit would only relax the rule;
- the real fix is more freshness information in the frame (decision 1 below).

### 2 bit-pattern latches (tilt)

**False positives on real motion.** The Test U4 review showed both values agree with the Euler angles the sensor
calculated itself, which a transmission error could not do.

**Smallest safe correction (implemented, live source only):**
- A flagged frame is read once more in the same slot. Only an identical re-read clears the flag.
- **A matching re-read is additional evidence, not proof.** It shows the same bytes arrived twice, which makes a
  random transmission error unlikely. It does not show the value is correct (a wrong value stored in the sensor
  reads back the same) or fresh (both reads can return an old frame). The other checks, including the freshness
  rules, still decide whether the frame is used.
- A different or failed re-read keeps it, and the frame is rejected as before.
- The re-read is counted in the frame's read time, and the result is kept in the record.
- Thresholds are unchanged, nothing is suppressed, and every other check still applies.
- Tested with mocks; 5 deliberate code faults were each caught.

**Not verifiable on U4:** the recording has one read per slot, so the replay still shows these 2 latches. If the
sensor published new data between the two reads (about 1 chance in 5), the frame stays rejected. The check has
not been run on hardware.

### Status

The path stays fail-closed. No threshold was relaxed, and no safety event is suppressed. The 22 still-board
latches are unresolved, and decision 1 below is open. Until it is decided, a motor-off session with the board at
rest should expect frequent latches.

**Live runner (#89 interim decision):** mid-run resets are disabled. Every reset request is refused and logged, a
latch ends the useful inference part of a live run, and each latch, watchdog event and refused reset is shown on the
operator's terminal ([live_motor_off.md](live_motor_off.md)). The offline replay option `--reset-after-latch` is
unchanged; it is an analysis tool, not an operating mode.

## Decisions for the safety review (#89)

1. **The repeated-frame rule trips on a perfectly still sensor.** Without a frame counter, an unchanged reading
   looks stale. U4 shows 22 trips in 10 min at rest and none in 2 min of motion. The options are:
   - keep the rule as approved;
   - change the limit;
   - add the accelerometer registers (0x08-0x0D) to the frame, so that coincidentally identical frames become very
     rare. That needs one more bench check and a change to the acquisition script.
2. **The logger's bit-pattern flag** comes from the I2C work. Over UART it flagged two real motions in U4, so it
   latched twice. It is kept as a hard reject; the re-read check above removes most of these false latches on the
   live path. Confirm both choices.
3. **Latch on any rejected sample.** This is the existing behaviour; the safety plan says "two missed control
   periods" for stale input.

## Not yet done (needs hardware or other people)

- The data format agreement with Yousef (#71). This path follows the U4 recording format.
- A live run on the Raspberry Pi with the controller in the loop, motor off (#81 remaining criterion, #83).
- A wheel-speed source (#55/#58/#86), the IMU mounting and the bicycle-frame mapping (#70/#75), the correction
  direction (#84), and the end-to-end delay (#87).
- Any powered operation (#89).
