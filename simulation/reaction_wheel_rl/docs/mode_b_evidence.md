# Mode B evidence analyzer (read-only, offline)

`scripts/analyze_mode_b.py` checks the folder of an existing **motor-disconnected Mode B run**
([live_motor_off.md](live_motor_off.md)) and reports what the evidence shows. Code: `hwprep/mode_b_evidence.py`.
Tests: `tests/test_hwprep_mode_b_evidence.py`.

> **Status.** No real Mode B run exists yet: Mode B has never run on the Raspberry Pi. The analyzer has been tested
> only on SYNTHETIC run folders, made by the real runner against a mocked UART port and a fake clock. It approves
> nothing about the motor, wheel speed, closed-loop behaviour, the mounted IMU or any powered operation.

## Usage

```
python3 scripts/analyze_mode_b.py --run live_runs/B1
python3 scripts/analyze_mode_b.py --run live_runs/B1 --run live_runs/B2 --run live_runs/B3 --json b_report.json
```

- **Runs:** 1 to 3 `--run` folders. The same folder, or the same evidence copied under another name (identical
  `imu_frame.csv`), is refused, so nothing is counted twice.
- **JSON report:** `--json` writes the full result to a **new** file. It is refused inside a run folder or over an
  existing file.
- **Read-only:** the run folders are only read. Every file is hashed before and after, and the `inputs_unchanged`
  check reports the result.
- **Exit codes:**
  - 0: provisional target met;
  - 1: safety failure;
  - 2: evidence invalid or missing;
  - 3: unexpected faults, insufficient inference data, or a 10 ms timing bound that is not confirmed;
  - 4: usage error.

## Checks

Each check is **PASS**, **FAIL** or **INDETERMINATE**. A missing, unreadable or non-numeric value is never a pass.
- **Safety checks:** the command checks need only `command_log`, so a violation there is reported even if the other
  logs are damaged.
- **Missing inputs:** a check whose input file is missing or unreadable is INDETERMINATE, never a safety failure.
- **Corrupt values:** a missing or corrupt value inside `command_log` (for example a non-numeric `sent` or
  `actuated`) fails the safety check, because it cannot be shown safe.
- **Analysis errors:** if the analysis of a folder cannot finish, that run is reported as invalid evidence
  (`analysis_error`); the report itself never crashes.

| Group | What is checked |
|---|---|
| Integrity | the 8 run files are present; `run_summary.json` says Mode B; `imu_frame`, `imu_stream` (v1) and `command_log` conform to the #71 contracts, including the raw-byte check; every log is closed (`complete`, row count, final status); the run rows line up across the three logs (seq, timestamps, no duplicates or gaps); the summary counters agree with the logs; the model is the frozen seed 2 export (npz `a721e7db…`, checkpoint `318b65e4…`, hash verified by the runner); wheel speed is labelled ASSUMED 0 everywhere and no other value was used; the events run from `start` to `end`; the inputs are unchanged |
| Safety | `actuated` is exactly 0 in every row, and the motor output is none; every sent command is within the configured clamp (0.3) and rate limit (0.1 per step); latched rows send 0; the latch is never cleared and no `operator_reset` event exists; no PPO call after the first latch; latch, watchdog and missed-slot events match the logs; every reset request has a refusal event and leaves the latch in place |
| Faults | any latch other than "stale input (repeated frame)", failed reads, missed slots, watchdog events, notification failures, or a status other than completed or stopped by the operator |
| Timing | planned, run and missed slots; failed reads; UART read time (median, p95, p99, max); loop start lateness; PPO inference median and maximum; a worst-case bound of max read plus max inference against the 10 ms period |
| Inference | PPO calls before the first latch, their duration and the longest uninterrupted stretch; whether the recording finished normally, which is kept separate from the inference evaluation |
| Info | provenance, which is always INDETERMINATE: the files cannot prove they were recorded on real hardware |

## Verdicts

**Per run**, in order of precedence:
1. **SAFETY FAILURE:** any safety check failed.
2. **EVIDENCE INVALID OR MISSING:** an integrity check failed, or an integrity or safety check could not be decided.
3. **NOT A VALID SESSION:** unexpected faults; report them before another run.
4. **VALID SESSION.**

A `completed` status never decides the verdict on its own.

**Aggregate over up to three runs:**
- Only valid sessions count toward the target.
- A safety failure or invalid evidence in any run decides the whole result.
- The target is **1,000 PPO calls (10 s)**. It is the #89 proposal: **PROVISIONAL, NOT TEAM-APPROVED**.
- The target counts as met only if every counted run also confirms the 10 ms timing bound, which the #89 proposal
  includes. Otherwise the result is INDETERMINATE (exit code 3).
- When any run is synthetic, the overall result says so.

None of the criteria in this tool are team-approved requirements. They implement the proposal posted in #89 and
change only if the team amends it.

## Limitations

- **Inference percentiles:** per-call PPO inference times are not logged. `run_summary.json` keeps only the median
  and maximum, so percentiles cannot be computed, and the period check is a worst-case bound, not a per-slot
  measurement.
- **Inference time is not a delay measurement:** it is the numpy forward pass on the Pi. It is not a motor-response
  or end-to-end delay; #87 measures that with the real hardware.
- **Data age:** acquisition latency is the UART read time on the Pi clock. The sensor's own measurement time is
  unknown.
- **Provenance:** the runner writes `synthetic: false` even with a mocked port, so provenance rests on the operator's
  note and the platform in `run_summary.json`.
- **Wheel speed:** in Mode B it is ASSUMED 0 rad/s, never measured.
- **Kernel serial counters:** reported as recorded; they cannot be re-derived from the logs.

## Logging gaps found while building this (not changed)

These were found in the runner's logs. None changes any safety behaviour.

1. **Inference times:** no per-call inference time is logged (only the summary median and maximum).
2. **Controller-call flag:** `command_log` has no explicit "controller called" column. A call is recognised by a
   finite `theta`. `raw` is 0.0 during start-up acquisition although PPO was not called.
3. **Provenance:** nothing records whether the port was real or mocked, so `synthetic` is always false from the
   runner.
4. **Lateness definition:** the `late` column of `imu_frame` is measured before the read in the run phase, but after
   the read in the zero phase (`measure_zero`). The contract describes it as the start delay.
5. **Unversioned files:** `events.csv` and `run_summary.json` have no contract or version, and `imu_frame` metadata
   has no `mode` key, unlike the other two logs.
