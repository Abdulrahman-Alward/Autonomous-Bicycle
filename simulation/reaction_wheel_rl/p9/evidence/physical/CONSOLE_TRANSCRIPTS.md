# Physical P9 console output - transcribed verbatim from the chat (NOT the original log files)

The original CSV logs are on the Raspberry Pi (~/Downloads) and were never copied off it. Only the console lines
below and two excerpts of one log (rl_073543.csv, see the two *_EXCERPT_* files) were pasted into the chat.
The excerpt files are exact copies of the pasted text; the header line of the "last40" file was added (same columns).

Pi wall-clock in file names; the operator's local time zone for these runs was reported as Europe/London.

## IMU gyro-axis check (motor off), 2026-12-09
    $ python3 p9_rl_run.py gyrocheck     (run twice, identical output)
      gyro x: correlation with lean rate -0.87
      gyro y: correlation with lean rate -0.70
      gyro z: correlation with lean rate +0.97
    => use  --gyro z+

## Motor direction pulse, 2026-12-09 (driver replaced earlier the same day)
    $ python3 p9_balance.py pulse
    lean change after + pulse: -35.68 deg
    => set MOTOR_SIGN = 1   (a + pulse must push the arm toward NEGATIVE lean when sign=+1)

## Classical PD baseline (p9_balance.py run, default KP 3.0 KD 0.25, rate from differentiated lean), 2026-12-09
    stopped: lean +20.6 deg beyond cutoff. Ran 1.7 s. Log: balance_162437.csv
  (exact command-line arguments for this run were not reported)

## P9-fit v0 PPO - DEMO SCRIPT (pre-trim p9_rl_run.py, sha256 a649b131...), 2026-12-10
Command for every run below:  python3 p9_rl_run.py run --sign 1 --gyro z+   (runs 4-6 added --seconds 60)
Header printed each time:  sign=1 gyro=z+ max_duty=1.0 cutoff=20.0 deg

| # | log file          | zero (deg, measured by hand-hold) | result                                   |
|---|-------------------|------|----------------------------------------------------|
| 1 | rl_073543.csv     | 88.78 | stopped: lean -20.1 deg beyond cutoff. Ran 22.2 s |
| 2 | rl_073827.csv     | 88.85 | stopped: lean -21.2 deg beyond cutoff. Ran 22.2 s |
| 3 | rl_073948.csv     | 90.32 | **stopped: time limit. Ran 30.0 s**  <- the 30 s demonstration |
| 4 | rl_075025.csv     | 88.51 | stopped: lean -20.0 deg beyond cutoff. Ran 6.7 s  (--seconds 60) |
| 5 | rl_075056.csv     | 90.36 | stopped: lean +21.3 deg beyond cutoff. Ran 4.7 s  (--seconds 60) |
| 6 | rl_075130.csv     | 93.12 | stopped: lean +20.4 deg beyond cutoff. Ran 3.5 s  (--seconds 60) |

Runs 4-6 were identified as the pre-trim script from their output format (no "trim" on the zero line, no
"Final trim" line). After run 6 the operator copied the auto-trim version onto the Pi (grep -c trim -> 10).
No results of the auto-trim version were reported.

Summary: 6 recorded PPO runs on hardware; 4 of 6 reached >= 5 s (22.2, 22.2, 30.0, 6.7 s), 3 of 6 reached >= 20 s.
