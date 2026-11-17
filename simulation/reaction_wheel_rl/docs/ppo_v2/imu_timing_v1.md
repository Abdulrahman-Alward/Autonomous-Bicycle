# IMU sample-timing tolerance of PPO v2 (experiment t1, 17 Nov 2026)

**SIMULATION ONLY.** Illustrative prototype parameters. The BNO055 bench recordings were used only for sensor
timing properties, not as bicycle dynamics data. Nothing here approves powered operation.

## Question

The training environment gives the controller a new lean and lean-rate measurement exactly at every 100 Hz control
instant. The BNO055 UART bench tests (Test U4) showed something different:

- the sensor publishes on its own clock, about 99.26 Hz;
- the sample age therefore sweeps from 0 to one sensor period;
- about 0.7 % of reads return the previous frame again;
- busy replies delay some reads by up to about 6 ms.

Does this timing degrade the frozen PPO v2 controllers enough to justify retraining?

## Model (`sensor_timing/model.py`)

- The sensor publishes frames at `phase + j / f_s`, with `f_s` drawn per episode from 99-101 Hz (the datasheet's
  ±1 %; the measured unit ran at 99.26 Hz).
- Each frame holds the true lean (Hermite-interpolated) and the lean rate at its own time, plus the episode bias, its
  own noise draw and 1/16 quantisation. So a repeated frame is bit-identical.
- The controller gets the latest frame published at or before `t_k - extra`.
- Euler angle and gyro share one frame, because the bench showed no relative lag between them.
- Everything else is the unchanged environment.

The three conditions:

| Condition | Meaning |
|---|---|
| N | The v2 training conditions (fresh sample at every instant) |
| M | The measured timing (`extra` = 0) |
| Mplus | M, plus the worst observed read extension (5.76 ms) added to every sample, as a bound |

## Protocol

- **Frozen beforehand:** `configs/imu_timing_v1.toml`, frozen before any episode (`results/imu_timing_v1/freeze.json`,
  48 files and 5 models).
- **Episodes:** 200 new episodes (seeds 15,000,000-15,000,199) at forced delays 1, 2 and 3. The same episodes are used
  for all 7 controllers: the five frozen v2 seeds, tuned LQR and LQG. That makes 12,600 episodes, run once in 239 s.
  A re-run of 24 episodes matched exactly.
- **Subject:** v2 seed 2, the released checkpoint (sha256 `318b65e4...`).

## Results (subject v2 seed 2; success over 200 episodes)

| Delay | N | M | Mplus | Strong reversals/s N / M | Worst 1 s saturation N / M |
|---|---|---|---|---|---|
| 1 | 0.930 | 0.935 | 0.935 | 0.07 / 0.06 | 0.13 / 0.13 |
| 2 | 0.925 | 0.925 | 0.905 | 0.07 / 0.11 | 0.16 / 0.18 |
| 3 | 0.855 | 0.850 | 0.810 | 0.28 / **0.73** | 0.24 / 0.29 |

**Timing as simulated, v2 seed 2:**
- Repeats 0.28 % of requests (only in episodes with `f_s` < 100 Hz), skipped frames 0.24 %.
- Mean sample age 5.1 ms, maximum 10.1 ms.
- Under Mplus: mean 10.8 ms, maximum 15.9 ms.

**Pre-registered criteria:**

| Criterion | Requirement | Result |
|---|---|---|
| A1 | M success within 0.02 of N at every delay | PASS: +0.005, 0, -0.005 |
| A2 | Mplus within 0.05 | PASS: worst -0.045 at delay 3, 9 vs 0 discordant episodes |
| A3 | Oscillation under M at delays 2-3 within max(1.5 × N, floor) | **FAIL**: strong reversals at delay 3 are 0.73/s against a limit of 0.50 |
| A4 | At least 4 of 5 v2 seeds meet A1 | PASS: 5 of 5 |

**Decision (pre-stated rule): retrain.** Retraining with the timing model is justified. It needs its own
protocol and freeze before any training.

## Reading

- **Success.** Measured timing alone doesn't reduce success for any v2 seed at any delay. All five seeds stay within
  0.015 of N. v2 seed 2 keeps its lead over tuned LQR at delays 2 and 3, and the lead grows from +0.03 to +0.055 at
  delay 3.
- **Oscillation.** At delay 3 the strong reversals more than double for every v2 seed: 0.33-0.73/s under M, against
  0.10-0.28/s under N. Episodes with at least one strong reversal rise from 98 to 120 of 200 for seed 2. This is the
  delay-driven chatter that v2 was trained to suppress (W1 in `docs/ppo_performance_review.md`). The measured sample
  age (5 ms on average) pushes delay 3 beyond the 1-3 step range v2 was trained on.
- **Baselines.** LQR and LQG degrade more than v2 under M and Mplus, in both success and oscillation.
- **Delays 1 and 2.** The effect is small at both.

## Limits

- **Simulator:** an illustrative plant and illustrative sensor noise (larger than the bench noise).
- **Unknown, not modelled:** the absolute fusion latency of the sensor and the real end-to-end delay (#87).
- **Data:** one sensor and one bench session. The point estimates come from development episodes, not a
  confirmatory test.
- **Chatter metric:** the strong-reversal metric is a selection and oscillation metric; the provisional chatter stop
  rule is not validated.
