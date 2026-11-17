# PPO v2.2 sensor-aware retraining: NOT ADOPTED (17 Nov 2026)

**SIMULATION ONLY**, with illustrative prototype parameters. The frozen PPO v2 seed 2 stays the released baseline.
Nothing here approves powered operation.

## What was tested

Experiment t1 found that the measured BNO055 UART sample timing makes v2 oscillate more at a 3-step delay. A
follow-up check showed the cause is the extra sample age, not the repeated samples.

v2.2 retrained v2 with only one change: the measured sensor timing was used during training and selection. The
timing settings were:
- the sensor clock drawn from 99-101 Hz;
- the sample age plus an extra delivery delay drawn from 0-5.76 ms;
- repeated and skipped frames;
- 1/16 rounding.

Everything else was the v2 setup: the 6 inputs, the reward, the network, the PPO settings, and the unverified 1-3
step actuator delay.

The protocol, `configs/ppo22_main.toml`, was frozen before the tuned-LQR selection reference and before any training.

## Run

**Training.** Seeds 30-34, 3,006,464 steps each, 469-485 s per seed.

**Selection.** The frozen #79 rule was applied unchanged, using the new sensor timing:
- 31 candidates per seed, each run on 300 episodes;
- every seed passed all selection gates, so no fallback was needed;
- selected checkpoints: 1.2M, 2.0M, 0.7M, 3.0M and 2.0M steps.

**Development evaluation.** 24,000 episodes on new seeds (15,200,000+ and 15,210,000+):
- 12 controllers: 5 v2.2, 5 frozen v2, tuned LQR and LQG;
- run once, in 515 s;
- 0 of 24 re-run episodes differed.

**Independent checks.** I recomputed the selection from the saved episodes, and the gate from the raw CSV. Both
match the saved records.

## Gate (pre-registered)

| Check | Result | Values: v2.2 vs v2 (mean or median over 5 seeds) |
|---|---|---|
| G0: selection without fallback | PASS | 5 of 5 |
| R1: oscillation fixed under measured timing, delay 3 | **FAIL** | A3 passed by only 1 of 5 seeds; median strong reversals 0.68/s vs 0.64/s, no improvement |
| R2: success under measured timing and its bound | PASS | M d3 0.811 vs 0.799; Mplus d3 0.786 vs 0.754 |
| R3: nominal performance | **FAIL** | success equal; strong reversals at N d3 0.40/s vs 0.25/s, limit +0.05 |
| R4: nominal energy and wheel speed | **FAIL** | copper energy at N d1 19.1 J vs 10.7 J, limit 1.2x |
| R5: ±2 deg bias | **FAIL** | success better, but wheel speed at +2 deg 64.1 vs 54.6 rad/s, limit 1.1x |

## Reading

- **Success held or improved slightly under sensor timing.** The gain is largest at the bound: +0.03 at delay 3.
- **Training on sensor timing did not reduce the delay-3 oscillation it was meant to fix.** It also made the policies
  more energetic.
- **Seeds 30 and 34 chatter under nominal conditions.** They reach about 1.6 strong reversals/s at delay 1 with fresh
  samples, and use about twice v2's copper energy.
- **The frozen v2 policies also fail A3 on these new episodes.** So t1's finding is reproduced: the timing-induced
  oscillation at delay 3 is real for v2, and v2.2 does not solve it.
- **Retraining alone is not the remedy.** The delay-3 oscillation depends on the total loop delay. The useful next
  evidence is the measured end-to-end delay (#87): if the real delay is well below 3 steps, the issue does not arise.
  A possible offline follow-up, not run, would add an oscillation or action-change penalty, or narrow the delay range
  once #87 is known.

## Files

- **Results:** `results/ppo_v22/` (freeze, selection reference, selection, episodes, development, console log).
- **Runs:** `runs/ppo/v22_main/`.
- **Location:** the PPO v2 development worktree. Results and runs are git-ignored, and nothing is committed.
