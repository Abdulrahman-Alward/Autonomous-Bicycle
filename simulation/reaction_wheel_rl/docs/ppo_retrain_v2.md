# Provisional PPO retraining with training conditions v2 (#79)

**PROVISIONAL - SIMULATION ONLY - ILLUSTRATIVE PROTOTYPE PARAMETERS.** Every number below comes from the
simulator with the illustrative parameter set `illustrative_v0.toml` and illustrative sensor, delay and
actuator settings. None of it is a measurement of the prototype, and no policy from this work may run on
hardware. Final retraining needs the measured prototype parameters (#65: #85-#87) and will use new
configuration and run names.

Date: 2026-11-10. Parent issue: #66. Follows #77 (review) and #78 (training conditions v2).

**Corrections (2026-11-10, after an independent technical review that recomputed the numbers from the
raw files).** No result was re-run and no number below changed; the review
reproduced every number. What changed is how some results are described. Corrected passages are marked
[corrected]. This report was not under version control before the corrections, so the claim that no number
changed cannot be checked by a diff; it rests on the reviewer recomputing every retained number from the
raw result files (`results/retrain_v2/`, unchanged):
1. **The paired success tests pooled dependent pairs.** The "1,000 pairs" are 5 seed pairs x the same
   200 episodes, so the McNemar p-values were anti-conservative. Per seed pair, at a 3-step delay the
   v2-only / v1-only counts are 3/1, 9/0, 9/0, 1/0 and 2/2: two of five are significant on their own
   (p = 0.004 each). The 24 v2-only successes come from 14 distinct episodes, and the 45 against LQR from
   11 distinct episodes (LQR is one controller compared five times). The direction of the effect is
   unchanged.
2. **The energy differences were medians over episodes where both controllers succeed.** This was not
   stated. Over all episode pairs the medians are +1.31 J (C1), -4.62 J (C3) and -18.8 J (C4), against
   +1.46, -5.37 and -42.1 J when both succeed.
3. **The 1-step-delay energy cost mixed two definitions.** "+1.1-1.5 J" is the both-succeed paired median
   (about 10-14 % of v1's 10.6 J); "+4 %" (more exactly +3.5 %, 11.89 vs 11.50 J) is the change in pooled
   all-episode means.
4. **Medians hid individual seeds.** Final wheel speed at C1 is 19.5-38.9 rad/s for v1 (seed 0: 38.9) and
   21.0-31.1 rad/s for v2 (seed 2: 31.1). For return-only `best.zip` it is 31.1-44.1 rad/s (seed 4: 44.1).
   For seed 2, `best.zip` and `selected.zip` are the same checkpoint.
5. **v2's wheel speed is higher than LQR's at a 3-step delay** (24.1 vs 21.0 rad/s). This belongs with the
   statement that v2 beats LQR and LQG there.
6. **Conditions C2-C4 also gave v1 actuator lag it was never trained with** (v1 was trained without lag).
   Only C1 is fully in-distribution for v1.
7. **The selection seeds (900,000-900,099) are also the seeds LQG's filter was tuned on**
   (`configs/filtered_tuned.toml`). The LQR weights were tuned on training seeds 0-19. The LQR reference
   is therefore not independent of tuning data. This is harmless for the gates, but it is stated here.
8. **H1-H3 were easy targets:** any decrease (H1), a 20 % energy allowance (H2) and 3 of 5 seeds (H3).
9. **v1 is bimodal at a 2-step delay.** Seeds 0 and 3 already behave acceptably (18.5 and 10.8 J;
   0.19 and 0.03 strong reversals per second); seed 2 does not (38.8 J; 2.55 per second).
10. **Minor:**
    - The best worst-delay success was 0.83 (not 0.82) for seeds 1 and 4.
    - Section 7.2 mixed LQR numbers from two episode sets. The selection reference at a 3-step delay is
      0.335 strong reversals per second and 16.4 J; the development comparison is 0.28 per second and
      14.6 J.

## 1. Summary

- Five PPO seeds were trained for 3M steps each with the v2 conditions: delay randomized over 1-3
  control steps, a 3-command observation history, and 0-5 ms actuator lag. Reward B and the PPO settings
  were unchanged.
- The checkpoint-selection rule was fixed before training (`configs/retrain_v2.toml`, hash
  `217ec51d943da2ce`). **All five selected policies passed both gates without the fallback.**
- On 200 development episodes per condition (not used for selection), the v2 policies remove the
  delay-induced oscillation found in #77 (W1):

  | Metric at a 3-step delay (median over seeds) | v1 | v2 |
  |---|---|---|
  | Copper energy | 56.6 J | 12.3 J |
  | Strong command reversals | 3.5 /s | 0.06 /s |
  | Worst 1 s saturated share | 0.46 | 0.26 |
  | Provisional chatter-diagnostic trips | 51 % | 7 % |
  | Success (pooled) | 0.804 | 0.825 |

  [corrected] The success difference favours v2 in 4 of 5 seed pairs, but only 2 of 5 are
  significant on their own (each p = 0.004). The 24 v2-only successes come from 14 distinct episodes, so
  a pooled p-value would overstate certainty (Correction 1).
- **The cost is at the nominal 1-step delay:**
  - [corrected] Energy: +3.5 % in pooled all-episode means; +1.31 J per episode as the all-pairs
    median; +1.46 J when both controllers succeed (Corrections 2 and 3).
  - Wheel speed: slightly faster (median seed 23 vs 20 rad/s). The seed ranges overlap: v1 19.5-38.9,
    v2 21.0-31.1 (Correction 4).
  - More command content above 10 Hz.
  - Success is unchanged.
- LQG remains far more energy-efficient at a 1-step delay (4.2 J vs 10-11 J). W5 is not solved.
- **All three expected outcomes recorded before training are supported** (H1-H3, section 5).

## 2. What was run

| Step | Command (from `simulation/reaction_wheel_rl`) | Output |
|---|---|---|
| Frozen LQR reference (before any v2 training) | `scripts/select_checkpoint.py --reference` | `results/retrain_v2/selection_reference.json` |
| Pilot, 200k steps | `scripts/train_ppo.py --config configs/train_ppo_v2.toml --seeds 0 --pilot --run-name v2_pilot` | `runs/ppo/v2_pilot/` |
| Pilot selection | `scripts/select_checkpoint.py runs/ppo/v2_pilot` | `results/retrain_v2/selection/v2_pilot/` |
| Main, 5 x 3M steps | `scripts/train_ppo.py --config configs/train_ppo_v2.toml --seeds 0 1 2 3 4 --run-name v2_main` | `runs/ppo/v2_main/` |
| Main selection | `scripts/select_checkpoint.py runs/ppo/v2_main` | `seed_*/selection.json`, `seed_*/selected.zip`, `results/retrain_v2/selection/v2_main/` |
| Development comparison (run once) | `scripts/compare_v1_v2.py runs/ppo/v2_main` | `results/retrain_v2/comparison/v2_main/` |

Compute on an 8-core Apple M1:
- training: 8.0-9.2 min per seed
- selection: 3.1-3.5 min per seed (31 candidates x 300 episodes)
- comparison: 5.5 min (17 controllers x 800 episodes).

**Three separate sets of episodes:**
- **Selection:** the training-validation seeds 900,000-900,099, each forced to a 1-, 2- and 3-step
  delay.
- **Development comparison:** seeds 950,000-950,199, used only after selection, run once, and never
  used to reselect.
- **Not run here:** the E1-E9 and robustness suites were not run in #79. [corrected] They had already informed the v2 design (#77), so they are not held-out; #80 uses new seeds and runs the original ones only as a secondary, seen set.

## 3. Checkpoint selection (frozen rule)

The rule is defined in `configs/retrain_v2.toml`. Tuned LQR was run once on the 300 selection episodes
before any v2 training:

| Check | LQR reference | Limit = max(1.5 x LQR, floor) |
|---|---|---|
| Worst 1 s saturated share, delay 2 | 0.217 | 0.326 |
| Worst 1 s saturated share, delay 3 | 0.335 | 0.502 |
| Strong reversals, delay 2 | 0.077 /s | 0.5 /s (floor) |
| Strong reversals, delay 3 | 0.335 /s | 0.503 /s |
| Copper energy, delays 1-3 pooled | 12.7 J | 19.05 J |
| Final wheel speed, delays 1-3 pooled | 23.2 rad/s | 34.85 rad/s |

**Results per seed** (balancing gate: worst-delay success must be within 0.02 of the best checkpoint):

| Seed | Selected | Balancing gate | Oscillation/energy gate | Worst-delay success | Copper J | Final wheel speed (rad/s) | Strong reversals d3 (/s) | Return-only best.zip |
|---|---|---|---|---|---|---|---|---|
| 0 | step 2,900,000 | pass | pass | 0.82 | 11.7 | 23.7 | 0.08 | 600,000 |
| 1 | step 1,700,000 | pass | pass | 0.82 | 11.1 | 25.9 | 0.08 | 500,000 |
| 2 | step 1,000,000 | pass | pass | 0.82 | 14.9 | 33.9 | 0.17 | 1,000,000 |
| 3 | step 2,600,000 | pass | pass | 0.82 | 13.1 | 23.9 | 0.15 | 500,000 |
| 4 | step 1,200,000 | pass | pass | 0.82 | 11.3 | 29.5 | 0.07 | 400,000 |

Candidates passing both gates: 25, 26, 22, 26 and 10 of 31.

Which checks failed, over all 155 candidates:
- final wheel speed: 32 failures
- strong reversals at a 3-step delay: 4 (all between 300k and 700k steps)
- energy: 3
- worst 1 s saturated share: **never**.

Seed 4 degraded after 1.5M steps (worst-delay success 0.75-0.80), and the balancing gate excluded those
checkpoints.

**The pilot (preserved, not replaced).** The 200k-step pilot (`runs/ppo/v2_pilot`) failed: its selection
used the fallback and is flagged "FAILED oscillation/energy gate". It balanced only 29-39 % of selection
episodes, with a final wheel speed of 122 rad/s.

## 4. Development comparison (200 episodes per condition, identical for every controller)

The conditions are C1 (v1 conditions: 1-step delay, no lag) and C2-C4 (1-, 2- and 3-step delay with lag
drawn from 0-5 ms). PPO values are the median over the five seeds, with the seed range in brackets.

| Condition | Controller | Success | Copper J | Final wheel speed (rad/s) | Worst 1 s sat. | Strong rev. /s | 2-8 Hz share | Chatter diag. |
|---|---|---|---|---|---|---|---|---|
| C1 | v1 PPO | 0.955 | 10.6 [9.2-14.9] | 20.3 | 0.131 | 0.03 | 0.22 | 0.045 |
| C1 | v2 PPO (selected) | 0.950 | 11.0 [10.3-14.8] | 23.2 | 0.124 | 0.03 | 0.15 | 0.040 |
| C1 | tuned LQR | 0.945 | 10.2 | 20.0 | 0.143 | 0.04 | 0.19 | 0.045 |
| C1 | LQG | 0.945 | 4.2 | 21.1 | 0.139 | 0.02 | 0.35 | 0.010 |
| C3, delay 2 | v1 PPO | 0.910 | 23.6 [10.8-38.8] | 20.5 | 0.229 | 0.48 [0.03-2.55] | 0.39 | 0.145 |
| C3, delay 2 | v2 PPO (selected) | 0.910 | 10.0 [9.9-12.4] | 23.4 | 0.177 | 0.03 | 0.23 | 0.060 |
| C3, delay 2 | tuned LQR | 0.900 | 11.4 | 20.6 | 0.213 | 0.06 | 0.24 | 0.095 |
| C3, delay 2 | LQG | 0.890 | 5.6 | 21.5 | 0.215 | 0.06 | 0.42 | 0.025 |
| C4, delay 3 | v1 PPO | 0.815 [0.78-0.82] | 56.6 [23.4-84.7] | 21.3 | 0.459 | 3.51 [0.95-6.07] | 0.73 | 0.510 |
| C4, delay 3 | v2 PPO (selected) | 0.825 [0.82-0.835] | 12.3 [11.3-14.8] | 24.1 | 0.261 | 0.06 | 0.37 | 0.070 |
| C4, delay 3 | tuned LQR | 0.780 | 14.6 | 21.0 | 0.323 | 0.28 | 0.35 | 0.125 |
| C4, delay 3 | LQG | 0.780 | 19.3 | 21.6 | 0.367 | 0.93 | 0.53 | 0.190 |

C2 (1-step delay with lag) is within 0.83 J and 0.005 success of C1 for every controller (see
`report.md`).

**Episode-paired tests, v2 selected vs v1.** These are the original pooled figures over 5 seed pairs x
200 episodes = 1,000 pairs per condition, kept for the record. [corrected] The pairs are not
independent, so the pooled p-values overstate certainty; use the per-seed columns (Correction 1). The
"median energy difference" column is over pairs where both controllers succeed (Correction 2).

| Condition | Success (v2 only / v1 only), pooled | Pooled McNemar p (anti-conservative) | Per seed pair: v2 only / v1 only (p) | Median energy difference, both succeed | Median energy difference, all pairs |
|---|---|---|---|---|---|
| C1 | 0 / 2 | 0.5 | 0/1 (1.0), 0/0, 0/0, 0/0, 0/1 (1.0) | +1.46 J, 95 % CI 1.28-1.67 | +1.31 J |
| C3 | 4 / 0 | 0.125 | 0/0, 2/0 (0.5), 2/0 (0.5), 0/0, 0/0 | -5.37 J, 95 % CI -5.90 to -4.99 | -4.62 J |
| C4 | 24 / 3 | < 0.001 | 3/1 (0.63), 9/0 (0.004), 9/0 (0.004), 1/0 (1.0), 2/2 (1.0) | -42.1 J, 95 % CI -50.6 to -33.0 | -18.8 J |

**Against tuned LQR at a 3-step delay:** v2 succeeded in 45 episode pairs that LQR failed, and never the
reverse. Its median energy difference is -1.70 J. [corrected] The 45 pairs come from 11 distinct
episodes, counted once per v2 seed. At a 3-step delay, v2's wheel speed is higher than LQR's (24.1 vs
21.0 rad/s).

**The return-only rule (v2 best.zip)** has the same success and oscillation figures, but a higher
final wheel speed: median 34-35 rad/s against 23-24 for the selected policies ([corrected] seed range
31.1-44.1 rad/s; for seed 2 the two files are the same checkpoint). The wheel-speed check in the frozen
rule is what removed this (W6).

## 5. Expected outcomes written before training

| | Statement | Result |
|---|---|---|
| H1 | At a 3-step delay, v2 has a lower worst 1 s saturated share and lower copper energy than v1 (median seed) | **Supported**: 0.26 vs 0.46; 12.3 vs 56.6 J |
| H2 | Under v1 conditions, v2 pooled success is at most 2 points below v1, and pooled energy at most 20 % higher | **Supported**: 0.951 vs 0.953; 11.9 vs 11.5 J (+3.5 %) |
| H3 | At least 3 of 5 seeds pass the gates without the fallback | **Supported**: 5 of 5 |

[corrected] These were easy targets (Correction 8). The #80 held-out plan sets quantitative thresholds on
new held-out seeds instead (60 of which were touched by an early #80 test version and are disclosed in
`configs/compare_v80.toml`, [exposure]).

## 6. Did delay randomization improve the controller?

**In simulation, at 2-3-step delays: yes, clearly.**
- The v1 policies, trained with exactly 1 step of delay, fall into the ~5 Hz saturating oscillation of
  #77 at a 3-step delay:
  - dominant frequency 4.4 Hz
  - 2-8 Hz share 0.73
  - 3.5 strong reversals per second
  - 4.6 times the energy of v2.
- At a 2-step delay, v1 behaviour depends strongly on the seed (0.03-2.55 strong reversals per
  second; 10.8-38.8 J). [corrected] Two of five v1 seeds (0 and 3) already behave acceptably there
  (Correction 9).
- The v2 policies stay calm at every delay. Their seed-to-seed spread is small, and at a 3-step delay
  they beat tuned LQR and LQG on success, energy and saturation. [corrected] They do not beat them on
  wheel speed (24.1 vs 21.0 rad/s for LQR).
- [corrected] Conditions C2-C4 are out of distribution for v1 in actuator lag as well as delay; only C1
  is fully fair to v1 (Correction 6).

**At the nominal 1-step delay there is a small cost:**
- energy: [corrected] +3.5 % in pooled all-episode means (11.89 vs 11.50 J); +1.1-1.5 J as paired
  medians over episodes where both controllers succeed (Correction 3)
- final wheel speed about 3 rad/s higher for the median seed (seed ranges overlap; Correction 4)
- more command content above 10 Hz (`action_hf_share` 0.66-0.68 vs v1 0.42-0.59 and LQR 0.56).

That high-frequency content has small amplitude: strong reversals and saturation are no higher. It
should still be watched in #80, because it means more motor-current ripple.

**Why the 2-3-step results need care:**
- Delays of 2-3 steps are inside the v2 training distribution but outside v1's, so part of the gain is
  simply that v2 has seen these conditions.
- Behaviour outside the training range (delay 0, delay above 3, parameters beyond the randomization)
  was not tested here. That is the held-out evaluation in #80.

## 7. Limitations of the selection thresholds

1. **The LQR saturation reference is high.** In the training distribution, pushes force LQR into
   saturation, so its worst 1 s saturated share is 0.22 at a 2-step delay and 0.33 at a 3-step delay.
   The limits (0.33 and 0.50) therefore never failed any of the 155 candidates. Oscillation was actually
   filtered by the strong-reversal and energy checks, and the wheel-speed check did most of the
   selecting. A future rule should use a reference without pushes, or an absolute limit.
2. **The limits move with LQR's own behaviour.** LQR degrades at a 3-step delay ([corrected] selection
   reference: 0.335 strong reversals per second and 16.4 J; development comparison: 0.28 per second and
   14.6 J), so the 1.5 x LQR limits are loosest exactly where W1 lives. A policy 50 % worse
   than a degrading LQR still passes.
3. **The balancing gate barely separated candidates.** After about 200k steps nearly every candidate
   has a worst-delay success of 0.81-0.83. The same 18 delay-3 episodes are failed by all five selected
   policies (and LQR succeeds in only 78 of 100), which suggests those episodes cannot be recovered with
   the illustrative actuator limits. The gate excluded only early checkpoints and seed 4's late
   degradation.
4. **The wheel-speed limit was close for seed 2** (33.9 against 34.85 rad/s). Its selection would
   change with a slightly stricter limit.
5. **Metric definitions:**
   - means include failed episodes, which are short and therefore show less energy
   - the selection episodes come from the training distribution, so selection says nothing about
     out-of-range behaviour.
6. **Development comparison sample size.** [corrected] At 200 episodes per condition and seed, success
   differences below about 2-3 points cannot be resolved. Pooling the five seed pairs does not help, because
   the pairs share the same 200 episodes and are not independent (Correction 1).
7. **Rule fixed, not tuned.** The rule was fixed before training and was not changed after the pilot or
   the main results. These limitations are recorded for the final retraining, not acted on here.

## 8. Provisional findings vs hardware-calibrated validation

| | This work (provisional) | Still required (hardware-calibrated) |
|---|---|---|
| Plant model | `illustrative_v0.toml` | Measured parameters (#85) |
| Delay, lag, IMU timing | Illustrative ranges | Measured (#87, #86, #69) |
| Evidence | Simulation, development seeds | Held-out evaluation (#80), the calibrated simulator, then a team-approved, protected hardware procedure after the safety review (#89) |
| Status of the policies | Research results only | Not yet available |

## 9. Files

**Configuration and code:**
- `configs/retrain_v2.toml`
- `rwrl/rl/selection.py`
- `rwrl/rl/devcompare.py`
- `scripts/select_checkpoint.py`
- `scripts/compare_v1_v2.py`
- `tests/test_retrain_v2.py`

**Runs:**
- `runs/ppo/v2_pilot/` (failed pilot, preserved)
- `runs/ppo/v2_main/seed_0..4/`: `best.zip` (return-only rule), `selected.zip` and `selection.json`
  (frozen rule), checkpoints and logs; `runs/ppo/v2_main/plots/`

**Results:**
- `results/retrain_v2/selection_reference.json` (frozen; sha256 `70296ca5...2d3b`)
- `results/retrain_v2/selection/v2_pilot/` and `results/retrain_v2/selection/v2_main/`: per-episode
  CSV, `summary.json`, `selection.png`
- `results/retrain_v2/comparison/v2_main/`: `episodes.csv`, `summary.json`, `report.md`,
  `comparison.png`

The original v1 runs (`main_rewardB`, `pilot`, `reward_ablation`), their results and configurations are
unchanged (file hashes and 19 reproducibility fingerprints verified before and after).
