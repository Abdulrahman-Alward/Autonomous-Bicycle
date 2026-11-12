# PPO performance review (Sprint 3, #77)

**Scope.** This is a review of the existing NN3 PPO balancing controller (#52) using **existing
simulation results only**. No model was retrained, no controller code or configuration was changed,
and no new evaluation was run for this review.

**Status of all results: SIMULATION ONLY.** The parameters are illustrative, not measured, and nothing
here has been validated on the physical prototype.

Date: 2026-11-09. Parent issue: #66 (RL Controller Improvement). Follow-up issues: #78, #79, #80.

## 1. Summary

The five trained PPO policies balance as reliably as the tuned LQR in simulation, or slightly better:
- **Held-out E1–E9:** 520–526 of 556 successful episodes per seed, against 516 for tuned LQR and 514
  for LQG.
- **Robustness:** PPO is as robust as LQR to sensor noise, IMU bias, parameter errors and pushes.

Two problems need fixing before any hardware use:
- **Longer control delays:** with 2–3 control steps of delay (training used 1), most PPO seeds fall
  into a sustained ~5 Hz saturating oscillation. It wastes energy and saturates the motor while the
  prototype still appears to balance. The standard smoothness metric does not flag it, and the
  provisional chatter safety rule catches only part of it.
- **Wheel speed and energy:** PPO runs the wheel faster than LQR under IMU bias, and uses about 5×
  more energy than LQG.

## 2. Summary table

| # | Weakness | Status | Key evidence (simulation) | Priority |
|---|---|---|---|---|
| W1 | Delay-induced oscillation (limit cycle) | Confirmed in held-out E4, robustness G6 and the QA diagnostic | E4, 3-step delay: PPO copper energy 18–124 J vs LQR 16 J; saturated fraction 0.018–0.512 vs 0.015 | 1 (high) |
| W2 | Smoothness metric misses the oscillation | Confirmed (an evaluation-method flaw) | As delay rises 0→3 steps, PPO's high-frequency share falls (seed 2: 0.55→0.02); the ~5 Hz oscillation is below the metric's 10 Hz cutoff | 2 |
| W3 | Chatter safety rule not yet reliable | Confirmed in simulation; provisional and not independently validated | Detected 85/105 problem episodes (81%); 4/180 false trips; at least 1 s to trigger | 2 |
| W4 | Higher wheel speed under IMU bias or CoM offset | Confirmed | E3 at ±3° bias: PPO mean 95–101 rad/s (seed max 165) vs LQR 78–80; robustness peak 201 vs 96 rad/s | 3 |
| W5 | Energy use well above LQG | Confirmed | E9 (30 s): PPO 20.5–37.7 J, LQR 23.3 J, LQG 4.25 J | 3 |
| W6 | Spread between seeds and checkpoint selection | Confirmed | Seed 0's selected checkpoint (400k steps) has validation final wheel speed 42.6 rad/s, vs 21.4–23.7 for seeds 1–4 | 4 |
| — | Robustness to noise, bias, parameters, pushes | Strength, confirmed | Success equal to or above LQR in every robustness category; E7: PPO 0.87 vs LQR 0.83, LQG 0.81 | — |

## 3. PPO compared with LQR and LQG

**Held-out suite E1–E9.** Identical episodes for every controller, run once, `best.zip` of each seed:

| Controller | Successful episodes (of 556) |
|---|---|
| PPO seed 0 / 1 / 2 / 3 / 4 | 523 / 520 / 524 / 524 / 526 |
| Tuned LQR | 516 |
| LQG | 514 |
| Low-pass LQR | 513 |
| Default LQR | 513 |
| PD | 359 |

Per scenario, the PPO mean across the 5 seeds against tuned LQR and LQG:

| Scenario | PPO | LQR | LQG | Paired difference summed over seeds |
|---|---|---|---|---|
| E1 initial lean | 0.917 | 0.917 | 0.917 | none |
| E2 sensor noise | 1.000 | 1.000 | 1.000 | none |
| E3 IMU bias | 1.000 | 1.000 | 0.923 | vs LQG: 5 episodes only PPO survives |
| E4 delay 0–3 steps | 0.997 | 0.988 | 1.000 | vs LQR: 4 only-PPO |
| E5 motor saturation | 0.800 | 0.800 | 0.800 | none |
| E6 parameter uncertainty | 0.964 | 0.950 | 0.950 | 14 only-PPO vs each, none the other way |
| E7 out-of-distribution | 0.870 | 0.830 | 0.810 | vs LQR: 20 only-PPO (significant for 1 of 5 seeds); vs LQG: 30 (4 of 5 seeds) |
| E8 pushes | 0.608 | 0.615 | 0.615 | 1 only-LQR / only-LQG |
| E9 30 s with pushes | 1.000 | 1.000 | 1.000 | none |

**Failure types:**
- **Shared failures:** all controllers fail the same 18 starts that lie beyond the model's ideal
  bang-bang recovery bound. No controller could recover those.
- **Controller-limited failures:** PPO seeds 0 and 2 have 4, tuned LQR 12, LQG 14.

## 4. Weaknesses in detail

### W1. Delay-induced oscillation (priority 1)

**What.** At 2–3 control steps of delay, most PPO policies settle into a sustained bang-bang oscillation
at about 4.5–6 Hz:
- the command swings to about ±0.9
- the motor driver is at its limit for much of the time
- the lean oscillates by about ±0.5°.

Balancing usually continues, so **success rate alone does not show the problem.**

**Test conditions and evidence:**
- **Held-out E4** (nominal parameters, default sensors, 20 episodes per delay). Medians over successful
  episodes:

  | Controller | Delay 1: saturated / copper J | Delay 2 | Delay 3 | Success at delay 3 |
  |---|---|---|---|---|
  | PPO seed 0 | 0.010 / 14.6 | 0.015 / 19.0 | 0.052 / 48.9 | 20/20 |
  | PPO seed 1 | 0.012 / 17.7 | 0.019 / 25.8 | 0.163 / 81.0 | 19/20 |
  | PPO seed 2 | 0.010 / 12.0 | 0.025 / 34.3 | 0.512 / 124.3 | 20/20 |
  | PPO seed 3 | 0.009 / 10.8 | 0.012 / 12.4 | 0.018 / 18.1 | 20/20 |
  | PPO seed 4 | 0.007 / 10.3 | 0.011 / 17.7 | 0.249 / 97.3 | 20/20 |
  | Tuned LQR | 0.009 / 11.8 | 0.014 / 13.8 | 0.015 / 15.9 | 19/20 |
  | LQG | 0.009 / 3.5 | 0.014 / 4.6 | 0.020 / 6.7 | 20/20 |

- **Robustness G6** (training distribution, no pushes, 50 episodes). With a 3-step delay, PPO copper
  energy per 10 s is 13.1–114.8 J against LQR 12.7 and LQG 5.9, at equal success (PPO 0.84–0.86, LQR
  0.84, LQG 0.84). With a 2-step delay it is 10.8–19.0 J against 11.6 J.
- **QA diagnostic** (seeds 3,000,000+, no pushes, 10 episodes): with a 3-step delay, the dominant
  command frequency of PPO is 4.5–5.8 Hz.

**Why it matters for the prototype:**
- **Effects:** motor heating, battery drain, mechanical wear and vibration in the IMU readings, while
  balancing appears to work.
- **When it would happen:** if the real control loop is slower than the simulated 10 ms, this becomes
  likely. That is a hypothesis until the delay is measured in #87.

**Proposed improvement (#78):** randomise the control delay in training over at least 1–3 steps, plus
the measured delay with a margin.

### W2. The smoothness metric misses the oscillation (priority 2)

**What:**
- **The metric:** the project's high-frequency smoothness metric (`rwrl/compare.py`,
  `high_freq_share`) counts command energy above 10 Hz.
- **Why it misses this:** the delay oscillation is at about 5 Hz, so the metric *decreases* as the
  oscillation grows. Total variation also changes little.

**Evidence** (held-out E4, PPO, medians over successful episodes, high-frequency share at delay 0 → 3):

| Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Tuned LQR |
|---|---|---|---|---|---|
| 0.67 → 0.11 | 0.70 → 0.07 | 0.55 → 0.02 | 0.69 → 0.25 | 0.71 → 0.03 | 0.71 → 0.39 |

Over the same range, PPO total variation goes from 12.6–17.3 to 11.5–16.3 per second. Copper energy and
saturated fraction rise sharply (W1).

**Why it matters:** an evaluation that relies on these smoothness metrics would rate the oscillating
policy as smooth.

**Proposed improvement (#80):** report oscillation-sensitive metrics at every delay level: copper
energy, saturated fraction, command sign reversals while saturated, and spectral energy at 2–8 Hz.

### W3. The chatter safety rule is provisional and not independently validated (priority 2)

**What:**
- **The rule:** a chatter safe-stop rule was added to the hardware safety test plan
  (`docs/hardware_safety_test_plan.md`, section 3a). It trips when |PWM command| ≥ 0.5 in at least 30% of
  a rolling 1.0 s window **and** the command reverses sign at least 6 times.
- **Its status:** **this rule is provisional. It has not been independently validated, in simulation or
  on hardware.**

**Evidence** (`results/qa_delay3/chatter_rule_check.json`; 30 episodes × delays 1–3 × 5 PPO seeds and
tuned LQR, with pushes, seeds 3,100,000–3,100,029):

| Candidate rule | False trips at 1-step delay | High-energy episodes detected | Detection time (median) |
|---|---|---|---|
| A: \|PWM\| ≥ 0.95 + reversals | 0/180 | 7/105 | 1.0 s |
| B: driver at current limit + reversals | 6/180 | 78/105 | 1.0 s |
| C (in the plan): \|PWM\| ≥ 0.5 + reversals | 4/180 | 85/105 (81%) | 1.0 s |

**Limitations of this evidence:**
- **Same episodes for choosing and scoring:** the thresholds were chosen and evaluated on the same 540
  episodes, so the detection and false-trip rates are optimistic.
- **Proxy definition:** "high-energy episode" means copper energy above 3× the tuned-LQR median at a
  1-step delay (11.1 J).
- **Latency:** the rule cannot trip earlier than one full 1.0 s window.
- **Misses:** 20 problem episodes were not detected.

**Proposed improvement (#80, and the safety review in #89):**
- Validate the rule on **new** simulated episodes that were not used to choose it, including 2-step
  delays.
- Consider an additional energy- or current-based trigger.
- Have the team review the detection delay.
- **Any future validation on hardware must use a team-approved, protected test procedure.** It must not
  deliberately drive the real prototype into oscillation.

### W4. Higher wheel speed under IMU bias or CoM offset (priority 3)

**What.** When the tilt sensor has a constant bias that the controller cannot see, every controller
settles the wheel at a non-zero speed. PPO's is higher than LQR's, and seed 0's is about 2× higher.

**Evidence** (held-out E3: nominal parameters, fixed IMU bias, 30 s):

| IMU bias | PPO mean of seeds (max seed) | Tuned LQR | LQG |
|---|---|---|---|
| −3.0° | 95.1 (159.1) rad/s | 77.5 | 77.7 |
| −1.5° | 47.5 (79.6) | 39.5 | 40.2 |
| 0.0° | 2.6 (4.7) | 0.4 | 0.9 |
| +1.5° | 48.2 (79.2) | 38.3 | 37.0 |
| +3.0° | 100.6 (164.7) | 80.1 | 18.7 |

- **E3 overall:** median final wheel speed by seed is 79.6 / 47.2 / 39.9 / 43.2 / 40.1 rad/s, against
  LQR 39.5 and LQG 38.6.
- **Robustness peaks:** the largest PPO peak wheel speed is 201 rad/s with up to 3° bias (LQR 96), and
  164 rad/s with up to 3 mm CoM offset (LQR 94).
- **Safety margin:** 201 rad/s is about 48% of the illustrative no-load speed (420 rad/s). That is below
  the safety plan's provisional 60% limit.

**Why it matters:** less margin before the speed limit and motor saturation, more stored energy in the
wheel, and earlier loss of control authority.

**Proposed improvement (#79):** choose checkpoints with a wheel-speed or energy criterion (see W6). In a
later sprint, consider wheel-angle or integral feedback; this would also help LQR.

### W5. Energy use well above LQG (priority 3)

**Evidence:**
- **E9** (30 s, full randomisation and pushes, median copper energy): PPO 31.8 / 37.7 / 23.3 / 21.7 /
  20.5 J by seed, LQR 23.3 J, **LQG 4.25 J**.
- **Robustness reference G0** (median copper energy per 10 s): PPO mean 11.0 J, LQR 10.2 J, LQG 3.6 J.
- **Noise:** with 4× sensor noise (G4), both PPO and LQR rise to about 78–82 J per 10 s, against 9.0 J
  for LQG.

**Why it matters:** battery life and motor heating on the prototype.

**Proposed improvement (#79, #80):** keep LQG as the efficiency benchmark. Consider a small energy or
command-change penalty when retraining, and report energy for every controller.

### W6. Spread between seeds and checkpoint selection (priority 4)

**What:**
- **The rule:** checkpoints were chosen by the highest validation return (rule frozen in
  `configs/selection_frozen.toml`).
- **What it picked:** for seed 0 this chose the 400k-step checkpoint. It balances as well as the others
  but has noticeably higher wheel speed and energy.

**Evidence:**
- **Validation, selected checkpoints:** success 0.95–0.96 for all seeds; final wheel speed 42.6 rad/s
  for seed 0 against 21.4–23.7 for seeds 1–4.
- **Held-out:** seed 0 is highest in E3 wheel speed (79.6 rad/s) and second highest in E9 energy
  (31.8 J).

**Proposed improvement (#79):** fix a selection rule **before** retraining that also accounts for wheel
speed and energy, and report the spread across at least 3 seeds.

## 5. Strengths (confirmed)

- **Success is matched everywhere:** PPO success equals or exceeds tuned LQR in every robustness
  category:
  - parameters ±30/40%: 0.87–0.88 vs 0.86–0.88
  - friction ×3/×4
  - CoM offset 3–4 mm
  - sensor noise ×2/×4
  - IMU bias 2–3°: 0.92 vs 0.88 at 3°
  - pushes up to 12 mN·m·s
- **Long runs:** in 60 s and 120 s runs, success equals LQR (0.96 and 0.93) and the wheel speed stays
  bounded.
- **Held-out:** PPO has fewer controller-limited failures than LQR and LQG, and the highest success in
  E6 and E7.

## 6. Prioritised recommendations

| Priority | Issue | Recommendation |
|---|---|---|
| 1 | #78 Update Training Conditions | Randomise the control delay over at least 1–3 steps, plus the measured delay (#87) with a margin, and add actuator lag. If IMU filter lag is measured (#69, #87), include it. |
| 2 | #80 Compare Controllers | Add oscillation-sensitive metrics (copper energy, saturated fraction, sign reversals while saturated, 2–8 Hz spectral energy) and report them at every delay level. Do not rely on the 10 Hz smoothness metric alone. |
| 3 | #79 Retrain PPO | Fix the checkpoint-selection rule before training, including wheel speed and energy. Consider a small command-change or energy penalty. Train at least 3 seeds and report the spread. |
| 4 | #80 and #89 | Validate the chatter rule on new simulated episodes, including 2-step delays. Any later hardware validation follows a team-approved, protected test procedure. |
| 5 | #80 | Keep LQG as the efficiency benchmark and report honestly if PPO cannot approach it. |

## 7. Confirmed findings, hypotheses and assumptions

**Confirmed (simulation).** W1–W6 and the robustness strengths. Each comes from saved results with
identical episodes for every controller and held-out seeds. W1 is confirmed in three independent result
sets (held-out E4, robustness G6, QA diagnostic).

**Hypotheses (not tested):**
- **H1:** the real control loop has more than one 10 ms step of delay, which would trigger W1. To be
  measured in #87.
- **H2:** a real IMU filter (complementary or Kalman) adds lag that acts like extra delay. Needs #69 and
  #87.
- **H3:** real driver behaviour (dead zone, braking or coasting at zero command, voltage drop) shifts
  where the oscillation starts.
- **H4:** with real sensor noise and command dead zones, the chatter rule may trip falsely or miss
  oscillations.

**Assumptions behind every number:**
- **Parameters:** illustrative (`../reaction_wheel_prototype/params/illustrative_v0.toml`).
- **Timing:** 100 Hz control with a nominal 1-step delay.
- **Sensors:** IMU noise 0.2° and bias up to ±1° in training.
- **Motor:** a 3 A driver current limit at 12 V.

**Limitations:**
- **No hardware validation:** nothing in this review shows how the physical prototype will behave. All
  numbers are simulation results.
- **Stochastic outcomes:** success rates on 100–200 episodes have confidence intervals of a few
  percentage points (see the per-scenario 95% intervals in the summaries).

## 8. Evidence files

All paths are relative to `simulation/reaction_wheel_rl/`.

| Evidence | Path |
|---|---|
| Held-out E1–E9 comparison (best.zip) | `results/comparison/main_rewardB_best/summary.md`, `summary.json`, `paired.json`, `episodes.csv` |
| E4 delay and E3 bias plots | `results/comparison/main_rewardB_best/E4_success_vs_delay.png`, `E3_wheel_vs_bias.png` |
| Success overview | `results/comparison/main_rewardB_best/success_overview.png` |
| Robustness suite | `results/robustness/main_rewardB/summary.md`, `summary.json`, `robustness_overview.png`, `long_runs_wheel_speed.png` |
| Delay oscillation diagnostic | `results/qa_delay3/summary.json`, `delay3_episode.png`, `diagnose_delay3.py` |
| Chatter-rule check | `results/qa_delay3/chatter_rule_check.json`, `check_chatter_rule.py` |
| Training and selection records | `runs/ppo/main_rewardB/seed_*/run.json`, `validation.csv`; `configs/selection_frozen.toml` |
| Smoothness metric definition | `rwrl/compare.py` (`high_freq_share`, 10 Hz cutoff) |
| Safety rule | `docs/hardware_safety_test_plan.md`, section 3a |

The plots can be viewed directly. The tables in this review were read from the JSON and CSV files
listed above, and no new episodes were simulated.
