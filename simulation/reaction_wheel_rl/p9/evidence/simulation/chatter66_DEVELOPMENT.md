# #66 chatter diagnosis - DEVELOPMENT - diagnosis only, NOT the #66 held-out comparison

Model: CAD estimate `p9_estimate_v0.toml` (sha256 48e4b891684ce580), not calibrated. Simulator: motor inductance neglected, so the current follows the command instantly. Development seeds 6050000-6070019 only (840 episodes); the held-out range is not used. Chatter rule unchanged: |command| >= 0.5 in >= 30% of a 1 s window AND >= 6 sign reversals in it.

## Delay 1 step (nominal)

| Controller | Suite | Success | Chatter trips | Median trip s | Reversals /s | Max reversals in 1 s | Max strong-only reversals in 1 s | Strong share (abs >= 0.5) | At limit share | Cmd dominant Hz | Cmd energy > 8 Hz | Lean RMS deg | Lean > 3 Hz RMS deg | Wheel drift /10 s | Final wheel speed | Copper W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p9_fit_v0 | release30 | 1/20 | 20 | 1.21 | 20.0 | 48 | 9 | 0.59 | 0.21 | 0.1 | 0.57 | 2.09 | 0.121 | 0.75 | 0.76 | 17.8 |
| p9_fit_v0 | push10 | 15/20 | 20 | 1.93 | 28.4 | 50 | 15 | 0.38 | 0.12 | 0.1 | 0.73 | 1.24 | 0.143 | 0.53 | 0.42 | 16.9 |
| p9_fit_v1_s11 | release30 | 9/20 | 20 | 1.00 | 22.0 | 46 | 28 | 0.66 | 0.27 | 0.1 | 0.78 | 0.81 | 0.092 | 0.32 | 0.73 | 19.7 |
| p9_fit_v1_s11 | push10 | 18/20 | 19 | 1.00 | 41.1 | 47 | 26 | 0.39 | 0.07 | 21.8 | 0.91 | 0.57 | 0.132 | 0.19 | 0.18 | 20.5 |
| p9_lqr | release30 | 20/20 | 0 | - | 1.9 | 19 | 0 | 0.09 | 0.00 | 0.0 | 0.53 | 0.31 | 0.068 | 0.09 | 0.32 | 2.6 |
| p9_lqr | push10 | 18/20 | 2 | 3.31 | 16.1 | 30 | 0 | 0.02 | 0.01 | 0.1 | 0.38 | 0.36 | 0.137 | 0.10 | 0.09 | 2.6 |
| p9_lqg | release30 | 20/20 | 0 | - | 0.1 | 2 | 0 | 0.00 | 0.00 | 0.0 | 0.36 | 0.21 | 0.042 | 0.02 | 0.16 | 0.5 |
| p9_lqg | push10 | 19/20 | 0 | - | 0.5 | 2 | 0 | 0.01 | 0.00 | 0.1 | 0.10 | 0.53 | 0.109 | 0.03 | 0.06 | 1.0 |
| p9_pd_script_defaults | release30 | 0/20 | 0 | - | 0.0 | 2 | 0 | 0.36 | 0.05 | 0.9 | 0.07 | - | - | - | 0.14 | 17.3 |
| p9_pd_script_defaults | push10 | 0/20 | 0 | - | 0.0 | 0 | 0 | 0.34 | 0.06 | 0.8 | 0.06 | 4.24 | 0.897 | - | 0.15 | 16.1 |
| p9_lqr_untuned | release30 | 20/20 | 0 | - | 26.8 | 46 | 0 | 0.01 | 0.00 | 0.0 | 0.89 | 0.16 | 0.075 | 0.02 | 0.12 | 4.3 |
| p9_lqr_untuned | push10 | 17/20 | 4 | 3.33 | 39.2 | 56 | 1 | 0.03 | 0.01 | 2.2 | 0.57 | 0.35 | 0.168 | 0.02 | 0.04 | 4.9 |
| p9_lqg_untuned | release30 | 20/20 | 0 | - | 0.1 | 2 | 0 | 0.20 | 0.00 | 0.0 | 0.15 | 0.43 | 0.048 | 0.12 | 0.43 | 1.4 |
| p9_lqg_untuned | push10 | 18/20 | 0 | - | 1.0 | 6 | 0 | 0.02 | 0.01 | 0.1 | 0.18 | 0.49 | 0.122 | 0.17 | 0.15 | 1.8 |

## Delay 2 steps

| Controller | Suite | Success | Chatter trips | Median trip s | Reversals /s | Max reversals in 1 s | Max strong-only reversals in 1 s | Strong share (abs >= 0.5) | At limit share | Cmd dominant Hz | Cmd energy > 8 Hz | Lean RMS deg | Lean > 3 Hz RMS deg | Wheel drift /10 s | Final wheel speed | Copper W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p9_fit_v0 | release30 | 1/20 | 20 | 1.00 | 23.3 | 62 | 16 | 0.63 | 0.24 | 0.1 | 0.67 | 2.10 | 0.173 | 0.75 | 0.74 | 19.9 |
| p9_fit_v0 | push10 | 12/20 | 20 | 1.00 | 29.9 | 68 | 22 | 0.49 | 0.14 | 5.4 | 0.73 | 1.39 | 0.197 | 0.51 | 0.34 | 19.8 |
| p9_fit_v1_s11 | release30 | 8/20 | 20 | 1.00 | 18.5 | 40 | 20 | 0.66 | 0.28 | 0.1 | 0.79 | 0.88 | 0.148 | 0.36 | 0.76 | 20.9 |
| p9_fit_v1_s11 | push10 | 16/20 | 19 | 1.00 | 28.3 | 46 | 21 | 0.39 | 0.12 | 10.9 | 0.88 | 0.60 | 0.190 | 0.20 | 0.16 | 20.8 |
| p9_lqr | release30 | 20/20 | 8 | 11.36 | 6.0 | 36 | 1 | 0.25 | 0.00 | 0.0 | 0.64 | 0.39 | 0.114 | 0.09 | 0.32 | 6.1 |
| p9_lqr | push10 | 17/20 | 7 | 3.33 | 26.3 | 46 | 2 | 0.04 | 0.01 | 2.3 | 0.40 | 0.45 | 0.199 | 0.10 | 0.09 | 5.2 |
| p9_lqg | release30 | 20/20 | 0 | - | 0.1 | 3 | 0 | 0.00 | 0.00 | 0.1 | 0.16 | 0.25 | 0.066 | 0.02 | 0.16 | 0.9 |
| p9_lqg | push10 | 18/20 | 1 | 3.94 | 0.9 | 4 | 0 | 0.01 | 0.00 | 0.3 | 0.07 | 0.54 | 0.138 | 0.03 | 0.06 | 1.8 |
| p9_pd_script_defaults | release30 | 0/20 | 0 | - | 0.0 | 1 | 0 | 0.37 | 0.06 | 1.0 | 0.07 | - | - | - | 0.13 | 17.2 |
| p9_pd_script_defaults | push10 | 0/20 | 0 | - | 0.0 | 0 | 0 | 0.35 | 0.07 | 0.8 | 0.06 | - | - | - | 0.14 | 16.3 |
| p9_lqr_untuned | release30 | 19/20 | 18 | 1.00 | 59.5 | 90 | 42 | 0.48 | 0.12 | 49.9 | 0.78 | 0.53 | 0.413 | 0.03 | 0.13 | 22.9 |
| p9_lqr_untuned | push10 | 15/20 | 17 | 1.00 | 63.5 | 90 | 33 | 0.45 | 0.10 | 49.9 | 0.63 | 0.60 | 0.398 | 0.02 | 0.04 | 21.9 |
| p9_lqg_untuned | release30 | 20/20 | 7 | 4.09 | 0.5 | 10 | 0 | 0.43 | 0.00 | 0.1 | 0.15 | 0.56 | 0.096 | 0.12 | 0.41 | 2.7 |
| p9_lqg_untuned | push10 | 18/20 | 7 | 3.65 | 4.8 | 18 | 1 | 0.07 | 0.02 | 0.4 | 0.13 | 0.55 | 0.178 | 0.17 | 0.15 | 4.1 |

## Delay 3 steps

| Controller | Suite | Success | Chatter trips | Median trip s | Reversals /s | Max reversals in 1 s | Max strong-only reversals in 1 s | Strong share (abs >= 0.5) | At limit share | Cmd dominant Hz | Cmd energy > 8 Hz | Lean RMS deg | Lean > 3 Hz RMS deg | Wheel drift /10 s | Final wheel speed | Copper W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p9_fit_v0 | release30 | 0/20 | 20 | 1.00 | 11.2 | 20 | 12 | 0.72 | 0.45 | 4.7 | 0.16 | 2.58 | 0.770 | 0.85 | 0.70 | 26.2 |
| p9_fit_v0 | push10 | 8/20 | 20 | 1.00 | 12.2 | 18 | 12 | 0.67 | 0.31 | 5.2 | 0.14 | 1.83 | 0.645 | 0.65 | 0.48 | 25.9 |
| p9_fit_v1_s11 | release30 | 4/20 | 20 | 1.00 | 12.0 | 16 | 14 | 0.75 | 0.50 | 5.9 | 0.17 | 1.57 | 0.610 | 0.45 | 0.73 | 28.5 |
| p9_fit_v1_s11 | push10 | 15/20 | 20 | 1.00 | 12.8 | 18 | 13 | 0.70 | 0.33 | 5.9 | 0.11 | 1.11 | 0.576 | 0.24 | 0.20 | 27.4 |
| p9_lqr | release30 | 14/20 | 16 | 1.00 | 6.9 | 16 | 8 | 0.66 | 0.35 | 3.6 | 0.04 | 1.55 | 0.813 | 0.17 | 0.55 | 25.9 |
| p9_lqr | push10 | 12/20 | 14 | 1.00 | 9.2 | 17 | 8 | 0.59 | 0.25 | 3.1 | 0.04 | 1.29 | 0.555 | 0.12 | 0.10 | 25.0 |
| p9_lqg | release30 | 20/20 | 10 | 1.33 | 1.9 | 10 | 0 | 0.13 | 0.00 | 4.6 | 0.02 | 0.60 | 0.344 | 0.02 | 0.14 | 7.5 |
| p9_lqg | push10 | 16/20 | 7 | 3.09 | 4.5 | 10 | 1 | 0.10 | 0.01 | 1.4 | 0.02 | 0.83 | 0.293 | 0.02 | 0.06 | 8.0 |
| p9_pd_script_defaults | release30 | 0/20 | 0 | - | 0.0 | 2 | 0 | 0.38 | 0.06 | 1.0 | 0.08 | - | - | - | 0.12 | 17.3 |
| p9_pd_script_defaults | push10 | 0/20 | 0 | - | 0.0 | 0 | 0 | 0.36 | 0.07 | 0.8 | 0.06 | 4.02 | 0.942 | - | 0.13 | 16.1 |
| p9_lqr_untuned | release30 | 0/20 | 12 | 1.00 | 4.5 | 6 | 6 | 0.88 | 0.79 | 1.6 | 0.04 | 5.89 | 1.634 | 0.59 | 0.06 | 32.5 |
| p9_lqr_untuned | push10 | 1/20 | 10 | 1.00 | 4.2 | 6 | 6 | 0.89 | 0.77 | 1.7 | 0.04 | 3.87 | 0.820 | 0.17 | 0.07 | 32.6 |
| p9_lqg_untuned | release30 | 15/20 | 16 | 1.00 | 7.9 | 10 | 4 | 0.64 | 0.34 | 4.3 | 0.05 | 1.32 | 0.931 | 0.15 | 0.51 | 24.3 |
| p9_lqg_untuned | push10 | 13/20 | 13 | 1.00 | 8.6 | 10 | 8 | 0.42 | 0.08 | 4.3 | 0.03 | 1.17 | 0.616 | 0.16 | 0.12 | 21.1 |

Medians over episodes. All values are SIMULATED (development seeds, CAD-estimate model); copper power is the simulator's I^2 R without motor inductance, not a measured loss, and wind-up is a property of these simulated runs. Wheel speed as a share of no-load speed. Lean measured from 2 s after the start to 0.5 s before a fall. 'Strong-only reversals' counts only sign changes between successive samples with |command| >= 0.5.

## Fall modes (failed episodes)

| Controller | Delay | Suite | Falls by mode |
|---|---|---|---|
| p9_fit_v0 | 1 | release30 | wheel speed near its limit, command pinned: 19 |
| p9_fit_v0 | 1 | push10 | command reversing at the fall: 2; wheel speed near its limit, command pinned: 3 |
| p9_fit_v0 | 2 | release30 | wheel speed near its limit, command pinned: 19 |
| p9_fit_v0 | 2 | push10 | command reversing at the fall: 4; other: 1; wheel speed near its limit, command pinned: 3 |
| p9_fit_v0 | 3 | release30 | other: 6; wheel speed near its limit, command pinned: 14 |
| p9_fit_v0 | 3 | push10 | command reversing at the fall: 4; other: 1; wheel speed near its limit, command pinned: 7 |
| p9_fit_v1_s11 | 1 | release30 | wheel speed near its limit, command pinned: 11 |
| p9_fit_v1_s11 | 1 | push10 | command reversing at the fall: 2 |
| p9_fit_v1_s11 | 2 | release30 | wheel speed near its limit, command pinned: 12 |
| p9_fit_v1_s11 | 2 | push10 | command pinned, wheel speed below 0.6: 1; command reversing at the fall: 2; other: 1 |
| p9_fit_v1_s11 | 3 | release30 | other: 2; wheel speed near its limit, command pinned: 14 |
| p9_fit_v1_s11 | 3 | push10 | command reversing at the fall: 3; other: 2 |
| p9_lqr | 1 | push10 | command reversing at the fall: 2 |
| p9_lqr | 2 | push10 | command reversing at the fall: 2; other: 1 |
| p9_lqr | 3 | release30 | command pinned, wheel speed below 0.6: 2; other: 2; wheel speed near its limit, command pinned: 2 |
| p9_lqr | 3 | push10 | command pinned, wheel speed below 0.6: 1; command reversing at the fall: 2; other: 5 |
| p9_lqg | 1 | push10 | other: 1 |
| p9_lqg | 2 | push10 | other: 2 |
| p9_lqg | 3 | push10 | other: 4 |
| p9_pd_script_defaults | 1 | release30 | other: 20 |
| p9_pd_script_defaults | 1 | push10 | other: 20 |
| p9_pd_script_defaults | 2 | release30 | other: 20 |
| p9_pd_script_defaults | 2 | push10 | other: 20 |
| p9_pd_script_defaults | 3 | release30 | other: 20 |
| p9_pd_script_defaults | 3 | push10 | other: 20 |
| p9_lqr_untuned | 1 | push10 | command reversing at the fall: 2; other: 1 |
| p9_lqr_untuned | 2 | release30 | command pinned, wheel speed below 0.6: 1 |
| p9_lqr_untuned | 2 | push10 | command pinned, wheel speed below 0.6: 1; command reversing at the fall: 1; other: 3 |
| p9_lqr_untuned | 3 | release30 | command pinned, wheel speed below 0.6: 2; other: 18 |
| p9_lqr_untuned | 3 | push10 | command pinned, wheel speed below 0.6: 4; other: 15 |
| p9_lqg_untuned | 1 | push10 | command pinned, wheel speed below 0.6: 1; other: 1 |
| p9_lqg_untuned | 2 | push10 | other: 2 |
| p9_lqg_untuned | 3 | release30 | wheel speed near its limit, command pinned: 5 |
| p9_lqg_untuned | 3 | push10 | command pinned, wheel speed below 0.6: 1; command reversing at the fall: 5; other: 1 |

## Where the trips happen

| Controller | Delay | Suite | Trips | Trips in the first 10 s (training length) | Episodes that also trip when counting only strong reversals |
|---|---|---|---|---|---|
| p9_fit_v0 | 1 | release30 | 20 | 19 | 11 |
| p9_fit_v0 | 1 | push10 | 20 | 20 | 12 |
| p9_fit_v0 | 2 | release30 | 20 | 20 | 17 |
| p9_fit_v0 | 2 | push10 | 20 | 20 | 15 |
| p9_fit_v0 | 3 | release30 | 20 | 20 | 19 |
| p9_fit_v0 | 3 | push10 | 20 | 20 | 18 |
| p9_fit_v1_s11 | 1 | release30 | 20 | 20 | 18 |
| p9_fit_v1_s11 | 1 | push10 | 19 | 19 | 17 |
| p9_fit_v1_s11 | 2 | release30 | 20 | 20 | 19 |
| p9_fit_v1_s11 | 2 | push10 | 19 | 19 | 16 |
| p9_fit_v1_s11 | 3 | release30 | 20 | 20 | 19 |
| p9_fit_v1_s11 | 3 | push10 | 20 | 20 | 20 |
| p9_lqr | 1 | push10 | 2 | 2 | 0 |
| p9_lqr | 2 | release30 | 8 | 2 | 0 |
| p9_lqr | 2 | push10 | 7 | 7 | 0 |
| p9_lqr | 3 | release30 | 16 | 14 | 12 |
| p9_lqr | 3 | push10 | 14 | 14 | 11 |
| p9_lqg | 2 | push10 | 1 | 1 | 0 |
| p9_lqg | 3 | release30 | 10 | 9 | 7 |
| p9_lqg | 3 | push10 | 7 | 7 | 4 |
| p9_lqr_untuned | 1 | push10 | 4 | 4 | 0 |
| p9_lqr_untuned | 2 | release30 | 18 | 18 | 18 |
| p9_lqr_untuned | 2 | push10 | 17 | 17 | 17 |
| p9_lqr_untuned | 3 | release30 | 12 | 12 | 10 |
| p9_lqr_untuned | 3 | push10 | 10 | 10 | 10 |
| p9_lqg_untuned | 2 | release30 | 7 | 6 | 1 |
| p9_lqg_untuned | 2 | push10 | 7 | 7 | 0 |
| p9_lqg_untuned | 3 | release30 | 16 | 16 | 10 |
| p9_lqg_untuned | 3 | push10 | 13 | 13 | 11 |

## Fairness checks

- Observation, delay 1: harness v0 input vs deployed v0 observation over 600 closed-loop steps, max abs difference 0.0
- Observation, delay 2: harness v0 input vs deployed v0 observation over 600 closed-loop steps, max abs difference 0.0
- Observation, delay 3: harness v0 input vs deployed v0 observation over 600 closed-loop steps, max abs difference 0.0
- PPO training conditions: {'episode_s': 10.0, 'delay_steps': '1-3 (randomised per episode)', 'randomize_scale': 0.3, 'theta_bias_max_deg': 1.5, 'source': 'configs/train_p9_fit.toml'}
- LQR/LQG: development-tuned weights {'lqr': {'kind': 'lqr', 'q_omega': 300.0, 'r': 3.0, 'design_delay': 1, 'name': 'p9_lqr', 'tuning_success': 0.9875, 'tuning_power_W': 5.7605266090120875}, 'lqg': {'kind': 'lqg', 'q_omega': 50.0, 'r': 3.0, 'design_delay': 1, 'process_std': 0.02, 'name': 'p9_lqg', 'tuning_success': 0.975, 'tuning_power_W': 2.302370805261617}}; also run untuned (class defaults: q_omega 100, r 1, process_std 0.05).

## v0 on hardware against simulation, decimated identically (0.5 s samples, first 22 s)

| Source | Samples or episodes | abs command >= 0.5 | At limit | Sign differs between successive 0.5 s samples |
|---|---|---|---|---|
| Hardware rl_073543 (excerpt, max_duty 1.0) | 45 samples | 0.64 | 0.31 | 0.41 |
| Simulation p9_fit_v0, release30, delay 1 | 2 episodes lasting 22 s | 0.47 (0.34-0.59) | 0.12 (0.07-0.18) | 0.31 (0.16-0.47) |
| Simulation p9_fit_v1_s11, release30, delay 1 | 14 episodes lasting 22 s | 0.60 (0.23-0.73) | 0.19 (0.02-0.39) | 0.31 (0.05-0.56) |
| Simulation p9_lqr, release30, delay 1 | 20 episodes lasting 22 s | 0.05 (0.00-0.75) | 0.00 (0.00-0.02) | 0.02 (0.00-0.33) |
| Simulation p9_lqg, release30, delay 1 | 20 episodes lasting 22 s | 0.02 (0.00-0.02) | 0.00 (0.00-0.02) | 0.00 (0.00-0.19) |

Simulation: median (min-max) over episodes. Hardware: the every-50th-row excerpt of rl_073543 (45 rows, 0-22.0 s); a second excerpt holds its last 40 rows at 100 Hz (21.78-22.17 s, all at -1.000) and shares the 22.000 s row with the first (85 rows, 84 unique samples); it is not used in these 0.5 s statistics. Samples 0.5 s apart cannot show high-frequency chatter, continuous saturation or wind-up (P9 has no wheel-speed sensor), and the 1 s chatter rule cannot be evaluated on them; that needs the full 100 Hz log from the Pi.

