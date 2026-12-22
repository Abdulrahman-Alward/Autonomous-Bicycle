# #87 wheel time constant (tau, tau_eff): identifiability in simulation

SYNTHETIC: simulator logs with known truth, not hardware evidence. True delay 1 step, alpha fixed from 10 motor-off releases, 4 balancing logs of up to 20 s per identification (same robots, sensor model and seeds as `delay_validation.md`). tau = wheel time constant without friction (R c / K_t^2); tau_eff = tau / (1 + phi_v), the wheel's small-signal time constant including viscous friction (the effective time constant: neither the motor-only time constant tau nor the end-to-end delay, which is a separate quantity and not measured); phi_v and phi_c = viscous and Coulomb wheel friction, sat = current limit, all in the model's normalised units.

## 1. Repeatability over 10 log sets (30-draw bootstrap per set)

| Robot | True tau s | tau error median (min to max) | True tau_eff s | tau_eff error median (min to max) | phi_v true / estimates | phi_c true / estimates | R2 | Bootstrap CI95 contains true tau | ... contains true tau_eff | Sets with a friction or limit estimate at its bound |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal | 0.80 | +6 % (-9 % to +21 %) | 0.75 | +4 % (-8 % to +21 %) | 0.056 / 0.017-0.101 | 0.022 / 0.010-0.034 | 0.81-0.84 | 6/10 | 5/10 | 0/10 |
| handoff_stand_in | 4.90 | -47 % (-63 % to +166 %) | 3.02 | -16 % (-39 % to +58 %) | 0.626 / 0.000-2.000 | 0.146 / 0.000-0.239 | 0.12-0.19 | 6/10 | 5/10 | 6/10 |
| draw_7 | 0.33 | +12 % (-7 % to +23 %) | 0.32 | +13 % (-6 % to +22 %) | 0.042 / 0.018-0.056 | 0.011 / 0.002-0.022 | 0.77-0.80 | 4/10 | 5/10 | 0/10 |
| draw_8 | 1.06 | +3 % (-4 % to +26 %) | 1.05 | +2 % (-5 % to +17 %) | 0.013 / 0.000-0.092 | 0.022 / 0.008-0.033 | 0.56-0.64 | 8/10 | 9/10 | 2/10 |

Reliability rule used by scripts/p9_analyze_logs.py: alpha fixed from releases, R2 >= 0.5, tau profile not flat (SSE rise >= 0.5% at tau x0.5 and x2). The threshold and the error band below were derived from these same log sets; their independent check on new seeds and robots is `tau_rule_validation.md`.

| Robot | Sets classed reliable | Sets with a flat tau profile | Profile SSE rise, min over x0.5 / x2 (min to max) |
|---|---|---|---|
| nominal | 10/10 | 0/10 | 0.72 % to 1.17 % |
| handoff_stand_in | 0/10 | 10/10 | -0.06 % to 0.10 % |
| draw_7 | 10/10 | 0/10 | 0.84 % to 1.42 % |
| draw_8 | 5/10 | 5/10 | 0.40 % to 0.57 % |

Reliable fits (25 sets): tau_eff error -8 % to +22 % (median +6 %).

Unreliable fits (15 sets): tau_eff error -39 % to +58 % (median -7 %).

## 2. Causes: one effect removed at a time (5 log sets each; baseline = the first 5 sets above)

| Robot | Condition | tau error median (min to max) | tau_eff error median (min to max) | R2 |
|---|---|---|---|---|
| nominal | baseline | +2 % (-9 % to +21 %) | +3 % (-8 % to +21 %) | 0.82-0.83 |
| nominal | no_sensor_noise | +2 % (-9 % to +7 %) | +2 % (-4 % to +4 %) | 0.99-1.00 |
| nominal | no_viscous_friction | +3 % (-2 % to +20 %) | +3 % (-4 % to +19 %) | 0.82-0.84 |
| nominal | no_coulomb_friction | +7 % (+2 % to +12 %) | +8 % (+2 % to +13 %) | 0.83-0.84 |
| nominal | dither_0.10 | +10 % (-1 % to +19 %) | +10 % (-1 % to +19 %) | 0.83-0.85 |
| nominal | three_times_data | +10 % (+5 % to +14 %) | +11 % (+6 % to +15 %) | 0.82-0.84 |
| handoff_stand_in | baseline | -42 % (-63 % to +166 %) | -11 % (-39 % to +44 %) | 0.13-0.19 |
| handoff_stand_in | no_sensor_noise | -44 % (-57 % to -17 %) | -15 % (-30 % to -6 %) | 0.91-0.98 |
| handoff_stand_in | no_viscous_friction | -8 % (-22 % to +153 %) | -22 % (-41 % to +20 %) | 0.15-0.19 |
| handoff_stand_in | no_coulomb_friction | -47 % (-54 % to -24 %) | -15 % (-25 % to +4 %) | 0.18-0.23 |
| handoff_stand_in | dither_0.10 | -40 % (-44 % to -24 %) | -14 % (-27 % to +23 %) | 0.16-0.23 |
| handoff_stand_in | three_times_data | -43 % (-53 % to -17 %) | -17 % (-25 % to -7 %) | 0.13-0.17 |

## 3. Profile: fit with tau held at a multiple of its true value (log set 0-3; everything else refitted)

| Robot | tau x0.33 | tau x0.5 | tau x0.7 | tau x1 | tau x1.4 | tau x2 | tau x3 |
|---|---|---|---|---|---|---|---|
| nominal | SSE x1.0241, phi_v 0.09 | SSE x1.0122, phi_v 0.06 | SSE x1.0050, phi_v 0.05 | SSE x1.0000, phi_v 0.06 | SSE x1.0014, phi_v 0.06 | SSE x1.0205, phi_v 0.14 | SSE x1.0702, phi_v 0.43 |
| handoff_stand_in | SSE x1.0032, phi_v 0.00 | SSE x1.0001, phi_v 0.00 | SSE x1.0002, phi_v 0.21 | SSE x1.0000, phi_v 0.95 | SSE x1.0000, phi_v 1.69 | SSE x1.0005, phi_v 2.00 | SSE x1.0055, phi_v 2.00 |
| draw_7 | SSE x1.0286, phi_v 0.06 | SSE x1.0115, phi_v 0.06 | SSE x1.0039, phi_v 0.05 | SSE x1.0000, phi_v 0.05 | SSE x1.0022, phi_v 0.02 | SSE x1.0355, phi_v 0.00 | SSE x1.1238, phi_v 0.11 |
| draw_8 | SSE x1.0108, phi_v 0.02 | SSE x1.0056, phi_v 0.00 | SSE x1.0020, phi_v 0.00 | SSE x1.0000, phi_v 0.01 | SSE x1.0012, phi_v 0.06 | SSE x1.0069, phi_v 0.28 | SSE x1.0177, phi_v 0.76 |

SSE relative to the best point on the profile. A ratio close to 1 over a wide range of tau means the logs cannot tell those values apart.
