# P9 continuation candidates vs frozen P9-fit v0 (frozen suite p9_eval_v1, SIMULATION ONLY)

Protocol freeze: frozen now.

## Long-horizon balancing and disturbance recovery

| Policy | release60 survival (60 s) | release60 median s | push_levels recovered | recovery s median / p90 | push max lean deg (median) | overshoots | push_random60 survival | handoff10 full 10 s | sat. share (release60) | 2-8 Hz share | final w median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v0 | 0.010 | 9.5 | 0.453 | 0.19 / 0.49 | 6.4 | 1.86 | 0.000 | 0.675 | 0.331 | 0.263 | 0.75 |
| p9_fit_v1/seed_10 | 0.200 | 17.8 | 0.607 | 0.19 / 0.61 | 5.7 | 1.66 | 0.190 | 0.905 | 0.307 | 0.225 | 0.76 |
| p9_fit_v1/seed_11 | 0.215 | 19.1 | 0.610 | 0.19 / 0.59 | 5.7 | 1.93 | 0.200 | 0.930 | 0.363 | 0.255 | 0.75 |
| p9_fit_v1/seed_12 | 0.250 | 19.8 | 0.590 | 0.18 / 0.49 | 6.0 | 1.64 | 0.240 | 0.940 | 0.335 | 0.253 | 0.74 |
| p9_fit_v0c/seed_10 | 0.010 | 9.5 | 0.483 | 0.20 / 0.45 | 6.4 | 1.82 | 0.000 | 0.685 | 0.377 | 0.265 | 0.73 |
| p9_fit_v0c/seed_11 | 0.010 | 9.8 | 0.477 | 0.19 / 0.47 | 5.8 | 2.23 | 0.000 | 0.685 | 0.443 | 0.307 | 0.73 |
| p9_fit_v0c/seed_12 | 0.005 | 10.0 | 0.460 | 0.18 / 0.50 | 6.5 | 1.45 | 0.010 | 0.685 | 0.388 | 0.264 | 0.75 |

## Push recovery by size (fraction recovered within 2 deg and held 1 s)

| Policy | 0.004 N m s | 0.008 N m s | 0.01 N m s | 0.012 N m s | 0.014 N m s |
|---|---|---|---|---|---|
| v0 | 0.65 | 0.48 | 0.57 | 0.40 | 0.17 |
| p9_fit_v1/seed_10 | 0.88 | 0.72 | 0.72 | 0.47 | 0.25 |
| p9_fit_v1/seed_11 | 0.92 | 0.70 | 0.68 | 0.47 | 0.28 |
| p9_fit_v1/seed_12 | 0.90 | 0.73 | 0.72 | 0.40 | 0.20 |
| p9_fit_v0c/seed_10 | 0.65 | 0.55 | 0.65 | 0.37 | 0.20 |
| p9_fit_v0c/seed_11 | 0.63 | 0.55 | 0.58 | 0.40 | 0.22 |
| p9_fit_v0c/seed_12 | 0.68 | 0.52 | 0.60 | 0.33 | 0.17 |

## Pre-registered decision (paired on identical seeds; CI95 by bootstrap)

| Candidate | A: release60 survival diff [CI95] | B: push recovered diff [CI95] | worst level diff | G1 sat | G2 osc | G3 handoff10 | passes |
|---|---|---|---|---|---|---|---|
| p9_fit_v1/seed_10 | +0.190 [+0.135, +0.245] | +0.153 [+0.103, +0.207] | +0.067 | True | True | True | **True** |
| p9_fit_v1/seed_11 | +0.205 [+0.150, +0.260] | +0.157 [+0.103, +0.210] | +0.067 | True | True | True | **True** |
| p9_fit_v1/seed_12 | +0.240 [+0.180, +0.300] | +0.137 [+0.087, +0.190] | +0.000 | True | True | True | **True** |
| p9_fit_v0c/seed_10 | +0.000 [-0.015, +0.015] | +0.030 [+0.003, +0.060] | -0.033 | True | True | True | **False** |
| p9_fit_v0c/seed_11 | +0.000 [-0.015, +0.015] | +0.023 [-0.003, +0.053] | -0.017 | False | True | True | **False** |
| p9_fit_v0c/seed_12 | -0.005 [-0.015, +0.000] | +0.007 [-0.027, +0.040] | -0.067 | False | True | True | **False** |

## Verdict per training configuration

- **p9_fit_v1**: 3/3 seeds pass -> qualifies; named policy (highest validation return): `p9_fit_v1/seed_11`
  - release60.survival: 0.200, 0.215, 0.250
  - release60.median_duration_s: 17.830, 19.100, 19.825
  - push_levels.push_recovered: 0.607, 0.610, 0.590
  - push_random60.survival: 0.190, 0.200, 0.240
  - handoff10.survival: 0.905, 0.930, 0.940
- **p9_fit_v0c**: 0/3 seeds pass -> does NOT qualify; v0 stays the reference
  - release60.survival: 0.010, 0.010, 0.005
  - release60.median_duration_s: 9.475, 9.845, 9.965
  - push_levels.push_recovered: 0.483, 0.477, 0.460
  - push_random60.survival: 0.000, 0.000, 0.010
  - handoff10.survival: 0.685, 0.685, 0.685

A qualifying candidate replaces v0 only as the SIMULATION reference. On the robot it must still win the operator-authorised hardware A/B evaluation of p9_learn.py; v0 stays deployed until then.
