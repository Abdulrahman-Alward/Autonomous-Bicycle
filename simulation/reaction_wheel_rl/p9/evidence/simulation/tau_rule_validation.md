# #87 tau_eff reliability rule: independent check (simulation)

SYNTHETIC: simulator logs with known truth, not hardware evidence. Rule and thresholds unchanged from `tau_identifiability.md` (alpha fixed from releases, R2 >= 0.5, tau profile not flat (SSE rise >= 0.5% at tau x0.5 and x2)); the reported interval uses the error band found there (-8 % to +22 %). Fresh balancing-log seeds (24-39, 54-57, 92-99), fresh release seeds (70-79), robots not used before: 12 draws from the training randomisation and 4 stress robots (multipliers on the nominal estimate: high_friction: b_w x4, tau_c x3; weak_motor: K_t x0.55, R x2; weak_motor_high_friction: K_t x0.55, R x2, b_w x4, tau_c x3; intermediate: K_t x0.75, R x1.4, b_w x2, tau_c x1.5). True delay 1 step. Each case: 10 releases + 4 balancing logs of up to 20 s, 30-draw bootstrap.

| Robots | Cases | Accepted | Rejected | Accepted: tau_eff error median (min to max) | Accepted outside the reported interval | Accepted with error > 30 % | Reported-interval coverage (accepted) | Bootstrap CI95 coverage (accepted / all) | Rejected: tau_eff error (min to max) | Rejected although within 10 % | Rejection reasons |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random draws (training distribution) | 36 | 24 | 12 | +6 % (-12 % to +24 %) | 3 | 0 | 21/24 | 13/24 / 21/36 | -8 % to +19 % | 10 | R2 < 0.5: 6, flat profile: 8 |
| high_friction | 7 | 7 | 0 | +14 % (-0 % to +22 %) | 0 | 0 | 7/7 | 5/7 / 5/7 | - | 0 | - |
| weak_motor | 7 | 0 | 7 | - | 0 | 0 | 0/0 | 0/0 / 2/7 | -38 % to +41 % | 2 | R2 < 0.5: 7, flat profile: 7 |
| weak_motor_high_friction | 7 | 0 | 7 | - | 0 | 0 | 0/0 | 0/0 / 5/7 | -27 % to +41 % | 2 | R2 < 0.5: 7, flat profile: 7 |
| intermediate | 7 | 1 | 6 | -18 % (-18 % to -18 %) | 1 | 0 | 0/1 | 0/1 / 6/7 | -12 % to +6 % | 5 | flat profile: 6, R2 < 0.5: 1 |
| all | 64 | 32 | 32 | +8 % (-18 % to +24 %) | 4 | 0 | 28/32 | 18/32 / 39/64 | -38 % to +41 % | 19 | R2 < 0.5: 21, flat profile: 28 |

Accepted = the analyzer reports tau_eff as reliable. "Outside the reported interval" = accepted, but the true tau_eff lies outside the interval the analyzer prints from the derivation band: these are the cases wrongly classified as reliable at the stated accuracy. A rejection reason is counted once per failed condition.

## Cases

| Robot | Log seeds | True tau_eff s | Estimate s | Error | R2 | Profile rise | Accepted | Reported interval s | Contains truth |
|---|---|---|---|---|---|---|---|---|---|
| draw_87001 | 24-27 | 0.995 | 1.091 | +10 % | 0.83 | 0.61 % | yes | 0.891-1.182 | yes |
| draw_87001 | 28-31 | 0.995 | 0.993 | -0 % | 0.84 | 0.68 % | yes | 0.811-1.076 | yes |
| draw_87001 | 32-35 | 0.995 | 1.000 | +0 % | 0.77 | 0.66 % | yes | 0.816-1.083 | yes |
| draw_87002 | 28-31 | 1.068 | 1.194 | +12 % | 0.37 | 0.14 % | no | 0.755-1.970 | yes |
| draw_87002 | 32-35 | 1.068 | 1.144 | +7 % | 0.27 | 0.17 % | no | 0.723-1.888 | yes |
| draw_87002 | 36-39 | 1.068 | 1.036 | -3 % | 0.37 | 0.63 % | no | 0.655-1.710 | yes |
| draw_87003 | 32-35 | 0.496 | 0.563 | +14 % | 0.95 | 2.59 % | yes | 0.460-0.610 | yes |
| draw_87003 | 36-39 | 0.496 | 0.542 | +9 % | 0.96 | 2.57 % | yes | 0.443-0.588 | yes |
| draw_87003 | 54-57 | 0.496 | 0.572 | +15 % | 0.95 | 2.61 % | yes | 0.467-0.620 | yes |
| draw_87004 | 36-39 | 0.564 | 0.697 | +24 % | 0.66 | 0.57 % | yes | 0.569-0.755 | NO |
| draw_87004 | 54-57 | 0.564 | 0.537 | -5 % | 0.60 | 0.28 % | no | 0.339-0.886 | yes |
| draw_87004 | 92-95 | 0.564 | 0.588 | +4 % | 0.65 | 0.46 % | no | 0.372-0.971 | yes |
| draw_87005 | 54-57 | 0.482 | 0.536 | +11 % | 0.66 | 0.74 % | yes | 0.438-0.581 | yes |
| draw_87005 | 92-95 | 0.482 | 0.498 | +3 % | 0.69 | 0.69 % | yes | 0.407-0.540 | yes |
| draw_87005 | 96-99 | 0.482 | 0.567 | +18 % | 0.69 | 0.80 % | yes | 0.463-0.614 | yes |
| draw_87006 | 92-95 | 1.008 | 0.999 | -1 % | 0.49 | 0.69 % | no | 0.632-1.649 | yes |
| draw_87006 | 96-99 | 1.008 | 1.204 | +19 % | 0.48 | 0.85 % | no | 0.761-1.987 | yes |
| draw_87006 | 24-27 | 1.008 | 1.058 | +5 % | 0.52 | 0.85 % | yes | 0.864-1.147 | yes |
| draw_87007 | 96-99 | 0.680 | 0.757 | +11 % | 0.89 | 1.28 % | yes | 0.618-0.820 | yes |
| draw_87007 | 24-27 | 0.680 | 0.827 | +22 % | 0.88 | 1.27 % | yes | 0.675-0.896 | yes |
| draw_87007 | 28-31 | 0.680 | 0.755 | +11 % | 0.89 | 0.89 % | yes | 0.616-0.818 | yes |
| draw_87008 | 24-27 | 1.509 | 1.517 | +1 % | 0.69 | 0.95 % | yes | 1.239-1.644 | yes |
| draw_87008 | 28-31 | 1.509 | 1.594 | +6 % | 0.67 | 0.41 % | no | 1.008-2.631 | yes |
| draw_87008 | 32-35 | 1.509 | 1.414 | -6 % | 0.55 | 0.22 % | no | 0.894-2.333 | yes |
| draw_87009 | 28-31 | 1.376 | 1.425 | +4 % | 0.84 | 1.03 % | yes | 1.164-1.545 | yes |
| draw_87009 | 32-35 | 1.376 | 1.357 | -1 % | 0.81 | 0.91 % | yes | 1.108-1.470 | yes |
| draw_87009 | 36-39 | 1.376 | 1.368 | -1 % | 0.85 | 1.01 % | yes | 1.117-1.483 | yes |
| draw_87010 | 32-35 | 0.947 | 0.834 | -12 % | 0.68 | 0.52 % | yes | 0.681-0.904 | NO |
| draw_87010 | 36-39 | 0.947 | 0.932 | -2 % | 0.75 | 0.66 % | yes | 0.761-1.010 | yes |
| draw_87010 | 54-57 | 0.947 | 0.860 | -9 % | 0.72 | 0.76 % | yes | 0.703-0.932 | NO |
| draw_87011 | 36-39 | 1.127 | 1.206 | +7 % | 0.73 | 0.68 % | yes | 0.985-1.307 | yes |
| draw_87011 | 54-57 | 1.127 | 1.368 | +21 % | 0.71 | 0.60 % | yes | 1.117-1.482 | yes |
| draw_87011 | 92-95 | 1.127 | 1.108 | -2 % | 0.74 | 0.53 % | yes | 0.904-1.200 | yes |
| draw_87012 | 54-57 | 0.902 | 0.924 | +2 % | 0.47 | 0.51 % | no | 0.584-1.525 | yes |
| draw_87012 | 92-95 | 0.902 | 0.827 | -8 % | 0.51 | 0.50 % | no | 0.523-1.365 | yes |
| draw_87012 | 96-99 | 0.902 | 0.970 | +8 % | 0.52 | 0.48 % | no | 0.613-1.601 | yes |
| high_friction | 24-27 | 0.652 | 0.795 | +22 % | 0.81 | 1.36 % | yes | 0.649-0.862 | yes |
| high_friction | 28-31 | 0.652 | 0.688 | +6 % | 0.80 | 0.79 % | yes | 0.562-0.746 | yes |
| high_friction | 32-35 | 0.652 | 0.746 | +15 % | 0.74 | 0.73 % | yes | 0.609-0.809 | yes |
| high_friction | 36-39 | 0.652 | 0.743 | +14 % | 0.79 | 1.10 % | yes | 0.607-0.805 | yes |
| high_friction | 54-57 | 0.652 | 0.724 | +11 % | 0.77 | 1.25 % | yes | 0.591-0.785 | yes |
| high_friction | 92-95 | 0.652 | 0.650 | -0 % | 0.79 | 1.18 % | yes | 0.531-0.705 | yes |
| high_friction | 96-99 | 0.652 | 0.749 | +15 % | 0.80 | 0.89 % | yes | 0.611-0.811 | yes |
| weak_motor | 24-27 | 3.850 | 2.954 | -23 % | 0.27 | 0.03 % | no | 1.867-4.874 | yes |
| weak_motor | 28-31 | 3.850 | 5.413 | +41 % | 0.25 | -0.05 % | no | 3.421-8.933 | yes |
| weak_motor | 32-35 | 3.850 | 2.378 | -38 % | 0.15 | 0.03 % | no | 1.503-3.925 | yes |
| weak_motor | 36-39 | 3.850 | 3.231 | -16 % | 0.22 | 0.03 % | no | 2.042-5.332 | yes |
| weak_motor | 54-57 | 3.850 | 3.339 | -13 % | 0.20 | 0.02 % | no | 2.111-5.511 | yes |
| weak_motor | 92-95 | 3.850 | 3.482 | -10 % | 0.22 | -0.00 % | no | 2.201-5.746 | yes |
| weak_motor | 96-99 | 3.850 | 4.003 | +4 % | 0.23 | 0.00 % | no | 2.530-6.605 | yes |
| weak_motor_high_friction | 24-27 | 2.132 | 2.125 | -0 % | 0.23 | 0.11 % | no | 1.343-3.507 | yes |
| weak_motor_high_friction | 28-31 | 2.132 | 3.006 | +41 % | 0.18 | 0.01 % | no | 1.900-4.961 | yes |
| weak_motor_high_friction | 32-35 | 2.132 | 2.779 | +30 % | 0.11 | -0.25 % | no | 1.756-4.586 | yes |
| weak_motor_high_friction | 36-39 | 2.132 | 2.024 | -5 % | 0.24 | 0.15 % | no | 1.279-3.340 | yes |
| weak_motor_high_friction | 54-57 | 2.132 | 1.633 | -23 % | 0.17 | 0.26 % | no | 1.032-2.696 | yes |
| weak_motor_high_friction | 92-95 | 2.132 | 1.725 | -19 % | 0.21 | 0.09 % | no | 1.090-2.847 | yes |
| weak_motor_high_friction | 96-99 | 2.132 | 1.563 | -27 % | 0.22 | 0.16 % | no | 0.988-2.579 | yes |
| intermediate | 24-27 | 1.553 | 1.266 | -18 % | 0.58 | 0.65 % | yes | 1.034-1.372 | NO |
| intermediate | 28-31 | 1.553 | 1.556 | +0 % | 0.56 | 0.22 % | no | 0.983-2.567 | yes |
| intermediate | 32-35 | 1.553 | 1.461 | -6 % | 0.41 | 0.10 % | no | 0.923-2.411 | yes |
| intermediate | 36-39 | 1.553 | 1.450 | -7 % | 0.54 | 0.49 % | no | 0.916-2.392 | yes |
| intermediate | 54-57 | 1.553 | 1.360 | -12 % | 0.50 | 0.23 % | no | 0.859-2.244 | yes |
| intermediate | 92-95 | 1.553 | 1.504 | -3 % | 0.54 | 0.44 % | no | 0.950-2.482 | yes |
| intermediate | 96-99 | 1.553 | 1.641 | +6 % | 0.53 | 0.47 % | no | 1.037-2.707 | yes |
