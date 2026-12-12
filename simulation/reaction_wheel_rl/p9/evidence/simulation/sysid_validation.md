# P9 system identification: validation on simulator logs with known truth

SIMULATION ONLY. Realistic sensor/actuator model, 1 deg zero error. Errors are estimate minus truth (relative, or degrees for the balance point). These bound the method's error when the model structure is right; they are not a statement about the real P9.

| Truth | Data | alpha | s of data | alpha | beta | tau | sat | phi_c | theta_e_deg |
|---|---|---|---|---|---|---|---|---|---|
| nominal | release_x10 | - | 4 | -4% |  |  |  |  | +0.00deg |
| nominal | v0_no_dither | free | 43 | +55% | -6% | +67% | +2% | -95% | -0.02deg |
| nominal | v0_no_dither | release | 43 | -4% | -5% | +1% | +3% | +1% | -0.02deg |
| nominal | v0_dither_0.10 | free | 42 | +52% | -6% | +58% | +2% | -64% | -0.07deg |
| nominal | v0_dither_0.10 | release | 42 | -4% | -8% | +9% | +6% | -1% | +0.13deg |
| handoff_stand_in | release_x10 | - | 4 | -5% |  |  |  |  | -0.01deg |
| handoff_stand_in | v0_no_dither | free | 22 | +19% | -11% | +77% | +30% | -100% | +0.47deg |
| handoff_stand_in | v0_no_dither | release | 22 | -5% | -10% | -5% | +30% | -100% | +0.93deg |
| handoff_stand_in | v0_dither_0.10 | free | 21 | +20% | -13% | +23% | +30% | -100% | +0.42deg |
| handoff_stand_in | v0_dither_0.10 | release | 21 | -5% | -11% | -7% | +30% | -100% | +0.66deg |
| draw_7 | release_x10 | - | 4 | -2% |  |  |  |  | -0.03deg |
| draw_7 | v0_no_dither | free | 21 | +46% | -9% | +51% | +7% | -98% | -0.16deg |
| draw_7 | v0_no_dither | release | 21 | -2% | -8% | +10% | +7% | -7% | +0.05deg |
| draw_7 | v0_dither_0.10 | free | 21 | +61% | -10% | +58% | +7% | -50% | -0.26deg |
| draw_7 | v0_dither_0.10 | release | 21 | -2% | -9% | +8% | +8% | +79% | +0.01deg |
| draw_8 | release_x10 | - | 4 | -4% |  |  |  |  | -0.00deg |
| draw_8 | v0_no_dither | free | 60 | +38% | -6% | +53% | +5% | -66% | +0.01deg |
| draw_8 | v0_no_dither | release | 60 | -4% | -5% | -1% | +7% | +34% | -0.07deg |
| draw_8 | v0_dither_0.10 | free | 58 | +32% | -6% | +41% | +3% | -62% | -0.01deg |
| draw_8 | v0_dither_0.10 | release | 58 | -4% | -5% | -7% | +4% | +26% | -0.08deg |

## Worst case over the truths

| Data / alpha | alpha | beta | tau | sat | phi_c | theta_e_deg |
|---|---|---|---|---|---|---|
| v0_no_dither/alpha_free | 55 % | 11 % | 77 % | 30 % | 100 % | 0.47 deg |
| v0_no_dither/alpha_release | 5 % | 10 % | 10 % | 30 % | 100 % | 0.93 deg |
| v0_dither_0.10/alpha_free | 61 % | 13 % | 58 % | 30 % | 100 % | 0.42 deg |
| v0_dither_0.10/alpha_release | 5 % | 11 % | 9 % | 30 % | 100 % | 0.66 deg |

Motor-off releases (10 per truth): alpha within 4.7 %, balance point within 0.03 deg. Systematic: a release measures alpha between m g h / a and m g h / J_B depending on how strongly bearing friction drags the wheel along (c / J_B ~ 5 % for P9).

Bootstrap intervals from `identify()` under-cover in these checks (some exclude the truth), so the error bands in this table, not the bootstrap intervals, are the stated accuracy of the method.
