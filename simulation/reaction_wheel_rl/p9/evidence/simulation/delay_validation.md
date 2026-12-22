# P9 delay identification across true delays (#87) - SIMULATION ONLY

Question: does `p9/sysid.py` recover the command delay when it is not 1 step, and what happens to the wheel time constant (motor response time) then? Logs from the simulator with known truth; alpha fixed from 10 motor-off releases. These numbers bound the method when the model structure is right; they say nothing about whether the real P9 follows the model.

Identification grid: delays [0, 1, 2, 3, 4] control steps (10 ms each).

| True delay (steps) | Cases | Identified | Insufficient data | Delay correct | Worst tau error | Worst beta error | Smallest runner-up SSE ratio | Median s of data |
|---|---|---|---|---|---|---|---|---|
| 0 | 8 | 8 | 0 | 8 / 8 | 55 % | 39 % | 1.410 | 33 |
| 1 | 8 | 8 | 0 | 8 / 8 | 45 % | 7 % | 1.159 | 34 |
| 2 | 8 | 8 | 0 | 8 / 8 | 36 % | 6 % | 1.060 | 33 |
| 3 | 8 | 8 | 0 | 8 / 8 | 38 % | 12 % | 1.078 | 30 |
| 4 | 8 | 8 | 0 | 8 / 8 | 36 % | 16 % | 1.203 | 18 |
| 5 (outside grid) | 8 | 8 | 0 | 0 / 8 | 4069 % | 69 % | 1.084 | 4 |

Runner-up SSE ratio: residual sum of squares of the best other delay divided by that of the chosen one (1.0 = no preference; the method's `identifiable` flag needs > 1.02).

## Fit quality as a warning sign for tau

Over all identified cases inside the grid (delay sweep and repeatability sets): R2 >= 0.5 in 60 cases, worst tau error 30 %; R2 < 0.5 in 20 cases, worst tau error 166 %. An observation from four simulated truths, not a guarantee: a low R2 (here the handoff stand-in truth, weak motor and strong brush friction) means the logs hardly constrain tau, and tau should then be reported as unreliable.


## Repeatability of the motor response time (tau) and beta - true delay 1, alpha from releases

Same truth and conditions, 10 different sets of 4 balancing logs (v0 policy, no dither). This is the spread a single identification can land anywhere in.

| Truth | Delay correct | tau error median | tau error range | beta error range |
|---|---|---|---|---|
| nominal | 10 / 10 | +6 % | -9 to +21 % | -11 to -4 % |
| handoff_stand_in | 10 / 10 | -47 % | -63 to +166 % | -23 to +3 % |
| draw_7 | 10 / 10 | +12 % | -7 to +23 % | -12 to -2 % |
| draw_8 | 10 / 10 | +3 % | -4 to +26 % | -14 to -2 % |

| Truth | Log seeds | s of data | d_hat | tau error | beta error | excitation | R2 |
|---|---|---|---|---|---|---|---|
| nominal | 0-3 | 45 | 1 | +12 % | -9 % | 0.87 | 0.825 |
| nominal | 4-7 | 44 | 1 | -3 % | -4 % | 0.88 | 0.832 |
| nominal | 8-11 | 42 | 1 | -9 % | -7 % | 0.89 | 0.833 |
| nominal | 12-15 | 43 | 1 | +21 % | -11 % | 0.88 | 0.834 |
| nominal | 16-19 | 44 | 1 | +2 % | -10 % | 0.89 | 0.817 |
| nominal | 20-23 | 43 | 1 | +3 % | -5 % | 0.88 | 0.811 |
| nominal | 50-53 | 45 | 1 | +7 % | -7 % | 0.86 | 0.836 |
| nominal | 80-83 | 44 | 1 | +6 % | -8 % | 0.88 | 0.842 |
| nominal | 84-87 | 45 | 1 | +9 % | -7 % | 0.86 | 0.832 |
| nominal | 88-91 | 44 | 1 | +20 % | -11 % | 0.89 | 0.813 |
| handoff_stand_in | 0-3 | 24 | 1 | -42 % | -7 % | 0.97 | 0.133 |
| handoff_stand_in | 4-7 | 23 | 1 | +166 % | -12 % | 0.97 | 0.141 |
| handoff_stand_in | 8-11 | 21 | 1 | -27 % | -23 % | 0.97 | 0.135 |
| handoff_stand_in | 12-15 | 22 | 1 | -63 % | +1 % | 0.98 | 0.194 |
| handoff_stand_in | 16-19 | 23 | 1 | -50 % | -8 % | 0.97 | 0.158 |
| handoff_stand_in | 20-23 | 22 | 1 | -3 % | -10 % | 0.96 | 0.115 |
| handoff_stand_in | 50-53 | 24 | 1 | -44 % | +2 % | 0.97 | 0.175 |
| handoff_stand_in | 80-83 | 24 | 1 | -51 % | +3 % | 0.98 | 0.184 |
| handoff_stand_in | 84-87 | 24 | 1 | -49 % | +1 % | 0.97 | 0.140 |
| handoff_stand_in | 88-91 | 23 | 1 | -58 % | -8 % | 0.97 | 0.121 |
| draw_7 | 0-3 | 22 | 1 | +13 % | -7 % | 0.95 | 0.776 |
| draw_7 | 4-7 | 22 | 1 | +19 % | -8 % | 0.96 | 0.796 |
| draw_7 | 8-11 | 21 | 1 | +23 % | -12 % | 0.96 | 0.779 |
| draw_7 | 12-15 | 21 | 1 | +8 % | -7 % | 0.96 | 0.800 |
| draw_7 | 16-19 | 22 | 1 | +16 % | -11 % | 0.95 | 0.775 |
| draw_7 | 20-23 | 21 | 1 | +12 % | -8 % | 0.95 | 0.778 |
| draw_7 | 50-53 | 22 | 1 | +4 % | -6 % | 0.95 | 0.790 |
| draw_7 | 80-83 | 22 | 1 | +14 % | -8 % | 0.95 | 0.801 |
| draw_7 | 84-87 | 22 | 1 | -7 % | -2 % | 0.95 | 0.794 |
| draw_7 | 88-91 | 22 | 1 | +12 % | -7 % | 0.96 | 0.770 |
| draw_8 | 0-3 | 62 | 1 | +4 % | -8 % | 0.92 | 0.590 |
| draw_8 | 4-7 | 60 | 1 | -2 % | -2 % | 0.93 | 0.627 |
| draw_8 | 8-11 | 58 | 1 | +1 % | -8 % | 0.94 | 0.633 |
| draw_8 | 12-15 | 59 | 1 | +26 % | -14 % | 0.94 | 0.626 |
| draw_8 | 16-19 | 61 | 1 | +4 % | -10 % | 0.93 | 0.607 |
| draw_8 | 20-23 | 60 | 1 | +3 % | -5 % | 0.92 | 0.562 |
| draw_8 | 50-53 | 62 | 1 | +8 % | -7 % | 0.91 | 0.630 |
| draw_8 | 80-83 | 60 | 1 | +2 % | -7 % | 0.93 | 0.644 |
| draw_8 | 84-87 | 63 | 1 | +5 % | -6 % | 0.92 | 0.600 |
| draw_8 | 88-91 | 61 | 1 | -4 % | -6 % | 0.93 | 0.564 |

## Per case (delay sweep)

| Truth | True d | Data | s | d_hat | tau error | beta error | Runner-up SSE ratio |
|---|---|---|---|---|---|---|---|
| nominal | 0 | v0_no_dither | 44 | 0 | -7 % | -4 % | 4.271 |
| nominal | 0 | v0_dither_0.10 | 42 | 0 | -3 % | -6 % | 4.670 |
| nominal | 1 | v0_no_dither | 45 | 1 | +7 % | -7 % | 3.773 |
| nominal | 1 | v0_dither_0.10 | 43 | 1 | +5 % | -6 % | 4.186 |
| nominal | 2 | v0_no_dither | 43 | 2 | -4 % | -5 % | 4.737 |
| nominal | 2 | v0_dither_0.10 | 42 | 2 | -6 % | -4 % | 5.029 |
| nominal | 3 | v0_no_dither | 37 | 3 | +8 % | -3 % | 3.401 |
| nominal | 3 | v0_dither_0.10 | 35 | 3 | +18 % | -1 % | 3.797 |
| nominal | 4 | v0_no_dither | 12 | 4 | +30 % | -16 % | 2.157 |
| nominal | 4 | v0_dither_0.10 | 10 | 4 | +12 % | -12 % | 2.446 |
| nominal | 5 | v0_no_dither | 5 | 4 | +786 % | -59 % | 1.360 |
| nominal | 5 | v0_dither_0.10 | 4 | 4 | +2394 % | -51 % | 1.546 |
| handoff_stand_in | 0 | v0_no_dither | 24 | 0 | -55 % | +39 % | 1.410 |
| handoff_stand_in | 0 | v0_dither_0.10 | 23 | 0 | -36 % | +31 % | 1.432 |
| handoff_stand_in | 1 | v0_no_dither | 24 | 1 | -44 % | +2 % | 1.159 |
| handoff_stand_in | 1 | v0_dither_0.10 | 23 | 1 | -45 % | -3 % | 1.216 |
| handoff_stand_in | 2 | v0_no_dither | 25 | 2 | -32 % | -4 % | 1.060 |
| handoff_stand_in | 2 | v0_dither_0.10 | 23 | 2 | -36 % | -1 % | 1.132 |
| handoff_stand_in | 3 | v0_no_dither | 25 | 3 | -38 % | -8 % | 1.078 |
| handoff_stand_in | 3 | v0_dither_0.10 | 23 | 3 | -20 % | -12 % | 1.155 |
| handoff_stand_in | 4 | v0_no_dither | 26 | 4 | -9 % | +1 % | 1.203 |
| handoff_stand_in | 4 | v0_dither_0.10 | 25 | 4 | -36 % | -5 % | 1.248 |
| handoff_stand_in | 5 | v0_no_dither | 4 | 3 | -80 % | +5 % | 1.085 |
| handoff_stand_in | 5 | v0_dither_0.10 | 4 | 3 | -77 % | +5 % | 1.090 |
| draw_7 | 0 | v0_no_dither | 22 | 0 | -1 % | -3 % | 3.900 |
| draw_7 | 0 | v0_dither_0.10 | 21 | 0 | +8 % | -6 % | 4.245 |
| draw_7 | 1 | v0_no_dither | 22 | 1 | +4 % | -6 % | 3.633 |
| draw_7 | 1 | v0_dither_0.10 | 22 | 1 | +8 % | -7 % | 3.937 |
| draw_7 | 2 | v0_no_dither | 22 | 2 | +13 % | -6 % | 4.180 |
| draw_7 | 2 | v0_dither_0.10 | 21 | 2 | +8 % | -5 % | 4.415 |
| draw_7 | 3 | v0_no_dither | 20 | 3 | +26 % | -3 % | 3.490 |
| draw_7 | 3 | v0_dither_0.10 | 19 | 3 | +15 % | -1 % | 4.238 |
| draw_7 | 4 | v0_no_dither | 10 | 4 | +2 % | -3 % | 2.016 |
| draw_7 | 4 | v0_dither_0.10 | 10 | 4 | -6 % | +7 % | 2.059 |
| draw_7 | 5 | v0_no_dither | 4 | 4 | +2223 % | -69 % | 1.198 |
| draw_7 | 5 | v0_dither_0.10 | 5 | 4 | +4069 % | -56 % | 1.298 |
| draw_8 | 0 | v0_no_dither | 61 | 0 | -1 % | +2 % | 2.790 |
| draw_8 | 0 | v0_dither_0.10 | 59 | 0 | -2 % | +1 % | 2.939 |
| draw_8 | 1 | v0_no_dither | 62 | 1 | +8 % | -7 % | 2.269 |
| draw_8 | 1 | v0_dither_0.10 | 60 | 1 | +7 % | -7 % | 2.455 |
| draw_8 | 2 | v0_no_dither | 61 | 2 | +7 % | -5 % | 2.236 |
| draw_8 | 2 | v0_dither_0.10 | 59 | 2 | -9 % | -4 % | 2.536 |
| draw_8 | 3 | v0_no_dither | 60 | 3 | -1 % | -2 % | 2.897 |
| draw_8 | 3 | v0_dither_0.10 | 58 | 3 | +7 % | -5 % | 3.099 |
| draw_8 | 4 | v0_no_dither | 24 | 4 | +0 % | -1 % | 1.546 |
| draw_8 | 4 | v0_dither_0.10 | 27 | 4 | +0 % | +0 % | 1.746 |
| draw_8 | 5 | v0_no_dither | 6 | 4 | +1652 % | -58 % | 1.084 |
| draw_8 | 5 | v0_dither_0.10 | 6 | 4 | +1780 % | -40 % | 1.134 |
