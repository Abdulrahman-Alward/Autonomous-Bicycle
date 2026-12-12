# P9 calibration without disassembly (2026-12-12)

Goal: identify what the assembled P9 lets us identify from what it already logs (lean, gyro rate, sent duty,
timestamps), keep CAD/catalogue estimates with uncertainty for the rest, and never label an estimate as measured.

## Model and what it can identify

`p9/sysid.py` (docstring has the equations). From balancing logs plus motor-off releases:

| Quantity | Meaning | Identifiable? (simulation check, worst case over 4 robots, with releases) |
|---|---|---|
| alpha = m g h / J_B | gravity gain | yes, from releases: within 5 % (systematic: wheel coupling, c / J_B ~ 5 %) |
| balance point | lean of zero gravity torque, relative to the operator's zero | yes, from releases: within 0.03 deg |
| beta = K_t V / (R J_B) | motor authority | yes, within 11 % |
| tau = R c / K_t^2 | wheel time constant | yes, within 10 % |
| s = I_max R / V | current limit (duty units) | within 8 %; 30 % on the out-of-range stand-in robot |
| delay | command delay in control steps | yes (profile) |
| wheel Coulomb / viscous friction | | no (errors up to 100 %): keep estimates; a spin-down would be needed |
| pivot damping | | no (absorbs sensor lag) |
| m and h separately, I_w vs I_m, y_c vs zero error | | no: priors (CAD) or a scale / balance measurement |

Without releases, alpha and tau trade off and were off by up to 100 % - **the releases are required**.
Physical values (J, K_t, R, no-load speed, I_max) follow from the identified combinations only with priors for m*h,
I_w + I_m and V; they are reported as "IDENTIFIED from logs + CAD/estimate priors - not measured".
Bootstrap intervals under-cover (they sometimes exclude the truth), so the validated error bands above are the stated
accuracy. Full table: `p9/evidence/simulation/sysid_validation.md` (`scripts/p9_sysid_validate.py`).

## Wheel speed and observability

No wheel sensor: the wheel speed is a hidden state, reconstructed from the command history. The identification model
tracks the simulator's true wheel speed within 0.0002-0.004 of no-load speed (with the right parameters); the
controller's w_hat (tau fixed at 1 s) is a cruder proxy (correlation 0.996). Neither is a measurement. Issue #86 asks
for measured wheel speed at 100 Hz: that needs a sensor (encoder, optical tachometer, or high-frame-rate video of a
marker) and cannot be replaced by the estimate.

## Using it tomorrow

```
python scripts/p9_analyze_logs.py --dir /path/to/pi_logs        # rl_*.csv, balance_*.csv, trial_*.csv, release_*.csv
```
writes `analysis/run_summary.md` (timing, 5 s target, saturation, w_hat wind-up, cross-check against the transcript),
`analysis/balance_log/` (hwprep #92 format; trials stay excluded from #92 counts without the #89 confirmation),
`analysis/sysid.json` (identification, physical values with their basis, and the #88 held-out prediction check:
calibrated vs original model, MAE/RMSE of the lean 0.2 s ahead). Nothing is written into parameter files.

Releases are recorded on the Pi with the motor supply OFF: `python3 p9_learn.py release --out releases --gyro z+`.
