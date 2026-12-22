# P9 calibration without disassembly (2026-12-12)

Goal: identify what the assembled P9 lets us identify from what it already logs (lean, gyro rate, sent duty,
timestamps), keep CAD/catalogue estimates with uncertainty for the rest, and never label an estimate as measured.

## Model and what it can identify

`p9/sysid.py` (docstring has the equations). From balancing logs plus motor-off releases:

| Quantity | Meaning | Identifiable? (simulation check, worst case over 4 robots, with releases) |
|---|---|---|
| alpha = m g h / J_B | gravity gain | yes, from releases: within 5 % (systematic: wheel coupling, c / J_B ~ 5 %) |
| balance point | lean of zero gravity torque, relative to the operator's zero | yes, from releases: within 0.03 deg |
| beta = K_t V / (R J_B) | motor authority | **revised 2026-12-21:** -14 to -2 % over 10 log sets on 3 robots (up to 16 % across true delays 0-4); -23 to +3 % on the stand-in robot, and up to +39 % there at a true delay of 0 |
| tau = R c / K_t^2 | wheel time constant without friction | **not reported as a result (revised 2026-12-21).** tau and the viscous wheel friction phi_v trade off: balancing logs mainly show (1 + phi_v) / tau. Over 10 log sets: -9 to +26 % on 3 robots, -63 to +166 % on the stand-in robot (weak motor, strong friction), where the fit is equally good from half to twice the true tau. The earlier "within 10 %" came from one log set per robot |
| tau_eff = tau / (1 + phi_v) | effective wheel time constant including viscous friction (what the #87 analysis reports as the motor response; NOT the motor-only time constant tau and NOT the end-to-end delay, which is not measured) | reported only when alpha is fixed by releases, fit R2 >= 0.5 and the tau profile is not flat (the fit worsens by >= 0.5 % at half and at twice the estimate). Derivation (40 simulated log sets, 4 robots): accepted fits erred by -8 to +22 %, rejected ones by -39 to +58 %. **Independent check** (64 new cases: fresh seeds, 12 new random robots, 4 stress robots; thresholds unchanged): 32 accepted, errors -18 to +24 % (median +8 %), none beyond 30 %; the printed interval (from the derivation band) contained the truth in 28 of 32 accepted cases, so it is somewhat optimistic; every case of the weak-motor robots (with or without high friction) was rejected, rejected errors reaching -38 to +41 %; high friction alone with a normal motor was accepted 7 of 7 (errors 0 to +22 %). The rule is conservative: 19 rejected cases were within 10 %. The bootstrap interval covers noise only (18 of 32 accepted cases) and is not used as the uncertainty. Simulation only: `p9/evidence/simulation/tau_identifiability.md`, `tau_rule_validation.md` |
| s = I_max R / V | current limit (duty units) | within 8 %; 30 % on the out-of-range stand-in robot |
| delay | command delay in control steps | yes for true delays 0-4 steps (40 of 40 cases); a true delay of 5 (outside the 0-4 grid) was reported as 4 or 3 with a wrong tau, so an estimate at the grid edge is a warning; independent check at a true delay of 1 on 16 new robots: 63 of 64 correct, the miss (0 steps) on the weak-motor high-friction robot with fit R2 0.11 |
| wheel Coulomb / viscous friction | | no (errors up to 100 %): keep estimates; a spin-down would be needed |
| pivot damping | | no (absorbs sensor lag) |
| m and h separately, I_w vs I_m, y_c vs zero error | | no: priors (CAD) or a scale / balance measurement |

Without releases, alpha and tau trade off and were off by up to 100 % - **the releases are required**.
Physical values (J, K_t, R, no-load speed, I_max) follow from the identified combinations only with priors for m*h,
I_w + I_m and V; they are reported as "IDENTIFIED from logs + CAD/estimate priors - not measured". K_t, R, no-load
speed, I_max and the wheel friction are derived from tau: when the #87 rule rejects tau_eff the analysis marks them NOT
RELIABLE in `sysid.json`, and a calibrated parameter file may not use them (`p9/compare66.py` params_info).
Bootstrap intervals under-cover (they sometimes exclude the truth), so the simulation error bands above are the stated
accuracy; they are simulation results, not a hardware validation. Full tables: `p9/evidence/simulation/sysid_validation.md` (`scripts/p9_sysid_validate.py`, one log set per
robot) and `p9/evidence/simulation/delay_validation.md` (`scripts/p9_delay_validate.py`, true delays 0-5 and the
spread over 10 log sets).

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
