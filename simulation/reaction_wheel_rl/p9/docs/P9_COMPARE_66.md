# #66 for P9: PPO vs LQR and LQG on identical scenarios (2026-12-21)

Status: framework and P9 controllers implemented and tested. **The one-time held-out comparison has NOT been run.**
It is blocked until (1) the team agrees the protocol (its oscillation and chatter definitions are PROVISIONAL) and
(2) #65/#88 produce a calibrated, reviewed parameter file. All results here are SIMULATION results.

## What #66 asks (issue text, retained in the 2026-12-13 comment)

A one-time test on the same held-out scenarios in which PPO is compared with LQR and LQG on success rate, wheel-speed
drift, motor saturation, energy use and smoothness, showing no sustained oscillation under delay and no chatter safety
stop under the nominal delay. Proposed revision (awaiting team approval): run it in the model calibrated under #65/#88,
without retraining.

## Controllers (`p9/classical.py`)

The project's LQR/LQG (`rwrl/controllers`) need a wheel encoder; P9 has none. The P9 versions use only what P9-fit v0
receives: lean, gyro rate and the commands they sent.

| Controller | Design | Wheel speed |
|---|---|---|
| `P9LQR` | delay-aware discrete LQR (`rwrl.controllers.lqr.design`, unchanged) on the 3-state voltage-mode model of the parameter file under test | predicted by the model from the measured lean/rate and the sent commands |
| `P9LQG` | same gain; steady-state Kalman filter measuring lean and rate only, noise from the sensor configuration | Kalman estimate |
| `P9PD` | `p9_balance.py` control law (reference only, not required by #66) | not used |
| PPO | frozen P9-fit v0 and P9-fit v1 seed 11 actors, deterministic | v1 uses its w_hat input |

Design checks (tested): nominal closed loop and estimator stable; design delay limited to 0-2 steps (the estimator
needs the command applied after the delay, from the 3-command history); configurations with an encoder are refused.
The PPO path reproduces `p9/evaluate.py` exactly (identical commands on identical episodes, tested).

## Protocol (`configs/p9_compare66_PROVISIONAL.toml`) and runner (`scripts/p9_compare66.py`)

| Item | Setting |
|---|---|
| Model | the protocol's parameter file; `final` requires a calibrated one (see guards) |
| Delays | 1, 2, 3 control steps; nominal 1 (proposed: replace by the #87 identified delay) |
| Suites | `release30`: 30 s from release, zero error up to 1.5 deg; `push10`: one push at 3 s (0.004 / 0.008 / 0.010 N m s, both signs), zero error up to 1 deg |
| Randomisation | parameter scale 0.30 per episode (training value; proposed: the calibrated model's stated uncertainty) |
| Episodes | held-out 200 per suite and delay; tuning 40; development 20 |
| Pairing | every controller and delay uses the same seeds |
| Metrics (per suite and delay) | success with Wilson CI; final wheel speed (share of no-load) = drift; current-limited share and command-at-limit share = saturation; electrical and copper power = energy; total variation, high-frequency share = smoothness; strong reversals per s and 2-8 Hz share = oscillation; trips of the provisional chatter rule |
| LQR/LQG weights | chosen on tuning seeds of the model under test at the nominal delay: highest success, ties (within 0.02) broken by lowest power |

### Provisional criteria (team agreement needed)

- No sustained oscillation (every delay and suite): mean strong command reversals per second <= 0.5, the #80 protocol
  limit (P1b). The 2-8 Hz share is reported without a limit.
- No chatter stop at the nominal delay: the provisional rule of `docs/hardware_safety_test_plan.md` section 3a
  (rolling 1 s: |command| >= 0.5 in >= 30 % of samples and >= 6 sign reversals) never trips.
- Open question: that rule's 0.5 level was set for the illustrative driver. P9-fit commands full duty much of the
  time in simulation, so under this definition PPO trips it in almost every episode (development run below; whether
  it would trip on hardware is unknown until the full 100 Hz logs are analysed). The team must decide whether the rule, its level for P9, or the criterion is what should change; the
  framework applies whatever the agreed protocol says.

### Guards

| Mode | Seeds | Allowed |
|---|---|---|
| `tune` | 6,000,000-6,049,999 | always (output labelled DEVELOPMENT when the model is the CAD estimate) |
| `develop` | 6,050,000-6,099,999 | always; output labelled "DEVELOPMENT RUN - NOT the #66 held-out comparison" |
| `freeze` | - | only with protocol status AGREED plus an agreement link, a calibrated model and weights from the tuning stage of this protocol on that model; writes `p9/evidence/compare66/FREEZE.json` once (refused if it exists, whatever path is asked for) |
| `final` | 6,100,000-6,199,999 | only if frozen and nothing changed since the freeze (protocol; #66 code; the rwrl simulator and metrics; rwp physics; the base training configuration and its environment configuration; the model file; tuned weights; policies), the model is calibrated and the protocol AGREED. `p9/evidence/compare66/FINAL_STARTED.json` is created atomically BEFORE the first held-out episode, so an interrupted final cannot be run again; the held-out stage is refused to any caller without that lock |

A calibrated model is a parameter file that is not the CAD estimate and carries a `[calibration]` table (written by
hand at the #88 review) with `issue = "#88"`, `analysis_file` (the `sysid.json` of `scripts/p9_analyze_logs.py`),
`analysis_sha256` matching that file, `synthetic = false` and `reviewed_by`; the analysis must record that it used
HARDWARE logs only. The table must also list `parameters_from_analysis` (empty if none); the file is refused if a
listed value is one the analysis marks NOT RELIABLE (everything derived from tau when the #87 rule rejects tau_eff,
everything derived from alpha without releases) or not identifiable (b_p), if a listed value carries the status
`measured` or `datasheet` (identified values are not measurements; use `calc` and say IDENTIFIED in the source), if an
unlisted value equals an identified one within 0.5 % (an undeclared copy) unless it is the CAD estimate's own value, and
if the analysis has no reliability verdict. This makes a mistaken, synthetic or over-trusted calibration evident; it
cannot prove that the values were copied correctly from the analysis, which is what the reviewer is for. Seeds are checked against both ends of each
stage's range and against every registered range (the #80 held-out range 4,000,000-4,499,999 is never used).

## Development run (CAD estimate, NOT #66 evidence)

`results/p9_compare66/` (not tracked): tuning chose LQR q_omega 300, r 3 and LQG q_omega 50, r 3, process std 0.02.
20 development episodes per cell, model `p9_estimate_v0.toml`:

| Controller | Delay 1: release30 / push10 success | Delay 3: release30 / push10 | Wheel drift release30, delay 1 (median) | Chatter-rule trips, delay 1 (of 40) |
|---|---|---|---|---|
| P9-fit v0 | 1/20, 15/20 | 0/20, 8/20 | 0.76 | 40 |
| P9-fit v1 seed 11 | 9/20, 18/20 | 4/20, 15/20 | 0.73 | 39 |
| P9 LQR | 20/20, 18/20 | 14/20, 12/20 | 0.32 | 2 |
| P9 LQG | 20/20, 19/20 | 20/20, 16/20 | 0.16 | 0 |
| PD, script defaults (Kp 3, Kd 0.25) | 0/20, 0/20 | 0/20, 0/20 | - | 0 |

What this shows, and does not show:
- The machinery works end to end with all controllers, delays, metrics and both provisional conditions.
- On the CAD-estimate model, the model-based controllers balance more often than the PPO policies over 30 s from
  release; PPO winds the wheel up (drift about three quarters of no-load speed). This is a development observation on
  an uncalibrated model with only 20 episodes per cell, not a #66 result.
- The PD script defaults fall within about 1 s in simulation, consistent with the one hardware PD run of 2026-12-09
  (fell after 1.7 s). A PD baseline for #90 needs other gains, to be chosen by the team.

## Why the PPO policies trip the chatter rule (investigation 2026-12-21, DEVELOPMENT, not #66 evidence)

`scripts/p9_chatter66.py` -> `p9/evidence/simulation/chatter66_DEVELOPMENT.md`. Same development episodes (840, seeds
6,050,000-6,070,019; held-out never used), same model (CAD estimate), rule unchanged (|command| >= 0.5 in >= 30 % of a
1 s window AND >= 6 sign reversals in it). LQR/LQG were also run with untuned default weights. Medians over episodes at
the nominal delay (1 step); ranges cover the two scenarios.

| | P9-fit v0 | P9-fit v1 s11 | LQR (tuned) | LQG (tuned) | LQR untuned |
|---|---|---|---|---|---|
| Chatter trips (of 20 per scenario) | 20, 20 | 20, 19 | 0, 2 | 0, 0 | 0, 4 |
| Command sign reversals per s | 20-28 | 22-41 | 2-16 | 0.1-0.5 | 27-39 |
| Most reversals in any 1 s (rule: 6) | 48-50 | 46-47 | 19-30 | 2 | 46-56 |
| Share of samples with abs command >= 0.5 (rule: 0.30) | 0.38-0.59 | 0.39-0.66 | 0.02-0.09 | 0.00-0.01 | 0.01-0.03 |
| Share at the duty limit | 0.12-0.21 | 0.07-0.27 | 0.00-0.01 | 0.00 | 0.00-0.01 |
| Command energy above 8 Hz | 57-73 % | 78-91 % | 38-53 % | 10-36 % | 57-89 % |
| Lean motion above 3 Hz, RMS | 0.12-0.14 deg | 0.09-0.13 deg | 0.07-0.14 deg | 0.04-0.11 deg | 0.08-0.17 deg |
| Wheel drift per 10 s (share of no-load speed) | 0.53-0.75 | 0.19-0.32 | 0.09-0.10 | 0.02-0.03 | 0.02 |
| Copper power, SIMULATED (not measured; simulator has no motor inductance) | 17-18 W | about 20 W | 2.6 W | 0.5-1.0 W | 4.3-4.9 W |

Findings:
1. **Why it trips.** Both PPO policies command a large, fast, near bang-bang signal: 38-66 % of samples at
   |command| >= 0.5 and 46-50 sign reversals in the worst second, against rule limits of 30 % and 6. Most of the
   command energy is above 8 Hz. The trip is not marginal: it happens at 1.0-1.9 s (median), within the 10 s training
   episode length (at the nominal delay, 39 of v0's 40 trips and all 39 of v1's are in the first 10 s), so it is not caused by the
   30 s scenario lying outside the training conditions. Counting only reversals between strong samples (a stricter
   count that ignores small flips around zero) still trips 11-12 of 20 v0 episodes and 17-18 of 20 v1 episodes.
2. **In simulation it is command chatter, not lean instability.** The lean moves no more above 3 Hz under PPO
   (0.09-0.14 deg RMS) than under LQR (0.07-0.14 deg): the fast switching is filtered by the wheel and does not shake
   the pendulum. PPO's simulated failures are not oscillation either: in the 30 s release at the nominal delay, all 19
   v0 falls and all 11 v1 falls end with the wheel near its speed limit and the command pinned (wheel wind-up). v1,
   which sees the wheel-speed estimate, drifts less than half as fast as v0 and falls less often, but in the same way.
   Wind-up is established in this development simulation only; P9 has no wheel-speed sensor, so it is not confirmed
   as the cause of the hardware falls.
3. **The rule detects a real property, but it is not specific to the failure it was designed for.** It was added for
   a ~5 Hz delay-induced limit cycle with ±0.5 deg lean wobble (safety plan section 3a). Here it fires on
   high-frequency switching that leaves the lean steady. Reversal counts alone are not specific: the untuned LQR
   reverses as often as PPO (46-56 in the worst second) from small noise-driven flips, and does not trip only because
   its command stays small; the strong-share condition is what separates them. The rule does catch genuine
   delay-induced oscillation: the untuned LQR trips in 17-18 of 20 episodes at a 2-step delay, the tuned LQR in 14-16
   of 20 at 3 steps.
4. **Simulated cost.** In the simulator PPO dissipates 17-20 W in the motor winding against 0.5-2.6 W for the tuned
   LQR/LQG. These are simulated values, not measured hardware losses: the simulator neglects motor inductance, so the
   current follows every switch; a real motor filters switching above its electrical corner frequency, so the real loss
   is probably lower, by an amount that cannot be estimated without the inductance. No current or temperature was
   measured. The motor heating reported after the 2026-12-10 runs does not establish the cause.
5. **Hardware evidence (limited).** Only two excerpts of one v0 run (`rl_073543`, max_duty 1.0) exist, pasted into
   the chat: every 50th row from 0 to 22.0 s (45 rows, one per 0.5 s) and the last 40 rows at 100 Hz (21.78-22.17 s).
   They share the row at 22.000 s: 85 rows, 84 unique samples. On the 45 sparse samples, computed the same way as on
   simulated runs: |command| >= 0.5 in 0.64 of them (simulated v0 0.47, range 0.34-0.59, from the only 2 episodes that
   lasted 22 s; v1 0.60; LQR 0.05; LQG 0.02); at the limit in 0.31 (v0 0.12; LQR 0.00); sign differs between
   successive samples in 0.41 (v0 0.31; LQR 0.02). These statistics resemble the simulated PPO runs more than the
   LQ controllers, but samples 0.5 s apart cannot show high-frequency chatter (switching at 20-40 Hz is invisible or
   aliased at that spacing) or continuous saturation between samples, and the 1 s chatter rule cannot be evaluated on
   them. The 40 consecutive 100 Hz rows are all at -1.000 while the lean goes from -0.8 to -18.9 deg: the command was
   at its limit, with no reversal, for the last 0.39 s before the stop (22.2 s, console transcript). Whether it was
   saturated before 21.78 s, and whether the wheel was near its speed limit (wind-up), cannot be told from these
   data. The full 100 Hz logs are still on the Pi.
6. **Fairness checks.** The harness gives v0 exactly the deployed observation (0.0 difference over 600 closed-loop
   steps at each delay). All controllers see the same measurements (lean, gyro rate, own commands) on the same paired
   episodes and randomised plants. LQR/LQG carry a model-based estimate of the wheel speed built from all past
   commands, while v0 sees only its last 3 commands: that is a property of the v0 design (v1 adds the wheel-speed
   estimate), not of the evaluation. The LQ results at the nominal delay do not depend on the tuning budget (untuned
   LQR/LQG also balance 20/20 in the 30 s release; LQG untuned has no trip). The LQ designs and PPO training both used
   the CAD-estimate model with 30 % randomisation; the PPO actors are the deployed deterministic actors. The delay
   (1-3 steps), zero error (up to 1.5 deg) and push scenario are inside PPO's training conditions; the 30 s release is
   three times its 10 s training episodes, which matters for the simulated wind-up falls but not for the trips.

Conclusion (development simulation): **both.** In simulation the PPO policies genuinely chatter (large, fast command
reversals, with high simulated copper loss), and both policies (v0 more) fall through wheel wind-up; the provisional
chatter rule correctly detects the command chatter but cannot tell it from a lean oscillation, and it would stop the
PPO policies within about 1-2 s of every simulated run. The hardware excerpts are consistent with strong commands and
end with the command at its limit, but they cannot confirm chatter, sustained saturation or wind-up on the prototype;
that needs the full 100 Hz logs. Whether command chatter should be a safety stop (motor and driver heating) or a
reported metric is the team's decision for the protocol; no threshold was changed.

## Commands

```
python scripts/p9_compare66.py tune    --workers 6 --out results/p9_compare66/tuned.json [--params FILE]
python scripts/p9_compare66.py develop --workers 6 --tuned results/p9_compare66/tuned.json --out results/p9_compare66/dev
# after the team agrees the protocol and #88 delivers the calibrated file (set [model] params, status AGREED):
python scripts/p9_compare66.py tune    --out results/p9_compare66/tuned_calibrated.json
python scripts/p9_compare66.py freeze  --tuned results/p9_compare66/tuned_calibrated.json
python scripts/p9_compare66.py final   --tuned results/p9_compare66/tuned_calibrated.json --out results/p9_compare66/heldout --workers 6
python scripts/p9_chatter66.py --workers 6        # the chatter investigation above (development seeds only)
```
Tests: `tests/test_p9_phase2.py` (guards, seed plan, determinism with workers, design stability, criteria).
