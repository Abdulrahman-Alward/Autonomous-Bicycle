# Sprint 3 hardware-integration readiness (controller side)

**Status: SOFTWARE PREPARATION ONLY.** Nothing in this document or in `hwprep/` has been tested on the
prototype. Every result so far comes from SYNTHETIC files or the illustrative simulator. No motor has been driven
and no software here can drive one. Limits and procedures below are PROPOSALS for the team's safety review
(#89); they are not approved.

Related documents (not changed by this work): `docs/hardware_safety_test_plan.md` (gates 0-4),
`docs/ppo_retrain_v2.md` (#79), `results/compare_v80/report.md` (#80), `docs/data_contracts_v0.md` (generated
data contracts).

## 1. What is ready

| Area | Issue | Tool (`scripts/hwprep.py ...`) | What it does |
|---|---|---|---|
| Data contracts | #71, #57/#58, #85-#87, #73 | `contracts --write` | CSV + metadata formats, units, signs, plausibility ranges |
| IMU stream | #81 | `imu STREAM.csv` | rate, jitter, gaps, missing (seq and time), stale and invalid samples, 60 s / 100 Hz check |
| Tilt and lean rate | #82 | `imu ... --known K.csv --sweep S.csv` | +-1 deg at 0/+5/-5 deg (>= 10 readings); lean-rate unit (deg/s vs rad/s) and sign check |
| Motor-off commands | #83 | `motor-off IMU.csv --controller lqr_tuned` | normalisation as trained, gate (clamp, rate limit, latch), history of sent commands, command log; motor always disabled |
| Correction direction | #84 | `direction --controller ...` | expected-direction table to sign off before #72, static and logged sign checks |
| Timing | #87 | `timing TRIALS.csv` | sensor-to-command, command-to-response, end-to-end: mean, max, in control steps; delay-range proposal |
| Motor data | #86 | `motor-data RUN.csv ...` | the #86 success criteria: at least 10 valid runs, both directions, 100 Hz, sign convention, body clamped, real data ([request for Abdullah](motor_data_request_86.md)) |
| Calibration | #65, #85, #86, #88 | `calibrate MANIFEST.toml --out DIR`, `check-65 MANIFEST.toml` | parameter entry, run split, step analysis, least-squares estimation, MAE/RMSE on validation runs, candidate file, #87 timing and the #65 criteria in the report ([guide](simulator_calibration_65.md)) |
| PPO deployment prerequisites | #66 | `schema`, `export-v2`, `bench`, `preserve` | v2 observation schema, export with parity (numpy and C), inference interface, timing, evidence check |
| Balancing analysis | #90-#92 | `balance LOG.csv ... --report R.md` | +-5 deg / 5 continuous s per trial and per controller, energy, saturation, protocol checks, #73 cross-check |

Synthetic fixtures for every tool: `scripts/hwprep.py synthetic DIR`.

## 2. Safety preparation for #89 (PROPOSED, requires team approval)

### 2.1 Readiness checklist before ANY powered test

1. Safety review held and recorded; this list and `hardware_safety_test_plan.md` gates agreed by the team.
2. Hardware emergency stop that removes motor power independently of all software; tested (#60/#61); a second
   person holds it in every session; no automatic restart after a stop.
3. Flywheel inspected and spin-tested inside a guard (gate 0); nobody in line with the wheel.
4. Driver current limit set and known; fuse; supply that can absorb braking energy.
5. Measured parameters entered (#85) and the simulator re-run with them (#65/#88); LQR redesigned.
6. IMU checks #81/#82 passed on the prototype; direction table (#84) signed off and confirmed in #72 with the
   motor disabled.
7. Timing measured (#87): end-to-end delay known in control steps.
8. Software limits active and tested with the motor disabled: duty clamp, rate limit, lean limit, stale-sensor and
   watchdog stops (section 2.3).
9. Logging check: tilt, lean rate, wheel speed, command, current and supply voltage, all timestamped (balance_log).
10. Body clamped and wheel guarded for the first powered checks (gate 1); tether for balancing (gates 2-3).

### 2.2 Risks (illustrative numbers)

| Risk | Why it matters | Mitigation |
|---|---|---|
| Spinning flywheel | about 12 J at 200 rad/s, 53 J at 420 rad/s with the illustrative wheel | guard, spin test, speed limit, stand clear |
| Wrong sign, units or scaling | full command in the wrong direction | #82 unit/sign checks, #84 direction table, motor-off tests first |
| Stale, missing or invalid sensor data | the controller acts on old data | stale/invalid latch, watchdog |
| Overcurrent and heat | stall and long saturation | driver limit, fuse, saturation monitoring |
| Braking energy | supply over-voltage | battery or clamp, slow braking |
| Oscillation (chatter) | delay-induced bang-bang in simulation (#77) | see 2.6: the provisional detector is NOT validated |

### 2.3 Required stop behaviour (reference behaviour implemented in `hwprep.controller_io.CommandGate`, simulation only)

| Condition | Required response |
|---|---|
| Sensor sample older than 2 control periods (20 ms at 100 Hz) | command 0, motor off, latch until an operator reset |
| Non-finite or out-of-range input or controller output | command 0, motor off, latch |
| Control loop late by more than 2 periods (watchdog) | motor off, latch |
| Lean beyond the limit (illustrative 15 deg; real value from #37) | motor off, latch |
| Communication timeout between computer and driver (if they are separate) | driver goes to its safe state on its own; timeout to be defined with #57/#58 |
| Emergency stop pressed | power removed in hardware; software notices and latches |

Command limits (PROPOSED values in `configs/hwprep_v0.toml`): duty clamp 0.3 and rate limit 0.1 per step for the
first powered tests, raised only by team decision; the history fed back to the controller is the command actually
sent (after the clamp).

### 2.4 Procedures

- **Motor-off procedure (#83, #84, #72):** motor power physically disconnected; tilt by hand to 0, +-1, +-2 and
  +-5 deg; log with `motor-off`; compare against the signed direction table; any wrong sign stops integration.
- **Protected powered checks (gate 1, for #89 approval):** body clamped, wheel guarded, e-stop held; small duty
  steps up to the agreed limit; confirm wheel direction for a positive command and log current. These are also
  the #86 bench runs. Never inject oscillating commands, and never deliberately drive the prototype into
  oscillation.

### 2.5 Baseline first, PPO only after approval

1. **Baseline (#90):** the LQR redesigned with measured parameters, tethered, start at 1 deg then 2 and 3 deg,
   at least 5 trials, every trial logged in the balance_log format.
2. **PPO (#91) only when ALL of the following hold:** baseline trials completed and reviewed; a policy retrained
   and re-evaluated in the CALIBRATED simulator (#66; the current v1/v2 policies are simulation-only and use
   illustrative normalisation); the chatter-detector decision in 2.6 made; team approval recorded.
3. **Analysis (#92):** `balance` counts the trials that met +-5 deg for 5 continuous seconds, per controller,
   with a 95 % interval, cross-checked with the #73 analysis; it flags trials without confirmed safety checks and
   PPO trials run before the baseline.

### 2.6 Unresolved safety limitation: the chatter detector

The provisional chatter rule (`hardware_safety_test_plan.md`, section 3a) FAILED its pre-registered #80 check:
10.8 % false trips at a 1-step delay (upper 95 % bound 14.1 %), 2.6 % without pushes, 11.3 % and 18.5 % during
push recovery, and about 2 % of nominal-delay episodes even for PPO v2. Its sensitivity was 0.91.
Consequences:
- it is NOT a validated safety stop and must not be presented as one;
- its thresholds must not be tuned on the #80 held-out results;
- the hardware stop rules in 2.3 and the emergency stop do not depend on it;
- #89 must decide whether to keep it as a diagnostic, revise it on NEW data, or replace it, and any validation must
  use a team-approved, protected procedure that never induces oscillation.

## 3. Hand-off checklist (Phase 6)

### 3.1 Needed from Yousef (IMU, #68-#76) - requests, not changes to his tasks

| File (contract) | Content | Units / rate | Feeds |
|---|---|---|---|
| `imu_static.csv` (imu_stream) | >= 60 s upright, still | t_s, seq, theta_deg, theta_dot_deg_s (or _rad_s), valid; 100 Hz | #81, noise/bias for #65 |
| `imu_known_angles.csv` (imu_known_angles) | >= 10 readings at 0, +5, -5 deg with the reference | + reference_deg | #82 |
| `imu_sweep.csv` (imu_sweep) | slow tilt 0 -> +5 -> 0 -> -5 -> 0 deg | as above | #82 rate check |
| metadata | sensor model, filter, sample rate, positive_lean (seen from behind), balancing axis, upright reference | | #84 |
| interface note (#71) | transport, field names, units, signs, rate, timestamp source | | #81 |
| balance logs (#73) | balance_log per powered attempt, and #73's longest-continuous value per trial | 100 Hz | #92 cross-check |

### 3.2 Needed from Abdullah (motor and driver, #55-#63) - requests, not changes to his tasks

| Item | Content | Units | Feeds |
|---|---|---|---|
| Command interface (#57/#58) | accepted command type and range, scale to duty, update rate, latency, behaviour at 0 (brake/coast) and on timeout | duty or PWM counts + full scale; ms | #83, #87 |
| Direction note (#55) | wheel rotation for a positive command, from a defined viewpoint | | #84 |
| Bench motor runs (#62 -> #86) | >= 10 runs, both directions, body clamped: steps, slow ramps, single reversals, spin-down (coast); never rapidly alternating commands ([request](motor_data_request_86.md)) | motor_run: t_s, cmd_duty, omega_rad_s (or rpm), i_A, v_V; >= 100 Hz | #65, #88 |
| Driver data | current limit, PWM frequency, zero-duty behaviour | A, Hz | #85 entry |
| Emergency stop (#60/#61) | how a stop is triggered and observed; measured time to motor off | ms | #89 |

### 3.3 Unresolved hardware choices (none assumed by the software)

Computer running the controller (Raspberry Pi is named only in #32/#68), microcontroller (none selected; Teensy
4.1 and ODrive S1 are only proposed for the full bicycle), motor and driver (#29/#31/#53/#54 open), wheel-speed
sensor (none selected; every trained controller NEEDS wheel speed), IMU on the prototype (MPU6050 in #68; the CAD
shows a BNO085 for the full bicycle), transport and timing between them.

### 3.4 What will be run when real data arrives (in this order)

1. `imu` on the static, known-angle and sweep files (#81, #82); fix units or signs before anything else.
2. `direction` to print and sign the expected-direction table; then `motor-off` on a manual-tilt log (#83, #84).
3. `timing` on the #87 trials (delay in control steps; proposal for #78).
4. `motor-data` on the #86 runs, `check-65` on the manifest, then `calibrate` with the filled-in measured parameters and the approved motor runs (#65, #88): candidate file and
   MAE/RMSE against the illustrative model.
5. After approval: retraining and re-evaluation in the calibrated simulator (#78, #79, #80 repeated; new names).
6. After #89 approval and powered trials: `balance` (#90-#92) with the #73 cross-check.

### 3.5 Acceptance tests that cannot pass yet

#81 live 60 s stream; #82 accuracy on the real IMU; #83/#84 on the prototype (#72 session); #85-#87 measurements;
#88 validation on measured runs; #66 retraining in the calibrated simulator; #89 team sign-off; #90-#92 physical
trials. Synthetic passes are evidence that the TOOLS work, not that these criteria are met.

### 3.6 Issue status recommendation

No Sprint 3 issue assigned to me can honestly be closed now: every acceptance criterion needs hardware, measured
data or team approval. #78, #79 and #80 stay open by decision. Progress comments (drafts, not posted) can record
that the software preparation is complete.

### 3.7 Safest integration order

1. Motor-off: IMU checks (#81, #82), then the controller with the motor disconnected (#83, #84, #72).
2. Measurements with the body clamped and the wheel guarded: timing (#87), bench runs (#86), parameters (#85).
3. Calibration and validation (#88, #65); retraining and re-evaluation in simulation (#78-#80, #66).
4. Safety review and sign-off (#89), including the chatter-detector decision.
5. Tethered baseline trials (#90), then PPO trials (#91) only after approval, then the comparison (#92).

## 4. Readiness matrix

| Issue | Software work completed | Tests passed (synthetic) | Remaining dependencies | Ready for hardware integration |
|---|---|---|---|---|
| #64 (#81-#84) | adapter, contracts, stream/tilt/rate checks, normalisation, gate, motor-off runs, direction checks | test_hwprep_64 (18), CLI | Yousef: live stream and calibrated tilt (#68-#71, #69, #70); joint session #72; Abdullah: command interface | Yes for motor-off tests once the IMU stream exists |
| #65 / #85-#88 | parameter template and validation, run contracts, step and breakaway analysis, estimation, split, MAE/RMSE, candidate file, timing, #86 and #65 acceptance checks, templates | test_hwprep_65 (15), test_hwprep_86 (10) | measured parameters, >= 10 motor runs (#62/#86), >= 20 timing trials, approval of the data | Yes: waiting for data |
| #66 | v2 schema, export and parity (5 seeds), inference interface, benchmark, preservation check, wheel-speed requirement | test_hwprep_66 (5) | calibrated simulator; retraining needs approval; wheel-speed sensor | Not for powered use (simulation-only models) |
| #67 / #89 | checklist, risks, stop behaviour, procedures, gates, chatter limitation (this document) | (documentation) | team review and sign-off; emergency stop (#60/#61); hardware choices | No: needs the safety review |
| #90-#92 | balance-log contract, trial and comparison analysis, report template, #73 cross-check | test_hwprep_balance (5), CLI | #89 approval, #73 logs, physical trials | Analysis ready; trials not allowed yet |
