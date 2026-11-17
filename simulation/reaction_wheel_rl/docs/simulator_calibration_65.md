# Simulator calibration (#65)

**Status: not calibrated.** The simulator still uses the illustrative parameters in
`../reaction_wheel_prototype/params/illustrative_v0.toml`. No prototype measurements exist yet. The software below
is ready for them. It never edits the illustrative file, the PPO v2 configurations or the published PPO v2 models.

## What #65 needs

| #65 success criterion | Input | From | How it is checked |
|---|---|---|---|
| Mass, centre of mass, inertias and flywheel properties, with their sources | filled-in copy of [`configs/measured_params_template.toml`](../configs/measured_params_template.toml) | #85, prototype measurements | `check-65`: `m`, `h`, `y_c`, `J_pivot`, `I_w`, `I_m` present with status, method and source |
| At least 10 motor runs, PWM and wheel speed at 100 Hz or faster, both directions | `motor_run` files ([request](motor_data_request_86.md)) | #86, Abdullah's bench tests (#62) | `motor-data` |
| Loop delay and motor response time from at least 20 trials | `timing_trials` file with `t_response` | #87 | `timing`, and `check-65` |
| Calibrated model checked on runs not used for calibration, with MAE and RMSE next to the illustrative model | the pipeline output | #88 | `calibrate` (validation table in `report.md`) |

Flywheel friction (`b_w`, `tau_c`) may be measured or estimated from the clamped spin-down runs. Estimated values are
labelled as estimated, with the runs they came from.

## Steps when the data arrives

Run in `simulation/reaction_wheel_rl`:

1. Copy [`configs/calibration_manifest_template.toml`](../configs/calibration_manifest_template.toml) and
   [`configs/measured_params_template.toml`](../configs/measured_params_template.toml) into a new folder, for example
   `results/hwprep/calibration_v1/` (ignored by Git). Put the motor runs and timing trials next to them.
2. Enter only measured, datasheet or CAD values. Leave everything else empty.
3. Check the inputs:

   ```
   .venv/bin/python scripts/hwprep.py motor-data results/hwprep/calibration_v1/motor_runs/*.csv
   .venv/bin/python scripts/hwprep.py timing results/hwprep/calibration_v1/timing/timing_trials.csv
   .venv/bin/python scripts/hwprep.py check-65 results/hwprep/calibration_v1/manifest.toml
   ```

4. After the team has reviewed the files, set `approved = true` in the manifest.
5. Run the calibration into a new folder:

   ```
   .venv/bin/python scripts/hwprep.py calibrate results/hwprep/calibration_v1/manifest.toml --out results/hwprep/calibration_v1/out
   ```

   It writes `candidate_params.toml`, `report.md` and `report.json`. The report lists every parameter as measured,
   datasheet, CAD, estimated or illustrative; the prediction errors on the validation runs for the illustrative and
   the candidate model; the #87 timing; and the #65 criteria.
6. Review the candidate. Using it in the training environment is a separate, approved step (#78), followed by
   retraining and re-evaluation (#66). The published PPO v2 models stay the synthetic baseline.

## What the calibration does

- Splits the motor runs into calibration and validation runs **by run**, never by sample. A run's metadata `split`
  decides, otherwise every third run is a validation run.
- Fits only the parameters that were not measured (`K_t`, `R`, `I_w`, `b_w`, `tau_c`, driver deadband and lag) by least
  squares on the calibration runs. It uses the simulator's own motor and wheel equations with the body clamped.
- Predicts the validation runs with the illustrative and with the candidate parameters, and reports wheel-speed (and
  current) MAE and RMSE.
- Reports a parameter that ends at its bound as "not identified". Actuator lag is usually not identifiable from bench
  runs; it comes from the #87 timing instead.

## Error handling

- Files that break the data contract are refused with a list of the problems (missing columns or metadata, wrong
  units, time going backwards, values outside plausible ranges, empty metadata values, too few samples).
- Synthetic files test the software but never satisfy #86 or #65.
- Real data is refused until `approved = true`, and every run must have `body_clamped = true`.
- An existing output folder is never overwritten. Every calibration writes a new folder.
- A measured value is never refitted.

## Testing without hardware

`tests/test_hwprep_65.py` and `tests/test_hwprep_86.py` run the whole pipeline on synthetic files with a known
"truth". The tests check that the fit recovers it, and that the checks refuse wrong files. These tests check the
software only, not the prototype.
