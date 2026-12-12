# P9-fit v0 - training and simulation

## Source
`simulation/` = `simulation/` of `Abdulrahman-Alward/autonomous-bicycle`, branch `feature/hardware-prep`, commit
`5de8160e16ab6655b2a0cdd09f3a2b788d10eb5e` (Mohammad Alhuwaivi, 2026-11-30), with:
* **added** `reaction_wheel_prototype/params/p9_estimate_v0.toml`
* **added** `reaction_wheel_rl/configs/train_p9_fit.toml`
* **removed from this copy only** (still in the repo): `reaction_wheel_rl/runs/` (Mohammad's existing runs, including
  PPO v2 seed 2), `pi_tools/test_results/`, `__pycache__`.
No other file differs from the commit (checked with `diff -rq`). Run metadata hashes: rwrl source `48c8063eeb5debf0`,
rwp source `bd04e8389f92bfd2`, parameter file `c59daa3538b0ca6a` (see `run_record/run.json`).

## Changes vs `train_ppo_v2.toml` (complete list, from `diff`)
| Setting | v2 | P9-fit v0 |
|---|---|---|
| `sim.params` | illustrative_v0.toml (default) | **p9_estimate_v0.toml** |
| `sensors.wheel_speed_sensor` | true (default) | **false** -> 5 inputs instead of 6 |
| `init` | default (theta0 5 deg, theta_dot0 0.2) | theta0 4 deg, theta_dot0 0.3 rad/s, omega0 5 rad/s |
| `actuator.deadband_max` | 0.05 (default) | 0.08 |
| `sensors.theta_bias_max_deg` | default | 1.5 |
| `sensors.imu_lag_tau_max` / `gyro_lag_tau_max` | 0 / 0 | 0.02 / 0.005 s |
| `sensors.gyro_noise` | default | 0.03 rad/s |
| `randomize.scale` | 0.20 (default) | 0.30 |
| `ppo.n_envs` / `n_steps` | 8 / 1024 | 4 / 2048 (same 8192-sample rollout) |
| validation every / episodes / workers | 100k / 100 / 8 | 250k / 50 / 2 |
| `checkpoint_every` | 100k | 250k |
| `meta.version` | v2 | p9-fit-v0 |
| seeds x steps (command line) | config: 5 seeds x 3 M | `--seeds 0 --timesteps 1.5e6` |
Unchanged from v2: reward variant B (`reference = "equilibrium"`), delay 1-3 steps, actuator lag up to 5 ms,
3-command history, episode 1000 steps (10 s), pushes (prob 0.5, up to 0.006 N m s), and all PPO hyperparameters:
lr 3e-4 linear to 0, gamma 0.995, GAE lambda 0.95, clip 0.2, ent 0, vf 0.5, max grad norm 0.5, target KL 0.03,
batch 256, 10 epochs, net [64, 64] tanh, log_std_init -1.0. Note: the `[measured_inputs]` comment block in the
config still refers to `illustrative_v0.toml` - it is inherited text, the run used `p9_estimate_v0.toml`.

## Reward (variant B, unchanged code)
`r = 0.5 + 0.5 exp(-cost)` per step, 0 on the falling step;
`cost = ((theta - theta_eq)/3 deg)^2 + 0.1 (theta_dot/5)^2 + 0.5 (omega/omega_nl)^2 + 0.01 u^2 + 0.05 (u - u_prev)^2`.
`theta_eq` is the episode's true balance point and `omega` the true wheel speed: both are simulator-only
(privileged reward), not policy inputs.

## Parameters (`p9_estimate_v0.toml`) - NONE MEASURED
| Param | Value | Status | Source |
|---|---|---|---|
| g | 9.81 m/s^2 | model | standard gravity |
| m | 0.62 kg | CAD | CAD estimate of moving assembly (assumed densities, nuts included) - not weighed |
| h | 0.115 m | CAD | CAD pivot-to-CoM - not measured |
| y_c | 0 m | model | nominal, randomised |
| J_pivot | 0.0092 kg m^2 | CAD | CAD estimate - no pendulum-period test done |
| I_w | 4.1e-4 kg m^2 | CAD | wheel + 12 M8 nuts, CAD estimate |
| I_m | 2e-5 kg m^2 | illustrative | typical RS-775 rotor |
| N | 1 | CAD | direct drive |
| V_s | 12 V | illustrative | bench supply setpoint |
| K_t | 0.018 N m/A | illustrative | generic RS-775, not the actual motor |
| R | 0.6 ohm | illustrative | generic RS-775 |
| I_max | 8 A | illustrative | averaged-model allowance for a ~4-5 A supply limit |
| b_w | 3e-5 N m s/rad | illustrative | guess |
| tau_c | 8e-3 N m | illustrative | ~0.45 A no-load x K_t, guess |
| eps_c | 0.5 rad/s | model | numerical smoothing |
| b_p | 1e-3 N m s/rad | illustrative | 608 pivot guess |
| theta_max | 20 deg | model | Pi software cutoff |
"CAD" values come from `parameter_provenance/P9_85_mass_props.zip` (geometry + assumed material densities). Its
`measured_masses_TEMPLATE.json` was never filled in. The installed motor is an unbranded 12 V 775 with no datasheet;
it was jammed by a mounting screw and freed by impact before the runs, so its real constants are unknown.

Domain randomisation per episode: m, h, extra inertia, I_w, K_t, R x U(0.7, 1.3); V_s x U(0.9, 1.1);
b_w, tau_c, b_p x U(0, 2); CoM offset y_c up to 2 mm; delay 1-3 steps; actuator lag 0-5 ms; deadband 0-8 %;
IMU lag 0-20 ms; gyro lag 0-5 ms; tilt bias up to 1.5 deg.

## Training run (`run_record/`)
Started 2026-12-09 19:47:43, finished 20:05:58 (+03:00); 1,507,328 steps; 1,093 s wall; 1,379 steps/s;
Linux x86_64, 2 CPUs, Python 3.13.18, numpy 2.5.3, torch 2.15.0 (+cu132 build, run on CPU), SB3 2.9.2, gymnasium 1.4.0.
Validation (50 episodes, seeds 900000+, 10 s, pushes on; success = full 10 s):

| steps | success | mean return | final wheel speed (rad/s) | saturated fraction |
|---|---|---|---|---|
| 250k | 0.26 | 582.8 | 327 | 0.13 |
| 500k | 0.46 | 690.3 | 348 | 0.26 |
| 750k | 0.50 | 713.8 | 343 | 0.32 |
| 1.0M | 0.56 | 722.2 | 340 | 0.36 |
| 1.25M | 0.56 | 722.8 | 338 | 0.37 |
| 1.5M (**best.zip**) | 0.54 | 724.6 | 341 | 0.38 |
`best.zip` is selected by mean return (config `select_by = "return"`), not by success rate.
Only one training seed was run - seed-to-seed variation is unknown.

## Commands
```bash
cd simulation/reaction_wheel_rl
python3 scripts/train_ppo.py --config configs/train_p9_fit.toml --seeds 0 --timesteps 1.5e6 --run-name p9_fit_v0
python3 scripts/export_policy.py runs/ppo/p9_fit_v0/seed_0 --model best
```
To retrain with measured values: copy `p9_estimate_v0.toml`, replace values, set `status = "measured"`, point
`sim.params` in a copy of `train_p9_fit.toml` at it, use a new `--run-name`.
