# Where is it? PPO v2 file-location reference

Back to the [START HERE README](../../../../README.md). Paths are relative to `simulation/reaction_wheel_rl/` unless
they start with `../reaction_wheel_prototype/`.

## Common questions

| Question | Answer |
|---|---|
| Where is the reward function? | [`rwrl/reward.py`](../../rwrl/reward.py) (`Reward.cost` and `Reward.__call__`); PPO v1 and v2 use variant B (`reward.reference = "equilibrium"`), see [`configs/reward_ablation.toml`](../../configs/reward_ablation.toml) |
| Where are the PPO hyperparameters? | `[ppo]` in [`configs/train_ppo_v2.toml`](../../configs/train_ppo_v2.toml) (v2) and [`configs/train_ppo.toml`](../../configs/train_ppo.toml) (v1); applied in `build_model` in [`rwrl/rl/train.py`](../../rwrl/rl/train.py) |
| Where are the training seeds configured? | `[training] seeds` and `env_seed_stride` in the same files; validation seeds in `[validation] seed_start`; the seed checks in `check_seed_separation` in [`rwrl/rl/train.py`](../../rwrl/rl/train.py) |
| Where is the six-input observation defined? | `ReactionWheelBalanceEnv._obs` in [`rwrl/env.py`](../../rwrl/env.py); the history length is `observation.action_history` (3 for v2) |
| Where is the simulation physics implemented? | [`../reaction_wheel_prototype/rwp/dynamics.py`](../../../reaction_wheel_prototype/rwp/dynamics.py) (equations of motion), [`rwp/motor.py`](../../../reaction_wheel_prototype/rwp/motor.py) (DC motor and driver), [`rwp/simulate.py`](../../../reaction_wheel_prototype/rwp/simulate.py) (`StepSimulator`, RK4) |
| Where are the physical parameters? | [`../reaction_wheel_prototype/params/illustrative_v0.toml`](../../../reaction_wheel_prototype/params/illustrative_v0.toml) (every value illustrative, with its source) |
| Where are motor delays modelled? | [`rwrl/actuator.py`](../../rwrl/actuator.py) (command delay FIFO, deadband, first-order lag); ranges in `[actuator]` of [`configs/env_default.toml`](../../configs/env_default.toml) and the v2 overrides in [`configs/train_ppo_v2.toml`](../../configs/train_ppo_v2.toml) |
| Where are sensor noise and bias modelled? | [`rwrl/sensors.py`](../../rwrl/sensors.py); values in `[sensors]` of [`configs/env_default.toml`](../../configs/env_default.toml) |
| Where is the per-episode randomisation? | [`rwrl/randomize.py`](../../rwrl/randomize.py); ranges in `[randomize]` of [`configs/env_default.toml`](../../configs/env_default.toml) |
| Where is the checkpoint-selection rule? | PPO v2: `[selection]` in [`configs/retrain_v2.toml`](../../configs/retrain_v2.toml), implemented in [`rwrl/rl/selection.py`](../../rwrl/rl/selection.py) (`limits`, `apply_rule`); PPO v1: [`configs/selection_frozen.toml`](../../configs/selection_frozen.toml) |
| Where are the selected checkpoints recorded? | `runs/ppo/v2_main/seed_<k>/selection.json` and `selected.zip`, written by [`scripts/select_checkpoint.py`](../../scripts/select_checkpoint.py). They are **not in this branch** (see the [artifact manifest](ARTIFACT_MANIFEST.md)); PPO v1 records are in [`runs/ppo/main_rewardB/`](../../runs/ppo/main_rewardB/) |
| Where are the controller comparison scripts? | [`scripts/compare_v1_v2.py`](../../scripts/compare_v1_v2.py) (development, [`rwrl/rl/devcompare.py`](../../rwrl/rl/devcompare.py)), [`scripts/eval_controllers_v80.py`](../../scripts/eval_controllers_v80.py) (held-out, [`rwrl/rl/heldout.py`](../../rwrl/rl/heldout.py)), [`scripts/eval_policies.py`](../../scripts/eval_policies.py) and [`scripts/eval_baselines.py`](../../scripts/eval_baselines.py) (E1-E9 suite), [`scripts/eval_robustness.py`](../../scripts/eval_robustness.py) |
| Where are the classical baselines? | [`rwrl/controllers/`](../../rwrl/controllers/) (`lqr.py`, `filtered.py` for LQG); tuned settings in [`configs/lqr_tuned.toml`](../../configs/lqr_tuned.toml) and [`configs/filtered_tuned.toml`](../../configs/filtered_tuned.toml) |
| Where are the evaluation acceptance criteria? | Selection gates and hypotheses H1-H3: `[selection]` and `[hypotheses]` in [`configs/retrain_v2.toml`](../../configs/retrain_v2.toml); held-out tests T1-T4 and thresholds P1b, P3: `[confirmatory]` and `[thresholds]` in [`configs/compare_v80.toml`](../../configs/compare_v80.toml) |
| Where are the reproducibility checks? | [`tests/test_scenarios_frozen.py`](../../tests/test_scenarios_frozen.py) (frozen E1-E9 fingerprints), [`tests/test_seeding.py`](../../tests/test_seeding.py) and [`tests/test_seeds.py`](../../tests/test_seeds.py), [`tests/test_compare_v80.py`](../../tests/test_compare_v80.py) (seed separation, freeze guards), and `check_freeze` in [`rwrl/rl/heldout.py`](../../rwrl/rl/heldout.py) |
| Where is the policy export? | [`rwrl/rl/export.py`](../../rwrl/rl/export.py), [`scripts/export_policy.py`](../../scripts/export_policy.py); PPO v1 exports in `runs/ppo/main_rewardB/seed_<k>/export/`; the PPO v2 export is in the [GitHub Release](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2) |
| Where is the safety plan? | [`docs/hardware_safety_test_plan.md`](../hardware_safety_test_plan.md) |

## Terminology used in this branch

| Term | Meaning |
|---|---|
| PPO v1 | The first PPO controller (#52): 5 inputs, trained at a fixed 1-step delay; runs in `runs/ppo/main_rewardB/` |
| PPO v2 | The retrained controller (#78-#80): 6 inputs, delay randomised over 1-3 steps, 0-5 ms actuator lag |
| Reaction wheel | The motor-driven flywheel whose reaction torque balances the body |
| Lean angle | Body tilt from upright, rad (theta) |
| Lean angular velocity | Rate of change of the lean angle, rad/s (theta_dot) |
| Wheel angular velocity | Wheel speed relative to the body, rad/s (omega) |
| Observation normalisation | Dividing each input by a fixed training scale (15 deg, 5 rad/s, 419.58 rad/s) and clipping to +-5 |
| Previous-command history | The last commands sent, newest first, included in the observation so the policy can account for the delay |
| Motor command / PWM | The policy output in [-1, 1]: signed PWM duty (fraction of supply voltage) |
| Synthetic training | Training on randomised simulated episodes only; no measured prototype data |
| Development evaluation | Comparison on development seeds that were not used for training or selection (#79) |
| Held-out evaluation | The pre-registered, run-once comparison on seeds never used before (#80) |
