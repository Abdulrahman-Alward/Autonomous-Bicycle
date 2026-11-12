# Autonomous Self-Balancing Bicycle: PPO v2 Reaction-Wheel Controller

I developed and trained the PPO v2 controller for the reaction-wheel part of my Capstone project. This branch
contains the simulation, training, evaluation and model-export code.

Everything here runs **in simulation only**. The simulator uses **illustrative parameters**, not values measured
on the prototype. Nothing has been tested on the physical bicycle, and no file in this branch drives a motor.

## Where to find what

| I want... | Go to |
|---|---|
| The source code (how PPO v2 was built, trained, evaluated and exported) | this branch, see the [directory map](#directory-map) |
| The trained seed 2 model for software integration (Python and optional C99 inference) | [PPO v2 model Release](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2) |
| The five trained models, training records and evaluation results | [PPO v2 evidence Release](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-evidence-v1) |
| To set up and run the code | [Quick start](simulation/reaction_wheel_rl/docs/ppo_v2/QUICKSTART.md) (about 15 minutes) |
| A specific file or setting | [File-location reference](simulation/reaction_wheel_rl/docs/ppo_v2/FILE_LOCATIONS.md) |
| To know what is stored where, with hashes | [Artifact manifest](simulation/reaction_wheel_rl/docs/ppo_v2/ARTIFACT_MANIFEST.md) |

## What the controller does

A DC motor spins a reaction wheel mounted on the body. Speeding the wheel up or slowing it down creates a reaction
torque that pushes the body back toward upright. Every 10 ms (100 Hz) the controller reads six numbers (lean angle,
lean angular velocity, wheel angular velocity and the last three motor commands) and outputs one **normalised
motor command** between -1 and 1, which is a signed PWM duty.

The controller is a small neural network (6 -> 64 -> 64 -> 1) trained with PPO (Proximal Policy Optimization), a
reinforcement-learning method. It learns by trial and error in a randomised simulator. The reward pays for staying
upright with little lean, little wheel speed and calm motor commands.

## PPO v1 and PPO v2

I first trained PPO v1. In simulation it balanced well at the nominal delay, but its commands oscillated strongly
when the motor command was delayed by 2-3 control steps. I then trained PPO v2 with randomised delays and one more
previous command in its input. For each version I trained five models with different random seeds (0-4), about
3 million training steps each, with the same PPO settings and reward.

| | PPO v1 (#52) | PPO v2 (#78-#80) |
|---|---|---|
| Inputs | 5: lean, lean rate, wheel speed, 2 previous commands | **6**: the same, with **3** previous commands |
| Motor-command delay in training | fixed 1 control step (10 ms) | **randomised 1-3 steps**, plus 0-5 ms actuator lag |
| Training configuration | [`train_ppo.toml`](simulation/reaction_wheel_rl/configs/train_ppo.toml) + reward variant B | [`train_ppo_v2.toml`](simulation/reaction_wheel_rl/configs/train_ppo_v2.toml) (reward B built in) |
| Checkpoint choice | highest validation return ([`selection_frozen.toml`](simulation/reaction_wheel_rl/configs/selection_frozen.toml)) | balancing and oscillation gates fixed before training ([`retrain_v2.toml`](simulation/reaction_wheel_rl/configs/retrain_v2.toml)) |
| Simulation result | command oscillation at 2-3 step delays | reduced the oscillations observed with PPO v1 under the tested simulated delays, and about 4x less power at a 3-step delay |

The **seed 2** PPO v2 model is the one I selected for integration and published in the model Release.

## Training and Evaluation Results

I trained five PPO v2 models and evaluated them in simulation, comparing them with PPO v1 and with the classical
LQR and LQG controllers. The training records, model-selection results and evaluation evidence are available in
the **[PPO v2 evidence Release](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-evidence-v1)**.
The selected seed 2 model is in the separate
**[PPO v2 model Release](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2)**.

Main results, all from simulation and **not from hardware**:

- **Selection:** all five seeds passed the selection rule I fixed before training.
- **Development evaluation (#79):** the three hypotheses H1-H3 were supported. At a 3-step delay the median PPO v2
  seed made 0.06 strong command reversals per second, against 3.51 for PPO v1.
- **Held-out evaluation (#80, run once):** tests T1-T4 were supported and thresholds P1b and P3 were met. At a
  3-step delay the median PPO v2 seed used 1.71 W against 7.38 W for PPO v1 (copper power).
- **Not passed:** the provisional chatter-stop detector failed its false-trip check (10.8 % false trips at a
  1-step delay, upper bound 14.1 %, limit 5 %), so it is not a validated safety stop.

## Current status

- Done (simulation): physics simulator, training environment, PPO v1 and PPO v2 training, checkpoint selection,
  the development and held-out comparisons, the seed 2 integration package and the evidence archive.
- Not done: calibration with measured prototype parameters (#65), retraining on them, and any hardware test. These
  depend on the team's hardware work. A hardware-calibrated model will use new configurations and run names; this
  branch is the synthetic baseline.

## Directory map

| What | Where |
|---|---|
| Physics simulator (equations of motion, DC motor, integrator) | [`rwp/`](simulation/reaction_wheel_prototype/rwp/) in [`reaction_wheel_prototype/`](simulation/reaction_wheel_prototype/) |
| Physical parameters (illustrative) | [`params/illustrative_v0.toml`](simulation/reaction_wheel_prototype/params/illustrative_v0.toml) |
| Training environment | [`rwrl/env.py`](simulation/reaction_wheel_rl/rwrl/env.py), with sensors, motor delay and randomisation in [`rwrl/`](simulation/reaction_wheel_rl/rwrl/) |
| Reward function | [`rwrl/reward.py`](simulation/reaction_wheel_rl/rwrl/reward.py) |
| PPO training, selection, comparisons, export | [`rwrl/rl/`](simulation/reaction_wheel_rl/rwrl/rl/) |
| Classical baselines (LQR, LQG) | [`rwrl/controllers/`](simulation/reaction_wheel_rl/rwrl/controllers/) |
| Configurations | [`configs/`](simulation/reaction_wheel_rl/configs/) |
| Command-line tools (training, selection, evaluation, demos) | [`scripts/`](simulation/reaction_wheel_rl/scripts/) |
| Tests | [`reaction_wheel_rl/tests/`](simulation/reaction_wheel_rl/tests/), [`reaction_wheel_prototype/tests/`](simulation/reaction_wheel_prototype/tests/) |
| Reports | [PPO v1 review (#77)](simulation/reaction_wheel_rl/docs/ppo_performance_review.md), [PPO v2 retraining (#79)](simulation/reaction_wheel_rl/docs/ppo_retrain_v2.md), [hardware safety test plan](simulation/reaction_wheel_rl/docs/hardware_safety_test_plan.md) |
| PPO v2 guides | [`docs/ppo_v2/`](simulation/reaction_wheel_rl/docs/ppo_v2/) |
| PPO v1 baseline models | [`runs/ppo/main_rewardB/`](simulation/reaction_wheel_rl/runs/ppo/main_rewardB/) |

## Setup and tests

I used Python 3.13. Run these in the folder `simulation/reaction_wheel_rl`:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

Expected last line: `196 passed, 10 skipped`. The skipped tests need the PPO v2 models from the evidence Release.
The physics tests, demos and troubleshooting are in the [Quick start](simulation/reaction_wheel_rl/docs/ppo_v2/QUICKSTART.md).

## How training, selection and evaluation work

1. **Training** ([`rwrl/rl/train.py`](simulation/reaction_wheel_rl/rwrl/rl/train.py), [`scripts/train_ppo.py`](simulation/reaction_wheel_rl/scripts/train_ppo.py)):
   PPO from Stable-Baselines3 on randomised simulated episodes (parameters within +-20 %, sensor noise and bias,
   pushes and motor delays). Each PPO v2 seed ran for 3,006,464 steps: the configured 3,000,000 rounded up to
   complete rollouts of 8,192 steps. A checkpoint was saved every 100,000 steps.
2. **Selection** ([`rwrl/rl/selection.py`](simulation/reaction_wheel_rl/rwrl/rl/selection.py), [`configs/retrain_v2.toml`](simulation/reaction_wheel_rl/configs/retrain_v2.toml)):
   each checkpoint is tested on validation episodes at delays of 1, 2 and 3 steps. It must balance almost as well
   as the best checkpoint of its seed (within 0.02) and stay within oscillation and energy limits set relative to
   tuned LQR. I fixed this rule before training.
3. **Development evaluation (#79)** ([`rwrl/rl/devcompare.py`](simulation/reaction_wheel_rl/rwrl/rl/devcompare.py)): PPO v2 compared with PPO v1, LQR and LQG on separate development episodes.
4. **Held-out evaluation (#80)** ([`rwrl/rl/heldout.py`](simulation/reaction_wheel_rl/rwrl/rl/heldout.py), [`configs/compare_v80.toml`](simulation/reaction_wheel_rl/configs/compare_v80.toml)):
   a one-time comparison on new episodes, with the tests and pass/fail thresholds written down before the run.
5. **Export** ([`rwrl/rl/export.py`](simulation/reaction_wheel_rl/rwrl/rl/export.py), [`scripts/export_policy.py`](simulation/reaction_wheel_rl/scripts/export_policy.py)):
   the trained network is saved as NumPy arrays and a C header, and checked against the original checkpoint.

## What is and is not in this branch

The code, configurations, seeds, tests and PPO v1 baseline models are here. The PPO v2 models, selection records
and frozen evaluation results are in the evidence Release, which also contains a script that copies them to their
original paths in a checkout of this branch. Training again from this branch gives new models; it does not
recreate the published checkpoints byte for byte.

## Safety and limitations

- Trained on synthetic simulation data with illustrative parameters. Not calibrated and not tested on hardware.
- The model Release is a **software-integration package**, not a hardware-ready motor controller. It is **not
  approved for powered motor operation**. Any powered test needs the team-approved procedure in the
  [hardware safety test plan](simulation/reaction_wheel_rl/docs/hardware_safety_test_plan.md) and a model retrained on measured parameters.
- The provisional chatter detector failed its false-trip check in simulation. It is not a validated safety stop.
