# Autonomous-Self-Balancing-Bicycle
The capstone project main repo.

## START HERE: PPO v2 reaction-wheel balancing controller (synthetic simulation)

This branch holds the PPO v2 development work that I did on my own as part of our Capstone project. It contains
the code I wrote to build the reaction-wheel simulator and the training environment, train PPO v2, evaluate it,
select the final model and export it for integration.

Everything here runs **in simulation only**. The simulator uses **illustrative parameters**, not measured values
from the prototype. Nothing has been tested on the physical bicycle, and no file in this branch drives a motor.

- New here? Follow the **[Quick start](simulation/reaction_wheel_rl/docs/ppo_v2/QUICKSTART.md)** (about 15 minutes).
- Looking for a file? Use the **[File-location reference](simulation/reaction_wheel_rl/docs/ppo_v2/FILE_LOCATIONS.md)**.
- Need the trained model? It is in the **[PPO v2 GitHub Release](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2)**, not in this branch.

### What the controller does

A DC motor spins a reaction wheel mounted on the body. Speeding the wheel up or slowing it down creates a reaction
torque that pushes the body back toward upright. Every 10 ms (100 Hz) the controller reads six numbers (lean angle,
lean angular velocity, wheel angular velocity and the last three motor commands) and outputs one **normalised
motor command** between -1 and 1. This command is a signed PWM duty.

### Why PPO

PPO (Proximal Policy Optimization) is a reinforcement-learning method. A small neural network (6 -> 64 -> 64 -> 1)
learns the motor command by trial and error in a randomised simulator. The reward pays for staying upright with
little lean, little wheel speed and calm motor commands. I compared the trained network with classical
controllers (LQR and LQG) on the same simulated episodes.

### PPO v1 and PPO v2

I first trained PPO v1. It worked at the nominal delay but oscillated when the motor command was delayed by 2-3
control steps. I then trained PPO v2 with randomised delays and one more previous command in its input.

| | PPO v1 (#52) | PPO v2 (#78-#80) |
|---|---|---|
| Inputs | 5: lean, lean rate, wheel speed, 2 previous commands | **6**: the same, with **3** previous commands |
| Motor-command delay in training | fixed 1 control step (10 ms) | **randomised 1-3 steps**, plus 0-5 ms actuator lag |
| Training configuration | [`configs/train_ppo.toml`](simulation/reaction_wheel_rl/configs/train_ppo.toml) + reward variant B | [`configs/train_ppo_v2.toml`](simulation/reaction_wheel_rl/configs/train_ppo_v2.toml) (reward B built in) |
| Checkpoint choice | highest validation return ([`selection_frozen.toml`](simulation/reaction_wheel_rl/configs/selection_frozen.toml)) | balancing and oscillation gates fixed before training ([`retrain_v2.toml`](simulation/reaction_wheel_rl/configs/retrain_v2.toml)) |
| Result (simulation) | oscillates at 2-3 step delays | no delay oscillation; about 4x less power at a 3-step delay |

For both versions I trained five models with different random seeds (0-4), 3 million steps each, with the same
PPO settings and the same reward. For PPO v2 I picked one checkpoint per seed with the selection rule. The
**seed 2** model is the one I selected for integration and published in the Release.

### Current status

- Done (simulation): physics simulator, training environment, PPO v1 and PPO v2 training, checkpoint selection, a
  one-time held-out comparison against LQR and LQG (#80), and the seed 2 software-integration package.
- Not done: calibration with measured prototype parameters (#65), retraining on them, and any hardware test. These
  depend on the team's hardware work. A future hardware-calibrated model will use new configurations and run names;
  this branch is the synthetic baseline.

### Directory map

| Path | Contents |
|---|---|
| [`simulation/reaction_wheel_prototype/`](simulation/reaction_wheel_prototype/) | Reaction-wheel **physics** (`rwp` package): equations of motion, DC-motor model, integrator, parameter files |
| [`simulation/reaction_wheel_rl/rwrl/`](simulation/reaction_wheel_rl/rwrl/) | **Training environment** (`env.py`), reward (`reward.py`), sensors, motor delay, randomisation, evaluation, LQR/LQG baselines |
| [`simulation/reaction_wheel_rl/rwrl/rl/`](simulation/reaction_wheel_rl/rwrl/rl/) | **PPO training** (`train.py`), checkpoint **selection** (`selection.py`), development comparison (`devcompare.py`), held-out comparison (`heldout.py`), **export** (`export.py`) |
| [`simulation/reaction_wheel_rl/configs/`](simulation/reaction_wheel_rl/configs/) | **Configurations**: environment, training (v1, v2), selection rules, tuned baselines, held-out comparison |
| [`simulation/reaction_wheel_rl/scripts/`](simulation/reaction_wheel_rl/scripts/) | Command-line tools: training, selection, comparisons, export, demos |
| [`simulation/reaction_wheel_rl/tests/`](simulation/reaction_wheel_rl/tests/) and [`simulation/reaction_wheel_prototype/tests/`](simulation/reaction_wheel_prototype/tests/) | **Automated tests** (pytest) |
| [`simulation/reaction_wheel_rl/docs/`](simulation/reaction_wheel_rl/docs/) | Reports: [PPO v1 review (#77)](simulation/reaction_wheel_rl/docs/ppo_performance_review.md), [PPO v2 retraining (#79)](simulation/reaction_wheel_rl/docs/ppo_retrain_v2.md), [hardware safety test plan](simulation/reaction_wheel_rl/docs/hardware_safety_test_plan.md), and the [PPO v2 guides](simulation/reaction_wheel_rl/docs/ppo_v2/) |
| [`simulation/reaction_wheel_rl/runs/ppo/main_rewardB/`](simulation/reaction_wheel_rl/runs/ppo/main_rewardB/) | The five trained **PPO v1** models and their training records (used in the v1/v2 comparisons) |

### Setup and tests (short version)

I used Python 3.13. Run these in the folder `simulation/reaction_wheel_rl`:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

Expected last line: `196 passed, 10 skipped`. The skipped tests need the PPO v2 checkpoints, which are not in this
branch. Full steps, the physics tests, demos and troubleshooting are in the [Quick start](simulation/reaction_wheel_rl/docs/ppo_v2/QUICKSTART.md).

### How training, selection and evaluation work

1. **Training** ([`rwrl/rl/train.py`](simulation/reaction_wheel_rl/rwrl/rl/train.py), [`scripts/train_ppo.py`](simulation/reaction_wheel_rl/scripts/train_ppo.py)):
   PPO from Stable-Baselines3 on randomised simulated episodes (parameters within +-20 %, sensor noise and bias,
   pushes and motor delays). A checkpoint is saved every 100,000 steps.
2. **Selection** ([`rwrl/rl/selection.py`](simulation/reaction_wheel_rl/rwrl/rl/selection.py), [`configs/retrain_v2.toml`](simulation/reaction_wheel_rl/configs/retrain_v2.toml)):
   each checkpoint is tested on validation episodes at delays of 1, 2 and 3 steps. It must balance as well as the
   best checkpoint (within 2 points) and stay within oscillation and energy limits set relative to tuned LQR. I fixed
   this rule before training.
3. **Development evaluation** ([`rwrl/rl/devcompare.py`](simulation/reaction_wheel_rl/rwrl/rl/devcompare.py)): I compared PPO v2 with PPO v1, LQR and LQG on separate development episodes.
4. **Held-out evaluation** ([`rwrl/rl/heldout.py`](simulation/reaction_wheel_rl/rwrl/rl/heldout.py), [`configs/compare_v80.toml`](simulation/reaction_wheel_rl/configs/compare_v80.toml)):
   a one-time comparison on new episodes, with the hypotheses and pass/fail thresholds written down before the run.
5. **Export** ([`rwrl/rl/export.py`](simulation/reaction_wheel_rl/rwrl/rl/export.py), [`scripts/export_policy.py`](simulation/reaction_wheel_rl/scripts/export_policy.py)):
   the trained network is saved as NumPy arrays and a C header, and checked against the original checkpoint.

### What is and is not in this branch

The code, configurations, seeds and tests are here. The PPO v2 checkpoints, the selection records and the frozen
evaluation results are **not**. The [artifact manifest](simulation/reaction_wheel_rl/docs/ppo_v2/ARTIFACT_MANIFEST.md)
lists what is in this branch, what is in the GitHub Release, and what is archived elsewhere. Training again from this
branch gives new models; it does not recreate the archived checkpoints exactly, and the frozen held-out result can
only be checked with the archived files.

### Safety and limitations

- Trained on synthetic simulation data with illustrative parameters. Not calibrated and not tested on hardware.
- The GitHub Release is a **software-integration package**, not a hardware-ready motor controller. It is **not
  approved for powered motor operation**. Any powered test needs the team-approved procedure in the
  [hardware safety test plan](simulation/reaction_wheel_rl/docs/hardware_safety_test_plan.md) and a model retrained on measured parameters.
- The provisional chatter detector failed its false-trip check in simulation. It is not a validated safety stop.
