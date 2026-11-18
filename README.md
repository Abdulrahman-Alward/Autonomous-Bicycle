# Autonomous Bicycle: PPO v2 Reaction-Wheel Controller

Branch `feature/ppo-v2-development`: the simulation, training, evaluation and export code of the PPO v2 balancing
controller, plus the follow-up experiments on measured IMU timing.

> **Simulation only.** The simulator uses illustrative parameters, not prototype measurements. Nothing here has run
> on the bicycle, no file drives a motor, and no model is approved for powered operation.

## Quick links

| Need | Link |
|---|---|
| Frozen PPO v2 seed 2 model (integration package) | [Model Release `ppo-v2-synthetic-seed2`](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2) |
| All five v2 models, training records, evaluation results | [Evidence Release `ppo-v2-evidence-v1`](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-evidence-v1) |
| Set up and run the code | [Quick start](simulation/reaction_wheel_rl/docs/ppo_v2/QUICKSTART.md) |
| Find a file or setting / stored artifacts and hashes | [File locations](simulation/reaction_wheel_rl/docs/ppo_v2/FILE_LOCATIONS.md), [artifact manifest](simulation/reaction_wheel_rl/docs/ppo_v2/ARTIFACT_MANIFEST.md) |
| PPO v1 review and PPO v2 retraining report | [#77 review](simulation/reaction_wheel_rl/docs/ppo_performance_review.md), [#79 report](simulation/reaction_wheel_rl/docs/ppo_retrain_v2.md) |
| IMU timing, v2.2 and v2.2-S results | [Timing test](simulation/reaction_wheel_rl/docs/ppo_v2/imu_timing_v1.md), [v2.2](simulation/reaction_wheel_rl/docs/ppo_v2/ppo22_results.md), [v2.2-S](simulation/reaction_wheel_rl/docs/ppo_v2/ppo22s_results.md) |
| Hardware safety test plan | [Safety plan](simulation/reaction_wheel_rl/docs/hardware_safety_test_plan.md) |
| Hardware preparation (IMU, data contract, motor-off pipeline) | [`feature/hardware-prep`](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/tree/feature/hardware-prep) |

## The controller

- **Interface:** every 10 ms the controller reads six inputs:
  - lean angle;
  - lean rate;
  - wheel speed;
  - the last three commands.

  It outputs one motor command (signed PWM duty, -1 to 1).
- **Network:** 6 → 64 → 64 → 1, trained with PPO in a randomised simulator. The randomisation covers parameters
  ±20 %, sensor noise and bias, pushes, a 1-3 step command delay and actuator lag.
- **Frozen baseline:** PPO v2 **seed 2**, checkpoint sha256 `318b65e4…`, published in the model Release. It stays
  the baseline for all later work.

## Key results (simulation)

| Step | Result | Status |
|---|---|---|
| PPO v1 → v2 (#79) | At a 3-step delay, median-seed strong command reversals fell from 3.51/s to 0.06/s; H1-H3 supported | Done |
| Held-out comparison (#80, run once) | T1-T4 supported, P1b and P3 met. At a 3-step delay, median-seed copper power 1.71 W vs 7.38 W (v1) | Done |
| Provisional chatter stop | 10.8 % false trips at a 1-step delay (upper bound 14.1 %, limit 5 %) | **Not validated** |
| IMU timing test (measured BNO055 UART timing) | Seed 2 success unchanged (within 0.005 at every delay), but delay-3 strong reversals rose from 0.28/s to 0.73/s (limit 0.50) | Retraining indicated |
| PPO v2.2: retrained with sensor timing | No oscillation gain (0.68 vs 0.64/s), copper energy at delay 1 19.1 vs 10.7 J, worse wheel speed under a 2° bias | **Not adopted** |
| PPO v2.2-S: re-selection of the 155 v2.2 checkpoints | 80 balanced well enough, none met every limit: lower oscillation always cost energy or bias behaviour | **Not adopted** |

**Why retraining is paused.** The oscillation problem only matters if the real end-to-end loop delay is close to
3 control steps (30 ms) plus the sensor's ~5 ms. Neither retraining approach solved it without other costs.
Retraining waits for the measured end-to-end delay (#87), and seed 2 remains the baseline.

Every experiment above fixed its seeds, rules and acceptance criteria before running. The protocols are in
`configs/`, and the freeze records and summaries of the last three are in `results/` (both under
`simulation/reaction_wheel_rl/`).

## Current status

- **Done (simulation):**
  - physics simulator, environment, PPO v1/v2 training, selection and both comparisons;
  - seed 2 integration package;
  - IMU timing test, v2.2 and v2.2-S.
- **Not done:**
  - calibration with measured prototype parameters (#65, #85, #88);
  - retraining in the calibrated simulator;
  - any hardware test.

## Setup and tests

Python 3.13. In `simulation/reaction_wheel_rl`:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

On a fresh clone the last line is `278 passed, 11 skipped`. The skipped tests need model files that are not in
git: the evidence Release, or the local v2.2 runs. Demos and physics tests are in the
[Quick start](simulation/reaction_wheel_rl/docs/ppo_v2/QUICKSTART.md).

## Project structure

```
simulation/
  reaction_wheel_prototype/     physics simulator (rwp) and illustrative parameters
  reaction_wheel_rl/
    rwrl/                       environment, reward, baselines (LQR, LQG), PPO training/selection/evaluation/export
    sensor_timing/              IMU sample-timing model and timing test (t1)
    ppo22/, ppo22s/             PPO v2.2 retraining and v2.2-S re-selection (both not adopted)
    configs/  scripts/  tests/  docs/
    results/                    freeze records and summaries of t1, v2.2, v2.2-S (large episode files kept local)
    runs/ppo/main_rewardB/      PPO v1 baseline models
```

Not in git: the PPO v2 models (in the Releases), the v2.2 models and the large episode CSVs (kept local).

## Remaining blockers

- **#87:** measured end-to-end delay. It decides whether more retraining is needed.
- **#65, #85, #88:** measured prototype parameters and simulator calibration.
- **#55, #58, #86:** wheel-speed encoder and motor data.
- **#89-#92:** team-approved safety procedure, then hardware tests.

## Safety

- **Not a hardware-ready controller.** The model Release is a software-integration package. It is not a validated
  motor controller.
- **Powered tests** need the team-approved [safety plan](simulation/reaction_wheel_rl/docs/hardware_safety_test_plan.md)
  and a model trained on measured parameters.
- **Not a safety stop.** The provisional chatter detector is not validated.
