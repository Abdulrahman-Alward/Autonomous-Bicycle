# PPO v2 quick start

**Simulation only, illustrative parameters. Nothing here drives a motor.** Back to the [START HERE README](../../../../README.md).

Every command says the folder it runs in. Paths are relative to the repository root (the folder that contains
`README.md` and `simulation/`). I tested the commands on macOS with Python 3.13. On Windows
use `py` instead of `python3` and `.venv\Scripts\python` instead of `.venv/bin/python`.

## 1. Create a virtual environment and install the dependencies

Run in `simulation/reaction_wheel_rl`:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

This installs the pinned versions in [`requirements.txt`](../../requirements.txt) (NumPy, SciPy, Matplotlib,
pytest, Gymnasium, Stable-Baselines3, PyTorch; a few hundred MB, mostly PyTorch). The same environment is used for the
physics package below. `.venv/` is ignored by Git.

## 2. Run the automated tests

Run in `simulation/reaction_wheel_rl` (environment, training, selection, comparisons):

```
.venv/bin/python -m pytest
```

Expected last line (about 30 s):

```
278 passed, 11 skipped
```

The 11 skipped tests need model files that are not stored in this branch. 10 need the PPO v2 checkpoints from the
evidence Release (see the [artifact manifest](ARTIFACT_MANIFEST.md)), and 1 needs the PPO v2.2 runs, which are kept
local only.

Run in `simulation/reaction_wheel_prototype` (physics):

```
../reaction_wheel_rl/.venv/bin/python -m pytest
```

Expected last line (about 1 s):

```
38 passed, 6 skipped
```

The 6 skipped tests compare the physics with exported Simulink reference runs (#28), which are not in this branch.

## 3. Run a simulation demo (no hardware, no training)

Run in `simulation/reaction_wheel_prototype` (prints the illustrative parameter set):

```
../reaction_wheel_rl/.venv/bin/python run_demo.py --describe
```

Expected start of the output:

```
Parameter set: illustrative_v0  (role: prototype-illustrative)
SIMULATION - ILLUSTRATIVE PARAMETERS - NOT PROTOTYPE DATA
```

Run in `simulation/reaction_wheel_rl` (the trained PPO v1 baseline against tuned LQR on 5 new simulated episodes;
nothing is written):

```
.venv/bin/python scripts/demo_nn3.py
```

Expected output (about 5 s; one episode in five falls for both controllers):

```
NN3 demo - SIMULATION ONLY (illustrative parameters)
policy: runs/ppo/main_rewardB/seed_0/best.zip (selected at 400,000 training steps)

 episode     controller  balanced  time [s]  max lean  final |w|  energy [J]  jitter
 7000000   PPO (seed 0)       yes      10.0     3.34°     44.1/s        11.3    12.3
 7000000      tuned LQR       yes      10.0     3.34°     22.0/s         9.0    14.1
 ...
 7000004   PPO (seed 0)      FELL       0.3    15.10°     10.8/s         4.0     6.7
 7000004      tuned LQR      FELL       0.3    15.87°     11.8/s         5.1     3.7
```

To run the trained **PPO v2** model itself, download the package from the
[PPO v2 GitHub Release](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/releases/tag/ppo-v2-synthetic-seed2)
and follow its `README.md` (Python and NumPy only).

## 4. The six PPO v2 inputs and the output

Run in `simulation/reaction_wheel_rl` (prints the values straight from the training configuration):

```
.venv/bin/python -c "from rwrl import ReactionWheelBalanceEnv; from rwrl.config import CONFIG_DIR; from rwrl.rl.train import env_config, load_train_config; env = ReactionWheelBalanceEnv(config=env_config(load_train_config(CONFIG_DIR / 'train_ppo_v2.toml'))); print(env.observation_space.shape[0], env.theta_max, env.theta_dot_scale, env.omega_scale, env.dt)"
```

Expected output:

```
6 0.2617993877991494 5.0 419.5804195804196 0.01
```

| # | Input | Unit | Normalised by | Defined in |
|---|---|---|---|---|
| 0 | lean angle (measured) | rad | 0.2618 (15 deg, the lean limit) | [`rwrl/env.py`](../../rwrl/env.py) (`_obs`) |
| 1 | lean angular velocity (measured) | rad/s | 5.0 | same |
| 2 | wheel angular velocity relative to the body (encoder) | rad/s | 419.58 (nominal no-load speed) | same |
| 3-5 | previous-command history: the last three commands, newest first | - | 1 | same; length set by `observation.action_history = 3` in [`configs/train_ppo_v2.toml`](../../configs/train_ppo_v2.toml) |

Each input is clipped to +-5. The **output** is one normalised motor command in [-1, 1]: a signed PWM duty, the
fraction of the supply voltage at the motor terminals. A positive command accelerates the wheel toward positive
wheel speed and pushes the body toward negative lean. PPO v1 has the same layout with two previous commands (5 inputs).

## 5. Where training, evaluation and the frozen results are

| What | File |
|---|---|
| PPO v2 training configuration (environment overrides, PPO hyperparameters, seeds) | [`configs/train_ppo_v2.toml`](../../configs/train_ppo_v2.toml) |
| Training script | [`scripts/train_ppo.py`](../../scripts/train_ppo.py) (see its docstring for the exact v1 and v2 commands) |
| Checkpoint-selection rule and script | [`configs/retrain_v2.toml`](../../configs/retrain_v2.toml), [`scripts/select_checkpoint.py`](../../scripts/select_checkpoint.py) |
| Development comparison | [`scripts/compare_v1_v2.py`](../../scripts/compare_v1_v2.py) |
| Frozen held-out comparison (#80) | [`configs/compare_v80.toml`](../../configs/compare_v80.toml), [`scripts/eval_controllers_v80.py`](../../scripts/eval_controllers_v80.py) |
| Reports | [PPO v2 retraining (#79)](../ppo_retrain_v2.md), [PPO v1 review (#77)](../ppo_performance_review.md) |

Training the five PPO v2 seeds took me about 45 minutes on 8 CPU cores. It writes to `runs/ppo/` (ignored by Git). The
commands are in the docstring of `scripts/train_ppo.py` and in the [#79 report](../ppo_retrain_v2.md). The held-out
comparison was **run once** (2026-11-11) by design. **Do not run `scripts/eval_controllers_v80.py --freeze` or
`--run`** in a fresh checkout: without the archived freeze record they would create a new freeze and a second,
unregistered held-out run. The results and the evidence needed to check them are listed in the
[artifact manifest](ARTIFACT_MANIFEST.md); `--dry-run` only prints the design and simulates nothing.

## Troubleshooting

| Problem | Cause | What to do |
|---|---|---|
| `python3: command not found` | Python missing (or Windows) | Install Python 3.13 from python.org; on Windows use `py` |
| `No module named rwrl` / `No module named rwp` | wrong folder | Run the commands from the folder stated above each block |
| `.venv/bin/python: No such file or directory` | environment not created, or wrong folder | Step 1, in `simulation/reaction_wheel_rl` |
| `pip` cannot find `torch==2.15.0` | Python version or platform without that wheel | The pins were tested with Python 3.13 on macOS (arm64); other platforms may need a matching PyTorch build |
| more than 11 skipped tests | trained PPO v1 runs missing | check that `runs/ppo/main_rewardB/seed_*/best.zip` exists |
| `freeze record ... missing` from `eval_controllers_v80.py` | the archived #80 evidence is not in the branch | expected; do **not** run `--freeze`; see the [artifact manifest](ARTIFACT_MANIFEST.md) |
