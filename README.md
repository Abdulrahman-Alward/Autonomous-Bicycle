# ![Autonomous Self-Balancing Bicycle · Animated schematic of the P9 reaction wheel and tilting arm](docs/images/p9-overview.svg)

<p align="center">
  <a href="https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/tree/feature/p9-fit-integration/simulation/reaction_wheel_rl/p9"><strong>P9 source</strong></a> &nbsp; · &nbsp;
  <a href="#hardware-trials">Hardware trials</a> &nbsp; · &nbsp;
  <a href="#sensor-tests">Sensor tests</a> &nbsp; · &nbsp;
  <a href="#run-the-simulator">Run the simulator</a> &nbsp; · &nbsp;
  <a href="https://github.com/users/Abdulrahman-Alward/projects/2">Project board</a>
</p>

**Can a bicycle stay upright at a standstill?** Our AI491 capstone explores that question with a motor-driven reaction wheel. Changing the wheel’s speed applies an opposing torque to the frame, letting the controller correct a lean without rolling forward.

We’re testing that idea on **P9**, a tabletop rig that isolates sideways lean around a single pivot. The sensor is mounted on P9. [Installation on the bicycle][bike] is still pending.

## How P9 balances

Every **10 milliseconds**, the [Raspberry Pi 4][deployment] runs one control cycle with P9-fit v0.

| Step | What happens |
| --- | --- |
| **1 · Sense** | A BNO055 on the moving arm sends data over UART. The Pi calculates lean from the gravity vector and reads angular velocity from the Z-axis gyroscope. |
| **2 · Decide** | A neural network trained with Proximal Policy Optimization (PPO) uses the lean, angular velocity and three previous commands to choose the next motor command. |
| **3 · Correct** | The Pi sends a PWM signal to a BTS7960 driver. The motor changes the reaction wheel’s speed, applying torque to the arm. |

## Hardware trials

On 10 December 2026, **trial 3 reached the 30-second time limit**. The other five P9-fit v0 trials stopped at the 20° lean cutoff. The team doubled the time limit to 60 seconds for trials 4–6.

![Hardware trials lasted 22.2, 22.2, 30.0, 6.7, 4.7 and 3.5 seconds. In trial 1 the lean fell from −0.83° to −18.90° over the final 40 samples.](docs/images/p9-trials.svg)

**What happened in trial 1?** The marker replays the [last 40 readings][samples] at one-tenth speed. Over those 0.39 seconds, the motor command stayed at its negative limit (`−1.000`) while the arm kept tipping. The controller had no direct measurement of wheel speed.

The [formal test][evaluation] requires **five continuous seconds within ±5°**. The [console records][records] and two excerpts from trial 1 are insufficient to score these development trials.

> [!WARNING]
> The team has paused powered tests pending [safety approval][safety]. See the [hardware checklist][checklist] for the remaining checks.

## Tracking wheel speed in simulation

[P9-fit v1][v1] estimates wheel speed from past motor commands. In the [60-second simulation test][comparison], the selected v1 policy roughly doubled the median time before the arm fell. Hardware validation is pending.

| Policy | Median time | Trials reaching 60 s |
| --- | ---: | ---: |
| P9-fit v0 | 9.5 s | 1.0% |
| P9-fit v1 · seed 11 | **19.1 s** | **21.5%** |

## Sensor tests

Two bench tests checked the data path from the BNO055 to the Pi without driving a motor.

| Test | Result | Evidence |
| --- | --- | --- |
| **U4 · UART logging** | 72,000 reads in 12 minutes at 100 Hz. One retry recovered each of the 2,178 busy replies. Two samples were flagged. | [Wiring and photos][u4] · [Raw logs][u4-logs] |
| **A1 · Live input** | 5,985 of 6,000 frames accepted in 60 seconds. The filter rejected 15 frames. Motor output stayed at zero. | [Test report][a1] · [Raw logs][a1-logs] |

## Run the simulator

Release the arm from **2°** with and without a short motor pulse. The [physics simulator][simulator] uses illustrative parameters. Both examples run without hardware, feedback or PPO.

![Two simulated arms released together. The arm without torque reaches 15° in 0.307 seconds. The arm given a 47 ms pulse reaches it in 0.843 seconds.](docs/images/p9-simulation.svg)

*Replay at ⅛ speed. The dots track lean over time. Each arm stops when it reaches 15°.*

The simulator lives on `feature/p9-fit-integration`. Start in a fresh directory with Git and Python 3.12 or 3.13 installed. On systems that use `python3`, use that command to create the environment.

```bash
git clone --single-branch --branch feature/p9-fit-integration https://github.com/Abdulrahman-Alward/Autonomous-Bicycle.git
cd Autonomous-Bicycle/simulation/reaction_wheel_prototype
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python run_demo.py --scenario P1_fall_no_control
python run_demo.py --scenario P2_pulse_047ms
```

Open the plots and CSV files in `results/` to compare the runs. The pulse brings the arm close to upright, but it tips again. That’s why P9 keeps measuring and correcting its lean.

## Team

- [Abdulrahman-Alward](https://github.com/Abdulrahman-Alward) · Mechanical design, prototype assembly and P9 trials
- [AbdulahAlnofal](https://github.com/AbdulahAlnofal) · Motor control and response testing
- [malhuwaivi-lab](https://github.com/malhuwaivi-lab) · Physics simulation, policy training and evaluation
- [yousefabughale-dev](https://github.com/yousefabughale-dev) · IMU integration, sensor logging and validation

[bike]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/issues/75
[deployment]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/feature/p9-fit-integration/simulation/reaction_wheel_rl/p9/docs/DEPLOYMENT_handoff.md
[samples]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/feature/p9-fit-integration/simulation/reaction_wheel_rl/p9/evidence/physical/rl_073543_EXCERPT_last40_rows.csv
[evaluation]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/issues/67#issuecomment-7660593806
[records]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/feature/p9-fit-integration/simulation/reaction_wheel_rl/p9/evidence/physical/CONSOLE_TRANSCRIPTS.md
[v1]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/feature/p9-fit-integration/simulation/reaction_wheel_rl/p9/docs/P9_CONTINUAL_LEARNING.md
[comparison]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/feature/p9-fit-integration/simulation/reaction_wheel_rl/runs/p9_eval_v1/results.md
[u4]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/data/bno055-uart-u4/BNO055_UART.md
[u4-logs]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/data/bno055-uart-u4/testU4_results.zip
[a1]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/data/bno055-uart-u4/A1_RESULTS.md
[a1-logs]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/data/bno055-uart-u4/live_A1_results.zip
[simulator]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/tree/feature/p9-fit-integration/simulation/reaction_wheel_prototype
[safety]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/issues/89
[checklist]: https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/blob/feature/p9-fit-integration/simulation/reaction_wheel_rl/p9/docs/HARDWARE_CHECKLIST_2026-12-13.md
