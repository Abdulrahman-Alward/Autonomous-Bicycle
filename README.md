# Autonomous Bicycle: Hardware Preparation (IMU, Data Contract, Motor-Off Pipeline)

Branch `feature/hardware-prep`: software that prepares the PPO v2 controller for the prototype. It contains:
- BNO055 bench diagnostics;
- the offline UART-to-PPO input pipeline;
- the IMU-to-controller data contract;
- tools for the motor, timing and calibration measurements still to come.

> **Software and bench work only.** No motor has been driven, and nothing here can drive one: the command gate
> refuses to enable a motor. The pipeline has been tested offline (mocks and a bench recording). Only its IMU input
> path has run live: one motor-disabled Mode A run on the Raspberry Pi (A1, 2026-11-18). PPO has never run live
> (Mode B), and nothing has run on the bicycle. All limits are proposals for the team's safety review.

## Quick links

| Need | Link |
|---|---|
| Readiness and tools | [Readiness overview](simulation/reaction_wheel_rl/docs/sprint3_readiness.md) |
| UART pipeline and safety review | [UART link](simulation/reaction_wheel_rl/docs/uart_link.md) |
| Live motor-disabled runner | [Operator checklist](simulation/reaction_wheel_rl/docs/live_motor_off.md) |
| Mode B evidence check (offline, read-only) | [Mode B evidence analyzer](simulation/reaction_wheel_rl/docs/mode_b_evidence.md) |
| Data formats | [Data contracts](simulation/reaction_wheel_rl/docs/data_contracts_v0.md) |
| Lean mapping and validator | [BNO055 adapter](simulation/reaction_wheel_rl/docs/bno055_adapter.md) |
| Bench tests | [Test U4 guide](simulation/reaction_wheel_rl/pi_tools/BNO055_TEST_U4.md), [result summaries](simulation/reaction_wheel_rl/pi_tools/test_results/) |
| Motor data and calibration | [Motor data request](simulation/reaction_wheel_rl/docs/motor_data_request_86.md), [simulator calibration](simulation/reaction_wheel_rl/docs/simulator_calibration_65.md) |
| Safety plan | [Safety plan](simulation/reaction_wheel_rl/docs/hardware_safety_test_plan.md) |
| PPO v2 controller | [`feature/ppo-v2-development`](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/tree/feature/ppo-v2-development) |

## Key results

### BNO055 over UART (bench Test U4)

Raspberry Pi 4, `/dev/serial0` at 115200 baud, 10 min still plus 2 min of hand tilt:
- 72,000 of 72,000 samples on the 100 Hz schedule, with 0 final read failures.
- 2,178 "sensor busy" replies (3 %), each recovered by one logged retry. Longest gap 17.6 ms.
- The kernel reported 0 serial overruns. This does not prove that no bytes were lost, and it does not rule out other
  transmission or data-integrity errors: the mini UART cannot detect frame or parity errors, for example.
- Read time typically 2.2 ms, at most 7.9 ms.
- The sensor updates at about 99.3 Hz, so about 0.7 % of reads repeat the previous frame.
- [Assessed](https://github.com/Abdulrahman-Alward/Autonomous-Bicycle/issues/81#issuecomment-6952412016) as a
  conditional pass for bench acquisition.

The earlier I2C tests (A, B) failed their startup checks, which is why the work moved to UART.

### Offline UART-to-PPO v2 pipeline

`hwprep/uart_link.py`, `uart-replay` command:
- **Path:** raw frame → lean and lean rate → freshness and plausibility checks → the six PPO v2 inputs → the frozen
  v2 seed 2 → command gate.
- **Replay of U4:** 71,922 controller calls, every command within the 0.3 limit, 0 actuated.
- **Without a wheel-speed source** the controller is never called.

### Two-layer IMU data contract

Agreed with the IMU owner in #71 (2026-11-18). The live Mode A run A1 wrote all three files in this format, and they
pass the format check.
- **`imu_frame` v1:** what the Pi delivers. This is the U4 format: raw bytes, timestamps, retries.
- **`imu_stream` v1:** what the controller uses: lean, lean rate, freshness, quality flags and wheel-speed
  availability. Older v0 files stay valid.
- **Code and tests:** `hwprep/contracts.py`, the writer in `hwprep/uart_link.py`, `uart-replay --out`, and
  `tests/test_hwprep_contract_71.py`.

### Measurement tools

Tools for IMU checks, motor-off commands, correction direction, motor data, timing, calibration and balancing
analysis. They are tested on synthetic data and listed in the
[readiness overview](simulation/reaction_wheel_rl/docs/sprint3_readiness.md).

## Current Status & Limitations

### Completed offline

- Bench diagnostics and the Test A-U4 analysis.
- The UART-to-PPO pipeline.
- The data contract.
- All measurement tools, with tests.

### Needs the physical prototype

- A live Mode B run, with PPO in the loop and the motor disconnected. (The IMU input path ran live in Mode A, run
  A1.)
- The mounted IMU: its bicycle-frame lean axis, sign, upright zero and correction direction. The current mapping
  comes from a breadboard.
- Wheel-speed sensing. No encoder is connected, so PPO v2 cannot run yet.
- End-to-end timing.
- Any powered operation.

### Safety restrictions

Details are in [UART link](simulation/reaction_wheel_rl/docs/uart_link.md).

- **Fail-closed.** The motor is always disabled. Any rejected sample latches the command to 0 until a person
  resets it. In the live runner, mid-run resets are disabled (#89): a latch stays until the run ends, and it is
  shown on the terminal at once.
- **Unresolved: false stale latches at rest.** On a perfectly still sensor, chance repeats trip the stale rule
  (22 times in 10 min in the U4 replay, never during motion). The rule is kept, not relaxed.
- **Bit-pattern flag.** It gave 2 false flags during motion in U4. An identical re-read clears the flag, but that
  is extra evidence, not proof, and the re-read has not been run on hardware.
- **Provisional limits.** The 20 ms freshness limit and all other limits await the team's safety review.

Current tasks, dependencies and blockers are tracked on the
[project board](https://github.com/users/Abdulrahman-Alward/projects/2).

## Setup and tests

Python 3.13. In `simulation/reaction_wheel_rl`:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python scripts/hwprep.py --help          # all tools
```

On a fresh clone, `pytest` ends with `425 passed, 33 skipped`. The skipped tests need the trained models or the
raw bench recordings, which are not in git.

The Pi scripts in `pi_tools/` run on the Raspberry Pi. They need `pyserial`; see the test guides.

## Project structure

```
simulation/reaction_wheel_rl/
  hwprep/            contracts, IMU checks, BNO055 adapter, UART link, command gate, calibration, timing, export
  pi_tools/          Raspberry Pi bench scripts, test guides, test_results/ (summaries only)
  scripts/hwprep.py  command-line tools
  configs/           hwprep_v0.toml (proposed limits), parameter and calibration templates
  docs/              readiness overview, UART link, data contracts, adapter, calibration and motor-data notes
  tests/             test_hwprep_*.py, test_bno055_*.py
```

The branch also contains the PPO v2 baseline code it was built on. The newer PPO v2 experiments are on
`feature/ppo-v2-development`.

Not in git: the raw bench recordings (CSV, kept local until publication is agreed with the teammate who recorded
them) and the trained models (in the PPO v2 Releases).
