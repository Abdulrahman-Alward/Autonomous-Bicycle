# Missing files, missing information, and unverified points

Nothing below was reconstructed or guessed; where a value is unknown it is marked unknown.

## Missing files (not in this package)
| Item | Where it is | Why missing |
|---|---|---|
| All physical CSV logs: `rl_073543.csv`, `rl_073827.csv`, **`rl_073948.csv` (the 30 s run)**, `rl_075025.csv`, `rl_075056.csv`, `rl_075130.csv`, `balance_162437.csv` (PD), and any later runs | Raspberry Pi, `~/Downloads/` | Never copied off the Pi; this workspace has no access to the Pi. Only console lines and two excerpts of `rl_073543.csv` were pasted into the chat (included in `4_evidence/physical`). |
| Logs/results of any run with the auto-trim `p9_rl_run.py` | Pi, if any were made | Not reported. |
| Video of the 30 s run | - | None was shared. |
| Mock IMU/GPIO test files and their output | - | Temporary, not kept (results described in `5_.../STATUS.md`). |
| Raw console output of the simulation trim test and the first sim fine-tune session (before the clipping fix) | - | Overwritten / not saved; numbers quoted from the chat where stated. |
| Mohammad's existing runs (incl. PPO v2 seed 2) | GitHub repo | Deliberately excluded - unchanged and already in the repo. |
| P9 CAD / STL / print files | Separate deliverables (`P9_PRINT_SHOP.zip`, STEP) | Not part of the controller handoff. |

## Missing information
* **Supply current limit** during the demo (5 A was recommended; actual setting not reported).
* Whether R_EN / L_EN were on GPIO5/GPIO6 (pins 29/31) or tied to the driver's VCC during the demo.
* Which motor lead is on M+ (determines `--sign`; current wiring gives sign 1).
* Raspberry Pi OS version, exact Python version and numpy/gpiozero/pyserial versions on the Pi.
* Whether the files on the Pi were byte-identical to the delivered ones (no `sha256sum` from the Pi). The Pi's
  `p9_rl_run.py` has since been replaced by the auto-trim version.
* Room / motor temperature, supply voltage under load, wheel balance state during the runs.
* Any physical measurement of the P9: mass, CoM, inertia, motor constants, friction, delays, IMU noise/bias.
  **All simulator parameters are estimates** (`2_training/TRAINING.md`).

## Unverified / limitations
* Hardware evidence = 6 PPO runs from one session-day (22.2, 22.2, **30.0**, 6.7, 4.7, 3.5 s); 4/6 reached 5 s.
  Only the 30 s run reached the script's time limit; balance beyond 30 s was never attempted successfully.
* The policy outputs saturated (+-1) commands a large share of the time (export parity: 42 % of steps in a simulated rollout
  clip to +-1; hardware log rows often +-1.000; sim validation saturated fraction 0.38) - bang-bang-like behaviour, hard on the motor.
* No wheel-speed observation: wheel wind-up is suspected (one log), not measured.
* The hand-measured zero (88.5-93.1 deg) varies between runs; its effect on run length is suspected, not established.
* One training seed only; robustness across seeds unknown.
* Bit-exact retraining not verified (only the deployed weights are guaranteed: `1_model/`).
* The auto-trim script, the PD gains Kp 25 / Kd 1.8, and the on-robot fine-tuning were never run on hardware.
* Mechanical issues reported after the runs and unresolved: wheel scraping the inside of the cover ring after runs
  (cause not diagnosed: collet slip, wobble or motor-mount softening from heat are candidates); motor heating with PLA mounts.
* The assembly guide doc's wiring table is outdated (shows BNO055 on I2C pins 3/5); `3_deployment/DEPLOYMENT.md` is current.
