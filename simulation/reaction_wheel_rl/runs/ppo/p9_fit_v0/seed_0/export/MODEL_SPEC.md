# P9-fit v0 - model specification

| File | What it is |
|---|---|
| `best.zip` | Stable-Baselines3 PPO checkpoint selected by highest mean validation return (at 1,500,000 steps). **This is the deployed policy.** |
| `final.zip` | Last checkpoint (1,507,328 steps). Not deployed. |
| `checkpoints/step_*.zip` | Every 250,000 steps. |
| `p9_fit_actor.npz` | Deterministic actor exported from `best.zip` by `scripts/export_policy.py`. Byte-identical to the file run on the Pi. |
| `actor.json` | Export metadata, scales and parity results (max abs diff vs SB3 `predict` 4.2e-7). |
| `test_vectors.json` | Observation -> action pairs for checking any re-implementation. |
| `policy_weights.h` | Same actor as a C header (not used on the P9). |

## Network
* Actor: 5 -> 64 -> 64 -> 1, tanh hidden activations, linear output, then clip to [-1, 1] (deterministic mean).
  4,609 parameters. Training-time policy is Gaussian with a state-independent log std (learned value about -1.89,
  std about 0.15); deployment uses the mean only.
* Critic (in `best.zip` only): 5 -> 64 -> 64 -> 1 tanh, separate network.
* NumPy arrays in `p9_fit_actor.npz`: `W0 (64x5)`, `b0`, `W1 (64x64)`, `b1`, `out_W (1x64)`, `out_b`,
  `activations = [tanh, tanh]`, `low = [-1]`, `high = [1]`.
  Forward: `x -> tanh(W0 x + b0) -> tanh(W1 h + b1) -> out_W h + out_b -> clip(-1, 1)`.

## Observation (5 values, float32, each clipped to +-5) - no observation normaliser (no VecNormalize)
| # | Value | Scale | Hardware source |
|---|---|---|---|
| 0 | theta / 0.349066 | theta_max = 20 deg | lean from BNO055 gravity vector `atan2(gx, gy)` minus the zero (rad) |
| 1 | theta_dot / 5.0 | rad/s | BNO055 gyro z axis, sign + (`--gyro z+`), 1/16 deg/s per LSB -> rad/s |
| 2 | u(k-1) | - | last command actually sent (after the duty limit) |
| 3 | u(k-2) | - | |
| 4 | u(k-3) | - | |

Sign convention: positive theta is the lean side that needs a positive command; a positive command accelerates the
wheel in its positive direction and pushes the arm toward negative theta. On the P9 this holds with `--sign 1`
(motor pulse test: +30 % duty for 0.3 s moved the arm -35.7 deg).

## Action
One value u in [-1, 1] = PWM duty of the 12 V supply (simulator voltage mode: motor voltage = u x V_s).
On the Pi: `duty = sign x clip(u, -max_duty, +max_duty)`; max_duty 1.0 in the demo. Positive duty -> RPWM (GPIO12),
negative -> LPWM (GPIO13).

## Timing
100 Hz control period (0.01 s). Trained with a random command delay of 1-3 steps, actuator lag up to 5 ms,
IMU lag up to 20 ms, gyro lag up to 5 ms. Measured loop time on the Pi: about 3-9 ms per step (log excerpts).
