# P9-fit v0 - hardware deployment

## Files
| Folder | File | sha256 (first 16) | Notes |
|---|---|---|---|
| `demo_exact_30s_run/` | `p9_rl_run.py` | a649b131fe4f5520 | **The run script of the 30 s run.** Pre-trim version: measures the zero at start, no auto-trim. |
| `demo_exact_30s_run/` | `p9_balance.py` | 55959e39aa49d024 | IMU (BNO055 UART) + motor (BTS7960) code imported by p9_rl_run.py; also the PD baseline. |
| `demo_exact_30s_run/` | `p9_fit_actor.npz` | 91a4c19bdb4b06c5 | = `1_model/p9_fit_actor.npz` |
| `later_version_autotrim_NOT_used_in_demo/` | `p9_rl_run.py` | 3d0c5290a4803c04 | Adds `--trim` (default 1.0) and `--zero`. Written after the 30 s run; tested in simulation and against a fake IMU only. **No hardware result reported.** |
| `support_scripts/` | `motor_only_test.py`, `motor_test.py` | | Motor checks without the IMU (used while debugging the first, faulty driver). |
| `original_delivery/` | `P9_PPO_fit.zip` | | The exact zip the Pi files were downloaded from (2026-12-09 20:09). |

These are the files as sent to the Pi. Whether the copies on the Pi are byte-identical was **not checked from the Pi**.
The Pi's `p9_rl_run.py` was later replaced by the auto-trim version (operator: `grep -c trim` -> 10), so the demo
version now exists only in this package. Check with `sha256sum` on the Pi before relying on it.

`p9_rl_run.py` runs entirely on the Pi with numpy (no torch, no PC); `p9_balance.py` needs `python3-serial` and
`gpiozero` (Raspberry Pi OS). Pi OS was a Python 3.13 image (traceback format); exact OS version not recorded.

## Wiring (as last confirmed in the chat)
BNO055 (UART mode, `/dev/serial0` = ttyS0, 115200 baud):
| BNO055 | Pi pin |
|---|---|
| VIN | 1 (3.3 V) |
| PS1 | 1 (same pin as VIN - selects UART mode; sampled at power-up) |
| GND | 9 |
| SCL | 8 (GPIO14, TXD) |
| SDA | 10 (GPIO15, RXD) |
Serial console disabled, hardware serial enabled (`raspi-config` -> Interface -> Serial Port: login shell No, hardware Yes).
Mounting: on the moving arm (never the wheel), board upright so gravity lies in its x-y plane; lean = atan2(gx, gy)
from the gravity vector (Euler angles gimbal-lock in this orientation). Gyro axis z, sign + (gyrocheck correlation +0.97).

BTS7960 / IBT-2 (HW-039), replacement unit (the first driver had a dead half-bridge):
| Driver | Pi pin |
|---|---|
| VCC | 2 (5 V) |
| GND | 6 |
| R_EN | 29 (GPIO5) |
| L_EN | 31 (GPIO6) |
| RPWM | 32 (GPIO12), positive duty |
| LPWM | 33 (GPIO13), negative duty |
| B+ / B- | 12 V bench supply |
| M+ / M- | motor |
Both enables must be HIGH (the script drives both). Unconfirmed: whether R_EN/L_EN were on pins 29/31 or tied to driver
VCC during the demo (both work with the script); which motor lead is on M+ (swapping them flips `--sign`).
Supply: 12 V. Recommended current limit 5 A; **the limit actually set during the demo was not reported.**

## Exact demo run (2026-12-10, log `rl_073948.csv`)
```bash
python3 p9_rl_run.py run --sign 1 --gyro z+
```
Effective settings (defaults of the demo script): max_duty 1.0, cutoff 20 deg, run limit 30 s, model
`p9_fit_actor.npz`, 100 Hz, rate from gyro z+. Zero measured by hand-hold at start: 90.32 deg. Ended by the time limit at 30.0 s.
Setup values were found with `python3 p9_rl_run.py gyrocheck` (-> z+) and `python3 p9_balance.py pulse` (-> sign 1).

## Checklist for a new session
1. `python3 p9_balance.py watch` - lean changes smoothly when tilted (motor off).
2. `python3 p9_rl_run.py gyrocheck` - must still give z+.
3. `python3 p9_balance.py pulse` - must still give MOTOR_SIGN = 1 (re-check after any rewiring).
4. Supply 12 V with current limit, hand ready, then the demo command. Ctrl+C or > 20 deg = motor off.
Hold the arm where it feels lightest when pressing Enter. The hand-measured zero varied from 88.5 to 93.1 deg between
runs, and run length does not follow it cleanly (88.8 deg -> 22 s twice, 90.3 deg -> 30 s, 90.4 deg -> 4.7 s,
93.1 deg -> 3.5 s; see `4_evidence`), so the zero is a suspected factor, not an established cause.

PD fallback (never run on hardware with these gains; sim: 91 % reach 5 s):
`python3 p9_balance.py run --sign 1 --gyro z+ --kp 25 --kd 1.8 --max-duty 1`
