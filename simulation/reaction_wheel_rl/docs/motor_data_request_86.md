# Motor data request (#86)

I need bench measurements of the reaction-wheel motor to calibrate the physics simulator (#65). This is a request
for data from the motor tests in #62. It does not change anyone's tasks. Everything below can already be loaded
and checked with the tools on this branch. Until real files arrive, the simulator keeps its illustrative values.

**Safety first.** Please do these runs only under the team's approved bench procedure: body clamped, wheel
guarded, emergency stop working (#60/#61, #89). Use steps, slow ramps, single reversals and spin-downs only. Never
use rapidly alternating commands. Skip any run that is not safe on your setup and tell me. I don't need full duty.
Use levels you are comfortable with.

## 1. Motor and driver information

| What | Why I need it | Unit |
|---|---|---|
| Motor model and datasheet (link or PDF) | torque constant `K_t`, resistance `R`, rotor inertia `I_m`, no-load speed | N m/A, ohm, kg m^2, rpm |
| Drive arrangement (direct drive or gear ratio) | `N` | - |
| Supply voltage under load | `V_s` | V |
| Driver model, PWM frequency, current limit | `I_max`, driver behaviour | Hz, A |
| What the driver does at zero command | brake or coast | - |
| Command interface: range, scaling to duty, update rate, behaviour on timeout | command conversion | duty or PWM counts and full scale, Hz |
| Encoder: counts per revolution, where it is mounted, how speed is computed | wheel-speed conversion | counts/rev |
| Flywheel mass and dimensions, or its CAD inertia | `I_w` | kg, m, kg m^2 |

## 2. Bench runs

At least **10 runs** in total, covering **both directions**, with the body clamped. Hold each step for at least 2 s
so that the wheel speed settles.

| Runs | Command | What I get from it |
|---|---|---|
| 2 or more forward step runs | 0, then a few increasing levels, then 0 | steady speed against command, response time, deadband |
| 2 or more backward step runs | the same with negative commands | the same for the other direction |
| 2 slow ramps | 0 to your highest safe level and back to 0, over at least 8 s (one forward, one backward) | deadband and the speed curve |
| 2 single reversals, if your procedure allows it | one level held 3 s, then the opposite level held 3 s, then 0 | direction change |
| 2 spin-downs | spin the wheel up, then remove motor power and let it coast | wheel friction (`b_w`, `tau_c`) |

## 3. What to log

- **Rate:** 100 Hz or faster.
- **Clock:** one monotonic clock for every column, for example the microcontroller's `micros()`. No wall-clock time.
- **Columns:**

| Column | Required | Meaning | Accepted units |
|---|---|---|---|
| `t` | yes | timestamp | `t_s`, `t_ms`, `t_us` |
| `seq` | no | sample counter (shows missing samples) | `seq` |
| `cmd` | yes | signed motor command as sent to the driver | `cmd_duty` (-1 to 1), or `cmd_pwm` with `pwm_full_scale` in the metadata |
| `omega` | yes | signed wheel speed relative to the body | `omega_rad_s`, `omega_rpm`, or `omega_counts` (counts per sample) with `encoder_cpr` in the metadata |
| `i` | recommended | motor current | `i_A`, `i_mA` |
| `v` | recommended | supply voltage at the driver | `v_V` |

- **Sign convention:** a positive command is the one the controller calls positive. Wheel speed is positive in the
  direction a positive command spins the wheel. Write down which way that is, seen from behind the prototype
  (`positive_direction`, for example "clockwise"). The check flags any run where a positive command gives a negative
  wheel speed.

## 4. File format

One CSV file per run, with its unit in each column name, plus a metadata file named `<file>.meta.json`. Blank
templates are in [`templates/`](templates/) (`motor_run_TEMPLATE.csv` and `motor_run_TEMPLATE.csv.meta.json`). An
example first line:

```
t_s,seq,cmd_duty,omega_rad_s,i_A,v_V
```

| Metadata key | What to write |
|---|---|
| `run_id` | a unique name, for example `step_fwd_1` |
| `test_type` | `step`, `ramp`, `reversal`, `hold` or `spin_down` |
| `body_clamped` | `true` |
| `supply_V`, `driver`, `motor` | supply voltage, driver and motor models |
| `driver_zero_duty` | `brake` or `coast` |
| `sample_rate_hz` | the logging rate |
| `source`, `date`, `clock` | who recorded it and how, the date, which clock |
| `positive_direction` | wheel direction for a positive command, seen from behind |
| `synthetic` | `false` |
| `pwm_full_scale` / `encoder_cpr` | only if you log `cmd_pwm` or `omega_counts` |

The full definition is in [`data_contracts_v0.md`](data_contracts_v0.md) (`motor_run`).

## 5. Delay trials (#87)

The loop delay and motor response time come from at least 20 timing trials in the `timing_trials` format: when the
sensor sampled, when the command was sent and, if possible, when the driver output or the motor current first
responded (`t_response`). If you can log the command time and the first current response on your bench, that
covers the motor part.

## 6. How I check the files

Run in `simulation/reaction_wheel_rl`:

```
.venv/bin/python scripts/hwprep.py motor-data motor_runs/*.csv
```

It lists every run (rate, duration, directions) and whether the #86 criteria are met: at least 10 valid runs, both
directions, 100 Hz or faster, consistent signs, body clamped and real data. I will send you the result and ask for
any missing runs.
