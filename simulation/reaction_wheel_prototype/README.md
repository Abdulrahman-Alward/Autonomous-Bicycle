# Reaction-Wheel Prototype: Physics Simulator (Issue #51, Phase 1)

> **New here?** Start with the [PPO v2 quick start](../reaction_wheel_rl/docs/ppo_v2/QUICKSTART.md) and the [START HERE README](../../README.md). Quick look: `python run_demo.py --describe` (parameter table) and `python run_demo.py --scenario P1_fall_no_control`.

A Python physics simulator for the reaction-wheel balancing prototype. It is the physics-only
baseline for the NN2 grey-box model (#51), and the dynamics that the RL environment (#52) will
wrap.

> **Status.** The simulator is verified: it solves its equations correctly (all checks below
> pass). It is **not validated**: nothing has been compared with the physical prototype yet.
>
> - **Every prototype parameter is ILLUSTRATIVE.** No prototype specification has been
>   confirmed (motor, driver, mass properties, bumper angle). Every plot and CSV is labelled
>   as simulation output with illustrative parameters.
> - No residual neural network, no controller and no RL are included in this phase.

## Model

It uses the same Lagrangian as the completed #28 bicycle model (`../reduced_order_lean/`), with
the tyre contact line replaced by the prototype's pivot axis. θ is the body's lean from vertical
about the pivot. φ is the wheel angle relative to the body, and ω = φ̇ (what a motor encoder
measures). The motor rotor turns at N·ω.

    T = ½·J_B·θ̇² + ½·I_w·(θ̇ + ω)² + ½·I_m·(θ̇ + N·ω)²        V = m·g·(h·cos θ + y_c·sin θ)

    [a b; b c]·[θ̈; ω̇] = [G(θ) + Q_θ ; N·τ_m + Q_φ]
    a = J_B + I_w + I_m,   b = I_w + N·I_m,   c = I_w + N²·I_m,   G = m·g·(h·sin θ − y_c·cos θ)

What is new compared with #28 (all of it is zero or disabled in the #28 regression set):

| Term | Model | Notes |
|---|---|---|
| Wheel/motor friction | Q_φ = −b_w·ω − τ_c·tanh(ω/ε) | Internal (acts between wheel and body), so it conserves angular momentum. tanh smooths Coulomb friction. ε is a numerical choice. |
| Pivot friction | Q_θ = −b_p·θ̇ | External |
| DC motor | i = (v − K_t·N·ω)/R, τ_m = K_t·i | Inductance neglected. The driver gives v ∈ [−V_s, V_s] and \|i\| ≤ I_max |
| Gear ratio N | configurable | Default 1 (direct drive, unconfirmed) |
| Clamped-body option | θ̈ = 0, ω̇ = Q/c | For bench spin-up and spin-down tests |

**Motor command modes.** Both are kept until the motor and driver are confirmed (#52 open question).

- `torque`: the command is the motor torque in N·m. This is an ideal current-controlled driver,
  clipped to the achievable range.
- `voltage`: the command is the PWM duty d ∈ [−1, 1], giving voltage d·V_s, with the current
  limited to I_max. At d = 0 the driver keeps driving, i.e. it **brakes**. Coasting with the
  bridge off is not modelled.

**Wheel speed is never clamped.** The speed limit comes from back-EMF: the available torque falls
to zero at the no-load speed V_s/K_t. If the wheel is faster than that, the motor brakes whatever
the command (H-bridge diodes), and the flag `beyond_limit` reports it. Tests M4 and M5 check this,
including momentum conservation while braking.

**Not modelled:** a second lean axis, bumper impact (runs stop at the lean limit), motor
inductance and heating, coupler/belt compliance, supply sag, sensor noise and delay (those belong
in the #52 environment), and stiction.

## Parameters

| File | Role | Use |
|---|---|---|
| `params/illustrative_v0.toml` | `prototype-illustrative` | Placeholder small rig: 0.8 kg, CoM 10 cm above the pivot, 12 V DC motor with direct drive. **Not prototype data.** |
| `params/bicycle_v25.toml` | `regression-only` | #28 bicycle values, **only** for checking against the #28 model. `run_demo.py` refuses to use it. |

Every entry has `value`, `unit`, `status` and `source`. The loader rejects a missing status, a
wrong unit, or a `prototype` role while any value is still `illustrative`.

Status tags: `measured`, `datasheet`, `CAD`, `calc`, `model`, `regression`, `illustrative`.

To list every value with its status and what is needed to replace it:

    .venv/bin/python run_demo.py --describe

To add real prototype data, copy the illustrative file to, e.g., `params/prototype_v1.toml`.
Replace values as they are confirmed and change each status to `CAD`, `datasheet` or
`measured`. Set `role = "prototype"` only when no `illustrative` value remains.

## Setup and running

```bash
cd simulation/reaction_wheel_prototype
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest                    # full verification suite + results table
.venv/bin/python run_demo.py                  # all scenarios -> results/*.png and *.csv
.venv/bin/python run_demo.py --show           # also open the figures in windows
.venv/bin/python run_demo.py --scenario P4_spinup_clamped --show
open results/P2_pulse_047ms.png               # macOS: view one saved figure
```

Each figure shows four panels:
- lean angle, with the lean limit
- wheel speed in rad/s and rpm
- motor torque: applied vs commanded, with the achievable range shaded and saturation in red
- current, with the PWM duty in voltage mode

## Open-loop scenarios (`run_demo.py`, no controller)

| Scenario | What it shows |
|---|---|
| `P1_fall_no_control` | Released at 2° with zero torque; falls to the 15° limit in 0.31 s |
| `P2_pulse_020ms` / `_047ms` / `_100ms` | A fixed full-torque pulse from 2° that is too short, nearly right (hovers about 0.5 s), or too long (falls the other way). A fixed command cannot balance |
| `P3_hold_torque` | A constant torque that balances 2° at t = 0 still falls after 1.1 s, because the equilibrium is unstable and friction grows with wheel speed |
| `P4_spinup_clamped` | Clamped body, duty 1: current-limited acceleration, then back-EMF approach to the no-load speed, then duty 0 braking at the current limit |

## Verification (`tests/`, 44 tests; numeric results printed as a table after the run)

| ID | Check | Reference | Tolerance |
|---|---|---|---|
| P0 | Status, source and unit on every parameter; role rules; mass matrix positive definite; bicycle set reproduces `params_v25.m` | link table, schematic quotes | exact / schematic rounding |
| M1–M4 | Torque never outside the achievable range (both modes, ±1.5× no-load speed); DC motor relations; braking above no-load speed | motor equations | 1e-15 N·m |
| T1 | Unforced fall times 2→5/10/20/30° and the small-angle cosh solution | exact energy integral | 1e-6 s; 0.1 % |
| T2 | Torque step from upright: θ̈(0) = −k2·τ, its sign, and the small-angle response | closed form | 1e-9 rel.; 1e-4 rel. |
| T3 | Gravity off: a·θ̇ + b·ω stays 0, both modes, **with** wheel friction | angular momentum | 1e-8 rel. |
| T4 | Two-phase spin-up (current limit, then back-EMF), free and clamped body, both modes; never exceeds the no-load speed or I_max | analytic | 1e-4 rad/s (as #28) |
| T5 | Energy conserved, unforced, y_c ≠ 0, no friction | conservation of energy | 1e-8 of m·g·h |
| T6 | ΔE = motor work + friction work, friction and motor on, both modes | work–energy | 1e-8 of m·g·h |
| M5 | Wheel started 30 % above the no-load speed: braked by back-EMF, not clamped; momentum conserved | angular momentum | 1e-8 rel. |
| T7 | Lean-limit event stops exactly at θ_max | event | 1e-10 rad |
| T8a | Fixed-step RK4 (`StepSimulator`, 10 ms / 1 ms substeps) vs reference, random commands that saturate, both modes | DOP853, rtol 1e-12 | 1e-6 of signal range |
| T8b | Observed RK4 convergence order | theory: 4 | ±0.3 |
| T8c | Control periods 2, 5, 10, 20 ms | reference | 1e-6 of range |
| T8d/e | Too-long substep is refused; step reports saturation and termination | — | — |
| T9 | Analytic linearisation = finite-difference Jacobian; poles ±λ, 0 | — | 1e-6 rel.; 1e-9 |
| T10 | With the #28 bicycle set: all six Simulink scenarios D1–D4 (reads `visualization/data/simulink/`, read-only) | validated #28 Simulink output | end time 1e-6 s; θ, ω 5e-5 |
| D1/D2 | Demo outputs carry the simulation/illustrative labels; regression set refused | — | — |

T10 shows that the generalised code reduces exactly to the validated #28 model: the lean angle
agrees within 4.3e-7°. T8 shows that the fixed-step integrator #52 will use is accurate: errors
are below 3e-7 of the signal range, and convergence is fourth order.

## Interface for the Gymnasium environment (#52)

```python
import rwp
p = rwp.load("illustrative_v0.toml")
sim = rwp.StepSimulator(p, mode="voltage", dt=0.01)     # 1 ms RK4 substeps, zero-order hold
x = [0.02, 0.0, 0.0, 0.0]                                # theta, theta_dot, phi, omega
x, info = sim.step(x, u)                                 # info: tau_m, current, saturated, beyond_limit, terminated
A, B = rwp.linearize(p, "torque", include_coulomb=False)  # for the LQR baseline
```

`step()` is a pure function of state and command. Noise, delay, reward and parameter
randomisation (`p.with_(m=...)`) belong in the environment. `StepSimulator` refuses a substep
that is too long for the fastest linearised mode.

## Limitations

- **Parameters.** Every prototype value is illustrative. Results describe a plausible rig, not
  ours.
- **Verified, not validated.** The checks show that the equations are solved correctly. They do
  not show that the equations match the prototype. That needs the measurements listed below.
- **Friction** is deliberately simple (viscous plus smoothed Coulomb; no stiction). What it misses
  is what the NN2 residual network is meant to learn later.
- **Motor** is a steady-state DC model: no inductance, heating or supply sag. The voltage mode
  assumes the driver brakes at duty 0.

## Measurements needed from the prototype

| Quantity | Test |
|---|---|
| m, h, y_c | scale; balance point on a knife edge |
| J_pivot | small-oscillation period hanging from the pivot (wheel locked) |
| I_w, I_m | CAD (#30/#44); motor datasheet |
| K_t, R | datasheet; or stall current and no-load speed at a known voltage |
| b_w, τ_c | wheel spin-down with the body clamped (P4 setting) |
| b_p | free-swing decay with the wheel locked |
| θ_max | bumper geometry (#37) |
