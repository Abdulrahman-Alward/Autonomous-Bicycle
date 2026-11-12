# Reaction-Wheel Balancing: RL Environment and Classical Baselines (Issue #52, NN3 Phase 1)

> **New here?** Start with the [PPO v2 quick start](docs/ppo_v2/QUICKSTART.md) and the [START HERE README](../../README.md). Quick demo without training: `.venv/bin/python scripts/demo_nn3.py` (trained PPO v1 policy vs tuned LQR).

This folder contains:
- a Gymnasium environment for balancing the reaction-wheel prototype, built on the #51 physics simulator
  (`../reaction_wheel_prototype`, package `rwp`, used read-only)
- classical LQR and PD baselines
- a fixed-seed evaluation suite that Phase 2 RL policies will go through unchanged

> **Status.**
> - This README documents the environment, the classical baselines and the PPO v1 experiments (#52). PPO v2
>   (#78-#80) is described in [docs/ppo_retrain_v2.md](docs/ppo_retrain_v2.md) and the [PPO v2 guides](docs/ppo_v2/).
> - **Every physical parameter and every sensor, actuator and timing setting is ILLUSTRATIVE.** That covers
>   the 100 Hz rate, the 10 ms delay, IMU noise and bias, the encoder, the deadband and the motor. All results
>   are simulation results that compare controllers; they are not predictions for the prototype. Every
>   figure and report carries this label.

## Environment (`rwrl/env.py`, id `rwrl/ReactionWheelBalance-v0`)

| Element | Design (defaults in `configs/env_default.toml`) |
|---|---|
| Dynamics | `rwp.StepSimulator`: RK4 integration with 1 ms substeps, command held constant over each 10 ms step; physics unchanged from #51 |
| Mode | `voltage` (PWM duty, default) or `torque` |
| Action | `Box(-1, 1, (1,))`: duty, or torque / τ_max (nominal). Clipped, then delayed, then deadband, then optional lag. The motor's current and back-EMF limits are applied by `rwp` |
| Observation | `[θ_m/θ_max, θ̇_m/5, ω_m/ω_nl, a_{k−1}, a_{k−2}]`, float32, clipped to ±5. These are **measured** values: IMU noise (0.2°) and a per-episode bias (±1°), gyro noise and bias, and wheel speed from a 1000-CPR encoder (count difference). ω is dropped when `wheel_speed_sensor = false`. Scales come from the nominal set |
| Delay | FIFO of `delay_steps` (1 = 10 ms); per-episode range up to `delay_steps_max`. The action history in the observation covers the delay, so the problem stays Markov |
| Randomisation | Per episode: m, h, extra inertia, I_w, K_t, R ±20%; V_s ±10%; friction ×0–2; CoM offset ±2 mm; deadband 0–5%; initial lean ±5°; one push (≤ 6 mN·m·s) with probability 0.5 |
| Reward | Every surviving step earns `0.5 + 0.5·exp(−cost)`; the step that falls earns 0. The cost penalises lean, lean rate, wheel speed, action and action change |
| Termination | `terminated`: true \|θ\| ≥ θ_max (15°, bumpers). `truncated`: 500 steps (5 s) |
| Seeding | `reset(seed)` derives three independent streams (parameters, sensor noise, other draws). Noise uses a fixed number of draws per step, so **the noise sequence never depends on the actions**: different controllers see identical noise for the same seed |
| `reset(options=...)` | Overrides any draw: `theta0`, `theta_dot0`, `omega0`, `params`, `param_overrides`, `theta_bias`, `gyro_bias`, `delay`, `deadband`, `lag_tau`, `push=(t, J)`, `episode_steps` |

**Reward safeguards** (tested in `tests/test_disturbance_reward.py`):
- Surviving always beats falling: every surviving step earns ≥ 0.5 and termination earns 0.
- The wheel-speed term makes spinning the wheel up costly.
- The action-change term discourages chattering.
- The reward uses the true state. That is fine in simulation because the reward is never an input to the
  controller.

**Disturbances.**
- A push is an exact instantaneous impulse: Δθ̇ = c·J/det and Δω = −b·J/det, so momentum rises by exactly J.
- Constant disturbance torques come from the CoM offset y_c.
- `rwp` needs no changes for either.

## Baselines (`rwrl/controllers/`)

All controllers implement `act(obs)` and are built from **design information only**: the nominal
parameters, dt, the nominal delay and the observation layout. They never receive the true state, the
sampled parameters, biases or pushes. A test enforces this, and RL policies will use the same interface.

- **LQR.** Discrete LQR on the nominal linearisation (voltage mode, Coulomb friction left out), augmented
  with the previous action to compensate for the one-step delay, and clipped to ±1. There are two weight sets:
  - `lqr_default`, the weights from the planning study
  - `lqr_tuned`, chosen by `scripts/tune_lqr.py` on **training seeds 0–19** by mean episode return (the same
    objective RL will optimise). The chosen weights, q_θ = 3°, q_θ̇ = 2 rad/s, q_ω = 50 rad/s, are stored in
    `configs/lqr_tuned.toml`. Evaluation seeds are ≥ 1,000,000 and are never used for tuning or training.
- **PD.** The LQR's θ and θ̇ gains only, with no wheel-speed feedback and no delay compensation. It shows why
  wheel-speed feedback is needed.

## Recoverable-lean analysis (`rwrl/feasibility.py`, `scripts/feasibility.py`)

The earlier figure of 6.26° is **one illustrative number under stated assumptions**: linearised gravity,
no friction, no delay, full torque available immediately, and perfect knowledge of the state. It is not a
universal limit. Three references are computed and swept:

| Swept variable | Ideal bang-bang reference | LQR (clean sensors) |
|---|---|---|
| Driver current limit ×0.5 / ×1.0 / ×1.5 | 2.73° / 5.59° / 8.47° | 2.72° / 5.58° / 8.45° |
| Initial fall rate −0.3 / 0 / +0.3 rad/s | 7.52° / 5.59° / 3.67° | 7.50° / 5.58° / 3.65° |
| Delay 0 / 1 / 2 / 3 steps | 6.11° / 5.59° / 5.12° / 4.69° | 6.10° / 5.58° / 5.08° / 4.57° |

The recoverable lean scales roughly linearly with the motor's current limit. It falls by about 0.5° per
10 ms of delay and by about 0.65° per 0.1 rad/s of initial fall rate.

**With clean measurements, the saturated LQR reaches the ideal bang-bang reference to within 0.05°** (0.12°
at a 3-step delay). An RL policy therefore cannot recover from larger leans on this model. Any gain has to
come from robustness to noise, bias, delay and parameter error.

The evaluation also checks every failed episode against the bang-bang reference for that episode's own
parameters, and reports whether the failure was **beyond the ideal bound** (no controller could recover) or
**controller-limited** (the only kind RL could fix).

## Evaluation suite (`rwrl/scenarios.py`, fixed seeds ≥ 1,000,000)

| ID | Scenario |
|---|---|
| E1 | Initial lean 0.5–6°, clean sensors |
| E2 | Sensor noise, random IMU bias, encoder (90 episodes) |
| E3 | IMU bias −3…+3°, 30 s |
| E4 | Actual delay 0–3 steps (controllers designed for 1) |
| E5 | Current limit ×0.5–1.5 from 4° (motor saturation) |
| E6 | Full parameter randomisation, 200 held-out samples |
| E7 | Out of distribution: ±35%, 2-step delay, 2× noise, ±2° bias, 10% deadband |
| E8 | Pushes 0–12 mN·m·s from upright |
| E9 | 30 s with full randomisation and pushes: wheel-speed drift and energy |

**Metrics:**
- success rate with a 95% Wilson interval
- settling time (true lean within 1°)
- RMS lean
- peak and final wheel speed
- effort
- action total variation (smoothness)
- fraction of time saturated
- electrical and copper energy
- return
- failure classification

## Running

```bash
cd simulation/reaction_wheel_rl
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest                            # 113 tests
.venv/bin/python scripts/feasibility.py               # -> results/feasibility/report.md + 3 plots
.venv/bin/python scripts/tune_lqr.py                  # re-tune LQR on training seeds (-> configs/lqr_tuned.toml)
.venv/bin/python scripts/eval_baselines.py            # full suite, ~2.5 min -> results/baseline/
.venv/bin/python scripts/eval_baselines.py --quick    # smoke run
.venv/bin/python scripts/eval_baselines.py --only E3_imu_bias E8_push
open results/baseline/summary.md results/baseline/E3_episode_bias2deg.png
```

Outputs in `results/baseline/`:
- `summary.md` / `summary.json`: per-scenario tables and failure breakdown
- `episodes.csv`: every episode's metrics
- plots: E1 episodes and success against lean; E3 wheel speed and success against bias; E4 against delay;
  E5 against current limit; E8 against push; E9 episode

Using the environment directly:

```python
import rwrl
from rwrl.controllers import LQRController
from rwrl.evaluate import run_episode
env = rwrl.ReactionWheelBalanceEnv()                     # or overrides={"sim": {"mode": "torque"}}
res = run_episode(env, LQRController(env), seed=1_000_123, options={"theta0": 0.05})
print(res.metrics)
```

## Simulator limitations an RL policy could exploit

1. **Smoothed Coulomb friction and no stiction.** Near ω = 0, `rwp`'s tanh friction acts as strong damping.
   Mitigations: friction is randomised from 0 to 2× and a command deadband stands in for stiction. Stiction
   itself is still not modelled.
2. **Instant torque.** There is no motor inductance and no driver bandwidth. Mitigations: an action-change
   penalty, an optional lag (`lag_tau_max`), and smoothness reported as a metric.
3. **Ideal timing.** Delay is fixed per episode with no jitter, while Linux on a Raspberry Pi is not
   real-time.
4. **Unlimited supply.** Only V_s ±10% is modelled; there is no battery sag under load.
5. **Simplified sensing.** IMU noise is white Gaussian with a constant bias. Real IMU fusion has drift, lag
   and vibration sensitivity.
6. **Missing mechanics.** No structural flexibility, coupler backlash, pivot lift-off or bumper contact.

## Phase 1 findings (illustrative)

- **The plant is controllable**, and LQR nearly achieves the ideal recoverable lean for clean measurements.
- **IMU upright-calibration bias is the main robustness issue.**
  - LQR settles at a constant wheel-speed offset: about 27 rad/s per degree of bias with tuned weights, and
    about 120 rad/s per degree with the default weights.
  - PD has no wheel-speed feedback, so its wheel runs away and the body falls, after 15 s at 0.5° of bias.
- **Sensor noise drives the action jitter.** The tuned LQR changes its action by about 13 units per second;
  the default LQR by about 28. Copper loss is about 10 J per 10 s. A policy with filtering, or a filtered
  LQR, could reduce this.
- **Most remaining LQR failures in the randomised scenarios are physically unrecoverable starts.** Under
  parameter uncertainty (E6), 7 of 10 failures are beyond the ideal bound and 3 are controller-limited. Out of
  distribution (E7), 9 of 17 are beyond the bound and 8 are controller-limited.

## Files

| Path | Purpose |
|---|---|
| `configs/env_default.toml` | Environment settings (all illustrative) |
| `configs/lqr_tuned.toml` | LQR weights from `tune_lqr.py` (training seeds) |
| `rwrl/env.py` | Gymnasium environment, impulse disturbance |
| `rwrl/config.py`, `sensors.py`, `actuator.py`, `randomize.py`, `reward.py` | Environment components |
| `rwrl/controllers/` | Controller interface, LQR, PD, zero |
| `rwrl/feasibility.py` | Controllability and recoverable-lean bounds |
| `rwrl/evaluate.py`, `scenarios.py`, `suite.py` | Episodes, metrics, scenario suite, failure classification |
| `rwrl/plots.py`, `tuned.py`, `_rwp.py` | Figures, tuned-weight loader, read-only import of `rwp` |
| `scripts/` | `feasibility.py`, `tune_lqr.py`, `eval_baselines.py` |
| `tests/` | 113 tests (API/SB3 checks, seeding, delay, sensors, reward, randomisation, numerics, controllers, evaluation) |

---

# Phase 2: PPO training pipeline (Checkpoint A)

**Status.** The pipeline is implemented and tested, and a 200k-step pilot has been run (seed 0). The full
5 × 3M-step experiment has **not** been run. Everything is still ILLUSTRATIVE simulation.

| Part | File |
|---|---|
| Training config: hyperparameters, seeds, budget, validation seeds, pre-registered metrics | `configs/train_ppo.toml` |
| Training: vectorised envs, explicit seeding, checkpoints, parallel validation, provenance | `rwrl/rl/train.py`, `rwrl/rl/validation.py` |
| RL controllers behind the baseline interface `act(obs)` | `rwrl/rl/policy.py` (`PolicyController`, `NumpyPolicy`) |
| Export: checked step-by-step against SB3's deterministic inference | `rwrl/rl/export.py`, `scripts/export_policy.py` |
| Filtered baselines | `rwrl/controllers/filtered.py` (`LowPassLQR`, `LQGController`); `configs/filtered_tuned.toml` |
| Controller registry used by parallel evaluation | `rwrl/registry.py` |
| Paired statistics: McNemar, paired bootstrap, across-seed aggregation, high-frequency action share | `rwrl/compare.py` |
| Scripts | `train_ppo.py`, `tune_filtered.py`, `eval_policies.py`, `plot_training.py`, `export_policy.py` |

**Fairness and seeds.**
- Training uses exactly the Phase 1 default distribution with 10 s episodes, which is what the tuned LQR was
  tuned on.
- Env *i* of training seed *s* is seeded with *s*·10,000 + *i*. Validation uses seeds 900,000–900,099.
  Evaluation uses seeds ≥ 1,000,000.
- `tests/test_seeds.py` checks that the episode random streams are disjoint: up to 15,000 episodes per
  training environment, against every validation and evaluation episode.
- `best.zip` is chosen on validation return only.
- The filtered baselines are tuned on the same validation seeds.
- `tests/test_scenarios_frozen.py` fingerprints E1–E9, so the held-out suite can't be edited silently.

**Export parity.** `extract_actor` checks each assumption about the network on the actual model:
- a `FlattenExtractor` input with no normalisation
- Linear and activation layers only
- a single Linear `action_net`
- a diagonal Gaussian whose mode is its mean
- `squash_output = False`, so SB3 clips to [−1, 1]

It refuses anything else. Parity is tested on random, boundary and rollout observations, including forced
out-of-range means, and on the compiled C header.

```bash
.venv/bin/python scripts/tune_filtered.py                                   # validation seeds -> configs/filtered_tuned.toml
.venv/bin/python scripts/train_ppo.py --pilot --seeds 0 --run-name pilot    # 200k steps
.venv/bin/python scripts/plot_training.py runs/ppo/pilot                    # learning curves, diagnostics
.venv/bin/python scripts/export_policy.py runs/ppo/pilot/seed_0             # export + parity report
# Checkpoint B (not yet approved):
.venv/bin/python scripts/train_ppo.py --seeds 0 1 2 3 4 --run-name main
.venv/bin/python scripts/eval_policies.py runs/ppo/main                     # E1-E9 vs all baselines
```

### Pilot findings (seed 0, 204,800 steps, validation seeds only; E1–E9 not used)

| | PPO pilot (best.zip, 200k) | Tuned LQR, same validation episodes |
|---|---|---|
| Validation success | 71/100 | 93/100 |
| Mean validation return | 821 | 905 |
| Wheel-speed trend in successful episodes | still rising, +7.7 rad/s per s | flat, +0.02 rad/s per s |
| Median / p90 final wheel speed | 96 / 221 rad/s | 20 / 42 rad/s |
| Action total variation / high-frequency share | 7.1 per s / 0.14 | 13.3 per s / 0.61 |
| Saturated fraction / copper energy per 10 s | 0.012 / 11.4 J | 0.007 / 10.3 J |

- **Throughput:** 7,000 steps/s while training and 6,150 steps/s including validation, about 33 s for 200k
  steps. A 3M-step run should take about 8–9 minutes per seed, so about 45 minutes for 5 seeds.
- **Filtered-baseline tuning** (validation seeds):
  - The low-pass LQR reaches equal return with τ = 10 ms, and its action total variation falls from 12.6 to
    6.9 per s.
  - The LQG reaches equal return at every process-noise level, with total variation of 1.7–3.6 per s.
  - **The reward barely tells smooth control apart from jittery control.**

# Post-pilot fixes and reward ablation (deviation from the pre-registered plan)

**Status.** Two code bugs found in an independent review have been fixed, and a controlled A/B/C
reward experiment has been run (1 training seed, 1M steps per variant, validation seeds only). The
full 5 × 3M-step experiment has **not** been run, and E1–E9 were **not** run. Everything is still
ILLUSTRATIVE simulation.

## Bug fixes (separate from the reward options)

| Bug | Effect | Fix | Test |
|---|---|---|---|
| The linear learning-rate schedule went negative on the last update, because SB3 finishes the last rollout past `total_timesteps` | The pilot's final update was gradient *ascent* (`final.zip` lr = −7.2e-6). On the same validation episodes, success fell from 71 to 64 % (8 vs 1 discordant episodes, p = 0.04). | `linear_schedule()` in `rwrl/rl/train.py` clamps at 0. The optimiser lr after every update is logged in `run.json` (`lr_history`). | `tests/test_bugfixes.py` |
| The first observation after reset reported wheel speed 0, whatever the initial speed (up to 5 rad/s) | Every controller saw a wrong first wheel-speed reading | `Sensors.reset()` sets the previous encoder count as if the wheel had turned at its initial speed for one period | `tests/test_bugfixes.py` (fails on the old code) |

`results/baseline/` (Phase 1, E1–E9) was produced **before** the sensor fix. Regenerate it before any
final E1–E9 comparison.

## Reward options (`rwrl/reward.py`, `configs/reward_ablation.toml`)

The defaults (`reward.reference = "vertical"`, `reward.omega_scale = 0`) reproduce the original
reward exactly; a test checks this.

- **A:** the original reward (control).
- **B:** lean is measured from the episode's true balance point, atan(y_c/h).
- **C:** wheel speed is scaled by 50 rad/s instead of 420. B and C are not combined.

**Privileged information.**
- Variant B uses a simulator-only quantity (the true CoM offset) **inside the reward only**. The
  policy's observation is still the 5-element sensor vector.
- Tests check that the observations are bit-identical across A, B and C for the same seed and actions,
  and that the observation does not depend on y_c.
- On the real prototype the reward isn't needed at deployment. If the policy is later fine-tuned or evaluated on
  hardware, the balance point can be estimated from measurements: the average measured lean while the
  wheel speed is held constant, or a static balance test. That estimate can then replace the
  simulator value.

```bash
.venv/bin/python scripts/train_ppo.py --reward-variant B --seeds 0 --timesteps 1e6 --run-name reward_ablation/B
.venv/bin/python scripts/eval_reward_ablation.py      # validation seeds only -> results/reward_ablation/
```

## Ablation results (seed 0, 1M steps, final.zip; validation seeds only)

**Validation (100 × 10 s, seeds 900000–900099):**

| | A (original) | B (equilibrium) | C (omega/50) | Tuned LQR |
|---|---|---|---|---|
| Success | 96 % | 95 % | 89 % | 93 % |
| Final wheel speed, median / p90 [rad/s] | 72 / 154 | 24 / 53 | 7 / 14 | 20 / 42 |
| Drift, median [rad/s per s] | 5.2 | 0.4 | 0.03 | 0.15 |
| Share of the balance point leaned to | 0.76 | 0.99 | 1.00 | 1.00 |
| Copper energy per 10 s [J] | 16.5 | 13.9 | 9.1 | 10.3 |
| Action TV [1/s] | 12.5 | 12.1 | 10.4 | 13.2 |

**30 s drift check (seeds 900100–900199):**

| | A (original) | B (equilibrium) | C (omega/50) | Tuned LQR |
|---|---|---|---|---|
| Success | 97 % | 96 % | 93 % | 94 % |
| Final wheel speed, median / p90 [rad/s] | 76 / 179 | 24 / 51 | 6 / 14 | 17 / 42 |
| Episodes ending above 200 rad/s | 7 % | 0 % | 0 % | 0 % |

Full tables, returns under each reward, paired tests and plots are in `results/reward_ablation/`.
These are single-seed results.

# Main experiment: 5 seeds × 3M steps, reward B (Checkpoint B)

**Status.** Done. Everything is ILLUSTRATIVE simulation. Nothing here shows that the prototype will
balance.

| Step | What was done | Where |
|---|---|---|
| Training | Seeds 0–4, 3M steps each (3,006,464 including the final rollout), reward B, env seeds *s*·10,000 + *i*. The learning rate was never negative. | `runs/ppo/main_rewardB/seed_*`, `plots/` |
| Independence | Disjoint env seeds and episode streams, and different initial weights per seed | `tests/test_seeds.py` |
| Selection (frozen before evaluation) | `best.zip` = highest validation return under reward B (validation seeds only). `final.zip` = pre-declared secondary. | `configs/selection_frozen.toml` |
| Baseline fairness | LQR re-tuned under reward B on training seeds, and the filtered baselines on validation seeds. **Both picked the same settings as before.** | `configs/lqr_tuned_rewardB.toml`, `configs/filtered_tuned_rewardB.toml` |
| Baselines with the corrected sensor | Phase 1 suite re-run; the old results are kept | `results/baseline_sensorfix/` (old: `results/baseline/`) |
| Held-out E1–E9 (run once) | 5 PPO seeds vs tuned LQR, default LQR, PD, low-pass LQR and LQG | `results/comparison/main_rewardB_best/` (secondary: `_final/`) |
| Robustness (seeds ≥ 2,000,000, diagnostic only) | 60 s and 120 s runs, plus one-factor generalisation sweeps | `rwrl/robustness.py`, `results/robustness/main_rewardB/` |
| Export | numpy, JSON and C header for every seed; per-step parity ≤ 4.2e-7 | `runs/ppo/main_rewardB/seed_*/export/` |
| Safety | Hardware test plan (draft, for team review) | `docs/hardware_safety_test_plan.md` |

```bash
.venv/bin/python scripts/train_ppo.py --reward-variant B --seeds 0 1 2 3 4 --timesteps 3e6 --run-name main_rewardB
.venv/bin/python scripts/plot_training.py runs/ppo/main_rewardB
.venv/bin/python scripts/export_policy.py runs/ppo/main_rewardB/seed_0
.venv/bin/python scripts/eval_policies.py runs/ppo/main_rewardB --out results/comparison/main_rewardB_best   # E1-E9 (once)
.venv/bin/python scripts/eval_robustness.py runs/ppo/main_rewardB                                         # diagnostics
```

**E1–E9 held-out results (best.zip):**
- Successful episodes across all 556: PPO 520–526 per seed. Tuned LQR 516, LQG 514, low-pass LQR and
  default LQR 513 each, PD 359.
- Every controller fails the same physically unrecoverable starts (beyond the bang-bang bound).
- PPO's extra successes come from E6 (parameter uncertainty) and E7 (out-of-distribution). In E7 the
  seeds survive 2–6 more of 100 episodes than LQR; the difference is significant (p < 0.05) for one
  seed only.
- Compared with tuned LQR, PPO has slightly higher wheel speed and copper energy and slightly lower
  action total variation.
- LQG is by far the smoothest and most efficient controller. It uses about 3–8× less copper energy
  than LQR or PPO, at the same success rate.

The numpy export reproduces SB3's success or failure in all 556 episodes. Episode returns differ by up
to 0.72 out of about 1,000–3,000, because float32 rounding builds up over long closed-loop runs.

**Robustness diagnostics (`results/robustness/main_rewardB/`, best.zip, 5 seeds; diagnostic only):**
- **60 s / 120 s runs:** PPO 96% / 93%, the same as LQR, low-pass LQR and LQG. Wheel speed stays
  bounded for every seed, and seeds 1–4 settle at about 20 rad/s like LQR. Seed 0 settles at about
  35–43 rad/s: its frozen-rule checkpoint is the early 400k one.
- **Parameters ±30/40%, friction ×3/×4, CoM offset 3/4 mm, noise ×2/×4, bias 2–3°, pushes up to
  12 mN·m·s:** PPO success is equal to LQR or slightly higher; the largest gap is bias 3° (92% vs 88%).
  PPO's wheel speed and peak wheel speed are higher than LQR's.
- **Weakness, 3-step delay (training used 1):** success matches LQR (85% vs 84%), but 4 of 5 seeds fall
  into a saturating oscillation, using 4–9× LQR's copper energy (saturated up to 51% of the time).
  Training should randomise the delay before any hardware use.
- The robustness suite was run twice because of a plotting bug. The two runs gave identical numbers,
  which shows the evaluation is deterministic.

**Chatter safety rule (QA, 2026-11-08).** With 2–3 steps of delay (training used 1), PPO can fall into a
sustained ~5 Hz saturating oscillation that the original safety rules miss. The hardware safety test
plan now has a provisional chatter safe-stop rule (section 3a) and requires delay randomisation and
revalidation before Gate 3. Evidence: `results/qa_delay3/`.

## What is in the repository

`runs/` and `results/` are git-ignored (about 47 MB). A small evidence set is committed with `git add -f`:
- **Per seed:** `runs/ppo/main_rewardB/seed_*/{best.zip, run.json, validation.csv, export/}`. These are
  the selected models, the full configuration and provenance, the validation history behind the
  selection, and the numpy/C exports with their parity report.
- **Selection:** `configs/selection_frozen.toml` (the frozen rule).
- **E1–E9 results:** `results/comparison/main_rewardB_best/{summary.md, summary.json, paired.json,
  success_overview.png}` and `results/comparison/main_rewardB_final/summary.md`.
- **Other results:** `results/robustness/main_rewardB/{summary.md, robustness_overview.png,
  long_runs_wheel_speed.png}`, `results/reward_ablation/{summary.md, omega_drift_30s.png}`,
  `results/baseline_sensorfix/summary.md` and `results/qa_delay3/`.
- **Training curves:** `runs/ppo/main_rewardB/plots/`.

Checkpoints every 100k steps, `final.zip`, the pilot, the A/B/C runs and the full episode CSVs stay
local only. Re-create them with the commands in each section (main run: about 45 min).

# Training conditions v2 (Sprint 3, #78)

**Status.** The conditions are prepared and tested. No v2 policy has been trained yet; that is #79.
Everything is ILLUSTRATIVE simulation. Motivation: `docs/ppo_performance_review.md` (#77).

| Change | Why (from #77) | Where |
|---|---|---|
| Control delay randomised per episode over 1–3 steps (v1: always 1) | W1: v1 policies oscillated at 2–3 steps of delay | `configs/train_ppo_v2.toml` |
| Observation history raised to the last 3 commands (v1: 2) | With a 3-step delay, a 2-command history cannot represent every command in flight | `configs/train_ppo_v2.toml` (v2 policies take 6 inputs) |
| Actuator lag U(0, 5 ms) per episode (ILLUSTRATIVE) | Unknown real actuator timing | `configs/train_ppo_v2.toml` |
| Optional IMU/gyro filter lag, **off** in v1 and v2 | A real tilt filter may act like extra delay (hypothesis H2) | `rwrl/sensors.py`, `configs/env_default.toml` (`imu_lag_tau_max`, `gyro_lag_tau_max` = 0) |
| New oscillation-sensitive metrics | W2: the >10 Hz smoothness metric misses the ~5 Hz oscillation | `rwrl/compare.py`, `rwrl/evaluate.py`, `rwrl/rl/validation.py` |

**The new metrics:**
- `osc_band_share_2_8hz`: the share of command energy between 2 and 8 Hz.
- `dominant_freq_hz`: the strongest command frequency.
- `reversals_per_s`: command sign changes per second.
- `strong_reversals_per_s`: direction changes between excursions with |command| ≥ 0.5.
- `max_window_saturated_frac`: the worst 1 s share of time at the current limit.
- `diag_provisional_chatter_trip_s`: a **diagnostic only** report of the provisional, not
  independently validated chatter rule (safety plan, section 3a). It is never used as a pass/fail
  criterion.

**What is unchanged:**
- **Fixed:** the reward (variant B), the PPO hyperparameters, the seeds and the physics.
- **Same as v1:** the v1 configuration (`train_ppo.toml`), all v1 models and results, and the frozen
  E1–E9 suite.
- **Reproducibility check:** fixed-seed fingerprints of the v1 environment, LQR episodes and original
  metrics were recorded before the change and are identical after it.

**Values to replace with real measurements:** listed in `[measured_inputs]` of
`configs/train_ppo_v2.toml`.
- delay range (#87)
- actuator lag (#87, #86)
- IMU lag, noise and bias (#69, #82, #87)
- prototype parameters (#85)
- motor and driver (#86, #62)

```bash
.venv/bin/python -m pytest tests/test_training_conditions_v2.py              # v2 tests incl. tiny smoke training
.venv/bin/python scripts/train_ppo.py --config configs/train_ppo_v2.toml --pilot --seeds 0 --run-name v2_pilot   # #79
```

For #80: the evaluation scripts must build their environment from each policy's own configuration
(`run.json`), so that v2 policies get their 6-input observation. The physics and scenarios are
unchanged.
