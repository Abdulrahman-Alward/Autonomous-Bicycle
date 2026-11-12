# Hardware safety test plan: reaction-wheel balancing prototype (NN3, #52)

**Status: DRAFT for team review. Nothing in this plan has been carried out.** No controller
(classical or learned) may be run on the prototype until the team has reviewed and accepted this
plan, and until Gate 0 below is passed. All numbers come from the ILLUSTRATIVE simulation
parameter set (`../reaction_wheel_prototype/params/illustrative_v0.toml`). They must be replaced
with measured or datasheet values before testing.

Hardware owners: motor and driver (#29, #31, #41), IMU (#32–#34), flywheel (#30, #44), prototype
build (#46), and prototype validation (#47). This plan only covers *how* a controller is brought up
safely. It does not replace their component checks.

## 1. Hazards

| Hazard | Why it matters (illustrative numbers) | Main control |
|---|---|---|
| Spinning flywheel | Wheel inertia 6e-4 kg·m². At 200 rad/s (about 1,900 rpm) it stores 12 J; at the no-load speed of 420 rad/s (about 4,000 rpm) it stores 53 J. A loose or cracked 3D-printed wheel can throw fragments. | Enclosure or guard, wheel-speed limit, spin test before any balancing |
| Sudden body motion | The body can fall or whip from ±15° in well under a second | Tether, bumpers, clear area, hands off during runs |
| Motor and driver overcurrent or heat | Illustrative current limit is 3 A, which is high for a small motor. Stall and long saturation heat the windings. | Current limit in the driver, fuse, saturation timeout, temperature check |
| Back-EMF and regeneration | Braking a fast wheel pumps energy back into the supply. A bench supply may not absorb it. | Battery or a supply with a shunt or clamp, slow braking |
| Software fault | Wrong sign, units or scaling, a stale sensor, or a NaN can command full torque | Bring-up checks, watchdog, command clamps, emergency stop |

## 2. Gates (must be passed in order)

**Gate 0: Before any powered test**
- Real values replace the illustrative ones: mass, CoM height, inertias, wheel inertia, motor Kt, Ke
  and R, supply voltage, the driver's current limit, the zero-duty behaviour (brake or coast), the
  lean limit, the IMU rate and latency, and encoder CPR.
- The simulator is re-run with those values. LQR is re-designed, and the recoverable-angle bound is
  recomputed (`scripts/feasibility.py`).
- The flywheel passes a visual and balance inspection and is spun to 1.2× the maximum test speed
  inside a guard with nobody in line with it.
- The emergency stop cuts motor power in hardware, not only in software, and has been tested.

**Gate 1: Open-loop actuator and sensor checks (body clamped upright, wheel guarded)**
- **Command direction:** a positive command spins the wheel in the expected direction, and the
  reaction torque has the expected sign on the body.
- **Duty sweep:** step duty in small increments up to the planned maximum. Log wheel speed and
  current, and compare with the simulator's motor model (this data is also NN1's first real dataset).
- **IMU:** check axis, sign and units. Measure the upright bias, noise and latency, and compare them
  with the simulated values (0.2° noise, ±1° bias).
- **Encoder:** check the speed sign and resolution.

**Gate 2: Classical controller first (tethered)**
- Run the tuned LQR (re-designed with real parameters) before any learned policy.
- **Tether:** it allows about ±10° but stops the fall before the bumpers.
- **Starts:** small initial leans (1°, then 2°, 3°), then light manual pushes.
- **Pass:** LQR balances for 60 s with bounded wheel speed (below 50% of the no-load speed) in 5
  consecutive trials.

**Gate 3: Learned policy (tethered)**
- Only if Gate 2 passed and the policy was re-trained or validated in a simulator updated with the
  real parameters.
- Same sequence as Gate 2, and the hand-over between controllers is tested.
- The policy runs through the same safety layer as LQR (section 3). It is never given direct
  access to the motor.

**Gate 4: Untethered (bumpers and clear area only)**
- Only after the team reviews the Gate 2 and 3 logs.

## 3. Safety layer (runs on the microcontroller, independent of the controller)

| Check | Action | Illustrative threshold (to be set from real data) |
|---|---|---|
| Lean beyond limit | Motor off (coast or brake per driver test), latch | 15° |
| Wheel speed too high | Ramp command to 0, latch | 60% of measured no-load speed |
| Saturation too long | Motor off, latch | Command at ±1 for more than 1 s |
| **Chatter / oscillation** (section 3a) | **Immediate safe stop: motor off, latch**, hand control to nobody (no automatic restart) | **PROVISIONAL:** in any rolling 1.0 s window (100 samples at 100 Hz), \|PWM command\| ≥ 0.5 in ≥ 30% of samples **and** ≥ 6 command sign reversals. If motor current is measured, also trip when the driver is at its current limit in ≥ 30% of samples with ≥ 6 reversals. |
| Current or temperature | Driver limit; motor off on over-temperature | Driver datasheet; motor rating |
| Sensor stale or invalid (NaN, out of range, timeout) | Motor off, latch | Two missed control periods |
| Controller watchdog | Motor off | Control loop late by more than 2 periods |
| Command limits | Clamp duty and duty change per step | Duty ≤ test limit, rate limit |
| Emergency stop | Hardware power cut | Always available to a second person |

## 3a. Chatter / oscillation rule (added after the simulation QA review, 2026-11-08)

**Why.** In simulation, the trained PPO policies were tested with a longer control delay than they
were trained with (training used 1 step = 10 ms). Many then fell into a **sustained ~5 Hz bang-bang
oscillation**:
- **What it looks like:** the command swings to about ±0.9, the motor driver sits at its current
  limit much of the time, and the lean wobbles by about ±0.5°.
- **Cost:** copper energy rises to up to about 10× that of LQR (93 J against 9 J per 10 s), which
  means motor heating and mechanical stress.
- **Why the old rules miss it:** each saturated burst lasts ≤ 0.46 s, so the rule "±1 for more than
  1 s" does not trip, and wheel speed stays low (about 10% of no-load speed), so the wheel-speed rule
  does not trip either.
- **How widespread:**
  - With a 3-step delay, 5 of 5 PPO seeds showed it (5–21 of 30 episodes each).
  - With a 2-step delay, 4 of 5 seeds showed it.
  - The tuned LQR never did.
- Evidence: `results/qa_delay3/` (`delay3_episode.png`, `summary.json`, `chatter_rule_check.json`).
  This is simulation with illustrative parameters.

**Rule (PROVISIONAL and NOT independently validated; it must be reviewed and, if needed, re-tuned by
the team before any physical test).**
- **Trigger:** every control period, look back over a rolling 1.0 s window. Trip when **both**
  conditions hold:
  - |PWM command| ≥ 0.5 in at least 30% of the window. 0.5 is the command that already drives the
    illustrative driver to its 3 A limit at standstill (0.5 × 12 V / 2 Ω). Recompute it as
    I_max · R / V_s from the real motor and driver.
  - The command changed sign at least 6 times in the window (an oscillation, not a one-directional
    recovery).
- **Optional second trigger:** if motor current is measured, also trip when the driver is at its
  current limit in ≥ 30% of the window with ≥ 6 sign reversals.
- **Response:** an **immediate safe stop**: motor off (coast or brake, whichever the Gate 1 driver
  test shows is safer), latched until a person resets it. No automatic restart.
- **Simulation check of the rule** (`chatter_rule_check.json`; 30 episodes × delays 1–3 × 5 PPO seeds
  and LQR, with pushes):
  - It detected 85 of 105 high-energy oscillation episodes, typically within 1.0 s.
  - It tripped in 4 of 180 normal (1-step delay) episodes, during large push recoveries. That is the
    conservative direction for a safety stop.
  - These rates depend on the illustrative parameters and must be re-checked with real data.
  - **Not independently validated:** the thresholds were chosen and evaluated on the same simulated
    episodes, so these rates are optimistic. "High-energy episode" was defined by a proxy (copper
    energy above 3× the tuned-LQR median), and 20 such episodes were not detected. See
    `docs/ppo_performance_review.md` (W3).

**Requirements before any learned policy runs on hardware (Gate 3):**
1. **Measure** the real end-to-end delay (sensor → controller → driver) in Gate 1.
2. **Retrain** the policy with the control delay **randomised** over at least 1–3 steps (and at least
   the measured delay plus a margin). Include actuator lag if it is measured.
3. **Revalidate in simulation** with the updated parameters: the delay scenarios (E4, robustness G6)
   must show no sustained oscillation, and the chatter rule must not trip in normal operation.
4. Implement the chatter rule on the microcontroller, and validate it before Gate 2 using a
   **team-approved, protected safety-validation procedure**. The procedure must be written down and
   approved by the team before use. It must not deliberately drive the real prototype or its motor
   into oscillation. Until that validation is complete, the rule is treated as unverified, and no
   learned policy may run on hardware.

## 4. Procedure for every session

1. Inspect the wheel, coupler and fasteners, and check the guard and tether.
2. Check the battery or supply voltage. Arm the emergency stop with a second person holding it.
3. Run the logging check: IMU, encoder, current and command all recorded with timestamps.
4. Start with the lowest-risk controller and the smallest start angle.
5. After each run, check the logs for saturation, wheel speed and current before the next run.
6. Stop the session if any safety-layer check triggers unexpectedly. Investigate before continuing.

## 5. Data to record (needed for NN1, NN2 and NN3)

- Time, PWM command, motor current, supply voltage, wheel speed (encoder), IMU tilt and rate,
  controller in use, and every safety-layer event.
- Static tests: the balance point (lean at which wheel speed stays constant, which gives the CoM
  offset), a pendulum-period test (inertia), and a wheel spin-down (friction).

## 6. Sign-off

| Gate | Reviewed by | Date | Result |
|---|---|---|---|
| Plan accepted by team | | | |
| Gate 0 | | | |
| Gate 1 | | | |
| Gate 2 | | | |
| Gate 3 | | | |
| Gate 4 | | | |
