# P9 parameter record for #85 (2026-12-21) - nothing on this page is a measurement yet

Revised #85 criterion (approved 2026-12-13): each required parameter may come from a non-invasive measurement, system
identification from prototype tests, a calculation from CAD and measured parts, or a manufacturer specification; each
is recorded with unit, method, source and uncertainty, and labelled measured, identified or estimated.

This record documents every parameter the P9 model uses as far as the existing CAD, specifications and verified
sources allow. Status today: **estimated** for all of them. The model file used for training and evaluation,
`reaction_wheel_prototype/params/p9_estimate_v0.toml`, is frozen and unchanged; the CAD-derivable values are also
written in the entry format of #85 (`configs/measured_params_template.toml`) to
`p9/evidence/cad/p9_cad_85_params.toml` with status `CAD` (loads with `hwprep.calibration.load_measured`, no errors).

## CAD derivation (re-done 2026-12-21)

`scripts/p9_mass_props_85.py` re-derives the mass properties from the plain JSON geometry in
`p9/evidence/P9_85_mass_props.zip` (never the pickle in it) and reproduces the v0 values: m 0.621 kg, h 0.1149 m,
J_pivot 0.00916 kg m^2, I_w 4.05e-4 kg m^2 (`p9/evidence/cad/p9_mass_props_85.md`). The masses behind them are
assumptions of the CAD helper (printed density 1.27 g/cm3 with infill 0.6 for the arm and 0.95 for the wheel parts,
12 M8 nuts at 5.2 g, motor 350 g); none was weighed. Sensitivity (one assumption at a time; what-if ranges, not
measured bounds): the motor mass (+-50 g) moves m, m h and J_pivot by about 8 %; arm infill 0.4-1.0 moves m by
-5 to +10 %; wheel-part infill 0.8 moves I_w by -10 %; the gravity gain alpha changes by less than 1 % in every case,
because m h and J_pivot move together.

## Parameters

| Parameter | Value | Unit | Status | Method | Source | Uncertainty | Non-invasive way to obtain it |
|---|---|---|---|---|---|---|---|
| m (moving mass) | 0.62 | kg | estimated (CAD) | sum of CAD part volumes x assumed density, nuts, assumed motor | P9 CAD (P9_85_mass_props.zip, 2026-12-09) | not quantified; sensitivity -8 to +10 % | not needed alone: m h is what the dynamics use |
| h (pivot to centre of mass) | 0.115 | m | estimated (CAD) | mass-weighted CAD centre of mass | as above | not quantified; sensitivity -3 to +1 % | with m h from the scale reading below |
| m h (gravity torque per g) | 0.0714 | kg m | estimated (CAD) | m x h | as above | not quantified; sensitivity -8 to +8 % | **scale under the wheel end with the arm level: reading x g x lever arm (pivot to contact point)** |
| y_c (centre-of-mass offset) | 0 | m | model | nominal; randomised in training | - | - | balance point from motor-off releases (with the zero error, not separable) |
| J_pivot (body about the pivot, incl. wheel) | 0.0092 | kg m^2 | estimated (CAD) | sum of m k^2 about the pivot axis | P9 CAD | README: unmodelled screws, IMU, wires +-5 %; sensitivity -8 to +8 % | J_B = m g h / alpha (alpha from 10 motor-off releases), J_pivot = J_B + I_w + I_m |
| I_w (wheel, own axis) | 4.1e-4 | kg m^2 | estimated (CAD) | printed wheel, cover, lock ring, 12 nuts; motor rotor excluded | P9 CAD | not quantified; sensitivity -10 to 0 % | stays CAD (spin-down would need a wheel-speed measurement) |
| I_m (motor rotor) | 2e-5 | kg m^2 | estimated (catalogue, illustrative) | generic RS-775 value | p9_estimate_v0 | not quantified | datasheet of the actual motor (label photo) |
| N (drive ratio) | 1 | - | design | direct drive, wheel on the motor shaft | P9 CAD | exact | - |
| V_s (supply) | 12 | V | estimated | bench supply setpoint as reported | handoff 2026-12-10 | not recorded under load | read the supply display during a powered trial |
| K_t (torque constant) | 0.018 | N m/A | estimated (catalogue, illustrative) | generic 12 V RS-775 | p9_estimate_v0 | not quantified; motor unbranded | identified as beta (motor authority, with J_B) from balancing logs; datasheet if the label is readable |
| R (terminal resistance) | 0.6 | ohm | estimated (catalogue, illustrative) | generic RS-775 | p9_estimate_v0 | not quantified | identified via tau; optional ohmmeter reading with the supply off and one motor lead off the driver (team decision) |
| I_max (current limit) | 8 | A | estimated (model) | averaged-model allowance for a 4-5 A supply limit | p9_estimate_v0 | the 2026-12-10 supply limit was not recorded | record the supply's current-limit setting; identified as s = I_max R / V |
| b_w (wheel viscous friction) | 3e-5 | N m s/rad | estimated (illustrative) | guess | p9_estimate_v0 | not identifiable from balancing logs (errors up to 100 % in simulation) | needs a wheel-speed measurement (spin-down) |
| tau_c (brush / Coulomb friction) | 8e-3 | N m | estimated (illustrative) | 0.45 A no-load current x K_t, guess | p9_estimate_v0 | as b_w | no-load current reading at full duty with the wheel free (team decision) |
| b_p (pivot friction) | 1e-3 | N m s/rad | estimated (illustrative) | 608 bearing guess | p9_estimate_v0 | not identifiable (absorbs sensor lag) | - |
| theta_max (cutoff) | 20 | deg | design | software cutoff in the Pi scripts | p9_balance.py, p9_learn.py | exact | - |
| g | 9.81 | m/s^2 | model | standard gravity | - | - | - |

Derived and identified quantities (from logs, labelled IDENTIFIED, never MEASURED): alpha = m g h / J_B and the
balance point from motor-off releases (within 5 % and 0.03 deg in simulation); beta, tau, s and the command delay from
balancing logs with alpha fixed (accuracy and its limits: `P9_SYSID.md`, `p9/evidence/simulation/delay_validation.md`).
For the motor response time, the identifiable quantity is the effective wheel time constant tau_eff = tau / (1 + phi_v)
(not the motor-only time constant tau, and not the end-to-end delay); tau, b_w and the K_t and R derived from tau are
not separately identifiable from balancing logs, and the analysis marks them NOT RELIABLE whenever tau_eff is rejected
(`p9/evidence/simulation/tau_identifiability.md`, `tau_rule_validation.md`). Identified values are never measurements.

## Status against the approved criterion (reassessed 2026-12-21)

**Not met, and it cannot be met from the CAD and documents alone.** Each part of the criterion:
- *Recorded with unit, method, source and label:* done for every parameter (table above).
- *Uncertainty:* stated where a basis exists (sensitivity ranges for the CAD values, design values exact). For m, h,
  m h, I_m, K_t and R it is "not quantified": the CAD masses were never weighed and the motor is unbranded, so there is
  no verified source for a number. Writing one would be invented.
- *Allowed sources:* N, theta_max and g are design or model constants; I_w stays a CAD value labelled estimated (as
  agreed in the 2026-12-13 revision; a spin-down needs a wheel-speed measurement). m, h and J_pivot are calculations
  from CAD with **assumed** densities, not "CAD and measured parts"; the motor values are generic RS-775 class values,
  not a manufacturer specification of this motor. None of these yet comes from a source the criterion allows.
- What would complete it without disassembly: items 1-4 below (and the identification from the existing 7 logs plus the
  releases, #87/#88). Until then #85 stays open.

## What is still needed (no disassembly)

1. A photo of the motor label (any marking) - decides whether K_t, R, I_m and the no-load figures can be taken from a
   datasheet, or must stay identified/estimated.
2. One scale reading under the wheel end with the arm level, plus the lever arm measured with a ruler or caliper:
   gives m h directly. Optional: weigh any spare identical part (motor, nut) if one exists.
3. 10 motor-off releases (`p9_learn.py release`): alpha and the balance point; with item 2, J_B and J_pivot.
4. The bench-supply current-limit setting and the supply voltage (V_s, I_max).
5. Optional (team decision): motor resistance with an ohmmeter, supply off, one lead off the driver terminal.

`python scripts/p9_mass_props_85.py --gravity-torque-Nm X --alpha-per-s2 Y [--masses weighed.json]` combines them;
weighed masses replace the assumed ones and are labelled MEASURED part by part.
