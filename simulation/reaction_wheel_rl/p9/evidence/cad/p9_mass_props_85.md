# P9 mass properties from CAD (#85) - CAD ESTIMATE, nothing measured

Source: `p9/evidence/P9_85_mass_props.zip` (sha256 `ebcdc28f02920fec1c791b2c2c805cd7e73b0ad9c7a9748796000525638840e0`), member `p9_cad_geometry.json` only: per-part CAD volume, centre of mass and radii of gyration about the pivot axis (z = 45 mm) and the wheel axis (z = 165 mm), uniform density. Masses are the helper's assumptions: printed parts 1.27 g/cm3 x infill (arm 0.6, wheel parts 0.95), axle and washers solid at 1.27 g/cm3 as written in the helper, 12 M8 nuts x 5.2 g, motor 350 g (uniform 44 x 66 mm cylinder). Screws, IMU, wires and tape are not modelled (README: about 10-20 g).

## Result (reproduces p9_estimate_v0.toml)

| Quantity | CAD estimate | p9_estimate_v0 |
|---|---|---|
| moving mass m | 0.6210 kg | 0.62 kg |
| pivot to centre of mass h | 0.1149 m | 0.115 m |
| gravity torque per rad m g h | 0.700 N m | 0.699 N m |
| J_pivot (whole moving body incl. wheel, about the pivot) | 0.00916 kg m^2 | 0.0092 kg m^2 |
| I_w (wheel + cover + lock ring + nuts, own axis; no rotor) | 4.050e-04 kg m^2 | 4.1e-4 kg m^2 |
| gravity gain alpha = m g h / (J_pivot - I_w - I_m), I_m 2e-5 (catalogue) | 80.1 1/s^2 | 79.8 1/s^2 |
| rotating mass | 177 g | - |

## Sensitivity (one assumption changed at a time; relative change of each result)

These ranges are what-if values chosen to show which assumption matters, not measured bounds.

| Assumption changed | m | h | m h | J_pivot | I_w | alpha |
|---|---|---|---|---|---|---|
| motor 300 g (assumed 350) | -8.1 % | -0.4 % | -8.4 % | -8.0 % | +0.0 % | -0.0 % |
| motor 400 g (assumed 350) | +8.1 % | +0.3 % | +8.4 % | +8.0 % | +0.0 % | +0.0 % |
| arm infill 0.4 (assumed 0.6) | -4.9 % | +1.2 % | -3.8 % | -4.0 % | +0.0 % | +0.4 % |
| arm infill 1.0 (assumed 0.6) | +9.8 % | -2.0 % | +7.6 % | +7.9 % | +0.0 % | -0.6 % |
| density 1.24 g/cm3 (PLA; assumed 1.27) | -0.8 % | +0.1 % | -0.7 % | -0.8 % | -1.4 % | +0.0 % |
| wheel parts infill 0.8 (assumed 0.95) | -2.9 % | -0.1 % | -3.0 % | -3.3 % | -9.7 % | -0.1 % |
| M8 nut 4.6 g (assumed 5.2) | -1.2 % | -0.1 % | -1.2 % | -1.3 % | -4.5 % | -0.0 % |
| +10 g unmodelled at 0 mm from pivot | +1.6 % | -1.6 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % |
| +20 g unmodelled at 0 mm from pivot | +3.2 % | -3.1 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % |
| +20 g unmodelled at 120 mm from pivot | +3.2 % | +0.1 % | +3.4 % | +3.1 % | +0.0 % | +0.1 % |

Reading: the assumed motor mass dominates m, m h and J_pivot; the printed-wheel infill and the nut mass dominate I_w. The gravity gain alpha, which sets how fast P9 falls, changes much less than m or J_pivot because they move together. The non-invasive gravity-torque reading below measures m h directly and removes the largest assumptions without taking the prototype apart (a spare identical part, if one exists, can be weighed instead).

## What the CAD cannot give

- Motor constants (K_t, R, I_m, b_w, tau_c): the motor is an unbranded 12 V 775 with no datasheet. A label photo or a datasheet is needed; otherwise the model gains come from system identification (#87/#88).
- Pivot friction b_p and the centre-of-mass offset y_c: from the motor-off releases (balance point).
- The assembled values: m h (gravity torque) is measured non-invasively with a kitchen scale under the wheel end with the arm level (reading x g x lever arm); alpha and the balance point come from 10 motor-off releases; then J_B = m g h / alpha and J_pivot = J_B + I_w + I_m.
