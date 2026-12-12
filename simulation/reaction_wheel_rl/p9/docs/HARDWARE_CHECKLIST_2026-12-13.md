# P9 hardware session 2026-12-13: checklist

Powered operation and autonomous exploration stay DISABLED until parts A and B are done and the team has given the
#89 safety confirmation. Parts A-C need no motor power.

## A. Logs and files (first, nothing powered)
- [ ] Copy every `~/Downloads/rl_*.csv` and `balance_*.csv` from the Pi unedited (expected: balance_162437, rl_073543,
      rl_073827, rl_073948, rl_075025, rl_075056, rl_075130). Record `sha256sum` of each on the Pi before copying.
- [ ] `sha256sum p9_balance.py p9_rl_run.py` on the Pi; compare with 55959e39aa49d024... and a649b131fe4f5520...
      (handoff). Record which file `rl_0750*` came from (the transcript only infers it).
- [ ] Record: bench-supply current limit as set on 12-10, whether R_EN/L_EN are on GPIO5/6 or tied to VCC, motor lead
      on M+.
- [ ] Run `python scripts/p9_analyze_logs.py --dir LOGS`: check durations against the transcript, saturated share,
      longest saturated stretch, w_hat at the fall.

## B. Physical inspection (motor supply OFF and unplugged)
- [ ] Wheel: spin by hand - no rubbing on frame/stand/wires, no wobble, look for scrape marks (6 runs at full duty).
- [ ] Collet / set screw tight; wheel cannot slide on or come off the shaft; nuts on the wheel secure.
- [ ] Motor mount: PLA not softened, cracked or deformed near the motor; screws tight; motor not loose.
- [ ] Motor: no burnt smell or discoloration; shaft turns smoothly; bearing play by hand.
- [ ] Wiring and BTS7960: no loose or heat-marked connectors; driver heatsink secure.
- [ ] Emergency stop: supply switch reachable; Ctrl-C path known; catch person assigned.

## C. Non-invasive measurements (unpowered)
- [ ] **Motor-off releases (required for calibration):** `python3 p9_learn.py release --out releases --gyro z+`
      (measures the zero first; type `SUPPLY OFF`). 10 releases from 1-2 deg, alternating sides, caught before the
      stop. Gives the balance point (zero correction, ~0.03 deg in simulation) and the gravity gain.
- [ ] #82 tilt accuracy: reference inclinometer at 0, +5, -5 deg, at least 10 controller-logged readings each.
- [ ] Optional: total mass on a scale (if it lifts off without disassembly); spin the wheel by hand and film a marker
      in slow motion (spin-down -> wheel friction); m*h from a torque balance with a scale.
- [ ] Optional, team decision (#84): correction direction with the motor supply OFF - hold +lean / -lean, check the
      logged command sign.

## D. Powered trials - only after the #89 confirmation and a filled approval file
- [ ] Copy `p9/pi/SAFETY_APPROVAL_TEMPLATE.toml` to `approval_2026-12-13.toml`; fill it after B (current limit <= 5 A,
      max_duty, cutoff 20 deg, `powered_trials = true`, `exploration = false`).
- [ ] Zero = the release-measured balance point (pass `--zero`).
- [ ] If the team keeps the #67 order: >= 5 classical baseline trials first (#90; PD: `p9_balance.py run`).
- [ ] v0 vs v1 on hardware (no exploration): copy `p9_core.py p9_learn.py p9_ppo_np.py p9_v0_learner_init.npz` and the
      v1 learner state (`runs/ppo/p9_fit_v1/seed_11/learner_init_best.npz`) to the Pi, then
      `p9_learn.py init --session s1 --init p9_v0_learner_init.npz`, `p9_learn.py propose --session s1 --candidate
      v1_seed11.npz`, `p9_learn.py run --session s1 --sign 1 --gyro z+ --approval approval_2026-12-13.toml --zero Z`.
      Each trial needs `GO <n>`. 3 ABBA pairs; v0 stays incumbent unless v1 wins by >= 2 s.
- [ ] Between trials: touch-check motor temperature; stop on scraping noise, smell, wobble or a loose part.
- [ ] Exploration (learning trials) only if the team explicitly approves `exploration = true` after the A/B round.

## E. After
- [ ] Copy the session folder(s) and `releases/` off the Pi; `python scripts/p9_analyze_logs.py --dir ...` on all logs.
- [ ] No trial counts for #90-#92 unless it ran after the #89 confirmation.
