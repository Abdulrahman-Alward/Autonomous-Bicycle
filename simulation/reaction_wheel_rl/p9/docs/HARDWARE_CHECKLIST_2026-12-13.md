# P9 hardware session: checklist (written 2026-12-13, revised 2026-12-21)

**Revised 2026-12-21.** Changes from the 2026-12-13 version: the #84 direction check is mandatory (it was marked
optional); #82 and #84 use the new motor-off `p9_trials.py holds` tool; powered #90/#91 trials use
`p9_trials.py trials`, which enforces the approval file and the per-trial "GO n" and logs the gyro rate and loop time
(`p9_balance.py run` has no approval gate and, by default, logs a differentiated lean instead of the gyro, so its runs
cannot serve #86/#90); the inspection now includes the mechanical issues reported on 2026-12-10; the emergency stop is
required in addition to the software cutoff and Ctrl+C. The 2026-12-13 version is in git (commit beecf1f).

Powered operation and autonomous exploration stay DISABLED until parts A and B are done and the team has given the
#89 safety confirmation. Parts A-C need no motor power. No part of this session needs the prototype taken apart.

## A. Logs and files (first, nothing powered)
- [ ] Copy every `~/Downloads/rl_*.csv` and `balance_*.csv` from the Pi unedited (expected: balance_162437, rl_073543,
      rl_073827, rl_073948, rl_075025, rl_075056, rl_075130). Record `sha256sum` of each on the Pi before copying.
- [ ] `sha256sum p9_balance.py p9_rl_run.py` on the Pi; compare with 55959e39aa49d024... and a649b131fe4f5520...
      (handoff). Record which file `rl_0750*` came from (the transcript only infers it).
- [ ] Record: bench-supply current limit as set on 12-10, whether R_EN/L_EN are on GPIO5/6 or tied to VCC, motor lead
      on M+.
- [ ] Copy to the Pi (same folder as `p9_balance.py`): `p9_trials.py p9_learn.py p9_core.py p9_ppo_np.py
      p9_fit_actor.npz` from `p9/pi/`; record their `sha256sum` on the Pi.
- [ ] On the PC: `python scripts/p9_analyze_logs.py --dir LOGS` (durations vs transcript, saturation, w_hat, #87
      loop timing).

## B. Physical inspection (motor supply OFF and unplugged)
- [ ] Wheel: spin by hand - no rubbing on the cover ring, frame, stand or wires; no wobble. The wheel scraped the cover
      ring during the 12-10 runs and the cause is not diagnosed (collet slip, wobble, or the motor mount softening
      from heat): find it before any powered trial.
- [ ] Collet / set screw tight; wheel cannot slide on or come off the shaft; nuts on the wheel secure.
- [ ] Motor mount: the motor ran hot in its PLA mounts on 12-10 - check the PLA is not softened, cracked or deformed;
      screws tight; motor not loose.
- [ ] Motor: no burnt smell or discoloration; shaft turns smoothly; bearing play by hand.
- [ ] Wiring and BTS7960: no loose or heat-marked connectors; driver heatsink secure; review the P9 motor-output path.
- [ ] Emergency stop (#60, #61): a working emergency stop that cuts motor power, tested. The software cutoff angle and
      Ctrl+C are additional safe-stop conditions; they do not replace the emergency stop.
- [ ] Supports and bumpers (#37), wheel clearance and retention; clear area; catch person assigned.
- [ ] Agree the limits: supply current limit (<= 5 A), max duty, cutoff angle (<= 20 deg); review the 20 ms stale-read
      limit; note the open wheel-encoder decision.

## C. Unpowered measurements (motor supply OFF; the driver is never enabled)
- [ ] **Motor-off releases (#85, #87, #88; required for calibration):**
      `python3 p9_learn.py release --out releases --gyro z+` (measures the zero first; type `SUPPLY OFF`).
      10 releases from 1-2 deg, alternating sides, caught before the stop.
- [ ] **#82 tilt accuracy and #84 correction direction (both required):** one holds session per controller that
      will be tested (the PD gains chosen for #90 and P9-fit v0 for #91):
      `python3 p9_trials.py holds --out holds_pd --gyro z+ --sign 1 --controller pd --kp KP --kd KD --zero Z`
      `python3 p9_trials.py holds --out holds_ppo --gyro z+ --sign 1 --controller ppo --actor p9_fit_actor.npz --zero Z`
      (Z = the zero measured before the releases.) Type `SUPPLY OFF`; enter the inclinometer reading at the zero pose,
      then hold the arm still at the zero pose, about +5 deg and about -5 deg from it, entering the inclinometer reading
      each time. Each hold logs 200 readings (2 s) of the lean, gyro rate and the controller's command, which is
      computed but never sent. Expected (documented under #84 on 2026-12-12): positive lean -> positive command,
      negative lean -> negative command.
- [ ] **#85, no disassembly:** a photo of any marking on the motor; one kitchen-scale reading under the wheel end with
      the arm held level, plus the pivot-to-contact distance (ruler or caliper); the supply's current-limit setting and
      voltage. Optional: weigh any spare identical part (motor, M8 nut) if one exists.

## D. Powered trials - only after the #89 confirmation and a filled approval file
- [ ] The team's #89 confirmation is POSTED as a comment on #89 before the first powered trial: its GitHub time stamp
      is the cut-off (trials started earlier, even the same day, never count).
- [ ] The Pi is online with synchronised time: `timedatectl` shows "System clock synchronized: yes". `p9_trials.py`
      refuses powered trials otherwise (a Pi has no battery clock, so trial times could not be trusted).
- [ ] Copy `p9/pi/SAFETY_APPROVAL_TEMPLATE.toml` to `approval_DATE.toml`; fill it after B on the day of the trials
      (current limit <= 5 A, max_duty, cutoff <= 20 deg, `powered_trials = true`, `exploration = false`). Keep it
      unchanged afterwards: the checker verifies its sha256 and that its date is the trials' date. A session that runs
      past midnight stops (the approval is for one day).
- [ ] Run inside `tmux` (or keep the SSH session stable): if the session drops, the script stops the motor, but the
      hardware emergency stop remains the real protection.
- [ ] Zero = the release-measured balance point (pass `--zero`).
- [ ] **#90 baseline first, at least 5 PD trials:** `python3 p9_trials.py trials --out trials --sign 1 --gyro z+
      --approval approval_DATE.toml --controller pd --kp KP --kd KD --zero Z --n 5`. Gains are a team decision: the
      script defaults (Kp 3.0, Kd 0.25) fell after 1.7 s on 12-09 and within about 1 s in simulation. #90 counts
      trials of ONE set of gains: changing gains starts a new count.
- [ ] **#91, at least 5 PPO trials (P9-fit v0, frozen):** same command with `--controller ppo --actor
      p9_fit_actor.npz --n 5`. Each trial needs `GO <n>` typed at the terminal; anything else stops with the motor off.
- [ ] These >= 10 runs, both command directions, at 100 Hz with the gyro rate, are the #86 motor data.
- [ ] Limits: `--max-duty` / `--cutoff-deg` can only lower the approval's limits (values <= 0 are refused);
      `--seconds` <= 60, `--n` <= 20; the script stops when the motor heat budget (240 duty-seconds in 10 min) is used.
- [ ] Optional, team decision: the v0 vs v1 A/B round with `p9_learn.py`; its trials do not record the clock and
      device checks, so they do not count for #86 or #90-#92.
- [ ] Between trials: touch-check motor temperature; stop on scraping noise, smell, wobble or a loose part.
- [ ] Exploration (learning trials) only if the team explicitly approves `exploration = true`.

## E. After
- [ ] Copy `releases/`, `holds_*/`, `trials/` (and any session folder) and `approval_DATE.toml` off the Pi unedited,
      including every `.json` and `.provenance.json` next to the CSV files (without them a log is UNLABELLED and is
      left out of the analysis).
- [ ] `python scripts/p9_check_trials.py holds holds_pd holds_ppo` (#82, #84).
- [ ] `python scripts/p9_check_trials.py trials trials --approval approval_DATE.toml --confirmed-89 TIME
      --confirmed-89-ref LINK` (#86 data, #90, #91, #92 per controller). TIME is the #89 comment's time with its time
      zone (e.g. 2026-12-22T10:15:00Z); a date alone is refused. Without the approval file, time and link no trial counts.
- [ ] `python scripts/p9_analyze_logs.py --dir DIR` with the releases and the trials (identification, #87 timing,
      #88 held-out prediction check). Trials from before the #89 confirmation never count for #86 or #90-#92.
