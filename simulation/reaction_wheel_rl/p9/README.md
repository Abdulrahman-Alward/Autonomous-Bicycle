# P9 tabletop reaction-wheel pendulum: P9-fit v0 integration, continual learning, calibration

P9-fit v0 (Abdulrahman, 2026-12-10) is the first controller that balanced the physical P9: 30.0 s (run 3 of 6, demo
time limit). This folder integrates it with the project's existing simulator (`rwrl`, `rwp`) and hardware-prep tools
(`hwprep`) without changing either. Everything here is SIMULATION-validated unless a section says otherwise; no
powered trial was run for this work.

| What | Where |
|---|---|
| Frozen v0 (never edited; SHA-256 in `SHA256SUMS_v0.txt`, all byte-identical to the handoff zip) | `runs/ppo/p9_fit_v0/seed_0/` (best.zip, export, run.json, validation.csv committed; checkpoints in the backup), `pi/p9_rl_run.py`, `pi/p9_fit_actor.npz`, `pi/p9_balance.py`, `pi/reference/`, `configs/train_p9_fit.toml`, `../reaction_wheel_prototype/params/p9_estimate_v0.toml` |
| Handoff documents and evidence (unchanged copies) | `docs/*_handoff.md`, `evidence/`, `sim_truth/` |
| Shared numpy core (observation, w_hat, reward, actor) used by the Pi and the simulator | `pi/p9_core.py` |
| On-robot learner (sessions, safety gates, A/B promotion, rollback, motor-off release recorder) | `pi/p9_learn.py`, `pi/p9_ppo_np.py`, `pi/SAFETY_APPROVAL_TEMPLATE.toml`, `pi/p9_v0_learner_init*.npz` |
| Simulator wrapper (w_hat input, pushes), robot simulator for the learner | `simenv.py`, `robot_sim.py` |
| Continuation training, frozen evaluation | `../scripts/p9_continue_train.py`, `../configs/train_p9_fit_v1.toml`, `../configs/p9_eval_v1.toml` (+ `.FROZEN.json`), `evaluate.py`, `../scripts/p9_eval_candidates.py` |
| Log import, #92 conversion, system identification | `logs.py`, `sysid.py`, `../scripts/p9_analyze_logs.py`, `../scripts/p9_sysid_validate.py`, `evidence/physical/hardware_runs_2026-12-10.toml` |
| Reports | `docs/P9_CONTINUAL_LEARNING.md`, `docs/P9_SYSID.md`, `docs/HARDWARE_CHECKLIST_2026-12-13.md` |
| Tests | `../tests/test_p9_*.py` |

## Main findings (2026-12-12)

1. **Why fine-tuning showed no improvement: the failure was invisible to the policy.** The hardware runs ended by
   wheel wind-up (command pinned at -1.000 for the last 0.4 s of run 1 while the lean ran away). v0 cannot see wheel
   speed, was trained and evaluated on 10 s episodes, and its reward horizon (~2 s) is far shorter than the 10-25 s
   wind-up caused by a 1-2 deg zero error. More training of the same policy cannot fix an unobservable state.
2. **Fix: a wheel-speed estimate from the sent duty** (first-order filter, tau 1 s, no new sensor) as a 6th input,
   60 s episodes with zero errors up to 2.5 deg and pushes. Continued from v0 (exactly v0 at step 0) for 2 M steps,
   3 seeds. On the frozen suite (paired, identical seeds) all 3 seeds pass the pre-registered rule; the identical
   training WITHOUT the estimate (ablation) improves nothing (0/3).
3. **The zero offset dominates.** In simulation v1 balances 47-55 s on average (47-72 % complete 60 s) with the zero at
   the balance point, but 8-27 s with a 1.5 deg offset. Motor-off releases measure the balance point within 0.03 deg
   (simulation) - the cheapest, non-invasive improvement for tomorrow.
4. **On-robot learning is slow.** In one hour of robot time (60 trials) the learner made 4-8 updates and rarely a
   measurable improvement. It is the mechanism for safe A/B evaluation and slow refinement, not a substitute for
   simulation training.

## Safety gates (enforced in code, tested)

Powered trials on real hardware need ALL of: an approval file dated today with every inspection item confirmed
(`pi/SAFETY_APPROVAL_TEMPLATE.toml`; the shipped template is refused), the interactive console authorizer (an
automatic authorizer is refused on hardware), `exploration = true` for learning trials, and the operator typing
`GO <n>` before each trial. Limits are the stricter of the session and the approval. PPO updates run only with the
motor verified off. The release recorder never drives the motor and requires `SUPPLY OFF` to be typed.

## Seeds

Training `s*10000+i`; validation 900,000+; handoff evaluation 2,000,000/3,000,000; frozen P9 suite 5,000,000-5,299,999;
robot simulator 7,000,000 + seed*10,000 + trial (bounded, checked). The #80 held-out range 4,000,000-4,499,999 is never
used (guarded since 2026-12-12; earlier the same day a diagnostic and the first sysid checks used seeds in that range
with P9 parameters - after the #80 run had completed; no #80 controller was involved).
