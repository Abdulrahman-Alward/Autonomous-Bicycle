# P9: why fine-tuning did not improve v0, what was changed, and the evidence (2026-12-12)

All results are SIMULATION with ESTIMATED parameters (`p9_estimate_v0.toml`, randomised +-30 %), unless stated.
Hardware evidence is limited to the console transcripts and two log excerpts of 2026-12-10 (the full logs are on the
Raspberry Pi and expected 2026-12-13).

## 1. Root cause

| Observation | Source |
|---|---|
| Hardware: runs 1-2 fell at 22.2 s, run 3 reached the 30 s limit, runs 4-6 (zeros 88.51-93.12 deg) fell at 3.5-6.7 s | console transcripts |
| Hardware, run 1, last 0.4 s: command pinned at -1.000 while the lean went from -0.8 to -18.9 deg (no torque left) | `rl_073543_EXCERPT_last40_rows.csv` |
| Sim, v0, 60 s episodes, no zero error: median survival 13.3 s, 5 % reach 30 s; at the fall the wheel is at 73-78 % of no-load speed and the command saturated ~60 % of the last 2 s | diagnostic, 2026-12-12 |
| Sim, v0, zero error +-2.5 deg: median survival 5.1 s | same |
| A 1 deg zero error saturates the wheel in ~23 s (constant gravity torque integrated by the wheel) | back-of-envelope, matches 22.2 s |

The policy sees lean, rate and its last three commands, never the wheel speed. It was trained and evaluated on 10 s
episodes (wind-up never happened in training), and its discount (gamma 0.995, ~2 s) is much shorter than the 10-25 s
wind-up. Hypotheses for the handoff's flat fine-tuning results, with what the work below showed:

| Hypothesis | Verdict |
|---|---|
| The failure state (wheel speed) is not observable | **Confirmed** (ablation: same training without w_hat improves nothing) |
| Reward without a wheel-speed term rewards holding a biased zero | Addressed (reward B wheel term, using w_hat on the robot) |
| 10 s episodes hide wind-up | Addressed (30 s training episodes, 60 s tests) |
| 40-episode evaluations cannot resolve differences (+-8 pp) | Addressed (200-300 paired episodes, bootstrap CIs, pre-registered rule) |
| Too few samples (~80 k steps) | Contributes: SB3 needed ~1 M steps for a clear gain; the robot learner gets ~50 k per hour |
| Joint gradient clipping let a large critic error shrink the actor step | Fixed in `pi/p9_ppo_np.py` (separate clipping; tested) |

## 2. What was changed

* **Wheel-speed estimate** `w_hat` (`pi/p9_core.py`): first-order low-pass of the SENT duty, tau 1.0 s, in units of
  no-load speed. Correlation with the true wheel speed in simulation: median 0.996. No new sensor. The true motor time
  constant is uncertain (0.4-1.7 s in the training distribution), so the estimate is a scaled, lagged proxy; on the
  robot it is an ESTIMATE, never a measurement.
* **v1 observation** = v0 inputs + w_hat. Warm start pads a zero weight column: the network is exactly v0 at step 0
  (checked: max difference 0.0). Adam state carried over.
* **Training** (`configs/train_p9_fit_v1.toml`): 30 s episodes, zero errors up to 2.5 deg, random pushes (0.15 Hz, up to
  0.012 N m s), lr 1e-4, 2 M steps, seeds 10-12. **Ablation** `p9_fit_v0c`: identical but without w_hat.
* **On-robot learner** (`pi/p9_learn.py`): every trial saved at once (CSV + JSON with SHA-256); on-policy buffer (data
  from an older policy is discarded); updates only with the motor verified off; learner state (weights, Adam, RNG)
  checkpointed atomically and resumed after reboots; candidates promoted only after an ABBA A/B round against the
  incumbent (+2 s margin), rollback with halved learning rate on regression, learning stops after 3 rollbacks; every
  powered trial needs the approval file and a typed `GO <n>`.

## 3. Results on the frozen suite (`configs/p9_eval_v1.toml`, frozen before any candidate was evaluated)

Full table: `runs/p9_eval_v1/results.md` (per-episode data not committed; regenerate with the command in section 5). Paired on identical seeds.

| Policy | 60 s survival | Median balance s | Push recovery | Max lean after push (median) | Handoff 10 s test | Saturated share | 2-8 Hz share |
|---|---|---|---|---|---|---|---|
| v0 (frozen) | 0.010 | 9.5 | 0.453 | 6.4 deg | 0.675 | 0.331 | 0.263 |
| v1 seed 10 / 11 / 12 | 0.200 / 0.215 / 0.250 | 17.8 / 19.1 / 19.8 | 0.607 / 0.610 / 0.590 | 5.7 / 5.7 / 6.0 deg | 0.905 / 0.930 / 0.940 | 0.307 / 0.363 / 0.335 | 0.225 / 0.255 / 0.253 |
| v0c (no w_hat) 10 / 11 / 12 | 0.010 / 0.010 / 0.005 | 9.5 / 9.8 / 10.0 | 0.483 / 0.477 / 0.460 | 6.4 / 5.8 / 6.5 deg | 0.685 (all) | 0.377 / 0.443 / 0.388 | 0.265 / 0.307 / 0.264 |

Decision rule (pre-registered): v1 passes on 3/3 seeds (60 s survival +0.19 to +0.24, CI95 lower bounds +0.135 to
+0.180; push recovery +0.14 to +0.16, no push size worse than v0; saturation, oscillation and the handoff test within
their guards). v0c passes on 0/3. Named policy (highest VALIDATION return): **v1 seed 11** (actor SHA-256
40c564c67d90da30..., learner state `runs/ppo/p9_fit_v1/seed_11/learner_init_best.npz`). Recovery time after a push is
unchanged (median 0.19 s); the gains are in how often a push is survived and in the long horizon.

Limits: v1 reduces wind-up, it does not remove it (the wheel still ends near 75 % of no-load speed, 60 s survival is
~20 %). It replaces v0 as the SIMULATION reference only. **v0 stays the deployed controller** until v1 wins the
operator-authorised hardware A/B round.

## 4. Zero offset and on-robot learning (simulated robots, `scripts/p9_learner_sim_study.py`)

Mean balance time over 40 x 60 s trials on three robots drawn from the training distribution:

| Policy | zero offset 1.5 deg | 0.5 deg | 0 deg |
|---|---|---|---|
| v0 | 5.7 / 5.7 / 8.4 s | 9.5 / 10.0 / 22.0 s | 13.4 / 17.9 / 11.8 s |
| v1 seed 11 | 10.8 / 8.4 / 26.7 s | 24.5 / 24.9 / 60.0 s | 47.8 / 47.5 / 55.4 s |

("0 deg" is the vertical; robot 2's centre of mass is off-axis, so its balance point is not at 0 - which is what the
release test measures.) Learning sessions of 60 trials (default settings, ~1 h of robot time) with a 1.5 deg offset:
4-8 updates per session, A/B rounds mostly inconclusive, final incumbent better than the start on 2 of 6 sessions
(v1 start: 10.8 -> 11.8 s and 26.7 -> 33.9 s); from v0 no measurable gain. Conclusion: correct the zero first
(releases), deploy the better simulation policy through an A/B round, and use on-robot learning for slow refinement.

## 5. Reproduce

```
python scripts/p9_continue_train.py --config configs/train_p9_fit_v1.toml --obs v1 --seed 11 --timesteps 2e6 --run-name p9_fit_v1
python scripts/p9_eval_candidates.py --runs runs/ppo/p9_fit_v1 runs/ppo/p9_fit_v0c
python scripts/p9_learner_sim_study.py
```
(~5 min per training run on 8 cores; evaluation ~3 min; study ~1 min.)
