# PPO v2.2-S checkpoint re-selection: NOT ADOPTED, retraining stopped (17 Nov 2026)

**SIMULATION ONLY**, with illustrative prototype parameters. The frozen PPO v2 seed 2 stays the released baseline.
Nothing here approves powered operation.

## Experiment

This re-selected among the 155 existing v2.2 checkpoints, without any retraining (`configs/ppo22s.toml`, frozen
before any episode). The selection rule was aligned with the acceptance gate and anchored to the median of the five
frozen v2 policies on the same episodes.

The protocol was set in advance:
- **Selection episodes:** fresh samples (N) and sensor timing (T) at delays 1-3, 100 episodes each, seeds
  15,300,000+. Plus ±2° bias, 50 episodes each, seeds 15,310,000+.
- **Ranking:** lowest delay-3 oscillation under sensor timing.
- **Fallback:** none. A seed with no passing checkpoint is rejected.
- **Acceptance:** the unchanged v2.2 gate (G0/R1-R5) on separate seeds, 15,400,000+.

## Result

- **Episodes:** 112,000 selection episodes in 2,182 s. I recomputed the selection independently from the raw CSV,
  and it is identical to the saved one.
- **Selection:** every seed was rejected. 80 of the 155 checkpoints passed the balancing step, and 0 passed all
  constraints.
- **Evaluation:** as stated in advance, with no selected checkpoint the evaluation was not run.
- **G0:** fails. **Decision: not adopted. Retraining stops until the end-to-end delay (#87) is measured.**

## Why nothing passed

Oscillation was achievable. Many checkpoints had delay-3 oscillation under sensor timing of 0.07-0.35 strong
reversals/s, against the v2 median of 0.955. But the oscillation gain always came with costs:

| Constraint failed (80 balancing-eligible checkpoints) | Count |
|---|---|
| Energy or wheel speed at delay 1 with fresh samples (S-R4) | 77 |
| ±2° bias: wheel speed or success (S-R5) | 76 |
| Oscillation check against own fresh-sample value (S-A3) | 32 |
| Nominal oscillation or saturation (S-R3) | 28 |
| Not below the v2 median at delay 3 (S-R1b) | 14 |

The closest misses each failed only one constraint:
- seed 30 at 1.8M, 2.0M and 2.4M steps (energy 14.9-21.2 J vs limit 13.1 J);
- seed 31 at 1.1M, 1.3M and 1.4M steps (bias wheel speed or -2° bias success).

**Interpretation.** In this family, lower delay-3 oscillation under sensor timing consistently came with higher energy
at short delay and more wheel-speed build-up under bias. That is a trade-off in the trained policies, not a selection
artefact. The same trade-off appeared in v2.1-W (energy penalty: less oscillation, worse bias wheel speed).

**The frozen v2 policies.** All five fail the delay-3 oscillation check under sensor timing on these episodes. That
gap remains open, and it matters only if the real end-to-end delay is near 3 control steps.

## Files

- **Results:** `results/ppo_v22s/` (freeze, selection, selection episodes, development record, console log).
- **Code:** `ppo22s/`, `scripts/ppo22s.py`, `tests/test_ppo22s.py`.
- **State:** untracked in the PPO v2 development worktree. Nothing is committed.
