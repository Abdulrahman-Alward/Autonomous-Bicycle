# On-robot PPO fine-tuning - SEPARATE from P9-fit v0, NEVER RUN ON HARDWARE

Nothing in this folder was used for the 30 s balancing run. The working controller is in `1_model` / `3_deployment`.

## What it is
`p9_rl_finetune.py` keeps training the P9-fit v0 policy with real runs, in one session: waits until the arm is held
upright and still (vs the fixed `--zero`), counts down, runs with exploration noise until a fall (> cutoff) or
`--episode-s`, motor off, repeats; every >= 2048 steps it runs a PPO update on the Pi. numpy only.
* `p9_ppo_np.py` - PPO in numpy (clipped surrogate, GAE, Adam, per-minibatch advantage normalisation, KL early stop).
* `p9_ft_init.npz` - starting point exported from `1_model/best.zip`: actor + critic + log_std (-1.887, std 0.152).
* Real-robot reward = reward B **without** the wheel-speed term and without the equilibrium reference (not observable):
  `0.5 + 0.5 exp(-((theta/3deg)^2 + 0.1 (theta_dot/5)^2 + 0.01 u^2 + 0.05 du^2))`, 0 on a fall.
  The critic was trained on the simulator reward, so the first update trains the critic only (`--critic-warmup 1`).
* Defaults: lr 1e-4 (constant), gamma 0.995, lambda 0.95, clip 0.2, 10 epochs, batch 256, target KL 0.02,
  max grad norm 0.5 applied **separately** to actor and critic (deviation from SB3's joint clipping, see below),
  auto-trim 1.0, max duty 1.0, cutoff 20 deg, rest 3 s, session limit 45 min.
* Safety logic: keeps `actor_best.npz` by the mean run length over the last 3 batches; rolls back to it (and halves
  lr) if that mean drops below 50 % of the best.
* `P9_onrobot_learning.zip` = the exact zip delivered 2026-12-10 13:36 (same 3 files as `source/`).

## Tested (all off-hardware)
* numpy actor/critic vs SB3 `best.zip`: max diff mean 4.9e-7, value 2.0e-5, log-prob 1.2e-4 (`source/parity_ref.npz`).
* Finite-difference gradient check of the full PPO loss: worst relative error 6.5e-6.
* Fake IMU + fake GPIO (mock `serial`/`gpiozero`): automatic start, runs, updates, save, `--resume`, and loading the
  exported actor with `p9_rl_run.py` all worked. Mock files themselves were not kept.
* Stand-in robot (`sim_tests/`): the repo simulator with fixed "truth" parameters deliberately different from the
  training estimates (`p9_truth_test.toml`: K_t 0.0105, R 1.15, tau_c 0.016, J_pivot 0.0115, h 0.122, m 0.66,
  b_w 6e-5, I_w 4.5e-4) and a 1.5 deg zero error, 30 s runs. Starting policy: mean 20.0 s, 55 % reach 30 s.

  | Session | Updates | Result (40 deterministic eval runs) |
  |---|---|---|
  | lr 1e-4 (`session_lr1e-4_40upd`) | 40 | best 18.7 s / 50 %, latest 20.4 s / 60 % |
  | lr 3e-4 (`session_lr3e-4_80upd`) | 80 | best 19.7 s / 52 %, latest 19.2 s / 52 % |

  **No measurable improvement** (differences are within evaluation noise) after the equivalent of roughly 20-45 min
  of balancing. It did not degrade either.

## Bugs found and fixed during testing
1. Joint gradient clipping let large critic errors (value-loss spikes, e.g. 78 in the first test) shrink the actor update to almost
   nothing -> clipping made per network. Both sim sessions above ran **after** this fix (earlier results were overwritten).
2. The ready check used the auto-trimmed zero, which can drift up to 4 deg during a fall -> could wait forever.
   Now checked against the fixed `--zero`. Found with the mock test, after the sim sessions.
3. "Best" was chosen from a single batch (one lucky 30 s run) -> now the mean of the last 3 batches.
Fixes 2 and 3 were made after the two sim sessions, so the shipped `p9_rl_finetune.py` was exercised with them only
against the fake hardware, not in a full simulated session.

## Unverified / open
* Never run on the real P9 - wear (many falls, motor heat with PLA mounts), reward choice and noise level are untested.
* `sim_tests/*.py` have hard-coded `/home/claude/...` paths and import the repo simulator from the training copy.
* Whether real-robot fine-tuning can help at all without a wheel-speed observation is open; the stand-in test
  suggests the policy is limited by what it can observe, not by too little training.

## Usage (if tried)
```bash
python3 p9_rl_finetune.py --sign 1 --gyro z+ --zero 90.3            # new session, outputs in ft_session/
python3 p9_rl_finetune.py --sign 1 --gyro z+ --zero 90.3 --resume   # continue
python3 p9_rl_run.py run --sign 1 --gyro z+ --model ft_session/actor_best.npz   # (auto-trim p9_rl_run.py version)
```
Needs `p9_balance.py` and a `p9_rl_run.py` (for its `gyro()` function) in the same folder.
