#!/usr/bin/env python3
"""p9_rl_finetune.py - keep training the P9 PPO policy ON THE REAL ROBOT, many runs in one session.

Starts from the simulation-trained policy (p9_ft_init.npz = P9-fit v0, Mohammad's PPO v2 pipeline fitted to P9
estimates) and continues PPO with real runs. numpy only - no torch, no PC.

  python3 p9_rl_finetune.py --sign 1 --gyro z+ --zero 90.3            # start a new session
  python3 p9_rl_finetune.py --sign 1 --gyro z+ --zero 90.3 --resume    # continue the last session

How a session goes (no keyboard needed after starting):
  1. Stand the arm upright and hold it still -> it detects that and counts down 2..1..GO -> let go at GO.
  2. It balances (with a little exploration noise) until it falls past the cutoff or hits --episode-s.
  3. Motor off. Stand it up again -> next run starts by itself.
  4. Every ~2048 steps (about 20 s of balancing) it updates the policy (takes a few seconds, motor off).
Ctrl+C at any time = motor off, everything saved.

Saved in ft_session/:  ckpt_latest.npz (resume), actor_latest.npz / actor_best.npz (for p9_rl_run.py --model),
                       episodes.csv (every run), updates.csv (every update), run_XXXX.csv (step logs)
Safety: cutoff angle, motor off between runs, rest time between runs, rollback to the best policy if
performance collapses, session limits. Real-robot reward has no wheel-speed term (no encoder).
"""
import argparse, csv, math, os, time
import numpy as np
from p9_ppo_np import PPO

THETA_SCALE = math.radians(20.0)     # training normalisation (must match the policy)
THETA_DOT_SCALE = 5.0
OBS_CLIP = 5.0
HISTORY = 3
DT = 0.01
# reward B without the wheel-speed term (same weights as training)
R_ALIVE, R_TH, R_WTD, R_TDS, R_WU, R_WDU = 0.5, math.radians(3.0), 0.1, 5.0, 0.01, 0.05


def reward(th, thd, a, a_prev):
    cost = (th / R_TH) ** 2 + R_WTD * (thd / R_TDS) ** 2 + R_WU * a * a + R_WDU * (a - a_prev) ** 2
    return R_ALIVE + (1 - R_ALIVE) * math.exp(-cost)


class RobotEnv:
    """Real P9: BNO055 + BTS7960 through p9_balance.py; same observation as p9_rl_run.py."""

    def __init__(self, a):
        import p9_balance as pb
        from p9_rl_run import gyro
        self.pb, self.gyro, self.a = pb, gyro, a
        pb.MAX_DUTY = min(a.max_duty, 1.0)
        self.imu = pb.BNO055UART(); self.imu.start()
        self.motor = pb.Motor(); self.motor.stop()
        self.ax, self.gs = a.gyro[0], (1.0 if a.gyro[1] == "+" else -1.0)
        self.zero, self.trim = a.zero, 0.0
        self.last_end = 0.0

    def _state(self):
        th = math.radians(self.pb.wrap(self.pb.lean(self.imu) - self.zero - self.trim))
        thd = self.gs * self.gyro(self.imu)[self.ax]
        return th, thd

    def _obs(self, th, thd):
        return np.clip(np.array([th / THETA_SCALE, thd / THETA_DOT_SCALE, *self.hist]), -OBS_CLIP, OBS_CLIP)

    def reset(self):
        self.motor.stop()
        while time.time() - self.last_end < self.a.rest_s:          # let the wheel spin down
            time.sleep(0.05)
        print("\n  stand the arm upright and hold it still ...", flush=True)
        still_since = None
        while True:
            th, thd = self._state()
            raw = self.pb.wrap(self.pb.lean(self.imu) - self.zero)      # vs the fixed zero (trim may have drifted in a fall)
            ok = abs(raw) < self.a.ready_deg and abs(thd) < 0.3
            now = time.time()
            still_since = (still_since or now) if ok else None
            if still_since and now - still_since > 1.0:
                break
            time.sleep(0.02)
        for k in ("2", "1"):
            print(f"  {k}", flush=True); time.sleep(1.0)
            if abs(self.pb.wrap(self.pb.lean(self.imu) - self.zero)) > self.a.ready_deg + 2:
                print("  moved - waiting again"); return self.reset()
        print("  GO - let go", flush=True)
        self.hist = [0.0] * HISTORY
        self.t0 = time.time(); self.nxt = self.t0; self.k = 0
        th, thd = self._state()
        return self._obs(th, thd)

    def step(self, a):
        sent = max(-self.a.max_duty, min(self.a.max_duty, a))
        self.motor.set(self.a.sign * sent)
        a_prev = self.hist[0]
        self.hist = [sent] + self.hist[:-1]
        self.trim = max(-4.0, min(4.0, self.trim - self.a.trim * sent * DT))
        self.nxt += DT
        sl = self.nxt - time.time()
        if sl > 0:
            time.sleep(sl)
        else:
            self.nxt = time.time()
        self.k += 1
        th, thd = self._state()
        fell = abs(math.degrees(th)) > self.a.cutoff
        timeup = self.k * DT >= self.a.episode_s
        r = 0.0 if fell else reward(th, thd, sent, a_prev)
        if fell or timeup:
            self.motor.stop(); self.last_end = time.time()
        return self._obs(th, thd), r, fell, timeup, {"th": th, "thd": thd, "sent": sent, "trim": self.trim}

    def close(self):
        self.motor.stop()


def finetune(env, a, log=print):
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, "ckpt_latest.npz")
    if a.resume and os.path.exists(ck):
        params = dict(np.load(ck)); log(f"resumed from {ck}")
        meta = dict(np.load(os.path.join(a.out, "meta.npz")))
        upd, ep_no, best = int(meta["upd"]), int(meta["ep"]), float(meta["best"])
    else:
        params = dict(np.load(a.init)); upd, ep_no, best = 0, 0, -1.0
    ppo = PPO(params, lr=a.lr, epochs=a.epochs, target_kl=a.target_kl, seed=a.seed)
    if best < 0:
        ppo.export_actor(os.path.join(a.out, "actor_best.npz"))
        np.savez(os.path.join(a.out, "ckpt_best.npz"), **ppo.state())
    ep_f = open(os.path.join(a.out, "episodes.csv"), "a", newline=""); epw = csv.writer(ep_f)
    up_f = open(os.path.join(a.out, "updates.csv"), "a", newline=""); upw = csv.writer(up_f)
    if ep_f.tell() == 0:
        epw.writerow(["episode", "update", "seconds", "return", "end", "final_trim_deg"])
        upw.writerow(["update", "steps", "episodes", "mean_ep_s", "value_only", "kl", "clipfrac", "v_loss", "std", "action"])
    t_session = time.time(); total_steps = 0; recent = []
    try:
        while True:
            O, A, LP, V, R, TERM, BOOT, lens = [], [], [], [], [], [], [], []
            while len(O) < a.batch_steps:
                if a.max_episodes and ep_no >= a.max_episodes:
                    raise StopIteration("episode limit")
                if time.time() - t_session > a.max_minutes * 60:
                    raise StopIteration("time limit")
                o = env.reset(); ep_no += 1; ret = 0.0; steps = []
                while True:
                    act, lp, v, mu = ppo.act(o)
                    o2, r, term, trunc, info = env.step(act)
                    O.append(o); A.append(act); LP.append(lp); V.append(v); R.append(r); TERM.append(term)
                    BOOT.append(ppo.value(o2) if (trunc and not term) else None)
                    steps.append(info); ret += r; o = o2
                    if term or trunc:
                        break
                if not (TERM[-1] or BOOT[-1] is not None):
                    BOOT[-1] = ppo.value(o)
                L = len(steps) * DT; lens.append(L); total_steps += len(steps)
                end = "fell" if TERM[-1] else "time"
                log(f"  run {ep_no}: {L:.1f} s ({end}), return {ret:.0f}")
                epw.writerow([ep_no, upd, f"{L:.2f}", f"{ret:.1f}", end, f"{steps[-1].get('trim', 0):+.2f}"]); ep_f.flush()
                if a.save_steps:
                    with open(os.path.join(a.out, f"run_{ep_no:04d}.csv"), "w", newline="") as f:
                        w = csv.writer(f); w.writerow(["k", "theta_deg", "theta_dot", "sent", "trim_deg"])
                        for k, s in enumerate(steps):
                            w.writerow([k, f"{math.degrees(s['th']):.3f}", f"{s['thd']:.3f}", f"{s['sent']:+.3f}", f"{s.get('trim', 0):+.3f}"])
            if BOOT[-1] is None and not TERM[-1]:
                BOOT[-1] = V[-1]
            adv, rets = ppo.gae(R, V, TERM, BOOT)
            value_only = upd < a.critic_warmup
            log(f"  updating policy ({len(O)} steps, {'critic only' if value_only else 'actor + critic'}) ...")
            st = ppo.update(np.array(O), np.array(A), np.array(LP), adv, rets, value_only=value_only)
            upd += 1
            recent = (recent + [float(np.mean(lens))])[-3:]
            mean_len = float(np.mean(recent))      # judged over the last 3 batches (one run is too noisy)
            std = float(np.exp(ppo.P["log_std"][0]))
            action = "kept"
            if not value_only and len(recent) == 3 and mean_len > best:
                best = mean_len; action = "new best"
                ppo.export_actor(os.path.join(a.out, "actor_best.npz"))
                np.savez(os.path.join(a.out, "ckpt_best.npz"), **ppo.state())
            elif not value_only and best > 0 and len(recent) == 3 and mean_len < a.rollback * best:
                ppo = PPO(dict(np.load(os.path.join(a.out, "ckpt_best.npz"))), lr=ppo.lr * 0.5,
                          epochs=a.epochs, target_kl=a.target_kl, seed=a.seed + upd)
                action = f"ROLLBACK to best, lr {ppo.lr:.1e}"; recent = []
            log(f"  update {upd}: mean run (last 3 batches) {mean_len:.1f} s (best {max(best, 0):.1f}), kl {st['kl']:.4f}, "
                f"noise std {std:.3f} -> {action}")
            upw.writerow([upd, len(O), len(lens), f"{mean_len:.2f}", int(value_only), f"{st['kl']:.5f}",
                          f"{st['clipfrac']:.3f}", f"{st['v_loss']:.4f}", f"{std:.4f}", action]); up_f.flush()
            ppo.export_actor(os.path.join(a.out, "actor_latest.npz"))
            np.savez(ck, **ppo.state())
            np.savez(os.path.join(a.out, "meta.npz"), upd=upd, ep=ep_no, best=best)
    except (KeyboardInterrupt, StopIteration) as e:
        log(f"\nstopped ({e or 'Ctrl+C'}) - saving")
    finally:
        env.close()
        ep_f.close(); up_f.close()
        np.savez(ck, **ppo.state())
        np.savez(os.path.join(a.out, "meta.npz"), upd=upd, ep=ep_no, best=best)
    return ppo


def build_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign", type=int, choices=[1, -1], required=True)
    ap.add_argument("--gyro", required=True, choices=[f"{x}{s}" for x in "xyz" for s in "+-"])
    ap.add_argument("--zero", type=float, required=True, help="balance angle in deg (e.g. 90.3)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default="p9_ft_init.npz")
    ap.add_argument("--out", default="ft_session")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--batch-steps", type=int, default=2048)
    ap.add_argument("--critic-warmup", type=int, default=1, help="first N updates train the critic only")
    ap.add_argument("--rollback", type=float, default=0.5, help="revert to best if mean run < this x best")
    ap.add_argument("--episode-s", type=float, default=20.0)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=45.0)
    ap.add_argument("--rest-s", type=float, default=3.0)
    ap.add_argument("--ready-deg", type=float, default=3.0)
    ap.add_argument("--cutoff", type=float, default=20.0)
    ap.add_argument("--max-duty", type=float, default=1.0)
    ap.add_argument("--trim", type=float, default=1.0)
    ap.add_argument("--save-steps", action="store_true", help="also save a step log for every run")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = build_args()
    print("P9 on-robot PPO fine-tuning (starts from the simulation-trained P9-fit v0 policy)")
    print(f"sign={a.sign} gyro={a.gyro} zero={a.zero} lr={a.lr} batch={a.batch_steps} steps, "
          f"run limit {a.episode_s} s, session limit {a.max_minutes} min. Ctrl+C = stop + save.")
    finetune(RobotEnv(a), a)
