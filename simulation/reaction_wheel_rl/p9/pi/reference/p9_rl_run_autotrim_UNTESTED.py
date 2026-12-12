#!/usr/bin/env python3
"""p9_rl_run.py - run the P9-fitted PPO policy ON THE PI (numpy only, no PC, no torch).

Policy: "P9-fit v0" = Mohammad's PPO v2 pipeline (same physics, reward B, delay model, hyperparameters),
retrained on ESTIMATED P9 parameters (CAD mass properties + generic RS-775 values) WITHOUT a wheel-speed input.
SIMULATION-TRAINED, NOT HARDWARE-VALIDATED. PPO v2 seed 2 is not modified or used here.

Files needed in the same folder:  p9_balance.py  (IMU + motor code)   p9_fit_actor.npz  (policy weights)

  python3 p9_rl_run.py gyrocheck            # motor off: finds which gyro axis/sign matches the lean (do once)
  python3 p9_rl_run.py run --sign 1 --gyro z+   # balance (sign from 'p9_balance.py pulse', gyro from gyrocheck)
  --trim K   slow auto-trim of the zero (deg per duty-second, default 1.0, 0 = off): if the average command
             leans one way, the zero is nudged until it averages 0 - stops the wheel winding up. Limited to +-4 deg.
  --zero D   use a fixed zero (deg) instead of measuring it at start

Observation (exactly as in training): [theta/0.349, theta_dot/5, u(k-1), u(k-2), u(k-3)], clipped to +-5
  theta     = lean from the gravity vector minus the zero measured at start (rad)
  theta_dot = BNO055 gyro (rad/s), axis and sign from gyrocheck
  u(k-i)    = the commands actually SENT (after the duty limit), newest first
Command u in [-1,1] = PWM duty; motor duty = sign * u.  Ctrl+C = motor off.
"""
import argparse, csv, math, struct, sys, time
import numpy as np
import p9_balance as pb

THETA_SCALE = math.radians(20.0)     # nominal theta_max of p9_estimate_v0 (training normalisation)
THETA_DOT_SCALE = 5.0
OBS_CLIP = 5.0
HISTORY = 3
DT = 0.01                            # 100 Hz, as trained


class Actor:
    def __init__(self, path="p9_fit_actor.npz"):
        d = np.load(path, allow_pickle=False)
        n = sum(1 for k in d.files if k.startswith("W"))
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)]
        self.acts = [str(a) for a in d["activations"]]
        self.out = (d["out_W"], d["out_b"])
        if self.layers[0][0].shape[1] != 2 + HISTORY:
            raise SystemExit(f"{path}: expected a {2 + HISTORY}-input policy, got {self.layers[0][0].shape[1]}")

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        for (W, b), a in zip(self.layers, self.acts):
            x = W @ x + b
            x = np.tanh(x) if a == "tanh" else np.maximum(x, 0.0)
        return float(np.clip((self.out[0] @ x + self.out[1])[0], -1.0, 1.0))


def gyro(imu):
    gx, gy, gz = struct.unpack("<hhh", imu.read(0x14, 6))
    k = math.radians(1 / 16.0)                       # 1 LSB = 1/16 deg/s -> rad/s
    return {"x": gx * k, "y": gy * k, "z": gz * k}


def gyrocheck(imu):
    print("Motor stays OFF. Rock the arm slowly left-right by hand for 6 s (about +-15 deg)...")
    time.sleep(1)
    rows, prev, t0 = [], pb.lean(imu), time.time()
    tp = t0
    while time.time() - t0 < 6:
        g = gyro(imu); ln = pb.lean(imu); t = time.time()
        rows.append((pb.wrap(ln - prev) * math.pi / 180 / max(t - tp, 1e-3), g)); prev, tp = ln, t
        time.sleep(0.01)
    d = np.array([r[0] for r in rows])
    best = None
    for ax in "xyz":
        gv = np.array([r[1][ax] for r in rows])
        c = float(np.corrcoef(d, gv)[0, 1]) if gv.std() > 1e-6 else 0.0
        print(f"  gyro {ax}: correlation with lean rate {c:+.2f}")
        if best is None or abs(c) > abs(best[1]):
            best = (ax, c)
    if abs(best[1]) < 0.6:
        print("No clear match - rock the arm more and repeat.")
    else:
        print(f"=> use  --gyro {best[0]}{'+' if best[1] > 0 else '-'}")


def run(imu, motor, a):
    actor = Actor(a.model)
    ax, gs = a.gyro[0], (1.0 if a.gyro[1] == "+" else -1.0)
    print("P9-fit v0 PPO (simulation-trained on ESTIMATED parameters, not hardware-validated)")
    print(f"sign={a.sign} gyro={a.gyro} max_duty={a.max_duty} cutoff={a.cutoff} deg")
    if a.zero is None:
        input("Hold the arm at its balance point, keep it still. Enter = measure zero...")
        vals = [pb.lean(imu) for _ in range(100)]
        zero = pb.wrap(sum(pb.wrap(v - vals[0]) for v in vals) / len(vals) + vals[0])
    else:
        input(f"Fixed zero {a.zero:.2f} deg. Hold the arm upright. Enter = start countdown...")
        zero = a.zero
    print(f"zero = {zero:.2f} deg, trim {a.trim}. 3 s - release gently at GO, keep a hand ready.")
    for k in (3, 2, 1):
        print(k); time.sleep(1)
    print("GO")
    log = open(f"rl_{time.strftime('%H%M%S')}.csv", "w", newline="")
    w = csv.writer(log); w.writerow(["t_s", "lean_deg", "rate_rad_s", "raw", "sent", "loop_ms", "trim_deg"])
    hist = [0.0] * HISTORY
    trim = 0.0
    t_start = time.time(); nxt = t_start; reason = "time limit"
    try:
        while True:
            nxt += DT
            t0 = time.time()
            th = math.radians(pb.wrap(pb.lean(imu) - zero - trim))
            thd = gs * gyro(imu)[ax]
            t = t0 - t_start
            if abs(math.degrees(th)) > a.cutoff:
                reason = f"lean {math.degrees(th):+.1f} deg beyond cutoff"; break
            if t > a.seconds:
                break
            obs = np.clip(np.array([th / THETA_SCALE, thd / THETA_DOT_SCALE, *hist], np.float32), -OBS_CLIP, OBS_CLIP)
            raw = actor(obs)
            sent = max(-a.max_duty, min(a.max_duty, raw))
            motor.set(a.sign * sent)
            hist = [sent] + hist[:-1]
            trim = max(-4.0, min(4.0, trim - a.trim * sent * DT))
            w.writerow([f"{t:.3f}", f"{math.degrees(th):.3f}", f"{thd:.3f}", f"{raw:+.3f}", f"{sent:+.3f}",
                        f"{1e3 * (time.time() - t0):.1f}", f"{trim:+.3f}"])
            sl = nxt - time.time()
            if sl > 0:
                time.sleep(sl)
            else:
                nxt = time.time()                       # overran: do not try to catch up
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    finally:
        motor.stop(); log.close()
    print(f"stopped: {reason}. Ran {time.time() - t_start:.1f} s. Final trim {trim:+.2f} deg "
          f"(true balance ~ {zero + trim:.2f} deg). Log: {log.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gyrocheck", "run"])
    ap.add_argument("--sign", type=int, choices=[1, -1], default=1)
    ap.add_argument("--gyro", default="z+", choices=[f"{x}{s}" for x in "xyz" for s in "+-"])
    ap.add_argument("--max-duty", type=float, default=1.0)
    ap.add_argument("--cutoff", type=float, default=20.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--model", default="p9_fit_actor.npz")
    ap.add_argument("--trim", type=float, default=1.0)
    ap.add_argument("--zero", type=float, default=None)
    a = ap.parse_args()
    a.max_duty = min(a.max_duty, 1.0)
    pb.MAX_DUTY = a.max_duty
    imu = pb.BNO055UART(); imu.start()
    if a.mode == "gyrocheck":
        gyrocheck(imu); return
    motor = pb.Motor()
    try:
        run(imu, motor, a)
    finally:
        motor.stop()


if __name__ == "__main__":
    main()
