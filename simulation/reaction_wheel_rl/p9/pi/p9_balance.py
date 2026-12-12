#!/usr/bin/env python3
"""P9 standalone balance test - Raspberry Pi 4 + BNO055 (UART) + BTS7960 + 775 motor.

CLASSICAL PD CONTROLLER (baseline), NOT the PPO policy. No wheel-speed sensor is used.
Separate from the team repo; changes nothing there.

Wiring: BNO055 UART on /dev/serial0: VIN+PS1 -> pin 1 (3.3 V), GND -> pin 9, SCL -> pin 8 (Pi TXD), SDA -> pin 10 (Pi RXD).
        BTS7960: RPWM=GPIO12 (pin 32), LPWM=GPIO13 (pin 33), R_EN=GPIO5 (pin 29), L_EN=GPIO6 (pin 31).
Run with the system Python:   python3 p9_balance.py watch | pulse | run
Ctrl+C stops the motor at any time.

  watch  - prints roll and pitch; tilt the arm to see which one changes (motor off)
  pulse  - one short motor pulse to find the correct motor sign (hold arm upright loosely)
  run    - balance attempt (hold upright, release after the countdown)
"""
import argparse, csv, math, struct, sys, time

try:
    import serial
except ImportError:
    sys.exit("pyserial missing: sudo apt install python3-serial")
from gpiozero import PWMOutputDevice, DigitalOutputDevice

# ---------------- settings (edit here or pass on the command line) ----------------
AXIS = "grav"          # grav = lean from gravity vector (works with the board upright); roll/pitch = Euler (legacy)
KP = 3.0               # duty per radian
KD = 0.25              # duty per rad/s
MOTOR_SIGN = 1         # +1 or -1 (find with 'pulse')
MAX_DUTY = 0.40        # hard cap on PWM duty
CUTOFF_DEG = 20.0      # motor off beyond this lean
RUN_SECONDS = 30.0
RATE_HZ = 100
GYRO = ""             # "" = rate from differentiated lean; e.g. "z+" = BNO055 gyro z (find with p9_rl_run.py gyrocheck)
# -----------------------------------------------------------------------------------

class BNO055UART:
    def __init__(self, port="/dev/serial0", baud=115200):
        self.s = serial.Serial(port, baud, timeout=0.05)

    def _write(self, reg, val):
        for _ in range(5):
            self.s.reset_input_buffer()
            self.s.write(bytes([0xAA, 0x00, reg, 1, val]))
            r = self.s.read(2)
            if len(r) == 2 and r[0] == 0xEE and r[1] == 0x01:
                return
            time.sleep(0.01)
        raise IOError(f"BNO055 write failed reg 0x{reg:02x}")

    def read(self, reg, n):
        for _ in range(5):
            self.s.reset_input_buffer()
            self.s.write(bytes([0xAA, 0x01, reg, n]))
            h = self.s.read(2)
            if len(h) == 2 and h[0] == 0xBB and h[1] == n:
                d = self.s.read(n)
                if len(d) == n:
                    return d
            elif len(h) == 2 and h[0] == 0xEE:
                time.sleep(0.002)       # busy -> retry
        raise IOError(f"BNO055 read failed reg 0x{reg:02x}")

    def start(self):
        if self.read(0x00, 1)[0] != 0xA0:
            raise IOError("BNO055 chip id wrong - check wiring / PS1")
        self._write(0x07, 0x00)          # PAGE_ID 0
        self._write(0x3D, 0x00); time.sleep(0.03)   # CONFIG mode
        self._write(0x3D, 0x08); time.sleep(0.03)   # IMU mode (accel+gyro fusion)

    def gravity(self):
        gx, gy, gz = struct.unpack("<hhh", self.read(0x2E, 6))
        return gx / 100.0, gy / 100.0, gz / 100.0   # m/s^2

    def gyro(self):
        gx, gy, gz = struct.unpack("<hhh", self.read(0x14, 6))
        return {"x": gx / 16.0, "y": gy / 16.0, "z": gz / 16.0}   # deg/s

    def euler(self):
        h, r, p = struct.unpack("<hhh", self.read(0x1A, 6))
        return h / 16.0, r / 16.0, p / 16.0      # degrees


class Motor:
    def __init__(self):
        self.r = PWMOutputDevice(12, frequency=1000, initial_value=0)
        self.l = PWMOutputDevice(13, frequency=1000, initial_value=0)
        self.en_r = DigitalOutputDevice(5, initial_value=False)   # R_EN pin 29
        self.en_l = DigitalOutputDevice(6, initial_value=False)   # L_EN pin 31

    def set(self, u):
        u = max(-MAX_DUTY, min(MAX_DUTY, u))
        self.en_r.on(); self.en_l.on()
        if u >= 0:
            self.l.value = 0; self.r.value = u
        else:
            self.r.value = 0; self.l.value = -u

    def stop(self):
        self.r.value = 0; self.l.value = 0; self.en_r.off(); self.en_l.off()


def lean(imu):
    if AXIS == "grav":
        gx, gy, _ = imu.gravity()
        return math.degrees(math.atan2(gx, gy))
    _, r, p = imu.euler()
    return r if AXIS == "roll" else p


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def do_watch(imu):
    print("Tilt the arm left/right. 'lean' should change smoothly, about 1 deg per deg of tilt. Ctrl+C to stop.")
    while True:
        gx, gy, gz = imu.gravity()
        ln = math.degrees(math.atan2(gx, gy))
        print(f"lean {ln:8.2f} deg   (gravity x {gx:6.2f}  y {gy:6.2f}  z {gz:6.2f})   ", end="\r")
        time.sleep(0.1)


def do_pulse(imu, motor):
    input("Hold the arm upright LOOSELY (fingertips), wheel area clear, 12 V ON. Enter = pulse...")
    a0 = lean(imu)
    motor.set(0.30)
    time.sleep(0.3)
    motor.stop()
    time.sleep(0.15)
    d = wrap(lean(imu) - a0)
    print(f"lean change after + pulse: {d:+.2f} deg")
    if abs(d) < 0.3:
        print("too small to tell - hold more loosely and repeat")
    else:
        sign = 1 if d < 0 else -1
        print(f"=> set MOTOR_SIGN = {sign}   (a + pulse must push the arm toward NEGATIVE lean when sign=+1)")


def do_run(imu, motor):
    print(f"GYRO={GYRO or 'off'} AXIS={AXIS} KP={KP} KD={KD} SIGN={MOTOR_SIGN} MAX_DUTY={MAX_DUTY} CUTOFF={CUTOFF_DEG} deg")
    input("Hold the arm at its balance point, keep it still. Enter = measure zero...")
    vals = []
    for _ in range(100):
        vals.append(lean(imu)); time.sleep(0.01)
    ref = vals[0]
    zero = wrap(sum(wrap(v - ref) for v in vals) / len(vals) + ref)
    print(f"zero = {zero:.2f} deg. Starting in 3 s - release gently at GO, keep a hand ready to catch.")
    for k in (3, 2, 1):
        print(k); time.sleep(1)
    print("GO")
    log = open(f"balance_{time.strftime('%H%M%S')}.csv", "w", newline="")
    w = csv.writer(log); w.writerow(["t_s", "lean_deg", "rate_dps", "duty"])
    dt = 1.0 / RATE_HZ
    prev = wrap(lean(imu) - zero); rate = 0.0
    t_start = time.time(); nxt = t_start
    reason = "time limit"
    try:
        while True:
            nxt += dt
            th = wrap(lean(imu) - zero)
            if GYRO:
                rate = (1 if GYRO[1] == "+" else -1) * imu.gyro()[GYRO[0]]
            else:
                rate = 0.7 * rate + 0.3 * (th - prev) / dt
            prev = th
            t = time.time() - t_start
            if abs(th) > CUTOFF_DEG:
                reason = f"lean {th:+.1f} deg beyond cutoff"; break
            if t > RUN_SECONDS:
                break
            u = MOTOR_SIGN * (KP * th * 0.0174533 + KD * rate * 0.0174533)
            motor.set(u)
            w.writerow([f"{t:.3f}", f"{th:.3f}", f"{rate:.2f}", f"{max(-MAX_DUTY, min(MAX_DUTY, u)):.3f}"])
            sl = nxt - time.time()
            if sl > 0:
                time.sleep(sl)
    finally:
        motor.stop(); log.close()
    print(f"stopped: {reason}. Ran {time.time() - t_start:.1f} s. Log: {log.name}")


def main():
    global AXIS, KP, KD, MOTOR_SIGN, MAX_DUTY, GYRO
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["watch", "pulse", "run"])
    ap.add_argument("--axis", choices=["grav", "roll", "pitch"], default=AXIS)
    ap.add_argument("--kp", type=float, default=KP)
    ap.add_argument("--kd", type=float, default=KD)
    ap.add_argument("--sign", type=int, choices=[1, -1], default=MOTOR_SIGN)
    ap.add_argument("--max-duty", type=float, default=MAX_DUTY)
    ap.add_argument("--gyro", default=GYRO, choices=["", "x+", "x-", "y+", "y-", "z+", "z-"])
    a = ap.parse_args()
    AXIS, KP, KD, MOTOR_SIGN, MAX_DUTY, GYRO = a.axis, a.kp, a.kd, a.sign, min(a.max_duty, 1.0), a.gyro
    imu = BNO055UART(); imu.start()
    if a.mode == "watch":
        try: do_watch(imu)
        except KeyboardInterrupt: print()
        return
    motor = Motor()
    try:
        do_pulse(imu, motor) if a.mode == "pulse" else do_run(imu, motor)
    except KeyboardInterrupt:
        print("\naborted")
    finally:
        motor.stop()


if __name__ == "__main__":
    main()
