#!/usr/bin/env python3
"""P9 motor-only test (no IMU): Raspberry Pi -> BTS7960 -> 775 motor.

Pins: GPIO12 (pin 32) -> RPWM, GPIO13 (pin 33) -> LPWM, GPIO5 (pin 29) -> R_EN, GPIO6 (pin 31) -> L_EN,
      driver VCC -> pin 2 (5 V), driver GND -> pin 6.
Bench supply 12 V, current limit 3 A, output ON. Stand clear of the wheel's plane.
Run with the system Python:  python3 motor_only_test.py      Ctrl+C = motor off.
"""
import subprocess, time
from gpiozero import PWMOutputDevice, DigitalOutputDevice

STEPS = [0.2, 0.35, 0.5, 0.7]   # duty levels tried in each direction
ON_S = 1.5                      # seconds at each level

r = PWMOutputDevice(12, frequency=1000, initial_value=0)
l = PWMOutputDevice(13, frequency=1000, initial_value=0)
class _EN:
    def __init__(self):
        self.a = DigitalOutputDevice(5, initial_value=False)   # R_EN, pin 29
        self.b = DigitalOutputDevice(6, initial_value=False)   # L_EN, pin 31
    def on(self): self.a.on(); self.b.on()
    def off(self): self.a.off(); self.b.off()
en = _EN()

def off():
    r.value = 0; l.value = 0; en.off()

def level(pin):
    try:
        out = subprocess.run(["pinctrl", "get", str(pin)], capture_output=True, text=True).stdout
        return "HIGH" if "| hi" in out else "LOW" if "| lo" in out else out.strip()
    except Exception as e:
        return f"? ({e})"

def pin_check():
    print("\n[1] Pi pin check (motor cannot spin: PWM pins stay low)")
    en.on(); time.sleep(0.05)
    print(f"    R_EN GPIO5 (pin 29) set ON  -> reads {level(5)}   (want HIGH)")
    print(f"    L_EN GPIO6 (pin 31) set ON  -> reads {level(6)}   (want HIGH)")
    en.off(); time.sleep(0.05)
    print(f"    R_EN GPIO5 (pin 29) set OFF -> reads {level(5)}   (want LOW)")
    print(f"    L_EN GPIO6 (pin 31) set OFF -> reads {level(6)}   (want LOW)")
    print(f"    RPWM GPIO12 (pin 32) idle   -> reads {level(12)}   (want LOW)")
    print(f"    LPWM GPIO13 (pin 33) idle   -> reads {level(13)}   (want LOW)")

def run_dir(name, dev):
    input(f"\n[{name}] 12 V ON, wheel area clear. Enter = start (watch the supply's current) ...")
    en.on()
    for d in STEPS:
        print(f"    duty {d:.0%} for {ON_S} s ...", flush=True)
        dev.value = d
        time.sleep(ON_S)
        dev.value = 0
        time.sleep(0.8)
    en.off()
    ans = input("    Did the wheel spin? At which duty did it start? (type a note, Enter): ")
    return ans

try:
    pin_check()
    a = run_dir("2  direction A (RPWM)", r)
    time.sleep(1.5)
    b = run_dir("3  direction B (LPWM)", l)
    print("\nSummary")
    print(f"    direction A: {a}")
    print(f"    direction B: {b}")
    print("    If it never spun: note the supply current (0 A = driver not switching; CC = motor stuck).")
except KeyboardInterrupt:
    print("\naborted - motor off")
finally:
    off()
