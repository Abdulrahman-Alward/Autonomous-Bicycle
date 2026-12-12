#!/usr/bin/env python3
"""motor_test.py - spin the motor in ONE direction only (BTS7960).

Wiring for this test:
  R_EN and L_EN -> driver VCC (always enabled)
  driver VCC    -> Pi pin 2 (5 V),   driver GND -> Pi pin 6
  RPWM          -> Pi pin 32 (GPIO12)   <- this test drives this pin
  LPWM          -> Pi pin 33 (GPIO13)   <- held LOW the whole time
Supply: 12 V, current limit 3 A. Stand clear of the wheel's plane.
Run:  python3 motor_test.py        Ctrl+C = stop immediately.
"""
import time
from gpiozero import PWMOutputDevice, DigitalOutputDevice

lpwm = DigitalOutputDevice(13, initial_value=False)   # must stay LOW for one direction
rpwm = PWMOutputDevice(12, frequency=1000, initial_value=0)

STEPS = [0.2, 0.3, 0.4, 0.5, 0.6]
HOLD_S = 2.0

try:
    input("12 V ON, wheel area clear. Enter = start (Ctrl+C stops)...")
    for d in STEPS:
        print(f"RPWM duty {d:.0%} for {HOLD_S:.0f} s  - watch the wheel and the supply current", flush=True)
        rpwm.value = d
        time.sleep(HOLD_S)
    print("stopping")
except KeyboardInterrupt:
    print("\nstopped by Ctrl+C")
finally:
    rpwm.value = 0
    lpwm.off()
    print("motor off")
