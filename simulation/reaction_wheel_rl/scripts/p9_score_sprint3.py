"""Compare PD and frozen PPO v0 on the same ten nominal P9 releases (#90–#92).

Run with Python 3.11+, numpy and scipy:
    python simulation/reaction_wheel_rl/scripts/p9_score_sprint3.py

CSV output gives seconds from the first to last sample of each longest in-band
streak. The model uses estimated parameters, perfect sensors, no pushes and
one step of actuation delay. This program has no hardware interface.
"""
from __future__ import annotations

import csv
import math
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parents[1]
PROTOTYPE = RL.parent / "reaction_wheel_prototype"
sys.path.insert(0, str(PROTOTYPE))
sys.path.insert(0, str(RL))
from p9.pi.p9_core import Actor, observation
from rwp import StepSimulator, load

DT = 0.01
STARTS_DEG = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)


def longest_in_band(lean_deg):
    """Return seconds in the longest consecutive stretch of equally spaced samples."""
    runs = groupby(lean_deg, key=lambda theta: abs(theta) <= 5.0)
    intervals = (sum(1 for _ in samples) - 1 for inside, samples in runs if inside)
    return max(intervals, default=0) * DT


def rollout(sim, policy, start_deg):
    state = np.array([math.radians(start_deg), 0.0, 0.0, 0.0])
    history = [0.0, 0.0, 0.0]
    lean_deg = [float(start_deg)]
    for _ in range(1000):
        command = policy(state[0], state[1], history)
        state, info = sim.step(state, history[0])
        if not np.isfinite(state).all():
            raise ValueError("Non-finite simulation state")
        history = [command, *history[:2]]
        lean_deg.append(math.degrees(state[0]))
        if info["terminated"]:
            break
    return (len(lean_deg) - 1) * DT, longest_in_band(lean_deg)


def main():
    params = load(PROTOTYPE / "params/p9_estimate_v0.toml")
    sim = StepSimulator(params, mode="voltage", dt=DT, max_substep=0.001)
    actor = Actor(RL / "p9/pi/p9_fit_actor.npz")

    def pd(theta, rate, history):
        return float(np.clip(25 * theta + 1.8 * rate, -1.0, 1.0))

    def ppo(theta, rate, history):
        return actor(observation(theta, rate, history))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["controller", "start_deg", "duration_s", "longest_in_band_s", "met_5s"])
    for name, policy in (("PD", pd), ("PPO_v0", ppo)):
        for start in STARTS_DEG:
            duration, longest = rollout(sim, policy, start)
            writer.writerow([name, start, f"{duration:.2f}", f"{longest:.2f}", int(longest >= 5)])


if __name__ == "__main__":
    main()
