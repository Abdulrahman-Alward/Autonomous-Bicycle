"""Actuator chain between the policy output and the simulator command.

    action a in [-1, 1]  ->  clip  ->  delay FIFO (d steps)  ->  deadband  ->  optional lag
                         ->  PWM duty (voltage mode) or a * tau_max_nominal (torque mode)

The motor's current and back-EMF limits are applied afterwards by rwp itself.
The deadband shifts small commands to zero (sign(a) * max(0, |a| - d0)); it is
a stand-in for static friction, which rwp does not model.
"""
from __future__ import annotations

import math
from collections import deque


class Actuator:
    def __init__(self, dt: float):
        self.dt = dt
        self.reset(delay=0, deadband=0.0, lag_tau=0.0)

    def reset(self, delay: int, deadband: float, lag_tau: float):
        if delay < 0 or not 0 <= deadband < 1 or lag_tau < 0:
            raise ValueError("invalid actuator settings")
        self.delay, self.deadband, self.lag_tau = int(delay), float(deadband), float(lag_tau)
        self.fifo = deque([0.0] * self.delay)
        self.filtered = 0.0

    def apply(self, a: float) -> float:
        """Push the new action, return the normalised command that acts during this step."""
        if not math.isfinite(a):
            raise ValueError(f"non-finite action {a!r}")
        a = min(1.0, max(-1.0, a))
        self.fifo.append(a)
        u = self.fifo.popleft()
        if self.deadband:
            u = math.copysign(max(0.0, abs(u) - self.deadband), u)
        if self.lag_tau:
            self.filtered += (u - self.filtered) * (1 - math.exp(-self.dt / self.lag_tau))
            u = self.filtered
        return u

    @property
    def pending(self):
        """Commands already sent but not yet applied (oldest first)."""
        return list(self.fifo)
