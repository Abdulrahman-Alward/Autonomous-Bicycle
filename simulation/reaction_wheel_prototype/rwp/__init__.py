"""rwp: physics-only simulator of the reaction-wheel balancing prototype (issue #51, phase 1).

All outputs are SIMULATION results. Until prototype values are measured, the
prototype parameter set is ILLUSTRATIVE (see params/illustrative_v0.toml).
"""
from .analytic import fall_time, spinup, theta_linear, theta_step
from .dynamics import accelerations, derivatives, energy, momentum
from .linearize import linearize, numeric_jacobian
from .motor import MODES, motor_output, torque, torque_envelope
from .params import Params, load
from .simulate import Schedule, StepSimulator, Trajectory, simulate

__all__ = [
    "Params", "load", "MODES", "motor_output", "torque", "torque_envelope",
    "accelerations", "derivatives", "energy", "momentum", "linearize", "numeric_jacobian",
    "Schedule", "Trajectory", "simulate", "StepSimulator",
    "fall_time", "theta_linear", "theta_step", "spinup",
]
