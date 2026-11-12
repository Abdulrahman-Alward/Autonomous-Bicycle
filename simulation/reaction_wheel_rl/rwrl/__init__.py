"""rwrl: reaction-wheel balancing environment, classical baselines and evaluation (#52, NN3 Phase 1).

Builds on the #51 physics simulator `rwp` (imported read-only from
../reaction_wheel_prototype). All parameters and sensor/actuator settings are
ILLUSTRATIVE until the prototype hardware is confirmed. No RL training here.
"""
from ._rwp import rwp
from .config import clean_overrides, load_config, override
from .env import ENV_ID, ReactionWheelBalanceEnv, apply_impulse, register

__all__ = ["rwp", "load_config", "override", "clean_overrides", "ReactionWheelBalanceEnv", "ENV_ID",
           "apply_impulse", "register"]
