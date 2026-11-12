"""Build controllers from picklable specs, so evaluations can run in worker processes.

A spec is (name, kind, kwargs). Every controller is built from design-time
information (the env's nominal parameters and layout) or from a saved policy file.
"""
from __future__ import annotations

from .controllers import LQGController, LowPassLQR, LQRController, PDController
from .tuned import tuned_filtered, tuned_lqr_weights


def make_controller(spec, env):
    name, kind, kw = spec
    if kind == "lqr":
        c = LQRController(env, **kw)
    elif kind == "pd":
        c = PDController(env, **kw)
    elif kind == "lqr_lowpass":
        c = LowPassLQR(env, **kw)
    elif kind == "lqg":
        c = LQGController(env, **kw)
    elif kind == "ppo_sb3":
        from .rl.policy import PolicyController
        c = PolicyController.load(kw["path"])
    elif kind == "ppo_numpy":
        from .rl.policy import NumpyPolicy
        c = NumpyPolicy.load(kw["npz"])
    else:
        raise ValueError(f"unknown controller kind {kind!r}")
    c.name = name
    return c


def baseline_specs() -> list:
    """Tuned LQR, default LQR, PD, and the filtered baselines (tuned on validation seeds when available)."""
    w = tuned_lqr_weights()
    f = tuned_filtered()
    specs = [("lqr_tuned", "lqr", w), ("lqr_default", "lqr", {}), ("pd", "pd", {}),
             ("lqr_lowpass", "lqr_lowpass", {**w, **f.get("lowpass", {})})]
    specs.append(("lqg", "lqg", {**w, **f.get("lqg", {})}))
    return specs
