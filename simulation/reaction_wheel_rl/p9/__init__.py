"""P9 tabletop reaction-wheel pendulum: integration of the P9-fit v0 controller (Abdulrahman, 2026-12-10).

Offline (PC) side. The Raspberry Pi scripts are in p9/pi/ and need numpy only.
rwrl/ and rwp/ are used unchanged (their source hashes are recorded in every run).
"""
from pathlib import Path

P9_DIR = Path(__file__).resolve().parent
PI_DIR = P9_DIR / "pi"
RL_DIR = P9_DIR.parent
V0_RUN = RL_DIR / "runs" / "ppo" / "p9_fit_v0" / "seed_0"
V0_BEST = V0_RUN / "best.zip"
V0_ACTOR = V0_RUN / "export" / "actor.npz"


def pi_module(name):
    """Import a numpy-only module from p9/pi (they are plain scripts there, not a package)."""
    import importlib.util
    import sys
    key = f"p9_pi_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, PI_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod
