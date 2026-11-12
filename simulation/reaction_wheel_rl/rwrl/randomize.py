"""Per-episode physical parameter sampling (domain randomisation).

Parameters stay labelled with their #51 status (illustrative): sampled sets are
perturbations of an illustrative set, not prototype data.

The pivot inertia is randomised as J_pivot = m (h^2 + y_c^2) + J_extra * f, so a
sampled set can never have less inertia than its own point-mass CoM term.
"""
from __future__ import annotations

import numpy as np


def sample_params(nominal, cfg: dict, rng: np.random.Generator):
    r = cfg["randomize"]
    if not r["params"]:
        return nominal.with_(y_c=nominal.y_c + rng.uniform(-1, 1) * r["y_c_max"]) if r["y_c_max"] else nominal
    s = r["scale"]
    f = lambda: rng.uniform(1 - s, 1 + s)  # noqa: E731
    lo, hi = r["friction_range"]
    fr = lambda: rng.uniform(lo, hi)  # noqa: E731
    m, h = nominal.m * f(), nominal.h * f()
    y_c = nominal.y_c + rng.uniform(-1, 1) * r["y_c_max"]
    J_extra = (nominal.J_pivot - nominal.m * (nominal.h ** 2 + nominal.y_c ** 2)) * f()
    I_w = nominal.I_w * f()
    J_pivot = max(m * (h ** 2 + y_c ** 2) + J_extra, 1.05 * (I_w + nominal.I_m))
    return nominal.with_(
        m=m, h=h, y_c=y_c, J_pivot=J_pivot, I_w=I_w, K_t=nominal.K_t * f(), R=nominal.R * f(),
        V_s=nominal.V_s * rng.uniform(1 - r["supply_scale"], 1 + r["supply_scale"]),
        b_w=nominal.b_w * fr(), tau_c=nominal.tau_c * fr(), b_p=nominal.b_p * fr())
