"""Parameter randomisation stays physical, in range, reproducible, and labelled illustrative."""
import numpy as np

import rwrl
from rwrl.randomize import sample_params


def test_samples_in_range_and_physical():
    cfg = rwrl.load_config()
    nom = rwrl.rwp.load(cfg["sim"]["params"])
    rng = np.random.default_rng(0)
    s = cfg["randomize"]["scale"]
    for _ in range(500):
        p = sample_params(nom, cfg, rng)
        assert (1 - s) * nom.m <= p.m <= (1 + s) * nom.m
        assert (1 - s) * nom.K_t <= p.K_t <= (1 + s) * nom.K_t
        assert abs(p.y_c) <= cfg["randomize"]["y_c_max"] + 1e-15
        assert p.J_pivot >= p.m * (p.h ** 2 + p.y_c ** 2)          # never below the point-mass term
        assert 0 <= p.tau_c <= 2 * nom.tau_c + 1e-15
        assert p.status == nom.status and p.role == "prototype-illustrative"


def test_reproducible():
    cfg = rwrl.load_config()
    nom = rwrl.rwp.load(cfg["sim"]["params"])
    a = sample_params(nom, cfg, np.random.default_rng(5))
    b = sample_params(nom, cfg, np.random.default_rng(5))
    assert a == b
