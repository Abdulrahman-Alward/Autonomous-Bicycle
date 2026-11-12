import numpy as np
import pytest

from rwrl.compare import across_seeds, high_freq_share, mcnemar_exact, paired_bootstrap, paired_success
from rwrl.evaluate import EpisodeResult


def test_mcnemar_known_values():
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)


def _res(seed, success, tv):
    z = np.zeros(2)
    r = EpisodeResult("x", seed, {"i": seed}, z, z, z, z, z[:1], z[:1], z[:1], np.zeros(1, bool), z[:1], z[:1], z[:1],
                      not success)
    r.metrics = {"success": success, "total_variation_per_s": tv}
    return r


def test_paired_statistics():
    a = [_res(i, True, 5.0 + 0.01 * i) for i in range(40)]
    b = [_res(i, i % 4 != 0, 8.0 + 0.01 * i) for i in range(40)]
    s = paired_success(a, b)
    assert s["pairs"] == 40 and s["a_only"] == 10 and s["b_only"] == 0 and s["p_value"] < 0.01
    d = paired_bootstrap(a, b, "total_variation_per_s")
    assert d["n"] == 30 and d["median_diff"] == pytest.approx(-3.0) and d["ci95"][0] <= -3.0 <= d["ci95"][1]


def test_across_seeds_and_hf_share():
    agg = across_seeds([0.9, 0.8, 1.0])
    assert agg["mean"] == pytest.approx(0.9) and agg["min"] == 0.8 and agg["n_seeds"] == 3
    t = np.arange(1000) * 0.01
    assert high_freq_share(np.sin(2 * np.pi * 2 * t), 0.01) < 0.01
    assert high_freq_share(np.where(np.arange(1000) % 2, 1.0, -1.0), 0.01) > 0.99
