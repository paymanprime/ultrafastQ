"""Shot-intensity laws of BSV sources: Schmidt weights and pump-depletion saturation at fixed mean."""
import numpy as np

from ultrafastq.bsv_source import (
    effective_mode_number,
    g2_of,
    geometric_weights,
    grid_weights,
    intensity_samples,
    saturate,
    saturation_scale_for_g2,
)


def test_geometric_weights_have_the_requested_mode_number():
    for k in (1.0, 1.5, 3.0, 10.0):
        assert abs(effective_mode_number(geometric_weights(k)) - k) < 1e-4


def test_equal_and_geometric_laws_have_g2_one_plus_two_over_k():
    for k in (1.0, 1.5, 3.0):
        for w in ("equal", "geometric"):
            x = intensity_samples(2.0, k_eff=k, weights=w, n=400000, seed=1)
            assert abs(x.mean() - 2.0) < 1e-9
            assert abs(g2_of(x) - (1.0 + 2.0 / k)) < 0.03


def test_geometric_weights_give_a_heavier_tail_than_gamma_at_the_same_k():
    eq = intensity_samples(1.0, k_eff=3.0, weights="equal", n=400000)
    geo = intensity_samples(1.0, k_eff=3.0, weights="geometric", n=400000, seed=2)
    assert np.quantile(geo, 0.9999) > np.quantile(eq, 0.9999)


def test_saturation_reaches_the_target_g2_at_fixed_mean():
    base = intensity_samples(1.0, k_eff=1.0, n=200000)
    for g in (2.5, 2.0):
        s = saturation_scale_for_g2(g, base)
        y = saturate(base, s)
        assert abs(y.mean() - 1.0) < 1e-12 and abs(g2_of(y) - g) < 1e-4
    assert saturation_scale_for_g2(3.5, base) == float("inf")


def test_grid_weights_sum_to_one_and_reproduce_a_grid_point():
    grid = np.geomspace(1.0, 100.0, 11)
    w = grid_weights(grid, np.full(10, grid[4]))
    assert abs(w.sum() - 1.0) < 1e-12 and abs(w[4] - 1.0) < 1e-12
