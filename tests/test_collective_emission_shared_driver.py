"""Collective emission with a shared quantum driver (CF and IC checks)."""
import numpy as np
import pytest

from ultrafastq.correlations.collective import (
    intrinsic_from_share,
    monte_carlo_emitters,
    shared_driver_intensity,
    shells_intensity,
)
from ultrafastq.theory.laws import get_law


@pytest.mark.parametrize("N", [2, 5, 8])
def test_formula_against_an_explicit_n_emitter_monte_carlo(N):
    """IC: <I> = N E[v] + [N + N(N-1)F] E|m|^2 for a fluctuating driver and emitters at random phases."""
    rng = np.random.default_rng(4)
    m = (1.0 + 0.6 * rng.normal(size=(50, 2))) * np.exp(1j * 0.3 * rng.normal(size=(50, 2)))
    v = 0.4 * np.abs(m) ** 2
    phases = rng.uniform(0, 2 * np.pi, N)
    mc = monte_carlo_emitters(m, v, phases, n_trials=200000, rng=np.random.default_rng(5))
    th = shared_driver_intensity(m, v, n_emitters=N, F=mc["F"])
    assert np.all(np.abs(mc["mean"] - th["total"]) < 4 * mc["se"])


def test_non_fluctuating_driver_laws():
    """CF: one driver sample reproduces s1/[s1 + (1 + (N-1)F)(1 - s1)] with F the pair correlation, which is the paper's
    law s1/[s1 + N F_gain (1 - s1)] exactly once F_gain = [1 + (N-1)F]/N (the normalized coherent gain)."""
    from ultrafastq.correlations.collective import collective_share_pair, gain_from_pair
    s1 = 0.3
    one = np.ones((1, 1))
    for N, F in ((1, 0.7), (10, 0.5), (1000, 0.2)):
        r = shared_driver_intensity(one, intrinsic_from_share(one, s1), n_emitters=N, F=F)
        assert r["share"][0] == pytest.approx(collective_share_pair(s1, N, F), rel=1e-12)
        assert r["share"][0] == pytest.approx(get_law("collective_share_pair").evaluate(s1=s1, n_emitters=N, F=F), rel=1e-12)
        assert r["share"][0] == pytest.approx(get_law("collective_share").evaluate(s1=s1, n_emitters=N, F=gain_from_pair(N, F)), rel=1e-12)


def test_random_phases_keep_the_single_emitter_share():
    """Independent random phases: pair correlation 0 (gain 1/N), and the share stays at s1 in both parametrizations."""
    from ultrafastq.correlations.collective import collective_share_pair, gain_from_pair
    s1 = 0.3
    assert collective_share_pair(s1, 1000, 0.0) == pytest.approx(s1 / (s1 + (1 - s1)))
    assert get_law("collective_share").evaluate(s1=s1, n_emitters=1000, F=gain_from_pair(1000, 0.0)) == pytest.approx(s1)


def test_shared_driver_part_scales_as_the_phase_matching_gain():
    rng = np.random.default_rng(1)
    m = 1.0 + 0.5 * rng.normal(size=(200, 1))
    v = np.full_like(m.real, 0.1)
    a = shared_driver_intensity(m, v, n_emitters=100, F=1.0)
    b = shared_driver_intensity(m, v, n_emitters=200, F=1.0)
    assert b["shared"][0] / a["shared"][0] == pytest.approx(4.0, rel=1e-12)
    assert b["intrinsic"][0] / a["intrinsic"][0] == pytest.approx(2.0, rel=1e-12)
    assert a["share"][0] > shared_driver_intensity(np.full_like(m, m.mean()), v, n_emitters=100, F=1.0)["share"][0]


def test_shells_add_in_intensity():
    rng = np.random.default_rng(2)
    m1, m2 = 1 + 0.2 * rng.normal(size=(30, 1)), 0.5 + 0.1 * rng.normal(size=(30, 1))
    sh = [{"m": m1, "v": 0.05 * np.abs(m1) ** 2, "n_emitters": 50, "F": 0.8}, {"m": m2, "v": 0.05 * np.abs(m2) ** 2, "n_emitters": 120, "F": 0.3}]
    out = shells_intensity(sh)
    assert out["total"][0] == pytest.approx(sum(s["total"][0] for s in out["shells"]), rel=1e-14)
