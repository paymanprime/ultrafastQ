"""POVMs: ordered pre-channels, adapters, and the jitter-ordering fix."""

import numpy as np
import pytest
from scipy.stats import poisson

from ultrafastq.measure import ClickDetector, PNRDetector, multiplexed_clicks
from ultrafastq.povm import (
    JitterChannel,
    from_click_detector,
    from_heterodyne,
    from_homodyne,
    from_pnr,
    thin,
    time_binned_click_povm,
)
from ultrafastq.states import GaussianState


def test_click_povm_equals_the_multiplexed_model():
    det = ClickDetector(efficiency=0.6, dark_count_prob=0.01)
    pn = poisson.pmf(np.arange(40), 2.0)
    p = from_click_detector(det, 4).probability(pn)
    assert np.allclose(p, multiplexed_clicks(pn, 4, det)["pk"], atol=1e-12) and np.isclose(p.sum(), 1.0)
    ideal = from_click_detector(ClickDetector(efficiency=1.0), 8).probability(pn)
    mean = ideal @ np.arange(9)
    var = ideal @ np.arange(9) ** 2 - mean**2
    q_b = var / (mean * (1 - mean / 8)) - 1.0
    assert abs(q_b) < 2e-3                                                              # coherent light: binomial


def test_jitter_moves_photons_before_the_threshold():
    """Mixing thresholded click probabilities (jitter on the clicks) understates bright bins; the photon-redistribution
    order matches a Monte-Carlo simulation of photons that jitter between bins and are then thresholded."""
    det = ClickDetector(efficiency=0.5, jitter_sigma=0.8)
    means = (0.05, 6.0, 0.05, 0.05)
    bins = [poisson.pmf(np.arange(40), m) for m in means]
    correct = time_binned_click_povm(det, 4).probability(bins)
    on_clicks = time_binned_click_povm(det, 4, jitter_on_clicks=True).probability(bins)
    assert not np.allclose(correct, on_clicks) and correct[1] > 1.5 * on_clicks[1]
    rng = np.random.default_rng(1)
    M = det.bin_mixing_matrix(4)
    n_shots = 60000
    clicks = np.zeros(4)
    for _ in range(n_shots):
        arrived = np.zeros(4)
        for i, m in enumerate(means):
            n = rng.binomial(rng.poisson(m), 0.5)
            if n:
                arrived += rng.multinomial(n, M[i])
        clicks += arrived > 0
    mc = clicks / n_shots
    assert np.allclose(correct, mc, atol=4 * np.sqrt(mc * (1 - mc) / n_shots) + 2e-3)
    assert np.abs(on_clicks - mc).max() > 0.1
    rec = det.time_binned_clicks(bins, n_shots=4000)
    assert abs(rec["click_rate"][1] - correct[1]) < 0.05                    # the detector model uses the physical order


def test_jitter_channel_is_identity_without_mixing_and_conserves_photons():
    pn = [poisson.pmf(np.arange(20), 1.5), poisson.pmf(np.arange(20), 0.2)]
    out = JitterChannel(np.eye(2)).on(pn)
    assert all(np.allclose(a, b) for a, b in zip(out, pn))
    M = np.array([[0.7, 0.3], [0.4, 0.6]])
    out = JitterChannel(M).on(pn)
    means = [p @ np.arange(20) for p in pn]
    assert np.allclose([o @ np.arange(20) for o in out], M.T @ np.array(means), atol=1e-9)
    assert np.isclose(thin(pn[0], 0.5) @ np.arange(20), 0.75)


def test_pnr_and_homodyne_adapters():
    pn = poisson.pmf(np.arange(12), 1.0)
    p = from_pnr(PNRDetector(efficiency=0.9, resolution_sigma=0.0), 11).probability(pn)
    assert np.isclose(p.sum(), 1.0, atol=1e-9) and np.isclose(p @ np.arange(12), 0.9, atol=1e-6)
    smeared = from_pnr(PNRDetector(efficiency=0.9), 11).probability(pn)         # resolution folds at n = 0
    assert np.isclose(smeared.sum(), 1.0, atol=1e-9) and smeared @ np.arange(12) > 0.9
    pov = from_homodyne(0.0, efficiency=0.7)
    st = GaussianState.squeezed_vacuum(0.5)
    p = pov.probability(st)
    grid = pov.outcomes.grid
    dx = grid[1] - grid[0]
    var = np.sum(p * grid**2) * dx / (np.sum(p) * dx)
    assert np.isclose(var, 0.7 * np.exp(-1.0) / 2 + 0.3 * 0.5, atol=1e-4)
    fisher_x = from_homodyne(0.0).fisher(lambda a: GaussianState.vacuum().displaced(a), 1.0)
    fisher_p = from_homodyne(np.pi / 2).fisher(lambda a: GaussianState.vacuum().displaced(a), 1.0)
    assert np.isclose(fisher_x, 4.0, rtol=2e-2) and fisher_p < 1e-6      # x carries sqrt(2) alpha with Var x = 1/2; p nothing
    with pytest.raises(NotImplementedError):
        time_binned_click_povm(ClickDetector(), 2).sample([pn, pn], 3, np.random.default_rng(0))


def test_fisher_of_array_outcomes_includes_the_cell_area():
    """The heterodyne Fisher information (a density on grid x grid) carries the cell area (before, a grid of step 0.1
    gave 450 for the phase of |alpha| = 1.5 instead of 2|alpha|^2 = 4.5), and per-element click probabilities count as
    independent binary outcomes, (dp)^2 / [p (1 - p)]."""
    def fam(phi):
        return GaussianState.coherent(1.5 * np.exp(1j * phi))
    for n in (161, 81):                                                   # independent of the grid step
        assert np.isclose(from_heterodyne(np.linspace(-8, 8, n)).fisher(fam, 0.3), 2 * 1.5**2, rtol=1e-3)
    pov = time_binned_click_povm(ClickDetector(efficiency=0.5), 1)
    F = pov.fisher(lambda m: [poisson.pmf(np.arange(60), m)], 2.0)
    p, dp = 1 - np.exp(-1.0), 0.5 * np.exp(-1.0)                          # P(click) = 1 - exp(-eta m) at m = 2
    assert np.isclose(F, dp**2 / (p * (1 - p)), rtol=1e-4)
