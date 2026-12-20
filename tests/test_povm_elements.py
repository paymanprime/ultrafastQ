# SPDX-License-Identifier: MIT
"""POVM.elements, the Fock-diagonal elements of a phase-insensitive POVM."""

import numpy as np
import pytest
from scipy.stats import binom

from ultrafastq import measure, povm


def test_the_click_no_click_element_is_the_closed_form():
    d = measure.ClickDetector(efficiency=0.6, dark_count_prob=0.01)
    E = povm.from_click_detector(d).elements(10)
    n = np.arange(11)
    assert np.max(np.abs(E[0] - (1 - 0.01) * (1 - 0.6) ** n)) < 1e-15
    assert np.max(np.abs(E.sum(axis=0) - 1)) < 1e-14


def test_multiplexed_clicks_follow_inclusion_exclusion():
    d = measure.ClickDetector(efficiency=1.0, dark_count_prob=0.0)
    E = povm.from_click_detector(d, n_detectors=3).elements(6)
    # no loss, no dark counts: P(k clicks | n photons) over 3 equal detectors, by inclusion-exclusion
    from math import comb
    for n in range(7):
        for k in range(4):
            exact = comb(3, k) * sum((-1) ** j * comb(k, j) * ((k - j) / 3) ** n for j in range(k + 1))
            assert E[k, n] == pytest.approx(exact, abs=2e-15)


def test_pnr_and_the_electron_counter_are_binomial_loss_then_their_readout():
    eta = 0.7
    det = measure.PNRDetector(efficiency=eta)
    A = np.asarray(det.assignment_matrix(8), float)             # P(m reported | k detected), resolution 0.3
    pnr = povm.from_pnr(det, 8).elements(8)
    cnt = povm.from_electron_counter(8, efficiency=eta).elements(8)
    for n in range(9):
        thinned = binom.pmf(np.arange(9), n, eta)
        assert np.max(np.abs(pnr[:, n] - A.T @ thinned)) < 1e-15
        assert np.max(np.abs(cnt[:, n] - thinned)) < 1e-15


@pytest.mark.parametrize("make", [lambda: povm.from_homodyne(0.0), lambda: povm.from_heterodyne(),
                                  lambda: povm.from_electron_homodyne(3, 0.5)])
def test_phase_sensitive_or_other_carriers_are_refused(make):
    with pytest.raises(ValueError, match="not a phase-insensitive photon-number measurement"):
        make().elements(4)
