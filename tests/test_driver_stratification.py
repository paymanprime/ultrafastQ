# SPDX-License-Identifier: MIT
"""``drivers.sample_amplitudes(stratified=True)`` (the ``Driver.sample_amplitudes`` method,
``drivers.ensemble_sampling.sample_amplitudes``): a stratified BSV driver of M >= 2 modes takes the midpoint quantiles
of its exact gamma energy law, as a fractional M does, so that its energy <|alpha|^2> is stratified for every M."""
import numpy as np
from scipy import stats
from scipy.special import erfinv

from ultrafastq.drivers import BSVDriver


def _energy_errors(driver, n, seeds, stratified=True):
    return np.array([np.mean(np.abs(driver.sample_amplitudes(n, 1.0, rng=np.random.default_rng(s),
                                                                stratified=stratified)) ** 2) - 1 for s in seeds])


def test_m4_energy_is_stratified_and_converges_as_one_over_n():
    d = BSVDriver(n_modes=4)
    e100, e400 = _energy_errors(d, 100, range(8)), _energy_errors(d, 400, range(8))
    assert np.ptp(e400) < 1e-12 and abs(e400[0]) < 1e-3          # deterministic energies: 0.9995 at 400 shots
    assert abs(e100[0]) / abs(e400[0]) > 3.0                    # the midpoint bias falls as 1/n
    plain = _energy_errors(d, 400, range(20), stratified=False)
    assert np.sqrt(np.mean(plain**2)) > 0.015                    # plain Monte Carlo: 0.71 / sqrt(400) = 0.035


def test_m4_energies_and_phases_follow_the_statistics():
    n = 400
    for stat, k in (("degenerate", 2.0), ("twin_beam", 4.0)):
        a = BSVDriver(n_modes=4, statistics=stat).sample_amplitudes(n, 1.0, rng=np.random.default_rng(3))
        x = np.sort(np.abs(a) ** 2)
        assert np.allclose(x, stats.gamma.ppf((np.arange(n) + 0.5) / n, k) / k, rtol=1e-10)
        ph = np.angle(a)
        if stat == "degenerate":                                 # a fixed squeezing phase with a random sign
            assert np.allclose(np.sin(ph), 0.0, atol=1e-12) and 0.35 < np.mean(np.cos(ph) < 0) < 0.65
        else:                                                    # thermal arm: uniform phase
            assert abs(np.mean(np.exp(1j * ph))) < 0.15


def test_one_mode_is_unchanged():
    d = BSVDriver(n_modes=1)
    a = d.sample_amplitudes(64, 1.0, rng=np.random.default_rng(0))
    q = np.sqrt(2.0) * erfinv((np.arange(64) + 0.5) / 64)
    assert np.allclose(np.sort(np.abs(a)), np.sort(q), rtol=1e-12)   # half-normal midpoint quantiles
