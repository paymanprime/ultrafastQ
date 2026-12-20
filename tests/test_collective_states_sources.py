"""Schmidt modes, collective states and superradiance, collective sources."""
import math

import numpy as np
import pytest

import ultrafastq.phasespace as P
from ultrafastq.correlations.protocol import is_emission_source
from ultrafastq.propagation.schmidt_modes import emission_schmidt_modes
from ultrafastq.qhhg.collective import collective_harmonic_state, dicke_cascade, normally_ordered_quadrature_variance
from ultrafastq.qhhg.harmonic_state import HarmonicState
from ultrafastq.sources import two_level_source
from ultrafastq.sources.collective import CollectiveSource


def test_schmidt_modes():
    assert abs(emission_schmidt_modes(lambda I: np.asarray(I) ** 4, 1.0)["schmidt_number"] - 1) < 1e-9
    sat = lambda I: np.asarray(I) ** 4 / (1 + np.asarray(I) ** 4)            # noqa: E731
    k0 = emission_schmidt_modes(sat, 1.0, alpha=0.0)["schmidt_number"]
    k1 = emission_schmidt_modes(sat, 1.0, alpha=2.0)["schmidt_number"]
    kt = emission_schmidt_modes(sat, 1.0, alpha=2.0, geometry="temporal")["schmidt_number"]
    assert 1 < k0 < k1 and kt > 1
    with pytest.raises(ValueError):
        emission_schmidt_modes(sat, 1.0, geometry="spectral")


def test_collective_states():
    def G(alpha):
        a = np.asarray(alpha, complex)[:, 0]
        return np.stack([1e-4 * a, 1e-4 * a**3], axis=1)
    single = HarmonicState.from_response(G, P.squeezed_vacuum(math.asinh(10.0), 0.0), (1, 3), method="quadrature")
    D = normally_ordered_quadrature_variance(single, 1)
    c = collective_harmonic_state(single, 10, atomic_noise=1e-3)
    assert abs(collective_harmonic_state(single, 10).g2(1) / single.g2(1) - 1) < 1e-9
    assert abs(normally_ordered_quadrature_variance(c, 1) / (100 * D + 10 * 1e-3) - 1) < 1e-9
    assert D < 0 and c.squeezing_db(1) < single.squeezing_db(1)
    with pytest.raises(ValueError):
        collective_harmonic_state(single, 30)                                    # beyond the perturbative limit


def test_dicke_cascade_on_a_grid_of_unequal_steps():
    """The populations solve dP/dt = A P: on any ascending grid they equal exp(A t) P(0), here for four emitters on a
    grid with steps 0.01 and 0.1 and against the uniform grid that holds the same times."""
    from scipy.linalg import expm
    t = np.concatenate([np.linspace(0, 0.1, 11), np.linspace(0.2, 3, 29)])
    d = dicke_cascade(4, 1.0, t)
    rates = d["rates"]
    assert np.allclose(rates, [4.0, 6.0, 6.0, 4.0, 0.0])                    # (J + M)(J - M + 1) for J = 2
    A = np.diag(-rates) + np.diag(rates[:-1], -1)
    exact = np.array([expm(A * ti)[:, 0] for ti in t])
    assert np.max(np.abs(d["populations"] - exact)) < 1e-13 and np.max(np.abs(d["intensity"] - exact @ rates)) < 1e-12
    fine = dicke_cascade(4, 1.0, np.linspace(0, 3, 301))
    assert np.max(np.abs(d["intensity"] - np.interp(t, fine["t"], fine["intensity"]))) < 1e-10   # shared times
    assert np.allclose(d["populations"].sum(axis=1), 1.0, atol=1e-13)
    for bad in (t[::-1], np.array([0.0, 1.0, 1.0, 2.0]), np.array([0.0])):
        with pytest.raises(ValueError):
            dicke_cascade(4, 1.0, bad)


def test_dicke_and_sources():
    t = np.linspace(0, 8, 2001)
    assert np.max(np.abs(dicke_cascade(1, 1.0, t)["intensity"] - np.exp(-t))) < 1e-12
    d = dicke_cascade(30, 1.0, np.linspace(0, 12 * np.log(30) / 30, 4001))
    assert abs(d["photons"] - 30) < 1e-3 and abs(d["initial_rate"] - 30) < 1e-9 and d["peak_intensity"] > 5 * 30
    src = two_level_source()
    cs = CollectiveSource(src, 4, 1.0)
    b, cc = src.cumulants(2), cs.cumulants(2)
    E = b.phases()
    assert np.allclose(cc.contract(2, E)[0], 16 * b.contract(2, E)[0]) and is_emission_source(cs)
    with pytest.raises(ValueError):
        CollectiveSource(src, 4, -0.5)
