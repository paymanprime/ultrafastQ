"""Stammer, J. Phys. B 59 (2026): harmonics from an ideal Bose gas above and below condensation."""
import numpy as np

from ultrafastq.qhhg import (
    bose_gas,
    condensate_fraction_law,
    critical_temperature,
    franck_condon_diagonal,
    harmonic_amplitude_statistics,
    harmonic_purity,
    mixture_purity_characteristic,
    mixture_purity_enumerated,
    mixture_quadrature_variance,
    mixture_quadrature_variance_grid,
)


def test_bose_gas():
    g = bose_gas(1e5, 0.6)
    assert abs(np.sum(g["degeneracy"] * g["occupation"]) - 1e5) < 1e-6 * 1e5
    assert abs(g["condensate_fraction"] - condensate_fraction_law(1e5, 0.6)) < 3e-3
    assert bose_gas(1e5, 1.5)["condensate_fraction"] < 1e-3
    assert abs(critical_temperature(1.2020569031595942) - 1.0) < 1e-12


def test_franck_condon_and_purity_routes():
    assert np.allclose(franck_condon_diagonal(np.arange(10), 0.0), 1.0)
    assert abs(franck_condon_diagonal(np.array([0]), 0.4)[0] - np.exp(-0.2)) < 1e-15
    a = mixture_purity_characteristic([2.0, 0.7], [1.0, 0.4], [1, 1], 0.25)
    b = mixture_purity_enumerated([2.0, 0.7], [1.0, 0.4], 0.25)
    assert abs(a - b) < 1e-7
    assert abs(mixture_purity_characteristic([1.0], [1.0], [1], 0.0) - 1) < 1e-12


def test_harmonic_state_trends():
    kw = dict(chi1=0.05, eta2=0.3)
    cold, hot = harmonic_purity(1000, 0.1, **kw), harmonic_purity(1000, 1.5, **kw)
    assert cold > 0.95 and hot < cold
    assert harmonic_purity(1000, 0.5, ensemble="grand", **kw) < harmonic_purity(1000, 0.5, **kw)
    st = harmonic_amplitude_statistics(1000, 0.1, **kw)
    assert st["mean"] > 10 * st["std"]


def test_mixture_squeezing():
    assert abs(mixture_quadrature_variance([0.5, 0.5], [0.2, 0.2]) - np.exp(-1) / 4) < 1e-15
    assert abs(mixture_quadrature_variance([0.2, 0.9], [-0.1, 0.4]) - mixture_quadrature_variance_grid([0.2, 0.9], [-0.1, 0.4])) < 1e-9
