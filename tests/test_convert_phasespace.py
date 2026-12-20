# SPDX-License-Identifier: MIT
"""``states.convert.convert(state, "L")`` of a ``phasespace.GaussianState`` (complex amplitudes mu, N, Mm): a one-mode
phasespace state converts through its moments (the inverse of ``phasespace.from_quadratures``); a multimode one is refused like a multimode
``MultimodeGaussianState``, and any other object taken for "G" raises a ``TypeError`` naming the supported classes."""
import numpy as np
import pytest

from ultrafastq.capability import UnsupportedCapability
from ultrafastq.phasespace import coherent, displaced_squeezed, from_quadratures, product
from ultrafastq.states import GaussianState
from ultrafastq.states.convert import convert, representation_of


def _gaussian_of(lcog):
    """Mean and covariance of a one-component SumOfGaussians built from a Gaussian state."""
    cp = lcog.components[0]
    return lcog.origin + np.real(cp.mu), cp.sigma


def test_phasespace_state_converts_to_l_with_its_moments():
    mean, cov = np.array([0.7, -1.1]), np.array([[1.3, 0.4], [0.4, 0.45]])
    ps = from_quadratures(mean, cov)
    assert representation_of(ps) == "G"
    lcog = ps_l = convert(ps, "L")
    assert type(ps_l).__name__ == "SumOfGaussians"
    m, c = _gaussian_of(lcog)
    ref_m, ref_c = _gaussian_of(convert(GaussianState(mean=mean, cov=cov), "L"))
    assert np.allclose(m, ref_m, atol=1e-12) and np.allclose(c, ref_c, atol=1e-12)
    assert np.allclose(m, mean, atol=1e-12) and np.allclose(c, cov, atol=1e-12)
    sq = displaced_squeezed(1.2 + 0.5j, 0.4, theta=0.7)          # N = sinh^2 r, Mm = -e^{i theta} sinh r cosh r
    m, c = _gaussian_of(convert(sq, "L"))
    r, th = 0.4, 0.7
    n, mm = np.sinh(r) ** 2, -np.exp(1j * th) * np.sinh(r) * np.cosh(r)
    assert np.allclose(m, np.sqrt(2) * np.array([1.2, 0.5]), atol=1e-12)
    assert np.allclose(c, [[0.5 + n + mm.real, mm.imag], [mm.imag, 0.5 + n - mm.real]], atol=1e-12)
    assert np.isclose(np.linalg.det(c), 0.25)                     # still pure


def test_phasespace_state_converts_to_f():
    pytest.importorskip("qutip")
    rho = convert(coherent(0.6 - 0.2j), "F", n_max=30).full()
    n = np.arange(30)
    assert abs(np.real(np.diag(rho)) @ n - abs(0.6 - 0.2j) ** 2) < 1e-10


def test_multimode_and_unknown_gaussians_are_refused_clearly():
    with pytest.raises(UnsupportedCapability, match="single-mode"):
        convert(product([coherent(1.0), coherent(0.5)]), "L")
    fake = type("GaussianState", (), {})()                       # taken for "G" by its name, but no state
    assert representation_of(fake) == "G"
    with pytest.raises(TypeError, match="phasespace.GaussianState"):
        convert(fake, "L")
