# SPDX-License-Identifier: MIT
"""``HybridState.to("L")``: the H -> L edge measures what it leaves out, the relative Hilbert-Schmidt distance between
the field and its Edgeworth (third-cumulant) state, warns above 0.05 and refuses above a given ``tolerance``. For a
phase-symmetric field (no third cumulant) the Edgeworth state is the Gaussian of its covariance, which would give a
single photon, W(0) = -1/pi, a positive Wigner function."""
import warnings

import numpy as np
import pytest
from scipy.special import gammaln

from ultrafastq.capability import UnsupportedCapability
from ultrafastq.hybrid import FieldSpec, HybridState, JaynesCummingsSource, MatterSpec
from ultrafastq.nongaussian import EdgeworthState
from ultrafastq.nongaussian.polynomial import PolyGaussianState
from ultrafastq.states.convert import EDGEWORTH_WARN, _fock_wigner, convert

D = 16


def _hybrid(*amplitudes):
    v = np.zeros(D, complex)
    v[:len(amplitudes)] = amplitudes
    return HybridState.product(np.array([0.0, 1.0]), v / np.linalg.norm(v), MatterSpec.two_level(), FieldSpec(dims=(D,)))


def _coherent(alpha):
    n = np.arange(D)
    return np.exp(-abs(alpha) ** 2 / 2) * complex(alpha) ** n / np.exp(0.5 * gammaln(n + 1))


def test_fock_wigner_against_independent_routes():
    x = np.linspace(-4.0, 4.0, 33)
    for n in (0, 1, 3):
        rho = np.zeros((6, 6))
        rho[n, n] = 1.0
        assert np.allclose(_fock_wigner(rho, x, x), PolyGaussianState.fock(n).wigner(x, x), atol=1e-13)
    try:                                                     # QuTiP is optional: a random mixed state when it is there
        import qutip as qt
    except ImportError:
        qt = None
    if qt is not None:
        rng = np.random.default_rng(1)
        A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        rho = A @ A.conj().T
        rho /= np.trace(rho)
        assert np.allclose(_fock_wigner(rho, x, x + 0.3), qt.wigner(qt.Qobj(rho), x, x + 0.3, g=np.sqrt(2)).T, atol=1e-13)
    v = np.zeros(4, complex)
    v[:2] = [1.0, 1j]
    v /= np.linalg.norm(v)                                   # <a> = i/2: the Wigner function centred at p = 1/sqrt2
    g = np.linspace(-7.0, 7.0, 281)
    W = _fock_wigner(np.outer(v, v.conj()), g, g)
    X, P = np.meshgrid(g, g, indexing="ij")
    h2 = (g[1] - g[0]) ** 2
    assert abs(np.sum(W) * h2 - 1) < 1e-10 and abs(np.sum(P * W) * h2 - 1 / np.sqrt(2)) < 1e-10 and abs(np.sum(X * W) * h2) < 1e-10


def test_a_single_photon_field_is_not_silently_gaussianized():
    fock1 = _hybrid(0.0, 1.0)
    with pytest.warns(UserWarning, match="relative Hilbert-Schmidt distance 0.91"):
        ed = fock1.to("L")
    assert isinstance(ed, EdgeworthState) and ed.deficit() == 0.0            # no third cumulant: a Gaussian
    assert abs(ed.meta["wigner_min"] + 1 / np.pi) < 1e-12 and ed.meta["edgeworth_wigner_min"] > 0
    assert ed.meta["relative_hs_distance"] > 0.9
    with pytest.raises(UnsupportedCapability, match="above the tolerance 0.1"):
        convert(fock1, "L", tolerance=0.1)
    assert isinstance(convert(fock1, "L", tolerance=1.0), EdgeworthState)    # a loose tolerance accepts it, silently


def test_a_jaynes_cummings_swap_warns_and_near_gaussian_fields_do_not():
    jc = JaynesCummingsSource(g=0.3, n_fock=4)
    quarter = jc.exact_joint(t_end=np.pi / (4 * 0.3), n_steps=200)           # field (|0><0| + |1><1|)/2
    with pytest.warns(UserWarning, match="first three cumulants"):
        ed = convert(quarter, "L")
    assert ed.meta["relative_hs_distance"] > 0.4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        coh = convert(HybridState.product(np.array([0.0, 1.0]), _coherent(0.8 - 0.4j), MatterSpec.two_level(),
                                          FieldSpec(dims=(D,))), "L")
        weak = convert(_hybrid(1.0, 0.05), "L")              # nearly a coherent state: the distance is second order
    assert coh.meta["relative_hs_distance"] < 1e-6
    assert weak.meta["relative_hs_distance"] < EDGEWORTH_WARN and weak.deficit() > 0
