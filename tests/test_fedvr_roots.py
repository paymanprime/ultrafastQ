"""The Gauss-Lobatto points of the FE-DVR grid are real whatever dtype numpy returns for polynomial roots: NumPy 2.5
returns the eigenvalues of a real non-symmetric matrix, hence every root of numpy.polynomial, as complex even when
their imaginary parts vanish, and the grid failed to build (an in-place add of complex into a real array)."""
import numpy as np
import pytest
from scipy.special import roots_jacobi

from ultrafastq.tdse3d import fedvr


@pytest.mark.parametrize("n", [3, 4, 10, 15, 21])
def test_gauss_lobatto_points_are_the_gauss_jacobi_points(n):
    x, w = fedvr._gauss_lobatto(n)
    assert x.dtype == np.float64 and w.dtype == np.float64
    assert np.max(np.abs(x[1:-1] - np.sort(roots_jacobi(n - 2, 1.0, 1.0)[0]))) < 1e-13 and abs(w.sum() - 2.0) < 1e-13


def test_complex_roots_with_vanishing_imaginary_parts_are_accepted(monkeypatch):
    real = fedvr._leg.legroots
    monkeypatch.setattr(fedvr._leg, "legroots", lambda c: real(c).astype(complex))          # numpy >= 2.5
    x, _ = fedvr._gauss_lobatto(10)
    monkeypatch.setattr(fedvr._leg, "legroots", real)
    assert np.array_equal(x, fedvr._gauss_lobatto(10)[0])
    g = fedvr.FEDVRGrid(fedvr.graded_elements(60.0, inner=2.0, h_inner=0.2, h_outer=2.0), 10)
    assert g.r.dtype == np.float64 and np.all(np.diff(g.r) > 0)


def test_a_genuinely_complex_root_is_refused(monkeypatch):
    monkeypatch.setattr(fedvr._leg, "legroots", lambda c: np.array([0.5 + 1e-3j, 0.5 - 1e-3j]))
    with pytest.raises(ArithmeticError):
        fedvr._gauss_lobatto(4)
