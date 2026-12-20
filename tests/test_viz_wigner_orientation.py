"""One coherent state through every Wigner source of ``phase_space`` gives the same oriented array (the view
orients each source: rows = p and columns = x).

The library's ``wigner`` methods differ in their array layout (``GaussianState`` and the coherent superpositions
return rows of p, the non-Gaussian representations and ``HarmonicState`` rows of x); ``WIGNER_ROWS`` records which,
and the view transposes where needed. A displaced state with Re α ≠ Im α shows a transposition at once.
"""

import math

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from ultrafastq import gaussian_multimode, nongaussian, phasespace, qed, qhhg, states
from ultrafastq.viz.mechanisms import mechanism_scene
from ultrafastq.viz.mechanisms.a00_fundamentals import WIGNER_ROWS

ALPHA = 1.2 + 0.5j
X0, P0 = math.sqrt(2) * ALPHA.real, math.sqrt(2) * ALPHA.imag        # x = (a + a†)/√2


def _sources():
    vac = np.eye(2) * 0.5
    return {
        "GaussianState": states.GaussianState.coherent(ALPHA),
        "CoherentSuperposition": qed.CoherentSuperposition([ALPHA], [1.0]),
        "SumOfGaussians": nongaussian.SumOfGaussians.coherent_superposition([ALPHA], [1.0]),
        "PolyGaussianState": nongaussian.PolyGaussianState.fock(0).displace(np.array([X0, P0])),
        "EdgeworthState": nongaussian.EdgeworthState.from_moments(ALPHA, 0.0, 0.0,      # no excess moments
                                                                 {"xxx": 0.0, "xxp": 0.0, "xpp": 0.0, "ppp": 0.0}),
        "HarmonicState": qhhg.HarmonicState.from_gaussian(phasespace.coherent(ALPHA)),
        "MultimodeGaussianState": gaussian_multimode.MultimodeGaussianState(np.array([X0, P0]), vac),
    }


def _image(obj):
    sc = mechanism_scene(obj, "phase_space")
    img = next(s for s in sc.panel("wigner").series if s.kind == "image").data
    return np.asarray(img["x"], float), np.asarray(img["y"], float), np.asarray(img["z"], float)


def test_every_source_is_listed():
    assert set(WIGNER_ROWS) >= {"GaussianState", "CoherentSuperposition", "SumOfGaussians", "PolyGaussianState",
                                "EdgeworthState", "HarmonicState"}


@pytest.mark.parametrize("kind", list(_sources()))
def test_a_coherent_state_peaks_at_its_amplitude(kind):
    x, p, W = _image(_sources()[kind])
    assert W.shape == (p.size, x.size)
    i, j = np.unravel_index(int(np.argmax(W)), W.shape)
    dx, dp = x[1] - x[0], p[1] - p[0]
    assert abs(x[j] - X0) <= dx and abs(p[i] - P0) <= dp, (kind, x[j], p[i])      # rows are p, columns x
    assert abs(W.max() - 1 / math.pi) < 0.02 / math.pi, kind                      # a coherent state's peak 1/π


@pytest.mark.parametrize("kind", [k for k in _sources() if k != "GaussianState"])
def test_every_source_gives_the_same_array(kind):
    xr, pr, Wr = _image(_sources()["GaussianState"])
    x, p, W = _image(_sources()[kind])
    f = RegularGridInterpolator((p, x), W, bounds_error=False, fill_value=0.0)
    P, X = np.meshgrid(pr, xr, indexing="ij")
    inside = (X >= x[0]) & (X <= x[-1]) & (P >= p[0]) & (P <= p[-1])
    got = f(np.stack([P[inside], X[inside]], axis=-1))
    tol = 2e-3 if kind == "HarmonicState" else 1e-3                               # a Fock-truncated source
    assert np.max(np.abs(got - Wr[inside])) < tol, kind


def test_plot_wigner_orients_every_source():
    """``viz.plot_wigner`` draws the non-Gaussian states and HarmonicState too, with rows of p as every other source."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ultrafastq import viz
    x = np.linspace(-6.0, 6.0, 121)
    ref = states.GaussianState.coherent(ALPHA).wigner(x, x)
    for kind in ("SumOfGaussians", "PolyGaussianState", "EdgeworthState", "HarmonicState"):
        ax = viz.plot_wigner(_sources()[kind], x=x, p=x)
        try:
            W = np.asarray(ax.collections[0].get_array()).reshape(x.size, x.size)
            assert np.max(np.abs(W - ref)) < 2e-3, kind
        finally:
            plt.close("all")
