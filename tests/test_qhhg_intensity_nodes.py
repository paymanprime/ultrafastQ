# SPDX-License-Identifier: MIT
"""The stratified intensity nodes of ``qhhg.quantum_hhg_spectrum`` underestimate the moments of a heavy
intensity law (24 nodes: <I^2> 14 % low for single-mode BSV, 4 % for M = 4). The cause is the CDF-midpoint rule, not the
grid's upper edge (single-mode BSV's grid reaches 30 <I>; the exact quantiles of the gamma law give the same moments).
No node placement converges the SFA spectrum at 24 nodes (see the docstring); Gauss-Laguerre nodes (exact moments)
and the per-node spectra are options."""
import numpy as np
import pytest
from scipy import stats

from ultrafastq.qhhg import quantum_hhg_spectrum


def _toy(E, omega, Ip, **kw):
    """A cheap single-intensity 'spectrum': a plateau to the cutoff Ip + 3.17 Up and the intensity itself in bin 0."""
    h = np.linspace(0.0, 60.0, 121)
    cut = (Ip + 3.17 * E**2 / (4 * omega**2)) / omega
    s = np.where(h < cut, 1.0, 1e-12)
    s[0] = E**2
    return h, s


def _moments(out):
    I, w = out["intensity_nodes"], out["weights"]
    return [float(w @ I**j) for j in (1, 2, 3, 4)]


@pytest.mark.parametrize("m, first, second", [(1, 0.9757, 0.8622), (4, 0.9922, 0.9591)])
def test_default_strata_moments_and_their_cause(m, first, second):
    out = quantum_hhg_spectrum("bsv", 0.05, 0.057, 0.5, n_modes=m, spectrum_fn=_toy)
    k = m / 2
    I1, I2 = _moments(out)[:2]
    mean_I = 0.05**2
    assert abs(I1 / mean_I - first) < 2e-3 and abs(I2 / (mean_I**2 * (1 + 1 / k)) - second) < 3e-3
    q = stats.gamma.ppf((np.arange(24) + 0.5) / 24, k) / k            # exact quantile midpoints, no grid, no cut
    assert abs(np.mean(q**2) / (1 + 1 / k) - second) < 5e-3


@pytest.mark.parametrize("driver, m", [("bsv", 1), ("bsv", 4), ("thermal", 1)])
def test_gauss_nodes_have_the_exact_moments(driver, m):
    out = quantum_hhg_spectrum(driver, 0.05, 0.057, 0.5, n_modes=m, spectrum_fn=_toy, node_scheme="gauss")
    k = 1.0 if driver == "thermal" else m / 2
    mean_I = 0.05**2
    exact = [mean_I**j * np.prod([1 + i / k for i in range(j)]) for j in (1, 2, 3, 4)]
    assert np.allclose(_moments(out), exact, rtol=1e-10)


def test_node_spectra_are_returned_and_average_to_the_spectrum():
    calls = []

    def fn(E, omega, Ip, **kw):
        calls.append(E)
        return _toy(E, omega, Ip)
    out = quantum_hhg_spectrum("bsv", 0.05, 0.057, 0.5, n_modes=2, n_intensity_samples=8, spectrum_fn=fn,
                               node_spectra=True)
    assert out["node_spectra"].shape == (8, 121) and len(calls) == 8 + 1
    assert np.allclose(out["weights"] @ out["node_spectra"], out["spectrum"], rtol=1e-14)
    assert np.allclose(out["node_spectra"][:, 0], out["intensity_nodes"], rtol=1e-12)   # row j is node j
    assert "node_spectra" not in quantum_hhg_spectrum("bsv", 0.05, 0.057, 0.5, n_intensity_samples=4, spectrum_fn=_toy)
    with pytest.raises(ValueError, match="node_scheme"):
        quantum_hhg_spectrum("bsv", 0.05, 0.057, 0.5, spectrum_fn=_toy, node_scheme="midpoint")
