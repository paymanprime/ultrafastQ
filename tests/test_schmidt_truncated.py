# SPDX-License-Identifier: MIT
"""``modes.SchmidtResult.truncated`` renormalizes the weights, and its Schmidt number K follows them: 1.935 for three
modes of the double-Gaussian law with mu = 0.36, whose untruncated K is 2.125 (kept in ``meta["K_untruncated"]``)."""
import numpy as np

from ultrafastq.modes import schmidt


def _jsa(pump_sigma=1.0, phasematch_sigma=0.25, n=301):
    w = np.linspace(-6.0, 6.0, n)
    ws, wi = np.meshgrid(w, w, indexing="ij")
    return np.exp(-(ws + wi) ** 2 / (4 * pump_sigma**2)) * np.exp(-(ws - wi) ** 2 / (4 * phasematch_sigma**2))


def test_truncated_schmidt_number_follows_its_weights():
    res = schmidt(_jsa(), "frequency")
    mu = 0.36                                                 # ((sqrt a - sqrt b)/(sqrt a + sqrt b))^2, a = 1/4, b = 4
    assert np.isclose(res.K, (1 + mu) / (1 - mu), rtol=1e-6)  # 2.125
    t = res.truncated(3)
    lam = mu ** np.arange(3)
    assert np.isclose(t.weights.sum(), 1.0) and np.allclose(t.weights, lam / lam.sum(), rtol=1e-6)
    assert np.isclose(t.K, lam.sum() ** 2 / np.sum(lam**2), rtol=1e-6)               # 1.935
    assert np.isclose(t.K, 1.0 / np.sum(t.weights**2), rtol=1e-12)
    assert np.isclose(t.meta["K_untruncated"], res.K) and len(t.modes) == 3
    assert np.isclose(t.truncated(2).meta["K_untruncated"], res.K)                   # the kernel's, kept through chains
    assert np.isclose(res.truncated(len(res.weights)).K, res.K, rtol=1e-12)          # no truncation, no change
