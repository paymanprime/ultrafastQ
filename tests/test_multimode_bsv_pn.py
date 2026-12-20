# SPDX-License-Identifier: MIT
"""``states.multimode_bsv_pn`` is the bright-limit negative binomial (k = M/2): g2 = 1 + 2/M without the
shot term 1/nbar (1.5 against 1.75 at nbar = 4, M = 4), and for M = 1 it puts 38 % of the weight on odd n, which
squeezed vacuum does not populate (the record ``rasputnyi2024`` uses it); ``exact=True`` is the law of M equal
squeezed vacua (checked against the M-fold convolution of ``squeezed_vacuum_pn``)."""
import numpy as np
import pytest
from scipy.special import gammaln

from ultrafastq.states.core import g2_from_pn, mean_n, multimode_bsv_pn, squeezed_vacuum_pn


@pytest.mark.parametrize("m, nbar", [(1, 4.0), (2, 3.0), (4, 4.0), (7, 12.0)])
def test_exact_law_is_the_convolution_of_squeezed_vacua(m, nbar):
    n_max = 400
    r = np.arcsinh(np.sqrt(nbar / m))
    one = squeezed_vacuum_pn(r, n_max)
    conv = one.copy()
    for _ in range(m - 1):
        conv = np.convolve(conv, one)[:n_max + 1]
    p = multimode_bsv_pn(nbar, m, n_max, exact=True)
    assert np.allclose(p, conv, rtol=0, atol=1e-15)
    assert np.isclose(p.sum(), 1.0, atol=1e-12) and np.isclose(mean_n(p), nbar, rtol=1e-10)
    assert np.isclose(g2_from_pn(p), 1 + 2 / m + 1 / nbar, rtol=1e-10) and p[1::2].sum() == 0.0


def test_the_default_is_the_bright_limit():
    p4 = multimode_bsv_pn(4.0, 4, 400)
    assert np.isclose(g2_from_pn(p4), 1.5, rtol=1e-10)                      # the exact law has 1.75
    p1 = multimode_bsv_pn(4.0, 1, 400)
    assert abs(p1[1::2].sum() - 0.3787) < 1e-3                               # odd n, which squeezed vacuum lacks
    k, q = 0.5, 4.0 / 4.5                                                    # unchanged: the negative binomial
    n = np.arange(401)
    assert np.allclose(p1, np.exp(gammaln(n + k) - gammaln(n + 1) - gammaln(k) + n * np.log(q) + k * np.log(1 - q)),
                       rtol=1e-12)
    assert np.allclose(multimode_bsv_pn(4.0, 1, 400, exact=True), squeezed_vacuum_pn(np.arcsinh(2.0), 400), atol=1e-16)
