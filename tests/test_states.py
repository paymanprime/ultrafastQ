"""Analytic-limit tests for ultrafastq.states.

Every test checks a closed-form quantum-optics identity, so failures signal
genuine physics/implementation errors rather than tolerance issues.
"""

import numpy as np
import pytest

from ultrafastq.states import (
    GaussianState,
    cat_state_wigner,
    coherent_pn,
    g2_from_pn,
    intensity_distribution,
    mandel_q,
    mean_n,
    multimode_bsv_pn,
    squeezed_vacuum_pn,
    thermal_pn,
    wigner_negativity,
)

# ---------------------------------------------------------------------------
# Photon-number distributions
# ---------------------------------------------------------------------------

class TestPhotonStatistics:
    def test_coherent_is_poissonian(self):
        """Coherent light: g² = 1, Mandel Q = 0, ⟨n⟩ = |α|²."""
        alpha = 2.0 + 1.0j
        pn = coherent_pn(alpha, n_max=80)
        assert np.isclose(pn.sum(), 1.0, atol=1e-10)
        assert np.isclose(mean_n(pn), abs(alpha) ** 2, rtol=1e-8)
        assert np.isclose(g2_from_pn(pn), 1.0, atol=1e-8)
        assert np.isclose(mandel_q(pn), 0.0, atol=1e-8)

    def test_thermal_g2_is_2(self):
        """Thermal light: g² = 2 exactly, Var(n) = n̄² + n̄."""
        nbar = 3.0
        pn = thermal_pn(nbar, n_max=400)
        assert np.isclose(pn.sum(), 1.0, atol=1e-8)
        assert np.isclose(mean_n(pn), nbar, rtol=1e-6)
        assert np.isclose(g2_from_pn(pn), 2.0, atol=1e-5)

    def test_squeezed_vacuum_superbunching(self):
        """Single-mode squeezed vacuum: ⟨n⟩ = sinh²r, g² = 3 + 1/sinh²r."""
        r = 1.2
        pn = squeezed_vacuum_pn(r, n_max=600)
        nbar_exact = np.sinh(r) ** 2
        assert np.isclose(pn.sum(), 1.0, atol=1e-8)
        assert np.isclose(mean_n(pn), nbar_exact, rtol=1e-6)
        g2_exact = 3.0 + 1.0 / nbar_exact
        assert np.isclose(g2_from_pn(pn), g2_exact, rtol=1e-5)

    def test_squeezed_vacuum_only_even_fock(self):
        """Squeezed vacuum populates only even photon numbers."""
        pn = squeezed_vacuum_pn(0.8, n_max=50)
        assert np.allclose(pn[1::2], 0.0)
        assert pn[0] > 0 and pn[2] > 0

    def test_squeezing_to_zero_recovers_vacuum(self):
        """r → 0 limit: squeezed vacuum → vacuum (P(0) = 1)."""
        pn = squeezed_vacuum_pn(0.0, n_max=20)
        assert pn[0] == 1.0
        assert np.allclose(pn[1:], 0.0)
        # continuity: tiny r stays close to vacuum
        pn_small = squeezed_vacuum_pn(1e-4, n_max=20)
        assert pn_small[0] > 1.0 - 1e-6

    def test_thermal_to_zero_recovers_vacuum(self):
        """n̄ → 0 limit: thermal state → vacuum."""
        pn = thermal_pn(0.0, n_max=20)
        assert pn[0] == 1.0
        assert np.allclose(pn[1:], 0.0)

    def test_multimode_bsv_limits(self):
        """M = 1 multimode BSV → g² → 3 (bright limit); M → ∞ → g² → 1."""
        nbar = 200.0
        pn1 = multimode_bsv_pn(nbar, n_modes=1, n_max=6000)
        # bright single-mode BSV: g² → 3 as nbar → ∞
        assert abs(g2_from_pn(pn1) - 3.0) < 0.05
        pn_many = multimode_bsv_pn(nbar, n_modes=2000, n_max=800)
        assert abs(g2_from_pn(pn_many) - 1.0) < 0.01

    def test_negative_parameters_raise(self):
        with pytest.raises(ValueError):
            squeezed_vacuum_pn(-0.1, 10)
        with pytest.raises(ValueError):
            thermal_pn(-1.0, 10)
        with pytest.raises(ValueError):
            multimode_bsv_pn(1.0, 0, 10)


# ---------------------------------------------------------------------------
# Intensity distributions (ensemble layer)
# ---------------------------------------------------------------------------

class TestIntensityDistributions:
    def test_all_normalized_with_correct_mean(self):
        for kind, modes in [("coherent", 1), ("thermal", 1), ("bsv", 1), ("bsv", 8)]:
            I, P = intensity_distribution(kind, mean_intensity=2.5, n_modes=modes,
                                          n_points=3000, i_max_factor=40.0)
            assert np.isclose(np.trapezoid(P, I), 1.0, atol=1e-3)
            mean = np.trapezoid(I * P, I)
            assert np.isclose(mean, 2.5, rtol=0.05), (kind, modes, mean)

    def test_bsv_single_mode_heavier_tail_than_thermal(self):
        """P(I > 4Ī): BSV(M=1) > thermal > coherent — the cutoff-extension driver."""
        tail = {}
        for kind in ["coherent", "thermal", "bsv"]:
            I, P = intensity_distribution(kind, 1.0, n_modes=1,
                                          n_points=4000, i_max_factor=30.0)
            mask = I > 4.0
            tail[kind] = np.trapezoid(P[mask], I[mask])
        assert tail["bsv"] > tail["thermal"] > tail["coherent"]


# ---------------------------------------------------------------------------
# Gaussian states and Wigner functions
# ---------------------------------------------------------------------------

class TestGaussianStates:
    grid = np.linspace(-12, 12, 481)

    def test_vacuum_wigner_moments(self):
        """Vacuum Wigner: normalized Gaussian, Var(x) = Var(p) = 1/2."""
        st = GaussianState.vacuum()
        W = st.wigner(self.grid, self.grid)
        dx = self.grid[1] - self.grid[0]
        norm = W.sum() * dx * dx
        assert np.isclose(norm, 1.0, atol=1e-6)
        X, _ = np.meshgrid(self.grid, self.grid)
        varx = (W * X**2).sum() * dx * dx
        assert np.isclose(varx, 0.5, atol=1e-6)
        assert np.isclose(st.mean_photon_number, 0.0, atol=1e-12)
        assert np.isclose(st.purity, 1.0, atol=1e-12)

    def test_coherent_state_mean(self):
        """Coherent state: ⟨x⟩ = √2 Re α, ⟨n⟩ = |α|², vacuum variances."""
        alpha = 1.5 - 0.5j
        st = GaussianState.coherent(alpha)
        assert np.isclose(st.mean_photon_number, abs(alpha) ** 2, rtol=1e-12)
        assert np.isclose(st.mean[0], np.sqrt(2) * alpha.real)
        assert np.isclose(st.mean[1], np.sqrt(2) * alpha.imag)
        assert np.allclose(st.cov, 0.5 * np.eye(2))

    def test_squeezed_vacuum_quadrature_variances(self):
        """Squeezed vacuum: variances e^{∓2r}/2 along principal axes."""
        r = 0.7
        st = GaussianState.squeezed_vacuum(r)
        assert np.isclose(st.cov[0, 0], 0.5 * np.exp(-2 * r), rtol=1e-12)
        assert np.isclose(st.cov[1, 1], 0.5 * np.exp(+2 * r), rtol=1e-12)
        assert np.isclose(st.mean_photon_number, np.sinh(r) ** 2, rtol=1e-12)
        assert np.isclose(st.purity, 1.0, rtol=1e-12)

    def test_displacement_composition(self):
        """D(β) applied to |α⟩ gives ⟨n⟩ = |α + β|², covariance unchanged."""
        a, b = 1.0 + 0.3j, -0.4 + 2.0j
        st = GaussianState.coherent(a).displaced(b)
        assert np.isclose(st.mean_photon_number, abs(a + b) ** 2, rtol=1e-12)
        assert np.allclose(st.cov, 0.5 * np.eye(2))

    def test_gaussian_states_have_nonnegative_wigner(self):
        st = GaussianState.squeezed_vacuum(1.0, phi=0.4).displaced(1.0 + 1.0j)
        W = st.wigner(self.grid, self.grid)
        assert W.min() >= 0.0
        assert np.isclose(wigner_negativity(W, self.grid, self.grid), 0.0,
                          atol=1e-4)


class TestCatStates:
    grid = np.linspace(-9, 9, 401)

    def test_cat_wigner_normalized_and_negative(self):
        """Cat state Wigner integrates to 1 and shows negativity (non-classical)."""
        W = cat_state_wigner(2.0 + 0.0j, self.grid, self.grid, parity="even")
        dx = self.grid[1] - self.grid[0]
        assert np.isclose(W.sum() * dx * dx, 1.0, atol=1e-4)
        assert W.min() < -1e-3
        assert wigner_negativity(W, self.grid, self.grid) > 0.05

    def test_odd_cat_origin_value(self):
        """Odd cat: W(0,0) = −1/π · (1−e^{-2|α|²})/(1+... ) sign check."""
        W = cat_state_wigner(2.5, self.grid, self.grid, parity="odd")
        i0 = np.argmin(np.abs(self.grid))
        # At the origin the odd cat Wigner is strictly negative
        assert W[i0, i0] < 0
        # and approaches −1/π for large |α|
        assert np.isclose(W[i0, i0], -1.0 / np.pi, rtol=0.05)


def test_intensity_correlation_orders_exact_finite_nbar():
    """Exact normally ordered moments of the M-mode squeezed-vacuum law against
    the closed forms and against the factorial moments of the photon-number
    distribution itself; thermal modes carry no correction and the bright limit
    is the gamma law."""
    from scipy.special import gammaln

    from ultrafastq.states import intensity_correlation_orders

    for nbar in (0.5, 2.0, 10.0, 1e4):
        g2, g3, g4 = intensity_correlation_orders([2, 3, 4], n_modes=1, nbar=nbar)
        assert np.isclose(g2, 3 + 1 / nbar) and np.isclose(g3, 15 + 9 / nbar)
        assert np.isclose(g4, 105 + 90 / nbar + 9 / nbar**2)
    for m in (1, 2, 5):                                        # library convention for any mode number
        assert np.isclose(intensity_correlation_orders([2], n_modes=m, nbar=4.0)[0], 1 + 2 / m + 0.25)
    assert np.allclose(intensity_correlation_orders([2, 3, 4], n_modes=1), [3, 15, 105])
    assert np.isclose(intensity_correlation_orders([2], n_modes=4, nbar=5.0, statistics="twin_beam")[0], 1.25)

    def exact(nbar, n_modes, orders, n_max=3000):              # factorial moments of the convolved P(n)
        r = np.arcsinh(np.sqrt(nbar / n_modes))
        ks = np.arange(n_max // 2)
        p1 = np.zeros(n_max)
        p1[2 * ks] = np.exp(gammaln(2 * ks + 1) - 2 * (ks * np.log(2) + gammaln(ks + 1))
                            + 2 * ks * np.log(np.tanh(r)) - np.log(np.cosh(r)))
        p = p1.copy()
        for _ in range(n_modes - 1):
            p = np.convolve(p, p1)[:n_max]
        n = np.arange(n_max)
        return np.array([np.sum(p * np.prod([n - j for j in range(o)], axis=0)) / (p @ n) ** o for o in orders])

    for n_modes in (1, 2, 3):
        for nbar in (0.7, 3.0, 25.0):
            got = intensity_correlation_orders([2, 3, 4, 5], n_modes=n_modes, nbar=nbar)
            assert np.allclose(got, exact(nbar, n_modes, (2, 3, 4, 5)), rtol=1e-10)


class TestWignerOrientation:
    """Every ``wigner(x, p)`` of the state cores takes ``indexing``: "xy" returns rows p and columns x, "ij" rows x
    and columns p. The Gaussian core returns "xy" by default and the non-Gaussian core "ij"; with the same keyword
    the cores agree, on a grid that is not square and for a state that is not symmetric under x <-> p."""
    x = np.linspace(-4.0, 5.0, 41)
    p = np.linspace(-5.0, 4.0, 57)
    state = GaussianState.squeezed_vacuum(0.6, phi=0.4).displaced(1.2 - 0.7j)

    def test_gaussian_core_orientations(self):
        W_xy = self.state.wigner(self.x, self.p)
        W_ij = self.state.wigner(self.x, self.p, indexing="ij")
        assert W_xy.shape == (57, 41) and W_ij.shape == (41, 57)
        assert np.array_equal(W_xy, self.state.wigner(self.x, self.p, indexing="xy"))
        assert np.allclose(W_ij, W_xy.T, rtol=0, atol=1e-15)
        ix, ip = 30, 12                                      # one point: W(x_30, p_12) from the formula
        d = np.array([self.x[ix], self.p[ip]]) - self.state.mean
        ref = np.exp(-0.5 * d @ np.linalg.inv(self.state.cov) @ d) / (2 * np.pi * np.sqrt(np.linalg.det(self.state.cov)))
        assert np.isclose(W_xy[ip, ix], ref, rtol=1e-12) and np.isclose(W_ij[ix, ip], ref, rtol=1e-12)
        with pytest.raises(ValueError):
            self.state.wigner(self.x, self.p, indexing="rows")

    def test_the_two_cores_agree_with_the_same_keyword(self):
        from ultrafastq.nongaussian import SumOfGaussians
        from ultrafastq.nongaussian.edgeworth import EdgeworthState
        from ultrafastq.nongaussian.polynomial import PolyGaussianState
        from ultrafastq.states.convert import convert
        lcog = convert(self.state, "L")
        assert isinstance(lcog, SumOfGaussians)
        poly = PolyGaussianState.from_lcog(lcog)
        edge = EdgeworthState(self.state.mean, self.state.cov, np.zeros((2, 2, 2)))
        assert lcog.wigner(self.x, self.p).shape == (41, 57)             # the non-Gaussian core's default: rows x
        for indexing, shape in (("xy", (57, 41)), ("ij", (41, 57))):
            ref = self.state.wigner(self.x, self.p, indexing=indexing)
            for other in (lcog, poly, edge):
                W = other.wigner(self.x, self.p, indexing=indexing)
                assert W.shape == shape and np.allclose(W, ref, rtol=0, atol=1e-12)
            assert np.allclose(lcog.wigner_relative(self.x - lcog.origin[0], self.p - lcog.origin[1], indexing=indexing),
                               ref, rtol=0, atol=1e-12)
        # with the defaults the arrays are transposes of each other, which a square grid would hide
        assert np.allclose(lcog.wigner(self.x, self.p), self.state.wigner(self.x, self.p).T, rtol=0, atol=1e-12)

    def test_fock_route_and_references_take_the_keyword(self):
        from ultrafastq.nongaussian.hhg_cat import kitten_wigner_reference
        from ultrafastq.nongaussian.photon_ops import pssv_wigner_reference
        from ultrafastq.qed.conditioning import conditioned_cat
        from ultrafastq.states.convert import _fock_wigner
        rho = np.zeros((6, 6), complex)                                    # a state without x <-> p symmetry
        psi = np.array([0.6, 0.5j, 0.4, 0.3 - 0.2j, 0.0, 0.1])
        rho[:] = np.outer(psi, psi.conj()) / np.vdot(psi, psi).real
        W_ij = _fock_wigner(rho, self.x, self.p)
        W_xy = _fock_wigner(rho, self.x, self.p, indexing="xy")
        assert W_ij.shape == (41, 57) and W_xy.shape == (57, 41) and np.allclose(W_xy, W_ij.T, rtol=0, atol=1e-15)
        for fn, args in ((kitten_wigner_reference, (0.8 - 0.3j,)), (pssv_wigner_reference, (0.5, 0.7))):
            a = fn(self.x, self.p, *args)
            b = fn(self.x, self.p, *args, indexing="xy")
            assert a.shape == (41, 57) and b.shape == (57, 41) and np.allclose(b, a.T, rtol=0, atol=1e-15)
        cat = conditioned_cat(1.0 + 0.4j, 0.6 - 0.2j)
        c_xy = cat.wigner(self.x, self.p)
        assert c_xy.shape == (57, 41)
        assert np.allclose(cat.wigner(self.x, self.p, indexing="ij"), np.asarray(c_xy).T, rtol=0, atol=1e-15)
        odd = cat_state_wigner(1.5 + 0.5j, self.x, self.p, parity="odd")
        assert odd.shape == (57, 41)
        assert np.allclose(cat_state_wigner(1.5 + 0.5j, self.x, self.p, parity="odd", indexing="ij"), odd.T, rtol=0, atol=1e-15)

    def test_negativity_reads_the_stated_orientation(self):
        x, p = np.linspace(-7.0, 7.0, 281), np.linspace(-6.0, 6.0, 201)
        W_xy = cat_state_wigner(1.5 + 0.5j, x, p, parity="odd")
        W_ij = cat_state_wigner(1.5 + 0.5j, x, p, parity="odd", indexing="ij")
        neg = wigner_negativity(W_xy, x, p)
        assert neg > 0.3 and np.isclose(wigner_negativity(W_ij, x, p, indexing="ij"), neg, rtol=1e-12)
        with pytest.raises(ValueError):
            wigner_negativity(W_ij, x, p)                                 # rows x handed over as rows p
        with pytest.raises(ValueError):
            wigner_negativity(W_xy, x, p, indexing="ji")
