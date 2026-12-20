"""Anchors for the non-Gaussian Stage-1 core (SumOfGaussians,
HHG cat/kitten, photon operations).

Machine-precision anchors: the coherent-state limit reduces to the
Gaussian core; the loss channel on Gaussian components matches the
covariance-core loss; the Lewenstein-2021 kitten Wigner closed form
(1/pi)(4|beta-alpha|^2-1)e^{-2|beta-alpha|^2}; the Biswas-Agarwal
photon-subtracted squeezed-vacuum Wigner with W(0) = -1/pi for all r
and negativity iff |alpha_tilde|^2 < 1/4; photon-added == photon-
subtracted squeezed vacuum; the Stammer Eq.-15 CSS photon-number law;
and full Wigner-grid cross-checks against the qutip_bridge Fock
oracle for the cat, the lossy cat, and the lossy single photon.
Cross-module identity: conditioned_cat_state matches the existing
qed.CoherentSuperposition Wigner pointwise.
"""

import numpy as np
import pytest

from ultrafastq.nongaussian import (
    SumOfGaussians,
    conditioned_cat_state,
    css_photon_distribution,
    kitten_state,
    kitten_wigner_reference,
    photon_add,
    photon_subtract,
    pssv_wigner_reference,
)
from ultrafastq.qed import conditioned_cat

qt = pytest.importorskip("qutip")

XV = np.linspace(-4.5, 4.5, 121)


def qt_wigner(rho):
    return qt.wigner(rho, XV, XV, g=np.sqrt(2)).T   # -> (x, p) 'ij'


class TestSumOfGaussiansCore:
    def test_coherent_limit_reduces_to_gaussian_core(self):
        a = 0.8 + 0.5j
        st = SumOfGaussians.coherent(a)
        assert np.isclose(st.norm(), 1.0, rtol=1e-12)
        W = st.wigner(XV, XV)
        X, P = np.meshgrid(XV, XV, indexing="ij")
        ref = np.exp(-(X - np.sqrt(2) * a.real)**2
                     - (P - np.sqrt(2) * a.imag)**2) / np.pi
        assert np.max(np.abs(W - ref)) < 1e-12
        assert abs(st.mean_photon_number() - abs(a)**2) < 1e-6
        assert abs(st.purity() - 1.0) < 1e-6

    def test_loss_matches_covariance_core(self):
        a, eta = 1.1 - 0.4j, 0.6
        st = SumOfGaussians.coherent(a).loss(eta)
        cp = st.components[0]
        # displaced frame: the absolute mean is origin + relative mu
        assert np.allclose(st.origin + np.real(cp.mu),
                           np.sqrt(eta) * np.sqrt(2)
                           * np.array([a.real, a.imag]), atol=1e-14)
        assert np.allclose(cp.sigma, 0.5 * np.eye(2), atol=1e-14)

    def test_symplectic_matches_gaussian(self):
        S = np.array([[np.exp(0.4), 0.0], [0.0, np.exp(-0.4)]])
        st = SumOfGaussians.vacuum().apply_symplectic(S)
        assert np.allclose(st.components[0].sigma,
                           S @ (0.5 * np.eye(2)) @ S.T, atol=1e-14)
        assert np.isclose(st.norm(), 1.0, rtol=1e-12)

    def test_lossy_fock1_vs_qutip(self):
        st = SumOfGaussians.fock1().loss(0.55)
        ref = qt_wigner(0.55 * qt.fock_dm(30, 1)
                        + 0.45 * qt.fock_dm(30, 0))
        assert np.max(np.abs(st.wigner(XV, XV) - ref)) < 1e-10
        assert np.isclose(st.norm(), 1.0, rtol=1e-12)


class TestHHGCat:
    def test_cat_vs_qutip_and_norm(self):
        a, da = 0.7, 0.9
        out = conditioned_cat_state(a, da)
        st = out["state"]
        assert np.isclose(st.norm(), 1.0, rtol=1e-10)
        psi = (qt.coherent(60, a + da)
               - out["zeta"] * qt.coherent(60, a)).unit()
        ref = qt_wigner(psi * psi.dag())
        assert np.max(np.abs(st.wigner(XV, XV) - ref)) < 1e-8

    def test_cat_matches_qed_coherent_superposition(self):
        """Cross-module identity with the existing qed machinery."""
        a, da = 0.6, 1.1
        st = conditioned_cat_state(a, da)["state"]
        cs = conditioned_cat(a, da)
        W_qed = cs.wigner(XV, XV).T   # qed returns (p, x) orientation
        d = np.max(np.abs(st.wigner(XV, XV) - W_qed))
        assert d < 1e-9

    def test_kitten_closed_form(self):
        a = 0.9 + 0.3j
        st = kitten_state(a)
        ref = kitten_wigner_reference(XV, XV, a)
        assert np.max(np.abs(st.wigner(XV, XV) - ref)) < 1e-12
        # central negativity: W(alpha) = -1/pi at beta = alpha
        x0 = np.array([np.sqrt(2) * a.real])
        p0 = np.array([np.sqrt(2) * a.imag])
        assert np.isclose(st.wigner(x0, p0)[0, 0], -1 / np.pi,
                          rtol=1e-12)

    def test_cat_kitten_limit(self):
        """delta_alpha -> 0: the normalized cat approaches the
        kitten (Lewenstein 2021)."""
        a = 0.8
        st = conditioned_cat_state(a, 0.02)["state"]
        kit = kitten_state(a)
        W1, W2 = st.wigner(XV, XV), kit.wigner(XV, XV)
        l2 = np.sqrt(np.sum((W1 - W2)**2) / np.sum(W2**2))
        assert l2 < 0.05

    def test_css_photon_distribution_vs_qutip(self):
        a, da = 0.7, 0.9
        zeta = np.exp(-a**2 / 2 - (a + da)**2 / 2 + a * (a + da))
        pn = css_photon_distribution([a + da, a], [1.0, -zeta],
                                     n_max=30)
        psi = (qt.coherent(60, a + da)
               - zeta * qt.coherent(60, a)).unit()
        ref = np.abs(psi.full().ravel()[:31])**2
        assert np.max(np.abs(pn - ref / ref.sum())) < 1e-8

    def test_coherent_mean_photon_number(self):
        pn = css_photon_distribution([1.3], [1.0], n_max=40)
        assert np.isclose(np.sum(np.arange(41) * pn), 1.3**2,
                          rtol=1e-8)

    def test_lossy_cat_vs_qutip(self):
        a, da, eta = 0.6, 1.0, 0.7
        st = conditioned_cat_state(a, da)["state"].loss(eta)
        zeta = np.exp(-a**2 / 2 - (a + da)**2 / 2 + a * (a + da))
        psi = (qt.coherent(40, a + da) - zeta * qt.coherent(40, a)
               ).unit()
        rho = psi * psi.dag()
        # loss via beamsplitter with vacuum ancilla
        N = 40
        theta = np.arccos(np.sqrt(eta))
        U = ((theta * (qt.tensor(qt.create(N), qt.destroy(N))
                       - qt.tensor(qt.destroy(N), qt.create(N))))
             .expm())
        big = U * qt.tensor(rho, qt.fock_dm(N, 0)) * U.dag()
        ref = qt_wigner(big.ptrace(0))
        assert np.max(np.abs(st.wigner(XV, XV) - ref)) < 1e-6


class TestPhotonOps:
    def test_pssv_biswas_agarwal(self):
        for r in (0.3, 0.6, 1.0):
            st = photon_subtract("squeezed_vacuum", r=r)["state"]
            ref = pssv_wigner_reference(XV, XV, r)
            assert np.max(np.abs(st.wigner(XV, XV) - ref)) < 1e-12
            # W(0) = -1/pi for all r (odd state)
            w0 = st.wigner(np.array([0.0]), np.array([0.0]))[0, 0]
            assert np.isclose(w0, -1 / np.pi, rtol=1e-12)

    def test_negativity_region_boundary(self):
        r = 0.6
        st = photon_subtract("squeezed_vacuum", r=r)["state"]
        # along p axis: alpha_tilde = i p/sqrt(2) e^{+r}
        # |at|^2 = 1/4 at p = e^{-r}/sqrt(2) -> W = 0 there
        p_zero = np.exp(-r) / np.sqrt(2) * np.sqrt(2) / np.sqrt(2)
        # p coordinate: beta = i p/sqrt2, at = i p/sqrt2 (cosh+sinh)
        p_zero = np.sqrt(2) * 0.5 / np.exp(r)
        w = st.wigner(np.array([0.0]), np.array([p_zero]))[0, 0]
        assert abs(w) < 1e-10
        inside = st.wigner(np.array([0.0]),
                           np.array([p_zero * 0.5]))[0, 0]
        assert inside < 0

    def test_added_equals_subtracted_on_sv(self):
        sub = photon_subtract("squeezed_vacuum", r=0.7)
        add = photon_add("squeezed_vacuum", r=0.7)
        d = np.max(np.abs(sub["state"].wigner(XV, XV)
                          - add["state"].wigner(XV, XV)))
        assert d < 1e-14
        assert np.isclose(sub["success_weight"], np.sinh(0.7)**2,
                          rtol=1e-12)
        assert np.isclose(add["success_weight"], np.cosh(0.7)**2,
                          rtol=1e-12)

    def test_add_on_vacuum_is_fock1(self):
        st = photon_add("vacuum")["state"]
        ref = qt_wigner(qt.fock_dm(30, 1))
        assert np.max(np.abs(st.wigner(XV, XV) - ref)) < 1e-12
        assert np.isclose(st.mean_photon_number(), 1.0, atol=1e-5)
        assert np.isclose(
            st.wigner(np.array([0.0]), np.array([0.0]))[0, 0],
            -1 / np.pi, rtol=1e-12)

    def test_pssv_vs_qutip_squeezed_fock(self):
        r = 0.6
        st = photon_subtract("squeezed_vacuum", r=r)["state"]
        # BA theta=0 (x anti-squeezed) == qutip squeeze(-r)
        ref = qt_wigner(qt.ket2dm(qt.squeeze(60, -r)
                                  * qt.basis(60, 1)))
        assert np.max(np.abs(st.wigner(XV, XV) - ref)) < 1e-8

    def test_subtract_coherent_trivial(self):
        out = photon_subtract("coherent", alpha=1.2 + 0.3j)
        assert np.isclose(out["success_weight"], abs(1.2 + 0.3j)**2,
                          rtol=1e-12)
        assert np.isclose(out["state"].mean_photon_number(),
                          abs(1.2 + 0.3j)**2, atol=1e-5)
