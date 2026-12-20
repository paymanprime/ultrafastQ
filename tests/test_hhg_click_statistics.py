"""Anchors for hhg_click_statistics.

Clicks: coherent -> exactly binomial (Q_B = 0); thermal super-binomial;
Fock sub-binomial. Photon stats: coherent Q = 0/g2 = 1; thermal Q = nbar
/g2 = 2; squeezed vacuum g2 = 3 + 1/sinh^2(r) -> 3 bright. Heralding:
lossless -> exact Fock (Q = -1); lossy signal Q = -eta exactly;
marginal thermal Q = nbar. QNG: coherent/thermal/squeezed NOT QNG; pure
single photon QNG at >= 20 dB attenuation (open-ended); heralded-state
QNG depth decreases toward 0 with impurity (the Theidel critical-bound
anchor). Duan-Simon: vacuum = 2 exactly; TMSV = 2e^{-2r}; product
squeezed states >= 2.
"""

import numpy as np
import pytest

from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.hhg_click_statistics import (
    binomial_thinning,
    click_histogram,
    duan_simon_criterion,
    gaussian_boundary,
    gaussian_photon_statistics,
    heralded_interorder_stats,
    is_quantum_non_gaussian,
    photon_statistics,
    qng_depth,
)
from ultrafastq.states import GaussianState


def poisson_pn(nbar, n_max=80):
    from scipy.special import gammaln

    n = np.arange(n_max + 1)
    p = np.exp(-nbar + n * np.log(nbar) - gammaln(n + 1))
    return p / p.sum()


def thermal_pn(nbar, n_max=200):
    n = np.arange(n_max + 1)
    p = (nbar / (1 + nbar)) ** n / (1 + nbar)
    return p / p.sum()


class TestClicks:
    def test_coherent_exactly_binomial(self):
        out = click_histogram(poisson_pn(3.0), n_detectors=8)
        assert abs(out["q_binomial"]) < 1e-9
        # analytic check: P(k) binomial with p = 1 - exp(-nbar/N)
        p = 1.0 - np.exp(-3.0 / 8)
        from scipy.stats import binom

        assert np.allclose(out["pk"], binom.pmf(np.arange(9), 8, p),
                           atol=1e-9)

    def test_many_detectors_keep_coherent_light_binomial(self):
        """The click distribution of coherent light is binomial for any number of detectors (Q_B = 0), and a Fock
        state's equals the alternating closed form in exact integer arithmetic."""
        from math import comb

        from scipy.stats import binom, poisson

        pn = poisson.pmf(np.arange(400), 20.0)
        for N in (16, 48, 64, 100, 256):
            out = click_histogram(pn, N)
            ref = binom.pmf(np.arange(N + 1), N, 1.0 - np.exp(-20.0 / N))
            assert np.max(np.abs(out["pk"] - ref)) < 1e-12
            assert abs(out["q_binomial"]) < 1e-9
            assert np.isclose(out["mean_clicks"], N * (1.0 - np.exp(-20.0 / N)), rtol=1e-12)
        for N, n in ((6, 9), (50, 30)):
            fock = np.zeros(n + 1)
            fock[n] = 1.0
            exact = [comb(N, k) * sum((-1) ** j * comb(k, j) * (k - j) ** n for j in range(k + 1)) / N**n
                     for k in range(N + 1)]
            assert np.allclose(click_histogram(fock, N)["pk"], exact, atol=1e-14)
        with pytest.raises(ValueError):
            click_histogram(np.array([0.5, -0.5, 1.0]), 4)

    def test_thermal_super_fock_sub(self):
        th = click_histogram(thermal_pn(3.0), n_detectors=8)
        assert th["q_binomial"] > 0.05
        fock = np.zeros(10)
        fock[3] = 1.0
        fk = click_histogram(fock, n_detectors=8)
        assert fk["q_binomial"] < -0.05

    def test_efficiency_thinning(self):
        """Thinned Poisson stays Poisson (Q_B still 0)."""
        out = click_histogram(poisson_pn(4.0), n_detectors=6,
                              efficiency=0.55)
        assert abs(out["q_binomial"]) < 1e-9
        pt = binomial_thinning(poisson_pn(4.0), 0.55)
        st = photon_statistics(pt)
        assert np.isclose(st["mean_n"], 4.0 * 0.55, rtol=1e-9)
        assert abs(st["mandel_q"]) < 1e-9


class TestPhotonStatistics:
    def test_gaussian_exact_anchors(self):
        coh = gaussian_photon_statistics(
            GaussianState.vacuum().displaced(2.0))
        assert abs(coh["mandel_q"]) < 1e-12
        assert np.isclose(coh["g2"], 1.0, rtol=1e-12)
        r = 0.9
        sq = gaussian_photon_statistics(GaussianState.squeezed_vacuum(r))
        s2 = np.sinh(r) ** 2
        assert np.isclose(sq["g2"], 3.0 + 1.0 / s2, rtol=1e-10)
        assert np.isclose(sq["mandel_q"], 1.0 + 2.0 * s2, rtol=1e-10)
        th = photon_statistics(thermal_pn(4.0))
        assert np.isclose(th["mandel_q"], 4.0, rtol=1e-3)
        assert np.isclose(th["g2"], 2.0, rtol=1e-3)

    def test_bright_squeezed_g2_to_3(self):
        sq = gaussian_photon_statistics(GaussianState.squeezed_vacuum(2.5))
        assert np.isclose(sq["g2"], 3.0, atol=0.03)  # exact: 3 + 1/sinh^2(2.5)


class TestHeralding:
    def test_lossless_projects_fock(self):
        out = heralded_interorder_stats(r=0.7, herald_n=2, eta_a=1.0,
                                        eta_b=1.0)
        assert np.isclose(out["p_conditional"][2], 1.0, atol=1e-12)
        assert np.isclose(out["mandel_q"], -1.0, atol=1e-10)

    def test_lossy_signal_q_equals_minus_eta(self):
        """Loss-smeared Fock: Q = -eta_A exactly, for any herald."""
        for eta, h in ((0.75, 1), (0.4, 3)):
            out = heralded_interorder_stats(r=0.8, herald_n=h,
                                            eta_a=eta, eta_b=1.0)
            assert np.isclose(out["mandel_q"], -eta, atol=1e-9)
            assert out["mandel_q"] < 0  # sub-Poissonian certified

    def test_marginal_thermal(self):
        out = heralded_interorder_stats(r=0.8, herald_n=1, eta_a=0.6,
                                        eta_b=0.5)
        nbar = 0.6 * np.sinh(0.8) ** 2
        assert np.isclose(out["marginal"]["mandel_q"], nbar, rtol=5e-3)
        assert out["marginal"]["g2"] > 1.9  # super-Poissonian unheralded

    def test_lossy_herald_degrades_subpoissonian(self):
        """Impure heralding (eta_B < 1) admits higher-k contamination:
        Q rises toward 0 but stays negative at moderate gain."""
        clean = heralded_interorder_stats(0.6, 1, eta_a=0.9, eta_b=1.0)
        dirty = heralded_interorder_stats(0.6, 1, eta_a=0.9, eta_b=0.3)
        assert clean["mandel_q"] < dirty["mandel_q"] < 0


class TestQNG:
    def test_gaussian_states_not_qng(self):
        qt = pytest.importorskip("qutip")
        dim = 40
        for psi in (qt.coherent(dim, 1.2),
                    qt.squeeze(dim, 0.8) * qt.basis(dim, 0),
                    (qt.displace(dim, 0.7) * qt.squeeze(dim, -0.6)
                     * qt.basis(dim, 0))):
            pr = np.abs(psi.unit().full().ravel()) ** 2
            assert not is_quantum_non_gaussian(float(pr[0]),
                                               float(pr[1]),
                                               margin=1e-4)
        th = thermal_pn(1.5)
        assert not is_quantum_non_gaussian(float(th[0]), float(th[1]),
                                           margin=1e-4)

    def test_single_photon_qng_open_ended(self):
        pytest.importorskip("qutip")
        fock1 = np.zeros(5)
        fock1[1] = 1.0
        out = qng_depth(fock1, max_db=20.0)
        assert out["qng_input"]
        assert out["open_ended"]           # QNG survives >= 20 dB
        assert out["depth_db"] >= 20.0

    def test_heralded_state_depth_decreases_to_zero(self):
        """The Theidel anchor: QNG depth shrinks with herald impurity
        and approaches the critical bound 0."""
        pytest.importorskip("qutip")
        depths = []
        for r in (0.35, 0.7, 1.05):
            out = heralded_interorder_stats(r, herald_n=1, eta_a=1.0,
                                            eta_b=0.35)
            d = qng_depth(out["p_conditional"][:30], max_db=20.0)
            depths.append(d["depth_db"] if d["qng_input"] else 0.0)
        assert depths[0] > depths[1] > depths[2]
        assert depths[2] < 2.0             # approaching the bound

    def test_boundary_is_the_closed_form_of_displaced_squeezed_states(self):
        """Exact Fock probabilities of random displaced squeezed states with complex parameters (seeded) never exceed
        it, the optimal state reaches it, and near the vacuum the deficit 1 - P0 - B is (2/3)(1 - P0)^3."""
        qt = pytest.importorskip("qutip")
        from ultrafastq.hhg_click_statistics.qng import gaussian_deficit
        rng = np.random.default_rng(7)
        dim = 60
        for _ in range(60):
            a = rng.uniform(0.0, 2.0) * np.exp(1j * rng.uniform(0.0, 2 * np.pi))
            z = rng.uniform(0.0, 1.2) * np.exp(1j * rng.uniform(0.0, 2 * np.pi))
            p = np.abs((qt.displace(dim, a) * qt.squeeze(dim, z) * qt.basis(dim, 0)).unit().full().ravel()) ** 2
            assert 1.0 - p[0] - p[1] >= gaussian_deficit(1.0 - p[0]) - 1e-9
        p = np.abs((qt.displace(dim, 0.0995) * qt.squeeze(dim, 9.85e-3) * qt.basis(dim, 0)).unit().full().ravel()) ** 2
        D = gaussian_deficit(1.0 - p[0])                     # the optimal state for 1 - P0 = 0.01 sits on the boundary
        assert abs((1.0 - p[0] - p[1]) - D) < 1e-2 * D
        for x in (1e-3, 1e-4, 1e-6, 1e-8):
            assert gaussian_deficit(x) / x**3 == pytest.approx(2.0 / 3.0, rel=2e-3)
        p0g, b = gaussian_boundary()
        assert b[0] == 0.0 and b[-1] == 0.0 and np.all(np.diff(b, 2) <= 1e-12)   # concave, so mixtures stay below

    def test_weak_gaussian_states_are_not_qng(self):
        """"""
        qt = pytest.importorskip("qutip")
        dim = 30
        for a, r in ((0.0995, 9.85e-3), (0.2189, 4.74e-2), (0.0705, 4.92e-3)):
            p = np.abs((qt.displace(dim, a) * qt.squeeze(dim, r) * qt.basis(dim, 0)).unit().full().ravel()) ** 2
            assert not is_quantum_non_gaussian(float(p[0]), float(p[1]))
            assert not qng_depth(p, max_db=20.0)["qng_input"]

    def test_single_photon_open_ended_at_any_scan_and_contamination_finite(self):
        """The ideal single photon has no multi-photon component at any loss, so it stays QNG for any max_db; before,
        the fixed 1e-6 margin ended it at 31.7 dB with the default max_db = 40. A 1 % two-photon admixture, P(n >= 2) =
        0.01 T^2 against the Gaussian deficit (2/3) x^3, loses QNG near 18.3 dB."""
        fock1 = np.array([0.0, 1.0, 0.0, 0.0])
        for mx in (40.0, 120.0, 300.0):
            d = qng_depth(fock1, max_db=mx)
            assert d["open_ended"] and d["depth_db"] == mx
        T = 0.01 / ((2.0 / 3.0) * 1.01**3)                  # leading order of 0.01 T^2 = (2/3) (1.01 T)^3
        d = qng_depth(np.array([0.0, 0.99, 0.01, 0.0]), max_db=60.0)
        assert not d["open_ended"] and abs(d["depth_db"] + 10.0 * np.log10(T)) < 0.2


class TestDuanSimon:
    def test_vacuum_and_tmsv_exact(self):
        vac = MultimodeGaussianState.vacuum(2)
        out = duan_simon_criterion(vac.cov)
        assert np.isclose(out["value"], 2.0, rtol=1e-12)
        assert not out["violated"]
        r = 0.8
        tm = MultimodeGaussianState.two_mode_squeezed(r)
        out = duan_simon_criterion(tm.cov)
        assert np.isclose(out["value"], 2.0 * np.exp(-2 * r), rtol=1e-10)
        assert out["violated"]

    def test_product_states_never_violate(self):
        for r in (0.0, 0.5, 1.2):
            st = MultimodeGaussianState.from_single_modes(
                [GaussianState.squeezed_vacuum(r),
                 GaussianState.squeezed_vacuum(r)])
            out = duan_simon_criterion(st.cov)
            assert out["value"] >= 2.0 - 1e-10
        # consistency: violation iff log-negativity > 0 for TMSV+loss
        from ultrafastq.propagation import two_mode_entanglement_after_loss

        lossy = MultimodeGaussianState.two_mode_squeezed(0.8).loss(
            [0.6, 0.6])
        ds = duan_simon_criterion(lossy.cov)
        en = two_mode_entanglement_after_loss(0.8, 0.6)
        assert ds["violated"] == en["entangled"]
