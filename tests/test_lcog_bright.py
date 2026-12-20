"""LCoG representation in the bright regime.

The displaced frame keeps every component mean O(1) around a real origin,
so the cat |α+δα⟩ − ζ|α⟩ is represented at |α| = 10³ and 10⁶ with errors
that follow the predicted law ε|α||δα|; Wigner functions, negativity,
loss transfer and photon-number moments are checked against the α = 0
reference (translation invariance) and closed forms.
"""

import numpy as np
import pytest

from ultrafastq.nongaussian import (
    SumOfGaussians,
    conditioned_cat_state,
    css_photon_moments,
    kitten_state,
    negativity_volume,
    photon_number_distribution,
    photon_number_moments,
)

XV = np.linspace(-4.5, 4.5, 121)
DA = 1.4 + 0.3j


def _nv(state):
    out = negativity_volume(state)
    return out["negativity_volume"] if isinstance(out, dict) else out


@pytest.fixture(scope="module")
def reference():
    st = conditioned_cat_state(0.0, DA)["state"]
    return st, st.wigner_relative(XV, XV), _nv(st)


class TestTranslationInvariance:
    @pytest.mark.parametrize("alpha, tol", [(1e3, 1e-11), (1e6, 1e-8), (1e9, 1e-5)])
    def test_cat_wigner_in_displaced_frame(self, reference, alpha, tol):
        _, W0, _ = reference
        st = conditioned_cat_state(alpha, DA)["state"]
        W = st.wigner_relative(XV, XV)
        assert np.max(np.abs(W - W0)) < tol
        assert np.isclose(st.origin[0], np.sqrt(2) * (alpha + DA.real / 2), rtol=1e-12)

    def test_error_grows_linearly_with_alpha(self, reference):
        """The residual is the phase rounding ε|α||δα|: ×10³ per decade³."""
        _, W0, _ = reference
        errs = [np.max(np.abs(conditioned_cat_state(a, DA)["state"].wigner_relative(XV, XV) - W0))
                for a in (1e3, 1e6, 1e9)]
        assert 1e2 < errs[1] / errs[0] < 1e4 and 1e2 < errs[2] / errs[1] < 1e4

    def test_negativity_volume_invariant(self, reference):
        _, _, nv0 = reference
        for a in (1e3, 1e6):
            assert abs(_nv(conditioned_cat_state(a, DA)["state"]) - nv0) < 1e-9 * nv0 + 1e-12

    def test_kitten_at_1e6(self):
        k0, k6 = kitten_state(0.0 + 0j), kitten_state(1e6 + 0.3j)
        assert np.max(np.abs(k6.wigner_relative(XV, XV) - k0.wigner_relative(XV, XV))) < 1e-9
        assert np.isclose(k6.mean_photon_number(), abs(1e6 + 0.3j) ** 2 + 1, rtol=1e-12)

    def test_loss_transfer_at_1e6(self):
        eta = 0.7
        l6 = conditioned_cat_state(1e6, DA)["state"].loss(eta)
        l0 = conditioned_cat_state(0.0, DA)["state"].loss(eta)
        assert np.max(np.abs(l6.wigner_relative(XV, XV) - l0.wigner_relative(XV, XV))) < 1e-8
        assert np.allclose(l6.origin, np.sqrt(eta) * conditioned_cat_state(1e6, DA)["state"].origin)


class TestPhotonMoments:
    def test_lcog_mean_matches_closed_form(self):
        for a in (1.0, 1e3, 1e6):
            out = conditioned_cat_state(a, DA)
            m = css_photon_moments([a + DA, a], [1.0, -out["zeta"]])
            assert np.isclose(photon_number_moments(out["state"])["mean_n"], m["mean_n"], rtol=1e-12)

    def test_moments_match_pn_route_at_small_alpha(self):
        out = conditioned_cat_state(1.0, DA)
        pn = photon_number_distribution(out["state"], n_max=40)
        n = np.arange(41)
        mn = (pn * n).sum()
        var = (pn * n**2).sum() - mn**2
        m = css_photon_moments([1.0 + DA, 1.0], [1.0, -out["zeta"]])
        assert np.isclose(m["mean_n"], mn, atol=1e-6) and np.isclose(m["var_n"], var, atol=1e-5)

    def test_mandel_q_converges_in_the_bright_limit(self):
        qs = [css_photon_moments([a + DA, a], [1.0, -conditioned_cat_state(a, DA)["zeta"]])["mandel_q"]
              for a in (1e6, 1e9)]
        assert abs(qs[0] - qs[1]) < 1e-4 and 0.5 < qs[0] < 0.7

    def test_pointwise_pn_limited_and_documented(self):
        with pytest.raises(ValueError):
            photon_number_distribution(conditioned_cat_state(1e3, DA)["state"])


class TestNumericalHygiene:
    def test_report_and_usable_range(self):
        r6 = conditioned_cat_state(1e6, DA)["state"].numerical_report()
        r12 = conditioned_cat_state(1e13, DA)["state"].numerical_report()
        assert r6["usable"] and r6["phase_error_estimate"] < 1e-9
        assert not r12["usable"]
        assert r6["norm_deviation"] < 1e-12 and r6["n_components"] == 4

    def test_removed_factor_was_the_cancellation(self):
        """exp(μ·μ − 2α_iα_j*) ≡ 1: exact at small |α|, off by 5e-4 at 1e6."""
        def factor(ai, aj):
            xi, pi_ = np.sqrt(2) * ai.real, np.sqrt(2) * ai.imag
            xj, pj = np.sqrt(2) * aj.real, np.sqrt(2) * aj.imag
            mu = np.array([(xi + xj) / 2 + 1j * (pi_ - pj) / 2, (pi_ + pj) / 2 + 1j * (xj - xi) / 2])
            return np.exp(mu @ mu - 2 * ai * np.conj(aj))
        assert abs(factor(1.0 + 0.5j, 2.4 - 0.2j) - 1.0) < 1e-12
        assert abs(factor(1e6 + 0j, 1e6 + DA) - 1.0) > 1e-4

    def test_prune_keeps_cat_cross_terms(self):
        st = conditioned_cat_state(1e3, DA)["state"]
        assert len(st.prune().components) == 4
        extra = SumOfGaussians(st.components + [type(st.components[0])(1e-20, np.array([5.0 + 0j, 0j]),
                                                                        0.5 * np.eye(2))], origin=st.origin)
        assert len(extra.prune(1e-15).components) == 4

    def test_absolute_frame_equivalence(self):
        st = conditioned_cat_state(1.3, DA)["state"]
        x = np.linspace(-3, 6, 91)
        assert np.allclose(st.absolute_frame().wigner(x, x), st.wigner(x, x), atol=1e-12)
        assert np.allclose(st.absolute_frame().origin, 0.0)
        assert np.allclose(st.recentered([1.0, -0.5]).wigner(x, x), st.wigner(x, x), atol=1e-12)
