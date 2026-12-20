"""General-degree polynomial×Gaussian states, multimode
LCoG with partial traces, GKP, non-Gaussianity diagnostics, and the C.1
merging/monitor additions."""

import numpy as np
import pytest
import qutip as qt
from scipy.stats import binom

from ultrafastq.nongaussian import (
    PolyGaussianState,
    SumOfGaussians,
    conditioned_cat_state,
    css_photon_moments,
    entangled_coherent_state,
    gaussian_reference,
    gaussian_unitary_distance,
    gkp_state,
    hs_non_gaussianity,
    negativity_under_loss,
    negativity_volume,
)

XV = np.linspace(-5, 5, 121)


def _nv(st):
    out = negativity_volume(st)
    return out["negativity_volume"] if isinstance(out, dict) else out


class TestPolyGaussian:
    @pytest.mark.parametrize("n", [0, 1, 2, 4])
    def test_fock_states_exact(self, n):
        st = PolyGaussianState.fock(n)
        assert np.max(np.abs(st.wigner(XV, XV).T - qt.wigner(qt.fock_dm(40, n), XV, XV, g=np.sqrt(2)))) < 1e-12
        ps = st.photon_statistics()
        assert np.isclose(ps["mean_n"], n, atol=1e-10) and abs(ps["var_n"]) < 1e-10

    def test_loss_gives_binomial_mixture(self):
        eta = 0.7
        st = PolyGaussianState.fock(3).loss(eta)
        rho = sum(binom.pmf(k, 3, eta) * qt.fock_dm(30, k) for k in range(4))
        assert np.max(np.abs(st.wigner(XV, XV).T - qt.wigner(rho, XV, XV, g=np.sqrt(2)))) < 1e-12
        assert np.isclose(st.photon_statistics()["var_n"], 3 * eta * (1 - eta), atol=1e-10)

    def test_symplectic_and_lcog_import(self):
        r = 0.4
        st = PolyGaussianState.fock(2).apply_symplectic(np.diag([np.exp(-r), np.exp(r)]))
        ref = qt.wigner(qt.squeeze(40, r) * qt.basis(40, 2), XV, XV, g=np.sqrt(2))
        assert np.max(np.abs(st.wigner(XV, XV).T - ref)) < 1e-6
        out = conditioned_cat_state(1.0, 1.4 + 0.3j)
        pg = PolyGaussianState.from_lcog(out["state"]).photon_statistics()
        m = css_photon_moments([1.0 + 1.4 + 0.3j, 1.0], [1.0, -out["zeta"]])
        assert np.isclose(pg["mean_n"], m["mean_n"], rtol=1e-10) and np.isclose(pg["var_n"], m["var_n"], rtol=1e-8)
        assert np.isclose(pg["qfi_phase_pure"], 4 * m["var_n"], rtol=1e-8)


    def test_photon_distribution_keeps_its_digits_at_any_count(self):
        """P(n) of displaced states from the characteristic function of the photon number: the Poisson law of a
        coherent state to round-off up to n = 60 (relative accuracy in the tail), a displaced squeezed state against
        its Fock-space amplitudes, a cat against its closed form; non-negative, summing to one."""
        from scipy.stats import poisson

        from ultrafastq.nongaussian import css_photon_distribution
        from ultrafastq.nongaussian.polynomial import PolyComponent

        for a in (1.0, 2.0, 3.0, 3.0 * np.exp(0.7j)):
            st = PolyGaussianState.from_lcog(SumOfGaussians.coherent(a))
            for n_max in (12, 26, 60):
                p = st.photon_distribution(n_max)
                ref = poisson.pmf(np.arange(n_max + 1), abs(a) ** 2)
                assert np.allclose(p, ref, rtol=1e-10, atol=1e-300)
                assert p.min() >= 0.0
        r, alpha, dim = 0.5, 1.5 - 0.7j, 220
        S = np.diag([np.exp(-r), np.exp(r)])
        st = PolyGaussianState([PolyComponent(1.0, np.zeros(2, complex), 0.5 * np.eye(2))]).apply_symplectic(S)
        st = st.displace(np.sqrt(2) * np.array([alpha.real, alpha.imag]))
        psi = (qt.displace(dim, alpha) * qt.squeeze(dim, r) * qt.basis(dim, 0)).full().ravel()
        p = st.photon_distribution(80)
        assert np.max(np.abs(p - np.abs(psi[:81]) ** 2)) < 1e-10 and abs(p.sum() - 1.0) < 1e-10 and p.min() > -1e-14
        out = conditioned_cat_state(2.0, 1.0)
        p = PolyGaussianState.from_lcog(out["state"]).photon_distribution(60)
        ref = css_photon_distribution([3.0, 2.0], [1.0, -out["zeta"]], n_max=60)
        assert np.allclose(p, ref, rtol=1e-8, atol=1e-300) and abs(p.sum() - 1.0) < 1e-12
        with pytest.raises(ArithmeticError, match="not a state"):          # a difference of states has negative entries
            PolyGaussianState([PolyComponent(1.0, np.zeros(2, complex), 0.5 * np.eye(2)),
                               PolyComponent(-0.5, np.array([2.0, 0.0], complex), 0.5 * np.eye(2))]).photon_distribution(8)

    def test_fock_polynomials_hold_to_their_degree_limit(self):
        """Fock states up to the limit of the monomial basis keep their norm, photon number and vanishing variance;
        above it the constructor refuses.  The Gaussian moments of high order are floats (35!! exceeds int64)."""
        from ultrafastq.nongaussian.polynomial import FOCK_DEGREE_LIMIT, _double_factorial_moment

        assert _double_factorial_moment(36) == pytest.approx(2.21643095476699771875e20, rel=1e-14)
        assert FOCK_DEGREE_LIMIT == 16
        for n in (8, 12, 16):
            st = PolyGaussianState.fock(n)
            ps = st.photon_statistics()
            assert abs(st.norm() - 1.0) < 1e-8 and abs(ps["mean_n"] - n) < 1e-6 and abs(ps["var_n"]) < 1e-5
            p = st.photon_distribution(n + 3)
            assert abs(p[n] - 1.0) < 1e-8 and np.abs(np.delete(p, n)).max() < 1e-8
        with pytest.raises(ValueError, match="monomial"):
            PolyGaussianState.fock(FOCK_DEGREE_LIMIT + 1)
        with pytest.raises(ValueError):
            PolyGaussianState.fock(-1)

    def test_photon_statistics_of_bright_states(self):
        """The variance is formed relative to the origin: a displaced single photon has Var n = 3|alpha|^2 and
        <n> = |alpha|^2 + 1 at any brightness."""
        from ultrafastq.nongaussian import kitten_state

        for a in (1.2, 50.0, 1e3, 1e6):
            ps = PolyGaussianState.from_lcog(kitten_state(a)).photon_statistics()
            assert np.isclose(ps["var_n"], 3 * a * a, rtol=1e-9) and np.isclose(ps["mean_n"], a * a + 1, rtol=1e-12)
        ps = PolyGaussianState.from_lcog(SumOfGaussians.coherent(1e5 * np.exp(0.3j))).photon_statistics()
        assert np.isclose(ps["var_n"], 1e10, rtol=1e-9) and abs(ps["mandel_q"]) < 1e-8

    def test_negativity_volume_definitions_and_window(self):
        """The method returns the Kenfack-Zyczkowski delta (the integral of |W| minus the norm) by default and the
        negative-part volume on request, half of it and the value of nongaussian.negativity_volume; its window holds
        the state (a Fock state of degree 20, a seven-peak GKP state), and a window that cuts the state is refused."""
        f1 = PolyGaussianState.fock(1)
        assert f1.negativity_volume() == pytest.approx(4 / np.sqrt(np.e) - 2, abs=2e-4)
        assert f1.negativity_volume(definition="negative_part") == pytest.approx(0.5 * f1.negativity_volume(), rel=1e-12)
        assert f1.negativity_volume(definition="negative_part") == pytest.approx(_nv(SumOfGaussians.fock1()), abs=2e-4)
        rr = np.linspace(0.0, 12.0, 240001)                         # |10>: the radial integral of |W_10|
        from scipy.special import eval_laguerre
        ref = np.trapezoid(np.abs(eval_laguerre(10, 2 * rr**2)) * np.exp(-rr**2) * 2 * rr, rr) - 1.0
        assert PolyGaussianState.fock(10).negativity_volume(n=601) == pytest.approx(ref, abs=2e-3)
        gk = gkp_state(0.3, 7)
        pg = PolyGaussianState.from_lcog(gk)
        delta = pg.negativity_volume()
        ref = negativity_volume(gk)
        assert delta == pytest.approx(ref["kz_delta"], abs=1e-3) and delta == pytest.approx(0.9257, abs=1e-3)
        assert pg.negativity_volume(definition="negative_part") == pytest.approx(ref["negativity_volume"], abs=1e-3)
        with pytest.raises(ValueError, match="holds"):
            pg.negativity_volume(half_width=7.0)                    # the outer peaks at 6 sqrt(pi) = 10.6 lie outside
        with pytest.raises(ValueError):
            pg.negativity_volume(definition="volume")
        assert abs(PolyGaussianState.from_lcog(SumOfGaussians.coherent(2.0)).negativity_volume()) < 1e-9


class TestMultimodeAndGKP:
    def test_gkp_matches_fock_oracle(self):
        d = 0.35
        g = gkp_state(d, 5)
        dim, r = 80, -np.log(d)
        xk = 2 * np.arange(-2, 3) * np.sqrt(np.pi)
        psi = sum(np.exp(-0.5 * d**2 * x**2) * qt.displace(dim, x / np.sqrt(2)) * qt.squeeze(dim, r) * qt.basis(dim, 0) for x in xk).unit()
        xv = np.linspace(-8, 8, 161)
        assert np.max(np.abs(g.wigner(xv, xv).T - qt.wigner(psi, xv, xv, g=np.sqrt(2)))) < 1e-4
        assert np.isclose(g.norm(), 1.0) and _nv(g) > 0.3

    @pytest.mark.parametrize("a,b", [(0.5, 0.5), (1.0, 0.7), (2.0, 2.0)])
    def test_ecs_reduced_linear_entropy_closed_form(self, a, b):
        ecs = entangled_coherent_state(a, b)
        oa, ob = np.exp(-2 * a**2), np.exp(-2 * b**2)
        N = 2 * (1 + oa * ob)
        C = np.array([[1.0, ob], [ob, 1.0]]) / N
        G = np.array([[1.0, oa], [oa, 1.0]])
        assert np.isclose(ecs.reduced_linear_entropy(0), 1 - np.trace(C @ G @ C @ G), atol=1e-10)
        assert np.isclose(ecs.purity(), 1.0, atol=1e-10)
        red = ecs.partial_trace(0)
        assert np.isclose(red.norm(), 1.0, atol=1e-10)

    def test_witness_and_loss(self):
        assert entangled_coherent_state(0.5, 0.5).covariance_witness([0])["log_negativity_covariance"] > 0.3
        # second moments are blind to the entanglement of a large-amplitude ECS (S_L = 0.5)
        assert entangled_coherent_state(2.0, 2.0).covariance_witness([0])["log_negativity_covariance"] < 0.01
        lossy = entangled_coherent_state(1.0, 1.0).loss([0.8, 0.8])
        assert lossy.purity() < 1.0 and np.isclose(lossy.norm(), 1.0)


class TestDiagnosticsAndHygiene:
    def test_gaussian_states_have_zero_diagnostics(self):
        coh = SumOfGaussians.coherent(1.3)
        assert abs(hs_non_gaussianity(coh)["delta_hs"]) < 1e-9
        assert abs(gaussian_unitary_distance(coh)["distance"]) < 1e-8
        assert np.allclose(gaussian_reference(coh).moments()["mean"], coh.moments()["mean"])

    def test_cat_diagnostics_and_loss(self):
        cat = conditioned_cat_state(1.0, 1.4)["state"]
        assert 0.1 < hs_non_gaussianity(cat)["delta_hs"] < 0.2
        gu = gaussian_unitary_distance(cat)
        assert 0.05 < gu["distance"] < 0.12 and abs(gu["alpha"] - 2.54) < 0.05
        nv = negativity_under_loss(cat, [1.0, 0.7, 0.5])["negativity_volume"]
        assert nv[0] > nv[1] > 0 and nv[2] < 1e-6

    def test_merge_reduce_monitor(self):
        st = SumOfGaussians.coherent(0.5)
        doubled = SumOfGaussians(st.components + st.components, origin=st.origin)
        merged = doubled.merge_duplicates()
        assert len(merged.components) == 1 and np.isclose(merged.norm(), 2.0)
        a, b = SumOfGaussians.coherent(0.0), SumOfGaussians.coherent(1e-4)
        mix = SumOfGaussians([a.components[0], b.components[0].__class__(1.0, b.components[0].mu + 0j, b.components[0].sigma)], origin=a.origin)
        red = mix.reduce(tol=1e-3)
        assert red["n_components"] == 1 and red["error_bound"] < 1e-3
        cat = conditioned_cat_state(1.0, 1.4)["state"]
        assert cat.reduce(tol=1e-6)["n_components"] == 4                 # distinct components are kept
        mon = cat.cancellation_monitor(np.linspace(-3, 5, 41), np.linspace(-3, 3, 41))
        assert 0 <= mon["digits_lost"] < 4


def test_loss_channels_take_a_transmission():
    """A transmission outside [0, 1] is not a channel: the three LCoG loss maps raise instead of returning an
    operator that is not a state."""
    import pytest

    from ultrafastq.nongaussian import SumOfGaussians
    from ultrafastq.nongaussian.multimode_lcog import entangled_coherent_state

    fock1, ecs = SumOfGaussians.fock1(), entangled_coherent_state(1.0, 1.0)
    for eta in (1.3, -0.1, float("nan")):
        with pytest.raises(ValueError, match="transmission"):
            fock1.loss(eta)
        with pytest.raises(ValueError, match="transmission"):
            ecs.loss([eta, 1.0])
    assert abs(fock1.loss(1.0).norm() - 1.0) < 1e-12 and abs(fock1.loss(0.0).norm() - 1.0) < 1e-12
    assert np.allclose(ecs.loss([1.0, 1.0]).moments()["covariance"], ecs.moments()["covariance"])
