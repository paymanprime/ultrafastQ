"""Anchors for kerr_bsv (Rasputnyi et al., Optica 13, 1232 (2026); arXiv:2512.17797).

Physical phase arithmetic exact. Kerr map: intensities invariant
IDENTICALLY (photon statistics untouched); gamma = 0 gives Gaussian
nulls. Small-phase laws: <xp> = 3 gamma v^2 (0.3%), conditional-mean
cubic coefficient = gamma (weighted fit, 5%). Multimode, both regimes:
fixed gamma -> coherence damping (monotone decrease of the cubic);
fixed gamma<I> -> stabilization against wrapping (monotone increase of
the normalized cubic cumulant). f-2f regression: exact round trip.
Mixture decomposition: eta = 1 pure single component; component
squeezing == -0.5 ln(eta e^{-2r} + 1 - eta) (the propagation-module
absorption r_eff) to 1e-12; Wigner negativity flagged unobservable for
the mixture.
"""

import numpy as np

from ultrafastq.kerr_bsv import (
    f2f_single_shot,
    husimi_s_shape,
    kerr_map_ensemble,
    kerr_phase,
    nongaussianity_measures,
    rasputnyi2026_preset,
    retrieve_kerr_constant,
    sample_bsv_husimi,
    squeezed_coherent_mixture_decomposition,
)


class TestBasics:
    def test_kerr_phase_arithmetic(self):
        assert np.isclose(kerr_phase(1e16, 2.7e-20, 1e-3, 8e-7),
                          2.0 * np.pi * 0.3375, rtol=1e-12)

    def test_sampler_variances(self):
        s = sample_bsv_husimi(1.5, n_samples=400000,
                              rng=np.random.default_rng(2))
        assert np.isclose(np.var(np.real(s)), (np.exp(3) + 1) / 4,
                          rtol=0.02)
        assert np.isclose(np.var(np.imag(s)), (np.exp(-3) + 1) / 4,
                          rtol=0.02)
        v = sample_bsv_husimi(0.0, n_samples=200000,
                              rng=np.random.default_rng(3))
        assert np.isclose(np.var(np.real(v)), 0.5, rtol=0.02)


class TestKerrMap:
    s = sample_bsv_husimi(1.5, n_samples=400000,
                          rng=np.random.default_rng(2))

    def test_intensity_invariance_exact(self):
        out = kerr_map_ensemble(self.s, 0.3)
        assert np.allclose(np.abs(out["samples"]) ** 2,
                           np.abs(self.s) ** 2, rtol=1e-12)

    def test_gamma_zero_gaussian_nulls(self):
        ng = nongaussianity_measures(self.s)
        assert abs(ng["xp_moment"]) < 0.03
        assert abs(ng["excess_kurtosis_p"]) < 0.05
        assert not husimi_s_shape(self.s)["s_shaped"]

    def test_small_gamma_xp_law(self):
        g = 0.002
        out = kerr_map_ensemble(self.s, g)
        ng = nongaussianity_measures(out["samples"])
        vx = float(np.var(np.real(self.s)))
        assert np.isclose(ng["xp_moment"], 3.0 * g * vx**2, rtol=0.05)

    def test_cubic_coefficient_is_gamma(self):
        g = 0.005
        sh = husimi_s_shape(kerr_map_ensemble(self.s, g)["samples"])
        assert np.isclose(sh["cubic_coeff"], g, rtol=0.05)
        assert sh["fit_r2"] > 0.98
        assert sh["s_shaped"]

    def test_nongaussianity_grows_with_gamma(self):
        cums = [abs(nongaussianity_measures(
            kerr_map_ensemble(self.s, g)["samples"])
            ["cubic_cross_cumulant"]) for g in (0.002, 0.005, 0.01)]
        assert cums[0] < cums[1] < cums[2]


class TestMultimodeRegimes:
    def test_fixed_gamma_coherence_damping(self):
        """At fixed gamma the other modes damp the observed cubic."""
        g, cubs = 0.01, []
        for M in (1, 3, 6):
            sm = sample_bsv_husimi(1.5, n_modes=M, n_samples=300000,
                                   rng=np.random.default_rng(3))
            sh = husimi_s_shape(kerr_map_ensemble(sm, g)["samples"][0])
            cubs.append(sh["cubic_coeff"])
        assert cubs[0] > cubs[1] > cubs[2] > 0

    def test_fixed_phase_stabilization(self):
        """At fixed nonlinear phase gamma<I_tot>, more modes reduce
        intensity noise and STABILIZE the S against wrapping."""
        norms = []
        for M in (1, 3, 6):
            sm = sample_bsv_husimi(1.5, n_modes=M, n_samples=300000,
                                   rng=np.random.default_rng(3))
            I_mean = np.mean(np.sum(np.abs(sm) ** 2, axis=0))
            ng = nongaussianity_measures(
                kerr_map_ensemble(sm, 1.0 / I_mean)["samples"][0])
            norms.append(abs(ng["cubic_cross_cumulant"])
                         / ng["x_variance"] ** 2)
        assert norms[0] < norms[1] < norms[2]


class TestF2F:
    def test_retrieval_round_trip(self):
        s = sample_bsv_husimi(1.5, n_samples=100000,
                              rng=np.random.default_rng(5))
        clean = retrieve_kerr_constant(f2f_single_shot(s, 0.05))
        assert np.isclose(clean["gamma"], 0.05, rtol=1e-10)
        assert clean["correlation"] > 1.0 - 1e-10
        noisy = retrieve_kerr_constant(
            f2f_single_shot(s, 0.05, phase_noise=0.1,
                            rng=np.random.default_rng(6)))
        assert np.isclose(noisy["gamma"], 0.05, rtol=0.02)


class TestMixtureDecomposition:
    def test_lossless_pure_single_component(self):
        d = squeezed_coherent_mixture_decomposition(1.2, eta=1.0)
        assert d["pure_single_component"]
        assert np.isclose(d["component_squeezing"], 1.2, rtol=1e-12)
        assert np.isclose(d["displacement_variance"], 0.0, atol=1e-12)

    def test_lossy_matches_absorption_r_eff(self):
        """Cross-module identity: the component squeezing equals the
        propagation module's absorption-channel effective squeezing
        r_eff = -0.5 ln(eta e^{-2r} + 1 - eta)."""
        for r, eta in ((1.2, 0.7), (2.0, 0.3)):
            d = squeezed_coherent_mixture_decomposition(r, eta)
            r_eff = -0.5 * np.log(eta * np.exp(-2 * r) + 1 - eta)
            assert np.isclose(d["component_squeezing"], r_eff,
                              rtol=1e-12)
            assert d["valid"]
            assert d["displacement_variance"] > 0
            assert d["component_squeezing"] < r
            assert d["wigner_negativity_observable_mixture"] is False

    def test_preset_metadata(self):
        p = rasputnyi2026_preset()
        assert np.isclose(p["r_physical"], np.arcsinh(1e6), rtol=1e-9)
        mean_I = 0.25 * (np.exp(3) + np.exp(-3) + 2)
        assert np.isclose(p["kerr_gamma"] * mean_I, 1.0, rtol=1e-12)


def test_s_shape_needs_a_fit_that_explains_the_data():
    """``s_shaped`` requires the cubic fit to explain the conditional mean (R^2 >= r2_min = 0.9). At the preset's
    gamma<I> = 1 the brightest shots wrap, the fit explains nothing (R^2 < 0) and the Husimi is no S (before, the flag
    ignored the fit and said it was); at the onset gamma<I> = 0.02 it is one, with c3 = gamma."""
    p = rasputnyi2026_preset()
    s = sample_bsv_husimi(p["r_sample"], n_samples=200000, rng=np.random.default_rng(2))
    spiral = husimi_s_shape(kerr_map_ensemble(s, p["kerr_gamma"])["samples"])
    assert spiral["fit_r2"] < 0.0 and not spiral["s_shaped"] and spiral["r2_min"] == 0.9
    onset = kerr_map_ensemble(s, 0.02 * p["kerr_gamma"])["samples"]
    sh = husimi_s_shape(onset)
    assert sh["fit_r2"] > 0.98 and sh["s_shaped"] and abs(sh["cubic_coeff"] / (0.02 * p["kerr_gamma"]) - 1) < 0.1
    assert not husimi_s_shape(onset, r2_min=0.9999)["s_shaped"]


def test_extra_modes_leave_the_small_phase_cubic_and_shift_the_linear_term():
    """The corrected multimode statement of the module docstring: at small gamma the other modes add gamma <I_rest> to
    the linear coefficient and leave the cubic at gamma."""
    r, g = 1.5, 0.002
    v, vp = 0.25 * (np.exp(2 * r) + 1), 0.25 * (np.exp(-2 * r) + 1)
    s4 = sample_bsv_husimi(r, n_modes=4, n_samples=200000, rng=np.random.default_rng(3))
    sh = husimi_s_shape(kerr_map_ensemble(s4, g)["samples"][0])
    assert abs(sh["cubic_coeff"] / g - 1) < 0.1
    assert abs(sh["linear_coeff"] / (g * (vp + 3 * (v + vp))) - 1) < 0.05
