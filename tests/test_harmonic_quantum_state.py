"""Quantum driver -> quantum harmonic state.

The harmonic state under a quantum driver is the mixture of the Gaussian
harmonic states of the driver ensemble (exact for P-representable drivers
in the displacement picture); a flagged linear-response mode gives the
weak-conversion transfer of a bright Gaussian driver's fluctuations.
"""

import numpy as np
import pytest

from ultrafastq.drivers import (
    AmplitudeSqueezedDriver,
    BSVDriver,
    CoherentDriver,
    PhaseSqueezedDriver,
    ThermalDriver,
)
from ultrafastq.experiment import harmonic_quantum_state
from ultrafastq.gaussian_multimode import (
    GaussianMixture,
    MultimodeGaussianState,
    gaussian_mode_moments,
)
from ultrafastq.media import GasJet
from ultrafastq.states import GaussianState
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
KW = dict(n_cycles=6, pts_per_cycle=140, orders=(3, 5, 7))


def _coherent_state(alphas):
    n = len(alphas)
    mean = np.zeros(2 * n)
    mean[0::2] = np.sqrt(2) * np.real(alphas)
    mean[1::2] = np.sqrt(2) * np.imag(alphas)
    return MultimodeGaussianState(mean, 0.5 * np.eye(2 * n))


class TestGaussianMixture:
    def test_mixture_covariance_and_photon_statistics(self):
        """ANALYTIC: two coherent states with random sign: mean 0, cov =
        vacuum + spread; g² of a coherent mixture = <n_k²>/<n_k>²."""
        a = 2.0
        mix = GaussianMixture([0.5, 0.5], [_coherent_state([a]), _coherent_state([-a])])
        assert np.allclose(mix.mean, 0.0)
        assert np.allclose(mix.cov, np.diag([0.5 + 2 * a**2, 0.5]))
        ps = mix.photon_statistics(0)
        assert np.isclose(ps["mean_n"], a**2) and np.isclose(ps["g2"], 1.0)
        mix2 = GaussianMixture([0.5, 0.5], [_coherent_state([1.0]), _coherent_state([3.0])])
        n1, n2 = 1.0, 9.0
        assert np.isclose(mix2.photon_statistics(0)["g2"], 0.5 * (n1**2 + n2**2) / (0.5 * (n1 + n2)) ** 2)

    def test_cross_moment_of_product_coherent_states(self):
        st = _coherent_state([1.0 + 0.5j, 2.0])
        mix = GaussianMixture([1.0], [st])
        cm = mix.cross_moment(0, 1)
        assert np.isclose(cm["mean_ninj"], abs(1.0 + 0.5j) ** 2 * 4.0) and np.isclose(cm["cross_g2"], 1.0)
        assert np.isclose(gaussian_mode_moments(GaussianState.vacuum().displaced(2.0))["mean_n"], 4.0)

    def test_squeezing_report_phase_diffusion(self):
        sq = GaussianState.squeezed_vacuum(0.6).displaced(2.0)
        comps = [MultimodeGaussianState(sq.mean * s, sq.cov) for s in (1.0, -1.0)]
        mix = GaussianMixture([0.5, 0.5], comps)
        rep = mix.squeezing_report(0)
        assert rep["all_components_squeezed"] and not rep["genuine_squeezing"]
        assert rep["mixture_min_variance"] > 0.5


class TestMixtureLink:
    def test_coherent_driver_collapses_to_classical(self):
        out = harmonic_quantum_state(CoherentDriver(), GasJet(0.5), E0, W, coupling=8.0, **KW)
        assert len(out["mixture"].states) == 1 and out["mode"] == "amplitude"
        assert np.allclose(out["mixture"].cov, out["classical_state"].cov)
        assert np.allclose(np.abs(out["mixture"].mean), np.abs(out["classical_state"].mean))
        assert out["squeezing"][3]["genuine_squeezing"]          # weak-emission joint state
        assert out["witness"]["entangled_certified"]

    @pytest.mark.parametrize("drv", [ThermalDriver(), BSVDriver(1)])
    def test_bright_mixture_g2_is_the_intensity_moment_ratio(self, drv):
        """ANALYTIC: coherent components -> g² = Σ w n_k² / (Σ w n_k)² exactly."""
        out = harmonic_quantum_state(drv, GasJet(0.5), E0, W, n_samples=16, coupling=300.0,
                                     component="coherent", **KW)
        mix = out["mixture"]
        nk = np.array([gaussian_mode_moments(s.reduced_single(0))["mean_n"] for s in mix.states])
        w = mix.weights
        assert np.isclose(out["photon_statistics"][3]["g2"], np.sum(w * nk**2) / np.sum(w * nk) ** 2, rtol=1e-10)
        assert out["photon_statistics"][3]["g2"] > 1.5

    def test_bsv_more_bunched_than_thermal_and_phase_diffused(self):
        th = harmonic_quantum_state(ThermalDriver(), GasJet(0.5), E0, W, n_samples=16, coupling=8.0, **KW)
        bs = harmonic_quantum_state(BSVDriver(1), GasJet(0.5), E0, W, n_samples=16, coupling=8.0, **KW)
        assert bs["photon_statistics"][3]["g2"] > th["photon_statistics"][3]["g2"] > 1.0
        for out in (th, bs):
            rep = out["squeezing"][3]
            assert rep["all_components_squeezed"] and not rep["genuine_squeezing"]
            assert out["witness"]["log_negativity_covariance"] < 1e-9     # inconclusive
        # sign-random BSV: odd-harmonic displacements average to ~0 in the mixture
        m = bs["mixture"].mean
        comp = np.mean([np.linalg.norm(s.mean) for s in bs["mixture"].states])
        assert np.linalg.norm(m) < 0.3 * comp

    def test_modes_and_errors(self):
        out = harmonic_quantum_state(BSVDriver(1), GasJet(0.5), E0, W, n_samples=6, coupling=8.0,
                                     mode="trajectory", **KW)
        assert out["mode"] == "trajectory" and len(out["mixture"].states) == 6
        with pytest.raises(ValueError):
            harmonic_quantum_state(BSVDriver(1), GasJet(0.5), E0, W, mode="nope", **KW)
        with pytest.raises(ValueError):
            harmonic_quantum_state(BSVDriver(1), GasJet(0.5), E0, W, component="nope", **KW)


class TestLinearResponse:
    def test_coherent_driver_gives_coherent_harmonics(self):
        out = harmonic_quantum_state(CoherentDriver(), GasJet(0.5), E0, W, mode="linear_response",
                                     coupling=300.0, **KW)
        for q in (3, 5, 7):
            # minimal added noise ½|1 − det L| leaves a coherent driver's harmonics coherent to
            # within the shear of the intensity-dependent harmonic phase (< 1 % of vacuum here)
            assert np.isclose(out["squeezing"][q]["min_variance"], 0.5, atol=1e-2)
            assert abs(out["photon_statistics"][q]["mandel_q"]) < 2e-2
        assert out["driver_kind"] == "coherent"

    def test_amplitude_squeezed_driver_gives_sub_poissonian_h3(self):
        """ANALYTIC: V_amp = 1/2 − ℓ²(1/2 − V_a), ℓ = p|α_q|/√n̄ with the
        finite-difference nonlinearity p."""
        r = 1.0
        out = harmonic_quantum_state(AmplitudeSqueezedDriver(r=r, nbar=1e4), GasJet(0.5), E0, W,
                                     mode="linear_response", coupling=300.0, **KW)
        s3 = out["squeezing"][3]
        ell = s3["transfer_gain_amplitude"]
        # copy-model closed form ½ − ℓ²(½ − ½e^{-2r}) is recovered to 1 % where L₃ is close to a scaled rotation
        assert np.isclose(s3["min_variance"], 0.5 - ell**2 * (0.5 - 0.5 * np.exp(-2 * r)), rtol=1e-2)
        assert s3["squeezed"] and s3["physical"] and out["photon_statistics"][3]["mandel_q"] < -0.05
        n3 = out["photon_statistics"][3]["mean_n"]
        assert np.isclose(ell, s3["effective_nonlinearity"] * np.sqrt(n3) / np.sqrt(1e4), rtol=0.05)

    def test_phase_squeezed_driver_gives_phase_squeezed_h3(self):
        r = 1.0
        out = harmonic_quantum_state(PhaseSqueezedDriver(r=r, nbar=1e4), GasJet(0.5), E0, W,
                                     mode="linear_response", coupling=300.0, **KW)
        s3 = out["squeezing"][3]
        ell_p = s3["transfer_gain_phase"]
        assert np.isclose(s3["min_variance"], 0.5 - ell_p**2 * (0.5 - 0.5 * np.exp(-2 * r)), rtol=1e-2)
        assert out["photon_statistics"][3]["mandel_q"] > 0.1

    def test_flags_and_errors(self):
        out = harmonic_quantum_state(AmplitudeSqueezedDriver(r=1.0, nbar=1e2), GasJet(0.5), E0, W,
                                     mode="linear_response", coupling=1000.0, **KW)
        # with the minimal added noise every single-mode output is physical by construction; the
        # linearization flag still trips when the gain exceeds one or the relative noise is large
        assert out["squeezing"][3]["physical"] and not out["linearization_valid"]
        copy = harmonic_quantum_state(AmplitudeSqueezedDriver(r=1.0, nbar=1e2), GasJet(0.5), E0, W,
                                      mode="linear_response", coupling=1000.0, noise_model="copy", **KW)
        assert not copy["squeezing"][3]["physical"]                                  # the copy picture fails there
        with pytest.raises(ValueError):
            harmonic_quantum_state(ThermalDriver(), GasJet(0.5), E0, W, mode="linear_response", **KW)
        assert "not a unitary map" in out["scope"]
