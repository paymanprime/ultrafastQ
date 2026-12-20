"""Analytic anchors for the applications layer."""

import numpy as np

from ultrafastq.applications import (
    attosecond_delay_metrology,
    coincidence_imaging_snr,
    cramer_rao_bound,
    etpa_rates,
    ghost_imaging,
    heralded_absorption_snr,
    interferometer_phase_sensitivity,
    phase_qfi,
    scaling_comparison,
    twin_beam_absorption,
    xray_ghost_imaging_budget,
    xuv_absorption_scan,
)
from ultrafastq.theory import sfpg_jsa


class TestSpectroscopy:
    ws = np.linspace(0.05, 1.4, 200)

    def test_etpa_linear_vs_quadratic_and_crossover(self):
        """Entangled rate is linear at low flux; classical quadratic; a
        BROADER pair spectrum (longer plateau ridge) shortens the
        entanglement time and pushes the classical crossover to higher
        flux — the SFPG broadband advantage."""
        jsa_broad = sfpg_jsa(self.ws, self.ws, 3, 0.4, 0.01,
                             plateau_cutoff=0.9)
        jsa_narrow = sfpg_jsa(self.ws, self.ws, 3, 0.4, 0.01,
                              plateau_cutoff=0.3)
        probe = np.array([1.0])
        xb = etpa_rates(jsa_broad, self.ws, self.ws, probe)
        xn = etpa_rates(jsa_narrow, self.ws, self.ws, probe)
        assert xb["entanglement_time"] < xn["entanglement_time"]
        assert xb["crossover_flux"] > xn["crossover_flux"]
        # linear regime: flux 1e-4..1e-2 of crossover (non-empty by
        # construction)
        flux = xb["crossover_flux"] * np.logspace(-4, -2, 20)
        out = etpa_rates(jsa_broad, self.ws, self.ws, flux)
        ratio = out["rate_entangled"] / (out["sigma_entangled"] * flux)
        assert len(flux) == 20
        assert np.allclose(ratio, 1.0, rtol=0.02)
        # classical strictly quadratic
        assert np.allclose(out["rate_classical"],
                           out["rate_classical"][0] * (flux / flux[0]) ** 2,
                           rtol=1e-9)

    def test_xuv_absorption_line_retrieval(self):
        h = np.linspace(10, 30, 4000)
        s = np.ones_like(h)
        out = xuv_absorption_scan(h, s, line_center=21.3, line_width=0.8,
                                  depth=0.6)
        assert abs(out["fit_center"] - 21.3) < 0.05
        assert abs(out["fit_width"] - 0.8) < 0.08
        assert out["transmitted"].min() > 0.39  # depth respected

    def test_heralded_snr(self):
        base = heralded_absorption_snr(0.01, 10000, 0.5,
                                       background_per_shot=0.0)
        assert np.isclose(base["improvement"], 1.0)
        noisy = heralded_absorption_snr(0.01, 10000, 0.5,
                                        background_per_shot=5.0)
        assert noisy["improvement"] > 5.0


class TestSensing:
    def test_interferometer_squeezing_gain(self):
        out = interferometer_phase_sensitivity(alpha=100.0, r=1.0,
                                               n_shots=400)
        assert np.isclose(out["delta_phi"],
                          np.exp(-1.0) / (100.0 * 20.0), rtol=1e-12)
        assert np.isclose(out["shot_noise_limit"] / out["delta_phi"],
                          np.e, rtol=1e-12)
        assert out["heisenberg_limit"] < out["delta_phi"]

    def test_twin_beam_nrf_is_one_minus_the_efficiency_at_any_gain(self):
        """The photon-number difference of a lossy two-mode squeezed vacuum has Var(n_s - n_i)/(<n_s> + <n_i>) =
        1 - eta: from the moments of its covariance matrix (thermal marginals, Cov(n_s, n_i) = |<a_s a_i>|^2) and
        from simulated photocurrents."""
        from ultrafastq.applications import simulate_twin_beam_currents
        from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic

        for r, eta in ((0.3, 0.9), (1.5, 0.8), (1.5, 0.5), (2.0, 0.6)):
            cov = MultimodeGaussianState.vacuum(2).apply_symplectic(
                two_mode_squeezer_symplectic(2, 0, 1, r)).loss([eta, eta]).cov          # x1 p1 x2 p2, vacuum 1/2
            n_s = 0.5 * (cov[0, 0] + cov[1, 1] - 1.0)
            n_i = 0.5 * (cov[2, 2] + cov[3, 3] - 1.0)
            m = 0.5 * (cov[0, 2] - cov[1, 3]) + 0.5j * (cov[0, 3] + cov[1, 2])       # <a_s a_i>
            var_diff = (n_s**2 + n_s) + (n_i**2 + n_i) - 2 * abs(m) ** 2
            out = twin_beam_absorption(r, detection_efficiency=eta)
            assert np.isclose(var_diff / (n_s + n_i), 1 - eta, rtol=1e-10)
            assert np.isclose(out["nrf"], var_diff / (n_s + n_i), rtol=1e-10)
            assert np.isclose(out["photons_per_mode"] * eta, n_s, rtol=1e-10)
        ns, ni = simulate_twin_beam_currents(np.sinh(0.3) ** 2, m_modes=1, eta_s=0.9, eta_i=0.9, n_shots=400_000,
                                             rng=np.random.default_rng(0))
        assert abs(np.var(ns - ni) / (ns.mean() + ni.mean()) - twin_beam_absorption(0.3, 0.9)["nrf"]) < 0.005
        # perfect detection leaves no noise in the difference, whatever the gain
        assert twin_beam_absorption(0.2, 1.0)["nrf"] == 0.0 == twin_beam_absorption(1.5, 1.0)["nrf"]
        assert twin_beam_absorption(1.5, 1.0)["improvement"] == np.inf

    def test_twin_beam_minimum_absorption_against_the_two_shot_noise_limits(self):
        """With N photons detected per beam the difference detects sqrt(2 NRF/N): 1/sqrt(NRF) below the difference
        of two coherent beams at any efficiency, and below a single coherent beam, 1/sqrt(N), for eta > 1/2 only."""
        for eta in (0.3, 0.5, 0.8, 0.95):
            out = twin_beam_absorption(1.0, detection_efficiency=eta, probe_photons=1e8, absorption=7e-5)
            assert np.isclose(out["alpha_min_quantum"], np.sqrt(2 * (1 - eta) / 1e8), rtol=1e-12)
            assert np.isclose(out["alpha_min_classical"], np.sqrt(2 / 1e8), rtol=1e-12)
            assert np.isclose(out["improvement"], out["alpha_min_classical"] / out["alpha_min_quantum"], rtol=1e-12)
            assert (out["alpha_min_quantum"] < out["alpha_min_single_beam"]) == (eta > 0.5)
            assert out["detectable"] == (7e-5 > out["alpha_min_quantum"])

    def test_attosecond_delay_conversion(self):
        """phi = 0.1 rad at 800 nm (w = 0.057): tau = 0.1/(2*0.057) a.u.
        = 0.877 a.u. = 21.2 as."""
        from ultrafastq.applications import AU_TIME_AS

        out = attosecond_delay_metrology(np.array([0.1]), 0.057)
        assert np.isclose(out["mean_delay_as"],
                          0.1 / (2 * 0.057) * AU_TIME_AS, rtol=1e-12)


class TestMetrology:
    def test_qfi_limits(self):
        assert np.isclose(phase_qfi(3.0, 0.0), 4 * 9.0, rtol=1e-12)  # coherent
        r = 0.8
        assert np.isclose(phase_qfi(0.0, r), 2 * np.sinh(2 * r) ** 2,
                          rtol=1e-12)                                 # sq vac
        assert phase_qfi(3.0, r, aligned=True) > phase_qfi(3.0, r,
                                                           aligned=False)

    def test_cramer_rao_and_scaling(self):
        F = phase_qfi(10.0, 0.0)
        assert np.isclose(cramer_rao_bound(F, 100), 1.0 / (10 * 2 * 10),
                          rtol=1e-12)
        n = np.logspace(1, 4, 20)
        out = scaling_comparison(n)
        assert np.all(out["squeezed"] < out["sql"])
        # fundamental Gaussian-probe floor: dphi >= 1/sqrt(8 n (n+1));
        # a fixed-fraction split may dip below the naive 1/n line but
        # never below this bound
        floor = 1.0 / np.sqrt(8 * n * (n + 1))
        assert np.all(out["squeezed"] >= floor * 0.999)
        # near-Heisenberg *scaling*: exponent approaches 1
        slope = -np.polyfit(np.log(n), np.log(out["squeezed"]), 1)[0]
        assert 0.9 < slope <= 1.0


class TestImaging:
    def test_ghost_imaging_reconstruction(self):
        x = np.linspace(0, 1, 80)
        mask = 0.15 + 0.8 * ((x > 0.3) & (x < 0.45)) + 0.6 * ((x > 0.65) & (x < 0.8))
        out = ghost_imaging(mask, n_pairs=200_000,
                            rng=np.random.default_rng(3))
        assert out["fidelity"] > 0.95
        blur = ghost_imaging(mask, n_pairs=200_000, psf_sigma_pixels=6.0,
                             rng=np.random.default_rng(3))
        assert blur["fidelity"] < out["fidelity"]

    def test_snr_sqrt_scaling(self):
        assert np.isclose(coincidence_imaging_snr(4e4)
                          / coincidence_imaging_snr(1e4), 2.0, rtol=1e-9)

    def test_xray_budget_chain(self):
        out = xray_ghost_imaging_budget(target_snr=10.0,
                                        pump_photons_per_pulse=1e12,
                                        conversion_efficiency=1e-12,
                                        rep_rate_hz=120.0, n_pixels=64,
                                        heralding_efficiency=0.5)
        assert np.isclose(out["pairs_per_pixel"], 100.0)
        assert np.isclose(out["total_pairs"], 6400.0)
        assert np.isclose(out["n_pulses"], 6400.0 / 0.5)
        assert np.isclose(out["acquisition_seconds"], 12800.0 / 120.0)
