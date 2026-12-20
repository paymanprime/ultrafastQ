"""Analytic-limit tests for the semiclassical and qhhg subpackages.

Anchors: the three-step cutoff law (Ip + 3.17 Up), the 3.17 Up maximum
classical return energy, coherent-driver recovery of the classical
spectrum, and BSV cutoff extension at equal mean intensity.
"""

import numpy as np

from ultrafastq.qhhg import (
    cutoff_extension_estimate,
    photon_statistics_force,
    quantum_hhg_spectrum,
)
from ultrafastq.semiclassical import (
    classical_trajectories,
    cutoff_energy,
    ponderomotive_energy,
    sfa_dipole_spectrum,
    spectrum_cutoff,
)
from ultrafastq.utils import (
    intensity_wcm2_to_E0_au,
    keldysh_gamma,
    wavelength_nm_to_omega_au,
)

# Standard test conditions: 800 nm, 1.5e14 W/cm², hydrogen (Ip = 0.5 a.u.)
OMEGA = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
IP = 0.5


class TestThreeStepModel:
    def test_ponderomotive_energy_value(self):
        """Up = E0²/4ω²; for 800 nm, 1e14 W/cm²: Up ≈ 5.98 eV ≈ 0.2198 a.u."""
        E = intensity_wcm2_to_E0_au(1.0e14)
        up = ponderomotive_energy(E, OMEGA)
        assert np.isclose(up * 27.211386, 5.98, rtol=0.02)

    def test_max_return_energy_is_3_17_up(self):
        """Classical trajectories: max return energy = 3.17 Up (±1%)."""
        res = classical_trajectories(E0, OMEGA, n_phases=3000, n_t=6000)
        up = ponderomotive_energy(E0, OMEGA)
        ratio = res["max_return_energy"] / up
        assert np.isclose(ratio, 3.17, rtol=0.01), ratio

    def test_long_and_short_trajectories_exist(self):
        """Below-cutoff return energies are reached at two distinct phases."""
        res = classical_trajectories(E0, OMEGA, n_phases=2000)
        up = ponderomotive_energy(E0, OMEGA)
        target = 2.0 * up
        er = res["return_energy"]
        crossings = np.where(np.diff(np.signbit(er - target)))[0]
        assert len(crossings) >= 2

    def test_keldysh_tunneling_regime(self):
        """Our standard conditions are in the tunneling regime (γ < 1)."""
        assert keldysh_gamma(IP, E0, OMEGA) < 1.0


class TestSFASpectrum:
    def test_sfa_cutoff_matches_three_step_law(self):
        """SFA plateau cutoff agrees with Ip + 3.17 Up within 35%.

        (The numerical cutoff estimator plus finite-pulse effects justify
        the loose tolerance; the scaling test below is tighter.)
        """
        h, s = sfa_dipole_spectrum(E0, OMEGA, IP, n_cycles=8, pts_per_cycle=180)
        cut = spectrum_cutoff(h, s)
        cut_law = cutoff_energy(IP, E0, OMEGA) / OMEGA
        assert abs(cut - cut_law) / cut_law < 0.35, (cut, cut_law)

    def test_cutoff_scales_with_intensity(self):
        """Doubling intensity raises the cutoff by ≈ 3.17 Up/ω additional orders."""
        h1, s1 = sfa_dipole_spectrum(E0, OMEGA, IP, n_cycles=8, pts_per_cycle=180)
        E2 = E0 * np.sqrt(2.0)
        h2, s2 = sfa_dipole_spectrum(E2, OMEGA, IP, n_cycles=8, pts_per_cycle=180)
        c1, c2 = spectrum_cutoff(h1, s1), spectrum_cutoff(h2, s2)
        dc_law = 3.17 * ponderomotive_energy(E0, OMEGA) / OMEGA  # extra Up
        assert abs((c2 - c1) - dc_law) / dc_law < 0.30, (c1, c2, dc_law)

    def test_odd_harmonics_dominate(self):
        """Symmetric medium + many-cycle pulse → odd-harmonic peaks."""
        h, s = sfa_dipole_spectrum(E0, OMEGA, IP, n_cycles=10, pts_per_cycle=200)

        def band_power(order):
            m = (h > order - 0.35) & (h < order + 0.35)
            return s[m].max()

        odd = np.mean([band_power(q) for q in (9, 11, 13)])
        even = np.mean([band_power(q) for q in (8, 10, 12)])
        assert odd > 2.0 * even


class TestQuantumHHG:
    def test_coherent_driver_recovers_classical_spectrum(self):
        """ANALYTIC LIMIT: coherent driver → identical classical spectrum."""
        out = quantum_hhg_spectrum("coherent", E0, OMEGA, IP,
                                   n_cycles=6, pts_per_cycle=150)
        assert np.allclose(out["spectrum"], out["classical_spectrum"])
        assert out["cutoff"] == out["classical_cutoff"]

    def test_bsv_extends_cutoff_at_equal_mean_intensity(self):
        """BSV driver cutoff > classical cutoff at the same mean intensity
        (Gorlach et al. 2023 prediction; Rasputnyi et al. 2024 observation)."""
        out = quantum_hhg_spectrum(
            "bsv", E0, OMEGA, IP, n_modes=1,
            n_intensity_samples=12, i_max_factor=6.0,
            n_cycles=6, pts_per_cycle=150,
        )
        assert out["cutoff"] > out["classical_cutoff"] * 1.15, (
            out["cutoff"], out["classical_cutoff"])

    def test_thermal_between_coherent_and_bsv(self):
        """Cutoff ordering of the undepleted tail bound: coherent < thermal
        < BSV.  With the ADK saturation cap (default) both heavy-tailed
        drivers saturate at the same intensity and their capped estimates
        coincide, above the coherent value."""
        est_th = cutoff_extension_estimate("thermal", E0, OMEGA, IP)
        est_bsv = cutoff_extension_estimate("bsv", E0, OMEGA, IP, n_modes=1)
        assert (est_bsv["quantum_cutoff_order_undepleted"]
                > est_th["quantum_cutoff_order_undepleted"])
        assert est_th["quantum_cutoff_order"] > est_th["classical_cutoff_order"]
        assert est_bsv["saturated"] and est_th["saturated"]
        assert np.isclose(est_bsv["quantum_cutoff_order"],
                          est_th["quantum_cutoff_order"])

    def test_multimode_bsv_approaches_coherent(self):
        """M → large BSV loses its tail: cutoff extension shrinks."""
        e1 = cutoff_extension_estimate("bsv", E0, OMEGA, IP, n_modes=1)
        e100 = cutoff_extension_estimate("bsv", E0, OMEGA, IP, n_modes=100)
        assert e1["quantum_cutoff_order"] > e100["quantum_cutoff_order"]
        assert e100["I_star_over_mean"] < 1.6

    def test_composability_hook_custom_spectrum_fn(self):
        """A user-supplied spectrum function flows through the ensemble."""
        calls = []

        def toy_fn(E, omega, Ip, **kw):
            calls.append(E)
            h = np.linspace(0, 50, 200)
            cut = (Ip + 3.17 * E**2 / (4 * omega**2)) / omega
            return h, np.where(h < cut, 1.0, 1e-12)

        out = quantum_hhg_spectrum("bsv", E0, OMEGA, IP, n_modes=1,
                                   n_intensity_samples=8,
                                   spectrum_fn=toy_fn)
        assert len(calls) == 8 + 1  # nodes + classical reference
        assert out["cutoff"] > out["classical_cutoff"]


class TestPhotonStatisticsForce:
    def test_coherent_limit_no_trajectory_spread(self):
        """δE → 0 (bright coherent driver): trajectories coincide."""
        res = photon_statistics_force(E0, OMEGA, delta_E=0.0)
        assert np.allclose(res["x_plus"], res["x_mean"])
        assert np.isclose(res["return_energy_spread_up"], 0.0, atol=1e-10)

    def test_bsv_noise_spreads_return_energies(self):
        """BSV-scale amplitude noise produces O(Up) return-energy spread."""
        res = photon_statistics_force(E0, OMEGA, delta_E=0.4 * E0)
        assert res["return_energy_spread_up"] > 0.5
