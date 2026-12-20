"""Scope of the photon-statistics ensemble.

Anchors for the conditions under which the intensity ensemble
``S_q = ∫ dI P(I) S_cl(I)`` is exact, and for the two relaxations offered by
``run_experiment``:

* ground-state depletion (absolute ADK rate): constant-field survival is
  ``exp(−Γt)`` exactly; depletion removes the artefactual part of the BSV
  cutoff extension but leaves a genuine extension;
* ``mode="trajectory"`` with a single temporal mode reproduces the intensity
  ensemble; ``mode="amplitude"`` reproduces it for phase-insensitive
  waveforms; envelope-weighted temporal modes are orthonormal with the
  envelope as zeroth mode; pulse-energy statistics follow the gamma law
  with ``k = M/2`` (degenerate) or ``k = M`` (twin beam);
* the coherent mean-field spectrum equals the incoherent one for a coherent
  driver and is strongly suppressed for a phase-diffused/sign-random driver;
* a pump–probe driver with a quantum pump keeps its classical probe fixed;
* damage thresholds clip heavy-tailed drivers and reduce the cutoff.
"""

import numpy as np
import pytest

from ultrafastq.drivers import (
    BSVDriver,
    CoherentDriver,
    PumpProbeDriver,
    ThermalDriver,
)
from ultrafastq.drivers.ensemble_sampling import (
    effective_mode_number,
    sample_mode_coefficients,
    temporal_modes,
)
from ultrafastq.experiment import ensemble_survival, run_experiment
from ultrafastq.media import BlochSolid, GasJet
from ultrafastq.semiclassical import (
    adk_rate_absolute,
    ground_state_survival,
    sfa_dipole_spectrum,
)
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

OMEGA = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
KW = dict(n_cycles=6, pts_per_cycle=140)


class TestDepletion:
    def test_hydrogen_rate_reduces_to_landau_lifshitz(self):
        """ANALYTIC: κ = 1 gives Γ = 4/E · exp(−2/3E)."""
        E = np.array([0.05, 0.1, 0.2])
        assert np.allclose(adk_rate_absolute(E, 0.5),
                           4.0 / E * np.exp(-2.0 / (3.0 * E)))

    def test_constant_field_survival_is_exponential(self):
        """ANALYTIC: constant field → population exp(−Γ t) exactly."""
        t = np.linspace(0.0, 200.0, 4001)
        E = np.full_like(t, 0.1)
        out = ground_state_survival(t, E, 0.5)
        gamma = adk_rate_absolute(0.1, 0.5)
        assert np.allclose(out["population"], np.exp(-gamma * t), rtol=1e-8)
        assert np.isclose(out["ionization_fraction"],
                          1.0 - np.exp(-gamma * t[-1]), rtol=1e-8)

    def test_saturation_in_the_bsv_tail(self):
        """At 1.5e14 W/cm² hydrogen survives the mean shot (≈ 8 % ionized)
        but the BSV tail nodes (≥ 4⟨I⟩) are fully ionized."""
        cl = ground_state_survival(
            *_field(E0), 0.5)["ionization_fraction"]
        assert 0.02 < cl < 0.3
        sv = ensemble_survival(BSVDriver(1), E0, OMEGA, n_samples=12)
        assert sv["ionization_fraction_nodes"][-1] > 0.99
        assert sv["saturated_fraction"] > 0.0
        assert sv["ionization_fraction"] > cl

    def test_depletion_reduces_high_intensity_yield_not_low(self):
        """Depletion weights the dipole by a(t')a(t) ≤ 1: yields can only
        drop, negligibly at low intensity, strongly at 5⟨I⟩."""
        E_low = 0.4 * E0
        h, s_und = sfa_dipole_spectrum(E_low, OMEGA, 0.5, **KW)
        _, s_dep = sfa_dipole_spectrum(E_low, OMEGA, 0.5, depletion=True, **KW)
        m = (h > 5) & (h < 15)
        assert np.isclose(s_dep[m].sum(), s_und[m].sum(), rtol=0.05)
        E_hi = np.sqrt(5.0) * E0
        _, s_und = sfa_dipole_spectrum(E_hi, OMEGA, 0.5, **KW)
        _, s_dep = sfa_dipole_spectrum(E_hi, OMEGA, 0.5, depletion=True, **KW)
        assert s_dep[m].sum() < 0.2 * s_und[m].sum()

    def test_bsv_cutoff_extension_survives_depletion_but_shrinks(self):
        """The undepleted extension is inflated by
        tail nodes that ionize the target; with depletion a genuine but
        smaller extension remains."""
        # 300 samples per cycle resolve the strongest undepleted nodes (140 would end both spectra at the top of the
        # computed range); the plateau level is taken over H11 to the cutoff of the mean intensity
        from ultrafastq.semiclassical.sfa import spectrum_cutoff
        kw = dict(KW, pts_per_cycle=300)
        dep = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA, n_samples=10, **kw)
        und = run_experiment(BSVDriver(1), GasJet(0.5, depletion=False), E0, OMEGA, n_samples=10, **kw)
        nc = (0.5 + 3.17 * E0**2 / (4 * OMEGA**2)) / OMEGA

        def end(r, key="spectrum"):
            return spectrum_cutoff(np.asarray(r["harmonics"]), np.asarray(r[key]), plateau_band=(11.0, nc))
        assert end(dep) > 1.1 * end(dep, "classical_spectrum")
        assert end(dep) < end(und)
        assert dep["ionization_fraction"] > dep["classical_ionization_fraction"]
        assert und["ionization_fraction"] == 0.0

    def test_gas_jet_default_is_depleted(self):
        assert GasJet().depletion is True
        h1, s1 = GasJet(0.5).spectrum(E0, OMEGA, **KW)
        h2, s2 = sfa_dipole_spectrum(E0, OMEGA, 0.5, depletion=True, **KW)
        assert np.allclose(s1, s2)


class TestTemporalModes:
    def test_orthonormal_with_envelope_as_zeroth_mode(self):
        t_total = 500.0
        t = np.linspace(0, t_total, 8001)
        modes = temporal_modes(t_total, 4)(t)
        env = np.sin(np.pi * t / t_total) ** 2
        assert np.allclose(modes[0], env)
        G = np.array([[np.trapezoid(modes[i] * modes[j], t) for j in range(4)]
                      for i in range(4)])
        assert np.allclose(G, G[0, 0] * np.eye(4), atol=1e-6 * G[0, 0])

    def test_energy_statistics_follow_gamma_law(self):
        """Degenerate BSV: Σ|c|² is gamma with k = M/2 → M_eff = M;
        twin-beam: thermal per mode → M_eff (k = M/2 convention) = 2M."""
        rng = np.random.default_rng(1)
        for M in (1, 3, 6):
            c = sample_mode_coefficients(BSVDriver(M), 40000, M, rng,
                                         stratified=False)
            W = np.sum(np.abs(c) ** 2, axis=1)
            assert np.isclose(W.mean(), 1.0, rtol=0.03)
            assert np.isclose(effective_mode_number(W), M, rtol=0.08)
        c = sample_mode_coefficients(BSVDriver(3, statistics="twin_beam"),
                                     40000, 3, rng, stratified=False)
        W = np.sum(np.abs(c) ** 2, axis=1)
        assert np.isclose(effective_mode_number(W), 6.0, rtol=0.08)

    def test_weighted_modes_reduce_effective_mode_number(self):
        """Geometric Schmidt weights: M_eff = (Σw)²/Σw² < M, and the sampler
        reproduces it — quantifying the equal-mode approximation."""
        rng = np.random.default_rng(2)
        w = 0.5 ** np.arange(5)
        c = sample_mode_coefficients(BSVDriver(5), 60000, 5, rng,
                                     stratified=False, mode_weights=w)
        W = np.sum(np.abs(c) ** 2, axis=1)
        m_eff = (w.sum()) ** 2 / (w**2).sum()
        assert m_eff < 5
        assert np.isclose(effective_mode_number(W), m_eff, rtol=0.08)


class TestModeIdentities:
    def test_trajectory_single_mode_reproduces_intensity_ensemble(self):
        """ANALYTIC LIMIT: one temporal mode ⇒ stochastic waveforms are the
        fixed envelope with a half-normal amplitude ⇒ the intensity
        ensemble (stratified nodes agree to interpolation accuracy)."""
        a = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                           n_samples=8, **KW)
        b = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                           n_samples=8, mode="trajectory", **KW)
        assert np.allclose(np.sort(a["amplitude_nodes"]),
                           np.sort(b["amplitude_nodes"]), rtol=5e-2)
        assert np.max(np.abs(a["spectrum"] - b["spectrum"])) < 0.02 * a["spectrum"].max()
        assert b["cutoff"] == pytest.approx(a["cutoff"], rel=0.05)

    def test_amplitude_mode_equals_intensity_mode_for_single_color(self):
        """A sign flip of the carrier does not change |D(ω)|²: for a
        single-color medium the complex-amplitude ensemble collapses onto
        the intensity ensemble."""
        a = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                           n_samples=8, **KW)
        b = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                           n_samples=8, mode="amplitude", **KW)
        assert b["mode"] == "amplitude"
        assert np.max(np.abs(a["spectrum"] - b["spectrum"])) < 0.02 * a["spectrum"].max()

    def test_multimode_trajectory_differs_from_intensity_ensemble(self):
        """M = 3: intra-pulse structure changes the spectrum; the
        difference is the error of the single-temporal-mode approximation
        and it is reported, not hidden."""
        a = run_experiment(BSVDriver(3), GasJet(0.5), E0, OMEGA,
                           n_samples=12, **KW)
        b = run_experiment(BSVDriver(3), GasJet(0.5), E0, OMEGA,
                           n_samples=12, mode="trajectory",
                           rng=np.random.default_rng(3), **KW)
        assert b["relative_energies"] is not None
        assert 1.0 < b["m_eff_from_energies"] < 12.0
        h = a["harmonics"]
        m = (h > 10) & (h < 40)
        assert not np.allclose(a["spectrum"][m], b["spectrum"][m], rtol=0.05)

    def test_coherent_driver_is_a_consistency_check_by_construction(self):
        """CONSISTENCY CHECK (by construction): the delta-like coherent
        distribution collapses onto the mean in every mode, so the ensemble
        returns the medium's classical response — not a validation of the
        ensemble physics."""
        for mode in ("intensity", "amplitude", "trajectory"):
            out = run_experiment(CoherentDriver(), GasJet(0.5), E0, OMEGA,
                                 mode=mode, n_samples=4, **KW)
            assert np.allclose(out["spectrum"], out["classical_spectrum"])


class TestCoherentVersusIncoherent:
    def test_mean_field_equals_incoherent_for_coherent_driver(self):
        out = run_experiment(CoherentDriver(), GasJet(0.5), E0, OMEGA,
                             mode="amplitude", **KW)
        assert out["mean_field_spectrum"] is not None
        assert np.allclose(out["mean_field_spectrum"], out["spectrum"])

    def test_mean_field_suppressed_for_sign_random_bsv(self):
        """Degenerate BSV flips the sign of every odd harmonic field from
        shot to shot: ⟨D⟩ → 0 while ⟨|D|²⟩ stays — the observable that a
        homodyne measurement of the mean field would miss."""
        out = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                             n_samples=8, mode="amplitude", **KW)
        h = out["harmonics"]
        m = (h > 8) & (h < 30)
        ratio = out["mean_field_spectrum"][m].sum() / out["spectrum"][m].sum()
        assert ratio < 0.2

    def test_intensity_mode_has_no_mean_field(self):
        out = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                             n_samples=4, **KW)
        assert out["mean_field_spectrum"] is None

    def test_thermal_phase_is_uniform(self):
        alphas = ThermalDriver().sample_amplitudes(4000, 1.0,
                                                   np.random.default_rng(0))
        ph = np.angle(alphas)
        assert np.isclose(np.mean(np.cos(ph)), 0.0, atol=0.05)
        assert np.isclose(np.mean(np.abs(alphas) ** 2), 1.0, rtol=0.05)


class TestPhaseSensitiveWaveforms:
    def test_pump_probe_keeps_classical_probe_fixed(self):
        """Only the quantum pump follows the sampled amplitude; the probe
        amplitude is ratio·mean_E0 whatever the pump sample."""
        drv = PumpProbeDriver(ratio=0.25, harmonic_of_pump=2.0, base=BSVDriver(1))
        T = 2 * np.pi / OMEGA
        t = np.linspace(0, 6 * T, 3000)
        for alpha in (0.3 * E0, 2.0 * E0, -1.5 * E0):
            fn = drv.field_fn_complex(alpha, E0, OMEGA, 6 * T)
            env = np.sin(np.pi * t / (6 * T)) ** 2
            probe = fn(t) - abs(alpha) * env * np.cos(OMEGA * t + np.angle(alpha))
            assert np.isclose(np.max(np.abs(probe)), 0.25 * E0, rtol=0.02)
        # the intensity-mode waveform scales *both* colors
        both = drv.field_fn(2.0 * E0, OMEGA, 6 * T)(t)
        env = np.sin(np.pi * t / (6 * T)) ** 2
        probe_both = both - 2.0 * E0 * env * np.cos(OMEGA * t)
        assert np.isclose(np.max(np.abs(probe_both)), 0.5 * E0, rtol=0.02)

    def test_auto_mode_selects_amplitude_for_custom_waveforms(self):
        drv = PumpProbeDriver(ratio=0.25, harmonic_of_pump=2.0)
        out = run_experiment(drv, GasJet(0.5), E0, OMEGA, **KW)
        assert out["mode"] == "amplitude"
        out = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                             n_samples=4, **KW)
        assert out["mode"] == "intensity"

    def test_two_color_with_quantum_pump_is_phase_sensitive(self):
        """With a BSV pump the pump/probe relative phase is random by sign:
        the amplitude ensemble differs from scaling the whole waveform."""
        drv = PumpProbeDriver(ratio=0.3, harmonic_of_pump=2.0, base=BSVDriver(1))
        amp = run_experiment(drv, GasJet(0.5), E0, OMEGA, n_samples=8,
                             mode="amplitude", **KW)
        inten = run_experiment(drv, GasJet(0.5), E0, OMEGA, n_samples=8,
                               mode="intensity", **KW)
        h = amp["harmonics"]
        m = (h > 8) & (h < 25)
        assert not np.allclose(amp["spectrum"][m], inten["spectrum"][m], rtol=0.1)


class TestDamageThreshold:
    def test_clipping_reports_fraction_and_reduces_cutoff(self):
        E_solid = 0.03
        free = run_experiment(BSVDriver(1), BlochSolid(), E_solid, OMEGA,
                              n_samples=10, n_cycles=12, pts_per_cycle=260)
        thr = BlochSolid(damage_threshold_wcm2=2.5 * (E_solid**2 * 3.509e16))
        clipped = run_experiment(BSVDriver(1), thr, E_solid, OMEGA,
                                 n_samples=10, n_cycles=12, pts_per_cycle=260)
        assert free["damage_fraction"] == 0.0
        assert 0.0 < clipped["damage_fraction"] < 0.5
        assert clipped["amplitude_nodes"].max() <= thr.max_field_amplitude() * (1 + 1e-12)
        assert clipped["cutoff"] < free["cutoff"]
        excl = run_experiment(BSVDriver(1), thr, E_solid, OMEGA,
                              n_samples=10, n_cycles=12, pts_per_cycle=260,
                              damage_policy="exclude")
        assert len(excl["amplitude_nodes"]) < 10
        assert np.isclose(excl["weights"].sum(), 1.0)

    def test_media_without_hooks_still_compose(self):
        """Duck typing: a bare medium with only .spectrum works in
        intensity mode and refuses the waveform modes with a clear error."""
        class Bare:
            name = "bare"

            def spectrum(self, E0, omega, n_cycles=6.0, pts_per_cycle=100):
                h = np.linspace(0, 40, 200)
                return h, np.exp(-h / (10 * E0 / 0.05))

        out = run_experiment(BSVDriver(1), Bare(), 0.05, OMEGA, n_samples=4)
        assert out["mean_field_spectrum"] is None
        with pytest.raises(ValueError):
            run_experiment(BSVDriver(1), Bare(), 0.05, OMEGA, mode="amplitude")


def _field(E_peak, n_cycles=8.0, pts=220):
    T = 2 * np.pi / OMEGA
    t = np.linspace(0, n_cycles * T, int(n_cycles * pts))
    return t, E_peak * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(OMEGA * t)
