"""Analytic-anchor tests for the plasma media module.

Anchors from the digested papers:
- ROM/BGP: I(n) ∝ n^{−8/3}, cutoff √(8α_t)γ³ (γ³ scaling vs γ² OM);
- CWE: hard cutoff at √(n_max/n_crit), intensity-independent;
- Edwards-Mikhailova exponent p = 2 ln(N/a0) + C ≥ 4/3;
- FWM (PRE 110, 065211): Γα₁α₂ ≈ 1e−4 ω₁ at ω_p = 0.1ω₁, α₁α₂ = 0.01;
  r ≈ 0.15 over 1.5 mm/1 µm; SRS/FWM rate ratio ~10;
- SRS squeezer (arXiv:2507.12288): r = arctanh(α₁/α₂); squeezing condition
  (2n̄+1) < e^{2r}; asymptote (n̄+½)e^{−2r}; ~20 dB at r = 4, n̄_th = 10;
- NLC control (PRL 136, 085001): C(ζ,0) = e^{−2ζ}, C(ζ,π) = e^{2ζ},
  0.12/8.5 at 10 dB and 0.042/25 at 15 dB;
- Two-photon synchrotron (arXiv:2604.20672): w = α²γω_turn reproducing the
  paper's two benchmark points; coherent rate ηw.
"""

import warnings

import numpy as np
import pytest

from ultrafastq.drivers import BSVDriver, CoherentDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import (
    PlasmaFWM,
    PlasmaMirror,
    PlasmaSRSqueezer,
    gamma_max_surface,
    nlc_squeezing_factor,
    nlc_validity_xi,
    rom_cutoff_order,
    rom_spectrum_exponent,
    squeezing_db_to_zeta,
    two_photon_synchrotron_rate,
)
from ultrafastq.utils import wavelength_nm_to_omega_au

OMEGA = wavelength_nm_to_omega_au(800.0)


class TestPlasmaMirrorSpectra:
    def test_rom_power_law_exponent(self):
        """ROM plateau follows n^{−8/3}: log-log slope −8/3 below cutoff."""
        pm = PlasmaMirror(mechanism="rom")
        n, S = pm.spectrum(E0=5.0, omega=OMEGA)
        n_c = rom_cutoff_order(5.0)
        m = (n > 2.0) & (n < 0.5 * n_c)
        slope = np.polyfit(np.log(n[m]), np.log(S[m]), 1)[0]
        assert np.isclose(slope, -8.0 / 3.0, atol=0.01), slope

    def test_rom_cutoff_gamma_cubed_scaling(self):
        """BGP cutoff scales as γ³ ≈ a0³ for a0 ≫ 1 — steeper than the 4γ²
        oscillating-mirror estimate."""
        c1, c2 = rom_cutoff_order(10.0), rom_cutoff_order(20.0)
        gr = (gamma_max_surface(20.0) / gamma_max_surface(10.0)) ** 3
        assert np.isclose(c2 / c1, gr, rtol=1e-12)
        assert 7.0 < c2 / c1 < 8.1  # ≈ 8 for a0 ≫ 1

    def test_rom_spectrum_cutoff_visible(self):
        """Spectrum drops by orders of magnitude past the analytic cutoff."""
        pm = PlasmaMirror(mechanism="rom")
        a0 = 3.0
        n, S = pm.spectrum(E0=a0, omega=OMEGA)
        n_c = rom_cutoff_order(a0)
        below = S[np.argmin(np.abs(n - 0.8 * n_c))]
        above = S[np.argmin(np.abs(n - 2.0 * n_c))]
        assert below > 1e3 * above

    def test_cwe_hard_cutoff_intensity_independent(self):
        """CWE cutoff = √(n_max/n_crit), independent of a0."""
        pm = PlasmaMirror(density_ratio=225.0, mechanism="cwe")
        assert np.isclose(pm.cutoff_order(0.3), 15.0)
        assert np.isclose(pm.cutoff_order(0.9), 15.0)
        n, S = pm.spectrum(E0=0.5, omega=OMEGA, harmonic_max=40.0)
        assert S[np.argmin(np.abs(n - 14.0))] > 1e6 * S[np.argmin(np.abs(n - 16.5))]

    def test_auto_mechanism_crossover_at_a0_1(self):
        pm = PlasmaMirror(density_ratio=100.0, mechanism="auto")
        assert np.isclose(pm.cutoff_order(0.5), 10.0)  # CWE below a0=1
        assert pm.cutoff_order(5.0) > 100.0  # ROM γ³ above

    def test_variable_exponent_regimes(self):
        """Edwards-Mikhailova: p grows with N/a0 and is floored at 4/3."""
        p_soft = rom_spectrum_exponent(a0=10.0, N=400.0)
        p_hard = rom_spectrum_exponent(a0=100.0, N=400.0)
        assert p_soft > p_hard
        assert p_hard >= 4.0 / 3.0
        assert rom_spectrum_exponent(a0=400.0, N=400.0) == pytest.approx(4.0 / 3.0)

    def test_composes_with_quantum_driver_ensemble(self):
        """BSV × plasma mirror through run_experiment: the γ³ cutoff's
        steep a0-dependence makes plasma HHG hypersensitive to driver
        statistics — BSV extends the ensemble cutoff."""
        pm = PlasmaMirror(mechanism="rom")
        out_c = run_experiment(CoherentDriver(), pm, mean_E0=3.0, omega=OMEGA)
        out_q = run_experiment(BSVDriver(1), pm, mean_E0=3.0, omega=OMEGA,
                               n_samples=12)
        assert out_q["cutoff"] > 1.2 * out_c["cutoff"]


class TestPlasmaFWM:
    def test_growth_rate_benchmark(self):
        """PRE 110, 065211 worked example: ω_p = 0.1ω₁, α₁α₂ = 0.01 →
        Γα₁α₂ ≈ 1e−4 ω₁ (Γ = 3ω_p²/2ω₃ with ω₃ = 0.8ω₁)."""
        fwm = PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.1)
        rate = fwm.growth_rate()
        expected = 3.0 * 0.01 / (2.0 * 0.8) * 0.01
        assert np.isclose(rate, expected, rtol=1e-12)
        assert np.isclose(rate, 1.875e-4, rtol=1e-6)

    def test_single_pair_regime_benchmark(self):
        """PRE 110, 065211 worked example: orthogonal-pump rate
        Γ_F α₁α₂ ≈ 1.25e−4 ω₁ at ω_p = 0.1ω₁ and α₁α₂ = 0.01, giving
        r ≈ 0.15 (single pair) over ~1200 pump wavelengths ≈ the paper's
        1.5 mm of 1 µm-pump plasma."""
        fwm = PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.1)
        rate = fwm.orthogonal_growth_rate()
        assert np.isclose(rate, 1.25e-4, rtol=1e-6)
        L_over_lambda = 0.15 / rate
        assert 800 < L_over_lambda < 2000  # ≈ 1200, paper: 1500
        r = fwm.squeeze_parameter(L_over_lambda)
        assert np.isclose(r, 0.15, rtol=1e-10)
        assert fwm.pair_number(L_over_lambda) < 0.05  # sinh²(0.15)

    def test_srs_noise_dominates_fwm(self):
        """SRS/FWM rate ratio ~10 at ω_p = ω/10, α = 0.1 — the stated
        motivation for the SRS-based scheme of paper 2."""
        fwm = PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.1)
        ratio = fwm.srs_rate() / fwm.growth_rate()
        assert 5.0 < ratio < 20.0, ratio

    def test_emission_angle_small_and_positive(self):
        """Pair emission angle: small forward cone (paper: ~3.8° for the
        worked configuration)."""
        fwm = PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.1)
        ang = np.degrees(fwm.emission_angle())
        assert 1.0 < ang < 10.0, ang

    def test_log_negativity_of_the_pair_state(self):
        """24), between 0 and 1; before, the paper's Eq. 25 gave -9.86 for the worked example."""
        for wp in (0.02, 0.1, 0.15, 0.19):
            fwm = PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=wp)
            a = fwm.polarization_state()
            rho = np.outer(a, a.conj()).reshape(2, 2, 2, 2)
            pt = rho.transpose(0, 3, 2, 1).reshape(4, 4)                    # transpose of the second photon
            en = float(np.log2(np.abs(np.linalg.eigvalsh(pt)).sum()))
            assert np.isclose(np.linalg.norm(a), 1.0) and np.isclose(fwm.log_negativity(), en, atol=1e-12)
            assert 0.0 <= fwm.log_negativity() <= 1.0 + 1e-12
        worked = PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.1)
        assert worked.log_negativity() > 0.999                                 # close to (|HH> + |VV>)/sqrt(2)
        with pytest.raises(ValueError, match="does not propagate"):              # omega_2 = omega_1 - 4 omega_p < omega_p
            PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.3).log_negativity()

    def test_pump_validity_raises(self):
        with pytest.raises(ValueError):
            PlasmaFWM(alpha1=1.2, alpha2=0.1)
        with pytest.raises(ValueError):
            PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.6)


class TestPlasmaSRSqueezer:
    def test_bogoliubov_r_and_growth_tradeoff(self):
        """r = arctanh(α₁/α₂); G → 0 as α₁ → α₂ (the stated trade-off)."""
        s = PlasmaSRSqueezer(alpha1=0.0999, alpha2=0.1)
        assert np.isclose(s.bogoliubov_r, np.arctanh(0.999), rtol=1e-12)
        s_lo = PlasmaSRSqueezer(alpha1=0.05, alpha2=0.1)
        assert s.bogoliubov_r > s_lo.bogoliubov_r
        assert s.effective_growth_rate() < s_lo.effective_growth_rate()

    def test_squeezing_condition_anchor(self):
        """Squeezed iff (2n̄_th + 1) < e^{2r}."""
        # n̄_th = 10 → need e^{2r} > 21 → r > 1.52
        s_yes = PlasmaSRSqueezer(alpha1=0.0999, alpha2=0.1,  # r ≈ 3.8
                                 temperature_ev=1.0, hbar_omega_p_ev=0.1)
        assert s_yes.thermal_phonons == pytest.approx(10.0)
        assert s_yes.squeezing_condition()
        s_no = PlasmaSRSqueezer(alpha1=0.08, alpha2=0.1,  # r ≈ 1.1
                                temperature_ev=1.0, hbar_omega_p_ev=0.1)
        assert not s_no.squeezing_condition()

    def test_asymptotic_variance_and_db_benchmark(self):
        """⟨X²⟩ → (n̄_th + ½)e^{−2r}; the paper's r = 4, n̄_th = 10 case
        gives ≈ 20 dB squeezing."""
        r_target = 4.0
        ratio = np.tanh(r_target)
        s = PlasmaSRSqueezer(alpha1=0.1 * ratio, alpha2=0.1,
                             temperature_ev=1.0, hbar_omega_p_ev=0.1)
        assert np.isclose(s.bogoliubov_r, 4.0, rtol=1e-10)
        v = s.asymptotic_quadrature_variance()
        assert np.isclose(v, 10.5 * np.exp(-8.0), rtol=1e-12)
        assert -24.0 < s.squeezing_db() < -16.0  # ≈ −20 dB

    def test_thermal_tolerance(self):
        """Larger r overcomes larger n̄_th — squeezing survives n̄_th = 100
        at r = 7 (the paper's idealized 40 dB limit direction)."""
        r7 = np.tanh(7.0)
        s = PlasmaSRSqueezer(alpha1=0.1 * r7, alpha2=0.1,
                             temperature_ev=10.0, hbar_omega_p_ev=0.1)
        assert s.thermal_phonons == pytest.approx(100.0)
        assert s.squeezing_condition()
        assert s.squeezing_db() < -25.0

    def test_mode_photon_number_grows_with_r(self):
        s1 = PlasmaSRSqueezer(alpha1=0.05, alpha2=0.1)
        s2 = PlasmaSRSqueezer(alpha1=0.099, alpha2=0.1)
        assert s2.mode_photon_number() > s1.mode_photon_number() > 0


class TestNLCSqueezingControl:
    def test_aligned_suppression_exact(self):
        """ANALYTIC LIMIT: C(ζ, θ=0) = e^{−2ζ}."""
        for z in (0.3, 1.0, 1.7):
            assert np.isclose(nlc_squeezing_factor(z, 0.0), np.exp(-2 * z),
                              rtol=1e-12)

    def test_antialigned_enhancement_exact(self):
        """ANALYTIC LIMIT: C(ζ, θ=π) = e^{+2ζ}."""
        for z in (0.3, 1.0, 1.7):
            assert np.isclose(nlc_squeezing_factor(z, np.pi), np.exp(2 * z),
                              rtol=1e-12)

    def test_no_squeezing_no_change(self):
        assert nlc_squeezing_factor(0.0, 1.234) == pytest.approx(1.0)

    def test_paper_benchmark_values(self):
        """10 dB: suppression ≈ 0.12, enhancement ≈ 8.5;
        15 dB: ≈ 0.042 and ≈ 25 (PRL 136, 085001)."""
        z10 = squeezing_db_to_zeta(10.0)
        z15 = squeezing_db_to_zeta(15.0)
        assert np.isclose(nlc_squeezing_factor(z10, 0.0), 0.1, atol=0.03)
        assert np.isclose(nlc_squeezing_factor(z10, np.pi), 10.0, rtol=0.2)
        assert np.isclose(nlc_squeezing_factor(z15, 0.0), 0.042, atol=0.012)
        assert np.isclose(nlc_squeezing_factor(z15, np.pi), 25.0, rtol=0.3)

    def test_validity_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            nlc_validity_xi(zeta0=1.0, omega_sq_over_m=1e-7)
            assert len(w) == 0
            nlc_validity_xi(zeta0=18.0, omega_sq_over_m=1e-7)
            assert len(w) == 1


class TestTwoPhotonSynchrotron:
    def test_paper_benchmark_a0_10(self):
        """a0 = 10 case: γ = 1.73, ω_turn = 2.12e16 s⁻¹ → w ≈ 1.95e12 s⁻¹."""
        out = two_photon_synchrotron_rate(1.73, 2.12e16)
        assert np.isclose(out["total_rate"], 1.95e12, rtol=0.02)

    def test_paper_benchmark_a0_100(self):
        """a0 = 100 case: γ = 43, ω_turn = 5.7e15 s⁻¹ → w ≈ 1.3e13 s⁻¹."""
        out = two_photon_synchrotron_rate(43.0, 5.7e15)
        assert np.isclose(out["total_rate"], 1.3e13, rtol=0.05)

    def test_coherent_fraction(self):
        """Coherent (entangled) rate = η·w with η = γ E⊥/E_S."""
        out = two_photon_synchrotron_rate(43.0, 5.7e15,
                                          E_perp_over_schwinger=2.3e-4)
        assert np.isclose(out["eta"], 43.0 * 2.3e-4, rtol=1e-12)
        assert np.isclose(out["coherent_rate"],
                          out["eta"] * out["total_rate"], rtol=1e-12)

    def test_perturbativity_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            two_photon_synchrotron_rate(100.0, 1e15,
                                        E_perp_over_schwinger=2e-3)
            assert len(w) == 1

    def test_gamma_validation(self):
        with pytest.raises(ValueError):
            two_photon_synchrotron_rate(0.5, 1e15)
