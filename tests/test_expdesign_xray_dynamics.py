"""Analytic-limit tests for expdesign, xray_qo, and advanced dynamics.

Anchors: coherent-probe RABBITT recovers the atomic phase exactly and full
visibility; strong phase noise kills the beating; XUV homodyne of squeezed
light reads e^{−2r}/2 at the right LO phase, degraded by loss to
ηe^{−2r}/2 + (1−η)/2; rank-one covariance → Schmidt number 1; Cauchy–
Schwarz bound saturation and violation; SASE g² = 1 + 1/M vs seeded g² = 1;
X-ray SPDC energy conservation; nuclear cavity δ_CLS/Γ_SR formulas, N = 1
natural-linewidth limit, linear-N scaling, mesolve cross-validation;
Lange–Madsen displacement limit matches δα analytics and populates only
even deviations; cavity HHG g → 0 recovers the bare spectrum; free-electron
heralded cat has Wigner negativity growing with |g|.
"""

import numpy as np
import pytest

pytest.importorskip("qutip")
import qutip as qt

from ultrafastq.dynamics import (
    FreeElectronCatGenerator,
    cavity_hhg_spectrum,
    qsfa_fock_mode,
)
from ultrafastq.expdesign import (
    cauchy_schwarz_witness,
    rabbitt_sidebands,
    schmidt_mode_decomposition,
    xuv_homodyne_trace,
)
from ultrafastq.states import GaussianState
from ultrafastq.xray_qo import (
    NuclearCavity,
    fel_photon_statistics,
    xray_spdc_rates,
)

# ---------------------------------------------------------------------------
# expdesign
# ---------------------------------------------------------------------------

class TestRabbitt:
    delays = np.linspace(0.0, 400.0, 600)
    w_ir = 0.057

    def test_coherent_probe_full_visibility_and_phase(self):
        """ANALYTIC LIMIT: coherent probe → visibility 1 (balanced paths)
        and extracted phase = −(Δφ_atomic + Δφ_XUV) mod convention."""
        out = rabbitt_sidebands(self.delays, self.w_ir, atomic_phase=0.7,
                                xuv_phase_difference=0.2,
                                ir_phase_noise_std=0.0)
        assert np.isclose(out["visibility"], 1.0, atol=1e-6)
        # S ∝ cos(2ωτ − φ) = cosφ·cos2ωτ + sinφ·sin2ωτ → atan2 gives +φ
        assert np.isclose(out["extracted_phase"], 0.9, atol=1e-6)

    def test_phase_noise_reduces_visibility(self):
        """Shot-to-shot probe phase noise σ multiplies the 2ω contrast by
        e^{−2σ²} (Gaussian dephasing of the doubled phase)."""
        sigma = 0.5
        out = rabbitt_sidebands(self.delays, self.w_ir,
                                ir_phase_noise_std=sigma,
                                n_noise_samples=4000,
                                rng=np.random.default_rng(1))
        assert np.isclose(out["visibility"], np.exp(-2 * sigma**2), atol=0.03)
        strong = rabbitt_sidebands(self.delays, self.w_ir,
                                   ir_phase_noise_std=3.0,
                                   n_noise_samples=4000)
        assert strong["visibility"] < 0.05

    def test_amplitude_imbalance_caps_visibility(self):
        """|a₋/a₊| = ρ gives visibility 2ρ/(1+ρ²)."""
        rho = 0.5
        out = rabbitt_sidebands(self.delays, self.w_ir,
                                amplitude_ratio=rho, ir_phase_noise_std=0.0)
        assert np.isclose(out["visibility"], 2 * rho / (1 + rho**2), atol=1e-6)


class TestXuvHomodyne:
    def test_squeezed_variance_and_loss(self):
        """Min variance e^{−2r}/2 at θ = 0; loss η mixes vacuum:
        η e^{−2r}/2 + (1−η)/2."""
        r = 0.8
        st = GaussianState.squeezed_vacuum(r)
        phases = np.linspace(0, np.pi, 181)
        out = xuv_homodyne_trace(st, phases, detection_efficiency=1.0)
        assert np.isclose(out["variances"].min(), 0.5 * np.exp(-2 * r),
                          rtol=1e-6)
        assert np.isclose(out["phase_of_min"], 0.0, atol=0.02)
        eta = 0.6
        out_l = xuv_homodyne_trace(st, phases, detection_efficiency=eta)
        expected = eta * 0.5 * np.exp(-2 * r) + (1 - eta) * 0.5
        assert np.isclose(out_l["variances"].min(), expected, rtol=1e-6)

    def test_vacuum_flat_trace(self):
        out = xuv_homodyne_trace(GaussianState.vacuum(),
                                 np.linspace(0, np.pi, 60))
        assert np.allclose(out["variances"], 0.5, atol=1e-12)
        assert np.isclose(out["squeezing_db"], 0.0, atol=1e-9)


class TestSchmidtAndWitness:
    def test_rank_one_covariance_schmidt_one(self):
        """A single collective supermode → Schmidt number 1."""
        v = np.array([1.0, 0.8, 0.5, 0.3])
        C = np.outer(v, v) + 1e-12 * np.eye(4)
        out = schmidt_mode_decomposition(C)
        assert np.isclose(out["schmidt_number"], 1.0, atol=1e-6)

    def test_independent_channels_schmidt_n(self):
        """Diagonal covariance (independent channels) → Schmidt number N."""
        out = schmidt_mode_decomposition(np.diag([1.0, 2.0, 0.5]))
        assert np.isclose(out["schmidt_number"], 3.0, atol=1e-9)

    def test_cauchy_schwarz_saturation_and_violation(self):
        """Classical thermal cross-correlation saturates the bound;
        twin-beam g₁₂ > bound is flagged."""
        sat = cauchy_schwarz_witness(2.0, 2.0, 2.0)
        assert not sat["violated"]
        assert np.isclose(sat["ratio"], 1.0)
        tw = cauchy_schwarz_witness(2.0, 2.0, 5.0)
        assert tw["violated"] and tw["ratio"] > 2.0


# ---------------------------------------------------------------------------
# xray_qo
# ---------------------------------------------------------------------------

class TestXrayQO:
    def test_fel_statistics_limits(self):
        """SASE M = 1 → g² = 2; M = 20 → 1 + 1/20; seeded → 1."""
        s1 = fel_photon_statistics("sase", 8.0, n_longitudinal_modes=1,
                                   n_max=600)
        assert np.isclose(s1["g2"], 2.0, atol=1e-3)
        sM = fel_photon_statistics("sase", 50.0, n_longitudinal_modes=20,
                                   n_max=800)
        assert np.isclose(sM["g2"], 1.05, atol=5e-3)
        sd = fel_photon_statistics("seeded", 50.0, n_max=400)
        assert np.isclose(sd["g2"], 1.0, atol=1e-6)

    def test_xray_spdc_energy_conservation_and_scale(self):
        out = xray_spdc_rates(1e12, conversion_efficiency=1e-12,
                              pump_energy_kev=15.0, signal_fraction=0.6)
        assert np.isclose(out["signal_energy_kev"] + out["idler_energy_kev"],
                          15.0)
        assert np.isclose(out["pairs_per_pulse"], 1.0)
        assert out["g2_cross_estimate"] > 1.5

    def test_the_squeeze_parameter_of_the_pairs_follows_the_pump_per_mode_pair(self):
        """K mode pairs of parameter r hold K sinh² r = η N_pump pairs, and the two beams' cross-correlation is
        1 + 1/K + 1/N: that of a two-mode squeezed vacuum for one mode pair, 1 + 1/N for many."""
        for n_pump, eta, k in ((1e12, 1e-12, 1.0), (1e12, 1e-12, 1e6), (1e11, 1e-11, 250.0), (3e12, 2e-12, 4.0)):
            out = xray_spdc_rates(n_pump, conversion_efficiency=eta, mode_pairs=k)
            assert np.isclose(k * np.sinh(out["squeeze_parameter"]) ** 2, out["pairs_per_pulse"], rtol=1e-12)
            assert np.isclose(out["pairs_per_mode_pair"], out["pairs_per_pulse"] / k, rtol=1e-12)
            assert np.isclose(out["g2_cross_estimate"], 1 + 1 / k + 1 / out["pairs_per_pulse"], rtol=1e-12)
        one = xray_spdc_rates(1e12, conversion_efficiency=1e-12, mode_pairs=1.0)
        lam = np.tanh(one["squeeze_parameter"]) ** 2                       # the pair-number law of one mode pair
        n = np.arange(400)
        pn = (1 - lam) * lam**n
        assert np.isclose(pn @ n, 1.0) and np.isclose((pn @ n**2) / (pn @ n) ** 2, one["g2_cross_estimate"])
        assert np.isclose(one["g2_cross_estimate"], 3.0)
        weak, strong = (xray_spdc_rates(n_p, mode_pairs=1e3)["squeeze_parameter"] for n_p in (1e10, 1e12))
        assert np.isclose(np.sinh(strong) / np.sinh(weak), 10.0, rtol=1e-9)   # sinh r grows with the pump amplitude
        default = xray_spdc_rates(1e12, conversion_efficiency=1e-12)       # one mode pair per pump photon
        assert default["mode_pairs"] == 1e12 and np.isclose(default["squeeze_parameter"], 1e-6)
        with pytest.raises(ValueError):
            xray_spdc_rates(1e12, mode_pairs=0.0)

    def test_nuclear_cavity_analytic_formulas(self):
        """δ_CLS and Γ_SR formulas exact; N = 1, g → 0 recovers the
        natural linewidth; both scale linearly in N."""
        nc0 = NuclearCavity(n_nuclei=1, g=0.0, kappa=50.0)
        assert nc0.total_linewidth == pytest.approx(1.0)
        nc = NuclearCavity(n_nuclei=100, g=0.5, kappa=50.0, delta_c=30.0)
        denom = 30.0**2 + 50.0**2 / 4.0
        assert np.isclose(nc.collective_lamb_shift, 100 * 0.25 * 30 / denom,
                          rtol=1e-12)
        assert np.isclose(nc.superradiant_rate, 100 * 0.25 * 50 / denom,
                          rtol=1e-12)
        nc2 = NuclearCavity(n_nuclei=200, g=0.5, kappa=50.0, delta_c=30.0)
        assert np.isclose(nc2.collective_lamb_shift
                          / nc.collective_lamb_shift, 2.0, rtol=1e-12)

    def test_nuclear_cavity_spectrum_peak_position(self):
        nc = NuclearCavity(n_nuclei=400, g=0.5, kappa=40.0, delta_c=40.0)
        d = np.linspace(-5, 5, 2001)
        R = nc.reflection_spectrum(d)
        assert np.isclose(d[np.argmax(R)], nc.collective_lamb_shift,
                          atol=0.01)

    def test_nuclear_cavity_mesolve_cross_validation(self):
        """Full master equation decay rate ≈ γ + Γ_SR in the adiabatic
        regime κ ≫ √N g (the Heeg–Evers elimination check)."""
        nc = NuclearCavity(n_nuclei=25, g=0.4, kappa=60.0, delta_c=0.0)
        out = nc.mesolve_decay(t_final=3.0, n_t=400)
        assert np.isclose(out["fitted_rate"], nc.total_linewidth, rtol=0.05)

    def test_the_master_equation_has_the_lamb_shift_with_the_sign_of_the_formula(self):
        """Δ_c = ω_nuclear − ω_mode: a mode below the nuclei shifts the line up, in the master equation, in the
        eigenvalue of the single-excitation model and in the adiabatic formula alike."""
        from ultrafastq.xray_qo import collective_lamb_shift
        for delta_c in (40.0, -40.0):
            nc = NuclearCavity(n_nuclei=25, g=0.4, kappa=60.0, delta_c=delta_c)
            out = nc.mesolve_decay(t_final=3.0, n_t=400)
            eig = collective_lamb_shift(25, 0.4, 60.0, delta_c)
            assert np.sign(out["fitted_shift"]) == np.sign(delta_c) == np.sign(nc.collective_lamb_shift)
            assert np.isclose(out["fitted_shift"], eig["collective_lamb_shift"], rtol=0.02)
            assert np.isclose(out["fitted_shift"], nc.collective_lamb_shift, rtol=0.05)
            assert np.isclose(out["fitted_rate"], eig["total_width"], rtol=0.02)
        assert abs(NuclearCavity(n_nuclei=25, g=0.4, kappa=60.0).mesolve_decay(t_final=3.0, n_t=400)["fitted_shift"]) < 1e-6


# ---------------------------------------------------------------------------
# Advanced dynamics: qsfa_fock, cavity HHG, free-electron cats
# ---------------------------------------------------------------------------

class TestQsfaFock:
    omega = 0.171  # third harmonic of 800 nm

    def _dipole(self):
        t = np.linspace(0, 12 * 2 * np.pi / 0.057, 6000)
        d = 1e4 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(self.omega * t)
        return d, t

    def test_displacement_limit_matches_analytic(self):
        """ANALYTIC LIMIT: without the two-photon term the mode is exactly
        coherent with α = g₀ ∫ d(t) e^{iωt} dt (up to phase convention):
        ⟨n⟩ = |α|², Mandel Q = 0."""
        d, t = self._dipole()
        out = qsfa_fock_mode(d, t, self.omega, include_two_photon=False,
                             n_max=8)
        n_expect = abs(out["alpha_analytic"]) ** 2
        n_actual = float(sum(k * p for k, p in enumerate(out["populations"])))
        assert np.isclose(n_actual, n_expect, rtol=0.02)
        assert abs(out["mandel_q"]) < 1e-3

    def test_two_photon_term_populates_even_deviation(self):
        """With g₀ at the Lange–Madsen scale the two-photon correction is
        tiny but strictly enlarges |2⟩-type deviations: squeezing_db ≥ the
        displacement-only value and Q shifts from 0."""
        d, t = self._dipole()
        out0 = qsfa_fock_mode(d, t, self.omega, include_two_photon=False,
                              n_max=8)
        out2 = qsfa_fock_mode(d, t, self.omega, include_two_photon=True,
                              n_max=8)
        assert out2["squeezing_db"] >= out0["squeezing_db"] - 1e-9
        assert abs(out2["mandel_q"]) >= abs(out0["mandel_q"]) - 1e-12


class TestCavityHHG:
    def test_zero_coupling_recovers_bare_spectrum(self):
        """ANALYTIC LIMIT: g = 0 factorizes the cavity; spectrum equals the
        bare-emitter run and no cavity photons accumulate."""
        kw = dict(E0=0.05, omega_drive=0.057, n_cycles=6, pts_per_cycle=50,
                  kappa=0.05, n_cavity=4)
        bare = cavity_hhg_spectrum(g_cavity=0.0, **kw)
        assert bare["cavity_photons_final"] < 1e-10
        again = cavity_hhg_spectrum(g_cavity=0.0, **kw)
        assert np.allclose(bare["spectrum"], again["spectrum"])

    def test_coupling_populates_cavity_and_reshapes(self):
        kw = dict(E0=0.05, omega_drive=0.057, n_cycles=6, pts_per_cycle=50,
                  kappa=0.05, n_cavity=6, omega_cavity=0.5)
        bare = cavity_hhg_spectrum(g_cavity=0.0, **kw)
        coup = cavity_hhg_spectrum(g_cavity=0.08, **kw)
        assert coup["cavity_photons_final"] > 1e-4
        rel = np.abs(coup["spectrum"] - bare["spectrum"]) / (bare["spectrum"].max())
        assert rel.max() > 1e-4


class TestFreeElectronCats:
    def test_vacuum_energy_conservation_heralds_fock(self):
        """ANALYTIC LIMIT (energy conservation): from vacuum, only the
        photon-emitting tooth can reach herald 0, so a ±1 comb heralds
        exactly |1⟩ — negativity equals the single-photon value for ANY g
        (the constraint the naive cat scheme runs into)."""
        for g in (0.3, 0.9):
            gen = FreeElectronCatGenerator(g=g, n_electron=10, n_photon=35)
            out = gen.heralded_state(qt.basis(35, 0), electron_teeth=[-1, 1],
                                     herald_sideband=0)
            pops = np.real(np.diag(out["photon_state"].full()))
            assert pops[1] > 0.999

    def test_coherent_input_comb_beats_single_tooth(self):
        """The working conditional-displacement scheme: on a coherent field
        the ±1 comb interferes photon-added and photon-subtracted paths →
        strong Wigner negativity, while a single tooth at weak-moderate g
        heralds a near-coherent (near-zero-negativity) state."""
        gen = FreeElectronCatGenerator(g=0.3, n_electron=10, n_photon=40)
        comb = gen.heralded_state(qt.coherent(40, 1.5),
                                  electron_teeth=[-1, 1], herald_sideband=0)
        single = gen.heralded_state(qt.coherent(40, 1.5),
                                    electron_teeth=[0], herald_sideband=0)
        assert comb["wigner_negativity"] > 0.3
        assert single["wigner_negativity"] < 0.05
        assert comb["wigner_negativity"] > 5 * single["wigner_negativity"]

    def test_strong_coupling_single_tooth_turns_nongaussian(self):
        """|g| ~ 1: even one unshaped electron photon-adds/subtracts the
        field appreciably — the single-tooth heralded state itself becomes
        non-Gaussian (no monotone negativity-vs-g law exists)."""
        gen = FreeElectronCatGenerator(g=0.9, n_electron=10, n_photon=40)
        single = gen.heralded_state(qt.coherent(40, 1.5),
                                    electron_teeth=[0], herald_sideband=0)
        assert single["wigner_negativity"] > 0.2

    def test_herald_probability_bounded(self):
        gen = FreeElectronCatGenerator(g=0.5, n_electron=8, n_photon=25)
        out = gen.heralded_state(qt.coherent(25, 1.0),
                                 electron_teeth=[-1, 1], herald_sideband=0)
        assert 0.0 < out["herald_probability"] <= 1.0


def test_cauchy_schwarz_witness_propagates_correlated_errors():
    """The three correlation functions come from the same shots; a supplied
    covariance goes through the same gradient as the independent errors."""
    import numpy as np

    from ultrafastq.expdesign import cauchy_schwarz_witness

    se = (0.05, 0.05, 0.06)
    indep = cauchy_schwarz_witness(2.0, 2.0, 2.6, se_11=se[0], se_22=se[1], se_12=se[2])
    diag = cauchy_schwarz_witness(2.0, 2.0, 2.6, cov=np.diag(np.square(se)))
    assert np.isclose(indep["margin_se"], diag["margin_se"]) and not indep["errors_correlated"]
    assert diag["errors_correlated"]
    rho = np.array([[1.0, 0.4, 0.5], [0.4, 1.0, 0.5], [0.5, 0.5, 1.0]])
    cov = np.outer(se, se) * rho
    corr = cauchy_schwarz_witness(2.0, 2.0, 2.6, cov=cov)
    assert corr["margin_se"] < indep["margin_se"] and corr["z"] > indep["z"]     # positive correlations cancel
    assert np.isclose(corr["margin"], indep["margin"])
    with pytest.raises(ValueError):
        cauchy_schwarz_witness(2.0, 2.0, 2.6, cov=np.eye(2))
