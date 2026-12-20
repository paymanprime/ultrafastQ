"""Analytic-anchor tests for the propagation module.

Oracles from the survey: critical ionization Ar ≈ 3.8%, Ne ≈ 0.9%,
He ≈ 0.5% at 800 nm; Ar L_abs ≈ 13 µm·bar at σ = 30 Mb; Constant-formula
limits (Δk→0 saturation at 4L_abs², lossless Maker fringes L²sinc²);
thin-slab ↔ closed-form agreement; covariance-propagator fixed points
(lossless ½e^{−2gz}, steady κ/(2(κ±2g)), g→0 vacuum); loss-channel
r_eff law; TMSV E_N = 2r/ln2 lossless, no vacuum sudden death, thermal
sudden-death threshold; N-emitter dual modes with the exact 1/N g² law;
BSV macroscopic suppression at high intensity vs tail advantage at low.
"""

import numpy as np
import pytest

from ultrafastq.propagation import (
    RHO_ATM,
    absorption_channel,
    absorption_length,
    apply_macroscopic_response,
    bsv_ensemble_propagation,
    constant_yield,
    covariance_spatial_propagator,
    critical_ionization,
    delta_k_budget,
    gaussian_beam_profile,
    ionization_fraction_adk,
    n_emitter_scaling,
    phase_matching_report,
    phase_mismatch_squeezing,
    thin_slab_propagator,
    two_mode_entanglement_after_loss,
    xuv_cross_section,
)
from ultrafastq.states import GaussianState


class TestPhaseMatching:
    def test_critical_ionization_oracles(self):
        """Survey oracles at 800 nm: Ar ≈ 3.8%, Ne ≈ 0.9%, He ≈ 0.5%."""
        assert np.isclose(critical_ionization("Ar"), 0.038, atol=0.004)
        assert np.isclose(critical_ionization("Ne"), 0.009, atol=0.002)
        assert np.isclose(critical_ionization("He"), 0.005, atol=0.001)

    def test_budget_signs_and_pm_zero(self):
        """Neutral > 0, plasma < 0, Gouy < 0; the gas-only budget crosses
        zero exactly at η = η_c (the definition of critical ionization)."""
        b = delta_k_budget(25, gas="Ar", pressure_bar=0.03,
                           ionization_fraction=0.01, w0_um=40.0)
        assert b["neutral"] > 0 and b["plasma"] < 0 and b["gouy"] < 0
        eta_c = critical_ionization("Ar")
        b0 = delta_k_budget(25, gas="Ar", pressure_bar=0.03,
                            ionization_fraction=eta_c)
        # residual from the 1/q correction only: tiny vs the neutral term
        assert abs(b0["total"]) < 5e-3 * b0["neutral"] / (1 - eta_c)

    def test_absorption_length_oracle(self):
        """Ar σ = 30 Mb at 1 bar → L_abs ≈ 13.3 µm."""
        l = absorption_length(RHO_ATM, 30e-22)
        assert np.isclose(l, 13.3e-6, rtol=0.01)

    def test_cross_section_table_features(self):
        """Ar ≈ 33 Mb near 26 eV; Cooper minimum ~0.7 Mb near 48 eV."""
        assert np.isclose(xuv_cross_section("Ar", 26.0) / 1e-22, 33.0,
                          rtol=0.05)
        assert xuv_cross_section("Ar", 48.0) / 1e-22 < 1.0
        assert xuv_cross_section("Ne", 33.0) / 1e-22 == pytest.approx(
            10.0, rel=0.05)

    def test_constant_yield_limits(self):
        """Δk→0: F = 4L_abs²(1−e^{−L/2La})², saturating at 4L_abs²;
        lossless: Maker fringes L² sinc²(ΔkL/2), zero at L = 2L_coh."""
        La = 1e-4
        for L in (La, 3 * La, 10 * La):
            assert np.isclose(constant_yield(L, La, np.inf),
                              4 * La**2 * (1 - np.exp(-L / (2 * La))) ** 2,
                              rtol=1e-12)
        assert np.isclose(constant_yield(50 * La, La, np.inf), 4 * La**2,
                          rtol=1e-6)
        Lc = 2e-4
        dk = np.pi / Lc
        for L in (0.5 * Lc, 1.3 * Lc):
            assert np.isclose(constant_yield(L, np.inf, Lc),
                              4 * np.sin(dk * L / 2) ** 2 / dk**2,
                              rtol=1e-12)
        assert constant_yield(2 * Lc, np.inf, Lc) < 1e-20  # full fringe

    def test_no_photoabsorption_below_the_ionization_threshold(self):
        """The tables hold the photoionization continuum: zero below the first ionization threshold of each gas, the
        first entry's value from the threshold to the first entry, the last entry's above the table."""
        first = {"He": (24.587, 5.0), "Ne": (21.565, 6.5), "Ar": (15.760, 30.0), "Kr": (14.000, 42.0), "Xe": (12.130, 60.0)}
        for gas, (threshold, sigma_mb) in first.items():
            for ev in (1.55, 4.65, 0.5 * threshold, threshold - 1e-6):
                assert xuv_cross_section(gas, ev) == 0.0
            assert xuv_cross_section(gas, threshold) == pytest.approx(sigma_mb * 1e-22, rel=1e-12)
            assert xuv_cross_section(gas, 1e4) == xuv_cross_section(gas, 150.0) > 0
        assert absorption_length(RHO_ATM, 0.0) == np.inf
        # H3-H9 of 800 nm in argon (4.6-13.9 eV) are not absorbed; H11 (17.0 eV) is
        for q in (3, 5, 7, 9):
            rep = phase_matching_report(q, "Ar", pressure_bar=0.1, ionization_fraction=0.0, medium_length=1e-3)
            assert rep["L_abs"] == np.inf and not rep["criterion_length"] and not rep["criterion_coherence"]
            dk = rep["budget"]["total"]
            assert rep["yield_factor"] == pytest.approx(4 * np.sin(dk * 1e-3 / 2) ** 2 / dk**2, rel=1e-12)   # Maker fringes
        sigma_11 = 30.0 * (32.0 / 30.0) ** (np.log(11 * 1239.84198 / 800.0 / 16.0) / np.log(20.0 / 16.0)) * 1e-22    # log-log between 16 and 20 eV
        assert phase_matching_report(11, "Ar", 0.1, 0.0, 1e-3)["L_abs"] == pytest.approx(1 / (0.1 * RHO_ATM * sigma_11), rel=1e-9)

    def test_build_up_factors_without_absorption(self):
        """For a harmonic that is not absorbed the normalized build-up is sinc^2(dk L / 2), one at dk = 0, and its
        amplitude and mean transmission are finite; an absorbed harmonic keeps the Constant formula."""
        from ultrafastq.propagation.macroscopic_bsv import phase_matching_amplitude, phase_matching_factor
        from ultrafastq.propagation.phasematching import GAS_DELTA_N_800
        eta = np.array([0.0, 0.02, 1.0])                                  # at eta = 1 the fundamental (q = 1) has dk = 0
        q = np.array([1.0, 3.0, 9.0, 11.0, 21.0])
        kw = dict(gas="Ar", pressure_bar=0.05, length_m=2e-3)
        f = phase_matching_factor(q, eta, **kw)
        pm = phase_matching_amplitude(q, eta, **kw)
        assert np.all(np.isfinite(f)) and np.all(np.isfinite(pm["b"])) and np.all(np.isfinite(pm["tau"]))
        assert np.allclose(np.abs(pm["b"]) ** 2, f, rtol=1e-12, atol=1e-300)
        dk = pm["delta_k"][:, :3]
        assert np.allclose(f[:, :3], np.sinc(dk * 2e-3 / (2 * np.pi)) ** 2, rtol=1e-12) and f[2, 0] == 1.0
        assert np.all(pm["tau"][:3] == 1.0) and np.all(np.isinf(pm["l_abs"][:3])) and np.all(pm["tau"][3:] < 1.0)
        k1, rho = 2 * np.pi / 800e-9, 0.05 * RHO_ATM
        la = 1 / (rho * xuv_cross_section("Ar", 21 * 1239.84193 / 800.0))
        dk21 = 21 * k1 * GAS_DELTA_N_800["Ar"] * 0.05                     # no ionization: the neutral term alone
        assert f[0, 4] == pytest.approx(constant_yield(2e-3, la, np.pi / dk21) / 2e-3**2, rel=1e-9)

    def test_report_criteria(self):
        """The report's lengths and Constant's two criteria at known lengths: H17 of 800 nm in 0.1 bar of argon with
        2 % ionization at the focus of a 30 um waist has L_coh = 1028 um and L_abs = 122 um (the budget by hand:
        +3663 neutral, -1909 plasma, -4810 Gouy, per metre)."""
        kw = dict(pressure_bar=0.1, ionization_fraction=0.02, w0_um=30.0)
        rep = phase_matching_report(17, "Ar", medium_length=1e-3, **kw)
        b = rep["budget"]
        assert (b["neutral"], b["plasma"], b["gouy"]) == pytest.approx((3663.0, -1909.0, -4810.0), abs=1.0)
        assert rep["L_coh"] == pytest.approx(1028e-6, abs=1e-6) and rep["L_abs"] == pytest.approx(122e-6, abs=1e-6)
        assert rep["L_coh"] == pytest.approx(np.pi / abs(b["total"]), rel=1e-12)
        assert rep["yield_factor"] == pytest.approx(constant_yield(1e-3, rep["L_abs"], rep["L_coh"]), rel=1e-12)
        assert rep["criterion_length"] is True and rep["criterion_coherence"] is True         # 1000 > 366 um; 1028 > 610 um
        short = phase_matching_report(17, "Ar", medium_length=0.3e-3, **kw)                    # 300 um < 3 L_abs
        assert short["criterion_length"] is False and short["criterion_coherence"] is True
        unfocused = phase_matching_report(17, "Ar", medium_length=1e-3, pressure_bar=0.1, ionization_fraction=0.0)
        assert unfocused["L_coh"] == pytest.approx(np.pi / 3737.6, rel=1e-3)                   # 841 um > 5 L_abs = 606 um
        dense = phase_matching_report(17, "Ar", medium_length=1e-3, pressure_bar=0.1, ionization_fraction=0.10)
        assert dense["L_coh"] < 5 * dense["L_abs"] and dense["criterion_coherence"] is False   # the plasma term wins
        assert rep["eta_critical"] == pytest.approx(
            critical_ionization("Ar"))


class TestPropagate1D:
    def test_thin_slab_matches_constant_formula(self):
        """Homogeneous medium: the slab sum reproduces the closed form
        (up to the common prefactor) including absorption + mismatch."""
        La, Lc, L = 2e-4, 5e-4, 2e-3
        z = np.linspace(0.0, L, 6000)
        out = thin_slab_propagator(
            z, source_fn=lambda zz: np.ones_like(zz),
            delta_k_fn=lambda zz: np.full_like(zz, np.pi / Lc),
            kappa_fn=lambda zz: np.full_like(zz, 1.0 / La))
        ratio = out["intensity"] / constant_yield(L, La, Lc)
        # a second geometry must give the SAME ratio (prefactor-only)
        out2 = thin_slab_propagator(
            np.linspace(0, 0.6 * L, 5000),
            source_fn=lambda zz: np.ones_like(zz),
            delta_k_fn=lambda zz: np.full_like(zz, np.pi / Lc),
            kappa_fn=lambda zz: np.full_like(zz, 1.0 / La))
        ratio2 = out2["intensity"] / constant_yield(0.6 * L, La, Lc)
        assert np.isclose(ratio, ratio2, rtol=1e-3)
        assert np.isclose(ratio, 1.0, rtol=1e-3)  # unit source: exact

    def test_quadratic_growth_phase_matched_lossless(self):
        z = np.linspace(0.0, 1e-3, 3000)
        out = thin_slab_propagator(z, lambda zz: np.ones_like(zz),
                                   lambda zz: np.zeros_like(zz))
        b = out["buildup"]
        assert np.isclose(b[-1] / b[len(b) // 2 - 1], 4.0, rtol=5e-3)


    def test_buildup_is_the_exit_field_by_slab_and_field_at_z_the_growth(self):
        """Regression: with absorption "buildup" is the exit intensity accumulated slab by slab, and the new
        "field_at_z" is the field of a medium that ends at z, the absorption-limited growth curve."""
        La, Lc = 2e-4, 5e-4
        z = np.linspace(0.0, 2e-3, 4001)
        args = (lambda zz: np.ones_like(zz), lambda zz: np.full_like(zz, np.pi / Lc), lambda zz: np.full_like(zz, 1.0 / La))
        out = thin_slab_propagator(z, *args)
        assert np.isclose(out["field_at_z"][-1], out["field"], rtol=1e-12) and np.isclose(out["buildup"][-1], out["intensity"], rtol=1e-12)
        for k in (400, 1500, 3000):                   # a medium cut at z_k: its exit field is field_at_z[k]
            assert np.isclose(thin_slab_propagator(z[: k + 1], *args)["field"], out["field_at_z"][k], rtol=1e-10)
        # phase-matched absorber: |E(z)|^2 = (2/kappa)^2 (1 - e^{-kappa z/2})^2 saturates, while the exit-weighted
        # buildup (2/kappa)^2 (e^{-kappa (L - z)/2} - e^{-kappa L/2})^2 rises near the exit
        pm = thin_slab_propagator(z, args[0], lambda zz: np.zeros_like(zz), args[2])
        growth = (2 * La * (1 - np.exp(-z / (2 * La)))) ** 2
        exit_by_slab = (2 * La * (np.exp(-(z[-1] - z) / (2 * La)) - np.exp(-z[-1] / (2 * La)))) ** 2
        assert np.allclose(np.abs(pm["field_at_z"]) ** 2, growth, rtol=0, atol=2e-3 * growth[-1])
        assert np.allclose(pm["buildup"], exit_by_slab, rtol=0, atol=2e-3 * growth[-1])
        k_half = len(z) // 2
        assert np.abs(pm["field_at_z"][k_half]) ** 2 > 0.8 * pm["intensity"] > 50 * pm["buildup"][k_half]
        lossless = thin_slab_propagator(z, args[0], args[1])
        assert np.allclose(np.abs(lossless["field_at_z"]) ** 2, lossless["buildup"], rtol=1e-12, atol=0)
        # a very thick absorber (the recurrence branch) gives the same field as the truncated media
        thick = (args[0], args[1], lambda zz: np.full_like(zz, 1000.0 / La))
        out_t = thin_slab_propagator(z, *thick)
        for k in (10, 2000, 4000):
            assert np.isclose(thin_slab_propagator(z[: k + 1], *thick)["field"], out_t["field_at_z"][k], rtol=1e-10)
    def test_gaussian_profile_gradients(self):
        z = np.linspace(-2e-3, 2e-3, 801)
        prof = gaussian_beam_profile(z, w0_um=40.0)
        i0 = np.argmin(np.abs(z))
        assert np.isclose(prof["dI_dz"][i0], 0.0, atol=1e-8)
        assert prof["dI_dz"][i0 + 40] < 0 < prof["dI_dz"][i0 - 40]
        assert np.isclose(prof["gouy_phase"][-1] - prof["gouy_phase"][0],
                          2 * np.arctan(z[-1] / prof["z_rayleigh"]),
                          rtol=1e-9)

    def test_ionization_fraction_monotone(self):
        etas = [ionization_fraction_adk(E, 0.057) for E in (0.02, 0.04, 0.06)]
        assert 0 <= etas[0] < etas[1] < etas[2] <= 1

    def test_macroscopic_response_reshapes_spectrum(self):
        """Phase matching reweights harmonics: at high ionization the
        coherence length collapses and the macroscopic spectrum is
        suppressed relative to the phase-matched case."""
        h = np.arange(11, 41, 2).astype(float)
        s = np.ones_like(h)
        good = apply_macroscopic_response(h, s, gas="Ar", pressure_bar=0.03,
                                          medium_length=3e-3,
                                          ionization_fraction=0.03)
        bad = apply_macroscopic_response(h, s, gas="Ar", pressure_bar=0.03,
                                         medium_length=3e-3,
                                         ionization_fraction=0.30)
        assert good["yield_factors"].max() > 30 * bad["yield_factors"].max()
        assert good["spectrum"].shape == h.shape


class TestQuantumPropagation:
    def test_n_emitter_dual_modes(self):
        """Both modes: α ∝ N; enhancement grows the excess variance as N, dilution keeps it; the relative quantumness
        vanishes with N in both."""
        out1 = n_emitter_scaling(0.1, 0.45, 1.5, 1)
        for mode in ("enhancement", "dilution"):
            o = n_emitter_scaling(0.1, 0.45, 1.5, 1000, mode=mode)
            assert np.isclose(abs(o["alpha"]), 1000 * 0.1)
            assert o["relative_quantumness"] < 1e-3 * out1[
                "relative_quantumness"]
        enh = n_emitter_scaling(0.1, 0.49, 1.5, 20, mode="enhancement")
        dil = n_emitter_scaling(0.1, 0.49, 1.5, 20, mode="dilution")
        assert enh["squeezing_db"] > dil["squeezing_db"]
        assert np.isclose(dil["variance"], 0.49, rtol=1e-12)
        assert np.isclose(enh["variance"], 0.5 - 20 * 0.01, rtol=1e-12)

    def test_n_emitter_g2_is_that_of_the_mode(self):
        """Emitters with a mean amplitude α and independent thermal noise n, their fields adding in one mode: the mode
        is a displaced thermal state (Nα, f n) with g2 − 1 = (2|Nα|² f n + f² n²)/(|Nα|² + f n)², f = N when the noise
        of every emitter enters the mode (enhancement) and 1 when the mode keeps one emitter's (dilution). The scaling
        returns it to leading order in n/|α|²: the law 1/N, and 1/N²."""
        def displaced_thermal(alpha, n):
            return 1.0 + (2 * abs(alpha) ** 2 * n + n**2) / (abs(alpha) ** 2 + n) ** 2
        alpha, n = 1.0, 0.004
        g2_1 = displaced_thermal(alpha, n)
        for N in (2, 10, 1000):
            for mode, f in (("enhancement", N), ("dilution", 1)):
                o = n_emitter_scaling(alpha, 0.5 + n, g2_1, N, mode=mode)
                exact = displaced_thermal(N * alpha, f * n)
                assert o["noise_over_mean"] == pytest.approx(n / alpha**2)
                assert abs((o["g2"] - 1) / (exact - 1) - 1) < 2 * o["noise_over_mean"]
                assert o["mean_n"] == pytest.approx(N**2 * alpha**2 + f * n)
            assert n_emitter_scaling(alpha, 0.5 + n, g2_1, N)["g2"] - 1 == pytest.approx((g2_1 - 1) / N, rel=1e-12)
        # emitters dominated by their noise are outside the order, and the scaling says so
        weak = n_emitter_scaling(0.05, 0.8, displaced_thermal(0.05, 0.3), 10)
        assert weak["noise_over_mean"] == pytest.approx(120.0) and displaced_thermal(0.5, 3.0) - 1 > 5 * (weak["g2"] - 1)
        # without a mean field the fields of N thermal emitters add to a thermal field: no dilution law
        with pytest.raises(ValueError, match="mean"):
            n_emitter_scaling(0.0, 1.3, 2.0, 10)
        assert n_emitter_scaling(0.0, 1.3, 2.0, 1)["g2"] == 2.0 and n_emitter_scaling(0.0, 0.48, 1.0, 5)["variance"] == pytest.approx(0.4)
        # the photons of a squeezed vacuum of variance e^{-2r}/2 are sinh^2 r
        assert n_emitter_scaling(0.0, 0.5 * np.exp(-1.0), 3.0, 1)["mean_n"] == pytest.approx(np.sinh(0.5) ** 2, rel=1e-12)
        assert n_emitter_scaling(0.0, 0.5 + 0.7, 2.0, 1)["mean_n"] == pytest.approx(0.7)

    def test_independent_counts_follow_the_coherence_law_exactly(self):
        """Counts of N independent emitters add (their distributions convolve): g2(N) − 1 = (g2(1) − 1)/N for any
        statistics, here thermal (2) and squeezed vacuum (3 + 1/n)."""
        from ultrafastq.states import squeezed_vacuum_pn, thermal_pn
        from ultrafastq.theory import hhg_field_coherence
        for pn, g2_1 in ((thermal_pn(0.8, 120), 2.0), (squeezed_vacuum_pn(0.5, 120), 3.0 + 1.0 / np.sinh(0.5) ** 2)):
            for N in (1, 2, 5):
                o = hhg_field_coherence(pn, n_emitters=N)
                assert o["g2_single"] == pytest.approx(g2_1, rel=1e-9) and o["g2"] - 1 == pytest.approx((g2_1 - 1) / N, rel=1e-9)

    def test_covariance_propagator_keeps_fourth_order_for_a_chirped_mismatch(self):
        """Δk(z) = 12 z, g = 0.9, κ = 0.2: the squeezing angle is θ(z) = 3 z² in closed form; against an adaptive
        integration of dσ/dz = Aσ + σAᵀ + D with that angle the propagator errs by less than 1e-7 at 100 steps and
        gains a factor of sixteen per halving of the step."""
        from scipy.integrate import solve_ivp
        g, kappa = 0.9, 0.2

        def rhs(zz, y):
            th = 3.0 * zz**2
            c, s_ = np.cos(th), np.sin(th)
            R = np.array([[c, -s_], [s_, c]])
            A = R @ np.diag([-g, g]) @ R.T - 0.5 * kappa * np.eye(2)
            sig = y.reshape(2, 2)
            return (A @ sig + sig @ A.T + 0.5 * kappa * np.eye(2)).ravel()
        ref = solve_ivp(rhs, (0.0, 1.0), (0.5 * np.eye(2)).ravel(), rtol=1e-12, atol=1e-14).y[:, -1].reshape(2, 2)
        err = []
        for n_steps in (50, 100):
            out = covariance_spatial_propagator(np.linspace(0.0, 1.0, n_steps + 1), lambda zz: g, lambda zz: kappa,
                                                delta_k_fn=lambda zz: 12.0 * zz)
            err.append(np.max(np.abs(out["state"].cov - ref)))
        assert err[1] < 1e-7 and 12 < err[0] / err[1] < 20

    def test_phase_mismatch_squeezing_limits(self):
        assert np.isclose(phase_mismatch_squeezing(1.0, 0.0)["r_effective"],
                          1.0)
        out = phase_mismatch_squeezing(1.0, 2 * np.pi)
        assert out["r_effective"] < 1e-12  # full 2π slip: sinc zero
        assert np.isclose(out["squeeze_angle"], np.pi)

    def test_absorption_channel_r_eff(self):
        r, eta = 1.2, 0.6
        st = absorption_channel(GaussianState.squeezed_vacuum(r), eta)
        v_min = np.linalg.eigvalsh(st.cov)[0]
        assert np.isclose(v_min, 0.5 * (eta * np.exp(-2 * r) + 1 - eta),
                          rtol=1e-12)
        vac = absorption_channel(GaussianState.vacuum(), 0.3)
        assert np.allclose(vac.cov, 0.5 * np.eye(2))

    def test_covariance_propagator_fixed_points(self):
        """Lossless ½e^{−2gz}; steady states κ/(2(κ±2g)); g→0 → vacuum."""
        g, kap = 400.0, 0.0
        z = np.linspace(0, 2e-3, 4000)
        out = covariance_spatial_propagator(z, lambda zz: g, lambda zz: kap)
        assert np.isclose(out["var_min"][-1],
                          0.5 * np.exp(-2 * g * z[-1]), rtol=1e-3)
        g, kap = 300.0, 1500.0  # kappa > 2g: both quadratures stabilize
        z = np.linspace(0, 2e-2, 8000)
        out = covariance_spatial_propagator(z, lambda zz: g, lambda zz: kap)
        assert np.isclose(out["var_min"][-1], kap / (2 * (kap + 2 * g)),
                          rtol=1e-3)
        assert np.isclose(out["var_max"][-1], kap / (2 * (kap - 2 * g)),
                          rtol=1e-3)
        out0 = covariance_spatial_propagator(
            z, lambda zz: 0.0, lambda zz: 800.0,
            initial=GaussianState.squeezed_vacuum(1.0))
        assert np.allclose(out0["state"].cov, 0.5 * np.eye(2), atol=1e-4)

    def test_mismatch_rotates_squeezing_axis(self):
        """A constant Δk rotates the ellipse: the final minor axis is no
        longer aligned with X."""
        z = np.linspace(0, 1e-3, 3000)
        out = covariance_spatial_propagator(z, lambda zz: 800.0,
                                            lambda zz: 0.0,
                                            delta_k_fn=lambda zz: 4000.0)
        cov = out["state"].cov
        assert abs(cov[0, 1]) > 1e-3  # rotated: off-diagonal appears

    def test_tmsv_entanglement_laws(self):
        r = 0.9
        lossless = two_mode_entanglement_after_loss(r, 1.0)
        assert np.isclose(lossless["log_negativity"], 2 * r / np.log(2),
                          rtol=1e-12)
        vac_loss = two_mode_entanglement_after_loss(r, 0.05)
        assert vac_loss["entangled"]          # no sudden death, n_th = 0
        # thermal sudden death: eta e^{-2r} + (1-eta)(2n+1) >= 1
        dead = two_mode_entanglement_after_loss(0.3, 0.5, n_thermal=1.0)
        assert not dead["entangled"]

    def test_bsv_macroscopic_regimes(self):
        """Three regimes of quantum-driver macroscopic HHG:
        (1) ionization-dominated (mean I near the gate): the BSV tail is
        punished — coherent beats BSV (suppression > 1; ~3x at the
        compact-model defaults; the arXiv:2509.19608 ~30x needs the full
        pulse-resolved treatment), with the per-component optimum BELOW
        the mean (survey: max near 9e13 W/cm2);
        (2) over-driven (mean I above the gate): the COHERENT driver
        ionizes dead while BSV's low-I ensemble components survive —
        suppression INVERTS below 1 (ensemble robustness);
        (3) low intensity (no ionization): the convex I^p tail helps
        BSV — suppression < 1."""
        hi = bsv_ensemble_propagation("bsv", 1.2e14, q=15,
                                      medium_length=3e-3)
        assert hi["suppression"] > 2.5
        assert hi["optimal_intensity"] < 1.2e14
        over = bsv_ensemble_propagation("bsv", 1.8e14, q=15,
                                        medium_length=3e-3)
        assert over["suppression"] < 1.0
        lo = bsv_ensemble_propagation("bsv", 1.0e13, q=15,
                                      medium_length=3e-3)
        assert lo["suppression"] < 1.0
        coh = bsv_ensemble_propagation("coherent", 1.2e14, q=15)
        assert coh["suppression"] == 1.0
