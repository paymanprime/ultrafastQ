"""Anchors for atto_interferometry.

Coherent limit reproduces classical rabbitt_sidebands; independent thermal modes kill sidebands; g2_even > 2 with g2_odd
~ 1; min variance >= 1/2 ALWAYS (squeezed-like, never genuine); exact four-family laws g2_half = 1 + 2/M (=3 at M=1,
=2.3 at M~1.54) and g2_even = (M+4)(M+6)/(M(M+2)) (=35/3 at M=1, ~4.8 at M~2.6); pi-periodic phase curves; AQT
diagnostics. Peer-reviewed oracles: shot = N exact; N^2 and l^2 scalings; squeezed-EOS minimum ~0.36 at M=2
with 2*Omega_c modulation; normal-ordered vacuum correlation = 0; n(1 THz, 300 K) ~ 5-6; Kizmann RDV
odd/linear/asymmetric. Quantum-noise protocols: streaking r=0 has no 2w modulation, retrieval round-trips (phi=0.786, theta=1.572); ATA
retrieval identity exact, 4w line iff six-wave; jitter shot-noise law exact, e^{-r} reduction, coherent comb Var I(t) =
<I(t)>.
"""

import numpy as np

from ultrafastq.atto_interferometry import (
    attosecond_quantum_tomography,
    bose_occupation,
    comb_timing_jitter,
    eos_sampling_variance,
    field_correlation_function,
    four_family_interferometer,
    harmonic_quantum_state,
    quantum_rabbitt_sidebands,
    stochastic_ata,
    streaking_quantum_noise,
    subcycle_squeezed_variance,
)
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.states import GaussianState


class TestQuantumRabbitt:
    delays = np.linspace(0, 400, 300)
    w = 0.057

    def test_classical_coherent_limit(self):
        """Equal-phase coherent harmonics: |g1| = 1, and the extracted
        phase matches the classical rabbitt_sidebands pipeline."""
        from ultrafastq.expdesign import rabbitt_sidebands

        st = MultimodeGaussianState.vacuum(2).displace([2.0, 2.0])
        out = quantum_rabbitt_sidebands(self.delays, self.w, st,
                                        atomic_phase=0.17)
        assert np.isclose(abs(out["g1_cross"]), 1.0, rtol=1e-10)
        assert np.isclose(out["contrast"], 1.0, rtol=1e-10)
        ref = rabbitt_sidebands(self.delays, self.w, atomic_phase=0.17)
        assert np.isclose(out["extracted_phase"],
                          ref["extracted_phase"], atol=1e-6)

    def test_thermal_modes_kill_sidebands(self):
        th = MultimodeGaussianState(np.zeros(4),
                                    np.diag([1.5, 1.5, 1.5, 1.5]))
        out = quantum_rabbitt_sidebands(self.delays, self.w, th)
        assert out["contrast"] < 1e-10
        assert np.allclose(out["signal"], 1.0)

    def test_contrast_linear_in_coherence(self):
        """Thermal noise of n_th photons on each of two coherent harmonics of equal amplitude alpha gives
        |g1| = |alpha|^2/(|alpha|^2 + n_th), and at equal intensities the fringe of the trace has that contrast."""
        for nth in (0.0, 1.0, 4.0):
            st = MultimodeGaussianState(
                np.zeros(4), np.diag([nth + 0.5] * 4)).displace([2.0, 2.0])
            out = quantum_rabbitt_sidebands(self.delays, self.w, st)
            assert np.isclose(abs(out["g1_cross"]), 4.0 / (4.0 + nth), rtol=1e-10)
            assert np.isclose(self._fringe(out["signal"]), 4.0 / (4.0 + nth), rtol=1e-9)
            assert np.isclose(out["intensity_balance"], 1.0, rtol=1e-12)

    def _fringe(self, signal):
        """The contrast B/A of a trace A + B cos(2 w tau - phase), fitted."""
        A = np.column_stack([np.ones_like(self.delays), np.cos(2 * self.w * self.delays), np.sin(2 * self.w * self.delays)])
        a, c, s = np.linalg.lstsq(A, signal, rcond=None)[0]
        return float(np.hypot(c, s) / a)

    def test_unequal_coherent_harmonics_recover_the_classical_visibility(self):
        """Coherent harmonics of amplitudes a and b have |g1| = 1 and the two-path visibility 2ab/(a^2 + b^2) of the
        classical rabbitt_sidebands(amplitude_ratio=b/a): |g1| is the contrast only at equal intensities."""
        from ultrafastq.expdesign import rabbitt_sidebands
        for a, b in ((1.0, 3.0), (0.1, 10.0), (2.0, 2.5)):
            st = MultimodeGaussianState.vacuum(2).displace([a, b])
            out = quantum_rabbitt_sidebands(self.delays, self.w, st, atomic_phase=0.17)
            ref = rabbitt_sidebands(self.delays, self.w, atomic_phase=0.17, amplitude_ratio=b / a)
            assert np.isclose(abs(out["g1_cross"]), 1.0, rtol=1e-10)
            assert np.isclose(out["contrast"], 2 * a * b / (a * a + b * b), rtol=1e-10)
            assert np.isclose(out["contrast"], ref["visibility"], rtol=1e-8)
            assert np.allclose(out["signal"], ref["signal"] / (1.0 + (b / a) ** 2), atol=1e-9)    # both of mean 1
            # pathway amplitudes that equalize the two rates restore the full contrast
            even = quantum_rabbitt_sidebands(self.delays, self.w, st, path_amplitudes=(b, a))
            assert np.isclose(even["contrast"], 1.0, rtol=1e-10) and np.isclose(even["intensity_balance"], 1.0, rtol=1e-12)

    def test_the_contrast_is_the_two_path_visibility_of_the_moments(self):
        """For a displaced, correlated, noisy pair of unequal intensities: the contrast against
        2|<a_q^dag a_q'>|/(n_q + n_q') with the moments computed here from the mean and the covariance
        (<a_i^dag a_j> = [cov(x_i, x_j) + cov(p_i, p_j) + i(cov(x_i, p_j) - cov(p_i, x_j))]/2 + conj(alpha_i) alpha_j),
        and against the fringe of the trace."""
        rng = np.random.default_rng(5)
        B = rng.normal(size=(4, 4))
        cov = 0.5 * np.eye(4) + 0.3 * B @ B.T                    # a classical (thermal-like, correlated) covariance
        st = MultimodeGaussianState(np.zeros(4), cov).displace([1.0 + 0.5j, -0.7 + 2.0j])
        d, c = st.mean, st.cov
        alpha = [(d[0] + 1j * d[1]) / np.sqrt(2), (d[2] + 1j * d[3]) / np.sqrt(2)]
        cross = 0.5 * (c[0, 2] + c[1, 3] + 1j * (c[0, 3] - c[1, 2])) + np.conj(alpha[0]) * alpha[1]
        n = [0.5 * (c[2 * k, 2 * k] + c[2 * k + 1, 2 * k + 1]) - 0.5 + abs(alpha[k]) ** 2 for k in range(2)]
        out = quantum_rabbitt_sidebands(self.delays, self.w, st, atomic_phase=0.3)
        assert np.allclose(out["mean_photons"], n, rtol=1e-12)
        assert np.isclose(out["contrast"], 2 * abs(cross) / (n[0] + n[1]), rtol=1e-10)
        assert np.isclose(self._fringe(out["signal"]), out["contrast"], rtol=1e-9)
        assert out["contrast"] < abs(out["g1_cross"]) < 1.0      # |g1| bounds the contrast from above
        # the trace is the normalized two-path signal n_q + n_q' + 2 Re[<a_q^dag a_q'> e^{-i(2 w tau - phi)}]
        two_path = 1.0 + 2 * np.real(cross * np.exp(-1j * (2 * self.w * self.delays - 0.3))) / (n[0] + n[1])
        assert np.allclose(out["signal"], two_path, atol=1e-10)


class TestHarmonicQuantumState:
    def test_statistics_and_variance_floor(self):
        out = harmonic_quantum_state(squeeze_r=0.9, action_coupling=0.1,
                                     n_samples=60000,
                                     rng=np.random.default_rng(1))
        assert 0.9 < out["g2_odd"] < 1.2
        # inherits single-quadrature 2w statistics: the perturbative
        # law gives 2.51 at r = 0.9; quadratic action corrections are
        # tail-sensitive in the 4th moment -> honest range assert
        assert 2.3 < out["g2_even"] < 3.1
        # the amplitude ensemble is cos(sigma0) kappa eps with the Husimi covariance (e^{-+2r} + 1)/2 of eps, so its
        # quadrature variances are 1/2 + |cos(sigma0) kappa|^2 (e^{-+2r} + 1): above the vacuum, and asymmetric
        gain = abs(np.cos(0.7 + 0.15j) * 0.1) ** 2
        v_min, v_max = 0.5 + gain * (np.exp(-1.8) + 1.0), 0.5 + gain * (np.exp(1.8) + 1.0)
        assert np.isclose(out["min_quadrature_variance"] - 0.5, v_min - 0.5, rtol=0.03) and v_min > 0.5 + 5e-3
        assert np.isclose(out["variance_ratio"], v_min / v_max, rtol=3e-3)

    def test_no_squeezing_thermal_limit(self):
        """r = 0: the even harmonic inherits symmetric (thermal-like)
        statistics, g2 -> 2."""
        out = harmonic_quantum_state(squeeze_r=0.0, action_coupling=0.08,
                                     n_samples=80000,
                                     rng=np.random.default_rng(2))
        assert np.isclose(out["g2_even"], 2.0, atol=0.08)
        assert np.isclose(out["variance_ratio"], 1.0, atol=0.05)


    def test_weak_coupling_anchors_at_the_default(self):
        """The default coupling is 0.05 (it was 0.5, outside the weak-perturbation expansion, where g2_odd was 22 at r =
        1): g2_odd within 1 % of 1 and g2_even near 2 + tanh^2 r."""
        out = harmonic_quantum_state()
        assert abs(out["g2_odd"] - 1.0) < 0.01 and out["perturbation"] < 0.1
        weak = harmonic_quantum_state(action_coupling=0.01)
        assert abs(weak["g2_odd"] - 1.0) < 1e-3 and abs(weak["g2_even"] / (2 + np.tanh(0.8) ** 2) - 1) < 0.01


class TestFourFamily:
    def test_exact_single_mode_laws(self):
        out = four_family_interferometer(n_modes=1.0)
        assert np.isclose(out["g2_half"], 3.0, rtol=1e-12)
        assert np.isclose(out["g2_even"], 35.0 / 3.0, rtol=1e-12)
        assert out["g2_odd"] == 1.0

    def test_measured_values_at_effective_modes(self):
        """Paper anchors: g2 = 2.3 at M ~ 1.54; g2 = 4.8 at M ~ 2.6."""
        assert np.isclose(four_family_interferometer(1.54)["g2_half"],
                          2.30, atol=0.01)
        assert np.isclose(four_family_interferometer(2.6)["g2_even"],
                          4.75, atol=0.15)

    def test_monotone_in_modes_and_periodicity(self):
        g2s = [four_family_interferometer(m)["g2_half"]
               for m in (1, 2, 5, 20)]
        assert all(a > b for a, b in zip(g2s, g2s[1:]))
        ph = np.linspace(0.0, np.pi, 50, endpoint=False)
        # pi-periodic: I(phi) = I(phi + pi) (a grid that includes 2 pi would let only a constant pass)
        assert np.allclose(four_family_interferometer(1.0, phases=ph)["intensity_vs_phase"],
                           four_family_interferometer(1.0, phases=ph + np.pi)["intensity_vs_phase"], rtol=1e-9)
        # the variance of the BSV quadrature at the two-colour phase: contrast tanh 2r on a small background
        # ; a phase-insensitive field (r = 0) gives none
        for r in (0.5, 1.5):
            c = four_family_interferometer(1.0, squeeze_r=r)["phase_contrast"]
            assert 0.98 * np.tanh(2 * r) < c <= np.tanh(2 * r)
        assert four_family_interferometer(1.0, squeeze_r=0.0)["phase_contrast"] < 1e-12


class TestAQT:
    def test_coherent_reference_circular(self):
        out = attosecond_quantum_tomography(displacement=1.2,
                                            squeeze_like_r=0.0,
                                            rng=np.random.default_rng(3))
        assert out["variance_ratio"] > 0.85
        assert out["displacement_ratio"] > 1.5
        assert out["min_variance"] >= 0.5 - 0.05

    def test_squeezed_like_state_diagnostics(self):
        """H14.5-type: near-zero displacement, variance ratio ~ 0.55,
        min variance at (not below) the vacuum floor."""
        out = attosecond_quantum_tomography(displacement=0.05,
                                            squeeze_like_r=0.42,
                                            rng=np.random.default_rng(4))
        assert out["displacement_ratio"] < 0.4
        assert 0.4 < out["variance_ratio"] < 0.75
        assert out["min_variance"] >= 0.5 - 0.05
        assert out["genuine_squeezing"] is False


class TestFieldFluctuations:
    def test_eos_scalings_and_shot_noise(self):
        a = eos_sampling_variance(1e6)
        assert a["shot_noise"] == 1e6              # exact
        b = eos_sampling_variance(2e6)
        assert np.isclose(b["eo_vacuum"] / a["eo_vacuum"], 4.0,
                          rtol=1e-12)              # N^2
        c = eos_sampling_variance(1e6, crystal_length_um=14.0)
        assert np.isclose(c["eo_vacuum"] / a["eo_vacuum"], 4.0,
                          rtol=1e-12)              # l^2
        assert np.allclose(a["ratio"], 1.0)        # M = 0 -> vacuum

    def test_squeezed_eos_minimum_and_modulation(self):
        """Moskalenko S11 oracle: minimum ~ 36% of vacuum at M = 2,
        modulated at 2 Omega_c."""
        out = eos_sampling_variance(1e6, squeeze_M=2.0)
        assert np.isclose(out["ratio_min"], 0.36, atol=0.03)
        assert out["ratio_min"] < 1.0 < out["ratio_max"]
        # modulation period pi/Omega_c
        r = out["ratio"]
        i0 = np.argmin(r)
        period = np.pi / (out["modulation_frequency"] / 2.0)
        tau = out["tau"]
        j = np.argmin(np.abs(tau - (tau[i0] + period)))
        assert np.isclose(r[j], r[i0], atol=0.02 * (r.max() - r.min()))

    def test_correlation_orderings_and_bose(self):
        taus = np.linspace(-2e-12, 2e-12, 201)
        vac_n = field_correlation_function(taus, ordering="normal")
        assert np.allclose(vac_n["g1"], 0.0, atol=1e-12)   # vacuum -> 0
        vac_s = field_correlation_function(taus, ordering="symmetric")
        assert vac_s["peak"] > 0.5                          # nonzero
        assert 4.5 < bose_occupation(1e12, 300.0) < 7.0     # ~5 anchor
        hot = field_correlation_function(taus, temperature_k=300.0)
        cold = field_correlation_function(taus, temperature_k=4.0)
        assert hot["peak"] > 5.0 * cold["peak"]

    def test_kizmann_shape(self):
        td = np.linspace(-6, 6, 2001)
        out = subcycle_squeezed_variance(td, r=0.3)
        assert np.allclose(subcycle_squeezed_variance(td, 0.0)["rdv"],
                           0.0)
        # odd in delay
        assert np.allclose(out["rdv"], -out["rdv"][::-1], atol=1e-12)
        # linear in r
        out2 = subcycle_squeezed_variance(td, r=0.6)
        assert np.allclose(out2["rdv"], 2.0 * out["rdv"], rtol=1e-12)
        # sub-vacuum dips; the half-cycle closed form is exactly odd
        assert out["sub_vacuum"]
        assert np.isclose(abs(out["min"]), abs(out["max"]), rtol=1e-9)


class TestStreaking:
    taus = np.linspace(0, 500, 800)

    def test_coherent_only_no_2w_modulation(self):
        out = streaking_quantum_noise(self.taus, r=0.0, theta=0.0,
                                      omega=0.057, phi=0.786)
        assert out["modulation_2w_amplitude"] < 1e-10
        assert np.isclose(out["phi_retrieved"], 0.786, atol=1e-6)

    def test_squeezing_retrieval_round_trip(self):
        """Zhou-He anchor: retrieve phi = 0.786, theta = 1.572."""
        out = streaking_quantum_noise(self.taus, r=0.6, theta=1.572,
                                      omega=0.057, phi=0.786)
        assert np.isclose(out["phi_retrieved"], 0.786, atol=1e-6)
        assert np.isclose(out["theta_retrieved"], 1.572, atol=1e-6)
        assert out["modulation_2w_amplitude"] > 1e-4
        # the mean is r-independent
        out0 = streaking_quantum_noise(self.taus, r=0.0, theta=0.0,
                                       omega=0.057, phi=0.786)
        assert np.allclose(out["mean_p"], out0["mean_p"])


class TestStochasticATA:
    delays = np.linspace(0, 300, 600)

    def test_retrieval_identity_exact(self):
        out = stochastic_ata(self.delays, 0.057, alpha0=0.2,
                             power_in=1.7)
        assert np.isclose(out["e_gen_power_retrieved"],
                          out["e_gen_power_true"], rtol=1e-9)
        assert out["amp_2w"] > 0.1
        assert out["amp_4w"] < 1e-10

    def test_six_wave_line(self):
        out = stochastic_ata(self.delays, 0.057, alpha0=0.2,
                             six_wave=0.05)
        assert out["amp_4w"] > 1e-3

    def test_train_period_from_comb(self):
        out = stochastic_ata(self.delays, 0.057, comb_orders=[13.5, 14.5,
                                                              15.5])
        assert np.isclose(out["train_period"],
                          out["train_period_expected"], rtol=1e-4)
        # five teeth: the autocorrelation has sidelobes before the period
        out = stochastic_ata(self.delays, 0.057, comb_orders=[12.5, 13.5, 14.5, 15.5, 16.5])
        assert np.isclose(out["train_period"], 2 * np.pi / 0.057, rtol=1e-4)
        odd = stochastic_ata(self.delays, 0.057, comb_orders=[13, 15, 17, 19, 21])     # spaced by 2 omega: T = pi/omega
        assert np.isclose(odd["train_period"], np.pi / 0.057, rtol=1e-4)


class TestCombTimingJitter:
    def test_single_mode_shot_noise_law(self):
        """Delta_t = 1/(2 |alpha| q omega) exactly: the number-phase limit."""
        st = MultimodeGaussianState.vacuum(1).displace([3.0])
        out = comb_timing_jitter(st, omega=0.057, orders=[17])
        assert np.isclose(out["timing_jitter"], 1.0 / (2 * 3.0 * 17 * 0.057), rtol=1e-10)
        # the phase spread of the Wigner function of the same state, sampled
        rng = np.random.default_rng(7)
        xp = rng.multivariate_normal(st.mean, st.cov, size=200000)
        dphi = np.std(np.arctan2(xp[:, 1], xp[:, 0]))
        assert abs(dphi / (17 * 0.057) / out["timing_jitter"] - 1) < 0.02

    def test_phase_squeezing_reduces_jitter(self):
        r = 0.7
        coh = MultimodeGaussianState.from_single_modes(
            [GaussianState.vacuum().displaced(3.0)])
        sq = MultimodeGaussianState.from_single_modes(
            [GaussianState.squeezed_vacuum(r, phi=np.pi / 2)
             .displaced(3.0)])
        j0 = comb_timing_jitter(coh, 0.057, [17])["timing_jitter"]
        j1 = comb_timing_jitter(sq, 0.057, [17])["timing_jitter"]
        assert np.isclose(j1 / j0, np.exp(-r), rtol=1e-6)

    def test_coherent_comb_shot_noise_intensity(self):
        """Coherent comb: Var I(t) = <I(t)> at every time."""
        st = MultimodeGaussianState.vacuum(3).displace([1.5, 1.0, 0.7])
        t = np.linspace(0, 200, 40)
        out = comb_timing_jitter(st, 0.057, [11, 13, 15], times=t)
        assert np.allclose(out["intensity_var"], out["intensity_mean"],
                           rtol=1e-8)
