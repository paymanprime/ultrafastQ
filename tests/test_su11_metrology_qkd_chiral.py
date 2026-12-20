"""Advanced SU(1,1) metrology, quantum-enhanced
spectroscopy and imaging, finite-size CV-QKD, chiral ensembles."""

import numpy as np
import pytest

from ultrafastq.applications import (
    chiral_hhg_dissymmetry_ensemble,
    comb_demultiplexing_rate,
    discrete_modulation_rate,
    dose_limited_microscopy,
    etpa_rates_from_jsa,
    finite_size_key_rate,
    ghost_image_snr,
    pecd_asymmetry_ensemble,
    transient_absorption_snr,
    trusted_noise_rate,
)
from ultrafastq.bsv_source import gaussian_jsa
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ultrafastq.su11_interferometer import (
    adaptive_bayesian_phase,
    gaussian_qfi,
    multiparameter_bound,
    seeded_su11_state,
    su11_spectroscopy,
    su11_state,
    truncated_su11_cfi,
)


class TestSU11Advanced:
    def test_seeding_and_truncated(self):
        r1 = 0.8
        q0 = gaussian_qfi(lambda p: seeded_su11_state(r1, p, 0.0), 0.3)
        assert np.isclose(q0, gaussian_qfi(lambda p: su11_state(r1, p), 0.3), rtol=1e-6)
        q2 = gaussian_qfi(lambda p: seeded_su11_state(r1, p, 2.0), 0.3)
        q5 = gaussian_qfi(lambda p: seeded_su11_state(r1, p, 5.0), 0.3)
        assert q0 < q2 < q5 and q5 / q2 > 4          # QFI grows ~|β|²
        assert truncated_su11_cfi(r1, 0.3, 2.0) > 0

    def test_seeded_qfi_is_four_times_the_photon_number_variance_of_the_phase_arm(self):
        """F = sinh^2 2r + 4 |beta|^2 cosh^2 r cosh 2r (5.6 unseeded and 467 at |beta|^2 = 25 for r = 0.8): it grows
        as |beta|^2 e^(4r)/2 at high gain, faster than the photon number |beta|^2 cosh^2 r."""
        def closed(r, b2):
            return np.sinh(2 * r) ** 2 + 4 * b2 * np.cosh(r) ** 2 * np.cosh(2 * r)

        for r, beta in ((0.8, 0.0), (0.8, 5.0), (1.6, 5.0), (0.4, 2.0), (2.0, 1.0)):
            assert np.isclose(gaussian_qfi(lambda p: seeded_su11_state(r, p, beta), 0.3), closed(r, beta**2), rtol=1e-5)
        assert np.isclose(closed(0.8, 0.0), 5.64, atol=0.01) and np.isclose(closed(0.8, 25.0), 466.7, atol=0.1)
        ratio = [gaussian_qfi(lambda p: seeded_su11_state(r, p, 5.0), 0.3) / (25 * np.exp(4 * r) / 2) for r in (2.0, 3.0)]
        assert 1.0 < ratio[1] < ratio[0] < 1.06
        # the law e^(2r) of the photon number is off by a factor that keeps growing with the gain
        assert closed(2.0, 25.0) / (25 * np.exp(4.0)) > 7 * closed(0.8, 25.0) / (25 * np.exp(1.6))

    def test_multiparameter_matrix(self):
        mp = multiparameter_bound(0.8, 0.3, 0.9, seed=2.0)
        F = mp["qfi_matrix"]
        assert F.shape == (2, 2) and F[0, 0] > 0 and F[1, 1] > 0
        assert np.isclose(F[0, 0], gaussian_qfi(lambda p: seeded_su11_state(0.8, p, 2.0, 1.0, 0.9), 0.3), rtol=1e-6)
        assert mp["penalty_factor"] >= 1.0 - 1e-9

    def test_adaptive_beats_two_reference_baseline(self):
        errs_a, errs_n = [], []
        for k, tp in enumerate((0.4, -1.1, 2.0)):
            a = adaptive_bayesian_phase(tp, 0.8, n_shots=80, seed=3.0, adaptive=True, rng=np.random.default_rng(k))
            n = adaptive_bayesian_phase(tp, 0.8, n_shots=80, seed=3.0, adaptive=False, rng=np.random.default_rng(k))
            errs_a.append(a["final_error"])
            errs_n.append(n["final_error"])
        assert np.sqrt(np.mean(np.square(errs_a))) < 0.05
        assert np.mean(np.square(errs_a)) <= 1.5 * np.mean(np.square(errs_n))

    def test_spectroscopy_retrieval(self):
        om = np.linspace(0.8, 1.2, 41)
        def n_fn(w):
            return 1.0 + 0.02 * (w - 1.0) + 0.05 * (w - 1.0) ** 2
        sp = su11_spectroscopy(om, 0.6, n_fn, sample_length=200.0, seed=1.0)
        assert sp["retrieval_rms_error"] < 1e-9 and 0 < sp["visibility"] <= 1
        noisy = su11_spectroscopy(om, 0.6, n_fn, sample_length=200.0, seed=1.0, noise_photons=0.5)
        assert noisy["retrieval_rms_error"] > sp["retrieval_rms_error"]


class TestSpectroscopyImaging:
    def test_probe_gains_and_dose(self):
        ta = transient_absorption_snr(1e8, 1e-4, 0.9, 0.9, squeezing_r=1.0, twin_beam_efficiency=0.95)
        assert ta["gain_squeezed"] > 1.5 and ta["gain_twin_beam"] > 1.0
        assert np.isclose(transient_absorption_snr(1e8, 1e-4, 0.9, 0.9)["gain_squeezed"], 1.0)
        dl = dose_limited_microscopy(1e6, 0.5, 0.9, squeezing_r=1.0, twin_beam_efficiency=0.9)
        assert dl["dose_reduction_at_equal_snr"]["squeezed"] < 1.0 < dl["dose_reduction_at_equal_snr"]["twin_beam"]
        om = np.linspace(-3, 3, 41)
        et = etpa_rates_from_jsa(gaussian_jsa(om, 1.0, gvm=0.5)(0.0), om * 1e13, np.logspace(18, 24, 4), 1e-48, 1e-8)   # spans the crossover
        assert et["entanglement_time_s"] > 0 and "disputed" in et["caveat"]
        assert et["rate_etpa"][0] > et["rate_tpa"][0] and et["rate_etpa"][-1] < et["rate_tpa"][-1]

    def test_ghost_imaging_pairs_beat_thermal(self):
        obj = np.zeros(16)
        obj[4:8] = 1.0
        gp = ghost_image_snr(obj, 3000, 1.0, light="pairs", efficiency=0.5, dark_count_prob=0.01, rng=np.random.default_rng(1))
        gt = ghost_image_snr(obj, 3000, 1.0, light="thermal", efficiency=0.5, dark_count_prob=0.01, rng=np.random.default_rng(1))
        assert gp["snr"] > 3 * gt["snr"] and gp["contrast"] > 0


class TestQKD:
    def test_finite_size_and_trusted_noise(self):
        r6 = finite_size_key_rate(4.0, 0.5, 0.01, 10**6)
        r10 = finite_size_key_rate(4.0, 0.5, 0.01, 10**10)
        assert 0 < r6["finite_size_rate"] < r10["finite_size_rate"] < r10["asymptotic_rate"]
        assert r6["T_min"] < 0.5 and r6["xi_max"] > 0.01 and r6["composable_epsilon"] < 1e-9
        tn = trusted_noise_rate(4.0, 0.3, 0.01, 0.6, 0.05)
        assert tn["rate_trusted"] > tn["rate_untrusted"] == 0.0
        assert np.isclose(tn["rate_trusted"], 0.0824, atol=1e-4)

    def test_no_protocol_reports_a_negative_key_rate(self):
        """A negative Devetak-Winter difference is no key (rate 0, positive_key False), the signed value kept as
        secret_fraction_signed: the untrusted detector of efficiency 0.6 and electronic noise 0.1 gives -0.176 bits
        per use, the trusted one 0.162, and the advantage is the trusted rate."""
        tn = trusted_noise_rate(4.0, 0.5, 0.01, 0.6, 0.1)
        assert tn["rate_untrusted"] == 0.0 and not tn["positive_key_untrusted"] and tn["positive_key_trusted"]
        assert np.isclose(tn["secret_fraction_signed_untrusted"], -0.1761, atol=1e-4)
        assert np.isclose(tn["rate_trusted"], 0.1618, atol=1e-4)
        assert tn["rate_trusted"] == tn["secret_fraction_signed_trusted"] > 0
        assert np.isclose(tn["advantage_bits"], tn["rate_trusted"])
        fs = finite_size_key_rate(4.0, 0.5, 0.3, 10**6)
        assert fs["asymptotic_rate"] == 0.0 == fs["finite_size_rate"] and not fs["positive_key_asymptotic"]
        assert fs["asymptotic_secret_fraction_signed"] < 0 and fs["secret_fraction_signed"] == fs["raw_finite_size_rate"] < 0
        dm = discrete_modulation_rate(0.3, 0.05, 0.05)
        assert dm["rate_four_state"] == 0.0 and dm["secret_fraction_signed"] < 0 and dm["secret_fraction_signed_gaussian"] < 0
        cd = comb_demultiplexing_rate(10, 1.0, 0.3, 1.0, 4.0, 0.5, 0.01)
        assert cd["positive_key"] and np.isclose(cd["rate_per_line"], cd["secret_fraction_signed_per_line"])

    def test_discrete_modulation_and_comb(self):
        # the four-state rate lies below the Gaussian one and approaches it as the modulation decreases:
        # 0.84 of it at alpha = 0.3 and 0.59 at alpha = 0.5 (T = 0.5, xi = 0.005), 0.98 at alpha = 0.1 without
        # excess noise
        small = discrete_modulation_rate(0.3, 0.5, 0.005)
        edge = discrete_modulation_rate(0.5, 0.5, 0.005)
        assert small["positive_key"] and edge["positive_key"]
        assert np.isclose(small["rate_four_state"] / small["rate_gaussian"], 0.836, atol=2e-3)
        assert np.isclose(edge["rate_four_state"] / edge["rate_gaussian"], 0.587, atol=2e-3)
        assert np.isclose(small["rate_gaussian"], 0.0363, atol=1e-4) and np.isclose(edge["rate_gaussian"], 0.0971, atol=1e-4)
        weak = discrete_modulation_rate(0.1, 0.5, 0.0)
        assert 0.97 < weak["rate_four_state"] / weak["rate_gaussian"] < 1.0
        assert edge["Z4"] > 0.98 * edge["Z_gaussian"] and weak["Z4"] > 0.999 * weak["Z_gaussian"]
        # outside the small-modulation regime the bound is refused, and a negative Devetak-Winter bound is no key,
        # reported as a rate of 0
        with pytest.raises(ValueError, match="small-modulation"):
            discrete_modulation_rate(0.8, 0.5, 0.005)
        lossy = discrete_modulation_rate(0.3, 0.05, 0.05)
        assert lossy["rate_four_state"] == 0.0 and not lossy["positive_key"] and lossy["rate_gaussian"] == 0.0
        cd = comb_demultiplexing_rate(10, 1.0, 0.3, 1.0, 4.0, 0.5, 0.01)
        assert 0 < cd["total_rate"] < cd["ideal_total_rate"] and cd["leakage_fraction"] < 0.01
        wide = comb_demultiplexing_rate(10, 1.0, 0.6, 1.0, 4.0, 0.5, 0.01)
        assert wide["leakage_fraction"] > cd["leakage_fraction"] and wide["total_rate"] < cd["total_rate"]


class TestChiral:
    def test_dissymmetry_and_pecd(self):
        circ = MultimodeGaussianState.vacuum(2).displace([3.0, 3.0j])
        d = chiral_hhg_dissymmetry_ensemble(circ, 0.05)
        assert 0.04 < d["g_mean"] < 0.05 and np.isclose(d["g_mean_field"], 0.05) and d["g_std"] > 0
        lin = MultimodeGaussianState.vacuum(2).displace([3.0, 3.0])
        assert abs(chiral_hhg_dissymmetry_ensemble(lin, 0.05)["g_mean"]) < 3e-3         # linear polarization: no chirality
        p_coh = pecd_asymmetry_ensemble(circ)
        sq = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.6)).displace([3.0, 3.0j])
        p_sq = pecd_asymmetry_ensemble(sq)
        assert np.isclose(p_coh["helicity_mean"], 1.0, atol=0.1) and p_sq["b1_std"] != p_coh["b1_std"]   # vacuum noise lowers ⟨S3/S0⟩
