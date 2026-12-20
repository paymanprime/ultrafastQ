"""Detectors, RABBITT confounders and systematics,
SFA-level streaking, XUV homodyne/parity, KRAKEN with resolution and noise."""

import numpy as np
import pytest
from scipy.stats import poisson

from ultrafastq.hhg_click_statistics import click_histogram, heralded_interorder_stats
from ultrafastq.measure import (
    ClickDetector,
    EMCCDCamera,
    PNRDetector,
    Spectrometer,
    XUVDetector,
    displaced_parity_reconstruction,
    filtered_mode_number,
    heralded_xuv_photon,
    ion_electron_state,
    kraken_invert,
    kraken_measurement,
    multiplexed_clicks,
    propagate_systematics,
    rabbitt_classical_contrast,
    rabbitt_contrast_discrimination,
    retrieve_from_spectrogram,
    sfa_streaking_spectrogram,
    xuv_homodyne_distribution,
)
from ultrafastq.nongaussian import SumOfGaussians, conditioned_cat_state
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState

PN = poisson.pmf(np.arange(30), 2.0)
HER = heralded_interorder_stats(r=0.6, herald_n=1, eta_a=1.0, eta_b=0.6)["p_conditional"][:40]


class TestDetectors:
    def test_multiplexed_clicks_reduce_to_library_and_degrade(self):
        ideal = multiplexed_clicks(PN, 8, ClickDetector(efficiency=0.5))
        assert np.allclose(ideal["pk"][:9], click_histogram(PN, 8, efficiency=0.5)["pk"], atol=1e-10)
        assert abs(ideal["q_binomial"]) < 1e-9
        q0 = multiplexed_clicks(HER, 8, ClickDetector(0.5))["q_binomial"]
        qd = multiplexed_clicks(HER, 8, ClickDetector(0.5, dark_count_prob=0.01))["q_binomial"]
        ng = multiplexed_clicks(HER, 8, ClickDetector(0.5, dark_count_prob=0.01, afterpulse_prob=0.05), afterpulse_mode="next_gate")
        ed = multiplexed_clicks(HER, 8, ClickDetector(0.5, dark_count_prob=0.01, afterpulse_prob=0.05), afterpulse_mode="effective_dark")
        assert q0 < qd < 0                            # dark counts erode the sub-binomial witness
        assert np.isclose(ng["q_binomial"], qd)       # afterpulses land in the next gate: gate-1 witness untouched
        assert ng["q_binomial_gate2"] > qd            # ... but contaminate gate 2
        assert qd < ed["q_binomial"] < 0              # integrated gates: afterpulses act as extra dark counts
        assert len(ng["pk"]) == 9 and len(ed["pk"]) == 9
        with pytest.raises(ValueError):
            multiplexed_clicks(HER, 8, ClickDetector(0.5), afterpulse_mode="nope")
        rec = ClickDetector(0.5, dead_gates=1).time_binned_clicks([PN, PN, PN], n_shots=400)
        assert rec["click_rate"][1] < rec["ideal_click_rate"][1]

    def test_multiplexed_clicks_of_long_photon_number_arrays(self):
        """The probability that m photons fire k of N detectors equals the inclusion-exclusion sum in exact rational
        arithmetic, and arrays of hundreds or thousands of photon numbers give a normalized, finite histogram: coherent
        light of 40 photons on 8 detectors stays binomial (Q_B = 0) whatever the length of the array."""
        from fractions import Fraction
        from math import comb

        N = 8
        for m in (1, 2, 7, 12, 25):
            fock = np.zeros(m + 1)
            fock[m] = 1.0
            exact = [float(Fraction(comb(N, k) * sum((-1) ** j * comb(k, j) * (k - j) ** m for j in range(k + 1)), N**m))
                     for k in range(N + 1)]
            assert np.allclose(multiplexed_clicks(fock, N, ClickDetector(efficiency=1.0))["pk"], exact, atol=1e-14)
        for n in (300, 343, 400, 2000):
            out = multiplexed_clicks(poisson.pmf(np.arange(n), 40.0), N, ClickDetector(efficiency=0.6))
            assert np.all(np.isfinite(out["pk"])) and np.isclose(out["pk"].sum(), 1.0, atol=1e-12)
            assert abs(out["q_binomial"]) < 1e-9 and np.isclose(out["mean_clicks"], N * (1 - np.exp(-0.6 * 40.0 / N)), rtol=1e-10)

    def test_effective_dark_counts_follow_the_detectors_own_click_probability(self):
        """With integrated gates a detector afterpulses if it clicked itself: p_dark,eff = p_dark + p_ap p_click, with
        p_click = 1 - (1 - p_dark) exp(-eta nbar / N) for coherent light, at low and at high flux; the probability of
        any click in the array, over N, is smaller at high flux."""
        N, eta, pd, pa = 8, 1.0, 0.01, 0.05
        for nbar in (0.5, 5.0, 40.0):
            det = ClickDetector(eta, dark_count_prob=pd, afterpulse_prob=pa)
            out = multiplexed_clicks(poisson.pmf(np.arange(300), nbar), N, det, afterpulse_mode="effective_dark")
            p_click = 1 - (1 - pd) * np.exp(-eta * nbar / N)
            assert np.isclose(out["effective_dark_count_prob"], pd + pa * p_click, rtol=1e-10)
            any_click = 1 - ((1 - pd) * np.exp(-eta * nbar / N)) ** N
            assert out["effective_dark_count_prob"] >= pd + pa * any_click / N - 1e-15
        assert out["effective_dark_count_prob"] > 1.5 * (pd + pa * any_click / N)          # 40 photons: 0.0597 against 0.0162

    def test_pnr_emccd_xuv_spectrometer(self):
        pnr = PNRDetector(0.9, 0.3)
        assert 0.05 < pnr.misassignment_probability(10) < 0.15
        assert np.isclose(pnr.measured_distribution(np.eye(11)[3]).sum(), 1.0)
        cam = EMCCDCamera(100.0, 3.0, 0.9)
        st = cam.statistics(PN)
        assert np.isclose(st["fano_output"], 2.0, atol=0.01) and 0.4 < st["effective_qe_shot_noise"] < 0.46
        assert cam.thresholded_click_probability(PN, 50.0) < 1 - poisson.pmf(0, 1.8)   # threshold loses events
        qe = XUVDetector("MCP").quantum_efficiency(np.array([20.0, 60.0, 150.0]))
        assert qe[1] > qe[0] and qe[1] > qe[2]
        # the values the model states: ~0.1 at 10 eV, ~0.5 around 30–100 eV
        q = XUVDetector("MCP").quantum_efficiency(np.array([10.0, 30.0, 60.0, 100.0]))
        assert abs(q[0] - 0.1) < 0.005 and np.all(q[1:] > 0.38) and abs(q[2] - 0.5) < 1e-12
        f = np.linspace(0, 10, 401)
        s = np.exp(-0.5 * ((f - 5) / 2) ** 2)
        out = Spectrometer(0.2, 5.0, 1.0).apply(f, s)
        assert np.sqrt(np.sum(out * (f - 5) ** 2) / out.sum()) < 1.0

    def test_filtered_mode_number(self):
        lam = 0.5 ** np.arange(1, 7)
        r_inf = filtered_mode_number(lam, 1.0, np.inf)
        assert np.isclose(r_inf["M_eff"], 1.0 / np.sum((lam / lam.sum()) ** 2), rtol=1e-6)
        Ms = [filtered_mode_number(lam, 1.0, fw)["M_eff"] for fw in (2.0, 1.0, 0.5, 0.25)]
        assert all(a > b for a, b in zip(Ms, Ms[1:])) and Ms[-1] > 1.0
        # R8: SVD of the filtered JSA (re-orthogonalized modes) versus the weights formula
        from ultrafastq.bsv_source import gaussian_jsa
        from ultrafastq.measure import filtered_mode_number_svd
        om = np.linspace(-3, 3, 41)
        F = gaussian_jsa(om, 1.0, gvm=0.8)(0.0)
        svd_inf = filtered_mode_number_svd(F, om, np.inf)
        assert np.isclose(svd_inf["M_eff"], svd_inf["M_unfiltered"]) and np.isclose(svd_inf["transmitted_fraction"], 1.0)
        svd1 = filtered_mode_number_svd(F, om, 1.0)
        old = filtered_mode_number(svd_inf["schmidt_weights_unfiltered"], 1.0, 1.0)
        assert 1.0 < svd1["M_eff"] < old["M_eff"] < svd_inf["M_unfiltered"]      # weights formula overestimates
        sep = np.outer(np.exp(-om**2 / 2), np.exp(-om**2 / 2))
        assert np.isclose(filtered_mode_number_svd(sep, om, 0.5)["M_eff"], 1.0, atol=1e-9)


class TestConfoundersAndSystematics:
    def test_rabbitt_factors_and_discrimination(self):
        w = 0.057
        assert np.isclose(rabbitt_classical_contrast(w, delay_jitter=5.0)["total_factor"], np.exp(-0.5 * (2 * w * 5.0) ** 2))
        assert np.isclose(rabbitt_classical_contrast(w, cep_jitter=0.3)["total_factor"], np.exp(-2 * 0.09))
        obs = {12: 0.6, 14: 0.9, 16: 0.55}
        d = rabbitt_contrast_discrimination(obs, obs, w)
        assert not d["classical_preferred"] and d["quantum_residual"] < 1e-12
        flat = {12: 0.8, 14: 0.8, 16: 0.8}
        assert rabbitt_contrast_discrimination(flat, {12: 1.0, 14: 0.5, 16: 1.0}, w)["classical_preferred"]

    def test_systematic_propagation(self):
        w = 0.057
        tr = streaking_trace(GaussianState.squeezed_vacuum(0.4).displaced(2.0), np.linspace(0, 2 * 2 * np.pi / w, 48), omega=w)
        tr["n_per_delay"] = np.full(48, 1000)
        out = propagate_systematics(tr, 0.02, 1e-4, n_samples=200)
        assert out["systematic_sigma"] > 0 and out["var_min_interval_95"][0] < out["var_min"] < out["var_min_interval_95"][1]
        assert out["vacuum_excluded_at_95"]


class TestXUVTomography:
    def test_sfa_streaking_blur_factor_and_a2_modulation(self):
        w = 0.057
        T = 2 * np.pi / w
        delays = np.linspace(0, T, 8)
        p = np.linspace(1.4, 3.0, 61)
        coh = GaussianState.vacuum().displaced(2.0)
        short = retrieve_from_spectrogram(sfa_streaking_spectrogram(coh, delays, p, omega=w, xuv_duration=2.0, n_samples=20))
        long_ = retrieve_from_spectrogram(sfa_streaking_spectrogram(coh, delays, p, omega=w, xuv_duration=20.0, n_samples=20))
        assert np.isclose(short["mean_p_amplitude"], 0.08 * np.sqrt(2) * 2.0, rtol=0.12)   # 8 delays, 20 samples
        assert np.isclose(long_["mean_p_amplitude"] / short["mean_p_amplitude"], np.exp(-0.5 * (w * 20.0) ** 2), rtol=0.12)
        assert 0.0 < short["modulation_depth"] < 0.1          # the classical blur of a short XUV pulse (see the next test)

    def test_sfa_width_modulation_is_the_classical_streaking_blur(self):
        """"""
        w = 0.057
        delays = np.linspace(0, 2 * np.pi / w, 16, endpoint=False)
        p = np.linspace(1.0, 3.2, 200)
        for alpha, dur in ((2.0, 4.0), (2.0, 8.0)):
            spec = sfa_streaking_spectrogram(GaussianState.vacuum().displaced(alpha), delays, p, omega=w, xuv_duration=dur,
                                             n_samples=40, rng=np.random.default_rng(0))
            r = retrieve_from_spectrogram(spec)
            blur = 0.5 * (0.08 * np.sqrt(2) * alpha) ** 2 * (np.exp(-(w * dur) ** 2) - np.exp(-2 * (w * dur) ** 2))
            wave = streaking_trace(GaussianState.vacuum().displaced(alpha), delays, omega=w, wavepacket=dict(tau_e=dur))
            A = np.column_stack([np.ones_like(delays), np.cos(2 * w * delays), np.sin(2 * w * delays)])
            wb = np.linalg.lstsq(A, wave["var_p_blur"], rcond=None)[0]
            assert np.isclose(np.hypot(wb[1], wb[2]), blur, rtol=1e-9)
            assert np.isclose(r["classical_modulation"], blur, rtol=0.05) and np.isclose(r["var_p_modulation"], blur, rtol=0.08)
            mid = 0.5 * (r["excess_quadrature_variance_min"] + r["excess_quadrature_variance_max"])   # unbiased by the
            assert abs(mid - 0.5) < 0.05                                                                # sampling noise
            assert r["excess_quadrature_variance_max"] - r["excess_quadrature_variance_min"] < 0.15
            assert r["quadrature_variance_max_plus_floor"] - r["quadrature_variance_min_plus_floor"] > 0.3

    def test_homodyne_parity_heralded(self):
        xg = np.linspace(-5, 5, 161)
        sq = SumOfGaussians.from_gaussian(np.zeros(2), 0.5 * np.diag([np.exp(-1.0), np.exp(1.0)]))
        assert np.isclose(xuv_homodyne_distribution(sq, xg)["variance"], 0.5 * np.exp(-1.0), rtol=1e-3)
        mm = xuv_homodyne_distribution(sq, xg, mode_overlap=0.8)["variance"]
        assert np.isclose(mm, 0.64 * 0.5 * np.exp(-1.0) + 0.36 * 0.5, rtol=1e-3)
        cat = conditioned_cat_state(1.0, 1.4)["state"]
        rec = displaced_parity_reconstruction(cat, np.linspace(0.5, 3.5, 9) + 0j, n_shots=3000, efficiency=0.7)
        assert rec["negativity_certified"] and np.all(np.abs(rec["W_reconstructed"] - rec["W_true"]) < 4 * rec["se"] + 1e-9)
        assert not displaced_parity_reconstruction(cat, np.linspace(0.5, 3.5, 9) + 0j, n_shots=3000, efficiency=0.5)["negativity_certified"]

    def test_displaced_parity_is_pi_times_w(self):
        """The displaced parity is pi W(x, p) in the library's quadratures: the vacuum's parity at the origin is +1 and
        a single photon's -1, so every shot gives the same outcome."""
        from ultrafastq.nongaussian import SumOfGaussians
        for st, sign in ((SumOfGaussians.vacuum(), 1.0), (SumOfGaussians.fock1(), -1.0)):
            r = displaced_parity_reconstruction(st, np.array([0j]), n_shots=1000, rng=np.random.default_rng(0))
            assert abs(r["W_true"][0] - sign / np.pi) < 1e-9
            assert r["W_reconstructed"][0] == sign / np.pi and r["se"][0] == 0.0
        assert heralded_xuv_photon(0.8)["negative_after_loss"] and not heralded_xuv_photon(0.5)["negative_after_loss"]

    def test_heralded_photon_quantities_describe_the_heralded_state(self):
        """"""
        for eta in (1.0, 0.8, 0.6, 0.5, 0.3):
            h = heralded_xuv_photon(eta)
            pn = h["p_n"]
            assert abs(h["wigner_origin_after_loss"] - np.sum(pn * (1 - 2 * eta) ** np.arange(pn.size)) / np.pi) < 1e-12
            assert h["negative_after_loss"] == (eta > 0.5)
            assert abs(h["ideal_fock_wigner_origin_after_loss"] - (1 - 2 * eta) / np.pi) < 1e-9
            assert np.isclose(h["homodyne"]["variance"], 0.5 + eta * h["mean_n"], rtol=1e-3)
            assert np.isclose(np.trapezoid(h["homodyne"]["distribution"], h["homodyne"]["x"]), 1.0)
            assert np.isclose(np.sum(h["p_n_after_loss"]), 1.0, atol=1e-9)
        h = heralded_xuv_photon(0.8)
        assert h["single_photon_fidelity"] < 0.8 and h["wigner_origin_after_loss"] > h["ideal_fock_wigner_origin_after_loss"]
        ideal = heralded_xuv_photon(0.7, herald_efficiency=1.0)          # a perfect herald leaves exactly |1>
        assert abs(ideal["wigner_origin_after_loss"] - ideal["ideal_fock_wigner_origin_after_loss"]) < 1e-12
        assert np.max(np.abs(ideal["homodyne"]["distribution"] - ideal["ideal_fock_homodyne"]["distribution"])) < 1e-6


class TestKraken:
    E = np.linspace(0.0, 1.0, 13)

    def _rho(self):
        psi1 = np.exp(-(self.E - 0.4) ** 2 / (2 * 0.1**2))
        psi2 = np.exp(-(self.E - 0.6) ** 2 / (2 * 0.1**2)) * np.exp(1j * 3 * self.E)
        return ion_electron_state(self.E, [psi1, psi2], [0.6, 0.4])

    def test_ion_electron_state(self):
        je = self._rho()
        assert np.allclose(je["ion_populations"], [0.6, 0.4]) and 0 < je["entanglement_entropy"] < np.log(2) + 1e-9
        assert np.isclose(je["linear_entropy"], 1 - np.real(np.trace(je["rho_electron"] @ je["rho_electron"])))

    def test_complete_noiseless_is_exact_and_incompleteness_bias(self):
        rho = self._rho()["rho_electron"]
        de = self.E[1] - self.E[0]
        delays = np.linspace(0, 40, 16)
        m = kraken_measurement(rho, self.E, [k * de for k in range(1, 13)], delays)
        m["rho_true"] = rho
        inv = kraken_invert(m, regularization=1e-5, mle_iterations=200, n_boot=3)
        assert inv["fidelity"] > 0.999 and np.isclose(inv["purity"], inv["true_purity"], atol=1e-3)
        m2 = kraken_measurement(rho, self.E, [de, 2 * de], delays)
        m2["rho_true"] = rho
        inv2 = kraken_invert(m2, regularization=1e-4, mle_iterations=200, n_boot=3)
        assert inv2["fidelity"] < 0.95 and inv2["purity"] < inv["purity"]
        m3 = kraken_measurement(rho, self.E, [k * de for k in range(1, 13)], delays, resolution_sigma=0.08, n_shots=3000,
                                rng=np.random.default_rng(1))
        m3["rho_true"] = rho
        inv3 = kraken_invert(m3, regularization=1e-4, mle_iterations=200, n_boot=4)
        assert 0.85 < inv3["fidelity"] < 1.0 and inv3["purity_se"] > 0

    def test_bootstrap_bias_of_the_purity(self):
        """"""
        rho = self._rho()["rho_electron"]
        de = self.E[1] - self.E[0]
        raw, corrected = [], []
        for seed in range(4):
            m = kraken_measurement(rho, self.E, [k * de for k in range(1, 13)], np.linspace(0, 40, 16), n_shots=5000,
                                   rng=np.random.default_rng(seed))
            m["rho_true"] = rho
            inv = kraken_invert(m, n_boot=10, rng=np.random.default_rng(100 + seed))
            assert inv["purity_bias"] < 0 and np.isclose(inv["purity_bias_corrected"], inv["purity"] - inv["purity_bias"])
            raw.append(inv["purity"] - inv["true_purity"])
            corrected.append(inv["purity_bias_corrected"] - inv["true_purity"])
        raw, corrected = np.array(raw), np.array(corrected)
        assert raw.mean() < -0.01 and abs(corrected.mean()) < 0.5 * abs(raw.mean())
        assert np.abs(corrected).mean() < np.abs(raw).mean()
