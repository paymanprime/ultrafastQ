"""Quantum streaking: identifiability, classical confounders, finite wavepacket / few-cycle dressing, and the g2 example.
"""

import numpy as np
import pytest

from ultrafastq.expdata import (
    calibration_reference,
    certify_against_calibration,
    certify_squeezing_with_confidence,
    classical_alternative_test,
    false_certification_rate,
    sample_streaking_counts,
)
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.quantum_streaking import (
    blur_factor,
    certification_limits,
    classical_noise_trace,
    g2_blind_spot_demo,
    second_moment_2omega,
    streaking_trace,
)
from ultrafastq.states import GaussianState

W = 0.057
AS = 0.0413                          # 1 attosecond in a.u.
TAU = np.linspace(0.0, 3 * 2 * np.pi / W, 240)
ALPHA = 10.0


def _sq(r=0.5, phi=0.2):
    return GaussianState.squeezed_vacuum(r, phi=phi).displaced(ALPHA)


def _coh():
    return GaussianState.vacuum().displaced(ALPHA)


class TestWavepacketModel:
    def test_impulsive_limit_unchanged(self):
        a = streaking_trace(_sq(), TAU, omega=W)
        b = streaking_trace(_sq(), TAU, omega=W, wavepacket=dict(tau_e=0.0))
        assert np.allclose(a["var_p"], b["var_p"]) and np.allclose(a["mean_p"], b["mean_p"])
        assert np.allclose(a["var_p_blur"], 0.0)

    def test_quantum_leakage_and_blur_closed_forms(self):
        """ANALYTIC: V_min,eff = V_X + (V_P − V_X)(1 − B^4)/2 and
        blur_min = 2|α|²(1 − B²)²/2."""
        r = 1.0
        for te_as in (50.0, 100.0, 200.0):
            te = te_as * AS
            tr = streaking_trace(GaussianState.squeezed_vacuum(r).displaced(ALPHA), TAU,
                                 omega=W, wavepacket=dict(tau_e=te))
            lim = certification_limits(r, W, ALPHA, te)
            k2 = tr["coupling"] ** 2
            assert np.isclose((tr["var_p_quantum"] / k2).min(), lim["v_min_quantum"][0], rtol=1e-6)
            assert np.isclose((tr["var_p_blur"] / k2).min(), lim["blur_at_minimum"][0], rtol=1e-6)
            assert np.isclose(tr["blur_factor"], blur_factor(W, te))

    def test_coherent_wavepacket_equals_classical_closed_form(self):
        """Two independent routes: Gauss–Hermite averaging of the Gaussian
        state vs the closed-form classical mixture with tau_e."""
        te = 3.0
        a = streaking_trace(_coh(), TAU, omega=W, wavepacket=dict(tau_e=te))
        b = classical_noise_trace(ALPHA, TAU, omega=W, tau_e=te)
        assert np.allclose(a["var_p"], b["var_p"], atol=1e-12)
        assert np.allclose(a["mean_p"], b["mean_p"], atol=1e-12)

    def test_certification_limits(self):
        lim = certification_limits(1.0, W, ALPHA, 0.0)
        t_cal, t_unc = lim["tau_e_max_calibrated"], lim["tau_e_max_uncalibrated"]
        assert 100 * AS < t_cal < 250 * AS
        assert t_unc < t_cal
        at_limit = certification_limits(1.0, W, ALPHA, t_cal)
        assert np.isclose(at_limit["v_min_quantum"][0], 0.5, atol=1e-6)
        # a dark dressing field has no blur: limits coincide
        lim0 = certification_limits(1.0, W, 1e-6, 0.0)
        assert np.isclose(lim0["tau_e_max_uncalibrated"], lim0["tau_e_max_calibrated"], rtol=2e-3)
        # the anti-squeezing leakage grows with e^{2r}: WEAKER squeezing
        # tolerates a LONGER wavepacket, and there is an optimal r
        assert certification_limits(0.3, W, ALPHA)["tau_e_max_calibrated"] > t_cal
        te = 120 * AS
        B = blur_factor(W, te)
        lim = certification_limits(0.5, W, ALPHA, te)
        r_opt = float(lim["r_optimal"][0])
        assert np.isclose(r_opt, 0.25 * np.log((1 + B**4) / (1 - B**4)))
        rs = np.linspace(0.05, 2.0, 400)
        vmins = np.array([certification_limits(rr, W, ALPHA, te)["v_min_quantum"][0] for rr in rs])
        assert abs(rs[np.argmin(vmins)] - r_opt) < 0.01
        assert np.isclose(vmins.min(), float(lim["v_min_optimal"][0]), rtol=1e-3)
        assert float(lim["v_min_optimal"][0]) < 0.5

    def test_uncalibrated_limits_follow_the_alignment_of_the_squeezing(self):
        """Without a calibration the blur of the bright mean field adds to the trace's minimum by an amount that the
        angle between the squeezed quadrature and the coherent amplitude sets: the minimum of the streaking trace over
        the delay against the closed form, for amplitude-squeezed, phase-squeezed and intermediate alignments, and
        the phase-squeezed limit, which is several times shorter than the amplitude-squeezed one."""
        delays = np.linspace(0.0, 2 * np.pi / W, 1441)
        for r in (0.3, 1.0):
            for chi in (0.0, np.pi / 4, np.pi / 2, 2.0):
                state = GaussianState.squeezed_vacuum(r, chi).displaced(ALPHA)
                for te_as in (10.0, 60.0, 95.0):
                    te = te_as * AS
                    tr = streaking_trace(state, delays, omega=W, sigma0_sq=0.01, wavepacket=dict(tau_e=te))
                    v_min = second_moment_2omega(tr)["var_min"]          # the minimum of the 2ω fit of the trace
                    lim = certification_limits(r, W, ALPHA, te, calibrated=False, squeezing_angle=chi)
                    assert np.isclose(lim["v_min_effective"][0], v_min, rtol=1e-6), (r, chi, te_as)
                    sampled = float(((tr["var_p"] - 0.01) / tr["coupling"] ** 2).min())
                    assert abs(sampled / v_min - 1.0) < 1e-3                         # the delay grid samples near it
                    assert bool(lim["certifiable"][0]) == (v_min < 0.5)
                    cal = certification_limits(r, W, ALPHA, te, squeezing_angle=chi)     # a calibration removes the blur
                    assert abs((tr["var_p_quantum"] / tr["coupling"] ** 2).min() / cal["v_min_effective"][0] - 1.0) < 1e-3
        amp = certification_limits(0.3, W, ALPHA, 0.0, calibrated=False)
        phase = certification_limits(0.3, W, ALPHA, 0.0, calibrated=False, squeezing_angle=np.pi / 2)
        au_as = 24.188843                                                 # attoseconds per atomic unit of time
        assert amp["squeezing_angle"] == 0.0 and abs(amp["tau_e_max_uncalibrated"] * au_as - 90.5) < 0.1
        assert abs(phase["tau_e_max_uncalibrated"] * au_as - 14.2) < 0.1
        assert phase["tau_e_max_calibrated"] == amp["tau_e_max_calibrated"]
        # phase-squeezed light at 60 as: the minimum of the trace lies above the vacuum
        at_60 = certification_limits(0.3, W, ALPHA, 60 * AS, calibrated=False, squeezing_angle=np.pi / 2)
        assert not bool(at_60["certifiable"][0]) and at_60["v_min_effective"][0] > 0.9

    def test_chirp_changes_variance_not_mean(self):
        te = 60 * AS
        a = streaking_trace(_sq(), TAU, omega=W, wavepacket=dict(tau_e=te))
        b = streaking_trace(_sq(), TAU, omega=W, wavepacket=dict(tau_e=te, chirp=0.05))
        assert np.allclose(a["mean_p"], b["mean_p"], atol=1e-12)
        assert not np.allclose(a["var_p"], b["var_p"])

    def test_few_cycle_multimode_reduces_contrast(self):
        """Distinct carrier frequencies dephase the 2ω minima across the
        bandwidth: the composite minimum rises above the degenerate one."""
        r = 0.8
        modes = [GaussianState.squeezed_vacuum(r) for _ in range(3)]
        st = MultimodeGaussianState.from_single_modes(modes)
        deg = streaking_trace(st, TAU, omega=W)
        fc = streaking_trace(st, TAU, omega=W, mode_frequencies=W * np.array([0.85, 1.0, 1.15]))
        k2 = deg["coupling"] ** 2
        vdeg = (deg["var_p"] - deg["sigma0_sq"]) / k2
        vfc = (fc["var_p"] - fc["sigma0_sq"]) / k2
        assert np.isclose(vdeg.min(), 0.5 * np.exp(-2 * r), rtol=1e-6)
        assert np.isclose(vfc.min(), vdeg.min(), rtol=1e-6)     # aligned at tau = 0
        late = TAU > 1.5 * 2 * np.pi / W                          # dephased later cycles
        assert vfc[late].min() > vdeg[late].min() + 0.05
        assert np.sum(vfc < 0.5) < np.sum(vdeg < 0.5)            # smaller certifiable window
        same = streaking_trace(st, TAU, omega=W, mode_frequencies=np.full(3, W))
        assert np.allclose(same["var_p"], deg["var_p"])


class TestClassicalConfounders:
    @pytest.mark.parametrize("kw", [dict(amplitude_noise=0.1), dict(phase_noise=0.3),
                                    dict(delay_jitter=6.0), dict(tau_e=5.0),
                                    dict(amplitude_noise=0.2, phase_noise=0.1, delay_jitter=2.0)])
    def test_classical_minimum_never_below_vacuum(self, kw):
        cl = classical_noise_trace(ALPHA, TAU, omega=W, **kw)
        assert cl["classical_bracket"].min() >= -1e-12
        assert cl["var_min_apparent"] >= 0.5 - 1e-12
        assert second_moment_2omega(cl)["var_min"] >= 0.5 - 1e-9
        assert cl["var_field_units"].max() > 0.5          # modulated above vacuum

    def test_amplitude_noise_alone_touches_vacuum(self):
        cl = classical_noise_trace(ALPHA, TAU, omega=W, amplitude_noise=0.1)
        assert np.isclose(cl["var_min_apparent"], 0.5, atol=1e-4)

    def test_phase_convention_of_streaking_trace(self):
        """"""
        from ultrafastq.quantum_streaking import first_moment_displacement
        phi = 0.786
        quiet = classical_noise_trace(2.0, TAU, omega=W, phi=phi)
        coh = streaking_trace(GaussianState.vacuum().displaced(2.0 * np.exp(1j * phi)), TAU, omega=W)
        assert np.max(np.abs(quiet["mean_p"] - coh["mean_p"])) < 1e-12
        assert np.max(np.abs(quiet["var_p"] - coh["var_p"])) < 1e-15
        noisy = classical_noise_trace(2.0, TAU, omega=W, phi=phi, amplitude_noise=0.05, phase_noise=0.1, delay_jitter=5.0)
        assert abs(first_moment_displacement(noisy)["coherent_phase"] - phi) < 1e-9
        assert abs(first_moment_displacement(quiet)["alpha_abs"] - 2.0) < 1e-9


class TestCalibratedCertification:
    rng = np.random.default_rng(7)
    te = 100 * AS

    def _runs(self, n_e=2000, state=None):
        state = _sq() if state is None else state
        tr_sq = sample_streaking_counts(streaking_trace(state, TAU[:96], omega=W,
                                                        wavepacket=dict(tau_e=self.te)), n_e, self.rng)
        tr_c = sample_streaking_counts(streaking_trace(_coh(), TAU[:96], omega=W,
                                                       wavepacket=dict(tau_e=self.te)), n_e, self.rng)
        return tr_sq, tr_c

    def test_vacuum_level_identified_from_calibration(self):
        """kappa² and B² are identified from the coherent run alone."""
        _, tr_c = self._runs()
        cal = calibration_reference(tr_c)
        assert cal["blur_detected"]
        assert np.isclose(cal["blur_factor_sq"], np.exp(-(W * self.te) ** 2), rtol=0.01)
        assert np.isclose(cal["kappa_sq_est"], 0.08**2, rtol=0.1)
        assert cal["se_vacuum_level"] > 0

    def test_certified_with_calibration_masked_without(self):
        tr_sq, tr_c = self._runs()
        cal = calibration_reference(tr_c)
        out = certify_against_calibration(tr_sq, cal)
        naive = certify_squeezing_with_confidence(tr_sq)      # ignores the blur
        assert out["certified"] and not naive["certified"]
        B4 = np.exp(-2 * (W * self.te) ** 2)
        expected = (0.5 * np.exp(-1) + 0.5 * (0.5 * np.exp(1) - 0.5 * np.exp(-1)) * (1 - B4)) / 0.5
        assert abs(out["v_min_over_vacuum"] - expected) < 3 * out["se_v_min_over_vacuum"] + 0.02
        assert "cancel" in out["identifiability"]

    def test_impulsive_calibrated_matches_vacuum_units(self):
        rng = np.random.default_rng(3)
        tr_sq = sample_streaking_counts(streaking_trace(_sq(), TAU[:96], omega=W), 3000, rng)
        tr_c = sample_streaking_counts(streaking_trace(_coh(), TAU[:96], omega=W), 3000, rng)
        cal = calibration_reference(tr_c)
        out = certify_against_calibration(tr_sq, cal)
        vac = certify_squeezing_with_confidence(tr_sq)
        assert not cal["blur_detected"]
        assert np.isclose(out["v_min_over_vacuum"], vac["var_min"] / 0.5, atol=0.03)

    def test_classical_alternative_test(self):
        tr_sq, tr_c = self._runs(n_e=800)
        cal = calibration_reference(tr_c)
        lr = classical_alternative_test(tr_sq, cal, n_boot=60, rng=self.rng)
        assert lr["rejects_classical"] and lr["delta_chi2"] > 20
        cl = classical_noise_trace(ALPHA, TAU[:96], omega=W, amplitude_noise=0.05, tau_e=self.te)
        rng = np.random.default_rng(11)
        ps, certs = [], []
        for _ in range(6):
            cal_i = calibration_reference(sample_streaking_counts(
                streaking_trace(_coh(), TAU[:96], omega=W, wavepacket=dict(tau_e=self.te)), 800, rng))
            tr_cl = sample_streaking_counts(cl, 800, rng)
            lr_cl = classical_alternative_test(tr_cl, cal_i, n_boot=60, rng=rng)
            ps.append(lr_cl["p_value_bootstrap"])
            certs.append(certify_against_calibration(tr_cl, cal_i)["certified"])
        # 5 %-level tests on six draws of the classical null: the p-values
        # are not concentrated near zero and at most one false positive
        assert np.median(ps) > 0.05 and sum(p < 0.05 for p in ps) <= 1
        assert sum(certs) <= 1

    def test_false_certification_rate_under_classical_null(self):
        cl = classical_noise_trace(ALPHA, TAU[:48], omega=W, amplitude_noise=0.05, tau_e=self.te)
        cal_exact = streaking_trace(_coh(), TAU[:48], omega=W, wavepacket=dict(tau_e=self.te))
        fc = false_certification_rate(cl, cal_exact, electrons_per_delay=300, n_runs=120, rng=self.rng)
        assert fc["rate"] <= fc["nominal"] + 3 * max(fc["se"], 0.02)


class TestCalibratedSize:
    """"""

    def test_certification_has_its_nominal_false_certification_rate(self):
        from ultrafastq.expdata.calibration import vertex_critical_value
        # whole periods: Var c2 = Var s2 = 2 Var c0, no correlation; the normal quantile would be 1.645
        assert abs(vertex_critical_value(np.diag([1.0, 2.0, 2.0]), 0.95) - 1.91) < 0.05
        tau = np.linspace(0.0, 4 * 2 * np.pi / W, 96)
        null = streaking_trace(_coh(), tau, omega=W)
        fc = false_certification_rate(null, null, 300, n_runs=800, confidence=0.95, rng=np.random.default_rng(3))
        se = np.sqrt(0.05 * 0.95 / 800)
        assert fc["rate"] <= 0.05 + 2 * se                         # 0.051; the normal quantile gave 0.071 here
        assert np.mean(fc["z_values"] > 1.645) > 0.05 + 2 * se      # the statistic itself is not normal at the vertex
        out = certify_against_calibration(sample_streaking_counts(null, 300, np.random.default_rng(4)),
                                          calibration_reference(sample_streaking_counts(null, 300, np.random.default_rng(5))))
        assert out["critical"] == "vertex" and out["z_critical"] > out["z_critical_normal"]
        assert (out["db_lower_bound"] > 0) == out["certified"]

    def test_classical_alternative_resamples_at_the_vertex(self):
        tau = np.linspace(0.0, 6 * 2 * np.pi / W, 120)
        co = streaking_trace(_coh(), tau, omega=W)
        rng = np.random.default_rng(3)
        cal = calibration_reference(sample_streaking_counts(co, 300, rng))
        tr = sample_streaking_counts(co, 300, rng)
        v = classical_alternative_test(tr, cal, n_boot=100, rng=np.random.default_rng(1))
        f = classical_alternative_test(tr, cal, n_boot=100, rng=np.random.default_rng(1), null="fitted")
        assert v["null"] == "vertex" and v["delta_chi2"] == f["delta_chi2"] > 0
        # the fitted H0 point lies on the cone's surface, where the null distribution is smaller: over-sized p-values
        assert np.mean(v["bootstrap_deltas"]) > 1.5 * np.mean(f["bootstrap_deltas"])
        assert v["p_value_bootstrap"] > f["p_value_bootstrap"]
        with pytest.raises(ValueError):
            classical_alternative_test(tr, cal, n_boot=10, null="somewhere")


class TestG2Example:
    def test_constructed_example_wording_and_numbers(self):
        out = g2_blind_spot_demo()
        assert "constructed" in g2_blind_spot_demo.__doc__.lower()
        assert "not a general failure" in g2_blind_spot_demo.__doc__
        assert abs(out["g2_bsv"] - 2.0) < 0.05 if "g2_bsv" in out else True


def test_couplings_are_taken_without_mode_frequencies():
    """The coupling of each mode sets its weight in the streaked quadrature whether or not carrier frequencies are
    given: a mode of coupling zero drops out, leaving the single-mode trace of the other; a wrong length is refused."""
    a, b = GaussianState.squeezed_vacuum(0.7, phi=0.3).displaced(1.5), GaussianState.squeezed_vacuum(1.1, phi=1.0)
    two = MultimodeGaussianState.from_single_modes([a, b])
    only_a = streaking_trace(two, TAU[:60], omega=W, couplings=[0.08, 0.0])
    single = streaking_trace(a, TAU[:60], omega=W)
    assert np.allclose(only_a["var_p"], single["var_p"], rtol=1e-12) and np.allclose(only_a["mean_p"], single["mean_p"], rtol=1e-12)
    assert np.allclose(only_a["mode_weights"], [1.0, 0.0])
    default = streaking_trace(two, TAU[:60], omega=W)
    assert not np.allclose(only_a["var_p"], default["var_p"], rtol=1e-3)
    with_freqs = streaking_trace(two, TAU[:60], omega=W, couplings=[0.08, 0.0], mode_frequencies=[W, W])
    assert np.array_equal(with_freqs["var_p"], only_a["var_p"])
    for bad in ([0.08], [0.08, 0.0, 0.0]):
        with pytest.raises(ValueError, match="couplings must have one entry per mode"):
            streaking_trace(two, TAU[:60], omega=W, couplings=bad)
    with pytest.raises(ValueError, match="mode_frequencies must have one entry per mode"):
        streaking_trace(two, TAU[:60], omega=W, mode_frequencies=[W])


class TestMomentumLaw:
    """The momentum law of a trace: Gaussian without a wavepacket, the mixture over release times with one, the mixture
    over shots for a classical phase spread; the spectrogram and the sampler follow it."""

    te = 300.0 / 24.188843                       # a 300-as wavepacket
    delays = np.array([0.25 * 2 * np.pi / W, 0.0])       # the mean field crosses zero; an extremum of the mean
    pg = np.linspace(-0.4, 4.4, 2401)

    @staticmethod
    def _moments(p, w=None):
        w = np.full(p.size, 1.0 / p.size) if w is None else w / w.sum()
        m = float(w @ p)
        v = float(w @ (p - m) ** 2)
        return m, v, float(w @ (p - m) ** 4) / v**2

    def test_the_spectrogram_with_a_wavepacket_is_the_mixture_over_release_times(self):
        """A bright coherent field and a wavepacket of a third of the half-period: the density is normalized, has the
        trace's mean and variance, is flat-topped where the mean field crosses zero (kurtosis 2) and heavy-tailed at
        the extremum (6.5), and matches electrons drawn here release time by release time; the Gaussian of the same
        mean and variance does not."""
        tr = streaking_trace(_coh(), self.delays, omega=W, sigma0_sq=0.01, wavepacket=dict(tau_e=self.te), p_grid=self.pg)
        assert tr["momentum_law"] == "release_time_mixture"
        rng = np.random.default_rng(1)
        for k, kurtosis in ((0, 2.00), (1, 6.50)):
            P = tr["spectrogram"][k]
            dp = self.pg[1] - self.pg[0]
            m, v, kurt = self._moments(self.pg, P * dp)
            assert abs(np.sum(P) * dp - 1) < 1e-6 and abs(m - tr["mean_p"][k]) < 1e-6 and abs(v / tr["var_p"][k] - 1) < 1e-5
            assert abs(kurt - kurtosis) < 0.02
            t = rng.normal(0.0, self.te, 400_000)                  # the release times, then the coherent state's Gaussian
            p = rng.normal(2.0 - 0.08 * np.sqrt(2) * ALPHA * np.cos(W * (self.delays[k] + t)), np.sqrt(0.01 + 0.08**2 / 2))
            h, e = np.histogram(p, bins=240, range=(self.pg[0], self.pg[-1]), density=True)
            c = 0.5 * (e[1:] + e[:-1])
            gauss = np.exp(-(c - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
            assert np.sum(np.abs(h - np.interp(c, self.pg, P))) * (e[1] - e[0]) < 0.03
            assert np.sum(np.abs(h - gauss)) * (e[1] - e[0]) > 0.15

    def test_without_a_wavepacket_the_spectrogram_is_the_gaussian_of_the_moments(self):
        tr = streaking_trace(_sq(), self.delays, omega=W, sigma0_sq=0.01, p_grid=self.pg)
        assert tr["momentum_law"] == "gaussian"
        for k in range(2):
            m, v = tr["mean_p"][k], tr["var_p"][k]
            assert np.allclose(tr["spectrogram"][k], np.exp(-(self.pg - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v), atol=1e-13)

    def test_the_sampler_draws_the_mixture_and_flags_the_fourth_moment(self):
        """Electrons sampled from a wavepacket trace have the mixture's moments, kurtosis included, and the sampled
        trace asks for fourth-moment standard errors; an impulsive trace is sampled from its Gaussian, draw for draw."""
        tr = streaking_trace(_coh(), self.delays, omega=W, sigma0_sq=0.01, wavepacket=dict(tau_e=self.te))
        emp = sample_streaking_counts(tr, 200_000, np.random.default_rng(2))
        assert emp["variance_se"] == "fourth_moment"
        assert np.allclose(emp["mean_p"], tr["mean_p"], atol=5e-3) and np.allclose(emp["var_p"], tr["var_p"], rtol=0.02)
        kurt = emp["mu4_p"] / emp["var_p"] ** 2
        assert abs(kurt[0] - 2.00) < 0.03 and abs(kurt[1] - 6.50) < 0.25
        # the sample variance of such electrons is not chi-square: its spread follows the fourth moment
        n = 300
        reps = np.array([sample_streaking_counts(tr, n, np.random.default_rng(100 + i))["var_p"] for i in range(400)])
        ratio = reps.var(axis=0) / (2 * tr["var_p"] ** 2 / (n - 1))
        assert abs(ratio[0] - 0.5) < 0.12 and ratio[1] > 2.0          # (kurtosis - 1)/2: 0.50 and 2.75
        imp = streaking_trace(_sq(), TAU[:8], omega=W)
        a = sample_streaking_counts(imp, 50, np.random.default_rng(3))
        rng = np.random.default_rng(3)
        direct = [rng.normal(m, np.sqrt(v), 50) for m, v in zip(imp["mean_p"], imp["var_p"])]
        assert "variance_se" not in a and np.array_equal(a["mean_p"], [x.mean() for x in direct])

    def test_a_classical_phase_spread_is_sampled_as_a_mixture(self):
        """Amplitude noise alone leaves the momentum Gaussian; a phase spread (phase noise, delay jitter, release
        times) makes a mixture, whose sampled moments are the closed forms of classical_noise_trace."""
        amp_only = classical_noise_trace(ALPHA, self.delays, omega=W, sigma0_sq=0.01, amplitude_noise=0.2)
        assert amp_only["momentum_law"] == "gaussian"
        cl = classical_noise_trace(ALPHA, self.delays, omega=W, sigma0_sq=0.01, amplitude_noise=0.05, phase_noise=0.3,
                                   delay_jitter=2.0, tau_e=self.te)
        assert cl["momentum_law"] == "classical_mixture"
        assert np.isclose(cl["phase_spread"], np.sqrt(0.3**2 + W**2 * (2.0**2 + self.te**2)))
        emp = sample_streaking_counts(cl, 400_000, np.random.default_rng(4))
        assert emp["variance_se"] == "fourth_moment"
        assert np.allclose(emp["mean_p"], cl["mean_p"], atol=4e-3) and np.allclose(emp["var_p"], cl["var_p"], rtol=0.01)
        kurt = emp["mu4_p"] / emp["var_p"] ** 2
        assert kurt[0] < 2.6 and kurt[1] > 3.5                          # flat-topped at the zero crossing, heavy at the extremum
        # release times alone: the classical mixture and the wavepacket trace of the coherent state are one law
        wp = sample_streaking_counts(streaking_trace(_coh(), self.delays, omega=W, sigma0_sq=0.01, wavepacket=dict(tau_e=self.te)),
                                     400_000, np.random.default_rng(5))
        only_te = sample_streaking_counts(classical_noise_trace(ALPHA, self.delays, omega=W, sigma0_sq=0.01, tau_e=self.te),
                                          400_000, np.random.default_rng(6))
        assert np.allclose(wp["var_p"], only_te["var_p"], rtol=0.01)
        assert np.allclose(wp["mu4_p"] / wp["var_p"] ** 2, only_te["mu4_p"] / only_te["var_p"] ** 2, rtol=0.03)

