"""Anchors for bsv_source.

Schmidt: analytic geometric law lambda_n = (1-mu)mu^n matches raw SVD
of the double-Gaussian JSA; K = (a+b)/(2 sqrt(ab)); gain narrowing
m_eff: K at low gain -> 1 at high gain. Bogoliubov: <n_k> = sinh^2 r_k
exact for both kinds; twin pairs are pure TMSV with E_N = 2r/ln2 and
overall purity 1. g2 conventions (THE TRAP): degenerate single mode
g2 = 3 + 1/n (anchor i); two equal bright degenerate modes
g2 = 2, M = 2 (anchor ii); twin-beam arm g2 = 2 EXACTLY single mode,
g2 = 1 + 1/M with M = 1/(g2-1). Kern 2026: mean 27.2 fs, std 5.5 fs,
pi phase ambiguity (E -> -E invariance). Photon number: r0 = 15 ->
10^12-10^13 per pulse (anchor iv).
"""

import numpy as np
import pytest

from ultrafastq.bsv_source import (
    bogoliubov_evolve,
    g2_and_modenumber,
    kern2026_preset,
    photons_per_pulse,
    schmidt_spectrum,
    single_shot_ensemble,
    single_shot_pulse,
)


class TestSchmidtSpectrum:
    def test_geometric_law_matches_raw_svd(self):
        spec = schmidt_spectrum(gain=0.05, pump_sigma=1.0,
                                phasematch_sigma=0.25)
        w = np.linspace(-5, 5, 600)
        Ws, Wi = np.meshgrid(w, w, indexing="ij")
        a, b = 1.0 / 4, 1.0 / (4 * 0.25**2)
        jsa = np.exp(-a * (Ws + Wi) ** 2 - b * (Ws - Wi) ** 2)
        s = np.linalg.svd(jsa, compute_uv=False)
        lam = s**2 / np.sum(s**2)
        assert np.allclose(spec["lambdas"][:6], lam[:6], atol=1e-5)
        K_svd = 1.0 / np.sum(lam**2)
        assert np.isclose(spec["schmidt_K"], K_svd, rtol=1e-4)
        assert np.isclose(spec["schmidt_K"], (a + b) / (2 * np.sqrt(a * b)),
                          rtol=1e-12)

    def test_gain_narrowing(self):
        Ks = [schmidt_spectrum(G, 1.0, 0.25)["m_eff"]
              for G in (0.05, 2.0, 6.0, 12.0)]
        assert np.isclose(Ks[0], schmidt_spectrum(0.05, 1.0, 0.25)
                          ["schmidt_K"], rtol=1e-3)   # low gain -> K
        assert Ks[0] > Ks[1] > Ks[2] > Ks[3]
        assert np.isclose(Ks[3], 1.0, atol=1e-3)      # high gain -> 1


class TestSchmidtTruncation:
    def test_truncated_weight_is_reported_and_warned(self):
        """K = 25 with the default 40 modes: 4 % of the Schmidt weight is left out, the low-gain participation number
        of the kept modes is 23.05, not 25.01, and the function says so; with enough modes it is silent and the two
        agree."""
        import warnings
        with pytest.warns(RuntimeWarning, match="n_modes = 58"):
            sp = schmidt_spectrum(1e-3, 1.0, 0.02)
        assert np.isclose(sp["truncated_weight"], sp["mu"] ** 40, rtol=1e-12) and sp["truncated_weight"] > 0.04
        assert np.isclose(sp["schmidt_K"], 25.01, rtol=1e-6) and sp["m_eff"] < 23.1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            full = schmidt_spectrum(1e-3, 1.0, 0.02, n_modes=400)
            default = schmidt_spectrum(1e-3, 1.0, 0.25)
            one = schmidt_spectrum(1.0, 1.0, 0.25, n_modes=1)     # the single-mode source: no warning
        assert np.isclose(one["truncated_weight"], one["mu"], rtol=1e-12) and len(one["lambdas"]) == 1
        assert np.isclose(full["m_eff"], full["schmidt_K"], rtol=1e-5) and full["truncated_weight"] < 1e-12
        assert np.isclose(default["m_eff"], default["schmidt_K"], rtol=1e-5) and default["truncated_weight"] < 1e-15

    def test_fits_report_the_truncated_weight_of_their_solution(self):
        import warnings

        from ultrafastq.bsv_source.source import fit_source_to_g2
        with warnings.catch_warnings():
            warnings.simplefilter("error")                      # the bracket's ends are truncated; the solution is not
            fit = fit_source_to_g2(2.97, 10.0)
        assert fit["truncated_weight"] < 1e-8 and np.isclose(fit["schmidt_K"], 3.65, atol=0.01)


class TestBogoliubov:
    r_k = np.array([1.2, 0.8, 0.4])

    def test_mean_photons_sinh2_exact(self):
        for kind in ("twin_beam", "degenerate"):
            st = bogoliubov_evolve(self.r_k, kind)
            per_gen = np.sinh(self.r_k) ** 2
            expect = (np.repeat(per_gen, 2) if kind == "twin_beam"
                      else per_gen)
            assert np.allclose(st.mean_photon_numbers(), expect,
                               rtol=1e-10)

    def test_pure_tmsv_pairs(self):
        st = bogoliubov_evolve(self.r_k, "twin_beam")
        assert np.isclose(st.purity, 1.0, atol=1e-10)
        assert np.isclose(st.log_negativity([0]),
                          2 * self.r_k[0] / np.log(2), rtol=1e-10)


class TestG2Conventions:
    def test_degenerate_anchors(self):
        one = g2_and_modenumber(np.array([100.0]), "degenerate")
        assert np.isclose(one["g2"], 3.0 + 1.0 / 100.0, rtol=1e-12)
        two = g2_and_modenumber(np.array([1e7, 1e7]), "degenerate")
        assert np.isclose(two["g2"], 2.0, atol=1e-6)   # anchor (ii)
        assert np.isclose(two["m_eff"], 2.0, rtol=1e-12)
        assert np.isclose(two["m_from_g2"], 2.0, rtol=1e-6)

    def test_twin_beam_anchors(self):
        one = g2_and_modenumber(np.array([5.0]), "twin_beam")
        assert one["g2"] == 2.0                        # thermal, exact
        three = g2_and_modenumber(np.array([2.0, 2.0, 2.0]),
                                  "twin_beam")
        assert np.isclose(three["g2"], 1.0 + 1.0 / 3.0, rtol=1e-12)
        assert np.isclose(three["m_from_g2"], 3.0, rtol=1e-12)

    def test_vacuum_has_no_statistics(self):
        """All occupations zero (the limit of zero squeezing): nan, without a warning or an exception."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for conv in ("degenerate", "twin_beam"):
                out = g2_and_modenumber(np.zeros(3), conv)
                assert np.isnan(out["g2"]) and np.isnan(out["m_eff"]) and np.isnan(out["m_from_g2"])
                assert out["n_total"] == 0.0
        with pytest.raises(ValueError):
            g2_and_modenumber(np.zeros(3), "thermal")

    def test_m_from_g2_is_the_exact_inversion(self):
        """At a few photons the shot term matters: the exact inversion returns the participation number, the
        bright-limit 2 / (g2 - 1) does not."""
        n_k = np.array([0.6, 0.3, 0.1])
        out = g2_and_modenumber(n_k, "degenerate")
        m = n_k.sum() ** 2 / np.sum(n_k**2)
        assert np.isclose(out["m_from_g2"], m, rtol=1e-12) and np.isclose(out["m_eff"], m, rtol=1e-12)
        assert 2.0 / (out["g2"] - 1.0) < 0.7 * m

    def test_convention_gap_factor_two(self):
        """The trap: same mode occupations, different beam structure ->
        different M-from-g2 by the factor of two."""
        n_k = np.array([4.0, 4.0])
        deg = g2_and_modenumber(n_k * 1e6, "degenerate")
        twin = g2_and_modenumber(n_k * 1e6, "twin_beam")
        assert np.isclose(deg["g2"] - 1.0, 2.0 * (twin["g2"] - 1.0),
                          rtol=1e-5)


class TestSingleShot:
    def test_kern_anchors(self):
        p = kern2026_preset()
        ens = single_shot_ensemble(p["n_k"], p["t_char_fs"],
                                   n_shots=400,
                                   rng=np.random.default_rng(1))
        assert np.isclose(ens["mean_fs"], 27.2, atol=1.5)
        assert np.isclose(ens["std_fs"], 5.5, atol=1.2)

    def test_pi_phase_ambiguity(self):
        """BSV is invariant under E -> -E: identical intensity and
        duration; the global phase is defined only mod pi."""
        p = kern2026_preset()
        rng = np.random.default_rng(7)
        shot = single_shot_pulse(p["n_k"], p["t_char_fs"], rng=rng)
        flipped_I = np.abs(-shot["field"]) ** 2
        assert np.allclose(flipped_I, shot["intensity"], rtol=1e-12)
        assert 0.0 <= shot["global_phase_mod_pi"] < np.pi

    def test_single_mode_fixed_duration(self):
        """One Schmidt mode: shape fixed, duration fluctuation -> 0
        (mode beating is the fluctuation mechanism)."""
        ens1 = single_shot_ensemble(np.array([5.0]), 14.0, n_shots=100,
                                    rng=np.random.default_rng(2))
        assert ens1["relative_fluctuation"] < 1e-9
        p = kern2026_preset()
        ensM = single_shot_ensemble(p["n_k"], 14.0, n_shots=100,
                                    rng=np.random.default_rng(2))
        assert ensM["relative_fluctuation"] > 0.1


class TestPhotonNumber:
    def test_hhg_grade_range(self):
        """Anchor (iv): r0 ~ 15 -> 10^12-10^13 photons per pulse."""
        N = photons_per_pulse(np.array([15.0]))
        assert 1e12 < N < 1e13
        spec = schmidt_spectrum(gain=15.0, pump_sigma=1.0,
                                phasematch_sigma=0.28)
        assert 1e12 < photons_per_pulse(spec["r_k"]) < 2e13
