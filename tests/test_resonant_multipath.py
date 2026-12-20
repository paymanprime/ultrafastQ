"""Anchors for the higher-rank pair-correlation extension.

Regression: one slice, no chirp reproduces the base rank-one xi to
1e-15 (K_pair = 1 exactly). Mollow-pair mechanism: rank-2 twin-beam
structure across the dressed sidebands -> STRICT Cauchy-Schwarz
violation for cross-comb harmonic pairs (ratio >> 1, thermal autos
g2 = 2 exactly) while same-comb pairs remain at the boundary; the two
combs are EPR-entangled and the state is pure. Time-sliced multipath:
K_pair grows with the number of slices and responds to pump chirp --
the pair-supermode number is a pump-controlled quantity.
"""

import numpy as np

from ultrafastq.gaussian_multimode import cross_g2
from ultrafastq.resonant_hhg_entangler import (
    entangled_harmonic_state,
    mollow_pair_state,
    multipath_harmonic_state,
    multipath_xi,
    xi_rank_analysis,
)

Q = [11, 13, 15, 17, 19]


class TestRegression:
    def test_single_slice_reproduces_base(self):
        base = entangled_harmonic_state(Q, rabi_peak=0.5,
                                        detuning=0.3)
        mp = multipath_xi(Q, rabi_peak=0.5, detuning=0.3,
                          n_time_slices=1, chirp=0.0)
        assert np.allclose(mp["xi"], base["xi"], atol=1e-14)
        assert np.isclose(mp["r_eff_total"], base["r_eff"],
                          rtol=1e-10)

    def test_single_slice_reproduces_base_state_with_coherent_channel(self):
        """"""
        base = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.3,
                                        coupling_coherent=0.8)
        mp = multipath_harmonic_state(Q, n_time_slices=1, chirp=0.0,
                                      coupling_coherent=0.8,
                                      rabi_peak=0.5, detuning=0.3)
        assert np.abs(mp["alphas"]).max() > 0.1
        assert np.allclose(mp["state"].mean, base["state"].mean,
                           atol=1e-12)
        assert np.allclose(mp["state"].cov, base["state"].cov,
                           atol=1e-12)

    def test_base_is_rank_one(self):
        base = entangled_harmonic_state(Q, rabi_peak=0.5,
                                        detuning=0.0)
        rk = xi_rank_analysis(base["xi"])
        assert rk["numerical_rank"] == 1
        assert np.isclose(rk["k_pair"], 1.0, rtol=1e-10)


class TestMollowPair:
    mol = mollow_pair_state(Q, rabi_peak=0.5, detuning=0.0)

    def test_rank_two_twin_beam_structure(self):
        rk = xi_rank_analysis(self.mol["xi"])
        assert rk["numerical_rank"] == 2
        assert np.isclose(rk["k_pair"], 2.0, rtol=1e-8)
        assert np.isclose(self.mol["state"].purity, 1.0, atol=1e-8)

    def test_strict_cs_violation_cross_comb(self):
        """The headline: pair members on opposite Mollow sidebands are
        twin beams -- Cauchy-Schwarz violated STRICTLY."""
        st = self.mol["state"]
        up, lo = self.mol["upper_modes"], self.mol["lower_modes"]
        c = cross_g2(st, up[0], lo[1])
        assert c["cs_violated"]
        assert c["cs_ratio"] > 2.0                    # far beyond
        assert np.isclose(c["g2_auto_i"], 2.0, rtol=1e-6)  # thermal
        assert np.isclose(c["g2_auto_j"], 2.0, rtol=1e-6)
        assert c["g2_cross"] > 5.0

    def test_same_comb_stays_at_boundary(self):
        st = self.mol["state"]
        up = self.mol["upper_modes"]
        s = cross_g2(st, up[0], up[1])
        assert np.isclose(s["cs_ratio"], 1.0, atol=1e-6)

    def test_combs_epr_entangled(self):
        st = self.mol["state"]
        assert st.log_negativity(self.mol["upper_modes"]) > 0.3

    def test_sideband_frequencies(self):
        Og = self.mol["dressed"]["splitting"]
        f = self.mol["frequencies"]
        K = len(Q)
        assert np.allclose(f[:K] - f[K:], 2 * Og, rtol=1e-12)


class TestMultipath:
    def test_k_pair_grows_with_slices(self):
        ks = []
        for S in (1, 4, 8):
            out = multipath_harmonic_state(Q, n_time_slices=S,
                                           chirp=0.002,
                                           rabi_peak=0.5,
                                           detuning=0.3)
            ks.append(out["rank"]["k_pair"])
            assert np.isclose(out["state"].purity, 1.0, atol=1e-6)
        assert np.isclose(ks[0], 1.0, rtol=1e-8)
        assert ks[0] < ks[1] < ks[2]

    def test_chirp_is_a_control_knob(self):
        a = multipath_harmonic_state(Q, n_time_slices=4, chirp=0.0,
                                     rabi_peak=0.5, detuning=0.3)
        b = multipath_harmonic_state(Q, n_time_slices=4, chirp=0.002,
                                     rabi_peak=0.5, detuning=0.3)
        assert abs(a["rank"]["k_pair"] - b["rank"]["k_pair"]) > 0.01

    def test_pump_growth_preserved(self):
        ens = []
        for rp in (0.2, 0.5, 0.8):
            out = multipath_harmonic_state(Q, n_time_slices=4,
                                           chirp=0.002,
                                           rabi_peak=rp, detuning=0.5)
            ens.append(out["state"].log_negativity([0]))
        assert ens[0] < ens[1] < ens[2]
