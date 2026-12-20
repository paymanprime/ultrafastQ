"""Anchors for the CV-QKD + MBQC communication layer.

Textbook-exact anchors: pure TMSV gives chi = 0 and
K = I_AB = log2 cosh 2r; reverse reconciliation stays positive for ALL
transmissions at zero excess noise; the direct-reconciliation
threshold converges to the 3 dB point T = 1/2 with increasing
squeezing; excess noise degrades and kills the key. The convention
anchor: an engine-built lossy TMSV (Var = 1/2 machinery + loss
channel) reproduces the analytic entanglement-based channel to 1e-10
-- the guarantee that EVERY library state is a valid channel input.
Engine channels: PTC twin pairs are clean positive-rate channels and
multiplex additively; a single Mollow harmonic pair carries sibling
excess noise (negative rate) -- documented physics, not a bug. The
MBQC counter doubles its depth per 3.01 dB of cluster squeezing.
"""

import numpy as np

from ultrafastq.applications import (
    bosonic_entropy,
    comb_multiplexed_key_rate,
    key_rate_from_state,
    mbqc_resource_depth,
    tmsv_channel_key_rate,
)
from ultrafastq.gaussian_multimode import (
    MultimodeGaussianState,
    two_mode_squeezer_symplectic,
)


class TestAnalyticAnchors:
    def test_pure_tmsv_exact(self):
        for r in (0.4, 1.1):
            out = tmsv_channel_key_rate(r, 1.0)
            assert abs(out["holevo_bound"]) < 1e-9
            assert np.isclose(out["key_rate"],
                              np.log2(np.cosh(2 * r)), rtol=1e-9)
            assert np.isclose(out["mutual_information"],
                              out["key_rate"], rtol=1e-12)

    def test_reverse_reconciliation_survives_all_loss(self):
        for T in (0.5, 0.1, 0.02):
            assert tmsv_channel_key_rate(1.0, T)["key_rate"] > 0.0

    def test_direct_reconciliation_3db_limit(self):
        def threshold(r):
            Ts = np.linspace(0.42, 0.62, 401)
            Ks = [tmsv_channel_key_rate(r, T,
                                        reconciliation="direct")
                  ["secret_fraction_signed"] for T in Ts]
            return Ts[int(np.argmin(np.abs(Ks)))]

        t1, t2 = threshold(1.0), threshold(2.0)
        assert tmsv_channel_key_rate(
            1.0, 0.70, reconciliation="direct")["key_rate"] > 0
        below = tmsv_channel_key_rate(1.0, 0.45, reconciliation="direct")
        assert below["secret_fraction_signed"] < 0 and below["key_rate"] == 0.0 and not below["positive_key"]
        assert abs(t2 - 0.5) < abs(t1 - 0.5)   # converges to 3 dB
        assert abs(t2 - 0.5) < 0.02

    def test_excess_noise_monotone_and_fatal(self):
        outs = [tmsv_channel_key_rate(1.0, 0.6, eps) for eps in (0.0, 0.1, 0.3, 0.8)]
        ks = [o["secret_fraction_signed"] for o in outs]
        assert all(np.diff(ks) < 0)
        assert ks[0] > 0 and ks[-1] < 0
        assert outs[0]["positive_key"] and not outs[-1]["positive_key"] and outs[-1]["key_rate"] == 0.0

    def test_a_key_rate_is_never_negative(self):
        """A negative Devetak-Winter difference is no key, reported as a rate of 0 with ``positive_key`` False; before,
        ``key_rate`` was -0.88 bits per use (direct, T = 0.3, r = 1)."""
        for T in (0.05, 0.3, 0.5, 0.8):
            for rec in ("reverse", "direct"):
                for eps in (0.0, 0.5):
                    out = tmsv_channel_key_rate(1.0, T, eps, reconciliation=rec)
                    assert out["key_rate"] == max(out["secret_fraction_signed"], 0.0) >= 0.0
                    assert out["positive_key"] == (out["secret_fraction_signed"] > 0)
        dr = tmsv_channel_key_rate(1.0, 0.3, reconciliation="direct")
        assert dr["key_rate"] == 0.0 and np.isclose(dr["secret_fraction_signed"], -0.878, atol=1e-3)

    def test_beta_reduces_key(self):
        full = tmsv_channel_key_rate(1.0, 0.7, beta=1.0)["key_rate"]
        part = tmsv_channel_key_rate(1.0, 0.7, beta=0.9)["key_rate"]
        assert part < full

    def test_bosonic_entropy(self):
        assert abs(bosonic_entropy(1.0)) < 1e-12
        assert bosonic_entropy(3.0) > bosonic_entropy(2.0) > 0.0


class TestConventionIdentity:
    def test_state_channel_equals_analytic(self):
        """THE anchor: an engine-built lossy TMSV in the library's
        Var = 1/2 convention reproduces the analytic EB channel."""
        for r, T in ((0.9, 0.55), (1.4, 0.2)):
            st = MultimodeGaussianState.vacuum(2).apply_symplectic(
                two_mode_squeezer_symplectic(2, 0, 1, r))
            out = key_rate_from_state(st, 0, 1, transmission=T)
            ref = tmsv_channel_key_rate(r, T)
            assert np.isclose(out["key_rate"], ref["key_rate"],
                              rtol=1e-10)
            assert np.isclose(out["holevo_bound"],
                              ref["holevo_bound"], rtol=1e-9)


class TestEngineChannels:
    def test_ptc_pairs_are_clean_channels(self):
        from ultrafastq.photonic_time_crystal import ptc_output_state

        st = ptc_output_state(np.array([1.0, 0.7, 0.4]))
        out = comb_multiplexed_key_rate(
            st, [(0, 1), (2, 3), (4, 5)], transmission=0.9)
        assert out["n_positive"] == 3
        assert np.isclose(out["total_positive"],
                          out["per_pair"].sum(), rtol=1e-12)
        assert np.all(np.diff(out["per_pair"]) < 0)  # rate ~ r_k

    def test_mollow_single_pair_sibling_noise(self):
        """A single harmonic pair of the multimode Mollow comb traces
        out its siblings -> excess noise -> negative key at these
        parameters. Documented physics: the channel is the supermode,
        not one pair."""
        from ultrafastq.resonant_hhg_entangler import mollow_pair_state

        m = mollow_pair_state([11, 13, 15], rabi_peak=0.5,
                              detuning=0.0)
        out = key_rate_from_state(m["state"], m["upper_modes"][0],
                                  m["lower_modes"][1],
                                  transmission=0.8)
        assert out["key_rate"] < 0.0
        assert out["mutual_information"] > 0.0   # correlated, but...

    def test_transmission_degrades_engine_channel(self):
        from ultrafastq.photonic_time_crystal import ptc_output_state

        st = ptc_output_state(np.array([1.0]))
        ks = [key_rate_from_state(st, 0, 1, transmission=T)
              ["key_rate"] for T in (0.95, 0.6, 0.3)]
        assert ks[0] > ks[1] > ks[2] > 0.0


class TestMBQC:
    def test_depth_doubles_per_3db(self):
        d10 = mbqc_resource_depth(10.0)["depth"]
        d13 = mbqc_resource_depth(13.0103)["depth"]
        assert np.isclose(d13 / d10, 2.0, rtol=0.02)
        assert np.isclose(mbqc_resource_depth(0.0)["db_per_doubling"],
                          3.0103, rtol=1e-3)

    def test_depth_monotone_and_budget(self):
        assert mbqc_resource_depth(15.0)["depth"] > \
            mbqc_resource_depth(6.0)["depth"]
        assert mbqc_resource_depth(10.0, noise_budget=1.0)["depth"] \
            == 2 * mbqc_resource_depth(10.0, noise_budget=0.5)["depth"]
