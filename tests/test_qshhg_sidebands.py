"""Anchors for qshhg_sidebands (Boroumand arXiv:2505.22536 preprint; Lemieux Nat. Photonics 19, 767 (2025)
peer-reviewed).

Channels: lower (TMS) sideband is an exact TMSV pair with the seed
(E_N = 2r/ln2, Duan-Simon violated, nonclassicality FROM VACUUM);
upper (BS) sideband is inert on a vacuum seed and TRANSFERS the seed
statistics at full conversion (g2 = 3 + 1/sinh^2 r exact) -- the
Boroumand condition made sharp. Zero gain -> exact vacuum. Multimode
network: pure, every bipartition entangled, ordering follows pump
weights. State engineering: homodyne conditioning on the seed squeezes
sidebands below vacuum; Fock heralding gives Q = -eta exactly.
Super-bunching cascade exact: M=1 -> 3, 105/9, 46.2 (always > 2 for
M <= 2, growing with mixing order) -- the Lemieux ZnO comb.
"""

import numpy as np
import pytest

from ultrafastq.hhg_click_statistics import gaussian_photon_statistics
from ultrafastq.qshhg_sidebands import (
    multimode_entanglement,
    projective_state_engineering,
    sideband_g2_cascade,
    sideband_modes,
)


class TestChannels:
    def test_lower_sideband_exact_tmsv(self):
        net = sideband_modes(0.8, orders=[13], kinds=["lower"])
        ent = multimode_entanglement(net["state"])
        assert np.isclose(ent["logneg_seed_vs_sidebands"],
                          2 * 0.8 / np.log(2), rtol=1e-10)
        assert ent["duan_simon_pairs"][0]["violated"]
        assert np.isclose(ent["purity"], 1.0, atol=1e-10)
        # frequency q w - w_p
        assert np.isclose(net["frequencies"][0],
                          13 * 0.057 - 0.5 * 0.057, rtol=1e-12)

    def test_zero_gain_vacuum(self):
        z = sideband_modes(0.0, orders=[11, 13],
                           kinds=["lower", "upper"])
        assert np.allclose(z["state"].cov, 0.5 * np.eye(6), atol=1e-12)
        ent = multimode_entanglement(z["state"])
        assert ent["logneg_seed_vs_sidebands"] < 1e-12

    def test_boroumand_condition_upper_channel(self):
        """The conversion (upper) channel requires a nonclassical
        seed: vacuum in -> vacuum out; squeezed seed at full
        conversion -> the sideband INHERITS g2 = 3 + 1/sinh^2 r."""
        up_vac = sideband_modes(np.pi / 2, orders=[13],
                                kinds=["upper"], seed_r=0.0)
        assert np.allclose(up_vac["state"].cov, 0.5 * np.eye(4),
                           atol=1e-12)
        r = 1.0
        up_sq = sideband_modes(np.pi / 2, orders=[13],
                               kinds=["upper"], seed_r=r)
        stats = gaussian_photon_statistics(
            up_sq["state"].reduced_single(1))
        assert np.isclose(stats["g2"], 3.0 + 1.0 / np.sinh(r) ** 2,
                          rtol=1e-9)
        # upper frequency q w + w_p
        assert np.isclose(up_sq["frequencies"][0],
                          13 * 0.057 + 0.5 * 0.057, rtol=1e-12)

    def test_partial_conversion_interpolates(self):
        r = 1.0
        g2s = []
        for th in (0.3, 0.8, np.pi / 2):
            net = sideband_modes(th, orders=[13], kinds=["upper"],
                                 seed_r=r)
            g2s.append(gaussian_photon_statistics(
                net["state"].reduced_single(1))["mean_n"])
        assert g2s[0] < g2s[1] < g2s[2]


class TestMultimode:
    def test_network_pure_and_massively_entangled(self):
        net = sideband_modes(0.5, orders=[11, 13, 15],
                             kinds=["lower"] * 3,
                             pump_weights=[1.0, 0.8, 0.5])
        ent = multimode_entanglement(net["state"])
        assert np.isclose(ent["purity"], 1.0, atol=1e-8)
        assert ent["logneg_seed_vs_sidebands"] > 1.0
        assert np.all(ent["logneg_sideband_vs_rest"] > 0.0)
        # entanglement ordering follows the pump weights
        en = ent["logneg_sideband_vs_rest"]
        assert en[0] > en[1] > en[2]

    def test_entanglement_monotone_in_gain(self):
        ens = []
        for g in (0.2, 0.5, 0.9):
            net = sideband_modes(g, orders=[13], kinds=["lower"])
            ens.append(multimode_entanglement(net["state"])
                       ["logneg_seed_vs_sidebands"])
        assert ens[0] < ens[1] < ens[2]


class TestStateEngineering:
    net = sideband_modes(0.8, orders=[13], kinds=["lower"])

    def test_homodyne_measurement_induced_squeezing(self):
        eng = projective_state_engineering(self.net, "homodyne_seed",
                                           theta=0.0)
        assert eng["measurement_induced_squeezing"]
        assert eng["min_variances"].min() < 0.5 - 0.05
        # unconditional sideband is NOT squeezed (thermal marginal)
        sb = self.net["state"].reduced_single(1)
        assert np.linalg.eigvalsh(sb.cov)[0] > 0.5

    def test_homodyne_on_sideband_squeezes_seed(self):
        eng = projective_state_engineering(self.net,
                                           "homodyne_sideband",
                                           herald_sideband=1)
        assert eng["measurement_induced_squeezing"]
        assert eng["seed_min_variance"] < 0.5 - 0.05

    def test_fock_herald_ladder(self):
        """Vacuum-seed lower pair = exact TMSV: heralding n gives the
        loss-smeared Fock ladder Q = -eta."""
        for eta in (1.0, 0.8):
            h = projective_state_engineering(self.net, "fock_herald",
                                             herald_sideband=1,
                                             herald_n=1, eta=eta)
            assert np.isclose(h["seed_mandel_q"], -eta, atol=1e-9)
        with pytest.raises(ValueError):
            up = sideband_modes(0.5, orders=[13], kinds=["upper"])
            projective_state_engineering(up, "fock_herald")

    def test_fock_herald_refuses_a_pair_that_is_not_a_tmsv(self):
        """"""
        net3 = sideband_modes(0.5, orders=[11, 13, 15], kinds=["lower"] * 3,
                              pump_weights=[1.0, 0.8, 0.5])
        with pytest.raises(ValueError, match="also couples sidebands"):
            projective_state_engineering(net3, "fock_herald",
                                         herald_sideband=2)
        sq = sideband_modes(0.5, orders=[13], kinds=["lower"], seed_r=0.4)
        with pytest.raises(ValueError, match="not in vacuum"):
            projective_state_engineering(sq, "fock_herald")
        # an uncoupled second sideband leaves the pair a TMSV
        z = sideband_modes(0.5, orders=[11, 13], kinds=["lower"] * 2,
                           pump_weights=[1.0, 0.0])
        h = projective_state_engineering(z, "fock_herald", herald_n=1)
        assert np.isclose(h["seed_mandel_q"], -1.0, atol=1e-9)


class TestSuperBunchingCascade:
    def test_exact_single_mode_values(self):
        c = sideband_g2_cascade([1, 2, 3], n_modes=1.0)
        assert np.isclose(c["g2"][0], 3.0, rtol=1e-12)
        assert np.isclose(c["g2"][1], 105.0 / 9.0, rtol=1e-12)
        assert np.isclose(c["g2"][2], 10395.0 / 225.0, rtol=1e-12)
        assert np.all(np.diff(c["g2"]) > 0)      # grows with order
        assert np.all(c["super_bunched"])        # Lemieux comb

    def test_at_least_thermal_for_two_modes_or_fewer(self):
        """g2 >= 2 for M <= 2, with equality only at M = 2, m = 1, where "super_bunched" (the strict g2 > 2) is False."""
        for M in (0.5, 1.0, 1.5, 2.0):
            c = sideband_g2_cascade([1, 2, 3, 4], M)
            assert np.all(c["g2"] >= 2.0 - 1e-12)
            assert bool(np.all(c["super_bunched"])) == (M < 2.0)
        assert list(sideband_g2_cascade([1, 2], 2.0)["super_bunched"]) == [False, True]

    def test_multimode_reduction_and_consistency(self):
        """M = 2, m = 1 -> thermal-like 2; consistent with the
        four-family law g2 = 1 + 2/M and the bsv_source bright
        convention."""
        assert np.isclose(sideband_g2_cascade([1], 2.0)["g2"][0], 2.0,
                          rtol=1e-12)
        for M in (1.0, 1.54, 2.6):
            g = sideband_g2_cascade([1], M)["g2"][0]
            assert np.isclose(g, 1.0 + 2.0 / M, rtol=1e-12)
        # m = 2 matches the four-family even law (M+4)(M+6)/(M(M+2))
        for M in (1.0, 2.6):
            g = sideband_g2_cascade([2], M)["g2"][0]
            assert np.isclose(g, (M + 4) * (M + 6) / (M * (M + 2)),
                              rtol=1e-12)
