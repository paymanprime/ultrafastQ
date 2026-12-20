"""Anchors for structured_light: exact selection rules, OAM conservation
ridge, Bell/CHSH = 2sqrt(2), heralded purity = 1/K, hybrid product law."""

import numpy as np

from ultrafastq.structured_light import (
    bicircular_allowed_harmonics,
    bicircular_channels,
    chiral_hhg_signal,
    chsh_value,
    circular_dichroism,
    heralded_oam_state,
    hybrid_frequency_oam_state,
    oam_analyzer_correlation,
    oam_bell_state,
    oam_pair_state,
    two_color_oam,
    vector_beam_decomposition,
    vortex_hhg_oam,
)


class TestSelectionRules:
    def test_vortex_oam_law(self):
        assert vortex_hhg_oam(17, 1) == 17
        assert vortex_hhg_oam(11, -2) == -22
        assert two_color_oam(3, 2, 1, -1) == 1

    def test_bicircular_clover_rule(self):
        """r = 2: allowed 3n±1 with helicity ±1; 3n forbidden."""
        out = bicircular_allowed_harmonics(20, r=2)
        assert all(q % 3 != 0 for q in out["allowed"])
        assert all(q % 3 == 0 for q in out["forbidden"] if q > 1)
        for q in out["allowed"]:
            assert out["helicity"][q] == (+1 if q % 3 == 1 else -1)
        ch = bicircular_channels(7, r=2)  # 7 = 3*2+1
        assert ch == [{"n1": 3, "n2": 2, "helicity": 1}]
        assert bicircular_channels(9, r=2) == []

    def test_general_r_rule(self):
        """(omega, 3omega) counter-rotating: allowed q = 4n±1."""
        out = bicircular_allowed_harmonics(17, r=3)
        assert set(out["allowed"]) == {1, 3, 5, 7, 9, 11, 13, 15, 17} - {
            q for q in range(1, 18) if q % 4 == 0 or q % 2 == 0} | {
            q for q in (1, 3, 5, 7, 9, 11, 13, 15, 17)
            if (q % 4) in (1, 3)}
        # explicit: 4n forbidden, 4n+-1 allowed
        assert 4 not in out["allowed"] and 8 not in out["allowed"]
        assert 5 in out["allowed"] and 7 in out["allowed"]

    def test_chiral_cd_linear_and_enantiomer_flip(self):
        q = np.arange(1, 10)
        a = chiral_hhg_signal(q, chirality=0.05)
        b = chiral_hhg_signal(q, chirality=-0.05)
        assert np.allclose(a["cd"], 2 * 0.05 / (1 + 0.05**2), rtol=1e-12)
        assert np.allclose(a["cd"], -b["cd"], rtol=1e-12)
        assert np.allclose(circular_dichroism(np.ones(3), np.ones(3)), 0.0)

    def test_vector_beam_jz_zero(self):
        out = vector_beam_decomposition("radial")
        assert out["total_jz"] == 0.0
        ws = [c["weight"] for c in out["components"]]
        assert np.allclose(ws, 0.5)
        ls = sorted(c["l"] for c in out["components"])
        assert ls == [-1, 1]


class TestOAMPairs:
    def test_conservation_ridge_exact(self):
        pair = oam_pair_state(q=7, l_pump=1, l_max=10, spiral_width=2.5)
        c = np.abs(pair["amplitude"]) ** 2
        Ls, Li = np.meshgrid(pair["l_grid_s"], pair["l_grid_i"],
                             indexing="ij")
        off_ridge = c[(Ls + Li) != 7]
        assert off_ridge.max() == 0.0
        assert pair["conservation_total"] == 7

    def test_schmidt_grows_with_spiral_width(self):
        Ks = [oam_pair_state(5, 2, l_max=14, spiral_width=w)[
            "schmidt_number"] for w in (0.3, 1.5, 4.0)]
        assert Ks[0] < Ks[1] < Ks[2]
        assert Ks[0] < 1.3          # even total: one OAM pair survives
        assert Ks[2] > 5.0

    def test_parity_of_conservation_total(self):
        """Discrete-ridge parity: ODD q*l_p makes |l_s - l_i| >= 1, so the
        narrow-spiral limit is the two-term Bell-like pair (K -> 2);
        EVEN totals collapse to the single central pair (K -> 1)."""
        odd = oam_pair_state(5, 1, l_max=14, spiral_width=0.2)
        even = oam_pair_state(5, 2, l_max=14, spiral_width=0.2)
        assert np.isclose(odd["schmidt_number"], 2.0, atol=0.05)
        assert np.isclose(even["schmidt_number"], 1.0, atol=0.05)

    def test_heralding_conservation_and_purity(self):
        pair = oam_pair_state(q=7, l_pump=1, l_max=10, spiral_width=2.0)
        her = heralded_oam_state(pair, herald_l_i=2)
        i_peak = int(np.argmax(her["p_ls"]))
        assert pair["l_grid_s"][i_peak] == 5          # 7*1 - 2
        assert np.isclose(her["p_ls"].sum(), 1.0)
        assert np.isclose(her["source_purity"],
                          1.0 / pair["schmidt_number"], rtol=1e-12)

    def test_entropy_consistent(self):
        pair = oam_pair_state(3, 2, l_max=12, spiral_width=3.0)
        assert pair["entropy_bits"] > 0.9 * np.log2(pair["schmidt_number"])


class TestBellCHSH:
    def test_bell_state_diagnostics(self):
        bell = oam_bell_state(l=1)
        assert np.isclose(bell["entropy_bits"], 1.0, rtol=1e-12)
        assert np.isclose(bell["log_negativity"], 1.0, rtol=1e-12)

    def test_analyzer_correlation_law(self):
        bell = oam_bell_state()
        for ta, tb in ((0.0, 0.0), (0.3, 1.1), (np.pi / 3, -0.2)):
            assert np.isclose(
                oam_analyzer_correlation(bell["amplitude"], ta, tb),
                np.cos(ta - tb), atol=1e-12)

    def test_chsh_tsirelson(self):
        bell = oam_bell_state()
        assert np.isclose(chsh_value(bell["amplitude"]), 2 * np.sqrt(2),
                          rtol=1e-12)
        # separable state: product |l>|l> -> S <= 2
        sep = np.array([[1.0, 0.0], [0.0, 0.0]])
        assert abs(chsh_value(sep)) <= 2.0 + 1e-9


class TestHybrid:
    def test_schmidt_product_law(self):
        """Factorized DOFs: K_total = K_freq * K_OAM and entropies add."""
        ws = np.linspace(0.05, 1.4, 120)
        out = hybrid_frequency_oam_state(ws, ws, q=3, omega0=0.4,
                                         pump_sigma=0.01, l_pump=1,
                                         l_max=8, spiral_width=2.0)
        assert np.isclose(out["K_total"], out["K_freq"] * out["K_oam"],
                          rtol=1e-6)
        assert np.isclose(out["entropy_total_bits"],
                          out["entropy_freq_bits"]
                          + out["entropy_oam_bits"], rtol=1e-6)
        assert out["K_total"] > out["K_freq"] > 1.0
