"""Structural scope of the entangled-comb engines and multipartite structure of Gaussian combs.

The resonant and seeded-sideband engines fix the
symplectic form and take the coupling magnitudes as inputs; a dimensional
bridge from microscopic quantities exists with its missing steps listed;
and "every bipartition entangled" is quantified by the number of squeezed
supermodes, which distinguishes one squeezer spread over N modes from
genuinely multimode entanglement.
"""

import numpy as np
import pytest

from ultrafastq.gaussian_multimode import (
    MultimodeGaussianState,
    beamsplitter_symplectic,
    multipartite_structure,
    single_squeezer_bipartition_negativity,
    squeezed_supermodes,
    squeezer_symplectic,
    two_mode_squeezer_symplectic,
)
from ultrafastq.photonic_time_crystal import ptc_output_state
from ultrafastq.qshhg_sidebands import sideband_modes
from ultrafastq.resonant_hhg_entangler import (
    STRUCTURAL_SCOPE,
    dipole_coupling_au,
    entangled_harmonic_state,
    illustrative_gas_jet_couplings,
    microscopic_coupling_estimate,
    mollow_pair_state,
)

Q = [11, 13, 15, 17, 19]


class TestMicroscopicBridge:
    def test_vacuum_coupling_formula(self):
        """ANALYTIC: g = d sqrt(2 pi omega / V) in atomic units."""
        assert np.isclose(dipole_coupling_au(2.0, 0.5, 1e6),
                          2.0 * np.sqrt(2 * np.pi * 0.5 / 1e6))

    def test_scalings(self):
        base = microscopic_coupling_estimate(1.0, 1e10, 1e17, 0.8, 1000.0, 0.01)
        n4 = microscopic_coupling_estimate(1.0, 4e10, 1e17, 0.8, 1000.0, 0.01)
        t4 = microscopic_coupling_estimate(1.0, 1e10, 1e17, 0.8, 4000.0, 0.01)
        d4 = microscopic_coupling_estimate(1.0, 1e10, 1e17, 0.8, 1000.0, 0.04)
        assert np.isclose(n4["kappa_c"], 2 * base["kappa_c"])     # sqrt(N)
        assert np.isclose(n4["kappa_p"], 2 * base["kappa_p"])
        assert np.isclose(t4["kappa_c"], 4 * base["kappa_c"])     # T
        assert np.isclose(t4["kappa_p"], 2 * base["kappa_p"])     # sqrt(T)
        assert np.isclose(d4["kappa_p"], 0.5 * base["kappa_p"])   # 1/sqrt(Delta)
        assert np.isclose(base["pair_rate_x_time"], base["kappa_p"] ** 2)
        assert len(base["missing_steps"]) >= 4 and base["scope"] == STRUCTURAL_SCOPE

    def test_illustrative_example_lands_in_the_engine_regime(self):
        ex = illustrative_gas_jet_couplings()
        assert 0.1 < ex["kappa_p"] < 1.0 and 0.1 < ex["kappa_c"] < 2.0
        with pytest.raises(ValueError):
            microscopic_coupling_estimate(1.0, 1e10, 1e17, 0.8, 1000.0, 0.0)

    def test_outputs_declare_scope(self):
        out = entangled_harmonic_state(Q)
        assert out["model_scope"] == STRUCTURAL_SCOPE
        assert "coupling_pair" in out["magnitude_provenance"]
        assert "coupling_pair" in mollow_pair_state([11, 13, 15])["magnitude_provenance"]
        sb = sideband_modes(0.6)
        assert "perturbation_gain" in sb["magnitude_provenance"]
        assert sb["model_scope"].startswith("structural")


class TestMultipartiteStructure:
    def test_rank_one_comb_is_one_squeezer(self):
        st = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.0)["state"]
        ms = multipartite_structure(st)
        assert ms["pure"] and ms["n_squeezed_supermodes"] == 1
        assert ms["all_bipartitions_entangled"] and ms["genuine_multipartite"]
        assert len(ms["bipartitions"]) == 2 ** (len(Q) - 1) - 1
        assert ms["single_squeezer_max_deviation"] < 1e-9
        assert ms["resource_count"] == 1
        assert "one squeezed supermode" in ms["classification"]
        assert "massive" not in ms["classification"]

    def test_single_squeezer_closed_form_anchors(self):
        """ANALYTIC: w = 1 or 0 gives no entanglement; w = 1/2 gives the
        maximum; symmetric in w <-> 1 - w."""
        r = 0.7
        assert single_squeezer_bipartition_negativity(r, 1.0) < 1e-9
        assert single_squeezer_bipartition_negativity(r, 0.0) < 1e-9
        e_half = single_squeezer_bipartition_negativity(r, 0.5)
        assert e_half > single_squeezer_bipartition_negativity(r, 0.2) > 0
        assert np.isclose(single_squeezer_bipartition_negativity(r, 0.2),
                          single_squeezer_bipartition_negativity(r, 0.8))

    def test_bipartition_negativities_follow_the_weights(self):
        """The comb's E_N across any cut depends only on r and the weight
        fraction of the supermode on that side."""
        st = entangled_harmonic_state(Q, rabi_peak=0.5, detuning=0.0)["state"]
        sm = squeezed_supermodes(st)
        r, w = sm["r"][0], sm["mode_weights"][0]
        assert np.isclose(w.sum(), 1.0)
        for A in ([0], [0, 1], [0, 2, 4], [1, 3]):
            e = st.log_negativity(A)
            assert np.isclose(e, single_squeezer_bipartition_negativity(r, w[A].sum()), atol=1e-9)

    def test_mollow_comb_has_two_squeezers(self):
        st = mollow_pair_state([11, 13, 15], rabi_peak=0.5, detuning=0.0)["state"]
        ms = multipartite_structure(st)
        assert ms["n_squeezed_supermodes"] == 2 and ms["all_bipartitions_entangled"]
        assert ms["single_squeezer_max_deviation"] is None

    def test_ptc_pairs_many_squeezers_but_separable_cuts(self):
        """Independent twin-beam
        pairs have many squeezed supermodes and separable cuts; the
        rank-one comb has one squeezer and no separable cut."""
        ms = multipartite_structure(ptc_output_state([0.5, 0.5, 0.5]))
        assert ms["n_squeezed_supermodes"] == 6
        assert not ms["all_bipartitions_entangled"]
        assert ms["genuine_multipartite"] is False
        assert "separable cuts exist" in ms["classification"]

    def test_product_state_and_mixed_state(self):
        vac = MultimodeGaussianState.vacuum(3)
        ms = multipartite_structure(vac)
        assert ms["n_squeezed_supermodes"] == 0 and not ms["all_bipartitions_entangled"]
        tm = MultimodeGaussianState.vacuum(2).apply_symplectic(
            two_mode_squeezer_symplectic(2, 0, 1, 0.8)).loss([0.5, 0.5])
        ms2 = multipartite_structure(tm)
        assert not ms2["pure"] and ms2["genuine_multipartite"] is None
        assert ms2["n_squeezed_supermodes"] == 2

    def test_supermode_count_equals_bloch_messiah_squeezers(self):
        """Three squeezers mixed by a passive network -> three squeezed
        supermodes, whatever the network."""
        st = MultimodeGaussianState.vacuum(4).apply_symplectic(
            squeezer_symplectic([0.4, 0.9, 0.2, 0.0]))
        for (i, j, th) in ((0, 1, 0.7), (1, 2, 0.4), (2, 3, 1.1), (0, 3, 0.3)):
            st = st.apply_symplectic(beamsplitter_symplectic(4, i, j, th))
        sm = squeezed_supermodes(st)
        assert sm["n_squeezed"] == 3
        assert np.allclose(np.sort(sm["r"]), [0.2, 0.4, 0.9], atol=1e-9)
