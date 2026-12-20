"""Cross-module identities classified by code relationship.

Identities that hold because one module calls the other
(delegations) are separated from identities between independent
implementations.  The classification is detected statically from the call
graph and asserted against the declaration, so it cannot go stale; two
identities (PTC state, Fock heralding) have independent second routes.
"""

import numpy as np
import pytest

from ultrafastq.benchmarks import (
    IDENTITIES,
    RELATIONS,
    heralded_stats_fock_oracle,
    identities_table,
    ptc_pair_state_from_monodromy,
    run_identity_checks,
    static_relation,
    verify_classification,
)

qutip = pytest.importorskip("qutip")


@pytest.fixture(scope="module")
def rows():
    return run_identity_checks()


class TestClassification:
    def test_declared_matches_detected(self):
        v = verify_classification()
        bad = {k: (d["declared"], d["detected"]) for k, d in v.items() if not d["match"]}
        assert not bad, bad
        assert set(d["declared"] for d in v.values()) <= set(RELATIONS)

    def test_delegations_have_call_paths_and_independents_do_not(self):
        v = verify_classification()
        for ident in IDENTITIES:
            d = v[ident.key]
            if ident.declared == "delegation":
                assert d["paths"], ident.key
            else:
                assert not d["paths"], ident.key
        assert v["qkd_units"]["shared"] == ["applications.gaussian_key_rate"]

    def test_documented_counts(self):
        """The identity counts are documented numbers (paper/numbers.tex), asserted like every other count."""
        import os

        from ultrafastq.benchmarks import documented_counts
        counts = {r: sum(i.declared == r for i in IDENTITIES) for r in RELATIONS}
        numbers = os.path.join(os.path.dirname(__file__), "..", "paper", "numbers.tex")
        if not os.path.isfile(numbers):
            pytest.skip("the generated numbers of the documents are not in this checkout")
        doc = documented_counts(numbers)
        assert counts["shared_helper"] == 1 and counts["delegation"] == 10
        assert counts["independent"] == doc["nIndependent"] and sum(counts.values()) == doc["nIdentities"]

    def test_the_classified_examples(self):
        by = {i.key: i.declared for i in IDENTITIES}
        assert by["ptc_bogoliubov"] == "delegation"          # identity (i)
        assert by["heralding_delegation"] == "delegation"    # identity (ix)
        assert by["bicircular_rules"] == "delegation"        # identity (viii)
        assert by["streaking_engines"] == "independent"      # (iii)
        assert by["cat_representations"] == "independent"    # (iv)
        assert by["mixture_decomposition"] == "independent"  # (ii)
        assert by["number_covariance_oracle"] == "independent"

    def test_static_relation_on_a_synthetic_pair(self):
        # a function and one of its own helpers: delegation
        rel = static_relation(("photonic_time_crystal", "entanglement_spectrum"),
                              ("photonic_time_crystal", "ptc_output_state"))
        assert rel["relation"] == "delegation"


class TestAgreement:
    def test_all_identities_agree(self, rows):
        failed = [(r["key"], r["error"], r["difference"], r["tolerance"])
                  for r in rows if not r["agree"] or r["error"]]
        assert not failed, failed

    def test_table_formats(self, rows):
        txt = identities_table(rows)
        assert txt.count("\n") == len(IDENTITIES)
        tex = identities_table(rows, fmt="latex")
        assert tex.count("\\\\") == len(IDENTITIES)


class TestPtcMonodromyRoute:
    def test_independent_of_bsv_source(self):
        rel = static_relation(("benchmarks", "ptc_pair_state_from_monodromy"),
                              ("bsv_source", "bogoliubov_evolve"))
        assert rel["relation"] == "independent"
        assert "bsv_source" not in " ".join(rel["shared_functions"])

    def test_pure_two_mode_squeezed_pair(self):
        out = ptc_pair_state_from_monodromy(0.02, 10)
        assert np.allclose(out["symplectic_eigenvalues"], 0.5, atol=1e-9)   # pure
        assert out["log_negativity"] > 0.0
        assert np.isclose(out["log_negativity"], 2 * out["r_eff"] / np.log(2), rtol=1e-9)

    def test_micromotion_offset_vanishes_with_modulation_depth(self):
        """r_eff - r_floquet is O(delta): it shrinks as the modulation depth
        is reduced at fixed r_floquet ~ 0.6."""
        offs = []
        for delta in (0.08, 0.04, 0.02):
            n = int(round(0.6 / (np.pi * delta)))
            out = ptc_pair_state_from_monodromy(delta, n)
            offs.append(abs(out["r_eff"] - out["r_floquet"]))
        assert offs[0] > offs[1] > offs[2]
        assert offs[2] < 1e-3

    def test_agrees_with_floquet_bogoliubov_construction(self):
        from ultrafastq.photonic_time_crystal import entanglement_spectrum

        out = ptc_pair_state_from_monodromy(0.02, 10)
        ref = float(np.atleast_1d(entanglement_spectrum([out["r_floquet"]])["log_negativity"])[0])
        assert np.isclose(out["log_negativity"], ref, rtol=5e-3)


class TestHeraldingOracleRoute:
    def test_lossless_herald_is_fock(self):
        out = heralded_stats_fock_oracle(0.4, 2, n_max=12)
        assert np.isclose(out["mandel_q"], -1.0, atol=1e-9)
        assert np.isclose(out["mean_n"], 2.0, atol=1e-9)

    def test_matches_binomial_formula_with_lossy_herald(self):
        """Non-trivial case: inefficient herald detector (eta_b < 1) mixes
        higher photon numbers into the conditional state."""
        from ultrafastq.hhg_click_statistics import heralded_interorder_stats

        for h, ea, eb in ((1, 0.7, 0.6), (0, 0.5, 0.8), (2, 1.0, 0.5)):
            a = heralded_interorder_stats(0.5, h, eta_a=ea, eta_b=eb, n_max=40)
            b = heralded_stats_fock_oracle(0.5, h, eta_a=ea, eta_b=eb, n_max=10)
            assert np.isclose(a["mandel_q"], b["mandel_q"], atol=2e-3), (h, ea, eb)
            assert np.isclose(a["herald_probability"], b["herald_probability"], atol=2e-3)
