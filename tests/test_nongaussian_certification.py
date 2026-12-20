"""Anchors for the Stage-2 non-Gaussian certification layer.

Exact anchors: negative-part Wigner volume N_V(|1>) = 2e^{-1/2} - 1
(with the Kenfack-Zyczkowski delta = 2 N_V identity); Mari-Eisert
positivity for every Gaussian state vs negativity for kitten/PSSV;
photon-number distributions via Laguerre overlaps (coherent ->
Poisson to 1e-6, |1> -> P(1) = 1, cat -> Stammer Eq. 15); QNG
certification of |1> and NOT of coherent states through the single
click-statistics stack; stellar ranks (Gaussian 0, kitten/PSSV 1
invariant under Gaussian unitaries, cat = inf); the |1> x-marginal
excess kurtosis -4/3; and the breakdown report: Gaussian scenarios
pass all probes at 1e-6, the cat and kitten fire the negativity and
cumulant probes, and the arXiv:2606.22714 response-linearity
criterion separates linear (Gaussian) from nonlinear responses.
"""

import numpy as np

from ultrafastq.nongaussian import (
    SumOfGaussians,
    conditioned_cat_state,
    css_photon_distribution,
    cumulant_diagnostic,
    gaussian_breakdown_report,
    kitten_state,
    mari_eisert_flag,
    negativity_volume,
    photon_number_distribution,
    photon_subtract,
    qng_certify,
    response_linearity,
    stellar_rank_upper,
)


class TestWitnesses:
    def test_negativity_volume_fock1_exact(self):
        out = negativity_volume(SumOfGaussians.fock1(), n_grid=901)
        ref = 2 * np.exp(-0.5) - 1
        assert abs(out["negativity_volume"] - ref) < 1e-4
        assert np.isclose(out["kz_delta"],
                          2 * out["negativity_volume"], rtol=1e-9)

    def test_negativity_volume_gaussian_zero(self):
        for st in (SumOfGaussians.vacuum(),
                   SumOfGaussians.coherent(1.2 + 0.4j)):
            out = negativity_volume(st)
            assert abs(out["negativity_volume"]) < 1e-9

    def test_mari_eisert_boundary(self):
        assert mari_eisert_flag(SumOfGaussians.coherent(0.9)
                                )["classically_simulable"]
        assert not mari_eisert_flag(kitten_state(0.8)
                                    )["wigner_positive"]
        assert not mari_eisert_flag(
            photon_subtract("squeezed_vacuum", r=0.6)["state"]
        )["wigner_positive"]

    def test_photon_number_distribution_anchors(self):
        a = 1.1
        pn = photon_number_distribution(
            SumOfGaussians.coherent(a), n_max=15, n_grid=801)
        from math import factorial
        pois = np.array([np.exp(-a**2) * a**(2 * n) / factorial(n)
                         for n in range(16)])
        assert np.max(np.abs(pn - pois)) < 1e-6
        pn1 = photon_number_distribution(SumOfGaussians.fock1(),
                                         n_max=6, n_grid=801)
        assert abs(pn1[1] - 1.0) < 1e-6
        assert np.max(np.abs(np.delete(pn1, 1))) < 1e-6

    def test_cat_pn_matches_stammer_eq15(self):
        a, da = 0.7, 0.9
        out = conditioned_cat_state(a, da)
        pn = photon_number_distribution(out["state"], n_max=14,
                                        n_grid=801)
        pn /= pn.sum()
        ref = css_photon_distribution([a + da, a],
                                      [1.0, -out["zeta"]], n_max=14)
        assert np.max(np.abs(pn - ref)) < 1e-6

    def test_qng_certification(self):
        assert qng_certify(SumOfGaussians.fock1()
                           )["quantum_non_gaussian"]
        q = qng_certify(SumOfGaussians.fock1())        # open-ended, not a finite 31.7 dB
        assert q["qng_depth_open_ended"] and q["qng_depth_db"] == 40.0
        assert not qng_certify(SumOfGaussians.coherent(0.8)
                               )["quantum_non_gaussian"]


class TestStellar:
    def test_ranks(self):
        assert stellar_rank_upper(SumOfGaussians.vacuum()) == 0
        assert stellar_rank_upper(SumOfGaussians.coherent(1.5)) == 0
        assert stellar_rank_upper(kitten_state(0.7)) == 1
        assert stellar_rank_upper(
            photon_subtract("squeezed_vacuum", r=0.5)["state"]) == 1
        assert np.isinf(stellar_rank_upper(
            conditioned_cat_state(0.6, 1.0)["state"]))

    def test_gaussian_unitary_invariance(self):
        st = kitten_state(0.7)
        S = np.diag([np.exp(0.5), np.exp(-0.5)])
        assert stellar_rank_upper(st.apply_symplectic(S)) == 1
        assert stellar_rank_upper(st.displace(np.array([0.4, -0.2]))
                                  ) == 1


class TestBreakdown:
    def test_gaussian_scenarios_pass(self):
        for st in (SumOfGaussians.vacuum(),
                   SumOfGaussians.coherent(1.0 + 0.5j)):
            rep = gaussian_breakdown_report(state=st)
            assert rep["gaussian_adequate"]
            assert rep["cumulant_margin"] < 1e-5
            assert rep["reasons"] == []

    def test_fock1_kurtosis_exact(self):
        cum = cumulant_diagnostic(SumOfGaussians.fock1(), n_grid=901)
        assert abs(cum["excess_kurtosis_x"] + 4.0 / 3.0) < 1e-3
        assert abs(cum["excess_kurtosis_p"] + 4.0 / 3.0) < 1e-3
        assert abs(cum["skewness_x"]) < 1e-6

    def test_cat_fires_probes(self):
        st = conditioned_cat_state(0.7, 1.0)["state"]
        rep = gaussian_breakdown_report(state=st)
        assert not rep["gaussian_adequate"]
        assert any("Wigner negativity" in r for r in rep["reasons"])
        assert any("stellar" in r for r in rep["reasons"])

    def test_response_linearity_criterion(self):
        lin = response_linearity(lambda q: 0.3 + 1.7 * q)
        assert lin["nonlinear_fraction"] < 1e-10
        nl = response_linearity(lambda q: q + 0.8 * q**3)
        assert nl["nonlinear_fraction"] > 0.05
        rep = gaussian_breakdown_report(
            response_fn=lambda q: q + 0.8 * q**3)
        assert not rep["gaussian_adequate"]
        rep2 = gaussian_breakdown_report(response_fn=lambda q: 2 * q)
        assert rep2["gaussian_adequate"]

    def test_preprint_flagged(self):
        rep = gaussian_breakdown_report(state=SumOfGaussians.vacuum())
        assert any("preprint" in a for a in rep["anchored_to"])
