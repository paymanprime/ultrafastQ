"""Sloan et al. 2023: strong-field pair generation (SFPG)."""
import numpy as np

from ultrafastq.qhhg import (
    SFPGSource,
    cherenkov_angle,
    classify_pair_region,
    correlation_by_regression,
    hhg_emission_probability,
    pair_emission_angle,
    pair_to_single_ratio,
    pair_yield_estimate,
    sfpg_cutoffs,
    sfpg_emission_probability,
    sfpg_yield_scaling,
)
from ultrafastq.semiclassical.sfa import cutoff_energy


def _sym():
    return SFPGSource(gap=8.0, amplitude=4.0, cycles=10.0, steps_per_cycle=150)


def _broken():
    return SFPGSource(gap=8.0, amplitude=4.0, cycles=10.0, steps_per_cycle=150, second_harmonic=1.5)


def test_selection_rules_odd_harmonics_even_pairs():
    sym = _sym()
    assert sym.harmonic_parity_contrast((3, 5, 7, 9))["odd_over_even"] > 1e3
    assert sym.selection_rule_check([6, 7, 8, 9])["even_over_odd"] > 100
    eta = np.arange(2.0, 12.01, 0.1)
    cs, cb = sym.stripe_census(eta, [6, 7, 8, 9]), _broken().stripe_census(eta, [6, 7, 8, 9])
    assert cs["contrast"][0] > 50 and cs["contrast"][1] < 5        # even stripe, no odd stripe
    assert min(cb["contrast"]) > 10                                 # symmetry broken: every q opens


def test_correlation_routes_agree():
    src = SFPGSource(gap=8.0, amplitude=4.0, cycles=6.0, steps_per_cycle=150)
    cols = [200, 500, 800]
    reg = correlation_by_regression(src.gap, src.field(), src.t, cols)
    assert np.max(np.abs(reg - src.dipole()["C"][:, cols])) < 1e-9
    C = src.dipole()["C"]
    assert np.allclose(C, C.T, atol=1e-10)                          # time-ordered correlation is symmetric


def test_pair_probability_is_half_the_single_photon_product():
    src = SFPGSource(gap=8.0, amplitude=4.0, cycles=6.0, steps_per_cycle=150)
    w = np.array([5.0, 7.0])
    sp, hs = src.pair_correlation_spectrum(w), src.harmonic_spectrum(w)
    ratio = sp["dP"][0, 1] / (hs["dP_domega"][0] * hs["dP_domega"][1])
    assert abs(ratio / pair_to_single_ratio(sp["C"][0, 1], hs["x_omega"][0], hs["x_omega"][1]) - 1) < 1e-9
    assert abs(pair_to_single_ratio(1e-4, 1e-2, 1e-2) - 0.5) < 1e-12
    assert -20 < pair_yield_estimate(1e-8)["log10"] < -12
    assert abs(sfpg_yield_scaling(2.0, 3.0)["yield_factor"] - 36.0) < 1e-12
    assert hhg_emission_probability(np.array([1.0]), np.array([1.0]))[0] > 0
    assert sfpg_emission_probability(np.array([[1.0]]), np.array([1.0]), np.array([1.0]))[0, 0] > 0


def test_cutoffs_and_regions():
    co = sfpg_cutoffs(0.5, 0.1, 0.057)
    assert abs(co["q_cutoff"] - cutoff_energy(0.5, 0.1, 0.057) / 0.057) < 1e-12
    qc = co["q_cutoff"]
    assert classify_pair_region(10, 10, qc) == "primary"
    assert classify_pair_region(0.8 * qc, 0.9 * qc, qc) == "secondary"
    assert classify_pair_region(1.2 * qc, 5, qc) == "beyond"


def test_angles_reduce_to_cherenkov():
    q, w0, n, n0 = 10, 0.5, 1.0, 0.98          # ionized gas: the pump is the faster wave (n0 < n)
    ang = pair_emission_angle(q * w0 / 2, q, w0, n, n0)
    assert ang["degenerate"] and ang["allowed"]
    assert abs(ang["theta"] - cherenkov_angle(n0, n)["theta"]) < 1e-12 and ang["theta"] > 0.1
    assert not cherenkov_angle(1.05, 1.0)["phase_matched"]          # pump slower: no matching angle exists
    off = pair_emission_angle(4 * w0, q, w0, n, n0)
    assert off["allowed"] and abs(off["theta"] - ang["theta"]) > 1e-3


def test_biphoton_state_and_heralding():
    sym, brk = _sym(), _broken()
    eta = np.arange(2.0, 12.01, 0.1)
    cen = sym.stripe_census(eta, [4, 6, 8, 10])
    assert cen["n_stripes"] >= 3 and cen["schmidt_number"] > 5 and cen["entanglement_entropy"] > 2
    h, hb = sym.heralded_photon(eta, 3.0), brk.heralded_photon(eta, 3.0)
    assert abs(h["comb_spacing"] - 2.0) < 1e-9 and abs(h["train_period"] - h["drive_period"] / 2) < 1e-9
    assert abs(hb["comb_spacing"] - 1.0) < 1e-9 and abs(hb["train_period"] - hb["drive_period"]) < 1e-9
    js = sym.joint_spectral_amplitude(eta, q_only=[8])
    assert js["stripes"] == [8] and abs(np.linalg.norm(js["jsa"]) - 1) < 1e-12


def test_hom_dip():
    sym = _sym()
    eta = np.arange(2.0, 12.01, 0.1)
    delays = np.linspace(-4, 4, 41)
    hom = sym.hom_coincidence(eta, delays)
    assert abs(hom["zero_delay"]) < 1e-9 and hom["dip_depth"] > 0.9
    assert hom["coincidence"].max() > 0.4                            # plateau approaches one half
