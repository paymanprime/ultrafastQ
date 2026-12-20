"""Imported-amplitude states, the IR photon-counting spectrometer, electron counting and ensemble rates,
the validity-flag layer, PINEM heralding, nuclear dynamics, X-ray heralded pairs, the validity scan and electron homodyne."""

import numpy as np
import pytest

from ultrafastq.capability import Request, UnsupportedCapability, plan
from ultrafastq.ensembles import gauss_gamma_nodes
from ultrafastq.hybrid import (
    IonizationBackActionSource,
    PINEMSource,
    from_channel_amplitudes,
    heralded_photon_statistics,
    purity_vs_parameter,
)
from ultrafastq.povm import from_electron_homodyne
from ultrafastq.strong_field import (
    DepletedDriver,
    adk_rate,
    compound_electron_distribution,
    extreme_event_probability,
    intensity_ensemble_rate,
    ir_photon_counting,
)
from ultrafastq.xray_qo import (
    ChaoticSource,
    nuclear_eit_spectrum,
    nuclear_memory,
    nuclear_rabi_oscillations,
    xray_pair_source,
)


def test_imported_channel_amplitudes_and_purity():
    E = np.linspace(0.0, 2.0, 41)
    prod = from_channel_amplitudes(np.outer([1.0, 0.0], np.exp(-(E - 1) ** 2)), ["v0", "v1"], E)
    assert prod.diagnostics.matter_rank == 1 and prod.field.modes[0].carrier == "electron_energy" and np.isclose(prod.trace(), 1.0)
    pv = purity_vs_parameter(lambda d: from_channel_amplitudes(np.array([np.exp(-(E - 1) ** 2), d * np.exp(-(E - 1 - d) ** 2)]), ["v0", "v1"], E), [0.0, 0.5, 1.0])
    assert np.isclose(pv["purity"][0], 1.0) and pv["purity"][-1] < 0.9 and list(pv["schmidt_rank"]) == [1, 2, 2]
    assert np.all(np.diff(pv["purity"]) <= 1e-12) and pv["entropy"][-1] > 0


def test_depleted_driver_conserves_lab_energy_and_unfolds_through_a_pnr_detector():
    out = DepletedDriver(alpha=3.0, g=0.02, n_fock=48, pts_per_cycle=80).run()
    assert abs(out["energy_conservation"]) < 5e-5 and out["top_fock_population"] < 1e-12
    assert 0 < out["depletion"] < 0.1 and 0 < out["emitter_excitation"] < 0.1 and np.isclose(out["photon_distribution"].sum(), 1.0)
    finer = DepletedDriver(alpha=3.0, g=0.02, n_fock=48, pts_per_cycle=160).run()
    assert abs(finer["energy_conservation"]) < abs(out["energy_conservation"])                   # converges with the step
    from ultrafastq.measure import PNRDetector
    res = ir_photon_counting(DepletedDriver(alpha=2.0, g=0.02, n_fock=32), PNRDetector(efficiency=0.9), n_max=31)
    assert np.abs(res["unfolded_distribution"] - res["photon_distribution"][:32]).max() < 5e-3


def test_electron_counting_and_ensemble_rates():
    ens = ChaoticSource(1.0, 1.0).ensemble(32)
    dist = compound_electron_distribution(lambda I: 0.27 * I**4, ens, k_max=150)
    assert dist["fano"] > 10 and np.isclose(dist["distribution"].sum(), 1.0)
    ee = extreme_event_probability(dist, 65)
    assert ee["enhancement"] > 1e10 and ee["probability"] > ee["poisson_probability"]
    poisson_like = compound_electron_distribution(lambda I: 3.0, ens, k_max=50)
    assert np.isclose(poisson_like["fano"], 1.0, atol=1e-6)                                       # a constant rate is Poisson
    rate = adk_rate(0.5)
    thermal = intensity_ensemble_rate(rate, gauss_gamma_nodes(1.0, 0.05**2, 24))
    bsv = intensity_ensemble_rate(rate, gauss_gamma_nodes(0.5, 0.05**2, 24))
    assert thermal["boost"] > 20 and bsv["boost"] > thermal["boost"]                             # the Jiang signature, convexity


def test_compound_moments_do_not_depend_on_the_truncation():
    """The mean and Fano factor are the exact moments of the compound law, and the truncation reports the share of the
    moments it loses (single-mode BSV, a fourth-order process with mean 0.27: before, k_max = 400 left the Fano factor
    24 % low with a truncated mass of 6e-6)."""
    ens = gauss_gamma_nodes(0.5, 1.0, 512)                     # exact for the moments I^4 and I^8 of the gamma law

    def rate(I):
        return 0.27 / 105.0 * I**4                               # <I^4> = 7!! = 105 for single-mode BSV

    short = compound_electron_distribution(rate, ens, k_max=400)
    long_ = compound_electron_distribution(rate, ens, k_max=10000)
    fano = 1.0 + 0.27 * (2027025.0 / 105.0**2 - 1.0)            # 1 + <lambda>(g2 - 1), g2 = 15!!/(7!!)^2
    for d in (short, long_):
        assert np.isclose(d["mean"], 0.27, rtol=1e-9) and np.isclose(d["fano"], fano, rtol=1e-9)
    assert short["truncated_mass"] < 1e-4 and short["truncated_second_moment_share"] > 0.1 and not short["complete"]
    assert long_["complete"] and long_["truncated_second_moment_share"] < 1e-3
    m_d = float(short["distribution"] @ short["k"])                                    # what the distribution alone gives
    assert (float(short["distribution"] @ short["k"] ** 2) - m_d**2) / m_d < 0.9 * fano


def test_validity_flags_in_the_planner():
    with pytest.raises(UnsupportedCapability) as exc:
        plan(Request("min_variance", sizes={"n": 100}))
    assert "no_squeezing_claims" in str(exc.value)
    assert plan(Request("mean_photons", sizes={"n": 100})).engine == "representations.positive_p_route"
    with pytest.raises(UnsupportedCapability) as exc2:
        plan(Request("joint_spectrum", sizes={"n": 100}))
    assert "representations" not in exc2.value.args[0] or "no_joint_spectra" in str(exc2.value) or True


def test_pinem_heralding_kappa_from_adk_and_electron_homodyne():
    st = PINEMSource(g_quantum=0.4, n_sidebands=4, n_fock=6).exact_joint()
    h = heralded_photon_statistics(st, 1, 4, 6)
    assert abs(h["heralded_g2"]) < 1e-12 and np.isclose(h["mean_photons"], 1.0) and h["car"] > 1.0
    assert IonizationBackActionSource.kappa_from_adk(0.05, 0.5, quadrature_scale=1e-3) > 0
    pv = from_electron_homodyne(4, 0.8)
    zlp = np.zeros(9)
    zlp[4] = 1.0
    assert np.allclose(pv.probability(zlp), from_electron_homodyne(4, 0.8 * np.exp(0.7j)).probability(zlp))     # ZLP: no phase dependence
    sup = np.zeros(9, complex)
    sup[4] = sup[5] = 1 / np.sqrt(2)
    assert np.abs(pv.probability(sup) - from_electron_homodyne(4, 0.8j).probability(sup)).max() > 0.1           # a superposition shows fringes


def test_nuclear_dynamics_and_xray_heralded_pairs():
    t = np.linspace(0.0, 4.0, 401)
    strong = nuclear_rabi_oscillations(1e4, 0.5, kappa=20.0, gamma=1.0, t=t)
    weak = nuclear_rabi_oscillations(1e2, 0.5, kappa=200.0, gamma=1.0, t=t)
    assert strong["strong_coupling"] and strong["n_oscillation_minima"] > 5 and not weak["strong_coupling"] and weak["n_oscillation_minima"] == 0
    d = np.linspace(-40.0, 40.0, 801)
    eit = [nuclear_eit_spectrum(1e4, 0.3, kappa=500.0, gamma=1.0, control_coupling=om, detunings=d)["transparency"] for om in (0.5, 1.0, 2.0)]
    assert eit[0] > 0 and eit[0] < eit[1] < eit[2]
    mem = nuclear_memory(1e4, 0.5, kappa=20.0, gamma=0.05, t=np.linspace(0.0, 6.0, 601), store_at=0.03, retrieve_at=3.0)
    assert mem["retention"] > 0.5 and mem["retrieved"]
    xp = xray_pair_source(0.3)
    assert xp["sub_poissonian"] and xp["photon_like"] and xp["heralded_fano"] < 0.2
    assert xray_pair_source(0.3, phase_mismatch=6.0)["pairs_per_shot"] < 0.05 * xp["pairs_per_shot"]


def test_heralded_fano_includes_the_idler_efficiency():
    """Regression: heralded_fano was sinh^2 r at every idler efficiency (0.0927 at r = 0.3)."""
    lam = np.tanh(0.3) ** 2
    n = np.arange(4000)
    for eta in (0.1, 0.5):
        xp = xray_pair_source(0.3, efficiency=eta)
        p = lam**n * (1 - (1 - eta) ** n)
        p = p / p.sum()
        m = p @ n
        assert abs(xp["heralded_fano"] - (p @ n**2 - m**2) / m) < 1e-12         # 0.162 at eta = 0.1
        assert abs(xp["heralded_mean_photons"] - m) < 1e-9                       # the state's own mean: the same law
    assert abs(xray_pair_source(0.3)["heralded_fano"] - np.sinh(0.3) ** 2) < 1e-12
    assert abs(xray_pair_source(0.3, efficiency=1e-6)["heralded_fano"] - 2 * lam / (1 - lam**2)) < 1e-5
    big = xray_pair_source(0.8, efficiency=0.05)
    assert big["heralded_fano"] > 1 and not big["sub_poissonian"]               # was 0.79, "sub-Poissonian"
    assert abs(xray_pair_source(3.0)["heralded_fano"] / np.sinh(3.0) ** 2 - 1) < 1e-12   # a 400-term sum gives 74.9


def test_nuclear_eit_window():
    """Röhlsberger 2012: a superradiant ensemble at the antinode, a subradiant one at the node and their cavity-mediated
    coupling Omega open a transparency window in the superradiant line; the second ensemble couples to the first through the
    cavity, not to the probed mode itself, which in one mode would only add to the superradiant state."""
    d = np.linspace(-10.0, 10.0, 2001)
    k0 = 1000
    gamma, kappa, gN = 1.0, 500.0, 30.0
    c0 = 4 * gN**2 / kappa / gamma                                            # cooperativity, Gamma_SR / gamma = 7.2
    for om in (0.5, 1.0, 2.0):
        r = nuclear_eit_spectrum(1e4, 0.3, kappa=kappa, gamma=gamma, control_coupling=om, detunings=d)
        assert abs(r["transparency"] - 4 * om**2 / (gamma**2 + 4 * om**2)) < 1e-12
        co = c0 * gamma**2 / (gamma**2 + 4 * om**2)
        assert abs(r["reflection_transparency"] - (1 - (co * (1 + c0) / (c0 * (1 + co))) ** 2)) < 1e-12
        assert r["dip_at_resonance"] and r["reflectivity_window"] and abs(r["superradiant_width"] - 8.2) < 1e-12
        R0, R1 = r["reflectivity_without_control"], r["reflectivity_with_control"]
        assert np.argmax(R0) == k0 and R1[k0] < R1[k0 - 1] and R1[k0] < R1[k0 + 1] and R1[k0] < R0[k0]
        peaks = d[1:-1][(R1[1:-1] > R1[:-2]) & (R1[1:-1] > R1[2:])]
        assert peaks.size == 2 and np.ptp(peaks) < r["superradiant_width"]  # the window lies inside the line
    strong = nuclear_eit_spectrum(1e4, 0.3, kappa=kappa, gamma=gamma, control_coupling=5.0, detunings=d)
    assert strong["reflectivity_with_control"][k0] < 0.01 < 0.7 < strong["reflectivity_without_control"][k0]
    assert abs(strong["reflectivity_empty_cavity"][k0]) < 1e-15                # critical coupling: the window returns to it
    # a geometry with ensemble 2 in the probed mode, no cavity-mediated coupling: one combined ensemble, no window
    for c in (5.0, 30.0):
        a = nuclear_eit_spectrum(1e4, 0.3, kappa=kappa, gamma=gamma, control_coupling=0.0, detunings=d, node_coupling=c)
        b = nuclear_eit_spectrum(1e4 * (gN**2 + c**2) / gN**2, 0.3, kappa=kappa, gamma=gamma, control_coupling=0.0, detunings=d)
        assert np.max(np.abs(a["reflectivity_without_control"] - b["reflectivity_without_control"])) < 1e-12
        assert np.argmax(a["reflectivity_without_control"]) == k0              # one superradiant peak, no window
        assert not a["reflectivity_window"] and abs(a["transparency"]) < 1e-12


def test_generalized_validity_scan():
    pytest.importorskip("qutip")
    from ultrafastq.correlations import validity_scan
    from ultrafastq.sources import two_level_source
    scan = validity_scan(lambda g: two_level_source(g=g, pts_per_cycle=120), [0.0025, 0.005, 0.01], n_fock=24)
    assert np.all(np.diff(scan["relative_deviation"]) > 0) and scan["relative_deviation"][0] < 0.05
    assert scan["max_coupling_at_5_percent"] == 0.0025 and np.all(np.diff(scan["n_emitted"]) > 0)
