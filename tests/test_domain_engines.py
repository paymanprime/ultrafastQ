"""Domain engines assembled on the cores, and the report card (coverage matrix, escape log)."""

import numpy as np
import pytest

from ultrafastq.applications import etpa_detectability, key_rate_with_ceiling, plob_ceiling, tmsv_channel_key_rate
from ultrafastq.atom_optics import (
    FourWaveMixingSource,
    MatterWaveTwinBeams,
    light_atom_dictionary,
    noise_reduction_factor,
    number_difference_variance,
)
from ultrafastq.benchmarks import core_fingerprint, coverage_matrix, escape_log
from ultrafastq.chiral_qhhg import polarization_husimi_ensemble
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ultrafastq.structured_light import (
    bicircular_allowed_harmonics,
    chirality_distribution,
    degree_of_chirality,
    maximally_chiral,
    polarization_ensemble_from_husimi,
)
from ultrafastq.symmetry import FieldComponent, breaking_witness, selection_rules, symmetry_from_field
from ultrafastq.xray_qo import ChaoticSource, hbt_contrast, mode_number_from_contrast


def test_symmetry_engine_reproduces_the_hardcoded_rules_and_generalizes():
    for r in (2, 3, 4):
        rules = selection_rules(symmetry_from_field([FieldComponent(1, +1), FieldComponent(r, -1)]), 40)
        ref = bicircular_allowed_harmonics(40, r=r)
        assert rules["allowed"] == list(ref["allowed"]) and all(rules["helicity"][q] == ref["helicity"][q] for q in ref["allowed"])
    assert selection_rules(symmetry_from_field([FieldComponent(1, 0)]), 9)["allowed"] == [1, 3, 5, 7, 9]
    assert selection_rules(symmetry_from_field([FieldComponent(1, +1)]), 9)["allowed"] == [1]
    crystal = symmetry_from_field([FieldComponent(1, +1)], crystal_order=6)
    assert selection_rules(crystal, 16)["allowed"] == [1, 5, 7, 11, 13]
    w = breaking_witness(crystal, {1: 1.0, 3: 0.1, 5: 0.5, 7: 0.4})
    assert np.isclose(w["forbidden_fraction"], 0.1 / 2.0) and w["forbidden_orders"] == [3]
    with pytest.raises(ValueError):
        symmetry_from_field([])


def test_linear_emission_requires_a_reflection_that_the_field_keeps():
    """Orders with both helicities are linearly polarized only when the field keeps an in-plane reflection, alone or
    with a time shift: linear colours along one axis, or along two perpendicular axes with m/g even on one and odd on
    the other (w along x with 2w along y). Colours along x and y at w and 3w, or at 45 degrees, keep none, and their
    harmonics are elliptical in general (None). The three-dimensional group finds the same reflections."""
    from ultrafastq.symmetry import dynamical_symmetry_group
    x, y = np.eye(3)[:2]

    def colour(m, theta):
        """A linear colour at the angle theta, as its two circular parts with a common phase."""
        ph = np.exp(0.3j * m)
        return [FieldComponent(m, +1, ph * np.exp(-1j * theta)), FieldComponent(m, -1, ph * np.exp(1j * theta))]

    def keeps_a_reflection(colours):
        group = dynamical_symmetry_group([(m, np.exp(0.3j * m) * (np.cos(th) * x + np.sin(th) * y)) for m, th in colours])
        return any(not g["proper"] and abs(g["R"][2, 2] - 1.0) < 1e-9 for g in group)

    q = np.pi / 2
    cases = {"w x, 3w x": ([(1, 0.0), (3, 0.0)], True), "w x, 3w y": ([(1, 0.0), (3, q)], False),
             "w x, 2w y": ([(1, 0.0), (2, q)], True), "w y, 2w x": ([(1, q), (2, 0.0)], True),
             "w x, 2w at 45": ([(1, 0.0), (2, q / 2)], False), "w, 3w at 30": ([(1, q / 3), (3, q / 3)], True),
             "2w x, 4w y": ([(2, 0.0), (4, q)], True), "2w x, 6w y": ([(2, 0.0), (6, q)], False),
             "w x, 4w y": ([(1, 0.0), (4, q)], True), "w x, 2w y, 3w x": ([(1, 0.0), (2, q), (3, 0.0)], True),
             "w x, 2w y, 4w x": ([(1, 0.0), (2, q), (4, 0.0)], False), "w x, 3w y, 5w x": ([(1, 0.0), (3, q), (5, 0.0)], False)}
    for name, (colours, mirror) in cases.items():
        sym = symmetry_from_field([c for m, th in colours for c in colour(m, th)])
        assert sym.linear_emission == mirror == keeps_a_reflection(colours), name
        both = {h for h in sym.allowed_orders(8).values()}
        assert both == ({0} if mirror else {None}), name
    crossed = symmetry_from_field(colour(1, 0.0) + colour(3, q))
    assert crossed.kind == "rotational" and crossed.order == 2 and sorted(crossed.allowed_orders(9)) == [1, 3, 5, 7, 9]
    assert symmetry_from_field([FieldComponent(1, +1), FieldComponent(1, -1, -1.0), FieldComponent(3, 0)]).linear_emission is False
    assert symmetry_from_field([FieldComponent(1, 0, -1.0), FieldComponent(3, 0, 2.0)]).kind == "linear"
    assert symmetry_from_field([FieldComponent(1, +1), FieldComponent(1, -1, 0.5)]).kind == "elliptical"
    assert symmetry_from_field([FieldComponent(1, +1), FieldComponent(2, -1)]).kind == "bicircular"


def test_two_counter_rotating_parts_of_one_colour_emit_both_helicities():
    """r = 1: a linearly polarized field; every odd order has both channels and helicity 0, as the engine gives."""
    rule = bicircular_allowed_harmonics(9, r=1)
    engine = symmetry_from_field([FieldComponent(1, +1), FieldComponent(1, -1)]).allowed_orders(9)
    assert rule["allowed"] == [1, 3, 5, 7, 9] == sorted(engine)
    assert rule["helicity"] == engine == {q: 0 for q in (1, 3, 5, 7, 9)}


def _orders_from_group(components, q_max, **kw):
    """{q: in-plane channel dimension} for an achiral medium, from the three-dimensional dynamical symmetry group."""
    from ultrafastq.symmetry import channel_dimension, dynamical_symmetry_group
    x, y = np.eye(3, dtype=complex)[:2]
    vec = {+1: (x + 1j * y) / np.sqrt(2), -1: (x - 1j * y) / np.sqrt(2), 0: x}
    group = dynamical_symmetry_group([(c.harmonic, vec[c.helicity]) for c in components], **kw)
    dims = {q: channel_dimension(group, q, medium="achiral") for q in range(1, q_max + 1)}
    return {q: n for q, n in dims.items() if n > 0}


def test_symmetry_engine_co_rotating_multicolour_linear_and_common_factor():
    """Regression: co-rotating colours were given C_inf (q = 1 only), every all-linear field the half-cycle symmetry
    (odd orders only, also for omega + 2 omega), and (2 omega, 4 omega) the orders 3k +- 1."""
    F = FieldComponent
    co = selection_rules(symmetry_from_field([F(1, +1), F(2, +1)]), 12)
    assert co["allowed"] == list(range(1, 13)) and all(h is None for h in co["helicity"].values())   # both helicities
    lin = selection_rules(symmetry_from_field([F(1, 0), F(2, 0)]), 12)
    assert lin["allowed"] == list(range(1, 13)) and set(lin["helicity"].values()) == {0}             # linear, all orders
    assert selection_rules(symmetry_from_field([F(1, 0), F(3, 0)]), 12)["allowed"] == [1, 3, 5, 7, 9, 11]
    pair = selection_rules(symmetry_from_field([F(2, +1), F(4, -1)]), 16)
    assert pair["allowed"] == [2, 4, 8, 10, 14, 16] and pair["period_divisor"] == 2 and pair["order"] == 3
    assert [pair["helicity"][q] for q in pair["allowed"]] == [1, -1, 1, -1, 1, -1]
    assert selection_rules(symmetry_from_field([F(1, +1), F(3, +1)]), 9)["allowed"] == [1, 3, 5, 7, 9]  # C_2 survives
    # the three-dimensional group engine gives the same orders, with a 2D channel where both helicities are free
    for comps in ([F(1, +1), F(2, +1)], [F(1, 0), F(2, 0)], [F(2, +1), F(4, -1)], [F(1, +1), F(3, +1)], [F(1, 0), F(3, 0)],
                  [F(1, +1), F(2, -1)], [F(1, +1), F(3, -1)], [F(2, +1), F(3, -1)], [F(1, +1), F(4, +1)], [F(1, 0)],
                  [F(1, +1)]):
        rules = selection_rules(symmetry_from_field(comps), 12)
        group = _orders_from_group(comps, 12, max_order=6, time_steps=60)
        assert sorted(group) == rules["allowed"], comps
        assert all(group[q] == (2 if rules["helicity"][q] is None else 1) for q in group), comps
    # a crystal enters the lattice for any field: a C_3 crystal lets a linear drive emit even orders
    assert selection_rules(symmetry_from_field([F(1, 0)], crystal_order=3), 4)["allowed"] == [1, 2, 3, 4]


def test_chirality_density_and_its_distribution_under_quantum_fluctuations():
    assert np.isclose(degree_of_chirality([1, 1j]), 1.0) and np.isclose(degree_of_chirality([1, -1j]), -1.0)
    assert abs(degree_of_chirality([1, 0])) < 1e-15 and np.isclose(degree_of_chirality([1, 0.5j]), 0.8)
    assert maximally_chiral()["degree"] == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    bright = polarization_ensemble_from_husimi(polarization_husimi_ensemble(30.0, 0.0, n_samples=3000, rng=rng))
    dim = polarization_ensemble_from_husimi(polarization_husimi_ensemble(1.5, 0.0, n_samples=3000, rng=rng))
    db, dd = chirality_distribution(bright), chirality_distribution(dim)
    assert abs(db["mean"]) > 0.99 and db["std"] < dd["std"] and dd["wrong_sign_fraction"] >= db["wrong_sign_fraction"]


def test_atom_optics_is_carrier_blind_and_reports_the_right_observable():
    r = 0.6
    atoms = MatterWaveTwinBeams(collision_coupling=r, density=1.0, time=1.0).state()
    photons = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))
    assert atoms.modes[0].carrier == "atom" and np.isclose(atoms.log_negativity([0]), photons.log_negativity([0]))
    assert np.isclose(atoms.log_negativity([0]), 2 * r / np.log(2))
    nd = number_difference_variance(atoms)
    assert nd["sub_poissonian"] and abs(nd["nrf"]) < 1e-12
    assert np.isclose(noise_reduction_factor(atoms, 0.6)["nrf"], 0.4)                    # 1 - eta
    # the pairs are made at the mean-field energy g n: the gain is linear in the density
    assert np.isclose(MatterWaveTwinBeams(collision_coupling=0.2, density=2.0, time=2.5).gain_parameter(), 1.0)
    assert np.isclose(MatterWaveTwinBeams(density=4.0).gain_parameter(),
                      4.0 * MatterWaveTwinBeams(density=1.0).gain_parameter())
    fwm = FourWaveMixingSource(rabi=1.0, detuning=1.0, optical_depth=10.0)
    assert np.isclose(fwm.cascaded(3).modes[0].meta["gain"], 3 * fwm.gain_parameter())
    assert "NOT two-quadrature squeezing" in light_atom_dictionary()["reported squeezing"]["atoms"]


def test_the_photon_law_of_a_chaotic_source_is_not_renormalized_on_a_short_window():
    """A cutoff that does not hold the law is refused, as fel_photon_statistics refuses it; the window on request."""
    from ultrafastq.xray_qo import fel_photon_statistics
    one = ChaoticSource(1.0, 50.0)
    with pytest.raises(ValueError, match="leaves out 0.14 of the probability") as exc:
        one.photon_distribution(100)
    with pytest.raises(ValueError, match="leaves out 0.14"):
        fel_photon_statistics("sase", 50.0, 1, 100)
    need = int(str(exc.value).split("n_max >= ")[1].split(",")[0])
    p = one.photon_distribution(need)
    n = np.arange(p.size)
    assert abs(p.sum() - 1) < 2e-6 and abs(p @ n / 50.0 - 1) < 1e-4 and abs((p @ (n * (n - 1))) / (p @ n) ** 2 - 2.0) < 1e-3
    head = one.photon_distribution(100, truncate=True)                       # the source's probabilities, as they are
    assert np.allclose(head, p[:101], rtol=1e-12, atol=0) and abs(head.sum() - (1 - (50.0 / 51.0) ** 101)) < 1e-12
    assert np.allclose(head, (50.0 / 51.0) ** np.arange(101) / 51.0, rtol=1e-10)
    eight = ChaoticSource(8.0, 20.0)
    assert np.allclose(eight.photon_distribution(400), fel_photon_statistics("sase", 20.0, 8, 400)["pn"], rtol=1e-10, atol=1e-300)


def test_chaotic_source_statistics_and_the_contrast_inversion():
    src = ChaoticSource(8.0, 1e4)
    p = src.photon_distribution(60000)
    n = np.arange(p.size)
    assert np.isclose((p @ (n * (n - 1))) / (p @ n) ** 2, 1 + 1 / 8, atol=1e-6) and np.isclose(p @ n, 1e4, rtol=1e-6)
    poisson_like = ChaoticSource(1e6, 100.0).photon_distribution(400)
    m = np.arange(401)
    assert abs((poisson_like @ (m * (m - 1))) / (poisson_like @ m) ** 2 - 1.0) < 1e-5
    x = np.linspace(1e-3, 6e4, 4000)
    assert np.isclose(np.trapezoid(x * src.intensity_distribution(x), x), 1e4, rtol=1e-3)
    assert np.isclose(hbt_contrast(src, resolution_modes=2.0)["contrast"], 1 / 16)
    inv = mode_number_from_contrast(1 / 16, resolution_modes=2.0)
    assert np.isclose(inv["n_modes"], 8.0) and np.isclose(inv["resolution_bias"], 8.0)


def test_seeded_light_has_the_lower_contrast():
    """Regression: the note said that a seeded FEL has fewer modes, hence a higher contrast; seeded light approaches
    laser statistics, and its measured contrast (0.035) is below SASE's (0.12)."""
    from ultrafastq.xray_qo import seeded_vs_sase
    cmp = seeded_vs_sase(ChaoticSource(1 / 0.035, 1e4), ChaoticSource(1 / 0.12, 1e4))
    assert cmp["seeded_closer_to_laser"] and abs(cmp["contrast_ratio"] - 0.035 / 0.12) < 1e-12
    assert "lower than SASE" in cmp["note"] and "fewer" not in cmp["note"]
    assert not seeded_vs_sase(ChaoticSource(2.0, 1e4), ChaoticSource(8.0, 1e4))["seeded_closer_to_laser"]


def test_ensemble_nodes_give_moments_exactly_but_not_the_count_tail():
    """The documented limit of ChaoticSource.ensemble: 24 nodes average polynomials exactly, but the tail of a count
    distribution of a single-mode source under a two-photon law needs about 160."""
    from scipy import integrate, stats

    from ultrafastq.strong_field import compound_electron_distribution

    def law(i):
        return 2.0 * i**2

    exact = integrate.quad(lambda i: np.exp(-i) * stats.poisson.pmf(25, law(i)), 0, np.inf, limit=500, epsabs=0, epsrel=1e-12)[0]
    e24 = ChaoticSource(1.0, 1.0).ensemble(24)
    assert abs(e24.average(lambda m: m["intensity"] ** 6) / 720.0 - 1) < 1e-10           # <I^6> = 6! for one mode
    d24 = compound_electron_distribution(law, e24, k_max=3000)
    d160 = compound_electron_distribution(law, ChaoticSource(1.0, 1.0).ensemble(160), k_max=3000)
    assert abs(d24["mean"] - 4.0) < 1e-12 and abs(d24["distribution"][25] / exact - 1) > 0.3
    assert abs(d160["distribution"][25] / exact - 1) < 1e-4


def test_pair_source_reduces_to_the_kernel_route_on_one_mode():
    pytest.importorskip("qutip")
    from ultrafastq.benchmarks import two_level_emission_fock_oracle
    from ultrafastq.gaussian_multimode import joint_harmonic_state_from_kernel
    from ultrafastq.gaussian_multimode.harmonics import _complex_moments
    from ultrafastq.qhhg import PairSource, single_mode_limit
    o = two_level_emission_fock_oracle(g=0.0025, pts_per_cycle=120)
    src = PairSource(o["d_mean"], o["kernel"], o["t"], o["omega_c"], [1, 2, 3], 0.0025)
    xi = src.pair_amplitude()
    assert xi.shape == (3, 3) and np.allclose(xi, xi.T)
    _, _, m2 = _complex_moments(joint_harmonic_state_from_kernel(o["d_mean"], o["kernel"], o["t"], [o["omega_c"]], coupling=0.0025))
    assert abs(single_mode_limit(src, 1)["pair_moment"] - m2[0, 0]) < 1e-15
    assert src.pair_rate()["pairs_per_shot"] < 1e-2 * src.pair_rate()["degenerate_pairs_per_shot"]   # no cross-frequency pairs
    assert src.joint_schmidt(3).K == pytest.approx(1.0, abs=1e-3)
    assert src.pair_entanglement([0]) >= 0.0


def test_integrity_checks_plob_and_etpa():
    for eta in (0.9, 0.5, 0.1):
        out = key_rate_with_ceiling(tmsv_channel_key_rate(1.0, eta)["key_rate"], eta)
        assert 0 < out["fraction_of_ceiling"] < 1 and np.isclose(out["plob_ceiling"], plob_ceiling(eta))
    with pytest.raises(ValueError):
        key_rate_with_ceiling(2.0, 0.5)
    d = etpa_detectability(1e-3, flux=1e6, background_rate=50.0, efficiency=0.3, integration_time=3600,
                           published_upper_bounds={"bound": 1e-4})
    assert d["detectable"] and d["exceeds_published_bound"] and d["time_for_significance"] < 3600
    weak = etpa_detectability(1e-9, flux=1e6, background_rate=50.0, efficiency=0.3, integration_time=3600)
    assert not weak["detectable"] and weak["time_for_significance"] > 3600 and not weak["exceeds_published_bound"]


def test_report_card_is_generated_and_the_core_is_unchanged_by_the_engines():
    fp = core_fingerprint()
    assert len(fp) > 40 and all(len(v) == 64 for v in fp.values())
    same = escape_log(fp, fp)
    assert same["n_escapes"] == 0 and same["registrations"] == []
    changed = dict(fp)
    key = next(k for k in changed if k.startswith("modes/"))
    changed[key] = "0" * 64
    assert escape_log(fp, changed)["n_escapes"] == 1
    reg = dict(fp)
    reg["capability.py"] = "0" * 64
    assert escape_log(fp, reg)["n_escapes"] == 0 and reg and escape_log(fp, reg)["registrations"] == ["capability.py"]
    table = coverage_matrix()
    assert "qhhg.PairSource" in table and "atom_optics.MatterWaveTwinBeams" in table and "| Engine |" in table
