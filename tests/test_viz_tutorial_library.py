"""The library work the tutorials need, gaps G1-G7. Each test checks a number the drawing prints against its library
call or a closed form, not only that it draws: the layer-0 cards, electrons as a beam, states as sources, elements
modelled by functions, the new cards, the composer's run values, and the views corrected or extended for the notebooks."""

import math

import numpy as np
import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.utils import HARTREE_EV, intensity_wcm2_to_E0_au  # noqa: E402
from ultrafastq.viz.adapters import main_card, registry, scene_of  # noqa: E402
from ultrafastq.viz.adapters.examples import example_object  # noqa: E402
from ultrafastq.viz.adapters.layer0 import LAYER0  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def params(scene):
    """The printed parameters of a mechanism scene, by their text."""
    return [lab.text for lab in scene.parameters]


def computed(scene, start):
    return next(lab for lab in scene.parameters if lab.text.startswith(start))


def series(scene, panel, kind=None, index=0):
    found = [s for s in scene.panel(panel).series if kind is None or s.kind == kind]
    return found[index]


# ---------------------------------------------------------------------------------------------------------------------
# G1: layer 0, G5: the new cards
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", sorted(p for p, (d, _) in LAYER0.items() if d == "adapter"))
def test_every_layer0_card_builds_from_its_example_and_validates(path):
    entry = registry()[path]
    obj = example_object(entry.example)
    scene = scene_of(obj)
    scene.validate()
    assert scene.layout == "card" and scene.description


@pytest.mark.parametrize("path", ["ultrafastq.povm.electron_spectrometer.ElectronSpectrometer",
                                  "ultrafastq.atto_interferometry.eos_detection.BalancedDetector",
                                  "ultrafastq.qedhhg.cylindrical.CylindricalAtom",
                                  "ultrafastq.sources.collective.CollectiveSource",
                                  "ultrafastq.qedhhg.mode_chain.MultimodeQEDChain",
                                  "ultrafastq.propagation.maxwell_bloch.MaxwellBlochMedium"])
def test_the_new_cards_draw_their_examples(path):
    entry = registry()[path]
    scene = scene_of(example_object(entry.example))
    scene.validate()
    assert main_card(scene).layout == "card"                        # a card, or a grid of cards (CollectiveSource)


def test_a_pulse_card_prints_its_intensity_from_its_field():
    from ultrafastq.tdse3d import LibraryPulse
    from ultrafastq.utils import E0_au_to_intensity_wcm2
    scene = scene_of(LibraryPulse(0.0534, 0.057, 4.0))
    texts = [lab.text for lab in scene.labels()]
    want = f"{E0_au_to_intensity_wcm2(0.0534):.3g}"
    assert any(want in t and "W/cm²" in t for t in texts), texts


# ---------------------------------------------------------------------------------------------------------------------
# G2, G3, G4, G6: electrons, states, modelled elements, run values
# ---------------------------------------------------------------------------------------------------------------------

def test_an_engine_gives_electrons_to_an_electron_spectrometer():
    from ultrafastq.povm import ElectronSpectrometer
    from ultrafastq.tdse3d import LibraryPulse
    eng = example_object(registry()["ultrafastq.tdse3d.solver.TDSE3D"].example)
    s = viz.setup(LibraryPulse(0.0534, 0.057, 4.0), eng, ElectronSpectrometer(efficiency=0.8))
    carried = {b.carries for b in s.scene().beams}
    assert "electron" in carried


def test_a_state_is_a_source_with_its_own_numbers():
    from ultrafastq.states import GaussianState
    r = 0.5
    st = GaussianState.squeezed_vacuum(r)
    src = viz.sources.state(st)
    labels = {lab.text.partition(" = ")[0]: lab for lab in scene_of(src).labels()}
    assert abs(float(labels["n̄"].value) - math.sinh(r) ** 2) < 1e-12
    assert abs(float(labels["squeezing"].value) - 20 * r / math.log(10)) < 1e-9      # 10 log10 e^{2r} dB
    s = viz.setup(src, viz.optics.beam_splitter(), [viz.arm(_click()), viz.arm(_click())])
    assert any(b.carries == "quantum" for b in s.scene().beams)


def _click():
    from ultrafastq.measure import ClickDetector
    return ClickDetector()


def test_modelled_elements_name_their_function_and_refuse_what_is_not_one():
    kerr = viz.modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
                        takes=("driver",), gives=("same",), kerr_gamma=0.1807)
    labs = kerr.labels()
    assert [lab.provenance for lab in labs] == ["set"]
    assert labs[0].source == "kerr_map_ensemble.kerr_gamma" and labs[0].value == pytest.approx(0.1807)
    card = scene_of(kerr)
    card.validate()
    assert any("kerr_bsv.kerr_map_ensemble" in lab.text for lab in card.labels())
    with pytest.raises(ValueError, match="private"):
        viz.modelled("x", by="ultrafastq.kerr_bsv._private", glyph="kerr_crystal", gives=("quantum",))
    with pytest.raises(ValueError, match="names no function"):
        viz.modelled("x", by="ultrafastq.kerr_bsv.no_such_function", glyph="kerr_crystal", gives=("quantum",))
    with pytest.raises(ValueError, match="not a function"):
        viz.modelled("x", by="ultrafastq.drivers.BSVDriver", glyph="bsv_source", gives=("driver",))


def test_run_values_print_on_the_first_driver_marked_set():
    from ultrafastq.drivers import CoherentDriver
    from ultrafastq.media import GasJet
    from ultrafastq.utils import E0_au_to_intensity_wcm2
    s = viz.setup(CoherentDriver(), GasJet(0.579), run=dict(mean_E0=0.0534, omega=0.057))
    labs = [lab for e in s.scene().elements for lab in e.labels if str(lab.source).startswith("run.")]
    inten = next(lab for lab in labs if lab.source == "run.mean_E0")
    assert inten.provenance == "set" and inten.value == pytest.approx(E0_au_to_intensity_wcm2(0.0534))
    assert "run values" in (s.caption or "")                           # the legend's line about them


# ---------------------------------------------------------------------------------------------------------------------
# G7: the views corrected or extended for the notebooks
# ---------------------------------------------------------------------------------------------------------------------

def test_an_ensembles_default_view_follows_its_members():
    from ultrafastq.ensembles import Ensemble
    from ultrafastq.states import GaussianState
    from ultrafastq.viz.mechanisms.registry import default_view_name
    states = Ensemble(np.array([0.5, 0.5]), (GaussianState.squeezed_vacuum(0.3), GaussianState()), "state")
    numbers = Ensemble(np.array([0.25, 0.5, 0.25]), (0.5, 1.0, 1.5), "parameter")
    assert default_view_name(states) == "phase_space"
    assert default_view_name(numbers) == "intensity_ensemble"
    assert viz.draw(numbers).figure.viz_record["view"] == "intensity_ensemble"          # its weights


def test_click_statistics_with_dark_counts_equals_the_detector_model():
    from ultrafastq.measure import ClickDetector, multiplexed_clicks
    from ultrafastq.states import coherent_pn
    sc = viz.mechanism_scene(None, "click_statistics", kind="coherent", nbar=1.0, n_detectors=2, efficiency=0.9,
                             dark_count_prob=0.01)
    drawn = np.asarray(series(sc, "clicks").data["y"], float)
    n_max = int(math.ceil(max(40.0, 30.0 + 40.0)))
    ref = multiplexed_clicks(np.asarray(coherent_pn(1.0, n_max), float), 2,
                             ClickDetector(efficiency=0.9, dark_count_prob=0.01))
    assert np.max(np.abs(drawn - np.asarray(ref["pk"], float))) < 1e-12


def test_squeeze_buildup_with_loss_relaxes_to_the_intracavity_limit():
    pytest.importorskip("qutip")
    from ultrafastq.channels import intracavity_squeezing
    B, kappa = 0.15, 0.9
    sc = viz.mechanism_scene(None, "squeeze_buildup", B=B, kappa=kappa, t_final=6.0, n_max=40, n_t=61)
    x = 4 * B / kappa
    db = float(intracavity_squeezing(x)["squeezing_db"])
    assert abs(computed(sc, "steady state").value - db) < 1e-9
    sq = np.asarray(series(sc, "sq").data["y"], float)
    assert abs(sq[-1] - db) < 0.05 * db                                   # the trace has relaxed to it
    pn = np.asarray(series(sc, "ladder").data["y"], float)
    assert abs(pn.sum() - 1.0) < 1e-6 and pn.min() >= 0.0                # the density matrix's diagonal


def test_three_step_reads_the_ionization_potential_of_a_3d_atom():
    from ultrafastq.media import TDSEAtom3D
    from ultrafastq.tdse3d import Coulomb
    atom = TDSEAtom3D(Coulomb(1.0), grid={"l_max": 10, "dr": 0.2, "r_abs": 60.0, "width": 20.0, "dt": 0.1})
    sc = viz.mechanism_scene(atom, "three_step", intensity_wcm2=1e14, omega=0.057)
    ip = next(lab for lab in sc.parameters if lab.text.startswith("Ip"))
    assert ip.source == "TDSEAtom3D.Ip" and ip.value == pytest.approx(0.5 * HARTREE_EV)


def test_two_centre_draws_the_minimum_as_its_bracket():
    from ultrafastq.tdse3d.molecular import H2PLUS_R2
    sc = viz.mechanism_scene(None, "two_centre")
    Ip, w, R = -H2PLUS_R2["1s_sigma_g"], 0.0285, 2.0
    span = next(m for m in sc.panel("dipole").marks if m.kind == "span")
    assert span.at[0] == pytest.approx(math.pi ** 2 / (2 * R ** 2) / w)                  # Ω = k²/2 at kR = π
    assert span.at[1] == pytest.approx((Ip + math.pi ** 2 / (2 * R ** 2)) / w)           # Ω = Ip + k²/2
    assert "θ = 0" in sc.validity.model


def test_nondipole_momentum_for_linear_light_meets_the_closed_forms_in_the_tunnelling_limit():
    from ultrafastq.strong_field.nondipole import C_LIGHT, PlaneWavePulse, longitudinal_peak
    E0 = intensity_wcm2_to_E0_au(2e14)
    sc = viz.mechanism_scene(None, "nondipole_momentum", ellipticity=0.0, omega=0.0228, intensity_wcm2=2e14,
                             n_cycles=6)
    pts = series(sc, "ridge", kind="scatter").data
    pulse = PlaneWavePulse.sin2(E0, 0.0228, 6, ellipticity=0.0, defined_by="field")
    assert abs(float(pts["y"][0]) / 1e3 - longitudinal_peak(pulse, [0.0, 0.0], 0.5)) < 1e-15
    dev0 = (float(pts["y"][0]) / 1e3 - 0.5 / (3 * C_LIGHT)) / (0.5 / (3 * C_LIGHT))
    closed = computed(sc, "closed forms").value
    assert abs(dev0 - closed) < 0.05                                   # γ = 0.30: within 0.02 Ip/3c here
    p = PlaneWavePulse.sin2(E0, 0.057, 4, ellipticity=0.0, defined_by="field")
    assert viz.mechanism_scene(p, "nondipole_momentum").title.endswith("linear light")   # read from the pulse's A(t)


def test_schmidt_modes_without_the_spectrum_and_pair_generation_with_a_given_plateau():
    from ultrafastq.theory import sfpg_jsa
    sc = viz.mechanism_scene(None, "schmidt_modes", spectrum=False)
    assert [p.id for p in sc.panels] == ["weights", "shapes"]
    sc = viz.mechanism_scene(None, "pair_generation", q=3, omega0=0.4, pump_sigma=0.01, plateau_cutoff=0.9,
                             n_grid=120)
    img = series(sc, "jsa", kind="image").data
    om = np.asarray(img["x"], float) * 0.4                 # the axes are in units of ω0 = 0.4
    assert om.min() >= 0.02 * 3 * 0.4 - 1e-12 and om.max() <= 0.98 * 3 * 0.4 + 1e-12
    jsa = np.abs(np.asarray(sfpg_jsa(om, om, 3, 0.4, 0.01, plateau_cutoff=0.9)))
    z = np.asarray(img["z"], float)
    assert np.max(np.abs(z - jsa.T)) < 1e-12 or np.max(np.abs(z - jsa)) < 1e-12
    assert sc.validity.status == "inside" and not any(c.name == "q / q_c" for c in sc.validity.checks)


def test_hf_orbitals_and_tdcis_channels_take_the_notebooks_atoms():
    from ultrafastq.manybody import TDCIS, hartree_fock
    kr = hartree_fock("Kr", r_max=40.0)
    sc = viz.mechanism_scene(kr, "hf_orbitals")
    assert sc.panel("radial").title.endswith("of Kr")
    assert abs(computed(sc, "E − E(Saito)").value) < 1e-8
    split = 0.6658 / HARTREE_EV
    td = TDCIS(kr, [(4, 1)], l_max=2, spin="spin_orbital", splitting={(4, 1): split})
    sc = viz.mechanism_scene(td, "tdcis_channels")
    assert computed(sc, "fine structure of 4p").value == pytest.approx(0.6658, rel=1e-9)
    texts = [lev.label.text for lev in sc.panel("holes").levels]
    assert any(t.startswith("4p3/2⁻¹") and "measured 14.00" in t for t in texts)
    assert any(t.startswith("4p1/2⁻¹") and "measured 14.67" in t for t in texts)
    degs = {lev.label.text.split()[0]: lev.degeneracy for lev in sc.panel("holes").levels[1:]}
    assert degs == {"4p3/2⁻¹": 4, "4p1/2⁻¹": 2}


def test_vibronic_surfaces_state_their_cut_and_keep_the_search_in_the_window():
    from ultrafastq.manybody import VibronicModel
    lin = np.zeros((3, 2, 2))
    lin[0] = np.diag([0.0074, -0.0074])
    lin[1] = np.array([[0.0, 0.004], [0.004, 0.0]])
    lin[2] = np.diag([0.002, 0.002])
    model = VibronicModel(np.array([0.0, 0.0184]), np.array([0.0037, 0.0030, 0.002]), lin)
    sc = viz.mechanism_scene(model, "vibronic_surfaces", q_max=3.0)
    assert "the other mode at q = 0" in sc.panel("gap").title and "the other mode at q = 0" in sc.validity.model
    pt = next(m for m in sc.panel("gap").marks if m.kind == "point")
    assert max(abs(pt.at[0]), abs(pt.at[1])) <= 3.0 + 1e-9


def test_orbitals_draws_the_states_of_h2plus():
    from ultrafastq.tdse3d.molecular import H2PLUS_R2
    sc = viz.mechanism_scene(None, "orbitals", species="H2+")
    assert abs(computed(sc, "E(1sσg)").value - H2PLUS_R2["1s_sigma_g"]) < 5e-4
    assert abs(computed(sc, "E(2pσu)").value - H2PLUS_R2["2p_sigma_u"]) < 5e-4
    img = series(sc, "2pσu", kind="image").data
    xs, z = np.asarray(img["x"], float), np.asarray(img["z"], float)
    mid = int(np.argmin(np.abs(xs)))
    assert np.max(z[mid, :]) < 1e-6                                     # σu: a node in the plane z = 0
    assert sc.validity.status == "inside"


@pytest.mark.parametrize("ratio", [1.0, 0.8])
def test_rabbitt_paths_with_squeezed_vacuum_dressing(ratio):
    nbar = 1.0
    sc = viz.mechanism_scene(None, "rabbitt_paths", dressing="squeezed_vacuum", nbar=nbar, pathway_ratio=ratio)
    a2 = math.sqrt(nbar * (nbar + 1))                                   # |⟨a²⟩| = sinh r cosh r
    want = 2 * ratio * a2 / (nbar + ratio ** 2 * (nbar + 1))
    assert computed(sc, "visibility").value == pytest.approx(want, rel=1e-12)


def test_maxwell_bloch_draws_the_band_of_the_run_it_is_given():
    import ultrafastq.propagation.maxwell_bloch as MB
    tau = np.linspace(0.0, 2.0, 11)
    one = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.3, gamma_u=1.0, n_slices=1)
    run = MB.simulate(one, tau, 2000, variant="hermitian", seed=1, substeps=4)
    sc = viz.mechanism_scene(None, "maxwell_bloch", gamma=0.3, few_run=run)
    band = series(sc, "few", kind="fill").data
    assert np.allclose(band["upper"], run["flux"] + run["flux_err"]) and np.allclose(band["x"], tau)
    assert any("2000 trajectories" in t for t in params(sc))


def test_intensity_ensemble_caps_the_node_cutoffs_at_saturation():
    from ultrafastq.qhhg import saturation_field
    from ultrafastq.semiclassical import cutoff_energy
    E0, w, Ip = intensity_wcm2_to_E0_au(1.5e14), 0.057, 0.579
    sc = viz.mechanism_scene(None, "intensity_ensemble", mean_E0=E0, omega=w, n_cycles=8.0, saturation=True,
                             pts_per_cycle=200)
    cap = float(cutoff_energy(Ip, saturation_field(w, Ip, n_cycles=8.0), w)) / w
    dots = np.asarray(series(sc, "spectra", kind="scatter").data["x"], float)
    assert dots.max() <= cap + 1e-9 and abs(dots.max() - cap) < 1e-9     # the top node sits on the cap


def test_photon_ladder_of_m_mode_chaotic_light():
    sc = viz.mechanism_scene(None, "photon_ladder", kind="multimode_chaotic", nbar=50.0, n_modes=8, n_max=1500)
    assert computed(sc, "g2 =").value == pytest.approx(1 + 1 / 8, abs=1e-6)


def test_certification_says_the_normal_quantile_is_not_its_threshold():
    from ultrafastq.viz import testing as T
    from ultrafastq.viz.result_views.schemas import certification
    res, _ = T.result_example("certification")
    texts = [p.text for p in certification(res).parameters]
    assert any(t.startswith("the normal quantile 1.645 is not the test's critical value") for t in texts)
    assert not any(t.startswith("z_critical_normal") for t in texts)


# ---------------------------------------------------------------------------------------------------------------------
# chapters 7-9 of the revision: the library changes found while placing the figures
# ---------------------------------------------------------------------------------------------------------------------

def test_an_electron_counters_elements_end_where_the_counts_do():
    from ultrafastq import povm
    sc = viz.mechanism_scene(povm.from_electron_counter(400, multi_hit=20), "povm_elements", n_max=60)
    labels = [s.label.text for s in sc.panel("elements").series if s.label is not None and s.label.text.startswith("Π_")]
    assert len(labels) == 4 and labels[0] == "Π_0(n)" and labels != ["Π_0(n)", "Π_1(n)", "Π_2(n)", "Π_3(n)"]
    assert sc.panel("elements").x.label == "electrons n"                  # an electron counter counts electrons
    assert "(4 of 401)" in sc.panel("elements").title


def test_a_povm_card_prints_the_values_its_factory_recorded():
    from ultrafastq import povm
    h = povm.from_electron_homodyne(6, 1.0 * np.exp(0.3j))
    texts = [lab.text for lab in scene_of(h).labels()]
    assert "reference_coupling = 1, phase 0.3 rad" in texts                # a complex value by modulus and phase


def test_detector_response_cards_print_their_times_and_rates_in_units():
    from ultrafastq.measure.response import SNSPDResponse
    texts = [lab.text for lab in scene_of(SNSPDResponse()).labels()]
    assert any(t.endswith(" ps") for t in texts) and not any("e-11" in t for t in texts)


def test_a_bootstrap_certificate_reports_the_p_value_floor_of_its_null_sample():
    from ultrafastq.viz import testing as T
    res, _ = T.result_example("certification")                          # certify_eos with a null sample of 4096 draws
    assert res.estimate["p_value_floor"] == pytest.approx(1.0 / (4096 + 1.0))
    assert res.p_value == pytest.approx(res.estimate["p_value_floor"])    # the statistic beyond every null draw


def test_certification_draws_a_p_value_below_double_precision_as_such():
    import dataclasses

    from ultrafastq.viz import testing as T
    from ultrafastq.viz.result_views.schemas import certification
    res, _ = T.result_example("certification")
    est = {k: v for k, v in res.estimate.items() if k not in ("p_value_floor", "p_value_normal")}
    parts = certification(dataclasses.replace(res, p_value=0.0, estimate=est))
    assert "p < 1e-300" in parts.description                           # not "p = 1.00e-300" on 300 decades


def test_pinem_ladder_of_a_source_in_the_vacuum_is_the_poisson_loss_law():
    from ultrafastq.hybrid import PINEMSource
    sc = viz.mechanism_scene(PINEMSource(g_quantum=0.3, n_sidebands=6, n_fock=10), "pinem_ladder")
    texts = params(sc)
    # no field amplitude: the vacuum, not |β| = 3, and not the view's default "light mode = coherent"
    assert any(t.startswith("light mode = vacuum, |β| = 0") for t in texts)
    assert not any(t.startswith("light mode = coherent") for t in texts)
    check = next(c for c in sc.validity.checks if c.name.startswith("|P_quantum − e^(−|g_Q|²)"))
    assert check.value < 1e-9


def test_intensity_law_of_m_mode_chaotic_light_is_the_gamma_law():
    from ultrafastq.xray_qo import ChaoticSource
    sc = viz.mechanism_scene(ChaoticSource(8.0, 50.0), "intensity_law")
    assert "the source's M = 8" in params(sc)
    check = next(c for c in sc.validity.checks if c.name.startswith("max |relative spread − 1/√M|"))
    assert check.value < 1e-3


def test_a_nuclear_cavity_prints_its_adiabatic_ratio():
    from ultrafastq.xray_qo import NuclearCavity
    nc = NuclearCavity(n_nuclei=400, g=0.5, kappa=40.0, delta_c=20.0)
    assert nc.adiabatic_ratio == pytest.approx(40.0 / (0.5 * math.sqrt(400)))
    assert "κ/(g√N) = 4" in [lab.text for lab in scene_of(nc).labels()]


def test_a_modelled_element_may_name_a_method_of_a_class():
    el = viz.modelled("electrons", by="ultrafastq.dynamics.QPinemInteraction.electron_zero", glyph="electron_gun",
                      gives=("electron",))
    assert any("by QPinemInteraction.electron_zero" in lab.text
               for e in viz.setup(el, viz.optics.element("end", glyph="end", takes=("electron",))).scene().elements
               for lab in e.labels)


def test_run_values_print_on_a_driver_among_parallel_sources():
    from ultrafastq.drivers import CoherentDriver
    from ultrafastq.media import GasJet
    from ultrafastq.states import GaussianState
    s = viz.setup((viz.sources.state(GaussianState.squeezed_vacuum(0.5)), CoherentDriver()),
                  viz.modelled("mixer", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
                               takes=("quantum", "driver"), gives=("driver",)), GasJet(0.579), run=dict(omega=0.057))
    holders = [e.id for e in s.scene().elements if any(str(lab.source) == "run.omega" for lab in e.labels)]
    assert holders == ["coherent_driver"]                   # not the first element after the parallel sources


def test_bicircular_cards_print_each_circular_colours_intensity():
    from ultrafastq.media import BicircularDriver
    from ultrafastq.tdse3d.polarized import BicircularPulse
    from ultrafastq.utils import E0_au_to_intensity_wcm2
    want = 2.0 * E0_au_to_intensity_wcm2(0.03)               # E (cos ωt, sin ωt): |E|² = E² at every instant
    for obj in (BicircularDriver(0.03, 0.03, 0.114), BicircularPulse(0.03, 0.114, 12)):
        lab = next(lab for lab in scene_of(obj).labels() if lab.text.startswith("ω intensity"))
        assert lab.value == pytest.approx(want, rel=1e-12)


def test_a_bicircular_drivers_quantum_mode_shows_in_a_setup():
    from ultrafastq.media import BicircularDriver, GasJet
    d = BicircularDriver(0.03, 0.03, 0.114, quantum_frequency=2, quantum_polarization="linear_x", sigma_max=3e-3,
                         sigma_min=3e-4)
    texts = [lab.text for e in viz.setup(d, GasJet(0.5)).scene().elements for lab in e.labels]
    assert any(t.startswith("quantum mode = 2ω, linear_x, squeezed vacuum") for t in texts)


def test_a_two_colour_pulse_without_its_second_colour_is_one_colour():
    from ultrafastq.tdse3d.pulses import TwoColourPulse
    from ultrafastq.viz.adapters import roles_of
    assert tuple(roles_of(TwoColourPulse(0.05, 0.114, 6, eps=0.0)).gives) == ("driver",)
    assert tuple(roles_of(TwoColourPulse(0.05, 0.114, 6, eps=0.2)).gives) == ("driver", "field2")
    texts = [lab.text for lab in scene_of(TwoColourPulse(0.05, 0.114, 6, eps=0.2)).labels()]
    assert any(t.startswith("ω intensity") for t in texts) and not any(t.startswith("peak intensity") for t in texts)


def test_schmidt_modes_draws_a_degenerate_group_as_its_joint_profile():
    from numpy.polynomial.hermite import hermval

    from ultrafastq.modes import schmidt, stov_mode
    x = np.linspace(-8, 8, 161)
    res = schmidt(stov_mode(x, x, transverse_oam=2).meta["function"], "spatiotemporal")
    sc = viz.mechanism_scene(res, "schmidt_modes", n_modes=3, grid=x, grid_label="x")
    lines = [s for s in sc.panel("modes").series if s.label is not None]
    assert [s.label.text for s in lines] == ["|u0|", "(Σ|u|²)^½ of u1–u2"]

    def hg(n):
        c = np.zeros(n + 1)
        c[n] = 1.0
        f = hermval(x, c) * np.exp(-x ** 2 / 2)
        return f / np.linalg.norm(f)
    joint = np.sqrt(hg(0) ** 2 + hg(2) ** 2)                 # the pair's profile, whatever rotation the SVD returned
    xs, ys = np.asarray(lines[1].data["x"], float), np.asarray(lines[1].data["y"], float)
    assert np.max(np.abs(ys - np.interp(xs, x, joint))) < 1e-9
    assert "degenerate" in sc.description


def test_oam_schmidt_labels_each_mode_by_its_own_oam():
    from ultrafastq.structured_light import angular_kernel, oam_schmidt, spiral_bandwidth
    for kw in (dict(pump_waist=2.0), dict(pump_waist=1.0, l_pump=3)):
        res = oam_schmidt(12, **kw)
        ls, C = angular_kernel(12, **kw)
        for k, m in enumerate(res.modes[:7]):
            assert res.left[list(ls).index(m.label), k] == 1.0            # mode k is the OAM state of its label
        assert np.allclose((res.left * np.sqrt(res.weights)) @ res.right.conj().T, C, atol=1e-14)
        assert res.K == pytest.approx(spiral_bandwidth(12, **kw)["schmidt_number"], rel=1e-12)
    assert [m.label for m in oam_schmidt(12, pump_waist=2.0).modes[:5]] == [0, -1, 1, -2, 2]
    sc = viz.mechanism_scene(oam_schmidt(12, pump_waist=2.0), "schmidt_modes", n_modes=5, grid=np.arange(-12, 13))
    assert all(s.kind == "bars" for s in sc.panel("modes").series)          # OAM is discrete


def test_selection_rules_of_one_circular_colour_have_infinite_order():
    sc = viz.mechanism_scene(None, "selection_rules", components=((1, 1),), n_max=6)
    assert any("infinite order" in t for t in params(sc)) and "None" not in " ".join(params(sc))


def test_the_registry_names_the_notebooks_that_draw_each_view():
    """Each view's ``notebooks`` follows the tutorials' manifests: the notebooks that draw it,
    as a mechanism figure, a small multiple or a strip (as ``tests/test_tutorials.py`` reads them)."""
    from collections import defaultdict
    from pathlib import Path

    import tomllib

    import ultrafastq.expdata  # noqa: F401  (provides inference_chain)
    import ultrafastq.hierarchy  # noqa: F401  (provides hierarchy_graph)
    from ultrafastq.viz.mechanisms.registry import CATALOGUE, get_view
    root = Path(__file__).resolve().parents[1] / "tutorials" / "_sources"
    placed, mechanisms = defaultdict(set), set()
    for toml in sorted(root.glob("*/chapter.toml")):
        ch = int(toml.parent.name[:2])
        for nb in tomllib.loads(toml.read_text(encoding="utf-8")).get("notebooks", []):
            for fig in nb.get("figures", []):
                kind, _, rest = fig.partition(":")
                name = rest.rpartition("@")[0]
                if kind == "mechanism":
                    mechanisms.add(name)
                if kind in ("mechanism", "small_multiple", "strip"):     # a strip may be an animation's (wigner_loss)
                    placed[name].add(f"{ch}.{int(nb['file'][:2])}")

    def order(s):
        a, b = s.split(".")
        return int(a), int(b)
    assert mechanisms <= set(CATALOGUE), sorted(mechanisms - set(CATALOGUE))
    for name in CATALOGUE:
        assert tuple(get_view(name).notebooks) == tuple(sorted(placed.get(name, ()), key=order)), name


# ---------------------------------------------------------------------------------------------------------------------
# the review of the figures: a legend makes room above data that fill the axes
# ---------------------------------------------------------------------------------------------------------------------

def _axes_tree(fig):
    out, todo = [], list(fig.axes)
    while todo:
        a = todo.pop()
        out.append(a)
        todo.extend(getattr(a, "child_axes", ()))
    return out


def test_a_legend_that_would_cover_the_data_makes_room_above_them():
    """Notebook 3.2's RABBITT trace had its legend on the coherent reference, whose oscillation fills the axes wherever
    a legend goes. The top of the autoscaled y axis is raised by the legend's height, and the legend then covers none of
    the data; a y range the view fixes is kept."""
    from ultrafastq.expdesign import rabbitt_sidebands
    from ultrafastq.viz import mechanism_render as MR
    w = 0.057                                                                  # notebook 3.2's run
    delays = np.linspace(0.0, 2 * 2 * np.pi / w, 400)
    d = rabbitt_sidebands(delays, w, atomic_phase=0.17, xuv_phase_difference=0.40, ir_phase_noise_std=0.6,
                          n_noise_samples=2000, rng=np.random.default_rng(1))
    fig = viz.draw(d, delays=delays, input_phase=0.57).figure
    fig.canvas.draw()
    ax = next(a for a in _axes_tree(fig) if a.get_legend() is not None)
    r = MR._renderer(fig)
    assert MR._legend_badness(ax, ax.get_legend().get_window_extent(r), [], r) == 0.0
    top = max(float(np.nanmax(line.get_ydata())) for line in ax.lines if len(line.get_ydata()) > 2)
    assert ax.get_ylim()[1] > 1.05 * top
    # a fixed y range (the intensity law's y_min and y_max) is the view's: no room is made in it
    fig = viz.mechanism(name="intensity_law", modes=(1, 8), thermal=True, log=True, x_max=10.0, y_min=1e-5,
                        y_max=20.0).figure
    fig.canvas.draw()
    logs = [a for a in _axes_tree(fig) if a.get_yscale() == "log" and a.get_legend() is not None]
    assert logs and all(a.get_ylim() == pytest.approx((1e-5, 20.0)) for a in logs)


def test_temporal_profile_is_the_unitary_fourier_transform_of_a_mode():
    """``modes.temporal_profile``: a Gaussian mode centred at ω₀ against its closed-form transform, (σ²/π)^(1/4)
    e^(−σ²t²/2) e^(−iω₀t), and Parseval for the Schmidt modes of a double-Gaussian JSA, as the view checks them."""
    from ultrafastq.bsv_source import double_gaussian_jsa
    from ultrafastq.modes import temporal_profile, temporal_schmidt_modes
    om = np.linspace(-8.0, 8.0, 241)
    sig, w0 = 0.9, 1.3
    u = (np.pi * sig ** 2) ** -0.25 * np.exp(-((om - w0) ** 2) / (2 * sig ** 2))
    t = np.linspace(-6.0, 6.0, 61)
    ut = temporal_profile(u, om, t)
    exact = (sig ** 2 / np.pi) ** 0.25 * np.exp(-(sig * t) ** 2 / 2) * np.exp(-1j * w0 * t)   # carrier e^(−iω₀t)
    assert np.allclose(ut, exact, rtol=0.0, atol=1e-10)
    om = np.linspace(-6.0, 6.0, 121)
    res = temporal_schmidt_modes(double_gaussian_jsa(om, 1.0, 0.25)(0.0), om, om, n_modes=6)
    tt = np.linspace(-np.pi / (om[1] - om[0]), np.pi / (om[1] - om[0]), 801)
    for m in res.modes:
        v = temporal_profile(m.meta["function"], om, tt)
        assert np.sum(np.abs(v) ** 2) * (tt[1] - tt[0]) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="frequency grid"):
        temporal_profile(np.ones(5), om, tt)


# ---------------------------------------------------------------------------------------------------------------------
# the second pass of the review
# ---------------------------------------------------------------------------------------------------------------------

def test_measured_energies_are_open_markers_beside_koopmans():
    """hf_orbitals draws the measured ionization energies as open markers (a reference set of points, dashed like a
    reference curve), so that Koopmans' −ε under them stays visible where the two agree (argon's 3p: 0.591 against
    0.579 Ha)."""
    sc = viz.mechanism_scene(name="hf_orbitals", atom="Ar")
    meas = next(s for s in sc.panel("energies").series if "measured" in str(s.source))
    assert meas.kind == "scatter" and meas.style == "dashed"
    ax = viz.mechanism(name="hf_orbitals", atom="Ar")
    hollow = [c for a in _axes_tree(ax.figure) for c in a.collections
              if len(c.get_offsets()) and (len(c.get_facecolor()) == 0 or np.allclose(c.get_facecolor()[:, 3], 0.0))
              and len(c.get_edgecolor()) and np.all(c.get_edgecolor()[:, 3] > 0)]
    assert len(hollow) == 1 and len(hollow[0].get_offsets()) == len(meas.data["x"])      # the measured set, open


def test_setup_names_xray_photons_and_prints_a_value_once():
    """A setup whose "harmonic" beams all start at an X-ray source keys them "X-ray photons" (8.9: an FEL's beam read
    "harmonic"); a value the element's name already gives is not printed under it again (8.5: "coherent light,
    n̄ = 2" then "n̄ = 2"); a two-colour vector pulse shows its colours' ratio and angle at their defaults too (9.3)."""
    fel = viz.setup(viz.sources.fel("sase", 50.0, n_longitudinal_modes=8, n_max=1500),
                    viz.optics.photodiode()).scene()
    assert "harmonic:X-ray photons" in fel.legend
    hhg = viz.setup(viz.optics.element("driver", glyph="laser_pulse", gives=("driver",)),
                    viz.optics.element("jet", glyph="gas_jet", takes=("driver",), gives=("harmonic",)),
                    viz.optics.element("spectrometer", glyph="spectrometer", takes=("harmonic",))).scene()
    assert "harmonic" in hhg.legend and not any(x.startswith("harmonic:") for x in hhg.legend)
    from ultrafastq.states import GaussianState
    st = viz.setup(viz.sources.state(GaussianState.coherent(np.sqrt(2.0)), label="coherent light, n̄ = 2"),
                   viz.optics.photodiode()).scene()
    texts = [str(lab.text) for e in st.elements for lab in e.labels]
    assert sum("n̄ = 2" in t for t in texts) == 1, texts
    from ultrafastq.tdse3d.polarized import TwoColourVectorPulse
    two = viz.setup(TwoColourVectorPulse(0.05, 0.114, 10, ratio=0.5, angle=np.pi / 2)).scene()
    texts = [str(lab.text) for e in two.elements for lab in e.labels]
    assert any(t.startswith("second colour / first = 0.5") for t in texts)
    assert any(t.startswith("angle between the colours (rad) = 1.571") for t in texts)


def test_a_knee_past_its_end_is_not_drawn_and_said_so():
    """A two-segment knee past its own −25 dB end ends no plateau (4.11: the ensemble's knee H30.7 beyond its end
    H29.0): the spectrum view marks no knee for it and says why in a note."""
    h = np.arange(1, 61, dtype=float)
    S = np.exp(-h / 4.0)
    res = {"harmonics": h, "spectrum": S, "classical_spectrum": np.exp(-h / 2.0), "cutoff_knee": 30.7,
           "cutoff": 29.0, "classical_cutoff_knee": 13.9, "classical_cutoff": 20.0, "weights": np.full(32, 1 / 32),
           "amplitude_nodes": np.linspace(0.1, 3.0, 32), "cutoff_at_range_end": False, "driver": "bsv"}
    sc = viz.result_scene(res, view="experiment")
    texts = [m.label.text for p in sc.panels for m in getattr(p, "marks", ())]
    assert not any("knee, ensemble" in t for t in texts) and any("H13.9 knee, coherent" in t for t in texts)
    assert any("lies past its −25 dB end, H29.0" in n for n in sc.footnotes)
    # plot_experiment titles the knees by the same rule (_knee_reading): no "H14 → H31" over one marked knee
    from ultrafastq.viz.result_views.schemas import _knee_reading
    assert _knee_reading(res)["knee"] is None and _knee_reading(res)["knee_past"]
    ax = viz.plot_experiment(res)
    assert "coherent knee H14; the ensemble's spectrum has no plateau" in ax.get_title()
    assert "H31" not in ax.get_title()
    plt.close(ax.figure)


def test_a_validity_clause_said_twice_in_two_wordings_is_printed_once():
    """The route's and the question's notes said the same in two wordings (4.12): the fuller one is kept."""
    from ultrafastq.viz.result_views.validity import _restates
    a = "one transverse line overstates the excitation about tenfold"
    b = "one transverse line (k_perp = 0), which overstates the excitation about tenfold"
    assert _restates(a, b) and not _restates(b, a)
    assert not _restates("the bright limit is taken", "the zone average keeps the shares within 0.01")


def test_a_driver_field_object_reads_atomic_units():
    """fields.from_driver states its units (0.7: the view fell back to "in units of its field per unit amplitude");
    a field object without them is on an a.u. time grid, the module's convention (3.7)."""
    from ultrafastq import fields
    from ultrafastq.drivers import BSVDriver
    fo = fields.from_driver(BSVDriver(n_modes=1), 0.05, 0.057, n_t=256, n_cycles=4, nbar=1e8)
    assert fo.meta.get("units") == "a.u." and fo.meta.get("t_label") == "t (a.u.)"
    sc = viz.mechanism_scene(fo, "field_object", n_shots=2)
    p = sc.panels[0]
    assert p.x.text == "t (a.u.)" and p.y.text == "E(t) (a.u.)"
