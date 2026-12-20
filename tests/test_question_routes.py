""""""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ultrafastq.questions import QuestionNotApplicable, ask, intensity_law_modes, list_question_routes, list_questions
from ultrafastq.questions.core import _QUESTIONS
from ultrafastq.scenario import DetectorSpec, DriverSpec, MediumSpec, Scenario, TargetSpec

DATA = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data"


def test_every_route_is_registered_and_every_answer_carries_its_validity():
    routes = {r for q in _QUESTIONS.values() for r in q.routes}
    assert routes <= set(list_question_routes())
    rows = {r["name"]: r for r in list_questions(with_evidence=False)}
    assert {"photoelectron_spectrum", "electron_number_statistics", "solid_harmonic_yield", "harmonic_modes",
            "certification_budget"} <= set(rows)
    assert rows["electron_clamp"]["drivers"] == ["bsv", "coherent", "thermal"]
    sc = Scenario.preset("argon-bsv")
    a = ask("rabbitt_dressing_visibility", sc, mean_photons=1.0)
    assert a.route_validity is not None and a.route_validity.verdict == "valid" and "route validity valid" in a.summary()
    assert json.loads(json.dumps(a.to_dict()))["route_validity"]["verdict"] == "valid"


def test_routes_refuse_drivers_they_cannot_average():
    sc = Scenario.preset("argon-bsv")
    two = sc.with_(driver=DriverSpec("two_colour", 1.5e14, omega_au=sc.driver.omega_au, n_cycles=8.0, params={"field_ratio": 0.2}))
    with pytest.raises(QuestionNotApplicable):
        ask("electron_clamp", two)                         # the orbit model builds its own one-colour pulse
    coh = sc.with_(driver=DriverSpec("coherent", 1.5e14, omega_au=sc.driver.omega_au, n_cycles=8.0))
    with pytest.raises(QuestionNotApplicable):
        ask("macroscopic_harmonic_g2", coh)                 # no intensity law to average over
    with pytest.raises(QuestionNotApplicable):
        ask("attosecond_timing_jitter", coh, n_shots=16)
    with pytest.raises(QuestionNotApplicable):
        ask("harmonic_statistics", sc, route="harmonic-state-P", order=19, coupling=1e-6, n_samples=4)


def test_intensity_law_of_the_drivers():
    w = 0.057
    def sc(kind, **p):
        return Scenario(DriverSpec(kind, 1e14, omega_au=w, params=p), TargetSpec("atom", "Ar"))
    assert intensity_law_modes(sc("bsv", n_modes=3)) == 3.0
    assert intensity_law_modes(sc("bsv", n_modes=3, statistics="twin_beam")) == 6.0      # M thermal modes: shape M
    assert intensity_law_modes(sc("thermal")) == 2.0 and math.isinf(intensity_law_modes(sc("coherent")))
    assert intensity_law_modes(sc("two_colour", base="bsv", n_modes=2)) == 2.0
    with pytest.raises(QuestionNotApplicable):
        intensity_law_modes(sc("heavy_tail"))
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import _gamma_shape
    assert _gamma_shape(BSVDriver(n_modes=3, statistics="twin_beam")) == 3.0 and _gamma_shape(BSVDriver(n_modes=3)) == 1.5
    for stats, g2 in (("twin_beam", 1.5), ("degenerate", 2.0)):            # g2 = 1 + 1/k of the intensity law, M = 2
        E, P = BSVDriver(n_modes=2, statistics=stats).amplitude_distribution(1.0)
        I = E**2
        assert abs(np.trapezoid(P * I**2, E) / np.trapezoid(P * I, E) ** 2 - g2) < 0.02
    pn = BSVDriver(n_modes=1, statistics="twin_beam").photon_distribution(5.0, 400)
    n = np.arange(401)
    assert abs((n * (n - 1) * pn).sum() / (n * pn).sum() ** 2 - 2.0) < 1e-9     # one arm of a twin beam: thermal


def test_two_colour_and_bicircular_drivers():
    d = DriverSpec("two_colour", 1e14, wavelength_nm=800, params={"field_ratio": 0.2, "base": "bsv", "n_modes": 2})
    drv = d.build()
    assert type(drv).__name__ == "PumpProbeDriver" and drv.base.n_modes == 2 and drv.ratio == 0.2
    t = np.linspace(0.0, 8 * 2 * np.pi / d.omega_au, 4001)
    f = drv.field_fn(d.E0_au, d.omega_au, t[-1])(t)
    spec = np.abs(np.fft.rfft(f)) ** 2
    nu = np.fft.rfftfreq(t.size, t[1] - t[0]) * 2 * np.pi / d.omega_au
    r = spec[np.abs(nu - 2.0) < 0.3].sum() / spec[np.abs(nu - 1.0) < 0.3].sum()
    assert abs(r - 0.2**2) < 0.01                                             # the second colour's share of the energy
    with pytest.raises(ValueError):
        DriverSpec("two_colour", 1e14, wavelength_nm=800, params={"n_modes": 2})   # mode numbers belong to a BSV base
    b = DriverSpec("bicircular", 2e14, wavelength_nm=800, params={"field_ratio": 1.0, "quantum_frequency": 2, "sigma_max": 3e-3,
                                                                 "sigma_min": 1e-3})
    bd = b.build()
    tt = np.linspace(0.0, 6 * 2 * np.pi / bd.omega, 3000)
    E = bd.classical_field(tt, 6)
    flat = (tt > 2.5 * 2 * np.pi / bd.omega) & (tt < 3.5 * 2 * np.pi / bd.omega)
    assert abs(2 * np.mean((E[flat] ** 2).sum(1)) * 3.50944758e16 / 2e14 - 1) < 1e-3   # the stated total intensity
    assert bd.quantum_component == "2w"
    with pytest.raises(ValueError):
        DriverSpec("bicircular", 2e14, wavelength_nm=800, params={"sigma_max": 1e-3})   # widths without a quantum mode


def test_route_conditions_reach_the_verdict():
    h2 = Scenario.preset("h2plus-bsv")
    a = ask("noise_induced_even_harmonics", h2)
    assert a.route_validity.verdict == "marginal" and not a.route_validity.diagnostics["coherent pump (the stored responses are of the mean pump)"][2]
    coh = h2.with_(driver=DriverSpec("coherent", 2e14, omega_au=h2.driver.omega_au, n_cycles=8.0))
    assert ask("noise_induced_even_harmonics", coh).route_validity.verdict == "valid"
    other = h2.with_(driver=DriverSpec("coherent", 2e14, wavelength_nm=1300.0, n_cycles=8.0))
    b = ask("noise_induced_even_harmonics", other)
    assert b.route_validity.verdict == "invalid" and b.validity.verdict == "invalid"     # not the driver of the stored responses
    jet = Scenario.preset("argon-bsv").with_(medium=MediumSpec("gas_jet", {"pressure_mbar": 100.0, "length_mm": 1.0, "waist_um": 30.0}))
    c = ask("macroscopic_harmonic_g2", jet, route="quantum-phase-matching", n_nodes=40)
    assert c.route_validity.verdict == "marginal" and not c.route_validity.diagnostics["thin target (jet length below 0.1 z_R)"][2]
    with pytest.raises(ValueError):
        ask("macroscopic_harmonic_g2", jet, pressure_bar=0.2)                       # the jet states its own pressure


def test_ordering_error_and_the_computed_route_report():
    sc = Scenario(DriverSpec("bsv", 1.5e14, omega_au=0.057, n_cycles=4.0, params={"n_modes": 1}), TargetSpec("atom", "H"),
                  conditions={"photons_per_pulse": 100.0})
    a = ask("ensemble_cutoff", sc, n_samples=16, pts_per_cycle=120, route_report=4)
    d = a.route_validity.diagnostics
    k = math.ceil(a.value)
    assert abs(d["ordering error k^2 g(k-1)/(g(k) nbar)"][0] - k * k / ((2 * k - 1) * 100.0)) < 1e-12 and not d["ordering error k^2 g(k-1)/(g(k) nbar)"][2]
    assert "route report: first normal-order correction / classical average" in d and a.provenance["route_report"]["orders"]
    assert a.route_validity.verdict == "marginal" and a.validity.verdict == "marginal"
    bright = ask("ensemble_cutoff", sc.with_(conditions={"photons_per_pulse": 1e12}), n_samples=16, pts_per_cycle=120)
    assert bright.route_validity.diagnostics["ordering error k^2 g(k-1)/(g(k) nbar)"][2]


def test_electron_number_statistics_reproduces_the_registered_tip_prediction():
    dat = json.loads((DATA / "tip" / "tungsten_1600nm.json").read_text())
    reg = json.loads((DATA / "predictions" / "0ec6a5c4353902d8.json").read_text())["registration"]
    sc = Scenario(DriverSpec("bsv", 1e11, omega_au=dat["omega_au"], n_cycles=4.7, params={"n_modes": 1}),
                  TargetSpec("tip", "tungsten", "metal_emission", {"work_function_ev": 4.5, "fermi_energy_ev": 9.0, "local_field_vnm": 4.0,
                                                                   "rel_bandwidth_fwhm": 0.09}), None, None, {"photons_per_pulse": 1e11})
    a = ask("electron_number_statistics", sc, certify=True)
    assert abs(a.value / reg["value"] - 1) < 1e-9 and a.certificates[0].converged
    ranges = a.uncertainty.ranges()
    assert {"Fermi energy (9 against 11 eV)", "bandwidth (9 % against a single frequency)"} == set(ranges)
    det = ask("electron_number_statistics", sc.with_(detector=DetectorSpec("electron_counter", {"efficiency": 0.3})), mean_electrons=2.0)
    assert abs(det.value - a.value) < 1e-9 and det.extra["detected"]["fano"] < det.extra["fano_emitted"]   # g2 survives the losses
    coh = ask("electron_number_statistics", sc.with_(driver=DriverSpec("coherent", 1e11, omega_au=dat["omega_au"], n_cycles=4.7)))
    assert coh.value == 1.0


def test_certification_budget_and_its_monte_carlo_certificate():
    from ultrafastq.casestudies import certification_criterion
    sc = Scenario.preset("argon-bsv")
    a = ask("certification_budget", sc, rho=1.0, certify=True, mc_trials=200)
    assert a.value == pytest.approx(certification_criterion([1.0])["events"][0], rel=1e-12)
    assert a.extra["ratio_to_noiseless"] > a.extra["asymptote"] and a.certificates[0].converged
    dark = ask("certification_budget", sc.with_(detector=DetectorSpec("electron_counter", {"dark_mean": 0.5})), rho=0.5)
    assert dark.extra["noise_kurtosis"] == pytest.approx(2.0, rel=1e-9) and dark.value > ask("certification_budget", sc, rho=0.5).value


def test_harmonic_modes_and_solid_yield():
    sc = Scenario.preset("argon-bsv")
    k = ask("harmonic_modes", sc, n_shots=32)
    k0 = ask("harmonic_modes", sc, n_shots=32, trajectory="none")
    assert 1.0 < k0.value < k.value and abs(sum(k.extra["occupations"]) - 1) < 0.01
    assert ask("harmonic_modes", sc.with_(driver=DriverSpec("coherent", 1.5e14, omega_au=sc.driver.omega_au, n_cycles=8.0))).value == 1.0
    zno = Scenario(DriverSpec("bsv", 1e12, omega_au=45.5634 / 3250, n_cycles=8.0, params={"n_modes": 1}), TargetSpec("material", "ZnO:Gamma-M", "sbe"))
    y = ask("solid_harmonic_yield", zno, order=13, n_nodes=6, n_k=32, pts_per_cycle=200, max_order=20, breakdown_field_vpa=0.311)
    assert y.value > 1.0 and y.route_validity.verdict == "valid" and y.extra["gap_order"] < 13


def test_photoelectron_spectrum_extends_beyond_the_coherent_end():
    sc = Scenario(DriverSpec("bsv", 1e14, omega_au=0.057, n_cycles=8.0, params={"n_modes": 4}), TargetSpec("atom", "H"))
    a = ask("photoelectron_spectrum", sc, n_samples=6, n_boot=40, de_photons=0.4, pts_per_cycle=600)
    assert a.route == "intensity-shots" and a.extra["coherent_end_up"] > 10.0 and a.value > a.extra["coherent_end_up"] + 10.0
    assert a.extra["aliased_shots"] == 0 and a.value < 0.95 * a.provenance["e_top_up"]
    c = ask("photoelectron_spectrum", sc.with_(driver=DriverSpec("coherent", 1e14, omega_au=0.057, n_cycles=8.0)), e_max_up=25.0,
            de_photons=0.4, pts_per_cycle=600)
    assert c.route == "amplitude-shots" and abs(c.value - a.extra["coherent_end_up"]) < 0.3


def test_exact_focal_integral_of_quantum_phase_matching():
    from ultrafastq.propagation.quantum_phase_matching import macroscopic_statistics
    from ultrafastq.questions.directions import _sfa_grid
    g = _sfa_grid(0.5792, 0.057, 8.0)
    ex = macroscopic_statistics(g, 1.5e14, [19], n_nodes=160, pressure_bar=0.1)
    nodes = macroscopic_statistics(g, 1.5e14, [19], n_nodes=160, pressure_bar=0.1, focal="nodes", n_focal=3200)
    assert abs(nodes["macroscopic"]["g2"][0] / ex["macroscopic"]["g2"][0] - 1) < 2e-3          # the node sum converges to it
    assert ex["no_plasma"]["g2"][0] == pytest.approx(ex["single_atom"]["g2"][0], rel=1e-12)    # a constant factor cancels
    old = macroscopic_statistics(g, 1.5e14, [19], n_nodes=160, pressure_bar=0.1, focal="nodes", n_focal=48)
    assert ex["macroscopic"]["g2"][0] - old["macroscopic"]["g2"][0] > 0.15                        # 48 nodes were 6 % low
