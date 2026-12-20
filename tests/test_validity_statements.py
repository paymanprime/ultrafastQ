# SPDX-License-Identifier: MIT
"""The library's validity statements say what was checked: a figure's validity badge reads them, so a statement must
never pass what was not checked.

The wrapping ensemble routes carry the run's validity for a bright-limit run; a report passes only with a passing
verdict (not "invalid" or "unassessed"); one arm of a twin beam is thermal light, not bright-limit for being of class
BSVDriver; route_validity says when a route does not apply to a scenario; an assumed Markov form and a compatibility
allowed without specs are unchecked, told apart from checked ones; the macroscopic-QED channel is valid only within
its tolerance; results carry their producers' validity statements."""

import json

import numpy as np
import pytest

from ultrafastq.drivers import BSVDriver, ThermalDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.modes import Mode, compatible
from ultrafastq.open_systems import channel_from_green_function
from ultrafastq.open_systems.generators import MarkovReport
from ultrafastq.qhhg.routes import run_route
from ultrafastq.qo_core.types import RouteResult, ValidityReport
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, W = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)


def test_wrapping_ensemble_routes_carry_the_runs_validity():
    r = run_route("ensemble-intensity", BSVDriver(1), GasJet(0.5), E0, W, n_samples=6, budget=False)
    assert r.extra["native"]["validity"]["status"] == "bright-limit"
    assert r.validity.verdict == "marginal" and not r.validity.passed
    assert r.validity.diagnostics["phase-space average"] == ("bright-limit", "exact", False)
    assert "overstated" in r.validity.note                       # the run's own words
    c = run_route("ensemble-intensity", ThermalDriver(), GasJet(0.5), E0, W, n_samples=6, budget=False)
    assert c.validity.verdict == "valid" and c.validity.passed
    assert RouteResult("x", "native", None).validity.verdict == "unassessed"   # no report: not valid by default


def test_passed_needs_a_passing_verdict():
    assert not ValidityReport({}, "invalid").passed
    assert not ValidityReport({}, "unassessed").passed
    assert not ValidityReport({}, "marginal").passed
    assert ValidityReport({}, "exact").passed and ValidityReport({"a": (1, 2, True)}, "valid").passed
    assert not ValidityReport({"a": (3, 2, False)}, "valid").passed


def test_twin_beam_arm_is_thermal_light():
    twin = run_experiment(BSVDriver(1, statistics="twin_beam"), GasJet(0.5), E0, W, n_samples=4)
    thermal = run_experiment(ThermalDriver(), GasJet(0.5), E0, W, n_samples=4)
    degenerate = run_experiment(BSVDriver(1), GasJet(0.5), E0, W, n_samples=4)
    assert twin["validity"]["status"] == thermal["validity"]["status"] == "exact"
    assert degenerate["validity"]["status"] == "bright-limit"


def test_route_validity_says_when_a_route_does_not_apply():
    from ultrafastq.questions import core as Q
    from ultrafastq.scenario import Scenario
    v = Q.route_validity("gamma-mixed-poisson", Scenario.preset("heimerl2024"), {}, {})
    assert v.verdict == "not applicable" and not v.passed and "unstated" in v.note
    v = Q.route_validity("ensemble-intensity", Scenario.preset("lemieux2025"), {}, {})
    assert v.verdict == "not applicable"


def test_an_assumed_markov_form_is_unchecked():
    m = MarkovReport.unchecked()
    assert m.valid and not m.checked                             # valid as declared
    b = MarkovReport.from_bath(0.02, 1.0)
    assert b.checked and b.valid and b.ratio == pytest.approx(0.02)


def test_compatibility_without_a_spec_is_unchecked():
    spec = (Mode("frequency", 3), Mode("frequency", 5))
    r = compatible(None, spec)
    assert bool(r) and not r.checked                             # truthiness unchanged, by allowance
    assert compatible(spec, spec).checked and bool(compatible(spec, spec))
    other = compatible(spec, (Mode("frequency", 3), Mode("frequency", 7)))
    assert not other and other.checked and other.reasons == ("mode 1: label 5 != 7",)


def test_mqed_channel_is_valid_only_within_its_tolerance():
    w = np.linspace(0.05, 0.07, 41)
    k = 2e-6 * (1 + 0.2 * (w - 0.05) / 0.02)                     # weak absorption: eta = 0.999996
    _, rep = channel_from_green_function(1.0 + 1j * k, w, 2000.0)
    assert rep.deviation > 0.2 and not rep.conditions["added_noise_within_tolerance"] and not rep.valid
    assert not rep.conditions["weak_dispersion"]                 # the loss 1 - eta varies by 10 % over the band
    narrow = np.linspace(0.0569, 0.0571, 51)                   # a constant index: 1 - eta grows with omega
    _, flat = channel_from_green_function(np.full(narrow.shape, 1.0 + 2e-4j), narrow, 1e4, omega0=0.057)
    assert flat.valid and flat.deviation < 0.01
    _, broad = channel_from_green_function(np.full(w.shape, 1.0 + 2e-4j), w, 1e4, omega0=0.06)
    assert not broad.valid and broad.deviation > 0.1             # the same index over a 33 % band
    _, warm = channel_from_green_function(1.0 + 1j * k, w, 2000.0, temperature=1e-3)
    json.dumps(warm.conditions)                                  # plain booleans
    assert all(type(v) is bool for v in warm.conditions.values())


def test_result_validity_reads_the_producers_statement():
    from ultrafastq.results import Spectrum
    run = run_experiment(BSVDriver(1), GasJet(0.5), E0, W, n_samples=4, typed=True)
    assert isinstance(run, Spectrum)
    assert run.validity == run["validity"] and run.validity["status"] == "bright-limit"
    assert Spectrum().validity is None
    import ultrafastq.results as R
    assert "Eight schemas" in R.__doc__
