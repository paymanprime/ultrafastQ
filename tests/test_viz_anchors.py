"""The values the cards print, against closed forms and bounds. Each value comes from the object's own call, as the card
prints it."""

import math

import numpy as np
import pytest
from scipy.special import jv

from ultrafastq import viz
from ultrafastq.applications import NanotipMedium
from ultrafastq.drivers import BSVDriver, CoherentDriver, HeavyTailDriver, ThermalDriver
from ultrafastq.dynamics import pinem_amplitudes
from ultrafastq.hybrid import JaynesCummingsSource, PINEMSource
from ultrafastq.measure import ClickDetector, EventBased, PNRDetector, TESResponse
from ultrafastq.media import SSHChain, TDSEAtom1D
from ultrafastq.utils import HARTREE_EV
from ultrafastq.viz.adapters import main_card, scene_of
from ultrafastq.xray_qo import ChaoticSource, NuclearCavity


def _labels(obj):
    return [lab for e in main_card(scene_of(obj)).elements for lab in e.labels]


def _g2_printed(obj):
    labs = [lab for lab in _labels(obj) if lab.text.startswith("g⁽²⁾")]
    assert len(labs) <= 1
    return None if not labs else float(labs[0].value)


def test_driver_g2_by_the_trapezoid_rule():
    assert abs(_g2_printed(CoherentDriver()) - 1.0) < 2e-4
    assert abs(_g2_printed(ThermalDriver()) - 2.0) < 0.02
    assert abs(_g2_printed(BSVDriver(n_modes=2)) - 2.0) < 0.02
    assert abs(_g2_printed(BSVDriver(n_modes=1)) - 3.0) < 0.03
    # the values of the anchor check, to the printed digits
    assert f"{_g2_printed(CoherentDriver()):.3f}" == "1.000"


def test_heavy_tail_prints_no_g2_while_its_moments_are_not_finite():
    d = HeavyTailDriver()
    assert not d.moments_finite
    assert _g2_printed(d) is None
    assert any("no g⁽²⁾" in lab.text for lab in _labels(d) if lab.role == "note")


@pytest.mark.parametrize("m", [1, 2, 5])
def test_chaotic_source_g2_is_one_plus_one_over_m(m):
    assert ChaoticSource(n_modes=m, mean_photons=3.0).g2() == pytest.approx(1 + 1 / m, rel=0, abs=1e-15)


def test_ssh_winding_number():
    assert SSHChain(v=0.06, w=0.1).winding_number() == 1
    assert SSHChain(v=0.1, w=0.06).winding_number() == 0


def test_tdse_atom_1d_ip_is_hydrogens_for_the_default_soft_core():
    atom = TDSEAtom1D()
    assert abs(atom.Ip - 0.5) < 1e-8
    shown = [lab for lab in _labels(atom) if lab.text.startswith("Ip")]
    assert shown and abs(float(shown[0].value) - 0.5 * HARTREE_EV) < 1e-6 * HARTREE_EV


def test_nanotip_ip_is_its_work_function():
    """The medium converts with 27.211386 eV per hartree, 9 × 10⁻⁹ (relative) below the CODATA value of
    ``utils.HARTREE_EV``: the card's Ip in eV equals the work function to every printed digit."""
    tip = NanotipMedium(work_function_ev=4.5)
    assert tip.Ip * HARTREE_EV == pytest.approx(tip.work_function_ev, rel=1e-8)
    shown = [lab for lab in _labels(tip) if lab.text.startswith("Ip")]
    assert shown and shown[0].text.split("=")[1].strip().startswith("4.5")


@pytest.mark.parametrize("eta,mu", [(0.5, 0.3), (0.9, 2.0), (0.2, 7.5)])
def test_click_probability_of_a_poisson_input(eta, mu):
    n = np.arange(80)
    pn = np.exp(-mu + n * np.log(mu) - np.array([math.lgamma(k + 1.0) for k in n]))
    p = ClickDetector(efficiency=eta).click_probability(pn)
    assert abs(p - (1 - math.exp(-eta * mu))) < 1e-12


def test_assignment_and_confusion_matrices_are_stochastic():
    a = np.asarray(PNRDetector().assignment_matrix(10), float)
    c = np.asarray(TESResponse().confusion(10).matrix, float)
    for m in (a, c):
        sums = m.sum(axis=1) if m.shape[0] == 11 else m.sum(axis=0)
        assert np.allclose(sums, 1.0, atol=1e-12, rtol=0)


@pytest.mark.parametrize("g", [0.3, 0.9, 1.7 + 0.4j])
def test_pinem_amplitudes_are_bessel_functions(g):
    c = pinem_amplitudes(g, n_max=12)
    k = np.arange(-12, 13)
    assert np.allclose(np.abs(c), np.abs(jv(k, 2 * abs(g))), atol=1e-12)
    assert abs(float(np.sum(np.asarray(PINEMSource(g_quantum=g).bessel_comb(), float))) - 1.0) < 1e-9


@pytest.mark.parametrize("t", [0.0, 1.3, 4.0])
def test_jaynes_cummings_excited_population(t):
    src = JaynesCummingsSource(g=0.3)
    assert src.excited_population(t) == pytest.approx(math.cos(0.3 * t) ** 2, abs=1e-10)


def test_nuclear_cavity_reflection_lies_in_zero_one():
    r = np.asarray(NuclearCavity().reflection_spectrum(np.linspace(-200, 200, 801)), float)
    assert np.all(r >= -1e-12) and np.all(r <= 1 + 1e-12)


@pytest.mark.parametrize("mode,m,mean", [("sase", 1, 20.0), ("sase", 4, 50.0), ("sase", 10, 50.0),
                                         ("seeded", 1, 50.0)])
def test_fel_g2_equals_theory_where_the_cutoff_covers_the_law(mode, m, mean):
    src = viz.sources.fel(mode, mean_photons=mean, n_longitudinal_modes=m)
    assert abs(src.outputs["g2"] - src.outputs["g2_theory"]) < 1e-5


def test_fel_refuses_a_truncated_law():
    with pytest.raises(ValueError, match="n_max"):
        viz.sources.fel("sase", mean_photons=200.0, n_longitudinal_modes=1, n_max=100)


def test_event_based_window_is_drawn_at_its_length():
    ev = EventBased(time_resolution=5e-11, window=2e-9)
    inset = main_card(scene_of(ev)).elements[0].inset
    ref = np.asarray(inset.references["±window"])
    assert ref[0].min() == pytest.approx(-2.0) and ref[0].max() == pytest.approx(2.0)      # ns
    x = np.asarray(inset.data["x"])
    assert x.min() < -2.0 and x.max() > 2.0
