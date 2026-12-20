"""``viz.interact`` and ``viz.small_multiple``. With ipywidgets, one slider per range
(logarithmic when hi/lo >= 10) whose ``redraw`` re-renders the setup's labels and the mechanism, the observable kept at
the initial values; without it, small multiples of 3 and 5 values; names that cannot vary refused."""

import sys
import time

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.drivers import BSVDriver  # noqa: E402
from ultrafastq.scenario import Scenario  # noqa: E402
from ultrafastq.viz import Range  # noqa: E402

ARGON = Scenario.preset("argon-bsv")


# ---------------------------------------------------------------------------------------------------------------------
# ranges
# ---------------------------------------------------------------------------------------------------------------------

def test_a_range_is_logarithmic_from_a_decade():
    assert Range(1.0, 9.0).is_log is False and Range(1.0, 10.0).is_log is True
    assert Range(1.0, 100.0, log=False).is_log is False
    assert Range(1.0, 100.0).values(3) == pytest.approx([1.0, 10.0, 100.0])
    assert Range(1.0, 3.0).values(3) == pytest.approx([1.0, 2.0, 3.0])
    assert Range(1.0, 100.0).mid == pytest.approx(10.0) and Range(1.0, 3.0).mid == pytest.approx(2.0)
    for bad in ((2.0, 1.0), (0.0, float("inf"))):
        with pytest.raises(ValueError):
            Range(*bad)
    with pytest.raises(ValueError, match="above zero"):
        Range(0.0, 1.0, log=True)


def test_names_that_cannot_vary_are_refused_with_the_names_that_can():
    with pytest.raises(TypeError, match="mean_intensity_wcm2") as e:
        viz.small_multiple(ARGON, wavelength=(700, 900))
    assert "'wavelength' cannot vary" in str(e.value)
    with pytest.raises(TypeError, match="cannot vary"):
        viz.small_multiple("photon_ladder", colour=(1, 2))
    with pytest.raises(TypeError, match="give at least one range"):
        viz.small_multiple(ARGON)
    with pytest.raises(ValueError, match="2 to 5"):
        viz.small_multiple("photon_ladder", n=6, nbar=(1.0, 20.0))
    assert {"mean_intensity_wcm2", "n_cycles", "omega_au", "cep", "n_modes"} <= set(viz.interact.__globals__[
        "varying_names"](ARGON))


# ---------------------------------------------------------------------------------------------------------------------
# without ipywidgets: a small multiple
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 5])
def test_without_ipywidgets_interact_draws_a_small_multiple(n, monkeypatch):
    monkeypatch.setitem(sys.modules, "ipywidgets", None)
    fig = viz.interact("photon_ladder", n=n, nbar=(1.0, 20.0), log=[False, True])
    assert fig.viz_record["kind"] == "small_multiple"
    assert len(fig.viz_frames) == n
    # the midpoints to three significant digits, the endpoints as given
    np.testing.assert_allclose(fig.viz_record["values"], [float(f"{v:.3g}") for v in np.geomspace(1.0, 20.0, n)])
    notes = [t.get_text() for t in fig.axes[0].texts if t.get_gid() == "note"]
    assert any("ipywidgets is not installed" in t for t in notes)
    assert any("held at the midpoint: log = True" in t for t in notes)
    for frame, values in zip(fig.viz_frames, fig.viz_values):
        frame.validate()
        assert frame.view == "photon_ladder"
        nbar = [lab for lab in frame.parameters if lab.source == "photon_ladder.nbar"][0]
        assert nbar.provenance == "set" and nbar.value == pytest.approx(values["nbar"])


def test_a_scenarios_small_multiple_draws_its_strip_and_mechanism():
    fig = viz.small_multiple(ARGON, mean_intensity_wcm2=(1e14, 3e14))
    assert fig.viz_record["values"] == pytest.approx([1e14, 2e14, 3e14])     # hi/lo < 10: linear midpoints
    for i, frame in enumerate(fig.viz_frames):
        assert frame.view == "intensity_ensemble"
        e0 = [lab for lab in frame.parameters if lab.source == "driver.E0_au"][0]
        from ultrafastq.utils import intensity_wcm2_to_E0_au
        assert e0.value == pytest.approx(intensity_wcm2_to_E0_au(fig.viz_values[i]["mean_intensity_wcm2"]))
    strips = [a for a in fig.axes[0].child_axes if str(a.get_gid()).startswith("strip:")]
    assert len(strips) == 3
    labels = " ".join(t.get_text().replace("\n", " ") for t in strips[1].texts)
    assert "intensity = 2e+14 W/cm²" in labels


def test_an_elements_small_multiple_rebuilds_it_from_its_description():
    fig = viz.small_multiple(BSVDriver(1), n_modes=(1, 10))
    assert fig.viz_record["values"] == [1, 3, 10]                            # an integer parameter, rounded
    laws = [f.panel("law").series[0].label.text for f in fig.viz_frames]
    assert laws == ["BSV, M = 1", "BSV, M = 3", "BSV, M = 10"]


# ---------------------------------------------------------------------------------------------------------------------
# with ipywidgets: sliders
# ---------------------------------------------------------------------------------------------------------------------

def test_one_slider_per_range_logarithmic_from_a_decade():
    widgets = pytest.importorskip("ipywidgets")
    w = viz.interact("photon_ladder", nbar=(1.0, 50.0), n_modes=(1, 8), kind=["thermal", "coherent", "multimode_bsv"])
    controls = {c.description: c for c in w.children if hasattr(c, "description") and c.description}
    assert isinstance(controls["nbar"], widgets.FloatLogSlider)
    assert isinstance(controls["n_modes"], widgets.IntSlider)
    assert isinstance(controls["kind"], widgets.SelectionSlider)
    assert all(c.continuous_update is False for c in controls.values())
    assert controls["nbar"].value == pytest.approx(float(f"{np.sqrt(50.0):.3g}"))            # 7.07: three digits
    assert isinstance(w.children[-1], widgets.Output)
    fig = w.redraw(nbar=10.0, kind="thermal")
    s = fig.viz_scene
    assert s.view == "photon_ladder"
    assert [lab.value for lab in s.parameters if lab.source == "photon_ladder.nbar"] == [pytest.approx(10.0)]


def test_redraw_rerenders_the_setup_labels_and_the_mechanism_not_the_observable():
    pytest.importorskip("ipywidgets")
    w = viz.interact(ARGON, mean_intensity_wcm2=(1e14, 3e14), n_cycles=(4.0, 12.0))
    a = w.redraw(mean_intensity_wcm2=1e14)
    b = w.redraw(mean_intensity_wcm2=3e14, n_cycles=6.0)
    sa, sb = a.viz_scene, b.viz_scene
    def label(s, source):
        return [x for e in s.setup.elements for x in e.labels if x.source == source][0]
    la, lb = label(sa, "driver.mean_intensity_wcm2"), label(sb, "driver.mean_intensity_wcm2")
    assert la.value == pytest.approx(1e14) and lb.value == pytest.approx(3e14)
    assert lb.provenance == "set"
    assert label(sb, "driver.n_cycles").value == pytest.approx(6.0)
    ea, eb = ([x for x in s.mechanism.parameters if x.source == "driver.E0_au"][0].value for s in (sa, sb))
    assert eb / ea == pytest.approx(np.sqrt(3.0), rel=1e-9)
    ya, yb = (s.observable.panel("spectra").series[0].data["y"] for s in (sa, sb))
    np.testing.assert_array_equal(ya, yb)                                     # the observable at the initial values
    assert "(at the initial values)" in sb.observable.title
    assert "initial values (mean_intensity_wcm2 = 1.50e14" in sb.notes[-1]          # the scenario's own


def test_an_elements_sliders_rebuild_it():
    pytest.importorskip("ipywidgets")
    w = viz.interact(BSVDriver(1), n_modes=(1, 10))
    s = w.redraw(n_modes=4).viz_scene
    assert s.panel("law").series[0].label.text == "BSV, M = 4"


def test_the_redraw_budget():
    """A move of a view's slider: the view's physics and the redraw of its panels, under 0.3 s with the
    factor-3 margin."""
    pytest.importorskip("ipywidgets")
    w = viz.interact("photon_ladder", nbar=(1.0, 50.0))
    w.redraw(nbar=3.0)
    t0 = time.perf_counter()
    w.redraw(nbar=12.0)
    assert time.perf_counter() - t0 < 0.9
