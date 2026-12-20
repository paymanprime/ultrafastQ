# SPDX-License-Identifier: MIT
"""The composer of figures for print (``viz.paper_figure``), setups laid out for print (``viz.print_scene``), one
panel of a view drawn into an axes (``viz.draw_panel``), and the gas jet's photoelectron output."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from ultrafastq import viz  # noqa: E402
from ultrafastq.drivers import BSVDriver  # noqa: E402
from ultrafastq.measure import Spectrometer  # noqa: E402
from ultrafastq.media import GasJet  # noqa: E402
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer  # noqa: E402
from ultrafastq.scenario import Scenario  # noqa: E402
from ultrafastq.viz import figure as F  # noqa: E402

SRC = "tests/test_viz_figure.py"


def _scan_plot() -> viz.Plot:
    x = np.linspace(0.5, 2.5, 9)
    return F.plot([F.line(x, 40 + 10 * x, label="ensemble", role="driver", source=SRC),
                   F.line(x, 40 + 6 * x, label="mean field", role="harmonic", style="dashed", source=SRC)],
                  x="intensity (10¹⁴ W/cm²)", y="end (order)",
                  marks=[F.hline(50.0, "coherent end", source=SRC)])


# ---------------------------------------------------------------------------------------------------------------------
# print_scene
# ---------------------------------------------------------------------------------------------------------------------

def test_print_scene_keeps_the_names_and_the_values_asked_for():
    s = viz.print_scene(Scenario.preset("argon-bsv"),
                        show={"driver.mean_intensity_wcm2": None, "driver.params.n_modes": "M = {value}"},
                        names={"target": "argon atom"})
    texts = {lab.text for lab in s.labels()}
    assert "intensity = 1.5×10¹⁴ W/cm²" in texts                  # a power of ten as a paper writes it
    assert "M = 1" in texts
    assert "argon atom" in texts and "BSV driver" in texts
    assert not any("assumed" in t or "default" in t for t in texts)
    params = [lab for lab in s.labels() if lab.role == "param"]
    assert len(params) == 2 and all(lab.provenance == "stated" for lab in params)
    assert s.footnotes == () and s.legend == () and s.title is None
    assert "detector" not in {e.id for e in s.elements}           # the unstated detector is left out
    assert all("detector" not in (b.src[0], b.dst[0]) for b in s.beams)
    s.validate()


def test_print_scene_keeps_a_placeholder_and_the_legend_when_asked():
    s = viz.print_scene(Scenario.preset("argon-bsv"), placeholders=True, legend=True)
    assert "detector" in {e.id for e in s.elements}
    assert set(s.legend) <= {"driver", "field2", "harmonic", "electron", "quantum", "signal"} and s.legend


def test_print_scene_names_what_it_cannot_show():
    with pytest.raises(KeyError, match="no value 'driver.nothing'"):
        viz.print_scene(Scenario.preset("argon-bsv"), show=["driver.nothing"])
    with pytest.raises(KeyError, match="no element 'nobody'"):
        viz.print_scene(Scenario.preset("argon-bsv"), names={"nobody": "x"})
    with pytest.raises(ValueError, match=r"Scenario.preset\('argon-bsv'\)"):     # a preset is drawn from its scenario
        viz.print_scene("argon-bsv")


def test_print_scene_draws_a_named_setup_and_scales_its_spacing():
    full = viz.print_scene("homodyne", spacing=1.0)
    tight = viz.print_scene("homodyne", spacing=0.5)
    xs_full = sorted(e.at[0] for e in full.elements)
    xs_tight = sorted(e.at[0] for e in tight.elements)
    assert xs_tight == pytest.approx([0.5 * x for x in xs_full])


# ---------------------------------------------------------------------------------------------------------------------
# the composer
# ---------------------------------------------------------------------------------------------------------------------

def _figure() -> F.PaperFigure:
    fig = viz.paper_figure(ratios=(1.4, 1, 1))
    fig.setup(0, Scenario.preset("argon-bsv"), show={"driver.params.n_modes": "M = {value}"})
    fig.plot(1, _scan_plot(), title="the end against intensity")
    fig.draw(2, lambda ax: ax.plot([0, 1], [0, 1]), title="a drawing of your own", reads=["a.json"])
    return fig


def test_a_figure_letters_its_panels_and_lines_up_its_rows():
    fig = _figure()
    mfig = fig.render()
    assert mfig.get_size_inches() == pytest.approx((7.0, 2.3))
    letters = [t.get_text() for ax in fig.axes for t in ax.texts if t.get_gid() == "panel-letter"]
    assert letters == ["(a)", "(b)", "(c)"]
    titles = [t.get_text() for ax in fig.axes for t in ax.texts if t.get_gid() == "panel-title"]
    assert titles == ["the end against intensity", "a drawing of your own"]
    tops = {round(ax.get_position().y1, 4) for ax in fig.axes[1:]}
    assert len(tops) == 1                                          # the plots of a row share their top edge
    assert fig.problems() == []
    rec = fig.record
    assert [p["letter"] for p in rec["panels"]] == ["a", "b", "c"]
    assert rec["panels"][0]["kind"] == "setup" and rec["panels"][0]["shows"] == ["M = 1"]
    assert rec["panels"][1]["sources"] == [SRC]
    assert fig.reads() == sorted([SRC, "a.json"])


def test_every_text_of_a_figure_stays_inside_it_and_apart():
    fig = _figure()
    mfig = fig.figure
    r = mfig.canvas.get_renderer()
    fb = mfig.bbox
    for ax in fig.axes:
        bb = ax.get_tightbbox(r)
        assert bb.x0 >= fb.x0 - 1 and bb.x1 <= fb.x1 + 1 and bb.y0 >= fb.y0 - 1 and bb.y1 <= fb.y1 + 1


def test_a_view_panel_records_its_badge_and_the_caption_must_state_it():
    fig = viz.paper_figure(ratios=(1, 1), width="column", height=1.8)
    fig.view(0, "photon_ladder", plot=0, kind="thermal", nbar=2.0)
    fig.view(1, "depletion", plot=0, intensity_wcm2=3e14)       # a field above barrier suppression: ✕
    rec = fig.record["panels"]
    assert rec[0]["view"] == "photon_ladder" and rec[1]["view"] == "depletion"
    assert rec[0]["params"] and rec[1]["defaults"]               # what was set, and the defaults it computed with
    assert fig.badges() == {"b": "✕ outside validity"}
    assert any("(b): its badge" in p for p in fig.problems())
    fig.caption("(a) A thermal ladder; the depletion beside it is outside the model's validity. (b) Depletion.")
    assert any("(b): its badge" in p for p in fig.problems())   # stated, but where the caption describes (a)
    fig.caption("(a) A thermal ladder. (b) Depletion at 3×10¹⁴ W/cm², outside the validity of the rate model.")
    assert not any("badge" in p for p in fig.problems())


def test_the_caption_states_a_badge_where_it_describes_the_panel():
    cap = ("(a) A setup. (b) The POVM Π_k(n) of a detector, with caution near n = 0. (c)–(e) Three views, outside "
           "the model. (f, g) Views without a validity statement. (h) and (i) Two plots.")
    for letter, word, said in [("b", "caution", True), ("c", "outside", True), ("d", "outside", True),
                               ("e", "outside", True), ("f", "validity", True), ("g", "validity", True),
                               ("h", "validity", False), ("a", "caution", False)]:
        assert F.caption_states(cap, letter, word) is said, (letter, word)


def test_a_setup_that_prints_a_value_a_view_computes_with_another_is_a_problem():
    driver = BSVDriver(n_modes=4)
    fig = viz.paper_figure(ratios=(1, 1.4), height=2.0)
    fig.setup(0, viz.setup(driver), show={"BSVDriver.n_modes": "M = {value:g}"})
    fig.view(1, "field_object", plot=0)                            # its default two modes
    assert any("prints n_modes = 4" in p and "n_modes = 2" in p for p in fig.problems())
    fig.view(1, "field_object", plot=0, obj=driver)                # the drawn driver itself
    assert not any("prints n_modes" in p for p in fig.problems())
    assert fig.record["panels"][1]["object"] == "BSVDriver"


def test_print_sets_subscripts_and_the_minus_sign():
    assert F.print_text("shot intensity / I_sat") == r"shot intensity / $I_{\mathrm{sat}}$"
    assert F.print_text("γ + Γ_SR") == r"γ + $\Gamma_{\mathrm{SR}}$"
    assert F.print_text("p_z (a.u.)") == r"$p_{z}$ (a.u.)"                    # a variable stays italic
    assert F.print_text("k_⊥") == r"$k_{\perp}$" and F.print_text("x_θ") == r"$x_{\theta}$"
    assert F.print_text("−Ip = -15.76") == "−Ip = −15.76"
    assert F.print_text("ρ = 1.6e-12") == "ρ = 1.6×10⁻¹²" and F.print_text("1e-3") == "10⁻³"
    for kept in ("harmonic_state", "c4_share", "x-axis", "$x_1$"):            # code names, hyphens, mathematics
        assert F.print_text(kept) == kept
    fig = viz.paper_figure(ratios=(1,), width="column", height=1.8)
    x = np.linspace(1, 3, 5)
    fig.plot(0, F.plot([F.line(x, x, label="c_e at -1", source=SRC)], x="I / I_sat", y="end"))
    fig.render()
    texts = [t.get_text() for ax in fig.figure.axes for t in ax.findobj(lambda a: hasattr(a, "get_text"))]
    assert r"I / $I_{\mathrm{sat}}$" in texts and r"$c_{\mathrm{e}}$ at −1" in texts
    assert fig.problems() == []


def test_problems_find_overlapping_and_small_type():
    fig = viz.paper_figure(ratios=(1,), width="column", height=1.6)

    def crowded(ax):
        ax.text(0.5, 0.5, "one label", transform=ax.transAxes, fontsize=7)
        ax.text(0.5, 0.5, "another label", transform=ax.transAxes, fontsize=5)

    fig.draw(0, crowded)
    found = fig.problems()
    assert any("overlaps" in p for p in found)
    assert any("under 6 pt" in p for p in found)
    with pytest.raises(ValueError, match="problems"):
        fig.save("unused.pdf")


def test_saving_twice_gives_the_same_bytes(tmp_path):
    a = _figure().save(tmp_path / "a.pdf")
    b = _figure().save(tmp_path / "b.pdf")
    assert a.read_bytes() == b.read_bytes()
    png = _figure().save(tmp_path / "a.png", dpi=150)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_figure_refuses_undeclared_and_unknown_panels():
    fig = viz.paper_figure(ratios=(1, 1))
    fig.plot(0, _scan_plot())
    with pytest.raises(ValueError, match="not declared"):
        fig.render()
    with pytest.raises(IndexError):
        fig.plot(2, _scan_plot())
    with pytest.raises(ValueError):
        viz.paper_figure()
    fig.empty(1)
    assert [p["letter"] for p in fig.record["panels"]] == ["a"]


def test_rows_of_a_figure_and_a_colour_bar():
    x = np.linspace(-1, 1, 30)
    z = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2))
    image = viz.Plot(id="map", series=(viz.Series("image", {"x": x, "y": x, "z": z}, "quantum", SRC),),
                     x=viz.Axis("x"), y=viz.Axis("p"), colorbar="W(x, p)", aspect="equal")
    fig = viz.paper_figure(rows=[(1, 1), (2, 1, 1)], height=4.0)
    fig.plot(0, image, title="a map with its colour bar")
    for k in range(1, 5):
        fig.plot(k, _scan_plot())
    fig.render()
    assert len(fig.axes) == 5
    assert fig.problems() == []
    assert len(fig.figure.axes) == 6                                # the colour bar's axes too


def test_draw_panel_draws_one_plot_of_a_view_into_an_axes():
    import matplotlib.pyplot as plt
    ms = viz.mechanism_scene(name="photon_ladder", kind="thermal", nbar=2.0)
    with viz.style("paper"):
        fig, ax = plt.subplots(figsize=(2.0, 1.6))
        viz.draw_panel(ax, ms.panels[0], theme="paper")
        assert ax.lines or ax.patches or ax.collections
        plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# the gas jet gives photoelectrons at a second output
# ---------------------------------------------------------------------------------------------------------------------

def test_an_electron_arm_after_a_gas_jet_receives_the_photoelectrons():
    s = viz.setup(BSVDriver(n_modes=1), GasJet(Ip=0.579), [viz.arm(Spectrometer()), viz.arm(ElectronSpectrometer())])
    s.validate()
    roles = s.roles()
    assert "electron" in roles["electron_spectrometer"] and "harmonic" not in roles["electron_spectrometer"]
    assert "harmonic" in roles["spectrometer"] and "electron" not in roles["spectrometer"]


def test_a_gas_jet_on_one_path_passes_its_light_and_keeps_its_electrons():
    s = viz.setup(BSVDriver(n_modes=1), GasJet(Ip=0.579), Spectrometer())
    sc = s.scene()
    carried = {b.carries for b in sc.beams if b.dst[0] == "spectrometer"}
    assert carried == {"driver", "harmonic"}
    assert all(e.glyph != "beam_dump" for e in sc.elements)        # no dump at the unused output
    with pytest.raises(viz.SetupError):
        viz.setup(BSVDriver(n_modes=1), GasJet(Ip=0.579), ElectronSpectrometer()).validate()


# ---------------------------------------------------------------------------------------------------------------------
# the diagnostics: text and legends on data, leaders
# ---------------------------------------------------------------------------------------------------------------------

def test_diagnostics_report_a_text_on_the_data_and_refuse_nothing():
    """A note placed on a drawn curve passes the gate of text against text and is reported by the diagnostics, with
    its panel; the same note beside the curve is not."""
    x = np.linspace(0.0, 1.0, 50)
    for at, on_curve in (((0.5, 0.5), True), ((0.15, 0.85), False)):
        fig = viz.paper_figure(ratios=(1.0, 1.0), height=2.4)
        fig.plot(0, F.plot([F.line(x, x, role="driver", source=SRC)], x="x", y="y", legend=False,
                           marks=[F.note(at[0], at[1], "a note", source=SRC)]))
        fig.plot(1, F.plot([F.line(x, 1 - x, role="harmonic", source=SRC)], x="x", y="y", legend=False))
        fig.render()
        assert fig.problems() == []
        found = fig.diagnostics()
        assert (found == ["(a): the text 'a note' lies on a curve"]) if on_curve else (found == [])


def test_axes_diagnostics_name_what_a_text_a_legend_and_a_leader_lie_on():
    """On a plain axes: a text on a curve, on a marker and on a bar; a legend over a curve and over a band; a leader
    through a text and one that starts on another element than its own. Texts clear of the data and a leader from its
    own element to its label are not reported."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    from ultrafastq.viz.testing import _renderer

    def axes():
        ax = Figure(figsize=(4.0, 3.0), dpi=100).add_subplot()
        ax.set(xlim=(0, 10), ylim=(0, 10))
        return ax

    ax = axes()
    ax.plot([0, 10], [0, 10], color="k")
    ax.scatter([2.0], [8.0], s=30.0)
    ax.bar([8.0], [3.0], width=1.0)
    ax.text(5.0, 5.0, "on the curve", ha="center", va="center")
    ax.text(2.0, 8.0, "on the marker", ha="center", va="center")
    ax.text(8.0, 1.5, "on the bar", ha="center", va="center")
    ax.text(6.0, 9.2, "clear", ha="center", va="center")
    found = F._axes_diagnostics(ax, _renderer(ax))
    assert found == ["the text 'on the curve' lies on a curve", "the text 'on the marker' lies on a marker",
                     "the text 'on the bar' lies on a bar"]

    for draw, what in ((lambda a: a.plot([0, 10], [9.5, 9.5], color="k", label="line"), "a curve"),
                       (lambda a: (a.fill_between([0, 10], 8.0, 10.0, label="band"), None)[1], "a band")):
        ax = axes()
        draw(ax)
        ax.legend(loc="upper right")
        assert F._axes_diagnostics(ax, _renderer(ax)) == [f"the legend lies on {what}"]
        ax = axes()
        draw(ax)
        ax.legend(loc="lower left")
        assert F._axes_diagnostics(ax, _renderer(ax)) == []

    ax = axes()
    for eid, x0 in (("a", 1.0), ("b", 4.0)):
        ax.add_patch(Rectangle((x0, 1.0), 2.0, 2.0, gid=f"element:{eid}"))
    ax.text(2.0, 8.5, "label of a", ha="center", va="center")
    ax.text(2.0, 5.5, "another label", ha="center", va="center")
    ax.plot([2.0, 2.0], [3.0, 8.2], gid="leader:a:0")                  # through the other label
    assert F._axes_diagnostics(ax, _renderer(ax)) == ["the leader of 'label of a' runs through the text 'another label'"]
    ax = axes()
    for eid, x0 in (("a", 1.0), ("b", 4.0)):
        ax.add_patch(Rectangle((x0, 1.0), 2.0, 2.0, gid=f"element:{eid}"))
    ax.text(8.0, 8.5, "label of a", ha="center", va="center")
    ax.plot([5.0, 7.6], [3.0, 8.2], gid="leader:a:0")                  # from the box of b
    assert F._axes_diagnostics(ax, _renderer(ax)) == ["the leader of 'label of a' starts on the element 'b', not on its own ('a')"]
    ax = axes()
    for eid, x0 in (("a", 1.0), ("b", 4.0)):
        ax.add_patch(Rectangle((x0, 1.0), 2.0, 2.0, gid=f"element:{eid}"))
    ax.text(2.0, 8.5, "label of a", ha="center", va="center")
    ax.plot([2.0, 2.0], [3.0, 8.2], gid="leader:a:0")
    assert F._axes_diagnostics(ax, _renderer(ax)) == []


def test_the_rosette_names_its_times_beside_the_curve():
    """The labels of the three arrows of the bicircular rosette lie on no part of the curve, in a panel of the
    paper's size."""
    from ultrafastq.media import BicircularDriver
    fig = viz.paper_figure(ratios=(1.45, 0.75, 1.3), height=2.2)
    fig.view(0, "bicircular_rosette", obj=BicircularDriver(0.012, 0.012, 0.057), plot="orders")
    fig.view(1, "bicircular_rosette", obj=BicircularDriver(0.012, 0.012, 0.057), plot="rosette")
    fig.view(2, "bicircular_rosette", obj=BicircularDriver(0.03, 0.03, 0.114), plot="rosette")
    fig.render()
    assert not [d for d in fig.diagnostics() if "lies on a curve" in d and "t₁" in d]
    texts = [t.get_text() for ax in fig._axes[1:] for t in ax.texts]
    assert sum("t₁" in t for t in texts) == 6


def test_a_modelled_element_takes_drawing_parameters_and_an_aligned_molecule_lies_across_the_beam():
    """``drawn`` reaches the glyph (a second field's pulse) and prints nothing; a parameter the glyph does not have is
    refused; a molecule with ``alignment="parallel"`` is turned by 90 degrees in a setup, its second input entering
    from below, and the second field keeps its own role on its beam."""
    from ultrafastq.drivers import CoherentDriver
    noise = viz.modelled("2ω, thermal", by="ultrafastq.qhhg.noise_symmetry_breaking.mode_moments", glyph="laser_pulse",
                         gives=("field2",), drawn={"role": "field2", "cycles": 12.0}, kind="thermal")
    assert dict(noise.drawn) == {"role": "field2", "cycles": 12.0}
    assert [lab.text for lab in noise.labels()] == ["kind = thermal"]
    with pytest.raises(ValueError, match="no drawing parameter 'colour'"):
        viz.modelled("x", by="ultrafastq.qhhg.noise_symmetry_breaking.mode_moments", glyph="laser_pulse",
                     gives=("field2",), drawn={"colour": "red"})
    by = "ultrafastq.qhhg.noise_symmetry_breaking.h2plus_even_harmonic_response"
    scenes = {}
    for name, extra in (("aligned", {"alignment": "parallel"}), ("plain", {})):
        mol = viz.modelled("H₂⁺", by=by, glyph="molecule", takes=("driver", "field2"), gives=("harmonic",), **extra)
        scenes[name] = viz.print_scene(viz.setup((CoherentDriver(name="780 nm"), noise), mol, Spectrometer()))
    el = {name: next(e for e in sc.elements if e.glyph == "molecule") for name, sc in scenes.items()}
    assert el["aligned"].angle == 90.0 and el["plain"].angle == 0.0
    ports = el["aligned"].ports
    assert tuple(ports["in"].at) == (0.0, 0.5) and tuple(ports["in_b"].at) == (-0.5, 0.0) and ports["in_b"].angle == 0.0
    pulse = next(e for e in scenes["aligned"].elements if e.glyph == "laser_pulse" and e.params)
    assert pulse.params == {"role": "field2", "cycles": 12.0}
    carried = {b.carries for b in scenes["aligned"].beams if b.src[0] == pulse.id}
    assert carried == {"field2"}
    from matplotlib.figure import Figure

    from ultrafastq.viz.glyphs import draw_glyph
    with pytest.raises(ValueError, match="second field"):
        draw_glyph("laser_pulse", Figure().add_subplot(), (0.0, 0.0), role="harmonic")


def test_a_leader_starts_on_its_own_element_and_crosses_no_placed_label():
    """The leader's foot is the point of its anchor nearest the label, or the anchor's centre where that point lies on
    another element; a segment through a box is recognized."""
    from ultrafastq.viz import layout as L
    anchor, label = (0.0, 0.0, 1.0, 0.4), (1.2, 0.8, 2.0, 1.0)
    foot, head = L._leader(anchor, label)
    assert foot == (1.0, 0.4) and head[0] < 1.3
    foot2, _ = L._leader(anchor, label, others=[(1.0, 0.0, 2.0, 0.6)])       # the corner touches the neighbour
    assert foot2 == (0.5, 0.2)
    assert L._runs_through((0.0, 0.0), (2.0, 2.0), [(0.9, 0.9, 1.1, 1.1)])
    assert not L._runs_through((0.0, 0.0), (2.0, 2.0), [(0.0, 1.5, 0.5, 2.0)])

