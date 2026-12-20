"""The scene model and the layouts (ultrafastq.viz.scene and viz.layout): frozen data, an exact JSON round trip, every
validation rule, deterministic beamline layouts with branches and merges, beam routes, and label placement without
overlap on random beamlines (a seeded sweep, and a Hypothesis search where installed)."""

import dataclasses
import json
import os

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from ultrafastq import viz  # noqa: E402
from ultrafastq.viz import Beam, Element, Inset, Label, Port, Scene  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402
from ultrafastq.viz.layout import beam_route, layout_beamline, topo_order  # noqa: E402

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
    HAVE_HYP = True
except ImportError:  # pragma: no cover - exercised only without the test extra
    HAVE_HYP = False


def lab(text, anchor, provenance="set", role="param", source=None, value=None):
    if source is None:
        source = {"set": f"Obj.{anchor}", "default": f"Obj.{anchor}", "computed": "obj.call()"}.get(provenance)
    return Label(text, value, None, source, provenance, anchor, role)


def full_scene():
    inset = Inset(kind="line", data={"x": np.linspace(0, 1, 5), "y": np.arange(5, dtype=np.int64),
                                     "top_x": np.array([0.2, 0.7]), "top_text": np.array(["a", "b"])},
                  xlabel="x", ylabel="y", source="obj.law()", yscale="log",
                  references={"ref": np.vstack([np.linspace(0, 1, 3), np.ones(3)])}, top_label="top",
                  role="driver", xlim=(0, 1), ylim=(1e-3, 10))
    cplx = Inset(kind="image", data={"x": np.arange(2.0), "y": np.arange(3.0), "z": np.ones((3, 2)) * (1 + 2j)},
                 xlabel="x", ylabel="p", source="obj.wigner()")
    els = (Element("a", "laser_pulse", params={"cycles": 6.0, "envelope": "sin2"},
                   labels=(lab("A", "a", role="name"), lab("n = 2", "a", value=2.0),
                           lab("mean = (0, 1)", "a", value=(0.0, 1.0)), lab("g2 = 1.5", "a", "computed", value=1.5)),
                   inset=inset),
           Element("b", "beam_splitter", params={"ratio": 0.3}, labels=(lab("note", "b", "stated", "note", "Obj"),),
                   inset=cplx, angle=15.0, size=1.2, mirror=True, at=(1.5, -0.25)),
           Element("c", "photodiode", labels=(lab("x", "c", "default"),)))
    beams = (Beam(("a", "out"), ("b", "in"), "driver", label=lab("ω", "a", role="beam")),
             Beam(("b", "out_t"), ("c", "in"), "quantum"))
    return Scene(els, beams, title="T", description="A test scene.")


def test_scene_classes_are_frozen():
    s = full_scene()
    objs = [s, s.elements[0], s.elements[0].labels[0], s.elements[0].inset, s.beams[0],
            Port("in", (0.0, 0.0), 0.0)]
    for o in objs:
        f = dataclasses.fields(o)[0].name
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(o, f, None)


def test_json_round_trip_is_exact():
    s = full_scene()
    s.validate()
    text = json.dumps(s.to_dict())
    back = Scene.from_dict(json.loads(text))
    assert back == s
    assert json.dumps(back.to_dict()) == text
    ins = back.elements[0].inset
    assert ins.data["y"].dtype == np.int64 and ins.data["top_text"].dtype.kind == "U"
    assert back.elements[1].inset.data["z"].dtype == np.complex128
    assert back.elements[0].labels[2].value == (0.0, 1.0)
    assert back.elements[1].mirror is True and back.elements[1].at == (1.5, -0.25)
    grid = viz.layout_grid([s, s], ncols=2)
    assert Scene.from_dict(json.loads(json.dumps(grid.to_dict()))) == grid


def _broken():
    good = full_scene()
    e0, e1, e2 = good.elements
    r = dataclasses.replace
    yield "unique", r(good, elements=(e0, e1, r(e2, id="a")))
    yield "not registered", r(good, elements=(e0, e1, r(e2, glyph="photo_diode")))
    yield "does not exist", r(good, beams=good.beams + (Beam(("a", "out"), ("zz", "in"), "driver"),))
    yield "has no port", r(good, beams=good.beams + (Beam(("c", "out"), ("a", "in"), "driver"),))
    yield "carries", r(good, beams=(Beam(("a", "out"), ("b", "in"), "plasma"),))
    yield "anchor", r(good, elements=(r(e0, labels=(lab("x", "nowhere"),)), e1, e2))
    yield "computed value must name the call", r(good, elements=(r(e0, labels=(lab("x", "a", "computed",
                                                                                   source=""),)), e1, e2))
    yield "inset must name the call", r(good, elements=(r(e0, inset=r(e0.inset, source="")), e1, e2))
    yield "must name its attribute", r(good, elements=(r(e0, labels=(lab("x", "a", "set", source="attr"),)), e1, e2))
    yield "must name its attribute", r(good, elements=(r(e0, labels=(Label("x", 1.0, None, None, "default", "a"),)),
                                                       e1, e2))
    yield "unknown provenance", r(good, elements=(r(e0, labels=(lab("x", "a", "guessed", source="Obj.a"),)), e1, e2))
    yield "no description", r(good, description="  ")
    yield "unknown layout", r(good, layout="spiral")
    yield "at least one panel", Scene(elements=(), layout="grid", description="empty grid")


@pytest.mark.parametrize("rule,scene", list(_broken()), ids=[r for r, _ in _broken()])
def test_validate_rejects(rule, scene):
    with pytest.raises(ValueError, match=rule):
        scene.validate()


def chain(glyphs, gap=None):
    els = tuple(Element(f"e{i}", g) for i, g in enumerate(glyphs))
    beams = tuple(Beam((f"e{i}", "out"), (f"e{i + 1}", "in"), "driver") for i in range(len(glyphs) - 1))
    return Scene(els, beams, description="a chain")


def test_beamline_layout_is_deterministic():
    s = chain(["laser_pulse", "lens", "gas_jet", "filter", "spectrometer"])
    a, b = layout_beamline(s), layout_beamline(s)
    assert [e.at for e in a.elements] == [e.at for e in b.elements]
    # element i+1 sits at x_i + w_i/2 + gap + w_(i+1)/2, on y = 0
    xs = [e.at[0] for e in a.elements]
    ws = [viz.glyph_info(g).box[0] for g in ["laser_pulse", "lens", "gas_jet", "filter", "spectrometer"]]
    for i in range(4):
        assert xs[i + 1] == pytest.approx(xs[i] + ws[i] / 2 + 0.4 + ws[i + 1] / 2)
    assert all(e.at[1] == 0.0 for e in a.elements)
    # the order follows the beams, not the order of the elements
    shuffled = Scene(tuple(reversed(s.elements)), s.beams, description="a chain")
    assert topo_order(shuffled) == ["e0", "e1", "e2", "e3", "e4"]
    c = layout_beamline(shuffled)
    assert {e.id: e.at for e in c.elements} == {e.id: e.at for e in a.elements}


def two_splitters():
    els = (Element("src", "laser_pulse"), Element("bs1", "beam_splitter"), Element("d1", "photodiode"),
           Element("bs2", "beam_splitter"), Element("d2", "photodiode"), Element("d3", "click_detector"))
    beams = (Beam(("src", "out"), ("bs1", "in"), "driver"), Beam(("bs1", "out_r"), ("d1", "in"), "driver"),
             Beam(("bs1", "out_t"), ("bs2", "in"), "driver"), Beam(("bs2", "out_r"), ("d2", "in"), "driver"),
             Beam(("bs2", "out_t"), ("d3", "in"), "driver"))
    return Scene(els, beams, description="two splitters, each with a branch")


def test_branch_opens_at_plus_and_minus_90_degrees():
    s = layout_beamline(two_splitters())
    at = {e.id: e.at for e in s.elements}
    assert at["d1"][0] == pytest.approx(at["bs1"][0]) and at["d1"][1] > at["bs1"][1]          # the first: up
    assert at["d2"][0] == pytest.approx(at["bs2"][0]) and at["d2"][1] < at["bs2"][1]          # the second: down
    assert s.find("bs1").mirror is False and s.find("bs2").mirror is True
    from ultrafastq.viz.glyphs import place_ports
    spec = viz.glyph_info("beam_splitter")
    assert place_ports(spec, at["bs1"])["out_r"][1] == pytest.approx(90.0)
    assert place_ports(spec, at["bs2"], mirror=True)["out_r"][1] == pytest.approx(-90.0)
    # the branch beams leave vertically and end on the detector's box
    up = beam_route(s, s.beams[1])
    assert up[0][0] == pytest.approx(at["bs1"][0]) and up[-1][0] == pytest.approx(at["bs1"][0])
    assert up[-1][1] > up[0][1]


def merge_scene(arm_t, arm_r):
    els = [Element("src", "laser_pulse"), Element("bs1", "beam_splitter")]
    beams = [Beam(("src", "out"), ("bs1", "in"), "driver")]
    prev_t, port_t = "bs1", "out_t"
    for i, g in enumerate(arm_t):
        els.append(Element(f"t{i}", g))
        beams.append(Beam((prev_t, port_t), (f"t{i}", "in"), "driver"))
        prev_t, port_t = f"t{i}", "out"
    prev_r, port_r = "bs1", "out_r"
    for i, g in enumerate(arm_r):
        els.append(Element(f"r{i}", g))
        beams.append(Beam((prev_r, port_r), (f"r{i}", "in"), "quantum"))
        prev_r, port_r = f"r{i}", "out"
    els.append(Element("bs2", "beam_splitter"))
    beams += [Beam((prev_t, port_t), ("bs2", "in"), "driver"), Beam((prev_r, port_r), ("bs2", "in_r"), "quantum")]
    return Scene(tuple(els), tuple(beams), description="two arms merging")


@pytest.mark.parametrize("arm_t,arm_r", [(["lens"], ["flat_mirror", "delay_stage", "lens"]),
                                         (["lens", "delay_stage", "filter"], ["flat_mirror"])])
def test_merge_places_at_the_longer_path(arm_t, arm_r):
    s = layout_beamline(merge_scene(arm_t, arm_r))
    gap = 0.4
    w2 = viz.glyph_info("beam_splitter").box[0]

    def next_x(eid):
        e = s.find(eid)
        return e.at[0] + viz.glyph_info(e.glyph).box[0] / 2 + gap + w2 / 2

    tail_t, tail_r = f"t{len(arm_t) - 1}", f"r{len(arm_r) - 1}"
    bs2 = s.find("bs2")
    assert bs2.at[0] == pytest.approx(max(next_x(tail_t), next_x(tail_r)))
    assert bs2.at[1] == 0.0                                     # on the path into its main input
    assert bs2.mirror is True                                   # its second input comes from above
    route = beam_route(s, s.beams[-1])                          # the reflected arm reaches it with one corner,
    dirs = [(round(q[0] - p[0], 9) != 0, round(q[1] - p[1], 9) != 0) for p, q in zip(route, route[1:])]
    assert sum(1 for a, b in zip(dirs, dirs[1:]) if a != b) == 1
    top = (bs2.at[0], viz.glyph_info("beam_splitter").box[1] / 2)   # through its top port
    assert any(abs(p[0] - top[0]) < 1e-9 and abs(p[1] - top[1]) < 1e-9 for p in route)


def test_beam_routes_are_straight_or_orthogonal():
    s = layout_beamline(merge_scene(["lens"], ["flat_mirror", "delay_stage", "lens"]))
    for b in s.beams:
        pts = beam_route(s, b)
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            assert abs(x0 - x1) < 1e-9 or abs(y0 - y1) < 1e-9, (b, pts)


def test_grid_layout():
    panels = [chain(["laser_pulse", "gas_jet"]), chain(["cw_laser", "lens", "photodiode"]), chain(["atom"])]
    g = viz.layout_grid(panels, ncols=2)
    assert g.layout == "grid" and g.ncols == 2 and g.panels == tuple(panels) and g.description
    g.validate()
    ax = viz.render(g)
    assert len(ax.child_axes) == 3
    with pytest.raises(ValueError):
        viz.layout_grid([])


# ---------------------------------------------------------------------------------------------------------------------
# label placement on random beamlines
# ---------------------------------------------------------------------------------------------------------------------

_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 =.,()-+/σωλ²"
_MIDDLE = [s.name for s in viz.list_glyphs() if s.family in ("sources", "optics", "targets")
           and {"in", "out"} <= set(s.ports)]
_END = _MIDDLE + [s.name for s in viz.list_glyphs("detectors")]


def random_beamline(rng):
    n = int(rng.integers(2, 9))
    glyphs = [str(rng.choice(_MIDDLE)) for _ in range(n - 1)] + [str(rng.choice(_END))]
    els = []
    for i, g in enumerate(glyphs):
        labels = []
        for k in range(int(rng.integers(1, 7))):
            text = "".join(rng.choice(list(_CHARS), size=int(rng.integers(1, 31)))).strip() or "x"
            role = "name" if k == 0 and rng.random() < 0.5 else ("note" if rng.random() < 0.15 else "param")
            prov = "stated" if role == "note" else str(rng.choice(["set", "default", "computed"]))
            labels.append(lab(text, f"e{i}", prov, role, source="Obj" if role == "note" else None))
        els.append(Element(f"e{i}", g, labels=tuple(labels)))
    carries = ["driver", "harmonic", "quantum", "electron", "field2"]
    beams = tuple(Beam((f"e{i}", "out"), (f"e{i + 1}", "in"), str(rng.choice(carries))) for i in range(n - 1))
    return Scene(tuple(els), beams, description="a random beamline")


def check_labels(seed):
    rng = np.random.default_rng(seed)
    scene = random_beamline(rng)
    scene.validate()
    theme = "paper" if seed % 5 == 4 else "notebook"
    ax = viz.render(scene, theme=theme)
    assert T.label_overlaps(ax) == [], seed
    assert T.text_outside(ax) == [], seed
    assert T.smallest_font(ax) >= (7.0 if theme == "paper" else 8.0), seed


CASES = int(os.environ.get("ULTRAFASTQ_VIZ_PROPERTY_CASES", "25"))     # the done-check of WP4 ran 500


@pytest.mark.property
@pytest.mark.parametrize("seed", range(CASES))
def test_random_beamlines_have_no_overlapping_labels(seed):
    check_labels(seed)


if HAVE_HYP:
    @pytest.mark.property
    @settings(max_examples=10, deadline=None)
    @given(seed=st.integers(0, 10**6))
    def test_random_beamlines_have_no_overlapping_labels_hypothesis(seed):
        check_labels(seed)
else:
    @pytest.mark.skip(reason="hypothesis not installed; the seeded sweep above covers the same property")
    def test_random_beamlines_have_no_overlapping_labels_hypothesis():
        pass


def test_dense_scene_places_thirty_labels_without_overlap():
    scene = T.dense_labels_scene()
    assert len(scene.labels()) == 30
    ax = viz.render(scene)
    assert T.label_overlaps(ax) == [] and T.text_outside(ax) == []
