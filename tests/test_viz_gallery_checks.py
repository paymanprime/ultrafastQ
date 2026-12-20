"""The fixes of the gallery's review, each held by a check.

Cards mark a value set or default against the constructor, never "stated" (the word of a published record); signal
lines go around the elements they would cross; a parameter stacks under its element's name, a long neighbouring
label pushes a name a row lower rather than under another element, and other elements' labels keep out of a group's
frame; engines that run two-colour pulses take the second colour; laws drawn past their validity mark where it ends;
a figure whose badge is not ✓ says so in its description; a view provided by a package imports it in its code.
"""

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.viz import layout as L  # noqa: E402
from ultrafastq.viz.adapters import registry, scene_of  # noqa: E402
from ultrafastq.viz.adapters.examples import example_object  # noqa: E402
from ultrafastq.viz.schematic_setups import SETUP_CODE  # noqa: E402
from ultrafastq.viz.snippets import run_snippet  # noqa: E402


def _library_keys():
    return sorted(k for k in registry() if k.startswith("ultrafastq.") and not k.startswith("ultrafastq.viz."))


def _laid_out(name):
    return L.ensure_layout(run_snippet(SETUP_CODE[name]).scene())


def _box(scene, eid):
    e = scene.find(eid)
    spec, at = L._placed(e)
    return L.element_box(spec, at, e.size, e.angle, e.mirror)


def test_no_card_marks_a_parameter_stated():
    """A card's parameters are set or default against the object's constructor, or computed by a named call; "stated"
    belongs to a scenario's published record (the review found it on ten engine cards)."""
    marks = set()
    for key in _library_keys():
        scene = scene_of(example_object(registry()[key].example))
        for lab in scene.labels():
            if lab.role == "param":
                assert lab.provenance in ("set", "default", "computed"), (key, lab.text, lab.provenance)
                marks.add(lab.provenance)
    assert marks == {"set", "default", "computed"}


@pytest.mark.parametrize("name", sorted(SETUP_CODE))
def test_signal_lines_cross_no_other_element(name):
    """A signal line leaves its detector and reaches its signal unit around every other element (the review: through
    the other detector of Hong–Ou–Mandel interference, behind the object of ghost imaging)."""
    scene = _laid_out(name)
    for beam in scene.beams:
        if beam.carries != "signal":
            continue
        pts = L.beam_route(scene, beam)
        ends = {beam.src[0], beam.dst[0]}
        for e in scene.elements:
            if e.id in ends:
                continue
            box = _box(scene, e.id)
            for p, q in zip(pts, pts[1:]):
                assert not L._crosses(p, q, box, 0.02), (name, beam.src, beam.dst, e.id)


@pytest.mark.parametrize("name", ["ghost_imaging", "hom"])
def test_a_rerouted_signal_line_enters_a_unit_at_its_side(name):
    """A signal line ends on its unit's frame, at its top port or at a side, however the router takes it around the
    elements in its way."""
    scene = _laid_out(name)
    unit = next(e for e in scene.elements if e.glyph == "unit")
    box = _box(scene, unit.id)
    routes = [L.beam_route(scene, b) for b in scene.beams if b.carries == "signal" and b.dst[0] == unit.id]
    assert len(routes) == 2
    for r in routes:
        x, y = r[-1]
        on_side = (x == pytest.approx(box[0]) or x == pytest.approx(box[2])) and box[1] <= y <= box[3]
        on_top = y == pytest.approx(box[3]) and box[0] <= x <= box[2]
        assert on_side or on_top, (name, r[-1], box)


def _placed(name):
    scene = _laid_out(name)
    return scene, L.place_labels(scene, L.TextMetrics())


def test_a_parameter_stacks_under_its_elements_name_in_a_corner():
    """The plasma's pump amplitude goes under the plasma's name in its corner, not to the far corner over a pump."""
    scene, placed = _placed("plasma_fwm")
    by = {(pl.label.anchor, pl.label.role): pl for pl in placed}
    anchor = next(e.id for e in scene.elements if e.glyph == "plasma_slab")
    name, par = by[(anchor, "name")], by[(anchor, "param")]
    assert par.box[0] == pytest.approx(name.box[0]) and par.box[3] < name.box[1] < par.box[3] + 0.1


def test_a_long_neighbouring_label_lowers_a_name_under_its_own_element():
    """The cat generator's name sits a row lower, under the generator and joined to it by a leader, not under the
    spectrometer after it."""
    scene, placed = _placed("electron_herald_cat")
    gen = next(e.id for e in scene.elements if e.glyph == "near_field_structure")
    box = _box(scene, gen)
    pl = next(p for p in placed if p.label.anchor == gen and p.label.role == "name")
    cx = (pl.box[0] + pl.box[2]) / 2
    assert box[0] <= cx <= box[2] and pl.leader is not None


def test_other_elements_labels_keep_out_of_a_groups_frame():
    scene, placed = _placed("cavity_hhg")
    frames = dict(placed.frames)
    for g in scene.groups:
        for pl in placed:
            if pl.label.anchor in {e.id for e in scene.elements} and pl.label.anchor not in g.members:
                assert not L._overlaps(pl.box, frames[g.id]), (pl.text, g.id)


def test_engines_that_run_two_colour_pulses_take_the_second_colour():
    for path in ("tdse3d.solver.TDSE3D", "tdse3d.fedvr.TDSE3DFEDVR", "tdse3d.polarized.PolarizedAtom",
                 "tdse3d.nondipole3d.NondipoleAtom", "manybody.tdcis.TDCIS", "manybody.tdcis_vector.VectorTDCIS"):
        assert set(registry()[f"ultrafastq.{path}"].roles.takes) == {"driver", "field2"}, path
    from ultrafastq.tdse3d.polarized import PolarizedAtom, TwoColourVectorPulse
    s = viz.setup(TwoColourVectorPulse(0.05, 0.114, 10, ratio=0.5, angle=np.pi / 2, flat=1.0),
                  PolarizedAtom(l_max=2, bounds=np.arange(0.0, 20.0 + 1e-9, 2.0), order=6, r_abs=14.0, width=6.0))
    assert {b.carries for b in s.scene().beams} == {"driver", "field2"}


def test_laws_drawn_past_their_validity_mark_where_it_ends():
    from ultrafastq.media import GasJet, PlasmaMirror
    from ultrafastq.strong_field import RateTable
    from ultrafastq.strong_field.ionization_rates import barrier_suppression_field
    from ultrafastq.utils import E0_au_to_intensity_wcm2
    jet = scene_of(GasJet(Ip=0.579))
    ref = jet.elements[0].inset.references["E_BSI"]
    assert np.allclose(ref[0], barrier_suppression_field(0.579))
    assert any("E_BSI" in lab.text and "extrapolation" in lab.text for lab in jet.labels())
    table = scene_of(RateTable())
    ref = table.elements[0].inset.references["I_BSI"]
    assert np.allclose(ref[0], E0_au_to_intensity_wcm2(barrier_suppression_field(0.5)))
    mirror = scene_of(PlasmaMirror())
    assert np.allclose(mirror.elements[0].inset.references["model switch (CWE | ROM)"][0], 1.0)


def test_the_plasma_pairs_card_prints_the_rate_of_its_entangled_configuration():
    from ultrafastq.media import PlasmaFWM
    obj = PlasmaFWM()
    labels = {lab.text.split(" = ")[0]: lab for lab in scene_of(obj).labels() if lab.role == "param"}
    lab = labels["growth rate (orthogonal pumps)"]
    assert lab.value == pytest.approx(obj.orthogonal_growth_rate(), rel=1e-3) and "log negativity" in labels


def test_a_figure_whose_badge_is_not_valid_says_so_in_its_description():
    import ultrafastq.benchmarks  # noqa: F401  (registers evidence_graph)
    import ultrafastq.expdata  # noqa: F401  (registers inference_chain)
    import ultrafastq.hierarchy  # noqa: F401  (registers hierarchy_graph)
    words = {"edge": "! caution", "outside": "✕ outside validity", "unknown": "? validity unknown"}
    seen = set()
    for v in viz.list_mechanisms():
        s = viz.mechanism_scene(name=v.name)
        plt.close("all")
        if s.validity.status != "inside":
            assert words[s.validity.status] in s.description, v.name
            seen.add(s.validity.status)
    assert seen == {"edge", "outside", "unknown"}


def test_a_view_provided_by_a_package_imports_it_in_its_code():
    import ultrafastq.benchmarks  # noqa: F401
    import ultrafastq.expdata  # noqa: F401
    import ultrafastq.hierarchy  # noqa: F401
    provided = [v for v in viz.list_mechanisms() if v.provider != "ultrafastq.viz"]
    assert {v.name for v in provided} >= {"hierarchy_graph", "inference_chain", "evidence_graph"}
    for v in provided:
        assert f"import {v.provider}" in v.code, v.name
