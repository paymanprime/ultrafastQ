"""The glyph library (ultrafastq.viz.glyphs): 73 glyphs in five families (60 base glyphs, 12 for the setups of the
tutorials, and the balanced EOS detector), each drawn in both themes
from theme tokens only, with ports on its box and a drawn extent that matches the declared box, placed by one transform
(scale, mirror, rotation, translation), and the two glyph sheets against their baselines."""

import ast
import importlib
import io
import math
import re
import tokenize
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import CSS4_COLORS, to_hex, to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.viz import glyphs as G  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402
from ultrafastq.viz.style import TOKENS  # noqa: E402

GLYPH_DIR = Path(G.__file__).parent

#: the base glyphs of each family, in order
BASE = {
    "sources": ["laser_pulse", "two_colour_pulse", "cw_laser", "attosecond_pulse", "frequency_comb", "bsv_source",
                "pdc_crystal", "fel_undulator", "electron_gun", "xray_source"],
    "optics": ["lens", "flat_mirror", "curved_mirror", "beam_splitter", "dichroic_mirror", "filter", "half_wave_plate",
               "quarter_wave_plate", "polarizer", "grating", "prism", "delay_stage", "iris", "fibre", "cavity", "slm"],
    "targets": ["gas_jet", "gas_cell", "capillary", "thin_film", "bulk_crystal", "nanotip", "atom", "molecule",
                "lattice_chain", "plasma_slab", "nuclear_film", "near_field_structure"],
    "detectors": ["spectrometer", "photodiode", "balanced_homodyne", "pnr_detector", "click_detector", "spad_array",
                  "emccd_camera", "xuv_spectrometer", "electron_tof", "vmi", "mcp_phosphor", "beam_dump"],
    "particles": ["wave_packet", "electron", "ion", "photon", "harmonic_comb", "field_arrow", "polarization_ellipse",
                  "helical_wavefront", "phase_space_ellipse", "energy_level"],
}
#: the 12 glyphs of the tutorials' setups: sources, optics and media
TUTORIAL = {
    "sources": ["vortex_beam", "vector_beam", "emitter_ensemble", "xray_pair_crystal", "thick_crystal", "opo_cavity"],
    "optics": ["su11_amplifier", "eo_crystal", "wollaston_prism"],
    "targets": ["chiral_medium", "kerr_crystal", "time_crystal"],
}
#: the balanced EOS detector (two diodes after a Wollaston prism), listed after the homodyne detector it is drawn beside
PAIRED = {"detectors": ("balanced_homodyne", "balanced_diodes")}
FAMILY_COUNTS = (16, 19, 15, 13, 10)
ALL = [s.name for s in viz.list_glyphs()]


def expected_names(family):
    """A family's glyphs in order: the base glyphs, then the tutorials', with a paired glyph after its neighbour."""
    names = BASE[family] + TUTORIAL.get(family, [])
    if family in PAIRED:
        after, new = PAIRED[family]
        i = names.index(after) + 1
        names = names[:i] + [new] + names[i:]
    return names


def axes():
    fig = Figure(figsize=(3, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    return ax


def test_seventy_three_glyphs_by_family():
    assert len(ALL) == 73
    for family in BASE:
        specs = viz.list_glyphs(family)
        assert [s.name for s in specs] == expected_names(family), family
        assert all(s.family == family for s in specs)
    assert [len(v) for v in BASE.values()] == [10, 16, 12, 12, 10]
    assert [len(viz.list_glyphs(f)) for f in BASE] == list(FAMILY_COUNTS)
    for s in viz.list_glyphs():
        assert s.summary, s.name
        assert set(s.params) <= set(s.defaults), s.name
        if s.family == "particles":
            assert s.ports == {}, s.name
        elif s.family == "detectors":
            assert "in" in s.ports and not any(p.startswith("out") for p in s.ports), s.name
        else:
            assert {"in", "out"} <= set(s.ports) or {"in", "out_t", "out_r"} <= set(s.ports), s.name
    for name in ("beam_splitter", "dichroic_mirror", "pdc_crystal"):
        ports = viz.glyph_info(name).ports
        assert ports["out_r"].angle == 90.0 and ports["out_t"].angle == 0.0


def _colours(artist):
    out = []
    for get in (artist.get_facecolor, artist.get_edgecolor):
        rgba = to_rgba(get())
        if rgba[3] > 0 and artist.get_linewidth() >= 0:
            out.append(to_hex(rgba[:3]).upper())
    return out


@pytest.mark.parametrize("theme", ["notebook", "dark"])
def test_every_glyph_draws_in_both_themes(theme):
    allowed = {c.upper() for c in TOKENS[theme].tokens.values()}
    for name in ALL:
        ax = axes()
        h = G.draw_glyph(name, ax, (0.0, 0.0), 1.0, theme=theme)
        assert h.artists, name
        for a in h.artists:
            for c in _colours(a):
                assert c in allowed, (theme, name, c)
            assert a.get_zorder() == 2.0
        x0, y0, x1, y1 = h.bbox
        assert x1 > x0 and y1 > y0, name
    with viz.style(theme):                                 # the active theme is the default
        h = G.draw_glyph("lens", axes())
        assert to_hex(h.artists[0].get_edgecolor()).upper() == TOKENS[theme].tokens["optic"].upper()


def test_ports_lie_on_the_box():
    for s in viz.list_glyphs():
        w, h = s.box
        for p in s.ports.values():
            x, y = p.at
            assert abs(x) <= w / 2 + 1e-9 and abs(y) <= h / 2 + 1e-9, (s.name, p)
            on_edge = min(abs(abs(x) - w / 2), abs(abs(y) - h / 2))
            assert on_edge <= 0.02, (s.name, p.name, p.at, s.box)
            # the beam leaves an "out" port outward and enters an "in" port inward
            ux, uy = math.cos(math.radians(p.angle)), math.sin(math.radians(p.angle))
            sign = 1 if p.name.startswith("out") else -1
            assert sign * (ux * x + uy * y) >= -1e-9, (s.name, p.name)


def test_drawn_extent_matches_the_declared_box():
    for s in viz.list_glyphs():
        h = G.draw_glyph(s.name, axes(), (0.0, 0.0), 1.0)
        w, hh = s.box
        x0, y0, x1, y1 = h.bbox
        for drawn, declared, size in ((x0, -w / 2, w), (x1, w / 2, w), (y0, -hh / 2, hh), (y1, hh / 2, hh)):
            assert abs(drawn - declared) <= 0.05 * max(size, 0.25), (s.name, h.bbox, s.box)


def test_one_transform_places_scales_rotates_and_mirrors():
    s = viz.glyph_info("beam_splitter")
    base = G.draw_glyph("beam_splitter", axes(), (0.0, 0.0), 1.0)
    h = G.draw_glyph("beam_splitter", axes(), (1.0, -0.5), 2.0, 90.0)
    w = base.bbox[2] - base.bbox[0]
    assert (h.bbox[2] - h.bbox[0]) == pytest.approx(2 * (base.bbox[3] - base.bbox[1]))
    assert (h.bbox[3] - h.bbox[1]) == pytest.approx(2 * w)
    (px, py), ang = h.ports["out_t"]
    assert (px, py) == pytest.approx((1.0, -0.5 + 2 * s.ports["out_t"].at[0])) and ang == pytest.approx(90.0)
    m = G.draw_glyph("beam_splitter", axes(), (0.0, 0.0), 1.0, mirror=True)
    assert m.ports["out_r"][0] == pytest.approx((0.0, -s.ports["out_r"].at[1]))
    assert m.ports["out_r"][1] == pytest.approx(-90.0)
    assert G.place_ports(s, (0.0, 0.0), 1.0, 0.0, True) == dict(m.ports)


def test_drawn_parameters_change_only_the_drawing():
    a = G.draw_glyph("laser_pulse", axes(), cycles=4.0)
    b = G.draw_glyph("laser_pulse", axes(), cycles=10.0)
    assert len(a.artists) == len(b.artists) and a.ports == b.ports
    assert a.artists[-1].get_path().vertices.shape != b.artists[-1].get_path().vertices.shape
    with pytest.raises(TypeError, match="cycles, envelope"):
        G.draw_glyph("laser_pulse", axes(), wavelength=800.0)
    with pytest.raises(KeyError, match="lens"):
        viz.glyph_info("lense")


def test_a_glyph_is_registered_and_drawn_into_one_group():
    @viz.register_glyph("test_marker", family="particles", box=(0.2, 0.2), params={"filled": bool},
               summary="a test marker")
    def test_marker(p, *, filled=True):
        p.circle((0.0, 0.0), 0.1, fc="ink" if filled else None, ec="ink")
    try:
        ax = axes()
        h = test_marker(ax, (0.5, 0.5), gid="element:m")
        assert h.bbox == pytest.approx((0.4, 0.4, 0.6, 0.6))
        groups = [a for a in ax.get_children() if a.get_gid() == "element:m"]
        assert len(groups) == 1 and list(groups[0].get_children()) == list(h.artists)
        assert viz.glyph_info("test_marker").params == {"filled": bool}
        with pytest.raises(ValueError, match="already registered"):
            viz.register_glyph("test_marker", family="particles")(test_marker)
        with pytest.raises(ValueError, match="unknown glyph family"):
            viz.register_glyph("x", family="lasers")
    finally:
        G._SPECS.pop("test_marker", None)
        G._FUNCS.pop("test_marker", None)
    assert len(viz.list_glyphs()) == 73


def test_no_colour_literals_in_glyph_modules():
    names = {n.lower() for n in CSS4_COLORS} | {"b", "g", "r", "c", "m", "y", "k", "w"}
    roles = set(TOKENS["notebook"].tokens)
    for path in sorted(GLYPH_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type != tokenize.STRING:
                continue
            value = ast.literal_eval(tok.string) if not tok.string.startswith(("f", "F", "rb", "b")) else ""
            if not isinstance(value, str):
                continue
            assert not re.search(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?\b", value), (path.name, value)
            assert value.lower() not in names - roles, (path.name, value)


def test_glyph_sheets_match_their_baselines():
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    for name in ("glyph_sheet_light", "glyph_sheet_dark"):
        cmp = T.compare_png(T.BASELINE_DIR / f"{name}.png", T.baseline_png(name))
        assert cmp["status"] in ("identical", "same image"), (name, cmp)


def test_the_sheet_lists_every_glyph_with_its_name():
    ax = importlib.import_module("ultrafastq.viz.render").glyph_sheet(theme="notebook")
    texts = {t.get_text() for t in ax.texts}
    assert set(ALL) <= texts
    assert {f"{f} ({n})" for f, n in zip(BASE, FAMILY_COUNTS)} <= texts
