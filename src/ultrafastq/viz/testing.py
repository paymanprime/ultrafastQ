# SPDX-License-Identifier: MIT
"""Helpers for testing figures: image comparison, text overlap and extent, colour science (CIELAB, ΔE76, colour-vision
simulation) and the baseline scenes of ``tests/data/viz``.

Not re-exported by :mod:`ultrafastq.viz`; import it as ``from ultrafastq.viz import testing``.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional, Union

import numpy as np

from .style import hex_to_rgb, linear_to_srgb, rgb_to_hex, rgb_to_lab_tuple, srgb_to_linear

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["compare_png", "label_overlaps", "text_outside", "smallest_font", "rgb_to_lab", "simulate_cvd",
           "delta_e76", "CVD_MATRICES", "BASELINES", "SETUP_BASELINES", "baseline_png", "baseline_environment",
           "BASELINE_DIR", "sha256", "SHEETS", "PRESET_BASELINES", "SETUP_EXAMPLES", "RESULT_BASELINES",
           "EXPLAIN_BASELINES", "ANIMATION_STRIPS", "PLOT_NAMES", "PROVIDED_RESULTS", "result_figure",
           "README_BASELINES", "README_CALL", "README_CODE", "README_IMAGE", "README_DPI", "readme_png"]

PIXEL_THRESHOLD = 0.1         # a pixel changes when a channel moves by more than this, on a 0 to 1 scale
CHANGED_FRACTION = 1e-3       # an image differs when more than this fraction of its pixels changes


def _pixels(png: Union[bytes, Path, str]) -> np.ndarray:
    from PIL import Image
    data = png if isinstance(png, bytes) else Path(png).read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGBA"), dtype=float) / 255.0


def compare_png(old: Union[bytes, Path, str], new: Union[bytes, Path, str]) -> dict[str, Any]:
    """Compare two PNG images by the paper figures' rule: a pixel changes when any channel moves by more than 0.1
    (on a 0 to 1 scale), and the images differ when more than 0.1 % of the pixels change; images of different sizes
    differ. Returns ``{"status": "identical" | "same image" | "differs", "pixels_changed": fraction}``."""
    a_bytes = old if isinstance(old, bytes) else Path(old).read_bytes()
    b_bytes = new if isinstance(new, bytes) else Path(new).read_bytes()
    if a_bytes == b_bytes:
        return {"status": "identical", "pixels_changed": 0.0}
    a, b = _pixels(a_bytes), _pixels(b_bytes)
    if a.shape != b.shape:
        return {"status": "differs", "pixels_changed": 1.0, "detail": f"size {a.shape[:2]} -> {b.shape[:2]}"}
    frac = float((np.abs(a - b) > PIXEL_THRESHOLD).any(axis=-1).mean())
    return {"status": "same image" if frac <= CHANGED_FRACTION else "differs", "pixels_changed": frac}


def _texts(ax: "Axes") -> list[Any]:
    return [t for t in ax.texts if t.get_visible() and t.get_text().strip()]


def _renderer(ax: "Axes") -> Any:
    fig = ax.figure
    canvas = fig.canvas
    if not hasattr(canvas, "get_renderer"):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        canvas = FigureCanvasAgg(fig)                                 # type: ignore[arg-type]
    fig.draw_without_rendering()                                      # type: ignore[union-attr]
    return canvas.get_renderer()


def _drawn_tick_labels(axis: Any) -> list[Any]:
    """The tick labels an axis draws: those of its ticks inside the view (compared in the axis's scale: on a log axis
    a tick decades below the view lay within a tolerance of the linear span), visible and not empty."""
    log = axis.get_scale() == "log"

    def f(v: float) -> float:
        return (np.log10(v) if v > 0 else -np.inf) if log else float(v)
    lo, hi = sorted(f(v) for v in axis.get_view_interval())
    span = (hi - lo) or 1.0
    out = []
    for ticks in (axis.get_major_ticks(), axis.get_minor_ticks()):
        for tick in ticks:
            loc = tick.get_loc()
            if loc is None or not (lo - 1e-9 * span <= f(loc) <= hi + 1e-9 * span):
                continue
            for lab in (tick.label1, tick.label2):
                if lab.get_visible() and lab.get_text().strip():
                    out.append(lab)
    return out


def _text_artists(ax: "Axes", deep: bool = True) -> list[tuple[str, Any, int]]:
    """Every visible text of ``ax`` with a group: its texts and, when its axis is on, its titles, its axis labels, its
    tick labels axis by axis and its legend (the frame, which may not overlap any text but its own entries, and each
    entry); with ``deep``, the same for its panels (inset axes, recursively)."""
    items: list[tuple[str, Any, int]] = []
    group = 0

    def walk(a: Any) -> None:
        nonlocal group
        group += 1
        for t in _texts(a):
            items.append((t.get_text(), t, group))
        if a.axison:
            for t in (a.title, a._left_title, a._right_title, a.xaxis.label, a.yaxis.label):
                if t.get_visible() and t.get_text().strip():
                    items.append((t.get_text(), t, group))
            for axis in (a.xaxis, a.yaxis):
                group += 1
                for t in _drawn_tick_labels(axis):
                    items.append((f"tick {t.get_text()}", t, group))
                group += 1
            leg = a.get_legend()
            if leg is not None and leg.get_visible():
                group += 1
                items.append(("legend", leg, -group))
                for t in leg.get_texts():
                    if t.get_visible() and t.get_text().strip():
                        items.append((f"legend: {t.get_text()}", t, group))
        if deep:
            for c in getattr(a, "child_axes", ()):
                walk(c)

    walk(ax)
    return items


def _deep_items(ax: "Axes", r: Any) -> list[tuple[str, Any, int]]:
    """:func:`_text_artists` of ``ax`` and its panels, each with its box as the renderer measures it."""
    return [(name, art.get_window_extent(r), g) for name, art, g in _text_artists(ax, deep=True)]


def label_overlaps(ax: "Axes", tolerance_px: float = 0.5, *, deep: bool = False) -> list[tuple[str, str]]:
    """Pairs of text artists of ``ax`` whose boxes, measured by the renderer, overlap by more than ``tolerance_px``
    pixels in both directions. With ``deep`` (for mechanism scenes, whose panels are inset axes) the texts of the
    panels count too: their marks and labels, titles, axis and tick labels, and legends (a legend's frame may cover
    its own entries only)."""
    r = _renderer(ax)
    if deep:
        items = _deep_items(ax, r)
    else:
        items = [(t.get_text(), t.get_window_extent(r), 0) for t in _texts(ax)]
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            gi, gj = items[i][2], items[j][2]
            if gi < 0 and gj == -gi or gj < 0 and gi == -gj:      # a legend's frame and its own entries
                continue
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > tolerance_px and dy > tolerance_px:
                out.append((items[i][0], items[j][0]))
    return out


def text_outside(ax: "Axes", tolerance_px: float = 0.5, *, deep: bool = False) -> list[str]:
    """The texts of ``ax`` that leave the figure: its text artists and, when its axis is on, its titles, axis labels,
    tick labels and legend; with ``deep`` (for mechanism scenes, whose panels are inset axes) those of its panels too,
    so that no tick label or panel title leaves the figure unseen."""
    r = _renderer(ax)
    fb = ax.figure.bbox
    out = []
    for name, art, _ in _text_artists(ax, deep=deep):
        b = art.get_window_extent(r)
        if b.x0 < fb.x0 - tolerance_px or b.y0 < fb.y0 - tolerance_px or b.x1 > fb.x1 + tolerance_px \
                or b.y1 > fb.y1 + tolerance_px:
            out.append(name)
    return out


def smallest_font(ax: "Axes", *, deep: bool = False) -> float:
    """The smallest font size (points) of the texts of ``ax`` (those :func:`text_outside` reads; with ``deep``, its
    panels' too)."""
    sizes = [float(art.get_fontsize()) for _, art, _ in _text_artists(ax, deep=deep) if hasattr(art, "get_fontsize")]
    return min(sizes) if sizes else float("inf")


# ---------------------------------------------------------------------------------------------------------------------
# colour
# ---------------------------------------------------------------------------------------------------------------------

#: Machado, Oliveira and Fernandes (2009), severity 1.0, applied to linear RGB (checked against the authors' table)
CVD_MATRICES: Mapping[str, tuple[tuple[float, float, float], ...]] = {
    "protan": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900)),
}


def rgb_to_lab(hex_colour: str) -> np.ndarray:
    """CIELAB of an sRGB colour."""
    return np.array(rgb_to_lab_tuple(hex_to_rgb(hex_colour)))


def simulate_cvd(hex_colour: str, kind: Literal["protan", "deutan", "tritan"]) -> str:
    """The colour as seen with protanopia, deuteranopia or tritanopia (Machado et al. 2009, severity 1.0): sRGB to
    linear RGB, the deficiency's matrix, clipped to [0, 1], back to sRGB."""
    m = np.array(CVD_MATRICES[kind])
    lin = np.clip(m @ np.array(srgb_to_linear(hex_to_rgb(hex_colour))), 0.0, 1.0)
    return rgb_to_hex(linear_to_srgb((float(lin[0]), float(lin[1]), float(lin[2]))))


def delta_e76(a: np.ndarray, b: np.ndarray) -> float:
    """The CIE76 colour difference: the Euclidean distance in CIELAB."""
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


# ---------------------------------------------------------------------------------------------------------------------
# the baseline scenes
# ---------------------------------------------------------------------------------------------------------------------

from .result_views.examples import RESULT_EXAMPLE_CODE  # noqa: E402

#: the checkout the baselines and the gallery's examples belong to (its root: the examples run from there)
REPOSITORY = Path(__file__).resolve().parents[3]
BASELINE_DIR = REPOSITORY / "tests" / "data" / "viz"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def baseline_environment() -> dict[str, str]:
    """What the baselines depend on: matplotlib's version and the FreeType it renders with."""
    import matplotlib
    from matplotlib import ft2font
    return {"matplotlib": matplotlib.__version__, "freetype": str(ft2font.__freetype_version__),
            "freetype_build": str(ft2font.__freetype_build_type__), "dpi": "100"}


def _label(text: str, anchor: str, role: str = "param", provenance: str = "set") -> Any:
    from .scene import Label
    source = f"Baseline.{anchor}" if provenance in ("set", "default") else ("baseline" if provenance == "computed"
                                                                             else None)
    return Label(text, None, None, source, provenance, anchor, role)  # type: ignore[arg-type]


def line_8_scene() -> Any:
    """Eight elements in a line, each named."""
    from .scene import Beam, Element, Scene
    chain = [("pulse", "laser_pulse", "driver"), ("hwp", "half_wave_plate", "driver"), ("pol", "polarizer", "driver"),
             ("lens", "lens", "driver"), ("cell", "gas_cell", "harmonic"), ("iris", "iris", "harmonic"),
             ("al", "filter", "harmonic"), ("xuv", "xuv_spectrometer", None)]
    els = [Element(i, g, labels=(_label(i, i, "name"),)) for i, g, _ in chain]
    beams = [Beam((a[0], "out"), (b[0], "in"), a[2]) for a, b in zip(chain, chain[1:])]  # type: ignore[arg-type]
    return Scene(tuple(els), tuple(beams), description="Eight elements in a line: a pulse through a half-wave plate, "
                                                         "a polarizer, a lens and a gas cell, harmonics through an "
                                                         "iris and a filter into an XUV spectrometer.")


def branch_scene() -> Any:
    """A splitter, two arms and a merge."""
    from .scene import Beam, Element, Scene
    els = [Element("src", "laser_pulse", labels=(_label("source", "src", "name"),)),
           Element("bs1", "beam_splitter", labels=(_label("BS 1", "bs1", "name"),)),
           Element("delay", "delay_stage", labels=(_label("delay τ", "delay"),)),
           Element("m", "flat_mirror", labels=(_label("mirror", "m"),)),
           Element("bs2", "beam_splitter", labels=(_label("BS 2", "bs2", "name"),)),
           Element("det", "balanced_homodyne", labels=(_label("homodyne", "det", "name"),))]
    beams = [Beam(("src", "out"), ("bs1", "in"), "driver"), Beam(("bs1", "out_t"), ("delay", "in"), "driver"),
             Beam(("bs1", "out_r"), ("m", "in"), "quantum"), Beam(("delay", "out"), ("bs2", "in"), "driver"),
             Beam(("m", "out"), ("bs2", "in_r"), "quantum"), Beam(("bs2", "out_t"), ("det", "in"), "driver")]
    return Scene(tuple(els), tuple(beams), description="A splitter sends a pulse into two arms, a delay stage and a "
                                                         "mirror, which merge at a second splitter before a homodyne "
                                                         "detector.")


def dense_labels_scene() -> Any:
    """Five elements with six labels each: thirty labels."""
    from .scene import Beam, Element, Scene
    names = [("drv", "laser_pulse"), ("jet", "gas_jet"), ("film", "thin_film"), ("tip", "nanotip"),
             ("spec", "spectrometer")]
    texts = ["name", "λ = 800 nm", "I = 1.5·10¹⁴ W/cm²", "cycles = 8", "CEP = 0", "note: set at run time"]
    els = []
    for i, g in names:
        labs = [_label(f"{i}", i, "name")]
        labs += [_label(t, i, "param", "default" if k == 2 else ("computed" if k == 3 else "set"))
                 for k, t in enumerate(texts[1:5], 1)]
        labs += [_label(texts[5], i, "note", "stated")]
        els.append(Element(i, g, labels=tuple(labs)))
    beams = [Beam((a[0], "out"), (b[0], "in"), "driver") for a, b in zip(names, names[1:])]
    return Scene(tuple(els), tuple(beams), description="Five elements with thirty labels, placed without overlap.")


def grid_scene() -> Any:
    """Six small panels in a grid of three columns."""
    from .layout import layout_grid
    from .scene import Beam, Element, Scene
    pairs = [("laser_pulse", "gas_jet", "driver"), ("bsv_source", "atom", "quantum"), ("electron_gun", "vmi", "electron"),
             ("attosecond_pulse", "electron_tof", "harmonic"), ("cw_laser", "cavity", "driver"),
             ("pdc_crystal", "spad_array", "quantum")]
    panels = []
    for k, (a, b, carries) in enumerate(pairs):
        els = (Element("a", a, labels=(_label(a, "a", "name"),)), Element("b", b, labels=(_label(b, "b", "name"),)))
        port = "out_t" if a == "pdc_crystal" else "out"
        panels.append(Scene(els, (Beam(("a", port), ("b", "in"), carries),),  # type: ignore[arg-type]
                            description=f"Panel {k + 1}: {a} into {b}."))
    return layout_grid(panels, ncols=3)


def _pilot_objects() -> dict[str, Any]:
    from ..drivers import BSVDriver, CoherentDriver
    from ..measure import Spectrometer
    from ..media import GasJet
    from ..states import GaussianState
    return {"card_coherent_driver": CoherentDriver(), "card_bsv_driver": BSVDriver(n_modes=2),
            "card_gas_jet": GasJet(Ip=0.579), "card_spectrometer": Spectrometer(resolution_sigma=0.2,
                                                                                 filter_center=0.5, filter_width=1.0),
            "card_gaussian_state": GaussianState.squeezed_vacuum(0.5, 0.4)}


def _figure_of(make: Callable[[], Any], theme: str) -> "Figure":
    from .render import render
    return render(make(), theme=theme).figure  # type: ignore[return-value]


def _baseline_figure(name: str) -> "Figure":
    from .render import glyph_sheet
    if name == "glyph_sheet_light":
        return glyph_sheet(theme="notebook").figure  # type: ignore[return-value]
    if name == "glyph_sheet_dark":
        return glyph_sheet(theme="dark").figure  # type: ignore[return-value]
    if name.startswith("card_"):
        from .adapters import scene_of
        obj = _pilot_objects()[name]
        return _figure_of(lambda: scene_of(obj), "notebook")
    makers = {"layout_line_8": line_8_scene, "layout_branch": branch_scene,
              "layout_dense_labels": dense_labels_scene, "layout_grid_2x3": grid_scene}
    return _figure_of(makers[name], "notebook")


#: the eleven baselines, in the order the tool reports them
BASELINES: tuple[str, ...] = ("glyph_sheet_light", "glyph_sheet_dark", "card_coherent_driver", "card_bsv_driver",
                              "card_gas_jet", "card_spectrometer", "card_gaussian_state", "layout_line_8",
                              "layout_branch", "layout_dense_labels", "layout_grid_2x3")


def baseline_figure(name: str) -> "Figure":
    """The figure of a baseline: a glyph sheet, card or layout; a single setup or preset; or a mechanism view at its
    defaults."""
    if name in BASELINES:
        return _baseline_figure(name)
    if name in SETUP_BASELINES and name not in SHEETS:
        return _setup_figure(name)
    if name in MECHANISM_BASELINES:
        return _mechanism_figure(name)
    if name in RESULT_BASELINES:
        return result_figure(name)
    raise KeyError(f"no baseline figure {name!r}; the baselines are "
                   f"{', '.join(BASELINES + SETUP_BASELINES + MECHANISM_BASELINES)} (a contact sheet is an image: "
                   f"baseline_png)")


def baseline_png(name: str) -> bytes:
    """A baseline drawn now, as PNG bytes: a figure at 100 dpi, or a contact sheet (of cards, or of the
    named schematics) tiled from figures at 72 dpi."""
    from .render import figure_png
    if name in SHEETS:
        return _sheet_png(name)
    if name in TUTORIAL_BASELINES:
        return tutorial_png(name)
    return figure_png(baseline_figure(name), dpi=100)


def preset_png(figure: "Figure") -> bytes:
    """A preset's baseline from its figure (``Scenario.preset(name).draw().figure``), as PNG bytes at 100 dpi."""
    from .render import figure_png
    return figure_png(figure, dpi=100)


# ---------------------------------------------------------------------------------------------------------------------
# the setup baselines: eight contact sheets of cards, the ten preset drawings, two sheets of the setup
# schematics and three composed setups (tests/data/viz, recorded under "setups" in BASELINES.json)
# ---------------------------------------------------------------------------------------------------------------------

#: the three composed setups: name -> a function building the setup
def _setup_hhg() -> Any:
    from ..drivers import BSVDriver
    from ..measure import Spectrometer
    from ..media import GasJet
    from . import optics
    from .setup import setup
    return setup(BSVDriver(n_modes=2), optics.focus(f_mm=500), GasJet(Ip=0.579),
                 optics.filter("Al", blocks=("driver",)), Spectrometer(resolution_sigma=0.2),
                 title="A quantum-driven HHG beamline")


def _setup_hom() -> Any:
    from ..measure import ClickDetector, EventBased
    from . import optics, sources
    from .setup import arm, setup
    # an arm without elements
    return setup(sources.pdc(gain=0.3), [arm(), arm(optics.delay_stage(label="τ"))],
                 optics.beam_splitter(), [arm(ClickDetector()), arm(ClickDetector())],
                 EventBased(time_resolution=50e-12, window=1e-9), title="Hong–Ou–Mandel with a pair source")


def _setup_squeezed() -> Any:
    from ..drivers import CoherentDriver
    from ..media import PlasmaSRSqueezer
    from . import optics
    from .setup import arm, setup
    return setup((CoherentDriver(name="carrier"), PlasmaSRSqueezer()), optics.beam_splitter(),
                 [arm(optics.delay_stage(label="φ")), arm()], optics.beam_splitter(),
                 [arm(optics.photodiode()), arm(optics.photodiode())], title="A squeezed-light interferometer")


SETUP_EXAMPLES: Mapping[str, Callable[[], Any]] = {"setup_hhg_beamline": _setup_hhg, "setup_hom": _setup_hom,
                                                   "setup_squeezed_interferometer": _setup_squeezed}

#: the ten presets, by baseline name
PRESET_BASELINES: Mapping[str, str] = {
    "preset_heimerl2024": "heimerl2024", "preset_heimerl2025": "heimerl2025", "preset_kern2026": "kern2026",
    "preset_lemieux2025": "lemieux2025", "preset_argon_bsv": "argon-bsv",
    "preset_h2plus_bsv": "h2plus-bsv", "preset_rasputnyi2024_LN": "rasputnyi2024-LN",
    "preset_rasputnyi2024_aSi": "rasputnyi2024-aSi", "preset_spasibko2017": "spasibko2017",
    "preset_theidel2024": "theidel2024"}

#: the contact sheets: name -> (family, first, last) of the family's cards in registry order; the sources sheets end
#: with the three function-backed sources; the schematic sheets hold seven schematics each
SHEETS: Mapping[str, tuple[str, int, int]] = {
    "sheet_drivers": ("drivers", 0, 12), "sheet_media_1": ("media", 0, 15), "sheet_media_2": ("media", 15, 29),
    "sheet_detectors_1": ("detectors", 0, 12), "sheet_detectors_2": ("detectors", 12, 24),
    "sheet_channels": ("channels", 0, 8), "sheet_sources_1": ("sources", 0, 9), "sheet_sources_2": ("sources", 9, 17),
    "schematic_sheet_1": ("schematics", 0, 7), "schematic_sheet_2": ("schematics", 7, 14)}

#: the 23 setup baselines, in the order the tool reports them
SETUP_BASELINES: tuple[str, ...] = (tuple(k for k in SHEETS if k.startswith("sheet_")) + tuple(PRESET_BASELINES)
                                     + ("schematic_sheet_1", "schematic_sheet_2") + tuple(SETUP_EXAMPLES))

#: the function-backed sources at the end of the sources sheets
_SOURCE_ELEMENTS = ("viz.sources.pdc(gain=1.2)", "viz.sources.xray_pairs(gain=0.1)",
                    "viz.sources.fel('sase', mean_photons=50, n_longitudinal_modes=4)")


def family_examples(family: str) -> list[Any]:
    """The objects of a family's contact sheets: each registered library class's example, in registry order (and,
    for the sources, the three function-backed sources after them)."""
    from .adapters import registry
    from .adapters.examples import example_object
    out = [example_object(e.example) for k, e in registry().items()
           if e.family == family and not k.startswith("ultrafastq.viz.") and e.example]
    if family == "sources":
        out += [example_object(x) for x in _SOURCE_ELEMENTS]
    return out


def _setup_figure(name: str) -> "Figure":
    from .adapters import draw
    if name in SETUP_EXAMPLES:
        return draw(SETUP_EXAMPLES[name]()).figure  # type: ignore[return-value]
    raise KeyError(f"{name} is drawn by Scenario.preset({PRESET_BASELINES[name]!r}).draw(): the visual layer does not "
                   f"import scenario, so the tool (tools/viz_baselines.py) and the tests draw the presets")


def _tile(pngs: list[bytes], ncols: int) -> bytes:
    from PIL import Image
    ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in pngs]
    w = max(i.width for i in ims)
    rows = [ims[r:r + ncols] for r in range(0, len(ims), ncols)]
    hs = [max(i.height for i in row) for row in rows]
    out = Image.new("RGB", (ncols * w, sum(hs)), "white")
    y = 0
    for row, h in zip(rows, hs):
        for c, im in enumerate(row):
            out.paste(im, (c * w, y))
        y += h
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _sheet_png(name: str) -> bytes:
    import matplotlib.pyplot as plt

    from .adapters import draw
    from .render import figure_png
    family, a, b = SHEETS[name]
    pngs: list[bytes] = []
    if family == "schematics":
        from .schematic_setups import NAMES, draw_schematic_setup
        for n in NAMES[a:b]:
            ax = draw_schematic_setup(n)
            pngs.append(figure_png(ax.figure, dpi=72))  # type: ignore[arg-type]
            plt.close(ax.figure)  # type: ignore[arg-type]
        return _tile(pngs, 1)
    for obj in family_examples(family)[a:b]:
        ax = draw(obj)
        pngs.append(figure_png(ax.figure, dpi=72))  # type: ignore[arg-type]
        plt.close(ax.figure)  # type: ignore[arg-type]
    return _tile(pngs, 3)


def baseline_svg(name: str) -> str:
    """A baseline drawn now, as SVG text."""
    from .render import figure_svg
    return figure_svg(baseline_figure(name))


def baseline_record(directory: Optional[Path] = None) -> dict[str, Any]:
    """``tests/data/viz/BASELINES.json``: the environment the baselines were drawn in and each baseline's SHA-256,
    the version that last changed it and why."""
    p = (directory or BASELINE_DIR) / "BASELINES.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"environment": {}, "baselines": {}}


def pixel_comparison_skip_reason(record: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Why pixel comparisons cannot run here (another matplotlib or FreeType than the baselines'), or ``None``."""
    rec = record if record is not None else baseline_record()
    env = rec.get("environment", {})
    here = baseline_environment()
    if not env:
        return "no baseline record (tests/data/viz/BASELINES.json)"
    if env.get("matplotlib") != here["matplotlib"] or env.get("freetype") != here["freetype"]:
        return (f"baselines drawn with matplotlib {env.get('matplotlib')} / FreeType {env.get('freetype')}; this "
                f"environment has matplotlib {here['matplotlib']} / FreeType {here['freetype']}")
    return None


# ---------------------------------------------------------------------------------------------------------------------
# an example of every class drawn by a mechanism view
# ---------------------------------------------------------------------------------------------------------------------

#: a constructor expression for each class of ``mechanisms.CLASS_VIEWS`` (evaluated with the library's namespaces and
#: numpy as ``np``); ``None`` for an abstract class (its view is tested on a concrete one)
VIEW_CLASS_EXAMPLES: Mapping[str, Optional[str]] = {
    "gaussian_multimode.MultimodeGaussianState": "gaussian_multimode.MultimodeGaussianState.two_mode_squeezed(0.5)",
    "gaussian_multimode.GaussianMixture":
        "gaussian_multimode.GaussianMixture([0.5, 0.5], [gaussian_multimode.MultimodeGaussianState."
        "two_mode_squeezed(0.4), gaussian_multimode.MultimodeGaussianState.vacuum(2)])",
    "nongaussian.EdgeworthState":
        "nongaussian.EdgeworthState.from_moments(1.0, 0.3, 0.1, {'xxx': 0.02, 'xxp': 0.0, 'xpp': 0.0, 'ppp': 0.0})",
    "nongaussian.MultimodeLCoG": "nongaussian.MultimodeLCoG.from_coherent_superposition([[1.5, 0.5], [-1.5, -0.5]], "
                                 "[1.0, 1.0])",
    "nongaussian.PolyGaussianState": "nongaussian.PolyGaussianState.fock(1)",
    "nongaussian.SumOfGaussians": "nongaussian.SumOfGaussians.coherent_superposition([2.0, -2.0], [1.0, -1.0])",
    "phasespace.GaussianState": "phasespace.squeezed_vacuum(0.5)",
    "qo_core.PhaseSpaceState": None,
    "fields.NonGaussianPart": "fields.NonGaussianPart('fock', rho=np.diag([0.5, 0.5, 0.0, 0.0]).astype(complex), "
                              "modes=(0,), n_max=3)",
    "qhhg.HarmonicState": "qhhg.HarmonicState.from_photon_state(np.array([0.6, 0.0, 0.8]), (3,))",
    "hybrid.HybridState": "hybrid.HybridState.product(np.array([1.0, 0.0]), np.eye(6)[1], hybrid.MatterSpec.two_level(),"
                          " hybrid.FieldSpec(dims=(6,)))",
    "gaussian_multimode.StructuredCovariance":
        "gaussian_multimode.StructuredCovariance.lowrank_plus_diagonal(np.linalg.qr(np.random.default_rng(1)."
        "standard_normal((8, 2)))[0], np.diag([1.5, -0.3]), np.full(8, 0.5))",
    "hybrid.LowRankHybridState": "hybrid.LowRankHybridState(np.eye(2), np.array([0.8, 0.6]), np.eye(4)[:, :2], "
                                 "hybrid.MatterSpec.two_level(), hybrid.FieldSpec(dims=(4,)))",
    "modes.SchmidtResult": "modes.temporal_schmidt_modes(bsv_source.double_gaussian_jsa(np.linspace(-4, 4, 64), 1.0, "
                           "0.25)(0.0), np.linspace(-4, 4, 64), np.linspace(-4, 4, 64), n_modes=4)",
    "hybrid.HybridGenerator": "hybrid.JaynesCummingsSource().generator()",
    "hybrid.MatterSpec": "hybrid.MatterSpec.two_level(0.1)",
    "hybrid.MatterLevel": "hybrid.MatterLevel('e', 0.5)",
    "atto_interferometry.HeliumModel": "atto_interferometry.HeliumModel.build(n_max=3, l_max=1)",
    "structured_light.ChiralWavePacketModel":
        "structured_light.ChiralWavePacketModel(np.array([0.30, 0.32]), np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 0.0]]),"
        " np.zeros((2, 3)), np.zeros((2, 3, 3)))",
    "open_systems.LindbladGenerator": "open_systems.LindbladGenerator(np.diag([0.0, 1.0]).astype(complex), c_ops=("
                                      "open_systems.decay(0.1, np.array([[0.0, 1.0], [0.0, 0.0]])),))",
    "solids.Material": "solids.material('hBN')",
    "solids.TightBinding": "solids.haldane()",
    "solids.BandModel": "solids.material('ZnO:Gamma-M').band_model",
    "solids.ParabolicTwoBand": "solids.ParabolicTwoBand(gap=0.1, mass_e=0.5, mass_h=0.5)",
    "solids.Supercell": "solids.Supercell(solids.rice_mele(), 4)",
    "solids.BandShifted": "solids.BandShifted(solids.material('hBN').model, [0.0, 0.01])",
    "solids.WannierGrid": "solids.WannierGrid(solids.material('hBN').model, 12)",
    "solids.Interaction": "solids.coulomb_2d(4.0)",
    "solids.LatticeKernel": "solids.LatticeKernel(solids.material('hBN').model, solids.coulomb_2d(4.0, onsite_radius=1.0),"
                            " 12)",
    "solids.BoxKernel": "solids.BoxKernel(solids.coulomb_2d(4.0), [np.linspace(-0.6, 0.6, 32, endpoint=False) "
                        "+ 0.6 / 32] * 2)",
    "solids.LorentzPoles": "solids.LorentzPoles(2.0, (0.1, 0.3), (0.5, 0.5), (0.01, 0.02))",
    "solids.Sellmeier": "solids.material('LiNbO3:o-Sellmeier').meta['sellmeier']",
    "solids.TaucLorentz": "solids.TaucLorentz(A=100.0, E0=4.0, C=2.0, Eg=1.6, eps_inf=1.5)",
    "symmetry.FieldComponent": "symmetry.FieldComponent(1, 1)",
    "symmetry.FieldSymmetry": "symmetry.symmetry_from_field([symmetry.FieldComponent(1, 1), "
                              "symmetry.FieldComponent(2, -1)])",
    "ensembles.Ensemble": "ensembles.Ensemble(np.array([0.25, 0.5, 0.25]), (0.5, 1.0, 1.5), 'parameter')",
    "correlations.Cumulants": "correlations.cumulants_from_kernel(np.zeros(64), np.exp(-np.subtract.outer("
                              "np.linspace(0, 20, 64), np.linspace(0, 20, 64)) ** 2), np.linspace(0, 20, 64), "
                              "(modes.Mode('frequency', 0, center=1.0), modes.Mode('frequency', 1, center=3.0)), 0.01)",
}


def view_class_example(name: str) -> Any:
    """An object of the class ``name`` of :data:`VIEW_CLASS_EXAMPLES` (imports the library)."""
    import importlib
    expr = VIEW_CLASS_EXAMPLES[name]
    if expr is None:
        raise ValueError(f"{name} is abstract: its view is tested on a concrete class")
    ns: dict[str, Any] = {"np": np}
    for mod in ("gaussian_multimode", "nongaussian", "phasespace", "qo_core", "fields", "qhhg", "hybrid", "modes",
                "bsv_source", "atto_interferometry", "structured_light", "open_systems", "solids", "symmetry",
                "ensembles", "correlations", "qedhhg", "propagation"):
        ns[mod] = importlib.import_module(f"ultrafastq.{mod}")
    return eval(expr, ns)  # noqa: S307 - expressions of this module only


# ---------------------------------------------------------------------------------------------------------------------
# the mechanism baselines: one per mechanism view at its defaults (tests/data/viz/mech_<view>.png, recorded under
# "mechanisms" in BASELINES.json)
# ---------------------------------------------------------------------------------------------------------------------

def _mechanism_names(releases: tuple[str, ...] = ("2.32.0", "2.33.0")) -> tuple[str, ...]:
    from .mechanisms.registry import CATALOGUE
    return tuple(f"mech_{n}" for n, (_area, rel, _prov, _title) in CATALOGUE.items() if rel in releases)


#: the mechanism baselines: ``mech_<view>`` for the 55 views of versions 2.32.0 and 2.33.0 (35 of areas 0–5,
#: 20 of areas 6–10), in catalogue order; the later views have baselines at the notebooks' parameters
MECHANISM_BASELINES: tuple[str, ...] = _mechanism_names()


#: the stored suite that the baseline of ``evidence_graph`` draws: a frozen copy of the record behind its default claim
#: (``solids``, claim c4_share), so that the image does not change whenever the repository's suite is recomputed
EVIDENCE_SUITE = BASELINE_DIR / "evidence_suite.json"


def _mechanism_figure(name: str) -> "Figure":
    """A view drawn by its example (``MechanismView.code``: at its defaults unless the view names another call; a view
    provided by a layer-4 package draws once that package is imported: the tool and the tests import it);
    ``evidence_graph`` draws the frozen suite :data:`EVIDENCE_SUITE` (the gallery draws the repository's)."""
    from .mechanisms.registry import get_view
    from .snippets import snippet_figure
    view = get_view(name[len("mech_"):])
    code = view.code
    if view.name == "evidence_graph":
        call = 'viz.mechanism(name="evidence_graph")'
        if call not in code:
            raise RuntimeError(f"the baseline of evidence_graph expects the call {call} in the view's code: {code!r}")
        code = code.replace(call, f'viz.mechanism(name="evidence_graph", '
                                  f'suite="{EVIDENCE_SUITE.relative_to(REPOSITORY).as_posix()}")')
    return snippet_figure(code, cwd=REPOSITORY)


# ---------------------------------------------------------------------------------------------------------------------
# an example of every result view, made by its producer (the baselines res_<view>.png, recorded under
# "results" in BASELINES.json; the tests check each view's drawn data against its example)
# ---------------------------------------------------------------------------------------------------------------------

#: the example of every result view of the visual layer: name -> its code (``ResultView.example``:
#: the producer's call, then ``viz.draw``, which the gallery prints and draws)
RESULT_EXAMPLES: Mapping[str, str] = RESULT_EXAMPLE_CODE


#: the result views a layer-4 package provides, with that package: their examples are the views' own
#: (``ResultView.example``), drawn once the package is imported (the tool and the tests import it; the visual layer
#: imports none)
PROVIDED_RESULTS: Mapping[str, str] = {"detector_reconstruction": "ultrafastq.expdata",
                                       "inference_result": "ultrafastq.expdata"}

_RESULTS: dict[str, tuple[Any, dict[str, Any]]] = {}


def result_example(name: str) -> tuple[Any, dict[str, Any]]:
    """The example of the result view ``name``: the object its example's code makes and the options the code draws it
    with (computed once per process; imports the library). A view a layer-4 package provides
    (:data:`PROVIDED_RESULTS`) is drawn once that package is imported."""
    if name not in _RESULTS:
        from .result_views.registry import registered
        from .snippets import run_snippet
        view = registered().get(name)
        if view is None or not view.example:
            if name in PROVIDED_RESULTS:
                raise KeyError(f"the result view {name!r} is provided by {PROVIDED_RESULTS[name]}: import it first")
            raise KeyError(f"no result example {name!r}")
        d = run_snippet(view.example, cwd=REPOSITORY)
        _RESULTS[name] = (d.args[0], dict(d.kwargs))
    obj, opts = _RESULTS[name]
    return obj, dict(opts)


# ---------------------------------------------------------------------------------------------------------------------
# the result baselines: the 34 result views at their examples (res_<view>), the 14 restyled plots (plot_<name>),
# the 10 presets explained (explain_<preset>, drawn by the tool and the tests: the visual layer does not import
# scenario) and the strips of the 3 animations (anim_<name>); recorded under "results" in BASELINES.json
# ---------------------------------------------------------------------------------------------------------------------

def _plot_example(name: str) -> Any:
    """The figure of a restyled plot at its example."""
    from .plot_examples import PLOT_EXAMPLE_CODE
    from .snippets import snippet_figure
    if name not in PLOT_EXAMPLE_CODE:
        raise KeyError(f"no plot example {name!r}")
    return snippet_figure(PLOT_EXAMPLE_CODE[name], cwd=REPOSITORY)


#: the 14 restyled plots, by the name after ``plot_``
PLOT_NAMES: tuple[str, ...] = ("wigner", "photon_statistics", "intensity_distribution", "spectra", "experiment",
                               "trajectories", "density_matrix", "kraken_traces", "homodyne_tomogram",
                               "schmidt_weights", "buildup", "sideband_comb", "jsa", "rabbitt")
#: the ten presets explained, by baseline name (the tool and the tests draw them: ``viz.explain(Scenario.preset(p))``)
EXPLAIN_BASELINES: Mapping[str, str] = {
    f"explain_{p}": p for p in ("heimerl2024", "heimerl2025", "kern2026", "lemieux2025", "argon-bsv",
                                "h2plus-bsv", "rasputnyi2024-LN", "rasputnyi2024-aSi", "spasibko2017",
                                "theidel2024")}
#: the strips of the three animations, with the frames each shows
ANIMATION_STRIPS: Mapping[str, int] = {"anim_three_step": 5, "anim_wigner_loss": 5, "anim_attosecond_train": 7}
#: the 61 result baselines: 34 result views (the visual layer's 32 and the 2 ``expdata`` provides), 14 plots,
#: 10 explained presets, 3 animation strips
RESULT_BASELINES: tuple[str, ...] = (tuple(f"res_{n}" for n in RESULT_EXAMPLES) + tuple(f"res_{n}" for n in PROVIDED_RESULTS)
                                     + tuple(f"plot_{n}" for n in PLOT_NAMES) + tuple(EXPLAIN_BASELINES)
                                     + tuple(ANIMATION_STRIPS))


def result_figure(name: str) -> "Figure":
    """A result baseline's figure (an explained preset is drawn by the tool and the tests)."""
    if name.startswith("res_"):
        from .adapters import draw
        obj, opts = result_example(name[len("res_"):])
        return draw(obj, **opts).figure  # type: ignore[return-value]
    if name.startswith("plot_"):
        return _plot_example(name[len("plot_"):])  # type: ignore[no-any-return]
    if name in ANIMATION_STRIPS:
        from .animations import animate
        return animate(name=name[len("anim_"):]).strip(ANIMATION_STRIPS[name])
    if name in EXPLAIN_BASELINES:
        raise KeyError(f"{name} is drawn by viz.explain(Scenario.preset({EXPLAIN_BASELINES[name]!r})): the visual layer "
                       f"does not import scenario, so the tool (tools/viz_baselines.py) and the tests draw it")
    raise KeyError(f"no result baseline {name!r}")


# ---------------------------------------------------------------------------------------------------------------------
# the tutorial baselines: the cards and views the tutorials draw beyond the other baselines
# ---------------------------------------------------------------------------------------------------------------------

#: the contact sheets of the tutorials' cards: layer 0's pulses and engines, further cards, the states as
#: sources and the modelled elements, each the examples their adapters name, in this order
TUTORIAL_SHEETS: Mapping[str, tuple[str, ...]] = {
    "tut_sheet_pulses": ("tdse3d.pulses.LibraryPulse", "tdse3d.pulses.TwoColourPulse", "tdse3d.pulses.FlatTopPulse",
                        "tdse3d.polarized.PolarizedPulse", "tdse3d.polarized.BicircularPulse",
                        "tdse3d.polarized.TwoColourVectorPulse", "theory.bloch_quantum_optics.MidInfraredPulse"),
    "tut_sheet_engines_1": ("tdse3d.solver.TDSE3D", "tdse3d.fedvr.TDSE3DFEDVR", "tdse3d.polarized.PolarizedAtom",
                           "tdse3d.nondipole3d.NondipoleAtom", "tdse3d.irecs.ECSVelocityAtom", "manybody.tdcis.TDCIS"),
    "tut_sheet_engines_2": ("manybody.tdcis_vector.VectorTDCIS", "manybody.tdcasscf.TDCASSCF",
                           "manybody.molecular_channels.MolecularChannels",
                           "manybody.molecular_channels.SingleCentreHF", "manybody.vibronic.VibronicModel",
                           "theory.hubbard_hhg.HubbardHHG"),
    "tut_sheet_cards": ("povm.electron_spectrometer.ElectronSpectrometer", "atto_interferometry.eos_detection.BalancedDetector",
                       "qedhhg.cylindrical.CylindricalAtom", "sources.collective.CollectiveSource",
                       "qedhhg.mode_chain.MultimodeQEDChain", "propagation.maxwell_bloch.MaxwellBlochMedium"),
    "tut_sheet_states": ("states.protocol.Moments", "theory.harmonic_state.HarmonicMixture",
                        "qed.conditioning.CoherentSuperposition", "viz.modelled.ModelledElement"),
}


def _tutorial_sheet_png(name: str) -> bytes:
    import matplotlib.pyplot as plt

    from .adapters import draw, registry
    from .adapters.examples import example_object
    from .render import figure_png
    pngs: list[bytes] = []
    for short in TUTORIAL_SHEETS[name]:
        entry = registry()[f"ultrafastq.{short}"]
        ax = draw(example_object(str(entry.example)))
        pngs.append(figure_png(ax.figure, dpi=72))  # type: ignore[arg-type]
        plt.close(ax.figure)  # type: ignore[arg-type]
    return _tile(pngs, 3)


def _tutorial_setups() -> Mapping[str, Callable[[], Any]]:
    """Setups of the composer: run values on the driver, electrons to a spectrometer, a state as the source,
    and an element modelled by a function."""
    def run_values() -> Any:
        from ..drivers import CoherentDriver
        from ..measure import Spectrometer
        from ..media import GasJet
        from .setup import setup
        return setup(CoherentDriver(), GasJet(0.579), Spectrometer(), run=dict(mean_E0=0.0534, omega=0.057, n_cycles=8),
                     title="run values on the driver")

    def electrons() -> Any:
        from ..povm import ElectronSpectrometer
        from ..tdse3d import LibraryPulse
        from .adapters.examples import tdcis_engine
        from .setup import setup
        return setup(LibraryPulse(0.0534, 0.057, 4.0), tdcis_engine(), ElectronSpectrometer(efficiency=0.8),
                     title="photoelectrons of a TDCIS atom")

    def state_source() -> Any:
        from ..measure import ClickDetector
        from ..states import GaussianState
        from . import optics, sources
        from .setup import arm, setup
        return setup(sources.state(GaussianState.squeezed_vacuum(0.6)), optics.beam_splitter(),
                     [arm(ClickDetector()), arm(ClickDetector())], title="squeezed vacuum on a beam splitter")

    def modelled_kerr() -> Any:
        from ..drivers import BSVDriver
        from ..measure import Spectrometer
        from .modelled import modelled
        from .setup import setup
        kerr = modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
                        takes=("driver",), gives=("same",), kerr_gamma=0.1807)
        return setup(BSVDriver(n_modes=1), kerr, Spectrometer(), title="BSV through a Kerr medium")
    return {"tut_setup_run_values": run_values, "tut_setup_electrons": electrons, "tut_setup_state_source": state_source,
            "tut_setup_modelled": modelled_kerr}


def _root_figure(ax: Any) -> "Figure":
    """The figure an Axes or a figure draws on (``Axes.figure`` is typed ``Figure | SubFigure``)."""
    from matplotlib.figure import Figure
    fig = ax if isinstance(ax, Figure) else ax.figure
    assert isinstance(fig, Figure)
    return fig


def _tutorial_view(name: str) -> "Figure":
    """A view at a notebook's parameters."""
    from . import mechanism
    if name == "tut_squeeze_buildup_loss":
        return _root_figure(mechanism(name="squeeze_buildup", B=0.15, kappa=0.9, t_final=6.0, n_max=40, n_t=61))
    if name == "tut_three_step_tdse3d":
        from ..media.tdse3d import TDSEAtom3D
        from ..tdse3d import Coulomb
        atom = TDSEAtom3D(Coulomb(1.0), gauge="length", grid={"l_max": 40, "dr": 0.1, "r_abs": 100.0, "width": 50.0,
                                                               "dt": 0.05})
        return _root_figure(mechanism(atom, "three_step", intensity_wcm2=1e14, omega=0.057))
    if name == "tut_nondipole_linear":
        return _root_figure(mechanism(name="nondipole_momentum", ellipticity=0.0, omega=0.057, intensity_wcm2=2e14,
                         n_cycles=4))
    if name == "tut_schmidt_no_spectrum":
        return _root_figure(mechanism(name="schmidt_modes", spectrum=False))
    if name == "tut_pair_generation_plateau":
        return _root_figure(mechanism(name="pair_generation", q=3, omega0=0.4, pump_sigma=0.01, plateau_cutoff=0.9,
                         n_grid=200))
    if name == "tut_hf_orbitals_xe":
        from ..manybody import hartree_fock
        return _root_figure(mechanism(hartree_fock("Xe"), "hf_orbitals"))
    if name == "tut_tdcis_kr_spin_orbital":
        from ..manybody import TDCIS, hartree_fock
        kr = hartree_fock("Kr", r_max=40.0)
        td = TDCIS(kr, [(4, 1)], l_max=3, spin="spin_orbital", splitting={(4, 1): 0.6658 / 27.211386245988})
        return _root_figure(mechanism(td, "tdcis_channels"))
    if name == "tut_tdcis_xe_holes":
        from ..manybody import hartree_fock
        return _root_figure(mechanism(hartree_fock("Xe"), "tdcis_channels", holes=[(4, 2), (5, 0), (5, 1)], l_max=3))
    if name == "tut_vibronic_cut":
        from ..manybody import VibronicModel
        lin = np.zeros((3, 2, 2))
        lin[0] = np.diag([0.0074, -0.0074])
        lin[1] = np.array([[0.0, 0.004], [0.004, 0.0]])
        lin[2] = np.diag([0.002, -0.001])
        model = VibronicModel(np.array([0.0, 0.0184]), np.array([0.0037, 0.0030, 0.0021]), lin)
        return _root_figure(mechanism(model, "vibronic_surfaces"))
    if name == "tut_orbitals_h2plus":
        return _root_figure(mechanism(name="orbitals", species="H2+"))
    if name == "tut_rabbitt_squeezed":
        return _root_figure(mechanism(name="rabbitt_paths", dressing="squeezed_vacuum", nbar=1.0, omega=0.0569543))
    if name == "tut_maxwell_bloch_run":
        from ..propagation import maxwell_bloch as MB
        tau = np.linspace(0.0, 2.0, 21)
        run = MB.simulate(MB.MaxwellBlochMedium(atoms=1.0, gamma=0.3, gamma_u=1.0, n_slices=1), tau.tolist(), 8000,
                          variant="hermitian", seed=1, substeps=4)
        return _root_figure(mechanism(name="maxwell_bloch", gamma=0.3, few_run=run))
    if name == "tut_intensity_ensemble_cap":
        from ..utils import intensity_wcm2_to_E0_au
        return _root_figure(mechanism(name="intensity_ensemble", mean_E0=intensity_wcm2_to_E0_au(1.5e14), omega=0.05695,
                         n_cycles=8.0, saturation=True, x_max=10.0, pts_per_cycle=200))
    if name == "tut_photon_ladder_chaotic":
        return _root_figure(mechanism(name="photon_ladder", kind="multimode_chaotic", nbar=50.0, n_modes=8, n_max=1500))
    if name == "tut_click_dark_counts":
        return _root_figure(mechanism(name="click_statistics", kind="thermal", nbar=2.0, dark_count_prob=0.01))
    if name == "tut_povm_time_binned":
        from ..measure import ClickDetector
        from ..povm import time_binned_click_povm
        return _root_figure(mechanism(time_binned_click_povm(ClickDetector(efficiency=0.8, dark_count_prob=0.0, jitter_sigma=0.6), 3),
                         "povm_elements"))
    if name == "tut_phase_space_two_mode":
        from ..gaussian_multimode import MultimodeGaussianState
        r = 0.6
        c, s_ = math.cosh(2 * r), math.sinh(2 * r)
        cov = 0.5 * np.array([[c, 0, s_, 0], [0, c, 0, -s_], [s_, 0, c, 0], [0, -s_, 0, c]])
        return _root_figure(mechanism(MultimodeGaussianState(np.zeros(4), cov), "phase_space", joint="x"))
    if name == "tut_phase_space_ensemble":
        from ..ensembles import Ensemble
        from ..states import GaussianState
        ens = Ensemble(np.array([0.5, 0.5]), (GaussianState.coherent(1.2), GaussianState.coherent(-1.2)), "state")
        return _root_figure(mechanism(ens, "phase_space"))
    raise KeyError(f"no tutorial view baseline {name!r}")


#: the tutorial view baselines, by name
TUTORIAL_VIEWS: tuple[str, ...] = ("tut_squeeze_buildup_loss", "tut_three_step_tdse3d", "tut_nondipole_linear",
                                 "tut_schmidt_no_spectrum", "tut_pair_generation_plateau", "tut_hf_orbitals_xe",
                                 "tut_tdcis_kr_spin_orbital", "tut_tdcis_xe_holes", "tut_vibronic_cut",
                                 "tut_orbitals_h2plus", "tut_rabbitt_squeezed", "tut_maxwell_bloch_run",
                                 "tut_intensity_ensemble_cap", "tut_photon_ladder_chaotic", "tut_click_dark_counts",
                                 "tut_povm_time_binned", "tut_phase_space_two_mode", "tut_phase_space_ensemble")
#: the tutorial baselines: five contact sheets, four setups and the views
TUTORIAL_BASELINES: tuple[str, ...] = tuple(TUTORIAL_SHEETS) + tuple(_tutorial_setups()) + TUTORIAL_VIEWS


def tutorial_png(name: str) -> bytes:
    """A tutorial baseline drawn now, as PNG bytes (a sheet tiled from cards at 72 dpi; a figure at 100 dpi)."""
    import matplotlib.pyplot as plt

    from .adapters import draw
    from .render import figure_png
    if name in TUTORIAL_SHEETS:
        return _tutorial_sheet_png(name)
    setups = _tutorial_setups()
    fig = _root_figure(draw(setups[name]())) if name in setups else _tutorial_view(name)
    try:
        return figure_png(fig, dpi=100)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# the README's lead figure, docs/img/readme_explain.png, recorded under "readme" in
# BASELINES.json
# ---------------------------------------------------------------------------------------------------------------------

#: the call printed under the README's lead figure, and the code that draws it (the gallery's ``explain_argon-bsv``
#: runs the same code, at the gallery's 100 dpi)
README_CALL = 'viz.explain(Scenario.preset("argon-bsv"))'
README_CODE = f"from ultrafastq.scenario import Scenario\n\n{README_CALL}"
README_IMAGE = REPOSITORY / "docs" / "img" / "readme_explain.png"
#: the README's figure is a PNG at 200 dpi, on white (an image keeps it exact on GitHub, whose SVG would set its text in
#: the viewer's fonts)
README_DPI = 200
#: the README's baselines
README_BASELINES: tuple[str, ...] = ("readme_explain",)


def readme_png() -> bytes:
    """The README's lead figure drawn now: :data:`README_CODE` (a snippet: the visual layer imports no scenario, the
    code does), as PNG bytes at :data:`README_DPI`, its observable computed with the scenario's own model."""
    import matplotlib.pyplot as plt

    from .explain import clear_cache
    from .render import figure_png
    from .snippets import snippet_figure
    clear_cache()                       # computed now, as the README shows it, not served from an earlier call's cache
    fig = snippet_figure(README_CODE, cwd=REPOSITORY)
    try:
        return figure_png(fig, dpi=README_DPI)
    finally:
        plt.close(fig)

