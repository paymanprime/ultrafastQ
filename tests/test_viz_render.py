"""The renderers (ultrafastq.viz.render): byte-identical SVG and PNG, text kept as text with a sans-serif fallback, the
size and time budgets, figures built outside pyplot and isolated from global rcParams, the drawing order and element
tags, the compact SVG, notebook display with a stand-in IPython, the baselines against their record, and no module-level
matplotlib import anywhere in viz."""

import ast
import importlib
import statistics
import sys
import time
import types
import warnings
import xml.dom.minidom
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.drivers import BSVDriver, CoherentDriver  # noqa: E402
from ultrafastq.measure import Spectrometer  # noqa: E402
from ultrafastq.media import GasJet  # noqa: E402
from ultrafastq.states import GaussianState  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402
from ultrafastq.viz.adapters import registry, scene_of  # noqa: E402

R = importlib.import_module("ultrafastq.viz.render")
VIZ_DIR = Path(R.__file__).parent


def test_svg_is_byte_identical_across_renders():
    for name in T.BASELINES:
        assert T.baseline_svg(name) == T.baseline_svg(name), name
    s = scene_of(BSVDriver(n_modes=2))
    assert viz.to_svg(s) == viz.to_svg(s)
    assert viz.to_svg(s, compact=False) == viz.to_svg(s, compact=False)
    assert viz.to_png(s) == viz.to_png(s)
    assert viz.to_svg(s, theme="dark") != viz.to_svg(s)


def test_svg_keeps_text_as_text():
    svg = viz.to_svg(scene_of(GasJet(Ip=0.579)), compact=False)
    assert svg.count("<text") >= 10
    assert "DejaVuSans-" not in svg                                         # no glyph outlines for letters
    assert ">Ip</text>" in svg and ">15.76 eV</text>" in svg
    assert f"font-family: {R.FONT_FALLBACK}" in svg and "font-family: 'DejaVu Sans';" not in svg
    assert "<dc:date>" not in svg


def test_compact_svg_keeps_the_picture():
    s = T.branch_scene()
    plain, compact = viz.to_svg(s, compact=False), viz.to_svg(s)
    assert len(compact) < 0.85 * len(plain)
    a, b = xml.dom.minidom.parseString(plain), xml.dom.minidom.parseString(compact)
    for tag in ("path", "text", "use", "clipPath"):
        assert len(a.getElementsByTagName(tag)) == len(b.getElementsByTagName(tag)), tag
    # a group that held only matplotlib's numbered id is unwrapped; every other group is kept
    import re
    auto = re.compile(r"^(figure|axes|patch|line2d|text|xtick|ytick|matplotlib\.axis|legend|\w*Collection|QuadMesh|"
                      r"image)_\d+$")
    kept = [g for g in a.getElementsByTagName("g")
            if not (g.attributes.length == 1 and auto.match(g.getAttribute("id") or ""))]
    assert len(kept) == len([g for g in b.getElementsByTagName("g") if g.attributes.length])
    assert not any(auto.match(n.getAttribute("id") or "") for n in b.getElementsByTagName("*") if n.hasAttribute("id"))
    ta = [t.toxml().split(">", 1)[1] for t in a.getElementsByTagName("text")]
    tb = [t.toxml().split(">", 1)[1] for t in b.getElementsByTagName("text")]
    assert ta == tb                                                         # text content untouched
    tra = [n.getAttribute("transform") for n in a.getElementsByTagName("*") if n.hasAttribute("transform")]
    trb = [n.getAttribute("transform") for n in b.getElementsByTagName("*") if n.hasAttribute("transform")]
    assert tra == trb                                                       # transforms untouched
    assert "\n  " not in compact
    d = b.getElementsByTagName("path")[0].getAttribute("d")
    assert "\n" not in d and all(len(tok.split(".")[-1]) <= 2 for tok in d.split() if "." in tok)


def test_size_budgets():
    """A figure's SVG under 150 kB and its PNG under 250 kB; the glyph sheets, which draw every glyph of the library
    (72), under 200 kB of SVG."""
    for name in T.BASELINES:
        svg = T.baseline_svg(name).encode()
        png = T.baseline_png(name)
        assert len(svg) < (200_000 if name.startswith("glyph_sheet") else 150_000), (name, len(svg))
        assert len(png) < 250_000, (name, len(png))


def test_a_figure_png_names_its_deflate_strategy():
    """A figure's PNG holds the pixels of matplotlib's own export and is deflated with zlib's default strategy, so
    that it is never longer than the export of an encoder left to choose (which takes the filtered strategy for a
    full-colour image and then writes line art in about 1.4 times the bytes)."""
    import io

    import numpy as np
    from PIL import Image
    assert R.PNG_STRATEGY == 0
    for ax in (viz.draw(BSVDriver(n_modes=2)), viz.mechanism(name="phase_space", state="squeezed", r=0.8)):
        fig = ax.figure
        png = R.figure_png(fig, dpi=100)
        buf = io.BytesIO()
        with R.style(getattr(fig, "viz_theme", "notebook")):
            fig.savefig(buf, format="png", dpi=100, metadata={"Software": None})
        own = buf.getvalue()
        assert np.array_equal(np.asarray(Image.open(io.BytesIO(png))), np.asarray(Image.open(io.BytesIO(own))))
        assert len(png) <= len(own), (len(png), len(own))


def _median_ms(fn, n=5):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def test_time_budgets():
    """Build (the adapter, validation and layout) under 100 ms and render (to SVG) under 300 ms, median of five;
    the measured medians sit a factor of three or more below (docs/visual_language.md)."""
    objs = [CoherentDriver(), BSVDriver(n_modes=2), GasJet(Ip=0.579), Spectrometer(resolution_sigma=0.2),
            GaussianState.squeezed_vacuum(0.5)]
    viz.to_svg(scene_of(objs[0]))                                            # fonts and caches warm

    def build(o):
        s = scene_of(o)
        s.validate()
        return s

    for o in objs:
        s = build(o)
        assert _median_ms(lambda: build(o)) < 100.0, type(o).__name__
        assert _median_ms(lambda: viz.to_svg(s)) < 300.0, type(o).__name__
    for make in (T.line_8_scene, T.branch_scene, T.dense_labels_scene):
        s = make()
        assert _median_ms(lambda: viz.layout_beamline(s)) < 100.0
        assert _median_ms(lambda: viz.to_svg(s)) < 300.0


def test_figures_are_built_outside_pyplot_and_ignore_global_rc():
    import matplotlib.pyplot as plt
    s = scene_of(Spectrometer(resolution_sigma=0.3))
    before = plt.get_fignums()
    ax = viz.draw(Spectrometer(resolution_sigma=0.3))
    assert plt.get_fignums() == before and isinstance(ax.figure, R.VizFigure)
    ref = viz.to_png(s)
    with matplotlib.rc_context({"axes.grid": True, "lines.linewidth": 4.0, "font.size": 15, "figure.dpi": 72,
                                "axes.facecolor": "#ffeeee", "text.color": "#ff0000"}):
        assert viz.to_png(s) == ref


def test_drawing_order_and_element_tags():
    s = viz.layout_beamline(T.branch_scene())
    ax = viz.render(s)
    groups = {a.get_gid(): a for a in ax.get_children() if (a.get_gid() or "").startswith(("element:", "beam:"))}
    for e in s.elements:
        assert groups[f"element:{e.id}"].get_zorder() == 2.0
    beams = [g for k, g in groups.items() if k.startswith("beam:")]
    assert len(beams) == len(s.beams) and all(b.get_zorder() == 1.0 for b in beams)
    assert all(t.get_zorder() == 4.0 for t in ax.texts)
    svg = viz.to_svg(s)
    for e in s.elements:
        assert svg.count(f"id='element:{e.id}'") == 1
    card = viz.draw(GasJet(Ip=0.579))
    assert all(c.get_zorder() == 3.0 for c in card.child_axes)              # insets above glyphs, under labels


class _Formatter:
    def __init__(self):
        self.by_type, self.by_name = {}, {}

    def for_type(self, typ, func):
        self.by_type[typ] = func

    def for_type_by_name(self, module, name, func):
        self.by_name[(module, name)] = func


def _set_shell(monkeypatch, shell):
    """IPython's get_ipython returns ``shell``: patched on IPython itself where it is installed, else a stand-in
    module (matplotlib's canvas reads IPython's version from any loaded IPython module)."""
    try:
        import IPython
    except ImportError:  # pragma: no cover - IPython is in the dev extra
        IPython = types.ModuleType("IPython")
        IPython.version_info = (9, 0, 0)
        monkeypatch.setitem(sys.modules, "IPython", IPython)
    monkeypatch.setattr(IPython, "get_ipython", lambda: shell, raising=False)


def _stand_in_ipython(monkeypatch):
    formatters = {"image/svg+xml": _Formatter(), "image/png": _Formatter(), "text/plain": _Formatter()}
    _set_shell(monkeypatch, types.SimpleNamespace(display_formatter=types.SimpleNamespace(formatters=formatters)))
    return formatters


def test_notebook_registers_with_a_stand_in_ipython(monkeypatch):
    """By default a figure is stored as PNG, never beside an SVG: a drawable object's card, a viz figure and an Axes
    drawn on one; pyplot's own Axes are left alone."""
    f = _stand_in_ipython(monkeypatch)
    n = viz.notebook()
    assert n == len(registry()) + 2
    png_f, svg_f = f["image/png"], f["image/svg+xml"]
    for key in registry():
        module, _, name = key.rpartition(".")
        assert (module, name) in png_f.by_name
        assert svg_f.by_name[(module, name)](None) is None                     # no SVG beside the PNG
    out, meta = png_f.by_name[("ultrafastq.drivers.sources", "BSVDriver")](BSVDriver(n_modes=2))
    assert out.startswith(b"\x89PNG")
    rec = meta["ultrafastq"]["viz"]
    assert rec["kind"] == "card" and rec["object"] == "ultrafastq.drivers.sources.BSVDriver"
    # the g⁽²⁾ of the gamma law in closed form, keyed by its name, not by its text
    assert rec["params"] == {"n_modes": "set", "statistics": "default", "g⁽²⁾": "computed"}
    assert rec["description"].startswith("The BSVDriver card")
    fig_cls = R.VizFigure
    ax = viz.draw(CoherentDriver())
    assert png_f.by_type[fig_cls](ax.figure)[0].startswith(b"\x89PNG")
    assert svg_f.by_type[fig_cls](ax.figure) is None                          # no SVG stored beside the PNG
    from matplotlib.axes import Axes
    assert png_f.by_type[Axes](ax)[0].startswith(b"\x89PNG")                   # viz.draw(...) at the end of a cell
    assert svg_f.by_type[Axes](ax) is None
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    plain = Figure()
    FigureCanvasAgg(plain)
    assert png_f.by_type[Axes](plain.add_subplot()) is None                   # pyplot's own axes are left alone
    printed = []
    f["text/plain"].by_type[fig_cls](ax.figure, types.SimpleNamespace(text=printed.append), False)
    assert printed == [ax.figure.description]


def test_a_notebook_png_is_twice_the_inline_resolution_with_a_palette(monkeypatch):
    """The PNG a notebook stores: 144 dpi (twice matplotlib's inline 72), opaque, a palette of at most 256 colours
    that moves 99 % of the pixels by at most 8 of 255 levels, the same bytes for the same figure, and a record whose
    time covers it."""
    import io

    import numpy as np
    from PIL import Image
    assert R.NOTEBOOK_DPI == 144 and R.NOTEBOOK_FORMATS == ("png", "svg")
    for ax in (viz.draw(BSVDriver(n_modes=2)), viz.mechanism(name="phase_space", state="squeezed", r=0.8)):
        fig = ax.figure
        png = R.notebook_png(fig)
        assert png == R.notebook_png(fig)                                       # the same bytes
        im = Image.open(io.BytesIO(png))
        ref = Image.open(io.BytesIO(R.figure_png(fig, dpi=R.NOTEBOOK_DPI)))     # matplotlib's own export at 144 dpi
        assert im.size == ref.size and ref.size[0] >= 1.4 * Image.open(io.BytesIO(R.figure_png(fig, dpi=100))).size[0]
        assert im.mode == "P" and len(im.getcolors(256) or []) <= 256
        full = np.asarray(ref.convert("RGB"), dtype=int)
        moved = np.abs(np.asarray(im.convert("RGB"), dtype=int) - full).max(axis=-1)
        assert np.percentile(moved, 99) <= R.PALETTE_TOLERANCE
        assert len(png) < 0.6 * len(R.figure_png(fig, dpi=R.NOTEBOOK_DPI))     # the palette's saving
    f = _stand_in_ipython(monkeypatch)
    viz.notebook()
    from matplotlib.axes import Axes
    ax = viz.draw(BSVDriver(n_modes=2))
    out, meta = f["image/png"].by_type[Axes](ax)
    assert out == R.notebook_png(ax.figure)
    rec = meta["ultrafastq"]["viz"]
    assert rec["ms"] >= ax.figure.viz_record["ms"] and rec["description"] == ax.figure.description


def test_notebook_stores_one_format_and_switches_on_a_second_call(monkeypatch):
    f = _stand_in_ipython(monkeypatch)
    viz.notebook(format="svg")
    viz.notebook()
    from matplotlib.axes import Axes
    ax = viz.draw(CoherentDriver())
    assert f["image/png"].by_type[Axes](ax)[0].startswith(b"\x89PNG") and f["image/svg+xml"].by_type[Axes](ax) is None
    viz.notebook(format="svg")
    assert f["image/svg+xml"].by_type[Axes](ax)[0].startswith("<?xml") and f["image/png"].by_type[Axes](ax) is None
    with pytest.raises(ValueError, match="format 'jpeg'"):
        viz.notebook(format="jpeg")


def test_a_notebook_stores_an_svg_on_one_line_with_its_record(monkeypatch):
    """With ``format="svg"`` the SVG a notebook stores is the compact SVG on one line, without its document type and
    RDF metadata (a notebook stores an SVG as a list of its lines); an Axes drawn on a viz figure prints its figure's
    description; the record's time covers the SVG; pyplot's Axes print unchanged."""
    f = _stand_in_ipython(monkeypatch)
    viz.notebook(format="svg")
    from matplotlib.axes import Axes
    ax = viz.draw(BSVDriver(n_modes=2))
    out, meta = f["image/svg+xml"].by_type[Axes](ax)
    assert "\n" not in out and out.startswith("<?xml") and "<!DOCTYPE" not in out and "<metadata>" not in out
    compact = R.figure_svg(ax.figure)
    assert R.inline_svg(compact) == out
    a, b = xml.dom.minidom.parseString(compact), xml.dom.minidom.parseString(out)
    for tag in ("path", "text", "g", "use", "clipPath"):
        assert len(a.getElementsByTagName(tag)) == len(b.getElementsByTagName(tag)), tag

    def texts(dom):                     # each text's spans and characters, without the line breaks between its spans
        return [[(n.toxml() if n.nodeType == n.ELEMENT_NODE else n.data) for n in t.childNodes
                 if n.nodeType == n.ELEMENT_NODE or n.data.strip()] for t in dom.getElementsByTagName("text")]
    assert texts(a) == texts(b)
    rec = meta["ultrafastq"]["viz"]
    assert rec["ms"] >= ax.figure.viz_record["ms"] and rec["description"] == ax.figure.description
    printed = []
    f["text/plain"].by_type[Axes](ax, types.SimpleNamespace(text=printed.append), False)
    assert printed == [ax.figure.description]
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    plain = Figure()
    FigureCanvasAgg(plain)
    pax = plain.add_subplot()
    printed = []
    f["text/plain"].by_type[Axes](pax, types.SimpleNamespace(text=printed.append), False)
    assert printed == [repr(pax)]


def test_a_record_names_its_figure():
    """The kinds and names the tutorials' manifests list: a card by its class, a setup by its elements' ids, a
    mechanism and a result by their view, a scenario by its preset, a strip by its animation, a small multiple by its
    view; each with its description."""
    from ultrafastq.scenario import Scenario
    card = viz.draw(BSVDriver(n_modes=2)).figure.viz_record
    assert (card["kind"], card["name"]) == ("card", "BSVDriver")
    s = viz.setup(BSVDriver(n_modes=2), viz.optics.focus(f_mm=500), GasJet(Ip=0.5), Spectrometer(resolution_sigma=0.2))
    rec = s.draw().figure.viz_record
    assert (rec["kind"], rec["name"]) == ("setup", "bsv_driver>focus>gas_jet>spectrometer")
    rec = viz.mechanism(name="photon_ladder", kind="thermal", nbar=2.0).figure.viz_record
    assert (rec["kind"], rec["name"], rec["view"]) == ("mechanism", "photon_ladder", "photon_ladder")
    rec = Scenario.preset("rasputnyi2024-LN").draw().figure.viz_record
    assert (rec["kind"], rec["name"], rec["object"]) == ("scenario", "rasputnyi2024-LN", "ultrafastq.scenario.Scenario")
    rec = viz.animate(name="three_step").strip(3).viz_record
    assert (rec["kind"], rec["name"], rec["frames"]) == ("strip", "three_step", [0, 14, 29])
    assert rec["description"].startswith("3 frames of the animation three_step")
    fig = viz.small_multiple("photon_ladder", n=2, nbar=(1.0, 4.0))
    rec = fig.viz_record
    assert (rec["kind"], rec["name"], rec["object"], rec["values"]) == ("small_multiple", "photon_ladder", None,
                                                                       [1.0, 4.0])
    assert fig.description == rec["description"] and "n̄" in rec["description"]          # the view's symbol
    for r in (card, rec):
        assert r["kind"] in R.RECORD_KINDS


def test_notebook_without_ipython_returns_zero(monkeypatch):
    _set_shell(monkeypatch, None)
    monkeypatch.setattr(R._WARNED, "done", False)
    with pytest.warns(UserWarning, match="no IPython session; nothing registered"):
        assert viz.notebook() == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert viz.notebook() == 0                                          # warns once


def _module_level_matplotlib(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []

    def visit(nodes, guarded):
        for node in nodes:
            if isinstance(node, ast.If):
                tc = isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
                visit(node.body, guarded or tc)
                visit(node.orelse, guarded)
            elif isinstance(node, (ast.Try,)):
                visit(node.body, guarded)
                for h in node.handlers:
                    visit(h.body, guarded)
                visit(node.orelse, guarded)
                visit(node.finalbody, guarded)
            elif isinstance(node, ast.Import) and not guarded:
                bad.extend(a.name for a in node.names if a.name.split(".")[0] == "matplotlib")
            elif isinstance(node, ast.ImportFrom) and not guarded and (node.module or "").split(".")[0] == "matplotlib":
                bad.append(node.module)

    visit(tree.body, False)
    return bad


def test_no_module_level_matplotlib_import_in_viz():
    files = sorted(VIZ_DIR.rglob("*.py"))
    assert {"plots.py", "schematics.py", "render.py", "style.py", "sources.py"} <= {p.name for p in files}
    for path in files:
        assert _module_level_matplotlib(path) == [], path.relative_to(VIZ_DIR)


def test_plots_load_matplotlib_on_first_use():
    import subprocess
    code = ("import sys; sys.modules['qutip'] = None; from ultrafastq.viz import plots, schematics; "
            "print(plots.HAS_MPL, 'matplotlib.pyplot' in sys.modules); "
            "import matplotlib; matplotlib.use('Agg'); schematics.show_schematic('kraken'); "
            "print('matplotlib.pyplot' in sys.modules, schematics.Circle is not None)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    lines = out.stdout.strip().splitlines()
    assert lines[-2:] == ["True False", "True True"], out.stderr[-2000:]


def test_every_baseline_matches_its_record():
    record = T.baseline_record()
    assert set(record["baselines"]) == set(T.BASELINES)
    for name, entry in record["baselines"].items():
        data = (T.BASELINE_DIR / f"{name}.png").read_bytes()
        assert T.sha256(data) == entry["sha256"], name                     # a baseline replaced by hand fails
        assert entry["reason"] and entry["release"]
    assert set(record["environment"]) >= {"matplotlib", "freetype"}


def test_layout_baselines_match():
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    for name in ("layout_line_8", "layout_branch", "layout_dense_labels", "layout_grid_2x3"):
        cmp = T.compare_png(T.BASELINE_DIR / f"{name}.png", T.baseline_png(name))
        assert cmp["status"] in ("identical", "same image"), (name, cmp)


def test_compare_png_applies_the_rule():
    import io

    import numpy as np
    from PIL import Image

    def png(arr):
        buf = io.BytesIO()
        Image.fromarray(arr.astype("uint8")).save(buf, format="PNG")
        return buf.getvalue()

    a = np.full((100, 100, 3), 255)
    b = a.copy()
    b[0, :5] = 0                                                           # 5 of 10000 pixels: 0.05 %
    c = a.copy()
    c[0, :20] = 0                                                          # 0.2 %
    d = a.copy()
    d[:, :] = 240                                                          # every pixel moves by 15/255 < 0.1
    assert T.compare_png(png(a), png(a))["status"] == "identical"
    assert T.compare_png(png(a), png(b))["status"] == "same image"
    assert T.compare_png(png(a), png(c))["status"] == "differs"
    assert T.compare_png(png(a), png(d))["status"] == "same image"
    assert T.compare_png(png(a), png(np.full((90, 100, 3), 255)))["status"] == "differs"


def test_visual_language_page_is_current():
    """docs/visual_language.md is generated from the code (tools/gen_visual_language.py); the glyph sheets beside it
    are checked where the environment equals the baselines': the SVG files byte for byte, the PNG files pixel for
    pixel (their bytes depend on the compression library of the machine)."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        gen = importlib.import_module("gen_visual_language")
    finally:
        sys.path.remove(str(root / "tools"))
    assert (root / "docs" / "visual_language.md").read_text(encoding="utf-8") == gen.page(), \
        "run python tools/gen_visual_language.py"
    if T.pixel_comparison_skip_reason() is None:
        for path, data in gen.sheets().items():
            if path.suffix == ".png":
                assert T.compare_png(path, data)["pixels_changed"] == 0.0, path.name
            else:
                assert path.read_bytes() == data, path.name
