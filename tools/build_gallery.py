# SPDX-License-Identifier: MIT
"""The gallery of the visual layer: every figure the layer draws, each with the code that drew it, its description and
the tutorial notebooks that draw it.

    python tools/build_gallery.py                 # write docs/gallery.md, docs/gallery/*.md and viz/drawn_in.py
    python tools/build_gallery.py --check         # exit 1 when a committed page, or the notebooks' index, is stale
    python tools/build_gallery.py --images DIR    # draw every entry into DIR (SVG; the animations as HTML), measure
                                                  # each, write the quality report and exit 1 when a gate fails
    python tools/build_gallery.py --only three_step kraken   # those entries' text and images, for review

The text comes from the registries (``viz.list_glyphs``, ``viz.list_setups``, ``viz.list_mechanisms``,
``viz.list_result_views``, ``viz.list_animations``) and from each entry's scene, built without rendering: the
description under a figure, which is also its alt text, is the scene's own. A figure the layer draws without a scene
(a glyph sheet, a restyled plot, a strip, a small multiple) gives its description in its record. The code printed
under a figure is the code that drew it: the builder runs the entry's snippet (:mod:`ultrafastq.viz.snippets`) from the
repository's root, after ``import numpy as np`` and ``from ultrafastq import viz``, and draws what its last line draws.
No timing goes into the text: the quality report (``--images``) holds the timings.

``docs/gen_site.py`` draws the images into ``docs/_generated/gallery/`` before Sphinx runs (they are not committed);
``sphinx.ext.imgconverter`` turns them into PNG for the PDF. The notebooks that draw an entry come from the stored
tutorials' figure records, written to ``src/ultrafastq/viz/drawn_in.py``, which ``viz.list_setups()`` reads too.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from ultrafastq import viz  # noqa: E402

DOCS = ROOT / "docs"
INDEX = DOCS / "gallery.md"
PAGES = DOCS / "gallery"
TUTORIALS = ROOT / "tutorials"
DRAWN_IN = ROOT / "src" / "ultrafastq" / "viz" / "drawn_in.py"
QUALITY = DOCS / "data" / "visual_quality.json"
GENERATED = DOCS / "_generated" / "gallery"
IMAGES = "../_generated/gallery"                     # the images, from a page of docs/gallery/
STAMP = "<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->"

#: the gates of the quality report: the SVG's bytes; the PNG's at 100 dpi (an explanation, three panels and their notes
#: on one figure 9.6 in wide and up to 15 in tall, has its own, since such a figure measures 250-350 kB); and the
#: smallest type, the theme's smallest size (the notebook theme's ticks, insets and provenance words are 7 pt, its
#: labels 8 pt and up)
SVG_LIMIT = 150_000
PNG_LIMIT = {"explain": 400_000, "default": 250_000}
SMALLEST_PT = 7.0
#: the smallest type of the entries drawn in the paper theme (a figure for print: 6 pt, the theme's ticks)
SMALLEST_PT_OF = {"paper_figure": 6.0}
#: entries whose scene takes long to build (seconds, measured): their description is taken from the committed page in
#: the default tier's check (``check(quick=True)``); ``--check`` builds them
SLOW: dict[str, float] = {"res_helicity_spectrum": 78.0, "explain_h2plus-bsv": 47.0}

#: the layer-4 packages that register views when imported
PROVIDERS = ("ultrafastq.benchmarks", "ultrafastq.expdata", "ultrafastq.hierarchy")


# ---------------------------------------------------------------------------------------------------------------------
# entries
# ---------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Entry:
    """A gallery entry: its name (the image's file name, and the baseline's where one draws the same code), its page
    and the group it sits in, its heading, its kind, the code that draws it, a line under its heading, and the facts
    listed under its code (Markdown). ``drawn_in`` keys the notebooks that draw it (:func:`drawn_in_index`)."""

    name: str
    page: str
    group: str
    title: str
    kind: str
    code: str
    sub: str = ""
    facts: list[str] = dataclasses.field(default_factory=list)
    drawn_in: str = ""
    ref: str = ""                                    # the registry name it draws (a view, a preset, an animation)


def _ensure_providers() -> None:
    for m in PROVIDERS:
        importlib.import_module(m)


def _code(text: str) -> str:
    return f"`{text}`"


def _since(release: str) -> str:
    return "" if release else " · a plugin's"


def glyph_entries() -> list[Entry]:
    from ultrafastq.viz.glyphs import FAMILIES
    out = []
    for fam in FAMILIES:
        names = [g.name for g in viz.list_glyphs(fam)]
        out.append(Entry(f"glyphs_{fam}", "glyphs", "The five families", fam, "glyphs",
                         f'viz.glyph_sheet(family="{fam}")', sub=f"{len(names)} glyphs",
                         facts=[f"**Glyphs:** {', '.join(_code(n) for n in names)}",
                                "**API:** {py:func}`ultrafastq.viz.glyph_sheet`, {py:func}`ultrafastq.viz.register_glyph`, "
                                "{py:func}`ultrafastq.viz.list_glyphs`"],
                         drawn_in=f"glyphs.{fam}", ref=fam))
    return out


def _roles_words(roles: Any) -> str:
    """A beam's roles in words: what it takes and gives, and its two outputs."""
    if not roles.placeable:
        return "a card only (it stands in no beam path)"
    takes = ", ".join(roles.takes) or "nothing"
    gives = ", ".join(roles.gives) or "nothing"
    return f"takes {takes}; gives {gives}" + ("; two outputs" if roles.outputs == 2 else "")


def _roles_text(key: str) -> str:
    from ultrafastq.viz.adapters import Roles, registry
    from ultrafastq.viz.sources import STATE_KINDS
    if key in STATE_KINDS:                 # a state starts a beam path
        return ("the source of a beam path: a state given to `viz.setup` (or `viz.sources.state`) starts one; takes "
                "nothing; gives quantum (two outputs for a two-mode state)")
    roles = registry()[key].roles
    if not isinstance(roles, Roles):
        return "set by the object (its roles depend on its values)"
    return _roles_words(roles)


def _drawn_object(code: str) -> Any:
    """The object a snippet's drawing call draws (its first argument)."""
    from ultrafastq.viz.snippets import run_snippet
    return run_snippet(code, cwd=ROOT).args[0]


def _glyph_fact(glyph: Optional[str], key: Optional[str] = None, code: Optional[str] = None) -> str:
    """The glyph line of an entry: its declared glyph, else the glyphs its example's scene draws. A frame of the layout
    (``unit``, ``box``) is not on the glyph sheets, and says what it is (the second pass: "unit" named a glyph no sheet
    shows)."""
    from ultrafastq.viz.glyphs import _FRAME_SPECS, FRAMES

    def name(g: str) -> str:
        if g in FRAMES:
            return f"{_code(g)} (a frame of the layout, not on the glyph sheets: {_FRAME_SPECS[g].summary})"
        return _code(g)
    if glyph:
        return f"**Glyph:** {name(glyph)}"
    if key is not None:
        from ultrafastq.viz.adapters import registry
        from ultrafastq.viz.adapters import scene_of as _scene_of
        from ultrafastq.viz.adapters.examples import example_object
        scene = _scene_of(example_object(registry()[key].example))
    else:
        from ultrafastq.viz.snippets import run_snippet
        scene = run_snippet(str(code), cwd=ROOT).scene()
    glyphs = list(dict.fromkeys(el.glyph for el in getattr(scene, "elements", ()) if el.glyph))
    if not glyphs:
        return "**Glyph:** none (the card draws its values and its inset alone)"
    return f"**Glyph{'s' if len(glyphs) > 1 else ''}:** " + ", ".join(name(g) for g in glyphs)


#: the element pages: family -> (page, group)
ELEMENT_PAGES = {"drivers": ("elements_drivers", "Drivers and pulses of the library"),
                 "sources": ("elements_sources", "Sources and interactions"),
                 "states": ("elements_sources", "States"),
                 "media": ("elements_media", "Media, targets and engines"),
                 "detectors": ("elements_detectors", "Detectors, responses and signal electronics"),
                 "channels": ("elements_optics", "Channels")}


def setup_entries() -> list[Entry]:
    """Every entry of ``viz.list_setups()``: the element cards, the sources, the optics, the modelled elements, the
    named setups and the presets."""
    from ultrafastq.viz.schematic_setups import COMPUTED_BY, TITLES
    from ultrafastq.viz.sources import STATE_KINDS
    out = []
    for e in viz.list_setups():
        if not e.release:                     # a plugin's card, registered in this process: not the library's gallery
            continue
        if e.kind == "element":
            page, group = ELEMENT_PAGES.get(e.family, ("elements_media", "Media, targets and engines"))
            if e.target in STATE_KINDS:
                page, group = "elements_sources", "States"
            facts = [f"**Class:** {_code(e.target)}", f"**In a setup:** {_roles_text(e.target)}",
                     _glyph_fact(e.glyph, key=e.target)]
            out.append(Entry(f"card_{e.name}", page, group, e.name, "card", e.example,
                             sub=f"{e.family}{_since(e.release)}", facts=facts, drawn_in=e.target, ref=e.target))
        elif e.kind == "source":
            fn = {"pdc": "bsv_source.schmidt_spectrum", "xray_pairs": "xray_qo.xray_pair_source",
                  "fel": "xray_qo.fel_photon_statistics"}.get(e.name)
            facts = [f"**Computed by:** {_code(fn)}, with the arguments given and the function's defaults"] if fn \
                else ["**Draws:** a state of the kinds of `viz.sources.STATE_KINDS`, a covariance matrix or a "
                      "photon-number law, as the source of a setup's quantum light"]
            facts.append(f"**Glyph:** {_code(e.glyph)}")
            out.append(Entry(f"source_{e.name}", "elements_sources", "The visual layer's sources",
                             f"viz.sources.{e.name}", "source", e.example, sub=f"source{_since(e.release)}",
                             facts=facts,
                             drawn_in=f"sources.{e.name}", ref=e.name))
        elif e.kind == "optics":
            facts = ["**Not modelled:** drawn grey and marked °; no computation of the library uses it",
                     f"**In a setup:** {_roles_words(_drawn_object(e.example).roles)}",
                     _glyph_fact(e.glyph, code=e.example)]
            out.append(Entry(f"optics_{e.name}", "elements_optics", "Optics the library does not model",
                             f"viz.optics.{e.name}", "optics", e.example, sub=f"optics{_since(e.release)}",
                             facts=facts,
                             drawn_in=f"optics.{e.name}", ref=e.name))
        elif e.kind == "modelled":
            from ultrafastq.viz.catalogue import MODELLED_CODE
            nb = MODELLED_CODE[e.name][0]
            label = re.search(r'viz\.modelled\("([^"]+)"', e.example).group(1)            # type: ignore[union-attr]
            out.append(Entry(f"modelled_{e.name}", "elements_optics", "Elements modelled by a library function",
                             label, "modelled", e.example, sub=f"modelled element{_since(e.release)}",
                             facts=[f"**Modelled by:** {_code(e.target)} (named on the card; the drawing calls "
                                    "nothing)", f"**In a setup:** {_roles_words(_drawn_object(e.example).roles)}",
                                    _glyph_fact(e.glyph, code=e.example), f"**As written in:** notebook {nb}"],
                             drawn_in="modelled." + e.target.replace("ultrafastq.", "", 1), ref=e.name))
        elif e.kind == "named":
            out.append(Entry(f"named_{e.name}", "setups", "The fourteen named schematics", e.name, "setup", e.example,
                             sub=f"{TITLES[e.name]}{_since(e.release)}",
                             facts=[f"**Replaces:** {_code(e.target)}", f"**Computed by:** {COMPUTED_BY[e.name]}"],
                             drawn_in=f"schematic.{e.name}", ref=e.name))
        elif e.kind == "preset":
            out.append(Entry(f"preset_{e.name.replace('-', '_')}", "setups", "The ten scenario presets", e.name,
                             "preset", e.example, sub=f"scenario preset{_since(e.release)}",
                             facts=[f"**Explained in:** {{ref}}`explain: {e.name} <gallery-explain_{e.name.lower()}>`"],
                             drawn_in=f"scenario.{e.name}", ref=e.name))
    return out


def _param_text(p: Any) -> str:
    """A view's parameter at its default, as the figures print it: numbers in the parameter's display unit (its factor
    applied to each element of a tuple too), a tuple without parentheses, None as "none" without a unit."""
    d = p.default

    def num(x: Any) -> str:
        return f"{x * p.factor:{p.fmt}}".replace("-", "−")

    if isinstance(d, (int, float)) and not isinstance(d, bool):
        return f"{p.printed} = {num(d)}" + (f" {p.unit}" if p.unit else "")
    if d is None:
        return f"{p.printed} = none"
    if isinstance(d, (tuple, list)) and d and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in d):
        return f"{p.printed} = {', '.join(num(x) for x in d)}" + (f" {p.unit}" if p.unit else "")
    return f"{p.printed} = {d}"


def mechanism_entries() -> list[Entry]:
    from ultrafastq.viz.mechanisms.registry import AREAS
    _ensure_providers()
    out = []
    for v in viz.list_mechanisms():
        # every function the view declares, for any of its options; the figure's caption names those this one used
        facts = [f"**Can compute with (any option):** "
                 f"{', '.join(_code(c) for c in v.computes_with) or 'its own closed forms'}",
                 f"**Validity:** {'; '.join(_code(s) for s in v.validity) or 'none stated'}"]
        if v.anchor:
            facts.append(f"**Anchor:** {_code(v.anchor)}")
        if v.params:
            facts.append(f"**Parameters (defaults):** {', '.join(_param_text(p) for p in v.params)}")
        if v.requires:
            facts.append(f"**Requires:** {', '.join(v.requires)}")
        if v.provider != "ultrafastq.viz":
            facts.append(f"**Provided by:** {_code(v.provider)} (registered when it is imported)")
        facts.append("**API:** {py:func}`ultrafastq.viz.mechanism`")
        out.append(Entry(f"mech_{v.name}", f"mechanisms_{v.area}", f"Area {v.area}: {AREAS[v.area]}", v.name,
                         "mechanism", v.code, sub=f"{v.title} · area {v.area}{_since(v.release)}", facts=facts,
                         drawn_in=f"view.{v.name}", ref=v.name))
    return out


def result_entries() -> list[Entry]:
    _ensure_providers()
    out = []
    for v in viz.list_result_views():
        what = [_code(c) for c in v.classes] + [f"the dict of {_code(d)}" for d in v.dicts]
        facts = [f"**Draws:** {', '.join(what)}",
                 f"**Made by:** {', '.join(_code(p) for p in v.producers)}",
                 f"**Badge from:** {_code(v.validity)} · **strip from:** {_code(v.strip)}"]
        if v.anchor:
            facts.append(f"**Anchor:** {_code(v.anchor)}")
        if v.provider != "ultrafastq.viz":
            facts.append(f"**Provided by:** {_code(v.provider)} (registered when it is imported)")
        facts.append("**API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`")
        out.append(Entry(f"res_{v.name}", "results", f"{v.group.capitalize()} views" if v.group != "provided"
                         else "Views provided by other packages", v.name, "result", v.example,
                         sub=f"{v.title} · result view" if v.title else "result view",
                         facts=facts, drawn_in=f"result.{v.name}", ref=v.name))
    # one section a group, in the order the groups first appear (the views a package registers on import come last
    # in the registry, but belong to their group's section)
    order: dict[str, int] = {}
    for e in out:
        order.setdefault(e.group, len(order))
    return sorted(out, key=lambda e: order[e.group])


def plot_entries() -> list[Entry]:
    from ultrafastq.viz.plot_examples import PLOT_EXAMPLE_CODE
    out = []
    for name, code in PLOT_EXAMPLE_CODE.items():
        facts = [f"**API:** {{py:func}}`ultrafastq.viz.plot_{name}`"]
        if name == "buildup":
            facts.append("**Requires:** qutip")
        out.append(Entry(f"plot_{name}", "plots", "The restyled plots", f"plot_{name}", "plot", code,
                         sub="restyled plot", facts=facts, drawn_in=f"plot.{name}", ref=name))
    return out


def explain_entries() -> list[Entry]:
    from ultrafastq.viz.catalogue import PRESETS
    out = []
    for p in PRESETS:
        code = f'from ultrafastq.scenario import Scenario\n\nviz.explain(Scenario.preset("{p}"))'
        out.append(Entry(f"explain_{p}", "explain", "The ten presets explained", p, "explain", code,
                         sub="explanation of a preset",
                         facts=[f"**The preset drawn alone:** {{ref}}`{p} <gallery-preset_{p.replace('-', '_').lower()}>`",
                                "**API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`"],
                         drawn_in=f"explain.{p}", ref=p))
    return out


#: the strips the gallery shows: animation -> frames (the baselines' ``anim_<name>``)
STRIPS = {"three_step": 5, "wigner_loss": 5, "attosecond_train": 7}
SMALL_MULTIPLE = 'viz.small_multiple("photon_ladder", n=3, nbar=(1.0, 20.0))'


def motion_entries() -> list[Entry]:
    out = []
    specs = {a.name: a for a in viz.list_animations()}
    for name, n in STRIPS.items():
        a = specs[name]
        out.append(Entry(f"anim_{name}", "motion", "Animations, as strips for print", name, "strip",
                         f'viz.animate(name="{name}").strip(n={n})', sub="animation strip",
                         facts=[f"**Varies:** {_code(a.frame_param)}, {a.frames} frames",
                                f"**Computes with:** {', '.join(_code(c) for c in a.computes_with)}",
                                f"**Played:** {{doc}}`motion_{name}` (`viz.animate(name=\"{name}\").to_html()`)",
                                "**API:** {py:func}`ultrafastq.viz.animate`"],
                         drawn_in=f"animation.{name}", ref=name))
    out.append(Entry("small_multiple_photon_ladder", "motion", "A small multiple", "photon_ladder at three values",
                     "small_multiple", SMALL_MULTIPLE, sub="small multiple",
                     facts=["**What it is:** the figure `viz.interact` returns without ipywidgets: the view at the "
                            "endpoints and the midpoint of the first range",
                            "**API:** {py:func}`ultrafastq.viz.small_multiple`, {py:func}`ultrafastq.viz.interact`"],
                     drawn_in="small_multiple.photon_ladder", ref="photon_ladder"))
    return out


#: the figure for print the gallery draws: a setup laid out for print and two views, as the papers' figures are made
PAPER_FIGURE = """from ultrafastq.scenario import Scenario

sc = Scenario.preset("argon-bsv").with_(mean_intensity_wcm2=6e13, driver_params={"n_modes": 4})
fig = viz.paper_figure(ratios=(1.4, 1, 1))
fig.setup(0, sc, show={"driver.mean_intensity_wcm2": "⟨I⟩ = {value:.2g} W/cm²",
                       "driver.params.n_modes": "M = {value}"}, names={"target": "argon atom"}, title="BSV on argon")
fig.view(1, "intensity_ensemble", obj=sc, plot="law", title="the driver's intensities")
fig.view(2, "intensity_ensemble", obj=sc, plot="nodes", title="the ensemble's nodes")
fig.caption("(a) Four-mode BSV on argon. (b) Its intensity law and (c) the nodes of its ensemble, in the bright "
            "limit of the phase-space average (caution).")
fig.render()"""


def figure_entries() -> list[Entry]:
    return [Entry("paper_figure_argon", "figures", "Figures for print", "a setup and two views, 7.0 in wide",
                  "paper_figure", PAPER_FIGURE, sub="figure for print",
                  facts=["**What it is:** the composer of the papers' figures: panel (a) the setup laid out for print "
                         "(`viz.print_scene`), the plots of views computed from the objects it draws and drawn without "
                         "their cards, every panel lettered and the whole checked (overlapping or undersized type, a "
                         "badge the caption must state, a printed value a view computes with another)",
                         "**API:** {py:func}`ultrafastq.viz.paper_figure`, {py:class}`ultrafastq.viz.PaperFigure`, "
                         "{py:func}`ultrafastq.viz.print_scene`, {py:func}`ultrafastq.viz.draw_panel`"],
                  ref="argon-bsv")]


def all_entries() -> list[Entry]:
    out = glyph_entries() + setup_entries() + mechanism_entries() + result_entries() + plot_entries() \
        + explain_entries() + motion_entries() + figure_entries()
    names = [e.name for e in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise RuntimeError(f"two gallery entries share a name: {dup}")
    lowered = [n.lower() for n in names]
    dup = sorted({n for n in lowered if lowered.count(n) > 1})
    if dup:
        raise RuntimeError(f"two gallery entries' labels differ only in case: {dup}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# what an entry draws
# ---------------------------------------------------------------------------------------------------------------------

def _drawing(entry: Entry) -> Any:
    from ultrafastq.viz.snippets import run_snippet
    return run_snippet(entry.code, cwd=ROOT)


def _result_args(entry: Entry) -> tuple[Any, dict]:
    from ultrafastq.viz import testing as T
    return T.result_example(entry.ref)                # the view's example, run once a process


def scene_of(entry: Entry) -> Any:
    """The entry's scene, built without rendering; ``None`` for a figure the layer draws without one."""
    if entry.kind in ("glyphs", "plot", "strip", "small_multiple", "paper_figure"):
        return None
    if entry.kind == "result":
        from ultrafastq.viz.adapters import scene_of as _scene_of
        obj, kw = _result_args(entry)
        return _scene_of(obj, **{k: v for k, v in kw.items() if k not in ("ax", "theme")})
    return _drawing(entry).scene()


def figure_of(entry: Entry) -> Any:
    """The figure the entry's code draws."""
    if entry.kind == "result":
        obj, kw = _result_args(entry)
        return viz.draw(obj, **kw).figure
    return _drawing(entry).figure()


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def describe(entry: Entry) -> str:
    """The description under the entry's figure: its scene's (validated), or the record of a figure drawn without a
    scene."""
    sc = scene_of(entry)
    if sc is not None:
        sc.validate()
        return _one_line(sc.description)
    import matplotlib.pyplot as plt
    fig = figure_of(entry)
    try:
        rec = getattr(fig, "viz_record", None) or {}
        return _one_line(rec.get("description") or "")
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# where the tutorials draw each entry
# ---------------------------------------------------------------------------------------------------------------------

def _notebook_id(path: Path) -> str:
    return f"{int(path.parent.name[:2])}.{int(path.name[:2])}"


def _order(nb: str) -> tuple[int, int]:
    a, b = nb.split(".")
    return int(a), int(b)


def notebook_paths(tutorials: Path = TUTORIALS) -> dict[str, Path]:
    """The stored notebooks by their number (``"5.2"``)."""
    return {_notebook_id(p): p for p in sorted(tutorials.glob("[0-9][0-9]_*/[0-9][0-9]_*.ipynb"))}


def _keys_of(rec: dict) -> set[str]:
    """The entries a figure record draws."""
    kind, name = rec.get("kind"), str(rec.get("name") or "")
    obj = str(rec.get("object") or "")
    keys: set[str] = set()
    if kind == "card":
        keys.add(obj if obj.startswith("ultrafastq.") and not obj.startswith("ultrafastq.viz.") else name)
    elif kind == "setup":
        keys |= set(rec.get("elements") or ())
    elif kind == "scenario":
        keys.add(f"scenario.{name}")
    elif kind == "explain":
        keys.add(f"explain.{name}")
    elif kind == "mechanism":
        keys.add(f"view.{rec.get('view') or name}")
    elif kind == "small_multiple":                      # the view at several values: the view and the small multiple
        keys |= {f"view.{rec.get('view') or name}", f"small_multiple.{rec.get('view') or name}"}
    elif kind == "strip":
        keys.add(f"view.{name}")
        keys.add(f"animation.{rec.get('animation') or name}")
    elif kind == "result":
        keys.add(f"result.{rec.get('view') or name}")
    elif kind in ("plot", "glyphs"):
        keys.add(f"{kind}.{name}")
    return keys


def drawn_in_index(tutorials: Path = TUTORIALS) -> dict[str, tuple[str, ...]]:
    """Every entry the stored tutorials draw, with the notebooks that draw it, from the figure records the notebooks
    keep in their outputs' metadata: a card by its class, a setup by its elements' classes (and the visual layer's own
    elements by what they draw: ``sources.pdc``, ``optics.focus``, ``modelled.<function>``), a scenario and an
    explanation by the preset, a view, a result view, a plot, an animation or a glyph sheet by its name; a plot also by
    its call in a notebook's code (``viz.plot_wigner(...)``), since one drawn into the caller's axes leaves the caller's
    figure without a record."""
    found: dict[str, set[str]] = {}
    for nb, path in notebook_paths(tutorials).items():
        data = json.loads(path.read_text(encoding="utf-8"))
        for cell in data.get("cells", []):
            if cell.get("cell_type") == "code":
                # a plot drawn into the caller's axes gives the caller's figure no record: its call in the code says
                # where it is drawn
                src = "".join(cell.get("source") or [])
                for name in re.findall(r"\bviz\.plot_([a-z_]+)\(", src):
                    found.setdefault(f"plot.{name}", set()).add(nb)
            for o in cell.get("outputs", []) or []:
                for m in (o.get("metadata") or {}).values():
                    rec = m.get("ultrafastq", {}).get("viz") if isinstance(m, dict) else None
                    if isinstance(rec, dict):
                        for k in _keys_of(rec):
                            found.setdefault(k, set()).add(nb)
    return {k: tuple(sorted(v, key=_order)) for k, v in sorted(found.items())}


def drawn_in_module(index: dict[str, tuple[str, ...]]) -> str:
    """The text of ``src/ultrafastq/viz/drawn_in.py``."""
    lines = ['# SPDX-License-Identifier: MIT',
             '"""Where the tutorials draw each entry of the visual layer: written by',
             '``python tools/build_gallery.py`` from the stored notebooks\' figure records (and, for a plot drawn into',
             'the caller\'s axes, from its call in the notebook\'s code); do not edit.',
             '',
             ':data:`DRAWN_IN` maps an entry to the notebooks that draw it (``"5.2"``: chapter 5, notebook 2), in the',
             'tutorials\' order. An entry is a library class by its dotted path (its card, or an element of a setup), the',
             'visual layer\'s own elements by what they draw (``sources.pdc``, ``optics.focus``, ``modelled.<function>``),',
             'and ``scenario.<preset>``, ``explain.<preset>``, ``view.<view>``, ``result.<view>``, ``animation.<name>``,',
             '``plot.<name>`` and ``glyphs.<family>``. The gallery and :func:`ultrafastq.viz.list_setups` read it.',
             '"""',
             '',
             'from types import MappingProxyType',
             'from typing import Mapping',
             '',
             '__all__ = ["DRAWN_IN"]',
             '',
             'DRAWN_IN: Mapping[str, tuple[str, ...]] = MappingProxyType({']
    for key, nbs in index.items():
        head = f"    {json.dumps(key, ensure_ascii=False)}: ("
        items = [json.dumps(n) for n in nbs]
        body = ", ".join(items) + ("," if len(items) == 1 else "")
        line = head + body + "),"
        if len(line) <= 120:
            lines.append(line)
            continue
        cur = head
        for i, it in enumerate(items):
            piece = it + (", " if i < len(items) - 1 else "),")
            if len(cur) + len(piece.rstrip()) > 120:
                lines.append(cur.rstrip())
                cur = " " * len(head)
            cur += piece
        lines.append(cur)
    lines += ["})", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------
# the pages
# ---------------------------------------------------------------------------------------------------------------------

PAGE_TEXT: dict[str, tuple[str, str]] = {
    "glyphs": ("Glyphs",
               "The glyphs every figure is drawn with, by family: each fitted to its cell, its name under it. A "
               "glyph draws one thing at every size, from the theme's tokens only (the [visual language](../visual_language.md) "
               "gives their rules)."),
    "elements_drivers": ("Drivers and pulses",
                         "The cards of the drivers of the library and of the layer-0 pulses: every value is read from "
                         "the object or computed by the named library call, and marked with its provenance."),
    "elements_sources": ("Sources and states",
                         "The cards of the sources and interactions, of the states (a state is drawn as the source of a "
                         "setup's quantum light where it has no card of its own) and of the sources the visual layer "
                         "draws from a function's arguments (`viz.sources`)."),
    "elements_media": ("Media, targets and engines",
                       "The cards of the media and targets, with the layer-0 engines the tutorials run."),
    "elements_detectors": ("Detectors",
                           "The cards of the detectors, their responses, the POVMs and the signal electronics."),
    "elements_optics": ("Optics, channels and modelled elements",
                        "What the library does not model, drawn grey and marked ° (`viz.optics`); the channels; and "
                        "elements the library computes with a function rather than a class, drawn in colour with the "
                        "function named (`viz.modelled`), each as a tutorial writes it."),
    "setups": ("Named setups and presets",
               "The fourteen setup schematics of `viz.show_schematic`, redrawn as compositions of library objects and "
               "optics (a setup is a drawing: it runs nothing), and the ten scenario presets, drawn from their plain "
               "data with every value marked from the scenario's records."),
    "results": ("Result views",
                "`viz.draw(result)` for the results, reports and function dicts of the library: each example makes a "
                "result with the producer's own call, then draws it. A badge is read from the producer's own "
                "statement, never ✓ without a check; where the result records what made it, a strip of that setup "
                "sits above it."),
    "plots": ("Restyled plots",
              "The fourteen `viz.plot_*` functions, restyled in the visual language under their old "
              "names and signatures."),
    "explain": ("Explanations",
                "`viz.explain(scenario)`: what a scenario builds, what happens in it and what it gives, as one figure. "
                "The observable is computed with the scenario's own model and cached by its fingerprint; a panel "
                "whose values the scenario leaves unstated is a card that names them."),
    "motion": ("Motion",
               "The three views where motion is the point, as strips for print (each animation plays on its own "
               "page), and a small multiple: one view at a few values side by side."),
    "figures": ("Figures for print",
                "`viz.paper_figure`: a figure of a paper, a column or a page wide, its panel (a) the setup laid out "
                "for print and its other panels the plots of views and of values you read, each lettered; the "
                "figure is measured so that every panel is drawn at its printed size, and checked before it is "
                "saved. The paper theme's smallest type is 6 pt."),
    "schematics": ("Named schematics",
               "The twenty-four names of `viz.show_schematic`, each with the figure it draws: fourteen setups, drawn "
               "as compositions, and ten computed mechanism views. None of the names draws invented data."),
}


def _area_pages() -> None:
    from ultrafastq.viz.mechanisms.registry import AREAS
    for n, area in AREAS.items():
        PAGE_TEXT[f"mechanisms_{n}"] = (
            f"Mechanisms, area {n}: {area}",
            f"The mechanism views of area {n} ({area}), in the catalogue's order (each entry names the notebooks "
            "that draw it). A view is computed by the library function the physics already uses, states its model, "
            "and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check "
            "decides).")


_area_pages()

#: the order of the pages in the index and its table of contents
PAGE_ORDER = (["glyphs", "elements_drivers", "elements_sources", "elements_media", "elements_detectors",
               "elements_optics", "setups"] + [f"mechanisms_{n}" for n in range(11)]
              + ["results", "plots", "explain", "motion", "motion_three_step", "motion_wigner_loss",
                 "motion_attosecond_train", "figures", "schematics"])

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|$])")


def md_escape(text: str) -> str:
    """Text in a Markdown paragraph, its Markdown and MyST characters escaped."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def _label(name: str) -> str:
    return f"gallery-{name.lower()}"


def entry_text(e: Entry, description: str, notebooks: dict[str, Path], index: dict[str, tuple[str, ...]]) -> str:
    lines = [f"({_label(e.name)})=", f"### {e.title}", ""]
    if e.sub:
        lines += [f"*{md_escape(e.sub)}*", ""]
    lines += ["```{image} " + f"{IMAGES}/{e.name}.svg", f":alt: {description or e.title}", "```", ""]
    lines += [md_escape(description), ""] if description else []
    lines += ["```python", e.code, "```", ""]
    nbs = index.get(e.drawn_in, ()) if e.drawn_in else ()
    facts = list(e.facts)
    if nbs:
        links = ", ".join(f"[{nb}](../{_site_notebook(notebooks[nb])})" for nb in nbs if nb in notebooks)
        facts.append(f"**Drawn in:** {links}")
    else:
        facts.append("**Drawn in:** no tutorial notebook")
    lines += [f"- {f}" for f in facts] + [""]
    return "\n".join(lines)


def _site_notebook(path: Path) -> str:
    """A stored notebook's page on the site, from a page of docs/ (``docs/gen_site.py`` copies the tutorials)."""
    rel = path.relative_to(TUTORIALS)
    return f"_generated/notebooks/tutorials/{rel.as_posix()}"


def _page(stem: str, entries: list[Entry], descriptions: dict[str, str], notebooks: dict[str, Path],
          index: dict[str, tuple[str, ...]], extra: str = "") -> str:
    title, intro = PAGE_TEXT[stem]
    lines = [f"# {title}", "", STAMP, "", intro, "",
             "Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import "
             "viz`; the text under a figure is its description, which is also its alt text. The "
             "[gallery's index](../gallery.md) gives the legend of the marks, badges and beams.", ""]
    group = None
    for e in entries:
        if e.group != group:
            group = e.group
            lines += [f"## {group}", ""]
        lines.append(entry_text(e, descriptions.get(e.name, ""), notebooks, index))
    if extra:
        lines += [extra, ""]
    return "\n".join(lines).rstrip() + "\n"


def _kind_table() -> str:
    from ultrafastq.viz.explain import kind_rows
    rows = kind_rows()
    lines = [f"## The table of defaults: {len(rows)} kinds", "",
             "An explanation draws the view and the observable that the table of defaults gives the "
             "scenario's (target, driver) kinds; a kind with no implementation draws a card that says so.", "",
             "| Kind | Mechanism | Observable | Route |", "| --- | --- | --- | --- |"]
    for kind, mech, obs, route in rows:
        lines.append(f"| `{kind}` | {md_escape(mech)} | {md_escape(obs)} | {md_escape(route)} |")
    return "\n".join(lines)


def _animation_page(name: str, strip: Optional[Entry], descriptions: Optional[dict[str, str]] = None) -> str:
    """An animation's page: the player in HTML, the strip in the PDF. The directives that hold another directive
    are fenced with four backticks, so that the inner fence does not close them (MyST)."""
    title = f"Animation: {name}"
    spec = next(a for a in viz.list_animations() if a.name == name)
    lines = [f"# {title}", "", STAMP, "",
             f"`viz.animate(name=\"{name}\")`, played: {spec.frames} frames of the view as `{spec.frame_param}` "
             f"varies, computed with {', '.join(_code(c) for c in spec.computes_with)}. The player is matplotlib's, "
             "its frames embedded in the page; the PDF shows the strip instead.", "",
             "```python", f'viz.animate(name="{name}").to_html()', "```", "",
             "````{only} html", "```{raw} html", f":file: {IMAGES}/anim_{name}.html", "```", "````", ""]
    if strip is not None:
        alt = (descriptions or {}).get(strip.name) or strip.title
        lines += ["````{only} latex", "```{image} " + f"{IMAGES}/{strip.name}.svg", f":alt: {alt}", "```", "````", ""]
    lines += ["The strip of the same animation is in the {doc}`motion page <motion>`.", ""]
    return "\n".join(lines)


def _schematics_page(entries: list[Entry]) -> str:
    from ultrafastq.viz.schematic_setups import MECHANISM_VIEWS, NAMES
    title, intro = PAGE_TEXT["schematics"]
    lines = [f"# {title}", "", STAMP, "", intro, "",
             "| Name | What it shows | Drawn as | In the gallery |", "| --- | --- | --- | --- |"]
    for name, (_fn, module, desc) in viz.SCHEMATICS.items():
        if name in NAMES:
            now = "a setup"
            where = f"{{ref}}`{name} <{_label('named_' + name)}>`"
        else:
            views = MECHANISM_VIEWS[name]
            now = " and ".join(f"the view `{v}`" for v in views)
            where = ", ".join(f"{{ref}}`{v} <{_label('mech_' + v)}>`" for v in views)
            if name == "squeezed_drivers":           # one view of four objects, side by side (not at its defaults)
                # the composite is not a gallery entry: the row says what draws it, and links the view alone
                now = ("the view `phase_space` of four drivers (coherent, amplitude- and phase-squeezed, BSV) side by "
                       "side, drawn by `viz.show_schematic(\"squeezed_drivers\")`")
                where = f"the view alone, at its defaults: {where}"
        lines.append(f"| `{name}` | {md_escape(desc)} (`{module}`) | {now} | {where} |")
    lines += ["", "```python", 'viz.show_schematic("kraken")        # draws the schematic',
              'viz.list_schematics()                # the table of the names, as above', "```", ""]
    return "\n".join(lines)


def _counts(entries: list[Entry]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in entries:
        out[e.page] = out.get(e.page, 0) + 1
    return out


def _legend() -> list[str]:
    """The legend of the index: the provenance marks (as setups and labels show them, and as a card's table and a view's
    parameter lines write them), the badges with the words they print, the footnote marks and the beams."""
    from ultrafastq.viz.mechanism_render import STATUS_ICON
    S = importlib.import_module("ultrafastq.viz.style")
    looks = [("set", "a value the object or the user set", "plain", "set"),
             ("default", "equal to the default of the class or of the schema (given or not)", "plain, then "
              "\"(default)\"", "default"),
             ("computed", "computed by a named library call", "italic", "computed, or (computed)"),
             ("stated", "a statement: a card's note, a record's value a scenario states", "plain", "stated"),
             ("assumed", "an assumption of a scenario", "a dashed frame and the word assumed", "(…, assumed)"),
             ("derived", "computed from a scenario's values (stated or assumed)", "a dash-dot frame and the word "
              "derived", "(…, derived)"),
             ("unstated", "a value nothing states", "a grey ?", "?")]
    lines = ["## How to read a figure", "",
             "Every number a figure prints is read from its object or computed by a named library call, and keeps "
             "its provenance. Setups, scenario drawings and the values labelled on a figure show it by their look; "
             "a card's table writes it as a word in its third column, and the parameter lines under a view or a "
             "result write it after the value, in parentheses, with the field it comes from "
             "(\"ω = 0.057 a.u. (driver.omega_au, assumed)\"):", "",
             "| Provenance | Means | Looks | Written |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {m} | {md_escape(look)} | {md_escape(w)} |" for k, m, look, w in looks]
    lines += ["", "A mechanism view, a result view or an explanation states its validity as a badge, read from the "
              "statement it names (a capability, a function, a model statement), never ✓ without a check. The "
              "badge prints its icon and the statement's own word (\"! bright limit\", \"✓ certified at 95 %\"); "
              "the line under the figure lists the checks:", "",
              "| Icon | Means |", "| --- | --- |"]
    meaning = {"inside": "every check of the statement passes",
               "edge": "a check is near the model's limit, or the figure rests on an approximation it names",
               "outside": "a check fails: the figure is outside the model's validity",
               "unknown": "no check: the statement is an assumption nothing checks, or there is no statement"}
    for status, (icon, word) in STATUS_ICON.items():
        lines.append(f"| {icon} {word} | {meaning.get(status, status)} |")
    lines += ["", "A scenario's driver that the library does not implement yet is drawn with the badge "
              "\"described\". A value with a note carries the note's number, raised (\"assumed¹\"; in parentheses "
              "where it would follow a digit); the notes are under the drawing.", "",
              "A beam's colour carries its role, and a second cue carries it too, so that no meaning rests on "
              "colour alone (a setup's key draws the cue on its swatch):", "",
              "| Beam | Colour | Second cue |", "| --- | --- | --- |"]
    light = S.TOKENS["notebook"].tokens
    for role in ("driver", "field2", "harmonic", "electron", "quantum", "signal"):
        cue = S.STYLE_CUES[role]
        colour = light["quiet"] if role == "signal" else light[role]
        lines.append(f"| `{role}` | `{colour}` | {cue.describe} |")
    lines += ["", "An explanation keys its elements by colour, one colour for each element across its three panels, "
              "and names each element's beam cue in its key.", "",
              "The [visual language](visual_language.md) is the reference of the colours, the type and the "
              "glyphs; the [visual guide](visual_guide.md) shows how to draw each kind of figure.", ""]
    return lines


def _quality_summary() -> list[str]:
    if not QUALITY.exists():
        return ["## Quality", "", "The quality report (`docs/data/visual_quality.json`) has not been written yet: "
                "`python tools/build_gallery.py --images DIR` writes it.", ""]
    q = json.loads(QUALITY.read_text(encoding="utf-8"))
    s = q.get("summary", {})
    env = q.get("environment", {})
    lines = ["## Quality", "",
             f"Release {q.get('release', '?')} drew the {s.get('figures', '?')} figures and "
             f"{s.get('animations', '?')} animations in the baseline environment (matplotlib "
             f"{env.get('matplotlib', '?')}, FreeType {env.get('freetype', '?')}) and measured each "
             "(`docs/data/visual_quality.json`):", "",
             f"- the largest SVG {s.get('svg_max_kb', '?')} kB (gate: {SVG_LIMIT // 1000} kB), the largest PNG at "
             f"100 dpi {s.get('png_max_kb', '?')} kB (gate: {PNG_LIMIT['default'] // 1000} kB, an explanation "
             f"{PNG_LIMIT['explain'] // 1000} kB);",
             f"- the smallest type {s.get('smallest_pt', '?')} pt (gate: {SMALLEST_PT:g} pt, the notebook theme's "
             "smallest size);",
             f"- {s.get('overlaps', '?')} overlapping labels and {s.get('outside', '?')} labels outside a figure "
             "(gate: none);",
             f"- {s.get('undescribed', '?')} figures without a description (gate: none).", "",
             f"Gates passed: {'all' if s.get('passed') else 'not all'}. The report's timings are not gates (machines "
             "differ); `ultrafastq perf` tracks three kernels instead.", ""]
    return lines


def index_text(entries: list[Entry]) -> str:
    counts = _counts(entries)
    total = len(entries)
    lines = ["# Gallery of the visual layer", "", STAMP, "",
             f"Every figure the visual layer (`ultrafastq.viz`) draws: {total} entries on {len(PAGE_ORDER)} pages. "
             "Each entry shows the figure, its description, the code that drew it (the builder runs that code and "
             "draws what it draws), and the tutorial notebooks that draw the same entry. `viz.list_setups()`, "
             "`viz.list_mechanisms()`, `viz.list_result_views()` and `viz.list_animations()` list the same entries "
             "once the packages that provide views are imported (`import ultrafastq.hierarchy, ultrafastq.expdata, "
             "ultrafastq.benchmarks`: the visual layer imports none of them, and `viz.list_mechanisms()` lists 54 "
             "views without them).",
             ""]
    lines += _legend()
    lines += ["## The pages", "", "| Page | Entries |", "| --- | --- |"]
    for stem in PAGE_ORDER:
        title = PAGE_TEXT[stem][0] if stem in PAGE_TEXT else f"Animation: {stem[len('motion_'):]}"
        n = counts.get(stem)
        what = f"{n}" if n else ("1 animation" if stem.startswith("motion_") else
                                 f"{len(viz.SCHEMATICS)} names" if stem == "schematics" else "")
        lines.append(f"| [{title}](gallery/{stem}.md) | {what} |")
    lines += [""] + _quality_summary()
    lines += ["```{toctree}", ":hidden:", ":maxdepth: 1", ""] + [f"gallery/{s}" for s in PAGE_ORDER] + ["```", ""]
    return "\n".join(lines)


def page_texts(entries: list[Entry], descriptions: dict[str, str],
               index: Optional[dict[str, tuple[str, ...]]] = None) -> dict[Path, str]:
    """Every page of the gallery: ``{path: text}``."""
    index = drawn_in_index() if index is None else index
    notebooks = notebook_paths()
    by_page: dict[str, list[Entry]] = {}
    for e in entries:
        by_page.setdefault(e.page, []).append(e)
    out: dict[Path, str] = {INDEX: index_text(entries)}
    strips = {e.ref: e for e in entries if e.kind == "strip"}
    for stem in PAGE_ORDER:
        path = PAGES / f"{stem}.md"
        if stem.startswith("motion_"):
            out[path] = _animation_page(stem[len("motion_"):], strips.get(stem[len("motion_"):]), descriptions)
        elif stem == "schematics":
            out[path] = _schematics_page(entries)
        else:
            extra = _kind_table() if stem == "explain" else ""
            out[path] = _page(stem, by_page.get(stem, []), descriptions, notebooks, index, extra)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# building, checking, drawing
# ---------------------------------------------------------------------------------------------------------------------

def committed_descriptions() -> dict[str, str]:
    """The descriptions the committed pages hold, by entry (each image's alt text)."""
    out: dict[str, str] = {}
    pat = re.compile(r"^```\{image\} \.\./_generated/gallery/(?P<name>[^\s]+)\.svg\n:alt: (?P<alt>.*)$", re.M)
    for path in sorted(PAGES.glob("*.md")):
        for m in pat.finditer(path.read_text(encoding="utf-8")):
            out[m.group("name")] = m.group("alt")
    return out


def descriptions_of(entries: Iterable[Entry], *, quick: bool = False,
                    progress: Optional[Callable[[str], None]] = None) -> dict[str, str]:
    """Each entry's description, its scene built (or its figure drawn, for a figure without a scene). With ``quick``,
    the entries of :data:`SLOW` keep the description of the committed page."""
    import matplotlib.pyplot as plt
    kept = committed_descriptions() if quick else {}
    out = {}
    for e in entries:
        if quick and e.name in SLOW and e.name in kept:
            out[e.name] = kept[e.name]
            continue
        if progress:
            progress(e.name)
        out[e.name] = describe(e)
        plt.close("all")
    return out


def build(*, quick: bool = False, progress: Optional[Callable[[str], None]] = None
          ) -> tuple[dict[Path, str], str, list[Entry], dict[str, str]]:
    """The pages and the notebooks' index, fresh: ``(pages, drawn_in.py text, entries, descriptions)``."""
    entries = all_entries()
    index = drawn_in_index()
    descriptions = descriptions_of(entries, quick=quick, progress=progress)
    return page_texts(entries, descriptions, index), drawn_in_module(index), entries, descriptions


def stale(pages: dict[Path, str], module: str) -> list[str]:
    """The committed files that differ from fresh ones (and committed pages no entry writes)."""
    out = [p.relative_to(ROOT).as_posix() for p, t in pages.items()
           if not p.exists() or p.read_text(encoding="utf-8") != t]
    extra = sorted(set(PAGES.glob("*.md")) - set(pages)) if PAGES.exists() else []
    out += [f"{p.relative_to(ROOT).as_posix()} (no entry writes it)" for p in extra]
    if not DRAWN_IN.exists() or DRAWN_IN.read_text(encoding="utf-8") != module:
        out.append(DRAWN_IN.relative_to(ROOT).as_posix())
    return out


def check(*, quick: bool = False) -> list[str]:
    pages, module, _, _ = build(quick=quick)
    return stale(pages, module)


def write(pages: dict[Path, str], module: str) -> None:
    PAGES.mkdir(parents=True, exist_ok=True)
    for p, t in pages.items():
        p.write_text(t, encoding="utf-8")
    for p in sorted(set(PAGES.glob("*.md")) - set(pages)):
        p.unlink()
    DRAWN_IN.write_text(module, encoding="utf-8")


def _gates(fig: Any) -> dict[str, Any]:
    from ultrafastq.viz import testing as T
    overlaps, outside, smallest = [], [], float("inf")
    for ax in fig.axes:
        overlaps += [f"{a} / {b}" for a, b in T.label_overlaps(ax, deep=True)]
        outside += T.text_outside(ax, deep=True)
        smallest = min(smallest, T.smallest_font(ax, deep=True))
    return {"overlaps": overlaps, "outside": outside, "smallest_pt": round(smallest, 2) if smallest != float("inf")
            else None}


def draw_entry(e: Entry, out_dir: Path) -> dict[str, Any]:
    """Draw an entry into ``out_dir`` as compact SVG and measure it: build and render times, SVG and PNG bytes (PNG
    at 100 dpi, measured, not kept), the layout gates and the description's length."""
    import matplotlib.pyplot as plt

    from ultrafastq.viz.render import figure_png, figure_svg
    t0 = time.perf_counter()
    fig = figure_of(e)
    t1 = t2 = time.perf_counter()
    description = _one_line((getattr(fig, "viz_record", None) or {}).get("description") or "")
    if not description:                                  # a figure without a record: its scene's
        description = describe(e)
        t2 = time.perf_counter()
    svg = figure_svg(fig, compact=True)
    t3 = time.perf_counter()
    png = figure_png(fig, dpi=100)
    gates = _gates(fig)
    plt.close("all")
    (out_dir / f"{e.name}.svg").write_text(svg, encoding="utf-8")
    rec = {"page": e.page, "kind": e.kind, "draw_s": round(t1 - t0, 3), "describe_s": round(t2 - t1, 3),
           "svg_s": round(t3 - t2, 3), "svg_bytes": len(svg.encode("utf-8")), "png_bytes": len(png),
           "description_chars": len(description), **gates}
    rec["passed"] = (rec["svg_bytes"] <= SVG_LIMIT and rec["png_bytes"] <= PNG_LIMIT.get(e.kind, PNG_LIMIT["default"])
                     and not gates["overlaps"]
                     and not gates["outside"] and (gates["smallest_pt"] is None
                                                   or gates["smallest_pt"] >= SMALLEST_PT_OF.get(e.kind, SMALLEST_PT))
                     and rec["description_chars"] > 0)
    return rec


def draw_animations(out_dir: Path, names: Optional[Iterable[str]] = None) -> dict[str, Any]:
    out = {}
    for name in (list(STRIPS) if names is None else list(names)):
        t0 = time.perf_counter()
        html = viz.animate(name=name).to_html()
        (out_dir / f"anim_{name}.html").write_text(html, encoding="utf-8")
        out[name] = {"html_bytes": len(html.encode("utf-8")), "s": round(time.perf_counter() - t0, 2)}
    return out


def images(out_dir: Path, entries: Optional[list[Entry]] = None, report: Optional[Path] = QUALITY,
           progress: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
    """Draw every entry (or ``entries``) into ``out_dir``, with the animations' players, and write the quality report
    to ``report`` (``None``: not written). Returns the report."""
    from ultrafastq import __version__
    from ultrafastq.viz import testing as T
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = all_entries() if entries is None else entries
    figures = {}
    for e in entries:
        if progress:
            progress(e.name)
        figures[e.name] = draw_entry(e, out_dir)
    animations = draw_animations(out_dir, [e.ref for e in entries if e.kind == "strip"])
    sizes = [r["svg_bytes"] for r in figures.values()]
    pngs = [r["png_bytes"] for r in figures.values()]
    small = [r["smallest_pt"] for r in figures.values() if r["smallest_pt"] is not None]
    summary = {"figures": len(figures), "animations": len(animations),
               "svg_max_kb": round(max(sizes) / 1000, 1) if sizes else None,
               "svg_total_mb": round(sum(sizes) / 1e6, 2), "png_max_kb": round(max(pngs) / 1000, 1) if pngs else None,
               "smallest_pt": min(small) if small else None,
               "overlaps": sum(len(r["overlaps"]) for r in figures.values()),
               "outside": sum(len(r["outside"]) for r in figures.values()),
               "undescribed": sum(1 for r in figures.values() if not r["description_chars"]),
               "failed": sorted(n for n, r in figures.items() if not r["passed"]),
               "passed": all(r["passed"] for r in figures.values())}
    env = T.baseline_environment()
    rep = {"release": __version__, "environment": {**env, "python": sys.version.split()[0]}, "summary": summary,
           "figures": figures, "animations": animations}
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return rep


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when a committed page or the notebooks' index is stale")
    ap.add_argument("--quick", action="store_true", help="with --check: the slow entries keep their committed text")
    ap.add_argument("--images", metavar="DIR", help="draw every entry into DIR and write the quality report")
    ap.add_argument("--report", metavar="FILE", help="with --images: write the report here (default: "
                                                       "docs/data/visual_quality.json)")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="these entries' text and images (for review)")
    ap.add_argument("--out", metavar="DIR", default=str(ROOT / "gallery_review"), help="with --only: where to write")
    a = ap.parse_args(argv)

    def say(name: str) -> None:
        print(f"  {name}", file=sys.stderr, flush=True)

    if a.only:
        wanted = set(a.only)
        entries = [e for e in all_entries() if e.name in wanted or e.ref in wanted or e.title in wanted]
        if not entries:
            print(f"no entry named {', '.join(sorted(wanted))}", file=sys.stderr)
            return 1
        out = Path(a.out)
        rep = images(out, entries, report=out / "quality.json")
        descriptions = {e.name: describe(e) for e in entries}
        notebooks, index = notebook_paths(), drawn_in_index()
        text = "\n".join(entry_text(e, descriptions[e.name], notebooks, index) for e in entries)
        (out / "entries.md").write_text(text, encoding="utf-8")
        print(f"{len(entries)} entries written to {out} (passed: {rep['summary']['passed']})")
        return 0 if rep["summary"]["passed"] else 1
    if a.images:
        rep = images(Path(a.images), report=Path(a.report) if a.report else QUALITY, progress=say)
        s = rep["summary"]
        print(f"{s['figures']} figures and {s['animations']} animations drawn into {a.images}: largest SVG "
              f"{s['svg_max_kb']} kB, largest PNG {s['png_max_kb']} kB, smallest type {s['smallest_pt']} pt, "
              f"{s['overlaps']} overlaps, {s['outside']} outside; failed: {', '.join(s['failed']) or 'none'}")
        return 0 if s["passed"] else 1
    pages, module, entries, _ = build(quick=a.quick and a.check, progress=None if a.check else say)
    if a.check:
        bad = stale(pages, module)
        if bad:
            print("stale (python tools/build_gallery.py rewrites them):\n  " + "\n  ".join(bad))
            return 1
        print(f"the gallery is current: {len(entries)} entries on {len(pages)} pages")
        return 0
    write(pages, module)
    print(f"wrote {len(pages)} pages ({len(entries)} entries) and {DRAWN_IN.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
