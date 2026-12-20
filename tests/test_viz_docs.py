"""Its documentation and its release engineering.

The gallery is current and lists every registered entry, each entry's code runs and builds its scene, and the quality
report of its images covers every entry and passed its gates; the visual guide runs; the README leads with the
explain figure; the plugin template draws its own card and the plugin catalogue says which plugins draw; the
companion's visual examples run, the Supplemental Material's figure is drawn by ``viz.explain`` and its worked
examples print what it prints; every baseline
matches its record; the test and validation locks carry matplotlib; and the tests import matplotlib only behind a
guard, so that the suite collects without the viz extra.
"""

import ast
import importlib
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ultrafastq import __version__, viz  # noqa: E402
from ultrafastq.viz import testing as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
G = importlib.import_module("build_gallery")


@pytest.fixture(scope="module")
def gallery():
    """The gallery built fresh: its pages, the notebooks' index, its entries and their descriptions (the slow entries'
    descriptions kept from the committed pages: ``build_gallery.py --check`` builds them in the docs job and the
    release)."""
    pages, module, entries, descriptions = G.build(quick=True)
    plt.close("all")
    return {"pages": pages, "module": module, "entries": entries, "descriptions": descriptions}


def test_the_gallery_is_current(gallery):
    assert G.stale(gallery["pages"], gallery["module"]) == []


def test_the_gallery_lists_every_registered_entry(gallery):
    import ultrafastq.benchmarks  # noqa: F401  (registers evidence_graph)
    import ultrafastq.expdata  # noqa: F401  (registers inference_chain and two result views)
    import ultrafastq.hierarchy  # noqa: F401  (registers hierarchy_graph)
    from ultrafastq.viz.adapters import registry
    from ultrafastq.viz.glyphs import FAMILIES
    from ultrafastq.viz.plot_examples import PLOT_EXAMPLE_CODE
    from ultrafastq.viz.schematic_setups import NAMES
    entries = {e.name: e for e in gallery["entries"]}
    # glyphs: a sheet a family, the five sheets every glyph
    assert {f"glyphs_{f}" for f in FAMILIES} <= set(entries)
    assert sum(len(viz.list_glyphs(f)) for f in FAMILIES) == len(viz.list_glyphs())
    # cards: every library class with an adapter, and every class the coverage map draws by its adapter
    library = {k for k, e in registry().items() if k.startswith("ultrafastq.") and not k.startswith("ultrafastq.viz.")}
    cards = {e.ref for e in entries.values() if e.kind == "card"}
    assert cards == library
    drawn = {d.path for d in viz.coverage().values() if d.decision == "adapter"}
    assert drawn <= library, sorted(drawn - library)
    # list_setups(): every entry of the library, with the same code
    for s in viz.list_setups():
        if not s.release:                                    # a plugin's card: not the library's gallery
            continue
        hits = [e for e in entries.values() if e.code == s.example]
        assert hits, (s.kind, s.name)
    # views, result views, animations, presets, plots, schematic names
    views = viz.list_mechanisms()
    assert len(views) == 55 and {f"mech_{v.name}" for v in views} <= set(entries)
    results = viz.list_result_views()
    assert len(results) == 34 and {f"res_{v.name}" for v in results} <= set(entries)
    assert {f"anim_{a.name}" for a in viz.list_animations()} <= set(entries) and len(viz.list_animations()) == 3
    from ultrafastq.scenario import list_presets
    from ultrafastq.viz.catalogue import PRESETS
    assert set(PRESETS) == {p["name"] for p in list_presets()}, "the static table of presets follows Scenario.preset"
    assert {f"explain_{p}" for p in PRESETS} | {f"preset_{p.replace('-', '_')}" for p in PRESETS} <= set(entries)
    assert {f"plot_{n}" for n in PLOT_EXAMPLE_CODE} <= set(entries) and len(PLOT_EXAMPLE_CODE) == 14
    assert {f"named_{n}" for n in NAMES} <= set(entries) and len(NAMES) == 14
    schematics_page = (G.PAGES / "schematics.md").read_text(encoding="utf-8")
    assert len(viz.SCHEMATICS) == 24 and all(f"| `{n}` |" in schematics_page for n in viz.SCHEMATICS)
    # every entry on a page, once, with its image and its code
    text = "\n".join(t for p, t in gallery["pages"].items() if p.parent == G.PAGES)
    for e in entries.values():
        assert text.count(f"({G._label(e.name)})=") == 1, e.name
        assert f"{G.IMAGES}/{e.name}.svg" in text and e.code in text, e.name


def test_every_gallery_example_builds_its_scene(gallery):
    """Each snippet ends with the call that draws, runs from the repository's root, and builds its scene (validated)
    or, for a figure drawn without one, its figure: its description is the figure's alt text."""
    from ultrafastq.viz.snippets import split_snippet
    for e in gallery["entries"]:
        split_snippet(e.code)                               # ends with a drawing call
        assert gallery["descriptions"][e.name].strip(), e.name
    kinds = {e.kind for e in gallery["entries"]}
    assert kinds == {"glyphs", "card", "source", "optics", "modelled", "setup", "preset", "mechanism", "result", "plot",
                     "explain", "strip", "small_multiple", "paper_figure"}


def test_every_stored_setup_record_names_its_elements():
    """The stored notebooks' setup figures record the classes they draw, and every modelled element's "As written in"
    notebook draws it."""
    from ultrafastq.viz.catalogue import MODELLED_CODE
    from ultrafastq.viz.drawn_in import DRAWN_IN
    setups, missing = 0, []
    for nb, path in G.notebook_paths().items():
        data = json.loads(path.read_text(encoding="utf-8"))
        for cell in data.get("cells", []):
            for o in cell.get("outputs", []) or []:
                for m in (o.get("metadata") or {}).values():
                    rec = m.get("ultrafastq", {}).get("viz") if isinstance(m, dict) else None
                    if isinstance(rec, dict) and rec.get("kind") == "setup":
                        setups += 1
                        if not rec.get("elements"):
                            missing.append((nb, rec.get("name")))
    # as many as the chapters' manifests list, each naming its elements
    listed = sum(len(re.findall(r'"setup:[^"]*"', f.read_text(encoding="utf-8")))
                 for f in (ROOT / "tutorials" / "_sources").glob("*/chapter.toml"))
    assert setups == listed > 90 and not missing, (setups, listed, missing[:10])
    entries = {e.name: e for e in viz.list_setups() if e.kind == "modelled"}
    for name, (nb, *_rest) in MODELLED_CODE.items():
        entry = entries[name]
        key = "modelled." + entry.target.replace("ultrafastq.", "", 1)
        assert nb in DRAWN_IN.get(key, ()), (name, nb)


def test_the_gallery_passes_the_layout_and_description_gates(gallery):
    """The quality report of the release (``build_gallery.py --images``, which the docs job reruns and fails on):
    every entry drawn and measured, no overlapping label, nothing outside a figure, no type under the theme's smallest
    size (a figure for print: the 6 pt of print), the SVG and PNG within their budgets, a description for each."""
    q = json.loads(G.QUALITY.read_text(encoding="utf-8"))
    assert q["release"] == __version__, "the report was written by this version"
    assert set(q["figures"]) == {e.name for e in gallery["entries"]}
    assert q["summary"]["passed"] and not q["summary"]["failed"]
    kind = {e.name: e.kind for e in gallery["entries"]}
    for name, r in q["figures"].items():
        assert r["passed"] and not r["overlaps"] and not r["outside"], name
        assert r["description_chars"] > 0 and r["svg_bytes"] <= G.SVG_LIMIT, name
        smallest = G.SMALLEST_PT_OF.get(kind[name], G.SMALLEST_PT)
        assert r["smallest_pt"] is None or r["smallest_pt"] >= smallest, name
    assert set(q["animations"]) == {a.name for a in viz.list_animations()}
    assert q["environment"]["matplotlib"] and q["environment"]["freetype"]


def _python_blocks(text):
    return re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)


@pytest.mark.filterwarnings("ignore:viz.notebook. no IPython session")     # the guide's notebook() block, run here
def test_the_visual_guide_runs():
    """Every Python block of docs/visual_guide.md, in order, in one namespace, and the viz blocks of GUIDE.md."""
    guide = (ROOT / "docs" / "visual_guide.md").read_text(encoding="utf-8")
    blocks = _python_blocks(guide)
    assert len(blocks) >= 12
    heads = re.findall(r"^## (\d+)\. ", guide, re.M)
    assert heads == [str(i) for i in range(1, 11)], "the guide's ten sections"
    ns = {"__name__": "__visual_guide__"}
    for i, b in enumerate(blocks):
        exec(compile(b, f"docs/visual_guide.md, block {i}", "exec"), ns)       # noqa: S102 - the guide's own code
        plt.close("all")
    root = (ROOT / "GUIDE.md").read_text(encoding="utf-8")
    viz_blocks = [b for b in _python_blocks(root) if "viz." in b]
    assert viz_blocks
    for i, b in enumerate(viz_blocks):
        exec(compile(b, f"GUIDE.md, viz block {i}", "exec"), {"__name__": "__guide__"})   # noqa: S102
        plt.close("all")


def test_the_readme_leads_with_the_explain_figure():
    from ultrafastq.scenario import Scenario
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    head = readme[:readme.index("## Contents")]
    m = re.search(r"\[?!\[(?P<alt>[^\]]+)\]\(docs/img/readme_explain\.png\)(?:\]\(docs/img/readme_explain\.png\))?"
                  r"\n\n`(?P<call>[^`]+)`", head)
    assert m, "the README's lead figure, with the call under it"
    assert m.group("call") == T.README_CALL
    scene = viz.explain_scene(Scenario.preset("argon-bsv"))
    assert m.group("alt") == scene.description, "its alt text is the figure's description"
    png = (ROOT / "docs" / "img" / "readme_explain.png").read_bytes()
    assert T.sha256(png) == T.baseline_record()["readme"]["readme_explain"]["sha256"]
    reason = T.pixel_comparison_skip_reason()
    if reason:
        pytest.skip(reason)
    try:
        new = T.readme_png()
    finally:
        plt.close("all")
    assert T.compare_png(png, new)["status"] in ("identical", "same image")


def test_the_plugin_template_draws(tmp_path):
    """A plugin written from the template registers its card: the values its object holds, marked against its
    constructor, its run-time methods listed, the roles of its beam, and who registered it."""
    from ultrafastq import plugins
    from ultrafastq.viz.adapters import _REGISTRY, registry, roles_of, scene_of
    plugins.new_plugin("ultrafastq-plateau-draws", tmp_path)
    sys.path.insert(0, str(tmp_path / "ultrafastq-plateau-draws" / "src"))
    key = "ultrafastq_plateau_draws.PlateauMedium"
    try:
        mod = importlib.import_module("ultrafastq_plateau_draws")
        assert mod.register()["card"] == key
        assert registry()[key].registered_by == "ultrafastq_plateau_draws"
        scene = scene_of(mod.PlateauMedium(Ip=0.6))
        marks = {lab.source.rpartition(".")[2]: lab.provenance for lab in scene.labels() if lab.role == "param"}
        assert marks["Ip"] == "set" and marks["fall"] == "default"
        text = " ".join(lab.text for lab in scene.labels())          # the card's notes are labels too
        assert "available at run time" in text
        assert "cutoff" in text and "response" in text
        roles = roles_of(mod.PlateauMedium())
        assert roles.takes == ("driver",) and roles.gives == ("driver", "harmonic")
        from ultrafastq.drivers import CoherentDriver
        ax = viz.draw(viz.setup(CoherentDriver(), mod.PlateauMedium()))
        assert "PlateauMedium" in ax.figure.viz_scene.elements[1].id or ax.figure.description
        test = (tmp_path / "ultrafastq-plateau-draws" / "tests" / "test_plugin.py").read_text()
        assert "def test_the_medium_draws_its_card" in test
        assert ".[test,viz]" in (tmp_path / "ultrafastq-plateau-draws" / ".github" / "workflows" / "ci.yml").read_text()
    finally:
        _REGISTRY.pop(key, None)
        plugins._REGISTRY.get("medium", {}).pop(key, None)
        plugins._REGISTRY.get("validator", {}).pop("ultrafastq_plateau_draws_cutoff", None)
        sys.path.remove(str(tmp_path / "ultrafastq-plateau-draws" / "src"))
        plt.close("all")


def test_the_plugin_catalogue_says_which_plugins_draw():
    cat = json.loads((ROOT / "docs" / "data" / "plugin_catalogue.json").read_text(encoding="utf-8"))
    draws = {c["name"]: c["draws"] for c in cat["contracts"]}
    assert draws["ultrafastq-plateau"]["how"] == "own card"
    for name in ("ultrafastq-positivep", "ultrafastq-tensornet"):
        assert draws[name]["how"] == "no" and draws[name]["reason"]
    md = (ROOT / "docs" / "plugins.md").read_text(encoding="utf-8")
    assert "| Draws |" in md and "own card" in md
    from ultrafastq.viz.adapters import drawing_of

    class Lamp:
        pass

    assert drawing_of(Lamp())["how"] == "no"
    from ultrafastq.media import GasJet
    assert drawing_of(GasJet())["how"] == "library card"


def test_the_companion_visual_examples_run():
    if not (ROOT / "paper" / "companion.tex").is_file():
        pytest.skip("the sources of the documents are not in this checkout")
    tex = (ROOT / "paper" / "companion.tex").read_text(encoding="utf-8")
    listings = re.findall(r"% viz-example\n\\begin\{lstlisting\}(?:\[[^\]]*\])?\n(.*?)\\end\{lstlisting\}", tex, re.S)
    assert len(listings) >= 3
    for i, code in enumerate(listings):
        exec(compile(code, f"companion viz-example {i}", "exec"), {"__name__": "__companion__"})   # noqa: S102
        plt.close("all")


def test_the_supplement_figure_is_drawn_by_explain_and_its_examples_print_what_it_prints(monkeypatch, capsys):
    """The Supplemental Material's two figures of the visual layer (its worked example of ``viz.explain``), its setup
    panel and its mechanism and observable (split to print at a legible size), are drawn by
    ``paper/make_fig_visual.py`` with ``viz.explain`` in the paper theme and recorded in the figure manifest; neither
    the main text nor the Supplemental Material names a companion document; and the worked examples of the
    Supplemental Material (the listings marked ``% sm-example``), run in order in one session from the root of the
    checkout, print the output printed after each (``% sm-output``)."""
    if not (ROOT / "paper" / "supplement.tex").is_file():
        pytest.skip("the sources of the documents are not in this checkout")
    figures = json.loads((ROOT / "paper" / "figures.json").read_text(encoding="utf-8"))["figures"]
    for name in ("figs/fig_visual_setup.pdf", "figs/fig_visual.pdf"):
        assert figures[name]["producer"] == "make_fig_visual.py", name
    sections = sorted((ROOT / "paper" / "sm").glob("*.tex"))
    supplement = "\n".join(f.read_text(encoding="utf-8") for f in [ROOT / "paper" / "supplement.tex", *sections])
    assert "\\label{sm:visual}" in supplement
    assert "fig_visual_setup" in supplement and "fig:sm_visual_setup" in supplement and "fig:sm_visual}" in supplement
    assert "viz.explain" in supplement
    for f in ("main.tex", "supplement.tex", *(f"sm/{p.name}" for p in sections)):
        assert "companion" not in (ROOT / "paper" / f).read_text(encoding="utf-8").lower(), f
    producer = (ROOT / "paper" / "make_fig_visual.py").read_text(encoding="utf-8")
    assert 'viz.explain(Scenario.preset("argon-bsv")' in producer and 'theme="paper"' in producer

    listing = r"\\begin\{lstlisting\}(?:\[[^\]]*\])?\n(.*?)\\end\{lstlisting\}"
    examples = re.findall(r"% sm-example\n" + listing + r"\s*% sm-output\n" + listing, supplement, re.S)
    assert len(examples) >= 7
    from ultrafastq import plugins
    from ultrafastq.viz import adapters
    registries = {k: dict(v) for k, v in plugins._REGISTRY.items()}
    cards = dict(adapters._REGISTRY)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "path", list(sys.path))
    ns = {"__name__": "__supplement__"}
    try:
        for i, (code, printed) in enumerate(examples):
            capsys.readouterr()
            exec(compile(code, f"supplement example {i + 1}", "exec"), ns)   # noqa: S102
            out = capsys.readouterr().out
            assert [ln.rstrip() for ln in out.strip("\n").splitlines()] == \
                   [ln.rstrip() for ln in printed.strip("\n").splitlines()], f"example {i + 1}"
            plt.close("all")
    finally:
        for k, v in registries.items():
            plugins._REGISTRY[k].clear()
            plugins._REGISTRY[k].update(v)
        adapters._REGISTRY.clear()
        adapters._REGISTRY.update(cards)
        for m in [m for m in sys.modules if m == "toy_medium" or m.startswith("toy_medium.")]:
            del sys.modules[m]


def test_every_baseline_matches_its_record():
    """Each stored baseline against its SHA-256 in BASELINES.json, with the release and the reason that wrote it, and
    the environment the baselines were drawn in."""
    rec = T.baseline_record()
    env = rec["environment"]
    assert env["matplotlib"] and env["freetype"]
    seen = set()
    for section, entries in rec.items():
        if section == "environment":
            continue
        for name, entry in entries.items():
            path = (ROOT / "docs" / "img" / f"{name}.png") if section == "readme" else T.BASELINE_DIR / f"{name}.png"
            assert T.sha256(path.read_bytes()) == entry["sha256"], (section, name)
            assert entry["release"] and entry["reason"], (section, name)
            seen.add(path.name)
    stored = {p.name for p in T.BASELINE_DIR.glob("*.png")}
    assert stored <= seen, sorted(stored - seen)


def test_the_locks_carry_matplotlib_for_the_full_tier():
    from ultrafastq.release import LOCKS
    for lock in ("test", "validation"):
        assert "viz" in LOCKS[lock][0], lock
        text = (ROOT / "requirements" / f"{lock}.txt").read_text(encoding="utf-8")
        assert re.search(r"^matplotlib==\d", text, re.M), lock


def _imports_matplotlib(node):
    if isinstance(node, ast.Import):
        return any(a.name.split(".")[0] == "matplotlib" for a in node.names)
    if isinstance(node, ast.ImportFrom):
        return node.level == 0 and (node.module or "").split(".")[0] == "matplotlib"
    return False


def _is_guard(node):
    call = getattr(node, "value", None)
    return (isinstance(node, (ast.Expr, ast.Assign)) and isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute) and call.func.attr == "importorskip" and bool(call.args)
            and isinstance(call.args[0], ast.Constant) and call.args[0].value == "matplotlib")


def unguarded_matplotlib_imports(path):
    """The lines of a test module that import matplotlib at module level before ``pytest.importorskip("matplotlib")``
    (a function's import runs when the test does, after its own guard or skip)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    guarded, out = False, []

    def walk(body):
        nonlocal guarded
        for node in body:
            if _is_guard(node):
                guarded = True
            elif _imports_matplotlib(node) and not guarded:
                out.append(node.lineno)
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                for part in ("body", "orelse", "finalbody"):
                    walk(getattr(node, part, None) or [])
                for h in getattr(node, "handlers", None) or []:
                    walk(h.body)

    walk(tree.body)
    return out


def test_tests_import_matplotlib_only_behind_a_guard():
    bad = {p.name: lines for p in sorted((ROOT / "tests").glob("*.py")) if (lines := unguarded_matplotlib_imports(p))}
    assert not bad, bad
