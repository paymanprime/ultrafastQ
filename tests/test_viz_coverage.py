"""The coverage map of the visual layer: the 170 classes of layers 1-3 (the 18 drawn by result views among them) and
the 37 layer-0 classes the tutorials construct, and the layering of viz (it imports
no namespace of the library when it loads, and never imports scenario)."""

import ast
import importlib
import subprocess
import sys
from collections import Counter
from pathlib import Path

from ultrafastq import viz
from ultrafastq.api_stability import LAYERS
from ultrafastq.viz.adapters import NotDrawable, registry
from ultrafastq.viz.adapters.coverage import DECISIONS, STATED, exported_classes

ROOT = Path(__file__).resolve().parents[1]
VIZ = Path(importlib.import_module("ultrafastq.viz").__path__[0])


def _exported_now():
    """The exported classes of layers 1-3, computed here independently of the map."""
    out = {}
    for layer in (1, 2, 3):
        for ns in LAYERS[layer]:
            if ns == "viz":
                continue
            mod = importlib.import_module(f"ultrafastq.{ns}")
            names = getattr(mod, "__all__", None) or [n for n in dir(mod) if not n.startswith("_")]
            for n in names:
                obj = getattr(mod, n, None)
                if isinstance(obj, type) and str(obj.__module__).startswith("ultrafastq"):
                    out.setdefault(f"{obj.__module__}.{obj.__qualname__}", []).append(f"{ns}.{n}")
    return out


def test_every_class_of_layers_1_to_3_has_a_decision():
    from ultrafastq.viz.adapters.layer0 import LAYER0
    cov = viz.coverage()
    exported = _exported_now()
    assert not set(exported) & set(LAYER0)
    assert {d.path for d in cov.values()} == set(exported) | set(LAYER0)
    undecided = [d.name for d in cov.values() if d.decision not in DECISIONS]
    assert undecided == [], f"classes with no decision (give them an adapter or a stated decision): {undecided}"
    counts = Counter(d.decision for d in cov.values() if d.path in exported)
    # the counts of the coverage map, the 37 classes drawn by their mechanism views, the
    # two classes qedhhg.MultimodeQEDChain and propagation.MaxwellBlochMedium (drawn by their cards, their views being
    # element views), the 18 classes drawn by result views, and six further classes (four cards: povm.ElectronSpectrometer, atto_interferometry.BalancedDetector, qedhhg.CylindricalAtom,
    # sources.CollectiveSource; two printed: qedhhg.CylindricalGrid on CylindricalAtom's card,
    # ensembles.GammaIntensityLaw on the BSV driver's)
    assert counts == {"adapter": 93, "view": 37, "fallback": 3, "result": 18, "printed": 9, "not_drawn": 10}
    assert len(exported) == 170
    # layer 0: 7 pulses, 12 engines and 4 states drawn, 12 printed on their engines' cards, and 2 tools not drawn
    counts0 = Counter(d.decision for d in cov.values() if d.path in LAYER0)
    assert counts0 == {"adapter": 23, "printed": 12, "not_drawn": 2}
    assert len(cov) == 207


def test_every_spec_and_adapter_names_a_class_that_exists():
    for key, entry in registry().items():
        module, _, qual = key.rpartition(".")
        cls = getattr(importlib.import_module(module), qual)
        assert f"{cls.__module__}.{cls.__qualname__}" == key
        assert entry.family, key
        if entry.spec is not None:
            assert entry.spec.cls == key, key
    exported = {n for names in exported_classes().values() for n in names}
    assert set(STATED) <= exported, sorted(set(STATED) - exported)


def test_every_decision_other_than_adapter_gives_its_reason():
    for d in viz.coverage().values():
        assert d.detail and len(d.detail) > 3, d
        if d.decision == "adapter":
            assert d.path in registry()
        elif d.decision == "fallback":
            assert d.detail.endswith("Protocol")
        elif d.decision == "view":
            from ultrafastq.viz.mechanisms.registry import CATALOGUE, CLASS_VIEWS
            assert d.detail in CATALOGUE and CLASS_VIEWS[d.name] == d.detail, d
        elif d.decision == "result":
            from ultrafastq.viz.result_views import RESULT_VIEWS
            assert d.detail in RESULT_VIEWS and d.name in RESULT_VIEWS[d.detail].applies_to, d
        elif d.decision == "printed":
            holders = [w for w in d.detail.replace(",", " ").replace("(", " ").replace(")", " ").split()
                       if w[:1].isupper()]
            assert holders, d                       # names the card that prints it


def test_printed_and_not_drawn_classes_say_why():
    from ultrafastq.viz.adapters import _not_drawable_message
    cov = viz.coverage()
    by_decision = {}
    for d in cov.values():
        by_decision.setdefault(d.decision, d)
    for decision in ("printed", "not_drawn"):
        d = by_decision[decision]
        module, _, qual = d.path.rpartition(".")
        cls = getattr(importlib.import_module(module), qual)
        msg = _not_drawable_message(cls.__new__(cls))
        word = {"printed": "printed on the card", "not_drawn": "not drawn"}
        assert word[decision] in msg or d.detail in msg, (decision, msg)


def test_a_view_class_draws_its_view():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    st = MultimodeGaussianState(np.zeros(2), np.eye(2) * 0.5)                  # the vacuum (mean, covariance)
    ax = viz.draw(st)
    try:
        assert ax.figure.viz_record["view"] == "phase_space"
    finally:
        plt.close("all")
    assert NotDrawable is not None


def test_visual_language_page_lists_the_coverage():
    text = (ROOT / "docs" / "visual_language.md").read_text(encoding="utf-8")
    for d in viz.coverage().values():
        assert f"`{d.name}`" in text, d.name
    for word in ("adapter", "view", "result", "fallback", "printed", "not drawn"):
        assert word in text


def test_import_viz_imports_no_library_namespace():
    """In a subprocess, the package's own __init__ (which imports every namespace) is skipped: what viz imports when
    it loads is what is left in sys.modules."""
    code = ("import sys, types, importlib.util; sys.modules['qutip'] = None; "
            "spec = importlib.util.find_spec('ultrafastq'); pkg = types.ModuleType('ultrafastq'); "
            "pkg.__path__ = list(spec.submodule_search_locations); pkg.__spec__ = spec; pkg.__file__ = spec.origin; "
            "sys.modules['ultrafastq'] = pkg; import ultrafastq.viz; "
            "print(sorted(n for n in sys.modules if n.startswith('ultrafastq.') and not n.startswith('ultrafastq.viz')"
            ")); print(len(ultrafastq.viz.adapters.registry()), 'matplotlib' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    lines = out.stdout.strip().splitlines()
    assert lines and lines[0] == "[]", (out.stdout[-2000:], out.stderr[-2000:])
    n, mpl = lines[1].split()
    assert int(n) >= 91 and mpl == "False"          # the registry is complete without importing a namespace


def _imports(path: Path):
    """Every import of a file (module and function level), as absolute module names."""
    pkg_parts = ["ultrafastq"] + list(path.relative_to(VIZ.parent).with_suffix("").parts[:-1])
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg_parts[: len(pkg_parts) - node.level + 1]
                yield ".".join(base + ([node.module] if node.module else []))
            else:
                yield node.module or ""
        elif isinstance(node, ast.Import):
            for a in node.names:
                yield a.name


def test_viz_never_imports_scenario():
    files = sorted(VIZ.rglob("*.py"))
    assert len(files) >= 20
    for f in files:
        for mod in _imports(f):
            assert not (mod == "ultrafastq.scenario" or mod.startswith("ultrafastq.scenario.")), (f.name, mod)
    from ultrafastq.api_stability import import_graph
    g = import_graph("all")
    edges = {tuple(e) for e in g.get("edges", [])} if isinstance(g, dict) else set()
    assert ("viz", "scenario") not in edges
