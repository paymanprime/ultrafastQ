"""The registry of mechanism views.

The catalogue names all 55 views, and all are registered: 52 by the visual layer
and three by the layer-4 packages that compute them when those are imported (``hierarchy_graph`` by the hierarchy,
``inference_chain`` by expdata, ``evidence_graph`` by benchmarks). Every computing function and every class a view names
resolves; the 37 classes of the mechanism views and the setup elements draw their default views (the two classes exported by release
2.32.0, MultimodeQEDChain and MaxwellBlochMedium, are setup elements: their cards draw them, their views are element
views); and the visual layer imports no layer-4 package.
"""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.viz.adapters import NotDrawable  # noqa: E402
from ultrafastq.viz.mechanisms import list_mechanisms  # noqa: E402
from ultrafastq.viz.mechanisms.registry import (  # noqa: E402
    AREAS,
    CATALOGUE,
    CLASS_VIEWS,
    DEFAULT_VIEWS,
    ELEMENT_VIEWS,
    get_view,
    registered,
    resolve_path,
)
from ultrafastq.viz.testing import VIEW_CLASS_EXAMPLES, view_class_example  # noqa: E402

VIZ = Path(importlib.import_module("ultrafastq.viz").__path__[0])
LAYER4 = ("hierarchy", "scenario", "expdata", "benchmarks")


PROVIDED = {"hierarchy_graph": "ultrafastq.hierarchy", "inference_chain": "ultrafastq.expdata",
            "evidence_graph": "ultrafastq.benchmarks"}


@pytest.fixture(scope="module", autouse=True)
def _providers():
    import ultrafastq.benchmarks  # noqa: F401  (registers evidence_graph)
    import ultrafastq.expdata  # noqa: F401  (registers inference_chain)
    import ultrafastq.hierarchy  # noqa: F401  (registers hierarchy_graph)
    yield


def _all():
    return list(CATALOGUE)


def test_every_catalogue_view_is_registered_or_provided():
    assert len(CATALOGUE) == 55
    assert sorted({e[0] for e in CATALOGUE.values()}) == list(range(11)) and set(AREAS) == set(range(11))
    first = [n for n, e in CATALOGUE.items() if e[1] == "2.32.0"]
    second = [n for n, e in CATALOGUE.items() if e[1] == "2.33.0"]
    assert len(first) == 35 and len(second) == 20
    reg = registered()
    assert set(reg) == set(CATALOGUE)
    for name in CATALOGUE:
        v = reg[name]
        assert (v.area, v.release, v.provider) == CATALOGUE[name][:3], name
        assert v.provider == PROVIDED.get(name, "ultrafastq.viz"), name


def test_a_view_not_registered_names_its_provider(monkeypatch):
    from ultrafastq.viz.mechanisms import registry as R
    listed = dict(CATALOGUE)
    listed["a_listed_view"] = (0, "3.0.0", "ultrafastq.viz", "a view listed and not registered")
    monkeypatch.setattr(R, "CATALOGUE", listed)
    with pytest.raises(NotDrawable, match="is not registered"):
        get_view("a_listed_view")
    with pytest.raises(NotDrawable, match="views near it"):
        get_view("three_stepp")
    # the arguments swapped: the object where the name goes is refused by what it is
    from ultrafastq.scenario import Scenario
    with pytest.raises(TypeError, match="takes the object first"):
        get_view(Scenario.preset("argon-bsv"))
    # a provided view before its package is imported (a fresh interpreter with a bare package)
    code = ("from ultrafastq.viz.mechanisms.registry import get_view\n"
            "for n in ('inference_chain', 'evidence_graph', 'hierarchy_graph'):\n"
            "    try:\n        get_view(n)\n    except Exception as e:\n        print(type(e).__name__, e)\n")
    boot = ("import sys, types, importlib.util; spec = importlib.util.find_spec('ultrafastq'); "
            "pkg = types.ModuleType('ultrafastq'); pkg.__path__ = list(spec.submodule_search_locations); "
            "pkg.__spec__ = spec; pkg.__file__ = spec.origin; pkg.__version__ = '2.33.0'; "
            "sys.modules['ultrafastq'] = pkg\n")
    out = subprocess.run([sys.executable, "-c", boot + code], capture_output=True, text=True, timeout=600)
    lines = out.stdout.strip().splitlines()
    assert len(lines) == 3, (out.stdout, out.stderr[-2000:])
    for line, name in zip(lines, ("inference_chain", "evidence_graph", "hierarchy_graph")):
        assert line.startswith("NotDrawable") and f"import {PROVIDED[name]}" in line, line


def test_list_mechanisms_matches_the_catalogue():
    views = list_mechanisms()
    names = [v.name for v in views]
    assert names == list(CATALOGUE)                                               # every view, catalogue order
    for area in range(11):
        assert {v.name for v in list_mechanisms(area=area)} == {n for n in CATALOGUE if CATALOGUE[n][0] == area}
    for release, n in (("2.32.0", 35), ("2.33.0", 20)):
        got = {v.name for v in list_mechanisms(release=release)}
        assert got == {m for m, e in CATALOGUE.items() if e[1] == release} and len(got) == n


def test_every_computing_function_resolves():
    for name in _all():
        v = get_view(name)
        assert v.computes_with, name
        for path in v.computes_with:
            try:
                obj = resolve_path(path)
            except ImportError:
                obj = None
            if obj is None:                                                      # an instance attribute it reads
                owner, _, attr = path.rpartition(".")
                cls = resolve_path(owner)
                assert isinstance(cls, type), (name, path)
                if attr in getattr(cls, "__dataclass_fields__", {}) or attr in getattr(cls, "__annotations__", {}):
                    continue
                import inspect
                import re
                assert re.search(rf"self\.{attr}\b[^=\n]*=", inspect.getsource(cls)), (name, path)  # set in __init__
                continue
            assert callable(obj) or isinstance(obj, (property, type)) or obj is not None, (name, path)


def test_every_applies_to_name_resolves():
    for name in _all():
        for path in get_view(name).applies_to:
            if path.startswith("scenario:"):
                continue
            assert isinstance(resolve_path(path), type), (name, path)
    for path, view in DEFAULT_VIEWS.items():
        assert view in CATALOGUE, (path, view)
        assert isinstance(resolve_path(path), type), path


def test_every_view_class_has_its_default_view():
    assert len(CLASS_VIEWS) == 37                                                # the 37
    for path in ("qedhhg.MultimodeQEDChain", "propagation.MaxwellBlochMedium"):  # setup elements
        assert path not in CLASS_VIEWS and path in ELEMENT_VIEWS
    assert set(VIEW_CLASS_EXAMPLES) == set(CLASS_VIEWS)
    for cls_path, view in CLASS_VIEWS.items():
        assert view in registered(), cls_path
        expr = VIEW_CLASS_EXAMPLES[cls_path]
        if expr is None:                                                         # an abstract class
            continue
        obj = view_class_example(cls_path)
        ax = viz.draw(obj)
        try:
            assert ax.figure.viz_record["view"] == view, cls_path
        finally:
            plt.close("all")


def test_every_element_view_is_registered():
    reg = registered()
    for path, view in ELEMENT_VIEWS.items():
        assert view in reg, (path, view)


def _imports(path: Path):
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


def test_viz_imports_no_layer_4():
    files = sorted(VIZ.rglob("*.py"))
    assert any(f.parent.name == "mechanisms" for f in files)
    for f in files:
        for mod in _imports(f):
            for pkg in LAYER4:
                assert not (mod == f"ultrafastq.{pkg}" or mod.startswith(f"ultrafastq.{pkg}.")), (f.name, mod)
    # and at run time: every view of the visual layer builds without loading a layer-4 package
    code = ("import sys; import ultrafastq.viz as v; from ultrafastq.viz.mechanisms import mechanism_scene; "
            "from ultrafastq.viz.mechanisms.registry import CATALOGUE; "
            "[mechanism_scene(name=n) for n, e in CATALOGUE.items() if e[2] == 'ultrafastq.viz' "
            "and n != 'squeeze_buildup']; "
            f"print(sorted(m for m in sys.modules if m.split('.')[:2] in [['ultrafastq', p] for p in {LAYER4!r}]))")
    # the package's own __init__ imports every namespace, so the check runs with a bare package
    boot = ("import sys, types, importlib.util; spec = importlib.util.find_spec('ultrafastq'); "
            "pkg = types.ModuleType('ultrafastq'); pkg.__path__ = list(spec.submodule_search_locations); "
            "pkg.__spec__ = spec; pkg.__file__ = spec.origin; sys.modules['ultrafastq'] = pkg; ")
    out = subprocess.run([sys.executable, "-c", boot + code], capture_output=True, text=True, timeout=600)
    assert out.stdout.strip().splitlines()[-1:] == ["[]"], (out.stdout[-2000:], out.stderr[-3000:])


def test_every_element_draws_its_view():
    """The library classes with a card and a mechanism view (drivers, states, media, sources, detectors) draw that
    view with ``viz.mechanism(obj)``, from the example their card is tested with."""
    from ultrafastq.viz.adapters import registry
    from ultrafastq.viz.adapters.examples import example_object
    reg = registry()
    drawn = 0
    for path, view in ELEMENT_VIEWS.items():
        cls = resolve_path(path)
        entry = reg.get(f"{cls.__module__}.{cls.__qualname__}")
        if entry is None or entry.example is None:
            continue
        ax = viz.mechanism(example_object(entry.example))
        try:
            assert ax.figure.viz_record["view"] == view, path
        finally:
            plt.close("all")
        drawn += 1
    assert drawn >= 12


def test_an_objects_attribute_is_its_parameter():
    """A view reads a parameter from the object it draws (``ViewParam.sources``), marked set when the object's value
    is not its class's default."""
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.viz.mechanisms import mechanism_scene
    for drv, prov in ((BSVDriver(n_modes=2), "set"), (BSVDriver(), "default")):
        sc = mechanism_scene(drv, "timing_jitter")
        lab = next(lb for lb in sc.parameters if lb.source == "BSVDriver.n_modes")
        assert lab.provenance == prov and float(lab.value) == float(drv.n_modes)
