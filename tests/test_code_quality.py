"""Code quality and architecture — the import contracts and the architecture document generated from the layering, the
module-ownership table, the strict typing of the cores, the coverage floors, the licence headers, the optional
dependencies behind extras and import guards, the dead-code report, and the hooks of a commit."""
import ast
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from ultrafastq import api_stability as A

ROOT = Path(__file__).resolve().parents[1]

try:
    import tomllib
except ImportError:                                           # Python 3.10
    import tomli as tomllib

PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
#: What the package imports without an extra: its dependencies.
CORE = {"numpy", "scipy"}
#: Import names that differ from the names of their distributions.
DISTRIBUTION = {"yaml": "pyyaml", "PIL": "pillow", "IPython": "ipython"}
#: Imports of the repository's own extension packages (optional, outside the extras).
OWN_PLUGINS = {"ultrafastq_positivep", "ultrafastq_tensornet"}


def test_the_package_map_is_generated_from_the_package_docstrings():
    """docs/package_map.md is tools/gen_package_map.py's output: one row per namespace, from its docstring and its
    ``__all__``."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_package_map", ROOT / "tools" / "gen_package_map.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    table = mod.rows()
    assert {name for name, _, _ in table} == set(A.namespace_sizes())
    assert (ROOT / "docs" / "package_map.md").read_text(encoding="utf-8") == mod.render(table), \
        "docs/package_map.md is out of date: run python tools/gen_package_map.py"


def test_the_import_contracts_and_the_architecture_document_are_generated_from_the_layering():
    assert (ROOT / ".importlinter").read_text() == A.importlinter_config(), "regenerate: python tools/gen_architecture.py"
    r = subprocess.run([sys.executable, "tools/gen_architecture.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    cfg = A.importlinter_config()
    assert cfg.count("type = forbidden") == len(A.LAYERS)              # one contract per layer below the top, and the sinks
    for (a, b), (lvl, _) in A.UPWARD_EDGES.items():
        assert f"ultrafastq.{a} -> ultrafastq.{b}" in cfg


def test_the_ownership_table_covers_every_namespace():
    text = (ROOT / "docs" / "architecture.md").read_text()
    sizes = A.namespace_sizes()
    rows = re.findall(r"^\| `(\w+)` \| ", text, re.M)
    assert set(sizes) <= set(rows) and sizes["conventions"]["modules"] == 1
    assert "## Registered upward edges" in text and all(f"`{a}`" in text for a, _ in A.UPWARD_EDGES)


def test_the_strict_namespaces_are_typed_strictly():
    strict = PYPROJECT["tool"]["ultrafastq"]["typing"]["strict"]
    assert {"conventions", "units", "results", "uq", "citation"} <= set(strict)
    over = [o for o in PYPROJECT["tool"]["mypy"].get("overrides", []) if o.get("disallow_untyped_defs")]
    assert over and set(over[0]["module"]) >= {f"ultrafastq.{n.replace('/', '.')}" for n in strict}   # "benchmarks/claims": a module
    pytest.importorskip("mypy")
    r = subprocess.run([sys.executable, "tools/typing_gate.py"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]


def test_the_coverage_floors_hold_for_the_measured_release():
    floors = PYPROJECT["tool"]["ultrafastq"]["coverage"]
    measured = json.loads((ROOT / "docs" / "data" / "coverage.json").read_text())
    mod = runpy.run_path(str(ROOT / "tools" / "coverage_report.py"))
    assert mod["check"]({"overall": measured["overall"], "namespaces": measured["namespaces"]}) == []
    assert floors["overall"] <= measured["overall"] and set(floors["namespaces"]) >= {"conventions", "results", "uq"}


def test_every_source_of_the_package_carries_the_licence_header():
    mod = runpy.run_path(str(ROOT / "tools" / "license_headers.py"))
    missing = [p for p in mod["files"]([]) if not mod["has_header"](p.read_text(encoding="utf-8"))]
    assert missing == [], missing[:5]
    assert PYPROJECT["project"]["license"] == "MIT" and mod["HEADER"].endswith("MIT")


def _imports():
    """(file, top-level package, guarded or inside a function) for every absolute import of the package."""
    std = set(sys.stdlib_module_names) | {"__future__"}
    out = []
    for f in sorted((ROOT / "src" / "ultrafastq").rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        parents = {ch: node for node in ast.walk(tree) for ch in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for n in names:
                top = n.split(".")[0]
                if top in std or top == "ultrafastq":
                    continue
                child, p, safe = node, parents.get(node), False
                while p is not None and not safe:
                    if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        safe = True
                    elif isinstance(p, ast.If) and ast.unparse(p.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
                        safe = child in p.body          # for annotations only: never runs
                    elif isinstance(p, ast.Try):
                        types = [h.type for h in p.handlers]
                        flat = [e for t in types for e in (t.elts if isinstance(t, ast.Tuple) else [t])]
                        safe = None in types or any(getattr(e, "id", "") in ("ImportError", "ModuleNotFoundError", "Exception")
                                                    for e in flat)
                    child, p = p, parents.get(p)
                out.append((f.relative_to(ROOT).as_posix(), top, safe))
    return out


def test_every_optional_dependency_is_behind_an_extra_and_an_import_guard():
    extras = PYPROJECT["project"]["optional-dependencies"]
    provided = {re.split(r"[<>=!~;\[ ]", req, maxsplit=1)[0].lower() for reqs in extras.values() for req in reqs}
    provided |= {re.split(r"[<>=!~;\[ ]", req, maxsplit=1)[0].lower() for req in PYPROJECT["project"]["dependencies"]}
    imports = _imports()
    unguarded = sorted({(f, top) for f, top, safe in imports if top not in CORE and not safe})
    assert unguarded == [], unguarded
    tops = {top for _, top, _ in imports} - CORE - OWN_PLUGINS
    missing = sorted(t for t in tops if DISTRIBUTION.get(t, t).lower() not in provided)
    assert missing == [], f"optional packages that no extra provides: {missing}"
    assert {"numpy", "scipy"} == {re.split(r"[<>=!~;\[ ]", r, maxsplit=1)[0] for r in PYPROJECT["project"]["dependencies"]
                                  if "python_version" not in r}


def test_the_dead_code_report_is_published_for_the_release():
    from ultrafastq import __version__
    d = json.loads((ROOT / "docs" / "data" / "dead_code.json").read_text())
    text = (ROOT / "docs" / "dead_code.md").read_text()
    assert d["version"] == __version__ and d["candidates"] == d["public"] + d["internal"]
    assert f"{d['candidates']} candidates" in text


def test_the_hooks_of_a_commit():
    import yaml
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    ids = {h["id"] for r in cfg["repos"] for h in r["hooks"]}
    assert {"ruff", "check-added-large-files", "licence-headers", "notebooks", "import-contracts", "typing"} <= ids
    nb = runpy.run_path(str(ROOT / "tools" / "strip_notebooks.py"))["strip"]
    out = nb({"cells": [{"metadata": {"execution": {"t": 1}, "tags": ["x"]}, "outputs": [1]}],
              "metadata": {"widgets": {}, "language_info": {"name": "python", "version": "3.12.1"}}})
    assert out["cells"][0] == {"metadata": {"tags": ["x"]}, "outputs": [1]} and out["metadata"] == {"language_info": {"name": "python"}}
