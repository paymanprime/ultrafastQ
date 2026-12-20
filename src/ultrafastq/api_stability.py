# SPDX-License-Identifier: MIT
"""API stability tiers, deprecation policy, public-API snapshot, and the
architecture (import graph, layering, registered upward edges).

*Stability tiers.* Every top-level namespace is classified as ``core``
(covered by the semantic-versioning guarantee: no removal or signature
change of a public symbol without a major version and a prior
deprecation period of at least two minor versions) or ``experimental``
(may change in minor versions; changes are listed in the changelog).
:func:`stability` returns the tier of a namespace or dotted symbol.

*Deprecation.* :func:`deprecated` marks a callable: it emits a
``DeprecationWarning`` naming the version of deprecation, the earliest
removal version and the replacement, and records the entry in
:data:`DEPRECATIONS` so that the documentation and the snapshot test can
list it.

*Snapshot.* :func:`public_api_snapshot` enumerates every public symbol of
the top-level namespaces.  The test suite compares it with the committed
``tests/api_snapshot.json``: a symbol may disappear from a ``core``
namespace only if it appears in :data:`REMOVED` with the major version
that removed it, and any new symbol must be added to the snapshot on
purpose (``python -m ultrafastq.api_stability --update``).
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import warnings
from pathlib import Path as _Path
from typing import Callable, Dict, List, Optional, Tuple

CORE = {"states", "gaussian_multimode", "nongaussian", "semiclassical", "drivers", "media", "experiment", "propagation",
        "quantum_streaking", "measure", "expdata", "benchmarks", "casestudies", "provenance", "utils", "viz"}
# the promotion rule (DEPRECATION_POLICY.md): a namespace enters the core tier one minor version after its introduction
# at the earliest; each candidate with the earliest version of its promotion
PROMOTION_CANDIDATES = {"results": "1.58.0", "serialization": "1.58.0", "recipes": "1.58.0", "units": "1.58.0"}
EXPERIMENTAL = {"tdse3d", "manybody", "analysis", "applications", "atto_interferometry", "bsv_source", "chiral_qhhg", "dynamics", "expdesign",
                "hhg_click_statistics", "kerr_bsv", "optimize", "photonic_time_crystal", "qed", "qhhg", "qshhg_sidebands",
                "qutip_bridge", "resonant_hhg_entangler", "structured_light", "su11_interferometer", "theory", "xray_qo",
                "interop", "parallel", "plugins", "api_stability", "results", "serialization", "recipes", "units",
                "conventions", "modes", "channels", "povm", "observables", "numerics", "capability", "correlations",
                "ensembles", "hybrid", "open_systems", "symmetry", "atom_optics", "parallel_distributed", "router", "sources", "strong_field", "qedhhg",
                "uq", "qo_core", "phasespace", "hierarchy", "solids", "scenario", "questions", "release", "cli", "paper", "determinism", "reproduce", "workflows", "citation",
                "data", "fields", "tensornet"}
DEPRECATIONS: Dict[str, dict] = {}
REMOVED: Dict[str, str] = {}          # "namespace.symbol" -> major version that removed it


def stability(name: str) -> str:
    ns = name.split(".")[0]
    if ns in CORE:
        return "core"
    if ns in EXPERIMENTAL:
        return "experimental"
    raise KeyError(f"unknown namespace {ns!r}")


def deprecated(since: str, removal: str, alternative: Optional[str] = None) -> Callable:
    def wrap(fn):
        key = f"{fn.__module__}.{fn.__qualname__}"
        DEPRECATIONS[key] = {"since": since, "removal": removal, "alternative": alternative}

        @functools.wraps(fn)
        def inner(*a, **k):
            msg = f"{key} is deprecated since {since} and will be removed in {removal}"
            if alternative:
                msg += f"; use {alternative}"
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            return fn(*a, **k)
        inner.__deprecated__ = DEPRECATIONS[key]
        return inner
    return wrap


def public_api_snapshot() -> Dict[str, List[str]]:
    """``{namespace: sorted public symbols}`` for every top-level namespace."""
    snap: Dict[str, List[str]] = {}
    for ns in sorted(CORE | EXPERIMENTAL):
        try:
            mod = importlib.import_module(f"ultrafastq.{ns}")
        except ImportError:
            continue
        names = getattr(mod, "__all__", None) or [n for n in dir(mod) if not n.startswith("_") and not inspect.ismodule(getattr(mod, n))]
        snap[ns] = sorted(set(names))
    return snap


def compare_snapshot(current: Dict[str, List[str]], committed: Dict[str, List[str]]) -> dict:
    """Removed / added symbols per namespace, and the violations of the
    semantic-versioning rule (removals from core namespaces not listed in
    REMOVED)."""
    removed, added, violations = {}, {}, []
    for ns, names in committed.items():
        cur = set(current.get(ns, []))
        gone = sorted(set(names) - cur)
        if gone:
            removed[ns] = gone
            if ns in CORE:
                violations += [f"{ns}.{n}" for n in gone if f"{ns}.{n}" not in REMOVED]
    for ns, names in current.items():
        new = sorted(set(names) - set(committed.get(ns, [])))
        if new:
            added[ns] = new
    return {"removed": removed, "added": added, "violations": violations}


# ---------------------------------------------------------------------------
# architecture: the inter-namespace import graph and its layering
# ---------------------------------------------------------------------------

#: Conceptual layers of Fig. 1 of the paper (role, not import height).
LAYERS: Dict[int, tuple] = {
    0: ("states", "semiclassical", "qed", "theory", "utils", "provenance", "conventions", "numerics", "tdse3d", "manybody",
        "tensornet"),
    1: ("gaussian_multimode", "qutip_bridge", "measure", "nongaussian", "modes", "channels", "povm", "observables",
        "symmetry", "phasespace", "qo_core", "fields"),
    2: ("bsv_source", "su11_interferometer", "resonant_hhg_entangler", "qshhg_sidebands", "photonic_time_crystal",
        "quantum_streaking", "hhg_click_statistics", "kerr_bsv", "chiral_qhhg", "qhhg", "drivers", "media",
        "experiment", "structured_light", "correlations", "ensembles", "hybrid", "open_systems", "atom_optics",
        "qedhhg", "solids"),
    3: ("analysis", "atto_interferometry", "propagation", "dynamics", "xray_qo", "expdesign", "applications", "viz",
        "sources", "strong_field"),
    4: ("expdata", "optimize", "benchmarks", "casestudies", "hierarchy", "scenario", "questions"),
}
#: Infrastructure namespaces outside the physics layering (typed results,
#: units, stability, interoperability, plugins, recipes, serialization,
#: parallel); they take part in the acyclicity check but not in the layer rule.
INFRASTRUCTURE = ("results", "units", "api_stability", "interop", "plugins", "recipes", "serialization", "parallel",
                  "capability", "parallel_distributed", "router", "uq", "release", "cli", "paper", "determinism",
                  "reproduce", "workflows", "citation", "data")
#: Sinks: nothing in layers 0-2 may import them at any level.
SINKS = ("expdata", "optimize", "benchmarks")
#: Every import edge that runs from a lower layer to a higher one, with its
#: level ("module" or "function") and reason.  The test suite asserts that
#: the set detected in the source equals this registry, so a new upward edge
#: has to be declared here.
UPWARD_EDGES: Dict[tuple, tuple] = {
    ("qed", "gaussian_multimode"): ("module", "harmonic conditioning builds the Gaussian harmonic state it conditions"),
    ("qed", "nongaussian"): ("module", "conditioned harmonic states are returned as LCoG objects"),
    ("correlations", "propagation"): ("function", "the jet (correlations.jet) takes its focal shells, phase matching and shot "
                                      "quadrature from propagation.macroscopic_bsv and propagation.quantum_phase_matching inside its functions"),
    ("qhhg", "propagation"): ("function", "the XUV pair phase-matching model reads the gas dispersion, plasma and absorption constants of propagation.phasematching inside its functions (watch-list item sfpg_phase_matched_yield)"),
    ("theory", "sources"): ("function", "the Mott chain is handed to the source protocol inside theory.mott_source; "
                            "the import is function-level, so sources.hubbard_source may keep importing theory.hubbard_hhg"),
    ("theory", "nongaussian"): ("function", "the conditioned fundamental of the Bloch-based semiconductor model is returned as an exact sum of Gaussians for its Wigner function"),
    ("nongaussian", "hhg_click_statistics"): ("module", "quantum non-Gaussianity witnesses reuse the click-level Filip-Mista boundary"),
    ("applications", "expdata"): ("module", "the field-sensing protocol consumes calibrated moment fits"),
    ("applications", "optimize"): ("function", "dose-limited metrology calls the inverse-design optimizer"),
    ("measure", "hhg_click_statistics"): ("function", "XUV tomography uses click heralding"),
    ("measure", "quantum_streaking"): ("function", "the KRAKEN noise model reuses the streaking trace"),
    ("qed", "media"): ("function", "the current-correlation route evaluates a medium response"),
    ("semiclassical", "drivers"): ("function", "the quantum-ADK convenience wrapper samples a driver"),
    ("semiclassical", "experiment"): ("function", "the saddle-point and quantum-ADK wrappers run the ensemble"),
    ("semiclassical", "strong_field"): ("function", "ground-state depletion in the SFA dipole can use the exact static rates of hydrogen with the PPT nonadiabatic factor of strong_field.ionization_rates"),
    ("states", "nongaussian"): ("function", "the conversion lattice builds the LCoG representation of a Gaussian state"),
    ("states", "qutip_bridge"): ("function", "the conversion lattice builds the Fock representation of a Gaussian state"),
    ("states", "hybrid"): ("function", "the conversion lattice reduces a hybrid state to its Gaussian or Edgeworth field"),
    ("observables", "hybrid"): ("function", "the hybrid observables (entanglement, matter purity, third cumulant) evaluate "
                                            "through the hybrid core's operations"),
    ("fields", "propagation"): ("function", "the field object hands its carrier to propagation.uppe in "
                                            "FieldObject.propagate_uppe, the round trip of the propagators on it"),
}


def _namespace_layer() -> Dict[str, int]:
    return {n: k for k, v in LAYERS.items() for n in v}


def import_graph(level: str = "module") -> dict:
    """Inter-namespace import graph of the installed package, from the AST.

    ``level="module"`` counts imports at the top of a file (including
    top-level ``try``/``if`` blocks); ``level="all"`` also counts imports
    inside function and class bodies.  Returns ``edges`` (namespace ->
    sorted imported namespaces), ``where`` (edge -> files), ``acyclic`` and
    the list of ``cycles`` found by depth-first search.
    """
    import ast
    import glob
    import os
    root = os.path.dirname(os.path.abspath(__file__))
    # the modules and the packages (a directory of data, such as the plugin template, is no namespace)
    names = {p[:-3] if p.endswith(".py") else p for p in os.listdir(root)
             if not p.startswith("__") and (p.endswith(".py") or os.path.isfile(os.path.join(root, p, "__init__.py")))}

    def ns_of(path):
        rel = os.path.relpath(path, root).split(os.sep)
        return rel[0][:-3] if rel[0].endswith(".py") else rel[0]

    edges: Dict[str, set] = {n: set() for n in names}
    where: Dict[tuple, set] = {}
    for f in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        src = ns_of(f)
        if src.startswith("__"):                         # __init__ and __main__ (the command) are no namespaces
            continue
        tree = ast.parse(_Path(f).read_text(encoding="utf-8"))
        if level == "module":
            nodes = list(tree.body)
            for n in tree.body:
                if isinstance(n, (ast.Try, ast.If)):
                    nodes += [x for x in ast.walk(n) if isinstance(x, (ast.Import, ast.ImportFrom))]
        else:
            nodes = list(ast.walk(tree))
        for node in nodes:
            targets: List[str] = []
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level:
                    parts = os.path.relpath(f, root).split(os.sep)[:-1]
                    up = node.level - 1
                    base = parts[:len(parts) - up] if up else parts
                    if mod:
                        targets = [(base + mod.split("."))[0]]
                    else:
                        targets = [(base + [a.name])[0] for a in node.names]
                elif mod.startswith("ultrafastq."):
                    targets = [mod.split(".")[1]]
            elif isinstance(node, ast.Import):
                targets = [a.name.split(".")[1] for a in node.names if a.name.startswith("ultrafastq.")]
            for t in targets:
                if t in names and t != src:
                    edges[src].add(t)
                    where.setdefault((src, t), set()).add(os.path.relpath(f, root))
    # cycles by DFS
    color: Dict[str, int] = {}
    cycles: List[List[str]] = []

    def dfs(u, stack):
        color[u] = 1
        stack.append(u)
        for v in sorted(edges[u]):
            if color.get(v) == 1:
                cycles.append(stack[stack.index(v):] + [v])
            elif color.get(v, 0) == 0:
                dfs(v, stack)
        stack.pop()
        color[u] = 2

    for n in sorted(edges):
        if color.get(n, 0) == 0:
            dfs(n, [])
    return {"level": level, "edges": {k: sorted(v) for k, v in edges.items()},
            "where": {k: sorted(v) for k, v in where.items()},
            "n_nodes": len(names), "n_edges": sum(len(v) for v in edges.values()),
            "acyclic": not cycles, "cycles": cycles}


def layer_report() -> dict:
    """Upward edges (lower layer imports higher) at module and function
    level, compared with :data:`UPWARD_EDGES`; sink violations; coverage of
    the layer assignment."""
    layer = _namespace_layer()
    gm, ga = import_graph("module"), import_graph("all")
    detected: Dict[tuple, str] = {}
    for lvl, g in (("module", gm), ("all", ga)):
        for s_, ts in g["edges"].items():
            for t in ts:
                if s_ in layer and t in layer and layer[t] > layer[s_] and (s_, t) not in detected:
                    detected[(s_, t)] = lvl if lvl == "module" else "function"
    sink_violations = [(s_, t) for s_, ts in ga["edges"].items() for t in ts
                       if t in SINKS and s_ in layer and layer[s_] <= 2]
    unlayered = sorted(n for n in gm["edges"] if n not in layer and n not in INFRASTRUCTURE)
    return {"module_acyclic": gm["acyclic"], "module_cycles": gm["cycles"], "all_cycles": ga["cycles"],
            "upward_detected": detected,
            "unregistered": sorted(k for k in detected if k not in UPWARD_EDGES),
            "stale_registered": sorted(k for k in UPWARD_EDGES if k not in detected),
            "level_mismatch": sorted(k for k in detected if k in UPWARD_EDGES and UPWARD_EDGES[k][0] != detected[k]),
            "sink_violations": sink_violations, "unlayered": unlayered,
            "n_module_edges": gm["n_edges"], "n_all_edges": ga["n_edges"], "n_nodes": gm["n_nodes"]}


def import_graph_text(level: str = "module") -> str:
    """Layer-by-layer listing ``name <- imported namespaces`` (the SM and
    GUIDE listings are this function's output)."""
    g = import_graph(level)
    layer = _namespace_layer()
    titles = {0: "LAYER 0 - FOUNDATIONS", 1: "LAYER 1 - CORE MACHINERY", 2: "LAYER 2 - SOURCES & ENGINES",
              3: "LAYER 3 - ANALYSIS & PROTOCOLS", 4: "LAYER 4 - LAB INTERFACE & INTEGRATORS"}
    out = []
    for k in sorted(LAYERS):
        out.append(titles[k])
        for n in LAYERS[k]:
            deps = g["edges"].get(n, [])
            up = [d for d in deps if d in layer and layer[d] > k]
            tag = ("   (upward: " + ", ".join(up) + ")") if up else ""
            out.append(f"  {n:24s} <- " + (", ".join(deps) if deps else "(nothing from the library)") + tag)
    out.append("INFRASTRUCTURE (outside the layering)")
    for n in INFRASTRUCTURE:
        deps = g["edges"].get(n, [])
        out.append(f"  {n:24s} <- " + (", ".join(deps) if deps else "(nothing from the library)"))
    out.append(f"{g['n_nodes']} namespaces, {g['n_edges']} {level}-level edges, "
               + ("acyclic" if g["acyclic"] else f"{len(g['cycles'])} cycles"))
    return "\n".join(out)


if __name__ == "__main__":  # pragma: no cover
    import os
    import sys
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests", "api_snapshot.json")
    snap = public_api_snapshot()
    if "--update" in sys.argv:
        json.dump(snap, open(path, "w"), indent=1, sort_keys=True)
        print("snapshot updated:", sum(len(v) for v in snap.values()), "symbols")
    else:
        print(json.dumps(compare_snapshot(snap, json.loads(_Path(path).read_text())), indent=1))


# ---------------------------------------------------------------------------------- import contracts
def importlinter_config() -> str:
    """The import contracts of the architecture for import-linter (``.importlinter``, checked by ``lint-imports``).

    Generated from :data:`LAYERS`, :data:`UPWARD_EDGES` and :data:`SINKS`: for each layer below the top one, a
    forbidden contract that no module of the layer imports a module of a higher layer directly, but for its registered
    upward edges; and a forbidden contract that nothing in layers 0-2 imports a sink.  Like the test of the
    architecture, the contracts count direct imports at any level; chains through the infrastructure are not edges of
    the layering.

    Returns
    -------
    str
        The INI text of ``.importlinter``.
    """
    def ignored(edges: List[tuple]) -> List[str]:
        out = []
        for a, b in edges:
            for x in (f"ultrafastq.{a}", f"ultrafastq.{a}.**"):
                out += [f"    {x} -> {y}" for y in (f"ultrafastq.{b}", f"ultrafastq.{b}.**")]
        return out

    lines = ["# The import contracts of the layering: generated by", "# ultrafastq.api_stability."
             "importlinter_config from LAYERS, UPWARD_EDGES and SINKS; do not edit (tools/gen_architecture.py).",
             "[importlinter]", "root_package = ultrafastq", ""]
    top = max(LAYERS)
    for level in sorted(LAYERS):
        if level == top:
            continue
        higher = [n for m in sorted(LAYERS) if m > level for n in sorted(LAYERS[m])]
        edges = sorted((a, b) for (a, b) in UPWARD_EDGES if a in LAYERS[level] and b in higher)
        lines += [f"[importlinter:contract:layer-{level}]",
                  f"name = layer {level} imports no higher layer, but for its registered upward edges",
                  "type = forbidden", "allow_indirect_imports = True", "unmatched_ignore_imports_alerting = none",
                  "source_modules ="] + [f"    ultrafastq.{n}" for n in sorted(LAYERS[level])]
        lines += ["forbidden_modules ="] + [f"    ultrafastq.{n}" for n in higher]
        if edges:
            lines += ["ignore_imports ="] + ignored(edges)
        lines.append("")
    lines += ["[importlinter:contract:sinks]", "name = nothing in layers 0-2 imports a sink", "type = forbidden",
              "allow_indirect_imports = True", "source_modules ="]
    lines += [f"    ultrafastq.{n}" for level in (0, 1, 2) for n in sorted(LAYERS[level])]
    lines += ["forbidden_modules ="] + [f"    ultrafastq.{n}" for n in SINKS]
    return "\n".join(lines) + "\n"


def namespace_sizes() -> Dict[str, Dict[str, int]]:
    """For every namespace of the package: its Python modules and their lines (the module-ownership table).

    Returns
    -------
    dict
        ``{namespace: {"modules": n, "lines": n}}``.
    """
    import os
    root = os.path.dirname(os.path.abspath(__file__))
    out: Dict[str, Dict[str, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), root).split(os.sep)
            ns = rel[0][:-3] if len(rel) == 1 else rel[0]
            if ns.startswith("__"):
                continue
            with open(os.path.join(dirpath, fn), encoding="utf-8") as fh:
                n = sum(1 for _ in fh)
            rec = out.setdefault(ns, {"modules": 0, "lines": 0})
            rec["modules"] += 1
            rec["lines"] += n
    return dict(sorted(out.items()))


def architecture_markdown(owners: Optional[Dict[str, List[str]]] = None, coverage: Optional[Dict[str, float]] = None,
                          strict: Tuple[str, ...] = ()) -> str:
    """The architecture of the library as Markdown (``docs/architecture.md``): the layers and their rules, the
    registered upward edges with their reasons, and the module-ownership table.

    Parameters
    ----------
    owners : dict, optional
        ``{namespace: [teams]}``, the area owners of ``.github/CODEOWNERS``.
    coverage : dict, optional
        ``{namespace: percent}``, the line coverage of the fast tier (``docs/data/coverage.json``).
    strict : tuple of str, optional
        The namespaces checked by mypy in strict mode.

    Returns
    -------
    str
        The page.
    """
    owners, coverage = owners or {}, coverage or {}
    layer = _namespace_layer()
    g = import_graph("module")
    sizes = namespace_sizes()
    snap = public_api_snapshot()
    names = {0: "foundations", 1: "core machinery", 2: "sources and engines", 3: "analysis and protocols",
             4: "lab interface and integrators (sinks)"}
    lines = ["# Architecture", "",
             "Generated by `tools/gen_architecture.py` from `ultrafastq.api_stability` (the layers, the import graph, the "
             "API snapshot), `.github/CODEOWNERS` and the measured coverage; do not edit.", "",
             "## The layers", "",
             "Every namespace is in one layer or in the infrastructure. A namespace imports namespaces of its own layer or of "
             "lower layers; an import upward is registered in `api_stability.UPWARD_EDGES` with its level and its reason. "
             "Nothing in layers 0-2 imports a sink (" + ", ".join(f"`{s}`" for s in SINKS) + ") at any level, and the "
             f"module-level import graph is acyclic ({g['n_nodes']} namespaces, {g['n_edges']} module-level edges). "
             "`tests/test_architecture.py` checks the rules, and import-linter checks the same contracts "
             "(`.importlinter`, `lint-imports`).", "", "| Layer | Namespaces |", "|---|---|"]
    for level in sorted(LAYERS, reverse=True):
        lines.append(f"| {level}: {names.get(level, '')} | {', '.join(f'`{n}`' for n in sorted(LAYERS[level]))} |")
    lines.append(f"| infrastructure | {', '.join(f'`{n}`' for n in sorted(INFRASTRUCTURE))} |")
    lines += ["", "## Registered upward edges", "", "| From | To | Level | Reason |", "|---|---|---|---|"]
    for (a, b), (lvl, why) in sorted(UPWARD_EDGES.items()):
        lines.append(f"| `{a}` (layer {layer.get(a, '-')}) | `{b}` (layer {layer.get(b, '-')}) | {lvl} | {why} |")
    lines += ["", "## Module ownership", "",
              "Every namespace with its layer, its stability tier, its area owners, its size, its public symbols, the "
              "line coverage of the fast tier and whether mypy checks it in strict mode.", "",
              "| Namespace | Layer | Tier | Owners | Modules | Lines | Public symbols | Coverage | Typing |",
              "|---|---|---|---|---|---|---|---|---|"]
    for ns in sorted(set(sizes) | set(snap)):
        tier = "core" if ns in CORE else "experimental" if ns in EXPERIMENTAL else "—"
        cov = coverage.get(ns)
        lines.append(f"| `{ns}` | {layer.get(ns, 'infrastructure')} | {tier} | {', '.join(owners.get(ns, [])) or '—'} | "
                     f"{sizes.get(ns, {}).get('modules', 0)} | {sizes.get(ns, {}).get('lines', 0)} | {len(snap.get(ns, []))} | "
                     f"{'—' if cov is None else f'{cov:.0f} %'} | {'strict' if ns in strict else 'gradual'} |")
    total = sum(v["lines"] for v in sizes.values())
    lines += ["", f"{len(sizes)} namespaces, {sum(v['modules'] for v in sizes.values())} modules, {total} lines.", ""]
    return "\n".join(lines)
