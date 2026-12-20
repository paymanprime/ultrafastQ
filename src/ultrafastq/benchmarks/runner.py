# SPDX-License-Identifier: MIT
"""The runner of the validation suite: records reused one by one, keyed by what each computed from; records computed in
parallel; tiers.

A record is the checks of one validator (``benchmarks.validation._VALIDATORS``).  The runner computes a record in a
process that has imported nothing but the library, and records what it depends on:

* ``def``: the top-level definitions of the library whose code it ran (a function, a class, or the statements that
  bind a module-level name), and the definitions its code names, followed through imports; with every module it
  touched, that module's top-level statements that bind no name (``<module-level>``);
* ``entry``: the entries of a keyed registry that it read through the registry's accessor (the datasets of
  :func:`~ultrafastq.benchmarks.get_benchmark`), or the whole registry when its code named the registry otherwise;
* ``data``: the files of the library or the checkout that it opened, and scripts of the checkout that it ran (a name
  that ``os.open`` resolves relative to a directory descriptor, as ``shutil.rmtree`` removes a temporary tree, names no
  file of its own and is left out);
* ``listing``: the directories of the library or the checkout whose entries it listed (``os.listdir``, ``os.scandir``,
  and through them ``glob`` and ``pathlib``), by the names they hold: a file added to or removed from a registry
  directory makes the record stale, as a changed file does. The listings of the import system are left out: Python
  packages (a directory with ``__init__.py``), the entries of ``sys.path`` and the bytecode caches;
* ``package``: the third-party distributions whose Python code it ran, by version;
* ``absent``: the modules it tried to import and could not (an optional package missing), so that the record is computed
  again where the module is present.

Definitions hash by their syntax trees, docstrings left out, so that comments, blank lines, docstrings and
line numbers do not count; registry entries hash by value, in a process that has only imported the library, so that
caches and state filled by computations do not enter; files hash by content.  A record is current when every
dependency hashes as it did when the record was computed, on the same Python version and machine; a directory hashes by
the sorted names of its entries (bytecode caches and hidden entries left out).

* :func:`compute_records`: records computed in fresh processes, ``jobs`` at a time, the longest first, with their
  dependencies (the code they ran from ``sys.monitoring`` events, or ``sys.setprofile`` before Python 3.12; the files
  they opened from an audit hook).
* :func:`stale_records`: which records are not current, and why.
* :func:`run_suite`: the suite, a tier or some records, reusing the current records of the stored suite
  (``paper/data/validation_suite.json``) and of a cache directory (one entry per record), computing the rest; it
  returns what :func:`~ultrafastq.benchmarks.run_validation_suite` returns, with ``runtime`` (records reused and
  computed, and why) and ``entries``.
* :func:`tiers`: ``quick``, the records of closed forms, arithmetic and illustrative models that take at most
  :data:`QUICK_SECONDS` (every commit); ``full``, every record but the heavy ones (nightly); ``heavy``, the records
  that take more than :data:`HEAVY_SECONDS` (at release and weekly, through the workflow ``validation_suite``).
* :func:`impact`: the records that a change of a module or a definition would make stale.

``python -m ultrafastq.benchmarks.runner record KEY --out ENTRY.json`` computes one record (a job of the workflow);
``... pack --records ENTRY.json ... --base SUITE.json --out SUITE.json`` writes a stored suite from entries.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import multiprocessing
import os
import platform
import re
import sys
import sysconfig
import threading
import time
import traceback
import types
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

__all__ = ["QUICK_SECONDS", "HEAVY_SECONDS", "TIERS", "QUICK_CLASSES", "DEP_KINDS", "LIBRARY_PREFIX", "VALIDATORS",
           "KEYED_REGISTRIES", "IGNORED_DISTRIBUTIONS", "ENVIRONMENT_KINDS", "STORED_SUITE", "SUITE_FORMAT", "ENTRY_FORMAT", "MODULE_LEVEL", "environment",
           "compute_records", "data_path", "hash_dependencies", "stale_records", "environment_differences", "run_suite", "assemble", "summarize_suite", "tiers",
           "impact", "load_cache", "write_entry", "pack", "unpack", "write_stored", "load_stored", "main"]

#: A record of the quick tier takes at most this long (seconds, on one core), and its checks are closed forms,
#: arithmetic or illustrative models (:data:`QUICK_CLASSES`).
QUICK_SECONDS = 2.0
#: A record of the heavy tier takes longer than this (seconds, on one core).
HEAVY_SECONDS = 300.0
TIERS = ("quick", "full", "heavy")
#: The evidence classes of the quick tier (``benchmarks.evidence_class``).
QUICK_CLASSES = frozenset({"CF", "AR", "MI"})
DEP_KINDS = ("def", "entry", "data", "listing", "package", "absent")
#: The kinds that describe the environment of a record rather than the checkout.
ENVIRONMENT_KINDS = ("package", "absent")
#: Distributions whose code runs as part of importing (path hooks, editable installs), not of a computation.
IGNORED_DISTRIBUTIONS = frozenset({"setuptools", "pip", "wheel"})
#: The library's top-level packages: ``ultrafastq`` and the packages named ``ultrafastq_*`` (its extension packages).
LIBRARY_PREFIX = "ultrafastq"
#: The registry of validators (``module:attribute``): record key -> function returning the record's checks.
VALIDATORS = "ultrafastq.benchmarks.validation:_VALIDATORS"
#: Keyed registries (``module:name``): the accessor that reads one entry, its key argument, and the calls that register
#: entries at import (left out of their modules' ``<module-level>`` statements: the entries are dependencies by key).
KEYED_REGISTRIES = {"ultrafastq.benchmarks.datasets:_REGISTRY": ("ultrafastq.benchmarks.datasets:get_benchmark", "key",
                                                                 ("_register",))}
#: The stored suite of the release, relative to the checkout.
STORED_SUITE = "paper/data/validation_suite.json"
SUITE_FORMAT = "ultrafastq validation suite 2"
ENTRY_FORMAT = "ultrafastq suite record 2"
#: The name of a module's top-level statements that bind no name, as a dependency (``module:<module-level>``).
MODULE_LEVEL = "<module-level>"
_DIGITS = 16                                    # hexadecimal digits kept of a SHA-256
_RUNNER = "ultrafastq.benchmarks.runner"
#: Imported once by the server process that the workers are forked from (each worker would import them otherwise).
_PRELOAD = ("numpy", "scipy.special", "scipy.linalg", "scipy.integrate", "scipy.optimize", "scipy.interpolate",
            "scipy.stats", "scipy.sparse", "scipy.sparse.linalg", "numba")
_CODE_SUFFIXES = (".py", ".pyc", ".pyo", ".so", ".pyd")


# --------------------------------------------------------------------------------------------------- configuration

def _config(cfg: Optional[dict] = None, root=None) -> dict:
    """The runner's configuration (picklable): the registry of validators, the library prefix, the keyed registries,
    the checkout, extra import paths for the worker processes, how results are assembled, the process start method."""
    out = {"validators": VALIDATORS, "prefix": LIBRARY_PREFIX, "keyed": dict(KEYED_REGISTRIES), "root": None,
           "paths": [], "meta": True, "context": None, "preload": True}
    out.update(cfg or {})
    if root is not None:
        out["root"] = str(Path(root).resolve())
    elif out["root"] is None:
        try:
            from ..release import default_root
            out["root"] = str(Path(default_root()).resolve())
        except Exception:                                    # noqa: BLE001  (an installed wheel: no checkout)
            out["root"] = None
    if not out["paths"] and out["root"] and not (cfg or {}).get("paths"):
        pkgs = Path(out["root"]) / "packages"                # the extension packages of the checkout, as level 0 has them
        out["paths"] = [str(p) for p in sorted(pkgs.iterdir()) if p.is_dir()] if pkgs.is_dir() else []
    return out


def _object(spec: str):
    """The object named ``module:attribute``."""
    mod, _, attr = spec.partition(":")
    obj = importlib.import_module(mod)
    for part in attr.split(".") if attr else ():
        obj = getattr(obj, part)
    return obj


def environment() -> dict:
    """What a record's results depend on beyond its dependencies: the Python version and implementation, the machine."""
    return {"python": "%d.%d" % sys.version_info[:2], "implementation": sys.implementation.name,
            "machine": platform.machine(), "system": platform.system()}


def _version(cfg: dict) -> Optional[str]:
    try:
        return getattr(importlib.import_module(cfg["prefix"]), "__version__", None)
    except ImportError:
        return None


def _digest_text(text) -> str:
    return hashlib.sha256(text if isinstance(text, bytes) else text.encode()).hexdigest()[:_DIGITS]


# --------------------------------------------------------------------------------------------- values and syntax

def _plain(x):
    """``x`` with NumPy scalars and arrays as Python numbers and lists, tuples as lists (for JSON)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "tolist") and not isinstance(x, (str, bytes)):
        return _plain(x.tolist())
    return x


_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _canon(obj, h, seen: set, depth: int = 0) -> None:
    """Feed a canonical form of ``obj`` to the hash ``h``: equal values give equal hashes in any process (sets and
    dicts in sorted order of their items' digests, arrays by dtype, shape and bytes, functions and classes by name)."""
    if depth > 60:
        h.update(b"<deep>")
        return
    t = type(obj)
    if obj is None or t in (bool, int, str):
        h.update(f"{t.__name__}:{obj!r};".encode())
        return
    if t is float:
        h.update(b"f:" + float.hex(obj).encode() + b";")
        return
    if t is complex:
        h.update(b"c:" + float.hex(obj.real).encode() + b"," + float.hex(obj.imag).encode() + b";")
        return
    if t in (bytes, bytearray):
        h.update(b"b:" + hashlib.sha256(obj).digest())
        return
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                h.update(b"oa:" + repr(obj.shape).encode())
                _canon(obj.tolist(), h, seen, depth + 1)
            else:
                h.update(b"a:" + obj.dtype.str.encode() + repr(obj.shape).encode())
                h.update(hashlib.sha256(np.ascontiguousarray(obj).tobytes()).digest())
            return
        if isinstance(obj, np.generic):
            _canon(obj.item(), h, seen, depth + 1)
            return
    if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType, type, types.ModuleType)):
        h.update(f"{t.__name__}:{getattr(obj, '__module__', '')}:{getattr(obj, '__qualname__', getattr(obj, '__name__', ''))};"
                 .encode())
        return
    if id(obj) in seen:
        h.update(b"<cycle>")
        return
    seen = seen | {id(obj)}
    if isinstance(obj, (list, tuple)):
        h.update(f"{t.__name__}[{len(obj)}]".encode())
        for x in obj:
            _canon(x, h, seen, depth + 1)
        return
    if isinstance(obj, (set, frozenset)):
        h.update(f"set[{len(obj)}]".encode())
        for d in sorted(_value_digest(x, seen, depth + 1) for x in obj):
            h.update(d.encode())
        return
    if isinstance(obj, dict):
        h.update(f"{t.__name__}{{{len(obj)}}}".encode())
        for kd, vd in sorted((_value_digest(k, seen, depth + 1), _value_digest(v, seen, depth + 1)) for k, v in obj.items()):
            h.update(kd.encode() + b"=" + vd.encode() + b";")
        return
    name = f"{t.__module__}.{t.__qualname__}"
    if dataclasses.is_dataclass(obj):
        h.update(b"dc:" + name.encode())
        for f in dataclasses.fields(obj):
            h.update(f.name.encode())
            _canon(getattr(obj, f.name, None), h, seen, depth + 1)
        return
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        h.update(b"o:" + name.encode())
        _canon(d, h, seen, depth + 1)
        return
    h.update(b"r:" + name.encode() + _ADDRESS.sub("", repr(obj)).encode())


def _value_digest(obj, seen: Optional[set] = None, depth: int = 0) -> str:
    h = hashlib.sha256()
    _canon(obj, h, seen or set(), depth)
    return h.hexdigest()[:_DIGITS]


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:]
    return tree


def _ast_digest(node: ast.AST) -> str:
    return _digest_text(ast.dump(node, annotate_fields=True, include_attributes=False))


def _roots(target) -> set:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Attribute, ast.Subscript)):
        return _roots(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_roots(t) for t in target.elts)) if target.elts else set()
    if isinstance(target, ast.Starred):
        return _roots(target.value)
    return set()


def _bound(node: ast.stmt) -> set:
    """The module-level names a top-level statement binds (in compound statements, every name bound inside, functions
    and classes by name)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return set().union(*(_roots(t) for t in node.targets))
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        return _roots(node.target)
    if isinstance(node, ast.Import):
        return {a.asname or a.name.split(".")[0] for a in node.names}
    if isinstance(node, ast.ImportFrom):
        return {a.asname or a.name for a in node.names if a.name != "*"}
    out = set()
    if isinstance(node, (ast.For, ast.AsyncFor)):
        out |= _roots(node.target)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        for it in node.items:
            if it.optional_vars is not None:
                out |= _roots(it.optional_vars)
    for field in ("body", "orelse", "finalbody"):
        for s in getattr(node, field, None) or ():
            out |= _bound(s)
    for hd in getattr(node, "handlers", None) or ():
        if hd.name:
            out.add(hd.name)
        for s in hd.body:
            out |= _bound(s)
    for case in getattr(node, "cases", None) or ():
        for s in case.body:
            out |= _bound(s)
    return out


def _call_name(func) -> Optional[str]:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _absolute(module: Optional[str], level: int, package: str) -> str:
    if not level:
        return module or ""
    parts = package.split(".") if package else []
    base = parts[:len(parts) - (level - 1)] if level > 1 else parts
    return ".".join(base + ([module] if module else []))


class _Index:
    """The top-level statements of a module: the names each binds and its digest, the line span of each, the statements
    that bind no name, and the module's imports at any depth, by local name."""

    def __init__(self, path: Path, modname: str, register: frozenset):
        self.path, self.modname = path, modname
        self.package = modname if path.name == "__init__.py" else modname.rpartition(".")[0]
        tree = _strip_docstrings(ast.parse(path.read_bytes(), filename=str(path)))
        self.digest = _ast_digest(tree)
        self.stmt_digest = [_ast_digest(n) for n in tree.body]
        self.names: list = []
        self.binds: dict = {}
        self.unbound: list = []
        self.import_only: set = set()
        self.spans: list = []
        for i, node in enumerate(tree.body):
            names = tuple(sorted(_bound(node)))
            self.names.append(names)
            for n in names:
                self.binds.setdefault(n, []).append(i)
            if not names and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                                  and _call_name(node.value.func) in register):
                self.unbound.append(i)
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", None) or ()])
            self.spans.append((start, node.end_lineno or node.lineno, i))
        imports: dict = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        imports.setdefault(a.asname, set()).add((a.name, None))
                    else:
                        imports.setdefault(a.name.split(".")[0], set()).add((a.name.split(".")[0], None))
            elif isinstance(node, ast.ImportFrom):
                base = _absolute(node.module, node.level, self.package)
                for a in node.names:
                    if a.name != "*":
                        imports.setdefault(a.asname or a.name, set()).add((base, a.name))
        self.imports = imports
        for n, idx in self.binds.items():
            if all(isinstance(tree.body[i], (ast.Import, ast.ImportFrom)) for i in idx):
                self.import_only.add(n)

    def stmt_at(self, line: int) -> Optional[int]:
        for start, end, i in self.spans:
            if start <= line <= end:
                return i
        return None

    def def_digest(self, name: str) -> Optional[str]:
        idx = self.unbound if name == MODULE_LEVEL else self.binds.get(name)
        if idx is None:
            return None
        return _digest_text("".join(self.stmt_digest[i] for i in idx))


# --------------------------------------------------------------------------------------------------- the library

class _Library:
    """The library as the runner sees it: its packages and modules, their indices, the resolution of names through
    imports, the keyed registries, and the hashing of dependencies."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.prefix = cfg["prefix"]
        self.root = Path(cfg["root"]) if cfg.get("root") else None
        self._index: dict = {}
        self._module_of: dict = {}
        self._is_module: dict = {}
        self._dists: dict = {}
        self._dirs: Optional[dict] = None
        self._pkgdist: Optional[dict] = None
        self._entries: Optional[list] = None
        self.register = frozenset(c for _, _, calls in cfg["keyed"].values() for c in calls)
        self.accessors = {}                                  # (module, function) -> registry
        for reg, (acc, arg, _) in cfg["keyed"].items():
            self.accessors[tuple(acc.split(":", 1))] = reg
        stdlib = {os.path.realpath(sysconfig.get_paths()[k]) for k in ("stdlib", "platstdlib") if k in sysconfig.get_paths()}
        self.stdlib = tuple(sorted(stdlib))

    # -- packages, modules, files
    def package_dirs(self) -> dict:
        if self._dirs is None:
            names = {n for n in sys.modules if "." not in n and n.startswith(self.prefix)}
            try:
                import pkgutil
                names |= {m.name for m in pkgutil.iter_modules() if m.name.startswith(self.prefix) and m.ispkg}
            except Exception:                                # noqa: BLE001
                pass
            dirs = {}
            for n in sorted(names):
                try:
                    spec = importlib.util.find_spec(n)
                except (ImportError, ValueError):
                    continue
                for d in (spec.submodule_search_locations or []) if spec else []:
                    dirs[n] = Path(os.path.realpath(d))
            self._dirs = dirs
        return self._dirs

    def module_of(self, filename: str) -> Optional[str]:
        if filename in self._module_of:
            return self._module_of[filename]
        p = Path(os.path.realpath(filename))
        out = None
        if p.suffix == ".py":
            for top, d in self.package_dirs().items():
                try:
                    rel = p.relative_to(d)
                except ValueError:
                    continue
                parts = list(rel.with_suffix("").parts)
                if parts and parts[-1] == "__init__":
                    parts = parts[:-1]
                out = ".".join([top, *parts])
                break
        self._module_of[filename] = out
        return out

    def ours(self, modname: str) -> bool:
        return modname.split(".")[0].startswith(self.prefix)

    def is_module(self, modname: str) -> bool:
        if modname not in self._is_module:
            ok = False
            if self.ours(modname):
                try:
                    spec = importlib.util.find_spec(modname)
                    ok = spec is not None and bool(spec.origin) and spec.origin.endswith(".py")
                except (ImportError, ValueError, AttributeError):
                    ok = False
            self._is_module[modname] = ok
        return self._is_module[modname]

    def index(self, modname: str) -> Optional[_Index]:
        if modname not in self._index:
            idx = None
            if self.is_module(modname):
                spec = importlib.util.find_spec(modname)
                try:
                    idx = _Index(Path(os.path.realpath(spec.origin)), modname, self.register)
                except (OSError, SyntaxError, ValueError):
                    idx = None
            self._index[modname] = idx
        return self._index[modname]

    def stdlib_file(self, filename: str) -> bool:
        p = os.path.realpath(filename)
        return any(p.startswith(s + os.sep) for s in self.stdlib) and "-packages" + os.sep not in p

    def distribution(self, filename: str) -> Optional[str]:
        if filename in self._dists:
            return self._dists[filename]
        p = os.path.realpath(filename)
        out = None
        if self._pkgdist is None:
            try:
                self._pkgdist = importlib.metadata.packages_distributions()
            except Exception:                                # noqa: BLE001
                self._pkgdist = {}
        if self._entries is None:
            self._entries = sorted({os.path.realpath(e) for e in sys.path if e and os.path.isdir(e)}, key=len, reverse=True)
        for e in self._entries:
            if p.startswith(e + os.sep) and not any(e == s for s in self.stdlib):
                top = p[len(e) + 1:].split(os.sep)[0]
                name = top[:-3] if top.endswith(".py") else top
                dists = self._pkgdist.get(name)
                out = dists[0] if dists else None
                break
        self._dists[filename] = out
        return out

    def data_key(self, path: str, code: bool = False) -> Optional[str]:
        """The key of a file the record opened (or, with ``code``, a script it ran that is not a module of the
        library): ``<package>/<path>`` in a library package, the path in the checkout, or None (elsewhere: the
        system, other packages, temporary files, and the installation's metadata, such as the entry points that an
        editable install keeps in ``src/<name>.egg-info``)."""
        p = Path(os.path.realpath(path))
        if "__pycache__" in p.parts or (not code and p.suffix in _CODE_SUFFIXES):
            return None
        if any(part.endswith((".egg-info", ".dist-info")) for part in p.parts):
            return None                                      # installation metadata: the environment, not the checkout
        for top, d in self.package_dirs().items():
            try:
                return f"{top}/{p.relative_to(d).as_posix()}"
            except ValueError:
                continue
        if self.root is not None:
            try:
                rel = p.relative_to(self.root)
            except ValueError:
                return None
            if rel.parts and rel.parts[0].startswith(".") or "-packages" in "/".join(rel.parts):
                return None
            return rel.as_posix()
        return None

    def listing_key(self, path: str) -> Optional[str]:
        """The key of a directory the record listed, as :meth:`data_key` keys a file; None for the listings of the import
        system (a Python package, an entry of ``sys.path``, a bytecode cache) and for directories elsewhere."""
        p = Path(os.path.realpath(path))
        if "__pycache__" in p.parts or not p.is_dir() or (p / "__init__.py").is_file():
            return None
        if self._entries is None:
            self._entries = sorted({os.path.realpath(e) for e in sys.path if e and os.path.isdir(e)}, key=len, reverse=True)
        if str(p) in self._entries:
            return None
        return self.data_key(str(p))

    def locate(self, key: str) -> Optional[Path]:
        top, _, rest = key.partition("/")
        d = self.package_dirs().get(top)
        if d is not None and rest:
            return d / rest
        return self.root / key if self.root is not None else None

    # -- names
    def resolve(self, mod: str, name: str, depth: int = 0) -> set:
        """What the name ``name`` in module ``mod`` refers to in the library: ``("def", "module:name")`` for a
        definition (followed through imports), ``("modref", "module")`` for a module."""
        idx = self.index(mod)
        out: set = set()
        if idx is None or depth > 8:
            return out
        for target, attr in idx.imports.get(name, ()):
            if not self.ours(target):
                continue
            if attr is None:
                if self.is_module(target):
                    out.add(("modref", target))
                continue
            if self.is_module(f"{target}.{attr}"):
                out.add(("modref", f"{target}.{attr}"))
            else:
                out |= self.resolve_binding(target, attr, depth + 1)
        if name in idx.binds and name not in idx.import_only:
            out.add(("def", f"{mod}:{name}"))
        return out

    def resolve_binding(self, mod: str, name: str, depth: int = 0) -> set:
        idx = self.index(mod)
        if idx is None or depth > 8:
            return set()
        if name in idx.binds:
            if name in idx.import_only:
                return self.resolve(mod, name, depth + 1)
            return {("def", f"{mod}:{name}")}
        if self.is_module(f"{mod}.{name}"):
            return {("modref", f"{mod}.{name}")}
        return set()

    # -- dependencies of a trace
    def dependencies(self, raw: dict) -> set:
        """The dependencies of a record from its raw trace (the code objects it ran, the files it opened, the keys it
        read through keyed accessors)."""
        deps: set = set()
        touched: set = set()
        for filename, name, line, names in raw["codes"]:
            mod = self.module_of(filename)
            if mod is None:
                if self.stdlib_file(filename):
                    continue
                key = self.data_key(filename, code=True)
                if key is not None:
                    deps.add(("data", key))                  # a script of the checkout or a file of a package
                    continue
                dist = self.distribution(filename)
                if dist and dist not in IGNORED_DISTRIBUTIONS and not dist.replace("-", "_").startswith(self.prefix):
                    deps.add(("package", dist))
                continue
            if mod == _RUNNER:                               # the tracer's own code
                continue
            idx = self.index(mod)
            if idx is None:
                continue
            touched.add(mod)
            i = idx.stmt_at(line) if name != "<module>" else None
            if i is None:                                    # a module imported during the record: its statements that
                continue                                     # bind no name (below); its definitions as they are used
            bound = idx.names[i]
            if bound:
                deps.update(("def", f"{mod}:{n}") for n in bound)
            else:
                deps.add(("def", f"{mod}:{MODULE_LEVEL}"))
            registry = self.accessors.get((mod, name))
            skip = {registry.split(":", 1)[1]} if registry else set()
            for n in names:
                if n in skip:
                    continue
                for kind, target in self.resolve(mod, n):
                    if kind == "def":
                        deps.add(("def", target))
                        touched.add(target.split(":", 1)[0])
                        continue
                    touched.add(target)
                    for m in names:
                        for k2, t2 in self.resolve_binding(target, m):
                            if k2 == "def":
                                deps.add(("def", t2))
                                touched.add(t2.split(":", 1)[0])
                            else:
                                touched.add(t2)
        for mod in touched:
            idx = self.index(mod)
            if idx is not None and idx.unbound:
                deps.add(("def", f"{mod}:{MODULE_LEVEL}"))
        for reg, keys in raw.get("keys", {}).items():
            deps.update(("entry", f"{reg}[{k}]") for k in keys)
        for reg in self.cfg["keyed"]:
            if ("def", reg) in deps:
                deps.add(("entry", f"{reg}[*]"))
        for p in raw.get("opened", ()):
            key = self.data_key(p)
            if key is not None:
                deps.add(("data", key))
        for p in raw.get("listed", ()):
            key = self.listing_key(p)
            if key is not None:
                deps.add(("listing", key))
        deps.update(("absent", m) for m in raw.get("absent", ()))
        return deps

    # -- hashes
    def digest(self, kind: str, name: str) -> Optional[str]:
        """The hash of one dependency as the library and the checkout have it now (None when it is gone)."""
        try:
            if kind == "def":
                mod, _, n = name.partition(":")
                idx = self.index(mod)
                return idx.def_digest(n) if idx is not None else None
            if kind == "entry":
                m = re.fullmatch(r"(.+?):(\w+)\[(.*)\]", name)
                obj = getattr(importlib.import_module(m.group(1)), m.group(2))
                key = m.group(3)
                if key == "*":
                    return _value_digest(obj)
                return _value_digest(obj[key]) if key in obj else None
            if kind == "data":
                p = self.locate(name)
                return _digest_text(p.read_bytes()) if p is not None and p.is_file() else None
            if kind == "listing":
                p = self.locate(name)
                if p is None or not p.is_dir():
                    return None
                names = sorted(c.name for c in p.iterdir() if c.name != "__pycache__" and not c.name.startswith("."))
                return _digest_text("\n".join(names).encode())
            if kind == "package":
                return importlib.metadata.version(name)
            if kind == "absent":
                try:
                    return "absent" if importlib.util.find_spec(name) is None else "present"
                except (ImportError, ValueError):
                    return "absent"
        except Exception:                                    # noqa: BLE001  (gone, unreadable, renamed)
            return None
        raise ValueError(f"unknown dependency kind {kind!r}")


# ------------------------------------------------------------------------------------------------------- tracing

_ACTIVE: list = []
_HOOKED: list = []


_LISTINGS = ("os.listdir", "os.scandir")
_PATHS: dict = {}


def _path_entries() -> frozenset:
    """The entries of ``sys.path`` as real paths (cached while ``sys.path`` stays the same)."""
    key = tuple(sys.path)
    got = _PATHS.get(key)
    if got is None:
        got = frozenset(os.path.realpath(e) for e in sys.path if e)
        _PATHS.clear()
        _PATHS[key] = got
    return got


def _audit(event, args):
    if not _ACTIVE or (event not in ("open", "import") and event not in _LISTINGS):
        return
    t = _ACTIVE[-1]
    if t.busy:
        return
    if event == "import":
        if args and isinstance(args[0], str):
            t.imports.add(args[0])
        return
    t.busy = True
    try:
        path = args[0] if args else None
        if event in _LISTINGS:                               # a directory listed (a file descriptor is left out)
            if path is None:
                path = "."
            if isinstance(path, (str, bytes, os.PathLike)):
                p = os.path.realpath(os.fsdecode(path))
                if p not in _path_entries():                 # the import system lists the entries of sys.path
                    t.listed.add(p)
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        if isinstance(mode, str):
            reading = "r" in mode or "+" in mode
        else:
            reading = ((flags or 0) & 3) != os.O_WRONLY
        raw = os.fsdecode(path)
        if mode is None and not os.path.isabs(raw):         # os.open by a name relative to a directory descriptor
            return                                           # (shutil.rmtree, os.fwalk): the directory is unknown here
        if reading:
            p = os.path.realpath(raw)
            if not p.endswith(_CODE_SUFFIXES) and "__pycache__" not in p:
                t.opened.add(p)
    except Exception:                                        # noqa: BLE001
        pass
    finally:
        t.busy = False


class _Tracer:
    """The code a computation runs (each code object once, from ``sys.monitoring`` PY_START events, or
    ``sys.setprofile`` before Python 3.12), the files it opens and the directories it lists (an audit hook), and the
    keys it passes to keyed accessors."""

    def __init__(self, accessors: dict):
        self.codes: dict = {}
        self.opened: set = set()
        self.listed: set = set()
        self.imports: set = set()
        self.keys: dict = {}
        self.accessors = accessors                           # id(code) -> (registry, argument)
        self.busy = False
        self.tool = None

    def _py_start(self, code, offset):
        self.codes[id(code)] = code
        acc = self.accessors.get(id(code))
        if acc is None:
            return sys.monitoring.DISABLE
        try:
            v = sys._getframe(1).f_locals.get(acc[1])
        except Exception:                                    # noqa: BLE001
            v = None
        if isinstance(v, str):
            self.keys.setdefault(acc[0], set()).add(v)
        return None

    def _profile(self, frame, event, arg):
        if event != "call":
            return
        code = frame.f_code
        if id(code) not in self.codes:
            self.codes[id(code)] = code
        acc = self.accessors.get(id(code))
        if acc is not None:
            v = frame.f_locals.get(acc[1])
            if isinstance(v, str):
                self.keys.setdefault(acc[0], set()).add(v)

    def start(self) -> "_Tracer":
        if not _HOOKED:
            sys.addaudithook(_audit)
            _HOOKED.append(True)
        _ACTIVE.append(self)
        mon = getattr(sys, "monitoring", None)
        if mon is not None:
            for tid in (3, 4, 5, 2, 1, 0):
                if mon.get_tool(tid) is None:
                    mon.use_tool_id(tid, "ultrafastq.benchmarks.runner")
                    self.tool = tid
                    break
        if self.tool is not None:
            mon.register_callback(self.tool, mon.events.PY_START, self._py_start)
            mon.set_events(self.tool, mon.events.PY_START)
        else:
            sys.setprofile(self._profile)
            threading.setprofile(self._profile)
        return self

    def stop(self) -> None:
        if self.tool is not None:
            mon = sys.monitoring
            mon.set_events(self.tool, 0)
            mon.register_callback(self.tool, mon.events.PY_START, None)
            mon.free_tool_id(self.tool)
            self.tool = None
        else:
            sys.setprofile(None)
            threading.setprofile(None)
        if self in _ACTIVE:
            _ACTIVE.remove(self)

    def raw(self, lib: _Library) -> dict:
        """The trace, compact: the library's code objects (file, name, first line, names), other non-standard files
        once each, the files opened, the directories listed, the keys read."""
        codes, other = [], set()
        for code in self.codes.values():
            f = code.co_filename
            if not f or f.startswith("<"):
                continue
            if lib.module_of(f) is not None:
                codes.append((f, code.co_name, code.co_firstlineno, tuple(code.co_names)))
            elif not lib.stdlib_file(f):
                other.add(f)
        codes += [(f, "", 0, ()) for f in sorted(other)]
        absent = sorted({m.split(".")[0] for m in self.imports if m.split(".")[0] not in sys.modules
                         and not m.startswith("_")})            # a missing package, not a module probed inside one
        return {"codes": codes, "opened": sorted(self.opened), "listed": sorted(self.listed),
                "keys": {k: sorted(v) for k, v in self.keys.items()}, "absent": absent}


# ----------------------------------------------------------------------------------------------- worker processes

def _prepare(cfg: dict) -> None:
    for p in reversed(cfg.get("paths") or []):
        if p not in sys.path:
            sys.path.insert(0, p)


def _record_task(args) -> dict:
    """One record in a fresh process: its results (the validator's checks, before the central metadata) and its raw
    trace."""
    key, cfg = args
    _prepare(cfg)
    registry = _object(cfg["validators"])
    fn = registry[key]
    lib = _Library(cfg)
    accessors = {}
    for reg, (acc, arg, _) in cfg["keyed"].items():
        try:
            accessors[id(inspect.unwrap(_object(acc)).__code__)] = (reg, arg)
        except (ImportError, AttributeError):
            pass
    tracer = _Tracer(accessors)
    error = None
    t0 = time.perf_counter()
    limits: list = []
    tracer.start()
    try:
        computed = list(fn())
        out = computed
        if cfg.get("meta"):                                 # the comparisons that are not checks (benchmarks.limits):
            from .limits import split  # traced, so that the record depends on the tables
            out, limits = split(computed)
    except BaseException:                                   # noqa: BLE001  (reported with the record)
        computed, out, limits, error = [], [], [], traceback.format_exc()
    finally:
        tracer.stop()
    seconds = time.perf_counter() - t0
    foreign = sorted({str(r.benchmark) for r in computed} - {key}) if cfg.get("meta") else []
    if foreign:                                             # a check carries the name of the record that computes it
        out, limits, error = [], [], f"ValueError: the record {key!r} labels checks with the names {foreign}"
    fields = [f.name for f in dataclasses.fields(computed[0])] if computed else []
    return {"key": key, "fields": fields, "results": [[_plain(getattr(r, f)) for f in fields] for r in out],
            "limits": [[_plain(getattr(r, f)) for f in fields] for r in limits],
            "seconds": round(seconds, 3), "error": error, "trace": tracer.raw(lib), "environment": environment(),
            "computed_with": _version(cfg)}


def _hash_task(args) -> dict:
    """In a process that has only imported the library: the dependencies of raw traces, and the hashes of
    dependencies."""
    task, cfg = args
    _prepare(cfg)
    importlib.import_module(cfg["validators"].partition(":")[0])
    lib = _Library(cfg)
    resolved = {k: sorted(lib.dependencies(raw)) for k, raw in task.get("resolve", {}).items()}
    wanted = {tuple(d) for d in task.get("hash", ())}
    for deps in resolved.values():
        wanted.update(deps)
    return {"deps": resolved, "digests": {d: lib.digest(*d) for d in sorted(wanted)}}


def _context(cfg: dict):
    method = cfg.get("context")
    if method is None:
        method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
    ctx = multiprocessing.get_context(method)
    if method == "forkserver":
        mods = [*_PRELOAD, _RUNNER] + ([cfg["validators"].partition(":")[0]] if cfg.get("preload", True) else [])
        ctx.set_forkserver_preload(mods)
    return ctx


#: The thread counts a record runs with (one each, unless the caller set them): the processes of a pool inherit them.
_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


@contextlib.contextmanager
def _pool(jobs: int, cfg: dict):
    """A pool whose every task runs in a new process that has imported only the library (a fork of a fresh server
    process, or a new interpreter), with one thread each (``_THREAD_VARIABLES``).  The variables are set while the pool
    lives and restored after it: a process that set its threads already (numba reads its variable again when it
    compiles, and refuses another value once its threads run) keeps them."""
    before = {v: os.environ.get(v) for v in _THREAD_VARIABLES}
    for v in _THREAD_VARIABLES:
        os.environ.setdefault(v, "1")
    try:
        with _context(cfg).Pool(processes=max(1, int(jobs)), maxtasksperchild=1) as pool:
            yield pool
    finally:
        for v, x in before.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x


def data_path(key: str, *, cfg: Optional[dict] = None, root=None) -> Optional[Path]:
    """The file of a ``data`` dependency (``<package>/<path>`` or a path in the checkout)."""
    return _Library(_config(cfg, root)).locate(key)


def hash_dependencies(deps: Iterable, *, cfg: Optional[dict] = None, root=None) -> dict:
    """The hashes of dependencies (``(kind, name)``) as the library and the checkout have them now, computed in a
    process that has only imported the library."""
    cfg = _config(cfg, root)
    with _pool(1, cfg) as pool:
        return pool.apply(_hash_task, (({"hash": [tuple(d) for d in deps]}, cfg),))["digests"]


def compute_records(keys: Sequence[str], *, jobs: int = 1, cost: Optional[dict] = None, cfg: Optional[dict] = None,
                    root=None, progress: Optional[Callable] = None, on_entry: Optional[Callable] = None,
                    batch: int = 16) -> dict:
    """Compute records, each in a new process, ``jobs`` at a time, the longest first (``cost``: seconds by record;
    unknown records first), and return their entries: results, dependencies with their hashes, run time, environment.
    The dependencies of finished records are resolved and hashed ``batch`` records at a time, and ``on_entry`` receives
    each entry then (a cache keeps what an interrupted run computed). A validator that raises stops the run after the
    other records, with its traceback."""
    cfg = _config(cfg, root)
    cost = cost or {}
    order = sorted(keys, key=lambda k: -cost.get(k, math.inf))
    entries, pending, errors = {}, {}, {}

    with _pool(jobs, cfg) as pool, _pool(1, cfg) as hasher:          # the hashing does not wait behind the records
        def flush():
            h = hasher.apply(_hash_task, (({"resolve": {k: r["trace"] for k, r in pending.items()}}, cfg),))
            for k, r in pending.items():
                entries[k] = {"format": ENTRY_FORMAT, "key": k, "computed_with": r["computed_with"],
                              "environment": r["environment"], "seconds": r["seconds"], "fields": r["fields"],
                              "results": r["results"], "limits": r.get("limits", []),
                              "deps": [[kind, name, h["digests"][(kind, name)]] for kind, name in h["deps"][k]]}
                if on_entry is not None:
                    on_entry(entries[k])
            pending.clear()

        for r in pool.imap_unordered(_record_task, [(k, cfg) for k in order]):
            if progress is not None:
                progress(r)
            if r["error"]:
                errors[r["key"]] = r["error"]
                continue
            pending[r["key"]] = r
            if len(pending) >= batch:
                flush()
        if pending:
            flush()
    if errors:
        raise RuntimeError("validators raised: " + "; ".join(f"{k}:\n{v}" for k, v in errors.items()))
    return {k: entries[k] for k in keys}


def stale_records(entries: dict, *, environment_counts: bool = True, cfg: Optional[dict] = None, root=None) -> dict:
    """The records of ``entries`` that are not current, each with its reasons: ``[kind, name, "changed"|"gone"]`` for
    the code, data and registry entries it depends on, and, unless ``environment_counts`` is False, ``["package",
    name, "changed"|"gone"]`` and ``["environment", field, then, now]`` for an environment other than the record's
    (a record computed elsewhere is not reused in a computation, but it still belongs to the checkout)."""
    cfg = _config(cfg, root)
    if not entries:
        return {}
    wanted = sorted({(d[0], d[1]) for e in entries.values() for d in e["deps"]
                     if environment_counts or d[0] not in ENVIRONMENT_KINDS})
    now = hash_dependencies(wanted, cfg=cfg)
    env = environment()
    out = {}
    for key, e in entries.items():
        reasons = []
        if environment_counts:
            reasons += [["environment", f, e.get("environment", {}).get(f), env[f]]
                        for f in ("python", "implementation", "machine") if e.get("environment", {}).get(f) != env[f]]
        for kind, name, d in e["deps"]:
            if kind in ENVIRONMENT_KINDS and not environment_counts:
                continue
            h = now.get((kind, name))
            if h is None or h != d:                          # a dependency that cannot be hashed is never current
                reasons.append([kind, name, "gone" if h is None else "changed"])
        if reasons:
            out[key] = reasons
    return out


def environment_differences(entries: dict) -> dict:
    """The records of ``entries`` computed in another environment than this one: Python version, implementation,
    machine, or the versions of the packages whose code they ran."""
    env = environment()
    out = {}
    for key, e in entries.items():
        diff = [[f, e.get("environment", {}).get(f), env[f]] for f in ("python", "implementation", "machine")
                if e.get("environment", {}).get(f) != env[f]]
        for kind, name, d in e["deps"]:
            if kind == "package":
                try:
                    now = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    now = None
                if now != d:
                    diff.append([name, d, now])
            elif kind == "absent":
                try:
                    now = "absent" if importlib.util.find_spec(name) is None else "present"
                except (ImportError, ValueError):
                    now = "absent"
                if now != d:
                    diff.append([name, d, now])
        if diff:
            out[key] = diff
    return out


# ---------------------------------------------------------------------------------------------------- the suite

def summarize_suite(results: list, limits: Optional[list] = None) -> dict:
    """The summary that :func:`ultrafastq.benchmarks.run_validation_suite` returns with its results: the checks, their
    counts, and the limits of validity that the records compute beside them (``benchmarks.limits``; without ``limits``
    they are taken out of ``results``)."""
    from .validation import KINDS, KNOWN_FAILURES
    if limits is None:
        from .limits import split
        results, limits = split(results)
    n_pass = sum(r.passed for r in results)
    by_kind = {}
    for kind in KINDS:
        sub = [r for r in results if r.kind == kind]
        if sub:
            by_kind[kind] = (sum(r.passed for r in sub), len(sub))
    known = [r for r in results if (r.benchmark, r.check) in KNOWN_FAILURES and not r.passed]
    return {"results": results, "n_passed": n_pass, "n_total": len(results), "all_passed": bool(n_pass == len(results)),
            "all_passed_except_known": bool(n_pass + len(known) == len(results)),
            "known_failures": [f"{r.benchmark}/{r.check}" for r in known], "by_kind": by_kind,
            "n_quantitative_points": sum(r.kind == "quantitative" for r in results),
            "n_quantitative_datasets": len({r.benchmark for r in results if r.kind == "quantitative"}),
            "n_with_residual": sum(r.measured is not None for r in results),
            "n_preprint_derived": sum(r.provenance == "preprint" for r in results),
            "preprint_records": sorted({r.benchmark for r in results if r.provenance == "preprint"}),
            "limits": list(limits), "n_limits": len(limits)}


def assemble(entries: dict, keys: Sequence[str], *, cfg: Optional[dict] = None) -> dict:
    """The suite from record entries, in the order of ``keys``: each check rebuilt and given the central metadata of
    ``benchmarks.validation`` (kind, measured value, provenance), as :func:`run_validation_suite` does."""
    cfg = _config(cfg)
    if not cfg.get("meta"):
        return {"results": [dict(zip(entries[k]["fields"], row)) for k in keys for row in entries[k]["results"]]}
    from .. import __version__
    from .validation import ValidationResult, _apply_meta
    known = {f.name for f in dataclasses.fields(ValidationResult)}
    results, limits = [], []
    for k in keys:
        e = entries[k]
        earlier = e.get("computed_with") not in (None, __version__)      # stored by another version: its own texts
        for rows, into in ((e["results"], results), (e.get("limits", []), limits)):
            for row in rows:
                into.append(_apply_meta(ValidationResult(**{f: v for f, v in zip(e["fields"], row) if f in known}),
                                        stored=earlier))
    return summarize_suite(results, limits)


def load_cache(cache) -> dict:
    """The entries of a cache directory (``<key>.json``), by record."""
    out = {}
    d = Path(cache)
    for p in sorted(d.glob("*.json")) if d.is_dir() else ():
        try:
            e = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(e, dict) and e.get("format") == ENTRY_FORMAT:
            out[e["key"]] = e
    return out


def write_entry(cache, entry: dict) -> Path:
    d = Path(cache)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{entry['key']}.json"
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def pack(entries: dict, keys: Optional[Sequence[str]] = None, *, note: Optional[str] = None) -> dict:
    """A stored suite from record entries (one environment): the table of dependencies with their hashes, each record
    with its version, run time and dependencies, and its checks before the central metadata."""
    keys = list(entries) if keys is None else list(keys)
    envs = {json.dumps(entries[k]["environment"], sort_keys=True) for k in keys}
    if len(envs) > 1:
        raise ValueError(f"records computed in {len(envs)} environments cannot be stored together")
    fields = []
    for k in keys:
        for f in entries[k]["fields"]:
            if f not in fields:
                fields.append(f)
    table = sorted({tuple(d) for k in keys for d in entries[k]["deps"]}, key=lambda d: (d[0], d[1], d[2] or ""))
    pos = {d: i for i, d in enumerate(table)}
    versions = sorted({entries[k]["computed_with"] for k in keys if entries[k]["computed_with"]})
    return {"format": SUITE_FORMAT,
            "note": note or ("the validation suite of the release, record by record, with what each record computed from "
                             "(ultrafastq.benchmarks.runner); written by `ultrafastq reproduce suite`"),
            "computed_with": versions[-1] if versions else None,
            "environment": json.loads(envs.pop()) if envs else environment(), "fields": fields,
            "deps": [list(d) for d in table],
            "records": [[k, entries[k]["computed_with"], entries[k]["seconds"],
                         sorted(pos[tuple(d)] for d in entries[k]["deps"])] for k in keys],
            "results": [[k] + [dict(zip(entries[k]["fields"], row)).get(f) for f in fields]
                        for k in keys for row in entries[k]["results"]],
            "limits": [[k] + [dict(zip(entries[k]["fields"], row)).get(f) for f in fields]
                       for k in keys for row in entries[k].get("limits", [])]}


def unpack(d: dict) -> dict:
    """The record entries of a stored suite."""
    if d.get("format") != SUITE_FORMAT:
        raise ValueError(f"not a stored validation suite of format 2 ({d.get('format')!r})")
    table = d["deps"]
    rows: dict = {}
    for row in d["results"]:
        rows.setdefault(row[0], []).append(row[1:])
    limits: dict = {}
    for row in d.get("limits", []):
        limits.setdefault(row[0], []).append(row[1:])
    out = {}
    for key, version, seconds, idx in d["records"]:
        out[key] = {"format": ENTRY_FORMAT, "key": key, "computed_with": version, "environment": d["environment"],
                    "seconds": seconds, "fields": list(d["fields"]), "results": rows.get(key, []),
                    "limits": limits.get(key, []),
                    "deps": [list(table[i]) for i in idx]}
    return out


def write_stored(entries: dict, keys: Optional[Sequence[str]] = None, path=None, *, root=None) -> Path:
    """Write the stored suite (:data:`STORED_SUITE`, or ``path``): one dependency, one record, one check per line.
    Refused while an alternative of the authors' decisions is in force (``benchmarks.decisions``)."""
    from .decisions import choices, is_default
    if not is_default():
        raise RuntimeError(f"the stored suite holds the defaults of the authors' decisions; in force: {choices()}")
    d = pack(entries, keys)
    big = {k: d.pop(k) for k in ("deps", "records", "results")}
    head = json.dumps(d, indent=1)
    parts = [head[:-2]]
    for k in ("deps", "records", "results"):
        parts.append(f',\n "{k}": [\n' + ",\n".join("  " + json.dumps(r) for r in big[k]) + "\n ]")
    text = "".join(parts) + "\n}\n"
    if path is None:
        cfg = _config(None, root)
        path = Path(cfg["root"]) / STORED_SUITE
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def load_stored(path=None, *, root=None) -> dict:
    """The entries of the stored suite (:data:`STORED_SUITE`, or ``path``); empty when there is none or it has an
    older format."""
    if path is None:
        cfg = _config(None, root)
        if cfg["root"] is None:
            return {}
        path = Path(cfg["root"]) / STORED_SUITE
    try:
        return unpack(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        return {}


def run_suite(keys: Optional[Sequence[str]] = None, *, tier: Optional[str] = None, jobs: int = 1, cache=None,
              stored: bool = True, recompute: bool = False, force: Sequence[str] = (), root=None,
              cfg: Optional[dict] = None, progress: Optional[Callable] = None) -> dict:
    """The validation suite (or the records of ``tier``, or ``keys``): the current records of the stored suite and
    of the cache directory ``cache`` reused, the rest computed in ``jobs`` processes (written to ``cache``).  Returns
    what :func:`~ultrafastq.benchmarks.run_validation_suite` returns, with ``runtime`` (records reused and computed,
    the stale ones with their reasons, run times, wall time) and ``entries``.  ``recompute=True`` computes every
    record, ``force`` these records."""
    cfg = _config(cfg, root)
    t0 = time.perf_counter()
    _prepare(cfg)
    from .decisions import AFFECTED_RECORDS, is_default
    if not is_default():          # alternatives of the authors' decisions: recompute what follows them, cache nothing
        force = tuple(force) + tuple(AFFECTED_RECORDS)
        cache = None
    registry = _object(cfg["validators"])
    stored_entries = load_stored(Path(cfg["root"]) / STORED_SUITE) if cfg["root"] and (stored or tier) else {}
    if keys is None:
        keys = list(registry) if tier is None else tiers(stored_entries, cfg=cfg)[tier]
    keys = list(keys)
    unknown = [k for k in keys if k not in registry]
    if unknown:
        raise KeyError(f"no validators {unknown}")
    from ..citation import note  # what to cite for this session (ultrafastq.cite)
    for k in keys:
        note("record", k)
    candidates: dict = {}
    if not recompute:
        if stored:
            candidates.update({k: e for k, e in stored_entries.items() if k in keys and k not in force})
        if cache is not None:
            candidates.update({k: e for k, e in load_cache(cache).items() if k in keys and k not in force})
    stale = stale_records(candidates, cfg=cfg) if candidates else {}
    reuse = {k: e for k, e in candidates.items() if k not in stale}
    todo = [k for k in keys if k not in reuse]
    cost = {k: e["seconds"] for k, e in {**stored_entries, **candidates}.items()}
    keep = (lambda e: write_entry(cache, e)) if cache is not None else None
    new = compute_records(todo, jobs=jobs, cost=cost, cfg=cfg, progress=progress, on_entry=keep) if todo else {}
    entries = {**reuse, **new}
    suite = assemble(entries, keys, cfg=cfg)
    suite["runtime"] = {"records": len(keys), "tier": tier, "jobs": jobs, "reused": sorted(reuse), "computed": sorted(new),
                        "stale": stale, "record_seconds": {k: entries[k]["seconds"] for k in keys},
                        "computed_seconds": round(sum(new[k]["seconds"] for k in new), 3),
                        "seconds": round(time.perf_counter() - t0, 3)}
    suite["entries"] = entries
    return suite


def tiers(entries: Optional[dict] = None, *, cfg: Optional[dict] = None, root=None) -> dict:
    """The tiers of the suite from the run times of the stored records (seconds on one core): ``heavy`` above
    :data:`HEAVY_SECONDS`; ``quick`` at most :data:`QUICK_SECONDS` with every check of a class in
    :data:`QUICK_CLASSES`; ``full`` every record but the heavy ones (records the stored suite lacks are in ``full``)."""
    cfg = _config(cfg, root)
    _prepare(cfg)
    registry = _object(cfg["validators"])
    if entries is None:
        entries = load_stored(Path(cfg["root"]) / STORED_SUITE) if cfg["root"] else {}
    quick, heavy = [], []
    evidence = None
    if cfg.get("meta"):
        from .dashboard import evidence_class as evidence
    for k in registry:
        e = entries.get(k)
        if e is None:
            continue
        if e["seconds"] > HEAVY_SECONDS:
            heavy.append(k)
        elif e["seconds"] <= QUICK_SECONDS:
            if evidence is None:
                quick.append(k)
                continue
            checks = assemble({k: e}, [k], cfg=cfg)["results"]
            if checks and all(evidence(r) in QUICK_CLASSES for r in checks):
                quick.append(k)
    return {"quick": quick, "full": [k for k in registry if k not in heavy], "heavy": heavy}


def impact(target: str, entries: Optional[dict] = None, *, root=None) -> list:
    """The records that a change of ``target`` would make stale: a module (``ultrafastq.experiment``: any of its
    definitions), a definition (``ultrafastq.experiment:run_experiment``), a data file or a package."""
    if entries is None:
        entries = load_stored(root=root)
    out = []
    for k, e in entries.items():
        for kind, name, _ in e["deps"]:
            mod = name.partition(":")[0]
            if name == target or (kind == "def" and (mod == target or mod.startswith(target + "."))):
                out.append(k)
                break
    return sorted(out)


# ----------------------------------------------------------------------------------------- the command line

def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m ultrafastq.benchmarks.runner record|pack``: a job of the workflow ``validation_suite``."""
    ap = argparse.ArgumentParser(prog="python -m ultrafastq.benchmarks.runner", description=main.__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    a = sub.add_parser("record", help="compute one record in a fresh process and write its entry")
    a.add_argument("key")
    a.add_argument("--out", required=True)
    a.add_argument("--root", default=None)
    a = sub.add_parser("pack", help="write a stored suite from entries (over a base suite, whose other records stay)")
    a.add_argument("--records", nargs="+", required=True)
    a.add_argument("--base", default=None, help="a stored suite whose records the entries replace")
    a.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.step == "record":
        e = compute_records([args.key], root=args.root)[args.key]
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(e) + "\n", encoding="utf-8")
        print(f"{args.key}: {len(e['results'])} checks, {len(e['deps'])} dependencies, {e['seconds']:.1f} s")
        return 0
    entries = load_stored(args.base) if args.base else {}
    order = list(entries)
    for f in args.records:
        e = json.loads(Path(f).read_text(encoding="utf-8"))
        if e["key"] not in entries:
            order.append(e["key"])
        entries[e["key"]] = e
    try:
        registry = _object(VALIDATORS)
        order = [k for k in registry if k in entries] + [k for k in order if k not in registry]
    except ImportError:
        pass
    p = write_stored(entries, order, args.out)
    print(f"{len(order)} records stored in {p}")
    return 0


if __name__ == "__main__":                                  # pragma: no cover
    from ultrafastq.benchmarks.runner import main as _main  # the workers find the tasks under the module's name
    sys.exit(_main())
