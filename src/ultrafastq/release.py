# SPDX-License-Identifier: MIT
"""Release engineering.

A release writes its version into several files, its distributions must hold every file the library reads, and the
library must say where it reaches outside the installed package into a checkout of the repository.  This module does
the three for the release workflow (``.github/workflows/release.yml``), the checklist (``RELEASE.md``), the command
line (``ultrafastq release ...``) and the tests.

* :data:`VERSION_SITES`: the files and patterns that carry the version.  :func:`check_versions` reads them all, with
  the changelog entry of the version and the release date of ``CITATION.cff``, and lists every disagreement (and, for
  a tag, whether the tag names the version).  :func:`bump_version` rewrites them in one step, refuses a version that is
  not higher, sets the release date and can insert the changelog entry.
* :func:`check_metadata`: the repository URL, the licence, the title and the supported Python versions agree across
  ``pyproject.toml``, ``CITATION.cff``, ``.zenodo.json``, ``LICENSE``, the README and the CI matrix.
* :func:`release_notes`: the changelog entry of a version, for the release page.
* :func:`package_data_report`: every data file under ``src/ultrafastq`` against the ``package-data`` globs of
  ``pyproject.toml``, and the ``py.typed`` marker.
* :data:`REPOSITORY_PATHS`: every place where the library reads or writes a file of the checkout outside the package
  (``docs/``, ``tests/``), with its role.  A test finds every such place in the source and asserts that the registry
  names it, so that an installed wheel never depends on a checkout without saying so.
* :func:`dist_check`: builds the sdist and the wheel, checks their metadata and contents, and with ``install=True``
  installs the wheel into a new virtual environment and runs a smoke test there (imports, the command, and validators
  that read the package's data).
* :func:`environment`: the versions of Python, of the dependencies and of the optional packages, from the installed
  distributions' metadata (no optional package is imported).
* :data:`LOCKS`, :func:`lock_command` and :func:`lock_report`: the locked
  environments in ``requirements/`` (Python 3.12 on x86-64 Linux, every pin with its hashes), how each is regenerated
  with uv (``tools/update_locks.py``), and the check that each pins every requirement of its extras within its
  specifier; ``dist_check(lock=...)`` installs a locked environment with ``--require-hashes`` before the wheel.
"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["VersionSite", "VERSION_SITES", "REPOSITORY_PATHS", "SMOKE_RECORDS", "OPTIONAL_DISTRIBUTIONS", "LOCKS",
           "LOCK_PYTHON", "LOCK_PLATFORM", "lock_command", "lock_report", "default_root",
           "parse_version", "read_versions", "check_versions", "check_metadata", "bump_version", "release_notes",
           "package_data_report",
           "repository_path_sites", "dist_check", "environment"]


@dataclass(frozen=True)
class VersionSite:
    """A file of the checkout that carries the version: the path, a pattern whose group ``v`` is the version, what the
    site is, and how many times the pattern occurs."""
    path: str
    pattern: str
    what: str
    count: int = 1


VERSION_SITES: tuple = (
    VersionSite("src/ultrafastq/__init__.py", r'(?m)^__version__ = "(?P<v>[^"]+)"', "the version of the package"),
    VersionSite("pyproject.toml", r'(?m)^version = "(?P<v>[^"]+)"', "the version of the distribution"),
    VersionSite("CITATION.cff", r"(?m)^version: (?P<v>\S+)", "the version of the citation"),
    VersionSite("README.md", r"badge/version-(?P<v>\d[0-9A-Za-z.]*)-blue", "the version badge of the README"),
    VersionSite("README.md", r"version = \{(?P<v>[^}]+)\}", "the BibTeX entry of the README"),
    VersionSite("packages/ultrafastq-positivep/pyproject.toml", r'"ultrafastq>=(?P<v>[^"]+)"',
                "the library version the positive-P package requires (released with the library)"),
    VersionSite("packages/ultrafastq-tensornet/pyproject.toml", r'"ultrafastq>=(?P<v>[^"]+)"',
                "the library version the tensor-network package requires (released with the library)"),
)
_CITATION_DATE = r"(?m)^date-released: (?P<d>\S+)"
_CHANGELOG_HEAD = r"(?m)^## \[(?P<v>[^\]]+)\] — (?P<d>\d{4}-\d{2}-\d{2})"

#: Every place where the library reaches outside the installed package into a checkout: (module path relative to the
#: package, a marker that occurs on the line) -> (role, reason).  Roles: ``document`` (a generated document of the
#: checkout is written or read; an installed package has none, and the function is a repository tool), ``fallback``
#: (the checkout's copy is read when it exists and the package's copy otherwise), ``checkout`` (release tooling that
#: operates on a checkout).
REPOSITORY_PATHS: dict = {
    ("api_stability.py", '"tests", "api_snapshot.json"'): ("document", "the committed public-API snapshot of the tests"),
    ("benchmarks/certificate_policy.py", "DOCS_DATA = "): ("document", "the audit of the papers' expensive numbers reads "
                                                           "their stored convergence data in docs/data; without a "
                                                           "checkout the items that need them are left out"),
    ("benchmarks/report.py", "_REPO = "): ("document", "the validation report and the evidence change log of the release"),
    ("benchmarks/evidence.py", "SNAPSHOT_DIR = "): ("document", "the evidence snapshots of the releases (docs/evidence)"),
    ("benchmarks/claims.py", "repository_counts(Path(__file__)"): ("document", "the counts of the checkout that the "
                                                                    "papers quote (source and test lines)"),
    ("benchmarks/acquisition.py", "OFFERS_DIR = "): ("document", "the generated offers (docs/offers)"),
    ("benchmarks/independent_codes.py", "_REPO = "): ("document", "the stored external references named by path; "
                                                      "without a checkout the comparison reports them as absent"),
    ("benchmarks/evidence_gates.py", "_ROOT = "): ("document", "the generated gates and catalogue (docs/)"),
    ("benchmarks/records_methods.py", "_DOCS = "): ("fallback", "the stored outputs of the documentation scripts: "
                                                   "the checkout's copy, else the package's; the 3D spectra of "
                                                   "hydrogen (docs/data/tdse3d) only in a checkout, whose checks are "
                                                   "skipped or left out without one"),
    ("release.py", "parents[2]"): ("checkout", "the checkout that holds this package, when there is one"),
    ("viz/testing.py", "REPOSITORY = "): ("document", "the checkout of the visual layer's baseline images "
                                                     "(tests/data/viz) and their record, of the gallery's examples (run "
                                                     "from its root) and of the README's figure; without a checkout the "
                                                     "pixel comparisons are skipped with that reason (the "
                                                     "checkout's root)"),
}

#: Validators that read the package's data (tabulated data, uqdata datasets, protocols, stored references and run
#: data), run by the smoke test of an installed wheel.
SMOKE_RECORDS: tuple = ("spasibko2017", "heimerl2024", "molecules", "tdse3d_saturation", "tdse3d_clamp_factor",
                       "quantum_driver_bunching", "photoelectron_plateau_3d", "independent_codes")

#: The optional distributions of the extras of ``pyproject.toml``, as ``ultrafastq version`` reports them.
OPTIONAL_DISTRIBUTIONS: tuple = ("qutip", "thewalrus", "strawberryfields", "numba", "joblib", "jax", "pyscf", "h5py",
                                 "PyYAML", "pint", "matplotlib", "pytest", "hypothesis")

#: The locked environments of ``requirements/``: name -> (extras of pyproject.toml, further input files, what the
#: environment is for).
LOCKS: dict = {
    "core": ((), (), "the package alone"),
    "test": (("test", "viz"), (), "the fast and property tiers, with the visual layer's baselines"),
    "validation": (("test", "validation", "perf", "io", "chemistry", "viz"), (), "the full test tier (the visual "
                                                                                "baselines included) and the "
                                                                                "validation suite; the CPU image"),
    "paper": (("test", "validation", "perf", "io", "chemistry", "viz"), (), "the paper build; the TeX image"),
    "docs": (("docs", "validation", "perf", "io", "chemistry"), (), "the documentation: the site, and the notebooks "
                                                                   "with the optional engines they use"),
    "dev": (("dev",), (), "development"),
    "workflows": (("workflows",), (), "the workflows (Snakemake with its SLURM executor)"),
    "cuda": (("test", "validation", "perf", "io", "chemistry"), ("requirements/cuda.in",), "the CUDA image (JAX and CuPy)"),
}
LOCK_PYTHON, LOCK_PLATFORM = "3.12", "x86_64-manylinux_2_28"

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?$")


def default_root() -> Path:
    """The checkout that holds this package (``src/ultrafastq`` inside it); an installed package has none."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "pyproject.toml").is_file() or not (root / "src" / "ultrafastq").is_dir():
        raise FileNotFoundError("ultrafastq is not running from a checkout of the repository: pass the root explicitly")
    return root


def _root(root) -> Path:
    return Path(root).resolve() if root is not None else default_root()


def parse_version(v: str) -> tuple:
    """``MAJOR.MINOR.PATCH`` with an optional ``a``/``b``/``rc`` pre-release, as a tuple that orders releases (a
    pre-release sorts before its final release)."""
    m = _VERSION_RE.match(v.strip().removeprefix("v"))
    if not m:
        raise ValueError(f"not a release version: {v!r} (MAJOR.MINOR.PATCH, optionally aN, bN or rcN)")
    major, minor, patch, pre, n = m.groups()
    rank = {"a": 0, "b": 1, "rc": 2, None: 3}[pre]
    return int(major), int(minor), int(patch), rank, int(n or 0)


def read_versions(root=None) -> list:
    """Every version site of the checkout with the values found there."""
    root = _root(root)
    out = []
    for s in VERSION_SITES:
        p = root / s.path
        values = re.findall(s.pattern, p.read_text(encoding="utf-8")) if p.is_file() else []
        out.append({"path": s.path, "what": s.what, "values": values, "expected_count": s.count, "exists": p.is_file()})
    return out


def check_versions(root=None, tag: Optional[str] = None) -> dict:
    """The version of the checkout (``src/ultrafastq/__init__.py``) against every other site, the changelog entry and
    the release date.  ``problems`` lists every disagreement; it is empty for a releasable checkout."""
    root = _root(root)
    sites = read_versions(root)
    version = sites[0]["values"][0] if sites[0]["values"] else None
    problems = []
    for s in sites:
        if not s["exists"]:
            problems.append(f"{s['path']}: missing ({s['what']})")
        elif len(s["values"]) != s["expected_count"]:
            problems.append(f"{s['path']}: {len(s['values'])} occurrences of {s['what']}, expected {s['expected_count']}")
        elif any(v != version for v in s["values"]):
            problems.append(f"{s['path']}: {s['what']} is {', '.join(s['values'])}, not {version}")
    log = (root / "CHANGELOG.md").read_text(encoding="utf-8") if (root / "CHANGELOG.md").is_file() else ""
    heads = re.findall(_CHANGELOG_HEAD, log)
    changelog_date = next((d for v, d in heads if v == version), None)
    if not heads or heads[0][0] != version:
        problems.append(f"CHANGELOG.md: the latest entry is {heads[0][0] if heads else 'none'}, not {version}")
    cff = (root / "CITATION.cff").read_text(encoding="utf-8") if (root / "CITATION.cff").is_file() else ""
    m = re.search(_CITATION_DATE, cff)
    citation_date = m.group("d") if m else None
    if changelog_date and citation_date != changelog_date:
        problems.append(f"CITATION.cff: date-released is {citation_date}, the changelog dates {version} {changelog_date}")
    if tag is not None and tag.removeprefix("refs/tags/") != f"v{version}":
        problems.append(f"the tag {tag} does not name the version v{version}")
    try:
        parse_version(version or "")
    except ValueError as e:
        problems.append(str(e))
    return {"version": version, "sites": sites, "changelog_date": changelog_date, "citation_date": citation_date,
            "tag": tag, "problems": problems}


def check_metadata(root=None) -> dict:
    """The metadata that several files repeat: the repository URL (``pyproject.toml`` Homepage, ``CITATION.cff``
    repository-code, the clone command and the BibTeX entry of the README), the licence (``pyproject.toml``,
    ``CITATION.cff``, ``.zenodo.json``, ``LICENSE``), the title (``CITATION.cff``, ``.zenodo.json``) and the supported
    Python versions (the classifiers of ``pyproject.toml`` and the test matrix of ``.github/workflows/ci.yml``).
    ``problems`` lists every disagreement."""
    import json
    root = _root(root)
    py = _toml(root / "pyproject.toml")["project"]
    url = py.get("urls", {}).get("Homepage", "")
    cff = (root / "CITATION.cff").read_text(encoding="utf-8")
    readme = (root / "README.md").read_text(encoding="utf-8")
    zen = json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))
    problems = []

    def field(pattern, text):
        m = re.search(pattern, text, re.M)
        return m.group(1).strip().strip('"') if m else None
    urls = {"CITATION.cff": field(r"^repository-code: (.+)$", cff),
            "README.md (clone)": field(r"git clone (\S+?)(?:\.git)?\s", readme),
            "README.md (BibTeX)": field(r"^\s*url\s*=\s*\{([^}]+)\}", readme)}
    problems += [f"{k}: the repository URL is {v}, not {url}" for k, v in urls.items() if v != url]
    lic = py.get("license")
    licences = {"CITATION.cff": field(r"^license: (\S+)", cff), ".zenodo.json": zen.get("license"),
                "LICENSE": "MIT" if (root / "LICENSE").read_text(encoding="utf-8").startswith("MIT License") else "?"}
    if not isinstance(lic, str):
        problems.append("pyproject.toml: the licence is not an SPDX expression")
    problems += [f"{k}: the licence is {v}, not {lic}" for k, v in licences.items() if v != lic]
    title = field(r"^title: (.+)$", cff)
    if zen.get("title") != title:
        problems.append(".zenodo.json: the title differs from CITATION.cff")
    classifiers = sorted(c.split(":: ")[-1] for c in py.get("classifiers", [])
                         if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c))
    ci = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    m = re.search(r"python-version: \[([^\]]+)\]", ci)
    matrix = sorted(x.strip().strip('"') for x in m.group(1).split(",")) if m else []
    if classifiers != matrix:
        problems.append(f"the Python classifiers {classifiers} differ from the CI matrix {matrix}")
    floor = field(r'^requires-python = "(.+)"', (root / "pyproject.toml").read_text(encoding="utf-8"))
    if classifiers and floor != f">={classifiers[0]}":
        problems.append(f"requires-python {floor} differs from the lowest classifier {classifiers[0]}")
    return {"url": url, "licence": lic, "title": title, "python": classifiers, "problems": problems}


def bump_version(new: str, root=None, date: Optional[str] = None, changelog_entry: Optional[str] = None,
                 dry_run: bool = False) -> dict:
    """Write version ``new`` into every version site and the release date into ``CITATION.cff`` (today, UTC, unless
    ``date`` is given); with ``changelog_entry``, insert it above the latest entry of ``CHANGELOG.md`` (it must start
    with the heading ``## [new] — date``).  Refuses a version that is not higher than the current one.  Returns the
    files changed and :func:`check_versions` of the result (``dry_run`` writes nothing)."""
    root = _root(root)
    cur = check_versions(root)["version"]
    if parse_version(new) <= parse_version(cur):
        raise ValueError(f"{new} is not higher than the current version {cur}")
    date = date or datetime.now(timezone.utc).date().isoformat()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError(f"the date must be YYYY-MM-DD, not {date!r}")
    texts: dict = {}

    def text(path):
        if path not in texts:
            texts[path] = (root / path).read_text(encoding="utf-8")
        return texts[path]

    for s in VERSION_SITES:
        def sub(m, s=s):
            a, b = m.span("v")
            return m.group(0)[:a - m.start()] + new + m.group(0)[b - m.start():]
        texts[s.path] = re.sub(s.pattern, sub, text(s.path))
    texts["CITATION.cff"] = re.sub(_CITATION_DATE, f"date-released: {date}", text("CITATION.cff"))
    if changelog_entry is not None:
        head = f"## [{new}] — {date}"
        if not changelog_entry.startswith(head):
            raise ValueError(f"the changelog entry must start with {head!r}")
        log = text("CHANGELOG.md")
        m = re.search(_CHANGELOG_HEAD, log)
        k = m.start() if m else len(log)
        texts["CHANGELOG.md"] = log[:k] + changelog_entry.rstrip("\n") + "\n\n" + log[k:]
    changed = [p for p, t in texts.items() if t != (root / p).read_text(encoding="utf-8")]
    if not dry_run:
        for p in changed:
            (root / p).write_text(texts[p], encoding="utf-8")
    return {"from": cur, "to": new, "date": date, "changed": sorted(changed), "dry_run": dry_run,
            "check": None if dry_run else check_versions(root)}


def release_notes(version: Optional[str] = None, root=None) -> str:
    """The changelog entry of ``version`` (default: the checkout's version), heading included."""
    root = _root(root)
    version = version or check_versions(root)["version"]
    log = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    heads = list(re.finditer(_CHANGELOG_HEAD, log))
    for i, m in enumerate(heads):
        if m.group("v") == version:
            end = heads[i + 1].start() if i + 1 < len(heads) else len(log)
            return log[m.start():end].rstrip() + "\n"
    raise KeyError(f"CHANGELOG.md has no entry for {version}")


def _toml(path: Path) -> dict:
    try:
        import tomllib
    except ImportError:                                    # Python 3.10: the dev and test extras install tomli
        import tomli as tomllib
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _matches(rel: str, pattern: str) -> bool:
    """setuptools' package-data globs: relative to the package directory, ``*`` does not cross a directory."""
    if "**" in pattern:
        return fnmatch.fnmatchcase(rel, pattern)
    a, b = rel.split("/"), pattern.split("/")
    return len(a) == len(b) and all(fnmatch.fnmatchcase(x, y) for x, y in zip(a, b))


def package_data_report(root=None) -> dict:
    """Every data file under ``src/ultrafastq`` (anything but Python sources and caches) against the package-data
    globs of ``pyproject.toml``: ``uncovered`` lists those a wheel would leave out."""
    root = _root(root)
    globs = _toml(root / "pyproject.toml").get("tool", {}).get("setuptools", {}).get("package-data", {})
    src = root / "src"
    files, uncovered = [], []
    for dirpath, dirnames, filenames in os.walk(src / "ultrafastq"):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if fn.endswith((".py", ".pyc")):
                continue
            path = Path(dirpath) / fn
            files.append(path.relative_to(src).as_posix())
            pkg = Path(dirpath)                               # the deepest package (directory with __init__.py) holding it
            while not (pkg / "__init__.py").is_file():
                pkg = pkg.parent
            name = pkg.relative_to(src).as_posix().replace("/", ".")
            rel = path.relative_to(pkg).as_posix()
            if not any(_matches(rel, g) for g in globs.get(name, [])):
                uncovered.append(path.relative_to(src).as_posix())
    return {"files": sorted(files), "uncovered": sorted(uncovered),
            "py_typed": (src / "ultrafastq" / "py.typed").is_file() and "py.typed" in globs.get("ultrafastq", [])}


_LEAVES_PACKAGE = re.compile(r"parents\[[2-9]\]|\"\.\.\", \"\.\.\", \"\.\.\"|dirname\(os\.path\.dirname\(os\.path\.dirname|"
                             r"\.parent\.parent\.parent")


def repository_path_sites(package_dir=None) -> list:
    """Every line of the library's source that builds a path outside the package (a ``parents`` index of two or
    more, three ``..`` or three nested ``dirname``), as (module path relative to the package, line number, line,
    registered role or None)."""
    pkg = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    out = []
    for path in sorted(pkg.rglob("*.py")):
        rel = path.relative_to(pkg).as_posix()
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _LEAVES_PACKAGE.search(line) and not line.lstrip().startswith("#"):
                role = next((r for (f, marker), (r, _) in REPOSITORY_PATHS.items() if f == rel and marker in line), None)
                out.append((rel, i, line.strip(), role))
    return out


def _run(cmd: Sequence[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), capture_output=True, text=True, **kw)


_SMOKE = """
import importlib, json, sys, time
import ultrafastq
from ultrafastq.api_stability import INFRASTRUCTURE, LAYERS
names = sorted({n for v in LAYERS.values() for n in v} | set(INFRASTRUCTURE))
failed = []
for n in names:
    try:
        importlib.import_module("ultrafastq." + n)
    except Exception as e:  # noqa: BLE001
        failed.append(f"{n}: {type(e).__name__}: {e}")
try:                                       # the short import name: the same package and modules
    import ufq
    import ufq.viz
    if ufq is not ultrafastq or ufq.viz is not importlib.import_module("ultrafastq.viz"):
        failed.append("ufq: not the package ultrafastq")
except Exception as e:  # noqa: BLE001
    failed.append(f"ufq: {type(e).__name__}: {e}")
from ultrafastq.benchmarks import run_validation_suite
from ultrafastq.benchmarks.validation import KNOWN_FAILURES
t = time.time()
s = run_validation_suite(keys=json.loads(sys.argv[1]))
bad = [f"{r.benchmark}/{r.check}" for r in s["results"] if not r.passed and (r.benchmark, r.check) not in KNOWN_FAILURES]
print(json.dumps({"version": ultrafastq.__version__, "location": ultrafastq.__file__, "imports_failed": failed,
                  "checks": s["n_total"], "failed_checks": bad, "seconds": round(time.time() - t, 1)}))
"""


def _relative_links(markdown: str) -> list:
    """The relative link and image targets of a Markdown text outside fenced code.  On a package index, which shows a
    description away from its repository, each of them leads nowhere."""
    found, fenced = [], False
    for line in markdown.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced:
            found += [t for t in re.findall(r"\]\(([^)\s]+)\)", line)
                      if not re.match(r"(?:[A-Za-z][A-Za-z0-9+.-]*:|#|//)", t)]
    return found


def dist_check(root=None, outdir=None, install: bool = False, extras: Sequence[str] = ("validation",),
               records: Sequence[str] = SMOKE_RECORDS, python: Optional[str] = None, lock: Optional[str] = None,
               venv_python: Optional[str] = None) -> dict:
    """Build the sdist and the wheel of a checkout and check them.

    The build (``python -m build``) must succeed without warnings from the build back-end; both distributions carry
    the checkout's version; the wheel holds every data file of the package and ``py.typed``, the console script and
    no tests or documents, and the short import name ``ufq``; its description, which a package index shows away from
    the repository, has no relative link; ``twine check`` passes when twine is installed.  With ``install=True`` the wheel is
    installed into a new virtual environment under ``outdir`` (with ``extras``, or with ``lock``: the locked
    environment installed with ``--require-hashes`` and then the wheel without dependencies; ``venv_python`` is the
    interpreter of that environment, by default the one that builds), where every namespace must import (and
    ``ufq`` be the package itself),
    ``ultrafastq version`` must run, and the validators ``records`` (which read the package's data) must pass.
    ``problems`` lists every failure."""
    import json
    import tempfile
    import zipfile
    root = _root(root)
    python = python or sys.executable
    outdir = Path(outdir) if outdir is not None else Path(tempfile.mkdtemp(prefix="ultrafastq-dist-"))
    outdir.mkdir(parents=True, exist_ok=True)
    version = check_versions(root)["version"]
    problems, warnings = [], []
    b = _run([python, "-m", "build", "--outdir", str(outdir / "dist"), str(root)])
    report: dict = {"version": version, "outdir": str(outdir), "problems": problems, "warnings": warnings}
    if b.returncode != 0:
        problems.append("the build failed: " + (b.stderr or b.stdout)[-2000:])
        return report
    warnings += sorted({ln.strip() for ln in (b.stdout + b.stderr).splitlines() if ln.strip().startswith("WARNING")})
    problems += [f"build warning: {w}" for w in warnings]
    wheel = outdir / "dist" / f"ultrafastq-{version}-py3-none-any.whl"
    sdist = outdir / "dist" / f"ultrafastq-{version}.tar.gz"
    for p in (wheel, sdist):
        if not p.is_file():
            problems.append(f"missing {p.name}")
    if problems:
        return report
    report.update({"wheel": str(wheel), "sdist": str(sdist), "wheel_bytes": wheel.stat().st_size,
                   "sdist_bytes": sdist.stat().st_size})
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        meta = z.read(f"ultrafastq-{version}.dist-info/METADATA").decode()
        eps = z.read(f"ultrafastq-{version}.dist-info/entry_points.txt").decode() \
            if f"ultrafastq-{version}.dist-info/entry_points.txt" in names else ""
    if f"\nVersion: {version}\n" not in meta:
        problems.append("the wheel's metadata does not carry the version")
    if "License-Expression: MIT" not in meta:
        problems.append("the wheel's metadata has no SPDX licence expression")
    relative = _relative_links(meta.partition("\n\n")[2])
    if relative:
        problems.append(f"the wheel's description has {len(relative)} relative links, which lead nowhere on a package "
                        f"index (python tools/gen_pypi_readme.py): {relative[:5]}")
    if "ultrafastq = ultrafastq.cli:main" not in eps:
        problems.append("the wheel has no console script ultrafastq")
    data = package_data_report(root)
    missing = [f for f in data["files"] if f not in names]
    if missing:
        problems.append(f"{len(missing)} data files are not in the wheel: {missing[:5]}")
    if "ultrafastq/py.typed" not in names:
        problems.append("the wheel has no py.typed")
    if "ufq/__init__.py" not in names:
        problems.append("the wheel has no ufq, the short import name")
    stray = sorted(n for n in names if n.startswith(("tests/", "docs/")))
    if stray:
        problems.append(f"the wheel holds files outside the package: {stray[:5]}")
    report["wheel_files"] = len(names)
    t = _run([python, "-m", "twine", "check", str(wheel), str(sdist)])
    report["twine"] = "passed" if t.returncode == 0 else ("not installed" if "No module named" in t.stderr else "failed")
    if report["twine"] == "failed":
        problems.append("twine check failed: " + (t.stdout + t.stderr)[-1000:])
    if install:
        venv = outdir / "venv"
        clean = dict(os.environ)                           # a PYTHONPATH would leak the checkout into the environment
        clean.pop("PYTHONPATH", None)
        v = _run([venv_python or python, "-m", "venv", str(venv)], env=clean)
        bindir = venv / ("Scripts" if os.name == "nt" else "bin")
        vpy = bindir / ("python.exe" if os.name == "nt" else "python")
        if v.returncode != 0:
            problems.append("could not create the virtual environment: " + v.stderr[-500:])
            return report
        if lock:
            lp = Path(lock) if Path(lock).is_absolute() else root / lock
            p = _run([str(vpy), "-m", "pip", "install", "--quiet", "--require-hashes", "--no-deps", "-r", str(lp)], env=clean)
            if p.returncode != 0:
                problems.append(f"the locked environment {lock} did not install: " + (p.stdout + p.stderr)[-1500:])
                return report
            report["lock"] = str(lock)
            p = _run([str(vpy), "-m", "pip", "install", "--quiet", "--no-deps", str(wheel)], env=clean)
        else:
            spec = f"{wheel}[{','.join(extras)}]" if extras else str(wheel)
            p = _run([str(vpy), "-m", "pip", "install", "--quiet", spec], env=clean)
        if p.returncode != 0:
            problems.append("the wheel did not install: " + (p.stdout + p.stderr)[-1500:])
            return report
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        env.pop("PYTHONPATH", None)
        c = _run([str(bindir / ("ultrafastq.exe" if os.name == "nt" else "ultrafastq")), "version"], env=env)
        report["command"] = c.stdout.strip().splitlines()[:1]
        if c.returncode != 0 or not c.stdout.startswith(f"ultrafastq {version}"):
            problems.append("ultrafastq version failed in the installed environment: " + (c.stdout + c.stderr)[-500:])
        s = _run([str(vpy), "-I", "-c", _SMOKE, json.dumps(list(records))], env=env, cwd=str(outdir))
        try:
            smoke = json.loads(s.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            problems.append("the smoke test failed: " + (s.stdout + s.stderr)[-2000:])
            return report
        report["smoke"] = smoke
        if not smoke["location"].startswith(str(venv)):
            problems.append(f"the smoke test imported {smoke['location']}, not the installed wheel")
        if smoke["imports_failed"]:
            problems.append(f"namespaces that do not import from the wheel: {smoke['imports_failed']}")
        if smoke["failed_checks"]:
            problems.append(f"checks that fail from the wheel: {smoke['failed_checks']}")
    return report


def lock_command(name: str) -> list:
    """The uv command that writes ``requirements/<name>.txt``, run from the root of the checkout."""
    extras, inputs, _ = LOCKS[name]
    cmd = ["uv", "pip", "compile", "pyproject.toml", *inputs]
    for e in extras:
        cmd += ["--extra", e]
    return cmd + ["--python-version", LOCK_PYTHON, "--python-platform", LOCK_PLATFORM, "--generate-hashes",
                  "-o", f"requirements/{name}.txt"]


def _pins(text: str) -> dict:
    """``name==version`` pins of a lock file with the number of hashes of each, names normalized (PEP 503)."""
    pins, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;\\]+)", line)
        if m:
            cur = re.sub(r"[-_.]+", "-", m.group(1)).lower()
            pins[cur] = {"version": m.group(2), "hashes": 0}
        elif cur and "--hash=sha256:" in line:
            pins[cur]["hashes"] += line.count("--hash=sha256:")
    return pins


def lock_report(root=None) -> dict:
    """Every locked environment of :data:`LOCKS`: the file exists, was written by :func:`lock_command` (its uv header
    names the command), pins every package with at least one hash, and pins each requirement of its extras (for
    Python 3.12 on Linux) within the requirement's specifier.  ``problems`` lists every failure."""
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    root = _root(root)
    project = _toml(root / "pyproject.toml")["project"]
    env = dict(default_environment(), python_version=LOCK_PYTHON, python_full_version=LOCK_PYTHON + ".0",
               sys_platform="linux", platform_system="Linux", platform_machine="x86_64", os_name="posix")
    problems, locks = [], {}
    for name, (extras, inputs, what) in LOCKS.items():
        path = root / "requirements" / f"{name}.txt"
        if not path.is_file():
            problems.append(f"requirements/{name}.txt is missing ({what})")
            continue
        text = path.read_text(encoding="utf-8")
        if " ".join(lock_command(name)) not in text[:2000]:
            problems.append(f"requirements/{name}.txt was not written by: {' '.join(lock_command(name))}")
        pins = _pins(text)
        unhashed = sorted(k for k, v in pins.items() if v["hashes"] == 0)
        if unhashed:
            problems.append(f"requirements/{name}.txt pins without hashes: {unhashed[:5]}")
        reqs = list(project.get("dependencies", []))
        for e in extras:
            reqs += project.get("optional-dependencies", {}).get(e, [])
        for inp in inputs:
            reqs += [ln.strip() for ln in (root / inp).read_text(encoding="utf-8").splitlines()
                     if ln.strip() and not ln.strip().startswith("#")]
        for spec in reqs:
            req = Requirement(spec)
            if req.marker is not None and not req.marker.evaluate(env):
                continue
            key = re.sub(r"[-_.]+", "-", req.name).lower()
            if key not in pins:
                problems.append(f"requirements/{name}.txt does not pin {req.name} ({spec})")
            elif pins[key]["version"] not in req.specifier:
                problems.append(f"requirements/{name}.txt pins {req.name}=={pins[key]['version']}, outside {req.specifier}")
        locks[name] = {"pins": len(pins), "what": what}
    return {"python": LOCK_PYTHON, "platform": LOCK_PLATFORM, "locks": locks, "problems": problems}


def environment() -> dict:
    """The versions of the library, Python, NumPy and SciPy, and of every optional distribution (None when absent),
    with the platform and the thread settings, read from the installed distributions' metadata."""
    import platform
    from importlib import metadata

    from . import __version__

    def version_of(dist):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return None
    return {"ultrafastq": __version__, "python": platform.python_version(), "implementation": platform.python_implementation(),
            "numpy": version_of("numpy"), "scipy": version_of("scipy"),
            "optional": {d: version_of(d) for d in OPTIONAL_DISTRIBUTIONS},
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})", "cpus": os.cpu_count(),
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                       "NUMBA_NUM_THREADS")}}
