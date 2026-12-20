"""The counts and lists that README.md and docs/getting_started.md state, written from their sources: the generated
macros of the papers (paper/numbers.tex: tests, records, checks, namespaces, notebooks, and the registered predictions
in force with how they were scored; paper/environment.tex: the tests the recorded run skipped), the extras of pyproject.toml, and the optional packages that the tutorial sources
import (tools/build_tutorials.py). Each statement is a site: a template whose fields are filled from those sources; in
its document the statement must occur exactly once, with any numbers and any line breaks. Usage:
python tools/gen_documented_counts.py [--check] (--check: 1 when a document is out of date). Run it after
paper/gen_numbers.py has rewritten the macros. Writing the README also writes README.pypi.md, the README with
absolute links that a package index shows (tools/gen_pypi_readme.py)."""
import re
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import tomllib
except ImportError:                                           # Python 3.10
    import tomli as tomllib

#: the extras that the install block of the README shows on lines of their own
SHOWN = ("viz", "qutip", "notebooks", "test", "perf", "chemistry", "gpu")
_NUMBER = r"[\d,]+"
_EXTRAS = r"(?:`\w+`(?:,\s+|\s+and\s+)?)+"
_NOTEBOOKS = r"[\d.,\sand]+"


def macros(*names: str) -> dict:
    """The ``\\newcommand{\\name}{value}`` macros of generated files of ``paper/``, as text (thin spaces removed)."""
    out = {}
    for name in names:
        for line in (ROOT / "paper" / name).read_text(encoding="utf-8").splitlines():
            m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line.strip())
            if m:
                out[m.group(1)] = m.group(2).replace("\\,", "")
    return out


def listed(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def site(template: str, patterns: dict | None = None, **values: str) -> tuple:
    """A statement of a document: ``(pattern, text)``. The text is ``template`` with its ``{fields}`` filled; the
    pattern is the template with a number in place of each field (or the field's own pattern in ``patterns``) and any
    white space in place of each space, so that it finds the statement whatever it says and however it is wrapped."""
    pattern = re.escape(template).replace("\\ ", r"\s+")
    for name in values:
        pattern = pattern.replace(re.escape("{" + name + "}"), (patterns or {}).get(name, _NUMBER))
    return pattern, template.format(**values)


def sites() -> dict:
    """``{file: [(pattern, text), ...]}``: every statement this tool keeps, with its current text."""
    m = macros("numbers.tex", "environment.tex")
    n = {k: f"{int(v)}" for k, v in m.items() if re.fullmatch(r"-?\d+", v)}
    if int(n["nKnownFailures"]) or int(n["nChecksPass"]) != int(n["nChecks"]):
        raise SystemExit("the README says that every check of the suite passes: "
                         f"{n['nChecksPass']} of {n['nChecks']} pass, {n['nKnownFailures']} registered failures")
    builder = runpy.run_path(str(ROOT / "tools" / "build_tutorials.py"), run_name="build_tutorials")
    names = builder["OPTIONAL_PACKAGES"]
    found = {pkg: nbs for pkg, nbs in builder["optional_imports"]().items() if nbs}
    install = ",".join(["notebooks"] + [names[pkg][1] for pkg in found] + ["perf"])
    extras = list(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"])
    others = [e for e in extras if e not in SHOWN and e not in [names[pkg][1] for pkg in found]]
    readme_optional = listed([f"{names[pkg][0]} (extra `{names[pkg][1]}`: {'notebooks ' if i == 0 else ''}{listed(nbs)})"
                              for i, (pkg, nbs) in enumerate(found.items())])
    site_optional = listed([f"{names[pkg][0]} (`{names[pkg][1]}`: {listed(nbs)})" for pkg, nbs in found.items()])
    optional_readme = r"\w+\s+\(extra\s+`\w+`:\s+notebooks\s+" + _NOTEBOOKS + r"\)(?:(?:,|\s+and)\s+\w+\s+\(extra\s+`\w+`:\s+" + _NOTEBOOKS + r"\))*"
    optional_site = r"\w+\s+\(`\w+`:\s+" + _NOTEBOOKS + r"\)(?:(?:,|\s+and)\s+\w+\s+\(`\w+`:\s+" + _NOTEBOOKS + r"\))*"
    readme = [
        site("badge/tests-{tests}%20collected", tests=n["nTests"]),
        site("Its {namespaces} namespaces share", namespaces=n["nNamespaces"]),
        site("tutorials ({notebooks} notebooks in all)", notebooks=n["nTutorials"]),
        site('pip install -e ".[{install}]"   # every package', {"install": r"notebooks,[\w,]+"}, install=install),
        site("import an optional package: {optional}. Numba", {"optional": optional_readme}, optional=readme_optional),
        site("The other extras are {extras} (`pyproject.toml`).", {"extras": _EXTRAS}, extras=listed([f"`{e}`" for e in others])),
        site("**The validation suite:** {records} records with {checks} checks", records=n["nRecords"], checks=f"{int(n['nChecks']):,}"),
        site("all {passing} pass. Beside the checks the suite reports {limits} "
             "limits of validity", passing=f"{int(n['nChecksPass']):,}", limits=n["nLimits"]),
        site("**Registered predictions:** {all} predictions, each registered with a hash of its text, value and uncertainty budget; "
             "{live} are in force (not superseded) and {open} of them are open. The {scored} scored ones are scored against the "
             "library's own computations, none against an experiment: {prospective} after their registration, and {retro} were "
             "registered after the result that scores them was stored.", all=n["nPredictions"], live=n["nPredictionsInForce"],
             open=n["nPredictionsOpen"], scored=n["nPredictionsScoredInForce"], prospective=n["nPredictionsProspective"],
             retro=n["nPredictionsRetroactive"]),
        site("the eleven chapters, {notebooks} notebooks stored", notebooks=n["nTutorials"]),
        site("fast tier ({fast}) + property tier ({property}); {tests} with the slow tiers", fast=n["nTestsFast"],
             property=n["nTestsProperty"], tests=n["nTests"]),
        site("skipped {skipped} tests of the default run", skipped=n["testRunSkipped"]),
        site("the collected count ({tests})", tests=n["nTests"]),
    ]
    started = [
        site("the extras are listed in `pyproject.toml` ({extras}).", {"extras": _EXTRAS}, extras=listed([f"`{e}`" for e in extras])),
        site("extra: {optional}, and the 3D TDSE", {"optional": optional_site}, optional=site_optional),
        site('python -m pip install -e ".[{install}]"', {"install": r"notebooks,[\w,]+"}, install=install),
    ]
    return {ROOT / "README.md": readme, ROOT / "docs" / "getting_started.md": started}


def _flow(text: str) -> str:
    """``text`` with every run of white space as one space."""
    return re.sub(r"\s+", " ", text)


def rewritten(text: str, pairs: list, where: str = "") -> str:
    """``text`` with every site brought to its current statement. A site whose statement already says so keeps its
    line breaks; a site that does not occur exactly once is an error: the document was reworded and this tool must
    follow."""
    for pattern, new in pairs:
        found = list(re.finditer(pattern, text))
        if len(found) != 1:
            raise SystemExit(f"gen_documented_counts: {where}: {len(found)} occurrences of the statement {new!r}")
        if _flow(found[0].group(0)) != _flow(new):
            text = text[:found[0].start()] + new + text[found[0].end():]
    return text


def updated() -> dict:
    """``{file: text}`` with every site rewritten."""
    return {path: rewritten(path.read_text(encoding="utf-8"), pairs, path.relative_to(ROOT).as_posix()) for path, pairs in sites().items()}


def main(check: bool = False) -> int:
    files = updated()
    stale = [p.relative_to(ROOT).as_posix() for p, t in files.items() if p.read_text(encoding="utf-8") != t]
    if check:
        print("documented counts: " + ("current" if not stale else "stale: " + ", ".join(stale)))
        return 1 if stale else 0
    for p, t in files.items():
        p.write_text(t, encoding="utf-8")
    print("wrote " + ", ".join(p.relative_to(ROOT).as_posix() for p in files) + (f" ({', '.join(stale)} changed)" if stale else " (no change)"))
    # the package's description on a package index is the README with absolute links: it follows every change of it
    return int(runpy.run_path(str(ROOT / "tools" / "gen_pypi_readme.py"), run_name="gen_pypi_readme")["main"]([]))


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
