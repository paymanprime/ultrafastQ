# SPDX-License-Identifier: MIT
"""Paper-reproduction gallery generator and benchmark residual dashboard (H.3).

:func:`reproduction_gallery` writes one runnable script per benchmark
record: it runs the record's validation checks, prints measured versus
published values with pulls, overlays a digitized curve when the user has
attached one (``docs/reproductions/digitized/<key>.csv`` with columns
``x,y[,yerr]``, see :func:`ultrafastq.benchmarks.load_digitized_csv`), and
plots the comparison.  No digitized curve ships with the library; the
scripts state so.

:func:`residual_dashboard` tabulates the pulls/residuals of all validation
checks, appends them (with version and timestamp) to a JSON history file
and flags regressions: checks whose absolute pull grew by more than one
since the previous entry, or whose status flipped.

:func:`suite_counts` and :func:`repository_counts` are the one mapping from
the validation suite and the source checkout to the counts the documents
quote (``\nChecks``, ``\nAnalytic``, ``\nTests``, ``\nSymbols``, …);
``gen_numbers.py`` writes them to ``numbers.tex`` and
:func:`documented_counts` reads them back, so the test suite can assert the
documents against the code and the numbers printed in the paper cannot drift
from it.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path as _Path
from typing import Optional

from .datasets import get_benchmark, list_benchmarks

# macro name in numbers.tex -> validation kind (KINDS of .validation); the order is the one the documents use
COUNT_MACROS = {"nAnalytic": "analytic", "nArithmetic": "arithmetic", "nReference": "reference", "nReproduction": "reproduction",
                "nQuant": "quantitative", "nSummary": "summary", "nSynthetic": "synthetic",
                "nInference": "inference", "nCalibrated": "calibrated", "nSignature": "signature"}


def suite_counts(suite: dict) -> dict:
    """The counts of a :func:`ultrafastq.benchmarks.run_validation_suite` result
    under the macro names of the manuscript's ``numbers.tex``.

    ``gen_numbers.py`` writes these macros and the test suite compares them
    with :func:`documented_counts` of the committed ``paper/numbers.tex``: a
    check that is added, removed or reclassified without regenerating the
    documents fails the suite.

    The reproductions of measured data (class RD, ``nEvRD``) are counted in three parts: ``nEvRDFree``, measured points
    predicted without a free parameter; ``nEvRDFitted``, points of a model whose parameters are fitted to the same data
    (a parameter source that says ``fitted``); and ``nEvRDSummary``, summary statistics of those points.
    """
    by = {k: v[1] for k, v in suite["by_kind"].items()}
    out = {"nChecks": int(suite["n_total"]), "nChecksPass": int(suite["n_passed"]),
           "nKnownFailures": int(len(suite["known_failures"]))}
    out.update({m: int(by.get(kind, 0)) for m, kind in COUNT_MACROS.items()})
    out.update({"nQuantDatasets": int(suite.get("n_quantitative_datasets", 0)),
                "nWithResidual": int(suite.get("n_with_residual", 0)),
                "nPreprintChecks": int(sum(r.provenance == "preprint" for r in suite["results"])),
                "nPreprintRecords": int(len({r.benchmark for r in suite["results"] if r.provenance == "preprint"})),
                **{"nEv" + k: int(v) for k, v in evidence_counts(suite).items() if k in EVIDENCE_CLASSES or k == "AR"},
                "nRDRecords": int(evidence_counts(suite)["rd_records"])})
    # what the reproductions of measured data are: summaries (chi-squared) of points counted one by one, points of models
    # whose parameters are fitted to the same data (the parameter source says "fitted"), and points predicted without one
    rd = [r for r in suite["results"] if evidence_class(r) == "RD"]
    out["nEvRDSummary"] = int(sum(r.kind == "summary" for r in rd))
    out["nEvRDFitted"] = int(sum(r.kind != "summary" and "fitted" in str(r.parameter_source or "").lower() for r in rd))
    out["nEvRDFree"] = int(len(rd) - out["nEvRDSummary"] - out["nEvRDFitted"])
    from .certificate_policy import suite_status
    out["nChecksUnconverged"] = int(suite_status(suite)["unconverged"])
    from .limits import counts as limit_counts
    by_limit = limit_counts(suite.get("limits", []))
    out["nLimits"] = int(sum(by_limit.values()))
    out.update({"nLimits" + k.capitalize(): int(v) for k, v in by_limit.items()})
    return out


def repository_counts(root: str, collect_tests: bool = True) -> dict:
    """Counts of a source checkout that the documents quote, under the macro
    names of ``numbers.tex``: source and test files and lines, the public-API
    snapshot (symbols, namespaces, per-namespace ``LOC<ns>``/``API<ns>``),
    benchmark records, validators, registered arXiv identifiers, tutorials and
    examples, the registered predictions (total, scored, open, inconsistent), and (``collect_tests``) the
    collected test counts per tier from
    ``pytest --collect-only`` run in a subprocess.  ``root`` is the repository
    root (the directory holding ``src/``, ``tests/``, ``docs/``).  Line counts
    are plain integers (``gen_numbers.py`` typesets the thousands separator).
    """
    import glob
    import re
    import subprocess
    import sys

    from .. import __version__
    from ..api_stability import public_api_snapshot
    from ..provenance import PREPRINTS
    from .identities import IDENTITIES
    from .validation import _VALIDATORS

    def lines(files):
        return sum(len(_Path(f).read_text().splitlines()) for f in files)

    src = glob.glob(os.path.join(root, "src", "ultrafastq", "**", "*.py"), recursive=True)
    tests = glob.glob(os.path.join(root, "tests", "**", "test_*.py"), recursive=True)
    snap = public_api_snapshot()
    out = {"libVersion": __version__,
           "nTutorials": len(glob.glob(os.path.join(root, "tutorials", "*", "*.ipynb"))),
           "nTutorialChapters": len({os.path.dirname(p) for p in glob.glob(os.path.join(root, "tutorials", "*", "*.ipynb"))}),
           "nSrcFiles": len(src), "nSrcLinesK": f"{lines(src) / 1000:.1f}", "nSrcLines": lines(src),
           "nTestFiles": len(tests), "nTestLinesK": f"{lines(tests) / 1000:.1f}", "nTestLines": lines(tests),
           "nSymbols": sum(len(v) for v in snap.values()), "nNamespaces": len(snap),
           "nRecords": len(list_benchmarks()), "nValidators": len(_VALIDATORS),
           "nIdentities": len(IDENTITIES), "nIndependent": sum(i.declared == "independent" for i in IDENTITIES),
           "nArxivIds": len(PREPRINTS), "nArxivUnverified": sum(v["verified"] == "unverified" for v in PREPRINTS.values()),
           "nArxivPublished": sum(v["status"] == "published" for v in PREPRINTS.values())}
    digits = {str(i): w for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"])}

    def macro_name(ns):
        return "".join(digits.get(ch, ch) for ch in ns if ch != "_")

    pkg = os.path.join(root, "src", "ultrafastq")
    for ns in snap:
        path = os.path.join(pkg, ns)
        files = glob.glob(os.path.join(path, "**", "*.py"), recursive=True) if os.path.isdir(path) else [path + ".py"]
        out["LOC" + macro_name(ns)] = lines(files)
        out["API" + macro_name(ns)] = len(snap[ns])
    for group, members in (("infra", ("plugins", "recipes", "serialization", "parallel")), ("typed", ("results", "units", "api_stability"))):
        out["LOC" + group] = sum(out["LOC" + macro_name(m)] for m in members)
        out["API" + group] = sum(out["API" + macro_name(m)] for m in members)
    if collect_tests:
        def count(marker=None):
            cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=", "-p", "no:cacheprovider"]
            cmd += ["-m", marker] if marker else []
            text = subprocess.run(cmd + ["tests"], cwd=root, capture_output=True, text=True).stdout
            for line in reversed(text.strip().splitlines()):
                m = re.search(r"(\d+)(?:/\d+)? tests? collected", line)
                if m:
                    return int(m.group(1))
            import importlib.util
            why = "" if importlib.util.find_spec("pytest") else ": pytest is not installed (the test extra, pip install 'ultrafastq[test]')"
            raise RuntimeError("pytest --collect-only produced no count" + why)
        out["nTests"] = count()
        out["nTestsProperty"] = count("property")
        out["nTestsConvergence"] = count("convergence")
        out["nTestsCrosscheck"] = count("crosscheck")
        out["nTestsTier"] = count("convergence or crosscheck or property")
        out["nTestsFast"] = out["nTests"] - out["nTestsTier"]
    # the project registry of predictions: scored (by the latest score), open, inconsistent
    from .predictions import project_registry
    ents = project_registry().entries()
    scored = [e for e in ents if e["scores"]]
    superseded = {e["registration"]["supersedes"]["id"] for e in ents if e["registration"].get("supersedes")}
    out["nPredictions"] = len(ents)
    out["nPredictionsScored"] = len(scored)
    out["nPredictionsSuperseded"] = len(superseded)
    out["nPredictionsWithdrawn"] = sum(1 for e in ents if e.get("withdrawn"))
    out["nPredictionsOpen"] = sum(1 for e in ents if not e["scores"] and e["id"] not in superseded and not e.get("withdrawn"))
    out["nPredictionsInconsistent"] = sum(1 for e in scored if e["scores"][-1]["outcome"] == "inconsistent")
    # the entries in force (neither superseded nor withdrawn): all, and the scored ones by when they were registered
    live = [e for e in ents if e["id"] not in superseded and not e.get("withdrawn")]
    out["nPredictionsInForce"] = len(live)
    out["nPredictionsScoredInForce"] = sum(1 for e in live if e["scores"])
    out["nPredictionsProspective"] = sum(1 for e in live if e["scores"] and not e["registration"].get("retroactive"))
    out["nPredictionsRetroactive"] = sum(1 for e in live if e["scores"] and e["registration"].get("retroactive"))
    return out


def documented_counts(path: str) -> dict:
    """Parse a generated ``numbers.tex`` (``\\newcommand{\\name}{value}`` per
    line) into a dictionary; integer-valued macros (``35\\,544`` included) are
    returned as ``int``, everything else as the literal string."""
    import re
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line.strip())
            if not m:
                continue
            raw = m.group(2)
            digits = raw.replace("\\,", "")
            out[m.group(1)] = int(digits) if re.fullmatch(r"-?\d+", digits) else raw
    return out

_SCRIPT = '''"""
{title}
{underline}

Paper-reproduction gallery entry for the benchmark record ``{key}``:
{paper} ({year}), {reference}{doi}.

The library's validation checks for this record are run, their measured
values compared with the published quantities (with the record's
confidence labels), and, if a digitized curve is attached at
``digitized/{key}.csv`` (columns x, y[, yerr]), it is overlaid on the model.
No digitized data ship with the library.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from ultrafastq.benchmarks import get_benchmark, run_validation_suite

record = get_benchmark("{key}")
results = run_validation_suite(keys=["{key}"])["results"]
for r in results:
    print(f"{{r.check}}: kind={{r.kind}} passed={{r.passed}} computed={{r.computed}} published={{r.measured}} pull={{getattr(r, 'pull', None)}}")

fig, ax = plt.subplots(figsize=(5, 3.2))
names = [q for q in record.quantities]
vals = [record.quantities[q].get("value", np.nan) for q in names]
ax.bar(range(len(names)), [v if isinstance(v, (int, float)) else np.nan for v in vals], color="C0", alpha=0.6, label="published")
comp = [r.computed for r in results if r.measured is not None]
if comp:
    ax.plot(range(len(comp)), comp, "ks", label="ultrafastq (computed)")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
ax.set_title("{key}: published quantities vs library", fontsize=9); ax.legend(frameon=False, fontsize=7)
from ultrafastq.benchmarks import load_digitized_csv
import glob
shipped = sorted(glob.glob(os.path.join(os.path.dirname(load_digitized_csv.__code__.co_filename), "data", "{key}_*.csv")))
user = os.path.join(os.path.dirname(__file__), "digitized", "{key}.csv")
for csv in shipped + ([user] if os.path.exists(user) else []):
    label = os.path.splitext(os.path.basename(csv))[0].replace("{key}_", "")
    d = load_digitized_csv(csv, "{key}", label=label).digitized[label]
    ax.errorbar(d["x"], d["y"], yerr=d.get("y_err"), fmt="D", ms=4, capsize=3, label=f"data: {{label}}")
    print("data attached:", label, "points", len(d["x"]))
if shipped or os.path.exists(user):
    ax.legend(frameon=False, fontsize=7)
plt.tight_layout()
'''


def reproduction_gallery(outdir: str, keys: Optional[list] = None) -> list:
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(outdir, "digitized"), exist_ok=True)
    keys = list_benchmarks() if keys is None else list(keys)
    written = []
    for key in keys:
        rec = get_benchmark(key)
        title = f"{rec.paper} ({rec.year})"
        text = _SCRIPT.format(title=title, underline="=" * len(title), key=key, paper=rec.paper, year=rec.year,
                              reference=rec.reference, doi=(f", doi:{rec.doi}" if rec.doi else ""))
        path = os.path.join(outdir, f"plot_{key}.py")
        with open(path, "w") as f:
            f.write(text)
        written.append(path)
    with open(os.path.join(outdir, "README.rst"), "w") as f:
        f.write("Paper-reproduction gallery\n==========================\n\nOne script per benchmark record; attach digitized curves under ``digitized/<key>.csv`` to overlay published figures.\n")
    return written


# fractional-residual tolerances by check kind (used when no published uncertainty is available; checks with an
# uncertainty are judged by |pull| < 3): analytic closed forms to 1e-2, reference values
# (approximate / order-of-magnitude numbers) to a factor 2, reproductions to 25 %, inference and
# calibrated checks to 10 %, quantitative values without a stated uncertainty to 10 %; analytic closed forms are
# compared with the rounded values printed in the papers, hence 1e-2 rather than machine precision
TOLERANCES = {"analytic": 1e-2, "quantitative": 0.10, "reference": 1.0, "reproduction": 0.25, "inference": 0.10, "calibrated": 0.10}
PULL_LIMIT = 3.0


def _fractional_residual(row):
    if row["measured"] in (None, 0.0) or row["computed"] is None:
        return None
    return abs(row["computed"] - row["measured"]) / abs(row["measured"])


def _maybe_float(x):
    x = x() if callable(x) else x
    return None if x is None else float(x)


def residual_dashboard(results: Optional[list] = None, history_path: Optional[str] = None, fmt: str = "rows") -> dict:
    from .. import __version__
    from .validation import run_validation_suite
    results = run_validation_suite()["results"] if results is None else results
    rows = []
    for r in results:
        pull = getattr(r, "pull", None)
        pull = pull() if callable(pull) else pull
        row = {"name": f"{r.benchmark}:{r.check}", "kind": getattr(r, "kind", ""), "passed": bool(r.passed),
               "computed": (None if r.computed is None else float(r.computed)),
               "measured": (None if r.measured is None else float(r.measured)),
               "pull": (None if pull is None else float(pull)),
               "residual": _maybe_float(getattr(r, "residual", None))}
        fr = _fractional_residual(row)
        tol = TOLERANCES.get(row["kind"])
        row["fractional_residual"] = fr
        row["tolerance"] = tol
        if row["pull"] is not None:
            row["within_tolerance"] = bool(abs(row["pull"]) < PULL_LIMIT)
            row["criterion"] = f"|pull| < {PULL_LIMIT:g}"
        else:
            row["within_tolerance"] = (None if fr is None or tol is None else bool(fr <= tol))
            row["criterion"] = (None if tol is None else f"fractional residual <= {tol:g}")
        rows.append(row)
    entry = {"version": __version__, "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows": rows}
    regressions = []
    if history_path:
        hist = []
        if os.path.exists(history_path):
            with open(history_path) as f:
                hist = json.load(f)
        if hist:
            prev = {r["name"]: r for r in hist[-1]["rows"]}
            for r in rows:
                p = prev.get(r["name"])
                if p is None:
                    continue
                if p["passed"] and not r["passed"]:
                    regressions.append({"name": r["name"], "reason": "status flipped to failed"})
                if p["pull"] is not None and r["pull"] is not None and abs(r["pull"]) - abs(p["pull"]) > 1.0:
                    regressions.append({"name": r["name"], "reason": f"pull grew from {p['pull']:.2f} to {r['pull']:.2f}"})
                # residual-based criteria (independent of published uncertainties)
                if p.get("within_tolerance") is True and r.get("within_tolerance") is False:
                    regressions.append({"name": r["name"], "reason": f"fractional residual {r['fractional_residual']:.3g} exceeds the {r['kind']} tolerance {r['tolerance']:.3g}"})
                if p.get("fractional_residual") not in (None, 0.0) and r.get("fractional_residual") is not None and r["fractional_residual"] > 2.0 * p["fractional_residual"] + 1e-9:
                    regressions.append({"name": r["name"], "reason": f"fractional residual doubled ({p['fractional_residual']:.3g} -> {r['fractional_residual']:.3g})"})
        hist.append(entry)
        with open(history_path, "w") as f:
            json.dump(hist, f, indent=1)
    summary = {"n_checks": len(rows), "n_passed": int(sum(r["passed"] for r in rows)),
               "n_within_tolerance": int(sum(1 for r in rows if r["within_tolerance"] is True)),
               "n_outside_tolerance": int(sum(1 for r in rows if r["within_tolerance"] is False)),
               "outside_tolerance": [r["name"] for r in rows if r["within_tolerance"] is False],
               "max_abs_pull": float(max((abs(r["pull"]) for r in rows if r["pull"] is not None), default=0.0)),
               "regressions": regressions, "entry": entry}
    if fmt == "markdown":
        lines = ["| check | kind | passed | computed | published | pull | frac. residual (tol.) |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            c = "" if r["computed"] is None else f"{r['computed']:.4g}"
            m = "" if r["measured"] is None else f"{r['measured']:.4g}"
            pl = "" if r["pull"] is None else f"{r['pull']:+.2f}"
            fr = "" if r["fractional_residual"] is None else f"{r['fractional_residual']:.3g} ({r['tolerance']:.2g}{'' if r['within_tolerance'] else ' !'})"
            lines.append(f"| {r['name']} | {r['kind']} | {'yes' if r['passed'] else 'no'} | {c} | {m} | {pl} | {fr} |")
        summary["table"] = "\n".join(lines)
    return summary


#: Evidence classes used to label quantitative statements: CF, a closed form reproduced by the library; MI, a model
#: evaluated with illustrative (chosen) parameters; MP, a model evaluated with published parameters or compared with a
#: reported number; RD, a reproduction of published data with residuals and pulls.  Arithmetic identities (a cube law, the
#: inversion of a definition) are classed AR and reported apart from the four evidence classes.
EVIDENCE_CLASSES = {"CF": "closed form", "MI": "model, illustrative parameters",
                    "MP": "model, published parameters or reported number", "IC": "model against an independent code",
                    "RD": "reproduced data with residuals",
                    "XR": "stored outputs of an independent code, read without a library computation"}


def evidence_class(result) -> str:
    """Evidence class of a validation result, from its kind and the source of its parameters."""
    kind = getattr(result, "kind", None) or ""
    source = str(getattr(result, "parameter_source", "") or "")
    if kind == "arithmetic":
        return "AR"
    if source.startswith("external reference"):      # stored outputs compared without a library computation
        return "XR"
    if kind in ("quantitative", "summary"):
        return "RD"
    if kind == "analytic":
        return "CF"
    if kind in ("signature", "synthetic"):
        return "MI"
    if source.startswith("chosen") or source.startswith("illustrative"):
        return "MI"
    if source.startswith("independent code"):
        return "IC"
    return "MP"


def evidence_counts(suite: dict) -> dict:
    """Number of checks in each evidence class, and the number of records with reproduced data."""
    out = {k: 0 for k in EVIDENCE_CLASSES}
    out["AR"] = 0
    for r in suite["results"]:
        out[evidence_class(r)] += 1
    out["rd_records"] = len({r.benchmark for r in suite["results"] if evidence_class(r) == "RD"})
    return out


def reproduction_table(suite: dict, fmt: str = "latex") -> str:
    """Rows of every reproduction of published data: record, quantity, measured value and uncertainty, library value,
    residual and pull, followed by the chi-squared summaries."""
    rows, chi = [], []
    for r in suite["results"]:
        if evidence_class(r) != "RD":
            continue
        if r.kind == "summary":
            chi.append((r.benchmark, r.check, float(r.computed), str(r.expected)))
            continue
        rows.append((r.benchmark, r.check, r.measured, r.uncertainty, float(r.computed), r.residual, r.pull))
    if fmt == "markdown":
        lines = ["| record | quantity | measured | library | residual | pull |", "|---|---|---|---|---|---|"]
        lines += [f"| {b} | {c} | {m:g} ± {u:g} | {v:.4g} | {res:+.3g} | {pl:+.2f} |" for b, c, m, u, v, res, pl in rows]
        lines += [f"| {b} | {c} (chi-squared) | | {v:.3g} | | {e} |" for b, c, v, e in chi]
        return "\n".join(lines)
    esc = lambda t: t.replace("_", "\\_\\allowbreak{}")  # noqa: E731
    lines = [f"{esc(b)} & {esc(c)} & ${m:g}\\pm{u:g}$ & ${v:.4g}$ & ${res:+.3g}$ & ${pl:+.2f}$ \\\\" for b, c, m, u, v, res, pl in rows]
    lines += [f"{esc(b)} & {esc(c)} & & $\\chi^2={v:.2f}$ & & \\\\" for b, c, v, e in chi]
    return "\n".join(lines)
