# SPDX-License-Identifier: MIT
"""The paper build pipeline.

The manuscript, the supplement and the companion are built from the repository, so that they cannot drift from the
code.  Their sources live in ``paper/`` with the generators of their numbers and tables (``gen_numbers.py``,
``gen_check_listing.py``) and the producers of their figures (the scripts of ``paper/figures/``, ``make_fig_*.py``).  The
generated
files are committed next to the sources, so that a change of a number shows in review; a build regenerates them,
compares them with the committed ones, compiles the documents and checks them.

* :data:`DOCUMENTS` and :data:`BUDGET`: the three documents; the main text keeps at most 17 pages and 11 figures, and
  no document may grow an overfull box beyond its recorded ceiling.
* :func:`generated_files`: the files of ``paper/`` that a generator writes (their first line says so).
* :func:`figure_manifest`, :func:`write_figure_manifest` and :func:`check_figures`: every figure the documents include,
  with its SHA-256 and its producer (a script of ``paper/figures/`` or ``paper/``, or ``stored`` when no script draws
  it).
* :func:`parse_latex_log`: errors, undefined references and citations, multiply defined labels, overfull boxes.
* :func:`crossref_problems`: the references between the documents resolve, the main text keeps its budget, and the
  manuscript and the supplement do not cite the companion, which is distributed with the code.
* :func:`captions` and :func:`caption_problems`: the printed caption of each figure of the main text states, in words,
  every badge that is not ✓ that its script recorded (``figs/<name>.json``), where it describes the badge's panel.
* :func:`build`: copies ``paper/`` into a build directory, provides the validation suite (the test session's cache,
  or the stored suite of the release, ``paper/data/validation_suite.json``), runs the generators (and with
  ``figures=True`` the figure producers first, whose rasterized output is compared with the committed figures and whose
  values (``figs/<name>.json``, the numbers the papers quote) with the committed ones), compiles the
  documents, runs the checks, compares the regenerated files with the committed ones and returns a report;
  ``update=True`` writes the regenerated files back into ``paper/``; ``trace=True`` records every file that each
  generator function and figure producer reads and writes (:data:`ultrafastq.reproduce.TRACER`).

``ultrafastq paper build`` and ``ultrafastq paper check`` run it from the command line; the CI job
``.github/workflows/paper.yml`` runs the check on every change of the paper or of the library.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

__all__ = ["DOCUMENTS", "BUDGET", "OVERFULL_CEILING", "BUILD_PRODUCTS", "paper_dir", "generated_files", "included_files",
           "figure_manifest", "write_figure_manifest", "check_figures", "parse_latex_log", "crossref_problems",
           "captions", "caption_problems", "build"]

DOCUMENTS = ("main", "supplement", "companion")
#: The budget of the main text (pages, figures).
BUDGET = {"main_pages": 17, "main_figures": 11}
#: The largest overfull horizontal box each document may have, in points: the main text and the supplement have none,
#: the companion's widest is recorded so that none grows.
OVERFULL_CEILING = {"main": 1.0, "supplement": 1.0, "companion": 2.0}
#: Files of a LaTeX run, never committed to ``paper/``.
BUILD_PRODUCTS = (".aux", ".log", ".out", ".bbl", ".blg", ".pdf", ".toc", ".synctex.gz", ".fls", ".fdb_latexmk")
_GENERATED = re.compile(r"^%\s*generated\b", re.I)
_SKIP_DIRS = {"__pycache__", ".suite_cache", "_build"}


def paper_dir(root=None) -> Path:
    """``paper/`` of the checkout (by default the one that holds this package)."""
    if root is None:
        from .release import default_root
        root = default_root()
    p = Path(root).resolve() / "paper"
    if not p.is_dir():
        raise FileNotFoundError(f"{p} does not exist")
    return p


def _is_product(name: str) -> bool:
    return name.endswith(BUILD_PRODUCTS) or name.endswith("Notes.bib")


def generated_files(directory) -> dict:
    """The ``.tex`` files of ``directory`` whose first line marks them as generated, with that line."""
    out = {}
    for p in sorted(Path(directory).glob("*.tex")):
        with open(p, encoding="utf-8") as f:
            first = f.readline().strip()
        if _GENERATED.match(first):
            out[p.name] = first
    return out


def included_files(directory) -> dict:
    """The files the three documents input (``\\input{name}``, also from the files they input: the sections of the
    Supplemental Material in ``sm/``) and the graphics they include."""
    directory = Path(directory)
    inputs, graphics = set(), set()
    todo = [directory / f"{d}.tex" for d in DOCUMENTS]
    seen: set = set()
    while todo:
        path = todo.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        src = re.sub(r"(?<!\\)%.*", "", path.read_text(encoding="utf-8"))   # comments do not include anything
        for name in re.findall(r"\\input\{([^}]+)\}", src):
            inputs.add(name)
            todo.append(directory / (name if name.endswith(".tex") else name + ".tex"))
        graphics |= set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", src))
    return {"inputs": sorted(inputs), "graphics": sorted(graphics)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _graphicspath(directory: Path) -> list:
    """The directories of ``\\graphicspath`` in the three documents, then the paper's own directory."""
    dirs = []
    for d in DOCUMENTS:
        for m in re.finditer(r"\\graphicspath\{((?:\{[^}]*\})+)\}", (directory / f"{d}.tex").read_text(encoding="utf-8")):
            dirs += [x for x in re.findall(r"\{([^}]*)\}", m.group(1)) if x not in dirs]
    return dirs + [""]


def _graphic_path(directory: Path, name: str) -> Optional[Path]:
    for base in _graphicspath(directory):
        for cand in (name, name + ".pdf", name + ".png"):
            p = directory / base / cand
            if p.is_file():
                return p
    return None


def _producer(directory: Path, rel: str) -> str:
    """The script that writes figure ``rel``: a script of ``paper/figures/`` that names the figure as a string
    (``"fig_02_scenario"``), or a script of ``paper/`` whose ``savefig`` or output path names its file; else
    ``stored``."""
    name = Path(rel).name
    stem = Path(rel).stem
    for script in sorted((directory / "figures").glob("*.py")):
        if re.search(r"[\"']%s[\"']" % re.escape(stem), script.read_text(encoding="utf-8")):
            return f"figures/{script.name}"
    for script in sorted(directory.glob("make_fig*.py")):
        if name in script.read_text(encoding="utf-8"):
            return script.name
    return "stored"


def write_figure_manifest(directory) -> dict:
    """Write ``figures.json``: every graphic the documents include, its SHA-256 and its producer."""
    directory = Path(directory)
    figs = {}
    for g in included_files(directory)["graphics"]:
        p = _graphic_path(directory, g)
        if p is None:
            raise FileNotFoundError(f"the documents include {g}, which does not exist")
        rel = p.relative_to(directory).as_posix()
        figs[rel] = {"sha256": _sha256(p), "producer": _producer(directory, rel)}
    man = {"note": "generated by ultrafastq.paper.write_figure_manifest; every graphic the documents include",
           "figures": figs}
    (directory / "figures.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return man


def figure_manifest(directory) -> dict:
    return json.loads((Path(directory) / "figures.json").read_text(encoding="utf-8"))["figures"]


def check_figures(directory) -> list:
    """Every graphic the documents include is in the manifest with its current hash, every producer exists, and the
    manifest names no figure the documents do not include."""
    directory = Path(directory)
    man = figure_manifest(directory)
    problems, used = [], set()
    for g in included_files(directory)["graphics"]:
        p = _graphic_path(directory, g)
        if p is None:
            problems.append(f"the documents include {g}, which does not exist")
            continue
        rel = p.relative_to(directory).as_posix()
        used.add(rel)
        if rel not in man:
            problems.append(f"{rel} is not in figures.json")
        elif man[rel]["sha256"] != _sha256(p):
            problems.append(f"{rel} changed without its manifest entry (ultrafastq paper build --update)")
        elif man[rel]["producer"] != "stored" and not (directory / man[rel]["producer"]).is_file():
            problems.append(f"{rel}: the producer {man[rel]['producer']} does not exist")
    problems += [f"figures.json names {r}, which the documents do not include" for r in sorted(set(man) - used)]
    return problems


_LOG = {
    "errors": re.compile(r"^! (.+)$", re.M),
    "undefined_references": re.compile(r"LaTeX Warning: Reference `([^']+)' on page \d+ undefined"),
    "undefined_citations": re.compile(r"(?:LaTeX|Package natbib) Warning: Citation `([^']+)' on page \d+ undefined"),
    "multiply_defined": re.compile(r"LaTeX Warning: Label `([^']+)' multiply defined"),
    "overfull": re.compile(r"Overfull \\hbox \(([0-9.]+)pt too wide\)"),
}


def parse_latex_log(text: str) -> dict:
    """The problems a LaTeX log records: errors, undefined references and citations, multiply defined labels, the
    widths of overfull horizontal boxes (points) and whether LaTeX asks for another run."""
    out = {k: sorted(set(r.findall(text))) for k, r in _LOG.items() if k != "overfull"}
    out["overfull"] = sorted((float(w) for w in _LOG["overfull"].findall(text)), reverse=True)
    out["rerun"] = bool(re.search(r"Rerun to get|Label\(s\) may have changed", text))
    return out


def _labels(aux: Path) -> set:
    return set(re.findall(r"\\newlabel\{([^}]*)\}", aux.read_text(encoding="utf-8", errors="replace"))) if aux.is_file() else set()


def _pages(pdf: Path) -> Optional[int]:
    try:
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    m = re.search(r"Pages:\s+(\d+)", info)
    return int(m.group(1)) if m else None


def crossref_problems(directory) -> dict:
    """The references between the documents resolve (prefixes ``MAIN-``, ``SM-``, ``C-``); the main text keeps
    :data:`BUDGET`; the manuscript and the supplement do not refer to the companion.  Needs the ``.aux`` and ``.pdf``
    files of a build."""
    directory = Path(directory)
    lab = {d: _labels(directory / f"{d}.aux") for d in DOCUMENTS}
    pref = {"MAIN-": "main", "SM-": "supplement", "C-": "companion"}
    problems = []
    for d in DOCUMENTS:
        src = (directory / f"{d}.tex").read_text(encoding="utf-8")
        for p, target in pref.items():
            for label in sorted(set(re.findall(r"\\ref\{%s([^}]*)\}" % p, src))):
                if label not in lab[target]:
                    problems.append(f"{d}: unresolved {p}{label}")
    pages = {d: _pages(directory / f"{d}.pdf") for d in DOCUMENTS}
    nfig = (directory / "main.tex").read_text(encoding="utf-8").count("\\includegraphics")
    if pages["main"] is not None and pages["main"] > BUDGET["main_pages"]:
        problems.append(f"the main text has {pages['main']} pages (> {BUDGET['main_pages']})")
    if nfig > BUDGET["main_figures"]:
        problems.append(f"the main text has {nfig} figures (> {BUDGET['main_figures']})")
    for d in ("main", "supplement"):
        if re.search(r"companion|\\ref\{C-|externaldocument\[C-\]", (directory / f"{d}.tex").read_text(encoding="utf-8"), re.I):
            problems.append(f"{d}.tex refers to the companion, which is distributed with the code")
    return {"pages": pages, "main_figures": nfig, "problems": problems}


def _runner_suite(root: Path, dest: Path) -> str:
    """The validation suite for the generators, pickled to ``dest``, from
    :func:`ultrafastq.benchmarks.runner.run_suite`: the current records of the stored suite and of the test session's
    cache (``.pytest_cache/suite_records``) reused, the others computed (``ULTRAFASTQ_SUITE_JOBS`` processes)."""
    from .benchmarks import runner
    s = runner.run_suite(jobs=int(os.environ.get("ULTRAFASTQ_SUITE_JOBS", "1")),
                         cache=root / ".pytest_cache" / "suite_records", root=root)
    dest.parent.mkdir(exist_ok=True)
    with open(dest, "wb") as f:
        pickle.dump({k: v for k, v in s.items() if k not in ("entries", "runtime")}, f)
    rt = s["runtime"]
    return (f"{runner.STORED_SUITE} and the test session's records: {len(rt['reused'])} current, "
            f"{len(rt['computed'])} computed")


def _rasterize(pdf: Path, out: Path) -> Optional[object]:
    """The first page of ``pdf`` (or a PNG) as a grey-level array, at 40 dpi."""
    import numpy as np
    if pdf.suffix == ".png":
        try:
            import matplotlib.image as mpimg
        except ImportError:
            return None
        a = mpimg.imread(str(pdf))
        return a[..., :3].mean(axis=-1) if a.ndim == 3 else a
    try:
        r = subprocess.run(["pdftoppm", "-r", "40", "-gray", "-singlefile", str(pdf), str(out)], capture_output=True)
    except FileNotFoundError:          # no poppler (on a cluster's nodes): compared by their hashes only
        return None
    if r.returncode != 0:
        return None
    raw = (out.parent / (out.name + ".pgm")).read_bytes()
    m = re.match(rb"P5\s+(\d+)\s+(\d+)\s+(\d+)\s", raw)
    w, h = int(m.group(1)), int(m.group(2))
    return np.frombuffer(raw[m.end():], dtype=np.uint8)[: w * h].reshape(h, w) / 255.0


def _compare_figure(old: Path, new: Path, tmp: Path) -> dict:
    if _sha256(old) == _sha256(new):
        return {"status": "identical"}
    a, b = _rasterize(old, tmp / "old"), _rasterize(new, tmp / "new")
    if a is None or b is None:
        return {"status": "differs (not rasterized)"}
    if a.shape != b.shape:
        return {"status": "differs", "detail": f"size {a.shape} -> {b.shape}"}
    frac = float((abs(a - b) > 0.1).mean())
    return {"status": "same image" if frac < 1e-3 else "differs", "pixels_changed": frac}


def _caption_text(latex: str) -> str:
    """A caption's text as :func:`ultrafastq.viz.figure.caption_states` reads it: mathematics, citations and
    references removed, ``\\cmd{x}`` reduced to ``x`` and ``~`` to a space."""
    s = re.sub(r"(?<!\\)\$[^$]*\$", " ", latex)
    s = re.sub(r"\\(?:cite|ref|eqref|label)\{[^}]*\}", " ", s)
    s = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    return " ".join(s.replace("~", " ").replace("{", "").replace("}", "").split())


def captions(directory, document: str = "main") -> dict:
    """The printed caption of every figure of a document: the name of its graphic (without extension) -> the
    caption's LaTeX text."""
    src = (Path(directory) / f"{document}.tex").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", src, re.S):
        body = m.group(1)
        g = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
        c = body.find("\\caption{")
        if not g or c < 0:
            continue
        i, depth = c + len("\\caption{"), 1
        j = i
        while j < len(body) and depth:
            depth += {"{": 1, "}": -1}.get(body[j], 0)
            j += 1
        out[Path(g.group(1)).stem] = body[i:j - 1]
    return out


def caption_problems(directory, documents=("main",)) -> list:
    """The printed captions state the badges of their figures: each badge that is not ✓, which the figure's script
    records in ``figs/<name>.json`` (letter -> badge and the word that states it), must be stated by the word where the
    printed caption describes its panel (:func:`ultrafastq.viz.figure.caption_states`)."""
    from .viz.figure import caption_states
    directory = Path(directory)
    problems = []
    for d in documents:
        for name, latex in captions(directory, d).items():
            rec = directory / "figs" / f"{name}.json"
            if not rec.is_file():
                continue
            badges = json.loads(rec.read_text(encoding="utf-8")).get("badges") or {}
            text = _caption_text(latex)
            for letter, b in sorted(badges.items()):
                if not caption_states(text, letter, b["word"]):
                    problems.append(f"{d}: the caption of {name} does not state the badge of ({letter}), "
                                    f"{b['badge']!r} (the word {b['word']!r} where it describes ({letter}))")
    return problems


def build(root=None, outdir=None, *, figures: bool = False, update: bool = False, latex: bool = True,
          suite: Optional[str] = None, trace: bool = False) -> dict:
    """Build the paper of a checkout.

    ``paper/`` is copied into ``outdir`` (a new temporary directory by default); the validation suite is provided to
    the generators: ``suite`` (a pickled suite), else the suite of :func:`ultrafastq.benchmarks.runner.run_suite`,
    whose current records (of the stored suite and of the test session) are reused and the others computed; the
    generators write the numbers and tables; with ``figures=True`` the producers of the manifest redraw the figures, which are compared with
    the committed ones after rasterization; the three documents are compiled (pdflatex and bibtex, as many passes as
    the cross-references need) and their logs, references, budgets and figures checked.  The regenerated files are
    compared with the committed ones (``drift``); ``update=True`` writes them back into ``paper/``.  ``problems`` lists
    every failure; the report is also written to ``paper-report.json`` in ``outdir``.  With ``trace=True`` every
    generator and figure producer runs under :data:`ultrafastq.reproduce.TRACER`, and ``trace`` maps each generator
    function (``gen_numbers.py:write_*``) and producer to the files of the checkout it read and wrote."""
    from .release import default_root
    root = Path(root).resolve() if root is not None else default_root()
    src = paper_dir(root)
    outdir = Path(outdir).resolve() if outdir is not None else Path(tempfile.mkdtemp(prefix="ultrafastq-paper-"))
    if outdir.exists() and any(outdir.iterdir()):
        if not (outdir / "paper-report.json").is_file() or outdir in (root, src) or root.is_relative_to(outdir):
            raise ValueError(f"{outdir} is not empty and not a previous paper build: choose another --outdir")
        shutil.rmtree(outdir)
    elif outdir.exists():
        outdir.rmdir()
    top = str(src)
    shutil.copytree(src, outdir, ignore=lambda d, names: [n for n in names if n in _SKIP_DIRS or (d == top and _is_product(n))])
    report: dict = {"root": str(root), "outdir": str(outdir), "problems": [], "seconds": {}}
    problems = report["problems"]
    env = dict(os.environ, ULTRAFASTQ_ROOT=str(root), PYTHONPATH=str(root / "src"), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MPLBACKEND="Agg", SOURCE_DATE_EPOCH=os.environ.get("SOURCE_DATE_EPOCH", "1767225600"),
               FORCE_SOURCE_DATE="1")
    if suite:
        (outdir / ".suite_cache").mkdir(exist_ok=True)
        shutil.copy(suite, outdir / ".suite_cache" / "suite.pkl")
        report["suite"] = str(suite)
    else:
        report["suite"] = _runner_suite(root, outdir / ".suite_cache" / "suite.pkl")
    if trace:
        from .reproduce import TRACER
        (outdir / "_trace").mkdir()

    def command(script):
        if trace:
            # one record per producer in _trace/, also for a producer in a subfolder (figures/fig_02_scenario.py)
            return [sys.executable, "-c", TRACER, str(outdir / "_trace" / f"{script.replace('/', '__')}.json"), script]
        return [sys.executable, script]

    def run(cmd, what, record=True):
        t = time.time()
        # LaTeX prints a font's characters in the font's encoding (TS1's micro sign is the byte 0xB5), not in UTF-8
        r = subprocess.run(cmd, cwd=outdir, env=env, capture_output=True, text=True, errors="replace")
        report["seconds"][what] = round(report["seconds"].get(what, 0) + time.time() - t, 1)
        if r.returncode != 0 and record:
            problems.append(f"{what} failed: " + (r.stdout + r.stderr)[-1500:])
        return r.returncode == 0

    if figures:                    # first, so that the generators read the values the figures compute
        man = figure_manifest(src)
        cmp_dir = outdir / "_figure_compare"
        cmp_dir.mkdir(exist_ok=True)
        for script in sorted({v["producer"] for v in man.values()} - {"stored"}):
            run(command(script), f"figures: {script}")
        report["figures"] = {rel: (_compare_figure(src / rel, outdir / rel, cmp_dir) if v["producer"] != "stored"
                                   else {"status": "stored"}) for rel, v in sorted(man.items())}
        problems += [f"figure {rel} differs from the committed one ({c.get('pixels_changed', c.get('detail', ''))})"
                     for rel, c in report["figures"].items() if c["status"].startswith("differs")]
        report["figure_values"] = sorted(p.name for p in (outdir / "figs").glob("*.json")
                                         if not (src / "figs" / p.name).is_file()
                                         or (src / "figs" / p.name).read_bytes() != p.read_bytes())
        shutil.rmtree(cmp_dir, ignore_errors=True)
    for g in ("gen_numbers.py", "gen_check_listing.py"):
        if (outdir / g).is_file() and not run(command(g), g):
            return _finish(report, outdir)
    if latex:
        for d in ("companion", "supplement", "main"):            # failures show in the logs, checked below
            run(["pdflatex", "-interaction=nonstopmode", f"{d}.tex"], "latex", record=False)
            subprocess.run(["bibtex", d], cwd=outdir, env=env, capture_output=True)
        for _ in range(4):
            for d in ("companion", "supplement", "main"):
                run(["pdflatex", "-interaction=nonstopmode", f"{d}.tex"], "latex", record=False)
            logs = {d: parse_latex_log((outdir / f"{d}.log").read_text(encoding="utf-8", errors="replace")) for d in DOCUMENTS}
            if not any(v["rerun"] for v in logs.values()):
                break
        report["logs"] = {d: {k: v for k, v in lg.items()} for d, lg in logs.items()}
        problems += [f"{d}.pdf was not produced" for d in DOCUMENTS if not (outdir / f"{d}.pdf").is_file()]
        for d, lg in logs.items():
            for k in ("errors", "undefined_references", "undefined_citations", "multiply_defined"):
                if lg[k]:
                    problems.append(f"{d}: {k.replace('_', ' ')}: {', '.join(lg[k][:5])}")
            if lg["overfull"] and lg["overfull"][0] > OVERFULL_CEILING[d]:
                problems.append(f"{d}: an overfull box of {lg['overfull'][0]:.1f} pt (ceiling {OVERFULL_CEILING[d]} pt)")
        x = crossref_problems(outdir)
        report["pages"], report["main_figures"] = x["pages"], x["main_figures"]
        problems += x["problems"]
    if not figures:                                        # redrawn figures are compared above, as images
        problems += check_figures(outdir)
    problems += caption_problems(outdir)
    # every .tex file a generator wrote or changed (the generated files, and the companion, whose listing of the checks
    # gen_check_listing.py rewrites in place), against the committed one
    new, old = generated_files(outdir), generated_files(src)
    tex = sorted({p.name for p in outdir.glob("*.tex")} | {p.name for p in src.glob("*.tex")})
    report["drift"] = [n for n in tex if (outdir / n).is_file() and
                       (not (src / n).is_file() or (outdir / n).read_bytes() != (src / n).read_bytes())]
    report["drift"] += sorted(f"{n} (no longer generated)" for n in old if n not in new)
    if update:
        for n in report["drift"]:
            if (outdir / n).is_file():
                shutil.copy(outdir / n, src / n)
        if figures:
            for rel, c in report.get("figures", {}).items():
                if c["status"].startswith("differs"):         # a figure that only differs in its file bytes stays
                    shutil.copy(outdir / rel, src / rel)
            for name in report.get("figure_values", []):
                shutil.copy(outdir / "figs" / name, src / "figs" / name)
            write_figure_manifest(src)
        report["updated"] = True
    return _finish(report, outdir)


def _finish(report: dict, outdir: Path) -> dict:
    tdir = outdir / "_trace"
    if tdir.is_dir():                                      # the tracer's records, merged and relative to the checkout
        from .reproduce import normalize_trace
        raw: dict = {}
        for f in sorted(tdir.glob("*.json")):
            for step, v in json.loads(f.read_text(encoding="utf-8")).items():
                r = raw.setdefault(step, {"reads": [], "writes": []})
                r["reads"] += v.get("reads", [])
                r["writes"] += v.get("writes", [])
        report["trace"] = normalize_trace(raw, report["root"], outdir)
        shutil.rmtree(tdir, ignore_errors=True)
    (outdir / "paper-report.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return report
