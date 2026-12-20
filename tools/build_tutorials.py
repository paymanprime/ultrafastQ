"""Build the tutorial notebooks from their sources and execute them.

The tutorials are written as percent-format Python sources, one file per notebook, in ``tutorials/_sources/<chapter>/``,
with a ``chapter.toml`` manifest that orders them; this tool turns each source into ``tutorials/<chapter>/<name>.ipynb``
with a standard header and navigation, executes it (nbclient, a fresh kernel in a scratch directory), and stores the
outputs.  A source is a sequence of cells, each opened by a marker line::

    # %% [markdown]
    # Text of a markdown cell, every line commented ("# " is stripped).

    # %%
    code of a code cell

Usage::

    python tools/build_tutorials.py                  # every chapter: build, execute, write the indexes
    python tools/build_tutorials.py 3                # one chapter (its number or its directory name)
    python tools/build_tutorials.py 3/02_rabbitt     # one notebook of a chapter
    python tools/build_tutorials.py --no-execute 3   # cells only, without outputs (for a quick look at the layout)
    python tools/build_tutorials.py --showcases      # the seven showcases, one per research direction
    python tools/build_tutorials.py --check          # the stored notebooks against their sources; no execution
    python tools/build_tutorials.py --index          # tutorials/README.md and the chapter indexes only
    python tools/build_tutorials.py --ledger         # the stored size against the baseline, per notebook and chapter
    python tools/build_tutorials.py --contact-sheet 3   # tutorials/_review/03.html: every figure of chapter 3
    python tools/build_tutorials.py --baseline       # once: the size baseline of the visual layer's notebooks

Execution pins the numerical libraries to one thread.  With ``ULTRAFASTQ_TUTORIAL_SLOTS`` set to a directory, each
execution first takes one of two lock files there, so that parallel builds share a small machine.

The figures. A notebook's entry in its ``chapter.toml`` lists its figures in order as ``figures = ["kind:name@section",
...]``: the first is its opening figure; ``section`` is the number of its "## n." heading (0 before the first). The
kinds are those of a viz figure's record (card, setup, scenario, mechanism, result, explain, small_multiple, strip,
animation); a setup's name is its elements' ids joined by ">", a card's its class, a view's (mechanism or result) the
view's, a scenario's and an explanation's the preset. After execution the builder writes each figure's record (cell,
section, kind, name, time, stored bytes, the provenance of its values, its badge) into the notebook's metadata, with the
notebook's drawing time (``viz_ms``) and its stored image bytes; ``--check`` compares them with the manifest, and
``--ledger`` with the baseline. Pyplot figures are not listed: the ledger counts them.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
TUT = ROOT / "tutorials"
SRC = TUT / "_sources"
MARKER = re.compile(r"^# %%(?:\s*\[(markdown|md)\])?\s*$")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
MIN_PER_CHAPTER, MAX_PER_CHAPTER = 5, 15
CELL_TIMEOUT_S = 900
BASELINE = SRC / "visual_baseline.json"
REVIEW = TUT / "_review"
#: the notebooks' size allowance over the baseline (the notebooks before they drew with the visual layer: +150 %, for
#: the layer's figures stored as PNG, which GitHub's notebook view shows), each notebook's size limit and its drawing
#: time limit (``viz_ms``)
ALLOWANCE, NOTEBOOK_LIMIT_BYTES, VIZ_MS_LIMIT = 1.50, 2_000_000, 10_000
#: the growth drafted for each chapter (kB): the allowance is shared in proportion to it
DRAFTED_GROWTH_KB = {0: 923, 1: 465, 2: 794, 3: 922, 4: 1004, 5: 1244, 6: 592, 7: 826, 8: 471, 9: 388, 10: 670}
FIGURE_KINDS = ("card", "setup", "scenario", "mechanism", "result", "explain", "small_multiple", "strip", "animation",
                "glyphs", "plot")
OPENING_KINDS = ("setup", "scenario", "card", "mechanism")
FIGURE_RE = re.compile(r"^(?P<kind>[a-z_]+):(?P<name>.+)@(?P<section>\d+)$")
SECTION_RE = re.compile(r"^##\s+(\d+)\.", re.MULTILINE)


# ---------------------------------------------------------------------------------------------------------- sources
def parse_source(path: Path) -> list[tuple[str, str]]:
    """The cells of a percent-format source: a list of (kind, text), kind "markdown" or "code"."""
    cells: list[tuple[str, list[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = MARKER.match(line)
        if m:
            cells.append(("markdown" if m.group(1) else "code", []))
            continue
        if not cells:
            if line.strip():
                raise ValueError(f"{path}: text before the first cell marker: {line!r}")
            continue
        kind, lines = cells[-1]
        if kind == "markdown":
            if line.startswith("# "):
                line = line[2:]
            elif line.strip() == "#":
                line = ""
            elif line.strip():
                raise ValueError(f"{path}: a markdown line that is not a comment: {line!r}")
        lines.append(line)
    out = []
    for kind, lines in cells:
        text = "\n".join(lines).strip("\n")
        if text.strip():
            out.append((kind, text))
    if not out:
        raise ValueError(f"{path}: no cells")
    return out


def chapters() -> list[dict]:
    """Every chapter manifest, in order: number, dir, title, summary and its notebooks (file, title, summary,
    showcase, budget_s)."""
    found = []
    for d in sorted(p for p in SRC.iterdir() if p.is_dir() and (p / "chapter.toml").exists()):
        try:
            man = tomllib.loads((d / "chapter.toml").read_text(encoding="utf-8"))
            nbs = []
            for i, entry in enumerate(man.get("notebooks", []), start=1):
                nbs.append({"file": entry["file"], "title": entry["title"], "summary": entry.get("summary", ""),
                            "showcase": entry.get("showcase", ""), "budget_s": float(entry.get("budget_s", 120)),
                            "index": i, "source": d / f"{entry['file']}.py",
                            "figures": None if "figures" not in entry else
                            [parse_figure(f, f"{d.name}/{entry['file']}") for f in entry["figures"]]})
            found.append({"number": int(man["number"]), "dir": d.name, "title": man["title"],
                          "summary": man.get("summary", ""), "notebooks": nbs})
        except (tomllib.TOMLDecodeError, KeyError, ValueError) as exc:
            if os.environ.get("ULTRAFASTQ_TUTORIAL_STRICT", "1") == "1" and not os.environ.get("ULTRAFASTQ_TUTORIAL_SLOTS"):
                raise
            print(f"warning: {d.name}/chapter.toml skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
    found.sort(key=lambda c: c["number"])
    return found


def parse_figure(text: str, where: str = "") -> dict:
    """A manifest's figure, ``"kind:name@section"``, as ``{"kind", "name", "section"}``."""
    m = FIGURE_RE.match(str(text).strip())
    if m is None or m["kind"] not in FIGURE_KINDS:
        raise ValueError(f"{where}: the figure {text!r} is not 'kind:name@section' with a kind of "
                         f"{', '.join(FIGURE_KINDS)}")
    return {"kind": m["kind"], "name": m["name"], "section": int(m["section"])}


def figure_text(f: dict) -> str:
    """A figure as its manifest writes it."""
    return f"{f['kind']}:{f['name']}@{f['section']}"


def _label(ch: dict, nb: dict) -> str:
    return f"{ch['number']}.{nb['index']}"


# ---------------------------------------------------------------------------------------------------------- notebooks
def header_cell(ch: dict, nb: dict, version: str) -> str:
    tag = f" · showcase of direction {nb['showcase']}" if nb["showcase"] else ""
    return (f"# {_label(ch, nb)} {nb['title']}\n\n"
            f"*Chapter {ch['number']} · {ch['title']}*{tag} · ultrafastQ {version} · [chapter index](README.md)")


def footer_cell(all_ch: list[dict], ch: dict, nb: dict) -> str:
    flat = [(c, n) for c in all_ch for n in c["notebooks"]]
    k = next(i for i, (c, n) in enumerate(flat) if c is ch and n is nb)

    def link(i):
        c, n = flat[i]
        rel = f"{n['file']}.ipynb" if c is ch else f"../{c['dir']}/{n['file']}.ipynb"
        return f"[{_label(c, n)} {n['title']}]({rel})"

    parts = []
    if k > 0:
        parts.append(f"**Previous:** {link(k - 1)}")
    if k + 1 < len(flat):
        parts.append(f"**Next:** {link(k + 1)}")
    parts.append("[All tutorials](../README.md)")
    return "---\n" + " · ".join(parts)


def make_notebook(all_ch: list[dict], ch: dict, nb: dict, version: str):
    import nbformat
    cells = [nbformat.v4.new_markdown_cell(header_cell(ch, nb, version))]
    for kind, text in parse_source(nb["source"]):
        cells.append(nbformat.v4.new_markdown_cell(text) if kind == "markdown" else nbformat.v4.new_code_cell(text))
    cells.append(nbformat.v4.new_markdown_cell(footer_cell(all_ch, ch, nb)))
    note = nbformat.v4.new_notebook(cells=cells)
    note.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    note.metadata["language_info"] = {"name": "python"}
    note.metadata["ultrafastq"] = {"chapter": ch["number"], "chapter_dir": ch["dir"], "notebook": nb["file"],
                                   "label": _label(ch, nb), "title": nb["title"], "showcase": nb["showcase"] or None,
                                   "library_version": version, "executed": False, "runtime_s": None}
    for i, c in enumerate(note.cells):                       # stable ids: rebuilding a source gives the same notebook
        c["id"] = f"{nb['file'][:40]}-{i:02d}"
    return note


class _Slot:
    """One of two lock files of ``ULTRAFASTQ_TUTORIAL_SLOTS`` (no locking when it is unset)."""

    def __init__(self):
        self.fh = None

    def __enter__(self):
        d = os.environ.get("ULTRAFASTQ_TUTORIAL_SLOTS")
        if not d:
            return self
        Path(d).mkdir(parents=True, exist_ok=True)
        while True:
            for s in (0, 1):
                fh = open(Path(d) / f"slot{s}", "w")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.fh = fh
                    return self
                except BlockingIOError:
                    fh.close()
            time.sleep(2.0)

    def __exit__(self, *exc):
        if self.fh is not None:
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()


def execute(note, name: str) -> float:
    from jupyter_client import KernelManager
    from nbclient import NotebookClient
    for k in THREAD_VARIABLES:
        os.environ[k] = "1"
    os.environ.setdefault("PYTHONHASHSEED", "0")
    os.environ.pop("MPLBACKEND", None)                       # the inline backend of the kernel shows the figures
    with tempfile.TemporaryDirectory(prefix=f"tut_{name[:20]}_") as work, _Slot():
        km = KernelManager(kernel_name="python3", transport="ipc", ip=os.path.join(work, "kernel-ipc"))
        t0 = time.time()
        try:
            NotebookClient(note, km=km, timeout=CELL_TIMEOUT_S, record_timing=False,
                           resources={"metadata": {"path": work}}).execute()
        finally:
            if km.has_kernel:
                km.shutdown_kernel(now=True)
        return time.time() - t0


def clean(note) -> None:
    for c in note.cells:
        for key in ("execution", "ExecuteTime", "collapsed", "scrolled"):
            c.metadata.pop(key, None)
    note.metadata.pop("widgets", None)
    note.metadata["language_info"] = {"name": "python"}


# ---------------------------------------------------------------------------------------------------------- figures
def _joined(value) -> str:
    return value if isinstance(value, str) else "".join(value)


def _stored_bytes(mime: str, value) -> int:
    """The bytes an output's image takes in the notebook file: nbformat stores an SVG as a list of its lines (each a
    JSON string on its own indented line), a PNG as one base64 string."""
    text = _joined(value)
    if mime == "image/svg+xml":
        return sum(len(json.dumps(line, ensure_ascii=False).encode("utf-8")) + 8 for line in text.splitlines(True))
    return len(json.dumps(text).encode("utf-8")) + 6


#: the formats a notebook stores a figure in, the one ``viz.notebook()`` stores first
IMAGE_MIMES = ("image/png", "image/svg+xml")


def viz_record(output) -> dict | None:
    """The viz record of an output (``metadata["image/png"]["ultrafastq"]["viz"]``, or under ``image/svg+xml`` for a
    figure stored as SVG), if it holds one."""
    meta = output.get("metadata") or {}
    for mime in IMAGE_MIMES:
        md = meta.get(mime) or {}
        rec = (md.get("ultrafastq") or {}).get("viz") if isinstance(md, dict) else None
        if isinstance(rec, dict):
            return rec
    return None


def figure_outputs(note) -> list[dict]:
    """Every image output of a notebook, in order: its cell, section, MIME types, viz record (or None for a pyplot
    figure), stored bytes and text."""
    out = []
    section = 0
    for i, c in enumerate(note["cells"]):
        if c["cell_type"] == "markdown":
            heads = SECTION_RE.findall(_joined(c["source"]))
            if heads:
                section = int(heads[-1])
            continue
        if c["cell_type"] != "code":
            continue
        for k, o in enumerate(c.get("outputs", [])):
            if o.get("output_type") not in ("display_data", "execute_result"):
                continue
            data = o.get("data", {})
            images = [m for m in IMAGE_MIMES if m in data]
            if not images:
                continue
            rec = viz_record(o)
            out.append({"cell": i, "output": k, "section": section, "mimes": images, "record": rec,
                        "bytes": sum(_stored_bytes(m, data[m]) for m in images),
                        "text": _joined(data.get("text/plain", "")), "data": {m: data[m] for m in images}})
    return out


def figure_stats(note) -> dict:
    """The records a builder writes into the notebook's metadata: its viz figures (cell, section, kind, name, time,
    stored bytes, provenance, badge), their drawing time, the stored image bytes by format and the number of pyplot
    figures (PNG figures without a viz record)."""
    figs, svg, png, n_png, ms = [], 0, 0, 0, 0
    for f in figure_outputs(note):
        if "image/png" in f["mimes"]:
            n_png += f["record"] is None
            png += _stored_bytes("image/png", f["data"]["image/png"])
        if "image/svg+xml" in f["mimes"]:
            svg += _stored_bytes("image/svg+xml", f["data"]["image/svg+xml"])
        rec = f["record"]
        if rec is None:
            continue
        figs.append({"cell": f["cell"], "section": f["section"], "kind": rec.get("kind"), "name": rec.get("name"),
                     "ms": int(rec.get("ms") or 0), "bytes": f["bytes"], "params": rec.get("params") or {},
                     "badge": rec.get("badge")})
        ms += int(rec.get("ms") or 0)
    return {"figures": figs, "viz_ms": ms, "image_bytes": {"svg": svg, "png": png}, "png_figures": n_png}


def build_one(all_ch, ch, nb, *, run=True) -> dict:
    import nbformat

    import ultrafastq
    note = make_notebook(all_ch, ch, nb, ultrafastq.__version__)
    out = TUT / ch["dir"] / f"{nb['file']}.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"notebook": f"{ch['dir']}/{nb['file']}", "executed": False, "runtime_s": None, "error": None}
    if run:
        try:
            t = execute(note, nb["file"])
        except Exception as exc:  # noqa: BLE001 -- the failed notebook is kept for its author, never shipped
            fail = Path(tempfile.gettempdir()) / f"FAILED_{ch['dir']}_{nb['file']}.ipynb"
            nbformat.write(note, fail)
            report["error"] = f"{type(exc).__name__}: {str(exc)[-3000:]} (partial notebook: {fail})"
            return report
        note.metadata["ultrafastq"].update(executed=True, runtime_s=round(t, 1))
        report.update(executed=True, runtime_s=round(t, 1))
        if t > nb["budget_s"]:
            report["over_budget"] = f"{t:.0f} s against a budget of {nb['budget_s']:.0f} s"
        stats = figure_stats(note)
        note.metadata["ultrafastq"].update(figures=stats["figures"], viz_ms=stats["viz_ms"],
                                           image_bytes=stats["image_bytes"])
        report["figures"] = len(stats["figures"])
        report["viz_ms"] = stats["viz_ms"]
    clean(note)
    nbformat.write(note, out)
    report["bytes"] = out.stat().st_size
    return report


# ---------------------------------------------------------------------------------------------------------- checks
def check(all_ch=None, *, version=None) -> list[str]:
    """Problems of the stored notebooks: missing or extra files, cells that differ from the sources, cells not
    executed, error outputs, another library version, chapters outside 5-15 notebooks, one showcase per direction."""
    import ultrafastq
    all_ch = chapters() if all_ch is None else all_ch
    version = ultrafastq.__version__ if version is None else version
    problems = []
    showcases = {}
    for ch in all_ch:
        n = len(ch["notebooks"])
        if not MIN_PER_CHAPTER <= n <= MAX_PER_CHAPTER:
            problems.append(f"chapter {ch['dir']}: {n} notebooks (between {MIN_PER_CHAPTER} and {MAX_PER_CHAPTER})")
        listed = {nb["file"] for nb in ch["notebooks"]}
        stored = {p.stem for p in (TUT / ch["dir"]).glob("*.ipynb")} if (TUT / ch["dir"]).exists() else set()
        sources = {p.stem for p in (SRC / ch["dir"]).glob("*.py")}
        for extra in sorted(stored - listed):
            problems.append(f"{ch['dir']}/{extra}.ipynb is not in the chapter's manifest")
        for extra in sorted(sources - listed):
            problems.append(f"_sources/{ch['dir']}/{extra}.py is not in the chapter's manifest")
        for nb in ch["notebooks"]:
            name = f"{ch['dir']}/{nb['file']}"
            path = TUT / ch["dir"] / f"{nb['file']}.ipynb"
            if not nb["source"].exists():
                problems.append(f"{name}: no source")
                continue
            if not path.exists():
                problems.append(f"{name}: not built")
                continue
            d = json.loads(path.read_text(encoding="utf-8"))
            cells = d["cells"][1:-1]
            want = parse_source(nb["source"])
            got = [(c["cell_type"], "".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for c in cells]
            if got != want:
                problems.append(f"{name}: its cells differ from the source (rebuild it)")
            meta = d.get("metadata", {}).get("ultrafastq", {})
            if meta.get("library_version") != version:
                problems.append(f"{name}: built with {meta.get('library_version')}, the library is {version}")
            if not meta.get("executed"):
                problems.append(f"{name}: not executed")
            for c in cells:
                if c["cell_type"] != "code":
                    continue
                if not c.get("execution_count"):
                    problems.append(f"{name}: a code cell without an execution count")
                    break
                if any(o.get("output_type") == "error" for o in c.get("outputs", [])):
                    problems.append(f"{name}: a cell raised")
                    break
            if nb["showcase"]:
                showcases.setdefault(nb["showcase"], []).append(name)
    for direction in ("harmonic_state", "driver_back_action", "photoelectrons", "solids", "molecules", "collective", "metrology"):
        if len(showcases.get(direction, [])) != 1:
            problems.append(f"direction {direction}: {len(showcases.get(direction, []))} showcase notebooks (one wanted)")
    return problems


def _stored(ch: dict, nb: dict) -> dict | None:
    path = TUT / ch["dir"] / f"{nb['file']}.ipynb"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def notebook_figure_problems(ch: dict, nb: dict, d: dict | None = None) -> list[str]:
    """The figure problems of one stored notebook: its recorded figures against its manifest (kind, name, section and
    order), a figure stored twice (PNG and SVG in one output), a viz figure stored without its record or as SVG (which
    GitHub's notebook view does not show), a figure without its description, records that disagree with the outputs,
    a notebook over its size or drawing-time limit."""
    name = f"{ch['dir']}/{nb['file']}"
    d = _stored(ch, nb) if d is None else d
    if d is None:
        return [f"{name}: not built"]
    problems = []
    outs = figure_outputs(d)
    for f in outs:
        where = f"{name}, cell {f['cell']}"
        if len(f["mimes"]) > 1:
            problems.append(f"{where}: a figure stored twice ({' and '.join(f['mimes'])})")
        if f["record"] is None and f["text"].startswith("<VizFigure"):
            problems.append(f"{where}: a viz figure stored without its record (call viz.notebook() in the first cell)")
        rec = f["record"]
        if rec is not None and "image/svg+xml" in f["mimes"]:
            problems.append(f"{where}: a viz figure stored as SVG, which GitHub's notebook view does not show "
                            f"(viz.notebook() stores PNG)")
        if rec is not None:
            if not str(rec.get("description") or "").strip():
                problems.append(f"{where}: a figure without its description")
            if rec.get("kind") not in FIGURE_KINDS:
                problems.append(f"{where}: a figure of kind {rec.get('kind')!r}")
    for c in d["cells"]:
        for o in c.get("outputs", []) if c["cell_type"] == "code" else []:
            text = _joined(o.get("data", {}).get("text/plain", "")) if o.get("output_type") == "execute_result" else ""
            if text.startswith("<VizFigure") and not any(m in o.get("data", {}) for m in IMAGE_MIMES):
                problems.append(f"{name}: a viz figure printed as text (call viz.notebook() in the first cell)")
    meta = d.get("metadata", {}).get("ultrafastq", {})
    stats = figure_stats(d)
    got = [{k: f[k] for k in ("kind", "name", "section")} for f in stats["figures"]]
    if "figures" not in meta:
        problems.append(f"{name}: no figure records in its metadata (rebuild it)")
    elif meta["figures"] != stats["figures"] or meta.get("viz_ms") != stats["viz_ms"] \
            or meta.get("image_bytes") != stats["image_bytes"]:
        problems.append(f"{name}: its figure records disagree with its outputs (rebuild it)")
    want = nb.get("figures")
    if want is None:
        problems.append(f"{name}: its manifest lists no figures")
    elif got != want:
        problems.append(f"{name}: figures {[figure_text(f) for f in got]}, the manifest lists "
                        f"{[figure_text(f) for f in want]}")
    path = TUT / ch["dir"] / f"{nb['file']}.ipynb"
    if path.exists() and path.stat().st_size >= NOTEBOOK_LIMIT_BYTES:
        problems.append(f"{name}: {path.stat().st_size} bytes (under {NOTEBOOK_LIMIT_BYTES})")
    if stats["viz_ms"] > VIZ_MS_LIMIT:
        problems.append(f"{name}: {stats['viz_ms']} ms of drawing (at most {VIZ_MS_LIMIT})")
    return problems


def check_figures(all_ch=None) -> list[str]:
    """The visual layer's checks of the stored notebooks (``--check``): every notebook's figures
    (:func:`notebook_figure_problems`), and the total stored size within the allowance over the baseline."""
    all_ch = chapters() if all_ch is None else all_ch
    problems = []
    for ch in all_ch:
        for nb in ch["notebooks"]:
            problems += notebook_figure_problems(ch, nb)
    led = ledger(all_ch)
    if led is None:
        problems.append(f"no size baseline ({BASELINE.relative_to(ROOT)}; python tools/build_tutorials.py --baseline)")
    elif led["total"]["now"] > led["total"]["limit"]:
        problems.append(f"the notebooks take {led['total']['now']} bytes, more than {1 + ALLOWANCE:.2f} times the "
                        f"baseline's {led['total']['then']} ({led['total']['limit']})")
    return problems


# ---------------------------------------------------------------------------------------------------------- ledger
def notebook_size(d: dict, path: Path) -> dict:
    """A stored notebook's numbers for the ledger: bytes, pyplot figures (PNG without a viz record) and their bytes,
    viz figures and their bytes, runtime and drawing time."""
    outs = figure_outputs(d)
    png = [f for f in outs if "image/png" in f["mimes"] and f["record"] is None]
    viz = [f for f in outs if f["record"] is not None]
    meta = d.get("metadata", {}).get("ultrafastq", {})
    return {"bytes": path.stat().st_size, "png": len(png),
            "png_bytes": sum(_stored_bytes("image/png", f["data"]["image/png"]) for f in png),
            "viz": len(viz), "viz_bytes": sum(f["bytes"] for f in viz), "runtime_s": meta.get("runtime_s"),
            "viz_ms": sum(int(f["record"].get("ms") or 0) for f in viz), "library_version": meta.get("library_version")}


def write_baseline(all_ch=None) -> dict:
    """Write the size baseline (once: it is committed and never rewritten): every stored notebook's bytes, PNG
    figures and their bytes, viz figures and runtime, before the visual layer revises the notebooks."""
    if BASELINE.exists():
        raise SystemExit(f"{BASELINE.relative_to(ROOT)} exists: the baseline is written once and never rewritten")
    all_ch = chapters() if all_ch is None else all_ch
    rows, versions = {}, set()
    for ch in all_ch:
        for nb in ch["notebooks"]:
            d = _stored(ch, nb)
            if d is None:
                raise SystemExit(f"{ch['dir']}/{nb['file']}: not built; the baseline needs every notebook")
            row = notebook_size(d, TUT / ch["dir"] / f"{nb['file']}.ipynb")
            versions.add(row.pop("library_version"))
            rows[f"{ch['dir']}/{nb['file']}"] = row
    total = sum(r["bytes"] for r in rows.values())
    import datetime
    out = {"about": "The stored size of the tutorial notebooks before revised them "
                    "(tools/build_tutorials.py --baseline; written once, never rewritten). The ledger "
                    "(--ledger) and tests/test_tutorials.py compare the notebooks with it.",
           "library_version": sorted(v for v in versions if v), "date": datetime.date.today().isoformat(),
           "notebooks": rows, "total_bytes": total, "png": sum(r["png"] for r in rows.values()),
           "png_bytes": sum(r["png_bytes"] for r in rows.values())}
    BASELINE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def ledger(all_ch=None) -> dict | None:
    """The notebooks' stored size against the baseline: per notebook (bytes then and now, PNGs removed, viz figures
    added, drawing time), per chapter (with its share of the allowance, shared in proportion to the drafted growth,
    and the cumulative slack: a chapter may exceed its share by what earlier chapters left unused), and in all."""
    if not BASELINE.exists():
        return None
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    all_ch = chapters() if all_ch is None else all_ch
    allowance = ALLOWANCE * base["total_bytes"]
    drafted = sum(DRAFTED_GROWTH_KB.values())
    rows, chap_rows, slack = [], [], 0.0
    for ch in all_ch:
        c_then = c_now = 0
        c_png_then = c_png_now = c_viz = c_ms = 0
        for nb in ch["notebooks"]:
            key = f"{ch['dir']}/{nb['file']}"
            then = base["notebooks"].get(key, {"bytes": 0, "png": 0, "png_bytes": 0, "viz": 0})
            d = _stored(ch, nb)
            now = notebook_size(d, TUT / ch["dir"] / f"{nb['file']}.ipynb") if d is not None else \
                {"bytes": 0, "png": 0, "png_bytes": 0, "viz": 0, "viz_bytes": 0, "viz_ms": 0}
            rows.append({"notebook": key, "label": _label(ch, nb), "then": then["bytes"], "now": now["bytes"],
                         "png_then": then["png"], "png_now": now["png"], "viz_then": then.get("viz", 0),
                         "viz_now": now["viz"], "viz_bytes": now["viz_bytes"], "viz_ms": now["viz_ms"]})
            c_then += then["bytes"]
            c_now += now["bytes"]
            c_png_then += then["png"]
            c_png_now += now["png"]
            c_viz += now["viz"] - then.get("viz", 0)
            c_ms += now["viz_ms"]
        share = allowance * DRAFTED_GROWTH_KB.get(ch["number"], 0) / drafted
        slack += share - (c_now - c_then)
        chap_rows.append({"chapter": ch["number"], "dir": ch["dir"], "then": c_then, "now": c_now,
                          "growth": c_now - c_then, "share": int(round(share)), "slack": int(round(slack)),
                          "png_removed": c_png_then - c_png_now, "viz_added": c_viz, "viz_ms": c_ms})
    then_total = base["total_bytes"]
    now_total = sum(r["now"] for r in rows)
    return {"notebooks": rows, "chapters": chap_rows,
            "total": {"then": then_total, "now": now_total, "growth": now_total - then_total,
                      "limit": int(then_total * (1 + ALLOWANCE)), "allowance": ALLOWANCE}}


def ledger_text(led: dict, *, notebooks: bool = True) -> str:
    def kb(b: float) -> str:
        return f"{b / 1000:,.0f}"
    lines = []
    if notebooks:
        lines += ["notebook                                              then kB   now kB    growth  PNG then→now  viz "
                  "then→now  viz ms"]
        for r in led["notebooks"]:
            g = r["now"] - r["then"]
            pct = f"{100 * g / r['then']:+.0f} %" if r["then"] else ""
            lines.append(f"{r['label']:>5} {r['notebook'][:46]:<46} {kb(r['then']):>8} {kb(r['now']):>8} {pct:>9}  "
                         f"{r['png_then']:>4} → {r['png_now']:<4}   {r['viz_then']:>3} → {r['viz_now']:<4}  "
                         f"{r['viz_ms']:>6}")
        lines.append("")
    lines.append("chapter                               then kB   now kB   growth  share kB  slack kB  PNGs removed  "
                 "viz added  viz ms")
    for c in led["chapters"]:
        pct = f"{100 * c['growth'] / c['then']:+.1f} %" if c["then"] else ""
        lines.append(f"{c['chapter']:>2} {c['dir']:<33} {kb(c['then']):>8} {kb(c['now']):>8} {pct:>8} "
                     f"{kb(c['share']):>9} {kb(c['slack']):>9} {c['png_removed']:>13} {c['viz_added']:>10} "
                     f"{c['viz_ms']:>7}")
    t = led["total"]
    lines.append(f"all: {kb(t['then'])} kB then, {kb(t['now'])} kB now ({100 * t['growth'] / t['then']:+.1f} %); "
                 f"the allowance +{100 * t['allowance']:.0f} % allows {kb(t['limit'])} kB")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------- contact sheets
def _html_escape(s: str) -> str:
    import html
    return html.escape(str(s), quote=True)


def _figure_html(f: dict, label: str) -> str:
    import base64
    rec = f["record"]
    if "image/svg+xml" in f["data"]:
        src = "data:image/svg+xml;base64," + base64.b64encode(_joined(f["data"]["image/svg+xml"]).encode()).decode()
    else:
        src = "data:image/png;base64," + "".join(_joined(f["data"]["image/png"]).split())
    if rec is not None:
        kind, name, badge = rec.get("kind"), rec.get("name"), rec.get("badge") or "—"
        prov = " · ".join(f"{k} {v}" for k, v in (rec.get("params") or {}).items()) or "—"
        desc = rec.get("description") or ""
        extra = ""
        if rec.get("kind") == "explain":
            extra = f"<div class='m'>modes: {_html_escape(rec.get('modes'))}" + \
                    (f" · answer: {_html_escape(rec.get('answer'))}" if rec.get("answer") else "") + "</div>"
        head = (f"<b>{label} §{f['section']}</b> <span class='k'>{_html_escape(kind)}</span> "
                f"<b>{_html_escape(name)}</b> · {f['bytes'] / 1000:.1f} kB · badge {_html_escape(badge)} · "
                f"{int(rec.get('ms') or 0)} ms")
        body = f"<div class='m'>{_html_escape(prov)}</div>{extra}<div class='d'>{_html_escape(desc)}</div>"
    else:
        head = (f"<b>{label} §{f['section']}</b> <span class='k p'>pyplot</span> (PNG) · {f['bytes'] / 1000:.1f} kB "
                f"· cell {f['cell']}")
        body = ""
    return f"<div class='f'><div class='h'>{head}</div>{body}<img src='{src}' alt='{_html_escape(f['text'][:300])}'>" \
           f"</div>"


def contact_sheet(number: int, all_ch=None, *, before: Path | None = None) -> Path:
    """``tutorials/_review/NN.html``: every figure of chapter ``number`` in notebook order, each with its notebook,
    section, kind, name, bytes, badge and the provenance of its values (pyplot figures too); with ``before``, a
    directory holding an earlier ``tutorials/``, each notebook's earlier figures under its own."""
    all_ch = chapters() if all_ch is None else all_ch
    ch = next((c for c in all_ch if c["number"] == int(number)), None)
    if ch is None:
        raise SystemExit(f"no chapter {number}")
    led = ledger(all_ch)
    parts = [f"<h1>Chapter {ch['number']}: {_html_escape(ch['title'])}</h1>"]
    if led is not None:
        c = next(r for r in led["chapters"] if r["chapter"] == ch["number"])
        parts.append(f"<p>stored: {c['then'] / 1000:,.0f} kB in the size baseline, {c['now'] / 1000:,.0f} kB now "
                     f"({c['growth'] / 1000:+,.0f} kB; share {c['share'] / 1000:,.0f} kB; cumulative slack "
                     f"{c['slack'] / 1000:,.0f} kB); {c['png_removed']} PNGs removed, {c['viz_added']} viz figures "
                     f"added, {c['viz_ms']} ms of drawing.</p>")
    for nb in ch["notebooks"]:
        label = _label(ch, nb)
        d = _stored(ch, nb)
        parts.append(f"<h2>{label} {_html_escape(nb['title'])}</h2>")
        if nb.get("figures") is not None:
            parts.append("<p class='m'>manifest: " + _html_escape(", ".join(figure_text(f) for f in nb["figures"]))
                         + "</p>")
        if d is None:
            parts.append("<p>not built</p>")
            continue
        parts += [_figure_html(f, label) for f in figure_outputs(d)]
        if before is not None:
            old = before / ch["dir"] / f"{nb['file']}.ipynb"
            if old.exists():
                od = json.loads(old.read_text(encoding="utf-8"))
                figs = figure_outputs(od)
                parts.append(f"<details><summary>before: {len(figs)} figures, {old.stat().st_size / 1000:,.0f} kB"
                             f"</summary>" + "".join(_figure_html(f, label + " (before)") for f in figs) +
                             "</details>")
    css = ("body{font:13px/1.4 system-ui,sans-serif;margin:16px;max-width:1100px;color:#222}"
           "h2{margin-top:28px;border-top:1px solid #ccc;padding-top:10px}.f{margin:12px 0 18px}"
           ".h{margin-bottom:4px}.k{background:#eef;border-radius:3px;padding:0 4px}.p{background:#fee}"
           ".m{color:#555;font-size:12px}.d{color:#333;font-size:12px;font-style:italic;margin:2px 0 6px}"
           "img{max-width:100%;border:1px solid #eee}details{margin:8px 0 0 12px}")
    REVIEW.mkdir(parents=True, exist_ok=True)
    out = REVIEW / f"{ch['number']:02d}.html"
    out.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>Chapter {ch['number']} figures</title>"
                   f"<style>{css}</style></head><body>" + "\n".join(parts) + "</body></html>", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------------------------------------- indexes
#: the optional packages that notebooks import, with the name each goes by and the extra of pyproject.toml that
#: installs it
OPTIONAL_PACKAGES = {"qutip": ("QuTiP", "qutip"), "pyscf": ("PySCF", "chemistry"), "h5py": ("h5py", "io")}


def optional_imports(all_ch=None) -> dict:
    """``{package: [labels]}``: the notebooks (``chapter.index``) whose sources import an optional package of
    :data:`OPTIONAL_PACKAGES` (an ``import`` or ``from`` statement of the package at the start of a line)."""
    all_ch = chapters() if all_ch is None else all_ch
    found: dict = {pkg: [] for pkg in OPTIONAL_PACKAGES}
    for c in all_ch:
        for nb in c["notebooks"]:
            text = nb["source"].read_text(encoding="utf-8") if nb["source"].exists() else ""
            for pkg in OPTIONAL_PACKAGES:
                if re.search(rf"^\s*(?:import|from)\s+{pkg}\b", text, re.M):
                    found[pkg].append(f"{c['number']}.{nb['index']}")
    return found


def _listed(labels: list) -> str:
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def optional_text(all_ch=None) -> tuple:
    """The sentence that names the notebooks which need an optional package, and the extras of the install line that
    covers every tutorial (``notebooks``, the extras of those packages, and ``perf``)."""
    found = {pkg: nbs for pkg, nbs in optional_imports(all_ch).items() if nbs}
    extras = ["notebooks"] + [OPTIONAL_PACKAGES[pkg][1] for pkg in found] + ["perf"]
    parts = [f"{OPTIONAL_PACKAGES[pkg][0]} (extra `{OPTIONAL_PACKAGES[pkg][1]}`: {_listed(nbs)})" for pkg, nbs in found.items()]
    return _listed(parts), ",".join(extras)


def index_texts(all_ch=None) -> dict:
    """The generated indexes: ``{path: text}`` for ``tutorials/README.md`` and every chapter's ``README.md``."""
    all_ch = chapters() if all_ch is None else all_ch
    total = sum(len(c["notebooks"]) for c in all_ch)
    optional, extras = optional_text()                        # of every chapter, whatever the selection
    rows = [f"| {c['number']} | [{c['title']}]({c['dir']}/README.md) | {len(c['notebooks'])} | {c['summary']} |" for c in all_ch]
    out = {TUT / "README.md": (
        "# ultrafastQ tutorials\n\n"
        "<!-- generated by tools/build_tutorials.py from tutorials/_sources/*/chapter.toml; do not edit -->\n\n"
        f"{len(all_ch)} chapters, {total} notebooks. Each notebook runs on its own, from a fresh kernel, in under "
        "two minutes on one core (three take two to three minutes: 2.14, 4.10 and 10.15), and ends with checks of "
        "its results; they are stored with the outputs of the release, which executes every one of them.\n\n"
        "| Chapter | Title | Notebooks | What it covers |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
        "## Running them\n\n"
        "```bash\npip install -e \".[notebooks]\"          # the library with matplotlib and Jupyter\n"
        f"pip install -e \".[{extras}]\"   # with every package the notebooks import, and Numba\n"
        "jupyter lab tutorials/                    # open any notebook\n"
        "python tools/build_tutorials.py 2         # rebuild and execute chapter 2 from its sources\n```\n\n"
        f"The `notebooks` extra is enough for most notebooks. Those that import an optional package need its extra: {optional}. "
        "Numba (extra `perf`) is optional, but the 3D TDSE notebooks of chapter 10 keep the times stated above only "
        "with it: without it the solver runs on its NumPy kernels.\n\n"
        "The notebooks are generated from percent-format sources in `_sources/` (one file per notebook and a "
        "`chapter.toml` per chapter): edit the source and rebuild, never the notebook (`tests/test_tutorials.py` "
        "checks that they agree). Seven notebooks are the showcases of the research directions of the question layer, one each: "
        "they start from a preset scenario and end with a certified answer, and the evidence gates of the directions "
        "count them.\n")}
    for c in all_ch:
        lines = [f"# Chapter {c['number']}: {c['title']}", "",
                 "<!-- generated by tools/build_tutorials.py from chapter.toml; do not edit -->", "", c["summary"], "",
                 "| # | Notebook | What it shows |", "|---|---|---|"]
        for nb in c["notebooks"]:
            tag = f" (showcase {nb['showcase']})" if nb["showcase"] else ""
            lines.append(f"| {_label(c, nb)} | [{nb['title']}]({nb['file']}.ipynb){tag} | {nb['summary']} |")
        lines += ["", "[All tutorials](../README.md)", ""]
        out[TUT / c["dir"] / "README.md"] = "\n".join(lines)
    return out


def write_indexes(all_ch=None) -> None:
    for path, text in index_texts(all_ch).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------- main
def _select(all_ch, what: str):
    chap, _, note = what.partition("/")
    for c in all_ch:
        if chap == c["dir"] or (chap.isdigit() and int(chap) == c["number"]):
            if not note:
                return [(c, nb) for nb in c["notebooks"]]
            hits = [(c, nb) for nb in c["notebooks"] if nb["file"] == note or nb["file"].startswith(note)]
            if len(hits) != 1:
                raise SystemExit(f"{what}: {len(hits)} notebooks match")
            return hits
    raise SystemExit(f"{what}: no such chapter")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*", help="chapters (number or directory) or chapter/notebook")
    ap.add_argument("--no-execute", action="store_true", help="build the cells without executing them")
    ap.add_argument("--check", action="store_true", help="check the stored notebooks against their sources")
    ap.add_argument("--index", action="store_true", help="write the indexes only")
    ap.add_argument("--showcases", action="store_true", help="build the seven showcases only")
    ap.add_argument("--baseline", action="store_true", help="write the size baseline (once; never rewritten)")
    ap.add_argument("--ledger", action="store_true", help="print the stored size against the baseline")
    ap.add_argument("--contact-sheet", type=int, metavar="N", help="write tutorials/_review/NN.html for chapter N")
    ap.add_argument("--before", type=Path, help="with --contact-sheet: a tutorials/ directory of an earlier build")
    args = ap.parse_args(argv)
    all_ch = chapters()
    if args.check:
        problems = check(all_ch)
        print("\n".join(problems) if problems else f"{sum(len(c['notebooks']) for c in all_ch)} notebooks agree with their sources")
        visual = check_figures(all_ch)
        print("\n".join(visual) if visual else "their figures agree with the manifests, each stored once, within the "
              "size allowance")
        return 1 if problems or visual else 0
    if args.baseline:
        out = write_baseline(all_ch)
        print(f"{BASELINE.relative_to(ROOT)}: {len(out['notebooks'])} notebooks, {out['total_bytes']:,} bytes, "
              f"{out['png']} PNG figures ({out['png_bytes']:,} bytes)")
        return 0
    if args.ledger:
        led = ledger(all_ch)
        if led is None:
            print(f"no baseline: python tools/build_tutorials.py --baseline writes {BASELINE.relative_to(ROOT)}")
            return 1
        print(ledger_text(led))
        return 0 if led["total"]["now"] <= led["total"]["limit"] else 1
    if args.contact_sheet is not None:
        print(contact_sheet(args.contact_sheet, all_ch, before=args.before))
        return 0
    if args.index:
        write_indexes(all_ch)
        return 0
    todo = [x for t in args.targets for x in _select(all_ch, t)] if args.targets else \
        [(c, nb) for c in all_ch for nb in c["notebooks"]]
    if args.showcases:
        todo = [(c, nb) for c, nb in todo if nb["showcase"]]
    failed = 0
    for c, nb in todo:
        r = build_one(all_ch, c, nb, run=not args.no_execute)
        status = "FAILED" if r["error"] else ("built" if not r["executed"] else f"{r['runtime_s']:.0f} s")
        extra = f"  OVER BUDGET: {r['over_budget']}" if r.get("over_budget") else ""
        size = f", {r['bytes'] / 1024:.0f} KiB" if r.get("bytes") else ""
        print(f"{r['notebook']}: {status}{size}{extra}", flush=True)
        if r["error"]:
            print(r["error"], file=sys.stderr, flush=True)
            failed += 1
    if not args.targets and not args.showcases:
        write_indexes(all_ch)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
