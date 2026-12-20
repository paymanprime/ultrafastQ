"""The generated pages of the documentation site, written into docs/_generated/ (not committed; docs/conf.py runs this
before Sphinx reads the sources):

* records/: the reproduced-papers gallery, one page per benchmark record with reproduced-data (RD) or model-with-
  published-parameters (MP) evidence, from the stored validation suite and the evidence graph: the paper with its DOI
  and provenance, the platform and the published quantities, every check with its kind, evidence class, library and
  published values, residual and pull, the reproduction protocol that judges it, the measured dataset (or its licence
  note), and the questions and claims of the papers that rest on it; records/index.md lists them;
* api/: the API reference, one page per namespace of the public API (the tiers of ``ultrafastq.api_stability``), every
  public symbol of the snapshot with its kind and the first line of its documentation; the namespaces whose docstrings
  pass the numpydoc validation of the documentation's quality gate are rendered in full by autodoc;
* notebooks/tutorials/: the tutorial notebooks of the eleven chapters, copied with the outputs of the release (the release
  and the CI execute them), with the chapters' indexes of ``tools/build_tutorials.py`` and their tables of contents;
* the pages of the repository's own Markdown files the site shows (the guide, contributing, the changelog);
* gallery/: the images of the visual layer's gallery: every entry of docs/gallery/*.md drawn by the code
  its page prints (``tools/build_gallery.py --images``), as SVG, and the three animations as their players; each image
  measured against the gallery's deterministic gates (sizes, overlapping labels, text outside a figure, type, a
  description), and a failed gate fails the build. ``--no-gallery`` leaves the images out (a quick local build; Sphinx
  then warns of every missing image).
Usage: python docs/gen_site.py [--suite SUITE.pkl] [--no-gallery]   (default: the stored suite)"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "_generated"
sys.path.insert(0, str(ROOT / "src"))

#: The namespaces whose public docstrings pass the numpydoc validation (tests/test_docs_site.py): rendered by autodoc.
VALIDATED = ("conventions", "units", "citation")
#: The repository's Markdown files the site includes, with their page names.
REPOSITORY_PAGES = {"GUIDE.md": "guide", "CONTRIBUTING.md": "contributing", "CHANGELOG.md": "changelog",
                    "GOVERNANCE.md": "governance", "DEPRECATION_POLICY.md": "deprecation_policy",
                    "workflows/README.md": "workflows"}


def _md_escape(x) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def _num(x, digits=4) -> str:
    if x is None:
        return "—"
    try:
        return f"{float(x):.{digits}g}"
    except (TypeError, ValueError):
        return _md_escape(x)


def record_pages(suite: dict, out: Path) -> list:
    from ultrafastq.benchmarks import get_benchmark
    from ultrafastq.benchmarks.dashboard import EVIDENCE_CLASSES, evidence_class
    from ultrafastq.benchmarks.evidence import build_graph
    from ultrafastq.benchmarks.protocols import protocol_for_check
    g = build_graph(suite)
    by_record: dict = {}
    for r in suite["results"]:
        by_record.setdefault(r.benchmark, []).append(r)
    keys = sorted(k for k, rs in by_record.items() if any(evidence_class(r) in ("RD", "MP") for r in rs))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in keys:
        ds = get_benchmark(k)
        rs = by_record[k]
        classes: dict = {}
        for r in rs:
            classes[evidence_class(r)] = classes.get(evidence_class(r), 0) + 1
        n_pass = sum(bool(r.passed) for r in rs)
        lines = [f"# {k}", "", f"**{_md_escape(ds.paper)}** ({ds.year}), {_md_escape(ds.reference)}"
                 + (f", doi:[{ds.doi}](https://doi.org/{ds.doi})" if ds.doi else "") + f" — {ds.provenance}.", "",
                 f"Platform: {_md_escape(ds.platform)}. Checks: {n_pass} of {len(rs)} pass; evidence classes: "
                 + ", ".join(f"{c} {n}" for c, n in sorted(classes.items())) + ".", ""]
        if ds.quantities:
            lines += ["## Published quantities", "", "| Quantity | Value | Unit | Confidence | Note |", "|---|---|---|---|---|"]
            for q, v in ds.quantities.items():
                lines.append(f"| {_md_escape(q)} | {_md_escape(v.get('value'))} | {_md_escape(v.get('unit', ''))} | "
                             f"{_md_escape(v.get('confidence', ''))} | {_md_escape(v.get('note', ''))} |")
            lines.append("")
        lines += ["## The checks", "", "| Check | Kind | Class | Library | Published | Residual | Pull | Protocol | Passed |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            p = protocol_for_check(r.benchmark, r.check)
            meas = "—" if r.measured is None else _num(r.measured) + ("" if r.uncertainty is None else f" ± {_num(r.uncertainty, 3)}")
            lines.append(f"| {_md_escape(r.check)} | {r.kind} | {evidence_class(r)} | {_num(r.computed)} | {meas} | "
                         f"{_num(r.residual, 3)} | {_num(r.pull, 3)} | {p.name if p is not None else '—'} | "
                         f"{'yes' if r.passed else 'no'} |")
        lines.append("")
        rid = f"record:{k}"
        data = [d.split(":", 1)[1] for d in g.out(rid, "has_data")] if rid in g.nodes else []
        if data:
            lines += ["## Measured data", ""]
            for d in data:
                n = g.nodes[f"dataset:{d}"]
                lines.append(f"- dataset `{d}` (uqdata 1.0): {', '.join(n.get('observables', []))}; licence: "
                             f"{_md_escape(n.get('licence'))} ({_md_escape(n.get('redistribution'))})")
            lines.append("")
        checks = [c for c in g.into(rid, "tests_against") if g.nodes.get(c, {}).get("kind") == "check"] if rid in g.nodes else []
        questions = sorted({q.split(":", 1)[1] for c in checks for q in g.into(c, "backed_by")})
        claims = sorted({cl for c in checks for cl in g.into(c, "supported_by") if g.nodes.get(cl, {}).get("kind") == "claim"})
        if questions or claims:
            lines += ["## What rests on it", ""]
            if questions:
                lines.append("Questions: " + ", ".join(f"`{q}`" for q in questions) + ".")
            if claims:
                lines.append("Claims of the papers: " + ", ".join(f"`{c}`" for c in claims) + ".")
            lines.append("")
        lines += [f"Classes: {'; '.join(f'{c}: {EVIDENCE_CLASSES.get(c, c)}' for c in sorted(classes) if c in EVIDENCE_CLASSES)}.",
                  "Generated by `docs/gen_site.py` from the stored validation suite and the evidence graph.", ""]
        (out / f"{k}.md").write_text("\n".join(lines), encoding="utf-8")
        rows.append((k, ds, classes, n_pass, len(rs)))
    idx = ["# Reproduced papers", "",
           f"{len(keys)} benchmark records compare the library with published data (RD) or evaluate it with published "
           "parameters (MP). Each page is generated from the stored validation suite and the evidence graph: the paper, "
           "its quantities, every check with its residual and pull, the protocol that judges it, the measured data, and "
           "what rests on it.", "", "```{toctree}", ":hidden:", ""] + keys + ["```", "",
           "| Record | Paper | Year | Classes | Checks passing | Provenance |", "|---|---|---|---|---|---|"]
    for k, ds, classes, n_pass, n in rows:
        idx.append(f"| [{k}]({k}.md) | {_md_escape(ds.paper)} | {ds.year} | {', '.join(f'{c} {m}' for c, m in sorted(classes.items()))} | "
                   f"{n_pass}/{n} | {ds.provenance} |")
    (out / "index.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
    return keys


def api_pages(out: Path) -> dict:
    from ultrafastq import api_stability as A
    snap = A.public_api_snapshot()
    out.mkdir(parents=True, exist_ok=True)
    tiers = {"core": sorted(A.CORE & set(snap)), "experimental": sorted(A.EXPERIMENTAL & set(snap))}
    for ns in tiers["core"] + tiers["experimental"]:
        title = f"ultrafastq.{ns}"
        names = snap[ns]
        lines = [title, "=" * len(title), "", f"Stability tier: {'core' if ns in A.CORE else 'experimental'}"
                 + ("; its public docstrings pass the numpydoc validation of the documentation." if ns in VALIDATED else "."), "",
                 f".. automodule:: ultrafastq.{ns}", "", "Public symbols", "--------------", "",
                 f"{len(names)} symbols in the API snapshot: " + (", ".join(f"``{n}``" for n in names) or "none") + ".", ""]
        (out / f"{ns}.rst").write_text("\n".join(lines), encoding="utf-8")
    idx = ["API reference", "=============", "",
           "Every namespace of the public API (the snapshot of ``ultrafastq.api_stability``, tested), by stability tier: core "
           "namespaces keep their symbols and signatures within a major version, experimental ones may change. The "
           f"public docstrings of {', '.join('``' + v + '``' for v in VALIDATED)} pass the numpydoc validation.", ""]
    for tier, nss in tiers.items():
        idx += [tier.capitalize() + " namespaces", "-" * (len(tier) + 11), "", ".. toctree::", "   :maxdepth: 1", ""]
        idx += [f"   {ns}" for ns in nss] + [""]
    (out / "index.rst").write_text("\n".join(idx), encoding="utf-8")
    return tiers


def notebooks(out: Path) -> dict:
    """The tutorials by chapter: every chapter's notebooks and its index, with a hidden table of contents, and the
    tutorials' index above them, so that the notebooks' links to ``README.md`` resolve on the site."""
    import runpy
    builder = runpy.run_path(str(ROOT / "tools" / "build_tutorials.py"))
    dst = out / "tutorials"
    dst.mkdir(parents=True, exist_ok=True)
    found = {}
    for ch in builder["chapters"]():
        d = dst / ch["dir"]
        d.mkdir(parents=True, exist_ok=True)
        names = []
        for nb in ch["notebooks"]:
            src = ROOT / "tutorials" / ch["dir"] / f"{nb['file']}.ipynb"
            if src.exists():
                shutil.copy(src, d / src.name)
                names.append(nb["file"])
        index = builder["index_texts"]([ch])[ROOT / "tutorials" / ch["dir"] / "README.md"]
        toc = "\n```{toctree}\n:hidden:\n:maxdepth: 1\n\n" + "\n".join(names) + "\n```\n"
        (d / "README.md").write_text(index + toc, encoding="utf-8")
        found[ch["dir"]] = names
    top = builder["index_texts"]()[ROOT / "tutorials" / "README.md"]
    toc = "\n```{toctree}\n:hidden:\n:maxdepth: 2\n\n" + "\n".join(f"{d}/README" for d in found) + "\n```\n"
    (dst / "README.md").write_text(top + toc, encoding="utf-8")
    return found


def repository_pages(out: Path) -> list:
    out.mkdir(parents=True, exist_ok=True)
    for src, name in REPOSITORY_PAGES.items():
        (out / f"{name}.md").write_text(f"```{{include}} ../../../{src}\n:relative-docs: docs/\n:relative-images:\n```\n", encoding="utf-8")
    return list(REPOSITORY_PAGES.values())


def gallery_images(out: Path) -> dict:
    """The gallery's images (``tools/build_gallery.py``), drawn by the code each entry prints, measured; a failed gate
    raises, so that the site does not build with a figure the gates refuse."""
    import runpy
    builder = runpy.run_path(str(ROOT / "tools" / "build_gallery.py"), run_name="build_gallery")
    rep = builder["images"](out, report=out / "quality.json")
    if not rep["summary"]["passed"]:
        raise RuntimeError("the gallery's gates failed for " + ", ".join(rep["summary"]["failed"])
                           + f" (the measurements: {out / 'quality.json'})")
    return rep["summary"]


def main(suite_path=None, gallery: bool = True) -> dict:
    if suite_path:
        import pickle
        with open(suite_path, "rb") as fh:
            suite = pickle.load(fh)
    else:
        from ultrafastq import reproduce as RP
        suite = RP.load_stored_suite(ROOT, check=False)
    if OUT.exists():
        shutil.rmtree(OUT)
    report = {"records": record_pages(suite, OUT / "records"), "api": api_pages(OUT / "api"),
              "notebooks": notebooks(OUT / "notebooks"), "repository": repository_pages(OUT / "repository"),
              "gallery": gallery_images(OUT / "gallery") if gallery else {}}
    counts = {"records": len(report["records"]), "api": {t: len(v) for t, v in report["api"].items()},
              "notebooks": {d: len(v) for d, v in report["notebooks"].items()}, "repository": len(report["repository"]),
              "gallery": {k: report["gallery"].get(k) for k in ("figures", "animations")} if gallery else None}
    (OUT / "site.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    r = main(sys.argv[sys.argv.index("--suite") + 1] if "--suite" in sys.argv else None,
             gallery="--no-gallery" not in sys.argv)
    print(f"site pages: {len(r['records'])} records, {sum(len(v) for v in r['api'].values())} namespaces, "
          f"{sum(len(v) for v in r['notebooks'].values())} notebooks, {len(r['repository'])} repository pages, "
          f"{r['gallery'].get('figures', 0)} gallery figures")
