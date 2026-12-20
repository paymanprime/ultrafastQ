"""Documentation and community — the site's generated pages (the reproduced-papers gallery from the stored suite and the
evidence graph, the API reference of every namespace), the site's table of contents, the link check, the doctests and
the numpydoc validation of the cores, ``ultrafastq.cite``, and the community files."""
import doctest
import importlib
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(DOCS))
import gen_site  # noqa: E402

#: The modules whose docstring examples run as doctests in the fast tier.
DOCTEST_MODULES = ("ultrafastq.citation", "ultrafastq.conventions", "ultrafastq.units")


def test_the_gallery_has_a_page_for_every_record_with_reproduced_data_or_published_parameters(validation_suite, tmp_path):
    from ultrafastq.benchmarks.dashboard import evidence_class
    keys = gen_site.record_pages(validation_suite, tmp_path)
    expected = sorted({r.benchmark for r in validation_suite["results"] if evidence_class(r) in ("RD", "MP")})
    assert keys == expected and len(keys) >= 40
    page = (tmp_path / "heimerl2024.md").read_text()
    assert "doi:[10.1038/s41567-024-02472-6]" in page and "| coherent_nonlinearity_order | quantitative | RD |" in page
    assert "Measured data" in page and "heimerl2024" in (tmp_path / "index.md").read_text()


def test_the_api_reference_has_a_page_for_every_namespace_of_the_snapshot(tmp_path):
    from ultrafastq.api_stability import public_api_snapshot
    tiers = gen_site.api_pages(tmp_path)
    snap = public_api_snapshot()
    assert sorted(tiers["core"] + tiers["experimental"]) == sorted(snap)
    text = (tmp_path / "conventions.rst").read_text()
    assert ".. automodule:: ultrafastq.conventions" in text and "numpydoc validation" in text


def test_every_page_of_the_site_is_in_its_table_of_contents():
    conf = runpy.run_path(str(DOCS / "conf.py"), run_name="conf")
    excluded = conf["exclude_patterns"]
    index = (DOCS / "index.md").read_text()
    entries = set(re.findall(r"^([\w./-]+)$", "\n".join(b for b in re.findall(r"```\{toctree\}(.*?)```", index, re.S)), re.M))
    from fnmatch import fnmatch
    pages = {p.stem for p in DOCS.glob("*.md")} | {p.stem for p in DOCS.glob("*.rst")}
    pages = {p for p in pages if not any(fnmatch(p + ".md", x) or fnmatch(p, x) for x in excluded)} - {"index"}
    assert pages <= entries, sorted(pages - entries)
    generated = {e for e in entries if e.startswith("_generated/")}
    assert generated == {"_generated/records/index", "_generated/api/index", "_generated/repository/guide",
                         "_generated/repository/contributing", "_generated/repository/governance",
                         "_generated/repository/deprecation_policy", "_generated/repository/changelog",
                         "_generated/repository/workflows"}


def test_the_relative_links_of_the_documents_resolve():
    mod = runpy.run_path(str(ROOT / "tools" / "check_links.py"))
    rel = mod["check_relative"]()
    assert rel["links"] > 30 and rel["broken"] == [], rel["broken"]


@pytest.mark.parametrize("name", DOCTEST_MODULES)
def test_the_examples_of_the_docstrings_run(name):
    mod = importlib.import_module(name)
    r = doctest.testmod(mod, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE, verbose=False)
    assert r.attempted > 0 and r.failed == 0, r


def test_the_public_docstrings_of_the_cores_pass_the_numpydoc_validation():
    validate = pytest.importorskip("numpydoc.validate")
    try:
        import tomllib
    except ImportError:                                       # Python 3.10
        import tomli as tomllib
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["numpydoc_validation"]
    from ultrafastq.api_stability import public_api_snapshot
    snap = public_api_snapshot()
    bad = []
    for ns in gen_site.VALIDATED:
        mod = importlib.import_module(f"ultrafastq.{ns}")
        for name in snap[ns]:
            obj = getattr(mod, name)
            if not (callable(obj) or isinstance(obj, type)) or getattr(obj, "__module__", "") != mod.__name__:
                continue
            res = validate.validate(f"{mod.__name__}.{name}")
            bad += [f"{ns}.{name}: {code} {msg}" for code, msg in res["errors"] if code in cfg["checks"]]
    assert not bad, bad[:20]


def test_cite_lists_the_article_the_release_and_the_papers_of_the_records_used():
    import ultrafastq
    from ultrafastq import citation
    from ultrafastq.benchmarks import run_validation_suite
    citation.reset()
    assert "No record or dataset" in ultrafastq.cite()
    run_validation_suite(["pizzi2023"])
    text = ultrafastq.cite()
    assert citation.used()["record"] == ["pizzi2023"]
    assert citation.ARTICLE["title"] in text and f"version {ultrafastq.__version__}" in text
    assert "doi:10.1038/s41567-022-01910-7" in text and "(for pizzi2023)" in text
    bib = ultrafastq.cite("bibtex")
    assert bib.count("@") == 3 and "@software{ultrafastq" in bib and "pizzi2023" in bib
    assert [r["key"] for r in citation.references(records=["photoelectrons"])] == []         # a library record: no paper
    with pytest.raises(ValueError):
        ultrafastq.cite("html")
    from ultrafastq.release import check_metadata
    if (ROOT / ".github" / "workflows" / "ci.yml").is_file():              # the metadata check reads the CI matrix
        assert check_metadata(ROOT)["title"] == citation.SOFTWARE_TITLE
    citation.reset()


def test_the_cite_command(capsys):
    from ultrafastq.cli import main
    assert main(["cite", "--records", "heimerl2024", "--format", "bibtex"]) == 0
    out = capsys.readouterr().out
    assert "@misc{heimerl2024" in out and "10.1038/s41567-024-02472-6" in out


def test_the_community_files():
    import yaml
    forms = sorted((ROOT / ".github" / "DISCUSSION_TEMPLATE").glob("*.yml"))
    assert {f.stem for f in forms} == {"q-a", "ideas", "show-and-tell"}
    for f in forms:
        d = yaml.safe_load(f.read_text())
        assert d["body"] and all("type" in b for b in d["body"]), f
    labels = yaml.safe_load((ROOT / ".github" / "labels.yml").read_text())
    names = {x["name"] for x in labels}
    assert {"good first record", "bug", "model request", "dataset", "prediction", "plugin"} <= names
    assert all(re.fullmatch(r"[0-9a-f]{6}", x["color"]) for x in labels)
    rc = json.loads((ROOT / ".all-contributorsrc").read_text())
    assert rc["files"] == ["CONTRIBUTORS.md"] and (ROOT / "CONTRIBUTORS.md").is_file()
    gov = (ROOT / "GOVERNANCE.md").read_text()
    assert "office hour" in gov and "Discussions" in gov
    assert "good first record" in (ROOT / "CONTRIBUTING.md").read_text()


def test_the_documentation_workflows():
    if not (ROOT / ".github" / "workflows").is_dir():
        pytest.skip("the CI workflows are not in this checkout")
    import yaml
    docs = yaml.safe_load((ROOT / ".github" / "workflows" / "docs.yml").read_text())
    text = json.dumps(docs)
    for step in ("sphinx-build -W --keep-going", "tests/test_docs_site.py", "--nbmake-timeout=300", "tools/check_links.py"):
        assert step in text, step
    rtd = yaml.safe_load((ROOT / ".readthedocs.yaml").read_text())
    assert rtd["sphinx"]["fail_on_warning"] is True and rtd["sphinx"]["configuration"] == "docs/conf.py"
    for f in (".github/workflows/docs.yml", ".github/workflows/links.yml"):
        uses = re.findall(r"uses:\s*(\S+)", (ROOT / f).read_text())
        assert uses and all(re.search(r"@[0-9a-f]{40}$", u) for u in uses), f


def test_the_site_pages_generator_runs_on_the_stored_suite(tmp_path):
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'docs'); import gen_site; "
                        "from pathlib import Path; gen_site.OUT = Path(sys.argv[1]); r = gen_site.main(gallery=False); "
                        "print(len(r['records']), sum(len(v) for v in r['notebooks'].values()))", str(tmp_path / "out")],
                       cwd=ROOT, capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr[-2000:]
    n_records, n_notebooks = map(int, r.stdout.split())
    assert n_records >= 40 and n_notebooks == len(list((ROOT / "tutorials").glob("*/*.ipynb")))
    assert json.loads((tmp_path / "out" / "site.json").read_text())["records"] == n_records
