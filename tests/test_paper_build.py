"""The paper build pipeline. The manuscript, its Supplemental Material and the two companion documents live in paper/
with their generators and figure producers; every input is a committed source or generated file; every included graphic matches its manifest; no
script names a path of one machine; the checks of a build find what they should."""
import json
import pickle
import re
from pathlib import Path

import pytest

from ultrafastq import paper as P

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
#: the tests that read the sources of the documents, which a public checkout does not hold
SOURCES = pytest.mark.skipif(not (PAPER / "main.tex").is_file(), reason="the sources of the documents are not in this checkout")


@SOURCES
def test_the_paper_sources_live_in_the_repository():
    for f in ("main.tex", "supplement.tex", "companion.tex", "companion2.tex", "refs.bib", "gen_numbers.py",
              "gen_check_listing.py", "figures.json", "_paths.py", "README.md", ".gitignore", "data/test_run.json"):
        assert (PAPER / f).is_file(), f
    for stale in ("main.tex", "supplement.tex", "companion.tex", "refs.bib", "gen_numbers.py", "gen_check_listing.py",
                  "numbers.tex", "companion.pdf"):
        assert not (ROOT / "docs" / stale).exists(), f"docs/{stale}: the paper's sources live in paper/ only"
    assert not list((ROOT / "docs").glob("make_fig*.py")) and not list((ROOT / "docs").glob("*_macros.tex"))
    for gone in ("build.sh", "check_crossrefs.py"):
        assert not (PAPER / gone).exists(), gone
    assert not [p for p in PAPER.rglob("*") if p.suffix in (".pkl", ".pickle")], "the paper ships no pickles"


@SOURCES
def test_every_input_is_a_source_or_a_committed_generated_file():
    inc = P.included_files(PAPER)
    generated = P.generated_files(PAPER)
    assert len(generated) >= 30 and "numbers.tex" in generated and "environment.tex" in generated
    for name in inc["inputs"]:
        f = name if name.endswith(".tex") else name + ".tex"
        assert (PAPER / f).is_file(), f"{f} is input but not committed"
    for f, head in generated.items():
        assert "do not edit" in head, f


@SOURCES
def test_the_figures_match_their_manifest():
    assert P.check_figures(PAPER) == []
    man = P.figure_manifest(PAPER)
    assert len(man) >= 20 and all(len(v["sha256"]) == 64 for v in man.values())
    producers = {v["producer"] for v in man.values()}
    assert "stored" in producers and any(p.startswith("figures/fig_") for p in producers)
    for p in producers - {"stored"}:
        assert (PAPER / p).is_file(), p


def test_no_script_of_the_paper_names_a_path_of_one_machine():
    for f in sorted(PAPER.glob("*.py")) + sorted(PAPER.glob("figures/*.py")):
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"/home/|/tmp/|/Users/|core/ultrafastq", text), f.name
        if f.name.startswith("make_fig") and "docs" in text:
            assert "_paths" in text, f"{f.name} reads the checkout without _paths"


@SOURCES
def test_the_environment_of_the_paper_is_the_recorded_test_run():
    run = json.loads((PAPER / "data/test_run.json").read_text())
    env = run["environment"]
    assert run["library_version"] == env["ultrafastq"]
    text = (PAPER / "environment.tex").read_text()
    assert "from data/test_run.json" in text.splitlines()[0]
    assert f"Python~{env['python']}" in text and f"NumPy~{env['numpy']}" in text
    assert "\\newcommand{\\envCores}{%d}" % env["cpus"] in text


def test_the_latex_log_parser():
    log = """! Undefined control sequence.
LaTeX Warning: Reference `sec:x' on page 3 undefined on input line 12.
LaTeX Warning: Citation `smith2020' on page 4 undefined on input line 20.
Package natbib Warning: Citation `doe2021' on page 5 undefined on input line 21.
LaTeX Warning: Label `eq:a' multiply defined.
Overfull \\hbox (12.5pt too wide) in paragraph at lines 3--4
Overfull \\hbox (0.4pt too wide) in paragraph at lines 7--8
LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right.
"""
    r = P.parse_latex_log(log)
    assert r["errors"] == ["Undefined control sequence."] and r["undefined_references"] == ["sec:x"]
    assert r["undefined_citations"] == ["doe2021", "smith2020"] and r["multiply_defined"] == ["eq:a"]
    assert r["overfull"] == [12.5, 0.4] and r["rerun"]
    clean = P.parse_latex_log("Output written on main.pdf (15 pages).")
    assert not any(clean[k] for k in ("errors", "undefined_references", "undefined_citations", "overfull", "rerun"))


def test_the_crossreference_check(tmp_path):
    (tmp_path / "main.tex").write_text("see \\ref{SM-sm:a} and \\ref{SM-sm:missing}\\includegraphics{f}")
    (tmp_path / "supplement.tex").write_text("as the companion shows, \\ref{MAIN-sec:b}")
    (tmp_path / "companion.tex").write_text("\\ref{SM-sm:a}")
    (tmp_path / "supplement.aux").write_text("\\newlabel{sm:a}{{1}{1}}")
    (tmp_path / "main.aux").write_text("\\newlabel{sec:b}{{2}{2}}")
    x = P.crossref_problems(tmp_path)
    assert "main: unresolved SM-sm:missing" in x["problems"] and x["main_figures"] == 1
    assert any("supplement.tex refers to the companion" in p for p in x["problems"])
    assert not any("unresolved SM-sm:a" in p or "MAIN-sec:b" in p for p in x["problems"])


def test_the_build_reports_a_failing_generator(tmp_path):
    root = tmp_path / "checkout"
    (root / "paper").mkdir(parents=True)
    (root / "src/ultrafastq/benchmarks").mkdir(parents=True)
    (root / "src/ultrafastq/benchmarks/validation.py").write_text("")
    (root / "paper/gen_numbers.py").write_text("raise SystemExit('no library here')\n")
    suite = tmp_path / "suite.pkl"                       # the generator fails first: the build needs no suite of its own
    suite.write_bytes(pickle.dumps({"results": []}))
    rep = P.build(root, tmp_path / "out", latex=False, suite=str(suite))
    assert rep["problems"] and rep["problems"][0].startswith("gen_numbers.py failed")
    assert (tmp_path / "out" / "paper-report.json").is_file()


def test_the_command_line_has_the_paper(capsys):
    from ultrafastq.cli import main
    assert main(["paper"]) == 1 and "check" in capsys.readouterr().out


@SOURCES
def test_the_manuscript_and_the_supplement_cite_nothing_that_names_the_companion():
    """No entry cited by main.tex or by the Supplemental Material names a document distributed with the code."""
    bib = (PAPER / "refs.bib").read_text(encoding="utf-8")
    entries = {m.group(1): m.group(2) for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", bib, re.S)}
    for tex in ("main.tex", "supplement.tex", *(f"sm/{p.name}" for p in sorted((PAPER / "sm").glob("*.tex")))):
        keys = {k.strip() for g in re.findall(r"\\cite[pt]?\{([^}]*)\}", (PAPER / tex).read_text(encoding="utf-8"))
                for k in g.split(",")}
        named = sorted(k for k in keys if "companion" in entries.get(k, "").lower())
        assert not named, (tex, named)
        assert "\t" not in "".join(entries.get(k, "") for k in keys), tex


@SOURCES
def test_the_figure_scripts_write_the_values_the_papers_quote():
    """Every value file of figs/ names its figure and holds macros of letters only, and figure_values.tex holds them
    all, as gen_numbers.py writes it."""
    macros = {}
    for f in sorted((PAPER / "figs").glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        assert rec["figure"] == f.stem and (PAPER / "figs" / f"{f.stem}.pdf").is_file(), f.name
        for name, text in rec["values"].items():
            assert name.isalpha() and name not in macros, name
            macros[name] = text
    tex = (PAPER / "figure_values.tex").read_text(encoding="utf-8")
    assert tex.splitlines()[0].startswith("% generated by gen_numbers.py (write_figure_values)")
    for name, text in macros.items():
        assert "\\newcommand{\\%s}{%s}" % (name, text) in tex, name



@SOURCES
def test_the_printed_captions_state_the_badges_of_their_figures(tmp_path):
    """The build checks that the caption printed in the main text states, in words, each badge that is not ✓ that the
    figure's script recorded; the committed paper passes."""
    assert P.caption_problems(PAPER) == []
    (tmp_path / "figs").mkdir()
    (tmp_path / "figs" / "fig_x.json").write_text(json.dumps(
        {"figure": "fig_x", "values": {}, "badges": {"b": {"badge": "✕ outside validity", "word": "outside"}}}))
    fig = ("\\begin{figure*}[t]\n\\includegraphics[width=\\textwidth]{fig_x.pdf}\n\\caption{Two panels. (a)~A setup, "
           "$g^{(n)}$ and $(2n-1)!!$. (b)~A view%s.}\n\\label{fig:x}\n\\end{figure*}\n")
    (tmp_path / "main.tex").write_text(fig % "")
    assert P.captions(tmp_path)["fig_x"].startswith("Two panels.")
    problems = P.caption_problems(tmp_path)
    assert len(problems) == 1 and "fig_x" in problems[0] and "(b)" in problems[0]
    (tmp_path / "main.tex").write_text(fig % ", outside the validity of its model")
    assert P.caption_problems(tmp_path) == []


def test_a_figure_value_is_bound_to_what_its_figure_read(tmp_path):
    """A value quoted from a figure is bound to its figure's file, to the stored files the figure's script read and to
    the records whose checks it read; a file changed since the figure was drawn makes the value stale."""
    import hashlib

    from ultrafastq.benchmarks.bindings import binding_report, collect_bindings
    root, paper = tmp_path / "root", tmp_path / "root" / "paper"
    (root / "docs" / "data").mkdir(parents=True)
    (paper / "figs").mkdir(parents=True)
    data = root / "docs" / "data" / "x.json"
    data.write_text('{"a": 1}')
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    (paper / "figs" / "fig_x.json").write_text(json.dumps(
        {"figure": "fig_x", "values": {"fXa": "1"}, "badges": {},
         "reads": {"files": {"docs/data/x.json": sha}, "records": ["somerecord"]}}))
    (paper / "figure_values.tex").write_text("% generated\n\\newcommand{\\fXa}{1}\n")
    (paper / "main.tex").write_text("The value \\fXa.\n")
    (paper / "supplement.tex").write_text("\n")
    b = collect_bindings(paper, root)["fXa"]
    assert b["records"] == ["somerecord"] and b["figure"] == "fig_x"
    assert "docs/data/x.json" in b["sources"] and "paper/figs/fig_x.json" in b["sources"]
    assert binding_report(paper, root)["verdicts"]["fXa"]["status"] == "bound"
    data.write_text('{"a": 2}')
    rep = binding_report(paper, root)["verdicts"]["fXa"]
    assert rep["status"] == "stale" and "docs/data/x.json" in rep["reasons"][0]
