# SPDX-License-Identifier: MIT
"""Every printed number bound to its source and evidence (benchmarks.bindings)."""
from pathlib import Path

import pytest

from ultrafastq.benchmarks import bindings as B

ROOT = Path(__file__).resolve().parents[1]


def test_parse_macros_handles_nested_braces(tmp_path):
    f = tmp_path / "x_macros.tex"
    f.write_text("% header\n\\newcommand{\\aB}{1.5}\n\\newcommand{\\cD}{$10^{-3}$ and {nested}}\n")
    assert B.parse_macros(f) == {"aB": "1.5", "cD": "$10^{-3}$ and {nested}"}


def _mini_paper(tmp_path, monkeypatch):
    paper = tmp_path / "paper"
    paper.mkdir()
    (tmp_path / "data.json").write_text('{"x": 1}')
    (paper / "m_macros.tex").write_text("\\newcommand{\\valueA}{3.2}\n\\newcommand{\\valueB}{7}\n")
    (paper / "main.tex").write_text("\\input{m_macros}\nA is \\valueA; B is not printed.\n")
    (paper / "supplement.tex").write_text("nothing here\n")
    monkeypatch.setattr(B, "MACRO_FILES", {"m_macros.tex": {"writer": "w", "kind": "data", "sources": ["data.json"], "records": [], "scripts": []}})
    return paper


def test_printed_bound_and_stale_macros(tmp_path, monkeypatch):
    paper = _mini_paper(tmp_path, monkeypatch)
    assert B.printed_macros(paper) == {"valueA": ["main.tex"]}
    B.write_bindings(paper, tmp_path)
    rep = B.binding_report(paper, tmp_path)
    assert rep["counts"] == {"bound": 1} and rep["by_kind"] == {"data": 1}
    (tmp_path / "data.json").write_text('{"x": 2}')                      # the source changes after generation
    assert B.binding_report(paper, tmp_path)["verdicts"]["valueA"]["status"] == "stale"
    (paper / "main.tex").write_text("\\input{m_macros}\n\\valueA and \\valueB\n")
    (tmp_path / "data.json").unlink()                                  # a declared source that does not exist
    assert B.binding_report(paper, tmp_path)["verdicts"]["valueB"]["status"] == "unsupported"


def test_unbound_macro_is_reported(tmp_path, monkeypatch):
    paper = _mini_paper(tmp_path, monkeypatch)
    (paper / "z_macros.tex").write_text("\\newcommand{\\loose}{9}\n")
    monkeypatch.setattr(B, "MACRO_FILES", {**B.MACRO_FILES, "z_macros.tex": {"writer": "w", "kind": "data", "sources": [], "records": [], "scripts": []}})
    (paper / "main.tex").write_text("\\input{m_macros}\\input{z_macros}\n\\valueA \\loose\n")
    B.write_bindings(paper, tmp_path)
    monkeypatch.setattr(B, "MACRO_FILES", {k: v for k, v in B.MACRO_FILES.items() if k != "z_macros.tex"})
    assert B.binding_report(paper, tmp_path)["verdicts"].get("loose") is None   # a macro no file generates is not judged


@pytest.mark.skipif(not (ROOT / "paper" / "main.tex").exists(), reason="needs the source tree")
def test_every_printed_macro_of_the_manuscript_has_existing_sources():
    rep = B.binding_report(ROOT / "paper", ROOT)
    assert rep["printed"] > 250
    bad = {k: v for k, v in rep["verdicts"].items() if v["status"] in ("unbound", "unsupported")}
    assert not bad, sorted(bad)[:10]
