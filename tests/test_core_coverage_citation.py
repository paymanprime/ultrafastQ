"""What to cite (``ultrafastq.citation``): the session's record of what it used, the source papers of validation
records and measured datasets (one entry per paper, peer-reviewed or preprint), and the text, Markdown and BibTeX
forms of the citation."""
from __future__ import annotations

import sys
import threading

import pytest

import ultrafastq
from ultrafastq import citation
from ultrafastq.benchmarks.datasets import get_benchmark
from ultrafastq.expdata.uqdata import load_dataset

HEIMERL_DOI = "10.1038/s41567-024-02472-6"


@pytest.fixture
def session():
    """An empty session record for the test; whatever the session had noted before is restored afterwards."""
    before = citation.used()
    citation.reset()
    yield citation
    citation.reset()
    for kind, names in before.items():
        for name in names:
            citation.note(kind, name)


def _record_citation(key: str) -> str:
    ds = get_benchmark(key)
    return f"{ds.paper} ({ds.year}), {ds.reference}"


# ------------------------------------------------------------------ the session record
def test_note_keeps_each_name_once_in_the_order_of_first_use(session):
    citation.note("record", "b")
    citation.note("record", "a")
    citation.note("record", "b")
    citation.note("question", "q1", records=["r1", "a", "r2"])               # the evidence of a question is noted too
    citation.note("dataset", 2017)                                           # names are kept as strings
    citation.note("plugin", "source/my_source")
    assert citation.used() == {"record": ["b", "a", "r1", "r2"], "question": ["q1"], "dataset": ["2017"],
                               "plugin": ["source/my_source"]}
    snapshot = citation.used()
    snapshot["record"].append("tampered")                                    # used() hands out copies
    assert citation.used()["record"] == ["b", "a", "r1", "r2"]
    assert set(citation.used()) == set(citation.KINDS) == {"record", "question", "dataset", "plugin"}


def test_note_refuses_an_unknown_kind_and_notes_nothing(session):
    with pytest.raises(ValueError, match=r"kind must be one of \('record', 'question', 'dataset', 'plugin'\), not 'paper'"):
        citation.note("paper", "x", records=["r"])
    assert citation.used() == {k: [] for k in citation.KINDS}


def test_reset_forgets_every_kind(session):
    for kind in citation.KINDS:
        citation.note(kind, f"{kind}-1")
    citation.reset()
    assert citation.used() == {k: [] for k in citation.KINDS}


def test_concurrent_notes_are_all_kept_once(session):
    def worker(i):
        for j in range(50):
            citation.note("record", f"r{j}")                                 # every thread notes the same 50 names
            citation.note("question", f"t{i}-{j}")
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    used = citation.used()
    assert sorted(used["record"]) == sorted(f"r{j}" for j in range(50)) and len(used["question"]) == 8 * 50


# ------------------------------------------------------------------ the source papers
def test_references_of_records_one_entry_per_paper(session):
    refs = citation.references(records=["heimerl2024", "photoelectrons", "no_such_record"], datasets=[])
    assert refs == [{"key": "heimerl2024", "citation": _record_citation("heimerl2024"), "doi": HEIMERL_DOI,
                     "provenance": "peer-reviewed", "used_by": ["heimerl2024"]}]
    assert get_benchmark("photoelectrons").library_record                  # a library record has no source paper
    # two records resting on one paper (the DOI decides, whatever its case) give one entry used by both
    shared = citation.references(records=["sloan2025", "sloan2023", "sloan2025"], datasets=[])
    assert len(shared) == 1 and shared[0]["used_by"] == ["sloan2025", "sloan2023"] and shared[0]["key"] == "sloan2025"
    assert get_benchmark("sloan2025").doi.lower() == get_benchmark("sloan2023").doi.lower()
    # a preprint is marked, and the entries are sorted by key
    refs = citation.references(records=["theidel2026", "pizzi2023", "heimerl2024"], datasets=[])
    assert [r["key"] for r in refs] == ["heimerl2024", "pizzi2023", "theidel2026"]
    assert [r["provenance"] for r in refs] == ["peer-reviewed", "peer-reviewed", "preprint"]
    assert citation.references(records=[], datasets=[]) == []


def test_references_default_to_what_the_session_used(session):
    assert citation.references() == []
    citation.note("question", "q", records=["pizzi2023"])
    assert [r["key"] for r in citation.references()] == ["pizzi2023"]
    assert [r["key"] for r in citation.references(records=["heimerl2024"])] == ["heimerl2024"]   # explicit records win


def test_references_of_measured_datasets(session):
    refs = citation.references(records=[], datasets=["spasibko2017"])
    assert refs == [{"key": "spasibko2017", "citation": "Spasibko et al., Phys. Rev. Lett. 119, 223603 (2017)",
                     "doi": "10.1103/PhysRevLett.119.223603", "provenance": "peer-reviewed",
                     "used_by": ["dataset spasibko2017"]}]
    # a record and a dataset from the same paper share one entry (the record's citation, noted first)
    both = citation.references(records=["heimerl2024"], datasets=["heimerl2024"])
    assert len(both) == 1 and both[0]["doi"] == HEIMERL_DOI and both[0]["used_by"] == ["heimerl2024", "dataset heimerl2024"]
    # datasets default to those the session loaded
    citation.reset()
    load_dataset("rasputnyi2024")
    assert citation.used()["dataset"] == ["rasputnyi2024"]
    assert [(r["key"], r["used_by"]) for r in citation.references(records=[])] == [("rasputnyi2024", ["dataset rasputnyi2024"])]


def test_a_dataset_that_cannot_be_read_has_no_reference(session):
    pytest.importorskip("h5py")                       # without h5py: the test below
    assert citation.references(records=[], datasets=["no_such_dataset"]) == []
    refs = citation.references(records=[], datasets=["no_such_dataset", "spasibko2017"])
    assert [r["key"] for r in refs] == ["spasibko2017"]


# ------------------------------------------------------------------ the citation text
def test_cite_without_papers_names_the_article_and_the_release(session):
    text = citation.cite(records=[], datasets=[])
    names = ("Payman Kazemikhah, Ruolun Zhang, Byunghoon Kim, Xiangyu Luo, Zachary Ducorsky, Yu-Peng Zhu, "
             "Md. Shafayat Hossain and M. Zahid Hasan")
    assert text == ("Please cite:\n"
                    f"  the article: {names}, {citation.ARTICLE['title']} ({citation.ARTICLE['note']});\n"
                    f"  the software: the same authors, {citation.SOFTWARE_TITLE}, version {ultrafastq.__version__}, "
                    f"{citation.REPOSITORY} (the DOI of the archived release, once archived; CITATION.cff);\n"
                    "No record or dataset with a source paper was used in this session (ultrafastq.citation.used()).\n")
    assert ultrafastq.cite is citation.cite and ultrafastq.cite() == text   # the empty session cites the same


def test_cite_lists_the_papers_in_text_and_markdown(session):
    for fmt, bullet in (("text", "  "), ("markdown", "- ")):
        lines = citation.cite(fmt, records=["theidel2026", "heimerl2024"], datasets=[]).splitlines()
        assert len(lines) == 6 and lines[0] == "Please cite:" and lines[3] == "and the papers behind the records and data you used:"
        assert all(line.startswith(bullet) for line in lines[1:3] + lines[4:])
        assert lines[4] == f"{bullet}{_record_citation('heimerl2024')}, doi:{HEIMERL_DOI} (for heimerl2024)"
        th = get_benchmark("theidel2026")
        assert lines[5] == f"{bullet}{_record_citation('theidel2026')}, doi:{th.doi} [preprint] (for theidel2026)"
    shared = citation.cite("markdown", records=["sloan2025", "sloan2023"], datasets=[])
    assert shared.count("(for sloan2025, sloan2023)") == 1


def test_cite_bibtex_entries(session):
    bib = citation.cite("bibtex", records=["manceau2017", "heimerl2024"], datasets=[])
    assert bib.endswith("}\n")
    entries = bib.rstrip("\n").split("\n\n")
    assert [e.split("\n", 1)[0] for e in entries] == ["@article{ultrafastq_article,", "@software{ultrafastq,",
                                                      "@misc{heimerl2024,", "@misc{manceau2017,"]
    for e in entries:
        assert e.count("{") == e.count("}"), e
    assert f"  version = {{{ultrafastq.__version__}}}," in entries[1] and f"  url     = {{{citation.REPOSITORY}}}" in entries[1]
    assert "  title  = {{ultrafastQ}: an open-source library for strong-field and attosecond quantum optics}," in entries[0]
    author = ("Kazemikhah, Payman and Zhang, Ruolun and Kim, Byunghoon and Luo, Xiangyu and Ducorsky, Zachary and "
              "Zhu, Yu-Peng and Hossain, Md. Shafayat and Hasan, M. Zahid")
    assert f"  author = {{{author}}}," in entries[0] and f"  author  = {{{author}}}," in entries[1]
    assert f"  doi    = {{{HEIMERL_DOI}}}" in entries[2]
    manceau = get_benchmark("manceau2017")
    assert "&" in manceau.paper and "\\&" in entries[3] and "& " not in entries[3].replace("\\&", "")  # escaped for LaTeX
    assert f"  doi    = {{{manceau.doi}}}" in entries[3]
    assert citation.cite("bibtex", records=[], datasets=[]).count("@") == 2


def test_the_article_and_the_software_name_the_authors_of_the_manuscript():
    """One list of authors, in the order and spelling of paper/main.tex, in the citation module, CITATION.cff (the
    software, and the article where it is the preferred citation), .zenodo.json, the README's BibTeX entries and a
    staged deposit; one title for the article, the manuscript's, and one for the software."""
    import json
    import re
    from pathlib import Path

    import yaml
    root = Path(__file__).resolve().parents[1]
    if not (root / "paper" / "main.tex").is_file():
        pytest.skip("not a checkout of the repository")
    main = (root / "paper" / "main.tex").read_text(encoding="utf-8")
    manuscript = re.findall(r"^\\author\{([^}]+)\}", main, re.M)
    authors = citation.ARTICLE["authors"]
    assert len(manuscript) == 8 and [f"{given} {family}" for family, given in authors] == manuscript
    title = re.search(r"^\\title\{\\uq: ([^}]+)\}", main, re.M).group(1)
    assert citation.ARTICLE["title"] == f"ultrafastQ: {title}"
    assert citation.ARTICLE["author"] == " and ".join(f"{f}, {g}" for f, g in authors)
    cff = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))
    listed = [(a["family-names"], a["given-names"]) for a in cff["authors"]]
    preferred = cff.get("preferred-citation", {"type": "article", "title": citation.ARTICLE["title"], "authors": []})
    assert listed == list(authors) and cff["title"] == citation.SOFTWARE_TITLE
    assert preferred["type"] == "article" and preferred["title"] == citation.ARTICLE["title"]
    assert [(a["family-names"], a["given-names"]) for a in preferred["authors"]] in ([], list(authors))
    zen = json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in zen["creators"]] == [f"{f}, {g}" for f, g in authors] and zen["title"] == citation.SOFTWARE_TITLE
    readme = (root / "README.md").read_text(encoding="utf-8")
    bib = citation.cite("bibtex", records=[], datasets=[])
    for entry in bib.split("\n\n"):                  # the software always; the article where the README cites it
        for line in entry.splitlines() if entry.startswith("@software") or "@article" in readme else ():
            if line.lstrip().startswith(("title", "author", "note", "@")):
                assert line in readme, line
    # no author is a corporate name read as a person, and no entry carries an address
    assert "developers" not in bib and "@" not in bib.replace("@article", "").replace("@software", "")
    emails = set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", (root / "CITATION.cff").read_text(encoding="utf-8")
                            + json.dumps(zen) + bib))
    assert emails <= set(re.findall(r"\\email\{([^}]+)\}", main))


def test_a_staged_deposit_names_the_authors(tmp_path):
    import hashlib
    import json

    from ultrafastq.data import Deposit, DepositFile, register_deposit, stage
    src = tmp_path / "source"
    src.mkdir()
    (src / "store.bin").write_bytes(b"ultrafastq")
    dep = register_deposit(Deposit(name="authors-deposit", title="a test deposit", licence="CC0-1.0",
                                   files=(DepositFile("store.bin", 10, hashlib.sha256(b"ultrafastq").hexdigest()),)))
    out = stage(dep.name, src, tmp_path / "out")
    zen = json.loads((out / ".zenodo.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in zen["creators"]] == [f"{f}, {g}" for f, g in citation.ARTICLE["authors"]]
    assert zen["creators"][0]["name"] == "Kazemikhah, Payman" and len(zen["creators"]) == 8


def test_cite_refuses_an_unknown_format(session):
    with pytest.raises(ValueError, match="fmt must be text, markdown or bibtex, not 'html'"):
        citation.cite("html", records=[], datasets=[])


# ------------------------------------------------------------------ dataset loading and citation
def test_a_dataset_that_fails_to_load_is_not_recorded_as_used(session):
    with pytest.raises((OSError, ImportError)):
        load_dataset("no_such_dataset")
    assert "no_such_dataset" not in citation.used()["dataset"]


def test_references_skip_an_unreadable_dataset_without_h5py(session, monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", None)                           # the io extra not installed
    assert citation.references(records=[], datasets=["no_such_dataset"]) == []
