"""The repository's text describes the library as it is: no names of the stages the library was built in, of the
cluster campaigns by their order, or of what an earlier version did. The records that keep text verbatim are left out:
the changelog, the table of earlier names the library still reads, the long runs' specifications, returned data and
bundles (and the packaged copies that echo them), the registered predictions and the scripts that registered them
(frozen by the hash of their registration blocks), the evidence snapshots of the releases, the baseline records and the
paper's own stored data. Every other file is held to the labels of the cluster tasks, cells, kernels and stages as well,
except the data sets of the long runs (their scripts read the returned outputs by the names of their tasks), the
manifest of the deposited archives, which names their members as returned, and the stored reference outputs that other
records pin by their SHA-256."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "a stage of the library's construction": re.compile(r"(?i:(?<!ca)\bpillar)|\bPhase [A-C]\b"),
    "a cluster campaign by its order": re.compile(r"\bcluster rounds?\b|\brounds? \d+\b|\bround-\d+\b", re.I),
    "the review of a manuscript": re.compile(r"\breferees?\b", re.I),
    "a planning document": re.compile(r"\bthe plan's\b|\broadmap\b|\bblueprint\b"),
    "an instruction to an operator": re.compile(r"\bprompt\b(?! (?:optical )?crosstalk)", re.I),
    "what an earlier version did": re.compile(r"\b(?:before|until|since) (?:release|library|ultrafastq) \d+\.\d+|"
                                              r"\breleases? before \d+\.\d+|\bfor (?:backward )?compatibility\b|"
                                              r"\bthe old default\b", re.I),
}
#: the records kept verbatim (see the module docstring)
EXEMPT = re.compile(r"^(CHANGELOG\.md|src/ultrafastq/data/renamed\.json|docs/long_runs/[^/]+/specification\.md|"
                    r"docs/long_runs/[^/]+/data/|docs/long_runs/[^/]+/bundle/|docs/long_runs/requested/|"
                    r"src/ultrafastq/benchmarks/data/long_runs/|src/ultrafastq/benchmarks/data/predictions/|"
                    r"docs/register_[a-z0-9_]+\.py|docs/evidence/snapshot_[0-9.]+\.json|tests/api_snapshot\.json|"
                    r"tests/data/viz/|paper/data/|tests/test_final_language\.py)")
#: the files that keep the labels of the runs verbatim: the data sets of the long runs, the manifest of the deposited
#: archives and the stored reference outputs pinned by their SHA-256 (``benchmarks/data/external/references.json``)
LABELS_EXEMPT = re.compile(r"^(docs/long_runs/|src/ultrafastq/data/deposits\.json$|src/ultrafastq/benchmarks/data/tdse3d_hydrogen\.json$)")
LABELS = re.compile(r"\bR\d{1,2}-\d{1,2}[a-z]?\b|\bstage [AB]\b|\bPart [DE]-\d|\bgate G\d\b|\bwaves? \d\b|"
                    r"\b[Cc]ells? C\d+[a-z]?\b|\bC\d[a-z]'s\b|\b(?:PA|PB|PC)-\d+\b|\b[Tt]asks? [A-Z]{1,2}\d+(?:-\d+)?[a-z]?\b|"
                    r"\bkernel K\d+\b|\b[Ii]tems? [A-H]\.\d\b")
#: a name that the patterns would read as one of the above: a package's name
NAMES = re.compile(r"prompt[-_]toolkit")
SUFFIXES = {".py", ".md", ".json", ".toml", ".yaml", ".yml", ".txt", ".cfg", ".ini", ".rst", ".tex", ".html", ".tmpl",
            ".def", ".sh", ".in", ".bib", ".cff", ".ipynb"}
FILENAMES = {"Snakefile", "Dockerfile", "Makefile", ".importlinter"}
SKIP = {".git", "__pycache__", "build", "dist", "_build", ".pytest_cache", "_review", ".ruff_cache", ".mypy_cache",
        ".hypothesis", ".venv", "node_modules", "ultrafastq.egg-info"}

pytestmark = pytest.mark.skipif(not (ROOT / "reproduce.toml").is_file(), reason="not a checkout of the repository")


def _files():
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if SKIP & set(rel.parts) or not p.is_file() or EXEMPT.match(rel.as_posix()):
            continue
        if p.suffix in SUFFIXES or p.name in FILENAMES or p.name.startswith("Dockerfile"):
            yield rel.as_posix(), p


def test_the_text_names_no_construction_stages_and_no_earlier_versions():
    found = []
    for rel, p in _files():
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if len(line) > 20000:                                  # an embedded image of a notebook
                continue
            line = NAMES.sub("", line)
            for what, pattern in PATTERNS.items():
                m = pattern.search(line)
                if m:
                    found.append(f"{rel}:{i}: {what}: ...{line[max(0, m.start() - 60):m.end() + 60]}...")
            m = None if LABELS_EXEMPT.match(rel) else LABELS.search(line)
            if m:
                found.append(f"{rel}:{i}: a label of a cluster task or a stage: ...{line[max(0, m.start() - 60):m.end() + 60]}...")
    assert not found, "\n".join(found[:50]) + (f"\n... and {len(found) - 50} more" if len(found) > 50 else "")


def test_the_exemptions_name_existing_records():
    """Every exempt path of the list exists, so that a moved record is not exempt by a stale entry."""
    for path in ("CHANGELOG.md", "src/ultrafastq/data/renamed.json", "src/ultrafastq/benchmarks/data/long_runs",
                 "src/ultrafastq/benchmarks/data/predictions", "docs/evidence", "tests/data/viz", "paper/data"):
        assert (ROOT / path).exists(), path
    assert any(ROOT.glob("docs/long_runs/*/specification.md")) and any(ROOT.glob("docs/register_*.py"))
