"""README.md and docs/getting_started.md state the counts of the papers' generated macros, the extras of
pyproject.toml and the optional packages that the tutorials import (tools/gen_documented_counts.py)."""
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "gen_documented_counts.py"

pytestmark = pytest.mark.skipif(not (TOOL.is_file() and (ROOT / "paper" / "numbers.tex").is_file()), reason="not a checkout of the repository")


@pytest.fixture(scope="module")
def tool():
    return runpy.run_path(str(TOOL), run_name="gen_documented_counts")


def test_the_documents_state_the_generated_counts(tool):
    """Every statement the tool keeps occurs once in its document and says what paper/numbers.tex,
    paper/environment.tex, pyproject.toml and the tutorial sources say."""
    for path, text in tool["updated"]().items():
        assert path.read_text(encoding="utf-8") == text, f"regenerate {path.name}: python tools/gen_documented_counts.py"


def test_the_readme_counts_are_the_macros(tool):
    """The counts of tests, checks and predictions in the README are the macros of the papers, digit for digit."""
    m = tool["macros"]("numbers.tex")
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert f"badge/tests-{m['nTests']}%20collected" in readme and f"the collected count ({m['nTests']})" in readme
    assert f"fast tier ({m['nTestsFast']}) + property tier ({m['nTestsProperty']}); {m['nTests']} with the slow tiers" in readme
    assert f"{int(m['nRecords'])} records with {int(m['nChecks']):,} checks" in readme
    assert int(m["nKnownFailures"]) == 0 and m["nChecksPass"] == m["nChecks"]          # the README says that all pass
    assert f"all {int(m['nChecksPass']):,} pass. Beside the checks the suite reports {m['nLimits']} limits of validity" in readme
    assert f"the suite reports {m['nLimits']} limits of validity" in readme and int(m["nChecksUnconverged"]) == 0
    assert f"{m['nPredictions']} predictions, each registered with a hash" in readme
    assert f"The {m['nPredictionsScoredInForce']} scored ones" in readme
    assert f"and {m['nPredictionsRetroactive']} were registered after the result that scores them was stored" in readme
    assert int(m["nPredictionsProspective"]) + int(m["nPredictionsRetroactive"]) == int(m["nPredictionsScoredInForce"])
    assert int(m["nPredictionsInForce"]) == int(m["nPredictionsOpen"]) + int(m["nPredictionsScoredInForce"])
    assert "before any data" not in readme


def test_a_stale_statement_is_rewritten_and_a_missing_one_is_an_error(tool):
    pattern, text = tool["site"]("{passing} pass and {failures} fail until a requested", passing="1,350", failures="31")
    stale = "of an\n  independent code): 1,341 pass and 30 fail\n  until a requested long run"
    assert tool["rewritten"](stale, [(pattern, text)]) == "of an\n  independent code): 1,350 pass and 31 fail until a requested long run"
    current = "x 1,350 pass and 31 fail\nuntil a requested y"
    assert tool["rewritten"](current, [(pattern, text)]) == current           # a current statement keeps its line breaks
    with pytest.raises(SystemExit):
        tool["rewritten"]("no such statement", [(pattern, text)])
    with pytest.raises(SystemExit):
        tool["rewritten"](current + " " + current, [(pattern, text)])        # a statement made twice is ambiguous


def test_the_install_line_covers_every_optional_package_the_tutorials_import():
    """The notebooks that import QuTiP, PySCF or h5py are named with their extras in the README, the getting-started
    page and the tutorials' index, and no notebook source imports another optional package at the start of a line."""
    import re
    builder = runpy.run_path(str(ROOT / "tools" / "build_tutorials.py"), run_name="build_tutorials")
    found = builder["optional_imports"]()
    assert "0.13" in found["h5py"] and {"10.12", "10.13"} <= set(found["pyscf"]) and len(found["qutip"]) >= 10
    # numpy and scipy are required, matplotlib comes with the notebooks extra, and notebook 0.14 writes the plugin
    # ultrafastq_plateau from the template and imports it from its own directory
    known = set(builder["OPTIONAL_PACKAGES"]) | {"numpy", "scipy", "matplotlib", "ultrafastq", "ufq", "IPython", "ultrafastq_plateau"}
    stdlib = set(__import__("sys").stdlib_module_names)
    for src in sorted((ROOT / "tutorials" / "_sources").glob("*/*.py")):
        for mod in re.findall(r"^(?:import|from)\s+([A-Za-z_]\w*)", src.read_text(encoding="utf-8"), re.M):
            assert mod in known or mod in stdlib, f"{src.name} imports {mod}: name its extra in tools/build_tutorials.py"
    sentence, extras = builder["optional_text"]()
    index = (ROOT / "tutorials" / "README.md").read_text(encoding="utf-8")
    assert f'pip install -e ".[{extras}]"' in index and sentence in index
    for doc in ("README.md", "docs/getting_started.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert f'pip install -e ".[{extras}]"' in text, doc
        for nbs in found.values():
            assert all(re.search(rf"(?<![\d.]){re.escape(nb)}(?!\d)", text) for nb in nbs), doc
