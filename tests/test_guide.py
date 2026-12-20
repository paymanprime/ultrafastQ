"""GUIDE.md describes the library as it is: its Python blocks run, and what it says of the library's structure is
what the generated architecture page and the library say."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "GUIDE.md"

pytestmark = pytest.mark.skipif(not GUIDE.is_file(), reason="not a checkout of the repository")


def _python_blocks(text):
    return re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)


def test_every_python_block_of_the_guide_runs():
    """Each block runs on its own, in a fresh namespace, as a reader would paste it."""
    plt = pytest.importorskip("matplotlib.pyplot")
    blocks = _python_blocks(GUIDE.read_text(encoding="utf-8"))
    assert len(blocks) >= 9
    for i, block in enumerate(blocks):
        exec(compile(block, f"GUIDE.md, block {i}", "exec"), {"__name__": "__guide__"})       # noqa: S102 - the guide's own code
        plt.close("all")


def test_the_guide_runs_no_block_that_takes_the_whole_validation_suite():
    """The ten-minute orientation runs the validators of named records, not of every record."""
    for block in _python_blocks(GUIDE.read_text(encoding="utf-8")):
        assert "run_validation_suite()" not in block


def test_the_guide_names_engines_and_layers_that_exist():
    """The namespaces the guide names are namespaces of the library, the import graph it points to is the library's,
    and it pastes no copy of the generated listing."""
    from ultrafastq import api_stability
    text = GUIDE.read_text(encoding="utf-8")
    graph = api_stability.import_graph_text()
    assert "LAYER 0" in graph and "LAYER 0" not in text and "module-level edges, acyclic" not in text
    assert "docs/architecture.md" in text and "api_stability.import_graph_text()" in text
    names = set(api_stability.import_graph("module")["edges"])
    for ns in ("tdse3d", "manybody", "solids", "qedhhg", "hybrid", "qutip_bridge", "propagation", "media", "strong_field",
               "scenario", "questions", "gaussian_multimode", "optimize", "benchmarks", "expdata"):
        assert f"`{ns}`" in text and ns in names, ns
    assert "is **not**: a TDSE" not in text
