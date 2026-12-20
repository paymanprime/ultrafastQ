"""The tutorial notebooks: eleven chapters of 5 to 15 notebooks, each built from its percent-format source by
``tools/build_tutorials.py`` and executed with the library it ships with. These tests read the stored notebooks; they do
not execute them (the release and the CI do: ``python tools/build_tutorials.py``, ``pytest --nbmake tutorials``)."""
import importlib
import json
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILDER = runpy.run_path(str(ROOT / "tools" / "build_tutorials.py"))
CHAPTERS = BUILDER["chapters"]()
NOTEBOOKS = [(c, nb) for c in CHAPTERS for nb in c["notebooks"]]
EXPECTED = {0: "00_fundamentals", 1: "01_bright_squeezed_vacuum", 2: "02_quantum_hhg", 3: "03_attosecond_quantum_optics",
            4: "04_solids_and_quantum_materials", 5: "05_propagation_and_decoherence", 6: "06_strong_field_quantum_optics",
            7: "07_detection_inference_evidence", 8: "08_free_electron_and_xray_optics", 9: "09_structured_and_chiral_fields",
            10: "10_atoms_and_molecules"}


def _load(c, nb) -> dict:
    return json.loads((ROOT / "tutorials" / c["dir"] / f"{nb['file']}.ipynb").read_text(encoding="utf-8"))


def _code(d) -> list:
    return [c for c in d["cells"] if c["cell_type"] == "code"]


def _text(cell) -> str:
    out = []
    for o in cell.get("outputs", []):
        t = o.get("text", "")
        out.append(t if isinstance(t, str) else "".join(t))
        data = o.get("data", {}).get("text/plain", "")
        out.append(data if isinstance(data, str) else "".join(data))
    return "".join(out)


def _src(cell) -> str:
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def test_the_eleven_chapters():
    assert {c["number"]: c["dir"] for c in CHAPTERS} == EXPECTED
    for c in CHAPTERS:
        assert 5 <= len(c["notebooks"]) <= 15, c["dir"]
        assert [nb["file"][:2] for nb in c["notebooks"]] == [f"{i:02d}" for i in range(1, len(c["notebooks"]) + 1)], c["dir"]


def test_the_notebooks_agree_with_their_sources_and_were_executed_with_this_library():
    problems = BUILDER["check"](CHAPTERS)
    assert not problems, problems


def test_the_indexes_are_current():
    for path, text in BUILDER["index_texts"](CHAPTERS).items():
        assert path.read_text(encoding="utf-8") == text, f"{path.relative_to(ROOT)}: run python tools/build_tutorials.py --index"


@pytest.mark.parametrize("c, nb", NOTEBOOKS, ids=[f"{c['dir']}/{nb['file']}" for c, nb in NOTEBOOKS])
def test_a_notebook_ends_with_passing_checks_within_its_budget(c, nb):
    d = _load(c, nb)
    code = _code(d)
    assert code and all(cell.get("execution_count") for cell in code)
    assert not [o for cell in code for o in cell.get("outputs", []) if o.get("output_type") == "error"]
    assert any("assert" in _src(cell) for cell in code), "a cell of checks"
    assert "All checks passed" in "".join(_text(cell) for cell in code), "the checks ran to the end"
    meta = d["metadata"]["ultrafastq"]
    assert meta["executed"] and meta["runtime_s"] is not None and meta["runtime_s"] <= max(300.0, 1.5 * nb["budget_s"])
    assert (ROOT / "tutorials" / c["dir"] / f"{nb['file']}.ipynb").stat().st_size < 2_000_000


def test_the_notebooks_use_the_public_api_and_their_imports_resolve():
    """Every ``from ultrafastq... import ...`` of a notebook resolves, and no notebook reaches a private name: the imports
    are read with ``ast`` (a parenthesized import may span several lines), the attribute paths with a pattern."""
    import ast
    private_attr = re.compile(r"\b(?:ultrafastq|uq)(?:\.\w+)*\._[A-Za-z]\w*")
    missing, privates = [], []
    for c, nb in NOTEBOOKS:
        label = f"{c['dir']}/{nb['file']}"
        src = "\n".join(_src(cell) for cell in _code(_load(c, nb)))
        if private_attr.search(src):
            privates.append(label)
        tree = ast.parse("\n".join(line for line in src.splitlines() if not line.lstrip().startswith(("%", "!"))))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 and \
                    (node.module == "ultrafastq" or node.module.startswith("ultrafastq.")):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    if alias.name.startswith("_") or any(part.startswith("_") for part in node.module.split(".")):
                        privates.append(f"{label}: {node.module}.{alias.name}")
                    if not hasattr(module, alias.name):
                        try:
                            importlib.import_module(f"{node.module}.{alias.name}")
                        except ImportError:
                            missing.append(f"{label}: {node.module}.{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ultrafastq" or alias.name.startswith("ultrafastq."):
                        if any(part.startswith("_") for part in alias.name.split(".")):
                            privates.append(f"{label}: {alias.name}")
                        importlib.import_module(alias.name)
    assert not missing, missing
    assert not privates, privates


@pytest.mark.parametrize("direction", ["harmonic_state", "driver_back_action", "photoelectrons", "solids", "molecules", "collective", "metrology"])
def test_a_direction_has_one_showcase_from_a_preset_to_a_certified_answer(direction):
    from ultrafastq.benchmarks.evidence_gates import showcase_notebooks
    hits = [(c, nb) for c, nb in NOTEBOOKS if nb["showcase"] == direction]
    assert len(hits) == 1
    d = _load(*hits[0])
    assert d["metadata"]["ultrafastq"]["showcase"] == direction
    code = "".join(_src(cell) for cell in _code(d))
    text = "".join(_text(cell) for cell in _code(d))
    assert "Scenario.preset" in code and "certify=True" in code
    assert "certificate" in text and "validity" in text
    assert showcase_notebooks(direction) == [f"{hits[0][0]['dir']}/{hits[0][1]['file']}.ipynb"]


# --------------------------------------------------------------------------------------------------------------------
# the figures: every notebook opens with a faithful figure, its figures are those its manifest lists, each stored once
# with its record and description, the showcases explain their own Answers, the mechanism registry names the notebooks
# that draw each view, and the notebooks stay within the size allowance. These read the stored notebooks and execute
# nothing.
# --------------------------------------------------------------------------------------------------------------------

FIGURE_OUTPUTS = BUILDER["figure_outputs"]

#: notebooks whose opening figure draws an object that exists only after section 1, with the reason: their first
#: figure opens the section that makes the object (the tutorials' rule places every other opening in section 0 or 1)
LATE_OPENINGS = {
    "00_fundamentals/14_plugins": "the plugin medium it draws is written in section 3 and used in 5",
    "07_detection_inference_evidence/04_heralding_and_conditional_states":
        "the two-mode squeezed vacuum it draws is made in section 2; section 1 conditions single-mode laws on a click",
    "10_atoms_and_molecules/14_vibronic_silane":
        "the SiH4 model it draws is built in section 2 from the stored parameters; section 1 tests the engine on "
        "small random models",
}


@pytest.mark.parametrize("c, nb", NOTEBOOKS, ids=[f"{c['dir']}/{nb['file']}" for c, nb in NOTEBOOKS])
def test_a_notebook_opens_with_its_figure(c, nb):
    outs = FIGURE_OUTPUTS(_load(c, nb))
    assert outs, "the notebook stores no figure"
    first = outs[0]
    rec = first["record"]
    assert rec is not None, f"its first figure (cell {first['cell']}) is a pyplot figure, not a viz figure"
    assert rec["kind"] in BUILDER["OPENING_KINDS"], rec["kind"]
    if f"{c['dir']}/{nb['file']}" not in LATE_OPENINGS:
        assert first["section"] in (0, 1), f"its opening figure is in section {first['section']}"
    assert nb["figures"], "its manifest lists no figures"
    assert {"kind": rec["kind"], "name": rec["name"], "section": first["section"]} == nb["figures"][0]


@pytest.mark.parametrize("c, nb", NOTEBOOKS, ids=[f"{c['dir']}/{nb['file']}" for c, nb in NOTEBOOKS])
def test_the_figures_agree_with_the_manifest(c, nb):
    """As ``--check``: the recorded figures equal the manifest's (kind, name, section and order), no figure is stored
    twice (PNG beside SVG), without its record or as SVG, every figure has its description, and the records in the
    notebook's metadata are those of its outputs."""
    problems = BUILDER["notebook_figure_problems"](c, nb)
    assert not problems, problems


@pytest.mark.parametrize("direction", ["harmonic_state", "driver_back_action", "photoelectrons", "solids", "molecules", "collective", "metrology"])
def test_a_showcase_explains_its_answer(direction):
    """A showcase draws ``viz.explain`` with its own Answer (``answer=``, the observable in mode "given", never
    recomputed) and checks the drawn value against the Answer."""
    import math
    hits = [(c, nb) for c, nb in NOTEBOOKS if nb["showcase"] == direction]
    assert len(hits) == 1
    d = _load(*hits[0])
    recs = [f["record"] for f in FIGURE_OUTPUTS(d) if f["record"] is not None and f["record"]["kind"] == "explain"]
    given = [r for r in recs if r["modes"].get("observable") == "given" and r.get("answer")]
    assert given, "no explanation of the showcase's Answer"
    assert not [r for r in recs if r["modes"].get("observable") == "computed"], "an explanation recomputed its observable"
    assert all(math.isfinite(float(r["answer"]["value"])) for r in given)
    code = "".join(_src(cell) for cell in _code(d))
    assert re.search(r"viz\.explain\([^)]*answer=", code, re.S), "viz.explain(..., answer=...)"
    assert re.search(r"""viz_record\[\s*["']answer["']\s*\]""", code), "the notebook checks the drawn value"


def _placements() -> dict:
    """Each view's notebooks, as the manifests place it (a mechanism figure, a small multiple or a strip of it)."""
    out: dict = {}
    for c, nb in NOTEBOOKS:
        for f in nb["figures"] or []:
            if f["kind"] in ("mechanism", "small_multiple", "strip"):
                out.setdefault(f["name"], set()).add(f"{c['number']}.{nb['index']}")
    return out


def test_the_registry_names_the_notebooks():
    import ultrafastq.benchmarks  # noqa: F401  (registers evidence_graph)
    import ultrafastq.expdata  # noqa: F401  (registers inference_chain)
    import ultrafastq.hierarchy  # noqa: F401  (registers hierarchy_graph)
    from ultrafastq import viz
    placed = _placements()
    views = viz.list_mechanisms()
    assert len(views) == 55
    wrong = {v.name: (sorted(v.notebooks), sorted(placed.get(v.name, ()))) for v in views
             if set(v.notebooks) != placed.get(v.name, set())}
    assert not wrong, wrong
    assert not next(v for v in views if v.name == "dicke_ladder").notebooks


def test_the_ledger():
    """The stored notebooks within the allowance over the size baseline (+150 %, the visual layer's figures stored as
    PNG), each under 2,000,000 bytes and each with at most 10 s of drawing."""
    led = BUILDER["ledger"](CHAPTERS)
    assert led is not None, "no size baseline: python tools/build_tutorials.py --baseline"
    assert led["total"]["now"] <= (1 + BUILDER["ALLOWANCE"]) * led["total"]["then"], BUILDER["ledger_text"](led)
    assert BUILDER["ALLOWANCE"] == 1.50
    for r in led["notebooks"]:
        assert r["now"] < 2_000_000, r
        assert r["viz_ms"] <= 10_000, r
