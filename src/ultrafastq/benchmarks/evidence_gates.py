# SPDX-License-Identifier: MIT
"""The evidence gates of the research directions, applied to the live library.

A direction is listed as a capability of the software paper only when it has all of:
* at least 3 closed-form (CF) checks (passing checks only: a failed check awaits a long run on a cluster and is listed apart);
* at least 1 independent-code (IC) or reproduced-data (RD) check (a skipped check, its code not installed, does not count; the checks of a library record that run the direction's own engine count for it, :data:`DIRECTION_CHECKS`);
* at least 1 registered prediction (superseded entries do not count);
* certificates on its expensive results: a registered question of the direction with a certifier;
* a flagship notebook that runs from a preset to a certified answer: the direction's showcase among the tutorials.

Directions below the gate are listed as "experimental", with their evidence. :func:`evidence_gate_report` computes the
gates from the validation suite, the prediction registry, the question registry and the tutorials;
:func:`evidence_gate_markdown` renders them (``docs/evidence_gates.md``, kept current by a test).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

__all__ = ["DIRECTION_RECORDS", "DIRECTION_CHECKS", "PREDICTION_DIRECTIONS", "evidence_gate_report", "evidence_gate_markdown", "question_catalogue_markdown",
           "showcase_notebooks",
           "check_classes_json", "CHECK_CLASSES_PATH"]

DIRECTION_RECORDS = {
    "harmonic_state": ("harmonic_state",), "driver_back_action": ("backaction",),
    "photoelectrons": ("photoelectrons", "tip_emission", "electron_light_entanglement"), "solids": ("solids",),
    "molecules": ("molecules", "chiral_channels_under_noise"), "collective": ("collective_emission",),
    "metrology": ("detector_metrology", "attosecond_trains"),
}
# checks of a library record that run a direction's own engine count for that direction: the comparisons with The Walrus
# that run qhhg.HarmonicState, the engine of the record harmonic_state
DIRECTION_CHECKS = {
    "independent_codes/click_probabilities_agree_with_the_walrus_torontonian": "harmonic_state",
    "independent_codes/photon_number_moments_agree_with_the_walrus": "harmonic_state",
    "independent_codes/fock_conditioned_statistics_agree_with_the_walrus_loop_hafnians": "harmonic_state",
}
# the registered predictions whose question names are not those of their direction's questions (the registry's names)
PREDICTION_DIRECTIONS = {"electron_clamp_factor": "photoelectrons", "conditional_driver_photon_number": "driver_back_action",
                         "rabbitt_quantum_dressing_visibility": "metrology", "tip_electron_g2": "photoelectrons"}
_ROOT = Path(__file__).resolve().parents[3]
# the kind and parameter source of every check of the suite, generated from it (checks classify themselves partly at run
# time, so a static table misses some): read by questions.evidence_of, kept current by a test
CHECK_CLASSES_PATH = Path(__file__).resolve().parent / "data" / "check_classes.json"


def _direction_of_question(name: str) -> Optional[str]:
    from ..questions import get_question
    try:
        return get_question(name).direction
    except (KeyError, ValueError):
        return PREDICTION_DIRECTIONS.get(name)


def showcase_notebooks(direction: str, root: Optional[Path] = None) -> list[str]:
    """The executed tutorial notebooks that are the showcase of ``direction`` ("harmonic_state" to "metrology"), as
    ``<chapter>/<notebook>.ipynb``: their ``ultrafastq`` metadata (written by ``tools/build_tutorials.py``) names the
    direction and says the notebook was executed."""
    import json
    root = _ROOT if root is None else Path(root)
    found = []
    for p in sorted((root / "tutorials").glob("*/*.ipynb")):
        try:
            meta = json.loads(p.read_text(encoding="utf-8")).get("metadata", {}).get("ultrafastq", {})
        except (OSError, ValueError):
            continue
        if meta.get("showcase") == direction and meta.get("executed"):
            found.append(f"{p.parent.name}/{p.name}")
    return found


def evidence_gate_report(suite: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per direction: CF, IC, MP, RD, predictions, certifiable questions, notebooks, verdict and what is missing."""
    from ..questions import list_questions
    from . import evidence_class
    from .certificate_policy import check_status
    from .predictions import project_registry
    ents = project_registry().entries()
    superseded = {e["registration"]["supersedes"]["id"] for e in ents if e["registration"].get("supersedes")}
    qs = list_questions(with_evidence=False)
    from ..questions import get_question
    out = {}
    for d, records in DIRECTION_RECORDS.items():
        cls = {"CF": 0, "IC": 0, "MP": 0, "RD": 0, "MI": 0}
        failed = []                       # a failed check awaits a long run on a cluster: not evidence for the capability
        for r in suite["results"]:
            if r.benchmark in records or DIRECTION_CHECKS.get(f"{r.benchmark}/{r.check}") == d:
                c = evidence_class(r)
                if not r.passed:
                    failed.append(f"{r.benchmark}/{r.check} ({c})")
                elif c in cls and check_status(r)[0] != "skipped":      # a skipped check is no evidence
                    cls[c] += 1
        preds = [e for e in ents if e["id"] not in superseded and not e.get("withdrawn")
                 and _direction_of_question(e["registration"]["question"]) == d]
        certifiable = [q["name"] for q in qs if q["direction"] == d and get_question(q["name"]).certify is not None]
        notebooks = showcase_notebooks(d)
        gates = {"CF >= 3": cls["CF"] >= 3, "IC or RD >= 1": cls["IC"] + cls["RD"] >= 1, "prediction >= 1": len(preds) >= 1,
                 "certifiable question": bool(certifiable), "flagship notebook": bool(notebooks)}
        out[d] = {**cls, "failed": failed, "predictions": len(preds), "predictions_open": sum(1 for e in preds if not e["scores"]), "certifiable": certifiable,
                  "notebooks": notebooks, "gates": gates, "verdict": "capability" if all(gates.values()) else "experimental",
                  "missing": [k for k, v in gates.items() if not v]}
    return out


def evidence_gate_markdown(suite: dict[str, Any]) -> str:
    from ..questions.core import DIRECTIONS
    rep = evidence_gate_report(suite)
    lines = ["# Evidence gates", "",
             "Generated by `ultrafastq.benchmarks.evidence_gates` from the validation suite, the prediction registry, the question "
             "registry and the tutorials' showcases; do not edit. A direction is a capability of the software paper only when it passes every "
             "gate; otherwise it is listed as experimental, with its evidence. Only passing checks count; "
             "failed checks await long runs on a cluster and are listed below the table.", "",
             "| Direction | CF | IC | MP | RD | MI | Predictions (open) | Certifiable questions | Notebook | Verdict | Missing |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d, r in rep.items():
        lines.append(f"| {d} {DIRECTIONS[d]} | {r['CF']} | {r['IC']} | {r['MP']} | {r['RD']} | {r['MI']} | {r['predictions']} ({r['predictions_open']}) | "
                     f"{', '.join(r['certifiable']) or '—'} | {', '.join(r['notebooks']) or '—'} | {r['verdict']} | {', '.join(r['missing']) or '—'} |")
    fails = [f"- {d}: {f}" for d, r in rep.items() for f in r["failed"]]
    if fails:
        lines += ["", "Failed checks (awaiting long runs on a cluster, not counted):", *fails]
    return "\n".join(lines) + "\n"


def question_catalogue_markdown(plugins: Optional[list[dict[str, Any]]] = None) -> str:
    """The question catalogue (``docs/question_catalogue.md``), with the plugins of the checkout (plugin API 1.0,
    ``docs/data/plugin_catalogue.json``; or ``plugins``, a catalogue of ``ultrafastq.plugins.plugin_catalogue``) and the
    evidence classes of their records beside the built-in models of its table."""
    import json

    from ..plugins import catalogue_markdown as plugin_table
    from ..questions import catalogue_markdown
    text = ("# Question catalogue\n\nGenerated by `ultrafastq.benchmarks.evidence_gates.question_catalogue_markdown` from the question "
            "registry; do not edit.\n\n" + catalogue_markdown())
    if plugins is None:
        p = _ROOT / "docs" / "data" / "plugin_catalogue.json"
        plugins = json.loads(p.read_text(encoding="utf-8")).get("plugins", []) if p.exists() else []
    rows = [r for r in plugins if r.get("manifest") and not r.get("part_of")]
    if rows:
        text += ("\n## Plugins\n\nModels and records added from outside the library (plugin API 1.0), with the evidence classes "
                 "of the records they name, beside the built-in models of the table above (`docs/plugins.md`).\n\n" + plugin_table(rows))
    return text


def check_classes_json(suite: dict[str, Any]) -> str:
    """The generated table of every check's kind and parameter source, keyed ``record/check`` (sorted, stable)."""
    import json
    rows = {f"{r.benchmark}/{r.check}": {"kind": getattr(r, "kind", None) or "", "parameter_source": getattr(r, "parameter_source", None) or ""}
            for r in suite["results"]}
    return json.dumps(dict(sorted(rows.items())), indent=0, sort_keys=True) + "\n"

