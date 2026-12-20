# SPDX-License-Identifier: MIT
"""The acquisition registry and the collaboration offers.

The data program needs measured data that the library does not have, and the groups that hold them cannot be asked
now.  This module is therefore built for later use: it records which data are wanted, from which experiment, by which
route and why, and it generates the offer that would accompany a request.
Nothing is sent.

* :data:`TARGETS`: the acquisition targets.  Each names the uqdata key the data would take, the publication, the
  directions it serves, its status (:data:`STATUSES`), the route (request, digitization, a model from
  published parameters, or an announcement of predictions for an experiment not yet done), the priority, the records,
  scenario presets and questions it serves, the protocol template of its observable and the watch-list items its
  arrival would promote.
* :func:`acquisition_report`: every target with what the library holds for it: whether the dataset ships, the
  registered predictions of its questions (open and scored), and the fields its preset does not know.
* :func:`offer_package` and :func:`offer_markdown`: the offer of a request.  It carries the scenario preset matching
  the apparatus, with the fields the paper does not state (what the group would supply); the predictions registered
  before the data, with their budgets; the analysis pipeline (the protocol template of the observable and the
  detector of the record); the uqdata deposit template; and the terms (co-ownership of the reproduction record; the
  data under the group's licence, "moments only" and "on request" included).
* :func:`deposit_template`: the skeleton of a uqdata 1.0 deposit with every field to fill marked.
* :func:`acquisition_markdown` renders ``docs/acquisition.md``; :func:`write_offers` writes ``docs/offers/<key>.md``.

The registry is kept consistent by tests: a target is "in the library" exactly when its dataset ships; every dataset
that the watch-list awaits is a target; every record, preset, question and watch-list item named exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

__all__ = ["AcquisitionTarget", "TARGETS", "STATUSES", "ROUTES", "PRIORITIES", "targets", "acquisition_report",
           "offer_package", "offer_markdown", "deposit_template", "acquisition_markdown", "write_offers", "OFFERS_DIR"]

STATUSES = ("in the library", "record exists, data not requested", "no deposit", "on request", "figures only", "published",
            "wanted")
ROUTES = ("request", "digitize", "model", "announce")
PRIORITIES = ("high", "medium", "low")
OFFERS_DIR = Path(__file__).resolve().parents[3] / "docs" / "offers"
TO_FILL = "TO FILL"


@dataclass(frozen=True)
class AcquisitionTarget:
    key: str                          # the uqdata key the data would take
    reference: str
    directions: tuple                 # the research directions ("sources" for source models)
    status: str                       # one of STATUSES
    routes: tuple                     # of ROUTES, in the order they would be tried
    route_text: str                   # the route in words
    priority: str                     # one of PRIORITIES
    records: tuple = ()               # benchmark records the data would serve
    presets: tuple = ()               # scenario presets matching the apparatus
    questions: tuple = ()             # questions (or prediction questions) whose predictions the data would score
    observable: str = ""              # protocol template ("counting moments", "correlation functions", "yield curves")
    watch: tuple = ()                 # watch-list items whose promotion rule the data would meet
    note: str = ""


TARGETS: tuple = (
    AcquisitionTarget("rasputnyi2024", "Rasputnyi et al., Nat. Phys. 20, 1960 (2024): harmonics of LiNbO3 and a-Si driven by BSV",
                      ("solids",), "in the library", ("model",),
                      "Source Data under CC BY 4.0 in the library; a model-based single-shot response once the solid solver reaches it, "
                      "with the protocol's domain the coherent calibration range", "high", records=("rasputnyi2024", "solids"),
                      presets=("rasputnyi2024-LN", "rasputnyi2024-aSi"), observable="yield curves",
                      watch=("quantum_hhg_in_solids_squeezed_driver",)),
    AcquisitionTarget("heimerl2025", "Heimerl, Rasputnyi, Poelloth, Meier, Chekhova and Hommelhoff, Nat. Phys. 21, 1899 (2025): "
                      "electrons at metal needle tips driven by BSV", ("photoelectrons",), "record exists, data not requested", ("request",),
                      "a request with a model offer (tip emission, the electron counter)", "high", records=("heimerl2025", "tip_emission"),
                      presets=("heimerl2025",), questions=("tip_electron_g2",), observable="counting moments"),
    AcquisitionTarget("theidel2024", "Theidel et al., PRX Quantum 5, 040319 (2024): two datasets of the quantum-optical nature of HHG",
                      ("harmonic_state",), "no deposit", ("request",),
                      "a request with the harmonic-state analysis pipeline; the registered harmonic-state predictions concern BSV-driven harmonics, so a "
                      "prediction for this classically driven film is registered from its preset once the group supplies the unstated fields",
                      "high", records=("theidel2024",), presets=("theidel2024",), observable="correlation functions"),
    AcquisitionTarget("lemieux2025", "Lemieux et al., Nat. Photon. 19, 767 (2025): photon bunching of harmonics controlled by quantum light",
                      ("harmonic_state",), "on request", ("request",), "a request with the harmonic-statistics prediction and the analysis pipeline", "high",
                      records=("lemieux2025",), presets=("lemieux2025",), questions=("harmonic_statistics",),
                      observable="correlation functions"),
    AcquisitionTarget("kern2026", "Kern et al., Optica 13, 395 (2026): single-shot characterization of femtosecond BSV",
                      ("sources",), "record exists, data not requested", ("request",),
                      "a request for the single-shot statistics (mode number, duration); the preset is in the library", "medium",
                      records=("kern2026",), presets=("kern2026",), observable="counting moments"),
    AcquisitionTarget("nandi2024", "Nandi et al., Sci. Adv. 10, eado0668 (2024); with the figures of Tse et al.: no released data",
                      ("metrology", "harmonic_state"), "figures only", ("digitize", "request"), "digitize with uncertainty; request", "medium",
                      records=("nandi2024",), observable="correlation functions"),
    AcquisitionTarget("tzallas_conditioning", "the conditioning experiments of the Tzallas group (published figures)", ("harmonic_state", "driver_back_action"),
                      "figures only", ("model", "digitize"), "MP from the published parameters; digitize the key curves", "medium",
                      questions=("conditional_driver", "conditioned_harmonic_state"), observable="counting moments"),
    AcquisitionTarget("phase_matching_pressure_scans", "pressure scans of coherent phase matching (published)", ("collective",), "published",
                      ("digitize", "model"), "digitize; MP and RD", "medium", records=("constant1999",),
                      questions=("macroscopic_harmonic_g2",), observable="yield curves"),
    AcquisitionTarget("molecular_minima_chiral", "harmonic minima of CO2 and N2; chiral HHG (published)", ("molecules",), "published", ("model",),
                      "MP from the published parameters", "low", records=("molecules", "chiral_channels_under_noise"), questions=("two_centre_minimum",),
                      observable="yield curves"),
    AcquisitionTarget("vacuum_fluctuation_sampling", "electro-optic sampling of vacuum fluctuations (published)", ("metrology",), "published",
                      ("model", "request"), "MP; request the raw traces", "low", records=("detector_metrology",),
                      observable="correlation functions"),
    AcquisitionTarget("conditioned_harmonic_covariance", "a conditioned harmonic-harmonic covariance or an entanglement witness with "
                      "its shot budget (the line of Stammer et al., PRL 128, 123603 (2022)); no experiment yet", ("harmonic_state",), "wanted",
                      ("announce",), "offer the analysis (the witness and its shot budget, qhhg.entangled_xuv) to groups that measure it; "
                      "no prediction of the covariance is registered yet", "medium",
                      records=("sloan2025",), questions=("harmonic_entanglement", "conditioned_harmonic_state"),
                      observable="correlation functions", watch=("attosecond_entangled_xuv",)),
    AcquisitionTarget("xray_pdc_coincidence_covariance", "a coincidence covariance of X-ray down-conversion beyond the rate (the line "
                      "of Sofer et al., PRX 9, 031033 (2019))", ("metrology",), "wanted", ("announce", "request"),
                      "announce the witness and its coincidence budget; request the covariance", "low", records=("sofer2019", "goodrich2023"),
                      observable="correlation functions", watch=("x_ray_parametric_down_conversion_entanglement",)),
    AcquisitionTarget("delapena2026_correlation_maps", "de-la-Pena et al., arXiv:2609.20559 (2026): C(2) and C(3) maps of the harmonic "
                      "continuum under BSV", ("harmonic_state",), "figures only", ("digitize", "request"),
                      "digitize the maps with uncertainty; request them", "medium", questions=("harmonic_statistics",),
                      observable="correlation functions", watch=("bsv_hhg_multimode_continuum",)),
)


def targets(*, status: Optional[str] = None, route: Optional[str] = None) -> list:
    """The targets, optionally those of one status or with one route."""
    return [t for t in TARGETS if (status is None or t.status == status) and (route is None or route in t.routes)]


def _get(key: str) -> AcquisitionTarget:
    for t in TARGETS:
        if t.key == key:
            return t
    raise KeyError(f"no acquisition target {key!r}; known: {[t.key for t in TARGETS]}")


def _predictions(questions) -> list:
    from .predictions import _sides, prediction_status, project_registry
    ents = project_registry().entries()
    superseded = {e["registration"]["supersedes"]["id"] for e in ents if e["registration"].get("supersedes")}
    out = []
    for e in ents:
        reg = e["registration"]
        if reg["question"] not in questions:
            continue
        st = prediction_status(e, superseded)
        if st in ("superseded", "withdrawn"):
            continue
        sl, sh, rl, rh = _sides(reg.get("budget") or {})
        sc = reg.get("scenario")
        out.append({"id": e["id"][:8], "question": reg["question"], "value": reg["value"], "units": reg.get("units", ""),
                    "status": st, "registered": (reg.get("registered_utc") or "")[:10], "sigma": [sl, sh], "ranges": [rl, rh],
                    "scenario": (sc.get("label") if isinstance(sc, dict) else str(sc or "")) or "",
                    "target_experiment": reg.get("target_experiment", "")})
    return sorted(out, key=lambda p: (p["question"], p["registered"], p["id"]))


def _unstated(preset: str) -> dict:
    from ..scenario import preset_notes
    return {k: v for k, v in preset_notes(preset).items() if v.startswith(("unstated", "assumption"))}


def acquisition_report(available: Optional[set] = None) -> list:
    """Every target with: whether its dataset ships, its open and scored predictions, and the fields its presets do not
    know (stated as unstated or assumed in the preset's notes)."""
    if available is None:
        from ..expdata.uqdata import list_datasets
        available = set(list_datasets())
    out = []
    for t in TARGETS:
        preds = _predictions(t.questions)
        out.append({"key": t.key, "reference": t.reference, "directions": list(t.directions), "status": t.status,
                    "routes": list(t.routes), "route": t.route_text, "priority": t.priority, "shipped": t.key in available,
                    "records": list(t.records), "presets": list(t.presets), "questions": list(t.questions),
                    "predictions": {"open": sum(p["status"] == "open" for p in preds), "scored": sum(p["status"] == "scored" for p in preds)},
                    "unknown_fields": {p: sorted(_unstated(p)) for p in t.presets}, "watch": list(t.watch),
                    "offer": "request" in t.routes or "announce" in t.routes})
    return out


def deposit_template(key: str, reference: str = TO_FILL, doi: str = TO_FILL) -> dict:
    """The files of a uqdata 1.0 deposit (``experiment.json``, ``detector.json``, ``licence.json``,
    ``provenance.json``, and one observable of ``data/``), every field to fill marked ``TO FILL``."""
    from ..expdata.uqdata import REDISTRIBUTION, SCHEMA_VERSION
    return {
        "experiment.json": {"schema_version": SCHEMA_VERSION, "reference": {"key": key, "doi": doi, "citation": reference},
                            "group": TO_FILL, "date": TO_FILL,
                            "apparatus": {"source": TO_FILL, "wavelength_nm": TO_FILL, "fwhm_fs": TO_FILL, "target": TO_FILL, "geometry": TO_FILL},
                            "driver": {"mean_intensity_wcm2": {"value": TO_FILL, "unit": "W/cm^2", "calibration": TO_FILL},
                                       "mode_number": {"value": TO_FILL, "source": TO_FILL}},
                            "conditions": {}},
        "detector.json": {"model": TO_FILL, "adapter": "a povm adapter (for example povm.adapters.from_electron_counter) or 'ideal' with the reason",
                          "parameters": {}, "calibration": {"route": TO_FILL, "result": TO_FILL}, "dynamic_range": TO_FILL},
        "licence.json": {"licence": TO_FILL, "redistribution": f"one of {', '.join(REDISTRIBUTION)}", "raw_data": TO_FILL},
        "provenance.json": {"converted_by": TO_FILL, "files": [], "script": TO_FILL, "date": TO_FILL},
        "data/<observable>.json": {"kind": "measured | moments | histogram | derived | digitized", "values": TO_FILL, "axes": TO_FILL,
                                   "units": TO_FILL, "counting": TO_FILL, "systematic": TO_FILL, "digitization": "for digitized figures only"},
    }


def offer_package(key: str) -> dict:
    """The offer that would accompany a request for target ``key`` (generated, not sent)."""
    from .protocols import protocol_template
    t = _get(key)
    if not ({"request", "announce"} & set(t.routes)):
        raise ValueError(f"{key}: no request or announcement is planned (routes {t.routes})")
    rec = None
    if t.records:
        from . import get_benchmark
        try:
            r = get_benchmark(t.records[0])
            rec = {"key": t.records[0], "paper": r.paper, "doi": r.doi}
        except KeyError:
            rec = None
    own = bool(rec) and rec["key"] == key                # the record of this experiment, not of a related one
    return {"target": key, "reference": t.reference, "status": "generated, not sent", "directions": list(t.directions),
            "why": t.route_text, "record": rec, "record_is_target": own,
            "scenario": [{"preset": p, "fields_to_supply": _unstated(p)} for p in t.presets],
            "predictions": _predictions(t.questions),
            "pipeline": {"protocol_template": dict(protocol_template(t.observable)) if t.observable else None, "observable": t.observable,
                         "protocol_rule": "the protocol is registered with its criteria before the data are compared (benchmarks.protocols)",
                         "detector": "a detector model of the library (expdata.apparatus, povm adapters) fitted to the group's calibration"},
            "deposit": deposit_template(key, t.reference, rec["doi"] if own and rec.get("doi") else TO_FILL),
            "terms": ["co-ownership of the reproduction record and of the comparison it reports",
                      "the data deposited under the group's licence; 'moments only', 'derived values only' and 'on request' are supported",
                      "the predictions above were registered before the data and are scored as registered, whatever the outcome",
                      "the comparison, its protocol and its outcome are published with the library's validation report"]}


def offer_markdown(key: str) -> str:
    """The offer as Markdown (``docs/offers/<key>.md``)."""
    o = offer_package(key)
    lines = [f"# Offer: {o['target']}", "",
             f"Generated by `ultrafastq.benchmarks.acquisition.offer_markdown`; {o['status']}. Target: {o['reference']}.", "",
             f"**Why.** {o['why'][:1].upper() + o['why'][1:]}.", ""]
    if o["record"]:
        label = "Record in the library" if o["record_is_target"] else "Related record in the library"
        lines += [f"**{label}.** `{o['record']['key']}` ({o['record']['paper']}; doi {o['record']['doi'] or 'none'}).", ""]
    lines += ["## The scenario", ""]
    for s in o["scenario"]:
        lines += [f"Preset `{s['preset']}`. The fields the publication does not state, which the group would supply:", ""]
        lines += [f"- `{k}`: {v}" for k, v in s["fields_to_supply"].items()] or ["- none"]
        lines.append("")
    if not o["scenario"]:
        lines += ["No preset yet: the scenario is built with the group from the apparatus.", ""]
    lines += ["## The predictions, registered before the data", ""]
    if o["predictions"]:
        lines += ["| Id | Question | Scenario | Value | Status | Registered | sigma (low/high) | systematic ranges (low/high) |",
                  "|---|---|---|---|---|---|---|---|"]
        for p in o["predictions"]:
            value = f"{p['value']:.4g} {p['units']}".strip()
            lines.append(f"| `{p['id']}` | {p['question']} | {p['scenario']} | {value} | {p['status']} | {p['registered']} | "
                         f"{p['sigma'][0]:.3g}/{p['sigma'][1]:.3g} | {p['ranges'][0]:.3g}/{p['ranges'][1]:.3g} |")
        lines += ["", "Each prediction is scored in its own scenario. Where that scenario differs from the apparatus, a prediction "
                  "for the apparatus would be registered from the preset above once the group supplies the unstated fields, "
                  "before the data are compared."]
    else:
        lines.append("None registered yet for the questions of this target.")
    pl = o["pipeline"]
    lines += ["", "## The analysis", "", f"- Observable: {pl['observable'] or 'to agree'}."]
    if pl["protocol_template"]:
        t = pl["protocol_template"]
        lines += [f"- Statistic: {t['statistic']} ({t['assumption_class']}).", f"- Criteria: {t['criteria']}.",
                  f"- Extensions tested if the criteria fail: {', '.join(t['extensions'])}."]
    lines += [f"- {pl['protocol_rule'][0].upper() + pl['protocol_rule'][1:]}.", f"- Detector: {pl['detector']}.", "",
              "## The deposit", "", "A uqdata 1.0 deposit (`expdata.uqdata`); the fields to fill:", ""]
    for name, content in o["deposit"].items():
        fields = sorted(_fill_paths(content))
        lines.append(f"- `{name}`: {', '.join(fields) if fields else 'as given'}")
    lines += ["", "## Terms", ""] + [f"- {x}." for x in o["terms"]]
    return "\n".join(lines) + "\n"


def _fill_paths(d, prefix="") -> list:
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            out += _fill_paths(v, f"{prefix}.{k}" if prefix else k)
    elif d == TO_FILL:
        out.append(prefix)
    return out


def acquisition_markdown() -> str:
    """``docs/acquisition.md``: the registry with what the library holds for each target."""
    rep = acquisition_report()
    lines = ["# Acquisition registry", "",
             "Generated by `ultrafastq.benchmarks.acquisition.acquisition_markdown`; do not edit. The data the library wants, from which "
             "experiment, by which route and why. Groups cannot be asked now: the offers in `docs/offers/` are generated, not sent.", "",
             "| Target | Directions | Status | Route | Priority | Ships | Records | Predictions (open/scored) | Promotes |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rep:
        lines.append(f"| `{r['key']}` | {', '.join(r['directions'])} | {r['status']} | {r['route']} | {r['priority']} | "
                     f"{'yes' if r['shipped'] else 'no'} | {', '.join(f'`{x}`' for x in r['records']) or '—'} | "
                     f"{r['predictions']['open']}/{r['predictions']['scored']} | {', '.join(f'`{x}`' for x in r['watch']) or '—'} |")
    lines += ["", "Offers: " + (", ".join(f"[`{r['key']}`](offers/{r['key']}.md)" for r in rep if r["offer"]) or "none") + "."]
    return "\n".join(lines) + "\n"


def write_offers(directory=None) -> list:
    """Write ``<key>.md`` for every target with a request or announcement; returns the paths."""
    d = Path(directory or OFFERS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for t in TARGETS:
        if {"request", "announce"} & set(t.routes):
            p = d / f"{t.key}.md"
            p.write_text(offer_markdown(t.key), encoding="utf-8")
            out.append(p)
    return out
