# SPDX-License-Identifier: MIT
"""A result's validity badge: the statement its producer makes, as the badge of a mechanism view.

:func:`badge_of` reads the object's own statement first (a validity report, a Markov or MQED report, a compatibility
report, hybrid diagnostics, a certification's outcome, a route result's report), then ``extra["validity"]`` of a typed
result (a dict's ``validity``), and otherwise says that the producer states none. Each statement becomes one of the
badge's four statuses, printed with the statement's own words:

=========================  ==========================================  ============  ===========  ==================
statement                  inside ✓                                    edge !        outside ✕    unknown ?
=========================  ==========================================  ============  ===========  ==================
``{"status", "notes"}``    exact                                       bright-limit  outside      unknown, no entry
``ValidityReport``         verdict valid and every diagnostic passed;  marginal      invalid;     unassessed; valid
                           exact                                                     not          with no
                                                                                     applicable   diagnostics
``MarkovReport``           checked and valid                           assumed       checked and  —
                                                                       (unchecked),  invalid
                                                                       or a flat
                                                                       bath assumed
``MQEDReport``             valid (every condition holds)               —             invalid      —
``CompatibilityReport``    compatible, both specs present              —             incompatible one side without a
                                                                                                  spec
``HybridDiagnostics``      top Fock level within 10⁻⁶, steps converged near 10⁻⁶     beyond       —
``Certification``          certified ("certified at 95 %")             —             not          —
                                                                                     certified
``TomographyReport``       identified, conditioned, faithful to the    near 10¹⁰     not          —
(``expdata``)              model                                                     identified
no statement               —                                           —             —            "no validity
                                                                                                  statement"
=========================  ==========================================  ============  ===========  ==================

Never ✓ without a check: a "valid" verdict with no diagnostics, an assumed Markov form and a compatibility allowed
without specs are not valid on the badge.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np

from ..scene import Check, Validity, worst_status

__all__ = ["badge_of", "answer_validity", "statement_of", "run_limits", "STATUS_OF_WORD", "VERDICT_STATUS",
           "TRUNCATION_TOLERANCE", "DIAGNOSTIC_NAMES", "diagnostic_name"]

#: the status of each word of an ``average_validity`` statement (``{"status", "notes"}``)
STATUS_OF_WORD: Mapping[str, str] = {"exact": "inside", "bright-limit": "edge", "bright limit": "edge",
                                     "outside": "outside", "unknown": "unknown"}
_WORD_OF_STATUS = {"exact": "exact", "bright-limit": "bright limit", "bright limit": "bright limit",
                   "outside": "outside validity", "unknown": "validity unknown"}
#: the status of each verdict of a ``qo_core.ValidityReport``
VERDICT_STATUS: Mapping[str, str] = {"valid": "inside", "exact": "inside", "marginal": "edge", "invalid": "outside",
                                     "not applicable": "outside", "unassessed": "unknown"}
#: the diagnostics of the library's validity reports as a reader names them (the badge and the view print these; an
#: unnamed diagnostic prints its key with spaces)
DIAGNOSTIC_NAMES: Mapping[str, str] = {
    "truncation_ratio": "|next correction|/|value|", "tail_index": "tail index of the samples",
    "half_sample_drift": "half-sample drift (σ)", "finite_samples": "finite samples",
    "standard_error_finite": "standard error finite", "max_excess_over_real_section": "excess over the real section",
    "physical_state": "physical state", "positive_photon_numbers": "photon numbers positive",
    "components": "mixture components", "certified": "convergence certified"}


def diagnostic_name(key: Any) -> str:
    """A diagnostic's name as printed: :data:`DIAGNOSTIC_NAMES`, else its key with spaces."""
    return DIAGNOSTIC_NAMES.get(str(key), str(key).replace("_", " "))


#: the population a truncated Fock space may leave in its top level: the criterion the library applies to a source's
#: exact joint state (``ultrafastq.sources.protocol``)
TRUNCATION_TOLERANCE = 1e-6


def _fmt(v: Any) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        x = float(v)
        if x == 0 or not math.isfinite(x):
            return f"{x:g}"
        return f"{x:.3g}" if (abs(x) >= 1e5 or abs(x) < 1e-3) else f"{x:.4g}"
    return str(v)


def _plain(v: Any) -> Any:
    """A diagnostic value as a check's value: a number, or its text."""
    try:
        import numpy as np
        if isinstance(v, np.generic):
            v = v.item()
    except ImportError:                                 # pragma: no cover
        pass
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return float(v)
    return str(v)


def _named(obj: Any, *names: str) -> bool:
    """Whether a class of ``obj``'s MRO has one of the dotted names (module path and class name)."""
    want = set(names)
    return any(f"{c.__module__}.{c.__qualname__}" in want for c in type(obj).__mro__)


def _validity(model: str, checks: list[Check], word: Optional[str] = None, status: Optional[str] = None) -> Validity:
    if status is None:
        status = worst_status(c.status for c in checks) if checks else "unknown"
    return Validity(model=model.strip() or "the producer's statement", checks=tuple(checks), status=status,  # type: ignore[arg-type]
                    word=word)


def _report_status(verdict: str, checks: list[Check]) -> str:
    """The badge of a validity report: a valid verdict is ✓ only when every diagnostic passed (the worst of them
    otherwise: a failed diagnostic is not valid); any other verdict sets the badge as the table above maps it."""
    if verdict in ("valid", "exact"):
        return worst_status(c.status for c in checks) if checks else "unknown"
    return VERDICT_STATUS.get(verdict, "unknown")


def _run_fields(out: Any) -> Optional[Mapping[str, Any]]:
    """A run's nodes, weights and inputs record: the run's dict itself, or a typed result made from it
    (``results.Spectrum.from_run`` keeps the nodes and weights, and the inputs record among its ``extra``), so that a
    run and its typed result carry one badge."""
    if isinstance(out, Mapping):
        return out
    nodes, w, extra = getattr(out, "nodes", None), getattr(out, "weights", None), getattr(out, "extra", None)
    if nodes is None or w is None or not isinstance(extra, Mapping):
        return None
    return {"amplitude_nodes": nodes, "weights": w, "inputs": extra.get("inputs")}


def run_limits(out: Any) -> list[Check]:
    """The limits of a ``run_experiment`` run's node ensemble, which its phase-space statement does not check: the
    strongest node's intensity against the barrier-suppression intensity of the medium's Ip
    (``strong_field.ionization_rates.barrier_suppression_field``), and the cutoffs of the spectrum's fall-off,
    unconverged at a few stratified nodes. One function for every figure of a run."""
    out = _run_fields(out)
    if out is None:
        return []
    nodes, w = out.get("amplitude_nodes"), out.get("weights")
    if nodes is None or w is None or np.size(nodes) < 1:
        return []
    from ..mechanisms.validity import check, verdict_check
    E = np.abs(np.asarray(nodes, float)).ravel()
    checks: list[Check] = []
    inputs = out.get("inputs") if isinstance(out.get("inputs"), Mapping) else {}
    medium = inputs.get("medium") if isinstance(inputs.get("medium"), Mapping) else {}
    ip = (medium.get("params") or {}).get("Ip") if isinstance(medium, Mapping) else None
    # the strong-field approximation's gas jet only: a TDSE atom solves the electron's motion beyond barrier
    # suppression, and a solid or a plasma has no such limit
    sfa = str(medium.get("class", "")).endswith(".GasJet") if isinstance(medium, Mapping) else False
    if ip is not None and sfa:
        try:
            from ...strong_field.ionization_rates import barrier_suppression_field
            top = (float(E.max()) / float(barrier_suppression_field(float(ip)))) ** 2
            checks.append(check("top node I/I_BSI", top, (0.0, 1.0), "strong_field.ionization_rates"))
        except Exception:                                    # noqa: BLE001 - no barrier-suppression field for this Ip
            pass
    if E.size >= 2:                                      # an ensemble: its fall-off's cutoffs from a few nodes
        checks.append(verdict_check("the cutoffs of the fall-off", f"{E.size} nodes: not converged",
                                    "experiment.run_experiment", statuses={f"{E.size} nodes: not converged": "edge"}))
    return checks


def _from_status_dict(v: Mapping[str, Any], source: str) -> Validity:
    word = str(v.get("status", "unknown"))
    status = STATUS_OF_WORD.get(word, "unknown")
    notes = [str(n) for n in (v.get("notes") or ())]
    model = "; ".join(notes) or f"the average over the driver's phase-space law is {word}"
    check = Check(name="phase-space average", value=word, regime=None, status=status, source=source)  # type: ignore[arg-type]
    return _validity(model, [check], _WORD_OF_STATUS.get(word, word))


def _diagnostic_checks(r: Any, source: str, prefix: str = "") -> list[Check]:
    """A validity report's diagnostics as checks, each against its threshold (a yes/no diagnostic needs none)."""
    checks: list[Check] = []
    for name, d in dict(getattr(r, "diagnostics", {}) or {}).items():
        try:
            value, threshold, ok = d
        except (TypeError, ValueError):
            value, threshold, ok = d, None, None
        label = prefix + diagnostic_name(name)
        if threshold is not None and not isinstance(threshold, bool):
            label = f"{label} (against {_fmt(threshold)})"
        status = "unknown" if ok is None else ("inside" if bool(ok) else "outside")
        checks.append(Check(name=label, value=_plain(value), regime=None, status=status, source=source))  # type: ignore[arg-type]
    return checks


def answer_validity(answer: Any) -> Validity:
    """The validity of a question's answer (``questions.Answer``): the question's own diagnostics and the answer's
    verdict, the worse of the question's and the route's (``Answer.validity``), with the route's diagnostics and its
    statement (``Answer.route_validity``). The route's report alone left out the question's diagnostics and read "valid,
    with no diagnostics" beside an answer with four."""
    own = getattr(answer, "validity", None)
    route = getattr(answer, "route_validity", None)
    report = "ultrafastq.qo_core.types.ValidityReport"
    if own is None or not _named(own, report):
        return badge_of(route) if route is not None else badge_of({})
    if route is None or not _named(route, report):
        return _from_report(own, "questions.Answer.validity")
    checks = _diagnostic_checks(own, "questions.Answer.validity")
    # a route diagnostic the question's report already lists, with the same value, is listed once
    seen = {(c.name, repr(c.value)) for c in checks}
    for c in _diagnostic_checks(route, "questions.Answer.route_validity", "route: "):
        if (c.name.removeprefix("route: "), repr(c.value)) not in seen:
            checks.append(c)
    verdict = str(getattr(own, "verdict", "unassessed"))
    if verdict == "valid" and not checks:
        checks.append(Check(name="verdict", value="valid, with no diagnostics", regime=None, status="unknown",
                            source="questions.Answer.validity"))
        word = "no diagnostics"
    else:
        rv = str(getattr(route, "verdict", "unassessed"))
        checks.append(Check(name="verdict", value=verdict if rv == verdict else f"{verdict} (the route: {rv})",
                            regime=None, status=_report_status(verdict, checks),  # type: ignore[arg-type]
                            source="questions.Answer.validity"))
        word = verdict
    notes = [str(getattr(x, "note", "") or "") for x in (route, own)]
    # each clause once
    parts = [c.strip() for n in notes for c in n.split("; ") if c.strip()]
    model = "; ".join(c for c in dict.fromkeys(parts) if not any(c != o and (c in o or _restates(c, o))
                                                                  for o in parts)) \
        or f"the answer's validity: {verdict}"
    return _validity(model, checks, word, checks[-1].status if checks[-1].name == "verdict" else None)


_STOP = frozenset("the a an of and or for to in on at by its is are which with as that this".split())


def _words(clause: str) -> set[str]:
    import re
    return {w.strip(".,()") for w in re.findall(r"[\w.,()-]+", clause.lower())} - _STOP - {""}


def _restates(c: str, o: str) -> bool:
    """Whether clause ``c`` says what the longer clause ``o`` says: at least four of its words and three quarters of
    them in ``o``."""
    a, b = _words(c), _words(o)
    return len(a) >= 4 and len(b) > len(a) and len(a & b) >= 0.75 * len(a)


def _from_report(r: Any, source: str = "qo_core.ValidityReport") -> Validity:
    verdict = str(getattr(r, "verdict", "unassessed"))
    diagnostics = dict(getattr(r, "diagnostics", {}) or {})
    checks = _diagnostic_checks(r, source)
    if verdict == "valid" and not diagnostics:
        checks.append(Check(name="verdict", value="valid, with no diagnostics", regime=None, status="unknown",
                            source=source))
        word = "no diagnostics"
    else:
        checks.append(Check(name="verdict", value=verdict, regime=None,
                            status=_report_status(verdict, checks), source=source))  # type: ignore[arg-type]
        word = verdict
    note = str(getattr(r, "note", "") or "")
    return _validity(note or f"the route's validity: {verdict}", checks, word, checks[-1].status)


def _from_markov(r: Any) -> Validity:
    src = "open_systems.MarkovReport"
    if not bool(getattr(r, "checked", True)):
        c = Check(name="Born–Markov form", value="assumed, not checked", regime=None, status="edge", source=src)
        return _validity(str(r.note or "Markov form assumed"), [c], "assumed")
    from ..mechanisms.validity import check
    flat = float(getattr(r, "bandwidth_flatness", float("nan")))
    # the ratio is checked against its threshold; the flatness only when the bath model supplied it
    checks = [check("τ_bath/τ_system", float(r.ratio), (0.0, _markov_threshold(r)), src)]
    if math.isfinite(flat):
        checks.append(check("spectral flatness", flat, (0.0, _markov_threshold(r)), src))
        return _validity("the Born–Markov condition of the bath model", checks)
    # an unsupplied flatness is an assumption, not a passed check: the badge says so, as for a wholly assumed form
    checks.append(Check(name="spectral flatness", value="not supplied: a flat bath assumed", regime=None,
                        status="edge", source=src))
    model = "the Born–Markov condition of the bath model; its spectral flatness is not supplied: a flat bath assumed"
    worst = "outside" if checks[0].status == "outside" else "edge"
    return _validity(model, checks, None if worst == "outside" else "flat bath assumed", worst)


def _markov_threshold(r: Any) -> float:
    """The report's threshold, as its note states it (``threshold 0.1``), 0.1 by default."""
    import re
    m = re.search(r"threshold (\S+?)\)?(?:;|,|$)", str(getattr(r, "note", "") or ""))
    try:
        return float(m.group(1)) if m else 0.1
    except ValueError:
        return 0.1


def _from_mqed(r: Any) -> Validity:
    """The computed conditions as checks; what the caller states (a homogeneous slab, the far field) is named in the
    model, not checked."""
    from ..mechanisms.validity import check
    src = "open_systems.MQEDReport"
    tol = float(getattr(r, "tolerance", 1e-2))
    checks = [check("added-noise deviation from (1 − η)/2", float(r.deviation), (0.0, tol), src),
              check("dispersion of the loss 1 − η", float(getattr(r, "dispersion", 0.0)), (0.0, tol), src)]
    cond = dict(r.conditions)
    if "zero_temperature" in cond:
        checks.append(Check(name="thermal occupation n̄ below the tolerance", value=float(r.thermal_occupation),
                            regime=None, status="inside" if cond["zero_temperature"] else "outside", source=src))
    assumed = [str(k).replace("_", " ") for k, v in dict(getattr(r, "assumptions", {}) or {}).items() if v]
    failed = [str(k).replace("_", " ") for k, v in dict(getattr(r, "assumptions", {}) or {}).items() if not v]
    if failed:
        checks.append(Check(name="stated by the caller", value=", ".join(failed) + " does not hold", regime=None,
                            status="outside", source=src))
    model = "the macroscopic-QED loss channel against the phenomenological one" + (
        f"; assumed, not checked: {', '.join(assumed)}" if assumed else "")
    return _validity(model, checks)


def _from_compatibility(r: Any) -> Validity:
    src = "modes.compatible"
    reasons = "; ".join(str(x) for x in getattr(r, "reasons", ()) or ())
    if not bool(getattr(r, "checked", True)):
        c = Check(name="mode specs", value=reasons or "one side carries no spec", regime=None, status="unknown",
                  source=src)
        return _validity("allowed without a check: one side carries no mode spec", [c], "unchecked")
    if bool(r.compatible):
        c = Check(name="mode specs", value="compatible", regime=None, status="inside", source=src)
        return _validity("both sides carry mode specs, and they match", [c], "compatible")
    c = Check(name="mode specs", value=reasons or "incompatible", regime=None, status="outside", source=src)
    return _validity("both sides carry mode specs, and they differ", [c], "incompatible")


def _from_hybrid(d: Any) -> Validity:
    from ..mechanisms.validity import check
    top = max(float(d.field_top_population), 0.0)                 # a trace's round-off is no population
    checks = [check("top Fock population", top, (0.0, TRUNCATION_TOLERANCE),
                    "sources.protocol (the top Fock level of a truncated field holds at most 1e-6)")]
    conv = getattr(d, "step_convergence", None)
    if conv is not None:
        change, tol = float(getattr(conv, "change", float("nan"))), float(getattr(conv, "tolerance", 0.0))
        if math.isfinite(change) and tol > 0:
            checks.append(check(f"step convergence ({getattr(conv, 'knob', 'step')})", abs(change), (0.0, tol),
                                "hybrid.propagate_converged"))
        else:
            checks.append(Check(name="step convergence", value="converged" if conv.converged else "not converged",
                                regime=None, status="inside" if conv.converged else "outside",
                                source="hybrid.propagate_converged"))
    return _validity(f"a matter-field state on a truncated Fock space ({d.backend} backend)", checks)


def _from_certification(c: Any) -> Validity:
    conf = float(getattr(c, "confidence", 0.95))
    pct = f"{100 * conf:g} %"
    certified = bool(c.certified)
    floor = float(dict(getattr(c, "estimate", {}) or {}).get("p_value_floor", float("nan")))
    p = float(c.p_value)
    rel = "≤" if math.isfinite(floor) and p <= floor * (1.0 + 1e-9) else "="
    # the check printed as "p-value against α = 0.05 = 2.44e-4", the value once; a p-value at the null's floor is a
    # bound
    name = f"p-value against α = {_fmt(1.0 - conf)}" + (" (≤: at the null sample's floor)" if rel == "≤" else
                                                         " (0 in double precision: below 1e-300)" if p < 1e-300
                                                         else "")
    chk = Check(name=name, value=p, regime=None,
                status="inside" if certified else "outside", source=f"results.Certification ({c.test or 'the test'})")
    model = f"{c.test or 'a certification test'}: statistic {_fmt(float(c.statistic))}"
    return _validity(model, [chk], f"certified at {pct}" if certified else f"not certified at {pct}")


def _from_tomography(r: Any) -> Validity:
    """A detector reconstruction's report (``expdata``, read by name): identified by the data (the probe matrix's rank
    equal to the parameters per element), its condition number under the refusal at 10¹⁰, and its fidelity to a
    model when one was given."""
    from ..mechanisms.validity import check, verdict_check
    src = "expdata.detector_tomography.TomographyReport"
    checks = [verdict_check("identified by the data (rank)", "valid" if r.identified else "invalid", f"{src}.identified"),
              check("log10 condition number", float(math.log10(max(float(r.condition_number), 1.0))), (0.0, 10.0),
                    f"{src}.condition_number")]
    if r.fidelity_to_model is not None:
        checks.append(check("1 − fidelity to the model", 1.0 - float(r.fidelity_to_model), (0.0, 0.05),
                            f"{src}.fidelity_to_model"))
    st = worst_status(c.status for c in checks)
    word = "identified" if r.identified else "not identified"
    return Validity(model=f"a phase-insensitive POVM from coherent probes: {r.note}", checks=tuple(checks), status=st,
                    word=word)


def _from_mode_spectrum(r: Any) -> Validity:
    """A source's mode spectrum (``results.ModeSpectrum``): the solver's own diagnostic, the Bogoliubov residual max|UU†
    − VV† − 1| of its transfer matrix, as ``schmidt_modes`` checks it."""
    from ..mechanisms.validity import deviation_check
    chk = deviation_check("Bogoliubov residual max|UU† − VV† − 1|", float(r.bogoliubov_residual), 0.0, 1e-8,
                          "results.ModeSpectrum.bogoliubov_residual")
    return Validity(model="frequency-domain Bogoliubov transfer along the crystal (no transverse structure, no loss)",
                    checks=(chk,), status=chk.status, word=None)


def statement_of(obj: Any) -> Optional[tuple[str, Any]]:
    """Where an object's validity statement is: ``("own", obj)`` for a statement of its own, ``("field", report)``
    for a route result's report, ``("extra", statement)`` for a typed result's ``extra["validity"]`` or a dict's
    ``validity``; ``None`` when it states none."""
    if _named(obj, "ultrafastq.qo_core.types.ValidityReport", "ultrafastq.open_systems.generators.MarkovReport",
              "ultrafastq.open_systems.macroscopic.MQEDReport", "ultrafastq.modes.spec.CompatibilityReport",
              "ultrafastq.hybrid.state.HybridDiagnostics", "ultrafastq.results.Certification",
              "ultrafastq.expdata.detector_tomography.TomographyReport", "ultrafastq.results.ModeSpectrum"):
        return ("own", obj)
    if _named(obj, "ultrafastq.qo_core.types.RouteResult"):
        rep = getattr(obj, "validity", None)
        return ("field", rep) if rep is not None else None
    if isinstance(obj, Mapping):
        v = obj.get("validity")
    else:
        v = getattr(obj, "validity", None) if _named(obj, "ultrafastq.results.Result") else None
    if v is None:
        return None
    return ("extra", v)


def badge_of(obj: Any) -> Validity:
    """The validity badge of an object: its own statement, its ``extra["validity"]`` (a dict's ``validity``), or
    "no validity statement" (unknown). The badge prints the statement's own words, and never shows ✓ without a
    check."""
    found = statement_of(obj)
    if found is None:
        return Validity(model="the producer states no validity for this result", checks=(), status="unknown",
                        word="no validity statement")
    where, st = found
    if _named(st, "ultrafastq.qo_core.types.ValidityReport"):
        return _from_report(st, "qo_core.RouteResult.validity" if where == "field" else "qo_core.ValidityReport")
    if _named(st, "ultrafastq.open_systems.generators.MarkovReport"):
        return _from_markov(st)
    if _named(st, "ultrafastq.open_systems.macroscopic.MQEDReport"):
        return _from_mqed(st)
    if _named(st, "ultrafastq.modes.spec.CompatibilityReport"):
        return _from_compatibility(st)
    if _named(st, "ultrafastq.hybrid.state.HybridDiagnostics"):
        return _from_hybrid(st)
    if _named(st, "ultrafastq.results.Certification"):
        return _from_certification(st)
    if _named(st, "ultrafastq.expdata.detector_tomography.TomographyReport"):
        return _from_tomography(st)
    if _named(st, "ultrafastq.results.ModeSpectrum"):
        return _from_mode_spectrum(st)
    if isinstance(st, Mapping) and "status" in st:
        src = "experiment.run_experiment (ensembles.ordering.average_validity)"
        v = _from_status_dict(st, src)
        extra = run_limits(obj)
        if extra:                                         # a run: its nodes' own limits beside the statement
            checks = list(v.checks) + extra
            status = worst_status(c.status for c in checks)
            n = int(np.size((_run_fields(obj) or {}).get("amplitude_nodes")))
            v = Validity(model=v.model + (f"; the {n} stratified nodes' own limits" if n > 1 else
                                          "; the drive's intensity against barrier suppression"),
                         checks=tuple(checks), status=status,
                         word=v.word if status == v.status else None)
        return v
    return Validity(model=f"the producer's statement is not one the visual layer reads: {str(st)[:80]}", checks=(),
                    status="unknown", word="validity unknown")
