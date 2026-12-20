# SPDX-License-Identifier: MIT
"""The question layer: registered physics questions answered on scenarios.

A :class:`Question` is a registered capability:
* a name and its direction (a key of :data:`DIRECTIONS`);
* typed inputs beyond the scenario (:class:`ultrafastq.scenario.Param` schemas);
* the scenario requirements, as named predicates;
* the electron or material models it accepts (``"atom/sfa"``, …) and the routes it can run;
* the validation records that back it;
* an ``answer`` function, a route chooser and, optionally, a certifier.

:func:`ask` runs one question on one :class:`ultrafastq.scenario.Scenario`:
1. validate the inputs against their schema;
2. check the scenario requirements and the model;
3. choose the route (``"auto"`` asks the question's chooser, which reads the scenario: its driver's statistics, its
   medium's geometry; a question without a chooser takes its first registered route), and refuse a driver the route
   does not take. The model hierarchy (``ultrafastq.hierarchy``) is not consulted;
4. run;
5. optionally certify the numerical parameters;
6. return an :class:`Answer`.

An :class:`Answer` carries:
* the value with its units;
* the uncertainty as a :class:`ultrafastq.uq.Budget`: statistical, numerical and detector contributions are combined,
  model and definition ones are kept as ranges;
* a :class:`ultrafastq.qo_core.ValidityReport`;
* the route and the model, and the route's own validity report;
* the provenance: library version, scenario fingerprint, inputs, route choice and time;
* the evidence of the capability: its validation records and their checks by evidence class, counted from the check
  metadata of the validation suite, with no suite run;
* question-specific extras.

**Routes**. Every route of a question is registered as a :class:`QuestionRoute`: the driver kinds it runs on (a scenario
with another driver is refused before anything runs), how the driver's quantum state enters it (an average of a
classical response over the driver's phase-space law, a mixture of Gaussian components, closed-form moments, the mean
field only), and the conditions of its validity, evaluated on every answer from the scenario, the inputs and the
answer's parts. The operator ordering of a phase-space average is judged by ``ensembles.ordering.average_validity`` and,
where the photon number of the pulse is stated, by the ordering-error law k^2 g^(k-1) / (g^(k) nbar) of ``theory.laws``
(tested by ``scaling_laws/ordering_error_against_the_exact_husimi_average``). The answer carries the result as
``route_validity``, and its verdict is the worse of the question's and the route's. ``ask(..., route_report=True)`` adds
the computed report of ``qhhg.routes.route_report`` (the Wigner and Husimi expansions at first order, with their
truncation ratios) for an atom in the SFA driven by a single-colour driver.

:func:`list_questions` is the catalogue with that evidence; :func:`catalogue_markdown` renders it as a table for the
documentation and the software paper.
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ..qo_core import ValidityReport
from ..scenario import _REQUIRED, Param, Scenario
from ..uq import Budget

__all__ = ["Question", "Answer", "Requirement", "QuestionNotApplicable", "register_question", "get_question", "explain",
           "list_questions", "evidence_of", "ask", "catalogue_markdown", "DIRECTIONS", "register_prediction", "prediction_counts",
           "QuestionRoute", "register_question_route", "get_question_route", "list_question_routes", "route_validity",
           "intensity_law_modes"]

DIRECTIONS = {"clamp": "the depletion clamp of the ensemble cutoff", "harmonic_state": "quantum state of the harmonics",
              "driver_back_action": "back-action on the driver", "photoelectrons": "photoelectrons with quantum light",
              "solids": "solids and topology", "molecules": "molecules and chirality",
              "collective": "collective and macroscopic quantum effects",
              "metrology": "attosecond metrology with quantum light"}
EVIDENCE_CLASSES = ("CF", "IC", "XR", "MP", "RD", "MI", "AR")


class QuestionNotApplicable(ValueError):
    """The scenario does not meet a question's requirements (the message lists the unmet ones)."""


@dataclass(frozen=True)
class Requirement:
    """A named predicate on the scenario, with the reason shown when it fails."""
    name: str
    test: Callable[[Scenario], bool]
    reason: str


@dataclass(frozen=True)
class Question:
    name: str
    direction: str
    summary: str
    answer: Callable                     # (scenario, inputs, route, model) -> dict of answer parts (see ask)
    inputs: Mapping[str, Param] = field(default_factory=dict)
    requires: tuple = ()                 # Requirement objects
    models: tuple = ()                   # allowed target keys "kind/model"
    routes: tuple = ()                   # allowed route names
    choose_route: Optional[Callable] = None   # (scenario, inputs, model) -> (route, reason)
    certify: Optional[Callable] = None   # (scenario, inputs, route, model, parts) -> (certificates, contributions)
    evidence: tuple = ()                 # validation record keys
    output: str = ""                     # what the value is (catalogue text)
    units: str = ""
    observes: str = ""                   # what the value is measured on, when not the target's light: "electron"
    #                                      (photoelectrons, emitted electrons), "driver" (the driving field itself)

    def __post_init__(self):
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {sorted(DIRECTIONS)}")
        if not self.routes:
            raise ValueError("a question needs at least one route")


@dataclass(frozen=True)
class Answer:
    """The answer to a question on a scenario (see the module docstring)."""
    question: str
    value: Any
    units: str
    uncertainty: Budget
    validity: ValidityReport
    route: str
    model: str
    scenario_fingerprint: str
    provenance: Mapping
    evidence: Mapping
    certificates: tuple = ()
    extra: Mapping = field(default_factory=dict)
    route_validity: Optional[ValidityReport] = None

    @property
    def output(self) -> str:
        """What the value is: its question's catalogue text (``Question.output``), "" for a question not registered."""
        q = _QUESTIONS.get(self.question)
        return str(q.output) if q is not None else ""

    @property
    def observes(self) -> str:
        """What the value is measured on, when not the target's emitted light (``Question.observes``: "electron" for the
        photoelectron and electron-counting questions, "driver" for the conditional driver)."""
        q = _QUESTIONS.get(self.question)
        return str(q.observes) if q is not None else ""

    @property
    def interval(self) -> tuple:
        """(value − low, value + high) of the combined statistical, numerical and detector contributions (scalar
        values)."""
        lo, hi = self.uncertainty.total("quadrature")
        v = float(self.value)
        return (v - lo, v + hi)

    def summary(self) -> str:
        try:
            lo, hi = self.uncertainty.total("quadrature")
            core = f"{float(self.value):.4g} (−{lo:.2g}/+{hi:.2g}) {self.units}"
        except (TypeError, ValueError):
            core = f"{self.value!r} {self.units}"
        ranges = "; ".join(f"{k} −{a:.2g}/+{b:.2g}" for k, (a, b) in self.uncertainty.ranges().items())
        rv = f" (route validity {self.route_validity.verdict})" if self.route_validity is not None else ""
        return (f"{self.question}: {core}" + (f" [ranges: {ranges}]" if ranges else "") + f"; validity {self.validity.verdict}; "
                f"route {self.route}{rv}; model {self.model}")

    def to_dict(self) -> dict:
        def j(x):
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, (np.floating, np.integer)):
                return x.item()
            if isinstance(x, Mapping):
                return {str(k): j(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [j(v) for v in x]
            return x
        return {"question": self.question, "value": j(self.value), "units": self.units, "uncertainty": self.uncertainty.to_dict(),
                "validity": self.validity.to_dict(), "route": self.route, "model": self.model,
                "scenario_fingerprint": self.scenario_fingerprint, "provenance": j(self.provenance), "evidence": j(self.evidence),
                "certificates": [c.to_dict() for c in self.certificates], "extra": j(self.extra),
                "route_validity": None if self.route_validity is None else j(self.route_validity.to_dict())}


_QUESTIONS: dict = {}


def register_question(q: Question, *, replace: bool = False) -> Question:
    if q.name in _QUESTIONS and not replace:
        raise ValueError(f"question {q.name!r} is already registered")
    _QUESTIONS[q.name] = q
    return q


def get_question(name: str) -> Question:
    try:
        return _QUESTIONS[name]
    except KeyError:
        raise ValueError(f"unknown question {name!r}; registered: {sorted(_QUESTIONS)}") from None


# ------------------------------------------------------------------------------------------- routes
_AVERAGES = ("phase-space", "mixture", "moments", "mean-field", "none")
_RANK = {"valid": 0, "exact": 0, "unassessed": 0, "marginal": 1, "invalid": 2, "not applicable": 2}


@dataclass(frozen=True)
class QuestionRoute:
    """A route of the question layer (see the module docstring).

    ``drivers``: the driver kinds it runs on (empty: any). ``average``: how the driver's quantum state enters it:
    ``"phase-space"`` (a positive-weight average of a classical response over the driver's law; operator ordering by
    ``ensembles.ordering.average_validity`` for ``observable``), ``"mixture"`` (Gaussian components with local
    corrections), ``"moments"`` (closed-form moments of a quantum mode), ``"mean-field"`` (the mean field only: the
    driver's fluctuations are not averaged), ``"none"`` (no driver state). ``photon_order``: (scenario, inputs, parts)
    -> the photon order k of the observable, or an upper bound on it, for the ordering error. ``conditions``: tuples
    (name, fn, severity), fn(scenario, inputs, parts) -> (value, threshold, passed), or None where the condition does not
    apply; a failed condition makes the route's verdict ``severity`` ("marginal" or "invalid"). ``assumptions``: what
    the route takes as given without testing it (in the report's note). ``engine_route``: the ``qhhg.routes`` route it
    corresponds to, if any; ``checks``: the suite checks that test the route (record/check)."""
    name: str
    description: str
    drivers: tuple = ()
    average: str = "phase-space"
    observable: str = "incoherent"
    photon_order: Optional[Callable] = None
    conditions: tuple = ()
    assumptions: tuple = ()
    engine_route: str = ""
    checks: tuple = ()

    def __post_init__(self):
        if self.average not in _AVERAGES:
            raise ValueError(f"average must be one of {_AVERAGES}")
        for c in self.conditions:
            if len(c) != 3 or not callable(c[1]) or c[2] not in ("marginal", "invalid"):
                raise ValueError("a condition is (name, fn, 'marginal' or 'invalid')")


_QROUTES: dict = {}


def register_question_route(r: QuestionRoute, *, replace: bool = False) -> QuestionRoute:
    if r.name in _QROUTES and not replace:
        raise ValueError(f"question route {r.name!r} is already registered")
    _QROUTES[r.name] = r
    return r


def get_question_route(name: str) -> QuestionRoute:
    try:
        return _QROUTES[name]
    except KeyError:
        raise ValueError(f"no question route {name!r}; registered: {sorted(_QROUTES)}") from None


def list_question_routes() -> list:
    return sorted(_QROUTES)


def _statistics_kind(sc: Scenario) -> str:
    """The statistics of the driver as ``ensembles.ordering.average_validity`` reads them: one arm of a twin beam is
    thermal light."""
    d = sc.driver
    if d.kind in ("bsv", "two_colour") and d.param("statistics") == "twin_beam" and \
            (d.kind == "bsv" or d.param("base") == "bsv"):
        return "thermal (one arm of a twin beam)"
    if d.kind == "two_colour":
        return d.param("base")
    if d.kind == "bicircular":
        return "classical" if d.param("quantum_frequency") is None else ("coherent" if d.param("quantum_state") == "coherent" else "bsv")
    return d.kind


def intensity_law_modes(sc: Scenario) -> float:
    """The mode number M of the degenerate-BSV Gamma law (shape M/2) that is the intensity law of the scenario's driver:
    M for M-mode degenerate BSV, 2M for one arm of an M-mode twin beam (M thermal modes, shape M), 2 for thermal light,
    ``inf`` for a coherent driver (no fluctuations); for a two-colour driver, its first colour's. Other drivers raise
    :class:`QuestionNotApplicable`."""
    d = sc.driver
    kind = d.param("base") if d.kind == "two_colour" else d.kind
    if kind == "bsv":
        M = int(d.param("n_modes"))
        return float(M if d.param("statistics") == "degenerate" else 2 * M)
    if kind == "thermal":
        return 2.0
    if kind == "coherent":
        return math.inf
    raise QuestionNotApplicable(f"the driver {d.kind!r} has no Gamma intensity law (BSV, thermal or coherent drivers)")


def _ordering_state(sc: Scenario) -> str:
    k = _statistics_kind(sc)
    return "coherent" if k == "coherent" else ("thermal" if k == "thermal" else "bsv")


def route_validity(name: str, scenario: Scenario, inputs: Mapping, parts: Mapping, *, tolerance: float = 0.01) -> ValidityReport:
    """The validity report of a registered route on one answer (see :class:`QuestionRoute`).

    A route that does not apply to the scenario has the verdict ``"not applicable"``, with the reasons: a scenario that
    leaves values unstated (a preset template, which :func:`ask` refuses) or a driver the route does not run on. Whether
    a question applies (its requirements and models) is :func:`ask`'s to check: a question's validity reaches a figure
    as an :class:`Answer`."""
    r = get_question_route(name)
    reasons = []
    missing = scenario.unstated()
    if missing:
        reasons.append(f"the scenario leaves {list(missing)} unstated")
    if r.drivers and scenario.driver.kind not in r.drivers:
        reasons.append(f"the route runs on the drivers {list(r.drivers)}, not {scenario.driver.kind!r}")
    if reasons:
        return ValidityReport({"applies": (False, True, False)}, "not applicable", "; ".join(reasons))
    diags: dict = {}
    notes: list = []
    worst = "valid"

    def worse(v):
        nonlocal worst
        if _RANK.get(v, 1) > _RANK.get(worst, 1):
            worst = v
    if r.average == "phase-space":
        from ..ensembles.ordering import average_validity
        depletion = dict(scenario.target.params).get("depletion") if scenario.target.kind == "atom" else None
        av = average_validity(_statistics_kind(scenario), depletion=depletion, observable=r.observable)
        ok = av["status"] in ("exact", "bright-limit")
        diags["operator ordering"] = (av["status"], "exact or bright-limit", ok)
        if not ok:
            worse("invalid" if av["status"] == "outside" else "marginal")
        notes.extend(av["notes"])
        if av["status"] == "bright-limit":
            nbar = scenario.condition("photons_per_pulse")
            if nbar is None:
                notes.append("bright limit taken: the pulse's photon number is not stated (conditions['photons_per_pulse'])")
            elif r.photon_order is not None:
                try:
                    k = max(1, int(math.ceil(float(r.photon_order(scenario, inputs, parts)))))
                    from ..theory.laws import get_law
                    err = float(get_law("ordering_error").evaluate(k=k, nbar=float(nbar), state=_ordering_state(scenario)))
                    diags["ordering error k^2 g(k-1)/(g(k) nbar)"] = (err, tolerance, err <= tolerance)
                    if err > tolerance:
                        worse("marginal")
                except Exception as e:                       # a condition never breaks the answer
                    notes.append(f"ordering error not assessed ({type(e).__name__}: {e})")
    elif r.average == "mean-field" and _statistics_kind(scenario) not in ("coherent", "classical"):
        notes.append("the route takes the driver's mean field: the shot-to-shot fluctuations of this driver are not averaged")
    for cname, fn, severity in r.conditions:
        try:
            res = fn(scenario, inputs, parts)
        except Exception as e:
            notes.append(f"{cname}: not assessed ({type(e).__name__}: {e})")
            continue
        if res is None:
            continue
        value, threshold, passed = res
        diags[cname] = (value, threshold, bool(passed))
        if not passed:
            worse(severity)
    notes.extend(r.assumptions)
    return ValidityReport(diags, worst, "; ".join(dict.fromkeys(n for n in notes if n)))


def _computed_route_report(scenario: Scenario, parts: Mapping, *, n: int = 32, tol: float = 0.1) -> tuple:
    """``qhhg.routes.route_report`` on the scenario: the SFA response of its atom at three plateau orders below the
    mean field's cutoff and its driver's phase-space state at the stated photon number (1e12 if none is stated):
    diagnostics and the report's summary."""
    from ..qhhg.routes import route_report
    from ..qo_core.adapters import SFAResponse
    if f"{scenario.target.kind}/{scenario.target.model}" != "atom/sfa" or scenario.driver.kind in ("two_colour", "bicircular"):
        raise QuestionNotApplicable("the computed route report runs an atom in the SFA under a single-colour driver")
    d = scenario.driver
    built = scenario.build()
    nc = (scenario.target.ionization_potential + 3.17 * d.ponderomotive_au) / d.omega_au
    top = max(13, int(nc) - (1 - int(nc) % 2))
    orders = sorted({max(11, top - 4), max(11, top - 2), top})
    model = SFAResponse(scenario.target.ionization_potential, d.omega_au, rate_model=scenario.target.param("rate_model"),
                        depletion=scenario.target.param("depletion"), n_cycles=d.n_cycles, pts_per_cycle=120, orders=orders)
    nbar = float(scenario.condition("photons_per_pulse") or 1e12)
    state = built.driver.phase_space(built.E0_au, d.omega_au, n_cycles=d.n_cycles, nbar=nbar)
    depl = (parts.get("extra") or {}).get("depletion_fraction")
    rep = route_report(model, state, "harmonic_intensities", n=int(n), rng=np.random.default_rng(0), tol=tol,
                       depletion_fraction=None if depl is None else float(depl))
    rel = float(np.max(rep["first_correction_relative"]))
    diags = {"route report: first normal-order correction / classical average": (rel, tol, rel <= tol)}
    for k, rr in rep["routes"].items():
        diags[f"route report: {k} truncation ratio"] = tuple(rr.validity.diagnostics["truncation_ratio"])
    summary = {"orders": orders, "nbar": nbar, "recommended": rep["recommended"], "first_correction_relative": rel,
               "fixed_driver": rep.get("fixed_driver")}
    return diags, summary


def _check_meta() -> dict:
    from ..benchmarks import validation as V
    V._load_survey_records()
    return V._CHECK_META


_CHECK_CLASSES: Optional[dict] = None


def _check_classes() -> dict:
    """The generated classification of every check of the suite (benchmarks/data/check_classes.json), keyed
    (record, check); empty when the file is absent."""
    global _CHECK_CLASSES
    if _CHECK_CLASSES is None:
        import json

        from ..benchmarks.evidence_gates import CHECK_CLASSES_PATH
        try:
            raw = json.loads(CHECK_CLASSES_PATH.read_text())
        except (OSError, ValueError):
            raw = {}
        _CHECK_CLASSES = {tuple(k.split("/", 1)): v for k, v in raw.items()}
    return _CHECK_CLASSES


def evidence_of(question: "Question | str") -> dict:
    """The validation records of a question and their checks by evidence class, from the generated classification of
    the suite's checks (``benchmarks/data/check_classes.json``), completed by the static check metadata; a record with
    no classified check counts as ``unclassified``. The generated classification holds the checks that classify
    themselves at run time, which the static metadata misses."""
    from ..benchmarks import validation as V
    from ..benchmarks.dashboard import evidence_class
    q = get_question(question) if isinstance(question, str) else question
    meta = {**_check_meta(), **_check_classes()}
    known = set(V._VALIDATORS)
    by_record, totals = {}, {c: 0 for c in EVIDENCE_CLASSES}
    totals["unclassified"] = 0
    for rec in q.evidence:
        if rec not in known:
            raise ValueError(f"question {q.name!r} cites an unknown validation record {rec!r}")
        counts = {c: 0 for c in EVIDENCE_CLASSES}
        checks = [k for k in meta if k[0] == rec]
        for k in checks:
            m = meta[k]
            cls = evidence_class(SimpleNamespace(kind=m.get("kind"), parameter_source=m.get("parameter_source", "")))
            counts[cls] = counts.get(cls, 0) + 1
        if not checks:
            counts["unclassified"] = 1
        by_record[rec] = counts
        for c, n in counts.items():
            totals[c] = totals.get(c, 0) + n
    return {"records": list(q.evidence), "by_record": by_record, "by_class": totals}


def _target_key(sc: Scenario) -> str:
    return f"{sc.target.kind}/{sc.target.model}"


def ask(name: str, scenario: Scenario, *, route: str = "auto", certify: bool = False, route_report=False, **inputs) -> Answer:
    """Answer a registered question on a scenario (see the module docstring); ``route_report=True`` (or the number of
    samples, 32 by default) adds the computed report of ``qhhg.routes.route_report`` to the route's validity (an atom in
    the SFA, a single-colour driver).

    An input whose default is ``None`` is not coerced. When the question declares it neither ``optional`` nor
    ``unstated`` (it cannot do without it), ``ask`` refuses after the scenario's applicability checks with a
    ``ValueError`` that names it as required."""
    import ultrafastq
    q = get_question(name)
    if not isinstance(scenario, Scenario):
        raise TypeError("scenario must be an ultrafastq.scenario.Scenario")
    unknown = sorted(set(inputs) - set(q.inputs))
    if unknown:
        raise ValueError(f"question {name!r} has no input(s) {unknown}; inputs: {sorted(q.inputs)}")
    vals = {}
    for k, p in q.inputs.items():
        if k in inputs:
            vals[k] = p.coerce(k, inputs[k])
        elif p.default is _REQUIRED:
            raise ValueError(f"question {name!r} needs input {k!r}")
        elif p.default is None:
            vals[k] = None                 # a None default is not coerced; a needed one is named below
        else:
            vals[k] = p.coerce(k, p.default)
    model = _target_key(scenario)
    missing = scenario.unstated()
    if missing:
        raise QuestionNotApplicable(f"{name!r} needs a complete scenario; this one (a preset template) leaves {missing} unstated: "
                                    "set them with Scenario.with_()")
    failed = [f"{r.name}: {r.reason}" for r in q.requires if not r.test(scenario)]
    if q.models and model not in q.models:
        failed.append(f"model: {name!r} runs on {list(q.models)}, not {model!r}")
    if failed:
        raise QuestionNotApplicable(f"{name!r} does not apply to this scenario: " + "; ".join(failed))
    needed = [k for k, p in q.inputs.items() if vals[k] is None and p.default is None and not (p.optional or p.unstated)]
    if needed:                             # inputs whose default is None and that the question cannot do without
        raise ValueError(f"question {name!r} needs the input(s) {needed}: required, with no default ("
                         + "; ".join(f"{k}: {q.inputs[k].doc}" if q.inputs[k].doc else k for k in needed) + ")")
    if route == "auto":
        if q.choose_route is None:
            chosen, reason = q.routes[0], "the question's only or first route"
        else:
            chosen, reason = q.choose_route(scenario, vals, model)
    else:
        chosen, reason = route, "requested"
    if chosen not in q.routes:
        raise ValueError(f"route {chosen!r} is not available for {name!r}; routes: {list(q.routes)}")
    qr = _QROUTES.get(chosen)
    if qr is not None and qr.drivers and scenario.driver.kind not in qr.drivers:
        raise QuestionNotApplicable(f"route {chosen!r} of {name!r} runs on the drivers {list(qr.drivers)}, not {scenario.driver.kind!r}")
    parts = q.answer(scenario, vals, chosen, model)
    contributions = tuple(parts.get("contributions", ()))
    certificates: tuple = ()
    if certify:
        if q.certify is None:
            raise ValueError(f"question {name!r} has no certification")
        certificates, more = q.certify(scenario, vals, chosen, model, parts)
        contributions = contributions + tuple(more)
    budget = Budget(contributions)
    diags = dict(parts.get("diagnostics", {}))
    if certify:
        diags["certified"] = (bool(all(c.converged for c in certificates)), True, bool(all(c.converged for c in certificates)))
    passed = all(bool(v[2]) for v in diags.values())
    verdict = parts.get("verdict") or ("valid" if passed else "marginal")
    if qr is not None:
        rv = route_validity(chosen, scenario, vals, parts)
    else:
        rv = ValidityReport({}, "unassessed", f"no conditions are registered for route {chosen!r}")
    rr_summary = None
    if route_report:
        n_rr = 32 if route_report is True else int(route_report)
        exact = dict(rv.diagnostics).get("operator ordering", (None,))[0] == "exact"
        rr_diags, rr_summary = _computed_route_report(scenario, parts, n=n_rr)
        if exact:                      # a positive P function: the route's average is exact; the report sizes the expansions'
            rr_diags = {k: (v[0], v[1], True) for k, v in rr_diags.items()}
        rd = {**dict(rv.diagnostics), **rr_diags}
        rverdict = rv.verdict if all(bool(v[2]) for v in rr_diags.values()) else ("marginal" if _RANK.get(rv.verdict, 1) < 1 else rv.verdict)
        extra_note = (f"route report recommends {rr_summary['recommended']}"
                      + ("; the route's average is exact for this driver, so the report sizes the ordering corrections of the "
                         "expansion routes only" if exact else ""))
        rv = ValidityReport(rd, rverdict, "; ".join(x for x in (rv.note, extra_note) if x))
    if _RANK.get(rv.verdict, 1) > _RANK.get(verdict, 1):
        verdict = rv.verdict
    validity = ValidityReport(diags, verdict, parts.get("validity_note", ""))
    from ..citation import note  # the question and the records of its evidence (ultrafastq.cite)
    note("question", name, records=q.evidence)
    prov = {"library": ultrafastq.__version__, "question": name, "scenario": scenario.fingerprint(), "scenario_label": scenario.label,
            "inputs": vals, "route": chosen, "route_reason": reason, "model": model,
            "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), **dict(parts.get("provenance", {}))}
    if rr_summary is not None:
        prov["route_report"] = rr_summary
    return Answer(name, parts["value"], q.units, budget, validity, chosen, model, scenario.fingerprint(), prov, evidence_of(q),
                  certificates, dict(parts.get("extra", {})), rv)


def explain(name: str, scenario: Scenario, *, route: str = "auto", theme: Optional[str] = None, **inputs) -> Any:
    """The answer to a question drawn as an explanation: :func:`ask` answers it on the scenario, then
    :func:`ultrafastq.viz.explain` draws the scenario's setup and mechanism with the Answer as the observable, its value
    and interval and its route's validity as the badge (only an Answer carries a question's validity: the route applies,
    as :func:`ask` checks). Raises what :func:`ask` raises (``QuestionNotApplicable`` names why the question does not
    apply). Returns the figure; ``fig.viz_scene.observable`` is the Answer's scene."""
    from .. import viz
    answer = ask(name, scenario, route=route, **inputs)
    return viz.explain(scenario, answer=answer, theme=theme)


def list_questions(direction: Optional[str] = None, *, with_evidence: bool = True) -> list:
    """The catalogue: one row per registered question, with its evidence by class."""
    rows = []
    for q in sorted(_QUESTIONS.values(), key=lambda q: (q.direction, q.name)):
        if direction is not None and q.direction != direction:
            continue
        row = {"name": q.name, "direction": q.direction, "summary": q.summary, "inputs": sorted(q.inputs), "output": q.output,
               "units": q.units, "models": list(q.models), "routes": list(q.routes), "records": list(q.evidence),
               "certifiable": q.certify is not None,
               "drivers": sorted({k for r in q.routes for k in (_QROUTES[r].drivers if r in _QROUTES else ())})}
        if with_evidence:
            row["evidence"] = evidence_of(q)["by_class"]
            row["predictions"] = prediction_counts(q.name)
        rows.append(row)
    return rows


def prediction_counts(question: str) -> dict:
    """Predictions in the project registry for a question: registered, scored, and scored consistent (also within the
    systematic ranges)."""
    from ..benchmarks.predictions import project_registry
    es = [e for e in project_registry().entries() if e["registration"].get("question") == question]
    scored = [e for e in es if e["scores"]]
    ok = [e for e in scored if e["scores"][-1]["outcome"] != "inconsistent"]
    return {"registered": len(es), "scored": len(scored), "consistent": len(ok)}


def register_prediction(answer: Answer, scenario: Scenario, *, target_experiment: str, deadline: Optional[str] = None,
                        notes: str = "", quantity: str = "", registry=None, scoring=None, uncertified_reason: str = "") -> dict:
    """Register an answer of :func:`ask` as a prediction (:func:`ultrafastq.benchmarks.predictions.register_prediction`):
    the scenario must be the one the answer was computed on."""
    from ..benchmarks.predictions import register_prediction as _reg
    return _reg(answer.question, scenario, answer=answer, target_experiment=target_experiment, deadline=deadline, notes=notes,
                quantity=quantity, registry=registry, scoring=scoring, uncertified_reason=uncertified_reason)


def catalogue_markdown(direction: Optional[str] = None) -> str:
    """The catalogue as a Markdown table (question, direction, output, models, routes, evidence by class)."""
    head = "| Question | Direction | Output | Models | Routes | Evidence |\n|---|---|---|---|---|---|\n"
    lines = []
    for r in list_questions(direction):
        ev = ", ".join(f"{c} {n}" for c, n in r["evidence"].items() if n)
        lines.append(f"| `{r['name']}` | {r['direction']} | {r['output']} | {', '.join(r['models'])} | {', '.join(r['routes'])} | {ev or '—'} |")
    return head + "\n".join(lines) + ("\n" if lines else "")


def finite(x: float) -> bool:
    return isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def requirement(name: str, test: Callable[[Scenario], bool], reason: str) -> Requirement:
    return Requirement(name, test, reason)


def first_route(routes: Sequence[str]) -> Callable:
    return lambda sc, vals, model: (routes[0], "default")
