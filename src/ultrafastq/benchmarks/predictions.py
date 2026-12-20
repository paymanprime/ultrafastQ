# SPDX-License-Identifier: MIT
"""Registered predictions.

A prediction is registered **before** the measurement or computation that tests it, and scored when that result
exists. Registered predictions do not change; the record of each scoring is added beside them.

**Entries.** One JSON file per prediction, named by its id, in a registry directory:
* the project's registry, shipped with the library (``benchmarks/data/predictions``);
* or any directory a user gives (:class:`PredictionRegistry`).

An entry holds:
* the registration block:
  - the question;
  - the scenario and its fingerprint;
  - the value and units;
  - the uncertainty budget (a ``uq.Budget``) or a stated tolerance;
  - the validity verdict, route and model of the answer;
  - the library version and the UTC time;
  - the target experiment and a deadline;
  - for a prediction registered after the fact, the ``retroactive`` block: when and where it was made, and why it
    is registered now;
* the list of scores.

The id is the SHA-256 (first 16 hex digits) of the canonical JSON of the registration block, so
:meth:`PredictionRegistry.verify` detects any change to a registered prediction.

**Scoring** (:func:`score`) compares a :class:`Measurement` (value, one-sigma statistical uncertainty, definition or
systematic range, kind) with the prediction:
* **The prediction's sides:** its statistical, numerical and detector contributions combine in quadrature
  (σ_low, σ_high); its model and definition ranges, plus any stated tolerance, add linearly (R_low, R_high).
* **The pull:** with d = m − p, z = d / s, where s combines the facing sides. For d ≥ 0, s = hypot(σ_high of the
  prediction, the lower statistical error of the measurement); for d < 0, s = hypot(σ_low, the upper error of the
  measurement).
* **The outcome:**
  - ``consistent``: |z| ≤ k (k = 2 by default);
  - ``consistent within the systematic ranges``: otherwise, if |d| ≤ R (the prediction's range on that side) + the
    measurement's range on the facing side + k s;
  - ``inconsistent``: otherwise.
* **No uncertainty anywhere:** with no statistical uncertainty and no ranges on either side, a prediction is
  consistent only if exactly met.

**Evidence class of a score:**
* **RD** for a measurement of an experiment;
* **IC** for a simulation by an independent code;
* **MI** for a simulation by this library.

Only experiments make reproduced-data evidence. The validation record ``predictions`` turns every score in the
project registry into a check of that class. A prediction scored ``inconsistent`` is a recorded scientific outcome,
not a software failure: the suite reports it among its limits of validity (``benchmarks.limits``).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

__all__ = ["Measurement", "stated_tolerance", "score", "PredictionRegistry", "project_registry", "register_prediction",
           "score_prediction", "PROJECT_REGISTRY_DIR", "SCHEMA", "DEFAULT_SCORING", "validate_scoring", "withdraw_prediction",
           "prediction_status", "prediction_calibration"]

SCHEMA = 1
PROJECT_REGISTRY_DIR = Path(__file__).resolve().parent / "data" / "predictions"
OUTCOMES = ("consistent", "consistent within the systematic ranges", "inconsistent")


@dataclass(frozen=True)
class Measurement:
    """A result that scores a prediction.
    * ``value``.
    * ``low``, ``high``: one-sigma statistical (and numerical) uncertainty.
    * ``range_low``, ``range_high``: a definition or systematic range of the result, never combined with the sigmas.
    * ``kind``: ``experiment`` or ``simulation``.
    * ``independent_code``: a simulation by another code.
    * ``source``: where the result is.
    * ``definition``: how the quantity was defined."""
    value: float
    low: float = 0.0
    high: float = 0.0
    range_low: float = 0.0
    range_high: float = 0.0
    kind: str = "experiment"
    independent_code: bool = False
    source: str = ""
    definition: str = ""

    def __post_init__(self):
        for name in ("value", "low", "high", "range_low", "range_high"):
            v = float(getattr(self, name))
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite")
            if name != "value" and v < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.kind not in ("experiment", "simulation"):
            raise ValueError("kind must be 'experiment' or 'simulation'")
        if self.kind == "experiment" and self.independent_code:
            raise ValueError("independent_code applies to simulations")
        if not self.source:
            raise ValueError("a measurement needs its source")

    @property
    def evidence_class(self) -> str:
        if self.kind == "experiment":
            return "RD"
        return "IC" if self.independent_code else "MI"


def stated_tolerance(value: float, *, relative: Optional[float] = None, absolute: Optional[float] = None, note: str = "") -> dict:
    """A symmetric tolerance stated with a prediction (for predictions made without a ``uq.Budget``), as a model range."""
    if (relative is None) == (absolute is None):
        raise ValueError("give exactly one of relative and absolute")
    t = abs(float(value)) * float(relative) if relative is not None else float(absolute)
    if not (math.isfinite(t) and t >= 0):
        raise ValueError("the tolerance must be finite and non-negative")
    return {"contributions": [{"name": "stated tolerance", "kind": "model", "low": t, "high": t, "correlated_with": [],
                               "note": note or (f"relative {relative}" if relative is not None else f"absolute {absolute}")}]}


def _sides(budget: Mapping) -> tuple:
    """(sigma_low, sigma_high, range_low, range_high) of a budget dict (``uq.Budget.to_dict``)."""
    sl = sh = 0.0
    rl = rh = 0.0
    for c in (budget or {}).get("contributions", []):
        if c["kind"] in ("statistical", "numerical", "detector"):
            sl, sh = math.hypot(sl, c["low"]), math.hypot(sh, c["high"])
        else:
            rl, rh = rl + c["low"], rh + c["high"]
    return sl, sh, rl, rh


def score(predicted: float, budget: Mapping, m: Measurement, *, k: float = 2.0) -> dict:
    """The pull, the systematic band and the outcome of a measurement against a prediction (see the module docstring)."""
    p = float(predicted)
    sl, sh, rl, rh = _sides(budget)
    d = float(m.value) - p
    if d >= 0:
        s = math.hypot(sh, m.low)
        allowed = rh + m.range_low + k * s
    else:
        s = math.hypot(sl, m.high)
        allowed = rl + m.range_high + k * s
    pull = d / s if s > 0 else (0.0 if d == 0 else math.copysign(math.inf, d))
    within_band = abs(d) <= allowed
    outcome = "consistent" if abs(pull) <= k else ("consistent within the systematic ranges" if within_band else "inconsistent")
    return {"difference": d, "relative_difference": d / p if p != 0 else math.nan, "pull": pull, "k": float(k), "sigma": s,
            "allowed_with_ranges": allowed, "within_systematic_band": bool(within_band), "outcome": outcome,
            "evidence_class": m.evidence_class}


def _canonical(obj: Any) -> str:
    from ..recipes import canonical_json
    return canonical_json(obj)


def _entry_id(registration: Mapping) -> str:
    return hashlib.sha256(_canonical(registration).encode()).hexdigest()[:16]


def _read_json(path) -> Any:
    """The JSON content of ``path``, read through a file handle that is closed at once."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class PredictionRegistry:
    """A directory of prediction entries (``<id>.json``)."""

    def __init__(self, path):
        self.path = Path(path)

    def _file(self, pid: str) -> Path:
        return self.path / f"{pid}.json"

    def _outcomes(self, pid: str) -> list:
        d = self.path / "outcomes"
        return [_read_json(f)["score"] for f in sorted(d.glob(f"{pid}__*.json"))] if d.exists() else []

    def _withdrawal(self, pid: str):
        f = self.path / "withdrawn" / f"{pid}.json"
        return _read_json(f) if f.exists() else None

    def _merged(self, entry: dict) -> dict:
        """The entry with its outcome files appended to the scores stored in the entry itself, and its withdrawal."""
        e = dict(entry)
        e["scores"] = list(entry.get("scores", [])) + self._outcomes(entry["id"])
        e["withdrawn"] = self._withdrawal(entry["id"])
        return e

    def entries(self) -> list:
        if not self.path.exists():
            return []
        return [self._merged(_read_json(f)) for f in sorted(self.path.glob("*.json"))]

    def get(self, pid: str) -> dict:
        f = self._file(pid)
        if not f.exists():
            raise KeyError(f"no prediction {pid!r} in {self.path}")
        return self._merged(_read_json(f))

    def verify(self, entry: Mapping) -> bool:
        """The id matches the registration block (the prediction is unchanged since registration)."""
        return entry.get("id") == _entry_id(entry["registration"])

    def find(self, **match) -> list:
        """Entries whose registration block has the given top-level values."""
        return [e for e in self.entries() if all(e["registration"].get(k) == v for k, v in match.items())]

    def add(self, registration: Mapping) -> dict:
        pid = _entry_id(registration)
        f = self._file(pid)
        if f.exists():
            raise FileExistsError(f"prediction {pid} is already registered")
        entry = {"schema": SCHEMA, "id": pid, "registration": dict(registration), "scores": []}
        self.path.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entry, indent=1, sort_keys=True))
        os.replace(tmp, f)
        return entry

    def add_score(self, pid: str, record: Mapping) -> dict:
        """Store a score as its own outcome file (``outcomes/<id>__<n>.json``), with the registration hash it scored; the
        entry file is never changed. Scores stored in an entry itself stay where they are. Returns the entry."""
        entry = self.get(pid)
        if not self.verify(entry):
            raise ValueError(f"prediction {pid} fails verification: its registration block was changed")
        d = self.path / "outcomes"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{pid}__{len(list(d.glob(f'{pid}__*.json'))):03d}.json"
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"prediction": pid, "registration_hash": _entry_id(entry["registration"]), "score": dict(record)},
                                  indent=1, sort_keys=True))
        os.replace(tmp, f)
        return self.get(pid)

    def withdraw(self, pid: str, reason: str) -> dict:
        """Withdraw an open prediction, with the reason (a separate record, ``withdrawn/<id>.json``; the entry stays). A
        scored prediction cannot be withdrawn: its outcome stands."""
        import ultrafastq
        entry = self.get(pid)
        if not reason or not reason.strip():
            raise ValueError("a withdrawal needs its reason")
        if entry["scores"]:
            raise ValueError(f"prediction {pid} has been scored: its outcome stands and it cannot be withdrawn")
        if entry["withdrawn"]:
            raise ValueError(f"prediction {pid} is already withdrawn")
        d = self.path / "withdrawn"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{pid}.json").write_text(json.dumps({"prediction": pid, "reason": reason, "withdrawn_utc": _now(),
                                                   "library_version": ultrafastq.__version__}, indent=1, sort_keys=True))
        return self.get(pid)


def project_registry() -> PredictionRegistry:
    """The project's registry, shipped with the library."""
    return PredictionRegistry(PROJECT_REGISTRY_DIR)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def register_prediction(question: str, scenario, *, answer=None, value: Optional[float] = None, units: str = "",
                        budget: Optional[Mapping] = None, quantity: str = "", target_experiment: str, deadline: Optional[str] = None,
                        retroactive: Optional[Mapping] = None, notes: str = "", registry: Optional[PredictionRegistry] = None,
                        supersedes: Optional[Mapping] = None, scoring: Optional[Mapping] = None,
                        certificates: Optional[Sequence] = None, uncertified_reason: str = "") -> dict:
    """Register a prediction.

    **With ``answer``** (a :class:`ultrafastq.questions.Answer` for ``question``), the value, units, budget, validity,
    route, model, evidence and certificates come from it.

    **Without one**, give:
    * ``value``;
    * ``units`` and ``quantity``;
    * a ``budget`` (``uq.Budget.to_dict()`` or :func:`stated_tolerance`), if one was stated.

    **A ``retroactive`` prediction**, registered after the fact, needs ``made_on``, ``source`` and ``justification``.

    **The scoring rule** (``scoring``) is fixed at registration and stored in the registration block: ``{"rule": "pull",
    "k": k}`` (the default, k = 2), ``{"rule": "interval", "level": 0.68 or 0.95}`` or ``{"rule": "log_score"}``.

    **Certificates.** A prediction of a certifiable question needs converged certificates for its expensive parts:
    those of the answer (``ask(..., certify=True)``) or, for a stated value, ``certificates`` (``uq.Certificate.to_dict``).
    Without them the registration is refused, unless ``uncertified_reason`` says why, which the registration records.

    **The question** is a registered question (``questions.get_question``) or, for a stated value, any other name of the
    predicted quantity (the project registry holds such entries, e.g. ``saturation_intensity``); a quantity without a
    registered question has no certifier, so it needs no certificates.

    ``scenario`` is an :class:`ultrafastq.scenario.Scenario`. Returns the entry (with its id)."""
    import ultrafastq

    from ..scenario import Scenario
    if not isinstance(scenario, Scenario):
        raise TypeError("scenario must be an ultrafastq.scenario.Scenario")
    if not target_experiment:
        raise ValueError("a prediction names its target experiment")
    if deadline is not None:
        _dt.date.fromisoformat(deadline)
    reg_target = registry if registry is not None else project_registry()
    if supersedes is not None:
        # a registered entry is never edited: a correction is a new entry that names the one it supersedes and why
        if not supersedes.get("id") or not supersedes.get("reason"):
            raise ValueError("supersedes needs the 'id' of the superseded entry and the 'reason'")
        hits = [e for e in reg_target.entries() if e["id"].startswith(str(supersedes["id"]))]
        if len(hits) != 1:
            raise ValueError(f"supersedes: no unique registered entry {supersedes['id']!r}")
        supersedes = {"id": hits[0]["id"], "reason": str(supersedes["reason"])}
    if retroactive is not None:
        missing = [k for k in ("made_on", "source", "justification") if not retroactive.get(k)]
        if missing:
            raise ValueError(f"a retroactive prediction needs {missing}")
    if answer is not None:
        if answer.question != question:
            raise ValueError(f"the answer is to {answer.question!r}, not {question!r}")
        if answer.scenario_fingerprint != scenario.fingerprint():
            raise ValueError("the answer was computed on another scenario")
        try:
            v = float(answer.value)
        except (TypeError, ValueError):
            raise ValueError("registered predictions are scalar; register one prediction per component") from None
        reg = {"question": question, "via_ask": True, "quantity": quantity or answer.question, "value": v, "units": answer.units,
               "budget": answer.uncertainty.to_dict(), "validity": answer.validity.to_dict(), "route": answer.route,
               "model": answer.model, "evidence": dict(answer.evidence.get("by_class", {})),
               "certificates": [c.to_dict() for c in answer.certificates], "answer_provenance": dict(answer.provenance)}
        if getattr(answer, "route_validity", None) is not None:           # the route's own validity report
            reg["route_validity"] = answer.route_validity.to_dict()
    else:
        if value is None:
            raise ValueError("give an answer or a value")
        v = float(value)
        if not math.isfinite(v):
            raise ValueError("the value must be finite")
        reg = {"question": question, "via_ask": False, "quantity": quantity, "value": v, "units": units,
               "budget": dict(budget) if budget else {"contributions": []}, "validity": None, "route": "stated", "model": None,
               "evidence": {}, "certificates": [], "answer_provenance": {}}
    if answer is None and certificates:
        reg["certificates"] = [dict(c) for c in certificates]
    _require_certificates(question, reg["certificates"], uncertified_reason)
    if uncertified_reason:
        reg["uncertified_reason"] = str(uncertified_reason)
    reg.update({"schema": SCHEMA, "scenario": scenario.to_dict(), "scenario_fingerprint": scenario.fingerprint(),
                "library_version": ultrafastq.__version__, "registered_utc": _now(), "target_experiment": target_experiment,
                "deadline": deadline, "retroactive": dict(retroactive) if retroactive else None, "notes": notes})
    if supersedes is not None:
        reg["supersedes"] = supersedes
    reg["scoring"] = validate_scoring(scoring if scoring is not None else {"rule": "pull", "k": 2.0})
    return (registry or project_registry()).add(reg)


def score_prediction(pid: str, measurement: Measurement, *, k: Optional[float] = None, notes: str = "",
                     registry: Optional[PredictionRegistry] = None) -> dict:
    """Score a registered prediction with a measurement; the score is appended to the entry (the registration block
    is verified first and never changed). Returns the score record."""
    import ultrafastq
    reg = registry or project_registry()
    entry = reg.get(pid)
    if not reg.verify(entry):
        raise ValueError(f"prediction {pid} fails verification: its registration block was changed")
    r = entry["registration"]
    if entry.get("withdrawn"):
        raise ValueError(f"prediction {pid} was withdrawn ({entry['withdrawn']['reason']}) and is not scored")
    rule = r.get("scoring") or DEFAULT_SCORING
    source = "registration" if r.get("scoring") else "the default rule of an entry without a scoring block (pull, k = 2)"
    if k is not None and (rule["rule"] != "pull" or float(k) != float(rule["k"])):
        raise ValueError(f"the scoring rule of {pid} was fixed at registration ({rule}); k = {k} cannot replace it")
    sc = score(r["value"], r["budget"], measurement, k=float(rule.get("k", 2.0)))
    z = sc["pull"]
    sc["log_score"] = (-0.5 * z * z - math.log(sc["sigma"] * math.sqrt(2 * math.pi))) if (sc["sigma"] > 0 and math.isfinite(z)) else None
    sc["within_68"], sc["within_95"] = bool(abs(z) <= 1.0), bool(abs(z) <= 1.959964)
    if rule["rule"] == "interval":
        sc["outcome"] = "consistent" if abs(z) <= (1.0 if rule["level"] == 0.68 else 1.959964) else "inconsistent"
    elif rule["rule"] == "log_score":
        sc["outcome"] = "scored"
    record = {"scored_utc": _now(), "library_version": ultrafastq.__version__, "registration_id": pid,
              "measurement": asdict(measurement), **sc, "scoring_rule": dict(rule), "scoring_rule_source": source, "notes": notes}
    reg.add_score(pid, record)
    return record


DEFAULT_SCORING = {"rule": "pull", "k": 2.0}


def validate_scoring(rule: Mapping) -> dict:
    """A scoring rule: {"rule": "pull", "k": k > 0}, {"rule": "interval", "level": 0.68 or 0.95}, or {"rule": "log_score"}."""
    r = dict(rule)
    if r.get("rule") == "pull" and float(r.get("k", 0)) > 0:
        return {"rule": "pull", "k": float(r["k"])}
    if r.get("rule") == "interval" and r.get("level") in (0.68, 0.95):
        return {"rule": "interval", "level": float(r["level"])}
    if r.get("rule") == "log_score":
        return {"rule": "log_score"}
    raise ValueError(f"not a scoring rule: {rule}")


def withdraw_prediction(pid: str, reason: str, registry: Optional[PredictionRegistry] = None) -> dict:
    """Withdraw an open prediction with its reason (:meth:`PredictionRegistry.withdraw`)."""
    return (registry or project_registry()).withdraw(pid, reason)


def prediction_status(entry: Mapping, superseded: set) -> str:
    """withdrawn, superseded, scored or open."""
    if entry.get("withdrawn"):
        return "withdrawn"
    if entry["id"] in superseded:
        return "superseded"
    return "scored" if entry["scores"] else "open"


def _log_score(s: Mapping) -> Optional[float]:
    """The Gaussian log score of a score record: stored, otherwise from its pull and sigma."""
    if s.get("log_score") is not None:
        return float(s["log_score"])
    z, sig = s.get("pull"), s.get("sigma")
    if z is None or not sig or not math.isfinite(z):
        return None
    return -0.5 * z * z - math.log(sig * math.sqrt(2 * math.pi))


def prediction_calibration(registry: Optional[PredictionRegistry] = None, by=None) -> dict:
    """The calibration of the scored predictions (their latest scores), overall and per group (``by``: entry -> group).

    * **Probabilistic** scores (a combined one-sigma uncertainty, sigma > 0): the fraction within the 68 % and 95 %
      intervals (ideally 0.68 and 0.95) and the mean Gaussian log score. The log score depends on the units of the
      quantity, so means compare predictions of the same quantity.
    * **Range-only** scores (sigma = 0: a budget of systematic or definition ranges, scored against an exact value) have
      no interval: they are counted apart, within their ranges or not.
    * ``inconsistent``: the scores whose outcome is inconsistent."""
    ents = [e for e in (registry or project_registry()).entries() if e["scores"]]

    def agg(es):
        last = [e["scores"][-1] for e in es]
        prob = [s for s in last if s.get("sigma") and math.isfinite(s.get("pull", math.inf))]
        rng = [s for s in last if s not in prob]
        zs = [s["pull"] for s in prob]
        ls = [x for x in (_log_score(s) for s in prob) if x is not None]
        return {"n": len(last), "n_probabilistic": len(prob),
                "coverage_68": sum(abs(z) <= 1.0 for z in zs) / len(zs) if zs else None,
                "coverage_95": sum(abs(z) <= 1.959964 for z in zs) / len(zs) if zs else None,
                "mean_log_score": sum(ls) / len(ls) if ls else None,
                "n_range_only": len(rng), "range_only_within": sum(s["outcome"] != "inconsistent" for s in rng),
                "inconsistent": sum(s["outcome"] == "inconsistent" for s in last)}
    out = {"overall": agg(ents)}
    if by is not None:
        groups = {}
        for e in ents:
            groups.setdefault(by(e), []).append(e)
        out["by_group"] = {g: agg(es) for g, es in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    return out


def _require_certificates(question: str, certificates: Sequence, uncertified_reason: str) -> None:
    """A certifiable question's prediction needs converged certificates, or the reason it has none."""
    from ..questions import get_question
    try:
        certifiable = get_question(question).certify is not None
    except (KeyError, ValueError):          # not a registered question: a stated value of a named quantity
        certifiable = False
    if not certifiable or uncertified_reason:
        return
    if not certificates:
        raise ValueError(f"{question!r} is certifiable: register its prediction with converged certificates "
                         "(ask(..., certify=True) or certificates=), or give uncertified_reason")
    bad = [c.get("parameter") for c in certificates if not c.get("converged")]
    if bad:
        raise ValueError(f"the certificates in {bad} did not converge: the prediction is refused unless uncertified_reason says why")

