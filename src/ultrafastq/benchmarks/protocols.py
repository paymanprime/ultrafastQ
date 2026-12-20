# SPDX-License-Identifier: MIT
"""Reproduction protocols.

Every reproduction of measured data (evidence class RD) follows a protocol stored with the record before the
comparison: the domain (which data points the model is claimed for, and why), the model (route, level, fixed and
fitted parameters), the detector (adapter, nuisance parameters, named alternatives), the statistic and its assumption
class, the acceptance criteria, the out-of-sample quantities (not used in any fit), the model extensions to test if the
acceptance fails, and the model-comparison rule. The validators read their criteria from the protocol through
:func:`judge`, so the criterion in the code is the one recorded; changing a protocol needs an amendment with its reason
and whether the data had been seen. :func:`protocol_outcome` gives reproduced, partly reproduced or not reproduced.

The three protocols below codify the criteria in use when this part was written. They are registered retroactively
(``registered_before_data=False``): the data had been seen. Their history is kept as amendments.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = [
    "PROTOCOLS",
    "Amendment",
    "Criterion",
    "ReproductionProtocol",
    "judge",
    "protocol_for_check",
    "protocol_outcome",
    "protocol_template",
]


@dataclass(frozen=True)
class Criterion:
    id: str                       # the check it governs ("record/check", or a pattern "record/prefix*")
    kind: str                     # "sigma": |model - measured| < k sigma; "chi2": chi2 < threshold; "p_value": p > alpha; "custom": stated rule
    threshold: float = 0.0        # k, the chi2 threshold or alpha
    rule: str = ""                # the rule in words (as reported in the check's expectation)
    out_of_sample: bool = False   # not used in any fit: carries the prediction weight of the record
    goodness_of_fit: bool = False
    dof: int | None = None        # degrees of freedom of a chi-squared criterion (its p-value in the multiplicity control)


@dataclass(frozen=True)
class Amendment:
    date: str
    change: str
    reason: str
    data_seen: bool               # whether the data had been seen when the change was made


@dataclass(frozen=True)
class ReproductionProtocol:
    name: str
    record: str
    dataset: str                  # the uqdata key
    domain: str
    model: Mapping[str, Any]
    detector: Mapping[str, Any]
    statistic: str
    assumption_class: str
    criteria: Sequence[Criterion]
    extensions: Sequence[str]
    comparison: str
    registered: str
    registered_before_data: bool
    amendments: Sequence[Amendment] = field(default_factory=tuple)

    def criterion(self, check: str) -> Criterion:
        """The criterion of a check: an exact id wins; otherwise the most specific (longest) matching pattern."""
        for c in self.criteria:
            if c.id == check:
                return c
        wild = [c for c in self.criteria if c.id.endswith("*") and check.startswith(c.id[:-1])]
        if wild:
            return max(wild, key=lambda c: len(c.id))
        raise KeyError(f"protocol {self.name!r} has no criterion for {check!r}")

    def governs(self, check: str) -> bool:
        try:
            self.criterion(check)
            return True
        except KeyError:
            return False

    def content_hash(self) -> str:
        """SHA-256 of the protocol's content. A criterion's unset ``dof`` (added) is left out, so a protocol that does
        not use it keeps the hash it was registered with."""
        d = asdict(self)
        for c in d["criteria"]:
            if c.get("dof") is None:
                c.pop("dof", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def judge(protocol: ReproductionProtocol, check: str, *, model: float | None = None, measured: float | None = None,
          sigma: float | None = None, chi2: float | None = None, p_value: float | None = None,
          custom: bool | None = None) -> tuple[bool, str]:
    """(passed, expected text) of ``check`` under its protocol's criterion."""
    c = protocol.criterion(check)
    # the caller passes the values its criterion's kind needs (model, measured and sigma; chi2; p_value)
    if c.kind == "sigma":
        return bool(abs(model - measured) < c.threshold * sigma), c.rule or f"|model - measured| < {c.threshold:g} sigma"  # type: ignore[operator]
    if c.kind == "chi2":
        return bool(chi2 < c.threshold), c.rule or f"chi2 < {c.threshold:g}"  # type: ignore[operator]
    if c.kind == "p_value":
        return bool(p_value > c.threshold), c.rule or f"p > {c.threshold:g}"  # type: ignore[operator]
    if c.kind == "custom":
        if custom is None:
            raise ValueError(f"{check}: a custom criterion needs its evaluated rule")
        return bool(custom), c.rule
    raise ValueError(f"unknown criterion kind {c.kind!r}")


def protocol_for_check(record: str, check: str) -> ReproductionProtocol | None:
    hits = [p for p in PROTOCOLS.values() if p.record == record and p.governs(check)]
    if len(hits) > 1:
        raise ValueError(f"{record}/{check} is governed by more than one protocol")
    return hits[0] if hits else None


def protocol_outcome(protocol: ReproductionProtocol, suite: dict[str, Any]) -> dict[str, Any]:
    """Reproduced (every governed check passes), partly reproduced (the out-of-sample quantities pass but a goodness of
    fit or an in-sample quantity fails), or not reproduced; with every governed check's verdict."""
    rs = [r for r in suite["results"] if r.benchmark == protocol.record and protocol.governs(r.check)]
    oos = [r for r in rs if protocol.criterion(r.check).out_of_sample]
    if not rs:
        verdict = "not evaluated"
    elif all(r.passed for r in rs):
        verdict = "reproduced"
    elif oos and all(r.passed for r in oos):
        verdict = "partly reproduced"
    else:
        verdict = "not reproduced"
    return {"protocol": protocol.name, "verdict": verdict, "checks": {r.check: bool(r.passed) for r in rs},
            "out_of_sample": {r.check: bool(r.passed) for r in oos}, "registered_before_data": protocol.registered_before_data,
            "amendments": len(protocol.amendments)}


_TEMPLATES = {
    "counting moments": {"statistic": "chi2 of moments (counting errors)", "assumption_class": "asymptotic chi2, independent points",
                         "criteria": "goodness of fit p > 0.05; |pull| < 2 per point; out-of-sample quantities within 3 sigma",
                         "extensions": ("background", "laser noise", "saturation", "detector nonlinearity")},
    "correlation functions": {"statistic": "chi2 of g(n) against the model", "assumption_class": "asymptotic chi2, independent orders",
                              "criteria": "chi2 below its 95 % quantile; each g(n) within 3 sigma; predicted orders out of sample",
                              "extensions": ("mode number", "loss", "dark counts")},
    "yield curves": {"statistic": "rms log residual with free offsets per curve", "assumption_class": "descriptive; no p-value without per-point errors",
                     "criteria": "within a stated number of decades over the stated domain; compared with the model without the extension",
                     "extensions": ("intensity calibration", "saturation", "focal averaging")},
}


def protocol_template(observable: str) -> dict[str, Any]:
    """The standard statistic, assumption class, criteria and extensions for a kind of observable."""
    if observable not in _TEMPLATES:
        raise KeyError(f"no template for {observable!r}; known: {sorted(_TEMPLATES)}")
    return dict(_TEMPLATES[observable])


PROTOCOLS = {
    "heimerl2024": ReproductionProtocol(
        name="heimerl2024", record="heimerl2024", dataset="heimerl2024",
        domain="the six BSV Fano factors; the coherent and BSV nonlinearity orders from the means; the tail P(N >= 30) at 18.2 nJ",
        model={"route": "ensemble-intensity", "level": "gamma-mixed Poisson with yield compression",
               "fixed": {"orders": "from the coherent and BSV means"}, "fitted": ["M (mode number)", "compression scale"]},
        detector={"adapter": "from_electron_counter", "nuisance": {}, "alternatives": ["yield compression in the emission", "multi-hit loss in the detector"]},
        statistic="chi2 of the six BSV Fano factors (counting errors, N about 1e4 pulses)",
        assumption_class="asymptotic chi2, independent pulse energies",
        criteria=(Criterion("coherent_nonlinearity_order", "sigma", 3.0, "published 4.4 +- 0.3, within 3 sigma"),
                  Criterion("bsv_nonlinearity_order", "sigma", 3.0, "published 4.0 +- 0.3, within 3 sigma"),
                  *(Criterion(f"bsv_fano_{e}nJ", "sigma", 2.0, "|pull| < 2 for each Fano factor") for e in ("10.4", "12.1", "13.4", "14.9", "16.5", "18.2")),
                  Criterion("bsv_fano_chi2", "p_value", 0.05, "p > 0.05 (two parameters, six Fano factors)", goodness_of_fit=True, dof=4),
                  Criterion("bsv_tail_ge30_electrons", "sigma", 3.0, "measured P(N >= 30) within 3 sigma", out_of_sample=True)),
        extensions=("background", "energy noise", "yield compression", "multi-hit loss"), comparison="likelihood ratio (nested), AIC otherwise",
        registered="2026-10-06", registered_before_data=False,
        amendments=(Amendment("2.4.35", "goodness of fit chi2/dof < 4 replaced by p > 0.05 for two parameters and six Fano factors",
                              "chi2/dof < 4 had been chosen after the data were seen; under p > 0.05 the one-mode-number model is rejected "
                              "(p = 0.007) and a compression model fits (p = 0.21)", True),
                    Amendment("2.13.8", "the degrees of freedom of the chi-squared criterion recorded: 4 (six Fano factors, two fitted parameters)",
                              "the multiplicity control computes the criterion's p-value from them; no threshold or rule changed",
                              True),
                    Amendment("3.0.0", "the protocol's texts name the library's parts as the library names them now",
                              "the names of 3.0.0 (ultrafastq.data.renamed()); no criterion, threshold or rule changed", True))),
    "spasibko2017": ReproductionProtocol(
        name="spasibko2017", record="spasibko2017", dataset="spasibko2017",
        domain="g(2)-g(4) of the BSV and the enhancement of the second and third harmonics (the fourth used a reduced intensity)",
        model={"route": "source statistics", "level": "multimode BSV (gamma law)", "fixed": {}, "fitted": ["mode number (g(n) fit)"]},
        detector={"adapter": "ideal", "reason": "g(n) and the enhancement are ratios in which the efficiency cancels"},
        statistic="chi2 of g(n) and of the enhancements against the model", assumption_class="asymptotic chi2, independent orders",
        criteria=(Criterion("bsv_g*", "sigma", 3.0, "each g(n) within 3 sigma"),
                  Criterion("bsv_gn_chi2", "chi2", 7.81, "chi2 < 7.81 (3 dof, 95 %)", goodness_of_fit=True, dof=3),
                  Criterion("bsv_gn_through_source_model", "chi2", 5.99, "chi2 < 5.99 (g3 and g4 predicted, 2 dof, 95 %)", out_of_sample=True,
                            dof=2),
                  *(Criterion(f"enhancement_n{n}", "sigma", 3.0, "each enhancement within 3 sigma") for n in (2, 3)),
                  Criterion("enhancement_chi2", "chi2", 5.99, "chi2 < 5.99 (2 dof, 95 %)", goodness_of_fit=True, dof=2)),
        extensions=("mode number", "loss", "pseudo-coherent reference statistics"), comparison="chi2 difference",
        registered="2026-10-06", registered_before_data=False,
        amendments=(Amendment("2.13.8", "the degrees of freedom of the three chi-squared criteria recorded: 3, 2 and 2",
                              "the multiplicity control computes the criteria's p-values from them; no threshold or rule changed",
                              True),
                    Amendment("3.0.0", "the protocol's texts name the library's parts as the library names them now",
                              "the names of 3.0.0 (ultrafastq.data.renamed()); no criterion, threshold or rule changed", True))),
    "rasputnyi2024": ReproductionProtocol(
        name="rasputnyi2024", record="solids", dataset="rasputnyi2024",
        domain="H4-H6 of x-cut Mg:LN, BSV yields within the coherent calibration range (H7 lies beyond it)",
        model={"route": "single-shot response averaged over the BSV law", "level": "model-based coherent response",
               "fixed": {}, "fitted": ["a yield offset per harmonic", "kappa on the BSV saturation intensity"]},
        detector={"adapter": "spectrometer", "nuisance": {"intensity calibration": "kappa"}, "alternatives": ["calibration mismatch", "saturation shift"]},
        statistic="rms log residual per harmonic", assumption_class="descriptive (arbitrary units, no per-point errors on the averaging)",
        criteria=(Criterion("rasputnyi_bsv_from_the_coherent_single_shot_response", "custom", 0.2,
                            "H4-H6 within 0.2 decades, better than without kappa", goodness_of_fit=True),),
        extensions=("intensity calibration", "saturation", "focal averaging"), comparison="rms with and without kappa",
        registered="2026-10-06", registered_before_data=False,
        amendments=(Amendment("3.0.0", "the protocol's record named as the library names it now (solids)",
                              "the names of 3.0.0 (ultrafastq.data.renamed()); no criterion, threshold or rule changed", True),)),
}
