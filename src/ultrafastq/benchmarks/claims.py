# SPDX-License-Identifier: MIT
"""Claims: the numbers of the papers, bound to the evidence behind them.

A claim is a number or statement of the manuscript, the supplement or the companion. Its value is never typed: it is
read from its source, which is one of:
* a stored certificate (``benchmarks/data/certificates/<question>.json``, the certified answer of a question: its
  value at the finest setting the certificate's schedule reached, as ``docs/gen_certificates.py`` stores it);
* the computed value of a validation check, through an optional transform;
* the value of a registered prediction, named by an id prefix or, as ``live:<question>``: the
  one entry of that question that no other entry supersedes and that was not withdrawn, so that a claim follows a
  correction without its id being typed (its 8-character id is written as the macro ``<macro>Id``);
* a count of the validation suite or the repository.

Its verdict is mechanical:
* **supported**: every bound check exists and passes, the bound passing checks carry the required evidence classes, and
  every required certificate converged;
* **not converged**: everything holds except that a required certificate did not converge (or is missing);
* **unsupported**: anything else, with the reasons.

The manuscript generator writes a claim's macro only when it is supported (``not converged`` is written with an
explicit label, as the claims policy allows); it refuses an unsupported claim.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

if TYPE_CHECKING:
    from .validation import ValidationResult

__all__ = ["Claim", "CLAIMS", "CERTIFICATES_DIR", "load_certificate", "prediction_ref", "claim_value", "claim_verdict", "latex_value",
           "claims_report"]

CERTIFICATES_DIR = Path(__file__).resolve().parent / "data" / "certificates"


@dataclass(frozen=True)
class Claim:
    id: str                                   # "claim:<name>"
    text: str                                 # the statement, in words
    location: str                             # file and label or section where it appears
    source: tuple[str, str]                   # ("certificate", question) | ("check", "record/check") | ("prediction", id prefix or "live:<question>") | ("count", key)
    macro: str                                # the LaTeX macro name (without backslash)
    unit: str = ""
    checks: Sequence[str] = ()                # "record/check" ids that must exist and pass
    records: Sequence[str] = ()               # records whose passing checks count as evidence
    required_classes: Sequence[str] = ()      # evidence classes that the passing evidence must include
    certificates: Sequence[str] = ()          # questions whose stored certificates must have converged
    predictions: Sequence[str] = ()           # prediction id prefixes (or "live:<question>") that must exist and not be superseded
    transform: Optional[Callable[[float], float]] = None
    fmt: str = "{:.3g}"                       # Python format of the value (see latex_value)


def prediction_ref(ref: str, entries: Optional[Sequence[dict[str, Any]]] = None) -> Optional[str]:
    """The full id of the registered prediction that ``ref`` names: an id prefix (exactly one entry), or
    ``live:<question>``, the one entry of the question that no entry supersedes and that was not withdrawn. None when no
    single entry matches."""
    if entries is None:
        from .predictions import project_registry
        entries = project_registry().entries()
    if ref.startswith("live:"):
        q = ref[5:]
        superseded = {e["registration"]["supersedes"]["id"] for e in entries if e["registration"].get("supersedes")}
        hits = [e for e in entries if e["registration"]["question"] == q and e["id"] not in superseded and not e.get("withdrawn")]
    else:
        hits = [e for e in entries if e["id"].startswith(ref)]
    return hits[0]["id"] if len(hits) == 1 else None


def load_certificate(question: str) -> Optional[dict[str, Any]]:
    p = CERTIFICATES_DIR / f"{question}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _check_map(suite: dict[str, Any]) -> dict[str, ValidationResult]:
    return {f"{r.benchmark}/{r.check}": r for r in suite["results"]}


_COUNTS: dict[int, dict[str, Any]] = {}


def _counts(suite: dict[str, Any]) -> dict[str, Any]:
    """The repository and suite counts, computed once per suite (scanning the repository is slow)."""
    key = id(suite)
    if key not in _COUNTS:
        from .dashboard import repository_counts, suite_counts
        _COUNTS.clear()
        _COUNTS[key] = {**repository_counts(Path(__file__).resolve().parents[3]), **suite_counts(suite)}  # type: ignore[arg-type]  # takes any path (os.path)
    return _COUNTS[key]


def claim_value(claim: Claim, suite: dict[str, Any]) -> Optional[float]:
    kind, ref = claim.source
    if kind == "certificate":
        c = load_certificate(ref)
        v = None if c is None else c["value"]
    elif kind == "check":
        r = _check_map(suite).get(ref)
        v = None if r is None else r.computed
    elif kind == "prediction":
        from .predictions import project_registry
        ents = project_registry().entries()
        pid = prediction_ref(ref, ents)
        v = None if pid is None else next(e for e in ents if e["id"] == pid)["registration"]["value"]
    elif kind == "count":                    # a count of the suite needs no scan of the repository
        from .dashboard import suite_counts
        sc = suite_counts(suite)
        v = sc[ref] if ref in sc else _counts(suite).get(ref)
    else:
        raise ValueError(f"{claim.id}: unknown source {kind!r}")
    if v is None:
        return None
    v = float(v)
    return float(claim.transform(v)) if claim.transform else v


def claim_verdict(claim: Claim, suite: dict[str, Any]) -> dict[str, Any]:
    """The claim's value, verdict and evidence: passing checks by class, failing or missing checks, certificates."""
    from .certificate_policy import check_status
    from .dashboard import evidence_class
    from .predictions import project_registry
    cmap = _check_map(suite)
    classes: dict[str, int]                   # passing checks per evidence class
    reasons, classes, n_pass, unconverged = [], {}, 0, []
    for cid in claim.checks:
        r = cmap.get(cid)
        if r is None:
            is_limit = any(f"{getattr(x, 'benchmark', '')}/{getattr(x, 'check', '')}" == cid for x in suite.get("limits") or [])
            reasons.append(f"check {cid} is a limit of validity, not a check" if is_limit else f"check {cid} does not exist")
        elif not r.passed:
            reasons.append(f"check {cid} fails")
        elif check_status(r)[0] == "skipped":
            reasons.append(f"check {cid} was skipped: {check_status(r)[1]}")
        elif check_status(r)[0] == "unconverged":
            unconverged.append(f"check {cid} is unconverged: {check_status(r)[1]}")
        else:
            n_pass += 1
            classes[evidence_class(r)] = classes.get(evidence_class(r), 0) + 1
    for rec in claim.records:
        rs = [r for r in suite["results"] if r.benchmark == rec]
        if not rs:
            reasons.append(f"record {rec} has no checks")
        for r in rs:
            if r.passed and check_status(r)[0] != "skipped":
                classes[evidence_class(r)] = classes.get(evidence_class(r), 0) + 1
    missing_classes = [c for c in claim.required_classes if c not in classes]
    if missing_classes:
        reasons.append(f"no passing {', '.join(missing_classes)} evidence")
    ents = project_registry().entries() if claim.predictions else []
    superseded = {e["registration"]["supersedes"]["id"] for e in ents if e["registration"].get("supersedes")}
    for pid in claim.predictions:
        full = prediction_ref(pid, ents)
        if full is None:
            reasons.append(f"prediction {pid} not found")
        elif full in superseded:
            reasons.append(f"prediction {pid} is superseded")
    certs = []
    for q in claim.certificates:
        c = load_certificate(q)
        if c is None:
            unconverged.append(f"no stored certificate for {q}")
            continue
        ok = bool(c["certificates"]) and all(x["converged"] for x in c["certificates"])
        certs.append({"question": q, "converged": ok, "certificates": c["certificates"], "library_version": c["library_version"]})
        if not ok:
            unconverged.append(f"the certificate of {q} did not converge")
    value = claim_value(claim, suite)
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        reasons.append("the value cannot be read from its source")
    verdict = "unsupported" if reasons else ("not converged" if unconverged else "supported")
    return {"id": claim.id, "value": value, "unit": claim.unit, "verdict": verdict, "reasons": reasons + unconverged,
            "classes": classes, "certificates": certs, "n_checks_passing": n_pass}


def certified_format(claim: Claim) -> str:
    """``claim.fmt``, with no more decimal places than the claim's certificates support (the precision rule of
    ``certificate_policy``: no printed digit finer than half a certificate's last change)."""
    import re

    from .certificate_policy import question_decimals
    m = re.fullmatch(r"\{:\.(\d+)f\}", claim.fmt)
    questions = set(claim.certificates) | ({claim.source[1]} if claim.source[0] == "certificate" else set())
    if not m or not questions:
        return claim.fmt
    d = int(m.group(1))
    for q in sorted(questions):
        c = load_certificate(q)
        if c and c["certificates"]:
            sup = question_decimals(c["certificates"])
            if sup is not None:
                d = min(d, max(sup, 0))
    return "{:.%df}" % d


def latex_value(claim: Claim, value: float) -> str:
    """The value formatted with :func:`certified_format`; exponents become \\times10^{n} (math mode added by the caller's text)."""
    s = certified_format(claim).format(value)
    if "e" in s:
        m, e = s.split("e")
        s = f"{m}\\times10^{{{int(e)}}}"
        return f"${s}$"
    return s


def claims_report(suite: dict[str, Any], claims: Optional[Sequence[Claim]] = None) -> list[dict[str, Any]]:
    return [claim_verdict(c, suite) for c in (claims or CLAIMS)]


def _PCT(v: float) -> float:
    return 100.0 * v


def _ar(question: str, name: str, text: str, macro: str, unit: str = "", fmt: str = "{:.3g}", records: Sequence[str] = ()) -> Claim:
    return Claim(id=f"claim:{name}", text=text, location="SM Sec. sm:closing, Table tab:flagship; main Sec. V", source=("certificate", question),
                 macro=macro, unit=unit, certificates=(question,), records=records, required_classes=("CF",), fmt=fmt)


CLAIMS: tuple[Claim, ...] = (
    # the certified answers of the flagship notebooks
    _ar("harmonic_statistics", "c1_g2_h19", "g2 of H19 of argon under single-mode BSV", "claimCOneGtwo", fmt="{:.2f}", records=("harmonic_state",)),
    _ar("conditional_driver", "c2_u_given_click", "E[u|click] of the BSV driver given a click on H19", "claimCTwoUclick", fmt="{:.3f}", records=("backaction",)),
    _ar("electron_clamp", "c3_ce", "electron clamp factor c_e at 0.35 I_sat", "claimCThreeCe", fmt="{:.2f}", records=("photoelectrons",)),
    _ar("solid_clamp_share", "c4_share", "share of ZnO's above-gap interband yield beyond the critical-density field at 0.2 of its intensity", "claimCFourShare", fmt="{:.3f}",
        records=("solids",)),
    _ar("two_centre_minimum", "c5_minimum", "two-centre minimum of aligned H2+ (a.u.)", "claimCFiveMinimum", unit="a.u.", fmt="{:.3f}",
        records=("molecules",)),
    _ar("macroscopic_harmonic_g2", "c6_g2_jet", "g2 of H19 from an argon jet at 0.1 bar", "claimCSixGtwo", fmt="{:.2f}", records=("collective_emission",)),
    _ar("attosecond_timing_jitter", "c7_jitter", "attosecond timing jitter under single-mode BSV (as)", "claimCSevenJitter", unit="as", fmt="{:.0f}",
        records=("attosecond_trains",)),
    # numbers of checks quoted in the text
    Claim(id="claim:c2_bsv_click_raises", text="a click on H19 raises the single-mode BSV driver by this percentage", location="main Sec. V; SM Sec. sm:wave23",
          source=("check", "backaction/bsv_selection_reverses_the_conditional_shift"), macro="claimCTwoClickRaisePct", unit="%",
          checks=("backaction/bsv_selection_reverses_the_conditional_shift",), transform=_PCT, fmt="{:.0f}"),
    Claim(id="claim:c7_rabbitt_qutip", text="largest deviation of the quantum-dressing RABBITT closed forms from QuTiP (fraction of the signal)",
          location="SM Sec. sm:closing", source=("check", "attosecond_trains/rabbitt_dressing_against_qutip"), macro="claimCSevenQutipDev",
          checks=("attosecond_trains/rabbitt_dressing_against_qutip",), required_classes=("IC",), fmt="{:.0e}"),
    Claim(id="claim:c6_dicke_piqs", text="largest deviation of the Dicke cascade from QuTiP PIQS (fraction of the peak)", location="SM Sec. sm:closing",
          source=("check", "collective_emission/dicke_cascade_against_qutip_piqs"), macro="claimCSixPiqsDev",
          checks=("collective_emission/dicke_cascade_against_qutip_piqs",), required_classes=("IC",), fmt="{:.0e}"),
    Claim(id="claim:zno_effective_mass", text="conduction effective mass of the ZnO band model (m_e)", location="SM Sec. sm:wave23",
          source=("check", "solids/zno_effective_mass_against_measurements"), macro="claimZnoMass",
          checks=("solids/zno_effective_mass_against_measurements",), required_classes=("MP",), transform=lambda d: 0.24 * (1.0 + d), fmt="{:.3f}"),
    Claim(id="claim:zno_mass_deviation", text="deviation of the ZnO band model's effective mass from 0.24 m_e (%)", location="SM Sec. sm:wave23",
          source=("check", "solids/zno_effective_mass_against_measurements"), macro="claimZnoMassDevPct",
          checks=("solids/zno_effective_mass_against_measurements",), required_classes=("MP",), transform=lambda d: abs(100.0 * d), fmt="{:.1f}"),
    # the corrected predictions (registered values, with the certificates of their quadrature)
    Claim(id="claim:c6_g2_prediction", text="registered g2 of H19 from an argon jet (the live entry: 9cadea5c, then 7b5a6007, superseded)",
          location="SM Table tab:openpredictions", source=("prediction", "live:macroscopic_harmonic_g2"), macro="claimCSixGtwoPred",
          predictions=("live:macroscopic_harmonic_g2",), certificates=("macroscopic_harmonic_g2",), fmt="{:.3f}"),
    Claim(id="claim:c4_ceiling_prediction", text="registered interband end of single shots of ZnO along Gamma-A at 0.15-0.45 V/A (harmonic order)",
          location="SM Table tab:openpredictions; SM Sec. sm:w2-solids", source=("prediction", "live:solid_harmonic_yield"),
          macro="claimCFourCeilingPred", predictions=("live:solid_harmonic_yield",), fmt="{:.1f}"),
    Claim(id="claim:c7_jitter_prediction", text="registered attosecond timing jitter (the live entry: 57b84dc9; 295646af, 550a5151 and 63b5ae36 are superseded)",
          location="SM Table tab:openpredictions",
          source=("prediction", "live:attosecond_timing_jitter"), macro="claimCSevenJitterPred", unit="as",
          predictions=("live:attosecond_timing_jitter",), certificates=("attosecond_timing_jitter",), fmt="{:.1f}"),
    # validation counts quoted in the text
    Claim(id="claim:n_checks", text="number of validation checks", location="main and SM (numbers.tex)", source=("count", "nChecks"),
          macro="claimNChecks", fmt="{:.0f}"),
    Claim(id="claim:n_known_failures", text="number of failed checks", location="main and SM (numbers.tex)",
          source=("count", "nKnownFailures"), macro="claimNKnownFailures", fmt="{:.0f}"),
)
