# SPDX-License-Identifier: MIT
"""The independent-code program.

An independent-code (IC) check compares a quantity the library computes with the same quantity from a code written
independently of the library: an installed package run live (QuTiP, its PIQS module, The Walrus, PySCF), or the stored
outputs of an external program (Qprop).  This module makes each comparison explicit and auditable:

* :data:`CODES`: the independent codes, with their kind (installed package or stored outputs), reference and
  version, and whether they are independent of the library;
* :class:`ExternalReference`: stored outputs of an external program, with the code and its version, the input deck,
  the command or procedure that produced them, the SHA-256 of every file and the observables they provide
  (``benchmarks/data/external/references.json``); :func:`verify_reference` recomputes the hashes;
* :class:`ComparisonProtocol`: for each IC check, and for each check that reads stored outputs without a library
  computation (evidence class XR), the code, the observables, the criterion and its justification, the parameters,
  the convergence evidence of each side and the references read (``benchmarks/data/external/protocols.json``);
* :func:`ic_audit`: every IC and XR check of a suite has a protocol naming a code of :data:`CODES`; every IC check
  names an independent code and computes the library's value; every IC protocol names the library engines it tests
  (``engines``, modules of the package); the references verify; a skipped check (its code not
  installed) is reported apart.  :func:`ic_markdown` renders the program (``docs/independent_codes.md``).

The rules of the program: a check is IC only when the library computes, in the run, the value it compares, and the
other side comes from a code that does not share the library's implementation.  A comparison of two routes of the
library is an internal route (closed-form class CF when one route is exact); stored outputs compared with stored
outputs, or with a formula written in the check, are class XR, a statement about the reference.  A disagreement beyond
the tolerance is a finding and fails the check like any other.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Union

if TYPE_CHECKING:
    from .validation import ValidationResult

__all__ = ["ExternalCode", "ExternalReference", "ComparisonProtocol", "CODES", "DATA", "external_references",
           "comparison_protocols", "verify_reference", "code_of", "installed_version", "ic_audit", "ic_markdown"]

DATA = Path(__file__).resolve().parent / "data" / "external"
_PACKAGE = Path(__file__).resolve().parents[1]          # src/ultrafastq
_REPO = Path(__file__).resolve().parents[3]             # the checkout (holds docs/), when there is one


@dataclass(frozen=True)
class ExternalCode:
    key: str
    name: str
    kind: str                 # "installed package" | "stored outputs"
    reference: str            # citation key of the documents' bibliography
    independent: bool         # written independently of this library
    module: str = ""          # the importable package, for installed codes
    version: str = ""         # the version of stored outputs
    note: str = ""


CODES = {
    "qutip": ExternalCode("qutip", "QuTiP 5", "installed package", "qutip5", True, module="qutip",
                          note="master equations, Fock-space states and operators, Floquet bases, correlation functions"),
    "piqs": ExternalCode("piqs", "QuTiP 5 PIQS", "installed package", "shammah2018", True, module="qutip",
                         note="permutationally invariant collective master equations (qutip.piqs)"),
    "thewalrus": ExternalCode("thewalrus", "The Walrus", "installed package", "gupt2019", True, module="thewalrus",
                              note="Gaussian states, hafnians, loop hafnians and Torontonians, photon-number moments"),
    "pyscf": ExternalCode("pyscf", "PySCF", "installed package", "pyscf", True, module="pyscf",
                          note="electronic structure in Gaussian basis sets; its energies are also stored, for runs without it"),
    "qprop": ExternalCode("qprop", "Qprop 3.2", "stored outputs", "bauer2006; mosert2016", True, version="3.2",
                          note="3D TDSE runs of the long runs of 2026-09-26 to 2026-10-03, stored with their summaries (velocity gauge, m = 0)"),
    "cued": ExternalCode("cued", "CUED", "stored outputs", "wilhelm2021", True, version="git 8cc00d8d (master, 2026-10-12)",
                         note="semiconductor Bloch equations (two-band and n-band, length and velocity gauge); the regression "
                              "references of its Dirac tests 01 and 02, stored decimated with its MIT licence notice"),
    "scid": ExternalCode("scid", "SCID-TDSE", "stored outputs", "patchkovskii2016", True, version="git 4efacf32",
                         note="one-electron TDSE in spherical coordinates (velocity gauge, uniform or log-uniform grids): the "
                              "hydrogen runs of the live cell scid-3d-live"),
    "rmt": ExternalCode("rmt", "RMT", "stored outputs", "brown2020", True,
                        note="R-matrix with time dependence (multielectron atoms and molecules, arbitrary polarization): the "
                             "dipole length and velocity, the field and the populations of runs for the TDCIS cells tdcis-single-orbital and tdcis-xenon-giant-resonance "
                             "(the TDCIS, UPPE and orbit runs, git b8090be; the cells scored from the cross-sections "
                             "of its base runs)"),
    "trecx": ExternalCode("trecx", "tRecX", "stored outputs", "scrinzi2022", True,
                          note="tSurff photoelectron spectra and expectation values on irECS grids, for the TDCIS cells tdcis-single-orbital and tdcis-xenon-giant-resonance; "
                               "its haCC mode (ionic channels from quantum chemistry times a single-centre electron; Chundayil, "
                               "Majety and Scrinzi 2024) for He, N2 and CO, cell molecular-channels-trecx (the independent-code runs; "
                               "benchmarks.independent.runners.run_trecx)"),
    "octopus": ExternalCode("octopus", "Octopus", "stored outputs", "tancogne2020", True,
                            note="real-space TDDFT: the dipole response of an atom to a kick or to the library's pulse (the "
                                 "inputs of benchmarks.independent.runners, the outputs read by benchmarks.independent."
                                 "tddft_outputs), cell tddft-tdcis (the independent-code runs)"),
    "salmon": ExternalCode("salmon", "SALMON", "stored outputs", "noda2019", True,
                           note="real-space TDDFT (isolated systems): the dipole response of an atom, cell tddft-tdcis (the independent-code runs on the "
                                "cluster; the runners' namelists, the readers of benchmarks.independent.tddft_outputs)"),
    "etraj": ExternalCode("etraj", "eTraj.jl", "stored outputs", "zhu2025", True,
                          note="trajectory-based strong-field ionization (CTMC, QTMC, SCTS): momentum spectra for the maps of "
                               "cell coulomb-orbits-sfa-identity (the TDCIS, UPPE and orbit runs, cell coulomb-orbits-etraj)"),
    "luna": ExternalCode("luna", "Luna.jl", "stored outputs", "brahms2026", True,
                         note="unidirectional pulse propagation (mode-averaged, modal, radial and free-space fields): the open "
                              "code in the slot of a multimode propagation code, for cell uppe-envelope-limit (the TDCIS, UPPE and orbit runs, v0.6.2: cells uppe-luna "
                              "and uppe-luna-envelope-limit)"),
}


def installed_version(code: Union[str, ExternalCode]) -> Optional[str]:
    """The version of an installed code (None when it is not installed), or the version of stored outputs."""
    code = CODES[code] if isinstance(code, str) else code
    if code.kind != "installed package":
        return code.version or None
    try:
        import importlib
        return str(importlib.import_module(code.module).__version__)
    except Exception:  # noqa: BLE001 - any failure to import means "not installed" here
        return None


@dataclass(frozen=True)
class ExternalReference:
    id: str
    code: str                         # a key of CODES
    version: str
    input_deck: Mapping[str, Any]
    command: str
    outputs: tuple[dict[str, str], ...]   # ({"path", "location": "package" | "repository", "sha256"}, ...)
    observables: tuple[str, ...]
    provenance: str = ""
    inputs: tuple[dict[str, str], ...] = ()   # the programs and drivers of the runs, hashed like the outputs


@dataclass(frozen=True)
class ComparisonProtocol:
    check: str                        # "record/check"
    code: str                         # a key of CODES
    evidence_class: str               # "IC" or "XR"
    observables: tuple[str, ...]
    tolerance: str
    justification: str
    parameters: Mapping[str, Any]
    convergence: Mapping[str, str]    # side -> its convergence evidence, or why there is none
    library_computation: bool = True  # False: the check reads stored outputs and computes nothing in the library
    references: tuple[str, ...] = ()  # ExternalReference ids
    note: str = ""
    engines: tuple[str, ...] = ()     # the library modules the comparison tests (IC)


def _load(name: str) -> Optional[dict[str, Any]]:
    p = DATA / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def external_references() -> dict[str, ExternalReference]:
    """The stored outputs of external programs, by id (``references.json``)."""
    data = _load("references.json") or {"references": []}
    return {r["id"]: ExternalReference(r["id"], r["code"], r["version"], r["input_deck"], r["command"],
                                       tuple(r["outputs"]), tuple(r["observables"]), r.get("provenance", ""),
                                       tuple(r.get("inputs", ()))) for r in data["references"]}


def comparison_protocols() -> dict[str, ComparisonProtocol]:
    """The comparison protocols, by check (``protocols.json``)."""
    data = _load("protocols.json") or {"protocols": []}
    return {p["check"]: ComparisonProtocol(p["check"], p["code"], p["evidence_class"], tuple(p["observables"]), p["tolerance"],
                                           p["justification"], p["parameters"], p["convergence"],
                                           bool(p.get("library_computation", True)), tuple(p.get("references", ())),
                                           p.get("note", ""), tuple(p.get("engines", ()))) for p in data["protocols"]}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(entry: Mapping[str, str]) -> Optional[Path]:
    if entry.get("location", "package") == "package":
        return _PACKAGE / entry["path"]
    return _REPO / entry["path"] if (_REPO / "docs").is_dir() else None


def verify_reference(ref: Union[str, ExternalReference]) -> dict[str, Any]:
    """Recompute the SHA-256 of a reference's stored files: ``{"ok", "missing", "changed", "unavailable"}``.  Package
    files must be present and unchanged; repository files (the raw outputs under ``docs/``) are checked when the
    checkout is present and listed as unavailable otherwise (an installed wheel)."""
    ref = external_references()[ref] if isinstance(ref, str) else ref
    missing, changed, unavailable = [], [], []
    for entry in tuple(ref.outputs) + tuple(ref.inputs):
        p = _resolve(entry)
        if p is None:
            unavailable.append(entry["path"])
        elif not p.exists():
            missing.append(entry["path"])
        elif _sha256(p) != entry["sha256"]:
            changed.append(entry["path"])
    return {"ok": not missing and not changed, "missing": missing, "changed": changed, "unavailable": unavailable}


def code_of(check: str) -> Optional[str]:
    """The code of an IC or XR check (a key of :data:`CODES`), from its comparison protocol."""
    p = comparison_protocols().get(check)
    return p.code if p else None


def ic_audit(suite: Mapping[str, Any]) -> dict[str, Any]:
    """The IC and XR checks of a suite against the program's rules.  Returns the counts, the checks by code, the
    verification of every reference and the findings: checks without a protocol, IC checks whose code is not
    independent or that compute nothing in the library, protocols whose class differs from the check's, protocols
    without a check, and skipped checks (their code not installed)."""
    from .certificate_policy import check_status
    from .dashboard import evidence_class
    prots, refs = comparison_protocols(), external_references()
    import importlib.util
    out: dict[str, Any] = {"n_ic": 0, "n_xr": 0, "by_code": {}, "no_protocol": [], "not_independent": [], "no_library_computation": [],
           "class_mismatch": [], "unknown_reference": [], "no_engine": [], "unknown_engine": [], "skipped": [], "references": {}}
    for ref_id, ref in refs.items():
        out["references"][ref_id] = verify_reference(ref)
    seen = set()
    for r in suite["results"]:
        key = f"{r.benchmark}/{r.check}"
        cls = evidence_class(r)
        if cls not in ("IC", "XR"):
            continue
        out["n_ic" if cls == "IC" else "n_xr"] += 1
        seen.add(key)
        if check_status(r)[0] == "skipped":
            out["skipped"].append(key)
        p = prots.get(key)
        if p is None:
            out["no_protocol"].append(key)
            continue
        out["by_code"].setdefault(p.code, []).append(key)
        if p.evidence_class != cls:
            out["class_mismatch"].append(f"{key}: protocol {p.evidence_class}, check {cls}")
        if cls == "IC" and (p.code not in CODES or not CODES[p.code].independent):
            out["not_independent"].append(key)
        if cls == "IC" and not p.library_computation:
            out["no_library_computation"].append(key)
        out["unknown_reference"] += [f"{key}: {x}" for x in p.references if x not in refs]
        if cls == "IC" and not p.engines:
            out["no_engine"].append(key)
        out["unknown_engine"] += [f"{key}: {m}" for m in p.engines if importlib.util.find_spec(f"ultrafastq.{m}") is None]
    # a comparison that its record computes beside the suite's checks keeps its protocol (benchmarks.limits)
    from .limits import status as comparison_status
    beside = {k for k in prots if comparison_status(k.partition("/")[0], k.partition("/")[2]) != "check"}
    out["protocol_without_check"] = sorted(set(prots) - seen - beside)
    out["ok"] = (not any(out[k] for k in ("no_protocol", "not_independent", "no_library_computation", "class_mismatch",
                                          "unknown_reference", "no_engine", "unknown_engine", "protocol_without_check"))
                 and all(v["ok"] for v in out["references"].values()))
    return out


def ic_markdown(suite: Mapping[str, Any]) -> str:
    """``docs/independent_codes.md``: the codes, the stored references with their verification, every IC and XR check
    with its protocol, and the audit's findings."""
    from .certificate_policy import check_status
    from .limits import status as comparison_status
    aud = ic_audit(suite)
    prots, refs = comparison_protocols(), external_references()
    res = {f"{r.benchmark}/{r.check}": r for r in suite["results"]}
    r: Union[ExternalReference, ValidationResult, None]              # a stored reference below, then a check's result
    lines = ["# The independent-code program", "",
             "Generated by `ultrafastq.benchmarks.independent_codes.ic_markdown` from the validation suite and "
             "`benchmarks/data/external/` (references and comparison protocols); do not edit.  An IC check compares a value "
             "the library computes in the run with an independent code; an XR check reads stored outputs of an independent "
             "code without a library computation (a statement about the reference).", "",
             f"IC checks: {aud['n_ic']}; XR checks: {aud['n_xr']}; audit: {'clean' if aud['ok'] else 'findings below'}.", "",
             "## Codes", "", "| Code | Kind | Version here | Reference | Independent | IC/XR checks |", "|---|---|---|---|---|---|"]
    for k, c in CODES.items():
        lines.append(f"| {c.name} | {c.kind} | {installed_version(c) or 'not installed'} | {c.reference} | "
                     f"{'yes' if c.independent else 'no'} | {len(aud['by_code'].get(k, []))} |")
    lines += ["", "## Stored references", "", "| Reference | Code | Files | Verified | Observables |", "|---|---|---|---|---|"]
    for rid, r in refs.items():
        v = aud["references"][rid]
        state = "yes" if v["ok"] else f"no ({len(v['missing'])} missing, {len(v['changed'])} changed)"
        if v["unavailable"]:
            state += f"; {len(v['unavailable'])} repository files not in this installation"
        lines.append(f"| `{rid}` | {CODES[r.code].name} {r.version} | {len(r.outputs)} outputs, {len(r.inputs)} inputs | {state} | "
                     f"{'; '.join(r.observables)} |")
    lines += ["", "## Checks", "", "| Check | Class | Code | Status | Criterion | References | Engines |", "|---|---|---|---|---|---|---|"]
    for key in sorted(prots):
        p = prots[key]
        r = res.get(key)
        beside = {"limit": "a limit of validity", "repeated": "repeated at converged settings", "unavailable": "unavailable"}
        st = check_status(r)[0] if r is not None else beside.get(comparison_status(key.partition("/")[0], key.partition("/")[2]), "absent from the suite")
        crit = p.tolerance.replace("|", "\\|")
        lines.append(f"| `{key}` | {p.evidence_class} | {CODES[p.code].name if p.code in CODES else p.code} | {st} | {crit} | "
                     f"{', '.join(f'`{x}`' for x in p.references) or '—'} | {', '.join(f'`{m}`' for m in p.engines) or '—'} |")
    findings = [(k, aud[k]) for k in ("no_protocol", "not_independent", "no_library_computation", "class_mismatch",
                                      "unknown_reference", "no_engine", "unknown_engine", "protocol_without_check", "skipped") if aud[k]]
    lines += ["", "## Findings", ""]
    lines += [f"- {k.replace('_', ' ')}: {', '.join(v)}" for k, v in findings] or ["- none"]
    return "\n".join(lines) + "\n"
