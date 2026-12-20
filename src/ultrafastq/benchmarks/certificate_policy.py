# SPDX-License-Identifier: MIT
"""The convergence-certificate policy.

* :data:`POLICY` says what must be certified, by solver or method: the parameters varied, the observable and its
  tolerance, and the schedule.
* :data:`QUESTION_POLICY` gives each certifiable question its method, and the policy observable its certificate
  certifies (``None`` where the table has no row for the quantity, as for photon statistics or shares: then the
  certificate is judged by the precision rule alone).
* **The precision rule.** A number printed from a certified computation carries no decimal place finer than half the
  certificate's last change (:func:`supported_decimals`); the manuscript generator prints claims accordingly.
* :func:`assess` judges a certificate against the policy: converged; the parameter the policy names; a schedule that
  spans the policy's refinement; a tolerance no looser than the policy's.
* **Checks.** A check that reports an expensive result carries its certificate (``ValidationResult.certificate``) or is
  listed in :data:`REQUIRES_CERTIFICATE`; :func:`check_status` turns a check whose certificate is missing or does not
  meet the policy into ``unconverged``, reported apart from passed and failed (:func:`suite_status`).
* :func:`audit` certifies, or flags, the expensive numbers of the papers from their stored
  convergence data.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

__all__ = ["Requirement", "POLICY", "QUESTION_POLICY", "REQUIRES_CERTIFICATE", "last_change", "supported_decimals", "question_decimals",
           "assess", "assess_question", "check_status", "suite_status", "audit", "replica_certificate", "DOCS_DATA"]

DOCS_DATA = Path(__file__).resolve().parents[3] / "docs" / "data"


@dataclass(frozen=True)
class Requirement:
    method: str
    parameters: tuple                 # the parameters a certificate may vary (any one of them)
    observables: Mapping              # observable -> (tolerance, "absolute" | "relative", unit)
    schedule: str                     # the schedule rule, in words
    min_ratio: float                  # finest over coarsest setting, at least
    note: str = ""
    ratio_exempt: tuple = ()          # parameters whose schedule rule is a step, not a ratio (the Fock cutoff + 1)


POLICY = {
    "driver_ensemble": Requirement("driver ensembles (quadrature or stratified nodes)", ("n_nodes", "replica"),
                                   {"end": (1.0, "absolute", "orders"), "ionization": (0.02, "relative", "")},
                                   "n, 1.5n (e.g. 16, 24, 32, 48); or independent replicas of a stratified ensemble", 1.5,
                                   ratio_exempt=("replica",)),
    "trajectory_mc": Requirement("trajectory-level Monte Carlo", ("n_samples", "n_shots", "n_waveforms", "seed"),
                                 {"end": (1.0, "absolute", "orders (standard error)")}, "4 seeds; n and 2n", 2.0),
    "sfa": Requirement("SFA", ("pts_per_cycle", "plateau_band"), {"end": (0.1, "absolute", "orders")},
                       "2.2 N_c and 3 N_c samples per cycle; band variants", 1.36),
    "tdse1d": Requirement("1D TDSE", ("dx", "box", "dt"), {"end": (0.2, "absolute", "orders"), "depletion": (0.02, "relative", "")},
                          "spacing and time step halved", 2.0),
    "tdse3d": Requirement("3D TDSE (native, Qprop)", ("l_max", "dr", "dt", "absorber"),
                          {"end": (0.1, "absolute", "orders"), "depletion": (0.01, "relative", "")},
                          "the convergence pairs of the 3D hydrogen runs, automated", 1.25),
    "fock": Requirement("Fock engines", ("fock_cutoff", "dx"), {"R": (0.01, "relative", ""), "photon_number": (0.01, "relative", "")},
                        "cutoff + 1; spacing halved", 2.0, "the cutoff test is cutoff + 1, so its ratio is not imposed", ("fock_cutoff",)),
    "positive_p": Requirement("positive-P", ("n_samples",), {"moments": (None, "Monte Carlo error", "")}, "2n; half-sample drift", 2.0),
    "moyal": Requirement("Moyal expansion", ("order",), {"observable": (0.10, "relative", "truncation ratio")}, "order and order + 1", 1.0),
    "macroscopic": Requirement("macroscopic model", ("radial_shells", "z_slices"), {"end": (0.5, "absolute", "orders")}, "doubled", 2.0),
}

# question -> the policy rows its stored certificates must meet: ((method, policy observable or None), ...); None means the
# table has no tolerance for the quantity (photon statistics, shares, minima, jitter): the certificate's own convergence
# and the precision rule then decide
QUESTION_POLICY = {
    "ensemble_cutoff": (("sfa", "end"), ("trajectory_mc", "end")),     # the time sampling, and the Monte Carlo over shots
    "harmonic_statistics": (("trajectory_mc", None),),
    "conditional_driver": (("driver_ensemble", None),),
    "electron_clamp": (("driver_ensemble", None),),
    "solid_clamp_share": (("driver_ensemble", None),),
    "two_centre_minimum": (("tdse3d", None),),
    "macroscopic_harmonic_g2": (("driver_ensemble", None),),
    "attosecond_timing_jitter": (("trajectory_mc", None),),
}

# checks that report an expensive result and must carry its certificate: (record, check) -> (method, observable)
REQUIRES_CERTIFICATE = {
    ("tdse3d_hydrogen", "the_3d_level_is_node_stable"): ("driver_ensemble", "end"),
    # the importance-stratified ensembles of the Qprop noble-gas runs, judged by their replica spread
    ("tdse3d_clamp_factor", "importance_stratified_c_lies_in_the_node_band"): ("driver_ensemble", "end"),
    ("tdse3d_clamp_factor", "importance_replicas_agree_at_035"): ("driver_ensemble", "end"),
    ("tdse3d_clamp_factor", "the_3d_extension_is_largest_at_the_lowest_mean"): ("driver_ensemble", "end"),
    # the native 3D TDSE runs: the 3D xenon ensembles (one replica) and the grid certificate of the seven-quanta ratio
    ("tdse3d_clamp_factor", "xenon_c_in_the_band_from_one_replica_of_48_shots"): ("driver_ensemble", "end"),
    ("qed_expansion_routes", "seven_quanta_ratio_grid_certificate_converges"): ("fock", "R"),
    # the headroom and replica runs: xenon's 3D ensembles at the headroom, one replica (the second runs in the
    # converged-plateau runs)
    ("tdse3d_clamp_factor", "xenon_c_in_the_band_with_the_output_by_the_headroom"): ("driver_ensemble", "end"),
}


def last_change(cert: Mapping) -> float:
    """The change a certificate is judged by: between its last two settings, or, for independent replicas (parameter
    ``replica``), their spread."""
    obs = [float(x) for x in cert.get("observable", ())]
    if len(obs) < 2:
        return math.inf
    if cert.get("parameter") == "replica":
        return max(obs) - min(obs)
    return abs(obs[-1] - obs[-2])


def supported_decimals(cert: Mapping) -> Optional[int]:
    """The finest decimal place a certificate supports: the largest d with 10**-d >= half its last change (None when
    the last change is zero: no limit; -1 or less when not even the units digit is supported)."""
    ch = last_change(cert)
    if ch == 0:
        return None
    if not math.isfinite(ch):
        return -99
    return math.floor(-math.log10(ch / 2.0))


def assess(cert: Mapping, method: str, observable: Optional[str] = None, value: Optional[float] = None) -> dict:
    """Judge a certificate (``uq.Certificate.to_dict`` or a stored one) against the policy of ``method``: it converged
    by its own criterion; it varies a parameter the policy names; its schedule spans the policy's refinement; and its
    last change is within the policy's tolerance on ``observable``.  The tolerance the certificate was run with is not
    itself judged: a looser one whose last change still meets the policy is recorded as a note."""
    req = POLICY[method]
    reasons, notes = [], []
    if cert.get("invalid"):                       # the certificate's own data cannot certify (e.g. replicas that are not independent)
        return {"verdict": "not converged", "reasons": [str(cert["invalid"])], "notes": notes, "method": req.method}
    if not cert.get("converged"):
        return {"verdict": "not converged", "reasons": [f"the certificate did not converge (last change {last_change(cert):.3g}, "
                                                        f"tolerance {cert.get('tolerance')})"], "notes": notes, "method": req.method}
    if cert.get("parameter") not in req.parameters:
        reasons.append(f"it varies {cert.get('parameter')!r}; the policy for {req.method} varies {', '.join(req.parameters)}")
    sched = [float(s) for s in cert.get("schedule", ()) if isinstance(s, (int, float))]
    if (len(sched) >= 2 and req.min_ratio > 1.0 and cert.get("parameter") not in req.ratio_exempt
            and max(sched) / min(sched) < req.min_ratio - 1e-9):
        reasons.append(f"its schedule spans a factor {max(sched) / min(sched):.2g}; the policy needs {req.min_ratio:g} ({req.schedule})")
    if observable is not None:
        tol, kind, unit = req.observables[observable]
        if tol is not None:
            scale = abs(value) if kind == "relative" and value else 1.0
            ch = last_change(cert) / scale
            if ch > tol * (1 + 1e-9):
                reasons.append(f"its last change {last_change(cert):.3g} exceeds the policy's {tol:g} {unit} on the {observable}".rstrip())
            elif float(cert.get("tolerance", math.inf)) / scale > tol * (1 + 1e-9):
                notes.append(f"run with the tolerance {cert.get('tolerance')}, looser than the policy's {tol:g} {unit} ({kind}); "
                             f"its last change {last_change(cert):.3g} meets the policy")
    return {"verdict": "meets the policy" if not reasons else "below the policy", "reasons": reasons, "notes": notes, "method": req.method}


def question_decimals(certificates) -> Optional[int]:
    """The finest decimal place all of an answer's certificates support (None when none limits it)."""
    sup = [d for d in (supported_decimals(c) for c in certificates) if d is not None]
    return min(sup) if sup else None


def assess_question(question: str) -> dict:
    """The stored certificates of a certifiable question against every policy row it must meet
    (:data:`QUESTION_POLICY`), and the precision of every claim printed from it (``benchmarks.claims``).  A row is met
    by a certificate that varies one of the row's parameters; a row no certificate addresses leaves the answer below the
    policy."""
    from .claims import CLAIMS, load_certificate
    if question not in QUESTION_POLICY:
        raise KeyError(f"{question!r} has no entry in QUESTION_POLICY")
    rows = QUESTION_POLICY[question]
    methods = ", ".join(POLICY[m].method for m, _ in rows)
    stored = load_certificate(question)
    if stored is None:
        return {"question": question, "verdict": "missing", "reasons": ["no stored certificate"], "notes": [], "method": methods, "claims": []}
    certs = stored["certificates"]
    if not certs:
        return {"question": question, "verdict": "missing", "reasons": ["the stored answer has no certificate"], "notes": [],
                "method": methods, "claims": []}
    parts = []
    for method, obs in rows:
        req = POLICY[method]
        mine = [c for c in certs if c.get("parameter") in req.parameters]
        if not mine and len(rows) == 1:
            mine = certs[:1]                    # judged anyway: the reason names the parameter the policy wants
        if not mine:
            parts.append({"verdict": "below the policy", "notes": [], "method": req.method,
                          "reasons": [f"no certificate varies {' or '.join(req.parameters)} (the schedule: {req.schedule})"]})
            continue
        parts.append(assess(mine[0], method, obs, stored.get("value")))
    order = ("not converged", "below the policy", "meets the policy")
    verdict = min((p["verdict"] for p in parts), key=order.index)
    pre = (lambda p: f"{p['method']}: ") if len(parts) > 1 else (lambda p: "")
    out = {"verdict": verdict, "reasons": [pre(p) + r for p in parts for r in p["reasons"]],
           "notes": [pre(p) + n for p in parts for n in p["notes"]], "method": methods, "parts": parts,
           "question": question, "value": stored["value"], "units": stored.get("units", ""), "certificate": certs[0],
           "certificates": certs, "supported_decimals": question_decimals(certs)}
    printed = []
    for c in CLAIMS:
        if question in c.certificates or c.source == ("certificate", question):
            d = _fixed_decimals(c.fmt)
            sup = out["supported_decimals"]
            printed.append({"claim": c.id, "format_decimals": d, "printed_decimals": d if (d is None or sup is None) else min(d, max(sup, 0))})
    out["claims"] = printed
    return out


def _fixed_decimals(fmt: str) -> Optional[int]:
    import re
    m = re.fullmatch(r"\{:\.(\d+)f\}", fmt)
    return int(m.group(1)) if m else None


def check_status(result) -> tuple:
    """(status, reason) of a validation result: failed, passed, skipped when the check could not run (its independent
    code or plugin is not installed: the result reports ``expected`` starting with "skipped"), or unconverged when the
    check reports an expensive result whose certificate is missing or does not meet the policy.  A skipped check is not
    a pass."""
    if not result.passed:
        return "failed", ""
    if str(getattr(result, "expected", "") or "").lower().startswith("skipped"):
        return "skipped", str(getattr(result, "detail", "") or "") or "the check could not run"
    key = (result.benchmark, result.check)
    cert = getattr(result, "certificate", None)
    if key not in REQUIRES_CERTIFICATE and cert is None:
        return "passed", ""
    method, obs = REQUIRES_CERTIFICATE.get(key, (cert.get("method") if cert else None, cert.get("policy_observable") if cert else None))
    if cert is None:
        return "unconverged", "the check reports an expensive result and carries no certificate"
    a = assess(cert, method, obs, cert.get("value"))
    if a["verdict"] != "meets the policy":
        return "unconverged", "; ".join(a["reasons"])
    return "passed", ""


def suite_status(suite: Mapping) -> dict:
    """Passed, failed, skipped and unconverged checks of a suite, with the reasons of the unconverged and skipped ones."""
    out = {"passed": 0, "failed": 0, "unconverged": 0, "skipped": 0, "unconverged_checks": {}, "skipped_checks": {}}
    for r in suite["results"]:
        st, why = check_status(r)
        out[st] += 1
        if st in ("unconverged", "skipped"):
            out[f"{st}_checks"][f"{r.benchmark}/{r.check}"] = why
    return out


def _fock_certificates(rows: list) -> tuple:
    """The certificates of the two-mode engine's Cauchy-Schwarz ratio R from the stored rows (``convergence.json``,
    ``qedhhg_fock``): one cutoff certificate per spacing run at two or more cutoffs (the policy's cutoff + 1), and the
    grid certificate at the largest cutoff, over the chain of halvings that ends at the finest spacing run."""
    tol = POLICY["fock"].observables["R"][0]

    def cert(parameter, schedule, values):
        c = {"parameter": parameter, "schedule": list(schedule), "observable": [float(v) for v in values],
             "tolerance": tol * abs(float(values[-1])), "converged": False}
        c["converged"] = last_change(c) <= c["tolerance"]
        return c
    by_dx: dict = {}
    for r in rows:
        by_dx.setdefault(float(r.get("dx", 0.15)), []).append(r)
    cutoff = {}
    for dx in sorted(by_dx, reverse=True):
        rs = sorted(by_dx[dx], key=lambda r: r["fock"])
        if len(rs) >= 2:
            cutoff[dx] = cert("fock_cutoff", [r["fock"] for r in rs], [r["R"] for r in rs])
    top = max(r["fock"] for r in rows)
    at_top = {float(r.get("dx", 0.15)): float(r["R"]) for r in rows if r["fock"] == top}
    chain = [min(at_top)]
    while any(abs(h - 2 * chain[-1]) < 1e-9 for h in at_top):
        chain.append(next(h for h in at_top if abs(h - 2 * chain[-1]) < 1e-9))
    chain = chain[::-1]
    grid = cert("dx", chain, [at_top[h] for h in chain]) if len(chain) >= 2 else None
    return cutoff, grid, top, at_top


def _fock_item(c: dict) -> Optional[dict]:
    rows = c.get("qedhhg_fock") or []
    if not rows:
        return None
    cutoff, grid, top, at_top = _fock_certificates(rows)
    parts = [(f"Fock cutoff at spacing {dx:g}", assess(ct, "fock", "R", ct["observable"][-1])) for dx, ct in cutoff.items()]
    if grid is not None:
        parts.append((f"grid spacing at {top} quanta", assess(grid, "fock", "R", grid["observable"][-1])))
    reasons = [f"{name}: {a['verdict']}" + (f" ({'; '.join(a['reasons'])})" if a["reasons"] else "") for name, a in parts
               if a["verdict"] != "meets the policy"]
    notes = [f"{name}: meets the policy" for name, a in parts if a["verdict"] == "meets the policy"]
    if grid is None:
        reasons.append("grid spacing: no halving of the spacing is stored at the largest cutoff")
    meets = [a["verdict"] == "meets the policy" for _, a in parts]
    verdict = ("meets the policy" if grid is not None and all(meets) else "partly certified" if any(meets) else "not converged")
    lim = c.get("qedhhg_fock_grid_limit") or {}
    series = ", ".join(f"{at_top[h]:.3f}" for h in sorted(at_top, reverse=True))
    note = ("the cutoff series: R = " + "; ".join(f"{', '.join(f'{v:.4f}' for v in ct['observable'])} with "
                                                    f"{ct['schedule'][0]}-{ct['schedule'][-1]} quanta at spacing {dx:g}"
                                                    for dx, ct in cutoff.items())
            + f"; the grid series at {top} quanta: R = {series} at spacings {', '.join(f'{h:g}' for h in sorted(at_top, reverse=True))}"
            + (f"; second-order limit {lim['R']:.3f}" if lim else ""))
    return {"id": "fock_ratio", "item": "Cauchy-Schwarz ratio R of the two-mode electron-photon engine (Fock cutoff and grid)",
            "where": "main text, Sec. on validation (consistency); SM Tables tab:convqed and tab:convfock",
            "certificate": grid, "certificates": {**{f"cutoff at spacing {dx:g}": ct for dx, ct in cutoff.items()},
                                                  **({f"grid at {top} quanta": grid} if grid else {})},
            "assessment": {"verdict": verdict, "reasons": reasons, "notes": notes, "method": POLICY["fock"].method}, "note": note,
            "reported_as": "SM Table tab:convfock, generated from these rows, and the grid values with their limit in the main text",
            "to_certify": ("certified: cutoff + 1 and the halved spacing move R by less than 1 %" if verdict == "meets the policy"
                           else "halve the spacing until R moves by less than 1 % (docs/gen_fock_convergence.py --finest)")}



def _series_cert(parameter, schedule, values, tolerance) -> dict:
    c = {"parameter": parameter, "schedule": list(schedule), "observable": [float(v) for v in values], "tolerance": float(tolerance),
         "converged": False}
    c["converged"] = bool(last_change(c) <= tolerance)
    return c


def _sfa_item(n: dict, b3: Optional[dict]) -> dict:
    """The SFA clamp scans' node check (12 and 48 nodes at 12 points), and the one point the node study of the 3D
    hydrogen ensemble runs took to convergence (ADK, 2e14 W/cm2, 12-384 nodes)."""
    pairs: dict = {}
    for k, v in n.items():
        rate, inten, nodes = k.split("|")
        pairs.setdefault((rate, inten), {})[int(nodes)] = float(v)
    moves = sorted(((abs(p[48] - p[12]), k) for k, p in pairs.items() if 12 in p and 48 in p), reverse=True)
    worst, key = moves[0]
    p = pairs[key]
    cert = {"parameter": "n_nodes", "schedule": [12, 48], "observable": [p[12], p[48]], "tolerance": 1.0, "converged": worst <= 1.0,
            "point": f"{key[0]}, {key[1]} W/cm2"}
    med = float(np.median([m for m, _ in moves]))
    note = (f"the stored node check compares 12 and 48 nodes: over its {len(moves)} points the end moves by "
            f"{moves[-1][0]:.1f}-{worst:.1f} orders (median {med:.1f}; largest {key[0]}, {key[1]} W/cm2)")
    certs = {"scan node check (12, 48)": cert}
    if b3:
        rows = sorted(b3["rows"], key=lambda r: r["nodes"])
        ends = [(r["nodes"], float(r["depleted"]["25.0"])) for r in rows]
        tail = ends[-3:]
        c2 = _series_cert("n_nodes", [k for k, _ in tail], [v for _, v in tail], 1.0)
        certs["node study of the 3D hydrogen ensemble runs, ADK 2e14 W/cm2"] = c2
        at48 = dict(ends).get(48)
        note += (f"; the node study of the 3D hydrogen ensemble runs took one point (ADK, {b3['mean_wcm2']:.1e} W/cm2) to "
                 + ", ".join(f"{v:.2f}" for _, v in ends) + f" at {', '.join(str(k) for k, _ in ends)} nodes: converged from "
                 f"{tail[0][0]} nodes (last change {last_change(c2):.2f})"
                 + (f", where 48 nodes are {abs(tail[-1][1] - at48):.1f} orders off" if at48 is not None else ""))
    return {"id": "sfa_clamp_nodes", "item": "SFA clamp scans (exact rates and PPT, ADK) against the node number",
            "where": "SM Table of uncertainties (the clamp row); SM uncertainty paragraph", "certificate": cert, "certificates": certs,
            "assessment": assess(cert, "driver_ensemble", "end"), "note": note,
            "reported_as": "an uncertainty of 2-4 (ADK) and 5-8 (exact rates and PPT) orders beside each clamp level, from 12 to 48 nodes",
            "to_certify": "the scans at 96, 192 and 384 nodes, as the node study did at one point (the headroom and replica runs computed them: the next item)"}


def _sfa_nodes_headroom(item: dict, r88: Mapping) -> dict:
    """The headroom and replica runs: the SFA clamp scans at 192 and 384 nodes, one certificate per point (one order)."""
    pts = r88["points"]
    certs = {f"{p['rate_model']}, {p['intensity']:.2e} W/cm2 (192, 384 nodes)": {
        "parameter": "n_nodes", "schedule": [192, 384], "observable": [p["end_384"] - p["change_192_384"], p["end_384"]], "tolerance": 1.0,
        "converged": bool(p["certified"])} for p in pts}
    ok = {k: [f"{i:.1e}" for i in v] for k, v in r88["certified"].items()}
    out = dict(item)
    out["certificates"] = {**item.get("certificates", {}), **certs}
    out["note"] = (item["note"] + f"; the headroom and replica runs certifies the scans at 192 against 384 nodes at {r88['certified_counts']['adk']} "
                   f"points with ADK ({', '.join(ok.get('adk', []))} W/cm2) and {r88['certified_counts']['ppt_exact']} with the exact rates "
                   f"({', '.join(ok.get('ppt_exact', []))}); below, the ends move by up to six orders between them")
    out["to_certify"] = ("the low-intensity points of the scans, where 192 and 384 nodes still differ by more than one order: more nodes "
                         "or importance-sampled shots")
    return out


def _replicas_headroom_item(r87: Mapping) -> dict:
    """The headroom and replica runs: four independent replicas of 64 importance-sampled shots per mean of the 3D clamp."""
    cert = {"parameter": "replica", "schedule": [1, 2, 3, 4], "observable": [float(v) for v in r87["levels"]],
            "tolerance": POLICY["driver_ensemble"].observables["end"][0], "converged": False}
    cert["converged"] = bool(last_change(cert) <= cert["tolerance"])
    cs = [float(v) for v in r87["c_values"]]
    return {"id": "3d_clamp_replicas", "item": "3D hydrogen clamp: four replicas of 64 importance-sampled shots (the headroom and replica runs of 2026-10-15)",
            "where": "main text, Sec. on the 3D clamp; SM Appendix A1; the checks tdse3d_clamp_factor/hydrogen_*_four_replicas", "certificate": cert,
            "assessment": assess(cert, "driver_ensemble", "end"),
            "note": (f"levels {', '.join(f'H{v:.1f}' for v in cert['observable'])}: a spread of {last_change(cert):.1f} orders; c = "
                     f"{', '.join(f'{v:.3f}' for v in cs)} (spread {max(cs) - min(cs):.3f}), because the single-atom end rises by about "
                     "70 orders per decade of intensity at the level"),
            "reported_as": f"c = {min(cs):.2f}-{max(cs):.2f} over four replicas; the level as not certified",
            "to_certify": "replicas 5-8 (the 400-sample bunching runs, merged by the converged-plateau runs), or more shots per replica"}


def _replicas_converged_plateau_item(b3: Mapping) -> dict:
    """The converged-plateau runs: eight independent replicas of 64 importance-sampled shots per mean of the 3D clamp,
    the four of the headroom and replica runs and the four of the 400-sample bunching runs."""
    lev = [float(v) for v in b3["levels"]]
    cert = {"parameter": "replica", "schedule": list(range(1, len(lev) + 1)), "observable": lev,
            "tolerance": POLICY["driver_ensemble"].observables["end"][0], "converged": False}
    cert["converged"] = bool(last_change(cert) <= cert["tolerance"])
    cs = [float(v) for v in b3["c"]]
    se = float(np.std(lev, ddof=1) / np.sqrt(len(lev)))
    from .decisions import current, describe
    readings = {"spread": bool(last_change(cert) <= cert["tolerance"]), "standard_error": bool(se <= cert["tolerance"])}
    rule = current("ensemble_level")
    cert["converged"] = readings[rule]
    assessment = assess(cert, "driver_ensemble", "end")
    if rule == "standard_error":                             # the level is the replicas' mean, judged by its standard error
        tol = float(cert["tolerance"])
        assessment = {"verdict": "meets the policy" if se <= tol else "below the policy",
                      "reasons": [] if se <= tol else [f"the standard error {se:.2f} of the replicas' mean exceeds the policy's {tol:g} orders on the end"],
                      "notes": [f"judged by the standard error of the replicas' mean, {se:.2f} orders (decision ensemble_level = standard_error)"],
                      "method": assessment["method"]}
    return {"id": "3d_clamp_replicas", "decision": {"name": "ensemble_level", "in_force": rule, "certified": readings,
                                                     "text": describe("ensemble_level")},
            "item": f"3D hydrogen clamp: {len(lev)} replicas of 64 importance-sampled shots (four in the headroom and replica runs, four in the 400-sample bunching runs)",
            "where": "main text, Sec. on the 3D clamp; SM Appendix A1; the checks tdse3d_clamp_factor/hydrogen_*_eight_replicas", "certificate": cert,
            "assessment": assessment,
            "note": (f"levels {', '.join(f'H{v:.1f}' for v in lev)}: a spread of {last_change(cert):.1f} orders, as wide as the first four's; "
                     f"their mean H{float(np.mean(lev)):.1f} has a standard error of {se:.2f} orders; c = {', '.join(f'{v:.3f}' for v in cs)} "
                     f"(within {float(b3['c_max_abs_from_median']):.2f} of the median {float(b3['c_median']):.3f}): the single-atom end rises by "
                     "about 70 orders per decade of intensity at the level, so the level follows each replica's intensity tail "
                     "while c does not"),
            "reported_as": (f"c = {min(cs):.2f}-{max(cs):.2f} over {len(lev)} replicas; the level as "
                            + (f"certified by its mean's standard error ({se:.2f} orders; decision ensemble_level = standard_error)"
                               if rule == "standard_error" else "not certified")),
            "to_certify": ((f"certified by the standard error of the mean of its replicas ({se:.2f} orders against the policy's one); "
                            f"the spread of the replicas, {last_change(cert):.1f} orders, does not shrink with more replicas of this size")
                           if rule == "standard_error" else
                           ("not by more replicas of this size (eight spread as four did); the reading stated before the runs judges "
                            f"the replica spread, and the mean of the eight meets one order through its standard error ({se:.2f}): "
                            "the authors' reading (benchmarks.decisions, ensemble_level = standard_error) certifies it"))}


def _noble_gas_converged_plateau_item(s3: Mapping, r92: Mapping) -> dict:
    """The converged-plateau runs: xenon's second 3D replica of 48 importance-sampled shots per mean."""
    lev = [float(s3["level_replica1"]), float(s3["level"])]
    cert = {"parameter": "replica", "schedule": [1, 2], "observable": lev,
            "tolerance": POLICY["driver_ensemble"].observables["end"][0], "converged": False}
    cert["converged"] = bool(last_change(cert) <= cert["tolerance"])
    ar = r92["Ar"]["ensembles"]["1"]
    return {"id": "3d_noble_gas_clamp", "item": "3D clamp level and c of argon and xenon (native TDSE, output by the headroom; "
                                                "the headroom and replica runs and the converged-plateau runs)",
            "where": "SM Appendix A2; the checks tdse3d_clamp_factor/xenon_*_two_replicas", "certificate": cert,
            "assessment": assess(cert, "driver_ensemble", "end"),
            "note": (f"xenon: two replicas of 48 shots per mean, levels H{lev[0]:.2f} and H{lev[1]:.2f} (a spread of "
                     f"{last_change(cert):.2f} orders), c = {float(s3['c_replica1']):.3f} and {float(s3['c']):.3f}; argon: the ensemble ends are the "
                     f"floors of its fully depleted shots ({100 * ar['0.35']['floor_shots_weight_share']:.1f} and "
                     f"{100 * ar['0.5']['floor_shots_weight_share']:.1f} % of the weight), so its level and c are not determined by this measure"),
            "reported_as": "xenon's c from two replicas (1.42 and 1.48, inside the band of the single-mode models); argon's c not reported",
            "to_certify": "more shots per replica: two replicas of 96 shots per mean (the xenon, RMT and absorber runs of 2026-10-31), since no third replica "
                          "of 48 can bring the spread of these two (1.06 orders) under one order; for argon, a measure of the comb's end "
                          "that ignores the floor"}


def _noble_gas_xenon_rmt_item(r5: Mapping, r92: Mapping) -> dict:
    """The xenon, RMT and absorber runs: xenon's 3D replicas 3 and 4 of 96 importance-sampled shots per mean (twice the
    headroom and replica runs'), certified by the policy's spread rule for the larger replicas; the four replicas'
    shot-weighted mean with its standard error for the authors' decision ``ensemble_level``."""
    reps, four = r5["replicas"], r5["four_replicas"]
    lev = [float(reps["3"]["level"]), float(reps["4"]["level"])]
    cert = {"parameter": "replica", "schedule": [3, 4], "observable": lev,
            "tolerance": POLICY["driver_ensemble"].observables["end"][0], "converged": False}
    from .decisions import current, describe
    se = float(four["standard_error"])
    readings = {"spread": bool(last_change(cert) <= cert["tolerance"]), "standard_error": bool(se <= cert["tolerance"])}
    rule = current("ensemble_level")
    cert["converged"] = readings[rule]
    cs = [float(reps["3"]["c"]), float(reps["4"]["c"])]
    ar = r92["Ar"]["ensembles"]["1"]
    return {"id": "3d_noble_gas_clamp", "decision": {"name": "ensemble_level", "in_force": rule, "certified": readings,
                                                      "text": describe("ensemble_level")},
            "item": "3D clamp level and c of argon and xenon (native TDSE, output by the headroom; xenon's replicas 3 and 4 of 96 "
                    "shots per mean in the xenon, RMT and absorber runs)",
            "where": "main text, Sec. on the 3D clamp; SM Appendix A2; the checks tdse3d_clamp_factor/xenon_*_replicas_3_and_4 and xenon_level_certified_by_four_replicas", "certificate": cert,
            "assessment": assess(cert, "driver_ensemble", "end"),
            "note": (f"xenon: replicas 3 and 4 of 96 shots per mean at levels H{lev[0]:.3f} and H{lev[1]:.3f} (a spread of "
                     f"{last_change(cert):.2f} orders), c = {cs[0]:.3f} and {cs[1]:.3f}; with replicas 1 and 2 of 48 shots (H"
                     f"{float(four['levels']['1']):.2f} and H{float(four['levels']['2']):.2f}, c = 1.419 and 1.478) the four spread by "
                     f"{float(four['spread']):.2f} orders and their shot-weighted mean H{float(four['weighted_mean']):.2f} has a standard error "
                     f"of {se:.2f}: certified under both readings of the decision ensemble_level; argon: the ensemble ends are the floors "
                     f"of its fully depleted shots ({100 * ar['0.35']['floor_shots_weight_share']:.1f} and "
                     f"{100 * ar['0.5']['floor_shots_weight_share']:.1f} % of the weight), so its level and c are not determined by this measure"),
            "reported_as": (f"xenon's level H{sum(lev) / 2:.2f} (replicas 3 and 4, certified to one order) and c = {min(cs):.2f}-{max(cs):.2f} "
                            "(1.42-1.49 over the four replicas, inside the band of the single-mode models); argon's c not reported"),
            "to_certify": "xenon: done (the xenon, RMT and absorber runs of 2026-10-31); argon: a measure of the comb's end that ignores the floor"}


def _e25(v):
    return None if v is None else (float(v["25.0"]) if isinstance(v, dict) else float(v))


def _worst(confs: dict, field: str, a, b) -> tuple:
    ch = [(abs(_e25(c[field][str(b)]) - _e25(c[field][str(a)])), k) for k, c in confs.items()
          if field in c and _e25(c[field].get(str(a))) is not None and _e25(c[field].get(str(b))) is not None]
    return max(ch) if ch else (0.0, "")


def _thin_item(t: dict, certified: Optional[dict] = None) -> dict:
    """The thin-target observability record against its transverse shells (focal_nodes) and its shot nodes; with
    ``certified`` (``docs/data/observability_certified.json``) the table as now reported: 192 shells and
    importance-sampled shots, judged by the shells' last doubling and by the worst spread of the shot replicas."""
    tol = POLICY["macroscopic"].observables["end"][0]
    confs = t["configurations"]
    fn = sorted({int(k) for c in confs.values() for k in c["focal_nodes"]})
    d0 = int(t["defaults"]["focal_nodes"])
    w0, k0 = _worst(confs, "focal_nodes", d0, 2 * d0)
    c0 = confs[k0]
    cert = _series_cert("radial_shells", [d0, 2 * d0], [_e25(c0["focal_nodes"][str(d0)]), _e25(c0["focal_nodes"][str(2 * d0)])], tol)
    cert["point"] = k0
    first_ok = next((a for i, a in enumerate(fn[:-1]) if all(_worst(confs, "focal_nodes", x, y)[0] <= tol for x, y in zip(fn[i:], fn[i + 1:]))), None)
    steps = "; ".join(f"{a} to {b}: {_worst(confs, 'focal_nodes', a, b)[0]:.2f}" for a, b in zip(fn, fn[1:]))
    shot = sorted({int(k) for c in confs.values() for k in c.get("shot_nodes", {})})
    sp = [(a, b) for a in shot for b in shot if abs(b / a - 1.5) < 1e-9]
    shot_steps = "; ".join(f"{a} to {b}: {_worst(confs, 'shot_nodes', a, b)[0]:.2f}" for a, b in sp)
    ref = first_ok or fn[-1]
    off = max(abs(_e25(c["focal_nodes"][str(ref)]) - _e25(c["focal_nodes"][str(d0)])) for c in confs.values())
    note = (f"{len(confs)} configurations (0.35, 0.5 and 0.7 I_sat; BSV and coherent); the largest change of the recorded end per doubling "
            f"of the shells: {steps}; at {ref} shells the ends lie up to {off:.2f} orders from the reported ones (at {d0}); the shot nodes, "
            f"n to 1.5n: {shot_steps} (the policy for driver ensembles: one order)")
    a = assess(cert, "macroscopic", "end")
    if first_ok is not None:
        a["notes"].append(f"converged in the shells from {first_ok} (every later doubling moves the ends by at most {tol:g} order)")
    item = {"id": "observability_model", "item": "observability record: the thin-target macroscopic model (focal shells and shot nodes)",
            "where": "SM Table tab:observability and Sec. sm:observability", "certificate": cert, "assessment": a, "note": note,
            "first_converged": first_ok, "largest_offset": off, "default": d0,
            "reported_as": f"the ends at {d0} shells and {t['defaults']['n_nodes']} shot nodes, without a discretization uncertainty",
            "to_certify": (f"the ends at {first_ok} shells or more, with the shot-node spread as an uncertainty"
                           if first_ok is not None else "more shells")}
    if certified is None or "closed" not in certified.get("models", {}):
        return item
    shells = int(certified["shells"])                   # the table as reported
    w1, k1 = _worst(confs, "focal_nodes", shells, 2 * shells)
    shell_cert = _series_cert("radial_shells", [shells, 2 * shells],
                              [_e25(confs[k1]["focal_nodes"][str(shells)]), _e25(confs[k1]["focal_nodes"][str(2 * shells)])], tol)
    shell_cert["point"] = k1
    rows = certified["models"]["closed"]["configurations"]
    kw = max(rows, key=lambda k: rows[k]["bsv"]["spread_25"])
    rep_cert = dict(rows[kw]["bsv"]["certificate"])
    rep_cert["point"] = kw
    a_shell, a_rep = assess(shell_cert, "macroscopic", "end"), assess(rep_cert, "driver_ensemble", "end")
    reasons = [f"shells: {r}" for r in a_shell["reasons"]] + [f"shot replicas: {r}" for r in a_rep["reasons"]]
    n_max = max(r["bsv"]["n_shots"] for r in rows.values())
    unconv = sorted(k for k, r in rows.items() if not r["bsv"]["converged"])
    item.update({"certificates": {f"focal shells, {shells} to {2 * shells}": shell_cert, "shot replicas (largest spread)": rep_cert,
                                  f"the coarse grid, {d0} to {2 * d0} shells": cert},
                 "assessment": {"verdict": "meets the policy" if not reasons else "not converged", "reasons": reasons,
                                "notes": a_shell["notes"] + a_rep["notes"], "method": a_rep["method"]},
                 "certified_table": {"shells": shells, "replicas": int(certified["replicas"]), "max_shots": n_max,
                                     "largest_spread": float(rows[kw]["bsv"]["spread_25"]), "unconverged": unconv},
                 "reported_as": (f"the ends at {shells} shells with importance-sampled shots ({certified['replicas']} independent "
                                 f"replicas of up to {n_max} shots, whose 25 dB ends agree within {rows[kw]['bsv']['spread_25']:.2f} orders); "
                                 f"for comparison, the ends at {d0} shells and {t['defaults']['n_nodes']} midpoint nodes"),
                 "to_certify": "certified" if not reasons else f"the configurations whose replicas spread by more than one order: {', '.join(unconv)}"})
    return item


def _focused_item(f: dict, ident: str = "focusing_model", label: str = "focusing table: the focused macroscopic model (radial shells and z slices)",
                  where: str = "SM Table of uncertainties (R1, recorded end of an argon jet); SM Sec. sm:focusing", span_of: str = "|10 mbar",
                  geometry: Optional[dict] = None) -> dict:
    """The focused model of a focusing table: each configuration refined (shells and slices doubled together) until
    its end moves by at most the policy's 0.5 order."""
    tol = POLICY["macroscopic"].observables["end"][0]
    confs = f["configurations"]
    first = f"{f['defaults']['n_r']}x{f['defaults']['n_z']}"
    conv, offs, worst_first = 0, [], (0.0, "", None)
    for k, c in confs.items():
        lv = [(lev, _e25(v)) for lev, v in c["shells_slices"].items() if _e25(v) is not None]
        if len(lv) >= 2 and abs(lv[-1][1] - lv[-2][1]) <= tol:
            conv += 1
        if len(lv) >= 2:
            offs.append((abs(lv[-1][1] - lv[0][1]), k))
            ch = abs(lv[1][1] - lv[0][1])
            if ch > worst_first[0]:
                worst_first = (ch, k, lv)
    w, k0, lv0 = worst_first
    cert = _series_cert("radial_shells", [int(lv0[0][0].split("x")[0]), int(lv0[1][0].split("x")[0])], [lv0[0][1], lv0[1][1]], tol) if lv0 else None
    if cert:
        cert["point"] = k0
        cert["note"] = "shells and slices doubled together"
    a = assess(cert, "macroscopic", "end") if cert else {"verdict": "not certified", "reasons": ["no data"], "notes": [], "method": POLICY["macroscopic"].method}
    a["notes"].append(f"{conv} of {len(confs)} configurations converge (a doubling moves the end by at most {tol:g} order) within the levels run")
    off, k_off = max(offs) if offs else (0.0, "")

    def span(final):
        v = []
        for k, c in confs.items():
            if k.endswith("|BSV") and span_of in k:
                vals = [_e25(x) for x in c["shells_slices"].values() if _e25(x) is not None]
                if vals:
                    v.append(vals[-1] if final else vals[0])
        return (min(v), max(v)) if v else (float("nan"), float("nan"))
    (lo0, hi0), (lo1, hi1) = span(False), span(True)
    note = (f"{len(confs)} configurations, each refined until a "
            f"doubling moves its end by at most {tol:g} order: the first doubling from {first} moves it by up to {w:.2f} orders ({k0}); "
            f"the refined ends lie up to {off:.2f} orders from the reported ones ({k_off}); the BSV ends{' at 10 mbar' if '10 mbar' in span_of else ''} "
            f"span H{lo0:.1f}-{hi0:.1f} as reported and H{lo1:.1f}-{hi1:.1f} refined")
    phase = None
    if geometry:
        # the phase a slice of the default discretization spans at the highest reported BSV end: the Gouy term (q - 1)/z_R
        # at the focus times the slice length; beyond about one radian the midpoint sum over slices aliases
        z_r = math.pi * (geometry["waist_um"] * 1e-6) ** 2 / (geometry["wavelength_nm"] * 1e-9)
        q = hi0
        phase = (q - 1) / z_r * geometry["length_m"] / f["defaults"]["n_z"]
        a["notes"].append(f"a slice of the default {f['defaults']['n_z']} spans {phase:.1f} rad of the Gouy phase at H{q:.0f} "
                          f"((q - 1)/z_R at the focus, z_R = {1e6 * z_r:.0f} um): " + ("the midpoint sum over slices aliases" if phase > 1.0
                                                                                      else "the slices resolve the phase"))
    return {"id": ident, "item": label, "where": where, "certificate": cert, "phase_per_slice": phase,
            "assessment": a, "note": note, "n_converged": conv, "n_configurations": len(confs), "largest_offset": off,
            "span_reported": (lo0, hi0), "span_refined": (lo1, hi1),
            "reported_as": f"the ends at {first} shells and slices, with the node quadrature as their uncertainty",
            "to_certify": ("the ends at the refined levels" if conv == len(confs) else
                           "more shells and slices for the configurations that do not converge")}


def _mc_item(m: dict, rerun: Optional[dict]) -> dict:
    """The certification Monte Carlo against four seeds at n and 2n trials (the precision rule for its stated bound)."""
    n0 = int(m["setup"]["n_trials"])
    stated = float(m["max_relative_deviation_general"])
    base = {"id": "certification_mc", "item": "certification Monte Carlo (events needed for a 95 % certification)",
            "where": "main text (the certification budget) and the SM uncertainty table", "certificate": None,
            "reported_as": f"agreement with the closed form within {100 * stated:.0f} % ({n0} trials, one seed)"}
    runs = (rerun or {}).get("runs", [])
    seeds = sorted({r["seed"] for r in runs})
    ns = sorted({r["n_trials"] for r in runs})
    cases = sorted({(c["rho"], c["signal"], c["noise"]) for c in m["cases"]})
    complete = len(ns) >= 2 and len(seeds) >= 2 and all(
        sum(1 for r in runs if (r["rho"], r["signal"], r["noise"]) == c and r["n_trials"] == n) == len(seeds) for c in cases for n in ns)
    if not complete:
        return {**base, "assessment": {"verdict": "not certified", "method": "Monte Carlo", "notes": [],
                                       "reasons": [f"{n0} trials per case, one seed: no 2n run and no seed spread stored"]},
                "note": (f"{len(cases)} cases; the largest deviation between the simulated and predicted event numbers is "
                         f"{100 * stated:.1f} %, which one seed of {n0} trials does not bound"),
                "to_certify": "rerun with four seeds at n and 2n trials (docs/gen_audit_data.py certification_mc)"}
    dev = {}
    for c in cases:
        for n in ns:
            d = np.array([r["ratio"] / r["predicted_general"] - 1.0 for r in runs if (r["rho"], r["signal"], r["noise"]) == c and r["n_trials"] == n])
            dev[(c, n)] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size)))
    worst = {n: max(abs(dev[(c, n)][0]) for c in cases) for n in ns}
    bound = {n: max(abs(dev[(c, n)][0]) + 2 * dev[(c, n)][1] for c in cases) for n in ns}
    se = max(dev[(c, ns[-1])][1] for c in cases)
    cert = _series_cert("n_trials", ns, [worst[n] for n in ns], 0.02)
    cert["note"] = f"the largest |mean deviation| over the {len(cases)} cases, {len(seeds)} seeds per case"
    printed = round(stated, 2)                     # the papers print the bound in whole percent
    ok = cert["converged"] and bound[ns[-1]] <= printed + 1e-12
    reasons = [] if cert["converged"] else [f"the largest deviation moves by {last_change(cert):.3f} between {ns[0]} and {ns[-1]} trials"]
    if cert["converged"] and not ok:
        reasons.append(f"the bound mean + 2 SE reaches {100 * bound[ns[-1]]:.1f} %, above the printed {100 * printed:.0f} %")
    wc = max(cases, key=lambda c: abs(dev[(c, ns[-1])][0]))
    note = (f"{len(cases)} cases, {len(seeds)} seeds at {ns[0]} and {ns[-1]} trials: the largest mean deviation is {100 * worst[ns[0]]:.1f} % and "
            f"{100 * worst[ns[-1]]:.1f} % ({wc[1]} signal, {wc[2]} noise, rho = {wc[0]:g}); with two standard errors "
            f"{100 * bound[ns[-1]]:.1f} % at {ns[-1]} trials (largest standard error {100 * se:.1f} %)")
    return {**base, "certificate": cert, "bound": bound[ns[-1]], "largest_mean_deviation": worst[ns[-1]], "largest_se": se,
            "assessment": {"verdict": "meets the policy" if ok else "below the policy", "method": "Monte Carlo", "reasons": reasons,
                           "notes": [f"the precision rule supports {supported_decimals(cert)} decimals of the deviation"]},
            "note": note, "to_certify": "certified" if ok else "more trials or seeds"}


def _focusing_tables_item(foc: dict, a800: Optional[dict], a1600: Optional[dict]) -> list:
    """The focusing tables as the papers now report them: every end of docs/data/clamp_focusing.json carries the
    certificate of a doubling of the shells and slices; the adaptive refinements of the audit data
    (docs/gen_audit_data.py) show how far the ends move beyond it."""
    tol = POLICY["macroscopic"].observables["end"][0]
    items = []
    for ident, label, where, ends, disc, adapt in (
            ("focusing_model", "focusing table at 800 nm: the focused model with the phase integrated within each slice",
             "SM Tables tab:focusing800 and tab:spectrometer; main text (the recorded end of an argon jet)",
             {f"{m}|{k}": v for m, t in foc["observability_800nm"].items() for k, v in t["ends"].items()},
             (foc.get("discretization") or {}).get("800nm"), a800),
            ("focusing_1600", "focusing table at 1600 nm (4 um waist, 60 um medium): the focused model with the phase integrated within each slice",
             "SM Tables tab:focusing1600 and tab:spectrometer; main text (the experiment-facing geometry)",
             foc["experiment_facing_1600nm"]["ends"], (foc.get("discretization") or {}).get("1600nm"), a1600)):
        certs = {k: v["certificate"] for k, v in ends.items() if isinstance(v, dict) and v.get("certificate")
                 and all(x is not None for x in v["certificate"]["observable"])}
        if not certs:
            continue
        bad = {k: c for k, c in certs.items() if not c["converged"]}
        worst_k = max(certs, key=lambda k: abs(certs[k]["observable"][-1] - certs[k]["observable"][0]))
        worst = certs[worst_k]
        n, nb = len(certs), len(bad)
        a = {"verdict": "meets the policy" if not bad else "not converged", "method": POLICY["macroscopic"].method, "notes": [],
             "reasons": ([] if not bad else [f"{nb} of {n} ends move by more than {tol:g} order when the shells and slices are doubled "
                                             f"to {disc}: " + ", ".join(f"{k} ({c['observable'][0]:.1f} to {c['observable'][1]:.1f})"
                                                                       for k, c in sorted(bad.items())[:6])
                                             + (", ..." if nb > 6 else "")])}
        measures = _load("focused_end_measures.json")                 # other end measures on the same tables
        table = "800nm" if ident == "focusing_model" else "1600nm"
        if measures and table in measures.get("summary", {}):
            sm = measures["summary"][table]
            a["notes"].append(f"other end measures on these ends (docs/focused_end_measures.py): the falling envelope converges "
                              f"{sm['falling_envelope']['converged']} of {sm['falling_envelope']['of']}, the mean crossing over "
                              f"20-30 dB {sm['band']['converged']} (largest change {sm['band']['largest_change']:.1f} orders, against "
                              f"{sm['crossing']['largest_change']:.1f} for the crossing): no end measure converges the table")
        if adapt:
            conv = sum(1 for c in adapt["configurations"].values()
                       if len([v for v in c["shells_slices"].values() if v]) >= 2
                       and abs([v for v in c["shells_slices"].values() if v][-1]["25.0"] - [v for v in c["shells_slices"].values() if v][-2]["25.0"]) <= tol)
            a["notes"].append(f"the audit's adaptive refinement (closed shell, one spatial mode) converges {conv} of {len(adapt['configurations'])} "
                              "configurations; those that do not cross a shelf of the spectrum at -25 dB, where the end jumps by orders")
        items.append({"id": ident, "item": label, "where": where, "certificate": worst, "assessment": a,
                      "n_converged": n - nb, "n_configurations": n, "discretization": disc,
                      "note": (f"{n} ends at {disc}, each certified against half the shells and slices: {n - nb} converge (at most {tol:g} order); "
                               f"the largest change is {abs(worst['observable'][-1] - worst['observable'][0]):.1f} orders ({worst_k}); the "
                               f"midpoint sum over slices aliases the Gouy phase, so the slices are integrated exactly"),
                      "reported_as": "the tabulated ends, an unconverged one marked with a dagger",
                      "to_certify": "certified" if not bad else "more shells and slices; the end measures tested "
                                                                "(falling envelope, threshold band) do not converge the table"})
    return items


def replica_certificate(means: Mapping, mean: str) -> dict:
    """The certificate of an importance-stratified ensemble end from its independent replicas (the Qprop noble-gas runs
    of 2026-10-03): the change judged is the replica spread; replicas with identical ends are not independent and cannot
    certify."""
    reps = [float(x) for x in means[mean]["replica_ends"]]
    tol = POLICY["driver_ensemble"].observables["end"][0]
    cert = {"parameter": "replica", "schedule": list(range(1, len(reps) + 1)), "observable": reps, "tolerance": tol,
            "method": "driver_ensemble", "policy_observable": "end",
            "note": f"the ensemble end at {mean} I_sat by replica (importance-stratified nodes, the Qprop noble-gas runs)"}
    if len(reps) >= 2 and len(set(reps)) == 1:
        cert["invalid"] = (f"the {len(reps)} replicas at {mean} I_sat have identical ends ({reps[0]:.9f}): independent samples "
                           "would differ, so the replicas are not independent and no spread is measured")
        cert["converged"] = False
    else:
        cert["converged"] = bool(last_change(cert) <= tol)
    return cert


def _replica_item(h: Mapping) -> dict:
    certs = {m: replica_certificate(h["means"], m) for m in h["means"]}
    worst = max((c for c in certs.values() if not c.get("invalid")), key=last_change)
    spreads = ", ".join(f"{m}: {'identical' if c.get('invalid') else f'{last_change(c):.1f}'}" for m, c in certs.items())
    return {"id": "importance_replicas_3d", "item": "3D hydrogen ensemble with importance-stratified nodes (the Qprop noble-gas runs of 2026-10-03): the replica spread",
            "where": "SM Appendix A1; the checks tdse3d_clamp_factor/importance_* and the_3d_extension_is_largest_at_the_lowest_mean",
            "certificate": worst, "assessment": assess(worst, "driver_ensemble", "end"),
            "spreads": {m: (None if c.get("invalid") else last_change(c)) for m, c in certs.items()},
            "note": (f"replica spreads of the ends (orders) by mean intensity / I_sat: {spreads}; the two replicas at 0.35 have "
                     f"identical ends, so they are not independent; the level ({h['summary']['level']:.1f}) and c "
                     f"({h['summary']['c']:.3f}) use the combined ends at 0.35 and 0.50"),
            "reported_as": "the importance-stratified c inside the node band (1.23-1.31 at the two means), with the replica spread",
            "to_certify": ("superseded by the four independent replicas of the headroom and replica runs (the item 3d_clamp_replicas), whose "
                           "level does not certify either")}


def _noble_gas_headroom_item(r92: Mapping) -> dict:
    """The 3D clamp of argon and xenon with the output sampled by the headroom (the headroom and replica runs of
    2026-10-15): one replica of 48 importance-sampled shots per mean (the second was held; the converged-plateau runs
    runs it for xenon)."""
    xe, ar = r92["Xe"]["ensembles"]["1"], r92["Ar"]["ensembles"]["1"]
    lev = xe.get("level")
    cert = {"parameter": "replica", "schedule": [1], "observable": [float(lev) if lev is not None else float("nan")],
            "tolerance": POLICY["driver_ensemble"].observables["end"][0], "converged": False}
    return {"id": "3d_noble_gas_clamp", "item": "3D clamp level and c of argon and xenon (native TDSE, output by the headroom, the headroom and replica runs)",
            "where": "SM Appendix A2; the check tdse3d_clamp_factor/xenon_c_in_the_band_with_the_output_by_the_headroom",
            "certificate": cert, "assessment": assess(cert, "driver_ensemble", "end"),
            "note": (f"xenon: one replica of 48 shots per mean, level {lev:.1f}, c = {xe['c']:.2f} [{xe['c_interval'][0]:.2f}, "
                     f"{xe['c_interval'][1]:.2f}] (bootstrap); argon: the ensemble ends are the floors of its fully depleted shots "
                     f"({100 * ar['0.35']['floor_shots_weight_share']:.1f} and {100 * ar['0.5']['floor_shots_weight_share']:.1f} % of the "
                     "weight carry the spectrum at the -25 dB level), so its level and c are not determined by this measure")
            if xe.get("c") is not None else "xenon's ensemble ends are not both ok",
            "reported_as": "xenon's c with its bootstrap interval, one replica; argon's c not reported",
            "to_certify": "xenon's second replica (the converged-plateau runs of 2026-10-22); for argon, a measure of the comb's end that ignores the floor"}


def _noble_gas_item(r11: Mapping) -> dict:
    """The 3D clamp of argon and xenon (the native 3D TDSE runs of 2026-10-09): one replica of 48 importance-sampled
    shots per mean."""
    xe = r11["Xe"]
    lev = xe.get("level")
    cert = {"parameter": "replica", "schedule": [1], "observable": [float(lev) if lev is not None else float("nan")],
            "tolerance": POLICY["driver_ensemble"].observables["end"][0], "converged": False}
    return {"id": "3d_noble_gas_clamp", "item": "3D clamp level and c of argon and xenon (native TDSE, the native 3D TDSE runs)",
            "where": "SM Appendix A2; the check tdse3d_clamp_factor/xenon_c_in_the_band_from_one_replica_of_48_shots",
            "certificate": cert, "assessment": assess(cert, "driver_ensemble", "end"),
            "note": (f"xenon: one replica of 48 shots per mean, level {lev:.1f}, c = {xe['c']:.2f} [{xe['c_interval'][0]:.2f}, "
                     f"{xe['c_interval'][1]:.2f}] (bootstrap); argon: the ensemble ends lie at the output Nyquist order H110 "
                     "(220 samples per cycle), so its level and c are not determined") if xe.get("c") is not None else
                    "the ensemble ends of both atoms are capped at the output Nyquist order",
            "reported_as": "xenon's c with its bootstrap interval, provisional; argon's c not reported",
            "to_certify": ("two replicas of 48 importance-sampled shots per mean for each atom with the output sampled by the "
                           "headroom of the cutoff, until the replica spread is below one order (the headroom and replica runs)")}


def _load(name):
    p = DOCS_DATA / name
    return json.loads(p.read_text()) if p.exists() else None


def audit() -> list:
    """The expensive numbers of the papers, certified or flagged from their stored convergence data.
    Each item: what it is, where the papers state it, the certificate built from the stored data, the policy verdict,
    how the papers report it, and what would certify it."""
    items = []
    ref = Path(__file__).resolve().parent / "data" / "tdse3d_hydrogen.json"
    if ref.exists():
        nc = json.loads(ref.read_text())["node_convergence_clamp"]
        nodes = ("16", "24", "32", "48")
        lev = [float(nc["levels"][k]) for k in nodes]
        cs = [float(nc["c"][k]) for k in nodes]
        cert = {"parameter": "n_nodes", "schedule": [int(k) for k in nodes], "observable": lev,
                "tolerance": POLICY["driver_ensemble"].observables["end"][0], "converged": False}
        cert["converged"] = last_change(cert) <= cert["tolerance"]
        items.append({"id": "3d_clamp_nodes", "item": "3D hydrogen clamp level and factor c against the node number (the trajectory-level runs of 2026-09-26)",
                      "where": "main text, Sec. on the 3D clamp; SM uncertainty tables; SM Appendix A1", "certificate": cert,
                      "assessment": assess(cert, "driver_ensemble", "end"),
                      "note": (f"the level (mean of the ends at 0.35 and 0.5 I_sat) moves {abs(lev[1] - lev[0]):.1f}, {abs(lev[2] - lev[1]):.1f} and "
                               f"{abs(lev[3] - lev[2]):.1f} orders over 16, 24, 32 and 48 nodes; c = {', '.join(f'{x:.3f}' for x in cs)}: "
                               f"{max(cs[1:]) - min(cs[1:]):.3f} over 24-48 nodes, {max(cs) - min(cs):.3f} with 16"),
                      "reported_as": "a band: c = 1.26-1.30 over 24-48 nodes (1.33 with 16); single ends spread 7-13 orders",
                      "to_certify": ("run in the headroom and replica runs and the 400-sample bunching runs: replicas of 64 importance-sampled "
                                     "shots per mean do not certify the level (item 3d_clamp_replicas)")})
    r4 = Path(__file__).resolve().parent / "data" / "long_runs/2026-10-03_qprop_noble_gases.json"
    if r4.exists():
        items.append(_replica_item(json.loads(r4.read_text())["hydrogen_importance"]))
    r9 = Path(__file__).resolve().parent / "data" / "long_runs/2026-10-15_headroom_replicas.json"
    d9 = json.loads(r9.read_text()) if r9.exists() else None
    rs = Path(__file__).resolve().parent / "data" / "long_runs/2026-10-22_converged_plateau.json"
    ds = json.loads(rs.read_text()) if rs.exists() else None
    if ds is not None and ds.get("stage_b", {}).get("b3"):         # the converged-plateau runs: eight replicas
        items.append(_replicas_converged_plateau_item(ds["stage_b"]["b3"]))
    elif d9 is not None:                                          # the headroom and replica runs
        items.append(_replicas_headroom_item(d9["r8_7"]))
    r7 = Path(__file__).resolve().parent / "data" / "long_runs/2026-10-09_native_tdse3d.json"
    r11 = Path(__file__).resolve().parent / "data" / "long_runs/2026-10-31_xenon_rmt_absorbers.json"
    d11 = json.loads(r11.read_text()) if r11.exists() else None
    if d9 is not None and d11 is not None and d11.get("r11_5"):  # xenon's replicas 3 and 4
        items.append(_noble_gas_xenon_rmt_item(d11["r11_5"], d9["r9_2"]))
    elif d9 is not None and ds is not None and ds.get("s3"):      # xenon's second replica
        items.append(_noble_gas_converged_plateau_item(ds["s3"], d9["r9_2"]))
    elif d9 is not None:
        items.append(_noble_gas_headroom_item(d9["r9_2"]))
    elif r7.exists():
        items.append(_noble_gas_item(json.loads(r7.read_text())["r7_11"]))
    n = _load("node_scan.json")
    if n:
        it = _sfa_item(n, _load("../long_runs/2026-09-26_hydrogen_ensembles_3d/data/b3_nodes.json"))
        items.append(_sfa_nodes_headroom(it, d9["r8_8"]) if d9 is not None else it)
    c = _load("convergence.json")
    if c:
        it = _fock_item(c)
        if it is not None:
            items.append(it)
    o = _load("audit_observability.json")
    if o is not None:
        if "thin" in o:
            items.append(_thin_item(o["thin"], _load("observability_certified.json")))
        foc = _load("clamp_focusing.json")
        certified = foc is not None and any(isinstance(v, dict) and v.get("certificate")
                                            for v in foc["experiment_facing_1600nm"]["ends"].values())
        if certified:
            items.extend(_focusing_tables_item(foc, o.get("focused"), o.get("focused_1600")))
        if "focused" in o and not certified:
            items.append(_focused_item(o["focused"], geometry={"wavelength_nm": 800.0, "waist_um": 30.0, "length_m": 1e-3}))
        if "focused_1600" in o and not certified:
            items.append(_focused_item(o["focused_1600"], "focusing_1600", "experiment-facing focusing table (1600 nm, 4 um waist, 60 um medium)",
                                       "SM Table tab:focusing1600 and Sec. sm:focusing", span_of="|",
                                       geometry={"wavelength_nm": 1600.0, "waist_um": 4.0, "length_m": 60e-6}))
    elif _load("observability.json") is not None:
        items.append({"id": "observability_model", "item": "observability record: the thin-target macroscopic model",
                      "where": "SM Fig. sm_observability", "certificate": None,
                      "assessment": {"verdict": "not certified", "reasons": ["no stored variation of the radial shells or z slices"],
                                     "notes": [], "method": POLICY["macroscopic"].method},
                      "note": "the stored results vary the end criterion (20-40 dB), the pressure, the length and the plasma, not the discretization",
                      "reported_as": "ends per configuration, without a discretization uncertainty",
                      "to_certify": "rerun with the shells and slices doubled (docs/gen_audit_data.py observability)"})
    m = _load("certification_mc.json")
    if m is not None:
        items.append(_mc_item(m, _load("audit_certification_mc.json")))
    return items
