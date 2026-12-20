# SPDX-License-Identifier: MIT
"""Reporting: the validation report of a release, the evidence change log between releases, the evidence tables of the
papers and the check dashboard.

* :func:`check_dashboard` gives one row per check of a suite: its record, kind and evidence class; its status (passed,
  failed, skipped, unconverged) with the reason; the reproduction protocol that judges it, with that protocol's
  verdict; the comparison protocol of an IC or XR check, with its code and tolerance; and the directions
  and the levels of the model hierarchy that the check's record serves.  Its keyword filters, and
  :func:`filter_checks`, select rows by direction, level, evidence class and status.
* :func:`claim_table` gives, per claim of the papers, the value, the budget behind it (the last change of its
  certificates, the budget registered with a prediction, or the criterion of a check), the classes of its passing
  evidence, its certificates and its verdict.  :func:`capability_table` gives, per question of the question layer,
  the direction, the stored certificate, the passing checks by class, the failing checks and the predictions.
* :func:`library_metrics` computes the metrics of the evidence for the release.
* :func:`evidence_changelog` writes the change log over the stored snapshots (``docs/evidence``): per step between
  releases, the nodes added and removed, the checks whose class, status or verdict changed, the values that moved
  beyond the rounding level, and every claim that changed, with the evidence of the claim that changed with it.
* :func:`validation_report` writes one self-contained HTML page (inline style and script, no external assets) with all
  of the above, the datasets with their protocol outcomes, the independent-code comparisons with their tolerances, the
  certificates and their audit, the predictions with their calibration, the statistical protocols, the gaps, the
  watch-list, the acquisition registry, the plugins with their manifests and the evidence classes
  of their records beside the built-in models (plugin API 1.0), the change since the previous
  release, and the check dashboard with filters.

``docs/validation_report.html`` and ``docs/evidence_changelog.md`` are regenerated for every release and kept current by
tests; every release also stores its snapshot of the evidence graph.
"""
from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Mapping, Optional, Sequence

__all__ = ["check_dashboard", "filter_checks", "claim_table", "capability_table", "library_metrics", "METRICS",
           "stored_snapshots", "previous_snapshot", "changelog_step", "evidence_changelog", "validation_report",
           "REPORT_PATH", "CHANGELOG_PATH"]

_REPO = Path(__file__).resolve().parents[3]
REPORT_PATH = _REPO / "docs" / "validation_report.html"
CHANGELOG_PATH = _REPO / "docs" / "evidence_changelog.md"
#: The plugin catalogue of the checkout (written by docs/gen_plugin_catalogue.py; plugin API 1.0).
PLUGIN_CATALOGUE_PATH = _REPO / "docs" / "data" / "plugin_catalogue.json"

#: the metrics of the evidence: key and metric
METRICS = (
    ("rd_datasets", "RD datasets (measured data with a protocol)"),
    ("ic_checks", "IC checks"),
    ("mi_share", "MI share of checks"),
    ("engines_ic", "Engines with an independent-implementation comparison"),
    ("certified_expensive", "Expensive results of the papers with certificates"),
    ("claims_bound", "Claims of the manuscript bound to the evidence graph"),
    ("predictions", "Registered predictions (scored)"),
    ("coverage_68", "Coverage of the 68 % intervals in synthetic tests"),
    ("preregistered", "Reproductions with pre-registered protocols"),
)


# ------------------------------------------------------------------------------------------------------------ helpers
def _vkey(version: str) -> tuple:
    return tuple(int(x) if x.isdigit() else -1 for x in re.split(r"[.]", str(version)))


def _num(x, digits: int = 4) -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return str(v)
    if v == 0:
        return "0"
    if abs(v) >= 1e5 or abs(v) < 1e-3:
        return f"{v:.{digits - 1}e}"
    return f"{v:.{digits}g}"


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _graph(suite, graph):
    if graph is not None:
        return graph
    from .evidence import build_graph
    return build_graph(suite)


def _context():
    """The directions and the levels of the model hierarchy that each record serves, and the directions of single checks
    of library records (``evidence_gates.DIRECTION_CHECKS``)."""
    from ..hierarchy import get_level, list_levels
    from ..questions import get_question, list_questions
    from .evidence_gates import DIRECTION_CHECKS, DIRECTION_RECORDS
    rec_dirs: dict = {}
    for d, recs in DIRECTION_RECORDS.items():
        for r in recs:
            rec_dirs.setdefault(r, set()).add(d)
    for q in list_questions(with_evidence=False):
        for r in get_question(q["name"]).evidence:
            rec_dirs.setdefault(r, set()).add(q["direction"])
    rec_levels: dict = {}
    for lid in list_levels():
        for r in get_level(lid).records:
            rec_levels.setdefault(r, set()).add(lid)
    return rec_dirs, dict(DIRECTION_CHECKS), rec_levels


# ---------------------------------------------------------------------------------------------------- the dashboard
def filter_checks(rows: Sequence[Mapping], *, direction: Optional[str] = None, level: Optional[str] = None,
                  evidence_class: Optional[str] = None, status: Optional[str] = None) -> list:
    """The rows of :func:`check_dashboard` that serve ``direction`` and ``level`` and have the evidence class and status."""
    def ok(row):
        return ((direction is None or direction in row["directions"]) and (level is None or level in row["levels"])
                and (evidence_class is None or row["evidence_class"] == evidence_class)
                and (status is None or row["status"] == status))
    return [dict(r) for r in rows if ok(r)]


def check_dashboard(suite: Mapping, *, direction: Optional[str] = None, level: Optional[str] = None,
                    evidence_class: Optional[str] = None, status: Optional[str] = None) -> list:
    """One row per check: id, record, kind, evidence class, status and its reason, known failure, computed value,
    criterion, the reproduction protocol and its verdict, the code and tolerance of an IC or XR comparison, and the
    directions and hierarchy levels of the check's record; filtered by the keywords."""
    from .certificate_policy import check_status
    from .dashboard import evidence_class as _cls
    from .independent_codes import CODES, comparison_protocols
    from .protocols import PROTOCOLS, protocol_for_check, protocol_outcome
    from .validation import KNOWN_FAILURES
    rec_dirs, check_dirs, rec_levels = _context()
    prots = comparison_protocols()
    verdicts = {name: protocol_outcome(p, suite)["verdict"] for name, p in PROTOCOLS.items()}
    rows = []
    for r in suite["results"]:
        cid = f"{r.benchmark}/{r.check}"
        st, why = check_status(r)
        rp = protocol_for_check(r.benchmark, r.check)
        cp = prots.get(cid)
        dirs = set(rec_dirs.get(r.benchmark, ())) | ({check_dirs[cid]} if cid in check_dirs else set())
        rows.append({"id": cid, "record": r.benchmark, "check": r.check, "kind": getattr(r, "kind", "") or "",
                     "evidence_class": _cls(r), "status": st, "reason": why, "known_failure": (r.benchmark, r.check) in KNOWN_FAILURES,
                     "computed": None if r.computed is None else float(r.computed), "expected": str(r.expected or ""),
                     "protocol": rp.name if rp else "", "protocol_verdict": verdicts.get(rp.name, "") if rp else "",
                     "code": (CODES[cp.code].name if cp.code in CODES else cp.code) if cp else "",
                     "tolerance": cp.tolerance if cp else "", "directions": sorted(dirs),
                     "levels": sorted(rec_levels.get(r.benchmark, ()))})
    return filter_checks(rows, direction=direction, level=level, evidence_class=evidence_class, status=status)


# --------------------------------------------------------------------------------------------- the evidence tables
def claim_table(suite: Mapping) -> list:
    """Per claim of the papers: value, unit, budget, the classes of its passing evidence, its certificates (parameter,
    schedule, last change, converged), verdict and reasons.  The budget is the registered budget of a prediction
    (one-sigma sides of its statistical, numerical and detector terms; summed systematic ranges), else the largest last
    change of the claim's certificates, else the criterion of the check the value is read from; a count is exact."""
    from .certificate_policy import last_change
    from .claims import CLAIMS, claim_verdict, load_certificate
    from .predictions import _sides, project_registry
    cmap = {f"{r.benchmark}/{r.check}": r for r in suite["results"]}
    ents = None
    rows = []
    for c in CLAIMS:
        v = claim_verdict(c, suite)
        kind, ref = c.source
        qs = list(dict.fromkeys(([ref] if kind == "certificate" else []) + list(c.certificates)))
        certs = []
        for q in qs:
            rec = load_certificate(q)
            if rec is None:
                certs.append({"question": q, "stored": False})
                continue
            for x in rec["certificates"]:
                certs.append({"question": q, "stored": True, "parameter": x.get("parameter"), "schedule": list(x.get("schedule", [])),
                              "last_change": last_change(x), "tolerance": x.get("tolerance"), "converged": bool(x.get("converged"))})
        budget = ""
        if kind == "prediction":
            from .claims import prediction_ref
            ents = ents if ents is not None else project_registry().entries()
            pid = prediction_ref(ref, ents)                  # an id prefix, or live:<question>
            hit = [e for e in ents if e["id"] == pid]
            if len(hit) == 1:
                sl, sh, rl, rh = _sides(hit[0]["registration"].get("budget") or {})
                budget = f"registered budget: sigma -{_num(sl, 3)}/+{_num(sh, 3)}; ranges -{_num(rl, 3)}/+{_num(rh, 3)}"
        elif any(x.get("stored") for x in certs):
            budget = "certificate change " + _num(max(x["last_change"] for x in certs if x.get("stored")), 3)
        elif kind == "check":
            budget = f"criterion: {cmap[ref].expected}" if ref in cmap else ""
        elif kind == "count":
            budget = "exact (a count)"
        rows.append({"id": c.id, "text": c.text, "location": c.location, "macro": c.macro, "value": v["value"], "unit": c.unit,
                     "budget": budget, "classes": dict(sorted(v["classes"].items())), "certificates": certs,
                     "verdict": v["verdict"], "reasons": list(v["reasons"])})
    return rows


def capability_table(suite: Mapping, graph=None) -> list:
    """Per question (capability): direction, whether it is certifiable, its evidence records, the passing checks by class,
    the failing checks, the stored certificate (value, units, converged, largest last change) and the predictions."""
    from .certificate_policy import last_change
    from .claims import load_certificate
    from .evidence import evidence_for
    g = _graph(suite, graph)
    rows = []
    for qid, n in sorted(g.of_kind("capability").items(), key=lambda kv: (kv[1]["direction"], kv[0])):
        ev = evidence_for(g, qid)
        name = qid.split(":", 1)[1]
        rec = load_certificate(name)
        cert = None
        if rec is not None:
            cs = rec["certificates"]
            cert = {"value": rec["value"], "units": rec["units"], "converged": bool(cs) and all(x["converged"] for x in cs),
                    "last_change": max((last_change(x) for x in cs), default=None), "library_version": rec["library_version"]}
        rows.append({"question": name, "direction": n["direction"], "certifiable": bool(n["certifiable"]),
                     "records": list(n["evidence_records"]), "checks_by_class": dict(sorted(ev["checks_by_class"].items())),
                     "failing": list(ev["failing_checks"]), "certificate": cert, "predictions": dict(sorted(ev["predictions"].items()))})
    return rows


# ----------------------------------------------------------------------------------------------------- the metrics
def _engine_coverage() -> dict:
    """The engines of the cross-check registry (``crosschecks``) that an IC comparison protocol names, by module."""
    from .crosschecks import CROSSCHECKS, ENGINE_MODULES
    from .independent_codes import comparison_protocols
    named = sorted({m for p in comparison_protocols().values() if p.evidence_class == "IC" for m in p.engines})
    registry = sorted(set(ENGINE_MODULES) | set(CROSSCHECKS))
    covered = [e for e in registry if any(m == e or m.startswith(e + ".") for m in named)]
    return {"registry": registry, "covered": covered, "named": named}


def library_metrics(suite: Mapping, graph=None) -> list:
    """The metrics of the evidence: key, metric and its value with its basis."""
    from ..expdata.uqdata import list_datasets
    from .certificate_policy import audit, check_status
    from .dashboard import evidence_counts
    from .predictions import project_registry
    from .protocols import PROTOCOLS
    g = _graph(suite, graph)
    n = len(suite["results"])
    ev = evidence_counts(suite)
    ic = [r for r in suite["results"] if _cls_of(r) == "IC"]
    ic_pass = sum(check_status(r)[0] == "passed" for r in ic)
    shipped = set(list_datasets())
    rd = sorted({p.dataset for p in PROTOCOLS.values() if p.dataset in shipped})
    eng = _engine_coverage()
    items = audit()
    met = [it["id"] for it in items if (it.get("assessment") or {}).get("verdict") == "meets the policy"]
    claims = g.of_kind("claim")
    supported = sum(v["verdict"] == "supported" for v in claims.values())
    ents = project_registry().entries()
    cov = [r for r in suite["results"] if r.benchmark == "statistical_protocols" and r.check != "node_certificate_bounds_the_error_where_the_policy_is_met"]
    pre = sum(p.registered_before_data for p in PROTOCOLS.values())
    now = {
        "rd_datasets": f"{len(rd)} ({', '.join(rd)}); {_acquisition_summary()}",
        "ic_checks": f"{len(ic)} ({ic_pass} passing)",
        "mi_share": f"{100 * ev['MI'] / n:.0f} % ({ev['MI']} of {n})" if n else "—",
        "engines_ic": (f"{100 * len(eng['covered']) / len(eng['registry']):.0f} % ({len(eng['covered'])} of the {len(eng['registry'])} engines "
                       f"of the cross-check registry: {', '.join(eng['covered'])})"),
        "certified_expensive": f"{len(met)} of {len(items)} audited numbers meet the policy ({', '.join(met) or 'none'})",
        "claims_bound": f"{len(claims)} claims, {supported} supported",
        "predictions": f"{len(ents)} ({sum(1 for e in ents if e['scores'])})",
        "coverage_68": ((f"measured in {len(cov)} families; the largest deviation of an observed coverage from its nominal rate is "
                         f"{max(float(r.computed) for r in cov):.3f} ({'within' if max(float(r.computed) for r in cov) <= 0.05 else 'outside'} "
                         f"0.05)") if cov else "not measured"),
        "preregistered": f"{pre} of {len(PROTOCOLS)} (registered after the data: {', '.join(k for k, p in PROTOCOLS.items() if not p.registered_before_data) or 'none'})",
    }
    return [{"key": k, "metric": m, "now": now[k]} for k, m in METRICS]


def _brk(x) -> str:
    """An identifier, escaped, that may break after its underscores (narrow screens)."""
    return _e(x).replace("_", "_<wbr>")


def _acquisition_summary() -> str:
    """The acquisition registry in one line."""
    from .acquisition import TARGETS
    req = sum(1 for t in TARGETS if {"request", "announce"} & set(t.routes))
    return f"{len(TARGETS)} acquisition targets, {req} with a request or announcement prepared (generated, not sent)"


def _cls_of(r) -> str:
    from .dashboard import evidence_class
    return evidence_class(r)


# ------------------------------------------------------------------------------------------------ the change log
def stored_snapshots(directory=None, *, current_names: bool = True) -> list:
    """The stored snapshots of the evidence graph (``docs/evidence/snapshot_<version>.json``), oldest first, their
    checks named as the library names them now (:func:`_current_check_name`) unless ``current_names=False``."""
    from .evidence import SNAPSHOT_DIR
    d = Path(directory or SNAPSHOT_DIR)
    snaps = [json.loads(p.read_text()) for p in d.glob("snapshot_*.json")] if d.exists() else []
    snaps = sorted(snaps, key=lambda s: _vkey(s["version"]))
    return [_with_current_names(s) for s in snaps] if current_names else snaps


def _current_check_name(node: str) -> str:
    """A snapshot's node under the name the library gives it now: a check renamed or moved to another record
    (``ultrafastq.data.renamed()``, its checks and records) takes its current name; other nodes keep theirs."""
    if not node.startswith("check:"):
        return node
    from ..data import renamed
    table = renamed()
    key = node.split(":", 1)[1]
    if key in table["checks"]:
        return "check:" + table["checks"][key]
    rec, chk = key.split("/", 1)
    new = table["records"].get(rec)
    return f"check:{new}/{chk}" if isinstance(new, str) else node


def _with_current_names(snap: Mapping) -> dict:
    """A snapshot with its nodes named as :func:`_current_check_name` names them."""
    return {**snap, "nodes": {_current_check_name(k): v for k, v in snap["nodes"].items()}}


def previous_snapshot(version: str, directory=None) -> Optional[dict]:
    """The latest stored snapshot of a release before ``version``."""
    older = [s for s in stored_snapshots(directory) if _vkey(s["version"]) < _vkey(version)]
    return older[-1] if older else None


def _released_versions() -> list:
    p = _REPO / "CHANGELOG.md"
    if not p.exists():
        return []
    return sorted({m.group(1) for m in re.finditer(r"^## \[(\d+\.\d+\.\d+)\]", p.read_text(encoding="utf-8"), re.M)}, key=_vkey)


def _claim_support(claim_id: str, nodes: Mapping) -> Optional[list]:
    """The evidence nodes of a claim, from its registration in ``benchmarks.claims``, present in ``nodes`` (None for a
    count claim, whose evidence is the whole suite)."""
    from .claims import CLAIMS
    c = next((x for x in CLAIMS if x.id == claim_id), None)
    if c is None:
        return []
    if c.source[0] == "count":
        return None
    ids = {f"check:{x}" for x in c.checks} | {f"certificate:{q}" for q in c.certificates}
    if c.source[0] == "certificate":
        ids.add(f"certificate:{c.source[1]}")
    elif c.source[0] == "check":
        ids.add(f"check:{c.source[1]}")
    ids |= {k for k in nodes if any(k.startswith(f"check:{rec}/") for rec in c.records)}
    from .claims import prediction_ref
    preds = [(prediction_ref(p) or p)[:8] for p in c.predictions]
    ids |= {k for k in nodes if k.startswith("prediction:") and any(k.split(":", 1)[1].startswith(p) for p in preds)}
    return sorted(ids)


def _kind(nid: str) -> str:
    return nid.split(":", 1)[0]


_NAMES = {"watch": ("watch-list item", "watch-list items"), "capability": ("question", "questions")}


def _plural(kind: str, n: int) -> str:
    one, many = _NAMES.get(kind, (kind, kind + "s"))
    return f"{n} {one if n == 1 else many}"


def _summarize_nodes(ids: Sequence[str]) -> str:
    """'13 checks (independent_codes 13), 1 certificate (ensemble_cutoff)'."""
    by: dict = {}
    for i in ids:
        by.setdefault(_kind(i), []).append(i.split(":", 1)[1])
    parts = []
    for k in sorted(by):
        names = by[k]
        if k == "check":
            recs: dict = {}
            for x in names:
                recs[x.split("/")[0]] = recs.get(x.split("/")[0], 0) + 1
            parts.append(f"{_plural(k, len(names))} ({', '.join(f'{r} {n}' for r, n in sorted(recs.items()))})")
        else:
            shown = ", ".join(sorted(names)[:8]) + (f", and {len(names) - 8} more" if len(names) > 8 else "")
            parts.append(f"{_plural(k, len(names))} ({shown})")
    return "; ".join(parts) or "none"


def _fields(snap: Mapping) -> dict:
    out: dict = {}
    for k, v in snap["nodes"].items():
        out.setdefault(_kind(k), set()).update(v)
    return out


def changelog_step(a: Mapping, b: Mapping, skipped: Sequence[str] = (), *, renamed: int = 0) -> list:
    """The markdown lines of one step of the change log, from snapshot ``a`` to ``b`` (``skipped``: releases between them
    without a stored snapshot; ``renamed``: the checks that ``b`` names differently from ``a``, compared under their
    current names)."""
    from .evidence import diff
    d = diff(a, b)
    nb = b["nodes"]
    lines = [f"## {a['version']} → {b['version']}", ""]
    if skipped:
        lines += [f"Releases without a stored snapshot, folded into this step: {', '.join(skipped)}.", ""]
    fa, fb = _fields(a), _fields(b)
    new_fields = sorted(f"{k} {f}" for k in fb for f in fb[k] - fa.get(k, set()) if k in fa)
    if new_fields:
        lines += [f"First recorded in {b['version']}, so not compared here: {', '.join(new_fields)}.", ""]
    lines.append(f"- Added: {_summarize_nodes(d['added'])}.")
    lines.append(f"- Removed: {_summarize_nodes(d['removed'])}.")
    if renamed:
        lines.append(f"- Renamed: {_plural('check', renamed)}, compared under their current names "
                     "(`ultrafastq.data.renamed()`).")
    cls, status, verdicts, values = {}, [], [], []
    for k, ch in d["changed"].items():
        if "evidence_class" in ch:
            cls.setdefault(ch["evidence_class"], []).append(k.split(":", 1)[1])
        for f in ("status", "passed"):
            if f in ch and _kind(k) == "check" and not (f == "passed" and "status" in ch):
                status.append(f"`{k.split(':', 1)[1]}` {ch[f][0]} → {ch[f][1]}")
        for f in ("verdict", "converged", "redistribution", "content_hash", "amendments", "registered_before_data", "state"):
            if f in ch and _kind(k) != "claim":
                verdicts.append(f"`{k}` {f}: {ch[f][0]} → {ch[f][1]}")
        if _kind(k) == "prediction" and "status" in ch:
            verdicts.append(f"`{k}` status: {ch['status'][0]} → {ch['status'][1]}")
        for f in ("computed", "value"):
            if f in ch and _kind(k) != "claim":
                values.append(f"`{k.split(':', 1)[1] if _kind(k) == 'check' else k}` {_num(ch[f][0])} → {_num(ch[f][1])}")
    if cls:
        lines.append("- Evidence class changed: " + "; ".join(
            f"{x} → {y} ({len(v)}): {', '.join(f'`{c}`' for c in sorted(v))}" for (x, y), v in sorted(cls.items())) + ".")
    lines.append("- Check status changed: " + ("; ".join(sorted(status)) if status else "none") + ".")
    if verdicts:
        lines.append("- Protocols, certificates, predictions and watch-list items changed: " + "; ".join(sorted(verdicts)) + ".")
    if values:
        lines.append(f"- Values changed beyond the rounding level ({len(values)}): " + "; ".join(sorted(values)) + ".")
    if not d["claims_changed"]:
        lines.append("- Claims changed: none.")
    else:
        lines.append("- Claims changed:")
        for k in d["claims_changed"]:
            ch = d["changed"][k]
            what = "; ".join(f"{f} {_num(x) if f == 'value' else x} → {_num(y) if f == 'value' else y}" for f, (x, y) in ch.items())
            sup = _claim_support(k, nb)
            if sup is None:
                adds = sum(_kind(i) == "check" for i in d["added"])
                rems = sum(_kind(i) == "check" for i in d["removed"])
                why = f"a count of the suite: {adds} checks added, {rems} removed"
            else:
                moved = [s for s in sup if s in d["changed"]] + [s for s in sup if s in d["added"]] + [s for s in sup if s in d["removed"]]
                why = ("with it changed: " + ", ".join(f"`{s}`" for s in moved)) if moved else \
                    "none of its registered evidence changed (the value comes from its source alone)"
            lines.append(f"  - `{k}`: {what}; {why}.")
    return lines + [""]


def evidence_changelog(snapshots: Optional[Sequence[Mapping]] = None) -> str:
    """``docs/evidence_changelog.md``: one step per pair of consecutive stored snapshots, newest first."""
    snaps = list(stored_snapshots() if snapshots is None else snapshots)
    released = _released_versions()
    lines = ["# Evidence change log", "",
             "Generated by `ultrafastq.benchmarks.report.evidence_changelog` from the snapshots of the evidence graph in "
             "`docs/evidence/`; do not edit. Each step compares two releases (`benchmarks.evidence.diff`): the nodes added and "
             "removed, the checks whose evidence class or status changed, the verdicts of protocols, certificates, predictions "
             "and watch-list items that changed, the values that moved beyond the rounding level (relative 1e-6), and every "
             "claim of the papers that changed, with the evidence registered for it that changed with it. A field that the "
             "older snapshot did not record is not compared.", ""]
    raw = {s["version"]: s for s in (stored_snapshots(current_names=False) if snapshots is None else snapshots)}
    snaps = [_with_current_names(s) for s in snaps]
    for a, b in reversed(list(zip(snaps, snaps[1:]))):
        skipped = [v for v in released if _vkey(a["version"]) < _vkey(v) < _vkey(b["version"])]
        ra, rb = raw.get(a["version"], a), raw.get(b["version"], b)
        n_renamed = sum(1 for k in ra["nodes"] if _current_check_name(k) != k and _current_check_name(k) in rb["nodes"])
        lines += changelog_step(a, b, skipped, renamed=n_renamed)
    if snaps:
        first = snaps[0]
        kinds: dict = {}
        for k in first["nodes"]:
            kinds[_kind(k)] = kinds.get(_kind(k), 0) + 1
        lines += [f"## {first['version']} (first snapshot)", "",
                  "- Nodes: " + ", ".join(_plural(k, n) for k, n in sorted(kinds.items())) + ".", ""]
    return "\n".join(lines).rstrip() + "\n"


# ------------------------------------------------------------------------------------------------------- the report
_CSS = """
:root{--bg:#fff;--fg:#1d2329;--muted:#5d6670;--line:#d9dee3;--head:#f3f5f7;--ok:#1d7a3a;--bad:#b42318;--warn:#a15c00;--skip:#6b7280;--accent:#2457a6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#14171a;--fg:#e6e9ec;--muted:#9aa4ae;--line:#2c3238;--head:#1c2126;--ok:#5cc27e;--bad:#f07a6f;--warn:#e0a650;--skip:#9ca3af;--accent:#7aa7f0;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#14171a;--fg:#e6e9ec;--muted:#9aa4ae;--line:#2c3238;--head:#1c2126;--ok:#5cc27e;--bad:#f07a6f;--warn:#e0a650;--skip:#9ca3af;--accent:#7aa7f0;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}h1{font-size:1.5em;margin:.4em 0}h2{font-size:1.2em;margin:1.6em 0 .5em;border-bottom:1px solid var(--line);padding-bottom:.2em}
h3{font-size:1.02em;margin:1.1em 0 .4em}p,li{max-width:80ch;overflow-wrap:break-word}.muted{color:var(--muted)}code{font-size:.92em}
nav ol{columns:16em 2;max-width:none;padding-left:1.6em}nav a,a{color:var(--accent)}
.wrap{overflow-x:auto;margin:.4em 0 1em}table{border-collapse:collapse;font-size:12.5px;width:100%}
th,td{border:1px solid var(--line);padding:3px 6px;text-align:left;vertical-align:top}th{background:var(--head);position:sticky;top:0}
td.n{text-align:right;white-space:nowrap}.passed,.supported,.reproduced,.met{color:var(--ok);font-weight:600}
.failed,.unsupported,.not-reproduced{color:var(--bad);font-weight:600}.unconverged,.not-converged,.below,.due{color:var(--warn);font-weight:600}
.skipped{color:var(--skip);font-weight:600}.cards{display:flex;flex-wrap:wrap;gap:8px;margin:.5em 0}
.card{border:1px solid var(--line);border-radius:6px;padding:6px 10px;min-width:120px}.card b{display:block;font-size:1.3em}
.filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:.5em 0}select,input{font:inherit;padding:2px 4px;background:var(--bg);color:var(--fg);border:1px solid var(--line)}
.small{font-size:11.5px}td.w{min-width:22em}
"""

_SCRIPT = """
(function(){
  var t=document.getElementById('checks'); if(!t) return;
  var rows=[].slice.call(t.tBodies[0].rows), f=['f-dir','f-level','f-class','f-status'].map(function(i){return document.getElementById(i);});
  var q=document.getElementById('f-text'), n=document.getElementById('f-count');
  function apply(){
    var d=f[0].value,l=f[1].value,c=f[2].value,s=f[3].value,x=q.value.toLowerCase(),k=0;
    rows.forEach(function(r){
      var ok=(!d||(' '+r.dataset.dirs+' ').indexOf(' '+d+' ')>=0)&&(!l||(' '+r.dataset.levels+' ').indexOf(' '+l+' ')>=0)
        &&(!c||r.dataset.cls===c)&&(!s||r.dataset.status===s)&&(!x||r.textContent.toLowerCase().indexOf(x)>=0);
      r.style.display=ok?'':'none'; if(ok)k++;});
    n.textContent=k+' of '+rows.length+' checks';
  }
  f.concat([q]).forEach(function(e){e.addEventListener('input',apply);}); apply();
})();
"""


def _table(head: Sequence[str], rows: Sequence[Sequence], cls: Optional[Sequence[str]] = None, tid: str = "", raw: bool = False) -> str:
    """An HTML table; ``raw`` cells are inserted unescaped (the caller escaped them)."""
    th = "".join(f"<th>{_e(h)}</th>" for h in head)
    body = []
    for row in rows:
        cells = []
        for j, x in enumerate(row):
            c = f' class="{cls[j]}"' if cls and cls[j] else ""
            cells.append(f"<td{c}>{x if raw else _e(x)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    tid = f' id="{tid}"' if tid else ""
    return f'<div class="wrap"><table{tid}><thead><tr>{th}</tr></thead><tbody>' + "".join(body) + "</tbody></table></div>"


def _badge(text: str) -> str:
    return f'<span class="{_e(re.sub(r"[^a-z]+", "-", str(text).lower()).strip("-"))}">{_e(text)}</span>'


def _section(sid: str, title: str, body: str) -> str:
    return f'<section id="{sid}"><h2>{_e(title)}</h2>\n{body}\n</section>'


def validation_report(suite: Mapping, *, graph=None, previous: Optional[Mapping] = None, version: Optional[str] = None,
                      plugins: Optional[Sequence] = None) -> str:
    """The validation report of a release: one self-contained HTML page (see the module docstring).  ``previous``: the
    snapshot to compare with (default: the latest stored snapshot of an earlier release).  ``plugins``: the plugin
    catalogue to list (default: the checkout's, :data:`PLUGIN_CATALOGUE_PATH`; the plugins of an environment are
    ``ultrafastq.plugins.plugin_catalogue(evidence=True)``)."""
    from .. import __version__
    from ..questions.core import DIRECTIONS
    from .certificate_policy import POLICY, QUESTION_POLICY, assess_question, audit, last_change, suite_status
    from .claims import load_certificate
    from .dashboard import EVIDENCE_CLASSES, evidence_counts
    from .evidence import diff, gaps, snapshot
    from .evidence_gates import _direction_of_question as _direction_of
    from .evidence_gates import evidence_gate_report
    from .independent_codes import CODES, comparison_protocols, external_references, ic_audit, installed_version
    from .predictions import prediction_calibration, prediction_status, project_registry
    from .protocols import PROTOCOLS, protocol_outcome
    from .statistical_protocols import amendment_log, multiplicity_report
    from .validation import KNOWN_FAILURES
    from .watchlist import watchlist_report
    version = version or __version__
    g = _graph(suite, graph)
    rows = check_dashboard(suite)
    st = suite_status(suite)
    ev = evidence_counts(suite)
    n = len(rows)
    parts = []

    # ---- summary
    claims = g.of_kind("claim")
    ents = project_registry().entries()
    superseded = {e["registration"]["supersedes"]["id"] for e in ents if e["registration"].get("supersedes")}
    pst: dict = {}
    for e in ents:
        s = prediction_status(e, superseded)
        pst[s] = pst.get(s, 0) + 1
    cards = [("checks", n), ("passed", st["passed"]), ("failed", st["failed"]), ("unconverged", st["unconverged"]),
             ("skipped", st["skipped"]), ("known failures", len([r for r in rows if r["known_failure"]])),
             ("records", len({r["record"] for r in rows})), ("datasets", len(g.of_kind("dataset"))),
             ("claims supported", f"{sum(v['verdict'] == 'supported' for v in claims.values())} of {len(claims)}"),
             ("predictions (scored)", f"{len(ents)} ({pst.get('scored', 0)})"),
             ("graph", f"{len(g.nodes)} nodes, {len(g.edges)} edges")]
    parts.append(_section("summary", "Summary", '<div class="cards">' + "".join(
        f'<div class="card"><b>{_e(v)}</b><span class="muted">{_e(k)}</span></div>' for k, v in cards) + "</div>"
        + "<p>A check passes, fails, is skipped (its independent code is not installed: not a pass) or is unconverged (it "
          "reports an expensive result whose certificate does not meet the policy). A known failure awaits a long run on a cluster (docs/capabilities.md); the limits of validity "
          "are reported apart and are not checks.</p>"))

    # ---- metrics
    pm = library_metrics(suite, g)
    parts.append(_section("metrics", "Metrics of the evidence", _table(
        ["Metric", "Value"], [(m["metric"], m["now"]) for m in pm])))

    # ---- evidence by class and by direction
    cls_rows = [(k, EVIDENCE_CLASSES.get(k, "arithmetic identity" if k == "AR" else ""), ev[k], f"{100 * ev[k] / n:.1f} %")
                for k in list(EVIDENCE_CLASSES) + ["AR"]]
    gate = evidence_gate_report(suite)
    dir_rows = [(f"{d} {DIRECTIONS.get(d, '')}", r["CF"], r["IC"], r["MP"], r["RD"], r["MI"], f"{r['predictions']} ({r['predictions_open']})",
                 ", ".join(r["certifiable"]) or "—", _badge(r["verdict"]), ", ".join(r["missing"]) or "—") for d, r in gate.items()]
    parts.append(_section("evidence", "Evidence by class and by direction",
                          _table(["Class", "Meaning", "Checks", "Share"], cls_rows, [None, None, "n", "n"])
                          + f"<p>{ev['rd_records']} records reproduce measured data (RD).</p>"
                          + "<h3>Directions against their evidence gates</h3>"
                          + _table(["Direction", "CF", "IC", "MP", "RD", "MI", "Predictions (open)", "Certifiable", "Verdict", "Missing"],
                                   [[_e(x) if j != 8 else x for j, x in enumerate(r)] for r in dir_rows], raw=True)))

    # ---- capabilities
    cap = capability_table(suite, g)
    cap_rows = []
    for c in cap:
        cert = c["certificate"]
        ctext = "—" if cert is None else (f"{_num(cert['value'])} {cert['units']}".strip()
                                          + f"; {'converged' if cert['converged'] else 'not converged'}; last change {_num(cert['last_change'], 3)}")
        cap_rows.append((c["question"], c["direction"], "yes" if c["certifiable"] else "no", ", ".join(c["records"]) or "—",
                         ", ".join(f"{k} {v}" for k, v in c["checks_by_class"].items()) or "—", ", ".join(c["failing"]) or "—",
                         ctext, ", ".join(f"{k.split(':')[1]} {v}" for k, v in c["predictions"].items()) or "—"))
    parts.append(_section("capabilities", "Capabilities (questions)", _table(
        ["Question", "Direction", "Certifiable", "Evidence records", "Passing checks by class", "Failing checks", "Stored certificate",
         "Predictions"], cap_rows)))

    # ---- plugins (plugin API 1.0)
    from ..plugins import PLUGIN_API
    builtin: dict = {}
    if plugins is None:
        cat = json.loads(PLUGIN_CATALOGUE_PATH.read_text(encoding="utf-8")) if PLUGIN_CATALOGUE_PATH.exists() else {}
        plugins, builtin = cat.get("plugins", []), cat.get("builtin", {})
    pl_rows = []
    for r in plugins:
        m = r.get("manifest") or {}
        if not m or r.get("part_of"):
            continue
        pl_rows.append((r["name"], m.get("name", ""), r["kind"], m.get("level") or "—", "; ".join(m.get("approximations") or []) or "—",
                        ", ".join(m.get("capabilities") or []) or "—", ", ".join(m.get("evidence") or []) or "—",
                        ", ".join(f"{k} {v}" for k, v in (r.get("classes") or {}).items()) or "—",
                        "—" if r.get("contract") is None else ("passed" if r["contract"] else "failed")))
    own = (f"<p>Beside them, the library's own implementations: {', '.join(f'{k} {len(v)}' for k, v in builtin.items())}.</p>"
           if builtin else "")
    parts.append(_section("plugins", f"Plugins (plugin API {PLUGIN_API})", "<p>Models and records added from outside the library, "
                          "each with its manifest, the evidence classes of the records it names and the verdict of the contract "
                          "harness (<code>ultrafastq.plugins.contract_check</code>; <code>docs/plugins.md</code>).</p>"
                          + _table(["Plugin", "Package", "Kind", "Level", "Approximations", "Capabilities", "Evidence", "Classes",
                                    "Contract"], pl_rows) + own))

    # ---- claims
    ct = claim_table(suite)
    cl_rows = []
    for c in ct:
        certs = "; ".join(f"{x['question']}: {x['parameter']} {x['schedule']}, change {_num(x['last_change'], 3)}"
                          f"{'' if x['converged'] else ' (not converged)'}" if x.get("stored") else f"{x['question']}: none stored"
                          for x in c["certificates"]) or "—"
        cl_rows.append([_e(c["id"].split(":", 1)[1]), _e(c["text"]), _e(f"{_num(c['value'])} {c['unit']}".strip()), _e(c["budget"] or "—"),
                        _e(", ".join(f"{k} {v}" for k, v in c["classes"].items()) or "—"), _e(certs),
                        _badge(c["verdict"]) + ("" if not c["reasons"] else f'<div class="small muted">{_e("; ".join(c["reasons"]))}</div>'),
                        _e(c["location"])])
    parts.append(_section("claims", "Claims of the papers", "<p>Every number below is read from its source; the manuscript "
                          "generator refuses an unsupported claim.</p>" + _table(
                              ["Claim", "Statement", "Value", "Budget", "Passing evidence", "Certificates", "Verdict", "Where"], cl_rows, raw=True)))

    # ---- datasets and protocols
    ds_rows = []
    for k, v in sorted(g.of_kind("dataset").items()):
        key = k.split(":", 1)[1]
        prots = [p for p in PROTOCOLS.values() if p.dataset == key]
        outs = [protocol_outcome(p, suite) for p in prots]
        ds_rows.append([_e(key), _e(v.get("licence")), _e(v.get("redistribution")), _e(v.get("detector")), _e(len(v.get("observables", []))),
                        _e(v.get("content_hash")), " ".join(f"{_e(o['protocol'])} {_badge(o['verdict'])}" for o in outs) or "—",
                        _e("; ".join(f"{'before' if o['registered_before_data'] else 'after'} the data, {o['amendments']} amendments" for o in outs) or "—")])
    pr_rows = []
    for name, p in PROTOCOLS.items():
        o = protocol_outcome(p, suite)
        for chk, ok in sorted(o["checks"].items()):
            crit = p.criterion(chk)
            pr_rows.append([_e(name), _e(chk), _e(crit.kind + (f" (dof {crit.dof})" if crit.dof else "")), _e(crit.rule or f"{crit.threshold:g}"),
                            _e("yes" if crit.out_of_sample else "no"), _badge("passed" if ok else "failed")])
    am = amendment_log()
    parts.append(_section("datasets", "Datasets and reproduction protocols",
                          _table(["Dataset", "Licence", "Redistribution", "Detector", "Observables", "Content hash", "Protocol outcome", "Registration"],
                                 ds_rows, raw=True)
                          + "<h3>Criteria of the protocols</h3>"
                          + _table(["Protocol", "Check", "Criterion", "Rule", "Out of sample", "Outcome"], pr_rows, raw=True)
                          + "<h3>Amendments</h3>"
                          + _table(["Protocol", "Release", "Change", "Reason", "Data seen"],
                                   [(a["protocol"], a["date"], a["change"], a["reason"], "yes" if a["data_seen"] else "no") for a in am])))

    # ---- independent codes
    aud = ic_audit(suite)
    prots_ic = comparison_protocols()
    code_rows = [(c.name, c.kind, installed_version(c) or "not installed", "yes" if c.independent else "no", len(aud["by_code"].get(k, [])))
                 for k, c in CODES.items()]
    ref_rows = [(rid, CODES[r.code].name + ("" if CODES[r.code].name.endswith(r.version) else f" {r.version}"), len(r.outputs),
                 "yes" if aud["references"][rid]["ok"] else "no", "; ".join(r.observables)) for rid, r in external_references().items()]
    byid = {r["id"]: r for r in rows}
    cmp_rows = []
    for cid in sorted(prots_ic):
        p = prots_ic[cid]
        r = byid.get(cid)
        cmp_rows.append([_e(cid), _e(p.evidence_class), _e(CODES[p.code].name if p.code in CODES else p.code),
                         _badge(r["status"]) if r else _e("absent"), _e(_num(r["computed"]) if r else "—"),
                         _e(p.tolerance), _e(", ".join(p.engines) or "—")])
    eng = _engine_coverage()
    findings = [f"{k.replace('_', ' ')}: {', '.join(v)}" for k, v in aud.items()
                if k in ("no_protocol", "not_independent", "no_library_computation", "class_mismatch", "unknown_reference",
                         "protocol_without_check", "skipped") and v]
    parts.append(_section("codes", "Independent codes", f"<p>IC checks: {aud['n_ic']}; XR checks: {aud['n_xr']}; audit: "
                          f"{'clean' if aud['ok'] else 'findings below'}. Engines of the cross-check registry named by an IC comparison: "
                          f"{len(eng['covered'])} of {len(eng['registry'])}.</p>"
                          + _table(["Code", "Kind", "Version here", "Independent", "IC/XR checks"], code_rows, [None, None, None, None, "n"])
                          + "<h3>Stored references</h3>" + _table(["Reference", "Code", "Files", "Verified", "Observables"], ref_rows)
                          + "<h3>Comparisons</h3>"
                          + _table(["Check", "Class", "Code", "Status", "Value", "Tolerance", "Engines"], cmp_rows,
                                   [None, None, None, None, "n", "w small", "small"], raw=True)
                          + "<h3>Findings of the audit</h3><ul>" + ("".join(f"<li>{_e(x)}</li>" for x in findings) or "<li>none</li>") + "</ul>"))

    # ---- certificates
    q_rows = []
    for q in QUESTION_POLICY:
        a = assess_question(q)
        rec = load_certificate(q)
        certs = (rec or {}).get("certificates") or []
        q_rows.append([_e(q), _e(_num(rec["value"]) + (f" {rec['units']}" if rec and rec["units"] else "") if rec else "—"),
                       _e("; ".join(f"{c.get('parameter')} {c.get('schedule')}" for c in certs) or "—"),
                       _e(", ".join(_num(last_change(c), 3) for c in certs) or "—"),
                       _badge(a["verdict"]) + ("" if not a["reasons"] else f'<div class="small muted">{_e("; ".join(a["reasons"]))}</div>')])
    au_rows = []
    for it in audit():
        a = it.get("assessment") or {}
        au_rows.append([_e(it["item"]), _badge(a.get("verdict", "—")), _e("; ".join(a.get("reasons", [])) or "—"), _e(it.get("reported_as", "")),
                        _e(it.get("to_certify", ""))])
    unc = [(k, v) for k, v in st["unconverged_checks"].items()]
    parts.append(_section("certificates", "Certificates", "<p>The policy judges the change a certificate reached between its two "
                          f"finest settings ({len(POLICY)} methods). Stored certificates of the certifiable questions:</p>"
                          + _table(["Question", "Value", "Certificates", "Last change", "Policy"], q_rows, raw=True)
                          + "<h3>Checks reported as unconverged</h3>" + _table(["Check", "Reason"], unc)
                          + "<h3>The audit of the papers' expensive numbers</h3>"
                          + _table(["Item", "Verdict", "Reasons", "Reported in the papers as", "To certify"], au_rows,
                                   [None, None, "small", "small", "small"], raw=True)))

    # ---- predictions
    p_rows = []
    for e in sorted(ents, key=lambda e: (e["registration"]["question"], e["registration"].get("registered_utc", ""), e["id"])):
        reg = e["registration"]
        s = e["scores"][-1] if e["scores"] else None
        p_rows.append((e["id"][:8], reg["question"], _direction_of(reg["question"]) or "—", f"{_num(reg['value'])} {reg.get('units', '')}".strip(),
                       prediction_status(e, superseded), (reg.get("registered_utc") or "")[:10],
                       "—" if s is None else f"{s['outcome']}" + ("" if s.get("pull") is None else f" (pull {_num(s['pull'], 3)})")))
    cal = prediction_calibration(by=lambda e: _direction_of(e["registration"]["question"]) or "—")
    cal_rows = [(grp, c["n"], c["n_probabilistic"], _num(c["coverage_68"], 3), _num(c["coverage_95"], 3), c["n_range_only"],
                 c["range_only_within"], c["inconsistent"]) for grp, c in [("all", cal["overall"])] + list(cal.get("by_group", {}).items())]
    parts.append(_section("predictions", "Predictions", _table(["Id", "Question", "Direction", "Value", "Status", "Registered", "Latest score"], p_rows)
                          + "<h3>Calibration of the scored predictions</h3>"
                          + _table(["Group", "Scored", "Probabilistic", "Within 68 %", "Within 95 %", "Range-only", "Range-only within", "Inconsistent"],
                                   cal_rows, [None] + ["n"] * 7)))

    # ---- statistics
    mr = multiplicity_report(suite)
    kinds: dict = {}
    for t in mr["tests"]:
        kinds[t.kind] = kinds.get(t.kind, 0) + 1
    cov = [r for r in suite["results"] if r.benchmark == "statistical_protocols"]
    parts.append(_section("statistics", "Statistical protocols",
                          f"<p>{mr['n_tests']} statistical tests ({', '.join(f'{v} {k}' for k, v in sorted(kinds.items()))}), each p-value "
                          f"with its assumption class. Benjamini-Hochberg at q = {mr['q']:g} across the suite: "
                          f"{len(mr['suite']['discoveries'])} discoveries (smallest p {_num(mr['min_p'], 3)}, smallest adjusted "
                          f"{_num(mr['min_suite_adjusted'], 3)}). Holm at alpha = {mr['alpha']:g} on the {len(mr['headline']['tests'])} "
                          f"headline tests: {len(mr['headline']['rejected'])} rejections (smallest adjusted {_num(mr['min_headline_adjusted'], 3)}).</p>"
                          + "<h3>Coverage of the library's intervals (synthetic experiments with an exact truth)</h3>"
                          + (_table(["Check", "Status", "Value", "Criterion", "Detail"],
                                    [[_e(r.check), _badge("passed" if r.passed else "failed"), _e(_num(r.computed, 3)), _e(r.expected),
                                      _e(r.detail)] for r in cov], [None, None, "n", "small", "w small"], raw=True)
                             if cov else "<p>The record statistical_protocols is not in this suite.</p>")))

    # ---- gaps
    gl = []
    for k, verdict, reasons in gaps(g, level="claim"):
        gl.append(f"claim {k}: {verdict} ({'; '.join(reasons)})")
    for k, why, _ in gaps(g, level="capability"):
        gl.append(f"capability {k}: {why}")
    for d, verdict, missing in gaps(g, suite, level="direction"):
        gl.append(f"direction {d} ({verdict}): missing {', '.join(missing)}")
    gl += [f"unconverged check {k}: {v}" for k, v in st["unconverged_checks"].items()]
    gl += [f"skipped check {k}: {v}" for k, v in st["skipped_checks"].items()]
    gl += [f"independent codes: {x}" for x in findings]
    gl += [f"audit: {it['item']}: {(it.get('assessment') or {}).get('verdict')}" for it in audit()
           if (it.get("assessment") or {}).get("verdict") != "meets the policy"]
    wl = watchlist_report()
    gl += [f"watch-list {w['key']}: {w['state']} ({w['detail']})" for w in wl if w["state"] in ("due", "waiting for data")]
    gl += [f"known failure {b}/{c}" for b, c in sorted(KNOWN_FAILURES) if f"{b}/{c}" in byid]
    parts.append(_section("gaps", "Gaps", f"<p>{len(gl)} items below their gates.</p><ul>" + "".join(f"<li>{_e(x)}</li>" for x in gl) + "</ul>"))

    # ---- watch-list
    w_rows = [[_e(w["key"]), _badge(w["state"]) if w["state"] == w["status"] else f'{_e(w["status"])}: {_badge(w["state"])}',
               _e(", ".join(f"{d} ({'arrived' if ok else 'awaited'})" for d, ok in w["datasets"].items()) or "—"),
               _e("; ".join(w["questions"]) + (" (predictions " + ", ".join(f"{p} {s}" for p, s in w["predictions"].items()) + ")"
                                               if w["predictions"] else "") or "—"), _e(w["promotion_rule"]), _e(w["where"])]
              for w in wl]
    parts.append(_section("watchlist", "Watch-list", "<p>An item is due for promotion when a dataset its rule awaits has arrived; "
                          "a test then fails until the item is promoted.</p>"
                          + _table(["Item", "Status", "Datasets", "Questions (predictions)", "Promotion rule", "Where"], w_rows,
                                   [None, None, None, "small", "w small", "small"], raw=True)))

    # ---- the acquisition registry
    from .acquisition import acquisition_report
    acq = acquisition_report()
    a_rows = [[_e(a["key"]), _e(", ".join(a["directions"])), _e(a["status"]), _e(a["priority"]), _e(a["route"]),
               _e(f"{a['predictions']['open']}/{a['predictions']['scored']}"), "<br>".join(_brk(w) for w in a["watch"]) or "—",
               _e("generated" if a["offer"] else "—")] for a in acq]
    parts.append(_section("acquisition", "Acquisition registry", "<p>The data the library wants, from which experiment, by which "
                          "route and why (<code>benchmarks.acquisition</code>). Groups cannot be asked now: the offers in "
                          "<code>docs/offers/</code> are generated, not sent.</p>"
                          + _table(["Target", "Directions", "Status", "Priority", "Route", "Predictions (open/scored)", "Promotes",
                                    "Offer"], a_rows, [None, None, None, None, "w small", "n", "small", "small"], raw=True)))

    # ---- change since the previous release
    prev = previous if previous is not None else previous_snapshot(version)
    if prev is None:
        ch = "<p>No earlier snapshot is stored.</p>"
    else:
        cur = snapshot(g, version)
        md = changelog_step(prev, cur, [v for v in _released_versions() if _vkey(prev["version"]) < _vkey(v) < _vkey(version)])
        ch = "<ul>" + "".join(f"<li>{_e(x[2:] if x.startswith('- ') else x.strip())}</li>" for x in md[2:] if x.strip()) + "</ul>"
        ch = ch.replace("`", "")
        d = diff(prev, cur)
        ch = f"<p>From the snapshot of {_e(prev['version'])}: {len(d['added'])} nodes added, {len(d['removed'])} removed, {len(d['changed'])} changed.</p>" + ch
    parts.append(_section("changes", "Change since the previous release", ch))

    # ---- the check dashboard
    dirs = sorted({d for r in rows for d in r["directions"]})
    levels = sorted({lv for r in rows for lv in r["levels"]})
    statuses = ["passed", "failed", "unconverged", "skipped"]
    classes = list(EVIDENCE_CLASSES) + ["AR"]

    def sel(sid, label, opts):
        return (f'<label>{_e(label)} <select id="{sid}"><option value="">all</option>'
                + "".join(f'<option value="{_e(o)}">{_e(o)}</option>' for o in opts) + "</select></label>")
    trs = []
    for r in rows:
        trs.append(f'<tr data-dirs="{_e(" ".join(r["directions"]))}" data-levels="{_e(" ".join(r["levels"]))}" data-cls="{_e(r["evidence_class"])}" '
                   f'data-status="{_e(r["status"])}"><td>{_e(r["record"])}</td><td>{_e(r["check"])}</td><td>{_e(r["kind"])}</td>'
                   f'<td>{_e(r["evidence_class"])}</td><td>{_badge(r["status"])}{" (known failure)" if r["known_failure"] else ""}'
                   + (f'<div class="small muted">{_e(r["reason"])}</div>' if r["reason"] else "")
                   + f'</td><td class="n">{_e(_num(r["computed"]))}</td><td class="small">{_e(r["expected"])}</td>'
                   f'<td>{_e(r["protocol"] + (" (" + r["protocol_verdict"] + ")" if r["protocol"] else "") or "—")}</td>'
                   f'<td>{_e(r["code"] or "—")}</td><td>{_e(" ".join(r["directions"]) or "—")}</td><td>{_e(" ".join(r["levels"]) or "—")}</td></tr>')
    dash = ('<div class="filters">' + sel("f-dir", "Direction", dirs) + sel("f-level", "Level", levels) + sel("f-class", "Class", classes)
            + sel("f-status", "Status", statuses) + '<label>Text <input id="f-text" type="search" size="18"></label>'
            + '<span id="f-count" class="muted"></span></div>'
            + '<div class="wrap"><table id="checks"><thead><tr><th>Record</th><th>Check</th><th>Kind</th><th>Class</th><th>Status</th>'
            + "<th>Value</th><th>Criterion</th><th>Protocol</th><th>Code</th><th>Directions</th><th>Levels</th></tr></thead><tbody>"
            + "".join(trs) + "</tbody></table></div>")
    parts.append(_section("dashboard", "Check dashboard", "<p>Every check of the suite with its class, its status, the protocol "
                          "that judges it and the directions and hierarchy levels its record serves. The filters need scripts; "
                          "without them the whole table shows.</p>" + dash))

    toc = "".join(f'<li><a href="#{sid}">{_e(t)}</a></li>' for sid, t in re.findall(r'<section id="([^"]+)"><h2>([^<]+)</h2>', "".join(parts)))
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>Validation report {_e(version)}</title><style>{_CSS}</style></head><body><main>"
            f"<h1>Validation report: ultrafastq {_e(version)}</h1>"
            "<p class=\"muted\">Generated by <code>ultrafastq.benchmarks.report.validation_report</code> from the validation suite and the "
            "evidence graph; do not edit. Regenerated for every release.</p>"
            f"<nav><ol>{toc}</ol></nav>" + "\n".join(parts) + f"<script>{_SCRIPT}</script></main></body></html>\n")
