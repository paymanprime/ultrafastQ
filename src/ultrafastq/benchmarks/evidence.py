# SPDX-License-Identifier: MIT
"""The evidence graph.

One graph connects what the library claims to what supports it:

=============  =======================================================================================================
node           built from
=============  =======================================================================================================
check          the validation suite (``ValidationResult``): passed, evidence class, kind, parameter source, value
record         ``BenchmarkDataset`` (paper, DOI, library record)
dataset        the uqdata 1.0 datasets shipped with the library (licence, redistribution, detector, observables, hash)
code           the independent codes of :data:`benchmarks.independent_codes.CODES`, named by the comparison protocols of
               the IC and XR checks (name, kind, version, independent)
reference      the stored outputs of external programs (``independent_codes.external_references``: code, version, verified)
capability     the questions of the question layer: direction, certifiable
certificate    the stored certified answers (``benchmarks/data/certificates``)
prediction     the prediction registry: question, value, status (open, scored, superseded)
claim          ``benchmarks.claims.CLAIMS``: a number of the papers, its source and verdict
watch          the watch-list (``benchmarks.watchlist``): status, promotion state, the data its rule awaits
target         the acquisition registry (``benchmarks.acquisition``): status, priority, routes
=============  =======================================================================================================

Edges: check -> record, check -> code and RD check -> dataset (tests against); check -> reference (reads); reference -> code
(produced by); record -> dataset (has data); capability -> check (backed by); certificate -> capability
(certifies); prediction -> capability (predicts); prediction -> prediction (supersedes); claim -> check, certificate,
prediction (supported by); watch -> dataset (data), watch -> capability (concerns); target -> record (serves),
target -> dataset (data), target -> watch (promotes).

Queries: :func:`evidence_for` (the evidence behind a node and its verdict), :func:`gaps` (what is below its gate),
:func:`snapshot` and :func:`diff` (what changed between two releases, and through which evidence).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union, cast

if TYPE_CHECKING:
    from .claims import Claim
    from .independent_codes import ExternalCode
    from .protocols import ReproductionProtocol

__all__ = ["EvidenceGraph", "build_graph", "graph_from_stored", "evidence_for", "gaps", "snapshot", "diff", "save_snapshot", "SNAPSHOT_DIR"]

SNAPSHOT_DIR = Path(__file__).resolve().parents[3] / "docs" / "evidence"
# checks judged against a dataset that is not their record's own (the record's RD checks link automatically)
DATASET_CHECKS = {"solids/rasputnyi_bsv_from_the_coherent_single_shot_response": "rasputnyi2024"}


@dataclass
class EvidenceGraph:
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)     # id -> {"kind": ..., **attrs}
    edges: list[tuple[str, str, str]] = field(default_factory=list)    # (src, dst, relation)

    def add(self, nid: str, kind: str, **attrs: Any) -> None:
        self.nodes[nid] = {"kind": kind, **attrs}

    def link(self, src: str, dst: str, rel: str) -> None:
        self.edges.append((src, dst, rel))

    def out(self, nid: str, rel: Optional[str] = None) -> list[str]:
        return [d for s, d, r in self.edges if s == nid and (rel is None or r == rel)]

    def into(self, nid: str, rel: Optional[str] = None) -> list[str]:
        return [s for s, d, r in self.edges if d == nid and (rel is None or r == rel)]

    def of_kind(self, kind: str) -> dict[str, dict[str, Any]]:
        return {k: v for k, v in self.nodes.items() if v["kind"] == kind}


def _code_of(parameter_source: str) -> Optional[str]:
    m = re.match(r"\s*independent code:\s*([A-Za-z0-9_.+\- ]+?)(\s*\(|$)", parameter_source or "")
    return m.group(1).strip() if m else None


def build_graph(suite: dict[str, Any]) -> EvidenceGraph:
    from ..questions import get_question, list_questions
    from . import get_benchmark, list_benchmarks
    from .certificate_policy import check_status
    from .claims import CERTIFICATES_DIR, CLAIMS, claim_verdict, prediction_ref
    from .dashboard import evidence_class
    from .independent_codes import CODES, comparison_protocols, external_references, installed_version, verify_reference
    from .predictions import project_registry
    from .validation import _RECORD_DATASET, KNOWN_FAILURES
    g = EvidenceGraph()
    c: Union[ExternalCode, dict[str, Any], Claim]          # loop variables shared by several kinds of node
    ds: Any                                                # a record's BenchmarkDataset, then a uqdata Dataset
    p: Union[ReproductionProtocol, str]
    protocols = comparison_protocols()
    for key, c in CODES.items():
        g.add(f"code:{key}", "code", name=c.name, code_kind=c.kind, version=installed_version(c), independent=c.independent)
    for ref_id, ref in external_references().items():
        g.add(f"reference:{ref_id}", "reference", code=ref.code, version=ref.version, verified=verify_reference(ref)["ok"],
              outputs=len(ref.outputs))
        g.link(f"reference:{ref_id}", f"code:{ref.code}", "produced_by")
    for k in list_benchmarks():
        ds = get_benchmark(k)
        g.add(f"record:{k}", "record", paper=ds.paper, doi=ds.doi, library_record=bool(getattr(ds, "library_record", False)))
    from ..expdata.uqdata import list_datasets, load_dataset
    datasets = {}
    for key in list_datasets():
        ds = load_dataset(key)
        datasets[key] = f"dataset:{key}"
        g.add(f"dataset:{key}", "dataset", licence=ds.licence.get("licence"), redistribution=ds.licence.get("redistribution"),
              detector=ds.detector.get("model"), observables=sorted(ds.data), content_hash=ds.content_hash()[:16])
        if f"record:{key}" in g.nodes:
            g.link(f"record:{key}", f"dataset:{key}", "has_data")
    for r in suite["results"]:
        cid = f"check:{r.benchmark}/{r.check}"
        cls = evidence_class(r)
        g.add(cid, "check", passed=bool(r.passed), evidence_class=cls, check_kind=r.kind, parameter_source=r.parameter_source,
              computed=r.computed, known_failure=(r.benchmark, r.check) in KNOWN_FAILURES, status=check_status(r)[0])
        rec = f"record:{_RECORD_DATASET.get(r.benchmark, r.benchmark)}"      # a record without a dataset of its own: the one it rests on
        if rec in g.nodes:
            g.link(cid, rec, "tests_against")
        ds_key = DATASET_CHECKS.get(f"{r.benchmark}/{r.check}") or (r.benchmark if cls == "RD" and r.benchmark in datasets else None)
        if ds_key in datasets:                                   # a check judged against measured data tests that dataset
            g.link(cid, datasets[ds_key], "tests_against")
        prot = protocols.get(f"{r.benchmark}/{r.check}")
        code = prot.code if prot is not None else _code_of(r.parameter_source)   # the registry's key, else the name in the source
        if code:
            g.nodes.setdefault(f"code:{code}", {"kind": "code", "name": code})
            g.link(cid, f"code:{code}", "tests_against")
        for ref_id in (prot.references if prot is not None else ()):
            g.link(cid, f"reference:{ref_id}", "reads")
    from .protocols import PROTOCOLS, protocol_outcome
    for name, p in PROTOCOLS.items():
        out = protocol_outcome(p, suite)
        g.add(f"protocol:{name}", "protocol", record=p.record, dataset=p.dataset, verdict=out["verdict"],
              registered_before_data=p.registered_before_data, amendments=len(p.amendments))
        for chk in out["checks"]:
            g.link(f"check:{p.record}/{chk}", f"protocol:{name}", "judged_by")
        if f"dataset:{p.dataset}" in g.nodes:
            g.link(f"protocol:{name}", f"dataset:{p.dataset}", "reproduces")
    by_record: dict[str, list[str]] = {}
    for cid, n in g.of_kind("check").items():
        by_record.setdefault(cid.split(":", 1)[1].split("/")[0], []).append(cid)
    for q in list_questions(with_evidence=False):
        qq = get_question(q["name"])
        qid = f"question:{q['name']}"
        g.add(qid, "capability", direction=q["direction"], certifiable=qq.certify is not None, evidence_records=list(qq.evidence))
        for rec in qq.evidence:
            for cid in by_record.get(rec, []):
                g.link(qid, cid, "backed_by")
    for f in sorted(CERTIFICATES_DIR.glob("*.json")) if CERTIFICATES_DIR.exists() else []:
        c = cast(dict[str, Any], json.loads(f.read_text()))
        nid = f"certificate:{c['question']}"
        g.add(nid, "certificate", value=c["value"], units=c["units"], converged=all(x["converged"] for x in c["certificates"]) and bool(c["certificates"]),
              verdict=c.get("verdict"), library_version=c["library_version"], scenario_fingerprint=c["scenario_fingerprint"])
        if f"question:{c['question']}" in g.nodes:
            g.link(nid, f"question:{c['question']}", "certifies")
    ents = project_registry().entries()
    superseded = {e["registration"]["supersedes"]["id"]: e["id"] for e in ents if e["registration"].get("supersedes")}
    for e in ents:
        reg = e["registration"]
        from .predictions import prediction_status
        status = prediction_status(e, set(superseded))
        nid = f"prediction:{e['id'][:8]}"
        g.add(nid, "prediction", question=reg["question"], value=reg["value"], units=reg.get("units", ""), status=status,
              registered=reg.get("registered_utc"))
        if f"question:{reg['question']}" in g.nodes:
            g.link(nid, f"question:{reg['question']}", "predicts")
        if reg.get("supersedes"):
            g.link(nid, f"prediction:{reg['supersedes']['id'][:8]}", "supersedes")
    for c in CLAIMS:
        v = claim_verdict(c, suite)
        g.add(c.id, "claim", text=c.text, location=c.location, value=v["value"], unit=c.unit, verdict=v["verdict"], reasons=v["reasons"],
              macro=c.macro)
        for cid in c.checks:
            g.link(c.id, f"check:{cid}", "supported_by")
        for rec in c.records:
            for cid in by_record.get(rec, []):
                g.link(c.id, cid, "supported_by")
        for q in c.certificates:
            g.link(c.id, f"certificate:{q}", "supported_by")
        for p in c.predictions:
            full = prediction_ref(p, ents)
            g.link(c.id, f"prediction:{(full or p)[:8]}", "supported_by")
    from .watchlist import WATCHLIST, promotion_state
    for w in WATCHLIST:                                    # the watch-list
        state, _ = promotion_state(w, set(datasets))
        g.add(f"watch:{w.key}", "watch", status=w.status, state=state, awaits=list(w.datasets), where=w.promoted_to or w.host_engine)
        for d in w.datasets:
            if f"dataset:{d}" in g.nodes:
                g.link(f"watch:{w.key}", f"dataset:{d}", "data")
        for q in w.questions:
            if f"question:{q}" in g.nodes:
                g.link(f"watch:{w.key}", f"question:{q}", "concerns")
    from .acquisition import TARGETS
    for t in TARGETS:                                      # the acquisition registry
        g.add(f"target:{t.key}", "target", status=t.status, priority=t.priority, routes=list(t.routes))
        for r in t.records:
            if f"record:{r}" in g.nodes:
                g.link(f"target:{t.key}", f"record:{r}", "serves")
        if f"dataset:{t.key}" in g.nodes:
            g.link(f"target:{t.key}", f"dataset:{t.key}", "data")
        for w in t.watch:
            g.link(f"target:{t.key}", f"watch:{w}", "promotes")
    return g


def graph_from_stored(path: Optional[Union[str, Path]] = None, keys: Optional[list[str]] = None) -> EvidenceGraph:
    """The evidence graph of the stored validation suite (``paper/data/validation_suite.json``, or ``path``) or of its
    records ``keys``: each stored check rebuilt with the central metadata of the suite, as
    :func:`~ultrafastq.benchmarks.runner.assemble` rebuilds them, and the graph built as :func:`build_graph` builds
    it from a live suite (which takes minutes), whose result objects the stored JSON does not hold.  The graph's
    ``stored`` attribute names the suite's release (``computed_with``) and the records it holds."""
    from .runner import STORED_SUITE, _config, assemble, load_stored
    if path is None:
        root = _config(None)["root"]
        if root is None:
            raise FileNotFoundError("no stored validation suite: this installation has no repository root; pass path=")
        path = Path(root) / STORED_SUITE
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = load_stored(path)
    if not entries:
        raise ValueError(f"{path} holds no stored validation suite of the current format")
    use = list(entries) if keys is None else [k for k in keys if k in entries]
    missing = sorted(set(keys or ()) - set(entries))
    if missing:
        raise KeyError(f"the stored suite holds no records {missing}")
    g = build_graph(assemble(entries, use))
    g.stored = {"path": str(path), "computed_with": raw.get("computed_with"), "records": len(use)}  # type: ignore[attr-defined]
    return g


def evidence_for(g: EvidenceGraph, nid: str) -> dict[str, Any]:
    """The evidence behind a node: passing and failing checks by class, certificates, records, codes, predictions,
    and the node's verdict (a claim's own; a capability's from its direction's evidence gate)."""
    if nid not in g.nodes:
        raise KeyError(f"no node {nid!r}")
    node = g.nodes[nid]
    targets = g.out(nid)
    checks = [t for t in targets if g.nodes.get(t, {}).get("kind") == "check"]
    by_class: dict[str, int]                               # passing checks per evidence class
    by_class, failing = {}, []
    for c in checks:
        n = g.nodes[c]
        if n["passed"]:
            by_class[n["evidence_class"]] = by_class.get(n["evidence_class"], 0) + 1
        else:
            failing.append(c)
    certs = [t for t in targets if g.nodes.get(t, {}).get("kind") == "certificate"]
    certs += [s for s in g.into(nid, "certifies")]
    records = sorted({r for c in checks for r in g.out(c, "tests_against") if g.nodes.get(r, {}).get("kind") == "record"})
    codes = sorted({r for c in checks for r in g.out(c, "tests_against") if g.nodes.get(r, {}).get("kind") == "code"})
    preds = [t for t in targets if g.nodes.get(t, {}).get("kind") == "prediction"] + g.into(nid, "predicts")
    verdict = node.get("verdict")
    if node["kind"] == "capability":
        cert_ok = all(g.nodes[c].get("converged") for c in certs) if certs else None
        verdict = {"checks_by_class": by_class, "certified": cert_ok}
    return {"node": nid, "kind": node["kind"], "verdict": verdict, "checks_by_class": by_class, "failing_checks": failing,
            "certificates": {c: g.nodes[c].get("converged") for c in certs if c in g.nodes}, "records": records, "codes": codes,
            "predictions": {p: g.nodes[p]["status"] for p in preds if p in g.nodes}}


def gaps(g: EvidenceGraph, suite: Optional[dict[str, Any]] = None, level: str = "claim") -> list[tuple[str, str, list[str]]]:
    """What is below its gate: unsupported or unconverged claims; capabilities without a converged certificate;
    directions below the evidence gates (needs ``suite``)."""
    if level == "claim":
        return [(k, v["verdict"], v["reasons"]) for k, v in g.of_kind("claim").items() if v["verdict"] != "supported"]
    if level == "capability":
        out: list[tuple[str, str, list[str]]] = []
        for k, v in g.of_kind("capability").items():
            certs = g.into(k, "certifies")
            if v["certifiable"] and not any(g.nodes[c].get("converged") for c in certs):
                out.append((k, "no converged stored certificate", []))
        return out
    if level == "direction":
        from .evidence_gates import evidence_gate_report
        return [(d, r["verdict"], r["missing"]) for d, r in evidence_gate_report(cast(dict[str, Any], suite)).items() if r["missing"]]
    raise ValueError("level is 'claim', 'capability' or 'direction'")


def snapshot(g: EvidenceGraph, version: str) -> dict[str, Any]:
    """The state of the graph that the change log compares: claims (value, verdict), checks (passed, class, value,
    status), certificates (value, converged), predictions (value, status), datasets (content hash, redistribution),
    protocols (verdict, amendments, registration) and watch-list items (status, promotion state)."""
    def num(x: Any) -> Optional[float]:
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    keep = {"claim": ("value", "verdict"), "check": ("passed", "evidence_class", "computed", "status"), "certificate": ("value", "converged"),
            "prediction": ("value", "status"), "dataset": ("content_hash", "redistribution"),
            "protocol": ("verdict", "amendments", "registered_before_data"), "watch": ("status", "state"), "target": ("status",)}
    nodes = {}
    for k, v in g.nodes.items():
        if v["kind"] in keep:
            nodes[k] = {a: (num(v.get(a)) if a in ("value", "computed") else v.get(a)) for a in keep[v["kind"]]}
    return {"version": version, "nodes": dict(sorted(nodes.items()))}


def diff(a: dict[str, Any], b: dict[str, Any], rtol: float = 1e-6, atol: float = 1e-12) -> dict[str, Any]:
    """What changed from snapshot ``a`` to ``b``: claims whose value or verdict changed, and the evidence that changed
    with them (checks, certificates, predictions), plus nodes added and removed. A number changes when it moves by more
    than ``rtol`` relative and ``atol`` absolute: residuals at the rounding level (a norm error of 4e-15 against 7e-15,
    from another machine's arithmetic) are not changes."""
    na, nb = a["nodes"], b["nodes"]

    def changed(x: Any, y: Any) -> bool:
        if x == y:
            return False
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return abs(x - y) > max(rtol * max(abs(x), abs(y)), atol)
        return True
    out: dict[str, Any] = {"from": a["version"], "to": b["version"], "added": sorted(set(nb) - set(na)), "removed": sorted(set(na) - set(nb)), "changed": {}}
    for k in sorted(set(na) & set(nb)):
        ch = {f: (na[k].get(f), nb[k].get(f)) for f in nb[k] if f in na[k] and changed(na[k].get(f), nb[k].get(f))}
        if ch:
            out["changed"][k] = ch
    out["claims_changed"] = sorted(k for k in out["changed"] if k.startswith("claim:"))
    return out


def save_snapshot(g: EvidenceGraph, version: str, directory: Optional[Path] = None) -> Path:
    d = Path(directory or SNAPSHOT_DIR)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"snapshot_{version}.json"
    p.write_text(json.dumps(snapshot(g, version), indent=0, sort_keys=True) + "\n")
    return p
