# SPDX-License-Identifier: MIT
"""The mechanism view ``evidence_graph``, provided by this package.

The visual layer (layer 3) may not import this package (layer 4), so it defines its view here and registers it with
:func:`ultrafastq.viz.register_mechanism` when it is imported. The builder returns the plain data of a
:class:`~ultrafastq.viz.MechanismScene`: the evidence behind one claim of the papers, as the evidence graph of the
stored validation suite holds it, and the size of that graph. Registering imports no matplotlib.
"""

from __future__ import annotations

import textwrap
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

__all__ = ["evidence_graph", "VIEW"]

_STATUS_ROLE = {"passed": "good", "failed": "critical", "unconverged": "warning"}
#: the evidence classes of checks, as a node counts them (benchmarks.dashboard.EVIDENCE_CLASSES)
_CLASS_WORDS = {"CF": "closed form", "MP": "published parameters", "MI": "illustrative model", "IC": "independent code",
                "RD": "reproduced data", "XR": "stored code output", "AR": "arithmetic"}
#: a claim's text as it is printed: its symbols set as a paper sets them
_PRINTED = (("g2 ", "g⁽²⁾ "), ("H2+", "H₂⁺"), ("E[u|click]", "E[u | click]"))


def _printed(text: str) -> str:
    """A claim's text with its symbols set as a paper sets them (:data:`_PRINTED`)."""
    for a, b in _PRINTED:
        text = text.replace(a, b)
    return text


def _wrapped(text: str, width: int = 30) -> str:
    """A node's label in lines of about ``width`` characters, a name of a record or a check kept whole."""
    return textwrap.fill(text, width, break_long_words=False, break_on_hyphens=False)


#: the stored graph of the last suite drawn, by the ``suite`` asked for, with the modification time of the file it
#: was built from (building it takes 0.1-0.5 s); a rewritten file is read again
_GRAPHS: dict[Optional[str], tuple[int, Any]] = {}


def _mtime(g: Any) -> int:
    return Path((getattr(g, "stored", None) or {})["path"]).stat().st_mtime_ns


def _stored_graph(ctx: Any, path: Optional[str]) -> Any:
    fn = ctx.fn("benchmarks.evidence.graph_from_stored")
    key = None if path is None else str(path)
    hit = _GRAPHS.get(key)
    if hit is not None:
        try:
            if _mtime(hit[1]) == hit[0]:
                return hit[1]
        except (OSError, KeyError):
            pass
    g = fn(key)
    _GRAPHS.clear()
    _GRAPHS[key] = (_mtime(g), g)
    return g


def evidence_graph(ctx: Any) -> Any:
    """One claim's evidence as a layered graph (the claim, its checks grouped by record and status, its
    certificates and predictions, then the records, codes and datasets the checks test against), and the counts of
    the stored graph's nodes."""
    from .. import __version__
    from ..viz.mechanisms import Drawn
    from ..viz.mechanisms.panels import lab, mark
    from ..viz.mechanisms.validity import verdict_check
    from ..viz.scene import Axis, Edge, Graph, Node, Plot, Series
    g = _stored_graph(ctx, ctx["suite"])
    stored = getattr(g, "stored", {}) or {}
    version = str(stored.get("computed_with") or "?")
    cid = str(ctx["claim"])
    of_kind, out = ctx.method(g, "of_kind"), ctx.method(g, "out")
    claims = of_kind("claim")
    if cid not in claims:
        raise ValueError(f"no claim {cid!r} in the stored evidence graph; its claims are {', '.join(sorted(claims))}")
    ev = ctx.call("benchmarks.evidence.evidence_for", g, cid)
    src = "benchmarks.evidence.graph_from_stored"
    claim = claims[cid]
    # the claim's own checks decide its verdict; the other checks of its records add evidence classes when they pass
    # and are context when they fail (benchmarks.claims.claim_verdict)
    spec = next((c for c in ctx.fn("benchmarks.claims.CLAIMS") if c.id == cid), None)
    own = {f"check:{c}" if not str(c).startswith("check:") else str(c) for c in (spec.checks if spec else ())}
    value = claim.get("value")
    # the value with no more digits than its certificates support (benchmarks.claims.certified_format)
    fmt = ctx.fn("benchmarks.claims.certified_format")(spec) if spec is not None else "{:.3g}"
    shown = f" = {fmt.format(value)}{' ' + claim['unit'] if claim.get('unit') else ''}" if isinstance(value, float) else ""
    # the claim by what it states ("g⁽²⁾ of H19 of argon under single-mode BSV = 5.8: supported")
    stated = _printed(str(claim.get("text") or cid.split(":", 1)[1]))
    head = f"{stated}{shown}: {claim['verdict']}"
    # the claim stands alone in its layer: a long claim takes wider lines, so that it does not crowd the layer below
    nodes = [Node("claim", lab(_wrapped(head, 30 if len(head) <= 90 else 40), src, anchor="evidence"),
                  "claim", role="good" if claim["verdict"] == "supported" else "critical")]
    edges = []
    groups: Counter = Counter()
    classes: dict[tuple[str, str], Counter] = {}                       # each group's checks by evidence class
    decisive: set = set()                                             # the groups holding one of the claim's own checks
    reached: dict[str, set[str]] = {}
    for dst in out(cid, "supported_by"):
        node = g.nodes.get(dst)
        if node is None:
            continue
        if node["kind"] == "check":
            # the checks grouped by record and status, each group counting its checks by evidence class
            rec = dst.split(":", 1)[1].split("/")[0]
            status = str(node.get("status", "passed" if node.get("passed") else "failed"))
            groups[(rec, status)] += 1
            classes.setdefault((rec, status), Counter())[str(node.get("evidence_class") or "?")] += 1
            if dst in own:
                decisive.add((rec, status))
            reached.setdefault(f"grp:{rec}:{status}", set()).update(
                d for d in out(dst, "tests_against") if d.split(":", 1)[0] in ("record", "code", "dataset")
                and d != f"record:{rec}")
        elif node["kind"] in ("certificate", "prediction"):
            nid = f"{node['kind']}:{dst.split(':', 1)[1]}"
            if node["kind"] == "certificate":
                verdict = str(node.get("verdict") or "valid")
                ok = bool(node.get("converged")) and verdict == "valid"
                text = ("certificate" + ("" if node.get("converged") else ", not converged")
                        + ("" if verdict == "valid" else f", {verdict}"))
            else:
                ok = node.get("status") != "superseded"
                text = f"prediction ({node.get('status')})"
            nodes.append(Node(nid, lab(text, src, anchor="evidence"), node["kind"], role="good" if ok else "warning"))
            edges.append(Edge("claim", nid, "supported_by", role="quiet", directed=True))
    for (rec, status), n in sorted(groups.items(), key=lambda kv: (-kv[1], kv[0])):
        gid = f"grp:{rec}:{status}"
        outside = status != "passed" and (rec, status) not in decisive
        by = ", ".join(f"{k} {_CLASS_WORDS.get(c, c)}" for c, k in sorted(classes[(rec, status)].items(),
                                                                          key=lambda ck: (-ck[1], ck[0])))
        text = (f"{n} check{'s' if n != 1 else ''} {status} ({by}) of the record {rec}"
                + ("; not in the verdict" if outside else ""))
        nodes.append(Node(gid, lab(_wrapped(text), src, anchor="evidence"), "checks", value=float(n),
                          role=_STATUS_ROLE.get(status, "quiet")))
        edges.append(Edge("claim", gid, "supported_by", role="quiet", directed=True))
    targets = sorted({t for ts in reached.values() for t in ts})
    for t in targets:
        kind, name = t.split(":", 1)
        nodes.append(Node(t, lab(f"record {name}" if kind == "record" else f"{kind}: {name}", src, anchor="evidence"),
                          kind, role="ink" if kind == "record" else "quiet"))
    for gid, ts in sorted(reached.items()):
        for t in sorted(ts):
            edges.append(Edge(gid, t, "tests_against", role="quiet", directed=True))
    graph = Graph("evidence", tuple(nodes), tuple(edges), layout="layered",
                  title=f"the evidence of the claim: {stated}", span=2, flow="down")
    by_kind = Counter(v["kind"] for v in g.nodes.values())
    status = Counter(str(v.get("status")) for v in of_kind("check").values())
    others = sorted((k for k in by_kind if k != "check"), key=lambda k: (-by_kind[k], k))
    rows = [(f"checks {s}", float(status.get(s, 0)), _STATUS_ROLE[s]) for s in ("passed", "failed", "unconverged")]
    rows += [(k, float(by_kind[k]), "ink") for k in others]
    y = np.arange(len(rows), dtype=float)[::-1]                          # the first row at the top
    lo, hi = 0.7, 16.0 * max(v for _, v, _ in rows)                       # room for the labels right of the dots
    # a labelled dot plot on the log axis (a bar's length from an arbitrary floor would mean nothing), with row
    # guides; the names stand beside the dots, so that no long tick label needs the figure's margin
    series = [Series("segments", {"x0": np.full(y.size, lo), "y0": y, "x1": np.full(y.size, hi), "y1": y}, "grid",
                     src, style="dotted", weight="fine")]
    for i, (_, v, role) in enumerate(rows[:3]):
        if v > 0:                                                          # no dot for a status no check has
            series.append(Series("scatter", {"x": np.array([v]), "y": y[i:i + 1]}, role, src))
    series.append(Series("scatter", {"x": np.array([v for _, v, _ in rows[3:]]), "y": y[3:]}, "ink", src))
    names = tuple(mark("text", (1.3 * max(v, lo), yy), f"{name}: {int(v)}", src, anchor="counts")
                  for yy, (name, v, _) in zip(y, rows))
    counts = Plot("counts", tuple(series), Axis("nodes", scale="log", limits=(lo, hi)),
                  Axis("", limits=(-0.7, len(rows) - 0.3), ticks=tuple((float(yy), "") for yy in y)),
                  marks=names, title=f"the stored graph: {len(g.nodes)} nodes (checks by status, the rest by kind)",
                  span=2, legend=False)
    for s in ("passed", "failed", "unconverged"):
        ctx.computed(f"checks {s}", int(status.get(s, 0)), src)
    ctx.computed("stored suite", version, src, text=f"as of the stored suite {version}")

    def _v(text: str) -> tuple[int, ...]:
        return tuple(int(x) for x in str(text).split(".")[:3] if x.isdigit())

    age = ("of this release" if version == __version__ else
           "of an older release" if _v(version) < _v(__version__) else "of a newer release")
    checks = (verdict_check("stored suite", age, "function:benchmarks.evidence.graph_from_stored",
                            {"of this release": "inside", "of an older release": "edge", "of a newer release": "edge"}),)
    n_checks = sum(groups.values())

    def count(n: int, word: str) -> str:
        return f"{n} {word}{'' if n == 1 else 's'}"

    # the suite drawn, named as what it is: the repository's stored suite, or the suite file given
    where = (f"the stored validation suite of release {version}" if ctx["suite"] is None else
             f"the suite stored in {ctx['suite']} (computed with release {version}; a frozen copy, so that the figure "
             f"does not move when the repository's suite is recomputed)")
    desc = (f"The evidence behind the claim {cid.split(':', 1)[1]} ({_printed(str(claim['text']))}), as the evidence graph of "
            f"{where} holds it: {count(n_checks, 'check')} grouped by record and status, "
            f"{count(len(ev['certificates']), 'certificate')} and {count(len(ev['predictions']), 'prediction')}, and "
            f"the records, codes and datasets the checks test against (a failed check that is not one of the claim's "
            f"own checks is not in its verdict); and the {len(g.nodes)} nodes of that suite's graph by kind.")
    return Drawn((graph, counts), f"the stored validation suite ({version}); the live suite takes minutes to compute",
                 desc, checks=checks, title="the evidence graph of the validation suite", ncols=2)


def _register() -> Any:
    from ..viz.mechanisms import MechanismView, ViewParam, register_mechanism
    view = MechanismView(
        name="evidence_graph", area=7, title="the evidence graph of the validation suite", applies_to=(),
        computes_with=("benchmarks.evidence.graph_from_stored", "benchmarks.evidence.evidence_for",
                       "benchmarks.evidence.EvidenceGraph.of_kind", "benchmarks.evidence.EvidenceGraph.out",
                       "benchmarks.claims.CLAIMS", "benchmarks.claims.certified_format"),
        builder="ultrafastq.benchmarks.views:evidence_graph",
        params=(ViewParam("claim", "claim:c4_share", symbol="claim",
                          doc="a claim of benchmarks.claims.CLAIMS, as its node id"),
                ViewParam("suite", None, symbol="stored suite", doc="a stored suite file (default the repository's)")),
        validity=("function:benchmarks.evidence.graph_from_stored", "model:the stored validation suite"),
        anchor="tests/test_viz_mechanisms_anchors.py::test_evidence_graph_counts_the_stored_checks",
        release="2.33.0", provider="ultrafastq.benchmarks", notebooks=("7.14", "7.15"), cold_ms=550.0)
    # the gallery draws the view as a reader calls it, on the repository's stored suite;
    # only the baseline draws the frozen copy (viz.testing.EVIDENCE_SUITE), so that its image does not move whenever
    # the repository's suite is recomputed
    register_mechanism(view)
    return view


VIEW = _register()
