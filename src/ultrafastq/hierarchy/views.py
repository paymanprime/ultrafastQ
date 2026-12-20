# SPDX-License-Identifier: MIT
"""The mechanism view ``hierarchy_graph``, provided by this package.

The visual layer (layer 3) may not import the hierarchy (layer 4), so the hierarchy defines its view here and
registers it with :func:`ultrafastq.viz.register_mechanism` when it is imported. The builder returns the plain data of
a :class:`~ultrafastq.viz.MechanismScene`: the levels as a layered graph of their parents, and the stored consistency
cells by their status. Registering imports no matplotlib.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

__all__ = ["hierarchy_graph", "VIEW"]

_FAMILY_ROLES = ("electron", "harmonic", "driver", "quantum", "field2", "optic", "ink")
_STATUS_ROLE = {"consistent": "good", "inconsistent": "critical", "documented": "warning", "pending": "quiet"}


def hierarchy_graph(ctx: Any) -> Any:
    """The levels of the model hierarchy as a layered graph (each level one layer right of its deepest parent), and
    the cells of the consistency matrix by status, as stored."""
    from ..viz.mechanisms import Drawn
    from ..viz.mechanisms.panels import lab
    from ..viz.scene import Axis, Edge, Graph, Node, Plot, Series
    ids = list(ctx.call("hierarchy.list_levels"))
    get = ctx.fn("hierarchy.get_level")
    levels = {i: get(i) for i in ids}
    families = sorted({i.split("/")[0] for i in ids})
    role = {f: _FAMILY_ROLES[k % len(_FAMILY_ROLES)] for k, f in enumerate(families)}
    # each level by its name in its family, the full name for a name two families share
    short = Counter(i.split("/", 1)[-1] for i in ids)
    name = {i: (i.split("/", 1)[-1] if short[i.split("/", 1)[-1]] == 1 else i) for i in ids}
    nodes = tuple(Node(i, lab(name[i], "hierarchy.list_levels", anchor="levels"), i.split("/")[0],
                       role=role[i.split("/")[0]]) for i in ids)
    edges = []
    for i in ids:
        for parent in getattr(levels[i], "parents", ()) or ():
            if parent in levels:
                # from the level a level is calibrated or validated against (its parent) to the level itself
                edges.append(Edge(parent, i, "validates", role="quiet", directed=True))
    g = Graph("levels", nodes, tuple(edges), layout="layered", span=2,
              title=f"{len(ids)} levels and their {len(edges)} parent links (colour: family)")
    cells = list(ctx.call("hierarchy.consistency_matrix"))
    index = {i: k for k, i in enumerate(ids)}
    by: dict[str, list[tuple[int, int]]] = {}
    for c in cells:
        lo, hi = getattr(c, "lower", None), getattr(c, "higher", None)
        if lo in index and hi in index:
            by.setdefault(str(getattr(c, "status", "pending")), []).append((index[lo], index[hi]))
    counts = Counter(str(getattr(c, "status", "pending")) for c in cells)
    series = []
    for status in ("consistent", "documented", "inconsistent", "pending"):
        pts = by.get(status, [])
        if pts:
            a = np.array(pts, float)
            series.append(Series("scatter", {"x": a[:, 0], "y": a[:, 1]}, _STATUS_ROLE[status],
                                 "hierarchy.consistency_matrix",
                                 label=lab(f"{status} ({counts[status]})", "hierarchy.consistency_matrix",
                                           anchor="cells")))
    p2 = Plot("cells", tuple(series), Axis("lower level (list index)"),
              Axis("higher level (list index)", limits=(-2.0, 1.4 * len(ids))),     # headroom for the legend
              title=f"the {len(cells)} consistency cells, as stored", span=2)
    for status, n in sorted(counts.items()):
        ctx.computed(status, n, "hierarchy.consistency_matrix", text=f"{status} = {n}")
    desc = (f"The {len(ids)} levels of the model hierarchy as a layered graph of their {len(edges)} parent links, and "
            f"the {len(cells)} consistency cells between levels by their stored status, each placed at the positions "
            f"of its two levels in list_levels() (not their rank): "
            + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) + ".")
    return Drawn((g, p2), "the stored hierarchy and consistency cells (benchmarks/data/consistency_cells.json; "
                 "consistency_matrix(compute=True) recomputes them in about 30 s)", desc, status="inside",
                 title="the model hierarchy", ncols=2)


def _register() -> Any:
    from ..viz.mechanisms import MechanismView, register_mechanism
    view = MechanismView(
        name="hierarchy_graph", area=0, title="the model hierarchy", applies_to=(),
        computes_with=("hierarchy.list_levels", "hierarchy.get_level", "hierarchy.consistency_matrix"),
        builder="ultrafastq.hierarchy.views:hierarchy_graph", params=(),
        validity=("model:the stored hierarchy and consistency cells",),
        anchor="tests/test_viz_mechanisms_anchors.py::test_hierarchy_graph_covers_every_level",
        provider="ultrafastq.hierarchy", notebooks=("0.10",), cold_ms=40.0)
    register_mechanism(view)
    return view


VIEW = _register()
