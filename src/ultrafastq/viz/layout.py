# SPDX-License-Identifier: MIT
"""Placing elements, routing beams and placing labels.

* :func:`layout_beamline` orders the elements by their beams (a topological sort, ties by insertion order) and places
  the main path left to right, ``gap`` apart. A port pointing at ±90° (a splitter's ``out_r``) opens a branch: its
  first element sits directly above the splitter (the first branch) or below it (the second), and the branch goes on
  to the right. An element with two incoming beams merges them at the larger of their x positions, and the shorter
  path reaches it with a direct beam. Same input, same coordinates. A port pointing at 180° places the next
  element to the left (the second row of a wrapped setup), and an element that only receives signal lines sits below
  the elements that send them, centred on them.
* :func:`beam_route` draws a beam from port to port: straight, with one corner, or with two; a beam into a
  translucent glyph (a lens, a jet) runs on to its centre. A signal line whose direct route would cross another
  element, or run along a beam, goes around them instead, with the fewest corners and crossings.
* :func:`layout_grid` tiles scenes into a panel grid.
* :func:`place_labels` places every label where it overlaps nothing: element names first, then parameters, notes and
  beam labels, each at the first of eight positions around its anchor (below, above, right, left, then the corners),
  stacked under the labels already there; failing those, on a spiral with a leader line. Text is measured with the
  renderer that draws it.
"""

from __future__ import annotations

import heapq
import math
import textwrap
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional, Sequence, cast

from .glyphs import GlyphSpec, element_box, glyph_info, place_ports, ports_of
from .scene import Beam, Element, Label, Scene
from .style import Theme, get_theme

if TYPE_CHECKING:
    pass

__all__ = ["layout_beamline", "layout_grid", "layout_card", "place_labels", "beam_route", "scene_extent",
           "TextMetrics", "Placement", "PlacedLabels", "CardLayout", "topo_order", "ensure_layout"]

Point = tuple[float, float]
Box = tuple[float, float, float, float]

BEAM_HALF_WIDTH = 0.04          # beams count as obstacles 0.08 units wide
LABEL_GAP = 0.02                # the least space between two labels, in scene units
LABEL_GAP_X = 0.06              # side by side, a word space at least, so that the names below neighbouring
                                # elements never read as one line
LINESPACING = 1.15              # the line spacing of every label, measured and drawn alike


# ---------------------------------------------------------------------------------------------------------------------
# beamline layout
# ---------------------------------------------------------------------------------------------------------------------

def topo_order(scene: Scene) -> list[str]:
    """The element ids in beam order: a topological sort from the elements with no incoming beam, ties broken by
    insertion order; elements on a cycle follow in insertion order."""
    ids = [e.id for e in scene.elements]
    index = {eid: i for i, eid in enumerate(ids)}
    indeg = {eid: 0 for eid in ids}
    succ: dict[str, list[str]] = {eid: [] for eid in ids}
    for b in scene.beams:
        s, d = b.src[0], b.dst[0]
        if s in index and d in index and s != d:
            succ[s].append(d)
            indeg[d] += 1
    ready = [(index[e], e) for e in ids if indeg[e] == 0]
    heapq.heapify(ready)
    out: list[str] = []
    while ready:
        _, eid = heapq.heappop(ready)
        out.append(eid)
        for d in succ[eid]:
            indeg[d] -= 1
            if indeg[d] == 0:
                heapq.heappush(ready, (index[d], d))
    seen = set(out)
    out += [e for e in ids if e not in seen]
    return out


def _dims(spec: GlyphSpec, e: Element) -> tuple[float, float]:
    x0, y0, x1, y1 = element_box(spec, (0.0, 0.0), e.size, e.angle, False)
    return (x1 - x0, y1 - y0)


def _overlaps(a: Box, b: Box, pad: float = 0.0) -> bool:
    return a[0] < b[2] + pad and a[2] > b[0] - pad and a[1] < b[3] + pad and a[3] > b[1] - pad


def _port_angle(spec: GlyphSpec, port: str, angle: float, mirror: bool, extra: Optional[Any] = None) -> float:
    p = {**spec.ports, **dict(extra or {})}[port]
    a = float((-p.angle if mirror else p.angle) + angle)
    return ((a + 180.0) % 360.0) - 180.0


def layout_beamline(scene: Scene, *, gap: float = 0.4, beside: bool = False) -> Scene:
    """A new scene with every element placed along its beams (``Element.at`` set; a splitter whose reflected beam
    goes down, or whose second input comes from above, is mirrored). With ``beside`` (the composed setups), an
    element reached by a beam going up or down, whose input is on its left side, is placed beside the beam, which
    turns once into it."""
    if scene.layout == "grid":
        raise ValueError("layout_beamline places the elements of one scene; a grid scene holds panels")
    els = {e.id: e for e in scene.elements}
    specs = {e.id: glyph_info(e.glyph) for e in scene.elements}
    incoming: dict[str, list[Beam]] = {e.id: [] for e in scene.elements}
    outgoing: dict[str, list[Beam]] = {e.id: [] for e in scene.elements}
    for b in scene.beams:
        if b.dst[0] in incoming and b.src[0] in outgoing:
            incoming[b.dst[0]].append(b)
            outgoing[b.src[0]].append(b)
    pos: dict[str, Point] = {}
    mirror: dict[str, bool] = {eid: e.mirror for eid, e in els.items()}
    boxes: list[Box] = []
    branches = 0
    for eid in topo_order(scene):
        e, spec = els[eid], specs[eid]
        w, h = _dims(spec, e)
        inc = [b for b in incoming[eid] if b.src[0] in pos]
        direction = (1.0, 0.0)
        if not inc:
            if not pos:
                p = (0.0, 0.0)
            else:                                   # a further source: a new path below what is placed
                low = min(bx[1] for bx in boxes)
                left = min(bx[0] for bx in boxes)
                p = (left + w / 2, low - gap - h / 2)
                direction = (0.0, -1.0)
        else:
            proposals: list[tuple[Point, Beam]] = []
            for b in inc:
                src = b.src[0]
                (sx, sy), (sw, sh) = pos[src], _dims(specs[src], els[src])
                a = _port_angle(specs[src], b.src[1], els[src].angle, mirror[src], els[src].ports)
                # a beam that leaves upwards or downwards into an input on the element's left side turns once
                # into it: the element sits beside the beam, not across it
                dx = 0.0
                if beside and abs(abs(a) - 90.0) < 1.0 and b.dst[1] in {**spec.ports, **dict(e.ports)}:
                    pin = {**spec.ports, **dict(e.ports)}[b.dst[1]]
                    if abs(_port_angle(spec, b.dst[1], e.angle, mirror[eid], e.ports)) < 1.0 and pin.at[0] < 0:
                        dx = -pin.at[0] * e.size + gap / 2
                if abs(abs(a) - 90.0) < 1.0:
                    # a branch starts above (or below) the port it leaves from, which a pair crystal has at its
                    # upper cone's corner rather than at its centre
                    px = place_ports(specs[src], pos[src], els[src].size, els[src].angle, mirror[src],
                                     els[src].ports)[b.src[1]][0][0]
                    if a > 0:
                        proposals.append(((px + dx, sy + sh / 2 + gap + h / 2), b))
                        direction = (0.0, 1.0)
                    else:
                        proposals.append(((px + dx, sy - sh / 2 - gap - h / 2), b))
                        direction = (0.0, -1.0)
                elif abs(abs(a) - 180.0) < 1.0:             # the second row of a wrapped setup runs leftwards
                    proposals.append(((sx - sw / 2 - gap - w / 2, sy), b))
                    direction = (-1.0, 0.0)
                else:
                    proposals.append(((sx + sw / 2 + gap + w / 2, sy), b))
            if len(proposals) == 1:
                p = proposals[0][0]
            elif all(b.carries == "signal" for b in inc):  # signal lines: below the senders, centred on them
                direction = (0.0, -1.0)
                p = (sum(pp[0][0] for pp in proposals) / len(proposals), min(pp[0][1] for pp in proposals))
            else:                                   # a merge: at the larger x, on the path into the main input
                direction = (1.0, 0.0)
                x = max(pp[0][0] for pp in proposals)
                primary = next((pp for pp in proposals if pp[1].dst[1] == "in"), proposals[0])
                p = (x, primary[0][1])
        p = _free(p, w, h, boxes, direction, gap)
        pos[eid] = p
        boxes.append((p[0] - w / 2, p[1] - h / 2, p[0] + w / 2, p[1] + h / 2))
        # a splitter: mirrored when its second input comes from above, or when its branch is the second one
        if "out_r" in ports_of(e) or "in_r" in ports_of(e):
            # an arm without elements that left upwards at the same height comes from above too
            from_above = [b for b in inc if b.dst[1] == "in_r" and (pos[b.src[0]][1] > p[1] + 1e-9 or (
                abs(pos[b.src[0]][1] - p[1]) < 1e-9
                and abs(_port_angle(specs[b.src[0]], b.src[1], els[b.src[0]].angle, mirror[b.src[0]],
                                    els[b.src[0]].ports) - 90.0) < 1.0))]
            from_below = [b for b in inc if b.dst[1] == "in_r" and pos[b.src[0]][1] < p[1] - 1e-9]
            branching = any(b.src[1] == "out_r" for b in outgoing[eid])
            if not e.mirror:
                if from_above:
                    mirror[eid] = True
                elif from_below:
                    mirror[eid] = False
                elif branching:
                    mirror[eid] = branches % 2 == 1
            if branching:
                branches += 1
    new = tuple(replace(e, at=pos[e.id], mirror=mirror[e.id]) for e in scene.elements)
    return replace(scene, elements=new)


def _free(p: Point, w: float, h: float, boxes: Sequence[Box], direction: Point, gap: float) -> Point:
    """``p`` moved along ``direction`` until the element's box overlaps no placed box."""
    x, y = p
    for _ in range(200):
        box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        hit = [b for b in boxes if _overlaps(box, b, gap * 0.25)]
        if not hit:
            return (x, y)
        if direction[0] > 0:
            x = max(b[2] for b in hit) + gap + w / 2
        elif direction[0] < 0:
            x = min(b[0] for b in hit) - gap - w / 2
        elif direction[1] > 0:
            y = max(b[3] for b in hit) + gap + h / 2
        else:
            y = min(b[1] for b in hit) - gap - h / 2
    return (x, y)


# ---------------------------------------------------------------------------------------------------------------------
# beam routes
# ---------------------------------------------------------------------------------------------------------------------

def _unit(deg: float) -> Point:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (0.0 if abs(c) < 1e-12 else c, 0.0 if abs(s) < 1e-12 else s)


def _ray_hit(a: Point, u: Point, box: Box) -> Optional[Point]:
    """Where the ray from ``a`` along ``u`` enters ``box`` (``None`` if it misses it or starts inside)."""
    t0, t1 = 0.0, math.inf
    for k, (lo, hi) in enumerate(((box[0], box[2]), (box[1], box[3]))):
        if abs(u[k]) < 1e-12:
            if not lo <= a[k] <= hi:
                return None
            continue
        ta, tb = (lo - a[k]) / u[k], (hi - a[k]) / u[k]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    if t0 > t1 or t0 <= 1e-9:
        return None
    return (a[0] + u[0] * t0, a[1] + u[1] * t0)


def _route(a: Point, ua: Point, b: Point, ub: Point, dst_box: Box) -> list[Point]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    if math.hypot(dx, dy) < 1e-9:
        return [a, b]
    cross = ua[0] * ub[1] - ua[1] * ub[0]
    dot = ua[0] * ub[0] + ua[1] * ub[1]
    along = dx * ua[0] + dy * ua[1]
    if abs(cross) < 1e-9 and dot > 0:                       # parallel, same way
        side = dx * ua[1] - dy * ua[0]
        if abs(side) < 1e-9 and along > 0:
            return [a, b]
        if along > 0:
            m1 = (a[0] + ua[0] * along / 2, a[1] + ua[1] * along / 2)
            m2 = (b[0] - ub[0] * along / 2, b[1] - ub[1] * along / 2)
            return [a, m1, m2, b]
    elif abs(dot) < 1e-9:                                   # perpendicular: one corner
        c = (a[0] + ua[0] * along, a[1] + ua[1] * along)
        if along > 1e-9 and (b[0] - c[0]) * ub[0] + (b[1] - c[1]) * ub[1] > 1e-9:
            return [a, c, b]
    elif dot < -1.0 + 1e-9 and abs(along) < 1e-9:           # out of one side, into the same side: a bridge
        lift = 0.4
        return [a, (a[0] + ua[0] * lift, a[1] + ua[1] * lift), (b[0] - ub[0] * lift, b[1] - ub[1] * lift), b]
    hit = _ray_hit(a, ua, dst_box)
    if hit is not None:
        return [a, hit]
    return [a, b]


def _placed(e: Element) -> tuple[GlyphSpec, Point]:
    if e.at is None:
        raise ValueError(f"element {e.id!r} has no position: lay the scene out first")
    return glyph_info(e.glyph), e.at


SIGNAL_CLEARANCE = 0.12        # a rerouted signal line keeps this far from the glyphs it passes
SIGNAL_STUB = 0.15             # and leaves and enters its ports straight for this length


def _crosses(p: Point, q: Point, box: Box, pad: float = 0.0) -> bool:
    """Whether the axis-parallel segment p–q passes through the inside of ``box`` (grown by ``pad``)."""
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    if abs(p[1] - q[1]) < 1e-9:                              # horizontal
        lo, hi = sorted((p[0], q[0]))
        return y0 + 1e-9 < p[1] < y1 - 1e-9 and lo < x1 - 1e-9 and hi > x0 + 1e-9
    if abs(p[0] - q[0]) < 1e-9:                              # vertical
        lo, hi = sorted((p[1], q[1]))
        return x0 + 1e-9 < p[0] < x1 - 1e-9 and lo < y1 - 1e-9 and hi > y0 + 1e-9
    # a slanted segment (a direct route's fallback): any of its short pieces inside the box
    return any(_overlaps(sb, (x0, y0, x1, y1)) for sb in _segment_boxes(p, q, half=0.0))


def _along(p: Point, q: Point, r: Point, s: Point, tol: float = 0.05) -> bool:
    """Whether the axis-parallel segments p–q and r–s run along each other (collinear within ``tol``, overlapping)."""
    if abs(p[1] - q[1]) < 1e-9 and abs(r[1] - s[1]) < 1e-9 and abs(p[1] - r[1]) < tol:
        a0, a1 = sorted((p[0], q[0]))
        b0, b1 = sorted((r[0], s[0]))
        return min(a1, b1) - max(a0, b0) > tol
    if abs(p[0] - q[0]) < 1e-9 and abs(r[0] - s[0]) < 1e-9 and abs(p[0] - r[0]) < tol:
        a0, a1 = sorted((p[1], q[1]))
        b0, b1 = sorted((r[1], s[1]))
        return min(a1, b1) - max(a0, b0) > tol
    return False


def _cuts(p: Point, q: Point, r: Point, s: Point) -> bool:
    """Whether a horizontal and a vertical segment cross (one each way)."""
    if abs(p[1] - q[1]) < 1e-9 and abs(r[0] - s[0]) < 1e-9:
        h, v = (p, q), (r, s)
    elif abs(p[0] - q[0]) < 1e-9 and abs(r[1] - s[1]) < 1e-9:
        h, v = (r, s), (p, q)
    else:
        return False
    x, y = v[0][0], h[0][1]
    return (min(h[0][0], h[1][0]) < x < max(h[0][0], h[1][0])
            and min(v[0][1], v[1][1]) < y < max(v[0][1], v[1][1]))


def _signal_route(scene: Scene, beam: Beam, pts: list[Point], pa: Point, ua: Point, pb: Point,
                  ub: Point) -> list[Point]:
    """A signal line's route: its direct route when that passes no other element closely and runs along no beam, else
    the orthogonal path around them with the fewest corners and beam crossings, leaving its port straight and entering a
    signal unit straight at its top or at either side."""
    boxes = []
    for e in scene.elements:
        spec, at = _placed(e)
        boxes.append((e.id, element_box(spec, at, e.size, e.angle, e.mirror)))
    others = [b for _, b in boxes]
    ends = (beam.src[0], beam.dst[0])
    lines = []                                               # the segments of the beams that are not signal lines
    for b in scene.beams:
        if b.carries == "signal" or b is beam:
            continue
        s_, d_ = scene.find(b.src[0]), scene.find(b.dst[0])
        ss, sa = _placed(s_)
        ds, da = _placed(d_)
        p0, a0 = place_ports(ss, sa, s_.size, s_.angle, s_.mirror, s_.ports)[b.src[1]]
        p1, a1 = place_ports(ds, da, d_.size, d_.angle, d_.mirror, d_.ports)[b.dst[1]]
        q = _route(p0, _unit(a0), p1, _unit(a1), element_box(ds, da, d_.size, d_.angle, d_.mirror))
        lines += list(zip(q, q[1:]))

    def blocked(p: Point, q: Point, own: bool = False, pad: float = 0.08) -> bool:
        for eid, bx in boxes:
            if own and eid in ends:
                continue
            if _crosses(p, q, bx, 0.0 if eid in ends else pad):
                return True
        return any(_along(p, q, r, s) for r, s in lines)

    direct = list(zip(pts, pts[1:]))
    if not any(blocked(p, q, own=True, pad=0.05) for p, q in direct):
        return pts
    m, stub = SIGNAL_CLEARANCE, SIGNAL_STUB
    s0 = (pa[0] + ua[0] * stub, pa[1] + ua[1] * stub)
    # where it may enter: its port, and a signal unit (a box that takes signal lines) also at either side's middle
    entries = [(pb, ub)]
    dst = scene.find(beam.dst[0])
    if dst.glyph == "unit":
        db = dict(boxes)[dst.id]
        cy = (db[1] + db[3]) / 2
        entries += [((db[0], cy), (1.0, 0.0)), ((db[2], cy), (-1.0, 0.0))]
    goals = {(round(p[0] - u[0] * stub, 6), round(p[1] - u[1] * stub, 6)): (p, (round(u[0]), round(u[1])))
             for p, u in entries}
    xs = sorted({round(v, 6) for v in [s0[0]] + [g[0] for g in goals] + [b[0] - m for b in others]
                 + [b[2] + m for b in others]})
    ys = sorted({round(v, 6) for v in [s0[1]] + [g[1] for g in goals] + [b[1] - m for b in others]
                 + [b[3] + m for b in others]})

    def inside(p: Point) -> bool:
        return any(b[0] - m + 1e-6 < p[0] < b[2] + m - 1e-6 and b[1] - m + 1e-6 < p[1] < b[3] + m - 1e-6
                   for b in others)
    start = (round(s0[0], 6), round(s0[1], 6))
    nodes = {(x, y) for x in xs for y in ys if not inside((x, y))} | {start} | set(goals)
    by_row: dict[float, list[float]] = {}
    by_col: dict[float, list[float]] = {}
    for x, y in nodes:
        by_row.setdefault(y, []).append(x)
        by_col.setdefault(x, []).append(y)
    nbrs: dict[Point, list[Point]] = {n: [] for n in nodes}
    for y, row in by_row.items():
        row.sort()
        for x0, x1 in zip(row, row[1:]):
            nbrs[(x0, y)].append((x1, y))
            nbrs[(x1, y)].append((x0, y))
    for x, col in by_col.items():
        col.sort()
        for y0, y1 in zip(col, col[1:]):
            nbrs[(x, y0)].append((x, y1))
            nbrs[(x, y1)].append((x, y0))
    bend, cross = 0.35, 0.6
    first = (round(ua[0]), round(ua[1]))
    # Dijkstra over (node, heading): length, a cost for each corner and for each beam crossed
    heap: list[tuple[float, int, Point, tuple[int, int], tuple[Point, ...]]] = [(0.0, 0, start, first, (start,))]
    best: dict[tuple[Point, tuple[int, int]], float] = {}
    count = 0
    found: Optional[tuple[Point, ...]] = None
    end = pb
    while heap:
        cost, _, node, head, path = heapq.heappop(heap)
        if node in goals and (head == goals[node][1] or len(path) == 1):
            found, end = path, goals[node][0]
            break
        if best.get((node, head), math.inf) <= cost:
            continue
        best[(node, head)] = cost
        for nxt in nbrs.get(node, ()):
            dx, dy = nxt[0] - node[0], nxt[1] - node[1]
            h = (int(math.copysign(1, dx)) if abs(dx) > 1e-9 else 0, int(math.copysign(1, dy)) if abs(dy) > 1e-9 else 0)
            if h == (-head[0], -head[1]) or blocked(node, nxt):
                continue
            c = cost + math.hypot(dx, dy) + (bend if h != head else 0.0)
            c += cross * sum(1 for r, s in lines if _cuts(node, nxt, r, s))
            count += 1
            heapq.heappush(heap, (c, count, nxt, h, path + (nxt,)))
    if found is None:
        return pts
    route = [pa, *found, end]
    out = [route[0]]
    for k in range(1, len(route) - 1):                     # drop the points on a straight run
        q0, q1, q2 = out[-1], route[k], route[k + 1]
        if abs((q1[0] - q0[0]) * (q2[1] - q1[1]) - (q1[1] - q0[1]) * (q2[0] - q1[0])) > 1e-9:
            out.append(q1)
    out.append(route[-1])
    return out


def beam_route(scene: Scene, beam: Beam) -> list[Point]:
    """The polyline of a beam in scene units, from its source port to its destination port (on to the centre of a
    translucent glyph at either end); a signal line around the elements its direct route would cross."""
    src, dst = scene.find(beam.src[0]), scene.find(beam.dst[0])
    s_spec, s_at = _placed(src)
    d_spec, d_at = _placed(dst)
    pa, aa = place_ports(s_spec, s_at, src.size, src.angle, src.mirror, src.ports)[beam.src[1]]
    pb, ab = place_ports(d_spec, d_at, dst.size, dst.angle, dst.mirror, dst.ports)[beam.dst[1]]
    box = element_box(d_spec, d_at, dst.size, dst.angle, dst.mirror)
    pts = _route(pa, _unit(aa), pb, _unit(ab), box)
    if beam.carries == "signal" and not s_spec.through and not d_spec.through:
        pts = _signal_route(scene, beam, pts, pa, _unit(aa), pb, _unit(ab))
    if s_spec.through:
        pts = [s_at] + pts
    if d_spec.through:
        pts = pts + [d_at]
    out = [pts[0]]
    for q in pts[1:]:
        if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 1e-9:
            out.append(q)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# text metrics and label placement
# ---------------------------------------------------------------------------------------------------------------------

class TextMetrics:
    """Text extents measured with matplotlib's Agg renderer, the one that draws them, cached by text and font.

    ``scale`` is the figure's inches per scene unit; :meth:`size` gives a text's width and height in scene units."""

    _cache: dict[tuple[str, float, str, str, str], tuple[float, float]] = {}

    def __init__(self, theme: Optional[Theme] = None, scale: Optional[float] = None) -> None:
        self.theme = theme if theme is not None else get_theme()
        self.scale = float(scale if scale is not None else self.theme.unit_in)
        self._fig: Any = None

    def inches(self, text: str, size: float, weight: str = "normal", style: str = "normal") -> tuple[float, float]:
        """Width and height of ``text`` in inches."""
        fonts = self.theme.fonts
        key = (text, float(size), weight, style, ",".join(fonts))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if self._fig is None:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            self._fig = Figure(dpi=100)
            FigureCanvasAgg(self._fig)
        from matplotlib.font_manager import FontProperties
        from matplotlib.text import Text
        font = FontProperties(family=list(fonts), size=size, weight=cast(Any, weight), style=cast(Any, style))
        t = Text(0.0, 0.0, text, fontproperties=font, va="center", ha="center", linespacing=LINESPACING)
        t.set_figure(self._fig)
        bb = t.get_window_extent(self._fig.canvas.get_renderer())
        out = (bb.width / self._fig.dpi, bb.height / self._fig.dpi)
        self._cache[key] = out
        return out

    def size(self, text: str, size: float, weight: str = "normal", style: str = "normal") -> tuple[float, float]:
        w, h = self.inches(text, size, weight, style)
        return (w / self.scale, h / self.scale)

    def with_scale(self, scale: float) -> "TextMetrics":
        m = TextMetrics(self.theme, scale)
        m._fig = self._fig
        return m


@dataclass(frozen=True)
class Placement:
    """Where a label is drawn: its centre, the text as drawn (wrapped, or with a provenance mark), the font, the
    alignment, the box it covers and an optional leader line from its anchor."""

    label: Label
    text: str
    x: float
    y: float
    size: float
    weight: str = "normal"
    style: str = "normal"
    colour: str = "ink"
    ha: str = "center"
    va: str = "center"
    box: Box = (0.0, 0.0, 0.0, 0.0)
    leader: Optional[tuple[Point, Point]] = None
    frame: Optional[str] = None             # "assumed" (dashed) or "derived" (dash-dot)


@dataclass(frozen=True)
class PlacedLabels:
    """Every label of a scene with its placement, in placement order, and the frames of the scene's groups (each
    around its members and their labels)."""

    placements: tuple[Placement, ...]
    frames: tuple[tuple[str, Box], ...] = ()

    def __iter__(self) -> Any:
        return iter(self.placements)

    def __len__(self) -> int:
        return len(self.placements)

    def boxes(self) -> list[Box]:
        return [p.box for p in self.placements] + [b for _, b in self.frames]


def label_look(lab: Label, theme: Theme) -> tuple[str, str, str, str, Optional[str]]:
    """How a label's provenance looks: the text as drawn, the font style, the colour role and the frame.

    set and stated: plain; default: "(default)" after it; computed: italic; assumed: a dashed frame and the word
    "assumed"; derived: a dash-dot frame and the word "derived"; unstated: a grey "?". A badge is small, in a solid
    frame; a label with a footnote ends with the footnote's number, raised."""
    text, style, colour, frame = lab.text, "normal", "ink", None
    if lab.role == "badge":
        return lab.text, "normal", "quiet", "normal", "badge"
    if lab.role == "note":
        colour = "quiet"
    if lab.provenance == "default" and lab.role == "param":
        text = f"{lab.text} (default)"
    elif lab.provenance == "computed" and not str(lab.source or "").startswith("closed form"):
        style = "italic"
    elif lab.provenance == "assumed":                   # one space, so that an SVG and a PNG read alike
        text, frame = f"{lab.text} assumed", "assumed"
    elif lab.provenance == "derived":
        text, frame = f"{lab.text} derived", "derived"
    elif lab.provenance == "unstated":
        text, colour = (f"{lab.text} ?" if lab.text else "?"), "quiet"
    if lab.note is not None:
        # after a value, a unit, a bracket or a formula the note is bracketed, ⁽⁴⁾, which no power reads as
        value_like = bool(text) and (text[-1].isdigit() or text[-1] in ")]⁰¹²³⁴⁵⁶⁷⁸⁹⁻" or text[-1].isupper()
                                     or bool(lab.unit and text.endswith(str(lab.unit))))
        text = f"{text}\u2009⁽{superscript(lab.note)}⁾" if value_like else f"{text}{superscript(lab.note)}"
    weight = "bold" if lab.role == "name" else "normal"
    return text, style, colour, weight, frame


_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def superscript(n: int) -> str:
    """A footnote number, raised: ``superscript(12)`` is "¹²"."""
    return str(int(n)).translate(_SUP)


def _font_size(lab: Label, theme: Theme) -> float:
    if lab.role == "badge":
        return float(theme.sizes["small"])
    return float(theme.sizes["name"] if lab.role == "name" else theme.sizes["label"])


def group_box(scene: Scene, members: Sequence[str], extra: Sequence[Box] = (), pad: float = 0.16) -> Box:
    """The frame of a group: around its members' boxes (and ``extra`` boxes, their labels), ``pad`` outside."""
    boxes = []
    for m in members:
        e = scene.find(m)
        spec, at = _placed(e)
        boxes.append(element_box(spec, at, e.size, e.angle, e.mirror))
    boxes += list(extra)
    return (min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad, max(b[2] for b in boxes) + pad,
            max(b[3] for b in boxes) + pad)


def frame_edges(box: Box, half: float = 0.02) -> list[Box]:
    """The four edges of a frame, as thin boxes (obstacles for the labels placed after it)."""
    x0, y0, x1, y1 = box
    return [(x0 - half, y0 - half, x1 + half, y0 + half), (x0 - half, y1 - half, x1 + half, y1 + half),
            (x0 - half, y0 - half, x0 + half, y1 + half), (x1 - half, y0 - half, x1 + half, y1 + half)]


def obstacles(scene: Scene) -> list[Box]:
    """The boxes labels must avoid: glyph boxes and beam segments widened to 0.08 units."""
    out: list[Box] = []
    for e in scene.elements:
        spec, at = _placed(e)
        out.append(element_box(spec, at, e.size, e.angle, e.mirror))
        if e.inset is not None:
            out.append(_inset_slot(e, spec))
    for b in scene.beams:
        pts = beam_route(scene, b)
        for p, q in zip(pts, pts[1:]):
            out += _segment_boxes(p, q)
    return out


def _segment_boxes(p: Point, q: Point, step: float = 0.08, half: float = BEAM_HALF_WIDTH) -> list[Box]:
    """A segment as boxes ``half`` wide on each side: one box if it is horizontal or vertical, else one per
    ``step``."""
    hw = half
    if abs(p[0] - q[0]) < 1e-9 or abs(p[1] - q[1]) < 1e-9:
        return [(min(p[0], q[0]) - hw, min(p[1], q[1]) - hw, max(p[0], q[0]) + hw, max(p[1], q[1]) + hw)]
    n = max(1, int(math.hypot(q[0] - p[0], q[1] - p[1]) / step))
    out = []
    for k in range(n):
        a = (p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n)
        b = (p[0] + (q[0] - p[0]) * (k + 1) / n, p[1] + (q[1] - p[1]) * (k + 1) / n)
        out.append((min(a[0], b[0]) - hw, min(a[1], b[1]) - hw, max(a[0], b[0]) + hw, max(a[1], b[1]) + hw))
    return out


INSET_SLOT = (2.4, 1.6)


def _inset_slot(e: Element, spec: GlyphSpec) -> Box:
    """Where an element's inset goes in a beamline: above the element, 2.4 × 1.6 units."""
    assert e.at is not None
    x0, y0, x1, y1 = element_box(spec, e.at, e.size, e.angle, e.mirror)
    w, h = INSET_SLOT
    cx = (x0 + x1) / 2
    return (cx - w / 2, y1 + 0.35, cx + w / 2, y1 + 0.35 + h)


def scene_extent(scene: Scene, labels: Optional[PlacedLabels] = None) -> Box:
    """The extent of a laid-out scene: glyph boxes, beams, inset slots and, if given, the placed labels."""
    boxes = obstacles(scene)
    if labels is not None:
        boxes += labels.boxes()
        boxes += [(min(p.leader[0][0], p.leader[1][0]), min(p.leader[0][1], p.leader[1][1]),
                   max(p.leader[0][0], p.leader[1][0]), max(p.leader[0][1], p.leader[1][1]))
                  for p in labels if p.leader is not None]
    if not boxes:
        return (-0.5, -0.5, 0.5, 0.5)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


class _Free:
    """Obstacle boxes, checked all at once."""

    def __init__(self, boxes: Sequence[Box]) -> None:
        import numpy as np
        self._np = np
        self._list = list(boxes)
        self._arr = np.array(self._list, dtype=float).reshape(-1, 4)

    def add(self, box: Box) -> None:
        self._list.append(box)
        self._arr = self._np.vstack([self._arr, self._np.array(box, dtype=float)[None, :]])

    def free(self, box: Box, pad: float = LABEL_GAP, pad_x: Optional[float] = None) -> bool:
        a = self._arr
        if not len(a):
            return True
        px = pad if pad_x is None else pad_x
        hit = (box[0] < a[:, 2] + px) & (box[2] > a[:, 0] - px) & (box[1] < a[:, 3] + pad) & (box[3] > a[:, 1] - pad)
        return not bool(hit.any())

    def free_many(self, x0: Any, y0: Any, x1: Any, y1: Any, pad: float = LABEL_GAP) -> Any:
        """For candidate boxes (arrays of their edges), whether each overlaps no obstacle."""
        a = self._arr
        if not len(a):
            return self._np.ones(len(x0), dtype=bool)
        hit = (x0[:, None] < a[None, :, 2] + pad) & (x1[:, None] > a[None, :, 0] - pad) \
            & (y0[:, None] < a[None, :, 3] + pad) & (y1[:, None] > a[None, :, 1] - pad)
        return ~hit.any(axis=1)

    def leaders_free(self, sx: Any, sy: Any, ex: Any, ey: Any, skip: Sequence[Box]) -> Any:
        """For leader segments (arrays of their ends), whether each crosses no obstacle but those in ``skip``."""
        np_ = self._np
        a = self._arr
        if not len(a):
            return np_.ones(len(sx), dtype=bool)
        keep = np_.ones(len(a), dtype=bool)
        for sk in skip:
            keep &= ~((np_.abs(a[:, 0] - sk[0]) < 1e-12) & (np_.abs(a[:, 1] - sk[1]) < 1e-12)
                      & (np_.abs(a[:, 2] - sk[2]) < 1e-12) & (np_.abs(a[:, 3] - sk[3]) < 1e-12))
        a = a[keep]
        t = np_.linspace(0.04, 0.96, 48)
        xs = sx[:, None] + (ex - sx)[:, None] * t[None, :]
        ys = sy[:, None] + (ey - sy)[:, None] * t[None, :]
        inside = (xs[:, :, None] > a[None, None, :, 0]) & (xs[:, :, None] < a[None, None, :, 2]) \
            & (ys[:, :, None] > a[None, None, :, 1]) & (ys[:, :, None] < a[None, None, :, 3])
        return ~inside.any(axis=(1, 2))

    def segment_free(self, p: Point, q: Point, skip: Sequence[Box]) -> bool:
        """Whether the segment from ``p`` to ``q`` crosses no obstacle but those in ``skip``."""
        np_ = self._np
        a = self._arr
        if not len(a):
            return True
        keep = np_.ones(len(a), dtype=bool)
        for sk in skip:
            keep &= ~((np_.abs(a[:, 0] - sk[0]) < 1e-12) & (np_.abs(a[:, 1] - sk[1]) < 1e-12)
                      & (np_.abs(a[:, 2] - sk[2]) < 1e-12) & (np_.abs(a[:, 3] - sk[3]) < 1e-12))
        a = a[keep]
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 0.03) + 1)
        t = np_.linspace(0.04, 0.96, n)
        xs = p[0] + (q[0] - p[0]) * t
        ys = p[1] + (q[1] - p[1]) * t
        inside = (xs[:, None] > a[None, :, 0]) & (xs[:, None] < a[None, :, 2]) & (ys[:, None] > a[None, :, 1]) \
            & (ys[:, None] < a[None, :, 3])
        return not bool(inside.any())


def _box_gap(a: Box, b: Box) -> float:
    """The distance between two boxes (0 where they overlap)."""
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return math.hypot(dx, dy)


def _runs_through(p: Point, q: Point, boxes: Sequence[Box]) -> bool:
    """Whether the segment from ``p`` to ``q`` passes through one of ``boxes``."""
    n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 0.02) + 1)
    for k in range(n + 1):
        x, y = p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n
        if any(b[0] < x < b[2] and b[1] < y < b[3] for b in boxes):
            return True
    return False


def _leader(anchor: Box, box: Box, others: Sequence[Box] = ()) -> tuple[Point, Point]:
    """The leader from an anchor's box to a label's: from the point of the anchor nearest the label to the point of
    the label nearest the anchor. Where that point of the anchor lies on another element (``others``, the boxes of
    the other elements), the leader starts at the anchor's centre, so that it ends on its own element."""
    ac = ((anchor[0] + anchor[2]) / 2, (anchor[1] + anchor[3]) / 2)
    lc = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    def clamp(pt: Point, b: Box) -> Point:
        return (min(max(pt[0], b[0]), b[2]), min(max(pt[1], b[1]), b[3]))

    a, b = clamp(lc, anchor), clamp(ac, box)
    if any(o[0] - 0.02 <= a[0] <= o[2] + 0.02 and o[1] - 0.02 <= a[1] <= o[3] + 0.02 for o in others):
        a = ac
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    if d > 0.06:                                    # stop short of the text
        b = (b[0] - (b[0] - a[0]) * 0.03 / d, b[1] - (b[1] - a[1]) * 0.03 / d)
    return (a, b)


def place_labels(scene: Scene, metrics: TextMetrics, *, clearance: float = 0.12) -> PlacedLabels:
    """Place every label of a laid-out scene so that no two overlap and none covers a glyph or a beam (see
    :func:`_place_labels`). Other elements' labels keep out of a group's frame: out of its members' box first, and
    out of the frame its members' labels widen, placed again, if one fell inside it."""
    keepout = [(group_box(scene, g.members), frozenset(g.members)) for g in scene.groups]
    placed = _place_labels(scene, metrics, clearance, keepout)
    frames = dict(placed.frames)
    inside = [pl for pl in placed.placements for g in scene.groups if pl.label.role != "badge"
              and pl.label.anchor not in g.members and pl.label.anchor in {e.id for e in scene.elements}
              and _overlaps(pl.box, frames[g.id])]
    if inside:
        grown = [((f[0] - 0.04, f[1] - 0.04, f[2] + 0.04, f[3] + 0.04), frozenset(g.members))
                 for g in scene.groups for f in (frames[g.id],)]
        placed = _place_labels(scene, metrics, clearance, grown)
    return placed


def _place_labels(scene: Scene, metrics: TextMetrics, clearance: float,
                  keepout: Sequence[tuple[Box, frozenset[str]]]) -> PlacedLabels:
    """Place every label of a laid-out scene so that no two overlap and none covers a glyph or a beam.

    Priority: badges, element names, then parameters (in table order), notes, beam labels and group labels. Each label
    takes the first of eight positions around its anchor (below, above, right, left, below-right, above-right,
    below-left, above-left; labels of one anchor stack, in a corner too; a badge tries above first, a group's label
    above its frame) that is free and inside the scene's bounds; before the corners, a row or two lower under its
    anchor, past a neighbour's long label; failing those, a spiral outward in steps of 0.1 units to 2 units (on beyond,
    if a scene is that dense), joined to its anchor by a leader line. An element's name in a corner nearer another
    element's glyph than its own is joined to its own by a leader line too, unless that leader would run through a
    label already placed; a leader starts on its own element (at its centre where the nearest point of its box lies on
    another element). A group's frame is drawn around its members
    and their labels, labels of other elements keep out of its members' box, and labels placed after it avoid its edges."""
    theme = metrics.theme
    obs = _Free(obstacles(scene))
    ext = scene_extent(scene)
    gap = 1.5 / 72.0 / metrics.scale                        # 1.5 pt between stacked lines
    anchor_box: dict[str, Box] = {}
    for e in scene.elements:
        spec, at = _placed(e)
        anchor_box[e.id] = element_box(spec, at, e.size, e.angle, e.mirror)
    # the bounds: the scene's extent, a margin and room for the largest label stack
    items: list[tuple[int, int, Label, Optional[Beam], Optional[str]]] = []
    rank = {"badge": -1, "name": 0, "param": 1, "note": 2}
    for i, e in enumerate(scene.elements):
        for j, lab in enumerate(e.labels):
            items.append((rank.get(lab.role, 2), i * 1000 + j, lab, None, None))
    for i, b in enumerate(scene.beams):
        if b.label is not None:
            items.append((3, i, b.label, b, None))
    for i, g in enumerate(scene.groups):
        if g.label is not None:
            items.append((4, i, g.label, None, g.id))
    items.sort(key=lambda t: (t[0], t[1]))
    sized = []
    stack_h: dict[str, float] = {}
    widest = 0.0
    for _, _, lab, beam, gid in items:
        text, style, colour, weight, frame = label_look(lab, theme)
        fs = _font_size(lab, theme)
        if lab.role == "note":
            text = _wrap(text, metrics, fs, style, max(3.0, ext[2] - ext[0]))
        w, h = metrics.size(text, fs, weight, style)
        if frame is not None:
            w, h = w + 0.08, h + 0.06
        sized.append((lab, beam, gid, text, style, colour, weight, frame, fs, w, h))
        stack_h[lab.anchor] = stack_h.get(lab.anchor, 0.0) + h + gap
        widest = max(widest, w)
    room = 0.3 + max(stack_h.values(), default=0.0) + widest / 2
    bounds = (ext[0] - room, ext[1] - room, ext[2] + room, ext[3] + room)
    below: dict[str, float] = {}
    above: dict[str, float] = {}
    right: dict[str, float] = {}
    left: dict[str, float] = {}
    own: dict[str, list[Box]] = {}
    corner: dict[tuple[str, str], float] = {}
    out: list[Placement] = []
    frames: dict[str, Box] = {}
    for lab, beam, gid, text, style, colour, weight, frame, fs, w, h in sized:
        if scene.groups and not frames and (beam is not None or gid is not None):
            for g in scene.groups:                         # the frames: around the members and their labels
                extra = [pl.box for pl in out if pl.label.anchor in g.members]
                frames[g.id] = group_box(scene, g.members, extra)
                for eb in frame_edges(frames[g.id]):
                    obs.add(eb)
        if beam is not None:
            pts = beam_route(scene, beam)
            seg = max(zip(pts, pts[1:]), key=lambda pq: math.hypot(pq[1][0] - pq[0][0], pq[1][1] - pq[0][1]))
            mx, my = (seg[0][0] + seg[1][0]) / 2, (seg[0][1] + seg[1][1]) / 2
            ab: Box = (mx - 0.05, my - 0.05, mx + 0.05, my + 0.05)
        elif gid is not None:
            ab = frames[gid]
        else:
            ab = anchor_box[lab.anchor]
        cx, cy = (ab[0] + ab[2]) / 2, (ab[1] + ab[3]) / 2
        key = lab.anchor if beam is None and gid is None else (f"beam:{id(beam)}" if beam is not None
                                                               else f"group:{gid}")
        clr = 0.04 if lab.role == "badge" else clearance
        yb = below.get(key, ab[1] - clr)
        ya = above.get(key, ab[3] + clr)
        yr = right.get(key)
        yl = left.get(key)
        cands: list[tuple[str, Point]] = [
            ("below", (cx, yb - h / 2)),
            # the same place in the stack, shifted aside from a beam or a glyph it would cover
            *(("below", (cx + f * w, yb - h / 2)) for f in (0.2, -0.2, 0.35, -0.35)),
            ("above", (cx, ya + h / 2)),
            ("right", (ab[2] + clr + w / 2, cy if yr is None else yr - h / 2)),
            ("left", (ab[0] - clr - w / 2, cy if yl is None else yl - h / 2)),
            # under the labels already in a corner of this anchor
            *((c, ((ab[2] + clr + w / 2) if c.endswith("right") else (ab[0] - clr - w / 2),
                   corner[(key, c)] - h / 2 if c.startswith("below") else corner[(key, c)] + h / 2))
              for c in ("below-right", "below-left", "above-right", "above-left") if (key, c) in corner),
            # a row or two lower under its anchor, past a neighbour's long label
            *(("lowered", (cx + f * w, yb - h / 2 - k * (h + gap))) for k in (1, 2) for f in (0.0, 0.2, -0.2)),
            ("below-right", (ab[2] + clr + w / 2, ab[1] - clr - h / 2)),
            ("above-right", (ab[2] + clr + w / 2, ab[3] + clr + h / 2)),
            ("below-left", (ab[0] - clr - w / 2, ab[1] - clr - h / 2)),
            ("above-left", (ab[0] - clr - w / 2, ab[3] + clr + h / 2)),
        ]
        if lab.role == "badge":
            order = ("above-right", "above", "above-left", "right", "left", "below-right", "below", "below-left")
            cands = sorted((c for c in cands if c[0] in order), key=lambda c: order.index(c[0]))
        elif gid is not None:
            # a group's label sits on its frame's top edge, at the left: above the frame, left-aligned
            cands.insert(0, ("above", (ab[0] + 0.1 + w / 2, ya + h / 2)))
        if lab.role == "badge" or beam is not None or gid is not None:
            kept: list[Box] = []
        else:
            kept = [kb for kb, members in keepout if lab.anchor not in members]
        chosen: Optional[tuple[str, Point]] = None
        for name, (x, y) in cands:
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            if box[0] >= bounds[0] and box[2] <= bounds[2] and box[1] >= bounds[1] and box[3] <= bounds[3] \
                    and obs.free(box, pad_x=LABEL_GAP_X) and not any(_overlaps(box, kb) for kb in kept):
                chosen = (name, (x, y))
                break
        leader = None
        if chosen is None:
            found = _spiral(ab, w, h, clr, obs, own.get(key, []))
            chosen = ("spiral", found)
            box = (found[0] - w / 2, found[1] - h / 2, found[0] + w / 2, found[1] + h / 2)
            leader = _leader(ab, box, [b for aid, b in anchor_box.items() if aid != lab.anchor])
            for sb in _segment_boxes(leader[0], leader[1], step=0.25, half=0.02):
                obs.add(sb)
        name, (x, y) = chosen
        box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if leader is None and lab.role in ("name", "param") and beam is None and gid is None:
            # a label that lies nearer another element (its glyph or its labels) than its own (its glyph or the labels
            # placed for it) reads as the other's; a leader joins it to its own
            mine = min([_box_gap(box, ab)] + [_box_gap(box, b) for b in own.get(key, [])])
            near = min([_box_gap(box, b) for aid, b in anchor_box.items() if aid != lab.anchor]
                       + [_box_gap(box, pl.box) for pl in out if pl.label.anchor not in (lab.anchor, "")
                          and pl.leader is None and pl.label.role in ("name", "param")], default=math.inf)
            if near < mine:
                # a leader crosses no label: one that would run through a label already placed (the element's own
                # name above its value, say) is left out, and the label reads with the labels it sits among
                cand = _leader(ab, box, [b for aid, b in anchor_box.items() if aid != lab.anchor])
                if not _runs_through(cand[0], cand[1], [pl.box for pl in out]):
                    leader = cand
                    for sb in _segment_boxes(leader[0], leader[1], step=0.25, half=0.02):
                        obs.add(sb)
        if name in ("below", "lowered"):
            below[key] = box[1] - gap
        elif name in ("below-right", "below-left"):
            corner[(key, name)] = box[1] - gap
        elif name in ("above-right", "above-left"):
            corner[(key, name)] = box[3] + gap
        elif name == "above":
            above[key] = box[3] + gap
        elif name == "right":
            right[key] = box[1] - gap
        elif name == "left":
            left[key] = box[1] - gap
        obs.add(box)
        own.setdefault(key, []).append(box)
        out.append(Placement(label=lab, text=text, x=x, y=y, size=fs, weight=weight, style=style, colour=colour,
                             box=box, leader=leader, frame=frame))
    if scene.groups and not frames:
        for g in scene.groups:
            extra = [pl.box for pl in out if pl.label.anchor in g.members]
            frames[g.id] = group_box(scene, g.members, extra)
    return PlacedLabels(tuple(out), tuple((g.id, frames[g.id]) for g in scene.groups))


def _rings(ab: Box, w: float, h: float, r_lo: float, r_hi: float, step: float = 0.1,
           arc: float = 0.25) -> tuple[Any, Any]:
    """Label centres on rings around the anchor, ``step`` units apart from ``r_lo`` to ``r_hi``, about ``arc`` units
    apart along each ring, each ring from below and counter-clockwise, in that order."""
    import numpy as np
    cx, cy = (ab[0] + ab[2]) / 2, (ab[1] + ab[3]) / 2
    radii, angles = [], []
    k = 0
    while r_lo + step * k <= r_hi + 1e-9:
        r = r_lo + step * k
        n = max(16, int(2 * math.pi * r / arc))
        radii.append(np.full(n, r))
        angles.append(-math.pi / 2 + 2 * math.pi * np.arange(n) / n)
        k += 1
    rr, tt = np.concatenate(radii), np.concatenate(angles)
    return cx + (rr + w / 2) * np.cos(tt), cy + (rr + h / 2) * np.sin(tt)


def _spiral(ab: Box, w: float, h: float, clearance: float, obs: _Free, own: Sequence[Box]) -> Point:
    """The nearest free place on a spiral, in three passes to 2 units: the leader crossing nothing but its anchor;
    then crossing the anchor's own labels too; then, for a scene that dense, the first free box farther out."""
    import numpy as np
    r0 = max(ab[2] - ab[0], ab[3] - ab[1]) / 2 + clearance
    xs, ys = _rings(ab, w, h, r0, r0 + 2.0)
    free = np.flatnonzero(obs.free_many(xs - w / 2, ys - h / 2, xs + w / 2, ys + h / 2))
    if len(free):
        fx, fy = xs[free], ys[free]
        acx, acy = (ab[0] + ab[2]) / 2, (ab[1] + ab[3]) / 2
        sx, sy = np.clip(fx, ab[0], ab[2]), np.clip(fy, ab[1], ab[3])          # the leaders, as _leader draws them
        ex, ey = np.clip(acx, fx - w / 2, fx + w / 2), np.clip(acy, fy - h / 2, fy + h / 2)
        for skip in ([ab], [ab, *own]):
            ok = np.flatnonzero(obs.leaders_free(sx, sy, ex, ey, skip))
            if len(ok):
                return (float(fx[ok[0]]), float(fy[ok[0]]))
    if len(free):
        return (float(xs[free[0]]), float(ys[free[0]]))
    r = r0 + 2.0
    step, arc = max(0.1, h), max(0.25, min(w, 4 * h))               # farther out, steps of the label's own size
    span = max(2.0, 2 * step)
    while r < r0 + 40.0:
        xs, ys = _rings(ab, w, h, r + step, r + span, step, arc)
        free = np.flatnonzero(obs.free_many(xs - w / 2, ys - h / 2, xs + w / 2, ys + h / 2))
        if len(free):
            return (float(xs[free[0]]), float(ys[free[0]]))
        r += span
    low = float(obs._arr[:, 1].min()) if len(obs._arr) else ab[1]   # below everything: always free
    return ((ab[0] + ab[2]) / 2, low - 2 * LABEL_GAP - h / 2)


def _split_long(word: str, metrics: TextMetrics, size: float, style: str, width: float) -> list[str]:
    """A word wider than ``width`` (a long call such as ``numpy.linalg.eigh(GaussianState.cov)``) cut after its
    dots, brackets and commas, into pieces that fit where they can."""
    if metrics.size(word, size, style=style)[0] <= width:
        return [word]
    import re
    parts = [p for p in re.split(r"(?<=[.(,\[])", word) if p]
    out: list[str] = []
    cur = ""
    for part in parts:
        if cur and metrics.size(cur + part, size, style=style)[0] > width:
            out.append(cur)
            cur = part
        else:
            cur += part
    if cur:
        out.append(cur)
    return out


def _wrap(text: str, metrics: TextMetrics, size: float, style: str, width: float) -> str:
    """``text`` wrapped to ``width`` scene units at ``size`` points; a word wider than the width is cut after its
    punctuation."""
    if metrics.size(text, size, style=style)[0] <= width:
        return text
    words = [piece for w in text.split() for piece in _split_long(w, metrics, size, style, width)]
    lines: list[str] = []
    cur = ""
    for wd in words:
        trial = f"{cur} {wd}".strip()
        if cur and metrics.size(trial, size, style=style)[0] > width:
            lines.append(cur)
            cur = wd
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return "\n".join(lines) if lines else textwrap.fill(text, 60)


# ---------------------------------------------------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------------------------------------------------

def layout_grid(panels: Sequence[Scene], *, ncols: int = 3) -> Scene:
    """A scene of panels in a grid of ``ncols`` columns and as many rows as needed; each panel keeps its own
    layout."""
    if not panels:
        raise ValueError("layout_grid needs at least one panel")
    if ncols < 1:
        raise ValueError(f"ncols must be at least 1, not {ncols}")
    desc = f"{len(panels)} panels: " + " | ".join(p.description for p in panels)
    return Scene(elements=(), layout="grid", panels=tuple(panels), ncols=int(ncols), description=desc)


# ---------------------------------------------------------------------------------------------------------------------
# card
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CardLayout:
    """A card laid out: its scene (glyphs placed), the table and note placements, the inset slot, the title, the
    source line under the inset and the card's frame, all in scene units."""

    scene: Scene
    placements: PlacedLabels
    inset_slot: Optional[Box]
    inset_axes: Optional[Box]
    source: Optional[Placement]
    title: Optional[Placement]
    frame: Box
    rows: tuple[tuple[Placement, ...], ...]


CARD_ROW = 0.28
CARD_GLYPH = 1.2
CARD_PAD = 0.18


def layout_card(scene: Scene, metrics: TextMetrics) -> CardLayout:
    """Lay out a card: the glyph column, the table of parameters (name, value, provenance; 0.28 units a row), the
    inset (2.4 × 1.6 units, its source under it in small type) and the notes under the table.

    The three columns (glyph, table, inset) take the theme's width; the glyph column gives way first, its glyphs
    shrinking to fit. When the three cannot fit (the paper theme's 3.4 in), the inset moves under the table, across
    the card."""
    theme = metrics.theme
    W0 = theme.width_in / metrics.scale
    pad = CARD_PAD
    els = scene.elements
    main = els[0]
    has_inset = main.inset is not None
    labels = [lab for e in els for lab in e.labels]
    params = [lab for lab in labels if lab.role in ("param", "name")]
    notes = [lab for lab in labels if lab.role == "note"]
    badges = [lab for lab in labels if lab.role == "badge"]
    fs = float(theme.sizes["label"])
    small = float(theme.sizes["small"])
    badge_h = (metrics.size("Xg", small)[1] + 0.06 + 0.08) if badges else 0.0
    # the glyphs joined to the first by beams sit in a row; any other glyph sits beside the first, smaller
    linked = {main.id}
    grew = True
    while grew:
        grew = False
        for b in scene.beams:
            for a, c in ((b.src[0], b.dst[0]), (b.dst[0], b.src[0])):
                if a in linked and c not in linked:
                    linked.add(c)
                    grew = True
    joined = [scene.find(eid) for eid in topo_order(scene) if eid in linked]
    beside = [e for e in els if e.id not in linked]
    cell_h = 0.95 if len(joined) == 1 else 0.75
    # the table: name, value, provenance
    rows_txt = []
    for lab in params:
        name, sep, value = lab.text.partition(" = ")
        if not sep:
            name, value = lab.text, ""
        rows_txt.append((lab, name, value, lab.provenance))
    col_w = [0.0, 0.0, 0.0]
    for lab, name, value, word in rows_txt:
        st = "italic" if lab.provenance == "computed" and not str(lab.source or "").startswith("closed form") \
            else "normal"
        col_w[0] = max(col_w[0], metrics.size(name, fs)[0])
        col_w[1] = max(col_w[1], metrics.size(value or "?", fs, style=st)[0])
        col_w[2] = max(col_w[2], metrics.size(word, fs)[0])
    cgap = 0.16
    table_w = sum(col_w) + 2 * cgap
    inset_w, inset_h = INSET_SLOT if has_inset else (0.0, 0.0)
    natural = max(CARD_GLYPH, (1.05 if len(joined) == 1 else 0.85) * len(joined) + 0.22 * (len(joined) - 1))
    side = W0 - 2 * pad - 0.2 - table_w - (0.25 + inset_w if has_inset else 0.0)
    stacked = has_inset and side < 0.9
    room = W0 - 2 * pad - 0.2 - table_w if stacked else side
    gcol = min(natural, max(room, 0.9))
    cell_w = min(1.05 if len(joined) == 1 else 0.85, (gcol - 0.15 - 0.22 * (len(joined) - 1)) / len(joined))
    sizes = []
    for e in joined:
        bw, bh = glyph_info(e.glyph).box
        sizes.append(min(cell_h / bh, cell_w / bw, 1.25) * e.size)
    widths = [glyph_info(e.glyph).box[0] * s for e, s in zip(joined, sizes)]
    W = max(W0, pad + gcol + 0.2 + table_w + (0.25 + inset_w if has_inset and not stacked else 0.0) + pad)
    if stacked:                                     # the inset spans the card under the table
        inset_w = W - 2 * pad
    title_h = metrics.size(scene.title or "Xg", float(theme.sizes["title"]), "bold")[1] if scene.title else 0.0
    table_h = CARD_ROW * max(len(rows_txt), 1)
    source_txt = _wrap(main.inset.source, metrics, small, "normal", inset_w) if main.inset is not None else ""
    src_h = metrics.size(source_txt, small)[1] if source_txt else 0.0
    inset_block = inset_h + (0.06 + src_h if source_txt else 0.0)
    body_h = max(table_h, cell_h + 0.1 + badge_h) if stacked else max(table_h, inset_block, cell_h + 0.1 + badge_h)
    note_w = (W - 2 * pad) if stacked else max(gcol + 0.2 + table_w, W - 2 * pad - (inset_w + 0.25 if has_inset
                                                                                      else 0.0))
    note_txts = [_wrap(lab.text, metrics, fs, "normal", note_w) for lab in notes]
    note_hs = [metrics.size(t, fs)[1] for t in note_txts]
    notes_h = sum(note_hs) + 0.06 * len(note_hs)
    H = pad + title_h + (0.16 if scene.title else 0.0) + body_h + (0.14 + notes_h if notes else 0.0) + pad
    if stacked:
        H += 0.2 + inset_block
    top = H - pad
    out: list[Placement] = []
    title = None
    if scene.title:
        tw, th = metrics.size(scene.title, float(theme.sizes["title"]), "bold")
        title = Placement(label=Label(scene.title, None, None, None, "set", main.id, "name"), text=scene.title,
                          x=pad + tw / 2, y=top - th / 2, size=float(theme.sizes["title"]), weight="bold",
                          box=(pad, top - th, pad + tw, top))
        top -= th + 0.16
    body_top = top
    # glyphs, centred in their column and on the table
    gy = body_top - min(body_h, max(table_h, cell_h + 0.1 + badge_h)) / 2 + badge_h / 2
    x = pad + (gcol - (sum(widths) + 0.22 * (len(joined) - 1))) / 2
    placed: dict[str, Element] = {}
    for e, sz, w in zip(joined, sizes, widths):
        placed[e.id] = replace(e, at=(x + w / 2, gy), size=sz)
        x += w + 0.22
    for e in beside:
        host = placed[main.id]
        assert host.at is not None
        hb = glyph_info(host.glyph).box
        placed[e.id] = replace(e, at=(host.at[0] + hb[0] * host.size * 0.42, host.at[1] - hb[1] * host.size * 0.32),
                               size=e.size)
    # the badges, under the glyphs
    by = gy - cell_h / 2 - 0.08
    for lab in badges:
        bw, bh = metrics.size(lab.text, small)
        bw, bh = bw + 0.08, bh + 0.06
        bx = pad + gcol / 2
        out.append(Placement(label=lab, text=lab.text, x=bx, y=by - bh / 2, size=small, colour="quiet",
                             box=(bx - bw / 2, by - bh, bx + bw / 2, by), frame="badge"))
        by -= bh + 0.04
    # the table rows
    tx = pad + gcol + 0.2
    rows = []
    for i, (lab, name, value, word) in enumerate(rows_txt):
        y = body_top - CARD_ROW * (i + 0.5)
        st = "italic" if lab.provenance == "computed" and not str(lab.source or "").startswith("closed form") \
            else "normal"
        cells = []
        for k, (txt, colour, style) in enumerate(((name, "ink", "normal"),
                                                  (value or "?", "ink" if value else "quiet", st),
                                                  (word, "quiet", "normal"))):
            w, h = metrics.size(txt, fs, style=style)
            x0 = tx + sum(col_w[:k]) + cgap * k
            frame = lab.provenance if (k == 1 and lab.provenance in ("assumed", "derived")) else None
            cells.append(Placement(label=lab, text=txt, x=x0 + w / 2, y=y, size=fs, style=style, colour=colour,
                                   box=(x0, y - h / 2, x0 + w, y + h / 2), frame=frame))
        rows.append(tuple(cells))
        out += cells
    # the notes, under the table and the glyph
    ny = body_top - body_h - 0.14
    for lab, txt, h in zip(notes, note_txts, note_hs):
        w = metrics.size(txt, fs)[0]
        out.append(Placement(label=lab, text=txt, x=pad + w / 2, y=ny - h / 2, size=fs, colour="quiet",
                             box=(pad, ny - h, pad + w, ny)))
        ny -= h + 0.06
    slot = axes = None
    source = None
    if has_inset:
        if stacked:
            slot_top = (ny if notes else body_top - body_h) - 0.2
            slot = (pad, slot_top - inset_h, pad + inset_w, slot_top)
            ins = main.inset
            if ins is not None and ins.aspect == "equal" and ins.kind in ("line", "bars"):
                import numpy as np
                # a curve drawn to scale (a rosette) takes the width its shape needs, centred, not the card's whole
                # width
                xs = [np.asarray(ins.data["x"], float).ravel()]
                ys = [np.asarray(ins.data["y"], float).ravel()]
                for ref in ins.references.values():
                    r = np.asarray(ref, float).reshape(2, -1)
                    xs.append(r[0])
                    ys.append(r[1])
                xa, ya = np.concatenate(xs), np.concatenate(ys)
                xa, ya = xa[np.isfinite(xa)], ya[np.isfinite(ya)]
                dx, dy = (float(np.ptp(xa)), float(np.ptp(ya))) if xa.size and ya.size else (0.0, 0.0)
                if dx > 0 and dy > 0:
                    need = (inset_h - 0.36 - 0.06) * dx / dy + 0.46 + 0.06 + 0.3
                    w_eq = min(inset_w, max(need, 1.6))
                    x0 = (W - w_eq) / 2
                    slot = (x0, slot_top - inset_h, x0 + w_eq, slot_top)
        else:
            slot = (W - pad - inset_w, body_top - inset_h, W - pad, body_top)
        top_room = 0.3 if (main.inset is not None and main.inset.top_label) else 0.06
        axes = (slot[0] + 0.46, slot[1] + 0.36, slot[2] - 0.06, slot[3] - top_room)
        if source_txt:
            sw, sh = metrics.size(source_txt, small)
            cx = (slot[0] + slot[2]) / 2
            source = Placement(label=Label(source_txt, None, None, main.inset.source if main.inset else None,
                                           "computed", main.id, "note"),
                               text=source_txt, x=cx, y=slot[1] - 0.06 - sh / 2, size=small, colour="quiet",
                               box=(cx - sw / 2, slot[1] - 0.06 - sh, cx + sw / 2, slot[1] - 0.06))
    new_scene = replace(scene, elements=tuple(placed.get(e.id, e) for e in els))
    return CardLayout(scene=new_scene, placements=PlacedLabels(tuple(out)), inset_slot=slot, inset_axes=axes,
                      source=source, title=title, frame=(0.0, 0.0, W, H), rows=tuple(rows))


def ensure_layout(scene: Scene) -> Scene:
    """The scene laid out by its own layout, unless every element already has a position."""
    if scene.layout in ("grid", "card") or scene.placed():
        return scene
    if scene.layout == "free":
        missing = [e.id for e in scene.elements if e.at is None]
        raise ValueError(f"a free scene places its elements itself; {', '.join(missing)} have no position")
    return layout_beamline(scene)
