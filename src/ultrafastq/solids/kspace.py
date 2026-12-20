# SPDX-License-Identifier: MIT
"""Paths and zones in reciprocal space: the crystal momentum driven by a field, the first Brillouin zone of a lattice,
and the high-symmetry path of its band structure.

**The driven path** (:func:`driven_path`). An electron (charge -1, atomic units) in the field E(t) follows the
acceleration theorem dk/dt = -E(t): k(t) = k0 + A(t) with the vector potential A(t) = -int_{t_0}^t E dt' (A(t_0) = 0),
the minimal coupling k -> k + A(t) of :func:`ultrafastq.solids.sbe_velocity_gauge`. A is the trapezoid rule on the
uniform grid exactly as that function computes it, so the path is the one along which it evaluates H(k + A) and the
velocity grad_k H(k + A); the current of an electron in band n is -v_n(k(t)).

**The Brillouin zone** (:func:`brillouin_zone`): the Wigner-Seitz cell of the reciprocal lattice (rows b_i of
``model.reciprocal()``, b_i . a_j = 2 pi delta_ij), from the Voronoi cell of the origin among the reciprocal lattice
points (``scipy.spatial.Voronoi``) of an LLL-reduced basis.

**High-symmetry paths** (:func:`high_symmetry_path`), from the lattice the model's vectors span:

* chain (d = 1): -X - Gamma - X, X = b/2 (the zone edge pi/a);
* square: Gamma - X - M - Gamma, X = b1/2, M = (b1 + b2)/2;
* rectangular: Gamma - X - S - Y - Gamma, X = b1/2 across the shorter lattice vector a1, Y = b2/2, S = (b1 + b2)/2;
* hexagonal (triangular and honeycomb lattices): Gamma - K - M - Gamma, with b1, b2 the shortest reciprocal vectors at
  120 degrees, K = (2 b1 + b2)/3 and K' = (b1 + 2 b2)/3 the two zone corners (valleys), M = (b1 + b2)/2 the midpoint of
  the zone edge between them;
* face-centred cubic: L - Gamma - X - W - K - Gamma, in units of 2 pi/a along the cube axes: X = (1, 0, 0),
  W = (1, 1/2, 0), K = (3/4, 3/4, 0), L = (1/2, 1/2, 1/2) (U = (1, 1/4, 1/4) is also returned);
* body-centred cubic: Gamma - H - N - Gamma - P - H, H = (1, 0, 0), N = (1/2, 1/2, 0), P = (1/2, 1/2, 1/2);
* simple cubic: Gamma - X - M - Gamma - R - X, X = (1/2, 0, 0), M = (1/2, 1/2, 0), R = (1/2, 1/2, 1/2).

The cube axes and the cube edge a come from the six lattice vectors along the cube axes (the shortest for simple cubic,
the second-shortest for bcc and fcc). Oblique and centred-rectangular two-dimensional lattices and the other
three-dimensional ones are refused, naming the handled lattices.
"""
from __future__ import annotations

from typing import Callable, Union

import numpy as np

__all__ = ["driven_path", "brillouin_zone", "high_symmetry_path"]

_REL = 1e-6          # relative tolerance of the lattice classification (lengths and angles)
_HANDLED = ("chain (1-D); square, rectangular and hexagonal (2-D); simple cubic, body-centred cubic and face-centred "
            "cubic (3-D)")


# ------------------------------------------------------------------------------------------------- the driven path
def driven_path(k0, field: Union[np.ndarray, Callable], t: np.ndarray) -> dict:
    """The crystal momentum k(t) = k0 + A(t) of an electron driven by the field E(t), A(t) = -int E dt (A(t[0]) = 0),
    with the quadrature of :func:`ultrafastq.solids.sbe_velocity_gauge` (the trapezoid rule on the uniform grid
    ``t``, step ``t[1] - t[0]``), so that ``k`` is the path along which that function evaluates H and the velocity.

    Parameters
    ----------
    k0 : float or array of shape (d,)
        Crystal momentum at ``t[0]`` (1/bohr); its length sets the dimension d.
    field : array or callable
        E(t) (a.u.) on the grid ``t``: an array of shape (n_t,) or (n_t, d), or a callable of ``t`` returning one. A
        scalar field (shape (n_t,)) points along the first Cartesian axis, the default ``direction`` of
        :func:`~ultrafastq.solids.sbe_velocity_gauge`; pass ``E(t)[:, None] * e`` for a field along a unit vector e.
    t : array of shape (n_t,)
        Uniform, increasing time grid (a.u.), at least two points; a non-uniform grid is refused (the quadrature
        assumes one step).

    Returns
    -------
    dict
        ``"t"`` (n_t,), ``"A"`` (n_t, d): the vector potential (a.u.), ``"k"`` (n_t, d): k0 + A (1/bohr).
    """
    t = np.asarray(t, float)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("t must be a one-dimensional grid of at least two times")
    dt = t[1] - t[0]
    if not (np.all(np.isfinite(t)) and dt > 0) or np.max(np.abs(np.diff(t) - dt)) > _REL * dt:
        raise ValueError("t must be uniform and increasing: the vector potential is the trapezoid rule with the step "
                         "t[1] - t[0], as in sbe_velocity_gauge")
    k0 = np.atleast_1d(np.asarray(k0, float))
    if k0.ndim != 1:
        raise ValueError(f"k0 must be a vector of shape (d,), not of shape {k0.shape}")
    d = k0.size
    Et = np.asarray(field(t) if callable(field) else field, float)
    if Et.shape[:1] != (t.size,) or Et.ndim > 2:
        raise ValueError(f"the field must have the shape (n_t,) or (n_t, d) of the grid t (n_t = {t.size}), not {Et.shape}")
    A = np.zeros((t.size, d))
    if Et.ndim == 1:                                     # along the first axis: A[:, 0] is sbe_velocity_gauge's A
        A[:, 0] = -np.concatenate([[0.0], np.cumsum(0.5 * (Et[1:] + Et[:-1]) * dt)])
    else:
        if Et.shape[1] != d:
            raise ValueError(f"the field has {Et.shape[1]} components, k0 has {d}")
        A[:] = -np.concatenate([np.zeros((1, d)), np.cumsum(0.5 * (Et[1:] + Et[:-1]) * dt, axis=0)], axis=0)
    return {"t": t, "A": A, "k": k0[None, :] + A}


# --------------------------------------------------------------------------------------------- lattice geometry
def _lattice_of(model) -> np.ndarray:
    """The real-space lattice vectors (rows, bohr) of a TightBinding or of a Material carrying one."""
    lat = getattr(model, "lattice", None)
    if lat is None and getattr(model, "model", None) is not None:
        lat = getattr(model.model, "lattice", None)
    if lat is None:
        raise ValueError(f"{getattr(model, 'name', type(model).__name__)} has no lattice (a TightBinding model, or a Material "
                         "with one, is needed)")
    return np.atleast_2d(np.asarray(lat, float))


def _reciprocal(lattice: np.ndarray) -> np.ndarray:
    return 2 * np.pi * np.linalg.inv(lattice).T


def _lll(basis: np.ndarray, delta: float = 0.99) -> np.ndarray:
    """LLL-reduced rows of ``basis`` (the same lattice; for d <= 2 the Lagrange-Gauss reduction). A basis that is
    already reduced is returned unchanged: a projection coefficient within 1e-9 of 1/2 (the hexagonal lattice) is not
    rounded, so that the model's own vectors, and with them its K and K', are kept."""
    B = np.array(basis, float)
    n = B.shape[0]

    def gso(B):
        Q = np.zeros_like(B)
        mu = np.zeros((n, n))
        for i in range(n):
            Q[i] = B[i]
            for j in range(i):
                mu[i, j] = B[i] @ Q[j] / (Q[j] @ Q[j])
                Q[i] = Q[i] - mu[i, j] * Q[j]
        return Q, mu
    k = 1
    Q, mu = gso(B)
    for _ in range(1000):
        if k >= n:
            break
        for j in range(k - 1, -1, -1):
            c = np.round(mu[k, j]) if abs(mu[k, j]) > 0.5 + 1e-9 else 0.0
            if c != 0:
                B[k] = B[k] - c * B[j]
                Q, mu = gso(B)
        if Q[k] @ Q[k] >= (delta - mu[k, k - 1] ** 2) * (Q[k - 1] @ Q[k - 1]):
            k += 1
        else:
            B[[k - 1, k]] = B[[k, k - 1]]
            Q, mu = gso(B)
            k = max(k - 1, 1)
    return B


def _voronoi_cell(basis: np.ndarray) -> tuple:
    """Vertices and (3-D) faces of the Voronoi cell of the origin among the points of the lattice ``basis`` (rows)."""
    from itertools import product

    from scipy.spatial import Voronoi
    d = basis.shape[0]
    red = _lll(basis)
    n = np.array(list(product(range(-2, 3), repeat=d)), float)
    pts = n @ red
    i0 = int(np.argmin(np.einsum("ij,ij->i", n, n)))           # the origin
    vor = Voronoi(pts)
    region = vor.regions[vor.point_region[i0]]
    if -1 in region or not region:
        raise RuntimeError("the Voronoi cell of the origin is not bounded: the lattice basis is degenerate")
    V = vor.vertices[region]
    if d == 2:
        ang = np.arctan2(V[:, 1], V[:, 0])
        return V[np.argsort(ang)], None                          # counter-clockwise about the origin
    index = {v: i for i, v in enumerate(region)}
    faces = []
    for (p, q), rv in zip(vor.ridge_points, vor.ridge_vertices):
        if i0 not in (p, q):
            continue
        other = q if p == i0 else p
        normal = pts[other] / np.linalg.norm(pts[other])
        idx = [index[v] for v in rv]
        F = V[idx]
        c = F.mean(axis=0)
        e1 = F[0] - c
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(normal, e1)
        ang = np.arctan2((F - c) @ e2, (F - c) @ e1)
        faces.append([idx[i] for i in np.argsort(ang)])        # counter-clockwise seen from outside the cell
    return V, faces


def brillouin_zone(model) -> dict:
    """The first Brillouin zone of a model's lattice: the Wigner-Seitz cell of its reciprocal lattice.

    Parameters
    ----------
    model : TightBinding
        A model with ``lattice`` (rows a_i, bohr), or a Material carrying one (``material(name).model``).

    Returns
    -------
    dict
        ``"dim"``; ``"reciprocal"``: the rows b_i of the reciprocal basis (1/bohr, b_i . a_j = 2 pi delta_ij, as
        ``model.reciprocal()``); ``"vertices"``: 1-D, the two zone edges -b/2 and +b/2 (shape (2, 1)); 2-D, the
        corners of the zone polygon, counter-clockwise about Gamma (shape (n_v, 2)); 3-D, the corners of the zone
        polyhedron (shape (n_v, 3)); ``"faces"``: 3-D only, one list of indices into ``"vertices"`` per face, ordered
        counter-clockwise seen from outside; None otherwise.
    """
    lat = _lattice_of(model)
    b = _reciprocal(lat)
    d = b.shape[0]
    if d == 1:
        half = 0.5 * abs(float(b[0, 0]))
        return {"dim": 1, "reciprocal": b, "vertices": np.array([[-half], [half]]), "faces": None}
    if d not in (2, 3):
        raise ValueError(f"lattices of dimension 1, 2 or 3 are handled, not {d}")
    V, faces = _voronoi_cell(b)
    return {"dim": d, "reciprocal": b, "vertices": V, "faces": faces}


# ------------------------------------------------------------------------------------------ high-symmetry paths
def _close(x: float, y: float) -> bool:
    return abs(x - y) <= _REL * max(abs(x), abs(y), 1e-300)


def _classify_2d(lat: np.ndarray) -> tuple:
    """(kind, a1, a2) with a1, a2 a reduced basis (|a1| <= |a2|, |a1 . a2| <= |a1|^2 / 2)."""
    a1, a2 = _lll(lat)
    if a1 @ a1 > (1.0 + _REL) * (a2 @ a2):
        a1, a2 = a2, a1
    l1, l2 = np.linalg.norm(a1), np.linalg.norm(a2)
    c = float(a1 @ a2) / (l1 * l2)
    if _close(l1, l2) and abs(c) <= _REL:
        return "square", a1, a2
    if _close(l1, l2) and _close(abs(c), 0.5):
        return "hexagonal", a1, a2
    if abs(c) <= _REL:
        return "rectangular", a1, a2
    if _close(l1, l2) or _close(2 * abs(float(a1 @ a2)), l1 * l1):
        return "centred rectangular", a1, a2
    return "oblique", a1, a2


def _shells(lat: np.ndarray, n_shells: int = 2) -> list:
    """The first ``n_shells`` shells of lattice vectors (rows), by length."""
    from itertools import product
    n = np.array(list(product(range(-3, 4), repeat=lat.shape[0])), float)
    R = n @ _lll(lat)
    r = np.linalg.norm(R, axis=1)
    keep = r > 1e-12 * r.max()
    R, r = R[keep], r[keep]
    order = np.argsort(r)
    R, r = R[order], r[order]
    shells, start = [], 0
    for i in range(1, len(r) + 1):
        if i == len(r) or not _close(r[i], r[start]):
            shells.append(R[start:i])
            start = i
            if len(shells) == n_shells:
                break
    return shells


def _classify_3d(lat: np.ndarray) -> tuple:
    """(kind, axes, a): the cubic lattice kind, the unit cube axes (rows) and the cube edge a (bohr)."""
    s1, s2 = _shells(lat, 2)
    r1, r2 = np.linalg.norm(s1[0]), np.linalg.norm(s2[0])
    kind = None
    if len(s1) == 6 and len(s2) == 12 and _close(r2 / r1, np.sqrt(2.0)):
        kind, axis_shell = "simple cubic", s1
    elif len(s1) == 8 and len(s2) == 6 and _close(r2 / r1, 2.0 / np.sqrt(3.0)):
        kind, axis_shell = "bcc", s2
    elif len(s1) == 12 and len(s2) == 6 and _close(r2 / r1, np.sqrt(2.0)):
        kind, axis_shell = "fcc", s2
    if kind is None:
        raise ValueError(f"high-symmetry paths are tabulated for the {_HANDLED} lattices; this three-dimensional lattice "
                         f"(nearest shells of {len(s1)} and {len(s2)} vectors) is none of them")
    a = float(np.linalg.norm(axis_shell[0]))
    ax = axis_shell / a
    e1 = ax[int(np.argmax(ax @ np.array([1.0, 1e-3, 1e-6])))]          # the cube axis nearest +x (then +y, +z)
    rest = ax[np.abs(ax @ e1) <= _REL]
    e2 = rest[int(np.argmax(rest @ np.array([1e-6, 1.0, 1e-3])))]        # of those across it, the one nearest +y
    e3 = np.cross(e1, e2)
    return kind, np.array([e1, e2, e3]), a


def _sample(points: dict, labels: list, n_points: int) -> tuple:
    """``n_points`` points along the polyline through ``labels``, each segment with a number of intervals in proportion
    to its length (at least one), every label point on the path; returns (k, distance, ticks)."""
    P = np.array([points[s] for s in labels], float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    n_int = int(n_points) - 1
    if n_int < len(seg):
        raise ValueError(f"n_points must be at least {len(seg) + 1} for the {len(labels)} points of the path")
    share = seg / seg.sum() * n_int
    m = np.maximum(np.floor(share).astype(int), 1)
    while m.sum() > n_int:                                  # the floor of one per segment overshot: take back
        m[np.argmax(np.where(m > 1, m - share, -np.inf))] -= 1
    while m.sum() < n_int:                                  # the largest remainders
        m[np.argmax(share - m)] += 1
    ks, idx = [], [0]
    for i, mi in enumerate(m):
        f = np.arange(mi)[:, None] / mi
        ks.append(P[i] + f * (P[i + 1] - P[i]))
        idx.append(idx[-1] + int(mi))
    k = np.vstack(ks + [P[-1:]])
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))])
    return k, dist, dist[idx]


def high_symmetry_path(model, n_points: int = 200) -> dict:
    """The high-symmetry path of a model's Brillouin zone, sampled for a band structure.

    Parameters
    ----------
    model : TightBinding
        A model with ``lattice`` (rows a_i, bohr), or a Material carrying one.
    n_points : int
        Number of k points along the whole path (at least one more than the number of segments); each segment gets a
        number of intervals in proportion to its length, and every labelled point is on the path.

    Returns
    -------
    dict
        ``"labels"``: the names of the points along the path (``"Γ"`` for Gamma), e.g. ``["Γ", "K", "M", "Γ"]``;
        ``"points"``: {name: k vector (1/bohr), shape (d,)} of the labels, with K' (hexagonal) and U (fcc) besides;
        ``"k"``: the sampled path (n_points, d), 1/bohr; ``"distance"``: the cumulative |dk| along it (1/bohr);
        ``"ticks"``: the distances of the labels; ``"lattice"``: the detected kind (``"chain"``, ``"square"``,
        ``"rectangular"``, ``"hexagonal"``, ``"simple cubic"``, ``"bcc"`` or ``"fcc"``).
    """
    lat = _lattice_of(model)
    d = lat.shape[0]
    G = "Γ"
    if d == 1:
        x = 0.5 * float(_reciprocal(lat)[0, 0])
        x = abs(x)
        kind, points, labels = "chain", {"-X": np.array([-x]), G: np.zeros(1), "X": np.array([x])}, ["-X", G, "X"]
    elif d == 2:
        kind, a1, a2 = _classify_2d(lat)
        if kind in ("oblique", "centred rectangular"):
            raise ValueError(f"the lattice is {kind}: its zone has no tabulated high-symmetry path here (handled: {_HANDLED}); "
                             "sample the zone with brillouin_zone or monkhorst_pack instead")
        b1, b2 = _reciprocal(np.array([a1, a2]))
        if kind == "hexagonal" and b1 @ b2 > 0:               # the shortest reciprocal vectors at 120 degrees
            b2 = b2 - b1
        if kind == "square":
            points, labels = {G: np.zeros(2), "X": 0.5 * b1, "M": 0.5 * (b1 + b2)}, [G, "X", "M", G]
        elif kind == "rectangular":
            points, labels = {G: np.zeros(2), "X": 0.5 * b1, "S": 0.5 * (b1 + b2), "Y": 0.5 * b2}, [G, "X", "S", "Y", G]
        else:
            points = {G: np.zeros(2), "K": (2 * b1 + b2) / 3, "M": 0.5 * (b1 + b2), "K'": (b1 + 2 * b2) / 3}
            labels = [G, "K", "M", G]
    elif d == 3:
        kind, e, a = _classify_3d(lat)
        u = 2 * np.pi / a

        def c(x, y, z):
            return u * (x * e[0] + y * e[1] + z * e[2])
        if kind == "fcc":
            points = {"L": c(0.5, 0.5, 0.5), G: c(0, 0, 0), "X": c(1, 0, 0), "W": c(1, 0.5, 0), "K": c(0.75, 0.75, 0),
                      "U": c(1, 0.25, 0.25)}
            labels = ["L", G, "X", "W", "K", G]
        elif kind == "bcc":
            points = {G: c(0, 0, 0), "H": c(1, 0, 0), "N": c(0.5, 0.5, 0), "P": c(0.5, 0.5, 0.5)}
            labels = [G, "H", "N", G, "P", "H"]
        else:
            points = {G: c(0, 0, 0), "X": c(0.5, 0, 0), "M": c(0.5, 0.5, 0), "R": c(0.5, 0.5, 0.5)}
            labels = [G, "X", "M", G, "R", "X"]
    else:
        raise ValueError(f"lattices of dimension 1, 2 or 3 are handled, not {d}")
    k, dist, ticks = _sample(points, labels, n_points)
    return {"labels": labels, "points": points, "k": k, "distance": dist, "ticks": ticks, "lattice": kind}
