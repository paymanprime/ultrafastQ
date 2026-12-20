# SPDX-License-Identifier: MIT
"""Dynamical symmetries of three-dimensional driving fields, including improper operations, and the harmonic selection
rules they imply for achiral and chiral media.

A field E(t) = Σ_m Re[ε_m e^{−imωt}] with complex polarization vectors ε_m has the dynamical symmetry (R, τ) when
R·E(t + τ) = E(t) for an orthogonal matrix R and a time shift τ, that is R ε_m = e^{imωτ} ε_m for every component.
A medium invariant under R then emits at harmonic q only dipoles d_q with R d_q = e^{iqωτ} d_q.  An isotropic achiral
medium (orientation-averaged, with mirror images present) is invariant under every orthogonal R, proper or improper;
an isotropic chiral medium only under proper rotations (det R = +1).  Harmonic channels — an order q and a
polarization subspace — that the improper symmetries forbid but the proper ones allow are emitted only by chiral
media, with an amplitude proportional to the enantiomeric excess."""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np


def _rot(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    r = np.eye(3)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


@lru_cache(maxsize=None)
def _candidate_tuple(max_order: int) -> tuple:
    mats = []
    for axis, n in product(range(3), range(1, max_order + 1)):
        for k in range(n):
            mats.append(_rot(axis, 2 * np.pi * k / n))
    improper = [-np.eye(3), np.diag([-1.0, 1, 1]), np.diag([1.0, -1, 1]), np.diag([1.0, 1, -1])]
    mats += [p @ r for p in improper for r in list(mats)]
    # first occurrence of each distinct matrix; the candidates are products of cos/sin of 2πk/N, so distinct ones differ
    # by far more than the rounding and equal ones by ~1e-16 (the same set and order as an allclose search, in O(n))
    uniq, seen = [], set()
    for m in mats:
        key = (np.round(m, 6) + 0.0).tobytes()
        if key not in seen:
            seen.add(key)
            m.setflags(write=False)
            uniq.append(m)
    return tuple(uniq)


def _candidates(max_order: int = 12) -> list:
    """Rotations about the coordinate axes by 2πk/N (N ≤ max_order), the inversion, the three coordinate mirrors and
    the products of these with the rotations: the point operations of fields aligned with the coordinate axes."""
    return [m.copy() for m in _candidate_tuple(int(max_order))]


def dynamical_symmetry_group(components, *, max_order: int = 12, time_steps: int = 24) -> list:
    """All (R, τ) with R ε_m = e^{imωτ} ε_m for every component (m, ε_m); τ in units of the fundamental period.

    The search is finite: R runs over the rotations about the coordinate axes by 2πk/N with N ≤ ``max_order``, the
    inversion, the coordinate mirrors and their products with those rotations, and τ over the multiples of
    1/``time_steps``.  A C_N operation with the time shift T/N is found only when N ≤ ``max_order`` and N divides
    ``time_steps`` (the defaults find N = 1, 2, 3, 4, 6, 8 and 12); fields aligned with other axes, or with symmetries
    outside that set, need the settings raised (or report too few operations, hence too many allowed channels).

    Cost: each candidate R is first tested as a common eigenvector map of the components, and only the few that pass are
    scanned over τ, so a call takes milliseconds at the defaults (the candidates are built once per ``max_order``). The
    defaults are kept because the smaller settings give a smaller group (46 against 184 operations for a single linear
    colour, whose rotations about its axis the search truncates) even where the channels agree; ``max_order = 6``,
    ``time_steps = 12`` suffice for fields whose symmetries have orders 1, 2, 3, 4 or 6 (counter-rotating ω–2ω and ω–3ω,
    orthogonal two-colour fields). The result is unchanged."""
    comps = [(int(m), np.asarray(eps, complex)) for m, eps in components]
    norms = [float(np.linalg.norm(eps)) for _, eps in comps]
    out = []
    for r in _candidate_tuple(int(max_order)):
        images = [r @ eps for _, eps in comps]
        # an operation of the group maps every component onto a multiple of itself: the least-squares eigenvalue
        # leaves a residual far below this threshold whenever the allclose test below can pass
        if any(nrm > 0 and np.linalg.norm(v - (np.vdot(eps, v) / nrm**2) * eps) > 1e-3 * nrm + 1e-6
               for (_, eps), v, nrm in zip(comps, images, norms)):
            continue
        for k in range(time_steps):
            tau = k / time_steps
            if all(np.allclose(v, np.exp(2j * np.pi * m * tau) * eps, atol=1e-9) for (m, eps), v in zip(comps, images)):
                out.append({"R": r.copy(), "tau": tau, "proper": bool(np.linalg.det(r) > 0)})
    return out


def channel_dimension(group: list, q: int, *, medium: str = "achiral") -> int:
    """Dimension of the dipole subspace a medium may emit at harmonic q: the common eigenspace of every operation the
    medium shares with the field (all of them for an achiral medium, the proper ones for a chiral medium)."""
    ops = [g for g in group if medium == "achiral" or g["proper"]]
    if not ops:
        return 3
    a = np.vstack([g["R"] - np.exp(2j * np.pi * q * g["tau"]) * np.eye(3) for g in ops])
    s = np.linalg.svd(a, compute_uv=False)
    return int(np.sum(s < 1e-8)) + max(0, 3 - len(s))


def chiral_channels(components, q_max: int = 12, **kw) -> dict:
    """Harmonic orders allowed for any medium, forbidden for every medium, and chiral-sensitive: emitted (or emitted in
    more polarization directions) by a chiral medium but not by an achiral or racemic one."""
    group = dynamical_symmetry_group(components, **kw)
    rows = {q: (channel_dimension(group, q, medium="achiral"), channel_dimension(group, q, medium="chiral"))
            for q in range(1, q_max + 1)}
    return {"group_size": len(group), "improper_operations": sum(not g["proper"] for g in group),
            "dimensions": rows,
            "chiral_sensitive": [q for q, (a, c) in rows.items() if c > a],
            "forbidden_for_all": [q for q, (a, c) in rows.items() if c == 0],
            "allowed_for_all": [q for q, (a, c) in rows.items() if a > 0]}


__all__ = ["channel_dimension", "chiral_channels", "dynamical_symmetry_group"]
