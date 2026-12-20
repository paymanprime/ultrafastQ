# SPDX-License-Identifier: MIT
"""Topological models on the honeycomb lattice, ribbons with explicit edges, and edge-state counting.

**Geometry.** Nearest-neighbour distance d. Lattice vectors a1 = d (3/2, sqrt3/2) and a2 = d (3/2, -sqrt3/2).
Sublattices A at tau_A = 0 and B at tau_B = (d, 0). In the orbital-phase convention of :class:`TightBinding`:
* the A -> B neighbours lie at R in {0, -a2, -a1} (delta_i = R + tau_B - tau_A);
* the next-nearest neighbours lie along b1 = a1 - a2, b2 = -a1, b3 = a2.

**Haldane** (PRL 61, 2015 (1988)): H(k) = sum_i [t1 (cos k.delta_i sigma_x + sin k.delta_i sigma_y)
+ 2 t2 cos phi cos k.b_i] + [M - 2 t2 sin phi sum_i sin k.b_i] sigma_z. A -> A hops along +b_i carry t2 e^{i phi},
and B -> B hops t2 e^{-i phi}. The Chern number of the lower band (``topology.chern_number``) is -sign(sin phi) for
|M| < 3 sqrt3 t2 |sin phi|, otherwise 0.

**Kane-Mele without Rashba coupling** (PRL 95, 226801 (2005)): two Haldane copies, spin up with
t2 e^{i phi} = i lambda_SO and spin down with -i lambda_SO, and the staggered potential lambda_v. The spin Chern
number (C_up - C_down)/2 is +-1 for lambda_v < 3 sqrt3 lambda_SO, otherwise 0; the Z2 index is its parity. With
Rashba coupling S_z is not conserved; that case is not implemented here.

**Ribbons** (:func:`ribbon`). A two-dimensional model becomes a one-dimensional one, periodic along the lattice vector
``periodic`` and ``n_rows`` cells wide along the other. The orbitals are (row, orbital); hoppings that leave the ribbon
are dropped. The row index of every orbital is kept (``meta["rows"]``) for the edge projectors. A honeycomb ribbon
periodic along a1 has zigzag edges.

**Bulk-boundary correspondence** (:func:`edge_crossings`). A Chern insulator with |C| = n has n chiral modes on each
edge crossing the bulk gap. The function counts, at an energy inside the gap, the crossings of the ribbon's bands
localized on each edge.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .tight_binding import TightBinding

__all__ = ["haldane", "kane_mele", "kane_mele_spin_blocks", "ribbon", "edge_crossings", "spin_chern_number"]

_S3 = np.sqrt(3.0)


def _honeycomb(d: float):
    a1 = d * np.array([1.5, _S3 / 2])
    a2 = d * np.array([1.5, -_S3 / 2])
    tau = np.array([[0.0, 0.0], [d, 0.0]])
    return np.array([a1, a2]), tau


def haldane(t1: float = 1.0, t2: float = 0.1, phi: float = np.pi / 2, M: float = 0.0, d: float = 1.0) -> TightBinding:
    """Haldane's model (see the module docstring)."""
    lattice, tau = _honeycomb(d)
    hop: dict = {}

    def add(n, a, b, val):
        n = tuple(int(x) for x in n)
        if n not in hop:
            hop[n] = np.zeros((2, 2), complex)
        hop[n][a, b] += val
    add((0, 0), 0, 0, M)
    add((0, 0), 1, 1, -M)
    for n in ((0, 0), (0, -1), (-1, 0)):                          # A -> B at R = 0, -a2, -a1
        add(n, 0, 1, t1)
        add(tuple(-x for x in n), 1, 0, t1)
    for n in ((1, -1), (-1, 0), (0, 1)):                          # b1 = a1 - a2, b2 = -a1, b3 = a2
        add(n, 0, 0, t2 * np.exp(1j * phi))
        add(tuple(-x for x in n), 0, 0, t2 * np.exp(-1j * phi))
        add(n, 1, 1, t2 * np.exp(-1j * phi))
        add(tuple(-x for x in n), 1, 1, t2 * np.exp(1j * phi))
    return TightBinding(hop, lattice, positions=tau, name=f"Haldane t2={t2} phi={phi:.3f} M={M}")


def kane_mele_spin_blocks(t: float = 1.0, lambda_so: float = 0.06, lambda_v: float = 0.0, d: float = 1.0) -> tuple:
    """The spin-up and spin-down Haldane blocks of the Kane-Mele model without Rashba coupling."""
    up = haldane(t, lambda_so, np.pi / 2, lambda_v, d)
    dn = haldane(t, lambda_so, -np.pi / 2, lambda_v, d)
    return up, dn


def kane_mele(t: float = 1.0, lambda_so: float = 0.06, lambda_v: float = 0.0, d: float = 1.0) -> TightBinding:
    """The four-orbital Kane-Mele model (A up, B up, A down, B down) without Rashba coupling: block diagonal in spin."""
    up, dn = kane_mele_spin_blocks(t, lambda_so, lambda_v, d)
    lattice, tau = _honeycomb(d)
    hop = {}
    for n in set(up.hoppings) | set(dn.hoppings):
        m = np.zeros((4, 4), complex)
        if n in up.hoppings:
            m[:2, :2] = up.hoppings[n]
        if n in dn.hoppings:
            m[2:, 2:] = dn.hoppings[n]
        hop[n] = m
    return TightBinding(hop, lattice, positions=np.vstack([tau, tau]), name=f"Kane-Mele lambda_SO={lambda_so} lambda_v={lambda_v}")


def spin_chern_number(t: float = 1.0, lambda_so: float = 0.06, lambda_v: float = 0.0, n_k: int = 36) -> float:
    """(C_up - C_down)/2 of the Kane-Mele model without Rashba coupling, each block at half filling."""
    from .topology import chern_number
    up, dn = kane_mele_spin_blocks(t, lambda_so, lambda_v)
    return 0.5 * (chern_number(up, n_k=n_k, bands=[0]) - chern_number(dn, n_k=n_k, bands=[0]))


def ribbon(model: TightBinding, n_rows: int, periodic: int = 0) -> TightBinding:
    """The ribbon of a two-dimensional model: periodic along lattice vector ``periodic``, ``n_rows`` cells across."""
    if model.dim != 2:
        raise ValueError("ribbons are built from two-dimensional models")
    f = 1 - int(periodic)
    nb = model.n_bands
    N = int(n_rows) * nb
    hop: dict = {}
    for n, t in model.hoppings.items():
        n_p, n_f = int(n[periodic]), int(n[f])
        for r in range(int(n_rows)):
            r2 = r + n_f
            if not 0 <= r2 < int(n_rows):
                continue
            key = (n_p,)
            if key not in hop:
                hop[key] = np.zeros((N, N), complex)
            hop[key][r * nb:(r + 1) * nb, r2 * nb:(r2 + 1) * nb] += np.asarray(t, complex)
    ap, af = model.lattice[periodic], model.lattice[f]
    e = ap / np.linalg.norm(ap)
    pos = np.array([[(model.positions[o] + r * af) @ e] for r in range(int(n_rows)) for o in range(nb)])
    return TightBinding(hop, np.array([[np.linalg.norm(ap)]]), positions=pos, name=f"ribbon of {model.name}, {int(n_rows)} rows",
                        meta={"rows": np.repeat(np.arange(int(n_rows)), nb), "periodic": int(periodic)})


def edge_crossings(rib: TightBinding, energy: float, n_k: int = 400, edge_rows: Optional[int] = None, threshold: float = 0.75) -> dict:
    """Crossings of the energy ``energy`` by ribbon states localized on each edge: a state is on an edge when more than
    ``threshold`` of its weight lies in the ``edge_rows`` outer rows (default: half the width, so that edge modes with
    long decay lengths count while bulk states, spread evenly, do not).

    Choose ``energy`` inside the bulk gap but away from the point where the modes of the two edges meet (at mid-gap
    for a particle-hole symmetric model). There the finite width hybridizes them and opens a small gap, 0.006 t1 for a
    40-row Haldane ribbon, so a count at exactly that energy finds nothing."""
    rows = rib.meta.get("rows")
    if rows is None:
        raise ValueError("not a ribbon (no row indices)")
    nrow = int(rows.max()) + 1
    edge_rows = max(nrow // 2, 1) if edge_rows is None else int(edge_rows)
    L = float(rib.lattice[0, 0])
    k = np.linspace(-np.pi / L, np.pi / L, int(n_k) + 1)
    E, V = np.linalg.eigh(rib.H(k[:, None]))
    lo_mask = rows < edge_rows
    hi_mask = rows >= nrow - edge_rows
    count = {"lower": 0, "upper": 0}
    for i in range(k.size - 1):
        for b in range(E.shape[1]):
            if (E[i, b] - energy) * (E[i + 1, b] - energy) < 0:
                w = np.abs(V[i, :, b]) ** 2
                if w[lo_mask].sum() > threshold:
                    count["lower"] += 1
                elif w[hi_mask].sum() > threshold:
                    count["upper"] += 1
    return count
