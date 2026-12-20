# SPDX-License-Identifier: MIT
"""Topology of tight-binding models and the edge/bulk split of their harmonics.

Invariants (orbital-phase convention of :class:`TightBinding`, in which H(k + G) = W(G)^dagger H(k) W(G) with
W(G) = diag exp(i G . tau): the Bloch vectors close a loop as V(k + G) = W(G)^dagger V(k), so that the invariants include the
intracell positions as the polarization requires):

* :func:`zak_phase`: the Berry phase of the occupied bands across a one-dimensional zone (Wilson loop), gamma =
  -arg det prod_k V_k^dagger V_{k+1}; the polarization is gamma / 2 pi per cell (modulo 1).
* :func:`chern_number`: the Chern number of the occupied bands of a two-dimensional model, C = (1/2 pi) times the
  integral over the zone of the Berry curvature Omega = d_kx A_y - d_ky A_x of the connection A = i <u|grad_k u> (the
  connection of :func:`zak_phase`), from the gauge-invariant link variables of Fukui, Hatsugai and Suzuki (J. Phys.
  Soc. Jpn. 74, 1674 (2005)). The integral is taken in Cartesian momenta, so the result does not depend on the order
  in which the lattice vectors are listed, and the Hall current of the filled bands in the solvers of this package
  (electron charge -1) is j_y = C A_cell E_x / (2 pi) per unit cell.

Real space: :func:`open_chain` builds a finite chain of a one-dimensional model, :func:`edge_states` finds the states
in the bulk gap that live at its ends, and :func:`chain_hhg` propagates the one-body density matrix of the open chain in
the length gauge (exact exponentials) and splits the current with the symmetrized projectors onto the end regions and
the bulk, j_X = -Re tr[rho (P_X V + V P_X) / 2], V = i[H_0, X]; the parts add up to the total.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from .tight_binding import TightBinding

__all__ = ["zak_phase", "chern_number", "qi_wu_zhang", "open_chain", "edge_states", "chain_hhg"]


def _occupied(model: TightBinding, k: np.ndarray, bands) -> np.ndarray:
    E, V = model.bands(k)
    return V[:, :, list(bands)]


def _wrap(model: TightBinding, G: np.ndarray, V0: np.ndarray) -> np.ndarray:
    """V(k + G) = W(G)^dagger V(k), W = diag exp(i G . tau)."""
    w = np.exp(-1j * model.positions @ G)
    return w[:, None] * V0


def zak_phase(model: TightBinding, n_k: int = 200, bands: Optional[Sequence[int]] = None) -> float:
    """Berry (Zak) phase of the ``bands`` (default: the lower half) of a one-dimensional model, in (-pi, pi]."""
    if model.dim != 1:
        raise ValueError("the Zak phase is defined here for one-dimensional models")
    bands = range(model.n_bands // 2) if bands is None else bands
    G = model.reciprocal()[0]
    k = (np.arange(int(n_k)) / int(n_k))[:, None] * G[None, :]
    V = _occupied(model, k, bands)
    prod = np.eye(V.shape[2], dtype=complex)
    for i in range(int(n_k)):
        Vn = V[i + 1] if i + 1 < int(n_k) else _wrap(model, G, V[0])
        prod = prod @ (V[i].conj().T @ Vn)
    return float(-np.angle(np.linalg.det(prod)))


def chern_number(model: TightBinding, n_k: int = 24, bands: Optional[Sequence[int]] = None) -> float:
    """Chern number of the ``bands`` (default: the lower half) of a two-dimensional model (Fukui-Hatsugai-Suzuki):
    C = (1/2 pi) int Omega d^2k with Omega = d_kx A_y - d_ky A_x and A = i <u|grad_k u>, summed over the bands.

    The link variables are multiplied around the plaquettes of the grid k = (i/N) b1 + (j/N) b2; a plaquette's phase
    is minus the flux of Omega through it in the orientation of (b1, b2), which is that of the lattice vectors, so the
    sum is multiplied by -sign(a1 x a2): the result is the integral in Cartesian momenta, the same for either order
    of the lattice vectors."""
    if model.dim != 2:
        raise ValueError("the Chern number needs a two-dimensional model")
    bands = list(range(model.n_bands // 2) if bands is None else bands)
    b1, b2 = model.reciprocal()
    N = int(n_k)
    idx = np.arange(N) / N
    k = (idx[:, None, None] * b1[None, None, :] + idx[None, :, None] * b2[None, None, :]).reshape(-1, 2)
    V = _occupied(model, k, bands).reshape(N, N, model.n_bands, len(bands))

    def vec(i, j):
        Vij = V[i % N, j % N]
        if i >= N:
            Vij = _wrap(model, b1, Vij)
        if j >= N:
            Vij = _wrap(model, b2, Vij)
        return Vij

    def link(a, b):
        d = np.linalg.det(a.conj().T @ b)
        return d / abs(d)
    F = 0.0
    for i in range(N):
        for j in range(N):
            v00, v10, v11, v01 = vec(i, j), vec(i + 1, j), vec(i + 1, j + 1), vec(i, j + 1)
            F += np.angle(link(v00, v10) * link(v10, v11) / (link(v01, v11) * link(v00, v01)))
    a1, a2 = np.asarray(model.lattice, float)
    handed = np.sign(a1[0] * a2[1] - a1[1] * a2[0])
    return float(-handed * F / (2 * np.pi))


def qi_wu_zhang(m: float, t: float = 1.0, a: float = 1.0) -> TightBinding:
    """The Qi-Wu-Zhang model H = t [sin kx sigma_x + sin ky sigma_y + (m + cos kx + cos ky) sigma_z] on a square lattice.
    The Chern number of its lower band (:func:`chern_number`) is 0 for |m| > 2, -1 for 0 < m < 2 and +1 for
    -2 < m < 0."""
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.array([[1, 0], [0, -1]], complex)
    hop = {(0, 0): t * m * sz,
           (1, 0): t * (sz / 2 + sx / 2j), (-1, 0): t * (sz / 2 - sx / 2j),
           (0, 1): t * (sz / 2 + sy / 2j), (0, -1): t * (sz / 2 - sy / 2j)}
    return TightBinding(hop, a * np.eye(2), name=f"Qi-Wu-Zhang model (m = {m})", meta={"m": m, "t": t})


def open_chain(model: TightBinding, n_cells: int) -> tuple:
    """Real-space Hamiltonian of an open chain of ``n_cells`` cells of a one-dimensional model: H (N x N), the site
    positions x (bohr) and the cell of every site; <c a| H |c + n, b> = t_ab(n)."""
    if model.dim != 1:
        raise ValueError("open chains are built from one-dimensional models")
    b, nc = model.n_bands, int(n_cells)
    N = b * nc
    H = np.zeros((N, N), complex)
    for n, T in model.hoppings.items():
        T = np.atleast_2d(np.asarray(T, complex))
        for c in range(nc):
            c2 = c + int(n[0])
            if 0 <= c2 < nc:
                H[c * b:(c + 1) * b, c2 * b:(c2 + 1) * b] += T
    a = float(model.lattice[0, 0])
    x = np.array([c * a + model.positions[o, 0] for c in range(nc) for o in range(b)])
    cell = np.repeat(np.arange(nc), b)
    return H, x, cell


def edge_states(model: TightBinding, n_cells: int = 80, edge_cells: int = 6, window: Optional[tuple] = None) -> dict:
    """Eigenstates of the open chain whose weight lies mostly within ``edge_cells`` of its ends: energies, edge weights
    (fraction of the probability in the end regions) and the indices; ``window`` restricts the energies (default: all)."""
    H, x, cell = open_chain(model, n_cells)
    E, V = np.linalg.eigh(H)
    edge = (cell < edge_cells) | (cell >= n_cells - edge_cells)
    wgt = np.sum(np.abs(V[edge, :]) ** 2, axis=0)
    sel = wgt > 0.5
    if window is not None:
        sel &= (E >= window[0]) & (E <= window[1])
    return {"energies": E[sel], "edge_weight": wgt[sel], "indices": np.where(sel)[0], "all_energies": E}


def chain_hhg(model: TightBinding, n_cells: int, field: Callable, t: np.ndarray, *, n_electrons: Optional[int] = None,
              edge_cells: int = 5, record_every: int = 1) -> dict:
    """Length-gauge propagation of the open chain's one-body density matrix, i d rho/dt = [H_0 + E(t) X, rho] (electron,
    charge -1), with exact exponentials at the step midpoints.  The ground state fills the ``n_electrons`` lowest levels
    (default: half filling).  Returns the total current, its parts in the end regions and in the bulk, and the number of
    bulk cells (for currents per cell)."""
    H0, x, cell = open_chain(model, n_cells)
    N = H0.shape[0]
    ne = N // 2 if n_electrons is None else int(n_electrons)
    E0, V0 = np.linalg.eigh(H0)
    rho = V0[:, :ne] @ V0[:, :ne].conj().T
    X = np.diag(x)
    V = 1j * (H0 @ X - X @ H0)
    edge = ((cell < edge_cells) | (cell >= n_cells - edge_cells)).astype(float)
    Ve = 0.5 * (edge[:, None] * V + V * edge[None, :])
    t = np.asarray(t, float)
    dt = t[1] - t[0]
    Ef = np.asarray(field(t), float)
    out = {"t": [], "current": [], "current_edges": [], "current_bulk": []}
    for i in range(len(t)):
        if i % record_every == 0:
            jt = -float(np.real(np.trace(rho @ V)))
            je = -float(np.real(np.trace(rho @ Ve)))
            out["t"].append(t[i])
            out["current"].append(jt)
            out["current_edges"].append(je)
            out["current_bulk"].append(jt - je)
        if i == len(t) - 1:
            break
        w, Q = np.linalg.eigh(H0 + 0.5 * (Ef[i] + Ef[i + 1]) * X)
        U = (Q * np.exp(-1j * w * dt)) @ Q.conj().T
        rho = U @ rho @ U.conj().T
    res = {k: np.array(v) for k, v in out.items()}
    res.update(n_bulk_cells=int(n_cells - 2 * edge_cells), n_cells=int(n_cells), n_electrons=ne)
    return res
