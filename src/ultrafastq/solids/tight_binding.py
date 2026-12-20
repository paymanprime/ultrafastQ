# SPDX-License-Identifier: MIT
"""Tight-binding (Wannier-basis) Hamiltonians for the multi-band SBE.

A crystal of N_b orbitals per cell, lattice vectors a_1..a_d (rows of ``lattice``, bohr) and orbital positions tau_alpha
(Wannier centres, bohr) has the Bloch Hamiltonian, in the convention with orbital phases,

    H_ab(k) = sum_R t_ab(R) exp[i k . (R + tau_b - tau_a)],      R = n . lattice,

where ``hoppings`` maps the integer cell index n (a tuple of d integers) to the N_b x N_b matrix t(R) (Hermiticity:
t(-R) = t(R)^dagger).  In this convention the position operator is i grad_k, so the minimal coupling k -> k + A(t) is
exact including the intracell positions, and the velocity is v(k) = grad_k H(k).

Off-diagonal position matrix elements r_ab(R) = <0a| r |Rb> (Wannier90 ``seedname_r.dat``; ``position_elements`` maps
n to the (N_b, N_b, d) blocks, bohr) add the intracell connection

    A_ab(k) = sum_R exp[i k . (R + tau_b - tau_a)] [r_ab(R) - delta_{R0} delta_ab tau_a],

so that the position operator is i grad_k + A(k) and the velocity grad_k H + i[H, A].  The Wannier centres default to
the diagonal of r(0) when ``positions`` is not given; with only diagonal elements at R = 0 the connection vanishes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = ["TightBinding", "monkhorst_pack", "rice_mele", "single_band_chain"]


@dataclass
class TightBinding:
    hoppings: dict
    lattice: np.ndarray
    positions: Optional[np.ndarray] = None
    name: str = "tight-binding model"
    meta: dict = field(default_factory=dict)
    position_elements: Optional[dict] = None

    def __post_init__(self):
        self.lattice = np.atleast_2d(np.asarray(self.lattice, float))
        first = next(iter(self.hoppings.values()))
        self.n_bands = np.atleast_2d(first).shape[0]
        self.dim = self.lattice.shape[0]
        if self.positions is None and self.position_elements is not None and tuple([0] * self.dim) in self.position_elements:
            r0 = np.asarray(self.position_elements[tuple([0] * self.dim)], complex)
            self.positions = np.real(np.einsum("aad->ad", r0))                      # Wannier centres from r(0)
        self.positions = np.zeros((self.n_bands, self.dim)) if self.positions is None else np.atleast_2d(np.asarray(self.positions, float))
        self._R = np.array([np.asarray(n, float) @ self.lattice for n in self.hoppings])          # (n_R, d)
        self._T = np.array([np.atleast_2d(np.asarray(t, complex)) for t in self.hoppings.values()])  # (n_R, b, b)
        dtau = self.positions[None, :, :] - self.positions[:, None, :]                              # tau_b - tau_a
        self._D = self._R[:, None, None, :] + dtau[None, :, :, :]                                     # (n_R, b, b, d)
        _check_hermitian_blocks(self.hoppings, self._T, 1e-12, "the hoppings do not give a Hermitian H(k)", "t")
        self.has_connection = False
        if self.position_elements:
            keys = list(self.position_elements)
            self._RP = np.array([np.asarray(n, float) @ self.lattice for n in keys])
            P = np.array([np.asarray(self.position_elements[n], complex).reshape(self.n_bands, self.n_bands, self.dim) for n in keys])
            zero = tuple([0] * self.dim)
            if zero in keys:
                i0 = keys.index(zero)
                for a in range(self.n_bands):
                    P[i0, a, a, :] -= self.positions[a]                              # the centres live in the phases
            self._P = P
            self._DP = self._RP[:, None, None, :] + dtau[None, :, :, :]
            _check_hermitian_blocks(self.position_elements, np.moveaxis(P, -1, 1), 1e-10,
                                    "the position elements do not give a Hermitian connection", "r")
            self.has_connection = bool(np.max(np.abs(P)) > 0)

    def H(self, k: np.ndarray) -> np.ndarray:
        """H(k) for k of shape (n_k, d) (1/bohr): (n_k, b, b)."""
        k = np.atleast_2d(np.asarray(k, float))
        ph = np.exp(1j * np.einsum("kd,rabd->krab", k, self._D))
        return np.einsum("rab,krab->kab", self._T, ph)

    def grad_H(self, k: np.ndarray) -> np.ndarray:
        """grad_k H(k): (n_k, d, b, b)."""
        k = np.atleast_2d(np.asarray(k, float))
        ph = np.exp(1j * np.einsum("kd,rabd->krab", k, self._D))
        return np.einsum("rab,krab,rabd->kdab", self._T, ph, 1j * self._D)

    def connection(self, k: np.ndarray) -> np.ndarray:
        """The intracell connection A(k) of the off-diagonal position elements: (n_k, d, b, b) (zero without them)."""
        k = np.atleast_2d(np.asarray(k, float))
        if not self.position_elements:
            return np.zeros((k.shape[0], self.dim, self.n_bands, self.n_bands), complex)
        ph = np.exp(1j * np.einsum("kd,rabd->krab", k, self._DP))
        return np.einsum("rabd,krab->kdab", self._P, ph)

    def bands(self, k: np.ndarray):
        """Band energies and eigenvectors (columns), sorted: (n_k, b), (n_k, b, b)."""
        return np.linalg.eigh(self.H(k))

    def reciprocal(self) -> np.ndarray:
        return 2 * np.pi * np.linalg.inv(self.lattice).T


def _check_hermitian_blocks(keyed: dict, blocks: np.ndarray, atol: float, message: str, symbol: str) -> None:
    """Raise ValueError unless block(-n) = block(n)^dagger for every cell index n (a missing -n counts as zero), on the
    last two axes of ``blocks`` (ordered as ``keyed``). This is exact: H(k) = sum_R t(R) exp(i k.(R + tau_b - tau_a)) is
    Hermitian at every k if and only if t(-R) = t(R)^dagger for every R."""
    keys = [tuple(int(x) for x in np.atleast_1d(n)) for n in keyed]
    index = {n: i for i, n in enumerate(keys)}
    scale = max(1.0, float(np.max(np.abs(blocks)))) if blocks.size else 1.0
    for i, n in enumerate(keys):
        j = index.get(tuple(-x for x in n))
        partner = np.zeros_like(blocks[i]) if j is None else blocks[j]
        dev = float(np.max(np.abs(partner - np.conj(np.swapaxes(blocks[i], -1, -2))))) if blocks[i].size else 0.0
        if dev > atol * scale:
            raise ValueError(f"{message}: {symbol}(-R) = {symbol}(R)^dagger fails at the cell index {n} (largest deviation "
                             f"{dev:.2e}, relative tolerance {atol:.0e})")


def monkhorst_pack(model: TightBinding, n) -> tuple:
    """A Monkhorst-Pack grid of n_1 x ... x n_d points of the first Brillouin zone (1/bohr) and its uniform weights."""
    n = np.atleast_1d(n).astype(int)
    if n.size != model.dim:
        n = np.full(model.dim, int(n[0]))
    axes = [(2 * np.arange(1, m + 1) - m - 1) / (2.0 * m) for m in n]
    frac = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, model.dim)
    k = frac @ model.reciprocal()
    return k, np.full(len(k), 1.0 / len(k))


def rice_mele(a: float = 8.0, t1: float = 0.05, t2: float = 0.03, delta: float = 0.06, separation: float = 0.0) -> TightBinding:
    """The Rice-Mele chain: orbitals A and B (on-site +delta/2, -delta/2), intracell hopping t1, intercell hopping t2,
    lattice constant a, B displaced from A by ``separation`` (bohr); delta = 0 is the SSH chain.  Gap
    2 sqrt((delta/2)^2 + (t1 - t2)^2) at the zone edge for t1 != t2."""
    h0 = np.array([[delta / 2, t1], [t1, -delta / 2]], complex)
    hp = np.array([[0.0, 0.0], [t2, 0.0]], complex)          # the intercell bond B(n) - A(n + 1): element (B, A) of t(+a)
    return TightBinding({(0,): h0, (1,): hp, (-1,): hp.conj().T}, np.array([[a]]),
                        positions=np.array([[0.0], [float(separation)]]), name="Rice-Mele chain",
                        meta={"a": a, "t1": t1, "t2": t2, "delta": delta})


def single_band_chain(a: float = 8.0, t: float = 0.02) -> TightBinding:
    """One orbital per cell, nearest-neighbour hopping -t: epsilon(k) = -2t cos(k a)."""
    return TightBinding({(0,): np.zeros((1, 1)), (1,): np.array([[-t]]), (-1,): np.array([[-t]])}, np.array([[a]]),
                        name="single-band chain", meta={"a": a, "t": t})
