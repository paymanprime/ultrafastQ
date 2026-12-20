# SPDX-License-Identifier: MIT
"""A driven Mott insulator as a second-order emission source, and its free-band limit.

The Fermi–Hubbard chain of :mod:`ultrafastq.theory.hubbard_hhg` is solved by exact diagonalization, so its connected
current correlation needs no factorization: :func:`mott_source` hands it to the library's source protocol as an
order-2 source, tagged with the interaction ratio U/4t₀ that separates the Mott regime from the band regime.

The check is the free limit.  With U = 0 the chain is a band of Bloch electrons: the Peierls drive
conserves crystal momentum, every occupied orbital keeps its k and only accelerates, so the many-body current is the
sum of single-particle currents and, being diagonal, has no connected fluctuations at all.  Here the free-limit
current is built from the one-body blocks of the model's own Hamiltonian and current operator — the Bloch-band source
of :mod:`ultrafastq.sources.intraband` in the lattice the Hubbard chain defines — and compared with the exact
many-body result; the connected kernel, which vanishes at U = 0, grows with the interaction."""

from __future__ import annotations

import numpy as np


def particle_numbers(model) -> dict:
    """Electron number of the model's ground state, resolved by spin (modes are ordered m = 2i + s)."""
    _, psi = model.ground_state()
    p = np.abs(np.asarray(psi).ravel()) ** 2
    idx = np.arange(p.size)
    n_modes = 2 * model.L
    up = sum(p[(idx >> m) & 1 == 1].sum() for m in range(0, n_modes, 2))
    dn = sum(p[(idx >> m) & 1 == 1].sum() for m in range(1, n_modes, 2))
    return {"up": float(up), "down": float(dn), "total": float(up + dn)}


def one_body_blocks(model, vector_potential: float) -> dict:
    """The single-particle Hamiltonian and current matrices of the chain, read off the many-body operators in the
    one-electron sector (basis state with mode m occupied has Fock index 2^m)."""
    n_modes = 2 * model.L
    idx = [1 << m for m in range(n_modes)]
    H = model._hamiltonian(float(vector_potential))
    J = model._current_op(float(vector_potential))
    h = np.array([[H[i, j] for j in idx] for i in idx], dtype=complex)
    j = np.array([[J[i, j] for j in idx] for i in idx], dtype=complex)
    return {"h": h, "j": j}


def free_band_current(model, E0: float, omega: float, *, n_cycles: float = 4.0, pts_per_cycle: int = 24,
                      times=None) -> dict:
    """The current of the same chain without interaction: the occupied Bloch orbitals of h(0) keep their crystal
    momentum through the pulse, so the current is the sum of their single-particle currents at A(t) — the Bloch-band
    source on this lattice.  The drive is the one the many-body route uses, sampled at ``times`` when given."""
    from .hubbard_hhg import _drive
    t_full, a_full = _drive(E0, omega, n_cycles, pts_per_cycle)
    if times is None:
        t, A = t_full, a_full
    else:
        t = np.asarray(times, float)
        idx = np.abs(t[:, None] - t_full[None, :]).argmin(axis=1)
        if np.max(np.abs(t - t_full[idx])) > 1e-9 * max(1.0, float(t_full[-1])):
            raise ValueError("times must be a subset of the drive grid")
        A = a_full[idx]
    blocks = one_body_blocks(model, 0.0)
    w, v = np.linalg.eigh(blocks["h"])
    n = int(round(particle_numbers(model)["total"]))
    occ = v[:, np.argsort(w)[:n]]
    out = np.array([float(np.real(np.einsum("ij,jk,ki->", occ.conj().T, one_body_blocks(model, float(a))["j"], occ)))
                    for a in A])
    return {"t": t, "A": A, "current": out, "n_electrons": n, "orbital_energies": np.sort(w)}


def mott_source(model, E0: float, omega: float, orders, *, coupling: float = 1e-3, **kw):
    """The driven chain as an order-2 source, with the interaction regime recorded."""
    from ..sources import hubbard_source
    src = hubbard_source(model, E0, omega, orders, coupling=coupling, **kw)
    ratio = model.U / (4 * model.t0) if model.t0 else np.inf
    meta = dict(src.meta)
    meta.update({"U_over_bandwidth": float(ratio), "regime": "mott" if ratio >= 1 else "band",
                 "hubbard_gap_estimate": float(max(model.U - 4 * model.t0, 0.0))})
    return type(src)(src.d_mean, src.kernel, src.t, src.modes, src.coupling, "mott", src.three_point, meta,
                     three_point_mixed=src.three_point_mixed)


def kernel_strength(source) -> float:
    """Frobenius norm of the connected current kernel, relative to the mean current's scale."""
    scale = float(np.max(np.abs(source.d_mean))) ** 2
    return float(np.linalg.norm(source.kernel) / max(scale, 1e-300))


__all__ = ["free_band_current", "kernel_strength", "mott_source", "one_body_blocks", "particle_numbers"]
