# SPDX-License-Identifier: MIT
"""The semiconductor Bloch equations of a real-space supercell, with per-site phonon jitter.

**Supercell.**  N_1 x ... x N_d cells of a :class:`~ultrafastq.solids.tight_binding.TightBinding` crystal, sites
(n, a) at x = n . lattice + tau_a, and the Hamiltonian <n a|H|n + R, b> = t_ab(R) (the convention of the Bloch
Hamiltonian H_ab(k) = sum_R t_ab(R) exp(i k.(R + tau_b - tau_a))).  The field enters by Peierls phases
exp(i A(t) e.(R + tau_b - tau_a)) (velocity gauge; k -> k + A e in the Bloch form), and a bond that leaves the supercell
across a boundary gains the twist exp(i theta) (``twist``: theta = pi in a dimension with an even number of cells makes
the supercell's k points those of the shifted Monkhorst-Pack grid of :func:`~ultrafastq.solids.tight_binding.
monkhorst_pack`, 0 with an odd number the Gamma-centred one).  Without disorder the supercell's density matrix is block
diagonal in those k points, and its dynamics is that of :func:`~ultrafastq.solids.dephasing.sbe_velocity_gauge_dephasing`
on that grid (the check; the relaxation ``"subspace"`` in both, since the supercell's eigenbasis mixes the degenerate
k and -k states).

**Dynamics.**  i d rho/dt = [H(t), rho] by the exponential midpoint rule (the exact unitary of H at the step's
midpoint), then the relaxation of :func:`~ultrafastq.solids.dephasing.relax_band_basis` in the eigenbasis of that
Hamiltonian (T2, T1 toward the instantaneous ground-state occupations); the current per cell
j = -Tr[rho dH/dA] / N_cells, dH/dA = i e.(R + tau_b - tau_a) H.

**Phonon jitter per site** (:func:`supercell_jitter_ensemble`). Frozen displacements give each site an on-site shift s_a
u_(n,a) with u Gaussian: ``correlation="site"`` (independent sites, the disorder of uncorrelated local phonons),
``"global"`` (one u for every site: the ensemble of :func:`~ultrafastq.solids.dephasing.phonon_jitter_ensemble` with
``kind="onsite"``, the second check), or a correlation length in cells (a Gaussian correlation exp(-d^2 / (2 xi^2))
folded onto the periodic supercell, :func:`periodic_gaussian_correlation`); shots are averaged coherently (the current)
and incoherently (the spectra). Uncorrelated jitter breaks the translation symmetry, so it mixes k: the dephasing that a
k-space ensemble of rigid shifts cannot give.
"""
from __future__ import annotations

import math
from itertools import product
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .dephasing import THUEMMLER_WIDTH, relax_band_basis

__all__ = ["Supercell", "sbe_supercell", "supercell_jitter_ensemble", "periodic_gaussian_correlation"]


class Supercell:
    """The real-space supercell of ``model`` with ``n_cells`` cells per dimension, the twist ``twist`` (radians per
    dimension; default pi for an even number of cells, 0 for an odd one) and extra on-site energies ``onsite``
    (n_sites,)."""

    def __init__(self, model: Any, n_cells: Union[int, Sequence[int]], *, twist: Optional[Sequence[float]] = None,
                 onsite: Optional[np.ndarray] = None) -> None:
        d = int(model.dim)
        nc = np.atleast_1d(np.asarray(n_cells, int))
        nc = np.full(d, int(nc[0])) if nc.size != d else nc
        self.model, self.n_cells, self.dim = model, nc, d
        self.n_orb = int(model.n_bands)
        self.cells = np.array(list(product(*[range(int(m)) for m in nc])), int).reshape(-1, d)
        self.N = self.cells.shape[0]
        self.n_sites = self.N * self.n_orb
        tw = np.array([math.pi if int(m) % 2 == 0 else 0.0 for m in nc]) if twist is None else np.asarray(twist, float)
        self.twist = tw
        index = {tuple(c): i for i, c in enumerate(self.cells)}
        H = np.zeros((self.n_sites, self.n_sites), complex)
        D = np.zeros((self.n_sites, self.n_sites, d))
        lat = np.asarray(model.lattice, float)
        tau = np.asarray(model.positions, float)
        for n_vec, T in model.hoppings.items():
            R = np.asarray(n_vec, int)
            T = np.atleast_2d(np.asarray(T, complex))
            for i, c in enumerate(self.cells):
                tgt = c + R
                wind = np.floor_divide(tgt, nc)
                j = index[tuple(np.mod(tgt, nc))]
                phase = np.exp(1j * float(wind @ tw))
                disp = R @ lat
                for a in range(self.n_orb):
                    for b in range(self.n_orb):
                        if T[a, b] != 0:
                            ia, jb = i * self.n_orb + a, j * self.n_orb + b
                            H[ia, jb] += T[a, b] * phase
                            D[ia, jb] = disp + tau[b] - tau[a]
        if onsite is not None:
            H += np.diag(np.asarray(onsite, float))
        if not np.allclose(H, H.conj().T, atol=1e-12):
            raise ValueError("the supercell Hamiltonian is not Hermitian (hoppings or twist)")
        self.H0, self.D = H, D
        self.positions = np.array([c @ lat + tau[a] for c in self.cells for a in range(self.n_orb)])

    def H(self, A: float, e: np.ndarray) -> np.ndarray:
        """The Hamiltonian with the Peierls phases of the vector potential A along e."""
        return self.H0 * np.exp(1j * A * (self.D @ e))

    def dH_dA(self, A: float, e: np.ndarray) -> np.ndarray:
        De = self.D @ e
        return 1j * De * self.H0 * np.exp(1j * A * De)


def sbe_supercell(cell: Supercell, field: Callable, t: np.ndarray, *, direction: Any = None, n_occupied: int = 1,
                  T2: Optional[float] = None, T1: Optional[float] = None, dephasing: str = "subspace",
                  tolerance: float = 1e-8, width: float = THUEMMLER_WIDTH, record_every: int = 1) -> dict:
    """The supercell SBE of the module docstring from the ground state (the n_occupied N_cells lowest states filled);
    returns t, the current per cell, the conduction population per cell and the trace."""
    d = cell.dim
    e = np.zeros(d)
    e[0] = 1.0
    if direction is not None:
        e = np.asarray(direction, float) / np.linalg.norm(direction)
    t = np.asarray(t, float)
    dt = t[1] - t[0]
    Et = np.asarray(field(t), float)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (Et[1:] + Et[:-1]) * dt)])
    n_fill = int(n_occupied) * cell.N
    occ = np.zeros(cell.n_sites)
    occ[:n_fill] = 1.0
    E0, V0 = np.linalg.eigh(cell.H(A[0], e))
    rho = (V0[:, :n_fill]) @ V0[:, :n_fill].conj().T
    cur, pop, tr, tt = [], [], [], []
    for i in range(t.size):
        if i % int(record_every) == 0:
            cur.append(-float(np.real(np.trace(rho @ cell.dH_dA(A[i], e)))) / cell.N)
            Ei, Vi = np.linalg.eigh(cell.H(A[i], e))
            rb = Vi.conj().T @ rho @ Vi
            pop.append(float(np.real(np.trace(rb[n_fill:, n_fill:]))) / cell.N)
            tr.append(float(np.real(np.trace(rho))) / cell.N)
            tt.append(t[i])
        if i == t.size - 1:
            break
        Em, Vm = np.linalg.eigh(cell.H(0.5 * (A[i] + A[i + 1]), e))
        U = (Vm * np.exp(-1j * Em * dt)[None, :]) @ Vm.conj().T
        rho = U @ rho @ U.conj().T
        if T2 is not None or T1 is not None:
            rb = (Vm.conj().T @ rho @ Vm)[None]
            rb = relax_band_basis(rb, Em[None], dt, T2=T2, T1=T1, occ=occ, kind=dephasing, tolerance=tolerance, width=width)
            rho = Vm @ rb[0] @ Vm.conj().T
    return {"t": np.array(tt), "current": np.array(cur), "conduction_population": np.array(pop), "trace": np.array(tr),
            "sites": cell.n_sites, "cells": cell.N, "gauge": "velocity", "dephasing": dephasing, "T2": T2, "T1": T1}


def periodic_gaussian_correlation(n_cells: Union[int, Sequence[int]], xi: float) -> np.ndarray:
    """The correlation matrix of a Gaussian correlation exp(-d^2 / (2 xi^2)) (d in cells, cell-index units) folded
    onto the periodic supercell of ``n_cells`` cells per dimension (in the order of :class:`Supercell`'s cells): the sum
    over the periodic images, prod_d sum_m exp(-(Delta_d + m N_d)^2 / (2 xi^2)), normalized to one on the diagonal.

    A periodization of a positive-definite function, it is positive semi-definite on the supercell (its Fourier
    coefficients are periodized Gaussians); the Gaussian of the minimum-image distances is not (smallest eigenvalue
    -1.3e-4 at 15 cells and xi = 2). At a minimum-image distance d it differs from exp(-d^2 / (2 xi^2)) by the images,
    about exp(-(N - d)^2 / (2 xi^2)): below 1e-3 at 15 cells and xi = 2."""
    nc = np.atleast_1d(np.asarray(n_cells, int))
    xi = float(xi)
    if not xi > 0:
        raise ValueError("the correlation length must be positive (in cells)")
    cells = np.array(list(product(*[range(int(m)) for m in nc])), int).reshape(-1, nc.size)
    C = np.ones((cells.shape[0], cells.shape[0]))
    for d, N in enumerate(nc):
        diff = (cells[:, None, d] - cells[None, :, d]).astype(float)
        m_r = int(np.ceil(xi * np.sqrt(80.0) / N)) + 1                          # images down to exp(-40)
        k_f = int(np.ceil(np.sqrt(80.0) * N / (2 * np.pi * xi))) + 1             # the same sum by Poisson summation
        if m_r <= k_f:
            m = np.arange(-m_r, m_r + 1)
            K = np.exp(-(diff[..., None] + m * N) ** 2 / (2.0 * xi * xi)).sum(axis=-1)
        else:
            k = np.arange(-k_f, k_f + 1)
            K = (np.exp(-2.0 * (np.pi * xi * k / N) ** 2) * np.cos(2.0 * np.pi * k * diff[..., None] / N)).sum(axis=-1)
        C = C * K / K[0, 0]
    return C


def _correlation_factor(cell: Supercell, xi: float) -> np.ndarray:
    """The symmetric square root of the periodic Gaussian correlation of the cells (eigendecomposition, round-off
    below zero clipped): unique, so the samples of a seed do not depend on the eigenvectors chosen in degenerate
    subspaces."""
    lam, V = np.linalg.eigh(periodic_gaussian_correlation(cell.n_cells, xi))
    return (V * np.sqrt(np.clip(lam, 0.0, None))[None, :]) @ V.T


def _correlated_normal(cell: Supercell, correlation: Union[str, float], rng: np.random.Generator,
                       factor: Optional[np.ndarray] = None) -> np.ndarray:
    """Gaussian site variables u_(n,a) (unit variance): independent ("site"), one for all ("global"), or correlated
    over a length xi in cells (:func:`periodic_gaussian_correlation`; ``factor`` its square root, if computed)."""
    if correlation == "global":
        return np.full(cell.n_sites, float(rng.standard_normal()))
    if correlation == "site":
        return rng.standard_normal(cell.n_sites)
    Lc = _correlation_factor(cell, float(correlation)) if factor is None else factor
    out = np.empty(cell.n_sites)
    for a in range(cell.n_orb):
        out[a::cell.n_orb] = Lc @ rng.standard_normal(cell.N)
    return out


def supercell_jitter_ensemble(model: Any, field: Callable, t: np.ndarray, *, n_cells: Union[int, Sequence[int]] = 33,
                              shifts: Sequence[float], correlation: Union[str, float] = "site", n_shots: int = 8, seed: int = 0,
                              omega: Optional[float] = None, keep_shots: bool = False, **sbe_kw: Any) -> dict:
    """The per-site phonon-jitter ensemble of the module docstring: ``n_shots`` supercells with on-site shifts
    s_a u_(n,a) (``shifts`` s_a per orbital, hartree), each propagated by :func:`sbe_supercell`; returns the coherent
    average current, with ``omega`` the spectra of the average current and the average of the shots' spectra, and with
    ``keep_shots`` the shots' currents and on-site shifts (``onsite``, (n_shots, n_sites)). A correlation length
    ``correlation`` (cells) uses :func:`periodic_gaussian_correlation`: the Gaussian of the minimum-image distances is
    not positive semi-definite on the periodic supercell (n_cells = 15, correlation = 2.0: its Cholesky factorization
    fails)."""
    from .sbe import harmonic_spectrum
    rng = np.random.default_rng(int(seed))
    s = np.asarray(shifts, float)
    base = Supercell(model, n_cells)
    factor = None if correlation in ("site", "global") else _correlation_factor(base, float(correlation))
    runs, shifts_used = [], []
    for _ in range(int(n_shots)):
        u = _correlated_normal(base, correlation, rng, factor)
        onsite = np.tile(s, base.N) * u
        shifts_used.append(onsite)
        runs.append(sbe_supercell(Supercell(model, n_cells, onsite=onsite), field, t, **sbe_kw))
    J = np.array([r["current"] for r in runs])
    out: dict = {"t": runs[0]["t"], "current": J.mean(axis=0), "n_shots": int(n_shots), "correlation": correlation,
                 "conduction_population": np.mean([r["conduction_population"] for r in runs], axis=0)}
    if keep_shots:
        out["currents"] = J
        out["onsite"] = np.array(shifts_used)
    if omega is not None:
        tt = np.asarray(out["t"], float)
        q, coh = harmonic_spectrum(tt, out["current"], float(omega))
        out["orders"], out["spectrum_coherent"] = q, coh
        out["spectrum_incoherent"] = np.mean([harmonic_spectrum(tt, j, float(omega))[1] for j in J], axis=0)
    return out
