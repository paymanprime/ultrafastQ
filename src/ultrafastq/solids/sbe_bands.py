# SPDX-License-Identifier: MIT
"""Semiconductor Bloch equations in the band basis, moving frame, any number of bands.

For a :class:`solids.band_models.BandModel` and a field E(t) along its line, with A(t) = -int E dt and the canonical
momentum K (crystal momentum k(t) = K + A(t)), the density matrix in the band basis at k(t) obeys (length gauge,
electron charge -1, so the interaction is +E D)

    d rho/dt = -i [eps(k(t)) + E(t) D(k(t)), rho] - Gamma o (rho - rho_eq),

with Gamma_nm = 1/T2 for n != m and, if T1 is given, 1/T1 on the diagonal towards the initial occupations. For two
bands with a real k.p dipole this is the system of ``theory.bloch_quantum_optics.solve_bloch``, which the module
reproduces.

**Outputs,** summed over K with the weight dK (per unit length, as in ``solve_bloch``):
* ``j_intra`` = sum rho_nn v_n, the intraband (carrier-velocity) current;
* ``j_inter`` = sum_{n != m} rho_mn v_nm, the interband current in velocity form;
* ``j_total`` = j_intra + j_inter = sum Tr[rho v], exact;
* ``P`` = sum_{n != m} rho_mn D_nm, the interband polarization, and ``j_inter_dP`` = dP/dt, the convention of
  ``solve_bloch``. It differs from the velocity form by field-driven terms;
* ``conduction``, the population above the occupied bands.

These are electron-velocity sums: the physical current density of electrons of charge -1 is -j_total.

**The step:** RK4 with the band quantities at K + A(t) interpolated at the half steps.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

__all__ = ["sbe_band_basis"]


def sbe_band_basis(model, field: Callable, t: np.ndarray, *, n_k: int = 128, T2: Optional[float] = None,
                   T1: Optional[float] = None, record_every: int = 1, vector_potential: Optional[Callable] = None) -> dict:
    """See the module docstring. ``vector_potential`` (a callable) replaces A = -int E dt from the first time point;
    a constant offset of A shifts where the zone is sampled, which with a coarse K grid changes the currents at the
    level of the grid's discretization error. ``T2`` and ``T1`` must satisfy T2 <= 2 T1, the condition for a positive
    density matrix (``sbe.check_relaxation_times``)."""
    from .sbe import check_relaxation_times
    check_relaxation_times(T2, T1)
    t = np.asarray(t, float)
    dt = float(t[1] - t[0])
    E = np.asarray(field(t), float)
    A = (np.asarray(vector_potential(t), float) if vector_potential is not None
         else -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * dt)]))
    N, nocc = model.n_bands, int(model.n_occupied)
    K = -0.5 * model.period + model.period * np.arange(int(n_k)) / int(n_k)
    dK = model.period / int(n_k)
    occ = np.zeros(N)
    occ[:nocc] = 1.0
    rho = np.zeros((K.size, N, N), complex)
    rho[:, np.arange(N), np.arange(N)] = occ
    g = np.full((N, N), 0.0 if T2 is None else 1.0 / float(T2))
    np.fill_diagonal(g, 0.0)
    g1 = 0.0 if T1 is None else 1.0 / float(T1)
    idx = np.arange(N)

    def bands_at(tq):
        Aq = np.interp(tq, t, A)
        Eq = float(np.interp(tq, t, E))
        e, v, D = model.at(K + Aq)
        return Eq, e, v, D

    def rhs(r, Eq, e, D):
        Hm = Eq * D
        Hm[:, idx, idx] += e
        out = -1j * (Hm @ r - r @ Hm) - g[None] * r
        if g1:
            out[:, idx, idx] -= g1 * (np.real(r[:, idx, idx]) - occ[None])
        return out

    rec = list(range(0, t.size, int(record_every)))
    if rec[-1] != t.size - 1:
        rec.append(t.size - 1)
    recset = set(rec)
    out = {k_: [] for k_ in ("j_intra", "j_inter", "P", "conduction")}

    def record(r, e, v, D):
        out["j_intra"].append(float(np.sum(np.real(r[:, idx, idx]) * v)) * dK)
        vm = 1j * (e[:, :, None] - e[:, None, :]) * D                     # off-diagonal velocity
        vm[:, idx, idx] = 0.0
        out["j_inter"].append(float(np.real(np.einsum("kmn,knm->", r, vm))) * dK)
        Doff = D.copy()
        Doff[:, idx, idx] = 0.0
        out["P"].append(float(np.real(np.einsum("kmn,knm->", r, Doff))) * dK)
        out["conduction"].append(float(np.sum(np.real(r[:, nocc:, nocc:].diagonal(axis1=1, axis2=2)))) / K.size)

    E0, e0, v0, D0 = bands_at(t[0])
    record(rho, e0, v0, D0)
    for i in range(t.size - 1):
        t0, tm, t1 = t[i], t[i] + 0.5 * dt, t[i + 1]
        Ea, ea, _, Da = bands_at(t0)
        Em, em, _, Dm = bands_at(tm)
        Eb, eb, vb, Db = bands_at(t1)
        k1 = rhs(rho, Ea, ea, Da)
        k2 = rhs(rho + 0.5 * dt * k1, Em, em, Dm)
        k3 = rhs(rho + 0.5 * dt * k2, Em, em, Dm)
        k4 = rhs(rho + dt * k3, Eb, eb, Db)
        rho = rho + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i + 1 in recset:
            record(rho, eb, vb, Db)
    tr = np.array([t[j] for j in rec])
    res = {k_: np.asarray(v_) for k_, v_ in out.items()}
    res["j_total"] = res["j_intra"] + res["j_inter"]
    res["j_inter_dP"] = np.gradient(res["P"], tr)
    res.update({"t": tr, "field": E[rec], "vector_potential": A[rec], "K": K, "trace": float(np.mean(np.real(np.trace(rho, axis1=1, axis2=2)))),
                "excited_fraction": float(res["conduction"][-1]), "model": model.name})
    return res
