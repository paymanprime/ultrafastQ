# SPDX-License-Identifier: MIT
"""Multi-band semiconductor Bloch equations in the orbital (Wannier) basis, velocity gauge.

For the Bloch Hamiltonian H(k) of :class:`solids.tight_binding.TightBinding` (orbital-phase convention) and a field
E(t) along the unit vector e, A(t) = -int E dt, the one-body density matrix obeys (atomic units, electron charge -1)

    i d rho(k, t)/dt = [H(k + A(t) e), rho(k, t)] - i Gamma[rho(k, t) - rho_eq(k + A(t) e)],

and the current is j(t) = - sum_k w_k Tr[rho(k, t) grad_k H(k + A(t) e)].  No Berry-connection derivatives appear, so
band crossings and multi-band models need no gauge choice.  Gamma acts in the instantaneous band basis: interband
coherences decay with 1/T2, populations relax with 1/T1 towards the equilibrium occupations (the ``n_occupied`` lowest
bands filled).  The relaxation keeps the density matrix positive only for T2 <= 2 T1 (a population that decays at the
rate 1/T1 takes its coherences with it at 1/(2 T1) at least), so a pair with T2 > 2 T1, or population relaxation
without dephasing, is refused (:func:`check_relaxation_times`).  A step is the exact unitary propagator of
H(k + A(t_mid) e) (diagonalized for all k at once), followed by the relaxation over the step (Strang-type splitting,
second order in dt).

:func:`sbe_length_gauge_1d` solves the same physics in the length gauge, i d rho/dt = [H(k), rho] + i E(t) d rho/dk
(the electron's length-gauge Hamiltonian is H(k) + E x with x = i d/dk; spectral derivative on the periodic k-grid),
for one-dimensional crystals with orbitals at the cell origin: velocity and length gauge agree, which is a closed-form
consistency check of the solver (rho_v(k, t) = rho_l(k + A(t), t), since E = -dA/dt).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .tight_binding import TightBinding, monkhorst_pack

__all__ = ["sbe_velocity_gauge", "sbe_length_gauge_1d", "harmonic_spectrum", "check_relaxation_times"]


def check_relaxation_times(T2: Optional[float], T1: Optional[float]) -> None:
    """Refuse relaxation times that make the density matrix non-positive: with populations relaxing at 1/T1 the
    coherences must decay at 1/(2 T1) at least, T2 <= 2 T1 (``T2=None`` is no dephasing, an infinite T2; ``T1=None`` is
    no population relaxation, which allows any T2). For a pure state of a two-band crystal one relaxation step with
    T2 > 2 T1 gives a density matrix with a negative eigenvalue."""
    if T1 is None or not np.isfinite(float(T1)):
        return
    t2 = np.inf if T2 is None else float(T2)
    if t2 > 2.0 * float(T1) * (1.0 + 1e-12):
        raise ValueError(f"T2 = {'infinite (no dephasing)' if T2 is None else T2} exceeds 2 T1 = {2.0 * float(T1)}: the relaxation "
                         f"would make the density matrix non-positive; choose T2 <= 2 T1")


def _dag(X: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(X, -1, -2))


def _initial_rho(model: TightBinding, k: np.ndarray, n_occupied: int) -> np.ndarray:
    E, V = model.bands(k)
    occ = np.zeros(model.n_bands)
    occ[: int(n_occupied)] = 1.0
    return np.einsum("kab,b,kcb->kac", V, occ, V.conj())


def sbe_velocity_gauge(model: TightBinding, field: Callable, t: np.ndarray, *, direction=None, n_k=96, n_occupied: int = 1,
                       T2: Optional[float] = None, T1: Optional[float] = None, k_points: Optional[np.ndarray] = None,
                       record_every: int = 1, projectors: Optional[dict] = None, k_weights: Optional[np.ndarray] = None) -> dict:
    """Propagate the density matrix on a Monkhorst-Pack grid (or ``k_points``) through the field ``field(t)`` (a.u.) on
    the uniform time grid ``t``; returns t, the current along ``direction`` (and, for models without Wannier position
    elements, every Cartesian component as ``current_vector``; with ``projectors``, a dict of orbital masks, the current
    of each region with the symmetrized projector, ``current_split``), the conduction population (above the
    ``n_occupied`` lowest bands) and the trace of rho (conserved). ``k_weights`` weights the points. A model with
    off-diagonal position elements is propagated in the mixed gauge: H(k + A) + E(t) A_conn(k + A), with the velocity
    grad H + i[H, A_conn]. ``T2`` and ``T1`` must satisfy T2 <= 2 T1 (:func:`check_relaxation_times`)."""
    check_relaxation_times(T2, T1)
    e = np.zeros(model.dim) if direction is None else np.asarray(direction, float)
    if direction is None:
        e[0] = 1.0
    e = e / np.linalg.norm(e)
    k, w = (monkhorst_pack(model, n_k) if k_points is None else (np.atleast_2d(k_points), np.full(len(k_points), 1.0 / len(k_points))))
    if k_weights is not None:                                   # e.g. the orbit sizes of a symmetry-reduced grid
        w = np.asarray(k_weights, float) / float(np.sum(k_weights))
    t = np.asarray(t, float)
    dt = t[1] - t[0]
    Et = np.asarray(field(t), float)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (Et[1:] + Et[:-1]) * dt)])
    rho = _initial_rho(model, k, n_occupied)
    occ = np.zeros(model.n_bands)
    occ[: int(n_occupied)] = 1.0
    cur, pop, tr, tt, curv = [], [], [], [], []
    split = {name_: [] for name_ in (projectors or {})}
    conn = bool(getattr(model, "has_connection", False))       # off-diagonal positions: mixed gauge (dipole term E . A_conn)

    def h_step(ks, Ef):
        H = model.H(ks)
        if conn:
            H = H + Ef * np.einsum("d,kdab->kab", e, model.connection(ks))
        return np.linalg.eigh(H)

    for i in range(len(t)):
        if i % record_every == 0:
            ks = k + A[i] * e
            v = np.einsum("d,kdab->kab", e, model.grad_H(ks))
            if conn:                                           # v = grad H + i [H, A_conn]
                Hk, Ak = model.H(ks), np.einsum("d,kdab->kab", e, model.connection(ks))
                v = v + 1j * (np.einsum("kab,kbc->kac", Hk, Ak) - np.einsum("kab,kbc->kac", Ak, Hk))
            cur.append(-float(np.real(np.einsum("k,kab,kba->", w, rho, v))))
            if projectors:                                   # j_X = -Re sum_k w Tr[rho (P_X v + v P_X) / 2], P_X diagonal
                for name_, mask in projectors.items():
                    mm = np.asarray(mask, float)
                    rv = rho * np.swapaxes(v, 1, 2)
                    split[name_].append(-float(np.real(np.einsum("k,kab,ab->", w, rv, 0.5 * (mm[:, None] + mm[None, :])))))
            if not conn:                                     # every Cartesian component (the Hall response)
                curv.append(-np.real(np.einsum("k,kab,kdba->d", w, rho, model.grad_H(ks))))
            Ei, Vi = model.bands(ks)
            rb = _dag(Vi) @ rho @ Vi
            pop.append(float(np.real(np.einsum("k,kbb->", w, rb[:, int(n_occupied):, int(n_occupied):]))))
            tr.append(float(np.real(np.einsum("k,kbb->", w, rho))))
            tt.append(t[i])
        if i == len(t) - 1:
            break
        ks = k + 0.5 * (A[i] + A[i + 1]) * e
        Em, Vm = h_step(ks, 0.5 * (Et[i] + Et[i + 1])) if conn else model.bands(ks)
        U = (Vm * np.exp(-1j * Em * dt)[:, None, :]) @ _dag(Vm)          # batched products: O(b^3), not O(b^4)
        rho = U @ rho @ _dag(U)
        if T2 is not None or T1 is not None:                      # relaxation in the instantaneous band basis
            rb = _dag(Vm) @ rho @ Vm
            if T2 is not None:
                off = ~np.eye(model.n_bands, dtype=bool)
                rb[:, off] *= np.exp(-dt / float(T2))
            if T1 is not None:
                d = np.einsum("kbb->kb", rb)
                d_new = occ + (d - occ) * np.exp(-dt / float(T1))
                idx = np.arange(model.n_bands)
                rb[:, idx, idx] = d_new
            rho = Vm @ rb @ _dag(Vm)
    out = {"t": np.array(tt), "current": np.array(cur), "conduction_population": np.array(pop), "trace": np.array(tr),
           "k_points": len(k), "gauge": "velocity"}
    if curv:
        out["current_vector"] = np.array(curv)          # (n_t, dim): -sum_k w_k Tr[rho dH/dk_d], per unit cell
    if projectors:
        out["current_split"] = {k_: np.array(v_) for k_, v_ in split.items()}   # the parts add up to the total for a partition
    return out


def sbe_length_gauge_1d(model: TightBinding, field: Callable, t: np.ndarray, *, n_k: int = 96, n_occupied: int = 1,
                        record_every: int = 1) -> dict:
    """The same equations in the length gauge for a 1D crystal without relaxation: i d rho/dt = [H(k), rho] + i E d rho/dk,
    with the k-derivative spectral on the periodic grid and RK4 in time; the current is -sum_k w_k Tr[rho grad H(k)].

    The spectral derivative has eigenvalues up to n_k a / 2, so RK4 is stable only while |E| (n_k a / 2) dt stays below
    2.83, and accurate well inside that limit. Each step of ``t`` is therefore divided into sub-steps of length dt_sub
    with max|E| (n_k a / 2) dt_sub <= 1 (the field interpolated linearly between the points of ``t``); the number of
    sub-steps per step is returned as ``substeps`` (1 when the grid of ``t`` meets the condition itself)."""
    if model.dim != 1:
        raise ValueError("the length-gauge reference is one-dimensional")
    if np.any(np.abs(model.positions) > 0):
        raise ValueError("the length-gauge reference needs orbitals at the cell origin (H(k) periodic in k); with displaced "
                         "orbitals the orbital-phase convention twists H(k + G), and the velocity gauge is the reference")
    k, w = monkhorst_pack(model, n_k)
    t = np.asarray(t, float)
    dt = t[1] - t[0]
    H = model.H(k)
    vk = model.grad_H(k)[:, 0]
    G = model.reciprocal()[0, 0]
    kk = np.fft.fftfreq(n_k, d=1.0 / n_k) * (2 * np.pi / G)          # conjugate variable of k (cell index times a)
    deriv = 1j * kk

    def dk(rho):
        return np.fft.ifft(deriv[:, None, None] * np.fft.fft(rho, axis=0), axis=0)

    def rhs(rho, Ef):                       # electron (charge -1): H_l = H_0 + E x, x = i d/dk, so d rho/dt = -i[H, rho] + E d rho/dk
        return -1j * (np.einsum("kab,kbc->kac", H, rho) - np.einsum("kab,kbc->kac", rho, H)) + Ef * dk(rho)

    rho = _initial_rho(model, k, n_occupied)
    Et = np.asarray(field(t), float)
    n_sub = max(1, int(np.ceil(float(np.max(np.abs(Et))) * float(np.max(np.abs(kk))) * dt)))
    h = dt / n_sub
    cur, tt = [], []
    for i in range(len(t)):
        if i % record_every == 0:
            cur.append(-float(np.real(np.einsum("k,kab,kba->", w, rho, vk))))
            tt.append(t[i])
        if i == len(t) - 1:
            break
        for j in range(n_sub):
            Ea = Et[i] + (Et[i + 1] - Et[i]) * (j / n_sub)
            Eb = Et[i] + (Et[i + 1] - Et[i]) * ((j + 1) / n_sub)
            Eh = 0.5 * (Ea + Eb)
            k1 = rhs(rho, Ea)
            k2 = rhs(rho + 0.5 * h * k1, Eh)
            k3 = rhs(rho + 0.5 * h * k2, Eh)
            k4 = rhs(rho + h * k3, Eb)
            rho = rho + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return {"t": np.array(tt), "current": np.array(cur), "gauge": "length", "substeps": int(n_sub)}


def harmonic_spectrum(t: np.ndarray, current: np.ndarray, omega: float, window: str = "hann") -> tuple:
    """Emitted spectrum |omega j(omega)|^2 (dipole radiation of the current) against harmonic order."""
    t = np.asarray(t, float)
    j = np.asarray(current, float) * (np.hanning(len(t)) if window == "hann" else 1.0)
    dt = t[1] - t[0]
    J = np.fft.rfft(j) * dt
    Om = 2 * np.pi * np.fft.rfftfreq(len(t), dt)
    return Om / omega, np.abs(Om * J) ** 2
