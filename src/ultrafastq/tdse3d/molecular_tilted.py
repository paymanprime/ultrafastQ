# SPDX-License-Identifier: MIT
"""Linear molecules tilted against the field (the photoelectron and bunching runs).

**The frame.** The molecule stays along z, so its multipoles V_lam(r) P_lam(cos theta) remain diagonal in m. The field
is tilted instead, at angle ``theta`` in the xz plane: E(t) (cos theta z + sin theta x). Its x part couples m to
m +- 1, so the basis is the channels (l, m) with |m| <= m_max <= l <= l_max, about (l_max + 1)(2 m_max + 1) of them.
Every channel shares the reduced-radial Numerov grid of :mod:`ultrafastq.tdse3d`.

**The angular matrices.** Z = <l'm'|cos theta|lm> and X = <l'm'|sin theta cos phi|lm> come from one quadrature over
the spherical harmonics (Gauss-Legendre in cos theta, uniform in phi), exact for these polynomial integrands. Both are
real and symmetric. The molecular blocks <l m|P_lam|l' m> are those of ``molecular.legendre_matrix``; a phase convention
that depends only on m cancels within a block.

**The step** (length gauge):

    exp(-i h/2 V_aniso) . atomic(h/2) . exp(-i h E(t) r D) . atomic(h/2) . exp(-i h/2 V_aniso),

with D = cos theta Z + sin theta X diagonalized once, so that the dipole step is exact and costs two matrix products
per step. The anisotropic half steps of consecutive steps are merged (they commute with the dipole read between
steps), as in ``molecular.molecular_tdse_run``.

**Checks** (tests and the calibration of the tilted runs):
* for an atom (one centre at the origin) with m_max = l_max the dipole along the field does not depend on theta, and the
  perpendicular one vanishes (rotational invariance);
* at theta = 0 the run agrees with the aligned propagator up to the difference of their dipole splittings;
* the ground state stays stationary without a field.
"""
from __future__ import annotations

from typing import Any, Sequence, cast

import numpy as np

from .molecular import _HAVE_NUMBA, axial_multipoles, legendre_matrix, molecular_bound_states

__all__ = ["channels", "angular_dipole_matrices", "tilted_molecule_run"]


def channels(l_max: int, m_max: int) -> tuple[np.ndarray, np.ndarray]:
    """(l_values, m_values) of the channels, m from -m_max to m_max, l from |m| to l_max."""
    ls, ms = [], []
    for m in range(-int(m_max), int(m_max) + 1):
        for ll in range(abs(m), int(l_max) + 1):
            ls.append(ll)
            ms.append(m)
    return np.array(ls), np.array(ms)


def _ylm(ll: int, m: int, ct: np.ndarray, ph: np.ndarray) -> np.ndarray:
    from scipy.special import gammaln, lpmv
    norm = np.sqrt((2 * ll + 1) / (4 * np.pi) * np.exp(gammaln(ll - abs(m) + 1) - gammaln(ll + abs(m) + 1)))
    base = norm * lpmv(abs(m), ll, ct)[:, None] * np.exp(1j * abs(m) * ph)[None, :]
    return cast(np.ndarray, base if m >= 0 else (-1) ** abs(m) * np.conj(base))


def angular_dipole_matrices(l_max: int, m_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z = <l'm'|cos theta|lm> and X = <l'm'|sin theta cos phi|lm> over the channels (real symmetric)."""
    ls, ms = channels(l_max, m_max)
    nq = int(l_max) + 3
    x, wq = np.polynomial.legendre.leggauss(nq)
    nph = 2 * int(m_max) + 4
    ph = 2 * np.pi * np.arange(nph) / nph
    wph = 2 * np.pi / nph
    Y = np.array([_ylm(ll, m, x, ph) for ll, m in zip(ls, ms)])        # (n_ch, nq, nph)
    st = np.sqrt(1 - x**2)
    W = wq[:, None] * wph
    Z = np.einsum("aij,bij->ab", np.conj(Y), Y * (x[:, None] * W)[None])
    X = np.einsum("aij,bij->ab", np.conj(Y), Y * ((st[:, None] * np.cos(ph)[None, :]) * W)[None])
    return np.real(Z), np.real(X), ls, ms


def tilted_molecule_run(centres: Sequence[tuple[float, float]], pulse: Any, theta: float, *, l_max: int = 30, m_max: int = 6, dr: float = 0.05,
                        r_abs: float = 45.0, width: float = 25.0, imag_ampl: float = 100.0, dt: float = 0.025, pts_per_cycle: int = 400,
                        lam_max: int | None = None, r_cut: float = 30.0, sigma: float = -1.3, field_free_time: float | None = None,
                        backend: str = "auto", stop_after: int | None = None, resume: dict[str, Any] | None = None) -> dict[str, Any]:
    """Propagate the molecule's ground state (m = 0) through ``pulse`` with the field at angle ``theta`` to the axis;
    record the dipole along the field and perpendicular to it (in the xz plane). ``field_free_time`` returns the
    overlap after a field-free propagation; ``stop_after``/``resume`` give checkpointed segments."""
    from .grid import RadialGrid
    from .molecular import _aniso_numba, _aniso_numpy  # _aniso_numba: None without numba
    from .propagate import AtomicPropagator
    grid = RadialGrid(float(dr), float(r_abs) + float(width), 0.0)
    r, N = grid.r, grid.n
    Z, X, ls, ms = angular_dipole_matrices(l_max, m_max)
    n_ch = ls.size
    D = np.cos(theta) * Z + np.sin(theta) * X
    Dp = -np.sin(theta) * Z + np.cos(theta) * X
    d_eig, Qd = np.linalg.eigh(D)
    lam_max = int(lam_max or 2 * int(l_max))
    Vlam = axial_multipoles(r, centres, lam_max)
    x_ = np.clip((r - float(r_abs)) / float(width), 0.0, None)
    V_abs = -1j * float(imag_ampl) * x_**16 * (r > float(r_abs))
    Nc = int(np.searchsorted(r, float(r_cut)))
    blocks = []                                                      # per m: channel indices and the per-r eigensystem
    for m in range(-int(m_max), int(m_max) + 1):
        idx = np.flatnonzero(ms == m)
        Cs = np.array([legendre_matrix(int(l_max), lam, abs(m)) for lam in range(1, lam_max + 1)])
        A = np.einsum("lj,lab->jab", Vlam[1:, :Nc], Cs)
        eps_m, Q_m = np.linalg.eigh(A)
        blocks.append((idx, eps_m, Q_m))
    use_nb = _HAVE_NUMBA and _aniso_numba is not None and backend in ("auto", "numba")
    aniso_k = _aniso_numba if use_nb else _aniso_numpy

    def aniso(phi: np.ndarray, tau: float) -> None:
        for idx, eps_m, Q_m in blocks:
            sub = np.ascontiguousarray(phi[idx])
            aniso_k(sub, Q_m, np.exp(-1j * tau * eps_m))
            phi[idx] = sub

    def expect(phi: np.ndarray, M: np.ndarray) -> float:
        return float(np.real(np.sum(np.conj(phi) * (M @ (r[None, :] * phi)))) * dr)
    gs = molecular_bound_states(centres, l_max=int(l_max), dr=float(dr), r_max=float(r_abs) + float(width), n_states=1, sigma=float(sigma))
    phi0 = np.zeros((n_ch, N), complex)
    phi0[ms == 0] = gs["states"][:, 0].reshape(int(l_max) + 1, N)
    phi0 /= np.sqrt(np.sum(np.abs(phi0) ** 2) * dr)
    E0 = float(gs["energies"][0])
    if field_free_time is not None:
        V_ff = np.array([Vlam[0] + ll * (ll + 1) / (2 * r**2) for ll in ls]).astype(complex)
        n_steps = int(np.ceil(float(field_free_time) / float(dt)))
        h = float(field_free_time) / n_steps
        ap = AtomicPropagator(grid, V_ff, ls, 0.5 * h, backend=backend)
        phi = phi0.copy()
        aniso(phi, 0.5 * h)
        for s in range(n_steps):
            ap(phi)
            ap(phi)
            aniso(phi, h if s < n_steps - 1 else 0.5 * h)
        return {"overlap": complex(np.sum(np.conj(phi0) * phi) * dr), "energy": E0, "time": float(field_free_time), "channels": int(n_ch)}
    V_full = np.array([Vlam[0] + ll * (ll + 1) / (2 * r**2) + V_abs for ll in ls])
    omega = float(pulse.omega)
    T = 2 * np.pi / omega
    n_t = int(round(pulse.n_cycles * pts_per_cycle))
    t = np.linspace(0.0, pulse.n_cycles * T, n_t, endpoint=False)
    sample = t[1] - t[0]
    n_sub = int(np.ceil(sample / float(dt) - 1e-9))
    h = sample / n_sub
    ap = AtomicPropagator(grid, V_full, ls, 0.5 * h, backend=backend)
    QdT = Qd.T.copy()
    if resume is None:
        phi = phi0.copy()
        d_par, d_perp, norm = np.empty(n_t), np.empty(n_t), np.empty(n_t)
        aniso(phi, 0.5 * h)
        k_start = 0
    else:
        if int(resume["n_t"]) != n_t or abs(float(resume["dt"]) - h) > 1e-15:
            raise ValueError("the checkpoint belongs to a different time grid")
        phi = np.array(resume["phi"], complex)
        d_par, d_perp, norm = (np.array(resume[k], float) for k in ("dipole_parallel", "dipole_perpendicular", "norm"))
        k_start = int(resume["next_sample"])
    k_end = n_t if stop_after is None else min(n_t, k_start + int(stop_after))
    for k in range(k_start, k_end):
        d_par[k] = expect(phi, D)
        d_perp[k] = expect(phi, Dp)
        norm[k] = float(np.sum(np.abs(phi) ** 2) * dr)
        for s in range(n_sub):
            Ek = float(pulse.field(np.array([t[k] + (s + 0.5) * h]))[0])
            ap(phi)
            y = QdT @ phi
            y *= np.exp(-1j * h * Ek * np.outer(d_eig, r))
            phi = Qd @ y
            ap(phi)
            aniso(phi, h)
    if k_end < n_t:
        return {"complete": False, "next_sample": k_end, "phi": phi, "dipole_parallel": d_par, "dipole_perpendicular": d_perp,
                "norm": norm, "dt": h, "n_t": n_t, "t": t, "energy": E0}
    return {"complete": True, "t": t, "dipole_parallel": d_par, "dipole_perpendicular": d_perp, "norm": norm, "energy": E0,
            "theta": float(theta), "l_max": int(l_max), "m_max": int(m_max), "channels": int(n_ch), "dt": h}
