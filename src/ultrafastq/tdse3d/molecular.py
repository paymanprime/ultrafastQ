# SPDX-License-Identifier: MIT
"""Linear molecules in the single-active-electron solver (part 1: structure).

**The potential.** Point charges Z_k at positions z_k on the molecular axis (the z axis, along which the field points) give,
by the Laplace expansion 1/|r - a| = sum_lam r_<^lam / r_>^(lam+1) P_lam(cos gamma),

    V(r, theta) = sum_lam V_lam(r) P_lam(cos theta),
    V_lam(r) = - sum_k Z_k sign(z_k)^lam min(r, |z_k|)^lam / max(r, |z_k|)^(lam+1),

which is exact (:func:`axial_multipoles`). For a homonuclear molecule only even lam survive. The isotropic part V_0
has no charge at the origin; the multipoles have kinks at r = |z_k|, which the radial grid should contain.

**The basis.** That of :mod:`ultrafastq.tdse3d`: reduced radial functions phi_l(r) on the uniform Numerov grid, one
partial wave l per block, m conserved because the potential is axially symmetric about the field. The potential
couples l and l' through <l m|P_lam|l' m> (:func:`legendre_matrix`, by Gauss-Legendre quadrature of normalized
associated Legendre functions, exact at the order used).

**Bound states** (:func:`molecular_bound_states`). The coupled Hamiltonian
H_eff = (+)_l [-1/2 M^-1 Delta_2 + l(l+1)/(2 r^2)] + V(r, theta) is symmetric in the plain inner product. Its lowest
states come from shift-invert, where (H_eff - sigma) x = b is solved as (A - sigma M) x = M b with
A = -1/2 Delta_2 + M V, banded in r with dense l-blocks.

The check: H2+ at R = 2 bohr, 1s sigma_g at -1.1026342 hartree and 2p sigma_u at -0.6675344 hartree (electronic
energies, from E0 and Delta E of arXiv:1705.03608, Table I). Two errors of opposite sign meet. The truncation in l is
variational and positive, and it falls with l_max. The radial Numerov error is negative: the scheme is not variational
and overbinds at the nuclear cusps (r = R/2), which a higher l_max resolves ever more sharply, so it falls with dr. Raising l_max on a
coarse grid therefore moves the energy below the exact value; l_max and dr must be refined together.
"""
from __future__ import annotations

from typing import Any, Sequence, cast

import numpy as np

__all__ = ["axial_multipoles", "legendre_matrix", "molecular_bound_states", "molecular_tdse_run", "H2PLUS_R2"]

# arXiv:1705.03608, Table I, R = 2.0: E0 = (E_2psu + E_1ssg)/2 + 1 = 0.2298313933 Ry, Delta E = E_2psu - E_1ssg = 0.8701996446 Ry
_E0, _DE = 0.2298313933, 0.8701996446
H2PLUS_R2 = {"1s_sigma_g": 0.5 * (_E0 - 1 - _DE / 2) - 0.5, "2p_sigma_u": 0.5 * (_E0 - 1 + _DE / 2) - 0.5}   # hartree, electronic


def axial_multipoles(r: np.ndarray, centres: Sequence[tuple[float, float]], lam_max: int) -> np.ndarray:
    """V_lam(r) for lam = 0 .. lam_max (rows) of point charges ``centres`` = [(z_k, Z_k), ...] on the axis."""
    r = np.asarray(r, float)
    V = np.zeros((int(lam_max) + 1, r.size))
    for z, Z in centres:
        a = abs(float(z))
        s = 1.0 if z >= 0 else -1.0
        lo, hi = np.minimum(r, a), np.maximum(r, a)
        for lam in range(int(lam_max) + 1):
            V[lam] -= float(Z) * s**lam * lo**lam / hi ** (lam + 1)
    return V


def legendre_matrix(l_max: int, lam: int, m: int = 0, n_quad: int = 0) -> np.ndarray:
    """<l m|P_lam(cos theta)|l' m> for l, l' = |m| .. l_max (normalized associated Legendre functions)."""
    from scipy.special import gammaln, lpmv
    ls = np.arange(abs(m), int(l_max) + 1)
    nq = int(n_quad) or (2 * int(l_max) + int(lam) + 4)
    x, wq = np.polynomial.legendre.leggauss(nq)
    norm = np.sqrt((2 * ls + 1) / 2.0 * np.exp(gammaln(ls - abs(m) + 1) - gammaln(ls + abs(m) + 1)))
    Th = np.array([n * lpmv(abs(m), l, x) for n, l in zip(norm, ls)])
    Pl = lpmv(0, int(lam), x)
    return cast(np.ndarray, (Th * (wq * Pl)) @ Th.T)


def molecular_bound_states(centres: Sequence[tuple[float, float]], *, l_max: int = 20, m: int = 0, dr: float = 0.05, r_max: float = 30.0,
                           n_states: int = 2, sigma: float = -2.0, parity: int | None = None) -> dict[str, Any]:
    """The lowest bound states of the axial molecule; ``parity`` +1 or -1 keeps even or odd l (homonuclear)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    N = int(round(r_max / dr))
    r = dr * np.arange(1, N + 1)
    ls = np.arange(abs(m), int(l_max) + 1)
    if parity is not None:
        ls = ls[(ls % 2) == (0 if parity > 0 else 1)]
    nl = ls.size
    lam_max = 2 * int(l_max)
    Vlam = axial_multipoles(r, centres, lam_max)
    # angular blocks: C[lam] restricted to the kept l
    full = np.arange(abs(m), int(l_max) + 1)
    keep = np.searchsorted(full, ls)
    # Numerov pieces (no charge at the origin: no corner correction)
    d2 = sp.diags([np.ones(N - 1), -2 * np.ones(N), np.ones(N - 1)], [-1, 0, 1]) / dr**2
    M = sp.identity(N) + (dr**2 / 12.0) * d2
    # V_tot as an (nl N) x (nl N) matrix, diagonal in r: entry (l, l', j) = sum_lam V_lam(r_j) C_lam[l, l'] + delta_ll' l(l+1)/2r^2
    Vblock = np.zeros((nl, nl, N))
    for lam in range(lam_max + 1):
        if not np.any(Vlam[lam]):
            continue
        C = legendre_matrix(int(l_max), lam, m)[np.ix_(keep, keep)]
        if np.max(np.abs(C)) < 1e-14:
            continue
        Vblock += C[:, :, None] * Vlam[lam][None, None, :]
    for i, l in enumerate(ls):
        Vblock[i, i] += l * (l + 1) / (2 * r**2)
    rows, cols, vals = [], [], []
    for i in range(nl):
        for k in range(nl):
            v = Vblock[i, k]
            if not np.any(v):
                continue
            idx = np.arange(N)
            rows.append(i * N + idx)
            cols.append(k * N + idx)
            vals.append(v)
    V = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nl * N, nl * N))
    I_l = sp.identity(nl)
    Mbig = sp.kron(I_l, M).tocsr()
    A = (sp.kron(I_l, -0.5 * d2) + Mbig @ V).tocsc()
    lu = spla.splu((A - sigma * Mbig).tocsc())
    # H_eff = M^-1 A; shift-invert operator (H_eff - sigma)^-1 b = (A - sigma M)^-1 M b
    op = spla.LinearOperator((nl * N, nl * N), matvec=lambda b: lu.solve(Mbig @ b), dtype=float)
    vals_, vecs = spla.eigs(op, k=int(n_states), which="LM", v0=np.random.default_rng(0).standard_normal(nl * N))  # a fixed start vector: without one ARPACK draws a random start, and the result repeats only to round-off
    E = sigma + 1.0 / vals_.real
    order = np.argsort(E)
    return {"energies": E[order], "states": vecs[:, order].real, "l_values": ls, "r": r,
            "l_max": int(l_max), "dr": float(dr)}


# ------------------------------------------------------------------------------------------------- propagation (part 2)
# The anisotropic part V_aniso(r, theta) = sum_{lam >= 1} V_lam(r) P_lam(cos theta) acts pointwise in r (the Numerov H_eff
# carries the potential multiplicatively) and mixes the partial waves: at each radial point it is a real symmetric
# matrix in l, diagonalized once, so exp(-i tau V_aniso) is applied exactly and unitarily. The step is
#     exp(-i h/2 V_aniso) . atomic(h/2) . dipole(h) . atomic(h/2) . exp(-i h/2 V_aniso),
# with the half anisotropic steps of consecutive steps merged: V_aniso and r cos(theta) are both multiplicative, so the
# dipole and the norm read between steps are unaffected by the carried half step. Beyond ``r_cut`` the multipoles
# (lam >= 2 decays as r^-(lam+1)) are neglected.

try:
    import numba as _nb

    @_nb.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]  # untyped without numba
    def _aniso_numba(phi: np.ndarray, Q: np.ndarray, ph: np.ndarray) -> None:  # pragma: no cover - numba
        nl = phi.shape[0]
        for j in _nb.prange(Q.shape[0]):
            y = np.zeros(nl, np.complex128)
            for b in range(nl):
                s = 0j
                for a in range(nl):
                    s += Q[j, a, b] * phi[a, j]
                y[b] = s * ph[j, b]
            for a in range(nl):
                s = 0j
                for b in range(nl):
                    s += Q[j, a, b] * y[b]
                phi[a, j] = s
    _HAVE_NUMBA = True
except Exception:                                                    # pragma: no cover
    _HAVE_NUMBA = False
    _aniso_numba = None  # type: ignore[assignment, misc, unused-ignore] # the name exists without numba


def _aniso_numpy(phi: np.ndarray, Q: np.ndarray, ph: np.ndarray) -> None:
    Nc = Q.shape[0]
    y = np.einsum("jab,aj->jb", Q, phi[:, :Nc]) * ph
    phi[:, :Nc] = np.einsum("jab,jb->aj", Q, y)


def molecular_tdse_run(centres: Sequence[tuple[float, float]], pulse: Any, *, l_max: int = 50, dr: float = 0.05, r_abs: float = 45.0,
                       width: float = 25.0, imag_ampl: float = 100.0, dt: float = 0.05, pts_per_cycle: int = 200, lam_max: int | None = None,
                       r_cut: float = 30.0, sigma: float = -1.3, field_free_time: float | None = None, backend: str = "auto",
                       stop_after: int | None = None, resume: dict[str, Any] | None = None) -> dict[str, Any]:
    """Propagate the ground state of the axial molecule through ``pulse`` (field along the axis, m = 0) in the length
    gauge and record the dipole <r cos theta> at t_k = k T/pts_per_cycle; ``field_free_time`` instead propagates without
    a field for that long and returns the overlap with the initial state (the stationarity check).

    Checkpointed segments (the photoelectron and bunching runs): ``stop_after=k`` stops after k samples and returns a
    checkpoint (``"complete": False``, the state with the carried anisotropic half step, the next sample index and the
    records so far); ``resume=checkpoint`` continues it. A run split into segments is identical to the uninterrupted
    run."""
    from .grid import RadialGrid
    from .propagate import AtomicPropagator, coupling_coefficients, length_gauge_step
    grid = RadialGrid(float(dr), float(r_abs) + float(width), 0.0)
    r, N = grid.r, grid.n
    ls = np.arange(0, int(l_max) + 1)
    nl = ls.size
    lam_max = int(lam_max or 2 * int(l_max))
    Vlam = axial_multipoles(r, centres, lam_max)
    x = np.clip((r - float(r_abs)) / float(width), 0.0, None)
    V_abs = -1j * float(imag_ampl) * x**16 * (r > float(r_abs))
    gs = molecular_bound_states(centres, l_max=int(l_max), dr=float(dr), r_max=float(r_abs) + float(width), n_states=1, sigma=float(sigma))
    phi0 = gs["states"][:, 0].reshape(nl, N)
    phi0 = phi0 / np.sqrt(np.sum(np.abs(phi0) ** 2) * dr)
    E0 = float(gs["energies"][0])
    Nc = int(np.searchsorted(r, float(r_cut)))
    Cs = np.array([legendre_matrix(int(l_max), lam) for lam in range(1, lam_max + 1)])
    A = np.einsum("lj,lab->jab", Vlam[1:, :Nc], Cs)
    eps, Q = np.linalg.eigh(A)
    use_nb = _HAVE_NUMBA and backend in ("auto", "numba")
    aniso = _aniso_numba if use_nb else _aniso_numpy
    c = coupling_coefficients(int(l_max) + 1)[: nl - 1]

    def dipole(phi: np.ndarray) -> float:
        return float(2 * np.sum(c * np.real(np.sum(np.conj(phi[1:]) * r[None, :] * phi[:-1], axis=1))) * dr)
    phi = phi0.astype(complex).copy()
    if field_free_time is not None:
        V_full = np.array([Vlam[0] + l * (l + 1) / (2 * r**2) for l in ls]).astype(complex)
        n_steps = int(np.ceil(float(field_free_time) / float(dt)))
        h = float(field_free_time) / n_steps
        ap = AtomicPropagator(grid, V_full, ls, 0.5 * h, backend=backend)
        ph_half = np.exp(-0.5j * h * eps)
        ph_full = ph_half**2
        aniso(phi, Q, ph_half)
        for s in range(n_steps):
            ap(phi)
            ap(phi)
            aniso(phi, Q, ph_full if s < n_steps - 1 else ph_half)
        ov = complex(np.sum(np.conj(phi0) * phi) * dr)
        return {"overlap": ov, "energy": E0, "time": float(field_free_time), "expected_phase": float(-E0 * float(field_free_time) % (2 * np.pi))}
    V_full = np.array([Vlam[0] + l * (l + 1) / (2 * r**2) + V_abs for l in ls])
    omega = float(pulse.omega)
    T = 2 * np.pi / omega
    n_t = int(round(pulse.n_cycles * pts_per_cycle))
    t = np.linspace(0.0, pulse.n_cycles * T, n_t, endpoint=False)
    sample = t[1] - t[0]
    n_sub = int(np.ceil(sample / float(dt) - 1e-9))
    h = sample / n_sub
    ap = AtomicPropagator(grid, V_full, ls, 0.5 * h, backend=backend)
    bk = ap.backend
    ph_half = np.exp(-0.5j * h * eps)
    ph_full = ph_half**2
    if resume is None:
        dip, norm = np.empty(n_t), np.empty(n_t)
        aniso(phi, Q, ph_half)                                      # the carried half step (part of every checkpoint)
        k_start = 0
    else:
        if int(resume["n_t"]) != n_t or abs(float(resume["dt"]) - h) > 1e-15:
            raise ValueError("the checkpoint belongs to a different time grid")
        phi = np.array(resume["phi"], complex)
        dip, norm = np.array(resume["dipole"], float), np.array(resume["norm"], float)
        k_start = int(resume["next_sample"])
    k_end = n_t if stop_after is None else min(n_t, k_start + int(stop_after))
    for k in range(k_start, k_end):
        dip[k] = dipole(phi)
        norm[k] = float(np.sum(np.abs(phi) ** 2) * dr)
        for s in range(n_sub):
            ts = t[k] + (s + 0.5) * h
            ap(phi)
            length_gauge_step(phi, r, c, float(pulse.field(np.array([ts]))[0]), h, backend=bk)
            ap(phi)
            aniso(phi, Q, ph_full)
    if k_end < n_t:
        return {"complete": False, "next_sample": k_end, "phi": phi, "dipole": dip, "norm": norm, "dt": h, "n_t": n_t, "t": t,
                "energy": E0}
    return {"complete": True, "t": t, "dipole": dip, "norm": norm, "energy": E0, "dt": h, "l_max": int(l_max), "dr": float(dr),
            "r_cut": float(r_cut)}
