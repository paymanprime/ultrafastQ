# SPDX-License-Identifier: MIT
"""Molecular channels: ionic channels of a linear molecule times a single-centre electron.

**Model** (the coupled-channels structure of haCC, V. P. Majety, A. Zielinski and A. Scrinzi, New J. Phys. 17, 063002
(2015), and H. Chundayil, V. P. Majety and A. Scrinzi, arXiv:2403.11918 (2024), with Koopmans ionic states).  A
closed-shell molecule with its nuclei on the z axis (and atoms: one nucleus at the origin) is described by the
Hartree-Fock determinant Phi_0 of a single-centre expansion; the ionic channels are its holes I (the ionic states of
Koopmans' theorem), and the wavefunction is

    |Psi> = alpha_0 |Phi_0> + sum_I sum_a alpha_I^a |Phi_I^a>,

the electron of channel I in the virtual orbitals a of the same magnetic number (a field along z conserves m), with the
TDCIS equations of :mod:`~ultrafastq.manybody.tdcis` in the molecular orbitals: <Phi_I^a|H - E_0|Phi_J^b> = (eps_a -
eps_I) d_IJ d_ab + 2 (aI|Jb) - (ab|JI) (static exchange with the frozen ion and the interchannel coupling;
``coupling="intra"`` keeps only J = I, ``"none"`` neither), <Phi_I^a|Z|Phi_0> = sqrt2 <a|z|I>, <Phi_I^a|Z|Phi_J^b> =
<a|z|b> d_IJ - <J|z|I> d_ab (the ground state's dipole removed). haCC's correlated ionic states (CI from COLUMBUS) and
neutral CI states are not included: the channels are Koopmans holes, the neutral the Hartree-Fock determinant.

**Single-centre basis.**  Orbitals are sums of partial waves u_l(r)/r Y_lm, l <= L, on an FE-DVR radial grid whose
element boundaries include the nuclear distances |z_A| (:func:`molecular_grid`; the multipoles of the nuclear
attraction have kinks there).  The radial functions of each partial wave are the eigenvectors of a spherical model
T + l(l+1)/(2r^2) + v_0(r) below an energy cutoff (v_0: the spherical part of the nuclear attraction and of the
Hartree potential of a guess density), or the whole grid (``full_radial``).  The nuclear attraction is the exact
multipole sum V(r) = sum_k V_k(r) Y_k0, V_k = -sum_A Z_A sqrt(4 pi/(2k+1)) sign(z_A)^k r_<^k / r_>^(k+1)
(:func:`axial_nuclear_multipoles`), and the two-electron terms use the multipole machinery of
:class:`~ultrafastq.manybody.tdcasscf.PartialWaveSpace` (radial Poisson solves, Gaunt coefficients up to k = 2L): the
Hartree potential of the axial density and the exchange with every occupied orbital (the mirror images of m != 0
included).  :class:`SingleCentreHF` solves the closed-shell Hartree-Fock equations in this basis (DIIS on the
commutators per m block), starting from PySCF's orbitals projected on the partial waves where a PySCF molecule is given
(:func:`project_pyscf_orbitals`); Brillouin's theorem then holds in the basis, so that Phi_0 is stationary.

**Checks** (``benchmarks.records_engines_molecules_uq``). For an atom (one nucleus at the origin, ``full_radial``) the
single-centre Hartree-Fock is the atomic Hartree-Fock of :mod:`~ultrafastq.manybody.hartree_fock` and the channels are
TDCIS: the energy, the orbital energies and the polarizability agree to the SCF tolerance. For N2 and CO the
single-centre energies converge from above with L toward PySCF's (the cusps at off-centre nuclei need large L, the known
cost of single-centre expansions that haCC's multi-centre shells avoid); the Koopmans ionization energies and the
photoionization cross sections of the outer channels are documented, and cell molecular-channels-trecx compares them
with tRecX's haCC (the independent-code runs).
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from scipy.linalg import eigh

from ..tdse3d.fedvr import FEDVRGrid
from .hartree_fock import kinetic_matrix
from .tdcasscf import PartialWaveSpace, _BareNucleus, _cap_values, _gaunt_cube

__all__ = ["molecular_grid", "axial_nuclear_multipoles", "SingleCentreBasis", "FrozenCore", "SingleCentreHF", "MolecularChannels",
           "project_pyscf_orbitals", "orbital_m_content", "linear_molecule", "pyscf_setup", "space_without_nucleus"]


# ------------------------------------------------------------------------------------------------- grid and nuclei
def molecular_grid(nuclei: Sequence[tuple[float, float]], r_max: float, *, order: int = 10, h_nucleus: float = 0.02,
                   slope: float = 0.25, h_origin: float = 0.08, h_max: float = 1.0) -> FEDVRGrid:
    """An FE-DVR grid for point charges ``nuclei`` = [(z_A, Z_A), ...] on the axis: element boundaries at every |z_A|,
    elements of h_nucleus / Z_A there (and h_origin at the origin without a nucleus), growing linearly with the distance
    (``slope``) up to ``h_max``."""
    centres = []
    for z, Z in nuclei:
        centres.append((abs(float(z)), float(h_nucleus) / max(float(Z), 1.0)))
    if not any(c[0] == 0.0 for c in centres):
        centres.append((0.0, float(h_origin)))
    forced = sorted({c[0] for c in centres if 0.0 < c[0] < r_max})

    def h_at(r: float) -> float:
        return min(float(h_max), min(h0 + float(slope) * abs(r - a) for a, h0 in centres))
    b = [0.0]
    while b[-1] < r_max - 1e-12:
        r = b[-1]
        h = h_at(r)
        h = min(h, h_at(r + h))
        nxt = min(float(r_max), r + h)
        for a in forced:
            if r + 1e-12 < a < nxt + 0.5 * h:
                nxt = a
                break
        b.append(nxt)
    if len(b) > 2 and (b[-1] - b[-2]) < (b[-2] - b[-3]) / 3.0 and b[-2] not in forced:
        del b[-2]
    return FEDVRGrid(np.asarray(b), int(order))


def axial_nuclear_multipoles(r: np.ndarray, nuclei: Sequence[tuple[float, float]], k_max: int) -> np.ndarray:
    """V_k(r), k = 0..k_max, with -sum_A Z_A/|r - R_A| = sum_k V_k(r) Y_k0(Omega) for charges on the z axis (exact)."""
    r = np.asarray(r, float)
    V = np.zeros((int(k_max) + 1, r.size))
    for z, Z in nuclei:
        a = abs(float(z))
        s = 1.0 if float(z) >= 0 else -1.0
        if a == 0.0:
            V[0] -= float(Z) * math.sqrt(4 * math.pi) / r
            continue
        lo, hi = np.minimum(r, a), np.maximum(r, a)
        for k in range(int(k_max) + 1):
            V[k] -= float(Z) * math.sqrt(4 * math.pi / (2 * k + 1)) * s**k * lo**k / hi ** (k + 1)
    return V


# ------------------------------------------------------------------------------------------------- basis
class SingleCentreBasis:
    """The single-centre basis of the module docstring on ``space`` (a :class:`PartialWaveSpace` without nucleus): per
    magnetic number m the partial waves l = |m|..L with radial functions U_l (N, n_l), the eigenvectors of
    T + l(l+1)/(2r^2) + v0(r) below ``e_cut`` (at most ``n_max`` per l), or all grid points (``full_radial``)."""

    def __init__(self, space: PartialWaveSpace, m_values: Sequence[int], *, v0: Optional[np.ndarray] = None,
                 e_cut: float = 50.0, n_max: Optional[int] = None, full_radial: bool = False) -> None:
        self.sp = space
        self.m_values = tuple(sorted({int(m) for m in m_values}))
        N, L = space.N, space.L
        T = kinetic_matrix(space.grid)
        v0 = np.zeros(N) if v0 is None else np.asarray(v0, float)
        self.U: dict[int, np.ndarray] = {}
        for l in range(L + 1):
            if full_radial:
                self.U[l] = np.eye(N)
                continue
            H = T + np.diag(v0 + l * (l + 1) / (2 * space.r**2))
            e, v = eigh(0.5 * (H + H.T))
            keep = np.nonzero(e < float(e_cut))[0]
            if n_max is not None:
                keep = keep[: int(n_max)]
            self.U[l] = np.ascontiguousarray(v[:, keep])
        self.blocks: dict[int, list[tuple[int, int, int]]] = {}
        self.dim: dict[int, int] = {}
        for m in self.m_values:
            off, bl = 0, []
            for l in range(abs(m), L + 1):
                n = self.U[l].shape[1]
                bl.append((l, off, n))
                off += n
            self.blocks[m], self.dim[m] = bl, off

    def to_grid(self, c: np.ndarray, m: int) -> np.ndarray:
        """Grid functions (..., L+1, N) of coefficient vectors c (..., dim[m])."""
        c = np.asarray(c)
        out = np.zeros(c.shape[:-1] + (self.sp.L + 1, self.sp.N), dtype=c.dtype)
        for l, off, n in self.blocks[int(m)]:
            out[..., l, :] = c[..., off: off + n] @ self.U[l].T
        return out

    def from_grid(self, f: np.ndarray, m: int) -> np.ndarray:
        """The coefficients of the projection of grid functions f (..., L+1, N) on the basis of m."""
        f = np.asarray(f)
        out = np.zeros(f.shape[:-2] + (self.dim[int(m)],), dtype=f.dtype)
        for l, off, n in self.blocks[int(m)]:
            out[..., off: off + n] = f[..., l, :] @ self.U[l]
        return out

    def local_matrix(self, Vk: np.ndarray, m: int) -> np.ndarray:
        """<a|sum_k V_k(r) Y_k0|b> on the basis of m (V_k: (2L+1 or fewer, N))."""
        L = self.sp.L
        Vk = np.asarray(Vk)
        G = _gaunt_cube(L, int(m), 0, int(m))                      # [l', k, l]
        M = np.zeros((self.dim[int(m)],) * 2)
        for lp, op, n_p in self.blocks[int(m)]:
            for l, o, n in self.blocks[int(m)]:
                w = G[lp, : Vk.shape[0], l]
                if not np.any(w):
                    continue
                v = w @ Vk
                M[op: op + n_p, o: o + n] = (self.U[lp].T * v) @ self.U[l]
        return M

    def one_body_matrix(self, m: int) -> np.ndarray:
        """<a|T + l(l+1)/(2r^2)|b> (diagonal in l)."""
        T = kinetic_matrix(self.sp.grid)
        M = np.zeros((self.dim[int(m)],) * 2)
        for l, o, n in self.blocks[int(m)]:
            H = T + np.diag(l * (l + 1) / (2 * self.sp.r**2))
            M[o: o + n, o: o + n] = self.U[l].T @ H @ self.U[l]
        return np.asarray(0.5 * (M + M.T))


# ------------------------------------------------------------------------------------------------- Hartree-Fock
def _pair_rho(f: np.ndarray, mf: int, g: np.ndarray, mg: int, kmax: int) -> np.ndarray:
    """rho_k (k <= kmax) of f^* g for partial-wave arrays of any cutoffs (f: (Lf+1, N), g: (Lg+1, N))."""
    Lf, Lg = f.shape[-2] - 1, g.shape[-2] - 1
    Lc = (max(int(kmax), Lf, Lg) + 1) // 2 + 1
    mu = int(mg) - int(mf)
    G = _gaunt_cube(Lc, mu, -int(mf), int(mg))[: kmax + 1, : Lf + 1, : Lg + 1]
    return np.asarray(((-1.0) ** (int(mf) % 2)) * np.einsum("kab,a...n,b...n->...kn", G, np.conj(f), g))


def _apply_big(V: np.ndarray, mu: int, f: np.ndarray, mf: int, Lout: int) -> np.ndarray:
    """(W f)_l'' for l'' <= Lout, W = sum_k V_k Y_{k mu} (V (..., K, N)) and f (L_f+1, N) of magnetic number mf."""
    K, Lf = V.shape[-2] - 1, f.shape[-2] - 1
    Lc = (max(K, Lf, Lout) + 1) // 2 + 1
    mt = int(mf) + int(mu)
    G = _gaunt_cube(Lc, mt, int(mu), int(mf))[: Lout + 1, : K + 1, : Lf + 1]
    return np.asarray(np.einsum("pkl,...kn,ln->...pn", G, V, f))


class FrozenCore:
    """Closed-shell core orbitals kept frozen: grid functions (L_core+1, N) with their m (mirror images of m != 0
    included) and the core's own energy (its one-body energy and its Coulomb and exchange energy, e.g. from PySCF)."""

    def __init__(self, orbitals: Sequence[tuple[np.ndarray, int]], energy: float, *, label: str = "") -> None:
        self.orbitals = [(np.asarray(f, float), int(m)) for f, m in orbitals]
        self.L = self.orbitals[0][0].shape[0] - 1 if self.orbitals else 0
        self.energy = float(energy)
        self.label = label


class SingleCentreHF:
    """Closed-shell Hartree-Fock of point charges ``nuclei`` on the axis with ``occupation`` = {m: number of doubly
    occupied orbitals of that m} (m > 0 blocks stand for +-m: their orbitals and mirror images are occupied) in a
    :class:`SingleCentreBasis`, optionally over a :class:`FrozenCore` (its Coulomb and exchange potentials from the
    core orbitals at their own partial-wave cutoff, the basis restricted to the orthogonal complement of the core's
    projection on it, which is exact orthogonality to the core for every function of the basis)."""

    def __init__(self, basis: SingleCentreBasis, nuclei: Sequence[tuple[float, float]], occupation: dict[int, int], *,
                 core: Optional[FrozenCore] = None) -> None:
        self.basis = basis
        self.sp = basis.sp
        self.nuclei = [(float(z), float(Z)) for z, Z in nuclei]
        self.occupation = {int(m): int(n) for m, n in occupation.items() if int(n) > 0}
        for m in self.occupation:
            if m < 0 or m not in basis.m_values:
                raise ValueError("occupation keys are m >= 0 present in the basis")
        L = self.sp.L
        self.core = core
        self.Vnuc = axial_nuclear_multipoles(self.sp.r, self.nuclei, 2 * L)
        self.h = {m: basis.one_body_matrix(m) + basis.local_matrix(self.Vnuc, m) for m in basis.m_values}
        self.E_nn = sum(Za * Zb / abs(za - zb) for i, (za, Za) in enumerate(self.nuclei) for (zb, Zb) in self.nuclei[i + 1:])
        self.E_core = 0.0
        self.Qb: dict[int, np.ndarray] = {}
        self.core_projection_norms: list[float] = []
        if core is not None and core.orbitals:
            self._frozen_core()
        for m in basis.m_values:
            if m not in self.Qb:
                self.Qb[m] = np.eye(basis.dim[m])
        self.C: dict[int, np.ndarray] = {}
        self.eps: dict[int, np.ndarray] = {}
        self.energy = float("nan")
        self.history: list[float] = []

    def _frozen_core(self) -> None:
        sp, B, core = self.sp, self.basis, self.core
        assert core is not None
        L, Lc = sp.L, core.L
        # Coulomb potential of the core (2 electrons per spatial orbital), multipoles k <= 2L
        rho = np.zeros((2 * L + 1, sp.N))
        for f, m in core.orbitals:
            rho += 2.0 * np.real(_pair_rho(f, m, f, m, 2 * L))
        VJ = np.real(sp.potentials_of(rho))
        kmax = Lc + L
        ks = list(range(kmax + 1))
        fac = np.array([4 * math.pi / (2 * k + 1) for k in ks])
        for m in B.m_values:
            J = B.local_matrix(VJ, m)
            K = np.zeros((B.dim[m],) * 2)
            for fc, mc in core.orbitals:
                mu = m - mc
                for lb, ob, nb in B.blocks[m]:
                    Lcube = (max(kmax, Lc, lb) + 1) // 2 + 1
                    G1 = _gaunt_cube(Lcube, mu, -mc, m)[: kmax + 1, : Lc + 1, lb]
                    rh = ((-1.0) ** (mc % 2)) * np.einsum("kl,lr,rn->nkr", G1, fc, B.U[lb])
                    V = np.real(sp.poisson.potentials(rh, ks)) * fac[:, None]
                    X = _apply_big(V, mu, fc, mc, L)                       # (nb, L+1, N)
                    for la, oa, na in B.blocks[m]:
                        K[oa: oa + na, ob: ob + nb] += B.U[la].T @ X[:, la, :].T
            self.h[m] = self.h[m] + J - 0.5 * (K + K.T)
            # the core's projection on the basis of m, orthonormalized, and the orthogonal complement
            cs = [B.from_grid(f[: L + 1], m) for f, mc in core.orbitals if mc == m]
            if cs:
                P = np.array(cs).T
                self.core_projection_norms.extend(float(np.sum(c * c)) for c in cs)
                q, _ = np.linalg.qr(P)
                U_, sv, _ = np.linalg.svd(np.eye(B.dim[m]) - q @ q.T)
                self.Qb[m] = U_[:, : B.dim[m] - q.shape[1]]
        self.E_core = core.energy

    # -- density, potentials
    def occupied_orbitals(self, C: Optional[dict[int, np.ndarray]] = None) -> list[tuple[np.ndarray, int]]:
        """The occupied (valence) spatial orbitals on the grid with their m, the mirror images (-m) included."""
        C = self.C if C is None else C
        out = []
        for m, n in self.occupation.items():
            f = self.basis.to_grid(C[m][:, :n].T, m)
            for i in range(n):
                out.append((f[i], m))
                if m > 0:
                    out.append((f[i], -m))
        return out

    def hartree_multipoles(self, occ: list[tuple[np.ndarray, int]]) -> np.ndarray:
        """V_k (2L+1, N) of the Hartree potential of the density of ``occ`` (2 electrons per spatial orbital)."""
        rho = np.zeros((2 * self.sp.L + 1, self.sp.N))
        for f, m in occ:
            r, mu = self.sp.pair_density(f, m, f, m)
            rho += 2.0 * np.real(r)
        return np.real(self.sp.potentials_of(rho))

    def exchange_matrix(self, m: int, occ: list[tuple[np.ndarray, int]]) -> np.ndarray:
        """<a|K|b> on the basis of m: K chi = sum_j phi_j W[phi_j^* chi] over the spatial orbitals j of ``occ``."""
        sp, B = self.sp, self.basis
        L = sp.L
        K = np.zeros((B.dim[m],) * 2)
        for fj, mj in occ:
            mu = m - mj
            G1 = _gaunt_cube(L, mu, -mj, m)                              # [k, l1, l]: rho_k of phi_j^* chi
            G2 = _gaunt_cube(L, m, mu, mj)[: L + 1, :, : L + 1]          # [l'', k, l]: W phi_j
            sgn = (-1.0) ** (mj % 2)
            for lb, ob, nb in B.blocks[m]:
                rho = sgn * np.einsum("kl,lr,rn->nkr", G1[:, : L + 1, lb], fj, B.U[lb])
                V = np.real(sp.potentials_of(rho))                        # (nb, 2L+1, N)
                X = np.einsum("pkl,nkr,lr->npr", G2, V, fj)              # (nb, L+1, N)
                for la, oa, na in B.blocks[m]:
                    K[oa: oa + na, ob: ob + nb] += B.U[la].T @ X[:, la, :].T
        return np.asarray(0.5 * (K + K.T))

    def fock(self, C: dict[int, np.ndarray]) -> tuple[dict[int, np.ndarray], float]:
        """The Fock matrices of every m block (the core-projected basis) and the total energy of the occupied orbitals
        of C (the frozen core's energy and the nuclear repulsion included)."""
        occ = self.occupied_orbitals(C)
        VJ = self.hartree_multipoles(occ)
        F, E = {}, self.E_nn + self.E_core
        for m in self.basis.m_values:
            J = self.basis.local_matrix(VJ, m)
            K = self.exchange_matrix(m, occ)
            F[m] = self.h[m] + J - K
            n = self.occupation.get(m, 0)
            if n:
                w = 2.0 if m == 0 else 4.0                               # electrons per orbital of the block (mirror)
                Co = C[m][:, :n]
                E += 0.5 * w * float(np.sum(Co * ((self.h[m] + F[m]) @ Co)))
        return F, E

    def _diagonalize(self, F: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
        Q = self.Qb[m]
        Fq = Q.T @ F @ Q
        e, v = eigh(0.5 * (Fq + Fq.T))
        return e, Q @ v

    def core_guess(self) -> dict[int, np.ndarray]:
        """The eigenvectors of the one-body Hamiltonian (with the frozen core's potentials) per m block."""
        return {m: self._diagonalize(self.h[m], m)[1] for m in self.basis.m_values}

    def scf(self, guess: Optional[dict[int, np.ndarray]] = None, *, tol: float = 1e-10, comm_tol: float = 1e-8,
            max_iter: int = 100, diis: int = 8, verbose: bool = False) -> "SingleCentreHF":
        """Self-consistent field by DIIS on the commutators F D - D F of all blocks."""
        B = self.basis
        core = self.core_guess()
        C = {}
        for m in B.m_values:
            if guess is not None and m in guess:
                g = self.Qb[m] @ (self.Qb[m].T @ np.asarray(guess[m], float))     # within the core's complement
                q, _ = np.linalg.qr(g)
                C[m] = q
            else:
                C[m] = core[m]
        Fs: list[dict[int, np.ndarray]] = []
        Rs: list[np.ndarray] = []
        e_old = np.inf
        for it in range(int(max_iter)):
            F, E = self.fock(C)
            self.history.append(E)
            res = []
            for m in B.m_values:
                n = self.occupation.get(m, 0)
                Q = self.Qb[m]
                F[m] = Q @ (Q.T @ F[m] @ Q) @ Q.T                       # the Fock operator within the core's complement
                D = C[m][:, :n] @ C[m][:, :n].T
                res.append((F[m] @ D - D @ F[m]).ravel())
            R = np.concatenate(res)
            rn = float(np.max(np.abs(R))) if R.size else 0.0
            if verbose:
                print(it, E, rn, flush=True)
            if abs(E - e_old) < tol and rn < comm_tol:
                break
            e_old = E
            Fs.append(F)
            Rs.append(R)
            Fs, Rs = Fs[-int(diis):], Rs[-int(diis):]
            if len(Fs) > 1:
                k = len(Fs)
                Bm = -np.ones((k + 1, k + 1))
                Bm[k, k] = 0.0
                for i in range(k):
                    for j in range(k):
                        Bm[i, j] = float(Rs[i] @ Rs[j])
                rhs = np.zeros(k + 1)
                rhs[k] = -1.0
                try:
                    c = np.linalg.solve(Bm, rhs)[:k]
                except np.linalg.LinAlgError:
                    c = np.zeros(k)
                    c[-1] = 1.0
                Fx = {m: sum(c[i] * Fs[i][m] for i in range(k)) for m in B.m_values}
            else:
                Fx = F
            for m in B.m_values:
                C[m] = self._diagonalize(Fx[m], m)[1]
        F, E = self.fock(C)
        self.C, self.eps = {}, {}
        for m in B.m_values:
            self.eps[m], self.C[m] = self._diagonalize(F[m], m)
        self.F = F
        self.energy = self.fock(self.C)[1]
        return self

    def orbital(self, m: int, i: int) -> np.ndarray:
        """The canonical orbital i of block m on the grid."""
        return self.basis.to_grid(self.C[int(m)][:, int(i)], int(m))


# ------------------------------------------------------------------------------------------------- PySCF
def _ring_points(r: np.ndarray, x: np.ndarray, n_phi: int) -> np.ndarray:
    """Cartesian points (r_i, theta_j = arccos x_j, phi_k) in the order (i, j, k)."""
    st = np.sqrt(1.0 - x**2)
    ph = 2 * math.pi * np.arange(n_phi) / n_phi
    R, X, P = np.meshgrid(r, x, ph, indexing="ij")
    S = np.sqrt(1.0 - X**2)
    del st
    return np.stack([(R * S * np.cos(P)).ravel(), (R * S * np.sin(P)).ravel(), (R * X).ravel()], axis=1)


def orbital_m_content(mol: Any, mo_coeff: np.ndarray, *, radii: Sequence[float] = (0.7, 1.5, 2.5), n_phi: int = 8) -> np.ndarray:
    """The weights of |m| = 0, 1, 2, 3 in each column of ``mo_coeff`` (PySCF orbitals of a molecule on the z axis), from
    the Fourier series in phi of the orbital on rings at a few radii and polar angles."""
    from pyscf.dft import numint
    x = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
    pts = _ring_points(np.asarray(radii, float), x, int(n_phi))
    vals = (numint.eval_ao(mol, pts) @ np.asarray(mo_coeff)).reshape(len(radii), x.size, int(n_phi), -1)
    F = np.fft.fft(vals, axis=2) / n_phi
    p = np.abs(F) ** 2
    w = np.zeros((4, p.shape[-1]))
    for m in range(4):
        w[m] = p[:, :, m].sum(axis=(0, 1)) + (p[:, :, -m].sum(axis=(0, 1)) if m else 0.0)
    return w / np.maximum(w.sum(axis=0), 1e-300)


def project_pyscf_orbitals(mol: Any, mo_coeff: np.ndarray, mo_indices: Sequence[int], space: PartialWaveSpace,
                           m: int, *, n_theta: Optional[int] = None, n_phi: int = 8, L: Optional[int] = None) -> np.ndarray:
    """The partial waves (len, L+1, N) of the e^{i m phi} part of PySCF molecular orbitals (``mo_coeff`` columns
    ``mo_indices``) of a molecule on the z axis: f_m(r, theta) = (1/2pi) int psi e^{-i m phi} dphi (``n_phi`` points),
    u_l(r) = r <Y_lm|f_m e^{i m phi}> by Gauss-Legendre quadrature in cos(theta) (``n_theta`` nodes, default 2L + 8), and
    c_a = u(r_a) sqrt(W_a), up to l = ``L`` (default the space's).  For a sigma orbital and m = 0 this is the orbital;
    for one of a real pi pair and m = 1 a multiple of (pi_x + i pi_y)/sqrt2 (the guess of a self-consistent field,
    normalized there)."""
    from pyscf.dft import numint
    from scipy.special import gammaln, lpmv
    L = space.L if L is None else int(L)
    nt = int(n_theta) if n_theta else 2 * L + 8
    x, w = np.polynomial.legendre.leggauss(nt)
    r = space.r
    am = abs(int(m))
    ls = np.arange(am, L + 1)
    Ylm = np.array([math.sqrt((2 * l + 1) / (4 * math.pi)) * np.exp(0.5 * (gammaln(l - am + 1) - gammaln(l + am + 1)))
                    * lpmv(am, l, x) for l in ls])                   # (nl, nt): N_lm P_l^m (Condon-Shortley)
    C = np.asarray(mo_coeff)[:, list(mo_indices)]
    out = np.zeros((len(mo_indices), L + 1, space.N), complex)
    for i0 in range(0, space.N, 32):
        rr = r[i0: i0 + 32]
        vals = (numint.eval_ao(mol, _ring_points(rr, x, int(n_phi))) @ C).reshape(rr.size, nt, int(n_phi), -1)
        fm = (np.fft.fft(vals, axis=2) / n_phi)[:, :, int(m) % int(n_phi), :]      # coefficient of e^{i m phi}
        proj = 2 * math.pi * np.einsum("lt,t,rtj->jlr", Ylm, w, fm)
        out[:, ls, i0: i0 + 32] = proj * (rr * np.sqrt(space.grid.W[i0: i0 + 32]))[None, None, :]
    ph = np.exp(-1j * np.angle(out.reshape(len(mo_indices), -1)[np.arange(len(mo_indices)),
                                                                  np.argmax(np.abs(out.reshape(len(mo_indices), -1)), axis=1)]))
    return np.real(out * ph[:, None, None])


def linear_molecule(atoms: Sequence[tuple[str, float]], *, basis: str = "cc-pvtz", charge: int = 0) -> dict[str, Any]:
    """PySCF's restricted Hartree-Fock of atoms [(symbol, z_bohr), ...] on the axis: the molecule, the MO coefficients,
    the energies and |m| of the occupied orbitals (from :func:`orbital_m_content`), the nuclei as point charges, and
    the occupation per m block (one m = 1 orbital per pi pair)."""
    from pyscf import gto, scf
    from pyscf.data.elements import charge as nuclear_charge
    geom = "; ".join(f"{s} 0 0 {float(z):.12f}" for s, z in atoms)
    mol = gto.M(atom=geom, basis=basis, unit="Bohr", charge=int(charge), verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    nocc = mol.nelectron // 2
    wm = orbital_m_content(mol, mf.mo_coeff[:, :nocc])
    mabs = [int(np.argmax(wm[:, i])) for i in range(nocc)]
    occupation: dict[int, int] = {}
    for mm in mabs:
        occupation[mm] = occupation.get(mm, 0) + 1
    for mm in list(occupation):
        if mm > 0:
            if occupation[mm] % 2:
                raise ValueError(f"an odd number of |m| = {mm} orbitals: {mabs}")
            occupation[mm] //= 2
    nuclei = [(float(z), float(nuclear_charge(s))) for s, z in atoms]
    return {"mol": mol, "mf": mf, "mo_coeff": mf.mo_coeff, "mo_energy": np.asarray(mf.mo_energy[:nocc]), "m": mabs,
            "m_content": wm, "nuclei": nuclei, "occupation": occupation, "energy": float(mf.e_tot)}


def pyscf_setup(mol_data: dict[str, Any], basis: "SingleCentreBasis", *, n_core: int = 0, L_core: Optional[int] = None) -> dict[str, Any]:
    """From :func:`linear_molecule`: the lowest ``n_core`` occupied orbitals (sigma) as a :class:`FrozenCore` projected
    at ``L_core`` (default 4L) with PySCF's core energy (the electronic energy of the core density alone), the
    valence occupation per m block and the valence orbitals projected on ``basis`` (one per pi pair) as the guess."""
    sp = basis.sp
    mabs = mol_data["m"]
    if any(mabs[i] != 0 for i in range(int(n_core))):
        raise ValueError("the frozen core must consist of sigma orbitals")
    core = None
    if n_core:
        Lc = 4 * sp.L if L_core is None else int(L_core)
        fc = project_pyscf_orbitals(mol_data["mol"], mol_data["mo_coeff"], list(range(int(n_core))), sp, 0, L=Lc)
        mf = mol_data["mf"]
        Cc = mol_data["mo_coeff"][:, : int(n_core)]
        dm = 2.0 * Cc @ Cc.T
        e_core = float(mf.energy_elec(dm=dm)[0])
        core = FrozenCore([(fc[i], 0) for i in range(int(n_core))], e_core, label=f"PySCF orbitals 1-{int(n_core)}")
    occupation = dict(mol_data["occupation"])
    occupation[0] = occupation.get(0, 0) - int(n_core)
    guess: dict[int, np.ndarray] = {}
    for m in sorted(set(mabs)):
        idx = [i for i, mm in enumerate(mabs) if mm == m and i >= int(n_core)]
        if m > 0:
            idx = idx[::2]
        if idx:
            f = project_pyscf_orbitals(mol_data["mol"], mol_data["mo_coeff"], idx, sp, m)
            guess[m] = basis.from_grid(f, m).T
    return {"core": core, "occupation": occupation, "guess": guess}


# ------------------------------------------------------------------------------------------------- channels
class MolecularChannels:
    """The channel model of the module docstring on a converged :class:`SingleCentreHF`.  ``holes``: the ionic channels
    as (m, i), the i-th occupied orbital of block |m| with magnetic number m (a pi hole is given as (1, i) and (-1, i));
    ``e_cut``: the energy cutoff of the virtual orbitals (hartree); ``coupling``: "full", "intra" or "none"; ``cap``:
    an absorber (r_abs, eta, power) or W(r) acting on the electron."""

    def __init__(self, hf: SingleCentreHF, holes: Sequence[tuple[int, int]], *, e_cut: Optional[float] = None,
                 coupling: str = "full", cap: Any = None) -> None:
        if coupling not in ("full", "intra", "none"):
            raise ValueError("coupling must be 'full', 'intra' or 'none'")
        self.hf, self.sp, self.B = hf, hf.sp, hf.basis
        self.coupling = coupling
        self.e_cut = None if e_cut is None else float(e_cut)            # the virtual orbitals' cutoff
        self.holes = [(int(m), int(i)) for m, i in holes]
        sp = self.sp
        # hole orbitals (grid) and energies; virtual orbitals of every hole's m
        self.phi_h = []
        self.eps_h = []
        self.virt: dict[int, np.ndarray] = {}
        self.eps_v: dict[int, np.ndarray] = {}
        for m, i in self.holes:
            am = abs(m)
            if i >= hf.occupation.get(am, 0):
                raise ValueError(f"hole {(m, i)} is not occupied")
            self.phi_h.append(self.B.to_grid(hf.C[am][:, i], am))      # the -m image has the same radial parts
            self.eps_h.append(float(hf.eps[am][i]))
        for m in sorted({m for m, _ in self.holes}):
            am = abs(m)
            n = hf.occupation.get(am, 0)
            e = hf.eps[am][n:]
            keep = np.arange(e.size) if e_cut is None else np.nonzero(e < float(e_cut))[0]
            self.eps_v[m] = e[keep]
            self.virt[m] = self.B.to_grid(hf.C[am][:, n + keep].T, am)  # (nv, L+1, N)
        self.blocks = []
        off = 1
        for h, (m, i) in enumerate(self.holes):
            nv = self.eps_v[m].size
            self.blocks.append((off, nv))
            off += nv
        self.dim = off
        self.W = _cap_values(sp.r, cap)
        self._build()

    # -- matrices
    def _project(self, X: np.ndarray, m: int) -> np.ndarray:
        """<a|X_b> for grid functions X (nb, L+1, N) on the virtuals of m: (nv, nb)."""
        V = self.virt[m]
        return np.asarray(np.einsum("aln,bln->ab", np.conj(V), X))

    def _build(self) -> None:
        sp = self.sp
        nh = len(self.holes)
        H = np.zeros((self.dim, self.dim), complex)
        Z = np.zeros((self.dim, self.dim), complex)
        ms = [m for m, _ in self.holes]
        # one-body and dipole blocks
        zh = np.zeros((nh, nh))
        for I in range(nh):
            for J in range(nh):
                if ms[I] == ms[J]:
                    zh[J, I] = float(np.real(sp.inner(self.phi_h[J], sp.apply_z(self.phi_h[I], ms[I]))))
        self.z_holes = zh
        for I, (oI, nI) in enumerate(self.blocks):
            mI = ms[I]
            H[oI: oI + nI, oI: oI + nI] += np.diag(self.eps_v[mI] - self.eps_h[I])
            Va = self.virt[mI]
            zV = sp.apply_z(Va, mI)
            zab = self._project(zV, mI)
            Z[oI: oI + nI, oI: oI + nI] += zab
            Z[oI: oI + nI, 0] = math.sqrt(2.0) * self._project(sp.apply_z(self.phi_h[I], mI)[None], mI)[:, 0]
            Z[0, oI: oI + nI] = np.conj(Z[oI: oI + nI, 0])
            for J, (oJ, nJ) in enumerate(self.blocks):
                if ms[J] == mI and zh[J, I] != 0.0:
                    Z[oI: oI + nI, oJ: oJ + nJ] -= zh[J, I] * np.eye(nI)
            if self.W is not None:
                H[oI: oI + nI, oI: oI + nI] += -1j * self._project(self.W * Va, mI)
        # Coulomb coupling: 2 (aI|Jb) - (ab|JI)
        if self.coupling != "none":
            for J, (oJ, nJ) in enumerate(self.blocks):
                mJ = ms[J]
                Vb = self.virt[mJ]
                rho = np.array([sp.pair_density(self.phi_h[J], mJ, Vb[b], mJ)[0] for b in range(nJ)])   # mu = 0
                WJb = sp.potentials_of(rho)                                                            # (nJ, 2L+1, N)
                for I, (oI, nI) in enumerate(self.blocks):
                    if self.coupling == "intra" and I != J:
                        continue
                    mI = ms[I]
                    X = np.array([sp.apply_pair(WJb[b], 0, self.phi_h[I], mI) for b in range(nJ)])      # m_I
                    H[oI: oI + nI, oJ: oJ + nJ] += 2.0 * self._project(X, mI)
                    WJI, mu = sp.pair_potential(self.phi_h[J], mJ, self.phi_h[I], mI)                 # mu = mI - mJ
                    Y = np.array([sp.apply_pair(WJI, mu, Vb[b], mJ) for b in range(nJ)])              # m_I
                    H[oI: oI + nI, oJ: oJ + nJ] -= self._project(Y, mI)
        self.H0, self.Z = H, Z
        self.hermitian = self.W is None

    # -- dynamics and response
    def ground_state(self) -> np.ndarray:
        y = np.zeros(self.dim, complex)
        y[0] = 1.0
        return y

    def run(self, pulse: Any, t: Sequence[float], *, tol: float = 1e-11, m_max: int = 40) -> dict[str, Any]:
        """Propagate from Phi_0 over the step grid ``t`` (CFM4, Lanczos exponentials of the dense matrices); records the
        dipole <Psi|Z|Psi>, the norm and the hole populations."""
        from ..numerics.propagators import FieldHamiltonian, magnus_step
        Ef0 = pulse.field if hasattr(pulse, "field") else pulse

        def Et(x: float) -> float:
            return float(np.asarray(Ef0(np.array([x])), float).ravel()[0])
        H0, Z = self.H0, self.Z
        Hf = FieldHamiltonian(H0=lambda x: H0 @ x, couplings=(lambda x: Z @ x,), fields=(Et,), hermitian=self.hermitian)
        tt = np.asarray(t, float)
        y = self.ground_state()
        dip, nrm, pops = [], [], []

        def obs(yy: np.ndarray) -> None:
            dip.append(float(np.real(np.vdot(yy, Z @ yy))))
            nrm.append(float(np.real(np.vdot(yy, yy))))
            pops.append([float(np.real(np.vdot(yy[o: o + n], yy[o: o + n]))) for o, n in self.blocks])
        obs(y)
        for k in range(tt.size - 1):
            y, _, _ = magnus_step(Hf, y, float(tt[k]), float(tt[k + 1] - tt[k]), "cfm4", tol=tol, m_max=m_max)
            obs(y)
        return {"t": tt, "dipole": np.array(dip), "norm": np.array(nrm), "hole_populations": np.array(pops), "state": y}

    def polarizability(self, omegas: Sequence[float]) -> np.ndarray:
        """alpha(omega) = d^T (H0 - omega)^-1 d + conj(d^T (H0 + omega)^-1 d), d = Z|Phi_0> (c-product with an
        absorber), from the eigenvectors of the dense H0 on the singles (with an absorber, their inverse, so that a
        degenerate eigenvalue, such as the channels m and -m, is exact)."""
        A = self.H0[1:, 1:]
        d = self.Z[1:, 0]
        w = np.asarray(omegas, float)
        if self.hermitian:
            e, U = eigh(A)
            c = U.T.conj() @ d
            return np.array([np.sum(np.abs(c) ** 2 / (e - x)) + np.sum(np.abs(c) ** 2 / (e + x)) for x in w])
        from .tdcis import _spectral_weights
        e, _, _, p = _spectral_weights(A, d.astype(complex))      # V^-1 d: exact within degenerate channels (m, -m)
        return np.array([np.sum(p / (e - x)) + np.conj(np.sum(p / (e + x))) for x in w])

    def cross_section(self, omegas: Sequence[float]) -> np.ndarray:
        """sigma(omega) = 4 pi alpha_fs omega Im alpha(omega) (megabarn), with the absorber."""
        from .tdcis import AU_MEGABARN
        w = np.asarray(omegas, float)
        a = self.polarizability(list(w))
        return np.asarray(4 * math.pi / 137.035999084 * w * np.imag(a) * AU_MEGABARN)

    def koopmans(self) -> dict[str, float]:
        """The ionization energies -eps_I of the channels (hartree)."""
        return {f"m{m:+d}_{i}": -e for (m, i), e in zip(self.holes, self.eps_h)}


def space_without_nucleus(grid: FEDVRGrid, L: int) -> PartialWaveSpace:
    """The partial-wave machinery of :class:`~ultrafastq.manybody.tdcasscf.PartialWaveSpace` on ``grid`` without a
    nucleus (the molecule's attraction enters through :func:`axial_nuclear_multipoles`)."""
    return PartialWaveSpace(_BareNucleus(0.0, grid), L)
