# SPDX-License-Identifier: MIT
"""TDCIS in a field of any polarization.

:class:`~ultrafastq.manybody.tdcis.TDCIS` conserves the particle's m (a field along z).  Here the particle of every hole
carries all partial waves (l, m), |m| <= l <= ``l_max``, and the field E(t) = (E_x, E_y, E_z) couples them through

    E . r = r [E_z cos theta + (E_x - i E_y)/2 sin theta e^{i phi} + (E_x + i E_y)/2 sin theta e^{-i phi}],

with the angular matrices of :func:`~ultrafastq.tdse3d.polarized.angular_matrices` (Condon-Shortley; l -> l +- 1,
m -> m and m +- 1).  The equations are those of the module docstring of :mod:`~ultrafastq.manybody.tdcis` with z -> E . r
and without the Coulomb coupling of particle and hole (``coupling="none"``: the particle moves in the Fock operator of the
neutral atom, which is rotationally invariant, and the ion's dipole couples the holes).  With ``ion_potential="monopole"``
the particle of hole I also feels -J_0[|phi_I|^2], the spherical average of the hole's Coulomb potential (the direct
intrachannel term's monopole), which gives it the ion's -1/r tail that the neutral's short-range Fock operator lacks:

    i d alpha_0/dt = f_0 sum_I <phi_I|E.r|chi_I>,
    i d chi_I/dt = P[(F - eps_I) chi_I + f_0 alpha_0 E.r phi_I + E.r chi_I] - sum_J <phi_J|E.r|phi_I> chi_J,

singlet holes (n l m) with f_0 = sqrt(2), or spin-orbital holes |n l j m_j> (``spin="spin_orbital"``, the fine-structure
``splitting`` of the ion) with f_0 = 1 and a particle of either spin (the dipole conserves spin; the ion's dipole
<J|E.r|I> sums over the spin components of the two holes).  The particle's basis is the virtual eigenbasis of each F_l of
:class:`~ultrafastq.manybody.tdcis.TDCIS` (``e_cut``, the CAP); the propagator is CFM4 with Lanczos exponentials.

**Observables.**  The dipole vector <Psi|R|Psi>, the norm, and the density matrix of the ion and the photoelectron's
spin, rho[(I, s), (J, s')] = sum_{l m a} c_{J s' l m a}^* c_{I s l m a} over the particle's states of positive energy
(the ionized part, traced over the electron's orbital motion), from which :func:`ion_spin_entanglement` gives the
negativity of the ion-spin cut and the largest CHSH value of its two-qubit reductions (Horodecki's criterion).

**Checks** (tests and the record ``vector_tdcis``): a field along z reproduces the m-conserving TDCIS (the same
basis and propagator); a field along x gives the z run rotated; the two helicities of a circular field are mirror images;
for a one-electron reference (one spin-orbital hole) a circular field reproduces the 3D TDSE in all (l, m)
(:class:`~ultrafastq.tdse3d.polarized.PolarizedAtom`) to its time-step error.

**Not included:** the Coulomb coupling of particle and hole (``"intra"``, ``"full"``) in such fields beyond the monopole of
the hole, which needs the multipoles of m-mixed pair densities; the linear-polarization TDCIS has it."""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence, cast

import numpy as np

from ..numerics.propagators import FieldHamiltonian, magnus_step

__all__ = ["VectorTDCIS", "ion_spin_entanglement"]


class _VectorHamiltonian(FieldHamiltonian):
    engine: Any = None

    def combination(self, w0: float, wf: Sequence[float]) -> Callable[[np.ndarray], np.ndarray]:
        eng = self.engine
        w = [complex(x) for x in wf] + [0.0] * (3 - len(wf))

        def mv(x: np.ndarray) -> np.ndarray:
            self.calls["matvec"] += 1
            return np.asarray(eng.apply(np.asarray(x, complex), float(w0), w[:3]))
        return mv


def _idx(l: int, m: int) -> int:
    return l * l + l + m


class VectorTDCIS:
    """TDCIS without particle-hole Coulomb coupling in a field of any polarization (module docstring).  ``reference``,
    ``holes`` / ``hole_states``, ``l_max``, ``spin``, ``splitting``, ``e_cut`` and ``cap`` as for
    :class:`~ultrafastq.manybody.tdcis.TDCIS` (all m of a subshell, no mirror)."""

    def __init__(self, reference: Any, holes: Optional[Sequence[tuple[int, int]]] = None, *,
                 hole_states: Optional[Sequence[tuple[float, ...]]] = None, l_max: int = 3, spin: str = "singlet",
                 splitting: Optional[dict[Any, float]] = None, e_cut: Optional[float] = None, cap: Any = None,
                 ion_potential: str = "none") -> None:
        from ..tdse3d.polarized import angular_matrices
        from .tdcis import TDCIS
        base = TDCIS(reference, holes, hole_states=hole_states, l_max=l_max, coupling="none", spin=spin,
                     splitting=splitting, e_cut=e_cut, cap=cap, mirror=False)
        self.base, self.spin, self.l_max = base, spin, int(l_max)
        self.e_cut = base.e_cut                                           # the particle basis's cutoff
        self.U, self.eps, self.r, self.W = base.U, base.eps, np.asarray(base.r, float), base.W
        self.holes = list(base.holes)
        self.f0 = base.f0
        self.sigmas = [0.0] if spin == "singlet" else [0.5, -0.5]
        nh = len(self.holes)
        L = max(self.l_max, max(h.l for h in self.holes))
        ang = angular_matrices(L)
        Az = np.asarray(ang["z"].toarray(), complex)
        Ap = np.asarray(ang["p"].toarray(), complex)
        Am = np.asarray(ang["m"].toarray(), complex)
        self.A = {"x": 0.5 * (Ap + Am), "y": (Ap - Am) / 2j, "z": Az}       # <Y_l'm'| n_q |Y_lm>
        # channels ordered (l, m, sigma, hole): the holes of one (l, m, sigma) are contiguous, one l a contiguous block
        self.channels: list[tuple[int, int, float, int]] = []
        off = [1]
        for l in range(self.l_max + 1):
            for m in range(-l, l + 1):
                for s in self.sigmas:
                    for I in range(nh):
                        self.channels.append((l, m, s, I))
                        off.append(off[-1] + self.U[l].shape[1])
        self.offsets = np.array(off)
        self.dim = int(off[-1])
        self.ch_index = {c: i for i, c in enumerate(self.channels)}
        self.lblocks: dict[int, tuple[int, int, int, int]] = {}
        for l in range(self.l_max + 1):
            rows = [i for i, c in enumerate(self.channels) if c[0] == l]
            self.lblocks[l] = (rows[0], rows[-1] + 1, int(self.offsets[rows[0]]), int(self.offsets[rows[-1] + 1]))
        self.diag = np.zeros(self.dim)
        for i, (l, m, s, I) in enumerate(self.channels):
            self.diag[self.offsets[i]:self.offsets[i + 1]] = self.eps[l] - self.holes[I].energy
        # the particle's dipole pairs (target channel, source channel) with the three angular coefficients
        t_, s_, cx, cy, cz = [], [], [], [], []
        for i, (l, m, s, I) in enumerate(self.channels):
            for lp in (l - 1, l + 1):
                if lp < 0 or lp > self.l_max:
                    continue
                for mp in (m - 1, m, m + 1):
                    if abs(mp) > lp:
                        continue
                    j = self.ch_index[(lp, mp, s, I)]
                    a = [self.A[q][_idx(lp, mp), _idx(l, m)] for q in ("x", "y", "z")]
                    if any(abs(v) > 0 for v in a):
                        t_.append(j)
                        s_.append(i)
                        cx.append(a[0])
                        cy.append(a[1])
                        cz.append(a[2])
        self._pt, self._ps = np.array(t_, int), np.array(s_, int)
        self._pc = np.array([cx, cy, cz], complex)                         # (3, n_pairs)
        # the hole components and the sources f0 w_{I,s} <Y_lm|n_q|Y_{l_I m_I^s}> U_l^T (r R_I)
        P = {I: np.asarray(base.occ_vec[(h.n, h.l)], float) for I, h in enumerate(self.holes)}
        self.S = np.zeros((3, self.dim), complex)
        for i, (l, m, s, I) in enumerate(self.channels):
            h = self.holes[I]
            comp = [c for c in h.components if (spin == "singlet" or c[0] == s)]
            if not comp:
                continue
            _, mI, w = comp[0]
            if w == 0.0 or abs(mI) > h.l:
                continue
            rad = self.U[l].T @ (self.r * P[I])
            for k, q in enumerate(("x", "y", "z")):
                a = self.A[q][_idx(l, m), _idx(h.l, mI)]
                if a != 0:
                    self.S[k, self.offsets[i]:self.offsets[i + 1]] = self.f0 * w * a * rad
        # the ion's dipoles D_q[J, I] = <phi_J| r n_q |phi_I> (spin-summed over the holes' components)
        self.D = np.zeros((3, nh, nh), complex)
        for I, hI in enumerate(self.holes):
            for J, hJ in enumerate(self.holes):
                if abs(hI.l - hJ.l) != 1:
                    continue
                rad = float(np.sum(P[J] * self.r * P[I]))
                for (sJ, mJ, wJ) in hJ.components:
                    for (sI, mI, wI) in hI.components:
                        if sJ != sI or wJ == 0 or wI == 0 or abs(mJ) > hJ.l or abs(mI) > hI.l:
                            continue
                        for k, q in enumerate(("x", "y", "z")):
                            self.D[k, J, I] += wJ * wI * rad * self.A[q][_idx(hJ.l, mJ), _idx(hI.l, mI)]
        # the ion's monopole: the particle of hole I in F - J0[|phi_I|^2]
        if ion_potential not in ("none", "monopole"):
            raise ValueError("ion_potential must be 'none' or 'monopole'")
        self.ion_potential = ion_potential
        self.Vion: Optional[np.ndarray] = None
        if ion_potential == "monopole":
            rr = self.r
            Vh = np.zeros((nh, rr.size))
            for I in range(nh):
                rho_i = P[I] ** 2                                          # the hole's radial charge on the DVR points
                Vh[I] = rho_i @ (1.0 / np.maximum(rr[:, None], rr[None, :]))  # sum_i rho_i / max(r_i, r)
            self.Vion = -Vh                                                # the hole's charge removed: -1/r at large r
            self._ch_hole = np.array([c[3] for c in self.channels], int)
        self.hermitian = self.W is None
        self.H = _VectorHamiltonian(H0=lambda x: self.apply(x, 1.0, (0.0, 0.0, 0.0)),
                                    couplings=tuple(self._component_operator(k) for k in range(3)), fields=(),
                                    hermitian=self.hermitian)
        self.H.engine = self

    def _component_operator(self, k: int) -> Callable[[np.ndarray], np.ndarray]:
        w = tuple(1.0 if j == k else 0.0 for j in range(3))
        return lambda x: self.apply(x, 0.0, w)

    # --------------------------------------------------------------------------------------------- the operator
    def apply(self, y: np.ndarray, w0: float, wq: Sequence[complex]) -> np.ndarray:
        """w0 H_0 y + sum_q wq[q] R_q y (q = x, y, z): the CIS matrix of the field-free Hamiltonian and of the dipole."""
        y = np.asarray(y, complex)
        out = np.zeros_like(y)
        if w0 != 0.0:
            out[1:] += w0 * self.diag[1:] * y[1:]
        wq = [complex(x) for x in wq]
        field = any(x != 0 for x in wq)
        if field:
            Sq = sum(x * self.S[k] for k, x in enumerate(wq) if x != 0)
            out[1:] += Sq[1:] * y[0]
            out[0] += np.vdot(Sq[1:], y[1:])                                # H[0, a] = conj(H[a, 0]) (real fields)
            Dq = sum(x * self.D[k] for k, x in enumerate(wq) if x != 0)
            nh = len(self.holes)
            for l, (r0, r1, s0, s1) in self.lblocks.items():
                nv = self.U[l].shape[1]
                Y = y[s0:s1].reshape(-1, nh, nv)                               # (m, sigma) groups x holes x basis
                out[s0:s1] -= np.einsum("JI,gJn->gIn", Dq, Y).reshape(-1)
        if not (field or (w0 != 0.0 and (self.W is not None or self.Vion is not None))):
            return out
        X = np.empty((len(self.channels), self.r.size), complex)
        for l, (r0, r1, s0, s1) in self.lblocks.items():
            X[r0:r1] = y[s0:s1].reshape(r1 - r0, -1) @ self.U[l].T
        G = np.zeros_like(X)
        if w0 != 0.0 and self.W is not None:
            G += (-1j * w0) * self.W[None, :] * X
        if w0 != 0.0 and self.Vion is not None:
            G += w0 * self.Vion[self._ch_hole] * X
        if field:
            c = sum(x * self._pc[k] for k, x in enumerate(wq) if x != 0)
            np.add.at(G, self._pt, c[:, None] * self.r[None, :] * X[self._ps])
        for l, (r0, r1, s0, s1) in self.lblocks.items():
            out[s0:s1] += (G[r0:r1] @ self.U[l]).reshape(-1)
        return out

    # --------------------------------------------------------------------------------------------- states
    def ground_state(self) -> np.ndarray:
        y = np.zeros(self.dim, complex)
        y[0] = 1.0
        return y

    def dipole_vector(self, y: np.ndarray) -> np.ndarray:
        """<Psi|R|Psi> (x, y, z); the Hartree-Fock dipole of an atom is zero."""
        return np.array([float(np.real(np.vdot(y, self.apply(y, 0.0, tuple(1.0 if j == k else 0.0 for j in range(3))))))
                         for k in range(3)])

    def ion_spin_density_matrix(self, y: np.ndarray, *, positive_energy: bool = True) -> dict[str, Any]:
        """rho[(I, s), (J, s')] = sum_{l m a} c*_{J s' l m a} c_{I s l m a} over the particle's states (of positive
        energy with ``positive_energy``), the labels of the (hole, spin) pairs, and its trace."""
        nh, ns = len(self.holes), len(self.sigmas)
        rho = np.zeros((nh * ns, nh * ns), complex)
        for l, (r0, r1, s0, s1) in self.lblocks.items():
            nv = self.U[l].shape[1]
            Y = y[s0:s1].reshape(2 * l + 1, ns, nh, nv)                       # m, sigma, hole, basis
            if positive_energy and self.Vion is None:
                Y = Y[..., self.eps[l] > 0]
            elif positive_energy:                                              # the particle's own eigenstates, per hole
                Yp = np.zeros_like(Y)
                for I in range(nh):
                    E, V = self._particle_eigen(l, I)
                    Vp = V[:, E > 0]
                    Yp[:, :, I, :] = (Y[:, :, I, :] @ Vp) @ Vp.T
                Y = Yp
            Z = Y.transpose(0, 3, 1, 2).reshape(-1, ns * nh)                   # rows: (m, a); columns: (sigma, hole)
            rho += Z.T @ Z.conj()
        # reorder the index (sigma, hole) -> (hole, sigma)
        perm = [s * nh + I for I in range(nh) for s in range(ns)]
        rho = rho[np.ix_(perm, perm)]
        labels = [(self.holes[I].label, self.sigmas[s]) for I in range(nh) for s in range(ns)]
        return {"rho": rho, "labels": labels, "trace": float(np.real(np.trace(rho)))}

    def _particle_eigen(self, l: int, I: int) -> tuple[np.ndarray, np.ndarray]:
        """Eigenpairs of the particle's field-free Hamiltonian of hole I in wave l (the virtual basis): diag(eps_l) with
        the hole's monopole, cached per (l, hole subshell)."""
        h = self.holes[I]
        key = (l, h.n, h.l)
        cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = self.__dict__.setdefault("_eig_cache", {})
        if key not in cache:
            U = self.U[l]
            Vion = cast(np.ndarray, self.Vion)
            Hl = np.diag(self.eps[l]) + U.T @ (Vion[I][:, None] * U)
            ev, vec = np.linalg.eigh(0.5 * (Hl + Hl.T))
            cache[key] = (np.asarray(ev), np.asarray(vec))
        return cache[key]

    # --------------------------------------------------------------------------------------------- propagation
    def run(self, pulse: Any, t: Sequence[float], *, scheme: str = "cfm4", tol: float = 1e-11, m_max: int = 40,
            observe_every: int = 1, field: Optional[Callable[[float], Sequence[float]]] = None) -> dict[str, Any]:
        """Propagate the ground state over the time grid ``t`` in the field ``pulse.field_vector(t)`` (or ``field``(t)
        -> (E_x, E_y, E_z)); records t, the dipole vector and the norm every ``observe_every`` steps."""
        fv = field if field is not None else (lambda x: np.asarray(pulse.field_vector(np.array([x])))[0])
        H = self.H
        H.fields = tuple(_field_component(fv, k) for k in range(3))
        tt = np.asarray(t, float)
        y = self.ground_state()
        obs_t, dip, nrm = [], [], []
        err = 0.0
        for k in range(tt.size):
            if k % int(observe_every) == 0:
                obs_t.append(float(tt[k]))
                dip.append(self.dipole_vector(y))
                nrm.append(float(np.real(np.vdot(y, y))))
            if k == tt.size - 1:
                break
            y, e, _ = magnus_step(H, y, float(tt[k]), float(tt[k + 1] - tt[k]), scheme, tol=tol, m_max=m_max)
            err += e
        return {"t": np.array(obs_t), "dipole": np.array(dip), "norm": np.array(nrm), "state": y, "krylov_error": err}


def _field_component(fv: Callable[[float], Any], k: int) -> Callable[[float], float]:
    return lambda x: float(fv(x)[k])


def ion_spin_entanglement(rho: np.ndarray, n_holes: int, n_spin: int = 2) -> dict[str, Any]:
    """Entanglement of the ion-photoelectron-spin density matrix (index (hole, spin), normalized here): the negativity
    of the partial transpose over the spin, and the largest CHSH value of the normalized two-qubit reductions onto any
    two holes (Horodecki, Horodecki and Horodecki, Phys. Lett. A 200, 340 (1995): S = 2 sqrt(t1 + t2), t the two largest
    eigenvalues of T^T T with T_ij = Tr rho sigma_i x sigma_j)."""
    rho = np.asarray(rho, complex)
    tr = float(np.real(np.trace(rho)))
    if tr <= 0:
        return {"negativity": 0.0, "chsh_max": 0.0, "pair": None}
    rho = rho / tr
    nh, ns = int(n_holes), int(n_spin)
    R = rho.reshape(nh, ns, nh, ns)
    pt = R.transpose(0, 3, 2, 1).reshape(nh * ns, nh * ns)                  # transpose over the spin
    ev = np.linalg.eigvalsh(0.5 * (pt + pt.conj().T))
    neg = float(np.sum(np.abs(ev[ev < 0])))
    pauli = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]
    best, pair = 0.0, None
    if ns == 2:
        for a in range(nh):
            for b in range(a + 1, nh):
                sub = R[np.ix_([a, b], range(ns), [a, b], range(ns))].reshape(4, 4)
                w = float(np.real(np.trace(sub)))
                if w <= 1e-14:
                    continue
                sub = sub / w
                T = np.array([[float(np.real(np.trace(sub @ np.kron(p1, p2)))) for p2 in pauli] for p1 in pauli])
                t = np.sort(np.linalg.eigvalsh(T.T @ T))[::-1]
                S = 2.0 * math.sqrt(max(t[0] + t[1], 0.0))
                if S > best:
                    best, pair = S, (a, b, w)
    return {"negativity": neg, "chsh_max": best, "pair": pair}
