# SPDX-License-Identifier: MIT
"""Time-dependent complete-active-space self-consistent field (TD-CASSCF) for an active electron pair over a frozen
closed-shell core, on the FE-DVR grid of the Hartree-Fock and TDCIS engines.

**Ansatz** (T. Sato and K. L. Ishikawa, Phys. Rev. A 88, 023402 (2013); for two electrons the MCTDHF of J. Zanghellini
et al., Laser Phys. 13, 1064 (2003) and J. Caillat et al., Phys. Rev. A 71, 012712 (2005)).  The two active electrons
form a spin singlet in the field of a frozen core,

    Psi(r1, r2) = sum_pq C_pq phi_p(r1) phi_q(r2) x (singlet spin),   C = C^T,   sum |C_pq|^2 = 1,

over n orthonormal active orbitals orthogonal to the core.  Orbital p has a fixed magnetic number m_p and partial waves
u_pl(r)/r Y_{l m_p}, |m_p| <= l <= L, on the radial FE-DVR basis (coefficients c_a = u(r_a) sqrt(W_a)); a field along z
conserves every m_p, and C_pq vanishes unless m_p + m_q = 0 (total M = 0; m = +-1 orbitals come in pairs, as the p-wave
correlation of a 1S state needs).  The one-body operator is h = T - Z/r + J_core - K_core + E(t) z - i W(r): the frozen
core's Fock operator (J_core of all core electrons, K_core the same-spin exchange of the closed shells), the field
(length gauge) and an optional absorber W = eta (r - r_abs)^p beyond r_abs.  The pair interaction enters through the
potentials W_qs(r) = int phi_q^*(r') phi_s(r') / |r - r'| d^3r' = sum_k V_k(r) Y_{k, m_s - m_q}, from the radial Poisson
solves of :class:`~ultrafastq.manybody.hartree_fock.RadialPoisson` (exact in the basis) and Gaunt coefficients, k <= 2L.

**Equations** in the gauge where the orbitals carry the Hermitian one-body motion g = T - Z/r + J - K + E z,
i <phi_q|d phi_p/dt> = <phi_q|g|phi_p> (Dirac-Frenkel; Caillat et al. 2005, Sato and Ishikawa 2013):

    i dC/dt = V[C] - i (W_act C + C W_act^T),          V[C]_pq = sum_rs (pr|qs) C_rs,   W_act = <phi_p|W|phi_q>,
    i d phi_r/dt = (1 - P_core) g phi_r + Q [ -i W phi_r + sum_{s,q,p} (C^-1)_sr C_pq W_sq phi_p ],

Q = 1 - sum_p |phi_p><phi_p| - P_core, (pr|qs) = <phi_p|W_qs|phi_r>; C^-1 is regularized through the singular values, c
-> c/(c^2 + eps^2). A step is the fourth-order exponential time differencing Runge-Kutta scheme of Cox and Matthews (J.
Comput. Phys. 176, 430 (2002)): the linear part -i h0 exactly, through its phi-functions on the eigenvalues of the
core-projected h0 of every l (the orthogonality to the core exact), and the field, the mean field, the CI coupling and
the absorber in the four stages, on the eigenmodes of h0 that the step resolves (**Stability**). Exponential time
differencing keeps the cancellation between h0 and the mean field in the stiff directions of the graded grid better
than the integrating-factor (Lawson) scheme (``scheme="lawson4"``; ``"strang"``: the second-order splitting): helium's
CAS(2,5) in a two-cycle 400-nm pulse of 0.05 a.u. has the dipole to 5e-6 at dt = 0.05 with ETD4 and to 8e-5 with
Lawson's scheme (both on every mode of the grid, against ETD4 at dt = 0.0125). The orbitals are re-orthonormalized
after every step (Lowdin, with C transformed so that Psi is unchanged).

**Stability.**  Two conditions bound the step.  :meth:`TDCASSCF.propagate` enforces the first and stops a run that
breaks the second.

*The modes a step resolves.*  The graded grid has eigenmodes of h0 up to 1e7 hartree, so at every step some of them turn
by E dt near a multiple of 2 pi.  There the scheme's phi-functions vanish while the mean field of a weakly occupied
natural orbital, which carries C^-1, does not: the four stages alias the coupling of these modes, and the orbitals'
overlap grows exponentially at a rate that does not fall with the step.  Helium's CAS(2,9) (weakest natural occupation
7e-5) gained energy at about 3 per a.u. at every step from 0.05 to 0.006 a.u., and its run on every mode of the grid
ended with 6 % of the norm lost and an orthonormality defect of 3.5e-2 per step; the active space of three s orbitals
(1.3e-4) grows likewise; CAS(2,2) and CAS(2,5) (8e-3 and 2.6e-3) do not.  A step therefore keeps the orbitals in the
span of the eigenmodes with E dt <= ``theta_max`` (3 by default: below pi neither a mode nor a pair of modes is
resonant; the three s orbitals are stable over 100 a.u. up to 4 and grow from 4.5 on).  The coefficients of every scheme
vanish above it, :meth:`TDCASSCF.propagate` starts from the state's projection on these modes (the norm it removes is
reported: below 1e-7 at dt = 0.05 on helium), and the cutoff E_cut = theta_max / dt converges with the step: helium's
energy moves by 1.7e-6 hartree at dt = 0.05 and by 7e-8 at 0.025.  With the rule the field-free CAS(2,9) keeps its
energy to 6e-6, 2e-7 and 6e-9 hartree over 40 a.u. at dt = 0.05, 0.025 and 0.0125, and it runs through the pulse above
at dt = 0.05 with its dipole within 6e-4 of the run at 0.025.  Where the scheme on every mode is stable the cutoff costs
accuracy at a given step, at the same order in the step: the dipole of CAS(2,5) in that pulse is good to 2e-5 instead of
5e-6 at dt = 0.05 and to 7e-7 instead of 3e-7 at 0.025 (Lawson's scheme on the resolved modes: 1e-5 at 0.05), that of
CAS(2,2) in a 0.3 a.u. pulse to 1e-4 instead of 1e-5 at dt = 0.125.  ``theta_max=None`` keeps every mode of the grid.

*The rate of the weakest orbital.*  The stages are explicit in everything but h0: four Runge-Kutta stages follow an
oscillation up to a rate of 2.8 / dt, and the runs measured here are stable up to about half of that.  The mean field of
a weakly occupied natural orbital answers a change of the orbitals at a rate that grows with the ratio of the largest
and the smallest singular value of C; :meth:`TDCASSCF.step_bound` estimates the largest rate of the right-hand side by
the power method and returns ``dt_max`` = 1.5 / rate.  Helium's CAS(2,2) and CAS(2,5) have 6 per a.u. (a bound of 0.25
a.u.; in a 0.1 a.u. field CAS(2,2) leaves orthonormality by 3e-6 per step at dt = 0.1 and by 3e-2 at 0.5), the three s
orbitals and CAS(2,9) have 18 (0.08 a.u.: both are stable at dt = 0.05, and the three s orbitals grow slowly at 0.1).  A
step beyond the bound shows first in the orbitals' orthonormality, the scheme's local error: :meth:`TDCASSCF.propagate`
stops a run whose step leaves orthonormality by more than ``max_defect`` (1e-3; CAS(2,9): 4e-4 at dt = 0.05 and 1e-5 at
0.025 without a field) and names the bound.  A larger ``eps`` lowers the rate at the cost of the weakest orbitals'
motion.

**Norm.**  The norm sum |C|^2 decays only through the absorber: the CI coupling and the mean field conserve it, and

    d<Psi|Psi>/dt = -2 <Psi|W(r_1) + W(r_2)|Psi> = -2 [tr(C^+ W_act C) + tr(C^+ C W_act^T)] <= 0.

The scheme keeps this balance only to its order. Its local error in the orbitals' overlap, largest in the weakly
occupied natural orbitals (whose mean field carries C^-1) and present without field or absorber (in this gauge the
orbitals of the CAS ground state rotate among themselves; they are not a fixed point of the scheme), is turned into norm
by the Lowdin step, which keeps Psi, and with ETD4 it mostly raises the norm (the Runge-Kutta rule for C adds a smaller
loss): helium's CAS(2,5) gained 7e-5 at dt = 0.05 in a 400-nm pulse, more than the absorber took, and 1 - norm, the
ionization, came out negative. :meth:`TDCASSCF.propagate` therefore closes the balance after every step
(``norm_balance``): the norm the absorber removes over the step, dA, is the Runge-Kutta quadrature of the right-hand
side above at the four stages at which the scheme advances C (positive weights, a positive integrand: dA >= 0), and C is
scaled to the norm before the step minus dA. This projects the solution onto an invariant of the system augmented by
dA/dt (norm + A), moving it by the scheme's local error, which keeps the order (projection methods: Hairer, Lubich and
Wanner, Geometric Numerical Integration, IV.4): the norm never rises, 1 - norm is the absorbed norm A, and the
corrections, summed in the record ``norm_drift``, measure the step's error. Every step is also checked: a state that is
not finite, a norm that rises in one step by more than ``max_norm_rise`` (1 % by default) or orbitals that leave
orthonormality by more than ``max_defect`` (**Stability**) stop the run with a ``ValueError`` that names the step and
dt; the balance alone would hide such a run, whose norm stays below 1 while its orbitals degrade. A long run can be
checkpointed and resumed (``checkpoint``, ``restart``) to the last bit.

**Ground state.**  Imaginary time on the orbitals (exp(-tau h0) exactly, an Euler step of the projected mean field,
Lowdin orthonormalization with C transformed to keep Psi) alternating with the exact diagonalization of the CAS in the
current orbitals (the M = 0 singlet pairs), until the energy changes by less than ``tol``.  A static field F z can be
included (finite-field polarizabilities).  The iteration is explicit in the mean field: with a nearly empty active
orbital it is repeated with a shorter step, and a state that does not converge is an error, not a result
(:meth:`TDCASSCF.ground_state`).

**Cost.** A step evaluates the right-hand side four times (all three schemes). Each evaluation forms the n^2 pair
potentials W_qs (one batch of banded radial Poisson solves for the multipoles k <= 2L) and applies them to the orbitals
about n^3 times on the (L+1) x N grid, so the cost grows steeply with the number n of active orbitals, and with L and N.
Measured on one thread: helium's CAS(2,2) at L = 2 on 20 bohr (N = 296 radial points) takes about 12 ms per step,
CAS(2,5) at L = 3 on 40 bohr (N = 386) about 0.13 s. A 100 a.u. pulse at dt = 0.05 (2000 steps) therefore takes about 25
s and about 4 minutes.

**Limits and identities** (``benchmarks.records_engines_molecules_uq``).

* One active orbital: the orbital equation reduces to i d phi/dt = g phi + Q W_00 phi, the C equation to a phase, and
  the pair is time-dependent Hartree-Fock (:func:`tdhf_pair`, a separate implementation; the dipoles agree to the
  RK4 error of the splitting, the ground state is the Hartree-Fock atom).
* Frozen orbitals over the singles of the Hartree-Fock pair: the singles block of the generic two-electron Hamiltonian
  <pq|H|rs> = h_pr d_qs + d_pr h_qs + (pr|qs) (:func:`cis_singles_matrix`, no Fock operator used) is TDCIS's
  (eps_a - eps_0) d_ab + 2 (a0|0b) - (ab|00) in the same virtual basis to round-off, and the dipole blocks are
  TDCIS's: the identity behind cell tdcasscf-singles-tdcis.  One determinant evolving freely is TDHF, whose linear response is RPA, not CIS (its Tamm-Dancoff form); TDCIS is the
  frozen determinant with its singles.
* The correlated ground state lies between Hartree-Fock and the exact energy (helium: -2.861680 and -2.903724
  hartree) and decreases as orbitals are added (variational).

Observables: the dipole <Z> = 2 tr(C^+ z C) (the core's dipole is zero), the energy, the norm, the absorbed norm, the
natural occupations 2 sigma_i^2 (sigma the singular values of C) and the orthonormality defect of the orbitals.
"""
from __future__ import annotations

import contextlib
import math
import os
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
from scipy.linalg import eigh, expm

from .hartree_fock import RadialPoisson, atomic_grid, gaunt, kinetic_matrix, wigner3j

__all__ = ["PartialWaveSpace", "PairState", "TDCASSCF", "cis_singles_matrix", "frozen_singles_run", "tdhf_pair",
           "hydrogenic_slater_check", "HELIUM_EXACT"]

_FOURPI = 4.0 * math.pi

#: The nonrelativistic ground-state energy of helium with infinite nuclear mass (hartree; G. W. F. Drake, in
#: *Springer Handbook of Atomic, Molecular and Optical Physics*, 2006: -2.903724377...).
HELIUM_EXACT = -2.903724377


@lru_cache(maxsize=None)
def _gaunt_cube(L: int, m1: int, m2: int, m3: int) -> np.ndarray:
    """G[a, b, c] = int Y*_{a m1} Y_{b m2} Y_{c m3} dOmega for a, b, c <= 2L (zero unless m1 = m2 + m3)."""
    n = 2 * L + 1
    G = np.zeros((n, n, n))
    if m1 == m2 + m3:
        for a in range(abs(m1), n):
            for b in range(abs(m2), n):
                for c in range(abs(m3), n):
                    if (a + b + c) % 2 or c < abs(a - b) or c > a + b:
                        continue
                    G[a, b, c] = gaunt(a, m1, b, m2, c, m3)
    G.setflags(write=False)
    return G


def _cos_coupling(lp: int, l: int, m: int) -> float:
    """<Y_{lp m}|cos theta|Y_{l m}>."""
    if abs(m) > min(l, lp):
        return 0.0
    m2 = float(m) ** 2
    if lp == l + 1:
        return math.sqrt(((l + 1) ** 2 - m2) / ((2 * l + 1) * (2 * l + 3)))
    if lp == l - 1:
        return math.sqrt((l * l - m2) / ((2 * l - 1) * (2 * l + 1)))
    return 0.0


def _cap_values(r: np.ndarray, cap: Any) -> Optional[np.ndarray]:
    if cap is None:
        return None
    if callable(cap):
        return np.asarray(cap(r), float)
    r_abs, eta, p = float(cap[0]), float(cap[1]), float(cap[2])
    return np.where(r > r_abs, eta * np.clip(r - r_abs, 0.0, None) ** p, 0.0)


def _field_function(pulse: Any) -> Callable[[float], float]:
    Ef0 = pulse.field if hasattr(pulse, "field") else pulse

    def Ef(x: float) -> float:
        return float(np.asarray(Ef0(np.array([x])), float).ravel()[0])
    return Ef


_CHECKPOINT_FORMAT = "ultrafastq.manybody.tdcasscf.propagate/1"         # the tag of TDCASSCF.propagate's checkpoints


def _save_npz_atomic(path: str, arrays: dict[str, Any]) -> None:
    """``np.savez`` to ``path`` through a temporary file in the same directory, flushed to disk and renamed over it: a
    reader, or a job killed while writing, finds the previous file or the new one, never a part of one."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


class PartialWaveSpace:
    """The partial waves l <= L of fixed-m orbitals on the FE-DVR grid of ``reference`` (an ``HFAtom``, or anything with
    ``grid``, ``Z`` and ``orbitals``), with the one-body operator of the frozen closed shells ``core`` ((n, l) of the
    reference; empty: the bare nucleus), the absorber ``cap`` ((r_abs, eta, power) or a callable W(r)) and the
    multipole machinery.  A function is an array (..., L+1, N) of FE-DVR coefficients."""

    def __init__(self, reference: Any, L: int, *, core: Sequence[tuple[int, int]] = (), cap: Any = None) -> None:
        self.ref = reference
        self.grid = reference.grid
        self.r = np.asarray(self.grid.r, float)
        self.N = int(self.grid.n)
        self.L = int(L)
        self.Z = float(reference.Z)
        self.poisson = RadialPoisson(self.grid)
        # the region of the reference's occupied orbitals (an element boundary): sources confined to it (the core, the
        # Hartree-Fock pair) are solved there with the exact multipole tails outside, as Hartree-Fock and TDCIS do
        n_in = getattr(reference, "n_core", None)
        self.n_inner = int(n_in) if n_in is not None and int(n_in) < self.N else self.N
        self.poisson_inner = RadialPoisson(self.grid, self.n_inner) if self.n_inner < self.N else self.poisson
        self.core = [(int(n), int(l)) for n, l in core]
        self.core_orbitals = {nl: np.asarray(reference.orbitals[nl], float) for nl in self.core}
        T = kinetic_matrix(self.grid)
        Vloc = -self.Z / self.r
        self.V_core = np.zeros(self.N)
        if self.core:
            dens = sum(2 * (2 * l + 1) * self.core_orbitals[(n, l)] ** 2 for n, l in self.core)
            self.V_core = np.asarray(self.poisson_inner.potential_of(np.asarray(dens), 0, full=True), float)
            Vloc = Vloc + self.V_core
        self.core_by_l: dict[int, np.ndarray] = {}
        for l in range(self.L + 1):
            cs = [self.core_orbitals[(n, ll)] for n, ll in self.core if ll == l]
            self.core_by_l[l] = np.array(cs) if cs else np.zeros((0, self.N))
        self._K: dict[int, np.ndarray] = {}
        self.h0: list[np.ndarray] = []
        self._eig: list[tuple[np.ndarray, np.ndarray]] = []
        for l in range(self.L + 1):
            H = T + np.diag(Vloc + l * (l + 1) / (2 * self.r**2))
            if self.core:
                H = H - self.core_exchange_matrix(l)
            H = 0.5 * (H + H.T)
            Pc = self.core_by_l[l]
            if Pc.shape[0]:
                Q = np.eye(self.N) - Pc.T @ Pc
                H = Q @ H @ Q
                H = 0.5 * (H + H.T)
            self.h0.append(H)
            self._eig.append(eigh(H))
        self.W = _cap_values(self.r, cap)
        self._cos: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.core_energy = self._core_energy(T)

    # ------------------------------------------------------------------ core
    def core_exchange_matrix(self, l: int) -> np.ndarray:
        """K_core on partial wave l: sum over the closed shells (n, lc) of (2lc+1) (l k lc; 0 0 0)^2 Y^k(P_c, u) P_c/r."""
        l = int(l)
        if l not in self._K:
            K = np.zeros((self.N, self.N))
            ni = self.n_inner
            for (n, lc) in self.core:
                c = self.core_orbitals[(n, lc)][:ni]
                for k in range(abs(l - lc), l + lc + 1):
                    w3 = wigner3j(l, k, lc, 0, 0, 0)
                    if w3 != 0.0:
                        K[:ni, :ni] += (2 * lc + 1) * w3 * w3 * (c[:, None] * self.poisson_inner.kernel(k) * c[None, :])
            self._K[l] = K
        return self._K[l]

    def _core_energy(self, T: np.ndarray) -> float:
        """The energy of the frozen core alone (its one-body energy, its own Coulomb and exchange energy)."""
        E = 0.0
        for (n, l) in self.core:
            c = self.core_orbitals[(n, l)]
            q = 2 * (2 * l + 1)
            one = float(c @ T @ c + np.sum((l * (l + 1) / (2 * self.r**2) - self.Z / self.r) * c * c))
            two = 0.5 * float(np.sum(self.V_core * c * c) - c @ self.core_exchange_matrix(l) @ c)
            E += q * (one + two)
        return E

    def project_core(self, f: np.ndarray) -> np.ndarray:
        """f with its components along the core orbitals removed (every partial wave; the radial parts do not depend
        on m)."""
        if not self.core:
            return f
        out = np.array(f, copy=True)
        for l, cs in self.core_by_l.items():
            if cs.shape[0]:
                out[..., l, :] -= (out[..., l, :] @ cs.T) @ cs
        return out

    # ------------------------------------------------------------------ one-body
    def exp_h0(self, f: np.ndarray, tau: complex) -> np.ndarray:
        """exp(-tau h0) f per partial wave (tau = i dt in real time, dt in imaginary time), through the eigenvectors of
        the core-projected h0 of every l."""
        f = np.asarray(f)
        out = np.empty(f.shape, dtype=complex if (np.iscomplexobj(f) or isinstance(tau, complex)) else float)
        for l, (e, v) in enumerate(self._eig):
            x = f[..., l, :] @ v
            out[..., l, :] = (x * np.exp(-tau * e)) @ v.T
        return out

    def apply_h0(self, f: np.ndarray) -> np.ndarray:
        """h0 f per partial wave (core-projected)."""
        return np.stack([np.asarray(f)[..., l, :] @ self.h0[l] for l in range(self.L + 1)], axis=-2)

    def to_eig(self, f: np.ndarray) -> np.ndarray:
        """The coefficients of f along the eigenvectors of h0 (per partial wave)."""
        return np.stack([np.asarray(f)[..., l, :] @ v for l, (_, v) in enumerate(self._eig)], axis=-2)

    def from_eig(self, x: np.ndarray) -> np.ndarray:
        return np.stack([np.asarray(x)[..., l, :] @ v.T for l, (_, v) in enumerate(self._eig)], axis=-2)

    def etd_coefficients(self, dt: float) -> dict[str, np.ndarray]:
        """The scalar functions of the fourth-order exponential time differencing scheme (Cox and Matthews, J. Comput.
        Phys. 176, 430 (2002)) on the eigenvalues e of h0, z = -i e dt: e^(z/2), phi_1(z/2), e^z and
        f1 = phi_1 - 3 phi_2 + 4 phi_3, f2 = phi_2 - 2 phi_3, f3 = 4 phi_3 - phi_2 at z (phi_k by their Taylor series where
        |z| < 0.2), arrays (L+1, N)."""
        def phis(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            ez = np.exp(z)
            small = np.abs(z) < 0.2
            zs = np.where(small, 1.0, z)
            p1 = np.where(small, 0, (ez - 1) / zs)
            p2 = np.where(small, 0, (ez - 1 - zs) / zs**2)
            p3 = np.where(small, 0, (ez - 1 - zs - zs**2 / 2) / zs**3)
            if np.any(small):
                zz = z[small]
                t1 = t2 = t3 = np.zeros_like(zz)
                term = np.ones_like(zz)
                for k in range(0, 14):                         # phi_j(z) = sum_k z^k / (k + j)!
                    t1 = t1 + term / math.factorial(k + 1)
                    t2 = t2 + term / math.factorial(k + 2)
                    t3 = t3 + term / math.factorial(k + 3)
                    term = term * zz
                p1[small], p2[small], p3[small] = t1, t2, t3
            return ez, p1, p2, p3
        Lp = self.L + 1
        out = {k: np.empty((Lp, self.N), complex) for k in ("Eh", "P1h", "E", "f1", "f2", "f3")}
        for l, (e, _) in enumerate(self._eig):
            ez, p1, _, _ = phis(-0.5j * dt * e)
            out["Eh"][l], out["P1h"][l] = ez, p1
            ez, p1, p2, p3 = phis(-1j * dt * e)
            out["E"][l] = ez
            out["f1"][l] = p1 - 3 * p2 + 4 * p3
            out["f2"][l] = p2 - 2 * p3
            out["f3"][l] = 4 * p3 - p2
        return out

    def cos_matrix(self, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The cos(theta) coupling of the partial waves of magnetic number m and its eigen-decomposition."""
        m = int(m)
        if m not in self._cos:
            C = np.zeros((self.L + 1, self.L + 1))
            for l in range(abs(m), self.L):
                C[l + 1, l] = C[l, l + 1] = _cos_coupling(l + 1, l, m)
            e, v = np.linalg.eigh(C)
            self._cos[m] = (C, e, v)
        return self._cos[m]

    def apply_z(self, f: np.ndarray, m: int) -> np.ndarray:
        """z f = r cos(theta) f for an orbital of magnetic number m."""
        C = self.cos_matrix(m)[0]
        return np.asarray(np.einsum("lk,...kn->...ln", C, f) * self.r)

    def exp_z(self, f: np.ndarray, m: int, phase: complex) -> np.ndarray:
        """exp(-i phase z) f (phase = E dt), exactly at every radius."""
        _, e, v = self.cos_matrix(m)
        g = np.einsum("kl,...kn->...ln", v, f)
        g = g * np.exp(-1j * phase * e[:, None] * self.r[None, :])
        return np.asarray(np.einsum("lk,...kn->...ln", v, g))

    def inner(self, f: np.ndarray, g: np.ndarray) -> Any:
        """<f|g> over the partial waves and the grid (leading axes broadcast)."""
        return np.einsum("...ln,...ln->...", np.conj(f), g)

    # ------------------------------------------------------------------ two-body
    def pair_density(self, f: np.ndarray, mf: int, g: np.ndarray, mg: int) -> tuple[np.ndarray, int]:
        """The multipole components rho_k (coefficient products, k <= 2L) of f^* g and mu = mg - mf:
        f^* g = sum_k rho_k(r)/r^2 Y_{k mu}, rho_k = sum_{l l'} int Y*_{k mu} Y*_{l mf} Y_{l' mg} f_l^* g_l'."""
        L = self.L
        mu = int(mg) - int(mf)
        G = _gaunt_cube(L, mu, -int(mf), int(mg))[:, : L + 1, : L + 1]          # [k, l, l'] (Y*_{l mf} = (-1)^mf Y_{l,-mf})
        rho = ((-1.0) ** (int(mf) % 2)) * np.einsum("kab,an,bn->kn", G, np.conj(f), g)
        return rho, mu

    def potentials_of(self, rho: np.ndarray, *, confined: bool = False) -> np.ndarray:
        """V_k(r) = 4 pi/(2k+1) Y^k[rho_k]/r for densities rho (..., 2L+1, N): one banded solve for all on the whole
        grid, or (``confined``: a source that vanishes beyond the inner region, such as a product with a core or
        Hartree-Fock orbital) on the inner region with the multipole tails Q_k/r^(k+1) outside."""
        ks = list(range(2 * self.L + 1))
        fac = np.array([_FOURPI / (2 * k + 1) for k in ks])
        rho = np.asarray(rho)
        if confined and self.n_inner < self.N:
            V = np.stack([self.poisson_inner.potential_of(rho[..., k, :], k, full=True) for k in ks], axis=-2)
        else:
            V = self.poisson.potentials(rho, ks)
        return np.asarray(V * fac[:, None])

    def pair_potential(self, f: np.ndarray, mf: int, g: np.ndarray, mg: int, *, confined: bool = False) -> tuple[np.ndarray, int]:
        """W_fg = int f^* g / |r - r'| = sum_k V_k Y_{k mu}: (V (2L+1, N), mu); ``confined`` as in :meth:`potentials_of`."""
        rho, mu = self.pair_density(f, mf, g, mg)
        return self.potentials_of(rho, confined=confined), mu

    def apply_pair(self, V: np.ndarray, mu: int, f: np.ndarray, mf: int) -> np.ndarray:
        """W f for W = sum_k V_k Y_{k mu} and f of magnetic number mf (the result has mf + mu), within l <= L."""
        L = self.L
        mt = int(mf) + int(mu)
        if abs(mt) > L:
            return np.zeros(np.shape(f), complex)
        G = _gaunt_cube(L, mt, int(mu), int(mf))[: L + 1, :, : L + 1]          # [l'', k, l]
        return np.asarray(np.einsum("pkl,kn,ln->pn", G, V, f))


@dataclass
class PairState:
    """Two active electrons: orbitals (n, L+1, N), their magnetic numbers, and the symmetric coefficients C (n, n)."""
    orbitals: np.ndarray
    m: tuple[int, ...]
    C: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)


class TDCASSCF:
    """The engine of the module docstring on a :class:`PartialWaveSpace` with active orbitals of magnetic numbers
    ``m`` (e.g. (0, 0, 0, 1, -1) for 1s, 2s, 2p0, 2p+-1); ``eps`` regularizes C^-1; a step of length dt keeps the
    orbitals on the eigenmodes of h0 with E dt <= ``theta_max`` (3; None: every mode of the grid; module docstring,
    **Stability**).  Cost per step on one thread (module docstring, **Cost**): about 12 ms for helium's CAS(2,2) at
    L = 2 on 20 bohr, 0.13 s for CAS(2,5) at L = 3 on 40 bohr."""

    def __init__(self, space: PartialWaveSpace, m: Sequence[int], *, eps: float = 1e-10,
                 theta_max: Optional[float] = 3.0) -> None:
        self.sp = space
        self.m = tuple(int(x) for x in m)
        self.n = len(self.m)
        if any(abs(x) > space.L for x in self.m):
            raise ValueError("|m| exceeds the partial-wave cutoff L")
        self.eps = float(eps)
        self.theta_max = None if theta_max is None else float(theta_max)
        if self.theta_max is not None and not self.theta_max > 0.0:
            raise ValueError("theta_max must be positive (or None for every mode of the grid)")
        mm = np.array(self.m)
        self.mask = (mm[:, None] + mm[None, :]) == 0                     # C_pq allowed (M = 0)
        self.same = mm[:, None] == mm[None, :]
        self._etd: dict[float, dict[str, np.ndarray]] = {}
        self._half: dict[float, np.ndarray] = {}

    def resolved_modes(self, dt: float) -> Optional[np.ndarray]:
        """The eigenmodes of h0 that a step dt keeps, E dt <= ``theta_max`` (a mask (L+1, N); None without the rule;
        module docstring, **Stability**)."""
        if self.theta_max is None:
            return None
        return np.stack([e * dt <= self.theta_max for e, _ in self.sp._eig])

    def restrict(self, phi: np.ndarray, dt: float) -> np.ndarray:
        """The orbitals' components along the modes of :meth:`resolved_modes` (the orbitals themselves without the
        rule)."""
        keep = self.resolved_modes(dt)
        if keep is None:
            return np.asarray(phi)
        return self.sp.from_eig(keep * self.sp.to_eig(phi))

    def step_bound(self, phi: np.ndarray, C: np.ndarray, *, iterations: int = 24) -> dict[str, float]:
        """An estimate of the largest stable step of the explicit stages (module docstring, **Stability**).  ``rate``
        is the largest rate at which the right-hand side without h0 and without the field (:meth:`rhs`: the projected
        mean field, the CI coupling, the absorber) answers a change of the orbitals and of C: the spectral radius of its
        derivative at (phi, C), by ``iterations`` steps of the power method on central differences (two evaluations of
        the right-hand side each, from a fixed smooth starting vector; the modes oscillate, so the estimate is the
        geometric mean of the last two growth factors, within a tenth of its limit after 24 steps).  The mean field of
        a weakly occupied natural orbital carries C^-1, so the rate grows with sigma_max / sigma_min, the ratio of the
        largest and the smallest singular value of C.  ``dt_max`` = 1.5 / rate: four Runge-Kutta stages follow an
        oscillation up to 2.8 / dt, and the runs of the module docstring are stable up to about half of that.  Also
        returns ``sigma_min`` and ``sigma_max``."""
        phi, C = np.asarray(phi, complex), np.asarray(C, complex)
        sv = np.linalg.svd(C, compute_uv=False)
        rng = np.random.default_rng(0)
        v = self.project_active(phi, rng.standard_normal(phi.shape) + 1j * rng.standard_normal(phi.shape))
        v = self.sp.from_eig(self.sp.to_eig(v) * np.stack([1.0 / (1.0 + np.abs(e)) for e, _ in self.sp._eig]))   # smooth
        c = (rng.standard_normal(C.shape) + 1j * rng.standard_normal(C.shape)) * self.mask
        c = 0.5 * (c + c.T)
        growth, h = [0.0, 0.0], 1e-4
        for _ in range(max(int(iterations), 2)):
            nv = math.sqrt(float(np.real(np.vdot(v, v)) + np.real(np.vdot(c, c))))
            if not (nv > 0.0 and math.isfinite(nv)):
                break
            v, c = v / nv, c / nv
            p1, c1 = self.rhs(phi + h * v, C + h * c, 0.0)
            p2, c2 = self.rhs(phi - h * v, C - h * c, 0.0)
            v, c = (p1 - p2) / (2.0 * h), (c1 - c2) / (2.0 * h)
            growth = [growth[1], math.sqrt(float(np.real(np.vdot(v, v)) + np.real(np.vdot(c, c))))]
        rate = math.sqrt(growth[0] * growth[1])
        if not math.isfinite(rate):
            rate = math.inf
        return {"sigma_min": float(sv.min()), "sigma_max": float(sv.max()), "rate": float(rate),
                "dt_max": float(1.5 / rate) if rate > 0.0 else math.inf}

    # ------------------------------------------------------------------ pieces
    def pair_potentials(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """V[q, s] (2L+1, N) and mu[q, s] of W_qs = int phi_q^* phi_s / |r - r'| for all pairs (one Poisson batch)."""
        n, sp = self.n, self.sp
        rho = np.empty((n, n, 2 * sp.L + 1, sp.N), complex)
        mu = np.zeros((n, n), int)
        for q in range(n):
            for s in range(n):
                rho[q, s], mu[q, s] = sp.pair_density(phi[q], self.m[q], phi[s], self.m[s])
        return sp.potentials_of(rho), mu

    def integrals(self, phi: np.ndarray, V: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """(pr|qs) = <phi_p|W_qs|phi_r> as an array [p, r, q, s]."""
        n, sp = self.n, self.sp
        I = np.zeros((n, n, n, n), complex)
        for q in range(n):
            for s in range(n):
                for r in range(n):
                    mt = self.m[r] + int(mu[q, s])
                    ps = [p for p in range(n) if self.m[p] == mt]
                    if not ps:
                        continue
                    Wr = sp.apply_pair(V[q, s], int(mu[q, s]), phi[r], self.m[r])
                    for p in ps:
                        I[p, r, q, s] = sp.inner(phi[p], Wr)
        return I

    def inverse(self, C: np.ndarray) -> np.ndarray:
        """The regularized inverse of C through its singular values."""
        U, c, Vh = np.linalg.svd(C)
        return np.asarray((Vh.conj().T * (c / (c**2 + self.eps**2))) @ U.conj().T)

    def one_body_matrix(self, phi: np.ndarray, F: float = 0.0) -> np.ndarray:
        """h_pq = <phi_p|h0 + F z|phi_q> (the absorber excluded)."""
        n = self.n
        h = np.zeros((n, n), complex)
        hp = self.sp.apply_h0(phi)
        for p in range(n):
            for q in range(n):
                if self.m[p] == self.m[q]:
                    h[p, q] = self.sp.inner(phi[p], hp[q])
                    if F:
                        h[p, q] += F * self.sp.inner(phi[p], self.sp.apply_z(phi[q], self.m[q]))
        return h

    def mean_field(self, phi: np.ndarray, C: np.ndarray, V: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """sum_{s,q,p} (C^-1)_sr C_pq W_sq phi_p for every orbital r (before the projector)."""
        n, sp = self.n, self.sp
        Ci = self.inverse(C)
        psi = np.einsum("pq,pln->qln", C, phi)                             # psi_q = sum_p C_pq phi_p (m = -m_q)
        out = np.zeros(np.shape(phi), complex)
        for s in range(n):
            rs = [r for r in range(n) if self.m[r] == -self.m[s] and Ci[s, r] != 0]
            if not rs:
                continue
            for q in range(n):
                if not np.any(C[:, q] != 0):
                    continue
                X = sp.apply_pair(V[s, q], int(mu[s, q]), psi[q], -self.m[q])     # m = -m_s
                for r in rs:
                    out[r] += Ci[s, r] * X
        return out

    def project_active(self, phi: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Q X: the components along the active orbitals (of the same m) and along the core removed."""
        ov = np.einsum("pln,rln->rp", np.conj(phi), X) * self.same.T
        return self.sp.project_core(X - np.einsum("rp,pln->rln", ov, phi))

    def rhs(self, phi: np.ndarray, C: np.ndarray, E: float, *, field_term: bool = True,
            return_rate: bool = False) -> tuple[Any, ...]:
        """(d phi/dt, dC/dt) without the h0 part: the mean field and the CI coupling, the absorber, and the field
        -i E (1 - P_core) z phi (``field_term``).  ``return_rate``: also the absorption rate, the norm the absorber's
        term removes per unit time, -2 Re <C|dC/dt> = 2 [tr(C^+ W_act C) + tr(C^+ C W_act^T)] >= 0 (zero without
        an absorber)."""
        sp = self.sp
        V, mu = self.pair_potentials(phi)
        I = self.integrals(phi, V, mu)
        dC = -1j * np.einsum("prqs,rs->pq", I, C)
        X = -1j * self.mean_field(phi, C, V, mu)
        rate = 0.0
        if sp.W is not None:
            WX = sp.W * phi
            Wact = np.einsum("pln,qln->pq", np.conj(phi), WX) * self.same
            WC = Wact @ C + C @ Wact.T
            dC = dC - WC
            X = X - WX
            rate = 2.0 * float(np.real(np.vdot(C, WC)))
        dphi = self.project_active(phi, X)
        if field_term and E != 0.0:
            zp = np.stack([sp.apply_z(phi[p], self.m[p]) for p in range(self.n)])
            dphi = dphi - 1j * E * sp.project_core(zp)
        if return_rate:
            return dphi, dC * self.mask, rate
        return dphi, dC * self.mask

    # ------------------------------------------------------------------ observables
    def occupations(self, C: np.ndarray) -> np.ndarray:
        """Natural occupations 2 sigma_i^2 (they sum to twice the norm)."""
        return 2.0 * np.linalg.svd(C, compute_uv=False) ** 2

    def dipole(self, phi: np.ndarray, C: np.ndarray) -> float:
        """<Z> = 2 tr(C^+ z C), z_pq = <phi_p|z|phi_q> (the core's dipole vanishes)."""
        n = self.n
        zm = np.zeros((n, n), complex)
        for q in range(n):
            zq = self.sp.apply_z(phi[q], self.m[q])
            for p in range(n):
                if self.m[p] == self.m[q]:
                    zm[p, q] = self.sp.inner(phi[p], zq)
        return float(np.real(2.0 * np.trace(C.conj().T @ zm @ C)))

    def energy(self, phi: np.ndarray, C: np.ndarray, F: float = 0.0, *, total: bool = True) -> float:
        """<Psi|H|Psi>/<Psi|Psi> with the Hermitian Hamiltonian (static field F z); ``total`` adds the core's energy."""
        h = self.one_body_matrix(phi, F)
        V, mu = self.pair_potentials(phi)
        I = self.integrals(phi, V, mu)
        e = 2.0 * np.real(np.trace(C.conj().T @ h @ C)) + np.real(np.einsum("pq,prqs,rs->", np.conj(C), I, C))
        e = float(e / np.sum(np.abs(C) ** 2))
        return e + (self.sp.core_energy if total else 0.0)

    def orthonormality_defect(self, phi: np.ndarray) -> float:
        """max |<phi_p|phi_q> - delta_pq| over the pairs of the same m (orbitals of different m are orthogonal through
        their angular parts, whatever their radial coefficients: 2p+1 and 2p-1 have the same ones)."""
        S = np.einsum("pln,qln->pq", np.conj(phi), phi) * self.same
        return float(np.max(np.abs(S - np.eye(self.n))))

    def orthonormalize(self, phi: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Lowdin orthonormalization phi' = phi S^-1/2 with C -> S^1/2 C (S^1/2)^T, which keeps Psi."""
        S = np.einsum("pln,qln->pq", np.conj(phi), phi) * self.same
        e, U = np.linalg.eigh(S)
        Sm = (U * (1.0 / np.sqrt(e))) @ U.conj().T
        Sp = (U * np.sqrt(e)) @ U.conj().T
        phi2 = np.einsum("qp,qln->pln", Sm, phi)
        return phi2, Sp @ C @ Sp.T

    # ------------------------------------------------------------------ CI
    def ci_basis(self) -> list[tuple[int, int]]:
        """The M = 0 singlet pairs (p <= q)."""
        return [(p, q) for p in range(self.n) for q in range(p, self.n) if self.mask[p, q]]

    def ci_ground(self, phi: np.ndarray, F: float = 0.0) -> tuple[float, np.ndarray]:
        """The lowest M = 0 singlet of the CAS in the orbitals ``phi`` (exact diagonalization): (energy without the
        core, C)."""
        h = self.one_body_matrix(phi, F)
        V, mu = self.pair_potentials(phi)
        I = self.integrals(phi, V, mu)
        Bs = []
        for p, q in self.ci_basis():
            B = np.zeros((self.n, self.n), complex)
            if p == q:
                B[p, p] = 1.0
            else:
                B[p, q] = B[q, p] = 1.0 / math.sqrt(2.0)
            Bs.append(B)
        nb = len(Bs)
        Hm = np.zeros((nb, nb), complex)
        for b, B in enumerate(Bs):
            HB = h @ B + B @ h.T + np.einsum("prqs,rs->pq", I, B)
            for a, A in enumerate(Bs):
                Hm[a, b] = np.sum(np.conj(A) * HB)
        Hm = 0.5 * (Hm + Hm.conj().T)
        e, v = np.linalg.eigh(Hm)
        C = sum(v[a, 0] * Bs[a] for a in range(nb))
        return float(e[0]), np.asarray(C)

    # ------------------------------------------------------------------ ground state
    def guess(self) -> np.ndarray:
        """Initial orbitals: per m class the eigenvectors of h0 in the hydrogenic shell order (n = k + n_core(l) + l + 1
        for the k-th eigenvector of partial wave l beyond the core, then l ascending: 1s, 2s, 2p, 3s, 3p, 3d, ...), the
        Hartree-Fock orbital of the pair first where the reference has one beyond the core; orthonormalized within each
        m."""
        sp = self.sp
        Lp = sp.L + 1
        phi = np.zeros((self.n, Lp, sp.N))
        cands: dict[int, list[tuple[int, int, np.ndarray]]] = {}
        for m in sorted(set(self.m)):
            lst = []
            for l in range(abs(m), Lp):
                e, v = sp._eig[l]
                nc = sp.core_by_l[l].shape[0]
                order = [i for i in np.argsort(e) if not (nc and abs(e[i]) < 1e-9)]     # the core's null directions out
                for k, i in enumerate(order[: self.n]):
                    f = np.zeros((Lp, sp.N))
                    f[l] = v[:, i]
                    lst.append((k + nc + l + 1, l, f))
            lst.sort(key=lambda x: (x[0], x[1]))
            cands[m] = lst
        used = {m: 0 for m in cands}
        for p, m in enumerate(self.m):
            phi[p] = cands[m][used[m]][2]
            used[m] += 1
        hf = [nl for nl in getattr(sp.ref, "configuration", ()) if nl not in sp.core and nl[1] == 0]
        if hf and self.m[0] == 0:
            f = np.zeros((Lp, sp.N))
            f[0] = sp.ref.orbitals[hf[0]]
            phi[0] = sp.project_core(f)
        for p in range(self.n):
            for q in range(p):
                if self.m[q] == self.m[p]:
                    phi[p] = phi[p] - sp.inner(phi[q], phi[p]) * phi[q]
            phi[p] = phi[p] / math.sqrt(float(np.real(sp.inner(phi[p], phi[p]))))
        return phi

    def residual(self, phi: np.ndarray, C: np.ndarray, F: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The orbital residuals R_r = Q (h0 phi_r + F z phi_r + mean field_r) (zero at a stationary point) and the
        diagonal Lagrange multipliers eps_r = <phi_r|h0 + F z|phi_r> + <phi_r|mean field_r>."""
        sp = self.sp
        V, mu = self.pair_potentials(phi)
        G = sp.apply_h0(phi) + self.mean_field(phi, C, V, mu)
        if F:
            G = G + F * np.stack([sp.apply_z(phi[p], self.m[p]) for p in range(self.n)])
        eps = np.real(np.einsum("rln,rln->r", np.conj(phi), G))
        return self.project_active(phi, G), eps

    def ground_state(self, *, guess: Optional[np.ndarray] = None, F: float = 0.0, dtau: float = 0.5,
                     max_steps: int = 2000, tol: float = 1e-11, res_tol: float = 1e-8, verbose: bool = False,
                     retries: int = 3) -> PairState:
        """The CAS ground state (module docstring) in the static field ``F`` along z.  Each iteration diagonalizes the
        CAS in the current orbitals, then moves every orbital by the shifted exponential-Euler step of the imaginary-
        time flow d phi_r/d tau = -R_r (:meth:`residual`), delta phi_r = -dtau phi_1(-dtau (h0 - eps_r)) R_r with
        phi_1(x) = (e^x - 1)/x through the eigenvectors of h0: the stationary point R = 0 is its exact fixed point
        (no splitting error), the stiff high-energy components take preconditioned (Newton-like) steps, the low ones
        steepest-descent steps of length dtau; then Lowdin orthonormalization.  Converged when the energy changes by
        less than ``tol`` and the largest residual norm falls below ``res_tol``.

        The step is explicit in the mean field, whose rate grows as the inverse of the weakest natural occupation
        (module docstring, **Stability**): with a nearly empty active orbital an iteration of length ``dtau`` can
        diverge.  An iteration whose numbers are not finite, or that has not converged after ``max_steps``, is
        started again from the same orbitals with a quarter of the step, up to ``retries`` times; ``info`` records the
        step that converged (``dtau``), the attempts (``attempts``) and ``converged``.  If none converges a
        ``ValueError`` names the last energy and residual: the active space then holds an orbital that the state
        does not occupy, or needs other starting orbitals (``guess``)."""
        sp = self.sp
        phi0 = (self.guess() if guess is None else np.asarray(guess)).astype(complex)
        step = float(dtau)
        last = ""
        for attempt in range(int(retries) + 1):
            out = self._ground_state_iteration(phi0, F, step, int(max_steps), tol, res_tol, verbose)
            if out is not None and out[5]:
                phi, C, e, hist, res, _, steps = out
                return PairState(phi, self.m, C, {"energy": e, "history": np.asarray(hist), "steps": steps, "F": F,
                                                  "occupations": self.occupations(C), "dtau": step, "residual": res,
                                                  "converged": True, "attempts": attempt + 1})
            last = ("its numbers were not finite" if out is None else
                    f"energy {out[2]:.10g}, residual {out[4]:.3g} after {out[6] + 1} iterations")
            step *= 0.25
        raise ValueError(f"TDCASSCF.ground_state: not converged with the steps {dtau:g} to {4 * step:g} (the last attempt: "
                         f"{last}). A nearly empty active orbital makes the iteration stiff: use fewer orbitals of that "
                         f"symmetry, other starting orbitals (guess), more iterations (max_steps) or looser tolerances "
                         f"(tol {tol:g}, res_tol {res_tol:g}); the frozen core's energy is {sp.core_energy:.6g}")

    def _ground_state_iteration(self, phi0: np.ndarray, F: float, dtau: float, max_steps: int, tol: float, res_tol: float,
                                verbose: bool) -> Optional[tuple[Any, ...]]:
        """One run of the iteration of :meth:`ground_state` with the step ``dtau``: (orbitals, C, energy, history,
        residual, converged, iterations), or None when its numbers stop being finite."""
        sp = self.sp
        phi = phi0.copy()
        hist: list[float] = []
        e_old = np.inf
        steps = 0
        res = np.inf
        converged = False
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                for it in range(max_steps):
                    e_ci, C = self.ci_ground(phi, F)
                    e = e_ci + sp.core_energy
                    R, eps = self.residual(phi, C, F)
                    res = float(np.max(np.sqrt(np.real(np.einsum("rln,rln->r", np.conj(R), R)))))
                    if not (math.isfinite(e) and math.isfinite(res)):
                        return None
                    hist.append(e)
                    if verbose:
                        print(it, e, res, flush=True)
                    steps = it
                    if abs(e - e_old) < tol and res < res_tol:
                        converged = True
                        break
                    e_old = e
                    new = np.empty_like(phi)
                    for r in range(self.n):
                        for l, (ev, v) in enumerate(sp._eig):
                            x = R[r, l] @ v
                            d = ev - eps[r]
                            with np.errstate(divide="ignore", invalid="ignore"):
                                g = np.where(np.abs(dtau * d) > 1e-8, -np.expm1(-dtau * d) / d, dtau)
                            new[r, l] = phi[r, l] - (g * x) @ v.T
                    if not np.all(np.isfinite(new)):
                        return None
                    phi = sp.project_core(new)
                    phi, C = self.orthonormalize(phi, C)
                    if not np.all(np.isfinite(phi)):
                        return None
                e_ci, C = self.ci_ground(phi, F)
        except np.linalg.LinAlgError:
            return None
        e = e_ci + sp.core_energy
        if not math.isfinite(e):
            return None
        return phi, C, e, hist, res, converged, steps

    # ------------------------------------------------------------------ propagation
    def step(self, phi: np.ndarray, C: np.ndarray, t: float, dt: float, Ef: Callable[[float], float],
             scheme: str = "etd4", *, return_absorbed: bool = False) -> tuple[Any, ...]:
        """One step t -> t + dt on the eigenmodes of h0 that the step keeps (:meth:`resolved_modes`; the components of
        ``phi`` along the others are dropped).  ``"etd4"`` (default): the fourth-order exponential time differencing
        Runge-Kutta scheme of Cox and Matthews with the linear part -i h0 exact (its phi-functions on the eigenvalues
        of h0) and the field, the mean field, the CI coupling and the absorber in the four stages; it keeps the
        cancellation between h0 and the mean field in the stiff high-energy directions of the graded grid (the ground
        state stays stationary to the scheme's order).  ``"lawson4"``: the integrating-factor Runge-Kutta method of
        order 4 (Lawson), which integrates e^(i h0 t) N with Runge-Kutta quadrature (on every mode of helium's grid
        the stationary state drifts at the 1e-3 level per step at dt 0.1; on the resolved modes the two schemes are
        within a factor of two of each other).  ``"strang"``: the palindromic splitting
        exp(-i h0 dt/2) exp(-i E z dt/2) [RK4 of the rest] exp(-i E z dt/2) exp(-i h0 dt/2) (order 2; the field
        exactly at every radius without a core).  Every scheme advances C by the classical Runge-Kutta rule;
        ``return_absorbed`` adds the norm the absorber removes over the step by the same rule, dt/6 (a_1 + 2 a_2 +
        2 a_3 + a_4) with a_i the absorption rates of :meth:`rhs` at the four stages (>= 0)."""
        sp = self.sp
        keep = self.resolved_modes(dt)
        if scheme == "etd4":
            co = self._etd.get(dt)
            if co is None:
                co = sp.etd_coefficients(dt)
                if keep is not None:
                    co = {k_: v * keep for k_, v in co.items()}
                self._etd[dt] = co
            h = 0.5 * dt
            E1, E2, E3 = Ef(t), Ef(t + h), Ef(t + dt)
            u = sp.to_eig(phi)
            uh = co["Eh"] * u
            Nu, Cu, r1 = self.rhs(phi, C, E1, return_rate=True)
            nu = sp.to_eig(Nu)
            a = uh + h * co["P1h"] * nu
            Na, Ca, r2 = self.rhs(sp.from_eig(a), C + h * Cu, E2, return_rate=True)
            na = sp.to_eig(Na)
            b = uh + h * co["P1h"] * na
            Nb, Cb, r3 = self.rhs(sp.from_eig(b), C + h * Ca, E2, return_rate=True)
            nb = sp.to_eig(Nb)
            c = co["Eh"] * a + h * co["P1h"] * (2 * nb - nu)
            Nc, Cc, r4 = self.rhs(sp.from_eig(c), C + dt * Cb, E3, return_rate=True)
            nc = sp.to_eig(Nc)
            un = co["E"] * u + dt * (co["f1"] * nu + 2 * co["f2"] * (na + nb) + co["f3"] * nc)
            phi_new, C_new = sp.from_eig(un), C + dt / 6 * (Cu + 2 * Ca + 2 * Cb + Cc)
        elif scheme == "lawson4":
            if keep is None:
                def Eh(f: np.ndarray) -> np.ndarray:
                    return sp.exp_h0(f, 0.5j * dt)

                def P(f: np.ndarray) -> np.ndarray:
                    return f
            else:
                eh = self._half.get(dt)
                if eh is None:
                    eh = self._half[dt] = np.stack([np.exp(-0.5j * dt * e) for e, _ in sp._eig]) * keep

                def Eh(f: np.ndarray) -> np.ndarray:
                    return sp.from_eig(eh * sp.to_eig(f))

                def P(f: np.ndarray) -> np.ndarray:
                    return sp.from_eig(keep * sp.to_eig(f))
            E1, E2, E3 = Ef(t), Ef(t + 0.5 * dt), Ef(t + dt)
            h = 0.5 * dt
            a1, b1, r1 = self.rhs(phi, C, E1, return_rate=True)
            ph_half = Eh(phi)
            a2, b2, r2 = self.rhs(Eh(phi + h * a1), C + h * b1, E2, return_rate=True)
            a2 = P(a2)
            a3, b3, r3 = self.rhs(ph_half + h * a2, C + h * b2, E2, return_rate=True)
            a3 = P(a3)
            a4, b4, r4 = self.rhs(Eh(ph_half + dt * a3), C + dt * b3, E3, return_rate=True)
            phi_new = Eh(Eh(phi + dt / 6 * a1) + dt / 3 * (a2 + a3)) + dt / 6 * P(a4)
            C_new = C + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        elif scheme == "strang":
            Em = Ef(t + 0.5 * dt)
            exact_field = not sp.core

            def Ez(f: np.ndarray) -> np.ndarray:
                if not exact_field or Em == 0.0:
                    return f
                return np.stack([sp.exp_z(f[p], self.m[p], 0.5 * dt * Em) for p in range(self.n)])
            if keep is None:
                def Uh(f: np.ndarray) -> np.ndarray:
                    return sp.exp_h0(f, 0.5j * dt)
            else:
                eh = self._half.get(dt)
                if eh is None:
                    eh = self._half[dt] = np.stack([np.exp(-0.5j * dt * e) for e, _ in sp._eig]) * keep

                def Uh(f: np.ndarray) -> np.ndarray:
                    return sp.from_eig(eh * sp.to_eig(f))
            phi = Ez(Uh(phi))
            E1, E2, E3 = Ef(t), Ef(t + 0.5 * dt), Ef(t + dt)
            kw = {"field_term": not exact_field, "return_rate": True}
            k1 = self.rhs(phi, C, E1, **kw)
            k2 = self.rhs(phi + 0.5 * dt * k1[0], C + 0.5 * dt * k1[1], E2, **kw)
            k3 = self.rhs(phi + 0.5 * dt * k2[0], C + 0.5 * dt * k2[1], E2, **kw)
            k4 = self.rhs(phi + dt * k3[0], C + dt * k3[1], E3, **kw)
            phi = phi + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            C_new = C + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            phi_new = Uh(Ez(phi))
            r1, r2, r3, r4 = k1[2], k2[2], k3[2], k4[2]
        else:
            raise ValueError("scheme must be 'etd4', 'lawson4' or 'strang'")
        if return_absorbed:
            return phi_new, C_new, dt / 6 * (r1 + 2 * r2 + 2 * r3 + r4)
        return phi_new, C_new

    def _true_norm(self, phi: np.ndarray, C: np.ndarray) -> float:
        """<Psi|Psi> = tr(C^+ S C S^T) with the overlaps S_pq = <phi_p|phi_q> of orbitals of the same m, also for
        orbitals that are not orthonormal (sum |C_pq|^2 when they are)."""
        S = np.einsum("pln,qln->pq", np.conj(phi), phi) * self.same
        return float(np.real(np.trace(C.conj().T @ S @ C @ S.T)))

    def propagate(self, state: PairState, pulse: Any, t: Sequence[float], *, steps: int = 1,
                  observe_every: int = 1, scheme: str = "etd4", reorthonormalize: bool = True,
                  norm_balance: bool = True, checkpoint: Optional[Union[str, os.PathLike[str]]] = None,
                  checkpoint_every: int = 10, restart: bool = False, max_norm_rise: float = 1e-2,
                  max_defect: float = 1e-3) -> dict[str, Any]:
        """Propagate ``state`` over the output grid ``t`` (uniform), ``steps`` steps of :meth:`step` per interval, in the
        field ``pulse`` (an object with ``field(t)`` or a function).  ``reorthonormalize`` restores the orthonormality
        of the orbitals after every step (Lowdin, with C transformed so that Psi is unchanged; the defect it removes is
        the scheme's local error, of order dt^5), and with it ``norm_balance`` scales C to the norm before the step
        minus the norm the absorber removed in it (module docstring, **Norm**).  Records the dipole, the norm, the
        natural occupations, the orthonormality defect before the correction, the absorbed norm ``absorbed`` (the
        ionization, non-decreasing) and ``norm_drift``, the norm the scheme gained beyond the balance summed over the
        steps, a measure of the step's error: ``norm_balance`` removes it, without the balance the norm carries it
        (norm + absorbed - norm_drift is then the initial norm).

        ``checkpoint``: a path to which the state (orbitals, C, the time and the interval) and the records so far are
        written every ``checkpoint_every`` intervals and after the last, an ``np.savez`` archive replaced atomically (a
        temporary file in the same directory, renamed).  ``restart``: continue from that file if it exists (else start
        from ``state``) exactly as the uninterrupted run, to the last bit, also on a grid ``t`` that extends the one
        that wrote it (the same points up to where it stopped, the same steps, scheme and options; the engine and the
        pulse are the caller's to keep the same).

        The run's orbital space is the span of the eigenmodes of h0 that its step keeps (``theta_max``; module
        docstring, **Stability**): a run that starts from ``state`` begins with the state's projection on them,
        orthonormalized and scaled to the state's norm.  The return's ``step_bound`` holds the estimate of
        :meth:`step_bound` at the start with ``theta_max``, the cutoff ``e_cut`` = theta_max / dt (hartree) and
        ``norm_removed``, the fraction of the norm that the projection took.

        ``max_norm_rise``, ``max_defect``: every step is checked. The orbitals, C and the absorbed norm must be finite;
        the norm <Psi|Psi> = tr(C^+ S C S^T) after the step (S the orbitals' overlaps, before the Lowdin correction) may
        exceed the norm before it by at most the fraction ``max_norm_rise`` (default 1e-2; the exact norm only falls,
        and the scheme raises it by less than 1e-4 per step at the steps of the validation records, dt <= 0.2); and the
        orbitals may leave orthonormality in one step by at most ``max_defect`` (default 1e-3; the scheme's local
        error, 1e-6 and less at those steps, which grows without bound when the step is too long for the weakest
        natural orbital). A step that fails a check raises a ``ValueError`` naming the step, its time, dt and the
        estimate of the largest stable step."""
        Ef = _field_function(pulse)
        tt = np.asarray(t, float)
        steps, every, ck_every = int(steps), int(observe_every), int(checkpoint_every)
        if ck_every < 1:
            raise ValueError("checkpoint_every must be a positive number of intervals")
        rise, worst = float(max_norm_rise), float(max_defect)
        if not rise > 0.0:
            raise ValueError("max_norm_rise must be positive")
        if not worst > 0.0:
            raise ValueError("max_defect must be positive")
        dt = float(tt[1] - tt[0]) / steps
        phi, C = np.asarray(state.orbitals, complex), np.asarray(state.C, complex)
        start = self.step_bound(phi, C)
        start["theta_max"] = math.nan if self.theta_max is None else self.theta_max
        start["e_cut"] = math.inf if self.theta_max is None else self.theta_max / dt
        start["norm_removed"] = 0.0
        keys = ("t", "dipole", "norm", "occupations", "defect", "absorbed", "norm_drift")
        rec: dict[str, list[Any]] = {k: [] for k in keys}
        acc = [0.0, 0.0, 0.0]                                  # the largest defect, the absorbed norm, the norm drift
        opts = {"m": np.asarray(self.m), "steps": steps, "observe_every": every, "scheme": scheme, "dt": dt,
                "reorthonormalize": bool(reorthonormalize), "norm_balance": bool(norm_balance)}

        def obs(x: float) -> None:
            rec["t"].append(x)
            rec["dipole"].append(self.dipole(phi, C))
            rec["norm"].append(float(np.sum(np.abs(C) ** 2)))
            rec["occupations"].append(self.occupations(C))
            rec["defect"].append(acc[0])
            rec["absorbed"].append(acc[1])
            rec["norm_drift"].append(acc[2])
        path: Optional[str] = None if checkpoint is None else os.fspath(checkpoint)
        if restart and path is None:
            raise ValueError("restart needs a checkpoint path")
        j0, x = 0, float(tt[0])
        if restart and path is not None and os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                if "format" not in z.files or str(z["format"]) != _CHECKPOINT_FORMAT:
                    raise ValueError(f"{path} is not a checkpoint of TDCASSCF.propagate")
                for k, v in opts.items():
                    if not np.array_equal(z[k], np.asarray(v)):
                        raise ValueError(f"checkpoint {path}: {k} = {z[k]}, this run has {v}")
                j0 = int(z["interval"])
                if j0 >= tt.size or not np.array_equal(z["t_done"], tt[: j0 + 1]):
                    raise ValueError(f"checkpoint {path}: its grid up to t = {float(z['t_done'][-1])} does not begin t")
                if z["orbitals"].shape != phi.shape:
                    raise ValueError(f"checkpoint {path}: orbitals {z['orbitals'].shape}, this run has {phi.shape}")
                phi, C, x = np.array(z["orbitals"]), np.array(z["C"]), float(z["x"])
                acc[:] = [float(v) for v in z["accumulated"]]
                for k in keys:
                    rec[k] = list(z["rec_" + k])
        else:
            if self.theta_max is not None:                    # the run's orbital space: the modes its step keeps
                n_in = self._true_norm(phi, C)
                phi = self.restrict(phi, dt)
                n_kept = self._true_norm(phi, C)
                phi, C = self.orthonormalize(phi, C)
                if not (n_kept > 0.0 and np.all(np.isfinite(phi))):
                    raise ValueError(f"TDCASSCF.propagate: the modes of h0 below theta_max / dt = {self.theta_max / dt:.4g} "
                                     "hartree do not hold the initial orbitals; use a smaller step or a larger theta_max")
                C = C * math.sqrt(n_in / n_kept)
                start["norm_removed"] = float(1.0 - n_kept / n_in)
            obs(x)
        nonfinite = "the orbitals, the coefficients or the absorbed norm are not finite"

        def unstable(n_step: int, why: str, before: Optional[tuple[np.ndarray, np.ndarray]] = None) -> ValueError:
            advice = "Use a smaller step (more steps per output interval)"
            if self.theta_max is None or self.theta_max > 4.0:
                kept = "every eigenmode of the grid" if self.theta_max is None else f"the eigenmodes up to E dt = {self.theta_max:g}"
                advice = (f"The step keeps {kept}, whose coupling to a weakly occupied orbital grows at any step: keep "
                          "theta_max at 3. " + advice)
            if before is not None:
                with contextlib.suppress(Exception):
                    b = self.step_bound(*before)
                    if math.isfinite(b["dt_max"]):
                        advice += (f" or a larger eps: the weakest natural orbital (amplitude {b['sigma_min']:.2g}) bounds "
                                   f"the explicit stages at dt of about {b['dt_max']:.2g} (TDCASSCF.step_bound)")
            return ValueError(f"TDCASSCF.propagate: step {n_step} (t = {x:.6g} to {x + dt:.6g}, dt = {dt:.6g}) is "
                              f"unstable: {why}. {advice}; the validation records use dt <= 0.2.")
        for j in range(j0 + 1, tt.size):
            for i in range(steps):
                n_step = (j - 1) * steps + i + 1
                n0 = float(np.sum(np.abs(C) ** 2))
                before = self._true_norm(phi, C)
                old = (phi, C)
                try:
                    phi, C, dA = self.step(phi, C, x, dt, Ef, scheme, return_absorbed=True)
                except np.linalg.LinAlgError as exc:              # a stage met non-finite C (the SVD of its inverse)
                    raise unstable(n_step, f"{nonfinite} within the step ({exc})", old) from exc
                finite = bool(np.all(np.isfinite(phi)) and np.all(np.isfinite(C)) and math.isfinite(dA)
                              and math.isfinite(before))
                after = self._true_norm(phi, C) if finite else math.nan
                if not (finite and after <= (1.0 + rise) * before):
                    raise unstable(n_step, nonfinite if not finite else
                                   f"the norm rose from {before:.6g} to {after:.6g} in one step (by more than "
                                   f"max_norm_rise = {rise:g} of it; the exact norm can only fall)", old)
                defect = self.orthonormality_defect(phi)
                if defect > worst:
                    raise unstable(n_step, f"the orbitals left orthonormality by {defect:.3g} in one step (more than "
                                           f"max_defect = {worst:g}), the scheme's local error", old)
                acc[0] = max(acc[0], defect)
                if reorthonormalize:
                    phi, C = self.orthonormalize(phi, C)
                    n1, target = float(np.sum(np.abs(C) ** 2)), max(n0 - dA, 0.0)
                    if not (math.isfinite(n1) and np.all(np.isfinite(phi))):
                        raise unstable(n_step, "its Lowdin orthonormalization is not finite (the orbitals became "
                                               "linearly dependent)")
                    acc[2] += n1 - target
                    if norm_balance and n1 > 0.0:
                        C = C * math.sqrt(target / n1)
                acc[1] += dA
                x += dt
            if j % every == 0:
                obs(float(tt[j]))
            if path is not None and (j % ck_every == 0 or j == tt.size - 1):
                arrays = {"format": np.asarray(_CHECKPOINT_FORMAT), "interval": np.asarray(j), "x": np.asarray(x),
                          "t_done": tt[: j + 1], "orbitals": phi, "C": C, "accumulated": np.asarray(acc)}
                arrays.update({k: np.asarray(v) for k, v in opts.items()})
                arrays.update({"rec_" + k: np.asarray(rec[k]) for k in keys})
                _save_npz_atomic(path, arrays)
        if (tt.size - 1) % every != 0:
            obs(float(tt[-1]))
        out: dict[str, Any] = {k: np.asarray(v) for k, v in rec.items()}
        out["state"] = PairState(phi, self.m, C, {})
        out["step_bound"] = start
        return out


def tdhf_pair(space: PartialWaveSpace, phi0: np.ndarray, pulse: Any, t: Sequence[float], *, steps: int = 1,
              theta_max: Optional[float] = 3.0) -> dict[str, Any]:
    """Time-dependent Hartree-Fock of a closed-shell pair (m = 0 orbital ``phi0``, (L+1, N)): i d phi/dt =
    (h0 + E z + J[phi]) phi, J the Hartree potential of one electron, by the fourth-order exponential time differencing
    scheme of :meth:`TDCASSCF.step` (-i h0 exact) on the same eigenmodes of h0 (E dt <= ``theta_max``; None: every
    mode): a separate implementation of the one-orbital limit (no CI coefficients, projector or inverse).  Returns the
    dipole 2 <phi|z|phi> on ``t``."""
    if space.core:
        raise ValueError("tdhf_pair is the bare pair (no frozen core)")
    Ef = _field_function(pulse)
    tt = np.asarray(t, float)
    dt = float(tt[1] - tt[0]) / int(steps)
    co = space.etd_coefficients(dt)
    phi = np.asarray(phi0, complex).copy()
    if theta_max is not None:
        keep = np.stack([e * dt <= float(theta_max) for e, _ in space._eig])
        co = {k_: v * keep for k_, v in co.items()}
        n_in = float(np.real(space.inner(phi, phi)))
        phi = space.from_eig(keep * space.to_eig(phi))
        phi = phi * math.sqrt(n_in / float(np.real(space.inner(phi, phi))))

    def N(f: np.ndarray, E: float) -> np.ndarray:
        V, mu = space.pair_potential(f, 0, f, 0)
        return space.to_eig(-1j * (space.apply_pair(V, mu, f, 0) + E * space.apply_z(f, 0)))

    def dip(f: np.ndarray) -> float:
        return 2.0 * float(np.real(space.inner(f, space.apply_z(f, 0))))
    out = [dip(phi)]
    x = float(tt[0])
    h = 0.5 * dt
    for _ in range(1, tt.size):
        for _s in range(int(steps)):
            E1, E2, E3 = Ef(x), Ef(x + h), Ef(x + dt)
            u = space.to_eig(phi)
            nu = N(phi, E1)
            a = co["Eh"] * u + h * co["P1h"] * nu
            na = N(space.from_eig(a), E2)
            b = co["Eh"] * u + h * co["P1h"] * na
            nb = N(space.from_eig(b), E2)
            c = co["Eh"] * a + h * co["P1h"] * (2 * nb - nu)
            nc = N(space.from_eig(c), E3)
            phi = space.from_eig(co["E"] * u + dt * (co["f1"] * nu + 2 * co["f2"] * (na + nb) + co["f3"] * nc))
            x += dt
        out.append(dip(phi))
    return {"t": tt, "dipole": np.asarray(out), "orbital": phi}


def cis_singles_matrix(space: PartialWaveSpace, phi0: np.ndarray, virtuals: np.ndarray,
                       m_virtual: Optional[Sequence[int]] = None) -> dict[str, Any]:
    """The singles block of a closed-shell pair phi0^2 (m = 0, (L+1, N)) over ``virtuals`` (V, L+1, N; magnetic numbers
    ``m_virtual``, default 0) from the generic two-electron Hamiltonian <pq|H|rs> = h_pr d_qs + d_pr h_qs + (pr|qs):
    with S_a = (|0a> + |a0>)/sqrt2 and E_0 = <00|H|00>,

        A_ab = <S_a|H|S_b> - E_0 d_ab = h_ab - h_00 d_ab + (ab|00) + (a0|0b) - (00|00) d_ab,
        couple_a = <S_a|H|00> = sqrt2 (h_a0 + (a0|00))      (zero for Hartree-Fock orbitals: Brillouin),
        Z_ab = <S_a|Z|S_b> = <a|z|b> + <0|z|0> d_ab,   Z0_a = <S_a|Z|00> = sqrt2 <a|z|0>.

    No Fock operator is used: against TDCIS this is the identity of cell tdcasscf-singles-tdcis."""
    sp = space
    Vv = np.asarray(virtuals, complex)
    nv = Vv.shape[0]
    mv = [0] * nv if m_virtual is None else [int(x) for x in m_virtual]
    p0 = np.asarray(phi0, complex)
    hp0 = sp.apply_h0(p0)
    hV = sp.apply_h0(Vv)
    h00 = complex(sp.inner(p0, hp0))
    same = np.array([[mv[a] == mv[b] for b in range(nv)] for a in range(nv)])
    hab = np.einsum("aln,bln->ab", np.conj(Vv), hV) * same
    ha0 = np.array([sp.inner(Vv[a], hp0) if mv[a] == 0 else 0.0 for a in range(nv)], complex)
    W00, mu00 = sp.pair_potential(p0, 0, p0, 0, confined=True)
    W00p0 = sp.apply_pair(W00, mu00, p0, 0)
    I0000 = complex(sp.inner(p0, W00p0))
    E0 = 2 * h00 + I0000
    W00V = np.array([sp.apply_pair(W00, mu00, Vv[b], mv[b]) for b in range(nv)])
    ab00 = np.einsum("aln,bln->ab", np.conj(Vv), W00V) * same                     # (ab|00)
    a00b = np.zeros((nv, nv), complex)                                            # (a0|0b) = <a|W_0b|0>
    for b in range(nv):
        W0b, mu = sp.pair_potential(p0, 0, Vv[b], mv[b], confined=True)
        f = sp.apply_pair(W0b, mu, p0, 0)                                         # m = m_b
        for a in range(nv):
            if mv[a] == mv[b]:
                a00b[a, b] = sp.inner(Vv[a], f)
    a000 = np.array([sp.inner(Vv[a], W00p0) if mv[a] == 0 else 0.0 for a in range(nv)], complex)
    A = hab - h00 * np.eye(nv) + ab00 + a00b - I0000 * np.eye(nv)
    couple = math.sqrt(2.0) * (ha0 + a000)
    zp0 = sp.apply_z(p0, 0)
    z00 = complex(sp.inner(p0, zp0))
    Z = np.zeros((nv, nv), complex)
    for b in range(nv):
        zb = sp.apply_z(Vv[b], mv[b])
        for a in range(nv):
            if mv[a] == mv[b]:
                Z[a, b] = sp.inner(Vv[a], zb)
    Z = Z + z00 * np.eye(nv)
    Z0 = math.sqrt(2.0) * np.array([sp.inner(Vv[a], zp0) if mv[a] == 0 else 0.0 for a in range(nv)], complex)
    return {"A": A, "couple": couple, "Z": Z, "Z0": Z0, "E0": float(np.real(E0)) + sp.core_energy,
            "E0_pair": float(np.real(E0)), "z00": z00}


def frozen_singles_run(blocks: dict[str, Any], pulse: Any, t: Sequence[float], *, steps: int = 1) -> dict[str, Any]:
    """Propagate the frozen-orbital singles TD-CI of :func:`cis_singles_matrix` (amplitudes (alpha_0, alpha_a), E_0 set
    to zero) with the fourth-order commutator-free Magnus scheme (dense exponentials), from alpha_0 = 1; returns
    <Psi|Z|Psi> - 2 <0|z|0> (zero for an atom)."""
    A, Z, Z0, cp = (np.asarray(blocks[k], complex) for k in ("A", "Z", "Z0", "couple"))
    z00 = complex(blocks.get("z00", 0.0))
    nv = A.shape[0]
    H0 = np.zeros((nv + 1, nv + 1), complex)
    H0[1:, 1:] = A
    H0[1:, 0] = cp
    H0[0, 1:] = np.conj(cp)
    Zm = np.zeros((nv + 1, nv + 1), complex)
    Zm[1:, 1:] = Z - 2 * z00 * np.eye(nv)
    Zm[1:, 0] = Z0
    Zm[0, 1:] = np.conj(Z0)
    Ef = _field_function(pulse)
    tt = np.asarray(t, float)
    dt = float(tt[1] - tt[0]) / int(steps)
    a1 = (3.0 - 2.0 * math.sqrt(3.0)) / 12.0
    a2 = (3.0 + 2.0 * math.sqrt(3.0)) / 12.0
    c1, c2 = 0.5 - math.sqrt(3.0) / 6.0, 0.5 + math.sqrt(3.0) / 6.0
    y = np.zeros(nv + 1, complex)
    y[0] = 1.0
    dip = [float(np.real(np.vdot(y, Zm @ y)))]
    x = float(tt[0])
    for _ in range(1, tt.size):
        for _s in range(int(steps)):
            E1, E2 = Ef(x + c1 * dt), Ef(x + c2 * dt)
            y = expm(-1j * dt * (0.5 * H0 + (a2 * E1 + a1 * E2) * Zm)) @ y
            y = expm(-1j * dt * (0.5 * H0 + (a1 * E1 + a2 * E2) * Zm)) @ y
            x += dt
        dip.append(float(np.real(np.vdot(y, Zm @ y))))
    return {"t": tt, "dipole": np.asarray(dip), "state": y}


class _BareNucleus:
    """A reference without electrons: the grid and the nuclear charge."""

    def __init__(self, Z: float, grid: Any) -> None:
        self.Z, self.grid = float(Z), grid
        self.orbitals: dict[tuple[int, int], np.ndarray] = {}


def hydrogenic_slater_check(Z: float = 2.0, *, r_max: float = 30.0, L: int = 2) -> dict[str, float]:
    """The pair machinery against closed-form hydrogenic Slater integrals (charge Z): F0(1s,1s) = 5Z/8,
    F0(1s,2s) = 17Z/81, G0(1s,2s) = 16Z/729, F0(1s,2p) = 59Z/243 and the exchange (1s 2p_m|2p_m 1s) = G1/3 = 112Z/6561
    for every m of 2p (the m = +-1 orbitals through the general Gaunt tables).  Returns the computed and exact values."""
    sp = PartialWaveSpace(_BareNucleus(Z, atomic_grid(Z, r_max)), L)

    def orb(l: int, i: int) -> np.ndarray:
        f = np.zeros((L + 1, sp.N))
        f[l] = sp._eig[l][1][:, i]
        return f
    s1, s2, p2 = orb(0, 0), orb(0, 1), orb(1, 0)

    def J(a: np.ndarray, ma: int, b: np.ndarray, mb: int) -> float:
        V, mu = sp.pair_potential(a, ma, a, ma)
        return float(np.real(sp.inner(b, sp.apply_pair(V, mu, b, mb))))

    def K(a: np.ndarray, ma: int, b: np.ndarray, mb: int) -> float:
        V, mu = sp.pair_potential(a, ma, b, mb)                                     # W_ab, mu = mb - ma
        return float(np.real(sp.inner(b, sp.apply_pair(V, mu, a, ma))))
    out = {"F0_1s1s": J(s1, 0, s1, 0), "F0_1s1s_exact": 5 * Z / 8,
           "F0_1s2s": J(s1, 0, s2, 0), "F0_1s2s_exact": 17 * Z / 81,
           "G0_1s2s": K(s1, 0, s2, 0), "G0_1s2s_exact": 16 * Z / 729,
           "F0_1s2p_exact": 59 * Z / 243, "K_1s2p_exact": 112 * Z / 6561}
    for m in (0, 1, -1):
        out[f"F0_1s2p{m:+d}"] = J(s1, 0, p2, m)
        out[f"K_1s2p{m:+d}"] = K(s1, 0, p2, m)
    return out
