# SPDX-License-Identifier: MIT
"""Time-dependent configuration interaction singles (TDCIS) for closed-shell atoms.

**Ansatz** (Rohringer, Gordon and Santra, Phys. Rev. A 74, 043420 (2006); Greenman, Ho, Pabst, Kamarchik, Mazziotti and
Santra, Phys. Rev. A 82, 023406 (2010)).  |Psi> = alpha_0 |Phi_0> + sum_{i,a} alpha_i^a |Phi_i^a>, with |Phi_0> the
Hartree-Fock determinant of :mod:`~ultrafastq.manybody.hartree_fock` (its energy set to zero), i the active holes and a
the virtual orbitals.  The state is carried as alpha_0 and one particle orbital per hole, chi_i = sum_a alpha_i^a phi_a:
partial waves u_{i,l}(r)/r Y_{l m_i} (the hole's m; z and the Coulomb terms conserve the total m), expanded in the
eigenvectors of the Fock operator F_l that are orthogonal to every occupied orbital (the projector P onto the virtual
space is built in), truncated at an energy ``e_cut`` (virtual orbitals above the cutoff discarded, as in the TDCIS of
Chen, Pabst, Karamatskou and Santra, Phys. Rev. A 91, 032503 (2015); it also removes the stiffness of the graded radial
grid, whose largest eigenvalues reach 1e10 hartree for xenon).  The occupied orbitals are the lowest eigenvectors of the
same F_l, so that virtual and occupied orbitals are orthogonal to round-off and Brillouin's theorem holds exactly.

**Equations** (length gauge, field E(t) along z, chemists' integrals (pq|rs)).  The singlet spin-adapted
configurations |Phi_i^a> = (c+_{a up} c_{i up} + c+_{a dn} c_{i dn})|Phi_0>/sqrt(2) have
<Phi_i^a|H - E_HF|Phi_j^b> = (eps_a - eps_i) delta_ij delta_ab + 2 (ai|jb) - (ab|ji) (the factor 2 is the spin sum of the
direct term), <Phi_i^a|z|Phi_0> = sqrt(2) <a|z|i> and <Phi_i^a|z|Phi_j^b> = <a|z|b> delta_ij - <j|z|i> delta_ab
(<Phi_0|z|Phi_0> = 0 for an atom; <Phi_0|H|Phi_i^a> = 0 by Brillouin's theorem).  With chi_i:

    i d alpha_0/dt = E(t) f_0 sum_i <phi_i|z|chi_i>,
    i d chi_i/dt = P[(F - eps_i) chi_i + sum_j (f_d J[phi_j^+ chi_j] phi_i - J[phi_j^+ phi_i] chi_j)
                     + E(t)(f_0 alpha_0 z phi_i + z chi_i)] - E(t) sum_j <phi_j|z|phi_i> chi_j,

f_0 = sqrt(2), f_d = 2, J[rho](r) = int rho(r')/|r - r'| d^3r' by the multipole expansion with the radial Poisson solves
of :class:`~ultrafastq.manybody.hartree_fock.RadialPoisson` (the direct term on the core region, one banded solve for
all multipoles; the time-independent exchange potentials J[phi_j phi_i] once, with their multipole tails).
``coupling`` keeps both J sums ("full"), only j = i ("intra": the same hole orbital including its m, the intrachannel
model of Chen et al. 2015) or neither ("none": the particle in the Fock potential of the neutral atom).

**Spin-orbit-split holes** (``spin="spin_orbital"``). The holes are the spin orbitals |n l j m_j> = sum_sigma <l, m_j -
sigma; 1/2, sigma|j m_j> P_nl/r Y_{l, m_j - sigma} |sigma>, with the energies split about the barycentre by the ionic
fine structure ``splitting`` Delta = E(j = l - 1/2) - E(j = l + 1/2) (an input, hartree): eps_{l+1/2} = eps_nl + Delta
l/(2l + 1), eps_{l-1/2} = eps_nl - Delta (l + 1)/(2l + 1). The particle of a hole is a two-component spinor (orbital m =
m_j - sigma per component) and the spin-orbital CIS matrix elements <Phi_I^a|H|Phi_J^b> = (eps_a - eps_I) delta +
<aJ|v|Ib> - <aJ|v|bI>, <Phi_I^a|z|Phi_0> = <a|z|I> give the same equations with f_0 = f_d = 1 and spin-summed densities.
With zero splitting the spin-orbital form reproduces the singlet form (a test); with one spin-orbital hole of a
one-electron reference it is the one-electron TDSE.

**Symmetry.**  In the singlet form the reflection y -> -y maps the hole (n l m) to (n l -m) with the same radial
particle functions (Condon-Shortley phases), so with ``mirror`` only m >= 0 is propagated; the amplitudes of a hole that
stands for +-m are scaled by sqrt(2), which keeps the reduced Hamiltonian symmetric and the norm the full one.

**Absorption.**  A complex absorbing potential -i W(r), W = eta (r - r_abs)^p beyond r_abs, acts on the particle
(the Hamiltonian is then complex symmetric in the real basis; the Lanczos exponential runs with the bilinear form).  A
CAP rather than the irECS of :mod:`~ultrafastq.tdse3d.irecs`: exterior scaling needs the velocity gauge (the length-gauge
potential E z does not continue analytically), while these equations are in the length gauge; the CAP is a local
potential of the particle that leaves the length gauge, the exchange operators and the projector as they are.  It must
start where the occupied orbitals have died out (<phi|W|phi> below 1e-12 is enforced), so that the nonlocal terms never
meet it.

**Velocity gauge** (``gauge="velocity"``). H(t) = H_0 + A(t) P with P = sum p_z, A(t) = -int E
dt (the A^2/2 term a global phase, dropped): <Phi_i^a|P|Phi_0> = f_0 <a|p_z|i>, <Phi_i^a|P|Phi_j^b> = <a|p_z|b> delta_ij
- <j|p_z|i> delta_ab, carried as P = -i K with K the real antisymmetric d/dz of the CIS space (on the reduced radial
functions, d/dz couples l to l + 1 by c_lm (d/dr - (l + 1)/r) and to l - 1 by c_l-1,m (d/dr + l/r), with the FE-DVR
derivative matrix of :func:`~ultrafastq.manybody.hartree_fock.derivative_matrix`), and the ion's Hamiltonian -diag(eps)
- i A(t) <phi_I|d/dz|phi_J> (the hole's velocity coupling is that of the electron, -p^T = p in a real basis). CIS is not
gauge invariant: for a one-electron reference (a CIS space equal to the whole one-electron space) the two gauges give
one TDSE, for many electrons they differ by what the singles space misses. The velocity gauge is the gauge of the
velocity-form linear response (:meth:`TDCIS.polarizability` with ``form="velocity"``, which a weak pulse reproduces), of
velocity-gauge tSURFF and of exterior complex scaling; the CAP above absorbs in both gauges.

**Exterior complex scaling** (``ecs={"R0": ..., "theta": ..., "n_inf": ..., "alpha": ...}``, velocity gauge only).  The particle lives on the irECS basis of :class:`~ultrafastq.tdse3d.irecs.ECSRadialBasis`: the reference
grid's elements, scaled beyond R0 (an element boundary outside the occupied orbitals and the core region), and an
infinite last element of ``n_inf`` Laguerre functions.  The Fock operator there is complex symmetric: the reference's
local potential inside R0 and its analytic continuation outside (-(Z - N_e)/z for an atom, V(z) for one electron), the
exchange in the core region; its eigenvectors are c-normalized (v^T v = 1), the virtual space is cut at Re e < e_cut, the
multipole tails Q_k/z^(k+1) of the exchange potentials are continued, and every product uses the bilinear form.
Observables are those of the inner region r < R0 (the norm, the dipole, the ion density matrix), where the scaled state
is the physical one.  The scaled eigenbasis is strongly non-normal (eigenvector condition numbers of 1e7-1e8), so its
exponentials are taken by Arnoldi with full orthogonalization (``krylov="arnoldi"`` of
:class:`~ultrafastq.numerics.propagators.FieldHamiltonian`): the complex-symmetric Lanczos recursion lets the inner norm
of a hydrogen run exceed 1 by 6e-4, Arnoldi keeps it at the exact propagation to 1e-12.  irECS absorbs slow electrons,
where a CAP reflects: the velocity- and length-form cross-sections of hydrogen equal the exact ones to 4e-9 from
k = 0.32 up (the CAP of the test of cell tdcis-single-orbital needs k >= 0.77 for 1e-3).

**Propagation.**  Matrix-free H(t) = H_0 + E(t) Z (or A(t) P) on the amplitudes (the grid transforms, the Poisson solves and the
projection batched), stepped by :func:`~ultrafastq.numerics.propagators.magnus_step` (CFM4 by default, Lanczos
exponentials; Hermitian without a CAP).

**Observables.**  The dipole <Psi|Z|Psi> = 2 f_0 Re[alpha_0^* sum_i <phi_i|z|chi_i>] + sum_i <chi_i|z|chi_i>
- sum_ij <phi_j|z|phi_i> <chi_i|chi_j> (:func:`cis_dipole_expectation`, tested against determinants), its time
derivative 2 Im <Z Psi|H Psi> (exact within CIS), the norm, the ionic density matrix rho_ij = <chi_j|chi_i> (Rohringer
and Santra, Phys. Rev. A 79, 053402 (2009)) with the coherence absorbed by the CAP, int 2 <chi_j|W|chi_i> dt, carried
along by the ion's Hamiltonian -diag(eps) - E(t) <phi_j|z|phi_i>, hole populations, and per-channel surface records for
the length-gauge tSURFF of :func:`~ultrafastq.tdse3d.tsurff.tsurff_spectrum`.  Outside the surface the electron is
free: the long-range tails of the coupling potentials J[phi_j phi_i] are switched off by ``truncate`` (the cos^2 ramp of
:class:`~ultrafastq.tdse3d.potentials.TruncatedPotential`), the Fock potential of the neutral is short range, and the
field still couples the ionic channels through <phi_j|z|phi_i>: the channel records are transformed with the ionic
propagator U(t) (i dU/dt = (-diag(eps) - E Z_h) U) before the surface integral (:func:`channel_spectra`).

**Linear response.** sigma(omega) = 4 pi alpha omega Im alpha(omega), alpha(omega) = d^T (H_0 - omega)^-1 d + conj(d^T
(H_0 + omega)^-1 d), d = Z|Phi_0> (the c-product of the CAP Hamiltonian), from the eigenvectors of the dense H_0
(:meth:`TDCIS.cross_section`), or from a weak pulse, sigma = -4 pi alpha omega Im[<Z>(omega)/E(omega)]
(:func:`absorption_cross_section`; <Z> is the electron coordinate, minus the dipole moment). The velocity form (4 pi
alpha/omega) Im alpha_pp with d = <a|d/dz|i> is the same for exact eigenstates of a local Hamiltonian; CIS is not gauge
invariant, and the two forms differ for the many-electron atom. With x = (H_0 - omega)^-1 d, Im d^T x = <x|W|x>: the
flux into the CAP splits the cross-section by the hole left behind (:meth:`TDCIS.partial_cross_sections`). For a
one-electron potential (one spin-orbital hole, no coupling) it is the cross-section of :func:`~ultrafastq.tdse3d.
continuum.photoionization_cross_section` within the CAP's error; for xenon the interchannel coupling makes the 4d giant
resonance.

:class:`SAEEigenbasis` is the single-active-electron TDSE in the same eigenbasis with the same propagator: the reference
of the single-orbital identity (cell tdcis-single-orbital).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.linalg import eig, eigh, expm, lu_factor, lu_solve

from ..numerics.propagators import FieldHamiltonian, magnus_step
from ..tdse3d.continuum import FINE_STRUCTURE
from ..tdse3d.fedvr import FEDVRGrid, _gauss_lobatto
from .hartree_fock import RadialPoisson, clebsch_gordan, gaunt, inner_points

__all__ = ["AU_MEGABARN", "Hole", "cos_coupling", "cis_dipole_expectation", "TDCIS", "channel_spectra", "SAEEigenbasis",
           "absorption_cross_section", "COUPLINGS"]

#: a_0^2 in megabarn (a_0 = 0.529177210903e-8 cm, CODATA 2018)
AU_MEGABARN = 0.529177210903**2 * 100.0
COUPLINGS = ("none", "intra", "full")


def cos_coupling(lp: int, l: int, m: float) -> float:
    """<Y_{lp m}|cos theta|Y_{l m}>."""
    m2 = float(m) ** 2
    if abs(m) > min(l, lp):
        return 0.0
    if lp == l + 1:
        return math.sqrt(((l + 1) ** 2 - m2) / ((2 * l + 1) * (2 * l + 3)))
    if lp == l - 1:
        return math.sqrt((l * l - m2) / ((2 * l - 1) * (2 * l + 1)))
    return 0.0


def _switch(r: np.ndarray, truncate: Optional[tuple[float, float]]) -> np.ndarray:
    """1 inside, cos^2 ramp over ``width`` ending at ``r_cut``, 0 outside (TruncatedPotential's switch)."""
    if truncate is None:
        return np.ones_like(r)
    r_cut, width = float(truncate[0]), float(truncate[1])
    x = np.clip((r - (r_cut - width)) / width, 0.0, 1.0)
    return np.where(x >= 1.0, 0.0, np.cos(0.5 * np.pi * x) ** 2)


def cis_dipole_expectation(alpha0: complex, phi_z_chi: np.ndarray, chi_z_chi: np.ndarray, z_holes: np.ndarray,
                           overlaps: np.ndarray, *, spin: str = "singlet") -> float:
    """<Psi|Z|Psi> of a CIS state from its pieces over the holes i (all of them, mirror images included):
    ``phi_z_chi[i]`` = <phi_i|z|chi_i>, ``chi_z_chi[i]`` = <chi_i|z|chi_i>, ``z_holes[j, i]`` = <phi_j|z|phi_i>,
    ``overlaps[i, j]`` = <chi_i|chi_j>:
    2 f_0 Re[alpha_0^* sum_i <phi_i|z|chi_i>] + sum_i <chi_i|z|chi_i> - sum_ij <phi_j|z|phi_i> <chi_i|chi_j>,
    f_0 = sqrt(2) (singlet) or 1 (spin orbitals); the Hartree-Fock dipole is zero."""
    f0 = math.sqrt(2.0) if spin == "singlet" else 1.0
    a = 2 * f0 * float(np.real(np.conj(alpha0) * np.sum(phi_z_chi)))
    b = float(np.real(np.sum(chi_z_chi)))
    c = float(np.real(np.einsum("ji,ij->", np.asarray(z_holes), np.asarray(overlaps))))
    return a + b - c


@dataclass(frozen=True)
class Hole:
    """An active hole: the subshell (n, l), m (singlet) or (j, m_j) (spin orbitals), its energy (hartree), the
    angular components (sigma, orbital m, weight) of its spin orbital (sigma = 0 for the spatial singlet holes) and its
    multiplicity (2 for a singlet hole with m > 0 that stands for +-m)."""
    n: int
    l: int
    m: float
    j: Optional[float]
    energy: float
    components: tuple[tuple[float, int, float], ...]
    multiplicity: int = 1

    @property
    def label(self) -> str:
        s = "spdfghik"[self.l] if self.l < 8 else f"l{self.l}"
        if self.j is None:
            return f"{self.n}{s} m={int(self.m):+d}"
        return f"{self.n}{s}{int(round(2 * self.j))}/2 mj={int(round(2 * self.m)):+d}/2"


def _singlet_holes(ref: Any, subshells: Sequence[tuple[int, int]], mirror: bool, energies: dict[tuple[int, int], float]) -> list[Hole]:
    out = []
    for n, l in subshells:
        ms = range(0, l + 1) if mirror else range(-l, l + 1)
        for m in ms:
            out.append(Hole(n, l, float(m), None, energies[(n, l)], ((0.0, m, 1.0),), 2 if (mirror and m > 0) else 1))
    return out


def _spin_orbital_hole(n: int, l: int, j: float, mj: float, eps: float) -> Hole:
    comps = []
    for sig in (0.5, -0.5):
        m = mj - sig
        mi = int(round(m))
        w = clebsch_gordan(l, m, 0.5, sig, j, mj) if abs(mi) <= l else 0.0
        comps.append((sig, mi, float(w)))
    return Hole(n, l, float(mj), float(j), eps, tuple(comps), 1)


def _so_energy(eps: float, l: int, j: float, delta: float) -> float:
    if l == 0:
        return eps
    return eps + (delta * l / (2 * l + 1) if j > l else -delta * (l + 1) / (2 * l + 1))


def _rmul(Z: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Z @ M for complex Z and real M as one real product (numpy would otherwise copy M to complex on every call); a
    complex M (the scaled basis of ECS) is the plain product."""
    if np.iscomplexobj(M):
        return np.asarray(Z @ M)
    out = np.stack([Z.real, Z.imag]) @ M
    return np.asarray(out[0] + 1j * out[1])


class _CISHamiltonian(FieldHamiltonian):
    """H0 + E(t) Z with the fused, batched product of the engine (one pass of grid transforms per product)."""
    engine: Any = None

    def combination(self, w0: float, wf: Sequence[float]) -> Callable[[np.ndarray], np.ndarray]:
        wz = complex(wf[0]) if len(wf) else 0.0
        eng = self.engine

        def mv(x: np.ndarray) -> np.ndarray:
            self.calls["matvec"] += 1
            return np.asarray(eng.apply(np.asarray(x, complex)[None, :], float(w0), wz)[0])
        return mv


@dataclass
class _Channel:
    hole: int                 # index into the stored holes
    sigma: float
    m: int
    mu: int                   # multiplicity (mirror)
    waves: tuple[int, ...]



def _spectral_weights(Hm: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The eigenvalues lam and right eigenvectors V of a diagonalizable ``Hm``, y = V^-1 d and the weights
    p_k = (d^T V)_k y_k,
    so that d^T (Hm - z)^-1 d = sum_k p_k / (lam_k - z).  With V^-1 the weights do not depend on the basis that ``eig``
    returns within a degenerate (or nearly degenerate) eigenvalue; the c-normalization v^T v = 1 of a complex symmetric
    matrix assumes v_j^T v_k = 0, which holds only between distinct eigenvalues (the hole-resolved cross-sections of
    argon's spin-orbit TDCIS moved by 1e-4 between thread counts with it)."""
    lam, V = eig(Hm)
    y = lu_solve(lu_factor(V), d)
    return lam, V, y, (d @ V) * y


class TDCIS:
    """The TDCIS engine (see the module docstring).

    ``reference``: an :class:`~ultrafastq.manybody.hartree_fock.HFAtom` (or a
    :class:`~ultrafastq.manybody.hartree_fock.CentralPotentialReference`).  ``holes``: the active subshells (n, l), all
    m (or all j, m_j); ``hole_states`` instead lists explicit holes, (n, l, m) for the singlet and (n, l, j, m_j) for spin
    orbitals (no mirror).  ``l_max``: the largest particle partial wave; ``parity`` +-1 keeps only the waves with
    (-1)^(l + l_hole) = parity (-1 for one-photon response).  ``e_cut``: the energy cutoff of the particle basis
    (hartree; None keeps all).  ``cap``: None, a callable W(r) >= 0, or (r_abs, eta, power) for eta (r - r_abs)^power.
    ``splitting``: {(n, l): Delta} for spin orbitals.  ``truncate``: (r_cut, width) switches off the coupling potentials'
    tails for tSURFF.  ``gauge``: ``"length"`` (E(t) Z, default) or ``"velocity"`` (A(t) P).  ``ecs``: exterior complex
    scaling of the particle beyond ``R0`` (velocity gauge, no CAP; keys R0, theta = 0.3, n_inf = 20, alpha = 0.5)."""

    def __init__(self, reference: Any, holes: Optional[Sequence[tuple[int, int]]] = None, *, hole_states: Optional[Sequence[tuple[float, ...]]] = None,
                 l_max: int = 3, coupling: str = "full", spin: str = "singlet", splitting: Optional[dict[tuple[int, int], float]] = None,
                 e_cut: Optional[float] = None, cap: Any = None, mirror: bool = True, parity: Optional[int] = None,
                 truncate: Optional[tuple[float, float]] = None, gauge: str = "length",
                 ecs: Optional[dict[str, float]] = None) -> None:
        if gauge not in ("length", "velocity"):
            raise ValueError("gauge must be 'length' or 'velocity'")
        self.gauge = gauge
        self.e_cut = None if e_cut is None else float(e_cut)            # the particle basis's cutoff
        if ecs is not None and (gauge != "velocity" or cap is not None or truncate is not None):
            raise ValueError("exterior complex scaling needs the velocity gauge, no CAP and no truncation")
        if coupling not in COUPLINGS:
            raise ValueError(f"coupling must be one of {COUPLINGS}")
        if spin not in ("singlet", "spin_orbital"):
            raise ValueError("spin must be 'singlet' or 'spin_orbital'")
        self.ref, self.grid = reference, reference.grid
        g: FEDVRGrid = self.grid
        self.r, self.N = g.r, int(g.n)
        self.zc: np.ndarray = g.r                              # the particle's radial coordinate (complex with ECS)
        self.ecs: Optional[dict[str, float]] = None
        self.inner: Any = slice(None)
        if ecs is not None:
            self._setup_ecs(dict(ecs))
        self.coupling, self.spin, self.l_max = coupling, spin, int(l_max)
        self.f0 = math.sqrt(2.0) if spin == "singlet" else 1.0
        self.fd = 2.0 if spin == "singlet" else 1.0
        self.truncate = truncate
        # --- the basis: eigenvectors of F_l, occupied ones first (they replace the reference orbitals: exactly orthogonal)
        self.occ_vec: dict[tuple[int, int], np.ndarray] = {}
        self.occ_eps: dict[tuple[int, int], float] = {}
        self.U: dict[int, np.ndarray] = {}
        self.eps: dict[int, np.ndarray] = {}
        for l in range(self.l_max + 1):
            ns = reference.occupied(l)
            k = len(ns)
            if self.ecs is not None:
                e, v = self._ecs_eigenpairs(l, e_cut)
            else:
                F = np.asarray(reference.fock_matrix(l))
                if e_cut is None:
                    e, v = eigh(F)
                else:
                    e, v = eigh(F, subset_by_value=[-np.inf, float(e_cut)])
            for i, n in enumerate(ns):
                orb = self._padded(reference.orbitals[(n, l)])
                c = v[:, i] * np.sign(float(np.real(v[:, i] @ orb)))
                ov = float(np.real(c @ orb))
                if ov < 1 - 1e-6:
                    raise ValueError(f"the reference orbital ({n}, {l}) is not an eigenvector of its Fock matrix (overlap {ov:.8f})")
                if self.ecs is not None:
                    if np.max(np.abs(np.imag(c))) > 1e-6 * np.max(np.abs(c)):      # the tail threshold of _padded
                        raise ValueError(f"the occupied orbital ({n}, {l}) reaches the scaled region")
                    c = np.real(c)
                self.occ_vec[(n, l)] = c
                self.occ_eps[(n, l)] = float(np.real(e[i]))
            self.U[l], self.eps[l] = np.ascontiguousarray(v[:, k:]), e[k:]
        self._UT = {l: np.ascontiguousarray(U.T) for l, U in self.U.items()}
        for nl in reference.configuration:          # occupied orbitals of l > l_max (not needed by the basis)
            if nl not in self.occ_vec:
                self.occ_vec[nl] = self._padded(np.asarray(reference.orbitals[nl], float))
                self.occ_eps[nl] = float(reference.energies[nl])
        # --- holes
        if hole_states is not None:
            mirror = False
            self.holes: list[Hole] = []
            for hs in hole_states:
                if spin == "singlet":
                    n, l, m = (int(hs[0]), int(hs[1]), int(hs[2]))
                    self.holes.append(Hole(n, l, float(m), None, self.occ_eps[(n, l)], ((0.0, m, 1.0),), 1))
                else:
                    n, l, j, mj = int(hs[0]), int(hs[1]), float(hs[2]), float(hs[3])
                    d = (splitting or {}).get((n, l), 0.0)
                    self.holes.append(_spin_orbital_hole(n, l, j, mj, _so_energy(self.occ_eps[(n, l)], l, j, d)))
        else:
            if holes is None:
                raise ValueError("give the active subshells (holes) or explicit hole_states")
            if spin == "singlet":
                self.holes = _singlet_holes(reference, holes, mirror, self.occ_eps)
            else:
                mirror = False
                self.holes = []
                for n, l in holes:
                    d = (splitting or {}).get((int(n), int(l)), 0.0)
                    for j in ([l + 0.5, l - 0.5] if l > 0 else [0.5]):
                        for k2 in range(-int(round(2 * j)), int(round(2 * j)) + 1, 2):
                            mj = k2 / 2.0
                            self.holes.append(_spin_orbital_hole(int(n), int(l), j, mj, _so_energy(self.occ_eps[(int(n), int(l))], int(l), j, d)))
        self.mirror = bool(mirror) and spin == "singlet"
        for h in self.holes:
            if (h.n, h.l) not in self.occ_vec:
                raise ValueError(f"({h.n}, {h.l}) is not occupied in the reference")
        # full hole list (mirror images included): (stored index, Hole as seen by the sums)
        self.full: list[tuple[int, Hole]] = []
        for i, h in enumerate(self.holes):
            self.full.append((i, h))
            if self.mirror and h.m > 0:
                mm = -int(h.m)
                self.full.append((i, Hole(h.n, h.l, float(mm), None, h.energy, ((0.0, mm, 1.0),), 1)))
        # --- channels and channel-waves.  Without Coulomb coupling a spin component of zero weight is populated only
        # through the ionic dipole coupling from another hole's component of that spin; otherwise it is dropped.
        zfull = self._hole_dipoles()
        self.channels: list[_Channel] = []
        for i, h in enumerate(self.holes):
            for sig, m, _w in h.components:
                if abs(m) > self.l_max:
                    continue
                if _w == 0.0 and coupling == "none":
                    fed = False
                    for a, (ia, ha) in enumerate(self.full):
                        if ia != i or ha is not h:
                            continue
                        for b, (ib, hb) in enumerate(self.full):
                            wb = [x[2] for x in hb.components if x[0] == sig][0]
                            fed = fed or (ib != i and zfull[b, a] != 0.0 and wb != 0.0)
                    if not fed:
                        continue
                waves = tuple(l for l in range(abs(m), self.l_max + 1) if parity is None or (-1) ** (l + h.l) == parity)
                if waves:
                    self.channels.append(_Channel(i, sig, m, h.multiplicity, waves))
        # channel-waves ordered by l: the amplitudes of one partial wave form one contiguous block (one transform)
        cw = sorted(((c, l) for c, ch in enumerate(self.channels) for l in ch.waves), key=lambda x: (x[1], x[0]))
        self.cw = cw
        self.n_cw = len(cw)
        self.cw_index = {x: i for i, x in enumerate(cw)}
        off = [1]
        for c, l in cw:
            off.append(off[-1] + self.U[l].shape[1])
        self.offsets = np.array(off)
        self.dim = int(off[-1])
        self.cw_l = np.array([l for _, l in cw], int)
        self.cw_hole = np.array([self.channels[c].hole for c, _ in cw], int)
        self.sqmu = np.array([math.sqrt(self.channels[c].mu) for c, _ in cw])
        self.blocks: dict[int, tuple[int, int, int, int]] = {}            # l -> rows r0:r1, state slice s0:s1
        for l in sorted(set(self.cw_l.tolist())):
            rows = np.nonzero(self.cw_l == l)[0]
            self.blocks[l] = (int(rows[0]), int(rows[-1]) + 1, int(self.offsets[rows[0]]), int(self.offsets[rows[-1] + 1]))
        self._pairs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for l, (r0, r1, _, _) in self.blocks.items():
            pr = [(i - r0, j - r0, self.channels[self.cw[i][0]].hole, self.channels[self.cw[j][0]].hole)
                  for i in range(r0, r1) for j in range(r0, r1)
                  if self.channels[self.cw[i][0]].sigma == self.channels[self.cw[j][0]].sigma
                  and self.channels[self.cw[i][0]].m == self.channels[self.cw[j][0]].m]
            pa = np.array(pr, int).reshape(-1, 4)
            self._pairs[l] = (pa[:, 0], pa[:, 1], pa[:, 2], pa[:, 3])
        # diagonal (eps_a - eps_I)
        self.diag = np.zeros(self.dim, complex if self.ecs is not None else float)
        for i, (c, l) in enumerate(cw):
            self.diag[self.offsets[i]: self.offsets[i + 1]] = self.eps[l] - self.holes[self.channels[c].hole].energy
        # hole radial vectors (stored holes)
        self.P = np.array([self.occ_vec[(h.n, h.l)] for h in self.holes])
        # CAP
        self.W = self._cap(cap)
        self.hermitian = self.W is None and self.ecs is None
        # field: z between waves of a channel (grid), sources z phi_I, ionic dipoles; d/dz for the velocity gauge
        self._build_field()
        self._build_velocity()
        # Coulomb coupling
        self.n_in = int(getattr(reference, "n_core", self.N))
        self.n_in = max(self.n_in, inner_points(g, float(self.r[min(self.N - 1, self.n_in)])))
        self.poisson = RadialPoisson(g, self.n_in) if self.n_in < self.N else RadialPoisson(g)
        self._Pcw = np.ascontiguousarray(self.P[self.cw_hole][:, : self.n_in])
        self._build_coupling()
        self.H = _CISHamiltonian(H0=lambda x: self.apply(np.asarray(x, complex)[None, :], 1.0, 0.0)[0],
                                 couplings=(lambda x: self.apply(np.asarray(x, complex)[None, :], 0.0, 1.0)[0],),
                                 fields=(), hermitian=self.hermitian)
        self.H.engine = self
        if self.ecs is not None:
            self.H.krylov = "arnoldi"                  # the scaled eigenbasis is strongly non-normal

    # ------------------------------------------------------------------------------------------------- set-up
    def _setup_ecs(self, ecs: dict[str, float]) -> None:
        """The radial basis of irECS (:class:`~ultrafastq.tdse3d.irecs.ECSRadialBasis`) on the elements of the
        reference grid, scaled beyond R0 (an element boundary), with an infinite element of ``n_inf`` functions."""
        from ..tdse3d.irecs import ECSRadialBasis
        g = self.grid
        R0 = float(ecs["R0"])
        bs = ECSRadialBasis(g.bounds, g.order, R0=R0, theta=float(ecs.get("theta", 0.3)), n_inf=int(ecs.get("n_inf", 20)),
                            alpha=float(ecs.get("alpha", 0.5)))
        i0 = int(np.count_nonzero(g.r < R0 - 1e-12))
        if not (np.allclose(np.real(bs.z[:i0]), g.r[:i0], rtol=0, atol=1e-12) and np.allclose(bs.W[:i0], g.W[:i0], rtol=1e-13, atol=0)):
            raise ValueError("the inner region of the scaled basis does not reproduce the reference grid")
        self.ecs = {"R0": R0, "theta": bs.theta, "n_inf": bs.n_inf, "alpha": bs.alpha}
        self.ebasis, self.i0 = bs, i0
        self.N = int(bs.n)
        self.zc = np.asarray(bs.z)
        self.r = np.real(bs.z)
        self.inner = np.asarray(bs.inner)

    def _padded(self, c: np.ndarray) -> np.ndarray:
        """A coefficient vector of the reference grid on the particle's grid (the scaled basis: zero from R0 on)."""
        c = np.asarray(c, float)
        if self.ecs is None:
            return c
        if np.max(np.abs(c[self.i0:]), initial=0.0) > 1e-6 * np.max(np.abs(c)):
            raise ValueError("an occupied orbital reaches R0: start the complex scaling further out")
        out = np.zeros(self.N)
        out[: self.i0] = c[: self.i0]
        return out

    def _ecs_eigenpairs(self, l: int, e_cut: Optional[float]) -> tuple[np.ndarray, np.ndarray]:
        """Eigenpairs of the complex-symmetric Fock operator on the scaled basis, sorted by Re e and c-normalized
        (v^T v = 1): the reference's local potential inside R0, its analytic continuation outside (-(Z - N_e)/z for an
        atom, the potential's V(z) for one electron), the exchange in the core region."""
        from scipy.linalg import eig as _eig
        bs, ref, i0 = self.ebasis, self.ref, self.i0
        z = self.zc
        V = np.empty(self.N, complex)
        V[:i0] = np.asarray(ref.local_potential(l))[:i0]
        zt = z[i0:]
        cent = l * (l + 1) / (2 * zt**2)
        if hasattr(ref, "potential"):
            V[i0:] = np.asarray(ref.potential.V(zt)) + cent
        else:
            ne = sum(2 * (2 * ll + 1) for _, ll in ref.configuration)
            V[i0:] = (ne - float(ref.Z)) / zt + cent
        F = np.array(bs.T, complex) + np.diag(V)
        if hasattr(ref, "exchange_matrix"):
            nc = int(ref.n_core)
            if nc > i0:
                raise ValueError("the core region reaches R0: start the complex scaling further out")
            F[:nc, :nc] -= np.asarray(ref.exchange_matrix(l))[:nc, :nc]
        e, v = _eig(F)
        order = np.argsort(np.real(e))
        e, v = e[order], v[:, order]
        v = v / np.sqrt(np.sum(v * v, axis=0))[None, :]
        k = len(ref.occupied(l))
        keep = np.ones(e.size, bool) if e_cut is None else (np.real(e) < float(e_cut))
        keep[:k] = True
        return e[keep], v[:, keep]

    def _cap(self, cap: Any) -> Optional[np.ndarray]:
        if cap is None:
            return None
        if callable(cap):
            W = np.asarray(cap(self.r), float)
        else:
            r_abs, eta, pw = float(cap[0]), float(cap[1]), float(cap[2]) if len(cap) > 2 else 2.0
            W = np.where(self.r > r_abs, eta * np.clip(self.r - r_abs, 0.0, None) ** pw, 0.0)
        if np.any(W < 0):
            raise ValueError("the absorbing potential W must be non-negative")
        leak = max(float(np.sum(W * c * c)) for c in self.occ_vec.values())
        if leak > 1e-12:                                     # <phi|W|phi>: the CAP must leave the occupied orbitals alone
            raise ValueError(f"the absorbing potential overlaps the occupied orbitals (<phi|W|phi> = {leak:.1e}); start it further out")
        return W

    def _build_field(self) -> None:
        r = self.r
        # z within a channel: target cw <- source cw (same channel, l' = l +- 1)
        up_t: list[int] = []
        up_s: list[int] = []
        up_c: list[float] = []
        dn_t: list[int] = []
        dn_s: list[int] = []
        dn_c: list[float] = []
        for i, (c, l) in enumerate(self.cw):
            m = self.channels[c].m
            for lp, lt, ls, lc in ((l - 1, dn_t, dn_s, dn_c), (l + 1, up_t, up_s, up_c)):
                j = self.cw_index.get((c, lp))
                if j is not None:
                    lt.append(i)
                    ls.append(j)
                    lc.append(cos_coupling(l, lp, m))
        self._zpairs = [(np.array(t, int), np.array(s, int), np.array(cc)) for t, s, cc in ((up_t, up_s, up_c), (dn_t, dn_s, dn_c)) if t]
        # sources f0 * sqrt(mu) * w * <Y_lm|cos|Y_lI m> U_l^T (r P_I)
        S = np.zeros(self.dim, complex if self.ecs is not None else float)
        for i, (c, l) in enumerate(self.cw):
            ch = self.channels[c]
            h = self.holes[ch.hole]
            w = [x[2] for x in h.components if x[0] == ch.sigma][0]
            cc = cos_coupling(l, h.l, ch.m)
            if w != 0.0 and cc != 0.0:
                S[self.offsets[i]: self.offsets[i + 1]] = self.sqmu[i] * w * cc * (self.U[l].T @ (r * self.P[ch.hole]))
        self.source = S
        # ionic dipoles z_h[J, I] = <phi_J|z|phi_I> over the full holes; stored-channel matrix ZH[c, d]
        zf = self._hole_dipoles()
        self.z_full = zf
        nh = len(self.holes)
        zh = np.zeros((nh, nh))
        for a, (ia, _) in enumerate(self.full):
            if self.full[a][1] is not self.holes[ia]:
                continue                                       # rows: the stored holes themselves
            for b, (ib, _) in enumerate(self.full):
                zh[ia, ib] += zf[b, a]                         # sum over the images J of stored hole ib: <phi_J|z|phi_I>
        self.z_hole = zh                                       # z_hole[I, J] = sum_{J' -> J} <phi_J'|z|phi_I>
        # stored-hole ionic Hamiltonian blocks (exact: images never couple to stored holes of another m)
        self.z_ion = np.array([[zf[self._full_index(i), self._full_index(j)] for j in range(nh)] for i in range(nh)])
        nch = len(self.channels)
        ZH = np.zeros((nch, nch))
        for c, ch in enumerate(self.channels):
            for d, dh in enumerate(self.channels):
                if ch.sigma == dh.sigma:
                    ZH[c, d] = self.z_hole[ch.hole, dh.hole] * math.sqrt(ch.mu / dh.mu)
        self.ZH = ZH
        self._ZH_blocks: dict[int, Optional[np.ndarray]] = {}
        for l, (r0, r1, _, _) in self.blocks.items():
            chans = [self.cw[i][0] for i in range(r0, r1)]
            Zl = ZH[np.ix_(chans, chans)]
            self._ZH_blocks[l] = Zl if np.any(Zl != 0.0) else None

    def _radial_dz(self, u: np.ndarray, l_to: int, l_from: int) -> np.ndarray:
        """The radial part of d/dz from the reduced function u of wave l_from to wave l_to (coefficients)."""
        if l_to == l_from + 1:
            return np.asarray(self._D @ u - (l_from + 1) * u / self.zc)
        if l_to == l_from - 1:
            return np.asarray(self._D @ u + l_from * u / self.zc)
        raise ValueError("d/dz couples l to l +- 1 only")

    def _build_velocity(self) -> None:
        """The real antisymmetric K = d/dz of the CIS space (P = -i K): the radial derivative, the pairs of waves, the
        source K|Phi_0>, the hole matrices."""
        from .hartree_fock import derivative_matrix
        D = np.asarray(self.ebasis.D) if self.ecs is not None else derivative_matrix(self.grid)
        self._D = sp.csr_matrix(np.where(np.abs(D) > 0, D, 0.0))
        tl: list[int] = []
        sl: list[int] = []
        cl: list[float] = []
        hl: list[float] = []
        for i, (c, l) in enumerate(self.cw):
            m = self.channels[c].m
            for lp in (l - 1, l + 1):
                j = self.cw_index.get((c, lp))
                if j is not None:
                    tl.append(i)
                    sl.append(j)
                    cl.append(cos_coupling(l, lp, m))
                    hl.append(-(lp + 1.0) if l == lp + 1 else float(lp))     # d/dr + shift/r from wave lp to l
        self._ppairs = (np.array(tl, int), np.array(sl, int), np.array(cl), np.array(hl)) if tl else None
        S = np.zeros(self.dim, complex if self.ecs is not None else float)
        for i, (c, l) in enumerate(self.cw):
            ch = self.channels[c]
            h = self.holes[ch.hole]
            w = [x[2] for x in h.components if x[0] == ch.sigma][0]
            if w == 0.0 or abs(l - h.l) != 1:
                continue
            v = cos_coupling(l, h.l, ch.m) * self._radial_dz(self.P[ch.hole], l, h.l)
            S[self.offsets[i]: self.offsets[i + 1]] = self.sqmu[i] * w * (self.U[l].T @ v)
        self.source_p = S
        nf = len(self.full)
        df = np.zeros((nf, nf))
        rad: dict[tuple[int, int, int, int], float] = {}
        for a, (ia, ha) in enumerate(self.full):
            for b, (ib, hb) in enumerate(self.full):
                if abs(ha.l - hb.l) != 1:
                    continue
                key = (ha.n, ha.l, hb.n, hb.l)
                if key not in rad:
                    rad[key] = float(np.real(self.occ_vec[(ha.n, ha.l)] @ self._radial_dz(self.occ_vec[(hb.n, hb.l)], ha.l, hb.l)))
                sgn = 0.0
                for (sa, ma, wa) in ha.components:
                    for (sb, mb, wb) in hb.components:
                        if sa == sb and ma == mb:
                            sgn += wa * wb * cos_coupling(ha.l, hb.l, ma)
                df[a, b] = sgn * rad[key]
        self.d_full = df                                       # <phi_a|d/dz|phi_b>, antisymmetric
        nh = len(self.holes)
        dh = np.zeros((nh, nh))
        for a, (ia, _) in enumerate(self.full):
            if self.full[a][1] is not self.holes[ia]:
                continue
            for b, (ib, _) in enumerate(self.full):
                dh[ia, ib] += df[b, a]                         # d_hole[I, J] = sum_{J' -> J} <phi_J'|d/dz|phi_I>
        self.d_hole = dh
        self.d_ion = np.array([[df[self._full_index(i), self._full_index(j)] for j in range(nh)] for i in range(nh)])
        nch = len(self.channels)
        DH = np.zeros((nch, nch))
        for c, ch in enumerate(self.channels):
            for d, dhh in enumerate(self.channels):
                if ch.sigma == dhh.sigma:
                    DH[c, d] = self.d_hole[ch.hole, dhh.hole] * math.sqrt(ch.mu / dhh.mu)
        self._DH_blocks: dict[int, Optional[np.ndarray]] = {}
        for l, (r0, r1, _, _) in self.blocks.items():
            chans = [self.cw[i][0] for i in range(r0, r1)]
            Dl = DH[np.ix_(chans, chans)]
            self._DH_blocks[l] = Dl if np.any(Dl != 0.0) else None

    def _hole_dipoles(self) -> np.ndarray:
        """<phi_a|z|phi_b> over the full hole list (spin-summed)."""
        r = self.r
        nf = len(self.full)
        zf = np.zeros((nf, nf))
        rad: dict[tuple[int, int, int, int], float] = {}
        for a, (ia, ha) in enumerate(self.full):
            for b, (ib, hb) in enumerate(self.full):
                if abs(ha.l - hb.l) != 1:
                    continue
                key = (ha.n, ha.l, hb.n, hb.l)
                if key not in rad:
                    rad[key] = float(np.sum(self.occ_vec[(ha.n, ha.l)] * r * self.occ_vec[(hb.n, hb.l)]))
                s = 0.0
                for (sa, ma, wa) in ha.components:
                    for (sb, mb, wb) in hb.components:
                        if sa == sb and ma == mb:
                            s += wa * wb * cos_coupling(ha.l, hb.l, ma)
                zf[a, b] = s * rad[key]
        return zf

    def _full_index(self, i: int) -> int:
        for a, (ia, h) in enumerate(self.full):
            if ia == i and h is self.holes[i]:
                return a
        raise KeyError(i)

    def _build_coupling(self) -> None:
        self._direct: list[tuple[np.ndarray, list[int], list[int], np.ndarray, np.ndarray]] = []
        self._exch_t: np.ndarray = np.zeros(0, int)
        self._exch_s: np.ndarray = np.zeros(0, int)
        self._exch_V: np.ndarray = np.zeros((0, self.N))
        if self.coupling == "none":
            return
        # direct term f_d J[phi_J^+ chi_J] phi_I: the multipole k of the transition densities, one source group for
        # "full" (every hole, images included), one per stored hole for "intra"
        groups: list[tuple[list[int], list[tuple[int, Hole]]]] = []
        if self.coupling == "full":
            groups.append((list(range(self.n_cw)), self.full))
        else:
            for i, h in enumerate(self.holes):
                groups.append(([k for k in range(self.n_cw) if self.cw_hole[k] == i], [(i, h)]))
        for cws, fulls in groups:
            ks: set[int] = set()
            for _, hJ in fulls:
                for k_cw in cws:
                    lp = int(self.cw_l[k_cw])
                    ks.update(range(abs(hJ.l - lp), hJ.l + lp + 1))
            klist = sorted(ks)
            A = np.zeros((len(klist), len(cws)))            # source factors w_J gaunt(l_J m; k 0; l' m), images summed
            for si, k_cw in enumerate(cws):
                c, lp = self.cw[k_cw]
                ch = self.channels[c]
                for (ia, hJ) in fulls:
                    if ia != ch.hole:
                        continue
                    for (sig, m, w) in hJ.components:
                        if sig == ch.sigma and w != 0.0:
                            for kk, k in enumerate(klist):
                                A[kk, si] += w * gaunt(hJ.l, m, k, 0, lp, m)
            T = np.zeros((len(cws), len(klist)))            # target factors f_d 4 pi/(2k+1) w_I gaunt(l m; k 0; l_I m)
            for ti, k_cw in enumerate(cws):
                c, l = self.cw[k_cw]
                ch = self.channels[c]
                hI = self.holes[ch.hole]
                w = [x[2] for x in hI.components if x[0] == ch.sigma][0]
                if w != 0.0:
                    for kk, k in enumerate(klist):
                        T[ti, kk] = self.fd * 4 * math.pi / (2 * k + 1) * w * gaunt(l, ch.m, k, 0, hI.l, ch.m)
            keep = np.nonzero((np.abs(A).sum(axis=1) > 0) & (np.abs(T).sum(axis=0) > 0))[0]
            if keep.size:
                self._direct.append((np.array([klist[k] for k in keep], int), cws, cws, A[keep], T[:, keep]))
        # exchange term -J[phi_J^+ phi_I] chi_J: the potentials V^k_JI(r) s(r) on the whole grid (their multipole tails
        # included), combined per (target channel-wave, source channel-wave)
        sw = _switch(self.r, self.truncate)
        vk: dict[tuple[int, int, int, int, int], np.ndarray] = {}

        def Vk(hJ: Hole, hI: Hole, k: int) -> np.ndarray:
            key = (hJ.n, hJ.l, hI.n, hI.l, k)
            if key not in vk:
                cJ, cI = self.occ_vec[(hJ.n, hJ.l)], self.occ_vec[(hI.n, hI.l)]
                if self.ecs is None:
                    vk[key] = self.poisson.potential(cJ, cI, k, full=True) * sw
                else:                                    # the multipole tail Q_k / z^(k+1) continued beyond R0
                    ng, i0 = self.grid.n, self.i0
                    Vr = self.poisson.potential(cJ[:ng], cI[:ng], k, full=True)
                    nin = self.n_in
                    Q = float(np.sum(cJ[:nin] * cI[:nin] * self.r[:nin] ** k))
                    out = np.zeros(self.N, complex)
                    out[:i0] = Vr[:i0]
                    out[i0:] = Q / self.zc[i0:] ** (k + 1)
                    vk[key] = out
            return vk[key]
        ts, ss, Vs = [], [], []
        for t_cw in range(self.n_cw):
            c, l = self.cw[t_cw]
            ch = self.channels[c]
            hI = self.holes[ch.hole]
            for s_cw in range(self.n_cw):
                d, lp = self.cw[s_cw]
                dh = self.channels[d]
                if dh.sigma != ch.sigma:
                    continue
                V = np.zeros(self.N, complex if self.ecs is not None else float)
                for (ia, hJ) in self.full:
                    if ia != dh.hole:
                        continue
                    if self.coupling == "intra" and not (ia == ch.hole and hJ is self.holes[ia]):
                        continue
                    mJ = [x[1] for x in hJ.components if x[0] == ch.sigma][0]     # orbital m of J's particle in spin sigma
                    for k in range(abs(hI.l - hJ.l), hI.l + hJ.l + 1):
                        Bk = 0.0
                        for (s1, m1, w1) in hI.components:
                            for (s2, m2, w2) in hJ.components:
                                if s1 == s2 and w1 != 0.0 and w2 != 0.0:
                                    Bk += w1 * w2 * gaunt(hI.l, m1, k, m1 - m2, hJ.l, m2)
                        if Bk == 0.0:
                            continue
                        G2 = gaunt(l, ch.m, k, ch.m - mJ, lp, mJ)
                        if G2 != 0.0:
                            V -= (4 * math.pi / (2 * k + 1)) * Bk * G2 * Vk(hJ, hI, k)
                if np.any(V != 0.0):
                    ts.append(t_cw)
                    ss.append(s_cw)
                    Vs.append(V)
        if ts:
            self._exch_t, self._exch_s, self._exch_V = np.array(ts, int), np.array(ss, int), np.array(Vs)
            self._exch_scatter = sp.csr_matrix((np.ones(len(ts)), (np.array(ts), np.arange(len(ts)))), shape=(self.n_cw, len(ts)))
        elif self.ecs is not None:
            self._exch_V = np.zeros((0, self.N), complex)

    # ---------------------------------------------------------------------------------------------- products
    def apply(self, Y: np.ndarray, w0: complex = 1.0, wz: complex = 0.0, *, operator: Optional[str] = None) -> np.ndarray:
        """w0 H_0 Y + wz V Y for a batch of state vectors Y (B, dim) (the reduced, scaled amplitudes; index 0 is
        alpha_0), V the interaction operator of the gauge (Z, or P = -i K in the velocity gauge) or ``operator``
        (``"z"`` or ``"p"``)."""
        Y = np.asarray(Y, complex)
        B = Y.shape[0]
        out = np.zeros_like(Y)
        op = operator if operator is not None else ("p" if self.gauge == "velocity" else "z")
        if op not in ("z", "p"):
            raise ValueError("operator must be 'z' or 'p'")
        if w0 != 0.0:
            out[:, 1:] += w0 * self.diag[1:] * Y[:, 1:]
        cp = -1j * wz                                            # P = -i K
        if wz != 0.0 and op == "z":
            out[:, 1:] += wz * self.f0 * Y[:, :1] * self.source[None, 1:]
            out[:, 0] += wz * self.f0 * (Y[:, 1:] @ self.source[1:])
            for l, (r0, r1, s0, s1) in self.blocks.items():
                Zl = self._ZH_blocks[l]
                if Zl is not None:
                    Yl = Y[:, s0:s1].reshape(B, r1 - r0, -1)
                    out[:, s0:s1] -= wz * np.einsum("cd,bdn->bcn", Zl, Yl).reshape(B, -1)
        elif wz != 0.0:
            out[:, 1:] += cp * self.f0 * Y[:, :1] * self.source_p[None, 1:]
            out[:, 0] -= cp * self.f0 * (Y[:, 1:] @ self.source_p[1:])            # K is antisymmetric
            for l, (r0, r1, s0, s1) in self.blocks.items():
                Dl = self._DH_blocks[l]
                if Dl is not None:
                    Yl = Y[:, s0:s1].reshape(B, r1 - r0, -1)
                    out[:, s0:s1] -= cp * np.einsum("cd,bdn->bcn", Dl, Yl).reshape(B, -1)
        field_grid = bool(self._zpairs) if op == "z" else self._ppairs is not None
        grid_terms = (w0 != 0.0 and (self.W is not None or self.coupling != "none")) or (wz != 0.0 and field_grid)
        if not grid_terms:
            return out
        X = np.empty((B, self.n_cw, self.N), complex)
        for l, (r0, r1, s0, s1) in self.blocks.items():
            X[:, r0:r1, :] = _rmul(Y[:, s0:s1].reshape(B, r1 - r0, -1) / self.sqmu[r0:r1, None], self._UT[l])
        G = np.zeros_like(X)
        if w0 != 0.0:
            if self.W is not None:
                G += (-1j * w0) * self.W * X
            if self.coupling != "none":
                self._coupling(X, G, w0)
        if wz != 0.0 and op == "z":
            for t, s_, cc in self._zpairs:
                G[:, t, :] += (wz * cc)[None, :, None] * self.zc * X[:, s_, :]
        elif wz != 0.0 and self._ppairs is not None:
            tp, spp, ccp, shp = self._ppairs
            XD = np.asarray((self._D @ X.reshape(-1, self.N).T).T).reshape(X.shape)
            np.add.at(G, cast(Any, (slice(None), tp)), (cp * ccp)[None, :, None]   # cast: NumPy 2.5's stub of at() takes no slice
                      * (XD[:, spp, :] + shp[None, :, None] * X[:, spp, :] / self.zc))
        for l, (r0, r1, s0, s1) in self.blocks.items():
            out[:, s0:s1] += (_rmul(G[:, r0:r1, :], self.U[l]) * self.sqmu[r0:r1, None]).reshape(B, -1)
        return out

    def _coupling(self, X: np.ndarray, G: np.ndarray, w0: complex) -> None:
        nin = self.n_in
        if self._direct:
            PX = self._Pcw[None, :, :] * X[:, :, :nin]
            for ks, src, tgt, A, T in self._direct:
                rho = np.einsum("ks,bsn->bkn", A, PX[:, src, :])
                V = self.poisson.potentials(rho, ks)
                G[:, tgt, :nin] += w0 * np.einsum("tk,bkn->btn", T, V) * self._Pcw[tgt][None, :, :]
        if self._exch_t.size:
            B = X.shape[0]
            C = self._exch_V[None, :, :] * X[:, self._exch_s, :]
            add = self._exch_scatter @ C.transpose(1, 0, 2).reshape(len(self._exch_t), -1)
            G += w0 * np.asarray(add).reshape(self.n_cw, B, self.N).transpose(1, 0, 2)

    # --------------------------------------------------------------------------------------------- states
    def ground_state(self) -> np.ndarray:
        """alpha_0 = 1, no particle."""
        y = np.zeros(self.dim, complex)
        y[0] = 1.0
        return y

    def excitation_vector(self, form: str = "length") -> np.ndarray:
        """d = Z |Phi_0> in the reduced amplitudes (real; zero alpha_0 component); ``form="velocity"`` gives instead
        f_0 <a|d/dz|i> (P_z |Phi_0> = -i times it), with d/dz (u/r Y_lm) = c_lm (u' - (l+1)u/r)/r Y_l+1,m +
        c_l-1,m (u' + l u/r)/r Y_l-1,m on the reduced radial functions."""
        dt_ = complex if self.ecs is not None else float
        if form == "length":
            return np.asarray(self.f0 * self.source, dt_)
        if form != "velocity":
            raise ValueError("form must be 'length' or 'velocity'")
        return np.asarray(self.f0 * self.source_p, dt_)

    def amplitudes(self, y: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
        """The unscaled amplitudes alpha_{I sigma l} (per channel-wave (channel, l)) of the particle orbitals."""
        return {cwk: np.asarray(y[self.offsets[i]: self.offsets[i + 1]] / self.sqmu[i]) for i, cwk in enumerate(self.cw)}

    def radial_functions(self, y: np.ndarray) -> np.ndarray:
        """The particle partial waves u_{I sigma l}(r_a) sqrt(W_a) (unscaled), shape (channel-waves, N)."""
        X = np.empty((self.n_cw, self.N), complex)
        for l, (r0, r1, s0, s1) in self.blocks.items():
            X[r0:r1, :] = _rmul(np.asarray(y[s0:s1], complex).reshape(r1 - r0, -1) / self.sqmu[r0:r1, None], self._UT[l])
        return X

    # ---------------------------------------------------------------------------------------- observables
    def norm(self, y: np.ndarray) -> float:
        """<Psi|Psi> (with ECS: of the inner region r < R0, where the scaled state is the physical one)."""
        if self.ecs is None:
            return float(np.real(np.vdot(y, y)))
        X = self.radial_functions(y)[:, self.inner]
        mu = np.array([self.channels[c].mu for c, _ in self.cw], float)
        return float(abs(y[0]) ** 2 + np.sum(mu * np.sum(np.abs(X) ** 2, axis=1)))

    def dipole(self, y: np.ndarray) -> float:
        """<Psi|Z|Psi> (the electron coordinates summed; minus the dipole moment; with ECS the inner region's, from
        :meth:`dipole_formula`)."""
        if self.ecs is not None:
            return self.dipole_formula(y)
        return float(np.real(np.vdot(y, self.apply(y[None, :], 0.0, 1.0, operator="z")[0])))

    def momentum(self, y: np.ndarray) -> float:
        """<Psi|P|Psi>, P the summed canonical momenta p_z (the velocity gauge's interaction operator; not defined on
        the inner region alone with ECS: NaN)."""
        if self.ecs is not None:
            return float("nan")
        return float(np.real(np.vdot(y, self.apply(y[None, :], 0.0, 1.0, operator="p")[0])))

    def dipole_velocity(self, y: np.ndarray, A: float = 0.0) -> float:
        """d<Z>/dt = 2 Im <Z Psi|H Psi> (exact within CIS; in the length gauge the field term drops out, in the
        velocity gauge it is A(t) 2 Im <Z Psi|P Psi>, ``A`` the vector potential at the time of the state)."""
        Zy = self.apply(y[None, :], 0.0, 1.0, operator="z")[0]
        Hy = self.apply(y[None, :], 1.0, 0.0)[0]
        if self.gauge == "velocity" and A != 0.0:
            Hy = Hy + float(A) * self.apply(y[None, :], 0.0, 1.0, operator="p")[0]
        return float(2 * np.imag(np.vdot(Zy, Hy)))

    def _hole_matrix(self, grams: dict[int, np.ndarray]) -> np.ndarray:
        """sum over the waves of <x_J|x_I> (``grams[l][a, b]`` = <x_a|x_b> within block l) into an (I, J) hole matrix,
        for channel pairs of the same spin component and m."""
        nh = len(self.holes)
        M = np.zeros((nh, nh), complex)
        for l, Gm in grams.items():
            ii, jj, hi, hj = self._pairs[l]
            np.add.at(M, (hi, hj), Gm[jj, ii])
        return M

    def ion_density_matrix(self, y: np.ndarray) -> np.ndarray:
        """rho_IJ = <chi_J|chi_I> over the stored holes (unscaled; with ``mirror`` the block of the images -m equals it
        and they do not cohere with the stored holes of m != 0)."""
        grams = {}
        if self.ecs is not None:                          # overlaps of the inner region
            X = self.radial_functions(y)[:, self.inner]
            for l, (r0, r1, _, _) in self.blocks.items():
                grams[l] = np.conj(X[r0:r1]) @ X[r0:r1].T
            return self._hole_matrix(grams)
        for l, (r0, r1, s0, s1) in self.blocks.items():
            A = np.asarray(y[s0:s1]).reshape(r1 - r0, -1) / self.sqmu[r0:r1, None]
            grams[l] = np.conj(A) @ A.T
        return self._hole_matrix(grams)

    def absorption_rate_matrix(self, y: np.ndarray) -> np.ndarray:
        """S_IJ = 2 <chi_J|W|chi_I>: the rate at which the CAP removes the ionic coherence (zero without a CAP)."""
        if self.W is None:
            nh = len(self.holes)
            return np.zeros((nh, nh), complex)
        X = self.radial_functions(y)
        grams = {}
        for l, (r0, r1, _, _) in self.blocks.items():
            Xl = X[r0:r1]
            grams[l] = 2 * np.conj(Xl) @ (self.W * Xl).T
        return self._hole_matrix(grams)

    def hole_populations(self, y: np.ndarray) -> dict[str, float]:
        """<chi_I|chi_I> per hole, the mirror images added (labels of :class:`Hole`)."""
        rho = self.ion_density_matrix(y)
        return {h.label: float(np.real(rho[i, i])) * h.multiplicity for i, h in enumerate(self.holes)}

    def dipole_pieces(self, y: np.ndarray) -> dict[str, Any]:
        """The pieces of :func:`cis_dipole_expectation` over the full hole list (images included), from the particle
        functions on the grid: <phi_a|z|chi_a>, <chi_a|z|chi_a>, <phi_b|z|phi_a> and <chi_a|chi_b>."""
        X = self.radial_functions(y)
        r = self.r
        if self.ecs is not None:                          # the inner region, where the scaled state is physical
            X, r = X[:, self.inner], self.r[self.inner]
        P = self.P[:, self.inner] if self.ecs is not None else self.P
        nf = len(self.full)
        waves: dict[tuple[int, float], dict[int, int]] = {}
        for i, (c, l) in enumerate(self.cw):
            ch = self.channels[c]
            waves.setdefault((ch.hole, ch.sigma), {})[l] = i
        pzc = np.zeros(nf, complex)
        czc = np.zeros(nf, complex)
        ov = np.zeros((nf, nf), complex)
        for a, (ia, ha) in enumerate(self.full):
            for (sig, m, w) in ha.components:
                wl = waves.get((ia, sig), {})
                for l, i in wl.items():
                    pzc[a] += w * cos_coupling(ha.l, l, m) * np.sum(P[ia] * r * X[i])
                    for lp, j in wl.items():
                        czc[a] += cos_coupling(l, lp, m) * np.vdot(X[i], r * X[j])
                for b, (ib, hb) in enumerate(self.full):
                    mb = [x[1] for x in hb.components if x[0] == sig][0]
                    if mb != m:
                        continue
                    wb = waves.get((ib, sig), {})
                    for l, i in wl.items():
                        if l in wb:
                            ov[a, b] += np.vdot(X[i], X[wb[l]])
        return {"alpha0": y[0], "phi_z_chi": pzc, "chi_z_chi": czc, "z_holes": self.z_full, "overlaps": ov}

    def dipole_formula(self, y: np.ndarray) -> float:
        """<Psi|Z|Psi> from :func:`cis_dipole_expectation` (the explicit CIS expression)."""
        p = self.dipole_pieces(y)
        return cis_dipole_expectation(p["alpha0"], p["phi_z_chi"], p["chi_z_chi"], p["z_holes"], p["overlaps"], spin=self.spin)

    # ---------------------------------------------------------------------------------------- propagation
    def surface_rows(self, R: float) -> tuple[np.ndarray, np.ndarray]:
        """Row vectors that give u(R) and du/dr(R) of every channel-wave from its unscaled amplitudes (R strictly inside an
        element)."""
        if self.ecs is not None:
            raise NotImplementedError("surface records with exterior complex scaling")
        g = self.grid
        b = g.bounds
        e = int(np.searchsorted(b, R) - 1)
        if e < 0 or e >= b.size - 1 or not (b[e] < R < b[e + 1]):
            raise ValueError("the surface must lie strictly inside an element of the grid")
        x, _ = _gauss_lobatto(g.order)
        h = 0.5 * (b[e + 1] - b[e])
        xr = (R - b[e]) / h - 1.0
        n = x.size
        u = np.ones(n)
        up = np.zeros(n)
        for j in range(n):
            others = [k for k in range(n) if k != j]
            den = np.prod([x[j] - x[k] for k in others])
            u[j] = np.prod([xr - x[k] for k in others]) / den
            up[j] = sum(np.prod([xr - x[k] for k in others if k != i]) for i in others) / den
        idx = e * (n - 1) + np.arange(n) - 1
        ok = (idx >= 0) & (idx < g.n)
        rows_v = np.zeros((self.n_cw, max(self.U[l].shape[1] for l in self.U)))
        rows_d = np.zeros_like(rows_v)
        for i, (_, l) in enumerate(self.cw):
            Ul = self.U[l][idx[ok], :] / np.sqrt(g.W[idx[ok]])[:, None]
            rows_v[i, : Ul.shape[1]] = u[ok] @ Ul
            rows_d[i, : Ul.shape[1]] = (up[ok] / h) @ Ul
        return rows_v, rows_d

    def run(self, pulse: Any, t: Sequence[float], *, scheme: str = "cfm4", tol: float = 1e-11, m_max: int = 40,
            observe_every: int = 1, y0: Optional[np.ndarray] = None, surface: Optional[float] = None,
            velocity: bool = False) -> dict[str, Any]:
        """Propagate from ``y0`` (default the Hartree-Fock ground state) over the step grid ``t`` (one CFM4 step per
        interval) in the field ``pulse`` (an object with ``field(t)``, or a function of t).  Records at every
        ``observe_every``-th node: the dipole, its derivative (``velocity``), the norm, |alpha_0|^2 and the hole
        populations; at the end the ion density matrix with the absorbed coherence (``ion_density_matrix``, its in-box
        part ``ion_density_matrix_box``).  ``surface=R`` records the channel values u(R), du/dr(R) at every step and the
        ionic propagator, for :func:`channel_spectra`.  In the velocity gauge the field is the pulse's
        ``vector_potential`` (else A = -int E dt by Gauss-Legendre panels on the step grid, cubic-spline interpolated),
        and the canonical momentum <P> is recorded as ``momentum``."""
        Ef = pulse.field if hasattr(pulse, "field") else pulse
        if self.ecs is not None and velocity:
            raise ValueError("the dipole derivative is not available with exterior complex scaling")

        def Et(x: float) -> float:
            return float(np.asarray(Ef(np.array([x])), float).ravel()[0])
        velocity_gauge = self.gauge == "velocity"
        At = self._vector_potential(pulse, np.asarray(t, float)) if velocity_gauge else None
        self.H.fields = (At,) if At is not None else (Et,)
        Fc = At if At is not None else Et                              # the coefficient of the interaction operator
        self.H.hermitian = self.hermitian
        tt = np.asarray(t, float)
        y = self.ground_state() if y0 is None else np.asarray(y0, complex).copy()
        nh = len(self.holes)
        obs_t, dip, vel, nrm, p0, pops, mom = [], [], [], [], [], [], []
        Uion = np.eye(nh, dtype=complex)
        rho_abs_I = np.zeros((nh, nh), complex)               # interaction picture: int U^+ S U dt
        Hion0 = -np.diag([h.energy for h in self.holes]).astype(complex)
        Vion = (1j * self.d_ion) if velocity_gauge else self.z_ion.astype(complex)   # H_ion = H_ion0 - F(t) V_ion

        S_abs = self.absorption_rate_matrix
        rec: Optional[dict[str, Any]] = None
        if surface is not None:
            rv, rd = self.surface_rows(float(surface))
            rec = {"R": float(surface), "t": [], "phi": [], "dphi": [], "U": [], "E": []}

        def record_surface(tk: float, yy: np.ndarray, U: np.ndarray) -> None:
            assert rec is not None
            v = np.zeros(self.n_cw, complex)
            dv = np.zeros(self.n_cw, complex)
            for i in range(self.n_cw):
                a = yy[self.offsets[i]: self.offsets[i + 1]] / self.sqmu[i]
                v[i] = rv[i, : a.size] @ a
                dv[i] = rd[i, : a.size] @ a
            rec["t"].append(tk)
            rec["phi"].append(v)
            rec["dphi"].append(dv)
            rec["U"].append(U.copy())
            rec["E"].append(Et(tk))
            if At is not None:
                rec.setdefault("A", []).append(At(tk))

        def observe(k: int, yy: np.ndarray) -> None:
            obs_t.append(tt[k])
            dip.append(self.dipole(yy))
            if velocity_gauge:
                mom.append(self.momentum(yy))
            if velocity:
                vel.append(self.dipole_velocity(yy, Fc(tt[k]) if velocity_gauge else 0.0))
            nrm.append(self.norm(yy))
            p0.append(float(abs(yy[0]) ** 2))
            rho = self.ion_density_matrix(yy)
            pops.append(np.real(np.diag(rho)) * np.array([h.multiplicity for h in self.holes]))
        observe(0, y)
        S_prev = S_abs(y)
        if rec is not None:
            record_surface(tt[0], y, Uion)
        nmv = 0
        kb = 0.0
        a1 = (3.0 - 2.0 * math.sqrt(3.0)) / 12.0
        a2 = (3.0 + 2.0 * math.sqrt(3.0)) / 12.0
        c1, c2 = 0.5 - math.sqrt(3.0) / 6.0, 0.5 + math.sqrt(3.0) / 6.0
        for k in range(tt.size - 1):
            dt = float(tt[k + 1] - tt[k])
            y, e, n = magnus_step(self.H, y, float(tt[k]), dt, scheme, tol=tol, m_max=m_max)
            nmv += n
            kb += e
            if scheme == "cfm4":                                       # the ion with the same Gauss points
                E1, E2 = Fc(tt[k] + c1 * dt), Fc(tt[k] + c2 * dt)
                U_new = (expm(-1j * dt * (0.5 * Hion0 - (a1 * E1 + a2 * E2) * Vion))
                         @ expm(-1j * dt * (0.5 * Hion0 - (a2 * E1 + a1 * E2) * Vion)) @ Uion)
            else:
                U_new = expm(-1j * dt * (Hion0 - Fc(tt[k] + 0.5 * dt) * Vion)) @ Uion
            S_new = S_abs(y)
            if self.W is not None:
                rho_abs_I += 0.5 * dt * (Uion.conj().T @ S_prev @ Uion + U_new.conj().T @ S_new @ U_new)
            Uion, S_prev = U_new, S_new
            if rec is not None:
                record_surface(tt[k + 1], y, Uion)
            if (k + 1) % int(observe_every) == 0 or k + 1 == tt.size - 1:
                observe(k + 1, y)
        rho_box = self.ion_density_matrix(y)
        rho_abs = Uion @ rho_abs_I @ Uion.conj().T
        out: dict[str, Any] = {"t": np.array(obs_t), "dipole": np.array(dip), "norm": np.array(nrm), "ground_population": np.array(p0),
                               "hole_populations": np.array(pops), "hole_labels": [h.label for h in self.holes], "state": y,
                               "ion_density_matrix_box": rho_box, "ion_density_matrix_absorbed": rho_abs,
                               "ion_density_matrix": rho_box + rho_abs, "ionic_propagator": Uion, "matvecs": nmv,
                               "krylov_error_bound": kb, "scheme": scheme}
        if velocity:
            out["dipole_velocity"] = np.array(vel)
        if velocity_gauge:
            out["momentum"] = np.array(mom)
            out["gauge"] = "velocity"
        if rec is not None:
            out["surface"] = self._surface_records(rec, pulse)
        return out

    @staticmethod
    def _vector_potential(pulse: Any, t: np.ndarray) -> Callable[[float], float]:
        """A(t) of the pulse: its ``vector_potential``, or -int_{t_0}^t E by 8-point Gauss-Legendre panels on the step
        grid (cubic spline between the nodes)."""
        if hasattr(pulse, "vector_potential"):
            Af = pulse.vector_potential

            def A(x: float) -> float:
                return float(np.asarray(Af(np.array([x])), float).ravel()[0])
            return A
        from scipy.interpolate import CubicSpline
        Ef = pulse.field if hasattr(pulse, "field") else pulse
        xg, wg = np.polynomial.legendre.leggauss(8)
        a, b = t[:-1], t[1:]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        nodes = mid[:, None] + half[:, None] * xg[None, :]
        vals = np.asarray(Ef(nodes.ravel()), float).reshape(nodes.shape)
        inc = (vals * wg[None, :]).sum(axis=1) * half
        Av = -np.concatenate([[0.0], np.cumsum(inc)])
        cs = CubicSpline(t, Av)
        return lambda x: float(cs(float(x)))

    def _surface_records(self, rec: dict[str, Any], pulse: Any) -> dict[str, Any]:
        t = np.array(rec["t"])
        if "A" in rec:
            A = np.asarray(rec["A"], float)
        elif hasattr(pulse, "vector_potential"):
            A = np.asarray(pulse.vector_potential(t), float)
        else:
            E = np.array(rec["E"])
            A = -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * np.diff(t))])
        phi, dphi = np.array(rec["phi"]), np.array(rec["dphi"])
        chans = []
        for c, ch in enumerate(self.channels):
            rows = [i for i, (cc, _) in enumerate(self.cw) if cc == c]
            chans.append({"hole": ch.hole, "label": self.holes[ch.hole].label, "sigma": ch.sigma, "m": ch.m,
                          "multiplicity": ch.mu, "l_values": np.array([self.cw[i][1] for i in rows]),
                          "phi": phi[:, rows], "dphi": dphi[:, rows]})
        return {"R": rec["R"], "t": t, "A": A, "U": np.array(rec["U"]), "channels": chans,
                "energies": np.array([h.energy for h in self.holes]), "labels": [h.label for h in self.holes],
                "gauge": self.gauge}

    # ---------------------------------------------------------------------------------------- linear response
    def hamiltonian_matrix(self, batch: int = 256) -> np.ndarray:
        """The dense field-free H_0 on the excited amplitudes (dim - 1 square; complex symmetric with a CAP)."""
        M = self.dim - 1
        H = np.zeros((M, M), complex)
        for a in range(0, M, int(batch)):
            b = min(M, a + int(batch))
            Y = np.zeros((b - a, self.dim), complex)
            Y[np.arange(b - a), 1 + np.arange(a, b)] = 1.0
            H[:, a:b] = self.apply(Y, 1.0, 0.0)[:, 1:].T
        return H

    def polarizability(self, omegas: npt.ArrayLike, *, method: str = "eig", H: Optional[np.ndarray] = None, form: str = "length") -> np.ndarray:
        """alpha(omega) = d^T (H_0 - omega)^-1 d + conj(d^T (H_0 + omega)^-1 d) (a.u.; d = Z|Phi_0>), from the
        eigenvectors of the dense H_0 (``"eig"``) or one LU solve per frequency (``"solve"``); ``form="velocity"`` gives
        the momentum response alpha_pp with d = <a|d/dz|i> (:meth:`excitation_vector`)."""
        w = np.asarray(omegas, float)
        Hm = self.hamiltonian_matrix() if H is None else H
        d = self.excitation_vector(form)[1:].astype(complex)
        if method == "solve":
            out = np.zeros(w.size, complex)
            I = np.eye(Hm.shape[0])
            for i, om in enumerate(w):
                x = lu_solve(lu_factor(Hm - om * I), d)
                xm = lu_solve(lu_factor(Hm + om * I), d)
                out[i] = d @ x + np.conj(d @ xm)
            return out
        if self.hermitian:
            lam, V = eigh(Hm.real)
            p = (V.T @ d.real) ** 2
            return np.asarray((p[None, :] / (lam[None, :] - w[:, None])).sum(axis=1) + (p[None, :] / (lam[None, :] + w[:, None])).sum(axis=1), complex)
        lam, V, _, p = _spectral_weights(Hm, d)
        res = (p[None, :] / (lam[None, :] - w[:, None])).sum(axis=1)
        anti = np.conj((p[None, :] / (lam[None, :] + w[:, None])).sum(axis=1))
        return np.asarray(res + anti)

    def cross_section(self, omegas: npt.ArrayLike, *, form: str = "length", **kw: Any) -> dict[str, np.ndarray]:
        """The photoabsorption cross-section sigma = 4 pi alpha omega Im alpha(omega) (length form) or
        (4 pi alpha/omega) Im alpha_pp(omega) (velocity form; ``sigma`` in a_0^2, ``sigma_mb`` in Mb) and the
        polarizability; keyword arguments go to :meth:`polarizability`.  The two forms agree for exact eigenstates of a
        local Hamiltonian; CIS is not gauge invariant, and their difference measures the truncation of the CI space."""
        w = np.asarray(omegas, float)
        a = self.polarizability(w, form=form, **kw)
        s = 4 * math.pi * FINE_STRUCTURE * (w if form == "length" else 1.0 / w) * np.imag(a)
        return {"omega": w, "alpha": a, "sigma": s, "sigma_mb": s * AU_MEGABARN}

    def partial_cross_sections(self, omegas: Sequence[float], *, H: Optional[np.ndarray] = None, method: str = "eig",
                               form: str = "length") -> dict[str, Any]:
        """Hole-resolved photoionization cross-sections from the flux into the CAP: with x = (H_0 - omega)^-1 d and d
        real, Im d^T x = <x|W|x> exactly, and its channel parts <x_I|W|x_I> split the (resonant) cross-section
        4 pi alpha omega Im alpha by the hole left behind (mirror images included).  Returns ``sigma`` per subshell label
        (n l) and per hole, their total (``sigma_total``, equal to ``sigma_resonant``), the cross-section of the full
        polarizability (``sigma_resolvent``, with the anti-resonant term) and ``sigma_mb`` versions (Mb); needs a CAP.
        ``method``: ``"eig"`` (one eigendecomposition for all frequencies; the identity then holds to the
        decomposition's accuracy) or ``"solve"`` (one LU per frequency; exact to round-off)."""
        if self.W is None:
            raise ValueError("partial cross-sections need an absorbing potential")
        w = np.asarray(omegas, float)
        Hm = self.hamiltonian_matrix() if H is None else H
        d = self.excitation_vector(form)[1:].astype(complex)
        Wl = {l: self.U[l].T @ (self.W[:, None] * self.U[l]) for l in self.blocks}
        nh = len(self.holes)
        part = np.zeros((w.size, nh))
        resonant = np.zeros(w.size, complex)
        anti = np.zeros(w.size, complex)
        if method == "eig":
            lam, V, Vd, p2 = _spectral_weights(Hm, d)            # x = V (lam - omega)^-1 V^-1 d
            resonant = (p2[None, :] / (lam[None, :] - w[:, None])).sum(axis=1)
            anti = np.conj((p2[None, :] / (lam[None, :] + w[:, None])).sum(axis=1))
        elif method != "solve":
            raise ValueError("method must be 'eig' or 'solve'")
        I_M = np.eye(Hm.shape[0])
        for i, om in enumerate(w):
            if method == "eig":
                xs = V @ (Vd / (lam - om))
            else:
                xs = lu_solve(lu_factor(Hm - om * I_M), d)
                resonant[i] = d @ xs
                anti[i] = np.conj(d @ lu_solve(lu_factor(Hm + om * I_M), d))
            x = np.concatenate([[0.0], xs])
            for l, (r0, r1, s0, s1) in self.blocks.items():
                X = x[s0:s1].reshape(r1 - r0, -1)
                vals = np.real(np.einsum("ca,ab,cb->c", np.conj(X), Wl[l], X))
                np.add.at(part[i], self.cw_hole[r0:r1], vals)
        pref = 4 * math.pi * FINE_STRUCTURE * (w if form == "length" else 1.0 / w)
        alpha = resonant + anti
        per_hole = {h.label: pref * part[:, i] for i, h in enumerate(self.holes)}
        shells: dict[str, np.ndarray] = {}
        for i, h in enumerate(self.holes):
            lab = f"{h.n}{'spdfghik'[h.l]}" + ("" if h.j is None else f"{int(round(2 * h.j))}/2")
            shells[lab] = shells.get(lab, 0.0) + pref * part[:, i]
        tot = pref * part.sum(axis=1)
        s_res = pref * np.imag(alpha)
        return {"omega": w, "sigma": shells, "sigma_hole": per_hole, "sigma_total": tot, "alpha": alpha,
                "sigma_resonant": pref * np.imag(resonant),
                "sigma_resolvent": s_res, "sigma_resolvent_mb": s_res * AU_MEGABARN,
                "sigma_mb": {k: v * AU_MEGABARN for k, v in shells.items()}, "sigma_total_mb": tot * AU_MEGABARN}


# --------------------------------------------------------------------------------------------- channel spectra
def channel_spectra(surface: dict[str, Any], energies: Sequence[float], *, n_theta: int = 32, refine: int = 1) -> dict[str, Any]:
    """Channel-resolved photoelectron spectra from the surface record of :meth:`TDCIS.run` (``run["surface"]``): the
    channel functions are transformed with the ionic propagator, zeta_I(t) = sum_J [U(T) U(t)^+]_IJ chi_J(R, t), so
    that each is a free (Volkov) wave outside R, and the tSURFF of :func:`~ultrafastq.tdse3d.tsurff.tsurff_spectrum` in
    the gauge of the run gives the amplitude of ion state I with the electron at k.
    ``refine`` > 1 interpolates the channel records and A(t) by cubic splines onto a ``refine`` times finer time grid
    first (the trapezoid rule of the surface integral needs well under a radian of phase per node; the records are
    smooth on the propagation steps).  Returns per channel (hole label, sigma) the angle-integrated dP/dE (mirror images
    included), the angular map and the total per hole."""
    from scipy.interpolate import CubicSpline

    from ..tdse3d.tsurff import tsurff_spectrum
    t, A, U = surface["t"], surface["A"], surface["U"]
    UT = U[-1]
    M = np.einsum("ij,tkj->tik", UT, U.conj())                 # U(T) U(t)^+
    tf = t
    if int(refine) > 1:
        tf = np.linspace(t[0], t[-1], (t.size - 1) * int(refine) + 1)
        A = CubicSpline(t, A)(tf)
    E = np.asarray(energies, float)
    chans = surface["channels"]
    out: dict[str, Any] = {"energies": E, "channels": {}, "per_hole": {}}
    sigmas = sorted({c["sigma"] for c in chans})
    for sig in sigmas:
        cs = [c for c in chans if c["sigma"] == sig]
        for ci in cs:
            I = ci["hole"]
            lv = sorted({int(x) for c in cs if c["m"] == ci["m"] for x in c["l_values"]})
            phi = np.zeros((t.size, len(lv)), complex)
            dphi = np.zeros_like(phi)
            for cj in cs:
                if cj["m"] != ci["m"]:
                    continue
                J = cj["hole"]
                for col, l in enumerate(cj["l_values"]):
                    k = lv.index(int(l))
                    phi[:, k] += M[:, I, J] * cj["phi"][:, col]
                    dphi[:, k] += M[:, I, J] * cj["dphi"][:, col]
            if int(refine) > 1:
                phi, dphi = CubicSpline(t, phi, axis=0)(tf), CubicSpline(t, dphi, axis=0)(tf)
            gauge = surface.get("gauge", "length")
            cc = np.zeros(max(len(lv) - 1, 0))
            if gauge == "velocity":                                  # A p_z at the surface couples l and l + 1
                cc = np.array([cos_coupling(lv[i], lv[i + 1], ci["m"]) if lv[i + 1] == lv[i] + 1 else 0.0
                               for i in range(len(lv) - 1)])
            rec = {"R": surface["R"], "t": tf, "phi": phi, "dphi": dphi, "A": A, "m": ci["m"], "l_values": np.array(lv),
                   "c": cc, "gauge": gauge}
            sp_ = tsurff_spectrum(rec, E, n_theta=n_theta)
            key = (ci["label"], sig)
            out["channels"][key] = {"dPdE": sp_["dPdE"] * ci["multiplicity"], "dPdE_dOmega": sp_["dPdE_dOmega"],
                                    "cos_theta": sp_["cos_theta"], "yield": sp_["yield"] * ci["multiplicity"]}
            lab = ci["label"]
            out["per_hole"][lab] = out["per_hole"].get(lab, 0.0) + sp_["yield"] * ci["multiplicity"]
    return out


# ------------------------------------------------------------------ the SAE reference (cell tdcis-single-orbital)
class SAEEigenbasis:
    """One electron in a central potential (m = 0), the state expanded in the eigenvectors of every
    H_l = T + V + l(l+1)/(2r^2) below ``e_cut`` on the FE-DVR ``grid``, H(t) = diag(E) + E(t) z, propagated by
    :func:`~ultrafastq.numerics.propagators.magnus_step`: the single-active-electron TDSE with the propagator and basis
    of :class:`TDCIS`, the reference of the single-orbital identity."""

    def __init__(self, potential: Any, grid: FEDVRGrid, *, l_max: int = 3, e_cut: Optional[float] = None, l_init: int = 0, n_init: int = 0) -> None:
        from .hartree_fock import kinetic_matrix
        self.grid, self.r = grid, grid.r
        T = kinetic_matrix(grid)
        V = np.asarray(potential.V(grid.r), float)
        self.U, self.E = {}, {}
        for l in range(int(l_max) + 1):
            H = T + np.diag(V + l * (l + 1) / (2 * grid.r**2))
            e, v = eigh(H) if e_cut is None else eigh(H, subset_by_value=[-np.inf, float(e_cut)])
            self.U[l], self.E[l] = np.array(v, copy=True), e      # a copy: a subset's v is a view of LAPACK's n x n array
        self.l_max = int(l_max)
        self.off = np.concatenate([[0], np.cumsum([self.U[l].shape[1] for l in range(self.l_max + 1)])])
        self.dim = int(self.off[-1])
        self.diag = np.concatenate([self.E[l] for l in range(self.l_max + 1)])
        self.Z = {l: cos_coupling(l + 1, l, 0) * (self.U[l + 1].T @ (self.r[:, None] * self.U[l])) for l in range(self.l_max)}
        self.l_init, self.n_init = int(l_init), int(n_init)

    def z_apply(self, x: np.ndarray) -> np.ndarray:
        """z x in the eigenbasis."""
        out = np.zeros_like(x)
        for l in range(self.l_max):
            a, b = slice(self.off[l], self.off[l + 1]), slice(self.off[l + 1], self.off[l + 2])
            out[b] += self.Z[l] @ x[a]
            out[a] += self.Z[l].T @ x[b]
        return out

    def ground_state(self) -> np.ndarray:
        """The initial eigenstate (``n_init``-th of ``l_init``)."""
        y = np.zeros(self.dim, complex)
        y[self.off[self.l_init] + self.n_init] = 1.0
        return y

    def run(self, pulse: Any, t: Sequence[float], *, scheme: str = "cfm4", tol: float = 1e-11, m_max: int = 40, observe_every: int = 1) -> dict[str, Any]:
        """Propagate the initial state over the step grid ``t``; the dipole <z> and the norm at every ``observe_every``-th
        node and the final state."""
        Ef = pulse.field if hasattr(pulse, "field") else pulse
        H = FieldHamiltonian(lambda x: self.diag * x, (self.z_apply,), (lambda s: float(np.asarray(Ef(np.array([s])), float).ravel()[0]),))
        tt = np.asarray(t, float)
        y = self.ground_state()
        ts, dip, nrm = [tt[0]], [float(np.real(np.vdot(y, self.z_apply(y))))], [1.0]
        for k in range(tt.size - 1):
            y, _, _ = magnus_step(H, y, float(tt[k]), float(tt[k + 1] - tt[k]), scheme, tol=tol, m_max=m_max)
            if (k + 1) % int(observe_every) == 0 or k + 1 == tt.size - 1:
                ts.append(tt[k + 1])
                dip.append(float(np.real(np.vdot(y, self.z_apply(y)))))
                nrm.append(float(np.real(np.vdot(y, y))))
        return {"t": np.array(ts), "dipole": np.array(dip), "norm": np.array(nrm), "state": y,
                "ground_population": float(abs(y[self.off[self.l_init] + self.n_init]) ** 2)}


def absorption_cross_section(t: Sequence[float], dipole: Sequence[float], field: Sequence[float], omegas: Sequence[float], *,
                             damping: float = 0.0, t_field: Optional[Sequence[float]] = None) -> dict[str, np.ndarray]:
    """sigma(omega) = -4 pi alpha omega Im[<Z>(omega)/E(omega)] from a weak-pulse run (``dipole`` = <Z>, the electron
    coordinates; the dipole moment is -<Z>), with the Fourier integrals int f(t) e^(i omega t - damping (t - t_0)) dt by
    the trapezoid rule on the samples, t_0 the first dipole time. ``t_field``: the field's own sample times when they
    are not the dipole's (an independent code that writes the field at mid-step times, as RMT does); each transform is
    then taken on its own samples. Returns ``sigma`` (a_0^2), ``sigma_mb`` and the transforms."""
    w = np.asarray(omegas, float)

    def transform(tt: np.ndarray, f: np.ndarray, t0: float) -> np.ndarray:
        wt = np.empty_like(tt)
        wt[1:-1] = 0.5 * (tt[2:] - tt[:-2])
        wt[0], wt[-1] = 0.5 * (tt[1] - tt[0]), 0.5 * (tt[-1] - tt[-2])
        ph = np.exp(1j * np.outer(w, tt) - float(damping) * (tt - t0)[None, :]) * wt[None, :]
        return np.asarray(ph @ f)
    tt = np.asarray(t, float)
    d = np.asarray(dipole, float)
    E = np.asarray(field, float)
    if t_field is None:                                  # one set of samples: trapezoidal weights
        wt = np.empty_like(tt)
        wt[1:-1] = 0.5 * (tt[2:] - tt[:-2])
        wt[0], wt[-1] = 0.5 * (tt[1] - tt[0]), 0.5 * (tt[-1] - tt[-2])
        ph = np.exp(1j * np.outer(w, tt) - float(damping) * (tt - tt[0])[None, :]) * wt[None, :]
        dw, Ew = ph @ d, ph @ E
    else:
        tf = np.asarray(t_field, float)
        if tf.shape != E.shape:
            raise ValueError("t_field and field must have the same length")
        dw, Ew = transform(tt, d, float(tt[0])), transform(tf, E, float(tt[0]))
    s = -4 * math.pi * FINE_STRUCTURE * w * np.imag(dw / Ew)
    return {"omega": w, "sigma": s, "sigma_mb": s * AU_MEGABARN, "dipole_w": dw, "field_w": Ew}


