# SPDX-License-Identifier: MIT
"""Nuclear motion as a decoherence layer on electronic density matrices.

**Model.**  An electronic coherence created suddenly (ionization by a short pulse, or excitation) between states I and
J carries the nuclear wavepacket of the reference state onto both surfaces; tracing the nuclei,

    rho_IJ(t) = rho_IJ(0) <chi_J(t)|chi_I(t)>,     |chi_I(t)> = exp(-i H_I t) |chi_0>,

with H_I the nuclear Hamiltonian on the adiabatic surface of state I (no non-adiabatic transfer: the layer describes
decoherence by the separation of the wavepackets and their revivals).  The surfaces are harmonic along mass-weighted
normal modes Q_k of the reference state (atomic units, masses in electron masses):
V_I(Q) = E_I + sum_k [omega_Ik^2 (Q_k - d_Ik)^2 - omega_Ik^2 d_Ik^2]/2, so that E_I is the vertical energy at the
reference geometry; |chi_0> is the vibrational ground state of the reference (frequencies omega_0k) or a thermal state.
The modes are independent, so the overlap is the product over modes.  Each mode's overlap is computed exactly in the
basis of the reference's harmonic eigenfunctions (``n_basis`` functions; the quadratic Hamiltonians in that basis, their
exponentials by diagonalization), with the closed form of pure displacement as the check:

    <chi_J|chi_I> = exp[-(g_I - g_J)^2 (1 - cos w t) + i (g_I^2 - g_J^2)(w t - sin w t)] e^{-i (E_I - E_J) t}  (per mode),

g = d sqrt(w/2) (equal frequencies w).  The decoherence time is the first time |D_IJ| falls below 1/e, the revival the
first later maximum of |D_IJ|.

**Surfaces from electronic structure** (:func:`harmonic_surfaces_from_scan`): energies along each mode, fitted by
quadratics (the vertical energy, the frequency and the displacement per state); :func:`pyscf_mode_scan` computes them
with PySCF (the reference's Hartree-Fock along a displacement of the nuclei, and Tamm-Dancoff excitation energies or
Koopmans holes on top).

**Target** (record ``nuclear_motion_decoherence``).  E. Matselyukh et al., Nature Physics 18, 1206 (2022)
(arXiv:2110.00357): in neutral silane excited by a 5.2 fs pulse at 780 nm, the coherence of the valence-excited states
B and C (2t2^-1 4a1 and 2t2^-1 5a1) beats with a period of 1.31-1.39 fs, decoheres within 15 fs and revives after
40-55 fs, driven by the Si-H stretching modes (MCTDH on 15 states with a vibronic-coupling Hamiltonian in the paper).
The coherence measured is that of the neutral's excited states, not of the cation SiH4+.

**Modes by symmetry** (:func:`degenerate_mode_groups`, :func:`xy4_modes`): the normal modes of a tetrahedral XY4
molecule named by their degeneracy and frequency, not by their index. The independent-code runs' RHF/aug-cc-pVDZ
Hessian of SiH4 orders the single a1 stretch (2341.3 cm^-1) above the t2 stretch (2333.2 cm^-1 x 3), at index 8; the
bundle's worker took index 5, a t2-stretch component, for the a1 stretch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.linalg import eigh

__all__ = ["HarmonicSurfaces", "mode_overlap", "displaced_overlap", "decoherence_times", "harmonic_surfaces_from_scan",
           "pyscf_mode_scan", "orbital_shells", "excitation_character", "degenerate_mode_groups", "xy4_modes", "AMU_ME", "CM1_HARTREE", "AU_FS"]

AMU_ME = 1822.888486209          # atomic mass unit in electron masses (CODATA 2018)
CM1_HARTREE = 4.556335252912e-6   # 1 cm^-1 in hartree
AU_FS = 2.4188843265857e-2        # atomic unit of time in fs


def _ladder(n: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    return a, a.T


def mode_overlap(t: np.ndarray, omega0: float, omega_I: float, d_I: float, omega_J: float, d_J: float, *,
                 n_basis: int = 80, temperature: float = 0.0) -> np.ndarray:
    """<chi_J(t)|chi_I(t)> of one mode (the vertical energies excluded): the reference's ground state (or thermal state
    at ``temperature``, hartree) evolved on V_X(Q) = [omega_X^2 (Q - d_X)^2 - omega_X^2 d_X^2]/2, in the basis of the
    reference's eigenfunctions (Q = (a + a^+)/sqrt(2 omega0), P = i sqrt(omega0/2)(a^+ - a))."""
    t = np.asarray(t, float)
    n = int(n_basis)
    a, ad = _ladder(n)
    Q = (a + ad) / math.sqrt(2.0 * omega0)
    P = 1j * math.sqrt(omega0 / 2.0) * (ad - a)
    P2 = np.real(P @ P)
    Q2 = Q @ Q

    def H(w: float, d: float) -> np.ndarray:
        M = 0.5 * P2 + 0.5 * w * w * (Q2 - 2.0 * d * Q)
        return np.asarray(0.5 * (M + M.T))
    eI, VI = eigh(H(omega_I, d_I))
    eJ, VJ = eigh(H(omega_J, d_J))
    if temperature > 0.0:
        p = np.exp(-omega0 * np.arange(n) / float(temperature))
        p /= p.sum()
    else:
        p = np.zeros(n)
        p[0] = 1.0
    states = np.nonzero(p > 1e-14)[0]
    out = np.zeros(t.size, complex)
    A = VJ.T @ VI                                                           # <J-eigen|I-eigen>
    PI = np.exp(-1j * np.outer(t, eI))                                      # (n_t, n)
    PJ = np.exp(-1j * np.outer(t, eJ))
    for s0 in states:
        cI = VI[s0, :]                                                      # eigen-amplitudes of |s0>
        cJ = VJ[s0, :]
        out += p[s0] * np.einsum("tj,jk,tk->t", np.conj(PJ * cJ[None, :]), A, PI * cI[None, :])
    return out


def displaced_overlap(t: np.ndarray, omega: float, d_I: float, d_J: float) -> np.ndarray:
    """The closed form of :func:`mode_overlap` for equal frequencies (pure displacement), from the ground state."""
    t = np.asarray(t, float)
    gI, gJ = d_I * math.sqrt(omega / 2.0), d_J * math.sqrt(omega / 2.0)
    wt = omega * t
    return np.exp(-(gI - gJ) ** 2 * (1.0 - np.cos(wt)) + 1j * (gI**2 - gJ**2) * (wt - np.sin(wt)))


@dataclass
class HarmonicSurfaces:
    """Electronic states with vertical energies ``energies`` (hartree) and harmonic surfaces along modes: reference
    frequencies ``omega0`` (n_modes,), state frequencies ``omegas`` (n_states, n_modes) and displacements
    ``displacements`` (n_states, n_modes) in mass-weighted bohr."""
    energies: np.ndarray
    omega0: np.ndarray
    omegas: np.ndarray
    displacements: np.ndarray
    labels: Sequence[str] = ()

    def overlap(self, I: int, J: int, t: np.ndarray, *, n_basis: int = 80, temperature: float = 0.0) -> np.ndarray:
        """<chi_J(t)|chi_I(t)> with the electronic phase exp(-i (E_I - E_J) t)."""
        t = np.asarray(t, float)
        D = np.exp(-1j * (float(self.energies[I]) - float(self.energies[J])) * t)
        for k in range(np.size(self.omega0)):
            D = D * mode_overlap(t, float(self.omega0[k]), float(self.omegas[I][k]), float(self.displacements[I][k]),
                                 float(self.omegas[J][k]), float(self.displacements[J][k]), n_basis=n_basis,
                                 temperature=temperature)
        return D

    def evolve(self, rho0: np.ndarray, t: np.ndarray, **kw: Any) -> np.ndarray:
        """rho_IJ(t) = rho_IJ(0) <chi_J(t)|chi_I(t)> for every pair, shape (len(t), n, n)."""
        rho0 = np.asarray(rho0, complex)
        n = rho0.shape[0]
        out = np.zeros((np.size(t), n, n), complex)
        for I in range(n):
            out[:, I, I] = rho0[I, I]
            for J in range(I + 1, n):
                D = self.overlap(I, J, t, **kw)
                out[:, I, J] = rho0[I, J] * D
                out[:, J, I] = np.conj(out[:, I, J])
        return out


def decoherence_times(t: np.ndarray, D: np.ndarray) -> dict[str, float]:
    """The first time |D| < 1/e (decoherence), the first maximum of |D| after it (revival time and height), and the
    beat period from the phase of D over its first quarter decay."""
    t = np.asarray(t, float)
    a = np.abs(np.asarray(D))
    below = np.nonzero(a < math.exp(-1.0))[0]
    out = {"decoherence": float("nan"), "revival": float("nan"), "revival_height": float("nan"), "beat_period": float("nan")}
    ph = np.unwrap(np.angle(D))
    k = max(3, int(np.argmax(a < 0.9)) if np.any(a < 0.9) else t.size // 4)
    slope = np.polyfit(t[:k], ph[:k], 1)[0]
    if slope != 0.0:
        out["beat_period"] = float(2 * math.pi / abs(slope))
    if below.size:
        i0 = int(below[0])
        out["decoherence"] = float(t[i0])
        rest = a[i0:]
        mx = [i for i in range(1, rest.size - 1) if rest[i] >= rest[i - 1] and rest[i] >= rest[i + 1] and rest[i] > math.exp(-1.0)]
        if mx:
            j = i0 + mx[0]
            out["revival"], out["revival_height"] = float(t[j]), float(a[j])
    return out


def harmonic_surfaces_from_scan(Q: np.ndarray, energies: np.ndarray, *, reference: int = 0) -> dict[str, np.ndarray]:
    """Quadratic fits of the state energies ``energies`` (n_points, n_states) along one mass-weighted mode ``Q``: per
    state the vertical energy E(0), the frequency omega = sqrt(E''), the displacement d = -E'(0)/E''; and the
    reference's frequency (state ``reference``)."""
    Q = np.asarray(Q, float)
    E = np.asarray(energies, float)
    c = np.polyfit(Q, E, 2)                                                  # (3, n_states): c2 Q^2 + c1 Q + c0
    curv = 2.0 * c[0]
    with np.errstate(invalid="ignore"):
        w = np.sqrt(np.clip(curv, 0.0, None))
    d = -c[1] / np.where(curv != 0.0, curv, np.nan)
    return {"vertical": c[2], "omega": w, "displacement": d, "omega0": float(w[reference]),
            "residual": np.max(np.abs(np.polyval(c, Q[:, None]) - E), axis=0) if E.ndim > 1 else float(np.max(np.abs(np.polyval(c, Q) - E)))}


def orbital_shells(energies: np.ndarray | Sequence[float], tol: float = 1e-6) -> np.ndarray:
    """Labels 0, 1, ... of the shells of ascending orbital ``energies``: orbitals within ``tol`` (hartree) of the
    previous one belong to its shell (a degenerate set)."""
    e = np.asarray(energies, float)
    if e.size == 0:
        return np.zeros(0, int)
    return np.concatenate([[0], np.cumsum(np.diff(e) > tol)]).astype(int)


def excitation_character(X: np.ndarray, occupied_energies: np.ndarray | Sequence[float],
                         virtual_energies: np.ndarray | Sequence[float], *, tol: float = 1e-6) -> tuple[int, int, float]:
    """The dominant excitation of a singlet amplitude ``X`` (n_occ, n_vir; normalized to 1/2, as PySCF's restricted
    TDA): the pair of orbital shells (:func:`orbital_shells`) of largest weight, each named by its first orbital (the
    virtual counted from the first virtual orbital), and that weight, 2 sum |X_ia|^2 over the two shells.  Summed over
    shells, the character does not depend on how degenerate orbitals or the components of a degenerate state are
    rotated, which a single orbital pair does (in a tetrahedral molecule the largest |X_ia| of a T2 state moves from
    one component to another between machines)."""
    W = 2.0 * np.abs(np.asarray(X)) ** 2
    so, sv = orbital_shells(occupied_energies, tol), orbital_shells(virtual_energies, tol)
    Mo = (so[:, None] == np.arange(so.max() + 1)[None, :]).astype(float)
    Mv = (sv[:, None] == np.arange(sv.max() + 1)[None, :]).astype(float)
    Ws = Mo.T @ W @ Mv
    i, a = np.unravel_index(np.argmax(Ws), Ws.shape)
    return int(np.argmax(so == i)), int(np.argmax(sv == a)), float(Ws[i, a])


def pyscf_mode_scan(build: Callable[[float], Any], Q: Sequence[float], *, nstates: int = 8, method: str = "tda",
                    holes: Sequence[int] = ()) -> dict[str, Any]:
    """Energies along a mode: ``build(q)`` returns the PySCF molecule displaced by q (mass-weighted bohr).  Returns the
    reference's Hartree-Fock energies and, for ``method="tda"``, the Tamm-Dancoff singlet excitation energies
    (``nstates``) with their characters, (hole, particle, weight) per state: the dominant pair of degenerate orbital
    shells, each named by its first orbital (:func:`excitation_character`); or for ``"koopmans"`` the energies -eps_i
    of the ``holes`` (ionic surfaces E_0 - eps_i)."""
    from pyscf import scf, tdscf
    E0, ex, chars = [], [], []
    for q in Q:
        mol = build(float(q))
        mf = scf.RHF(mol).run(conv_tol=1e-11)
        E0.append(float(mf.e_tot))
        if method == "tda":
            td = tdscf.TDA(mf)
            td.nstates = int(nstates)
            td.kernel()
            ex.append(np.asarray(td.e, float))
            nocc = mol.nelectron // 2
            eps = np.asarray(mf.mo_energy, float)
            ch = []
            for x in td.xy:
                i, a, w = excitation_character(x[0], eps[:nocc], eps[nocc:])
                ch.append((i, a + nocc, w))
            chars.append(ch)
        else:
            ex.append(-np.asarray(mf.mo_energy, float)[list(holes)])
    return {"Q": np.asarray(Q, float), "E0": np.asarray(E0), "excitation": np.asarray(ex), "character": chars}


def degenerate_mode_groups(freq_cm: Sequence[float], *, tol_cm: float = 0.5) -> list[dict[str, Any]]:
    """The normal-mode frequencies ``freq_cm`` grouped into degenerate sets (consecutive in sorted order and within
    ``tol_cm``), in increasing frequency: ``indices`` (into ``freq_cm``), ``freq_cm`` (the group's mean) and
    ``degeneracy``.  Imaginary frequencies (negative values) raise."""
    f = np.asarray(freq_cm, float)
    if f.ndim != 1 or f.size == 0:
        raise ValueError("freq_cm must be a non-empty sequence")
    if np.any(f < 0):
        raise ValueError("an imaginary frequency: the geometry is not a minimum")
    order = np.argsort(f, kind="stable")
    groups: list[list[int]] = [[int(order[0])]]
    for i in order[1:]:
        if abs(f[i] - f[groups[-1][-1]]) <= tol_cm:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    return [{"indices": g, "freq_cm": float(np.mean(f[g])), "degeneracy": len(g)} for g in groups]


def xy4_modes(freq_cm: Sequence[float], *, tol_cm: float = 0.5) -> dict[str, dict[str, Any]]:
    """The four vibrations of a tetrahedral XY4 molecule (3N - 6 = 9 modes: a1 + e + 2 t2) by symmetry, from the
    degeneracies of the frequencies: ``t2_bend`` (the lower threefold set), ``e_bend`` (the twofold set),
    ``a1_stretch`` (the single mode) and ``t2_stretch`` (the higher threefold set); each with ``indices`` into
    ``freq_cm``, ``index`` (the first of them: one component of a degenerate set) and ``freq_cm``.  Raises unless the
    degeneracies are 3, 2, 1 and 3 (a molecule not of Td symmetry, or ``tol_cm`` too small or too large)."""
    groups = degenerate_mode_groups(freq_cm, tol_cm=tol_cm)
    by = sorted(g["degeneracy"] for g in groups)
    if len(freq_cm) != 9 or by != [1, 2, 3, 3]:
        raise ValueError(f"not the 9 modes of a tetrahedral XY4 molecule: degeneracies {[g['degeneracy'] for g in groups]}")
    t2 = [g for g in groups if g["degeneracy"] == 3]
    out = {"t2_bend": t2[0], "e_bend": next(g for g in groups if g["degeneracy"] == 2),
           "a1_stretch": next(g for g in groups if g["degeneracy"] == 1), "t2_stretch": t2[1]}
    return {k: {"indices": v["indices"], "index": v["indices"][0], "freq_cm": v["freq_cm"]} for k, v in out.items()}
