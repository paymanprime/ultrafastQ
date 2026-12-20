# SPDX-License-Identifier: MIT
"""Ionic coherence probed by attosecond transient absorption.

Goulielmakis et al., Nature 466, 739 (2010): krypton ionized by a few-cycle pulse leaves Kr+ in a partially coherent
superposition of its 4p^-1 fine-structure states (j = 3/2 and 1/2, 0.666 eV apart), and the 3d -> 4p^-1 absorption lines
of a delayed attosecond XUV pulse beat with the period h / Delta E = 6.2 fs; the beat's depth measures the degree of
coherence, g = |rho_IJ| / sqrt(rho_II rho_JJ) (0.63 measured).  Theory: Santra, Yakovlev, Pfeifer and Loh, Phys. Rev. A
83, 033405 (2011); the ion's density matrix from TDCIS (``manybody.TDCIS.ion_density_matrix`` with spin-orbital holes).

**Model.**  After the pump the ion's density matrix rho over the valence holes I = |n l j m_j> evolves freely,
rho_IJ(tau) = rho_IJ e^{-i (E_I - E_J) tau}.  A weak XUV probe along z, short against the beat, fills a valence hole from
the core shell: the core-excited ion |c> = |n' l' j' m'> (the core hole's energy E_c, its width Gamma) with the
one-electron dipole d_cI = <phi_I| z |phi_c> (the spin-orbital components of both holes, Clebsch-Gordan).  To first
order in the probe the absorption cross-section is

    sigma(omega, tau) = 4 pi alpha omega Im sum_c sum_IJ rho_IJ(tau) d_cI^* d_cJ / (E_c - E_J - omega - i Gamma / 2),

the lines at omega = E_c - E_J with strengths sum_I rho_IJ(tau) d_cI^* d_cJ (:func:`transient_absorption`).  A core state
reached from two valence holes I, J carries the coherence into both lines: their strengths oscillate with the depths
m_I = |rho_IJ| |d_cJ| / (rho_II |d_cI|) and m_J = |rho_IJ| |d_cI| / (rho_JJ |d_cJ|), so m_I m_J = g^2 whatever the dipoles
(:func:`coherence_from_beats`, the retrieval of the experiment).  Lines that overlap (Gamma not small against their
spacing) mix their strengths, and the retrieval from integrated windows becomes approximate."""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

__all__ = ["spin_orbital_holes", "core_transition_dipoles", "transient_absorption", "line_strengths",
           "coherence_from_beats", "degree_of_coherence", "ion_beat_period_fs", "kr_dipole_setup", "AU_FS"]

AU_FS = 2.4188843265857e-2           # one atomic unit of time in fs
_ALPHA = 1.0 / 137.035999084


def degree_of_coherence(rho: np.ndarray, I: int, J: int) -> float:
    """g = |rho_IJ| / sqrt(rho_II rho_JJ)."""
    rho = np.asarray(rho)
    d = float(np.real(rho[I, I]) * np.real(rho[J, J]))
    return float(abs(rho[I, J]) / math.sqrt(d)) if d > 0 else 0.0


def spin_orbital_holes(n: int, l: int) -> list:
    """The spin-orbital holes |n l j m_j> of a subshell (the components of ``manybody.tdcis``'s holes)."""
    from ..manybody.tdcis import _spin_orbital_hole
    out = []
    for j in ([l + 0.5, l - 0.5] if l > 0 else [0.5]):
        for k2 in range(-int(round(2 * j)), int(round(2 * j)) + 1, 2):
            out.append(_spin_orbital_hole(int(n), int(l), j, k2 / 2.0, 0.0))
    return out


def core_transition_dipoles(valence: Sequence[Any], core: Sequence[Any], radial: float) -> np.ndarray:
    """d[c, I] = <phi_I| z |phi_c> for spin-orbital holes (objects with ``l`` and ``components`` (sigma, m, weight)):
    the radial integral <R_valence| r |R_core> times the angular part summed over the spin components."""
    from ..manybody.tdcis import cos_coupling
    d = np.zeros((len(core), len(valence)))
    for c, hc in enumerate(core):
        for I, hI in enumerate(valence):
            s = 0.0
            for (sc, mc, wc) in hc.components:
                for (sI, mI, wI) in hI.components:
                    if sc == sI and mc == mI and wc != 0 and wI != 0:
                        s += wc * wI * cos_coupling(hI.l, hc.l, mc)
            d[c, I] = s * float(radial)
    return d


def transient_absorption(rho: np.ndarray, E_valence: Sequence[float], E_core: Sequence[float], d: np.ndarray,
                         omega: Sequence[float], delays: Sequence[float], gamma: float) -> np.ndarray:
    """sigma(omega, tau) of the module docstring (a.u.; omega and the energies in hartree, the delays in a.u.): the
    ion's density matrix ``rho`` over the valence holes at tau = 0, their energies, the core-excited energies, the
    dipoles d[c, I] and the core width ``gamma``.  Returns an array (delays, omega)."""
    rho = np.asarray(rho, complex)
    Ev, Ec = np.asarray(E_valence, float), np.asarray(E_core, float)
    w = np.asarray(omega, float)
    d = np.asarray(d, complex)
    out = np.zeros((len(delays), w.size))
    for k, tau in enumerate(delays):
        ph = np.exp(-1j * np.subtract.outer(Ev, Ev) * float(tau))
        rt = rho * ph                                                         # rho_IJ(tau)
        S = np.einsum("cI,IJ,cJ->cJ", d.conj(), rt, d)                         # the strength of the line c <- J
        den = Ec[:, None, None] - Ev[None, :, None] - w[None, None, :] - 0.5j * float(gamma)
        out[k] = 4 * math.pi * _ALPHA * w * np.imag(np.sum(S[:, :, None] / den, axis=(0, 1)))
    return out


def line_strengths(rho: np.ndarray, E_valence: Sequence[float], d: np.ndarray, delays: Sequence[float]) -> np.ndarray:
    """The real strengths Re sum_I rho_IJ(tau) d_cI^* d_cJ of the lines c <- J (delays, core states, valence holes)."""
    rho = np.asarray(rho, complex)
    Ev = np.asarray(E_valence, float)
    d = np.asarray(d, complex)
    out = []
    for tau in delays:
        rt = rho * np.exp(-1j * np.subtract.outer(Ev, Ev) * float(tau))
        out.append(np.real(np.einsum("cI,IJ,cJ->cJ", d.conj(), rt, d)))
    return np.array(out)


def coherence_from_beats(strength_I: np.ndarray, strength_J: np.ndarray, delays: Optional[Sequence[float]] = None,
                         beat_frequency: Optional[float] = None) -> dict:
    """The degree of coherence from the beats of two lines that share a core state: their modulation depths m (the beat
    amplitude over the mean) and g = sqrt(m_I m_J).  With ``delays`` and the beat's angular ``beat_frequency`` the
    depths come from a least-squares fit of A + B cos(w tau) + C sin(w tau) (exact for a sampled beat); otherwise from
    (max - min) / (max + min) over a scan of whole periods."""
    a, b = np.asarray(strength_I, float), np.asarray(strength_J, float)
    if delays is not None and beat_frequency is not None:
        tt = np.asarray(delays, float)
        M = np.column_stack([np.ones_like(tt), np.cos(beat_frequency * tt), np.sin(beat_frequency * tt)])
        depths = []
        for y in (a, b):
            A, B, C = np.linalg.lstsq(M, y, rcond=None)[0]
            depths.append(float(math.hypot(B, C) / abs(A)) if A != 0 else float("inf"))
        mI, mJ = depths
    else:
        mI = float((a.max() - a.min()) / (a.max() + a.min()))
        mJ = float((b.max() - b.min()) / (b.max() + b.min()))
    return {"depth_I": mI, "depth_J": mJ, "g": math.sqrt(max(mI * mJ, 0.0))}


def ion_beat_period_fs(splitting_hartree: float) -> float:
    """The beat period h / Delta E in fs."""
    return float(2 * math.pi / float(splitting_hartree) * AU_FS)


def kr_dipole_setup(reference: Optional[Any] = None, *, splitting_valence: float = 0.6658 / 27.211386245988,
                    splitting_core: float = 1.21 / 27.211386245988) -> dict:
    """Krypton's 4p^-1 holes and 3d^-1 core-excited states: the spin-orbital holes, their energies relative to the
    4p_3/2^-1 level (the fine structures of Kr+ 4p^-1, 0.666 eV, and of the 3d^-1 core hole, 1.21 eV, as inputs) and the
    dipoles d[c, I] with the radial integral of the Hartree-Fock orbitals (``reference``: an HFAtom of krypton; None
    builds one)."""
    if reference is None:
        from ..manybody.hartree_fock import hartree_fock
        reference = hartree_fock("Kr", r_max=40.0)
    v = spin_orbital_holes(4, 1)
    c = spin_orbital_holes(3, 2)
    radial = float(np.sum(np.asarray(reference.orbitals[(4, 1)]) * reference.grid.r * np.asarray(reference.orbitals[(3, 2)])))
    d = core_transition_dipoles(v, c, radial)
    Ev = np.array([0.0 if h.j > 1 else splitting_valence for h in v])        # E(4p_1/2^-1) above E(4p_3/2^-1)
    E3d = 81.0 / 27.211386245988                                              # the 3d -> 4p resonance near 81 eV
    Ec = np.array([E3d + (0.0 if h.j > 2 else splitting_core) for h in c])
    return {"valence": v, "core": c, "radial": radial, "dipoles": d, "E_valence": Ev, "E_core": Ec}
