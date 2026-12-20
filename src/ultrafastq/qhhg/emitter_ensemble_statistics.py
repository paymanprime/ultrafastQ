# SPDX-License-Identifier: MIT
"""Photon statistics of the light scattered by an ensemble of independent, coherently driven two-level emitters
(Bojer, Cidrim, Abrantes, Bachelard & von Zanthier, Phys. Rev. A 112, L061701 (2025); arXiv:2411.17377).

Classical Lorentz oscillators — and their quantum counterpart, damped driven harmonic oscillators — scatter a driving
laser into a coherent state whatever their number, so their light has g⁽²⁾ = 1.  Two-level emitters do not: with
the resonant steady state ρ_ee = s/2(1+s), ρ_eg = −√s/√2(1+s) (saturation parameter s) and the far-field operator
E⁺_k = Σ_μ e^{−ik·R_μ} σ⁻_μ, the equal-time correlation of N independent emitters is (reference Eq. 1)

    g²_k = [2sN(2 + s(N−1)) + 4s(N−2)|S(k)|² + |S(k)² − S(2k)|²] / (sN + |S(k)|²)²,     S(k) = Σ_μ e^{ik·R_μ},

where sN is the spontaneous (incoherent) and |S(k)|² the coherent part of the intensity.  In directions of
destructive interference, S(k) = 0, the light is superbunched — 4/(sN) + 2 − 2/N for a regular chain, and
|S(2k)|²/(sN)² + 4/(sN) + 2 − 2/N in a disordered cloud, enhanced by 1/s — while S(k)² = S(2k) gives antibunching
that vanishes with the number of excitations sN; strong driving restores the chaotic value 2 − 2/N.  At order m the
role of S² − S(2k) is taken by the generalized structure factor, the sum over mutually distinct emitters, which the
integer partitions of m write through S(lk) (reference Eq. 6).

:func:`g2_product_state` gives the same correlation for any single-emitter state (β = ⟨σ⁻⟩, n = ⟨σ⁺σ⁻⟩) by
expanding each σ⁻ about its mean; :func:`g2_many_body` computes it from the explicit N-emitter density matrix, and
:func:`g2_forward_from_moments` from the set-partition expansion of `qhhg.optical_coherence` — three routes that the
tests and identities hold together."""

from __future__ import annotations

from itertools import permutations
from math import factorial
from typing import Sequence

import numpy as np


def two_level_steady_state(s: float) -> dict:
    """Resonant steady state of a driven two-level emitter at saturation parameter s: ρ_ee = s/2(1+s),
    ρ_eg = −√s/√2(1+s); β = ⟨σ⁻⟩ = ρ_eg and n = ⟨σ⁺σ⁻⟩ = ρ_ee."""
    s = float(s)
    ree = s / (2.0 * (1.0 + s))
    reg = -np.sqrt(s) / (np.sqrt(2.0) * (1.0 + s))
    rho = np.array([[ree, reg], [np.conj(reg), 1.0 - ree]], complex)       # basis (|e⟩, |g⟩)
    return {"rho": rho, "beta": complex(reg), "n": float(ree), "coherent_fraction": float(abs(reg) ** 2 / ree)}


def structure_factor(phases: np.ndarray, order: int = 1) -> complex:
    """S(order·k) = Σ_μ e^{i·order·φ_μ} for the emitter phases φ_μ = k·R_μ."""
    return complex(np.sum(np.exp(1j * int(order) * np.asarray(phases, float))))


def g2_independent_emitters(s: float, phases: np.ndarray) -> float:
    """Reference Eq. 1 for N independent two-level emitters at saturation s in the direction with phases φ_μ."""
    phases = np.asarray(phases, float)
    N = phases.size
    S1, S2 = structure_factor(phases, 1), structure_factor(phases, 2)
    num = 2 * s * N * (2 + s * (N - 1)) + 4 * s * (N - 2) * abs(S1) ** 2 + abs(S1**2 - S2) ** 2
    return float(num / (s * N + abs(S1) ** 2) ** 2)


def g2_product_state(beta: complex, n: float, phases: np.ndarray) -> float:
    """g⁽²⁾ for N emitters in any identical product state with β = ⟨σ⁻⟩ and n = ⟨σ⁺σ⁻⟩, by writing σ⁻ = β + δσ and
    using the single-emitter central moments of a two-level system (σ⁻σ⁻ = 0): ⟨δσ⁺δσ⁻⟩ = n − |β|²,
    ⟨δσ⁻δσ⁻⟩ = −β², ⟨δσ⁺δσ⁻δσ⁻⟩ = −2β(n − |β|²), ⟨δσ⁺δσ⁺δσ⁻δσ⁻⟩ = 4|β|²n − 3|β|⁴."""
    phases = np.asarray(phases, float)
    N = phases.size
    b = complex(beta)
    b2 = abs(b) ** 2
    d = float(n) - b2
    phi = np.exp(-1j * phases)                          # E⁺ = Σ e^{−iφ} σ⁻
    S = np.sum(phi)
    S2 = np.sum(phi**2)
    c = b * S
    G1 = abs(c) ** 2 + N * d
    four = N * (4 * b2 * float(n) - 3 * b2**2) + 2 * N * (N - 1) * d**2 + b2**2 * (abs(S2) ** 2 - N)
    G2 = (abs(c) ** 4 - b2**2 * (np.conj(S) ** 2 * S2 + S**2 * np.conj(S2)) + 4 * abs(c) ** 2 * N * d
          - 8 * b2 * abs(S) ** 2 * d + four)
    return float(np.real(G2) / G1**2)


def g2_many_body(s: float, phases: Sequence[float]) -> float:
    """The same correlation from the explicit N-emitter density matrix ⊗ρ_ss and the operator Σ e^{−iφ_μ}σ⁻_μ
    (practical up to N ≈ 6)."""
    ss = two_level_steady_state(s)
    rho1 = ss["rho"]
    sm = np.array([[0, 0], [1, 0]], complex)            # σ⁻ = |g⟩⟨e| in the basis (|e⟩, |g⟩)
    N = len(phases)
    rho = np.array([[1.0]], complex)
    for _ in range(N):
        rho = np.kron(rho, rho1)
    dim = 2**N
    E = np.zeros((dim, dim), complex)
    for mu, ph in enumerate(phases):
        op = np.array([[1.0]], complex)
        for nu in range(N):
            op = np.kron(op, sm if nu == mu else np.eye(2))
        E += np.exp(-1j * ph) * op
    Ed = E.conj().T
    G1 = np.real(np.trace(rho @ Ed @ E))
    G2 = np.real(np.trace(rho @ Ed @ Ed @ E @ E))
    return float(G2 / G1**2)


def g2_forward_from_moments(s: float, n_emitters: int) -> float:
    """Forward direction (all phases equal) through the set-partition expansion of `qhhg.normally_ordered_moments`,
    fed with a purification of the steady state so that the pure-state routine sees the mixed single-emitter state."""
    from .optical_coherence import normally_ordered_moments
    rho = two_level_steady_state(s)["rho"]
    w, v = np.linalg.eigh(rho)
    psi = sum(np.sqrt(max(wk, 0.0)) * np.kron(v[:, k], np.eye(2)[k]) for k, wk in enumerate(w))
    sm = np.kron(np.array([[0, 0], [1, 0]], complex), np.eye(2))
    return float(normally_ordered_moments(sm, psi, int(n_emitters))["g2_zero"])


def chain_phases(n_emitters: int, phi: float) -> np.ndarray:
    """Phases μφ of a regular chain (φ = d n̂·k, the geometric phase between neighbours)."""
    return np.arange(1, int(n_emitters) + 1) * float(phi)


def chain_superbunching(s: float, n_emitters: int) -> float:
    """Reference Eq. 3: at a destructive-interference direction of a chain (S(k) = S(2k) = 0),
    g² = 4/(sN) + 2 − 2/N."""
    N = int(n_emitters)
    return 4.0 / (float(s) * N) + 2.0 - 2.0 / N


def generalized_structure_factor(phases: np.ndarray, m: int) -> complex:
    """S⁽ᵐ⁾(k), the sum of e^{i(φ_μ1+…+φ_μm)} over mutually distinct emitters, from the integer partitions of m
    (reference Eq. 6): Σ over cycle types (c_1, …, c_m) of (−1)^{m−Σc} m! Π_l S(lk)^{c_l}/(c_l! l^{c_l})."""
    m = int(m)
    S = {lval: structure_factor(phases, lval) for lval in range(1, m + 1)}
    total = 0.0 + 0.0j
    for parts in _partitions(m):
        counts = [parts.count(lval) for lval in range(1, m + 1)]
        term = (-1) ** (m - sum(counts)) * factorial(m)
        for lval, cl in zip(range(1, m + 1), counts):
            term = term * S[lval] ** cl / (factorial(cl) * lval**cl)
        total += term
    return complex(total)


def distinct_index_sum(phases: np.ndarray, m: int) -> complex:
    """Brute-force Σ over ordered tuples of m mutually distinct emitters of e^{i Σφ} (small N only)."""
    ph = np.exp(1j * np.asarray(phases, float))
    return complex(sum(np.prod(ph[list(idx)]) for idx in permutations(range(ph.size), int(m))))


def _partitions(m: int, largest=None):
    largest = m if largest is None else largest
    if m == 0:
        yield []
        return
    for k in range(min(m, largest), 0, -1):
        for rest in _partitions(m - k, k):
            yield [k] + rest


def lorentz_oscillator_g2(n_emitters: int, phases=None) -> float:
    """Damped driven harmonic oscillators relax to coherent states, so their scattered light is coherent: g² = 1 for
    any number and arrangement (reference Appendix A)."""
    return 1.0


def cloud_statistics(s: float, positions: np.ndarray, k_laser: np.ndarray, directions: np.ndarray) -> dict:
    """Intensity sN + |S|² and g² over observation directions for emitters at ``positions`` (units of 1/k), driven
    along ``k_laser`` (unit vector); the Pearson coefficient of log G⁽¹⁾ against 1 − exp(−g²) measures their
    anticorrelation."""
    R = np.asarray(positions, float)
    kL = np.asarray(k_laser, float)
    G1, g2 = [], []
    for u in np.asarray(directions, float):
        ph = R @ (u - kL)
        S1 = structure_factor(ph)
        G1.append(s * R.shape[0] + abs(S1) ** 2)
        g2.append(g2_independent_emitters(s, ph))
    G1, g2 = np.asarray(G1), np.asarray(g2)
    r = float(np.corrcoef(np.log(G1), 1 - np.exp(-g2))[0, 1])
    return {"intensity": G1, "g2": g2, "pearson": r, "g2_max": float(g2.max()), "g2_min": float(g2.min())}


__all__ = ["chain_phases", "chain_superbunching", "cloud_statistics", "distinct_index_sum", "g2_forward_from_moments",
           "g2_independent_emitters", "g2_many_body", "g2_product_state", "generalized_structure_factor",
           "lorentz_oscillator_g2", "structure_factor", "two_level_steady_state"]
