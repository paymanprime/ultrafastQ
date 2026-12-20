# SPDX-License-Identifier: MIT
"""Glauber optical coherence of high-harmonic radiation (Stammer, Rivera-Dean & Lewenstein, arXiv:2504.13287).

In the Heisenberg picture the harmonic mode q of an emitter that starts in the vacuum is pure source field,
a_q ∝ √q ∫dt e^{iω_q t} d(t), with the dipole operator d(t) = U†_sc(t) d U_sc(t) propagated by the semiclassical
Hamiltonian (the backaction of the quantized field on the electron is dropped, as in the paper).  Every field
correlation function therefore becomes a dipole correlation function, and two results follow that the library can
check exactly on its driven two-level emitter:

* **First order — why the semiclassical spectrum works.**  ⟨d(t₁)d(t₂)⟩ = ⟨d(t₁)⟩⟨d(t₂)⟩ + ⟨Δd(t₁)Δd(t₂)⟩ splits
  the spectrum into a *coherent* part |⟨d(ω_q)⟩|², which is exactly the semiclassical HHG spectrum with its parity
  selection rule, and an *incoherent* part from the dipole fluctuations.  For N uncorrelated emitters the coherent
  part scales as N² and the incoherent one as N, so the coherent fraction tends to one — the reason decades of
  semiclassical theory matched experiment.  For a two-level emitter d = σ_x gives the equal-time sum rule
  ⟨d⟩² + ⟨Δd²⟩ = 1 at every instant, a sharp check of the split.
* **Second order — antibunching.**  With a_q ∝ S_q, S_q = ∫dt e^{iω_q t} d(t) an operator on the emitter,
  g⁽²⁾(0) = ⟨S†S†SS⟩/⟨S†S⟩².  For a single emitter this is small — the electron cannot emit two harmonic photons
  at once — which is the paper's first prediction of photon antibunching in HHG.  For N uncorrelated identical
  emitters the normally ordered four-point function is a sum over set partitions of the four operator positions,
  each block a single-emitter moment weighted by N!/(N − b)!; the all-distinct term grows as N⁴|⟨S⟩|⁴ and g⁽²⁾(0)
  returns to one, the classical coherent value.

What a two-level emitter can and cannot show.  The paper's single-atom results come from an SFA model of hydrogen,
where the incoherent part is a sum over *continuum* states (its Eq. 49); that sum smears the harmonic peaks and makes
the single-atom spectrum incoherent-dominated at high orders, and it gives g⁽²⁾(0) ≈ 5 × 10⁻³ at the 11th harmonic.
A two-level emitter has a single excited state, so its incoherent spectrum keeps harmonic structure and its
high-order emission is coherent-dominated off resonance.  The same two qualitative claims do appear where a
two-level system is in its own nonclassical regime — weak resonant driving, the resonance-fluorescence case the paper
starts from: the emission is then mostly incoherent and the fundamental and third harmonic are antibunched.  The
structural results (the split, the sum rule, the N² and N scalings, first-order coherence, the return to g⁽²⁾ = 1)
are model independent and exact here; the SFA numbers stay outside this module."""

from __future__ import annotations

from itertools import product
from typing import Optional, Sequence

import numpy as np

from .strong_field_pairs import SFPGSource, _propagator


def _heisenberg_dipoles(source: SFPGSource) -> dict:
    """Heisenberg dipole operators d_H(t) = U†(t) σ_x U(t) on the emitter, and the initial state."""
    t = source.t
    U = _propagator(source.gap, source.field(t), float(t[1] - t[0]))
    X = np.array([[0, 1], [1, 0]], complex)
    dH = np.einsum("tji,jk,tkl->til", U.conj(), X, U)          # U† X U for each time
    psi0 = np.array([1.0, 0.0], complex)
    return {"t": t, "d_ops": dH, "psi0": psi0}


def dipole_correlations(source: SFPGSource) -> dict:
    """⟨d(t)⟩, the *non-time-ordered* two-time correlation G(t₁, t₂) = ⟨d(t₁)d(t₂)⟩ that the spectrum needs, and its
    fluctuation part ΔG = G − ⟨d(t₁)⟩⟨d(t₂)⟩ (the time-ordered connected correlation of `strong_field_pairs` is the
    same object symmetrized by time ordering)."""
    h = _heisenberg_dipoles(source)
    v = np.einsum("tij,j->ti", h["d_ops"], h["psi0"])          # d_H(t)|ψ0⟩
    d_mean = np.real(np.einsum("i,ti->t", h["psi0"].conj(), v))
    G = v.conj() @ v.T                                          # ⟨ψ0| d(t1) d(t2) |ψ0⟩, d Hermitian
    dG = G - np.outer(d_mean, d_mean)
    return {"t": h["t"], "d_mean": d_mean, "G": G, "fluctuation": dG,
            "equal_time_power": np.real(np.diag(G)), "coherent_power": d_mean**2,
            "incoherent_power": np.real(np.diag(dG))}


def spectrum_decomposition(source: SFPGSource, eta: np.ndarray, *, window: bool = True) -> dict:
    """Coherent and incoherent parts of the harmonic spectrum on a grid of η = ω/ω₀ (paper Eqs. 29–36, 49):
    S_coh(ω) = |∫dt e^{iωt} ⟨d(t)⟩|²,  S_inc(ω) = ∫∫dt₁dt₂ e^{−iω(t₁−t₂)} ⟨Δd(t₁)Δd(t₂)⟩, both times ω² … omitted —
    the common ω-dependent prefactor q² cancels in every ratio used here."""
    c = dipole_correlations(source)
    t = c["t"]
    dt = float(t[1] - t[0])
    win = np.hanning(t.size) if window else np.ones(t.size)
    w = source.omega0 * np.asarray(eta, float)
    E = np.exp(1j * np.outer(w, t)) * win * dt                 # rows: e^{iωt}
    d_w = E @ c["d_mean"]
    s_coh = np.abs(d_w) ** 2
    s_inc = np.real(np.einsum("wi,ij,wj->w", E.conj(), c["fluctuation"], E))
    return {"eta": np.asarray(eta, float), "S_coh": s_coh, "S_inc": s_inc, "S_total": s_coh + s_inc,
            "coherent_fraction": s_coh / np.maximum(s_coh + s_inc, 1e-300)}


def coherent_fraction(s_coh: float, s_inc: float, n_emitters: int) -> float:
    """N² S_coh / (N² S_coh + N S_inc) for N uncorrelated identical emitters (paper Eqs. 56–57)."""
    n = float(n_emitters)
    return float(n * n * s_coh / max(n * n * s_coh + n * s_inc, 1e-300))


def parity_contrast(values: np.ndarray, eta: np.ndarray, orders: Sequence[int]) -> float:
    """Mean of a spectrum on odd harmonic orders over its mean on the even ones next to them."""
    eta = np.asarray(eta, float)
    odd = [values[int(np.argmin(np.abs(eta - q)))] for q in orders if q % 2 == 1]
    even = [values[int(np.argmin(np.abs(eta - q)))] for q in orders if q % 2 == 0]
    return float(np.mean(odd) / max(np.mean(even), 1e-300))


def harmonic_mode_operator(source: SFPGSource, order: float, *, window: bool = True) -> dict:
    """S_q = ∫dt e^{iω_q t} d_H(t): the harmonic annihilation operator's source term as an operator on the emitter."""
    h = _heisenberg_dipoles(source)
    t = h["t"]
    win = np.hanning(t.size) if window else np.ones(t.size)
    wts = np.exp(1j * source.omega0 * float(order) * t) * win * float(t[1] - t[0])
    S = np.einsum("t,tij->ij", wts, h["d_ops"])
    return {"S": S, "psi0": h["psi0"], "order": float(order)}


def _set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in _set_partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]
        yield [[first]] + part


def _ordered_moment(ops: list, psi0: np.ndarray) -> complex:
    m = np.eye(psi0.size, dtype=complex)
    for o in ops:
        m = m @ o
    return complex(psi0.conj() @ m @ psi0)


def normally_ordered_moments(S: np.ndarray, psi0: np.ndarray, n_emitters: int) -> dict:
    """⟨S_N†S_N⟩ and ⟨S_N†S_N†S_N S_N⟩ for S_N = Σ_i S_i over N uncorrelated identical emitters, by the exact
    expansion over set partitions of the operator positions: each block is a single-emitter ordered moment and the
    block count b carries the falling factorial N!/(N − b)! (different emitters commute, the product state factorizes)."""
    Sd = S.conj().T
    N = int(n_emitters)

    def falling(b):
        out = 1.0
        for k in range(b):
            out *= (N - k)
        return out

    def expand(ops):
        total = 0.0 + 0.0j
        for part in _set_partitions(list(range(len(ops)))):
            b = len(part)
            if b > N:
                continue
            val = falling(b)
            for block in part:
                val *= _ordered_moment([ops[k] for k in sorted(block)], psi0)
            total += val
        return total

    n1 = expand([Sd, S])
    n2 = expand([Sd, Sd, S, S])
    return {"mean_photons": float(np.real(n1)), "second_moment": float(np.real(n2)),
            "g2_zero": float(np.real(n2) / max(np.real(n1) ** 2, 1e-300)), "n_emitters": N}


def g2_zero(source: SFPGSource, order: float, n_emitters: int = 1) -> dict:
    """Normalized intensity correlation g⁽²⁾(0) of harmonic ``order`` from N uncorrelated emitters (paper Eq. 63):
    below one for a single emitter (antibunching), returning to one as N grows."""
    op = harmonic_mode_operator(source, order)
    out = normally_ordered_moments(op["S"], op["psi0"], n_emitters)
    out["order"] = float(order)
    return out


def g2_zero_tensor_product(S: np.ndarray, psi0: np.ndarray, n_emitters: int) -> float:
    """Brute-force check of :func:`normally_ordered_moments` on the explicit N-emitter tensor product (small N)."""
    N = int(n_emitters)
    d = psi0.size
    eye = np.eye(d, dtype=complex)
    SN = np.zeros((d**N, d**N), complex)
    for i in range(N):
        mats = [S if k == i else eye for k in range(N)]
        term = mats[0]
        for m in mats[1:]:
            term = np.kron(term, m)
        SN = SN + term
    state = psi0
    for _ in range(N - 1):
        state = np.kron(state, psi0)
    SNd = SN.conj().T
    n1 = np.real(state.conj() @ SNd @ SN @ state)
    n2 = np.real(state.conj() @ SNd @ SNd @ SN @ SN @ state)
    return float(n2 / max(n1**2, 1e-300))


def first_order_coherence(source: SFPGSource, order: float, tau: Optional[float] = None, *, n_emitters: int = 1,
                          window_cycles: float = 2.0) -> float:
    """|g⁽¹⁾(τ)| of the field of harmonic ``order`` between the times t₀ − τ/2 and t₀ + τ/2 about the middle of the
    pulse, from the two-time correlation of the dipole:

        g⁽¹⁾(τ) = ⟨S_a† S_b⟩ / √(⟨S_a† S_a⟩ ⟨S_b† S_b⟩),      S_x = ∫dt w(t − t_x) e^{iω_q t} d_H(t),

    the harmonic's source field seen through a Hann window of ``window_cycles`` driver periods at each of the two
    times (the correlation ⟨d(t₁)d(t₂)⟩ of :func:`dipole_correlations`, filtered at ω_q).  ``tau`` is in atomic
    units and defaults to one period of the driver.  For ``n_emitters`` uncorrelated identical emitters
    ⟨S_a†S_b⟩_N = N(N − 1)⟨S_a⟩*⟨S_b⟩ + N⟨S_a†S_b⟩.

    The coherent part ⟨S_a⟩*⟨S_b⟩ factorizes, so alone it has |g⁽¹⁾| = 1: that is the first-order coherence of HHG
    (paper Eq. 42).  The dipole fluctuations lower it (|g⁽¹⁾| ≤ 1 by the Cauchy–Schwarz inequality): a single emitter
    is first-order coherent only as far as its emission is coherent, and N emitters approach one as the N² coherent
    part outgrows the N incoherent one."""
    h = _heisenberg_dipoles(source)
    t = h["t"]
    period = 2.0 * np.pi / source.omega0
    tau = period if tau is None else float(tau)
    half = 0.5 * float(window_cycles) * period
    t0 = 0.5 * (t[0] + t[-1])
    if t0 - 0.5 * abs(tau) - half < t[0] - 1e-9 or t0 + 0.5 * abs(tau) + half > t[-1] + 1e-9:
        raise ValueError("the two windows do not fit in the pulse: lower tau or window_cycles")
    carrier = np.exp(1j * source.omega0 * float(order) * t) * float(t[1] - t[0])

    def windowed(centre):
        x = (t - centre) / half
        w = np.where(np.abs(x) < 1.0, 0.5 * (1.0 + np.cos(np.pi * x)), 0.0)
        return np.einsum("t,tij->ij", carrier * w, h["d_ops"])

    Sa, Sb = windowed(t0 - 0.5 * tau), windowed(t0 + 0.5 * tau)
    psi0, N = h["psi0"], float(int(n_emitters))
    if N < 1:
        raise ValueError("at least one emitter")

    def corr(A, B):
        mean = np.conj(_ordered_moment([A], psi0)) * _ordered_moment([B], psi0)
        return N * (N - 1.0) * mean + N * _ordered_moment([A.conj().T, B], psi0)

    den = float(np.sqrt(np.real(corr(Sa, Sa)) * np.real(corr(Sb, Sb))))
    return float(abs(corr(Sa, Sb)) / max(den, 1e-300))


__all__ = ["coherent_fraction", "dipole_correlations", "first_order_coherence", "g2_zero", "g2_zero_tensor_product",
           "harmonic_mode_operator", "normally_ordered_moments", "parity_contrast", "spectrum_decomposition"]
_ = product
