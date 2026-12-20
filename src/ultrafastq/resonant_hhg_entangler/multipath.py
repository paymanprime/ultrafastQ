# SPDX-License-Identifier: MIT
"""Higher-rank pair correlations: genuine Cauchy–Schwarz violation.

The base :func:`entangled_harmonic_state` builds a RANK-ONE pair
matrix ξ ∝ GGᵀ: every harmonic projects onto one squeezed supermode,
so cross-correlations equal auto-correlations and the comb sits
EXACTLY AT the Cauchy–Schwarz boundary (documented limitation). This
module restores the multi-pathway structure of the dressed-state
emission and takes the comb strictly BEYOND the boundary, two ways:

* :func:`mollow_pair_state` — the pair members of the bridge-and-
  return channel land on OPPOSITE dressed (Mollow) sidebands: each
  harmonic order q carries a q⁺ = qω + Ω_gen and a q⁻ = qω − Ω_gen
  mode, and the pair matrix couples the two combs,
  ``ξ[q⁺, q'⁻] ∝ −κ²R_eff G_q G_q'`` (rank 2, twin-beam structure).
  Cross-comb harmonic pairs are then genuine twin beams:
  ``g²(q⁺, q'⁻) > √(g²(q⁺)g²(q'⁻))`` STRICTLY — the hyper-Raman
  Cauchy–Schwarz violation — while same-comb pairs remain at the
  boundary (they still share a supermode).
* :func:`multipath_harmonic_state` — the pump-shape control made
  structural: the pulse is sliced into time windows, each with its own
  instantaneous mixing angle θ(t), weight ∫f²sin²2θ, spectral profile
  (windowed FT) and — with a chirped pump — its own carrier phase.
  ``ξ = −κ²Σ_s w_s G⁽ˢ⁾G⁽ˢ⁾ᵀ`` has rank up to the number of distinct
  pathways: the pair-supermode number K_pair becomes a pump-controlled
  quantity. With one slice and no chirp this reproduces the base
  rank-one construction EXACTLY (regression anchor).
* :func:`xi_rank_analysis` — Takagi spectrum of the complex symmetric
  ξ (singular values), effective pair-supermode number
  ``K_pair = (Σλ)²/Σλ²``.

Provenance: multi-pathway structure per Yi et al., PRX 15, 011023
(2025) (peer-reviewed) — the Mollow sideband picture of the dressed
emission; the rank-one limitation and this refinement are documented
in the base module.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .entangler import (
    GAIN_WIDTH_ORDERS,
    _gain_coordinate,
    _gain_profile,
    _gain_provenance,
    _state_from_xi,
    dressed_state_transitions,
    effective_resonance_factor,
    pump_envelope,
)
from .microscopic import STRUCTURAL_SCOPE

# ---------------------------------------------------------------------------
# rank analysis
# ---------------------------------------------------------------------------

def xi_rank_analysis(xi: np.ndarray) -> dict:
    """Takagi spectrum of the (complex symmetric) pair matrix and the
    effective pair-supermode number K_pair = (Σλ)²/Σλ²."""
    lam = np.linalg.svd(np.asarray(xi, dtype=complex),
                        compute_uv=False)
    lam = lam[lam > 1e-12 * max(lam.max(), 1e-300)]
    k_pair = float(lam.sum() ** 2 / np.sum(lam**2)) if len(lam) \
        else 0.0
    return {
        "takagi_values": lam,
        "numerical_rank": int(len(lam)),
        "k_pair": k_pair,
    }


# ---------------------------------------------------------------------------
# mechanism 1: Mollow-pair (cross-sideband) structure
# ---------------------------------------------------------------------------

def mollow_pair_state(
    harmonic_orders: Sequence[float],
    rabi_peak: float = 0.5,
    detuning: float = 0.0,
    coupling_pair: float = 0.35,
    envelope_kind: str = "sin2",
    flat_fraction: float = 0.5,
    omega: float = 0.057,
    n_cycles: int = 10,
    n_t: int = 4000,
    gain_center: Optional[float] = None,
    gain_width: float = GAIN_WIDTH_ORDERS,
) -> dict:
    """Bridge pairs on opposite Mollow sidebands: a twin-beam comb.

    Modes 0..K−1 are the UPPER sidebands q⁺ = qω + Ω_gen, modes
    K..2K−1 the LOWER q⁻ = qω − Ω_gen. The pair matrix couples the
    combs (``ξ[i⁺, j⁻] = −κ²R_eff Ĝ_i Ĝ_j``, rank 2): cross-comb
    harmonic pairs violate Cauchy–Schwarz STRICTLY (twin-beam
    ``g²_× = 2 + 1/n̄`` structure against thermal-like autos);
    same-comb pairs remain at the boundary. ``Ĝ_q`` is the assumed gain
    profile of :func:`entangled_harmonic_state` (``gain_center``,
    ``gain_width`` in harmonic orders), reported as ``"gain_profile"``.
    """
    q, center, width, x = _gain_coordinate(harmonic_orders, gain_center, gain_width)
    K = len(q)
    T = n_cycles * 2 * np.pi / omega
    t = np.linspace(0.0, T, n_t)
    f = pump_envelope(t, envelope_kind, flat_fraction)
    r_eff = effective_resonance_factor(t, f, rabi_peak, detuning)
    G = _gain_profile(x, t, f)
    xi = np.zeros((2 * K, 2 * K), dtype=complex)
    block = -(coupling_pair**2) * r_eff * np.outer(G, G)
    xi[:K, K:] = block
    xi[K:, :K] = block.T
    dressed = dressed_state_transitions(rabi_peak, detuning, omega)
    Og = dressed["splitting"]
    freqs = np.concatenate([q * omega + Og, q * omega - Og])
    return {
        "state": _state_from_xi(xi, np.zeros(2 * K, dtype=complex)),
        "xi": xi,
        "model_scope": STRUCTURAL_SCOPE,
        "gain_profile": _gain_provenance(q, center, width, G),
        "magnitude_provenance": f"input: coupling_pair, gain profile (centre H{center:g}, width {width:g} orders)",
        "frequencies": freqs,
        "r_eff": r_eff,
        "dressed": dressed,
        "upper_modes": list(range(K)),
        "lower_modes": list(range(K, 2 * K)),
    }


# ---------------------------------------------------------------------------
# mechanism 2: time-sliced multi-pathway comb
# ---------------------------------------------------------------------------

def multipath_xi(
    harmonic_orders: Sequence[float],
    rabi_peak: float = 0.5,
    detuning: float = 0.0,
    coupling_pair: float = 0.35,
    envelope_kind: str = "sin2",
    flat_fraction: float = 0.5,
    omega: float = 0.057,
    n_cycles: int = 10,
    n_t: int = 4000,
    n_time_slices: int = 1,
    chirp: float = 0.0,
    gain_center: Optional[float] = None,
    gain_width: float = GAIN_WIDTH_ORDERS,
) -> dict:
    """Rank-S pair matrix from S time slices of the dressed dynamics.

    Slice s contributes weight ``w_s = ∫_s f² sin²2θ dt / ∫ f² dt``
    and profile ``G⁽ˢ⁾_q = ∫_s f e^{i[2π(q−q_c)/(wT) + chirp·(t−T/2)]t} dt``
    (per-slice normalized): ``ξ = −κ² Σ_s w_s Ĝ⁽ˢ⁾Ĝ⁽ˢ⁾ᵀ``, with the centre
    ``q_c`` and the width ``w`` of the assumed gain profile of
    :func:`entangled_harmonic_state` (``gain_center``, ``gain_width`` in
    harmonic orders; reported as ``"gain_profile"``).
    ``n_time_slices=1, chirp=0`` reproduces the base rank-one ξ
    exactly. A chirped pump makes the slice phases genuinely distinct
    — K_pair grows with slicing: pump-controlled multimode pair
    structure.
    """
    q, center, width, x = _gain_coordinate(harmonic_orders, gain_center, gain_width)
    T = n_cycles * 2 * np.pi / omega
    t = np.linspace(0.0, T, n_t)
    f = pump_envelope(t, envelope_kind, flat_fraction)
    w2 = f**2
    norm = np.trapezoid(w2, t)
    Om_t = rabi_peak * f
    s2 = Om_t**2 / (Om_t**2 + detuning**2 + 1e-300)
    edges = np.linspace(0, n_t, n_time_slices + 1).astype(int)
    xi = np.zeros((len(q), len(q)), dtype=complex)
    slice_info = []
    for s in range(n_time_slices):
        sl = slice(edges[s], max(edges[s + 1], edges[s] + 2))
        ts, fs = t[sl], f[sl]
        w_s = float(np.trapezoid(w2[sl] * s2[sl], ts) / norm)
        phase = (x[:, None] * (2.0 * np.pi / T)
                 + chirp * (ts[None, :] - T / 2))
        Gs = np.trapezoid(fs[None, :] * np.exp(1j * phase * ts[None, :]),
                          ts, axis=1)
        gmax = np.abs(Gs).max()
        if gmax > 0:
            Gs = Gs / gmax
        xi += -(coupling_pair**2) * w_s * np.outer(Gs, Gs)
        slice_info.append({"weight": w_s})
    return {
        "xi": xi,
        "slices": slice_info,
        "r_eff_total": float(sum(s["weight"] for s in slice_info)),
        "gain_profile": _gain_provenance(q, center, width, _gain_profile(x, t, f)),
    }


def multipath_harmonic_state(
    harmonic_orders: Sequence[float],
    n_time_slices: int = 1,
    chirp: float = 0.0,
    coupling_coherent: float = 0.0,
    **kwargs,
) -> dict:
    """Multi-pathway entangled comb (state from :func:`multipath_xi`).

    Returns the state, ξ, and its rank analysis; K_pair is the pump-controlled pair-supermode number.
    ``coupling_coherent`` adds the diagonal (coherent) channel of the base model, α_q = −i κ_c C_eff Ĝ_q over the whole
    pulse, so one slice without chirp reproduces :func:`entangled_harmonic_state` exactly, mean and covariance.
    """
    out = multipath_xi(harmonic_orders,
                       n_time_slices=n_time_slices, chirp=chirp,
                       **kwargs)
    n = len(harmonic_orders)
    alphas = np.zeros(n, dtype=complex)
    if coupling_coherent != 0.0:
        from .entangler import entangled_harmonic_state

        alphas = entangled_harmonic_state(
            harmonic_orders, coupling_coherent=coupling_coherent,
            include_bridge=False, **kwargs)["alphas"]
    st = _state_from_xi(out["xi"], alphas)
    return {
        "state": st,
        "alphas": alphas,
        "xi": out["xi"],
        "rank": xi_rank_analysis(out["xi"]),
        "r_eff_total": out["r_eff_total"],
        "gain_profile": out["gain_profile"],
    }
