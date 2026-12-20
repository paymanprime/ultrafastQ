# SPDX-License-Identifier: MIT
"""OAM-entangled harmonic pairs: the quantum layer of structured-light HHG.

Strong-field pair generation from an OAM-carrying pump conserves orbital
angular momentum photon-by-photon: a pair born from q pump photons of
charge ℓ_p obeys

``ℓ_s + ℓ_i = q ℓ_p``,

the OAM analog of the SFPG energy ridge ω_s + ω_i = qω₀. The joint OAM
amplitude ("spiral spectrum") is anti-correlated along the conservation
line with a finite spiral bandwidth set by the mode overlap — the direct
high-order generalization of SPDC OAM entanglement.

* :func:`oam_pair_state` — the joint amplitude c(ℓ_s, ℓ_i) on the
  conservation ridge with Gaussian spiral envelope; Schmidt
  decomposition, spiral spectrum, entanglement entropy, heralded purity.
* :func:`oam_bell_state` / :func:`chsh_value` — the {|ℓ⟩, |−ℓ⟩} qubit
  subspace: Bell pair (|ℓ,−ℓ⟩ + |−ℓ,ℓ⟩)/√2, analyzer correlations
  ``E(θ_a, θ_b) = cos(θ_a − θ_b)``, and the CHSH value (2√2 anchor) —
  the experiment-facing nonlocality test for harmonic OAM pairs.
* :func:`heralded_oam_state` — conditional single-photon OAM
  distribution and purity = 1/K.
* :func:`hybrid_frequency_oam_state` — chains onto
  :func:`ultrafastq.theory.sfpg_jsa`: for factorized degrees of freedom
  the total Schmidt number is the PRODUCT ``K_total = K_freq × K_OAM``
  (verified numerically) — hyperentangled XUV pairs.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# the OAM pair state
# ---------------------------------------------------------------------------

def oam_pair_amplitude(
    l_s: np.ndarray, l_i: np.ndarray, q: int, l_pump: int,
    spiral_width: float,
) -> np.ndarray:
    """Joint OAM amplitude c(ℓ_s, ℓ_i) of an SFPG pair.

    Exact conservation ``ℓ_s + ℓ_i = q ℓ_p`` (Kronecker ridge) times a
    Gaussian spiral envelope in the anti-correlated difference
    coordinate, ``exp[−(ℓ_s − ℓ_i)²/(4w²)]``; normalized.
    """
    Ls, Li = np.meshgrid(l_s, l_i, indexing="ij")
    ridge = (Ls + Li == q * l_pump).astype(float)
    env = np.exp(-((Ls - Li) ** 2) / (4.0 * max(spiral_width, 1e-9) ** 2))
    c = ridge * env
    norm = np.sqrt(np.sum(np.abs(c) ** 2))
    return c / norm if norm > 0 else c


def oam_pair_state(
    q: int, l_pump: int, l_max: int = 12, spiral_width: float = 3.0,
) -> dict:
    """Full OAM-entangled pair state of harmonic-pair generation.

    Parameters
    ----------
    q : int
        Pump-photon order of the pair process (SFPG q).
    l_pump : int
        Pump OAM charge per photon.
    l_max : int
        OAM grid half-width (grid centered on the conservation value).
    spiral_width : float
        Spiral bandwidth w (mode-overlap parameter; grows with the ratio
        of pump waist to detection mode waist, as in SPDC).

    Returns
    -------
    dict
        ``"amplitude"`` — c(ℓ_s, ℓ_i); ``"l_grid_s"``, ``"l_grid_i"``;
        ``"schmidt_number"``, ``"entropy_bits"``, ``"spiral_spectrum"``
        — the heralded marginal P(ℓ_s); ``"conservation_total"`` = qℓ_p.
    """
    L0 = q * l_pump
    ls = np.arange(L0 // 2 - l_max, L0 // 2 + l_max + 1)
    li = L0 - ls[::-1]  # symmetric grid around the ridge
    li = np.arange(L0 - ls.max(), L0 - ls.min() + 1)
    c = oam_pair_amplitude(ls, li, q, l_pump, spiral_width)
    U, s, Vt = np.linalg.svd(c)
    lam = s**2
    lam = lam / lam.sum()
    K = 1.0 / np.sum(lam**2)
    ent = float(-np.sum(lam[lam > 1e-15] * np.log2(lam[lam > 1e-15])))
    spiral = np.sum(np.abs(c) ** 2, axis=1)
    return {
        "amplitude": c,
        "l_grid_s": ls,
        "l_grid_i": li,
        "schmidt_number": float(K),
        "entropy_bits": ent,
        "spiral_spectrum": spiral,
        "conservation_total": int(L0),
    }


def heralded_oam_state(pair: dict, herald_l_i: int) -> dict:
    """Signal OAM state conditioned on detecting the idler at ℓ_i.

    Conservation makes the heralded state a single OAM value
    ``ℓ_s = qℓ_p − ℓ_i`` (per-outcome purity 1); the UNCONDITIONED
    heralded-source purity over idler outcomes is 1/K.
    """
    li = pair["l_grid_i"]
    if herald_l_i not in li:
        raise ValueError("herald value outside grid")
    col = pair["amplitude"][:, int(np.where(li == herald_l_i)[0][0])]
    p = np.abs(col) ** 2
    tot = p.sum()
    if tot < 1e-30:
        raise ValueError("herald probability ~ 0 at this l_i")
    lam = pair["schmidt_number"]
    return {
        "l_grid_s": pair["l_grid_s"],
        "p_ls": p / tot,
        "herald_probability": float(tot),
        "source_purity": float(1.0 / lam),
        "l_s_expected": int(pair["conservation_total"] - herald_l_i),
    }


# ---------------------------------------------------------------------------
# OAM Bell pairs and CHSH
# ---------------------------------------------------------------------------

def oam_bell_state(l: int = 1) -> dict:
    """The {|ℓ⟩, |−ℓ⟩} Bell pair ``(|ℓ,−ℓ⟩ + |−ℓ,ℓ⟩)/√2``.

    Returns the 2×2 amplitude in the qubit subspace (row = signal ∈
    {ℓ, −ℓ}, column = idler) plus its entanglement diagnostics
    (entropy = 1 bit; log-negativity = 1).
    """
    c = np.array([[0.0, 1.0], [1.0, 0.0]]) / np.sqrt(2.0)
    lam = np.linalg.svd(c, compute_uv=False) ** 2
    ent = float(-np.sum(lam * np.log2(lam)))
    return {"amplitude": c, "l": int(l), "entropy_bits": ent,
            "log_negativity": float(np.log2(np.sum(
                np.linalg.svd(c, compute_uv=False)) ** 2))}


def oam_analyzer_correlation(amplitude: np.ndarray, theta_a: float,
                             theta_b: float) -> float:
    """Analyzer correlation E(θ_a, θ_b) in the OAM qubit subspace.

    Each side projects onto ``(|ℓ⟩ ± e^{iθ}|−ℓ⟩)/√2`` (superposition
    analyzers — fork holograms in practice);
    ``E = P₊₊ + P₋₋ − P₊₋ − P₋₊``. For the Bell pair:
    ``E = cos(θ_a − θ_b)`` exactly.
    """
    c = np.asarray(amplitude, dtype=complex)
    E = 0.0
    for sa in (+1, -1):
        va = np.array([1.0, sa * np.exp(1j * theta_a)]) / np.sqrt(2.0)
        for sb in (+1, -1):
            vb = np.array([1.0, sb * np.exp(1j * theta_b)]) / np.sqrt(2.0)
            amp = np.conj(va) @ c @ np.conj(vb)
            E += sa * sb * np.abs(amp) ** 2
    return float(E)


def chsh_value(amplitude: np.ndarray,
               angles: Optional[Sequence[float]] = None) -> float:
    """CHSH combination S = E(a,b) − E(a,b′) + E(a′,b) + E(a′,b′).

    Default angles (0, π/2, π/4, 3π/4) are optimal for the Bell pair's
    ``E = cos(θ_a − θ_b)`` → S = 2√2 (Tsirelson), the nonlocality
    anchor; any separable OAM state stays ≤ 2.
    """
    a, ap, b, bp = angles if angles is not None else (0.0, np.pi / 2,
                                                      np.pi / 4,
                                                      3 * np.pi / 4)
    E = oam_analyzer_correlation
    return float(E(amplitude, a, b) - E(amplitude, a, bp)
                 + E(amplitude, ap, b) + E(amplitude, ap, bp))


# ---------------------------------------------------------------------------
# hybrid frequency x OAM hyperentanglement
# ---------------------------------------------------------------------------

def hybrid_frequency_oam_state(
    omega_s: np.ndarray, omega_i: np.ndarray, q: int, omega0: float,
    pump_sigma: float, l_pump: int, l_max: int = 10,
    spiral_width: float = 2.5, **jsa_kwargs,
) -> dict:
    """Hyperentangled SFPG pair: frequency JSA ⊗ OAM spiral amplitude.

    For factorized degrees of freedom the joint Schmidt number
    multiplies: ``K_total = K_freq × K_OAM`` — verified numerically by
    SVD of the full (ω, ℓ) amplitude. Chains directly onto
    :func:`ultrafastq.theory.sfpg_jsa`.

    Returns
    -------
    dict
        ``"K_freq"``, ``"K_oam"``, ``"K_total"``, ``"entropy_total_bits"``
        (= S_freq + S_OAM for the product structure).
    """
    from ..theory.sfpg import sfpg_jsa, sfpg_schmidt_analysis

    jsa = sfpg_jsa(omega_s, omega_i, q, omega0, pump_sigma, **jsa_kwargs)
    fr = sfpg_schmidt_analysis(jsa)
    oam = oam_pair_state(q, l_pump, l_max=l_max, spiral_width=spiral_width)

    # full product amplitude and its exact Schmidt analysis
    full = np.kron(jsa, oam["amplitude"])
    s = np.linalg.svd(full, compute_uv=False)
    lam = s**2
    lam = lam / lam.sum()
    K_tot = 1.0 / np.sum(lam**2)
    ent = float(-np.sum(lam[lam > 1e-15] * np.log2(lam[lam > 1e-15])))
    return {
        "K_freq": fr["schmidt_number"],
        "K_oam": oam["schmidt_number"],
        "K_total": float(K_tot),
        "entropy_total_bits": ent,
        "entropy_freq_bits": fr["entropy_bits"],
        "entropy_oam_bits": oam["entropy_bits"],
    }
