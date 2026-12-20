# SPDX-License-Identifier: MIT
"""HHG-conditioned cat and kitten states (Lewenstein et al. 2021),
formalized on the SumOfGaussians core.

Conditioning the fundamental mode on high-harmonic generation
projects the shifted coherent state with (1 − |α⟩⟨α|), producing

    |φ_post⟩ ∝ |α + δα⟩ − ζ |α⟩,     ζ = ⟨α | α + δα⟩,

a genuine optical Schrödinger cat for intermediate |ζ| and, in the
δα → 0 limit, the "kitten" (shifted single photon)
(â† − α*)|α⟩ = D(α)|1⟩ with the closed-form Wigner
W(β) = (1/π)(4|β − α|² − 1) e^{−2|β − α|²} (x-p measure). Both closed
forms, the CSS photon-number law P(n) = |Σ a_i e^{−|α_i|²/2} α_i^n /
√n!|², and cross-checks against the existing qed.CoherentSuperposition
and the qutip_bridge Fock oracle are enforced in the test suite.

Anchors: Lewenstein, Ciappina, Pisanty, Rivera-Dean, Stammer,
Lamprou, Tzallas, Nature Physics 17, 1104 (2021); Stammer et al.,
PRX Quantum 4, 010201 (2023), Eqs. 7, 13-15, 53; Rivera-Dean et al.,
PRA 105, 033714 (2022) (nine-photon shifted cat).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .states import SumOfGaussians


def conditioned_cat_state(alpha: complex, delta_alpha: complex) -> dict:
    """The HHG-conditioned cat |φ⟩ ∝ |α+δα⟩ − ζ|α⟩ as an exact
    SumOfGaussians, with its conditioning data."""
    alpha = complex(alpha)
    da = complex(delta_alpha)
    # ζ = ⟨α|α+δα⟩ = exp(−|δα|²/2 + i Im(α* δα)): formed from the
    # separation and the (small) phase, never from |α|²-sized terms
    zeta = np.exp(-abs(da)**2 / 2 + 1j * np.imag(np.conj(alpha) * da))
    st = SumOfGaussians.coherent_superposition(
        [alpha + da, alpha], [1.0, -zeta])
    norm2 = 1.0 - abs(zeta)**2      # ⟨φ|φ⟩ before normalization
    return {
        "state": st,
        "zeta": complex(zeta),
        "overlap_magnitude": float(abs(zeta)),
        "norm2": float(norm2),
        "regime": "kitten-like" if abs(zeta) > 0.9 else "cat",
    }


def kitten_state(alpha: complex) -> SumOfGaussians:
    """The kitten (shifted single photon) (â†−α*)|α⟩ = D(α)|1⟩,
    exact as a displaced Fock-1 polynomial×Gaussian."""
    alpha = complex(alpha)
    d = np.array([np.sqrt(2) * alpha.real, np.sqrt(2) * alpha.imag])
    return SumOfGaussians.fock1().displace(d)


def kitten_wigner_reference(x: np.ndarray, p: np.ndarray,
                            alpha: complex, *, indexing: str = "ij") -> np.ndarray:
    """Closed-form Lewenstein-2021 kitten Wigner (x-p measure):
    (1/π)(4|β−α|² − 1) e^{−2|β−α|²}. ``indexing="ij"`` (default): rows x,
    columns p; ``"xy"``: rows p, columns x."""
    X, P = np.meshgrid(np.asarray(x, float), np.asarray(p, float),
                       indexing=indexing)
    beta = (X + 1j * P) / np.sqrt(2)
    d2 = np.abs(beta - complex(alpha))**2
    return (1.0 / np.pi) * (4 * d2 - 1) * np.exp(-2 * d2)


def css_photon_distribution(amplitudes: Sequence[complex],
                            coeffs: Sequence[complex],
                            n_max: Optional[int] = None) -> np.ndarray:
    """Photon-number law of a coherent-state superposition
    (Stammer PRX Quantum 4, 010201, Eq. 15):
    P(n) = |Σ_i a_i e^{−|α_i|²/2} α_i^n / √n!|² / ⟨ψ|ψ⟩ for n = 0..n_max.

    The norm ⟨ψ|ψ⟩ = Σ_ij a_i a_j* ⟨α_j|α_i⟩ is the closed form, not the sum over the cut, so the values are the
    exact probabilities and their sum is the weight the cut holds (one only when ``n_max`` covers the state).  The
    amplitudes are evaluated in logarithms, at any brightness.  ``n_max=None`` takes the mean photon number plus
    twelve standard deviations from :func:`~ultrafastq.nongaussian.css_photon_moments`."""
    from scipy.special import gammaln

    from .states import _stable_overlap

    amps = np.array([complex(a) for a in amplitudes])
    cs = np.array([complex(c) for c in coeffs])
    center = complex(np.mean(amps))
    norm = float(np.real(sum(ci * np.conj(cj) * _stable_overlap(ai, aj, center)
                             for ai, ci in zip(amps, cs) for aj, cj in zip(amps, cs))))
    if not norm > 0:
        raise ValueError("the superposition has no norm")
    if n_max is None:
        from .witnesses import css_photon_moments
        m = css_photon_moments(amps, cs)
        n_max = int(np.ceil(m["mean_n"] + 12.0 * np.sqrt(max(m["var_n"], 0.0)) + 24.0))
    n = np.arange(int(n_max) + 1, dtype=float)
    amp = np.zeros(n.size, complex)
    for a, c in zip(amps, cs):
        if a == 0:
            amp[0] += c
        else:
            amp += c * np.exp(-abs(a) ** 2 / 2 + n * np.log(abs(a)) - 0.5 * gammaln(n + 1.0)) * np.exp(1j * n * np.angle(a))
    return np.abs(amp) ** 2 / norm
