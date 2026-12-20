# SPDX-License-Identifier: MIT
"""Selection rules for structured-light HHG.

Classical foundations of the module (the quantum layer lives in
:mod:`.oam_quantum`):

* **Vortex-beam HHG** — a pump carrying orbital angular momentum ℓ per
  photon produces harmonic q with ``ℓ_q = q ℓ`` (each of the q absorbed
  photons contributes ℓ); two-color OAM combs generalize to
  ``ℓ_q = n₁ℓ₁ + n₂ℓ₂`` per photon channel.
* **Bicircular (ω, rω) counter-rotating fields** — spin conservation
  admits only harmonics with net photon spin ±1: channels
  ``(n₁, n₂)`` with ``q = n₁ + r n₂`` and ``n₁ − n₂ = ±1``. For the
  canonical r = 2 clover field: allowed orders 3n±1 with alternating
  helicity (3n+1 → σ = +1, 3n−1 → σ = −1), 3n forbidden.
* **Chiral / circular-dichroism HHG** — a chiral response ε breaks the
  ±-helicity symmetry; ``CD = (I₊ − I₋)/(I₊ + I₋)``.
* **Vector beams** — radial/azimuthal polarization decomposes into
  (ℓ = ∓1, σ = ±1) circular components with zero total angular
  momentum; locally-linear HHG preserves the vector class of odd
  harmonics in isotropic media.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# vortex OAM
# ---------------------------------------------------------------------------

def vortex_hhg_oam(q: int, l_pump: int) -> int:
    """OAM per photon of harmonic q from an ℓ-charged pump: ℓ_q = qℓ."""
    return int(q) * int(l_pump)


def two_color_oam(n1: int, n2: int, l1: int, l2: int) -> int:
    """Channel OAM: ℓ_q = n₁ℓ₁ + n₂ℓ₂ (photon-number-resolved)."""
    return n1 * l1 + n2 * l2


# ---------------------------------------------------------------------------
# bicircular fields
# ---------------------------------------------------------------------------

def bicircular_channels(q: int, r: int = 2) -> list[dict]:
    """Photon-number channels of harmonic q for (ω, rω) counter-rotating.

    Solves ``q = n₁ + r n₂`` with spin conservation ``n₁ − n₂ = ±1``
    (σ₁ = +1 at ω, σ₂ = −1 at rω). Empty list ⇒ forbidden order.

    Returns
    -------
    list of dict
        Each with ``n1``, ``n2``, ``helicity`` (= n₁ − n₂ = ±1).
    """
    out = []
    for s in (+1, -1):
        num = q - s
        if num % (r + 1) == 0:
            n2 = num // (r + 1)
            n1 = n2 + s
            if n1 >= 0 and n2 >= 0:
                out.append({"n1": int(n1), "n2": int(n2),
                            "helicity": int(s)})
    return out


def bicircular_allowed_harmonics(q_max: int, r: int = 2) -> dict:
    """Allowed/forbidden harmonic orders and helicities up to q_max.

    r = 2 anchor: allowed 3n±1 with helicity ±1 alternating; 3n
    forbidden — the clover-field selection rule.  An order with one
    channel has that channel's helicity; for r = 1 (two counter-rotating
    parts of one colour, a linearly polarized field) every odd order has
    both channels and is reported with helicity 0.
    """
    allowed, helicity, forbidden = [], {}, []
    for q in range(1, q_max + 1):
        ch = bicircular_channels(q, r=r)
        if ch:
            allowed.append(q)
            helicity[q] = ch[0]["helicity"] if len(ch) == 1 else 0
        else:
            forbidden.append(q)
    return {"allowed": allowed, "helicity": helicity,
            "forbidden": forbidden}


def circular_dichroism(intensity_plus: np.ndarray,
                       intensity_minus: np.ndarray) -> np.ndarray:
    """``CD = (I₊ − I₋)/(I₊ + I₋)`` per harmonic; in [−1, 1].  The
    dissymmetry factor of the library, g = 2(I₊ − I₋)/(I₊ + I₋)
    (:func:`~ultrafastq.structured_light.dissymmetry`), is twice this
    normalized difference."""
    ip = np.asarray(intensity_plus, dtype=float)
    im = np.asarray(intensity_minus, dtype=float)
    tot = ip + im
    return np.where(tot > 0, (ip - im) / np.maximum(tot, 1e-300), 0.0)


def chiral_hhg_signal(q_orders: np.ndarray, chirality: float = 0.1,
                      base_intensity: float = 1.0) -> dict:
    """Compact chiral-HHG model: enantiosensitive helicity imbalance.

    The chiral response ε mixes a small counter-helicity amplitude into
    each bicircular channel: ``I_± = I₀ |1 ± ε|²`` per allowed order —
    linear-in-ε dichroism ``CD ≈ 2ε`` for small ε, and opposite sign
    for the opposite enantiomer (ε → −ε), the operational signature.

    Returns
    -------
    dict
        ``"I_plus"``, ``"I_minus"``, ``"cd"`` arrays over q_orders.
    """
    q = np.asarray(q_orders, dtype=int)
    Ip = base_intensity * np.abs(1.0 + chirality) ** 2 * np.ones_like(q,
                                                                      float)
    Im = base_intensity * np.abs(1.0 - chirality) ** 2 * np.ones_like(q,
                                                                      float)
    return {"I_plus": Ip, "I_minus": Im,
            "cd": circular_dichroism(Ip, Im)}


# ---------------------------------------------------------------------------
# vector beams
# ---------------------------------------------------------------------------

def vector_beam_decomposition(kind: str = "radial") -> dict:
    """Circular-basis decomposition of a cylindrical vector beam.

    Radial polarization: ``(σ₊, ℓ=−1)`` and ``(σ₋, ℓ=+1)`` with equal
    weights — total angular momentum J_z = ℓ + σ = 0 in each component.
    Azimuthal: same OAM content with a relative π phase.

    Returns
    -------
    dict
        ``"components"`` — list of (sigma, l, weight, phase);
        ``"total_jz"``; ``"harmonic_preserves_class"`` — locally-linear
        HHG keeps odd harmonics in the same vector class (isotropic
        media).
    """
    if kind not in ("radial", "azimuthal"):
        raise ValueError("kind must be 'radial' or 'azimuthal'")
    rel = 0.0 if kind == "radial" else np.pi
    comps = [
        {"sigma": +1, "l": -1, "weight": 0.5, "phase": 0.0},
        {"sigma": -1, "l": +1, "weight": 0.5, "phase": rel},
    ]
    jz = sum(c["weight"] * (c["sigma"] + c["l"]) for c in comps)
    return {"components": comps, "total_jz": float(jz),
            "harmonic_preserves_class": True}
