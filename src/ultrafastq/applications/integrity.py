# SPDX-License-Identifier: MIT
"""Integrity checks the applications layer applies by default: the repeaterless ceiling on every key rate, and the
detectability of a claimed entangled-two-photon-absorption cross-section."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
from scipy.stats import norm


def plob_ceiling(transmission: float) -> float:
    """Repeaterless bound −log₂(1 − η) on the secret-key rate per channel use."""
    eta = float(transmission)
    return float(-np.log2(1.0 - eta)) if eta < 1.0 else float("inf")


def key_rate_with_ceiling(rate: float | Mapping[str, Any], transmission: float, *, tolerance: float = 1e-12) -> dict:
    """Check a key rate against the PLOB ceiling; a rate above it is refused, since no protocol can reach it."""
    r = float(rate["key_rate"]) if isinstance(rate, Mapping) else float(rate)
    ceiling = plob_ceiling(transmission)
    if r > ceiling + tolerance:
        raise ValueError(f"key rate {r:.4g} exceeds the repeaterless ceiling {ceiling:.4g} at transmission {transmission}: "
                         "the security accounting is wrong")
    return {"key_rate": r, "plob_ceiling": ceiling, "fraction_of_ceiling": r / ceiling if ceiling > 0 else float("nan")}


def etpa_detectability(sigma_etpa: float, flux: float, *, background_rate: float, efficiency: float = 1.0,
                       integration_time: Optional[float] = None, significance: float = 5.0,
                       published_upper_bounds: Optional[Mapping[str, float]] = None) -> dict:
    """Flux–time requirement to detect an entangled-two-photon-absorption rate R = σ_e Φ at the stated significance.

    Signal counts S = η σ_e Φ T against background B = b T give z = S/√(S + B); the time for a target z follows in
    closed form.  ``published_upper_bounds`` (name -> σ_e in the same units as ``sigma_etpa``) are compared with the
    claim, and the result carries a flag when the claim exceeds any of them.
    """
    rate = float(efficiency) * float(sigma_etpa) * float(flux)
    b = float(background_rate)
    z2 = float(significance) ** 2
    t_required = z2 * (rate + b) / rate**2 if rate > 0 else float("inf")
    out = {"signal_rate": rate, "background_rate": b, "time_for_significance": t_required,
           "flux_time_product": float(flux) * t_required, "significance_target": float(significance)}
    if integration_time is not None:
        S, B = rate * float(integration_time), b * float(integration_time)
        z = S / np.sqrt(S + B) if S + B > 0 else 0.0
        out["achieved_significance"] = float(z)
        out["detectable"] = bool(z >= significance)
        out["p_value_one_sided"] = float(norm.sf(z))
    bounds = dict(published_upper_bounds or {})
    exceeded = {k: v for k, v in bounds.items() if float(sigma_etpa) > float(v)}
    out["published_upper_bounds"] = bounds
    out["exceeds_published_bound"] = bool(exceeded)
    out["exceeded_bounds"] = exceeded
    return out


__all__ = ["plob_ceiling", "key_rate_with_ceiling", "etpa_detectability"]
