# SPDX-License-Identifier: MIT
"""Operator ordering of phase-space averages over a quantum driver.

An average of classical responses over a phase-space distribution reproduces the expectation of a specific operator
ordering.  Over the Glauber–Sudarshan P function it gives normally ordered moments ⟨a†^k a^k⟩ exactly — the order of
photon counting and of k-photon absorption — but P exists as a positive function only for classical light (coherent,
thermal, phase-diffused).  Over the Husimi Q function, which exists for every state and is the only choice for
squeezed light, it gives anti-normally ordered moments, related to the normally ordered ones by
⟨a^k a†^k⟩ = Σ_j C(k,j)² j! ⟨a†^{k−j} a^{k−j}⟩, so that a k-photon observable is overstated by a relative amount
k² g⁽ᵏ⁻¹⁾/(g⁽ᵏ⁾n̄) + O(1/n̄²): k²/n̄ for coherent, k/n̄ for thermal and k²/[(2k−1)n̄] for squeezed light.  Squeezing, antibunching and conditioned observables are outside the reach of any positive-weight
average."""

from __future__ import annotations

import numpy as np
from scipy.special import comb, factorial, gammaln


def photon_distribution(state: str, nbar: float, n_max: int | None = None) -> np.ndarray:
    """Photon-number distribution of a coherent, thermal or squeezed-vacuum state of mean n̄."""
    nb = float(nbar)
    n_max = int(n_max if n_max is not None else max(60, nb + 40 * np.sqrt(nb + 1) + 70 * nb * (state != "coherent")))
    n = np.arange(n_max + 1, dtype=float)
    if state == "coherent":
        logp = -nb + n * np.log(max(nb, 1e-300)) - gammaln(n + 1)
    elif state == "thermal":
        logp = n * np.log(nb / (nb + 1)) - np.log(nb + 1)
    elif state in ("squeezed_vacuum", "bsv"):
        r = np.arcsinh(np.sqrt(nb))
        k = n / 2
        logp = np.where(n % 2 == 0, 2 * k * np.log(np.tanh(r)) + gammaln(n + 1) - n * np.log(2) - 2 * gammaln(k + 1)
                        - np.log(np.cosh(r)), -np.inf)
    else:
        raise ValueError(state)
    p = np.exp(logp - np.max(logp))
    return p / p.sum()


def normal_moment(state: str, nbar: float, k: int, **kw) -> float:
    """⟨a†^k a^k⟩ = ⟨n(n−1)…(n−k+1)⟩."""
    p = photon_distribution(state, nbar, **kw)
    n = np.arange(p.size, dtype=float)
    ff = np.where(n >= k, np.exp(gammaln(n + 1) - gammaln(np.maximum(n - k, 0) + 1)), 0.0)
    return float(np.sum(p * ff))


def antinormal_moment(state: str, nbar: float, k: int, **kw) -> float:
    """⟨a^k a†^k⟩ = Σ_j C(k,j)² j! ⟨a†^{k−j} a^{k−j}⟩, the moment a Husimi average returns."""
    return float(sum(comb(k, j) ** 2 * factorial(j) * (normal_moment(state, nbar, k - j, **kw) if k - j > 0 else 1.0)
                     for j in range(k + 1)))


def _bright_g(state: str, k: int) -> float:
    if k <= 0:
        return 1.0
    if state == "coherent":
        return 1.0
    if state == "thermal":
        return float(factorial(k))
    return float(np.prod(np.arange(1, 2 * k, 2)))      # (2k−1)!! for squeezed vacuum


def ordering_error(k: int, nbar: float, state: str = "bsv", **kw) -> dict:
    """Relative error of a Husimi (anti-normally ordered) average for a normally ordered k-photon observable, and its
    leading term k² g⁽ᵏ⁻¹⁾/(g⁽ᵏ⁾ n̄): k²/n̄ for coherent light, k/n̄ for thermal light, k²/[(2k−1)n̄] for squeezed
    vacuum."""
    nm, am = normal_moment(state, nbar, k, **kw), antinormal_moment(state, nbar, k, **kw)
    lead = k**2 * _bright_g(state, k - 1) / (_bright_g(state, k) * float(nbar))
    return {"normal": nm, "antinormal": am, "relative_error": am / nm - 1, "leading": lead}


def average_validity(driver_kind: str, *, depletion: bool | None = None, observable: str = "incoherent") -> dict:
    """What an average over the driver's phase-space distribution reproduces for a given driver and observable: exact
    (a positive P function and a normally ordered, incoherent observable), bright-limit (squeezed light: Husimi
    average, error of order k²/n̄ for a k-photon observable), or outside scope (squeezing, antibunching, conditioned
    observables; any response without depletion above saturation)."""
    kind = str(driver_kind).lower()
    classical = any(s in kind for s in ("coherent", "thermal", "phase"))
    squeezed = any(s in kind for s in ("bsv", "squeez"))
    notes = []
    if observable in ("squeezing", "antibunching", "conditioned"):
        status = "outside"
        notes.append("squeezing, antibunching and conditioned observables are outside the reach of positive-weight averages")
    elif classical and not squeezed:
        status = "exact"
        notes.append("P function positive: normally ordered, incoherent observables are exact")
    elif squeezed:
        status = "bright-limit"
        notes.append("Husimi average: a k-photon observable is overstated by k^2/((2k-1) nbar) + O(1/nbar^2)")
    else:
        status = "unknown"
    if depletion is False:
        notes.append("response without depletion: shots above saturation overstate cutoff and yield")
    return {"status": status, "notes": notes}


__all__ = ["antinormal_moment", "average_validity", "normal_moment", "ordering_error", "photon_distribution"]
