# SPDX-License-Identifier: MIT
"""Emitter–emitter correlations as the source of non-classical light.

Pizzi, Gorlach, Rivera, Nunnenkamp and Kaminer (Nat. Phys. 19, 551
(2023)) identify a mechanism the coherence law alone cannot express:
light from a strongly driven ensemble is classical *for the most part*
because independent emitters dilute every intensity correlation, but
correlations **between** emitters — created by a direct interaction or by
their joint coupling to the field, as in superradiance — survive the
dilution.  Interrupting that process with the strong drive at a chosen
time controls how much correlation is present and therefore how far the
emitted light departs from a classical state.

With a total dipole ``D = Σ_i d_i`` and a pairwise correlation ``c`` of
the single-emitter fluctuations, the connected variance is

    ⟨ΔD²⟩ = N⟨Δd²⟩ + N(N−1) c ⟨Δd²⟩ = N[1 + (N−1)c] ⟨Δd²⟩ ,

so the intensity correlation of the emitted mode follows

    g⁽²⁾(N) − 1 = [g⁽²⁾(1) − 1] · [1 + (N−1)c] / N .

At ``c = 0`` this is exactly the coherence law that
:func:`ultrafastq.propagation.n_emitter_scaling` implements, and at
``c = 1`` the dilution disappears entirely: a fully correlated ensemble
emits with the single-emitter statistics no matter how many emitters it
contains.  The model interpolates between the two limits.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def correlated_emitter_g2(g2_single: float, n_emitters: int, correlation: float = 0.0) -> dict:
    """Intensity correlation of ``N`` emitters with pairwise correlation
    ``c`` of their dipole fluctuations."""
    N = int(n_emitters)
    c = float(correlation)
    if N < 1:
        raise ValueError("need at least one emitter")
    if not -1.0 / max(N - 1, 1) <= c <= 1.0:
        raise ValueError("the pairwise correlation must lie between -1/(N-1) and 1 for a positive variance")
    from ..sources.collective import pairwise_intensity_statistics  # the one cumulant path of the collective laws
    st = pairwise_intensity_statistics(g2_single, N, c)
    factor, g2 = float(st["dilution_factor"]), float(st["g2"])
    return {"g2": float(g2), "n_emitters": N, "correlation": c, "dilution_factor": float(factor),
            "g2_single": float(g2_single), "coherence_law_value": float(1.0 + (float(g2_single) - 1.0) / N),
            "undiluted": bool(abs(factor - 1.0) < 1e-12), "nonclassical_retained": bool(factor > 1.0 / N + 1e-12),
            "scope": ("pairwise-correlated emitters radiating into one mode; the correlation enters only through the "
                      "connected variance of the total dipole, so this is a statistics-level statement and not a "
                      "microscopic model of how the correlation was built")}


def interruption_scan(g2_single: float, n_emitters: int, times: Sequence[float], tau: float = 1.0) -> dict:
    """Correlation built up over time and interrupted by the drive.

    The pairwise correlation grows towards unity on the timescale ``tau``
    of the interaction or of the collective coupling,
    ``c(t) = 1 − e^{−t/τ}``, so interrupting earlier leaves the ensemble
    closer to the independent-emitter limit and later leaves more of the
    single-emitter statistics intact."""
    t = np.asarray(times, float)
    c = 1.0 - np.exp(-t / float(tau))
    rows = [correlated_emitter_g2(g2_single, n_emitters, float(x)) for x in c]
    g2 = np.array([r["g2"] for r in rows])
    return {"time": t, "correlation": c, "g2": g2, "n_emitters": int(n_emitters),
            "g2_independent": float(1.0 + (float(g2_single) - 1.0) / int(n_emitters)),
            "g2_fully_correlated": float(g2_single),
            "monotone": bool(np.all(np.diff(np.abs(g2 - 1.0)) >= -1e-12)),
            "scope": "exponential build-up of the pairwise correlation interrupted at the listed times"}


def emitter_number_scan(g2_single: float, n_list: Sequence[int], correlation: float = 0.0) -> dict:
    """Dilution against emitter number at fixed pairwise correlation, with
    the independent-emitter reference."""
    rows = [correlated_emitter_g2(g2_single, int(n), correlation) for n in n_list]
    return {"n_emitters": np.asarray(n_list, int), "g2": np.array([r["g2"] for r in rows]),
            "coherence_law": np.array([r["coherence_law_value"] for r in rows]),
            "correlation": float(correlation), "rows": rows}


def pairwise_intensity_statistics(g2_single, n_emitters, correlation=0.0) -> dict:
    """The intensity statistics of N emitters radiating into one mode with pairwise correlation c of their normally
    ordered intensity fluctuations: the one cumulant path behind the collective g2 laws (closing step 1).

    With a single emitter's mean m and normally ordered excess <:dI^2:> = (g2_1 - 1) m^2, the total has mean N m and
    excess N (g2_1 - 1) m^2 (1 + (N - 1) c), so g2_N - 1 = (g2_1 - 1)(1 + (N - 1) c)/N. c = 0 is the coherence-law
    dilution (``hhg_click_statistics.antibunching.diluted_g2``); c = 1 keeps the single emitter's statistics. For fields
    adding coherently (a shared driver) the same split is :class:`ultrafastq.sources.collective.CollectiveSource`'s N^2 D + N Q with c = D/(D + Q).
    ``n_emitters`` may be an array."""
    import numpy as np
    N = np.asarray(n_emitters, float)
    c = float(correlation)
    factor = (1.0 + (N - 1.0) * c) / N
    return {"g2": 1.0 + (float(g2_single) - 1.0) * factor, "dilution_factor": factor, "mean_relative": N,
            "excess_relative": N * (1.0 + (N - 1.0) * c)}
