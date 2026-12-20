# SPDX-License-Identifier: MIT
"""The solid clamp: what bounds the harmonic extension of a crystal under bright squeezed vacuum.

**The single-shot picture** (``solids.saturation``, ZnO with Table I):
* the interband end grows with the field until it meets the maximum band gap, a ceiling of the band structure;
* breakdown (the zone-averaged, dephasing-free carrier density at the critical plasma density) arrives just before
  that ceiling is reached: at 0.3 V/A, below the critical-density field of 0.311 V/A, the interband end of the line
  k_perp = 0 is H29.7, 1.3 orders under the maximum-gap order H31, which it passes between 0.3 and 0.4 V/A.

In the valid regime, then, the extension of an ensemble comes from rare strong shots, which lie beyond breakdown.

**This module:**
* ``breakdown_field``: the local peak field at which the carrier density reaches n_c, or a multiple of it (bisection
  on ``saturation.population_estimate``);
* ``bsv_ensemble``: M-mode BSV at mean intensity x I_bd, in units of the breakdown intensity I_bd = F_bd^2, over the
  Gamma law. Nodes are uniform below the median and geometric in the tail probability, as for the electron clamp. It
  returns the ensemble spectra (total and interband), their ends above the gap, and, per order, the share of the
  ensemble's yield carried by shots beyond breakdown.
"""
from __future__ import annotations

import numpy as np

__all__ = ["breakdown_field", "bsv_ensemble"]

_VPA = 1 / 51.422067


def breakdown_field(material, omega: float, lo_vpa: float = 0.05, hi_vpa: float = 1.0, iters: int = 14, *, criterion: float = 1.0,
                    **kw) -> float:
    """The local peak field (a.u.) at which the zone-averaged, dephasing-free carrier density reaches ``criterion``
    times n_c (bisection between ``lo_vpa`` and ``hi_vpa``; the keywords go to ``saturation.population_estimate``)."""
    from .saturation import critical_fraction, population_estimate
    fc = float(criterion) * critical_fraction(material, omega)["fraction"]
    lo, hi = lo_vpa * _VPA, hi_vpa * _VPA
    for _ in range(int(iters)):
        mid = np.sqrt(lo * hi)
        if population_estimate(material, omega, mid, **kw) > fc:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi))


def bsv_ensemble(material, omega: float, x: float, F_bd: float, orders, *, n_modes: float = 1.0, n_nodes: int = 24, tail: float = 1e-6,
                 n_cycles: float = 8.0, pts_per_cycle: int = 300, n_k: int = 128, quadrature: str = "split") -> dict:
    """The ensemble spectrum of M-mode BSV at mean intensity x I_bd and the shares beyond breakdown. ``quadrature``:
    "split" (default) places the shots with ``ensembles.estimators.threshold_split_nodes`` split at the breakdown
    intensity (about ``n_nodes`` nodes, 3-point Gauss-Legendre cells), so the shares beyond breakdown converge rapidly;
    "grid" is a probability grid (uniform below the median, geometric in the tail), whose share
    converges slowly and not monotonically (0.758, 0.721, 0.765 at 24, 48, 96 nodes for ZnO at 0.2 I_bd)."""
    from ..ensembles.estimators import GammaIntensityLaw, threshold_split_nodes
    from .response import SolidResponse
    from .saturation import solid_harmonic_end
    law = GammaIntensityLaw(float(x), float(n_modes))                      # intensity in units of I_bd
    if quadrature == "split":
        cells = max(int(n_nodes) // 6, 1)
        I, w, beyond_mask = threshold_split_nodes(law, 1.0, cells, cells, tail=float(tail), order=3)
    elif quadrature == "grid":
        q = np.geomspace(float(tail), 0.5, int(n_nodes) // 2)
        u = np.concatenate([np.linspace(1e-4, 0.5, int(n_nodes) // 2, endpoint=False), (1.0 - q)[::-1]])
        w = np.gradient(u)
        w = w / w.sum()
        I = law.ppf(u)
        beyond_mask = I > 1.0
    else:
        raise ValueError("quadrature is 'split' or 'grid'")
    F = F_bd * np.sqrt(I)
    sr = SolidResponse(material, omega, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle, orders=list(orders), n_k=n_k)
    T = n_cycles * 2 * np.pi / omega
    tot, inter = [], []
    for Fi in F:
        def f(t, Fi=Fi):
            return Fi * np.sin(np.pi * np.asarray(t) / T) ** 2 * np.cos(omega * np.asarray(t))
        b = sr.response([f], ("harmonic_intensities", "interband_intensities"))
        tot.append(b["harmonic_intensities"][0])
        inter.append(b["interband_intensities"][0])
    tot, inter = np.array(tot), np.array(inter)
    beyond = beyond_mask
    S_tot, S_inter = w @ tot, w @ inter
    share_tot = (w[beyond] @ tot[beyond]) / S_tot
    share_inter = (w[beyond] @ inter[beyond]) / S_inter
    q_gap = material.band_model.gap_range()[0] / omega
    return {"orders": list(orders), "ensemble_total": S_tot, "ensemble_interband": S_inter,
            "end_total": solid_harmonic_end(orders, S_tot, q_gap), "end_interband": solid_harmonic_end(orders, S_inter, q_gap),
            "share_beyond_breakdown_total": share_tot, "share_beyond_breakdown_interband": share_inter,
            "probability_beyond_breakdown": float(np.sum(w[beyond])), "x": float(x), "n_modes": float(n_modes),
            "F_bd_vpa": float(F_bd / _VPA), "nodes_I_over_Ibd": I.tolist(), "weights": w.tolist()}
