# SPDX-License-Identifier: MIT
"""Non-Gaussianity witnesses and certification on the SumOfGaussians
core: Wigner negativity, classical-simulability flags, photon-number
distributions, and quantum-non-Gaussianity — wired into the existing
click-level machinery rather than duplicating it.

* :func:`negativity_volume` — the NEGATIVE-PART volume
  N_V = ∫_{W<0} |W| dx dp (Kenfack-Życzkowski's δ = ∫|W| − 1 equals
  2 N_V; both are returned). Exact anchor: N_V(|1⟩) = 2e^{−1/2} − 1.
* :func:`mari_eisert_flag` — positive Wigner ⇒ efficiently classically
  simulable (Mari & Eisert, PRL 109, 230503, 2012): the boundary that
  separates a merely non-classical Gaussian resource from a
  computationally meaningful non-Gaussian one.
* :func:`photon_number_distribution` — P(n) of any SumOfGaussians via
  the exact Wigner overlap 2π∫ W ρ W_{|n⟩}, with the Laguerre Fock
  Wigners W_{|n⟩}(z) = ((−1)^n/π) L_n(2 zᵀz) e^{−zᵀz}. Anchors:
  coherent → Poisson; |1⟩ → P(1) = 1; cat → Stammer Eq. 15.
* :func:`qng_certify` — quantum-non-Gaussianity from  via the
  established hhg_click_statistics boundary (Filip-Mišta / Lachman
  hierarchy machinery), plus the QNG attenuation depth — one
  statistics stack, per house rules.

Anchors: Mari-Eisert PRL 109, 230503 (2012); Filip-Mišta PRL 106,
200401 (2011); Lachman et al. PRL 123, 043601 (2019); Kenfack &
Życzkowski, J. Opt. B 6, 396 (2004); Walschaers, PRX Quantum 2,
030204 (2021).
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.laguerre import laggauss  # noqa: F401 (doc)
from scipy.special import eval_laguerre

from ..hhg_click_statistics import is_quantum_non_gaussian, qng_depth
from .states import SumOfGaussians


def negativity_volume(state: SumOfGaussians, n_grid: int = 801) -> dict:
    """Negative-part Wigner volume N_V = ∫_{W<0}|W| (``"negativity_volume"``) and the
    Kenfack-Życzkowski δ = ∫|W| − norm = 2 N_V (``"kz_delta"``), on the state's own grid (every component's real
    mean plus six standard deviations).  The two definitions differ by a factor of two:
    :meth:`PolyGaussianState.negativity_volume <ultrafastq.nongaussian.PolyGaussianState.negativity_volume>` returns
    δ by default and N_V with ``definition="negative_part"``; ``EdgeworthState.negativity_volume`` returns N_V."""
    x, p = state._grid(n_grid)
    W = state.wigner(x, p)
    absW = np.trapezoid(np.trapezoid(np.abs(W), p, axis=1), x)
    tot = np.trapezoid(np.trapezoid(W, p, axis=1), x)
    nv = 0.5 * (absW - tot)
    return {
        "negativity_volume": float(nv),
        "kz_delta": float(absW - tot),
        "wigner_min": float(np.min(W)),
        "norm": float(tot),
    }


def mari_eisert_flag(state: SumOfGaussians, tol: float = 1e-9,
                     n_grid: int = 601) -> dict:
    """Mari-Eisert: a non-negative Wigner function renders classical
    simulation efficient. Returns the positivity flag and margin."""
    wmin = state.wigner_minimum(n_grid)
    positive = wmin >= -tol
    return {
        "wigner_positive": bool(positive),
        "classically_simulable": bool(positive),
        "wigner_min": float(wmin),
        "reference": "Mari-Eisert PRL 109, 230503 (2012)",
    }


def photon_number_distribution(state: SumOfGaussians, n_max: int = 20,
                               n_grid: int = 601) -> np.ndarray:
    """P(n) = 2π ∫ W_ρ W_{|n⟩} via the Laguerre Fock Wigners."""
    if np.linalg.norm(state.origin) > 30.0:
        raise ValueError(
            "photon_number_distribution evaluates Laguerre–Wigner overlaps on a "
            "grid and is limited to |origin| ≲ 30 (|α|² ≲ 450); for bright "
            "states use SumOfGaussians.moments() / photon_number_moments() "
            "(closed form) instead")

    x, p = state._grid(n_grid)
    W = state.wigner(x, p)
    X, P = np.meshgrid(x, p, indexing="ij")
    r2 = X**2 + P**2
    pn = np.empty(n_max + 1)
    for n in range(n_max + 1):
        Wn = ((-1.0)**n / np.pi) * eval_laguerre(n, 2 * r2) \
            * np.exp(-r2)
        pn[n] = 2 * np.pi * np.trapezoid(
            np.trapezoid(W * Wn, p, axis=1), x)
    return np.clip(pn, 0.0, None)


def qng_certify(state: SumOfGaussians, n_max: int = 25,
                n_grid: int = 601) -> dict:
    """Quantum non-Gaussianity of a SumOfGaussians via the click-level boundary and QNG attenuation depth (single
    statistics stack: reuses hhg_click_statistics).

    The verdict uses the same relative margin as the depth (:func:`ultrafastq.hhg_click_statistics.qng_depth`).
    ``"qng_depth_open_ended"`` True means the state stays QNG at the end of the scan: ``"qng_depth_db"`` is then a lower
    bound (the single photon, which stays QNG at any loss)."""
    pn = photon_number_distribution(state, n_max, n_grid)
    s = pn.sum()
    pn = pn / s if s > 0 else pn
    qng = is_quantum_non_gaussian(float(pn[0]), float(pn[1]), relative=True)
    depth = qng_depth(pn)
    return {
        "p0": float(pn[0]),
        "p1": float(pn[1]),
        "quantum_non_gaussian": bool(qng),
        "qng_depth_db": float(depth["depth_db"]),
        "qng_depth_open_ended": bool(depth["open_ended"]),
        "pn": pn,
    }


def photon_number_moments(state: SumOfGaussians) -> dict:
    """Exact ⟨n⟩ from the closed-form second moments of the LCoG,
    valid at any brightness (displaced frame): ⟨n⟩ = (⟨x²⟩+⟨p²⟩−1)/2."""
    m = state.moments()
    sec = m["second_moment"]
    return {"mean_n": float((sec[0, 0] + sec[1, 1] - 1.0) / 2.0),
            "mean": m["mean"], "covariance": m["covariance"], "norm": m["norm"]}


def css_photon_moments(amplitudes, coeffs) -> dict:
    """Closed-form photon-number mean, variance and Mandel Q of a
    coherent-state superposition Σ c_i|α_i⟩, exact at any |α|.

    Written with the centroid ᾱ and relative amplitudes d_i = α_i − ᾱ so
    that no |α|⁴-sized terms are subtracted: with a = ᾱ + d̂,
    n = |ᾱ|² + A, A = ᾱ* d̂ + ᾱ d̂† + d̂†d̂, and normally ordered
    A² = d̂†²d̂² + d̂†d̂ + ᾱ*(2d̂†d̂² + d̂) + ᾱ(2d̂†²d̂ + d̂†) + ᾱ*²d̂² + ᾱ²d̂†²
    + |ᾱ|²(2d̂†d̂ + 1); coherent-state matrix elements replace d̂ → d_i,
    d̂† → d_j* times the (stable) overlap.  Var n = ⟨A²⟩ − ⟨A⟩² involves
    only O(|ᾱ|²) terms.
    """
    from .states import _stable_overlap

    amps = [complex(a) for a in amplitudes]
    cs = [complex(c) for c in coeffs]
    center = complex(np.mean(amps))
    N = 0.0j
    A1 = 0.0j
    A2 = 0.0j
    cb, c_ = np.conj(center), center
    for ai, ci in zip(amps, cs):
        for aj, cj in zip(amps, cs):
            w = ci * np.conj(cj) * _stable_overlap(ai, aj, center)
            di, dj = ai - center, np.conj(aj - center)      # d_i, d_j*
            N += w
            A1 += w * (dj * di + cb * di + c_ * dj)
            A2 += w * (dj**2 * di**2 + dj * di + cb * (2 * dj * di**2 + di)
                       + c_ * (2 * dj**2 * di + dj) + cb**2 * di**2 + c_**2 * dj**2
                       + abs(center) ** 2 * (2 * dj * di + 1.0))
    N = float(np.real(N))
    a1 = float(np.real(A1) / N)
    a2 = float(np.real(A2) / N)
    mean_n = abs(center) ** 2 + a1
    var = a2 - a1**2
    return {"mean_n": mean_n, "var_n": var,
            "mandel_q": (var - mean_n) / mean_n if mean_n > 0 else float("nan"),
            "norm": N, "centroid": center}
