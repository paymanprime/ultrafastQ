# SPDX-License-Identifier: MIT
"""Coincidence covariance and the entanglement witness for X-ray photon pairs (watch-list item
``x_ray_parametric_down_conversion_entanglement``; Sofer, Strizhevsky, Schori, Tamasaku & Shwartz,
Phys. Rev. X 9, 031033 (2019), with the detected rates of Goodrich et al., Optica 13, 135 (2026)).

The pair rate of a down-conversion setup is in :mod:`ultrafastq.xray_qo.xray_spdc_imaging`; this module holds what a
coincidence measurement says *beyond the rate*.  Momentum conservation makes the transverse momenta of the two
photons anticorrelated to within the pump's divergence, while both are born within the pump spot, so in the usual
double-Gaussian description of one transverse dimension

    Δ(k₁ + k₂) = σ_p,       Δ(x₁ − x₂) = σ_s,       P = Δ(k₁+k₂)·Δ(x₁−x₂) = σ_p σ_s,

and the Schmidt number of the transverse state is K = (P + 1/P)/2 (the one-dimensional form of Law & Eberly, Phys.
Rev. Lett. 92, 127903 (2004)): the pair occupies more than one mode, and is entangled, whenever P ≠ 1.  Two bounds
apply to the product of the measured widths.  A separable pair has P ≥ 1 (Mancini, Giovannetti, Vitali & Tombesi,
Phys. Rev. Lett. 88, 120401 (2002)).  A product below ½ is beyond the bound of Reid (Phys. Rev. A 40, 913 (1989)):
the pair shows the Einstein–Podolsky–Rosen paradox, it steers.  Reid's criterion is stated for the conditional
(inferred) widths, which for the double Gaussian are

    Δ(x₁|x₂)·Δ(k₁|k₂) = 1/(P + 1/P) = 1/(2K),

below ½ for every entangled pair; the widths of the sum and the difference bound them from above, so P < ½ is a
sufficient and stricter condition, and the one a coincidence image gives directly.  The functions of this module
compare products of widths with Reid's ½.

Units.  The bounds hold at ħ = 1 for a position and its wavenumber: σ_s and every length are in one unit and σ_p and
every transverse wavenumber in its inverse.  A far-field detector reads a wavenumber as an angle, k = k₀θ with k₀ the
photon's wavenumber, which :func:`detected_widths` takes as an argument (its default k₀ = 1 is the convention of
lengths in units of λ/2π, in which an angle is a wavenumber).

On a real detector the widths are inflated by the pixel pitch and eroded by accidental coincidences, which the
camera-certification estimators of :mod:`ultrafastq.measure.camera_entanglement` already describe, and the
measurement takes time: this module turns a pair rate into the hours needed to pin the covariance down, or to certify
the witness at a chosen confidence."""

from __future__ import annotations

import numpy as np


def double_gaussian_pair(pump_divergence: float, source_size: float) -> dict:
    """Transverse two-photon state of a down-conversion source in one dimension: the sum momentum has the pump's
    divergence σ_p (as a wavenumber) and the difference position the source size σ_s.

    Returns the two widths, ``epr_product`` P = σ_p σ_s (the product of the sum and difference widths, which a
    coincidence image measures), ``conditional_product`` 1/(P + 1/P) (the product of Reid's conditional widths
    Δ(x₁|x₂)Δ(k₁|k₂)), ``schmidt_number`` K = (P + 1/P)/2 = 1/(2 × ``conditional_product``), ``entangled`` (K > 1,
    that is P ≠ 1: the state is pure) and ``widths_below_reid_bound`` (P < ½: the sum and difference widths
    themselves show steering)."""
    sp, ss = float(pump_divergence), float(source_size)
    if not (sp > 0 and ss > 0):
        raise ValueError(f"the widths must be positive, got {sp} and {ss}")
    p = sp * ss
    return {"sigma_sum_k": sp, "sigma_diff_x": ss, "epr_product": float(p),
            "conditional_product": float(1.0 / (p + 1.0 / p)), "schmidt_number": float(0.5 * (p + 1.0 / p)),
            "entangled": bool(abs(p - 1.0) > 1e-12), "widths_below_reid_bound": bool(p < 0.5 - 1e-15)}


def epr_product(sigma_sum_k: float, sigma_diff_x: float) -> dict:
    """The product of the sum and difference widths against Reid's bound of ½ (ħ = 1), below which the pair steers;
    a separable pair has a product of at least one."""
    p = float(sigma_sum_k) * float(sigma_diff_x)
    return {"product": p, "bound": 0.5, "violated": bool(p < 0.5 - 1e-15), "margin": float(0.5 - p)}


def detected_widths(pair: dict, *, pixel: float = 0.0, distance: float = 1.0, efficiency: float = 1.0,
                    wavenumber: float = 1.0) -> dict:
    """Widths a pixel detector reports.  The positions are read on pixels of pitch p, and the transverse wavenumbers on
    pixels of the same pitch at ``distance`` L in the far field, where a wavenumber k lands at L k/k₀ (k₀ =
    ``wavenumber``, the photon's wavenumber 2π/λ): each photon's coordinate picks up the variance of the pitch, p²/12
    in position and (k₀ p/L)²/12 in wavenumber, and the difference or the sum of two photons twice that.

    ``pixel`` and ``distance`` are in the length unit of the pair's ``sigma_diff_x`` and ``wavenumber`` in its
    inverse, the unit of ``sigma_sum_k`` (7.5 keV photons have k₀ = 3.8 × 10⁷ mm⁻¹).  The default k₀ = 1 is the
    convention of lengths in units of λ/2π, in which the angle p/L is the wavenumber.  Efficiency does not bias a
    width, only the rate."""
    pix = float(pixel)
    var_x = float(pair["sigma_diff_x"]) ** 2 + 2 * pix**2 / 12
    var_k = float(pair["sigma_sum_k"]) ** 2 + 2 * (float(wavenumber) * pix / float(distance)) ** 2 / 12
    return {"sigma_diff_x": float(np.sqrt(var_x)), "sigma_sum_k": float(np.sqrt(var_k)),
            "product": float(np.sqrt(var_x * var_k)), "efficiency": float(efficiency)}


def accidental_limited_product(pair: dict, accidental_fraction: float, *, extent_x: float, extent_k: float,
                               method: str = "formal") -> dict:
    """The product an experiment reports when a fraction of its coincidences are accidental, through the camera
    estimators: formal variances inherit the background's own spread, a Gaussian fit mostly does not.  ``violated``
    says whether the reported product is below Reid's bound of ½."""
    from ..measure.camera_entanglement import fitted_width, formal_width
    f = float(accidental_fraction)
    if method == "formal":
        sx = formal_width(float(pair["sigma_diff_x"]), f, float(extent_x))
        sk = formal_width(float(pair["sigma_sum_k"]), f, float(extent_k))
    else:
        sx = fitted_width(float(pair["sigma_diff_x"]), f, float(extent_x), offset=(method == "fit_offset"))
        sk = fitted_width(float(pair["sigma_sum_k"]), f, float(extent_k), offset=(method == "fit_offset"))
    return {"sigma_diff_x": float(sx), "sigma_sum_k": float(sk), "product": float(sx * sk),
            "violated": bool(sx * sk < 0.5), "method": method, "accidental_fraction": f}


def pairs_for_precision(relative_precision: float) -> float:
    """Coincidences needed to measure a width to the given relative precision: a Gaussian variance estimated from N
    samples has relative error √(2/N), so a width has √(1/2N)."""
    return float(0.5 / float(relative_precision) ** 2)


def measurement_time(relative_precision: float, pairs_per_hour: float) -> dict:
    """Hours of coincidence counting behind a covariance measurement at a given precision."""
    n = pairs_for_precision(relative_precision)
    return {"pairs": n, "hours": float(n / float(pairs_per_hour)),
            "minutes": float(60 * n / float(pairs_per_hour))}


def certification_time(pair: dict, pairs_per_hour: float, *, n_sigma: float = 5.0, detected: dict | None = None) -> dict:
    """Time needed to place the product of the widths below Reid's bound of ½ by ``n_sigma``.  The product of two
    widths estimated from N coincidences has relative error √(1/N), so N = n_sigma²·(product/margin)²."""
    p = float((detected or pair)["product"] if "product" in (detected or pair) else pair["epr_product"])
    margin = 0.5 - p
    if margin <= 0:
        return {"certifiable": False, "product": p, "hours": float("inf"), "pairs": float("inf")}
    n = float(n_sigma) ** 2 * (p / margin) ** 2
    return {"certifiable": True, "product": p, "margin": float(margin), "pairs": n,
            "hours": float(n / float(pairs_per_hour)), "n_sigma": float(n_sigma)}


__all__ = ["accidental_limited_product", "certification_time", "detected_widths", "double_gaussian_pair",
           "epr_product", "measurement_time", "pairs_for_precision"]
