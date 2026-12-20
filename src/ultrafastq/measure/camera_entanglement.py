# SPDX-License-Identifier: MIT
"""Camera presets and the effect of accidental coincidences on EPR-Reid entanglement certification (Guitter, Courme,
Vernière, Svihra, Nomerotski & Defienne, Opt. Lett. 50, 7532 (2025), doi:10.1364/OL.569075; arXiv:2506.09704).

The reference certifies spatial entanglement of SPDC pairs with the EPR-Reid criterion Δx₋Δk₊ < 1/2 from coincidences
recorded by an intensified time-stamping camera (Tpx3Cam, 256×256 pixels) and a 64×32 SPAD array, with coincidence
windows down to 6 ns and 10 ns.  Accidental coincidences — pairs of photons from different pairs within the window —
add a flat background to the correlation peaks in the difference (x₋) and sum (k₊) coordinates, in proportion to the
window.  How the widths are read off decides the outcome:

* with the accidentals subtracted, the widths are the true ones at every window;
* a Gaussian fitted with an offset ignores a flat background, so certification survives — the "Gaussian approximation"
  under which the reference certifies without subtraction;
* a Gaussian fitted without an offset widens as the background grows, so certification is lost above a window (the
  reference finds 600 ns for the Tpx3Cam and 150 ns for the SPAD array);
* the formal variances the criterion is defined with include the background, whose variance for the difference of two
  independent uniform coordinates over an extent L is L²/6: Var = (1 − f)σ² + fL²/6 for an accidental fraction f.
  Because L ≫ σ, a background of about one per cent already lifts the product above 1/2 — why the reference never
  certifies on raw data with formal variances.

The accidental fraction follows f = r/(1 + r) with r = ΔT/τ_a, the window over the ratio of true coincidences to the
product of singles rates.  Presets for both cameras, the reported minimum products (0.132 ± 0.001 at 6 ns and
0.219 ± 0.005 at 10 ns) and acquisition times (8 s and 650 s) are provided; the extents of the correlation images
are not given and are a parameter here."""

from __future__ import annotations

import numpy as np

from .arrays import EventSensorModel, PixelGrid

TPX3CAM = {"shape": (256, 256), "pitch": 55e-6, "min_window": 6e-9, "acquisition": 8.0, "min_epr": 0.132,
           "min_epr_error": 0.001, "gaussian_fit_threshold": 600e-9}
SPAD_ARRAY = {"shape": (64, 32), "min_window": 10e-9, "acquisition": 650.0, "min_epr": 0.219, "min_epr_error": 0.005,
              "gaussian_fit_threshold": 150e-9}


def tpx3cam_sensor(*, efficiency: float = 0.1, dark_rate: float = 100.0) -> EventSensorModel:
    """Intensified Tpx3Cam as an event (time-stamping) sensor: 256×256 pixels of 55 µm, timing jitter giving the
    reference's minimum 6 ns coincidence window (FWHM); efficiency and dark rate are indicative."""
    return EventSensorModel(grid=PixelGrid(TPX3CAM["shape"], pitch=TPX3CAM["pitch"]), efficiency=efficiency,
                            jitter=TPX3CAM["min_window"] / 2.355, dark_rate=dark_rate)


def spad_array_sensor(*, efficiency: float = 0.1, dark_rate: float = 100.0, pitch: float = 16e-6) -> EventSensorModel:
    """The reference's 64×32 SPAD array as an event sensor with a 10 ns minimum window; the pitch is not given in the
    reference and is left at a placeholder."""
    return EventSensorModel(grid=PixelGrid(SPAD_ARRAY["shape"], pitch=pitch), efficiency=efficiency,
                            jitter=SPAD_ARRAY["min_window"] / 2.355, dark_rate=dark_rate)


def accidental_fraction(window, tau_a: float):
    """Fraction of accidental coincidences f = r/(1 + r), r = ΔT/τ_a."""
    r = np.asarray(window, float) / float(tau_a)
    return r / (1 + r)


def background_variance(extent: float) -> float:
    """Variance L²/6 of the difference (or sum) of two independent coordinates uniform over an extent L."""
    return float(extent) ** 2 / 6.0


def formal_width(sigma: float, fraction: float, extent: float) -> float:
    """√[(1 − f)σ² + fL²/6]: the standard deviation of a correlation peak on the accidental background."""
    return float(np.sqrt((1 - fraction) * sigma**2 + fraction * background_variance(extent)))


def _mixture(x, sigma, fraction, extent):
    peak = np.exp(-x**2 / (2 * sigma**2)) / np.sqrt(2 * np.pi * sigma**2)
    tri = np.clip(extent - np.abs(x), 0, None) / extent**2
    return (1 - fraction) * peak + fraction * tri


def fitted_width(sigma: float, fraction: float, extent: float, *, offset: bool, n: int = 4001) -> float:
    """Width of a Gaussian least-squares fit to the peak-plus-background distribution over [−L, L], with or without a
    constant offset."""
    from scipy.optimize import curve_fit
    x = np.linspace(-extent, extent, int(n))
    y = _mixture(x, sigma, fraction, extent)
    if offset:
        def model(xx, a, s, c):
            return a * np.exp(-xx**2 / (2 * s**2)) + c
        p0 = (y.max(), sigma, 0.0)
    else:
        def model(xx, a, s):
            return a * np.exp(-xx**2 / (2 * s**2))
        p0 = (y.max(), sigma)
    p, _ = curve_fit(model, x, y, p0=p0, maxfev=20000)
    return float(abs(p[1]))


def epr_factor(sigma_minus: float, sigma_plus: float, fraction: float, *, extent_x: float, extent_k: float,
               method: str = "formal") -> float:
    """Δx₋Δk₊ read from raw coincidences with an accidental fraction f: 'subtracted', 'gaussian_offset', 'gaussian'
    (no offset) or 'formal' (variances)."""
    if method == "subtracted":
        return float(sigma_minus * sigma_plus)
    if method == "formal":
        return formal_width(sigma_minus, fraction, extent_x) * formal_width(sigma_plus, fraction, extent_k)
    if method in ("gaussian", "gaussian_offset"):
        off = method == "gaussian_offset"
        return (fitted_width(sigma_minus, fraction, extent_x, offset=off)
                * fitted_width(sigma_plus, fraction, extent_k, offset=off))
    raise ValueError("method must be subtracted, gaussian_offset, gaussian or formal")


def certification_fraction(product: float, *, extent_ratio: float = 40.0, method: str = "formal") -> float:
    """The accidental fraction at which Δx₋Δk₊ reaches 1/2, for a true product with equal relative widths
    (σ₋ = σ₊ = √product) and extents L = extent_ratio·σ."""
    from scipy.optimize import brentq
    s = np.sqrt(product)

    def excess(f):
        return epr_factor(s, s, f, extent_x=extent_ratio * s, extent_k=extent_ratio * s, method=method) - 0.5
    return float(brentq(excess, 0.0, 0.999))


def formal_certification_fraction(product: float, *, extent_ratio: float = 40.0) -> float:
    """Closed form of the formal threshold for equal relative widths: the product grows as P₀[1 + f(λ − 1)] with
    λ = L²/6σ², so certification is lost above f* = (1/2P₀ − 1)/(λ − 1)."""
    lam = float(extent_ratio) ** 2 / 6.0
    return float((0.5 / float(product) - 1) / (lam - 1))


def histogram_variance(sigma: float, fraction: float, extent: float, *, n: int = 200001) -> float:
    """Variance of the peak-plus-background distribution by quadrature — the independent route to formal_width²."""
    x = np.linspace(-extent - 6 * sigma, extent + 6 * sigma, int(n))
    p = _mixture(x, sigma, fraction, extent)
    p = p / np.trapezoid(p, x)
    return float(np.trapezoid(x**2 * p, x))


__all__ = ["SPAD_ARRAY", "TPX3CAM", "accidental_fraction", "background_variance", "certification_fraction",
           "epr_factor", "fitted_width", "formal_certification_fraction", "formal_width", "histogram_variance", "spad_array_sensor", "tpx3cam_sensor"]
