# SPDX-License-Identifier: MIT
"""Detector and apparatus models.

Most failed comparisons with experiment fail in the apparatus. The rules of:

1. Every reproduction declares its detector: a ``povm`` adapter with its calibration, or an ideal detector with the
   reason (the data standard and the reproduction protocols enforce it).
2. The calibration's uncertainty enters the budget as its own contribution, of kind ``"detector"``.
3. The intensity calibration is a nuisance parameter with a prior, not a fixed number: :class:`IntensityCalibration`.
4. When a detector effect and an emission effect are indistinguishable with the data, both are named, with their fits
   and the measurement that would separate them: :class:`NamedAlternative`, :func:`alternatives_report`.

Apparatus models: :func:`focal_average` (a three-dimensional Gaussian focus or a thin jet) and
:func:`spectrometer_response` (efficiency and Gaussian resolution).

**Nuisance parameters** (completed). Besides the intensity calibration, the pulse duration
(:class:`PulseDurationNuisance`, a mean-one lognormal factor like the intensity's) and the number of modes of a
multimode driver (:class:`ModeNumberNuisance`: the participation of the source, carried by its measured g2 = <I^2>/<I>^2
with its uncertainty, a Gaussian prior on g2 > 1) are nuisances with priors. Each has a quadrature rule (``nodes``) and
``marginalize``, which returns the prior average of a prediction, its spread and that spread as a budget contribution
(kind ``detector``). :func:`marginalize_nuisances` integrates a prediction over several independent nuisances at once
(tensor product of their rules) and returns, besides the joint mean and covariance, the spread each nuisance causes
alone; a prediction compared with data then carries the nuisance covariance next to the measurement's (the record
``spasibko2017`` marginalizes its g3 and g4 over the participation implied by the measured g2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

__all__ = ["IntensityCalibration", "PulseDurationNuisance", "ModeNumberNuisance", "marginalize_nuisances", "focal_volume", "focal_average",
           "spectrometer_response", "NamedAlternative", "alternatives_report"]


@dataclass(frozen=True)
class IntensityCalibration:
    """The intensity scale is known to a relative uncertainty ``sigma``: the true intensity is kappa times the stated
    one, with kappa lognormal of mean one, ln kappa ~ N(-s^2/2, s^2), s^2 = ln(1 + sigma^2)."""
    sigma: float

    @property
    def s(self) -> float:
        return math.sqrt(math.log1p(self.sigma**2))

    def nodes(self, n: int = 15) -> tuple:
        """(kappa, weights) of an n-point Gauss-Hermite rule in ln kappa (weights sum to one)."""
        x, w = np.polynomial.hermite_e.hermegauss(int(n))
        return np.exp(self.s * x - self.s**2 / 2), w / w.sum()

    def marginalize(self, fn: Callable[[float], float], intensity: float, n: int = 15) -> dict:
        """E[fn(kappa I)] over the prior, its one-sigma spread, and the spread as a budget contribution (kind detector)."""
        from ..uq.core import Contribution
        k, w = self.nodes(n)
        vals = np.array([float(fn(ki * intensity)) for ki in k])
        mean = float(w @ vals)
        spread = float(np.sqrt(w @ (vals - mean) ** 2))
        return {"value": mean, "spread": spread, "at_nominal": float(fn(intensity)),
                "contribution": Contribution("intensity calibration", "detector", spread, spread,
                                             note=f"relative intensity uncertainty {self.sigma:.0%} as a lognormal nuisance")}


@dataclass(frozen=True)
class PulseDurationNuisance:
    """The pulse duration is known to a relative uncertainty ``sigma``: the true duration is rho times the stated one, rho
    lognormal of mean one (as :class:`IntensityCalibration`)."""
    sigma: float

    @property
    def s(self) -> float:
        return math.sqrt(math.log1p(self.sigma**2))

    def nodes(self, n: int = 15) -> tuple:
        """(rho, weights) of an n-point Gauss-Hermite rule in ln rho (weights sum to one)."""
        x, w = np.polynomial.hermite_e.hermegauss(int(n))
        return np.exp(self.s * x - self.s**2 / 2), w / w.sum()

    def marginalize(self, fn: Callable[[float], float], duration: float, n: int = 15) -> dict:
        """E[fn(rho tau)] over the prior, its spread, and the spread as a budget contribution."""
        from ..uq.core import Contribution
        r, w = self.nodes(n)
        vals = np.array([float(fn(ri * duration)) for ri in r])
        mean = float(w @ vals)
        spread = float(np.sqrt(w @ (vals - mean) ** 2))
        return {"value": mean, "spread": spread, "at_nominal": float(fn(duration)),
                "contribution": Contribution("pulse duration", "detector", spread, spread,
                                             note=f"relative duration uncertainty {self.sigma:.0%} as a lognormal nuisance")}


@dataclass(frozen=True)
class ModeNumberNuisance:
    """The participation (effective number of modes) of a multimode driver, carried by its measured g2 = <I^2>/<I>^2 =
    ``g2`` +- ``sigma``: a Gaussian prior on g2 truncated to the physical range (1, ``upper``] (``upper`` = 3 for bright
    squeezed vacuum, whose single mode is the most bunched; 2 for thermal light).  A gamma intensity law of shape k has
    g2 = 1 + 1/k; M equal BSV modes have k = M/2."""
    g2: float
    sigma: float
    upper: float = 3.0

    def nodes(self, n: int = 40) -> tuple:
        """(g2 values, weights) of the truncated prior: Gauss-Legendre on [max(1, g2 - 7 sigma), min(upper, g2 + 7 sigma)]
        with the Gaussian density as weight (weights sum to one)."""
        lo, hi = max(1.0 + 1e-12, self.g2 - 7 * self.sigma), min(float(self.upper), self.g2 + 7 * self.sigma)
        if not lo < hi:
            raise ValueError("the prior has no support in the physical range")
        x, w = np.polynomial.legendre.leggauss(int(n))
        g = 0.5 * (hi - lo) * (x + 1) + lo
        wt = w * np.exp(-0.5 * ((g - self.g2) / self.sigma) ** 2)
        return g, wt / wt.sum()

    @staticmethod
    def gamma_shape(g2):
        """The shape k = 1/(g2 - 1) of the gamma intensity law with that g2."""
        return 1.0 / (np.asarray(g2, float) - 1.0)

    @staticmethod
    def gamma_moments(g2, n: int) -> np.ndarray:
        """g^(n) = prod_{j<n} (1 + j/k) of the gamma law with that g2 (exact for M equal modes of thermal or BSV light)."""
        k = ModeNumberNuisance.gamma_shape(g2)
        return np.prod([1.0 + j / k for j in range(int(n))], axis=0)

    def marginalize(self, fn: Callable[[float], float], n: int = 40) -> dict:
        """E[fn(g2)] over the prior, its spread, and the spread as a budget contribution."""
        from ..uq.core import Contribution
        g, w = self.nodes(n)
        vals = np.array([float(fn(gi)) for gi in g])
        mean = float(w @ vals)
        spread = float(np.sqrt(w @ (vals - mean) ** 2))
        return {"value": mean, "spread": spread, "at_nominal": float(fn(self.g2)),
                "contribution": Contribution("mode number", "detector", spread, spread,
                                             note=f"participation from the measured g2 = {self.g2} +- {self.sigma}")}


def marginalize_nuisances(fn: Callable[..., Sequence[float]], nuisances: dict, nominal: dict, n=15) -> dict:
    """The prior mean and covariance of the vector prediction ``fn(**values)`` over independent nuisances (``nuisances``:
    name -> an object with ``nodes(n)``, the values passed to ``fn`` under that name; ``nominal``: name -> the value
    at which the others are held), by the tensor product of their rules (``n`` nodes each, or a dict name -> nodes);
    and the spread that each nuisance causes alone.  For the lognormal factors (intensity, duration) the node value is
    the factor."""
    names = list(nuisances)
    rules = {k: nuisances[k].nodes(int(n[k]) if isinstance(n, dict) else int(n)) for k in names}
    grids = np.meshgrid(*[np.arange(len(rules[k][1])) for k in names], indexing="ij")
    idx = np.stack([g.ravel() for g in grids], axis=1)
    vals, wts = [], []
    for row in idx:
        kw = {k: rules[k][0][i] for k, i in zip(names, row)}
        vals.append(np.atleast_1d(np.asarray(fn(**kw), float)))
        wts.append(float(np.prod([rules[k][1][i] for k, i in zip(names, row)])))
    V, W = np.array(vals), np.array(wts)
    mean = W @ V
    cov = (V - mean).T @ ((V - mean) * W[:, None])
    alone = {}
    for k in names:
        x, w = rules[k]
        Vk = np.array([np.atleast_1d(np.asarray(fn(**{**nominal, k: xi}), float)) for xi in x])
        mk = w @ Vk
        alone[k] = np.sqrt(w @ (Vk - mk) ** 2)
    return {"mean": mean, "covariance": cov, "spread": np.sqrt(np.diag(cov)), "alone": alone, "nodes": int(len(W))}


def focal_volume(ratio, geometry: str = "gaussian_3d"):
    """The volume (3D Gaussian focus, in units of pi w0^2 z_R) or area (thin jet, in units of pi w0^2 / 2) in which the
    intensity exceeds ``ratio`` times the peak. 3D: (4/3) b + (2/9) b^3 - (4/3) arctan b, b = sqrt(1/ratio - 1)."""
    r = np.asarray(ratio, float)
    if geometry == "gaussian_3d":
        b = np.sqrt(np.maximum(1.0 / r - 1.0, 0.0))
        return (4.0 / 3.0) * b + (2.0 / 9.0) * b**3 - (4.0 / 3.0) * np.arctan(b)
    if geometry == "thin_jet":
        return np.log(1.0 / r)
    raise ValueError("geometry is 'gaussian_3d' or 'thin_jet'")


def focal_average(yield_fn: Callable, peak_intensity: float, geometry: str = "gaussian_3d", min_ratio: float = 1e-4, n: int = 400) -> dict:
    """The yield summed over the focus, sum over intensity shells of yield(I) |dV/dI| dI for I between ``min_ratio``
    times the peak and the peak (Gauss-Legendre in ln I), with the focal volume it covers."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    lo, hi = math.log(min_ratio), 0.0
    lr = lo + (hi - lo) * (x + 1) / 2
    r = np.exp(lr)
    h = 1e-6
    dV = -(focal_volume(r * (1 + h), geometry) - focal_volume(r * (1 - h), geometry)) / (2 * h * r)     # -dV/d(ratio)
    y = np.array([float(yield_fn(ri * peak_intensity)) for ri in r])
    jac = (hi - lo) / 2 * r                                                                              # d(ratio) = ratio d ln(ratio)
    return {"total": float(np.sum(w * y * dV * jac)), "volume": float(focal_volume(min_ratio, geometry)), "geometry": geometry}


def spectrometer_response(energies, spectrum, efficiency=None, fwhm: Optional[float] = None) -> np.ndarray:
    """The recorded spectrum: the emitted one times the efficiency (a callable of energy or an array), convolved with a
    Gaussian of the stated FWHM (energy units) on a uniform grid."""
    e = np.asarray(energies, float)
    s = np.asarray(spectrum, float).copy()
    if efficiency is not None:
        s = s * (np.asarray(efficiency(e), float) if callable(efficiency) else np.asarray(efficiency, float))
    if fwhm is None or fwhm <= 0:
        return s
    de = float(e[1] - e[0])
    if not np.allclose(np.diff(e), de, rtol=1e-9, atol=0):
        raise ValueError("the energy grid must be uniform")
    sig = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    m = math.ceil(6 * sig / de)
    k = np.exp(-0.5 * (np.arange(-m, m + 1) * de / sig) ** 2)
    k /= k.sum()
    return np.convolve(s, k, mode="same")


@dataclass(frozen=True)
class NamedAlternative:
    name: str
    where: str                   # "emission" or "detector"
    chi2: float
    dof: int
    p_value: float
    parameter: float


def alternatives_report(alternatives: Sequence[NamedAlternative], separating_measurement: str, alpha: float = 0.05) -> dict:
    """Which named alternatives fit (p > alpha): when more than one fits, the data cannot tell them apart, and the
    measurement that would is stated."""
    fit = [a.name for a in alternatives if a.p_value > alpha]
    return {"fit": fit, "indistinguishable": len(fit) > 1, "rejected": [a.name for a in alternatives if a.p_value <= alpha],
            "separating_measurement": separating_measurement,
            "alternatives": {a.name: {"where": a.where, "chi2": a.chi2, "dof": a.dof, "p_value": a.p_value, "parameter": a.parameter}
                             for a in alternatives}}
