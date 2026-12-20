# SPDX-License-Identifier: MIT
"""Static detector response: confusion matrices, TES energy resolution and saturation, SPAD/SNSPD parameters, unfolding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.special import comb
from scipy.stats import norm

from ..capability import UnsupportedCapability


@dataclass(frozen=True)
class CalibrationRequirement:
    parameter: str
    route: str
    accuracy: str


@dataclass(frozen=True)
class UnfoldingReport:
    """What an unfolding did: the condition number of the response, the regularization, the residual of the fit and the
    method, and the reported counts it unfolded and the incident distribution it returned."""
    condition_number: float
    regularization: float
    residual: float
    method: str
    note: str = ""
    measured: Optional[np.ndarray] = field(default=None, compare=False)
    unfolded: Optional[np.ndarray] = field(default=None, compare=False)


@dataclass(frozen=True)
class ConfusionMatrix:
    """P(m reported | n incident), row-stochastic; ``apply`` maps a photon-number distribution to reported counts."""

    matrix: np.ndarray
    model: str = "generic"
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        M = np.asarray(self.matrix, dtype=float)
        if M.ndim != 2 or np.any(M < -1e-12) or not np.allclose(M.sum(axis=1), 1.0, atol=1e-9):
            raise ValueError("a confusion matrix must be row-stochastic")
        object.__setattr__(self, "matrix", M)

    @property
    def n_max(self) -> int:
        return self.matrix.shape[0] - 1

    def apply(self, pn: np.ndarray) -> np.ndarray:
        p = np.asarray(pn, float)
        p = p[: self.n_max + 1] if p.size > self.n_max + 1 else np.pad(p, (0, self.n_max + 1 - p.size))
        return self.matrix.T @ p

    def invert(self, measured: np.ndarray, *, method: str = "tikhonov", regularization: float = 1e-6) -> tuple:
        """Unfold reported counts to incident statistics: regularized least squares with non-negativity and unit sum."""
        from scipy.optimize import nnls
        A = self.matrix.T
        cond = float(np.linalg.cond(A))
        if cond > 1e12:
            raise UnsupportedCapability(f"confusion matrix is singular within tolerance (condition number {cond:.2e}): "
                                        "the detector cannot resolve the incident statistics; report the bias instead")
        m = np.asarray(measured, float)
        if method == "tikhonov":
            lam = float(regularization)
            A_aug = np.vstack([A, np.sqrt(lam) * np.eye(A.shape[1])])
            b_aug = np.concatenate([m, np.zeros(A.shape[1])])
            x, _ = nnls(A_aug, b_aug)
        elif method == "em":
            x = np.full(A.shape[1], 1.0 / A.shape[1])
            for _ in range(2000):
                ratio = m / np.maximum(A @ x, 1e-300)
                x = x * (A.T @ ratio) / np.maximum(A.sum(axis=0), 1e-300)
        else:
            raise ValueError("method must be 'tikhonov' or 'em'")
        x = x / max(x.sum(), 1e-300)
        resid = float(np.linalg.norm(A @ x - m))
        note = (f"{method} unfolding of {m.size} reported outcomes into {x.size} incident photon numbers: condition "
                f"number {cond:.3g}, residual {resid:.3g}"
                + (f", Tikhonov regularization {float(regularization):g}" if method == "tikhonov" else ""))
        return x, UnfoldingReport(cond, float(regularization), resid, method, note, measured=m.copy(), unfolded=x.copy())

    def bias(self, pn: np.ndarray) -> dict:
        """Induced bias on the mean, the variance and g⁽²⁾ of the reported statistics relative to the incident ones."""
        p = np.asarray(pn, float)
        q = self.apply(p)
        n = np.arange(p.size)
        m = np.arange(q.size)
        mean_in, mean_out = p @ n, q @ m
        var_in, var_out = p @ n**2 - mean_in**2, q @ m**2 - mean_out**2
        g2_in = 1 + (var_in - mean_in) / mean_in**2 if mean_in > 0 else float("nan")
        g2_out = 1 + (var_out - mean_out) / mean_out**2 if mean_out > 0 else float("nan")
        return {"mean_in": float(mean_in), "mean_out": float(mean_out), "var_in": float(var_in), "var_out": float(var_out),
                "g2_in": float(g2_in), "g2_out": float(g2_out), "g2_bias": float(g2_out - g2_in)}


def efficiency_confusion(eta: float, n_max: int) -> ConfusionMatrix:
    """Binomial loss as a confusion matrix (the same map as the efficiency channel)."""
    M = np.zeros((n_max + 1, n_max + 1))
    for n in range(n_max + 1):
        k = np.arange(n + 1)
        M[n, : n + 1] = comb(n, k) * eta**k * (1 - eta) ** (n - k)
    return ConfusionMatrix(M, "efficiency", {"eta": eta})


@dataclass(frozen=True)
class TESResponse:
    """Transition-edge sensor: an energy read-out whose photon-number assignment blurs as ΔE√n and compresses above
    ``saturation_n``."""

    efficiency: float = 0.95
    energy_resolution: float = 0.08          # ΔE/E at one photon (sigma, in photon units)
    saturation_n: Optional[int] = None
    compression: float = 0.5                  # slope of the reported number above saturation

    def confusion(self, n_max: int) -> ConfusionMatrix:
        M = np.zeros((n_max + 1, n_max + 1))
        edges = np.arange(n_max + 2) - 0.5
        for n in range(n_max + 1):
            centre = float(n)
            if self.saturation_n is not None and n > self.saturation_n:
                centre = self.saturation_n + self.compression * (n - self.saturation_n)
            sigma = max(self.energy_resolution * np.sqrt(max(centre, 1.0)), 1e-6)
            cdf = norm.cdf((edges - centre) / sigma)
            row = np.diff(cdf)
            row[0] += cdf[0]
            row[-1] += 1.0 - cdf[-1]
            M[n] = row
        return ConfusionMatrix(M, "tes_energy_resolution", {"resolution": self.energy_resolution, "saturation": self.saturation_n})

    def calibration_requirements(self) -> tuple:
        return (CalibrationRequirement("efficiency", "twin-beam (Klyshko) or squeezing-based absolute calibration", "1e-2"),
                CalibrationRequirement("energy_resolution", "single-photon pulse-height histogram", "5e-3 in ΔE/E"),
                CalibrationRequirement("saturation_n", "pulse-height linearity scan with attenuated coherent light", "one photon"))


@dataclass(frozen=True)
class SPADResponse:
    efficiency: float = 0.6
    dark_rate: float = 100.0                 # counts per second (Hz)
    gate_window: float = 1e-9                # s
    afterpulse_probability: float = 0.02

    def calibration_requirements(self) -> tuple:
        return (CalibrationRequirement("efficiency", "Klyshko twin-beam or attenuated calibrated source", "2e-2"),
                CalibrationRequirement("dark_rate", "dark-count histogram with the input blocked", "5e-2"),
                CalibrationRequirement("afterpulse_probability", "double-pulse autocorrelation", "1e-3 absolute"))


@dataclass(frozen=True)
class SNSPDResponse:
    efficiency: float = 0.98
    jitter: float = 10e-12                   # s
    dark_rate: float = 1.0                   # counts per second (Hz)
    recovery_time: float = 30e-9             # s

    def calibration_requirements(self) -> tuple:
        return (CalibrationRequirement("efficiency", "calibrated attenuated laser against a reference power meter", "1e-2"),
                CalibrationRequirement("jitter", "timing histogram against a mode-locked reference", "1 ps"),
                CalibrationRequirement("recovery_time", "double-pulse efficiency recovery scan", "5 %"))


__all__ = ["CalibrationRequirement", "UnfoldingReport", "ConfusionMatrix", "efficiency_confusion", "TESResponse",
           "SPADResponse", "SNSPDResponse"]
