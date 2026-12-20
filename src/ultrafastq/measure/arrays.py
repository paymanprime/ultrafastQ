# SPDX-License-Identifier: MIT
"""Arrays and cameras: pixel grids, correlated read-out noise, EMCCD/SPAD/qCMOS models, and the correlation-bias correction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class PixelGrid:
    shape: tuple
    pitch: float = 16e-6
    modes: Optional[tuple] = None
    efficiency_map: Optional[np.ndarray] = None

    @property
    def n_pixels(self) -> int:
        return int(np.prod(self.shape))


@dataclass(frozen=True)
class ReadoutNoise:
    """Per-pixel read noise (electrons), an optional spatially correlated component, clock-induced charge, hot pixels."""

    sigma: float = 3.0
    covariance: Optional[np.ndarray] = None       # (n_pixels, n_pixels) covariance of the correlated read noise
    cic: float = 0.0                              # spurious electrons per pixel per frame (Poisson)
    hot_pixels: tuple = ()

    def full_covariance(self, n_pixels: int) -> np.ndarray:
        C = self.sigma**2 * np.eye(n_pixels)
        if self.covariance is not None:
            C = C + np.asarray(self.covariance, float)
        return C


@dataclass(frozen=True)
class EMCCDModel:
    """Electron-multiplying CCD: stochastic multiplication (mean gain g, excess-noise factor F² → 2 at high gain),
    correlated read noise, clock-induced charge, and optional thresholding (photon-counting mode)."""

    grid: PixelGrid
    gain: float = 500.0
    noise: ReadoutNoise = field(default_factory=ReadoutNoise)
    excess_noise_factor: float = 2.0             # F² of the multiplication register
    threshold: Optional[float] = None            # electrons; None = analog read-out

    def sample_frames(self, photon_means: np.ndarray, n_frames: int, rng: np.random.Generator, *,
                      photon_covariance: Optional[np.ndarray] = None) -> np.ndarray:
        """Frames of analog counts (or binary clicks when thresholded) for Poisson illumination of the given means
        (with an optional Gaussian shot-to-shot modulation of the means for correlated illumination)."""
        n_pix = self.grid.n_pixels
        mu = np.asarray(photon_means, float).reshape(n_pix)
        C = self.noise.full_covariance(n_pix)
        L = np.linalg.cholesky(C + 1e-12 * np.eye(n_pix))
        eta = np.ones(n_pix) if self.grid.efficiency_map is None else np.asarray(self.grid.efficiency_map, float).reshape(n_pix)
        out = np.zeros((int(n_frames), n_pix))
        Lp = None if photon_covariance is None else np.linalg.cholesky(np.asarray(photon_covariance, float) + 1e-12 * np.eye(n_pix))
        for f in range(int(n_frames)):
            means = mu if Lp is None else np.clip(mu + Lp @ rng.normal(size=n_pix), 0.0, None)
            n = rng.poisson(eta * means) + rng.poisson(self.noise.cic, size=n_pix)
            # multiplication: sum of n i.i.d. gain factors with mean g and variance g^2 (F^2 - 1)  (gamma-distributed)
            shape = 1.0 / max(self.excess_noise_factor - 1.0, 1e-9)
            x = np.array([rng.gamma(shape * k, self.gain / shape) if k > 0 else 0.0 for k in n])
            x = x + L @ rng.normal(size=n_pix)
            for hp in self.noise.hot_pixels:
                x[hp] += self.gain * 5.0
            out[f] = (x > self.threshold).astype(float) if self.threshold is not None else x
        return out.reshape((int(n_frames),) + tuple(self.grid.shape))

    def calibration_requirements(self) -> tuple:
        from .response import CalibrationRequirement
        return (CalibrationRequirement("gain", "mean-variance (photon-transfer) curve", "2 %"),
                CalibrationRequirement("read_noise", "bias-frame histogram", "0.1 e-"),
                CalibrationRequirement("cic", "dark frames at minimum exposure", "10 %"),
                CalibrationRequirement("excess_noise_factor", "photon-transfer curve at high gain", "5 %"))


@dataclass(frozen=True)
class SPADArrayModel:
    grid: PixelGrid
    crosstalk: np.ndarray                         # (n_pixels, n_pixels) probability that a detection in j triggers i
    dark_probability: float = 1e-4
    efficiency: float = 0.4

    def sample_frames(self, photon_means: np.ndarray, n_frames: int, rng: np.random.Generator) -> np.ndarray:
        n_pix = self.grid.n_pixels
        mu = np.asarray(photon_means, float).reshape(n_pix)
        X = np.asarray(self.crosstalk, float)
        out = np.zeros((int(n_frames), n_pix))
        for f in range(int(n_frames)):
            fired = (rng.poisson(self.efficiency * mu) > 0) | (rng.random(n_pix) < self.dark_probability)
            induced = rng.random((n_pix, n_pix)) < X * fired[None, :]
            out[f] = (fired | induced.any(axis=1)).astype(float)
        return out.reshape((int(n_frames),) + tuple(self.grid.shape))


@dataclass(frozen=True)
class QCMOSModel:
    """Photon-number-resolving CMOS: read noise below 0.3 e- makes the electron number resolvable."""

    grid: PixelGrid
    read_noise_e: float = 0.27
    efficiency: float = 0.9

    def confusion(self, n_max: int):
        from scipy.stats import norm

        from .response import ConfusionMatrix
        M = np.zeros((n_max + 1, n_max + 1))
        edges = np.arange(n_max + 2) - 0.5
        for n in range(n_max + 1):
            cdf = norm.cdf((edges - n) / self.read_noise_e)
            row = np.diff(cdf)
            row[0] += cdf[0]
            row[-1] += 1 - cdf[-1]
            M[n] = row
        return ConfusionMatrix(M, "qcmos_read_noise", {"read_noise_e": self.read_noise_e})


def correlation_bias(model: EMCCDModel, frames: np.ndarray) -> dict:
    """Photon-number covariance from analog EMCCD frames, with the sensor's own contributions removed.

    Var(x_i) = g²Var(n_i) + g²(F² − 1)n̄_i + σ_i² and Cov(x_i, x_j) = g²Cov(n_i, n_j) + Σ_read,ij for i ≠ j, where n
    includes the clock-induced charge (Poisson, mean λ, uncorrelated): its mean and its variance are subtracted.
    Returns the corrected covariance, the raw one, and the share of the raw variance the correction removed.
    """
    n_frames = frames.shape[0]
    X = frames.reshape(n_frames, -1)
    raw = np.cov(X, rowvar=False)
    g = float(model.gain)
    mean_n = X.mean(axis=0) / g - model.noise.cic
    n_pix = X.shape[1]
    C_read = model.noise.full_covariance(n_pix)
    corrected = (raw - C_read) / g**2
    diag = np.diag(corrected).copy() - (model.excess_noise_factor - 1.0) * (mean_n + model.noise.cic) - model.noise.cic
    corrected[np.diag_indices(n_pix)] = diag
    share = 1.0 - np.trace(corrected) * g**2 / max(np.trace(raw), 1e-300)
    return {"corrected": corrected, "raw": raw, "mean_photons": mean_n, "correction_share": float(share),
            "uncertainty": float(np.sqrt(2.0 / max(n_frames - 1, 1)) * np.mean(np.abs(np.diag(corrected))))}


@dataclass(frozen=True)
class EventSensorModel:
    """An event-based (time-stamping) sensor: every detected photon is a (pixel, time) event with the sensor's timing
    jitter and dark rate; frames are never formed, so coincidences are extracted with ``coincidence.EventBased``."""

    grid: PixelGrid
    efficiency: float = 0.4
    jitter: float = 1e-9
    dark_rate: float = 100.0
    dead_time: float = 0.0

    def sample_events(self, rates: np.ndarray, duration: float, rng: np.random.Generator, *, pair_times: Optional[np.ndarray] = None,
                      pair_pixels: Optional[tuple] = None) -> dict:
        """Events of independent Poisson illumination per pixel (``rates``) plus, optionally, correlated pairs arriving at
        ``pair_times`` on the pixel pair ``pair_pixels`` (each detected with the sensor's efficiency)."""
        n_pix = self.grid.n_pixels
        r = np.asarray(rates, float).reshape(n_pix)
        pixels, times = [], []
        for k in range(n_pix):
            n = rng.poisson((self.efficiency * r[k] + self.dark_rate) * duration)
            times.append(rng.uniform(0.0, duration, n))
            pixels.append(np.full(n, k))
        if pair_times is not None:
            pt = np.asarray(pair_times, float)
            for k in pair_pixels:
                keep = rng.random(pt.size) < self.efficiency
                times.append(pt[keep] + self.jitter * rng.normal(size=keep.sum()))
                pixels.append(np.full(keep.sum(), k))
        t = np.concatenate(times)
        p = np.concatenate(pixels)
        order = np.argsort(t)
        t, p = t[order], p[order]
        if self.dead_time > 0:
            keep = np.ones(t.size, bool)
            last = {}
            for i, (tt, pp) in enumerate(zip(t, p)):
                if pp in last and tt - last[pp] < self.dead_time:
                    keep[i] = False
                else:
                    last[pp] = tt
            t, p = t[keep], p[keep]
        return {"times": t, "pixels": p, "duration": float(duration)}

    def pixel_times(self, events: dict, pixel: int) -> np.ndarray:
        return events["times"][events["pixels"] == int(pixel)]


__all__ = ["PixelGrid", "ReadoutNoise", "EMCCDModel", "SPADArrayModel", "QCMOSModel", "EventSensorModel", "correlation_bias"]
