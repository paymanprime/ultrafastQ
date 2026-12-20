# SPDX-License-Identifier: MIT
"""An electron spectrometer as a detector model for photoelectron momenta.

**What a real analyser does to a delay's electrons.** Each photoelectron of true momentum p:
* is detected with probability ``efficiency``;
* is smeared by a Gaussian of rms sigma(p) = sqrt(resolution^2 + (relative_resolution p / 2)^2). A relative energy
  resolution dE/E is a relative momentum resolution (dE/E)/2;
* is lost outside the acceptance ``window`` = (p_lo, p_hi).

On top of this come Poisson background counts of mean ``background_per_delay``, uniform in the window.

**Three views of the same model:**
* ``detect`` passes one delay's electrons through the analyser;
* ``moments`` gives the detected mean, variance and fourth central moment for a Gaussian input, in closed form (no
  window truncation; the background enters as a uniform component);
* ``response_matrix`` gives the POVM on a momentum grid: column j is the detected density of an electron of momentum
  p_j, plus the background.

**The noiseless limit.** An ideal analyser (efficiency 1, no resolution, no window, no background) draws no random
numbers in ``detect``, so a sampled trace is bit-identical to the one without a detector.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["ElectronSpectrometer"]


@dataclass(frozen=True)
class ElectronSpectrometer:
    efficiency: float = 1.0
    resolution: float = 0.0                 # rms absolute momentum resolution (a.u.)
    relative_resolution: float = 0.0        # rms relative energy resolution dE/E
    background_per_delay: float = 0.0       # mean background counts per delay, uniform in the window
    window: Optional[tuple] = None          # (p_lo, p_hi) acceptance (a.u.)

    def __post_init__(self):
        if not 0.0 < self.efficiency <= 1.0:
            raise ValueError("efficiency must lie in (0, 1]")
        if self.resolution < 0 or self.relative_resolution < 0 or self.background_per_delay < 0:
            raise ValueError("resolutions and background must be non-negative")
        if self.background_per_delay > 0 and self.window is None:
            raise ValueError("a background needs an acceptance window to be uniform in")

    @property
    def is_ideal(self) -> bool:
        return (self.efficiency == 1.0 and self.resolution == 0.0 and self.relative_resolution == 0.0
                and self.background_per_delay == 0.0 and self.window is None)

    def sigma(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return np.sqrt(self.resolution**2 + (0.5 * self.relative_resolution * p) ** 2)

    def detect(self, momenta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The detected momenta of one delay's electrons (see the module docstring)."""
        p = np.asarray(momenta, float)
        if self.is_ideal:
            return p
        if self.efficiency < 1.0:
            p = p[rng.random(p.size) < self.efficiency]
        if self.resolution > 0 or self.relative_resolution > 0:
            p = p + rng.normal(0.0, 1.0, p.size) * self.sigma(p)
        if self.window is not None:
            lo, hi = self.window
            p = p[(p >= lo) & (p <= hi)]
            nb = rng.poisson(self.background_per_delay) if self.background_per_delay > 0 else 0
            if nb:
                p = np.concatenate([p, rng.uniform(lo, hi, nb)])
        return p

    def moments(self, mean: float, var: float, n_electrons: float) -> dict:
        """Detected moments for a Gaussian input N(mean, var) of ``n_electrons`` electrons per delay (closed form; the
        window only bounds the background). Returns the mean, variance and fourth central moment, the expected detected
        counts and the background fraction."""
        m, v = float(mean), float(var)
        # Gaussian with a resolution growing with p: the smear adds E[sigma^2(p)] and leaves the mean; the fourth moment
        # of the signal part is that of a Gaussian of the summed variance (exact for absolute resolution)
        s2 = self.resolution**2 + (0.5 * self.relative_resolution) ** 2 * (v + m * m)
        vs = v + s2
        mu4s = 3 * vs * vs
        ns = self.efficiency * float(n_electrons)
        nb = self.background_per_delay
        if nb > 0:
            lo, hi = self.window
            mb, vb = 0.5 * (lo + hi), (hi - lo) ** 2 / 12.0
            mu4b_c = (hi - lo) ** 4 / 80.0
            w = nb / (ns + nb)
            mix_m = (1 - w) * m + w * mb
            ds, db = m - mix_m, mb - mix_m
            mix_v = (1 - w) * (vs + ds * ds) + w * (vb + db * db)
            mix_mu4 = ((1 - w) * (mu4s + 6 * vs * ds * ds + ds**4)
                       + w * (mu4b_c + 6 * vb * db * db + db**4))
            return {"mean": mix_m, "var": mix_v, "mu4": mix_mu4, "n": ns + nb, "background_fraction": w, "resolution_var": s2}
        return {"mean": m, "var": vs, "mu4": mu4s, "n": ns, "background_fraction": 0.0, "resolution_var": s2}

    def moments_given_background(self, mean: float, var: float, n_electrons: float, k: int) -> dict:
        """Detected moments with exactly ``k`` background counts in the delay (the mixture weight k/(n_signal + k))."""
        if k == 0 or self.window is None:
            return ElectronSpectrometer(self.efficiency, self.resolution, self.relative_resolution).moments(mean, var, n_electrons)
        ns = self.efficiency * float(n_electrons)
        frac = ns / (ns + k) if ns + k > 0 else 0.0
        # the closed form of ``moments`` with the background mean set so that its fraction is exactly k/(ns + k)
        nb_equiv = k
        alt = ElectronSpectrometer(self.efficiency, self.resolution, self.relative_resolution, float(nb_equiv), self.window)
        out = alt.moments(mean, var, n_electrons)
        out["background_fraction"] = 1.0 - frac
        return out

    def response_matrix(self, p_grid: np.ndarray) -> np.ndarray:
        """R[i, j]: the detected density at p_i of an electron of true momentum p_j (times the grid step, so that
        columns sum to the detection probability inside the grid), with the efficiency and the window applied. The
        background of :meth:`detect` is additive, not linear in the input, and is not in this matrix: it adds
        ``background_per_delay`` counts per delay spread uniformly over the window."""
        p = np.asarray(p_grid, float)
        dp = float(np.mean(np.diff(p)))
        s = np.maximum(self.sigma(p), 1e-12 * max(dp, 1e-30))
        if np.all(self.sigma(p) == 0):
            R = np.eye(p.size)
        else:
            R = np.exp(-0.5 * ((p[:, None] - p[None, :]) / s[None, :]) ** 2) / (np.sqrt(2 * np.pi) * s[None, :]) * dp
        R = R * self.efficiency
        if self.window is not None:
            lo, hi = self.window
            R = R * ((p >= lo) & (p <= hi))[:, None]
        return R
