# SPDX-License-Identifier: MIT
"""One spectral measure for every solver (plan Section 5.5; layer 0, re-exported by ``analysis.spectra``).

``spectrum_from_acceleration`` is the computation of :meth:`media.tdse1d.TDSEAtom1D.response`, now shared: on the samples
t (uniform, from 0, ``endpoint=False`` over the pulse) the acceleration is multiplied by the window sin^2(pi t / t_last)
and the spectrum is |rfft(a w) dt|^2 against harmonic order omega_k / omega (positive frequencies).  The -25 dB end is then
:func:`semiclassical.sfa.spectrum_cutoff` with the plateau band (11, N_c).
"""
from __future__ import annotations

import numpy as np

__all__ = ["spectrum_from_acceleration", "plateau_level_db", "cutoff_order", "moving_average"]


def moving_average(y: np.ndarray, k: int) -> np.ndarray:
    """The ``k``-point moving average of ``y`` with the window shortened at the two ends (the mean of the samples it
    covers there). The zero-padded average (``np.convolve(y, box, mode="same")``) is biased at the ends: on a log
    spectrum in dB below its maximum it pulls the first and last samples toward 0 dB, so that a floor at the top of the
    computed range can read as plateau."""
    y = np.asarray(y, float)
    k = int(k)
    if k <= 1 or y.size == 0:
        return y
    box = np.ones(k) / k
    return np.convolve(y, box, mode="same") / np.convolve(np.ones_like(y), box, mode="same")


def spectrum_from_acceleration(t: np.ndarray, a: np.ndarray, omega: float, window: str = "hann") -> dict:
    """Harmonic order, power spectrum and complex amplitude of the dipole acceleration a(t)."""
    t = np.asarray(t, float)
    a = np.asarray(a, float)
    dt = t[1] - t[0]
    w = np.sin(np.pi * t / t[-1]) ** 2 if window == "hann" else np.ones_like(t)
    amp = np.fft.rfft(a * w) * dt
    freqs = np.fft.rfftfreq(len(t), d=dt) * 2 * np.pi
    harmonics = freqs / omega
    keep = harmonics > 0
    return {"harmonics": harmonics[keep], "spectrum": np.abs(amp[keep]) ** 2, "amplitude": amp[keep]}


def cutoff_order(I_wcm2: float, omega: float = 0.057, Ip: float = 0.5) -> float:
    """N_c = (Ip + 3.17 U_p)/omega with U_p = E0^2/(4 omega^2)."""
    E0 = np.sqrt(float(I_wcm2) / 3.50944758e16)
    return float((Ip + 3.17 * E0**2 / (4 * omega**2)) / omega)


def plateau_level_db(h: np.ndarray, s: np.ndarray, I_wcm2: float, *, q_lo: float = 11.0, smooth: int = 5, omega: float = 0.057,
                     Ip: float = 0.5) -> float:
    """The plateau level of the stored Qprop rows of hydrogen (``benchmarks/data/tdse3d_hydrogen.json``): the spectrum above H3 in dB relative to
    its maximum there, smoothed by a ``smooth``-point moving average, and its median over H``q_lo`` to N_c."""
    h, s = np.asarray(h), np.asarray(s)
    m = (h > 3.0) & (s > 0)
    hh, ss = h[m], 10 * np.log10(s[m] / s[m].max())
    ss = np.convolve(ss, np.ones(smooth) / smooth, mode="same")
    band = (hh >= q_lo) & (hh <= cutoff_order(I_wcm2, omega, Ip))
    return float(np.median(ss[band]))
