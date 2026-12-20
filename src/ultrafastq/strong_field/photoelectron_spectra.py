# SPDX-License-Identifier: MIT
"""Photoelectron spectra under quantum drivers.

The ensemble spectrum is the expectation of the single-shot spectrum over the driver's shots; the single shots come
from :class:`ultrafastq.qo_core.adapters.PhotoelectronResponse` (the SFA with rescattering, or a 1D TDSE).

**Levels.**
* ``intensity``: the peak intensity of M-mode BSV follows its exact Gamma law (``ensembles.GammaIntensityLaw``). Shots
  are drawn with the unbiased ensemble estimators (``stratified``, ``importance``, ``qmc``, ``plain``) and the pulse shape is
  fixed (sin^2, CEP 0).
* ``amplitude``: complex field amplitudes are sampled from the driver (``Driver.sample_amplitudes``, equal weights) and
  each shot is the driver's own field (``Driver.field_fn_complex``). The field's sign and phase are kept, which the
  intensity level drops. They matter for photoelectrons: a BSV field of either sign sends the electrons forward or
  backward.

**Output.** The ensemble density on the (energy, angle) grid with its central bootstrap interval over shots (resampled
with their weights; for plain and importance shots only, and importance is the default: the bootstrap does not apply to
stratified or qmc shots, which get no interval); the yield with its interval and bootstrap standard deviation; the
effective sample size; and the coherent spectrum and yield at the mean intensity, with the ratio of the ensemble yield
to it.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

__all__ = ["sin2_field", "photoelectron_ensemble", "photoelectron_quadrature", "ati_peak_yields", "electron_number_statistics",
           "bsv_moment_ratio"]

_AU_I = 3.50944758e16


def sin2_field(E0: float, omega: float, n_cycles: float, cep: float = 0.0):
    """E(t) = E0 sin^2(pi t / T) cos(omega t + cep) on [0, T], T = n_cycles 2 pi / omega (zero outside)."""
    T = n_cycles * 2 * np.pi / omega

    def fn(t):
        t = np.asarray(t, float)
        return np.where((t >= 0) & (t <= T), E0 * np.sin(np.pi * t / T) ** 2 * np.cos(omega * t + cep), 0.0)
    fn.peak_amplitude = float(E0)
    return fn


def photoelectron_ensemble(response, mean_intensity_wcm2: float, *, n_modes: float = 1.0, level: str = "intensity",
                           estimator: str = "importance", n_samples: int = 64, kappa: float = 2.0, n_boot: int = 200,
                           coverage: float = 0.68, rng: Optional[np.random.Generator] = None, driver=None) -> dict:
    """The ensemble photoelectron spectrum of ``response`` (a ``PhotoelectronResponse``) under BSV of mean intensity
    ``mean_intensity_wcm2`` (see the module docstring)."""
    from ..ensembles.estimators import GammaIntensityLaw, estimate_spectrum, sample_intensities
    rng = np.random.default_rng(0) if rng is None else rng
    w, nc = float(response.omega), float(response.n_cycles)
    E0m = math.sqrt(float(mean_intensity_wcm2) / _AU_I)
    if level == "intensity":
        shots = sample_intensities(GammaIntensityLaw(float(mean_intensity_wcm2), float(n_modes)), int(n_samples), estimator, rng=rng, kappa=kappa)
        fields = [sin2_field(math.sqrt(float(I) / _AU_I), w, nc) for I in shots.intensities]
        weights, ess, meta = np.asarray(shots.weights, float), float(shots.ess), dict(shots.meta)
    elif level == "amplitude":
        if driver is None:
            raise ValueError("the amplitude level needs the driver (Driver.sample_amplitudes, Driver.field_fn_complex)")
        alphas = driver.sample_amplitudes(int(n_samples), E0m, rng)
        T = nc * 2 * np.pi / w
        fields = [driver.field_fn_complex(a, E0m, w, T) for a in alphas]
        weights, ess, meta = np.full(len(fields), 1.0 / len(fields)), float(len(fields)), {"driver": type(driver).__name__}
    else:
        raise ValueError("level must be 'intensity' or 'amplitude'")
    S = response.response(fields, ("photoelectron_spectrum",)).data["photoelectron_spectrum"]
    shape = (len(response.energies), len(response.angles))
    from ..ensembles.estimators import IID_DESIGNS
    design = estimator if level == "intensity" else "iid"
    a = 0.5 * (1.0 - coverage)
    reps = None
    if design in IID_DESIGNS:
        spec, reps = estimate_spectrum(S, weights, n_boot=n_boot, rng=rng, design=design)
        lo, hi = np.quantile(reps, a, axis=0), np.quantile(reps, 1.0 - a, axis=0)
        y_reps = np.array([response._yield(r.reshape(shape)) for r in reps])
    else:                      # stratified or qmc shots: no bootstrap interval
        spec = np.asarray(weights, float) @ np.asarray(S, float)
        lo = hi = np.full(spec.shape, np.nan)
        y_reps = np.full(2, np.nan)
    yields = np.array([response._yield(r.reshape(shape)) for r in S])
    y = response._yield(spec.reshape(shape))
    coh = response.response([sin2_field(E0m, w, nc)], ("photoelectron_spectrum",)).data["photoelectron_spectrum"][0].reshape(shape)
    y_coh = response._yield(coh)
    return {"energies": np.asarray(response.energies, float), "angles": np.asarray(response.angles, float),
            "spectrum": spec.reshape(shape), "spectrum_lo": lo.reshape(shape), "spectrum_hi": hi.reshape(shape),
            "spectrum_replicas": None if reps is None else np.asarray(reps, float).reshape((-1,) + shape),
            "yield": y, "yield_interval": (float(np.quantile(y_reps, a)), float(np.quantile(y_reps, 1.0 - a))),
            "yield_sd": float(np.std(y_reps, ddof=1)),
            "shot_yields": yields, "weights": weights, "ess": ess, "n_shots": len(fields), "level": level,
            "estimator": estimator if level == "intensity" else "plain (driver amplitudes)", "coherent_spectrum": coh,
            "coherent_yield": y_coh, "yield_ratio_to_coherent": (y / y_coh) if y_coh and np.isfinite(y_coh) else float("nan"),
            "mean_intensity_wcm2": float(mean_intensity_wcm2), "n_modes": float(n_modes), "meta": meta}


def bsv_moment_ratio(order: float, n_modes: float = 1.0) -> float:
    """<I^n> / <I>^n of M-mode BSV (the Gamma law of shape M/2): (2n - 1)!! for one mode and integer n."""
    from scipy.special import gammaln
    a = 0.5 * float(n_modes)
    n = float(order)
    return float(np.exp(gammaln(a + n) - gammaln(a) - n * np.log(a)))


def photoelectron_quadrature(response, mean_intensity_wcm2: float, *, n_modes: float = 1.0, n_nodes: int = 6) -> dict:
    """The BSV ensemble of ``response`` (a ``qo_core.PhotoelectronResponse``) on ``n_nodes`` Gauss-gamma nodes of the
    M-mode intensity law (module docstring): the spectrum on the (energy, angle) grid, the node intensities, weights,
    spectra and yields, and the coherent spectrum and yield at the mean intensity."""
    from ..ensembles.core import gauss_gamma_nodes
    ens = gauss_gamma_nodes(0.5 * float(n_modes), float(mean_intensity_wcm2), int(n_nodes))
    I = np.array([float(m["intensity"]) for m in ens.members])
    w = np.asarray(ens.weights, float)
    wl, nc = float(response.omega), float(response.n_cycles)
    fields = [sin2_field(math.sqrt(float(i) / _AU_I), wl, nc) for i in I]
    S = np.asarray(response.response(fields, ("photoelectron_spectrum",)).data["photoelectron_spectrum"], float)
    shape = (len(response.energies), len(response.angles))
    S = S.reshape((-1,) + shape)
    coh = np.asarray(response.response([sin2_field(math.sqrt(float(mean_intensity_wcm2) / _AU_I), wl, nc)],
                                       ("photoelectron_spectrum",)).data["photoelectron_spectrum"][0], float).reshape(shape)
    spec = np.tensordot(w, S, axes=(0, 0))
    yields = np.array([response._yield(x) for x in S])
    y, y_coh = response._yield(spec), response._yield(coh)
    return {"energies": np.asarray(response.energies, float), "angles": np.asarray(response.angles, float), "spectrum": spec,
            "node_spectra": S, "node_intensities": I, "weights": w, "node_yields": yields, "yield": y,
            "coherent_spectrum": coh, "coherent_yield": y_coh, "yield_ratio_to_coherent": y / y_coh if y_coh else float("nan"),
            "mean_intensity_wcm2": float(mean_intensity_wcm2), "n_modes": float(n_modes), "n_nodes": int(n_nodes)}


def ati_peak_yields(energies, dPdE, omega: float, Ip: float, orders, *, up: float = 0.0) -> np.ndarray:
    """The yield of each above-threshold peak: dP/dE (angle-integrated) over one photon energy centred on
    n omega - Ip - Up for each photon number n in ``orders`` (trapezoid on the energy grid, linear interpolation at the
    window ends)."""
    en = np.asarray(energies, float)
    f = np.asarray(dPdE, float)
    out = []
    for n in orders:
        c = float(n) * float(omega) - float(Ip) - float(up)
        lo, hi = c - 0.5 * float(omega), c + 0.5 * float(omega)
        lo = max(lo, float(en[0]))
        hi = min(hi, float(en[-1]))
        if hi <= lo:
            out.append(float("nan"))
            continue
        inner = (en > lo) & (en < hi)
        x = np.concatenate([[lo], en[inner], [hi]])
        out.append(float(np.trapezoid(np.interp(x, en, f), x)))
    return np.array(out)


def electron_number_statistics(probabilities, weights, n_atoms: int, *, n_max: Optional[int] = None) -> dict:
    """The electron count of ``n_atoms`` atoms that see the same shot, each ionized with the shot's probability p_k
    (binomial within a shot), mixed over the shots with ``weights``: mean, variance, Fano factor, the normally ordered
    g2 = <n(n-1)>/<n>^2 = (1 - 1/N) <p^2>/<p>^2 and the distribution up to ``n_max`` (default: mean + 12 sd)."""
    from scipy.stats import binom
    p = np.clip(np.asarray(probabilities, float), 0.0, 1.0)
    w = np.asarray(weights, float) / np.sum(weights)
    N = int(n_atoms)
    m1, m2 = float(w @ p), float(w @ p ** 2)
    mean = N * m1
    var = N * (m1 - m2) + N * N * (m2 - m1 ** 2)
    g2 = (1.0 - 1.0 / N) * m2 / m1 ** 2 if m1 > 0 else float("nan")
    if n_max is None:
        n_max = int(min(N, np.ceil(mean + 12 * np.sqrt(max(var, 1e-300)) + 10)))
    k = np.arange(int(n_max) + 1)
    dist = np.array([float(w @ binom.pmf(kk, N, p)) for kk in k])
    return {"mean": mean, "variance": var, "fano": var / mean if mean > 0 else float("nan"), "g2": g2,
            "moment_ratio": m2 / m1 ** 2 if m1 > 0 else float("nan"), "counts": k, "distribution": dist}
