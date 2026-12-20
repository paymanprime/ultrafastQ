# SPDX-License-Identifier: MIT
"""Phase-space sampling of driver states beyond the intensity ensemble.

The intensity ensemble ``S_q(Ω) = ∫ dI P(I) S_cl(Ω; I)`` used by the
``"intensity"`` mode of :func:`ultrafastq.experiment.run_experiment` is a
chain of three approximations (see that module's docstring).  This module
supplies the two objects that relax them:

* **complex amplitudes** — samples ``α`` of the *slowly varying* complex
  field amplitude, so that phase-sensitive waveforms (two-color pump–probe,
  CEP-sensitive few-cycle pulses) see the driver's *phase* statistics as
  well as its intensity statistics, and so that the coherent (mean-field)
  and incoherent (photon-counting) averages can be distinguished;
* **stochastic waveforms** — samples ``E(t)`` of the multimode Gaussian
  process of the driver, built on envelope-weighted orthonormal temporal
  modes, so that the *intra-pulse* structure of a multimode source (sub-pulse
  bursts, shot-to-shot duration jitter) is carried into the medium instead
  of being collapsed onto one intensity per shot.

Conventions
-----------
Relative amplitudes: ``⟨|α|²⟩ = mean_E0²`` so that ``|α|`` is the field
amplitude at the pulse peak of the shot.  Degenerate BSV (single beam) is
sampled along one quadrature with real Gaussian mode coefficients
(sign random), which reproduces the ``k = M/2`` gamma law of
:func:`ultrafastq.states.intensity_distribution`; one arm of a twin beam
has complex (thermal) coefficients and ``k = M``.  For ``M = 1`` the
stratified waveform sampler reproduces the intensity-ensemble nodes exactly.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.special import erfinv

# ---------------------------------------------------------------------------
# temporal modes
# ---------------------------------------------------------------------------

def _envelope(t: np.ndarray, t_total: float, kind: str = "sin2") -> np.ndarray:
    x = np.clip(t / t_total, 0.0, 1.0)
    if kind == "sin2":
        return np.sin(np.pi * x) ** 2
    if kind == "flat":
        return np.ones_like(x)
    raise ValueError(f"unknown envelope: {kind!r}")


def temporal_modes(
    t_total: float, n_modes: int, envelope: str = "sin2", n_ref: int = 4001,
) -> Callable[[np.ndarray], np.ndarray]:
    """Envelope-weighted orthonormal polynomial temporal modes.

    ``u_k(t) = env(t) P_k(τ)``, ``τ = 2t/t_total − 1``, with the ``P_k``
    orthonormal under ``⟨f, g⟩ = ∫ env² f g dt / ∫ env² dt``.  Hence
    ``P_0 = 1`` (the zeroth mode *is* the pulse envelope, so a single-mode
    source reduces exactly to the fixed-envelope intensity ensemble) and
    every mode carries the same pulse energy for unit coefficient.  Higher
    modes have ``k`` nodes across the pulse: a compact stand-in for the
    temporal Schmidt modes of a multimode parametric source.

    Returns a callable ``modes(t) -> array (n_modes, len(t))``.
    """
    tau_ref = np.linspace(-1.0, 1.0, n_ref)
    t_ref = 0.5 * (tau_ref + 1.0) * t_total
    w = _envelope(t_ref, t_total, envelope) ** 2
    norm = np.trapezoid(w, tau_ref)

    def inner(f, g):
        return np.trapezoid(w * f * g, tau_ref) / norm

    # Gram–Schmidt on monomials -> coefficient matrix C (k, m)
    C = np.zeros((n_modes, n_modes))
    basis_vals = []
    for k in range(n_modes):
        v = tau_ref**k
        c = np.zeros(n_modes)
        c[k] = 1.0
        for j in range(k):
            proj = inner(v, basis_vals[j])
            v = v - proj * basis_vals[j]
            c = c - proj * C[j]
        nrm = np.sqrt(inner(v, v))
        basis_vals.append(v / nrm)
        C[k] = c / nrm

    def modes(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        tau = 2.0 * t / t_total - 1.0
        env = _envelope(t, t_total, envelope)
        powers = np.array([tau**m for m in range(n_modes)])  # (m, nt)
        return env[None, :] * (C @ powers)

    return modes


# ---------------------------------------------------------------------------
# mode coefficients
# ---------------------------------------------------------------------------

def _half_normal_quantiles(n: int) -> np.ndarray:
    q = (np.arange(n) + 0.5) / n
    return np.sqrt(2.0) * erfinv(q)


def sample_mode_coefficients(
    driver, n_shots: int, n_modes: int, rng: np.random.Generator,
    stratified: bool = True, mode_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Relative mode coefficients ``c`` (n_shots, n_modes), ``⟨Σ|c_k|²⟩ = 1``.

    * ``coherent``: ``c = (1, 0, …)`` for every shot.
    * ``amplitude-/phase-squeezed``: single mode with Gaussian amplitude and
      phase fluctuations ``e^{∓r}/(2√n̄)``.
    * ``bsv`` (degenerate, default): real Gaussian ``c_k ~ N(0, w_k)`` with
      random sign; ``statistics="twin_beam"`` on the driver gives complex
      ``c_k ~ CN(0, w_k)``.
    * ``thermal``: complex Gaussian coefficients.
    * ``heavy-tail``: a single mode whose amplitude follows the driver's
      power law ``P(E) ∝ E^(1−2β)`` (median-normalized, random sign) when
      its moments are finite; without a finite mean the sampler refuses.

    ``mode_weights`` (default equal, ``w_k = 1/M``) may be any normalized
    Schmidt weights, e.g. the geometric law of :mod:`ultrafastq.bsv_source`;
    the pulse-energy distribution is then a *weighted* chi-square, and the
    gamma law with ``M_eff = (Σw)²/Σw²`` degrees of freedom is only an
    approximation — which this sampler quantifies.
    """
    name = getattr(driver, "name", "driver")
    if getattr(driver, "heavy_tail", False):
        if not getattr(driver, "moments_finite", True):
            raise ValueError(f"{name} has a power-law intensity law without a finite mean: it has no Gaussian-process "
                             "representation; sample bsv_source.sample_pareto_photons explicitly")
        if n_modes != 1:
            raise ValueError("a heavy-tailed driver is a single temporal mode")
        # inverse-transform samples of the driver's own field law P(E) ∝ E^(1−2β) (median-normalized), random sign
        E, P = driver.amplitude_distribution(1.0)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(E))])
        cdf = cdf / cdf[-1]
        q = (np.arange(n_shots) + 0.5) / n_shots if stratified else rng.random(n_shots)
        amp = np.interp(q, cdf, E)
        signs = np.where(np.arange(n_shots) % 2 == 0, 1.0, -1.0) if stratified else rng.choice([-1.0, 1.0], n_shots)
        c = np.zeros((n_shots, 1), dtype=complex)
        c[:, 0] = rng.permutation(amp * signs)
        return c
    if mode_weights is None:
        w = np.full(n_modes, 1.0 / n_modes)
    else:
        w = np.asarray(mode_weights, dtype=float)
        w = w / w.sum()
        if len(w) != n_modes:
            raise ValueError("mode_weights must have n_modes entries")
    c = np.zeros((n_shots, n_modes), dtype=complex)

    if name == "coherent":
        c[:, 0] = 1.0
        return c

    if name in ("amplitude-squeezed", "phase-squeezed"):
        r, nbar = float(driver.r), float(driver.nbar)
        sign = -1.0 if name == "amplitude-squeezed" else +1.0
        s_amp = np.exp(sign * r) / (2.0 * np.sqrt(nbar))
        s_ph = np.exp(-sign * r) / (2.0 * np.sqrt(nbar))
        if stratified:
            q = (np.arange(n_shots) + 0.5) / n_shots
            da = np.sqrt(2.0) * erfinv(2.0 * q - 1.0)
            da = rng.permutation(da)
        else:
            da = rng.normal(size=n_shots)
        dp = rng.normal(size=n_shots)
        c[:, 0] = 1.0 + s_amp * da + 1j * s_ph * dp
        return c

    if name == "thermal" or getattr(driver, "statistics", "degenerate") == "twin_beam":
        z = (rng.normal(size=(n_shots, n_modes))
             + 1j * rng.normal(size=(n_shots, n_modes))) / np.sqrt(2.0)
        if stratified and n_modes == 1:
            # stratify the radial (exponential) part, random phases
            q = (np.arange(n_shots) + 0.5) / n_shots
            rad = np.sqrt(-np.log(1.0 - q))
            rad = rng.permutation(rad)
            z = rad[:, None] * np.exp(1j * rng.uniform(0, 2 * np.pi, (n_shots, 1)))
        return z * np.sqrt(w)[None, :]

    # degenerate BSV (default): real Gaussian along the anti-squeezed
    # quadrature, random sign
    if stratified and n_modes == 1:
        a = _half_normal_quantiles(n_shots)
        signs = np.where(np.arange(n_shots) % 2 == 0, 1.0, -1.0)
        a = rng.permutation(a * signs)
        c[:, 0] = a
    else:
        c[:] = rng.normal(size=(n_shots, n_modes)) * np.sqrt(w)[None, :]
    return c


def sample_amplitudes(
    driver, n_shots: int, mean_E0: float, rng: np.random.Generator,
    stratified: bool = True,
) -> np.ndarray:
    """Complex slowly varying field amplitudes ``α`` with ``⟨|α|²⟩ = mean_E0²``.

    Single-temporal-mode approximation of the driver's phase-space distribution: the *energy* statistics of an
    ``M``-mode source are retained (``|α|²`` is gamma-distributed with ``k = M/2`` for degenerate BSV), but the carrier
    phase is that of one composite mode — a coherent state has a fixed phase, degenerate BSV a fixed squeezing phase
    with random sign, thermal light a uniformly random phase. A fractional mode number draws ``|α|²`` from its gamma law
    directly (stratified: the midpoint quantiles), and so does a stratified BSV or thermal driver of an integer ``M ≥
    2``: the composite energy of ``M`` equal modes is exactly that gamma law, and its midpoint quantiles make ``⟨|α|²⟩``
    deterministic (within 10⁻³ of ``mean_E0²`` at 400 shots and M = 4) where the per-mode draws of
    :func:`sample_mode_coefficients`, stratified for one mode only, converged like plain Monte Carlo (standard error
    0.71/√n for M = 4: 0.974 at 400 shots). One mode keeps its stratified half-normal amplitudes; ``stratified=False``
    keeps the per-mode draws.
    """
    m = float(getattr(driver, "n_modes", 1))
    gamma_driver = getattr(driver, "name", "driver") in ("bsv", "thermal") and not getattr(driver, "heavy_tail", False)
    if abs(m - round(m)) > 1e-9 or (stratified and gamma_driver and round(m) >= 2):
        from scipy.stats import gamma as gamma_law
        twin = getattr(driver, "statistics", "degenerate") == "twin_beam" or getattr(driver, "name", "") == "thermal"
        k = m if twin else 0.5 * m                     # complex (thermal) coefficients: k = M; real (degenerate): M/2
        x = (gamma_law.ppf((np.arange(n_shots) + 0.5) / n_shots, k) / k if stratified
             else rng.gamma(k, 1.0 / k, size=n_shots))
        x = rng.permutation(x) if stratified else x
        phase = (rng.uniform(0.0, 2 * np.pi, n_shots) if twin
                 else np.where(rng.random(n_shots) < 0.5, 0.0, np.pi))
        return mean_E0 * np.sqrt(x) * np.exp(1j * phase)
    n_modes = int(round(m))
    c = sample_mode_coefficients(driver, n_shots, n_modes, rng, stratified)
    if n_modes == 1:
        return mean_E0 * c[:, 0]
    # composite single mode: energy-preserving modulus, phase of the
    # dominant coefficient (fixed squeezing phase up to sign for BSV)
    mod = np.sqrt(np.sum(np.abs(c) ** 2, axis=1))
    dom = c[np.arange(n_shots), np.argmax(np.abs(c), axis=1)]
    return mean_E0 * mod * np.exp(1j * np.angle(dom))


def sample_waveforms(
    driver, n_shots: int, mean_E0: float, omega: float, t_total: float,
    rng: np.random.Generator, n_modes: Optional[int] = None,
    envelope: str = "sin2", stratified: bool = True,
    mode_weights: Optional[np.ndarray] = None,
) -> list:
    """Stochastic waveform factories ``[fn_1, …, fn_n]``, ``fn(t) -> E(t)``.

    ``E_j(t) = mean_E0 · Re[ Σ_k c_{jk} u_k(t) e^{iωt} ]`` with the temporal
    modes of :func:`temporal_modes` and coefficients of
    :func:`sample_mode_coefficients`.  Each factory carries the attributes
    ``.coefficients`` and ``.relative_energy`` (``Σ_k|c_k|²``, whose
    ensemble mean is 1).  The number of temporal modes and their weights
    follow :func:`ultrafastq.drivers.sources.temporal_mode_layout` (a
    fractional mode number needs Schmidt weights).
    """
    from .sources import temporal_mode_layout
    M, w = temporal_mode_layout(driver, n_modes, mode_weights)
    modes = temporal_modes(t_total, M, envelope)
    coeffs = sample_mode_coefficients(driver, n_shots, M, rng, stratified, w)
    fns = []
    for c in coeffs:
        def fn(t, c=c):
            u = modes(t)                      # (M, nt)
            return mean_E0 * np.real((c @ u) * np.exp(1j * omega * t))
        fn.coefficients = c
        fn.relative_energy = float(np.sum(np.abs(c) ** 2))
        fns.append(fn)
    return fns


def field_fn_from_amplitude(
    alpha: complex, omega: float, t_total: float, envelope: str = "sin2",
) -> Callable[[np.ndarray], np.ndarray]:
    """Single-color waveform ``|α| env(t) cos(ωt + arg α)``."""
    mod, ph = abs(alpha), np.angle(alpha)

    def fn(t):
        return mod * _envelope(np.asarray(t, float), t_total, envelope) \
            * np.cos(omega * t + ph)

    return fn


def effective_mode_number(relative_energies: np.ndarray) -> float:
    """``M_eff = 2 ⟨W⟩² / Var(W)`` for degenerate-BSV energies (gamma k = M/2)."""
    W = np.asarray(relative_energies, dtype=float)
    v = W.var()
    return float(2.0 * W.mean() ** 2 / v) if v > 0 else float("inf")
