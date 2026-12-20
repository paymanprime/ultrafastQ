# SPDX-License-Identifier: MIT
"""Sub-cycle quantum field fluctuations (peer-reviewed lineage).

Time-domain quantum noise of light, after the electro-optic-sampling
(EOS) literature: Moskalenko et al., PRL 115, 263601 (2015);
Benea-Chelmus et al., Nature 568, 202 (2019); Kizmann et al., Nature
Physics 15, 960 (2019). These carry the module's highest-confidence
numerical oracles.

* :func:`eos_sampling_variance` — EOS signal variance: shot noise
  ``⟨S²_sn⟩ = N`` exactly; vacuum contribution ``∝ N² l²/w₀²``;
  squeezed THz mode modulates the ratio at ``2Ω_c``:
  ``ratio(τ) = 1 + 2aM − 2a√(M(M+1)) cos(2Ω_c τ − θ)``, M = sinh² r (the mean photon number) —
  minimum ≈ 36% of vacuum at M = 2 (64% sub-vacuum, Moskalenko
  Eq. S11).
* :func:`field_correlation_function` — gated two-time correlation
  ``G¹(τ) ∝ ∫dΩ Ω F(Ω) w(Ω) cos Ωτ`` with ``w = 1 + 2n̄`` (symmetric
  ordering; non-zero on vacuum — the measured object) or ``w = 2n̄``
  (normal ordering; vacuum → 0), Bose occupation n̄(Ω, T)
  (n̄(1 THz, 300 K) ≈ 5–6, Benea-Chelmus).
* :func:`subcycle_squeezed_variance` — half-cycle-pump squeezing of the
  sampled field (Kizmann Eq. S8): normally-ordered variance
  ``RDV(t_d) ∝ (r/6)[tanh³u sech u − 5 tanh u sech³ u]``, u = Γ₀t_d —
  odd in delay, linear in r, sub-vacuum dips with the characteristic
  squeezing/anti-squeezing asymmetry (single-cycle benchmark: 49.6% /
  −35%).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

HBAR = 1.054571817e-34
KB = 1.380649e-23


def eos_sampling_variance(
    n_gate_photons: float,
    crystal_length_um: float = 7.0,
    waist_um: float = 3.0,
    squeeze_M: float = 0.0,
    theta: float = 0.0,
    tau: Optional[np.ndarray] = None,
    omega_c: float = 2 * np.pi * 40e12,
    mode_overlap: float = 0.712,
) -> dict:
    """Electro-optic sampling variances (Moskalenko et al., PRL 2015).

    Relative units: the vacuum EO variance is reported in units of its
    value at the reference geometry (l = 7 um, w0 = 3 um), with the
    exact scaling laws ``∝ N² l² / w₀²``; shot noise is ``N`` exactly.

    Returns
    -------
    dict
        ``"shot_noise"`` = N; ``"eo_vacuum"`` (relative); ``"ratio"`` —
        squeezed/vacuum vs tau (2Ω_c modulation; min ≈ 0.36 at M = 2);
        ``"ratio_min"``, ``"ratio_max"``.
    """
    N = float(n_gate_photons)
    shot = N
    eo_vac = (N**2) * (crystal_length_um / 7.0) ** 2 \
        * (3.0 / waist_um) ** 2
    M = float(squeeze_M)
    a = float(mode_overlap)
    if tau is None:
        tau = np.linspace(0, 2 * np.pi / omega_c, 400)
    tau = np.asarray(tau, dtype=float)
    ratio = 1.0 + 2 * a * M \
        - 2 * a * np.sqrt(M * (M + 1.0)) * np.cos(2 * omega_c * tau
                                                  - theta)
    return {
        "shot_noise": shot,
        "eo_vacuum": float(eo_vac),
        "tau": tau,
        "ratio": ratio,
        "ratio_min": float(1 + 2 * a * (M - np.sqrt(M * (M + 1.0)))),
        "ratio_max": float(1 + 2 * a * (M + np.sqrt(M * (M + 1.0)))),
        "modulation_frequency": float(2 * omega_c),
    }


def bose_occupation(omega_hz: float, temperature_k: float) -> float:
    """Bose–Einstein n̄(Ω, T); anchor n̄(1 THz, 300 K) ≈ 5.75."""
    if temperature_k <= 0:
        return 0.0
    x = HBAR * 2 * np.pi * omega_hz / (KB * temperature_k)
    return float(1.0 / np.expm1(x))


def field_correlation_function(
    taus: np.ndarray,
    omega_c_hz: float = 1e12,
    bandwidth_hz: float = 0.5e12,
    temperature_k: float = 0.0,
    ordering: str = "symmetric",
    n_omega: int = 2000,
) -> dict:
    """Gated two-time field correlation G¹(τ) (Benea-Chelmus Eq. 2 form).

    ``G¹(τ) ∝ ∫dΩ Ω F(Ω) w(Ω, T) cos Ωτ`` with Gaussian detector filter
    F around Ω_c and ``w = 1 + 2n̄`` (symmetric; vacuum ≠ 0) or
    ``w = 2n̄`` (normal; vacuum = 0). Relative units.

    Returns
    -------
    dict
        ``"g1"``, ``"peak"`` = G¹(0), ``"nbar_center"``.
    """
    if ordering not in ("symmetric", "normal"):
        raise ValueError("ordering must be 'symmetric' or 'normal'")
    taus = np.asarray(taus, dtype=float)
    Om = np.linspace(max(omega_c_hz - 4 * bandwidth_hz, 1e9),
                     omega_c_hz + 4 * bandwidth_hz, n_omega)
    F = np.exp(-((Om - omega_c_hz) ** 2) / (2 * bandwidth_hz**2))
    nbar = np.array([bose_occupation(o, temperature_k) for o in Om])
    w = (1.0 + 2 * nbar) if ordering == "symmetric" else 2 * nbar
    kern = Om * F * w
    g1 = np.array([np.trapezoid(kern * np.cos(2 * np.pi * Om * t), Om)
                   for t in taus])
    scale = np.trapezoid(Om * F, Om)  # vacuum-symmetric normalization
    g1 = g1 / scale
    return {
        "g1": g1,
        "peak": float(g1[np.argmin(np.abs(taus))]),
        "nbar_center": bose_occupation(omega_c_hz, temperature_k),
        "ordering": ordering,
    }


def subcycle_squeezed_variance(
    t_d: np.ndarray, r: float, gamma0: float = 1.0
) -> dict:
    """Half-cycle-pump sub-cycle squeezing (Kizmann et al., Eq. S8).

    Relative detected variance (normally ordered, perturbative r ≪ 1):
    ``RDV(t_d) = (r/6)[tanh³u sech u − 5 tanh u sech³ u]``, u = Γ₀t_d.
    Odd in delay (the half-cycle closed form is exactly antisymmetric,
    |min| = |max|); linear in r; sub-vacuum squeezing dips present. The
    squeezing/anti-squeezing ASYMMETRY (49.6% vs −35% at r = 0.5) is a
    SINGLE-CYCLE numerical result of the paper, beyond this closed
    form — quoted as the benchmark, not reproduced here.
    """
    u = gamma0 * np.asarray(t_d, dtype=float)
    g = np.tanh(u) ** 3 / np.cosh(u) - 5.0 * np.tanh(u) / np.cosh(u) ** 3
    rdv = (r / 6.0) * g
    return {
        "rdv": rdv,
        "min": float(rdv.min()),
        "max": float(rdv.max()),
        "sub_vacuum": bool(rdv.min() < 0.0),
    }
