# SPDX-License-Identifier: MIT
"""Quantum propagation: how macroscopic buildup reshapes harmonic states.

The least-settled layer, coded per the survey's dual-provenance rule:

* :func:`n_emitter_scaling` — phase-matched N-emitter scaling of a
  harmonic-mode Gaussian state. TWO documented behaviors:
  ``mode="enhancement"`` — excess quadrature variance grows LINEARLY in
  N (Lange, Lassen, Gothelf & Madsen, Phys. Rev. A 113, 053115 (2026),
  arXiv:2512.14174: absolute squeezing collectively enhanced);
  ``mode="dilution"`` — quantum corrections add incoherently, excess
  variance stays single-emitter (intensive). In BOTH modes the coherent
  amplitude adds linearly (α_N = Nα₁, photon number ∝ N²), so RELATIVE
  nonclassicality dilutes even when absolute squeezing grows: the
  intensity correlation of the mode follows the coherence law
  ``g²(N) − 1 = (g²(1) − 1)/N`` when the emitters' fluctuations are
  independent and add in the mode (``"enhancement"``), and falls as
  ``1/N²`` when the mode keeps one emitter's noise (``"dilution"``).

  The coherence law and its assumptions.  (i) *Independent counts*: when
  the photon counts of N independent emitters add (N independent modes,
  or fields without mutual coherence), mean and variance add, so
  ``g²(N) − 1 = (Var − ⟨n⟩)/⟨n⟩² = (g²(1) − 1)/N`` exactly, for any
  single-emitter statistics (the convolution of
  :func:`ultrafastq.theory.hhg_field_coherence`).  (ii) *Fields adding in
  one mode* about a mean amplitude: with ``a = Nα₁ + Σ δa_j`` and
  independent fluctuations of ⟨δa†δa⟩ = m, ⟨δa²⟩ = s per emitter,
  ``g²(N) − 1 = [2Nm + 2N Re(α₁*² s)/|α₁|²]/(N²|α₁|²)`` to leading order
  in m/|α₁|², which is the same law; it needs the mean field to dominate
  the photon number.  Without a mean field the fields of independent
  emitters add to a field of the same statistics (N thermal emitters in
  one mode are thermal, g² = 2), and the law does not apply.
* :func:`phase_mismatch_squeezing` — the OPA/waveguide-squeezing model
  of imperfect phase matching: parametric term reduced by
  ``|sinc(ΔkL/2)|`` and the squeezing ellipse rotated by ``ΔkL/2``
  (imported model, flagged; not HHG-derived).
* :func:`absorption_channel` — XUV absorption as a beam splitter on the
  Gaussian state: ``V → η V + (1−η)/2``, ``α → √η α``,
  ``r_eff = −½ ln(η e^{−2r} + 1 − η)``.
* :func:`covariance_spatial_propagator` — the Gaussian workhorse:
  ``dσ/dz = Aσ + σAᵀ + D`` with distributed parametric gain g(z), loss
  κ(z), and mismatch-driven angle rotation. Analytic fixed points:
  lossless ``σ_X = ½e^{−2gz}``; steady states ``σ_X = κ/(2(κ+2g))``
  (max squeezing ``r_max = ½ln(1+2g/κ)``) and ``σ_P = κ/(2(κ−2g))``
  for κ > 2g.
* :func:`two_mode_entanglement_after_loss` — TMSV logarithmic negativity
  under loss + thermal admixture: ``ν̃₋ = η e^{−2r}/2 + (1−η)(n_th+½)``,
  ``E_N = max(0, −log₂ 2ν̃₋)``; no sudden death for vacuum loss, sudden
  death threshold for n_th > 0.
* :func:`bsv_ensemble_propagation` — quantum-driver macroscopic HHG:
  the BSV intensity ensemble propagated per component with
  intensity-dependent ionization (survival + plasma dephasing), after
  Rivera-Dean et al., arXiv:2509.19608 (PREPRINT): strong-tail
  ionization suppresses the ensemble yield far below an equal-mean
  coherent driver in the high-intensity regime, while the tail HELPS at
  low intensity.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..states.core import GaussianState
from .phasematching import constant_yield, critical_ionization

# ---------------------------------------------------------------------------
# N-emitter scaling (dual provenance)
# ---------------------------------------------------------------------------

def n_emitter_scaling(
    alpha_1: complex,
    variance_1: float,
    g2_1: float,
    n_emitters: int,
    mode: str = "enhancement",
) -> dict:
    """Scale a single-emitter harmonic mode to N phase-matched emitters.

    The mode holds the coherent sum of the emitters' mean amplitudes,
    ``α_N = N α₁``, and an excess noise that grows by the factor ``f_N``
    of the chosen behaviour.

    Parameters
    ----------
    alpha_1 : complex
        Single-emitter coherent amplitude.
    variance_1 : float
        Single-emitter quadrature variance along the squeezed direction
        (vacuum = 1/2).
    g2_1 : float
        Single-emitter intensity correlation.
    n_emitters : int
        N.
    mode : {"enhancement", "dilution"}
        ``enhancement``: excess variance ∝ N, ``f_N = N`` (Lange et al.,
        Phys. Rev. A 113, 053115 (2026)) — absolute squeezing grows,
        floored at V ≥ 0.05·½ (the perturbative-validity guard; realistic
        per-mode squeezing ≪ 1 dB per the same paper).
        ``dilution``: excess variance intensive, ``f_N = 1`` (incoherent
        addition of quantum corrections: the mode keeps one emitter's noise).

    Returns
    -------
    dict
        ``alpha``, ``variance``, ``squeezing_db``, ``mode``;
        ``g2`` — the intensity correlation of the mode to leading order in
        its excess noise, ``g²(N) − 1 = (g²(1) − 1) f_N / N²``: the
        coherence law ``(g²(1) − 1)/N`` in ``"enhancement"`` (also the
        exact law of independent counts, module docstring) and
        ``(g²(1) − 1)/N²`` in ``"dilution"``;
        ``noise_over_mean`` — one emitter's noise photons over ``|α₁|²``,
        the small parameter of that order: the relative error of
        ``g2 − 1`` for a mode whose fields add is of its size;
        ``mean_n`` — ``|α_N|²`` plus the noise photons of the returned
        variance: ``V − ½`` (thermal) for ``V ≥ ½``, ``(1 − 2V)²/(8V)``
        (a minimum-uncertainty squeezed state, sinh² r) for ``V < ½``;
        ``relative_quantumness`` — |V − ½|/⟨n⟩, the intensive-vs-extensive
        diagnostic that vanishes as N grows in BOTH modes (the
        reconciliation).

    Raises
    ------
    ValueError
        For N > 1 emitters without a mean amplitude whose statistics are
        not Poissonian (``alpha_1 = 0``, ``g2_1 ≠ 1``): their fields add to
        a field of the same statistics, and no dilution law applies (for
        independent counts use :func:`ultrafastq.theory.hhg_field_coherence`
        or :func:`ultrafastq.theory.correlated_emitter_g2`).
    """
    if mode not in ("enhancement", "dilution"):
        raise ValueError("mode must be 'enhancement' or 'dilution'")
    N = int(n_emitters)
    if N > 1 and abs(complex(alpha_1)) == 0.0 and float(g2_1) != 1.0:
        raise ValueError("emitters without a mean amplitude add, in one mode, to a field of the same statistics (N thermal "
                         "emitters are thermal): the coherence law needs a mean field; for independent counts use "
                         "theory.hhg_field_coherence or theory.correlated_emitter_g2")

    def noise_photons(v):
        return v - 0.5 if v >= 0.5 else (1.0 - 2.0 * v) ** 2 / (8.0 * v)

    alpha_N = N * complex(alpha_1)
    dV1 = variance_1 - 0.5
    growth = N if mode == "enhancement" else 1
    dV = growth * dV1
    V = 0.5 + dV
    if V < 0.025:  # perturbative floor: cap at ~13 dB below vacuum
        V = 0.025
    g2_N = 1.0 + (g2_1 - 1.0) * growth / N**2
    mean_n = abs(alpha_N) ** 2 + noise_photons(V)
    a2 = abs(complex(alpha_1)) ** 2
    return {
        "alpha": alpha_N,
        "variance": float(V),
        "squeezing_db": float(-10.0 * np.log10(2.0 * V)),
        "g2": float(g2_N),
        "noise_over_mean": float(noise_photons(float(variance_1)) / a2) if a2 > 0 else float("inf"),
        "mean_n": float(mean_n),
        "relative_quantumness": float(abs(V - 0.5) / max(mean_n, 1e-300)),
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# Phase mismatch and absorption as quantum channels
# ---------------------------------------------------------------------------

def phase_mismatch_squeezing(r: float, delta_k_L: float) -> dict:
    """Squeezing under phase mismatch (OPA/waveguide-squeezing model).

    The parametric interaction is reduced by ``|sinc(ΔkL/2)|`` and the
    squeezing ellipse rotates by ``θ = ΔkL/2``. Imported from the
    parametric-squeezing literature (flagged: physically motivated model,
    not HHG-derived). Anchor: ΔkL → 0 recovers the full r at θ = 0.
    """
    x = delta_k_L / 2.0
    factor = abs(np.sinc(x / np.pi))  # numpy sinc(x) = sin(pi x)/(pi x)
    return {
        "r_effective": float(r * factor),
        "squeeze_angle": float(x),
        "reduction_factor": float(factor),
    }


def absorption_channel(state: GaussianState, transmissivity: float) -> GaussianState:
    """Beam-splitter absorption on a Gaussian state.

    ``cov → η cov + (1−η)/2 · I``, ``mean → √η mean`` — the Gaussian
    counterpart of the library's Bernoulli thinning; for input squeezed
    variance ½e^{−2r}: ``r_eff = −½ ln(η e^{−2r} + 1 − η)``.
    """
    eta = float(transmissivity)
    if not 0.0 <= eta <= 1.0:
        raise ValueError("transmissivity in [0, 1]")
    return GaussianState(
        mean=np.sqrt(eta) * state.mean,
        cov=eta * state.cov + (1.0 - eta) * 0.5 * np.eye(2),
    )


# ---------------------------------------------------------------------------
# Covariance spatial propagator (the Gaussian workhorse)
# ---------------------------------------------------------------------------

def covariance_spatial_propagator(
    z: np.ndarray,
    gain_fn: Callable[[float], float],
    kappa_fn: Callable[[float], float],
    delta_k_fn: Optional[Callable[[float], float]] = None,
    initial: Optional[GaussianState] = None,
) -> dict:
    """Propagate a single-mode Gaussian state through gain + loss + mismatch.

    Spatial Langevin covariance evolution ``dσ/dz = Aσ + σAᵀ + D`` with
    ``A = R(θ) diag(−g, +g) R(θ)ᵀ − (κ/2) I`` (X squeezed at θ = 0),
    ``D = (κ/2) I`` (vacuum influx), ``dθ/dz = Δk(z)/2``; the mean vector
    follows ``dμ/dz = A μ``.  Covariance, mean and angle are integrated
    together by one fourth-order Runge–Kutta step per interval of ``z``,
    with ``g``, ``κ`` and ``Δk`` evaluated at the stage positions, so that
    a mismatch that varies along the medium keeps the fourth order.

    Analytic anchors: κ = 0 → σ_X = ½e^{−2gz}; g = 0 → σ → ½I from any
    input; steady states σ_X = κ/(2(κ+2g)) and σ_P = κ/(2(κ−2g)) for
    κ > 2g.

    Returns
    -------
    dict
        ``"state"`` — final GaussianState; ``"var_min"``, ``"var_max"``,
        ``"squeezing_db"`` histories along z.
    """
    z = np.asarray(z, dtype=float)
    st = initial if initial is not None else GaussianState.vacuum()
    sigma = st.cov.copy()
    mu = st.mean.copy()
    theta = 0.0

    def drift(zz, th):
        g = gain_fn(zz)
        k = kappa_fn(zz)
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        A = R @ np.diag([-g, g]) @ R.T - 0.5 * k * np.eye(2)
        D = 0.5 * k * np.eye(2)
        return A, D

    var_min, var_max = [], []
    for i in range(len(z) - 1):
        dz = z[i + 1] - z[i]

        def rhs(sig, m, zz, th):
            A, D = drift(zz, th)
            return A @ sig + sig @ A.T + D, A @ m

        # the angle's own stages: dθ/dz = Δk(z)/2 at the start, the middle and the end of the step
        if delta_k_fn is not None:
            t1, t2, t4 = (delta_k_fn(z[i]) / 2.0, delta_k_fn(z[i] + 0.5 * dz) / 2.0, delta_k_fn(z[i + 1]) / 2.0)
        else:
            t1 = t2 = t4 = 0.0
        k1s, k1m = rhs(sigma, mu, z[i], theta)
        k2s, k2m = rhs(sigma + 0.5 * dz * k1s, mu + 0.5 * dz * k1m,
                       z[i] + 0.5 * dz, theta + 0.5 * dz * t1)
        k3s, k3m = rhs(sigma + 0.5 * dz * k2s, mu + 0.5 * dz * k2m,
                       z[i] + 0.5 * dz, theta + 0.5 * dz * t2)
        k4s, k4m = rhs(sigma + dz * k3s, mu + dz * k3m, z[i + 1],
                       theta + dz * t2)
        sigma = sigma + (dz / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s)
        mu = mu + (dz / 6.0) * (k1m + 2 * k2m + 2 * k3m + k4m)
        theta += (dz / 6.0) * (t1 + 4.0 * t2 + t4)
        ev = np.linalg.eigvalsh(sigma)
        var_min.append(ev[0])
        var_max.append(ev[1])

    var_min = np.array(var_min)
    return {
        "state": GaussianState(mean=mu, cov=sigma),
        "var_min": var_min,
        "var_max": np.array(var_max),
        "squeezing_db": -10.0 * np.log10(2.0 * var_min),
        "z": z[1:],
    }


# ---------------------------------------------------------------------------
# Two-mode entanglement under propagation loss
# ---------------------------------------------------------------------------

def two_mode_entanglement_after_loss(
    r: float, transmissivity: float, n_thermal: float = 0.0
) -> dict:
    """Logarithmic negativity of a TMSV after symmetric loss + thermal noise.

    ``ν̃₋ = η e^{−2r}/2 + (1−η)(n_th + ½)``;
    ``E_N = max(0, −log₂(2 ν̃₋))``.

    Anchors: lossless → E_N = 2r/ln 2; vacuum loss (n_th = 0) never
    kills entanglement for r > 0; thermal admixture gives sudden death
    at ``η e^{−2r} + (1−η)(2n_th+1) ≥ 1``.
    """
    eta = float(transmissivity)
    nu = eta * np.exp(-2.0 * r) / 2.0 + (1.0 - eta) * (n_thermal + 0.5)
    E_N = max(0.0, -np.log2(2.0 * nu))
    return {
        "log_negativity": float(E_N),
        "nu_tilde": float(nu),
        "entangled": bool(E_N > 0.0),
    }


# ---------------------------------------------------------------------------
# BSV (quantum-driver) ensemble propagation
# ---------------------------------------------------------------------------

def bsv_ensemble_propagation(
    driver: str,
    mean_intensity_wcm2: float,
    gas: str = "Ar",
    pressure_bar: float = 0.03,
    medium_length: float = 1e-3,
    q: int = 15,
    nonlinear_order: float = 4.6,
    ionization_scale_wcm2: float = 1.6e14,
    ionization_sharpness: float = 6.0,
    n_modes: int = 1,
    n_points: int = 1500,
) -> dict:
    """Macroscopic harmonic yield for a quantum driver's intensity ensemble.

    Each intensity component I of the driver distribution P(I)
    (a) ionizes with a steep saturation law
    ``η(I) = 1 − exp[−(I/I_s)^m]`` (compact stand-in for the pulse-
    integrated ADK exponent; I_s, m tunable), (b) survives with neutral
    fraction (1−η)², and (c) phase-matches with its own plasma-shifted
    Δk through :func:`constant_yield` — so the BSV tail, which boosts
    single-emitter yield through I^p, is *punished* macroscopically by
    ionization loss and plasma dephasing (the arXiv:2509.19608 physics).

    Returns
    -------
    dict
        ``"yield_quantum"``, ``"yield_coherent"`` (equal mean intensity),
        ``"suppression"`` = coherent/quantum (>1 in the high-intensity
        regime, <1 at low intensity where the tail helps),
        ``"optimal_intensity"`` — the per-component maximum of the
        integrand (below the mean in the ionization-dominated regime).
    """
    from ..states.core import intensity_distribution
    from .phasematching import RHO_ATM, absorption_length, delta_k_budget, xuv_cross_section

    eta_c = critical_ionization(gas)
    rho = pressure_bar * RHO_ATM
    sigma = xuv_cross_section(gas, q * 1.55)
    l_abs = absorption_length(rho, sigma)

    def eta_of(I):
        return 1.0 - np.exp(-((I / ionization_scale_wcm2)
                              ** ionization_sharpness))

    def yield_of(I):
        I = np.atleast_1d(I)
        out = np.zeros_like(I)
        for j, Ij in enumerate(I):
            eta = min(eta_of(Ij), 0.999)
            budget = delta_k_budget(q, gas=gas, pressure_bar=pressure_bar,
                                    ionization_fraction=eta)
            F = constant_yield(medium_length, l_abs,
                               budget["coherence_length"])
            out[j] = (Ij ** nonlinear_order) * (1.0 - eta) ** 2 * F
        return out

    y_coh = float(yield_of(np.array([mean_intensity_wcm2]))[0])
    if driver == "coherent":
        return {"yield_quantum": y_coh, "yield_coherent": y_coh,
                "suppression": 1.0,
                "optimal_intensity": mean_intensity_wcm2,
                "eta_critical": eta_c}

    I_grid, P = intensity_distribution(driver, mean_intensity_wcm2,
                                       n_modes=n_modes, n_points=n_points,
                                       i_max_factor=25.0)
    Y = yield_of(I_grid)
    y_q = float(np.trapezoid(P * Y, I_grid))
    i_opt = float(I_grid[int(np.argmax(P * Y))])
    return {
        "yield_quantum": y_q,
        "yield_coherent": y_coh,
        "suppression": float(y_coh / y_q) if y_q > 0 else np.inf,
        "optimal_intensity": i_opt,
        "eta_critical": eta_c,
    }
