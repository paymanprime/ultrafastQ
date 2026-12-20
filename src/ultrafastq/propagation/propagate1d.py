# SPDX-License-Identifier: MIT
"""1D propagation models for macroscopic HHG.

* :func:`thin_slab_propagator` — the coherent phase-summation model,
  ``E_q(L) = ∫₀ᴸ d_q(z) e^{iφ(z)} e^{−∫_z^L κ/2} dz`` with
  ``φ(z) = ∫Δk dz'``, a trapezoid sum over the slabs (second order in
  the slab thickness)
  — natively handles z-dependent mismatch, source, and absorption;
  converges to the Constant closed form for a homogeneous medium (the
  regression anchor).
* :func:`gaussian_beam_profile` — the on-axis 3D→1D reduction:
  ``I(z) = I₀/(1+(z/z_R)²)``, Gouy phase, intensity gradient, and the
  plateau amplitude power law ``|d_q| ∝ I^{p/2}`` (default p = 4.6).
* :func:`ionization_fraction_adk` — end-of-pulse ionization from the
  library's ADK rate, feeding transient plasma dispersion.
* :func:`apply_macroscopic_response` — the composability bridge: takes
  any single-emitter spectrum from the library (SFA, SBE, Hubbard,
  ``run_experiment`` outputs) and multiplies each harmonic by its
  Constant yield factor, returning the macroscopic spectrum plus the
  per-harmonic length report.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .phasematching import (
    RHO_ATM,
    absorption_length,
    constant_yield,
    delta_k_budget,
    xuv_cross_section,
)


def thin_slab_propagator(
    z: np.ndarray,
    source_fn: Callable[[np.ndarray], np.ndarray],
    delta_k_fn: Callable[[np.ndarray], np.ndarray],
    kappa_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> dict:
    """Coherent thin-slab summation of the harmonic field.

    Parameters
    ----------
    z : numpy.ndarray
        Slab positions [m], uniform grid over [0, L]. Resolution rule:
        several slabs per coherence length AND per absorption length.
    source_fn : callable
        Complex single-slab source amplitude d_q(z) (per unit length).
    delta_k_fn : callable
        Local mismatch Δk(z) [1/m].
    kappa_fn : callable, optional
        Local intensity absorption coefficient κ(z) = ρσ_q [1/m]
        (field decays at κ/2); None → lossless.

    Returns
    -------
    dict
        ``"field"`` — complex E_q(L); ``"intensity"`` — |E_q|²;
        ``"buildup"`` — the exit intensity accumulated slab by slab:
        |∫_0^z d_q(z') e^{iφ(z')} e^{−∫_{z'}^{L} κ/2} dz'|², the
        emission of the slabs up to z, each absorbed over the rest of the
        medium to L. It ends at ``"intensity"``. It is not the field at z:
        in an absorbing, phase-matched medium it rises mostly near the exit,
        where the slabs are absorbed least, instead of saturating.
        ``"field_at_z"`` — complex E_q(z) at the end of a medium that ends at
        z, ∫_0^z d_q(z') e^{iφ(z')} e^{−∫_{z'}^{z} κ/2} dz'. With
        absorption it saturates at the absorption-limited level. Without
        absorption |field_at_z|² equals ``"buildup"`` (added).

    Notes
    -----
    The z integrals are trapezoid sums on the grid (half weights at both
    ends of each range; the grid may be non-uniform), second order in the
    slab thickness: for a homogeneous medium the exit intensity meets the
    Constant closed form (:func:`~ultrafastq.propagation.phasematching.constant_yield`)
    to O(Δz²), and at every length, ``field_at_z[0] = 0`` included.
    """
    z = np.asarray(z, dtype=float)
    hz = np.diff(z)
    d = np.asarray(source_fn(z), dtype=complex)
    dk = np.asarray(delta_k_fn(z), dtype=float)
    kappa = (np.asarray(kappa_fn(z), dtype=float)
             if kappa_fn is not None else np.zeros_like(z))

    def cumtrapz(f: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0 * f[0]], np.cumsum(0.5 * (f[1:] + f[:-1]) * hz)])

    phase = cumtrapz(dk)
    # absorption of light generated at z_j over the remaining path
    kap_int = cumtrapz(kappa)
    atten = np.exp(-(kap_int[-1] - kap_int) / 2.0)

    src = d * np.exp(1j * phase)                           # the slab source per unit length
    field_cum = cumtrapz(src * atten)                      # exit field of the slabs in [0, z_k]
    # the field at the end of a medium that ends at z_k: each slab absorbed to z_k only
    half = kap_int / 2.0
    if np.max(np.abs(half)) < 600.0:                       # e^{±κ/2 integral} stays finite
        field_z = np.exp(-half) * cumtrapz(src * np.exp(half))
    else:                                                  # a very thick absorber: the same trapezoid sum as a recurrence
        decay = np.exp(-np.diff(half))
        field_z = np.empty_like(src)
        acc = 0j
        for k in range(src.size):
            if k:
                acc = acc * decay[k - 1] + 0.5 * hz[k - 1] * (src[k - 1] * decay[k - 1] + src[k])
            field_z[k] = acc
    return {
        "field": complex(field_cum[-1]),
        "intensity": float(np.abs(field_cum[-1]) ** 2),
        "buildup": np.abs(field_cum) ** 2,
        "field_at_z": field_z,
    }


def gaussian_beam_profile(
    z: np.ndarray, w0_um: float, wavelength_nm: float = 800.0,
    peak_intensity: float = 1.0, nonlinear_order: float = 4.6,
) -> dict:
    """On-axis Gaussian-beam quantities for the 3D→1D reduction.

    Returns I(z), the Gouy phase ζ(z) = arctan(z/z_R), the on-axis
    intensity gradient dI/dz, and the plateau source amplitude
    ``|d_q|(z) ∝ I(z)^{p/2}`` with effective nonlinear order p
    (|d_q|² ∝ I^p, p ≈ 4–5 for plateau harmonics; default 4.6).
    """
    lam = wavelength_nm * 1e-9
    z_r = np.pi * (w0_um * 1e-6) ** 2 / lam
    u = z / z_r
    I = peak_intensity / (1.0 + u**2)
    dI_dz = -peak_intensity * 2.0 * u / (z_r * (1.0 + u**2) ** 2)
    return {
        "z_rayleigh": float(z_r),
        "intensity": I,
        "gouy_phase": np.arctan(u),
        "dI_dz": dI_dz,
        "source_amplitude": I ** (nonlinear_order / 2.0),
    }


def ionization_fraction_adk(
    E0_au: float, omega_au: float, Ip_au: float = 0.5,
    n_cycles: float = 8.0, n_t: int = 2000,
) -> float:
    """End-of-pulse ionization fraction from the library ADK rate.

    ``η = 1 − exp(−∫Γ[E(t)] dt)`` for a sin² envelope — the input to
    transient plasma dispersion (Δk_fe becomes time/position dependent
    through η(I(z))).
    """
    from ..theory.frameworks import adk_rate

    T = 2.0 * np.pi / omega_au
    t = np.linspace(0.0, n_cycles * T, n_t)
    E = np.abs(E0_au * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega_au * t))
    gamma = adk_rate(E, Ip_au)
    return float(1.0 - np.exp(-np.trapezoid(gamma, t)))


def apply_macroscopic_response(
    harmonics: np.ndarray,
    spectrum: np.ndarray,
    gas: str = "Ar",
    pressure_bar: float = 0.03,
    medium_length: float = 1e-3,
    ionization_fraction: float = 0.0,
    photon_ev_per_order: Optional[float] = None,
    normalize_to_single_atom: bool = True,
    **budget_kwargs,
) -> dict:
    """Chain any library single-emitter spectrum through phase matching.

    Multiplies each harmonic order by its Constant-formula macroscopic
    factor ``ρ² F_q(L; L_abs(q), L_coh(q))`` — the composability bridge
    from ``run_experiment`` / ``sfa_dipole_spectrum`` / ``sbe_spectrum``
    outputs to what a detector behind the medium sees.  The absorption
    cross-section of order q is taken at ``q × photon_ev_per_order``, by
    default hc/λ of the budget's ``wavelength_nm`` (800 nm: 1.5498 eV), as
    :func:`~ultrafastq.propagation.phasematching.phase_matching_report`
    takes it.

    Returns
    -------
    dict
        ``"spectrum"`` — macroscopic spectrum on the same grid;
        ``"yield_factors"``, ``"coherence_lengths"``,
        ``"absorption_lengths"`` per harmonic; ``"harmonics"``.
    """
    h = np.asarray(harmonics, dtype=float)
    s = np.asarray(spectrum, dtype=float)
    if photon_ev_per_order is None:
        from .phasematching import HC_EV_NM
        photon_ev_per_order = HC_EV_NM / float(budget_kwargs.get("wavelength_nm", 800.0))
    rho = pressure_bar * RHO_ATM
    F = np.zeros_like(h)
    l_cohs = np.zeros_like(h)
    l_abss = np.zeros_like(h)
    for i, q in enumerate(h):
        if q < 1:
            continue
        sigma = xuv_cross_section(gas, max(q, 1.0) * photon_ev_per_order)
        l_abs = absorption_length(rho, sigma)
        budget = delta_k_budget(max(int(round(q)), 1), gas=gas,
                                pressure_bar=pressure_bar,
                                ionization_fraction=ionization_fraction,
                                **budget_kwargs)
        l_coh = budget["coherence_length"]
        F[i] = constant_yield(medium_length, l_abs, l_coh)
        l_cohs[i], l_abss[i] = l_coh, l_abs
    scale = rho**2 * F
    if normalize_to_single_atom and scale.max() > 0:
        scale = scale / scale.max()
    return {
        "harmonics": h,
        "spectrum": s * scale,
        "yield_factors": F,
        "coherence_lengths": l_cohs,
        "absorption_lengths": l_abss,
    }
