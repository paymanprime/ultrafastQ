# SPDX-License-Identifier: MIT
"""The Coulomb-corrected SFA of hydrogen-like s states.

The Lewenstein model of :func:`ultrafastq.semiclassical.sfa.sfa_dipole_response` treats the continuum as plane waves:
no Coulomb attraction in ionization, propagation or recombination.  Against the 3D spectra of hydrogen (Qprop, stored in
``docs/data/tdse3d``) its plateau peaks are 4-8 dB rms off, chiefly because the plane-wave recombination dipole vanishes
at threshold and falls too slowly above it.  Two corrections that rest on exact results are made here:

**Recombination** (the quantitative-rescattering factorization of Morishita, Le, Chen and Lin, Phys. Rev. Lett. 100,
013903 (2008), and Le et al., Phys. Rev. A 80, 013401 (2009)): the harmonic spectrum is the returning wave packet times
the photo-recombination cross-section, and the SFA's wave packet is accurate where its plane-wave cross-section is not.
The SFA's amplitude is multiplied by sqrt(R(omega)), R = sigma_exact / sigma_PW the ratio of the exact photoionization
cross-section of the 1s state of charge Z (Stobbe's closed form) to the plane-wave (Born, length form) one, at the
photoelectron momentum k = sqrt(2 (omega - I_p)); with x = k / Z,

    sigma_exact = (2^9 pi^2 alpha / 3 Z^2) (1 + x^2)^-4 exp(-(4/x) arctan x) / (1 - exp(-2 pi / x)),
    sigma_PW    = (2^10 pi alpha / 3 Z^2) x^3 / (1 + x^2)^5,
    R(x)        = (pi / 2) (1 + x^2) exp(-(4/x) arctan x) / [x^3 (1 - exp(-2 pi / x))],

which diverges at threshold (the plane-wave dipole vanishes there, the Coulomb wave does not) and tends to 1/4 (the
length-form Born limit is four times the exact one; the velocity form is exact there).  The ratio depends on the
harmonic alone, so it is the same for every shot of an ensemble; its phase (the Coulomb phase of the p wave), common to
every shot, is not applied.  Below threshold (omega < I_p) the harmonics come from bound-bound dynamics that no
continuum correction describes; they are left as the SFA gives them.

**Ionization:** the Coulomb factor of the tunnelling amplitude (Perelomov, Popov and Terent'ev), (2 kappa^3 / F)^(Z /
kappa), kappa = sqrt(2 I_p), at the field amplitude F of the half-cycle (the envelope |E + i H[E]| of the field, so that
the factor stays finite at the zeros of the carrier), multiplies the birth term of the Lewenstein integral.  For
hydrogen it changes only the relative weight of the half-cycles.

**Propagation** is left without Coulomb phase: the eikonal phase Z int dtau / |x(tau)| along the Coulomb-free saddle
trajectories was tried (``docs/coulomb_sfa.py``) and worsens the agreement with 3D while depending on the
regularization of its end points (4-9 dB); Coulomb-distorted orbits (the CQSFA) are not in the library.

:func:`peak_height_rms` is the comparison measure: the rms over the odd plateau harmonics of the dB difference of the
peak heights (the maximum within +-0.5 orders), after removing the mean difference (the SFA's absolute level is not a
prediction).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["photoionization_cross_sections", "recombination_correction", "coulomb_ionization_factor",
           "coulomb_corrected_response", "peak_height_rms", "FINE_STRUCTURE"]

FINE_STRUCTURE = 7.2973525693e-3


def photoionization_cross_sections(k, Z: float = 1.0) -> dict:
    """The photoionization cross-sections (atomic units, a_0^2) of the 1s state of charge Z at photoelectron momenta
    ``k``: ``exact`` (Stobbe), ``plane_wave_length`` and ``plane_wave_velocity`` (Born), and ``ratio`` = exact over the
    length form (the factor R of the module docstring)."""
    k = np.asarray(k, float)
    x = k / float(Z)
    a = FINE_STRUCTURE
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        coul = np.exp(-(4.0 / x) * np.arctan(x)) / (-np.expm1(-2.0 * np.pi / x))
        exact = (2**9 * np.pi**2 * a / (3.0 * Z**2)) * (1.0 + x**2) ** -4 * coul
        pw_len = (2**10 * np.pi * a / (3.0 * Z**2)) * x**3 / (1.0 + x**2) ** 5
        ratio = (np.pi / 2.0) * (1.0 + x**2) * coul / x**3
    return {"k": k, "exact": exact, "plane_wave_length": pw_len, "plane_wave_velocity": pw_len / 4.0, "ratio": ratio}


def recombination_correction(harmonics, omega: float, Ip: float = 0.5, Z: float = 1.0) -> np.ndarray:
    """R(omega) at the harmonic orders ``harmonics`` of the driver frequency ``omega``: exact over plane-wave
    recombination of the 1s state; NaN at and below threshold (omega q <= I_p)."""
    _check_hydrogenic(Ip, Z)
    q = np.asarray(harmonics, float)
    e = q * float(omega) - float(Ip)
    out = np.full(q.shape, np.nan)
    ok = e > 0
    out[ok] = photoionization_cross_sections(np.sqrt(2.0 * e[ok]), Z)["ratio"]
    return out


def _check_hydrogenic(Ip: float, Z: float) -> None:
    if abs(float(Ip) - 0.5 * float(Z) ** 2) > 1e-6 * max(1.0, float(Ip)):
        raise ValueError(f"the exact recombination is that of a hydrogen-like 1s state, I_p = Z^2/2 (here I_p = {Ip}, Z = {Z}); "
                         "another atom needs the exact photorecombination dipole of its own potential")


def coulomb_ionization_factor(t: np.ndarray, E: np.ndarray, Ip: float = 0.5, Z: float = 1.0, floor: float = 1e-3) -> np.ndarray:
    """(2 kappa^3 / F(t))^(Z / kappa) with F the envelope of the field (the modulus of its analytic signal), floored at
    ``floor`` times its maximum."""
    from scipy.signal import hilbert
    kappa = np.sqrt(2.0 * float(Ip))
    F = np.abs(hilbert(np.asarray(E, float)))
    F = np.maximum(F, float(floor) * float(np.max(F)) if np.max(F) > 0 else 1.0)
    return (2.0 * kappa**3 / F) ** (float(Z) / kappa)


def coulomb_corrected_response(E0: float, omega: float, Ip: float = 0.5, *, Z: float = 1.0, ionization: bool = True,
                               recombination: bool = True, n_cycles: float = 8.0, pts_per_cycle: int = 220,
                               envelope: str = "sin2", field_fn=None, depletion: bool = False, rate_model: str = "adk",
                               cep: float = 0.0, excursion_max: Optional[float] = None, excursion_taper: Optional[float] = None,
                               harmonic_max: Optional[float] = None, kernel_backend: str = "auto") -> dict:
    """The Coulomb-corrected Lewenstein response of a hydrogen-like 1s state (module docstring): the SFA of
    :func:`~ultrafastq.semiclassical.sfa.sfa_dipole_response` (same arguments) with the Coulomb factor on its birth term
    (``ionization``) and the exact recombination (``recombination``).  Returns the SFA's record with ``spectrum`` and
    ``amplitude`` corrected, ``spectrum_plane_wave`` (the spectrum before the recombination correction),
    ``recombination_factor`` (R, one below threshold) and ``ionization_factor``."""
    from .sfa import _dipole_kernel, _sfa_finish, _sfa_setup
    _check_hydrogenic(Ip, Z)
    st = _sfa_setup(E0, omega, Ip, n_cycles, pts_per_cycle, envelope, field_fn, depletion, rate_model, cep, excursion_max,
                    excursion_taper)
    C = coulomb_ionization_factor(st["t"], st["E"], Ip, Z) if ionization else np.ones_like(st["t"])
    d_t = _dipole_kernel(st["t"], st["E"] * C, st["A"], st["intA"], st["intA2"], st["a_t"], Ip, backend=kernel_backend,
                         window=st["window"])
    out = _sfa_finish(st, d_t, omega, harmonic_max)
    R = recombination_correction(out["harmonics"], omega, Ip, Z) if recombination else np.ones_like(out["harmonics"])
    R = np.where(np.isfinite(R), R, 1.0)
    out["spectrum_plane_wave"] = out["spectrum"]
    out["amplitude"] = out["amplitude"] * np.sqrt(R)
    out["spectrum"] = np.abs(out["amplitude"]) ** 2
    out["recombination_factor"] = R
    out["ionization_factor"] = C
    out["model"] = {"Z": float(Z), "ionization": bool(ionization), "recombination": bool(recombination)}
    return out


def peak_height_rms(harmonics, spectrum, ref_harmonics, ref_spectrum, orders: Sequence[float]) -> dict:
    """The rms over ``orders`` of the dB difference of the peak heights (maximum within +-0.5 orders) of a spectrum and a
    reference, after removing the mean difference; with the differences per order."""
    def peaks(q, S):
        q, S = np.asarray(q, float), np.asarray(S, float)
        return np.array([float(np.max(S[(q > h - 0.5) & (q < h + 0.5)])) for h in orders])
    d = 10 * np.log10(peaks(harmonics, spectrum)) - 10 * np.log10(peaks(ref_harmonics, ref_spectrum))
    d = d - d.mean()
    return {"rms_db": float(np.sqrt(np.mean(d**2))), "differences_db": d, "orders": np.asarray(orders, float)}
