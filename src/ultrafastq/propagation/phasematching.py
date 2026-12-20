# SPDX-License-Identifier: MIT
"""Classical phase matching for macroscopic HHG.

The four-term wavevector mismatch for harmonic q,

``Δk_q = Δk_at + Δk_fe + Δk_foc + Δk_i``,

with neutral-gas dispersion (>0), free-electron/plasma dispersion (<0),
geometric Gouy-phase gradient (<0 at focus), and the intensity-dependent
dipole-phase gradient (trajectory- and position-dependent), plus the
derived quantities that control macroscopic buildup: the coherence length
``L_coh = π/|Δk|``, the absorption length ``L_abs = 1/(ρσ_q)``, the
critical ionization fraction above which phase matching is impossible,
and the Constant et al. absorption-limited yield formula.

Key formulas and benchmark numbers follow Constant et al., PRL 82, 1668
(1999); Weissenbilder et al. (arXiv:2202.08202); Nefedova et al.
(arXiv:1806.03974); gas dispersion from Börzsönyi et al., Appl. Opt. 47,
4856 (2008); XUV cross-sections after Henke/Marr–West tabulations
(coarse interpolation tables — flag: illustrative, not metrological).

Units: SI internally (meters, seconds); convenience inputs in nm, bar,
eV as documented per function. Densities are number densities in m⁻³;
``RHO_ATM`` = 2.5×10²⁵ m⁻³ is the ideal-gas density at 1 atm and 293.6 K
(1 bar and 289.7 K); at 1 bar and 273.15 K the density is 2.652×10²⁵ m⁻³.

Reference densities (a documented limit): ``GAS_DELTA_N_800`` holds n − 1 at 1 bar and 273.15 K and scales with the
pressure, while the free electrons and the absorption take ``pressure × RHO_ATM`` (289.7 K per bar), so the neutral term
is that of a gas 6 % denser than the one whose plasma and absorption it is weighed against: η_c(Ar, 800 nm) is 3.76 %
where densities at one temperature give 3.55 % (3.50 % from the Sellmeier formula itself). The commonly quoted 3.8 %
carries the same mixture (N_atm = 2.5×10²⁵ m⁻³ with n − 1 at one atmosphere, as in Nefedova et al.), and the stored
records and the papers' numbers use it; for one temperature, scale the neutral term by RHO_ATM/2.652×10²⁵ = 0.943.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# constants (SI)
R_E = 2.8179403262e-15        # classical electron radius [m]
C_LIGHT = 2.99792458e8        # [m/s]
RHO_ATM = 2.5e25              # ideal gas at 1 atm, 293.6 K (1 bar, 289.7 K) [m^-3]; at 1 bar, 273.15 K: 2.652e25
MB = 1e-22                    # 1 megabarn in m^2

# (n - 1) at 800 nm, 1 bar / 273 K  (Börzsönyi et al. 2008 Sellmeier)
GAS_DELTA_N_800 = {"He": 3.4e-5, "Ne": 6.7e-5, "Ar": 2.8e-4, "Kr": 4.3e-4,
                   "Xe": 6.9e-4}

# coarse XUV photoabsorption cross-section tables [photon eV -> Mb]
# (Henke/Marr-West-style; interpolated log-linearly; illustrative)
_XUV_SIGMA_MB = {
    "Ar": [(16, 30.0), (20, 32.0), (26, 33.0), (30, 30.0), (40, 9.0),
           (48, 0.7), (60, 1.0), (80, 1.5), (100, 1.2)],
    "Ne": [(22, 6.5), (33, 10.0), (40, 8.0), (60, 4.5), (90, 1.8),
           (120, 0.8), (150, 0.45)],
    "He": [(25, 5.0), (30, 3.5), (40, 2.0), (60, 0.8), (90, 0.3),
           (120, 0.15)],
    "Kr": [(15, 42.0), (20, 40.0), (30, 30.0), (40, 15.0), (60, 5.0),
           (90, 1.6), (120, 0.9)],
    "Xe": [(13, 60.0), (20, 55.0), (30, 35.0), (50, 12.0), (80, 4.0),
           (120, 2.0)],
}

# first ionization thresholds [eV] (NIST Atomic Spectra Database): the photoionization continuum, which the tables
# above hold, starts there
_FIRST_IONIZATION_EV = {"He": 24.587, "Ne": 21.565, "Ar": 15.760, "Kr": 14.000, "Xe": 12.130}


def xuv_cross_section(gas: str, photon_ev: float) -> float:
    """XUV photoabsorption cross-section [m²] by log-interp of the table.

    Coarse Henke/Marr–West-style tables; adequate for absorption-length
    and phase-matching estimates (e.g. Ar ≈ 30–33 Mb near 20–26 eV,
    Cooper minimum ~0.7 Mb near 48 eV).

    Range.  The tables hold the photoionization continuum: the cross-section is zero below the first ionization
    threshold of the gas (He 24.59, Ne 21.56, Ar 15.76, Kr 14.00, Xe 12.13 eV), where a harmonic is not absorbed (the
    discrete lines below the threshold are not in the tables).  Between the threshold and the first entry (He 25,
    Ne 22, Ar 16, Kr 15, Xe 13 eV) it is the first entry's value, and above the last entry (Ar 100, Ne 150, He, Kr
    and Xe 120 eV) the last entry's: the inner-shell edges beyond are not in the tables
    (:func:`~ultrafastq.propagation.xuv_optics.henke_cross_section` holds them).
    """
    if gas not in _XUV_SIGMA_MB:
        raise KeyError(f"no cross-section table for {gas!r}")
    if float(photon_ev) < _FIRST_IONIZATION_EV[gas]:
        return 0.0
    tab = np.array(_XUV_SIGMA_MB[gas], dtype=float)
    e, s = tab[:, 0], tab[:, 1]
    ev = float(np.clip(photon_ev, e[0], e[-1]))
    sigma_mb = np.exp(np.interp(np.log(ev), np.log(e), np.log(s)))
    return float(sigma_mb * MB)


def absorption_length(density: float, sigma_q: float) -> float:
    """``L_abs = 1/(ρ σ_q)`` [m]; infinite where the gas does not absorb (σ_q = 0).  Anchor: Ar σ=30 Mb, 1 bar →
    13.3 µm."""
    x = density * sigma_q
    return 1.0 / x if x > 0 else float("inf")


def coherence_length(delta_k: float) -> float:
    """``L_coh = π/|Δk|`` [m]; infinite at perfect phase matching."""
    return np.pi / abs(delta_k) if delta_k != 0 else np.inf


def _xuv_delta(q: int, gas: str, density: float, wavelength_nm: float) -> float:
    """delta = 1 - Re n(q omega0) of the Henke tables."""
    from .xuv_optics import xuv_index
    w_q = int(q) * 2.0 * np.pi * C_LIGHT / (wavelength_nm * 1e-9)
    return float(1.0 - np.real(xuv_index(w_q, gas, density)))


def critical_ionization(gas: str, wavelength_nm: float = 800.0, *, q: Optional[int] = None,
                        xuv_index: str = "none") -> float:
    """Critical ionization fraction: ``η_c = [1 + N r_e λ²/(2π Δn)]⁻¹``.

    Above η_c the (negative) plasma dispersion overwhelms the neutral dispersion at any pressure — phase matching
    becomes impossible. Anchors at 800 nm: Ar ≈ 3.8%, Ne ≈ 0.9%, He ≈ 0.5% (the commonly quoted values, whose densities
    mix 273 K and 290 K as the module docstring states: 3.55, 0.87 and 0.45 % at one temperature). With
    ``xuv_index="henke"`` Δn = n(ω0) − n(qω0) holds the XUV term δ(qω0) of the Henke tables for harmonic ``q`` (the
    default ``"none"`` takes n(qω0) = 1).
    """
    dn = GAS_DELTA_N_800[gas]
    if xuv_index == "henke":
        if q is None:
            raise ValueError("xuv_index='henke' needs the harmonic order q")
        dn = dn + _xuv_delta(int(q), gas, RHO_ATM, wavelength_nm)
    elif xuv_index != "none":
        raise ValueError("xuv_index must be 'none' or 'henke'")
    lam = wavelength_nm * 1e-9
    x = RHO_ATM * R_E * lam**2 / (2.0 * np.pi * dn)
    return float(1.0 / (1.0 + x))


def dipole_phase_coefficient(trajectory: str = "short",
                             q: Optional[int] = None) -> float:
    """Dipole-phase coefficient α_q [m²/W] (φ_dip ≈ −α_q I).

    Standard 800-nm values: short trajectories α_s ≈ 1–5×10⁻¹⁴ cm²/W
    (order-dependent), long α_l ≈ 18–25×10⁻¹⁴ cm²/W. Returns a
    representative value (short: 3×10⁻¹⁴, long: 22×10⁻¹⁴ cm²/W),
    convertible per-order by the caller; tunable per the survey caveat.
    """
    if trajectory == "short":
        val_cm2 = 3.0e-14
    elif trajectory == "long":
        val_cm2 = 22.0e-14
    else:
        raise ValueError("trajectory must be 'short' or 'long'")
    return val_cm2 * 1e-4  # cm² -> m²


def delta_k_budget(
    q: int,
    gas: str = "Ar",
    pressure_bar: float = 0.03,
    ionization_fraction: float = 0.0,
    wavelength_nm: float = 800.0,
    w0_um: Optional[float] = None,
    z_position: float = 0.0,
    dI_dz: float = 0.0,
    trajectory: str = "short",
    xuv_index: str = "none",
) -> dict:
    """Full wavevector-mismatch budget for harmonic q [1/m].

    Parameters
    ----------
    q : int
        Harmonic order.
    gas, pressure_bar : str, float
        Medium and pressure (density ρ = pressure × RHO_ATM).
    ionization_fraction : float
        η ∈ [0, 1); scales plasma (η) and neutral ((1−η)) terms.
    w0_um : float, optional
        Beam waist [µm]; None disables the geometric (Gouy) term.
    z_position : float
        Position along the beam relative to focus [m] for the Gouy
        gradient −q z_R/(z_R² + z²).
    dI_dz : float
        On-axis intensity gradient [W/m²/m] feeding the dipole-phase term
        Δk_i = −α_q dI/dz (zero exactly at focus).
    xuv_index : str
        ``"none"`` (default; n(qω0) = 1) or ``"henke"``:
        the neutral term q k1 (1−η) [Δn_IR + δ(qω0)] with δ = 1 − Re n of
        the Henke tables (:mod:`.xuv_optics`; q ħω0 ≥ 29.3 eV), booked
        also as ``"xuv"``.

    Returns
    -------
    dict
        ``"neutral"`` (>0), ``"plasma"`` (≤0), ``"gouy"`` (≤0),
        ``"dipole"``, ``"total"`` [1/m], plus ``"coherence_length"``.
    """
    lam = wavelength_nm * 1e-9
    k1 = 2.0 * np.pi / lam
    rho = pressure_bar * RHO_ATM
    eta = ionization_fraction
    dn = GAS_DELTA_N_800[gas] * (rho / RHO_ATM)

    dk_xuv = 0.0
    if xuv_index == "henke":
        dk_xuv = q * k1 * _xuv_delta(q, gas, rho, wavelength_nm) * (1.0 - eta)
    elif xuv_index != "none":
        raise ValueError("xuv_index must be 'none' or 'henke'")
    dk_neutral = q * k1 * dn * (1.0 - eta) + dk_xuv
    # plasma: Δk_fe = −(q − 1/q) · r_e λ n_e  (from ω_p²/2cω per mode)
    n_e = eta * rho
    dk_plasma = -(q - 1.0 / q) * R_E * lam * n_e

    dk_gouy = 0.0
    if w0_um is not None:
        z_r = np.pi * (w0_um * 1e-6) ** 2 / lam
        dk_gouy = -q * z_r / (z_r**2 + z_position**2)

    alpha_q = dipole_phase_coefficient(trajectory)
    dk_dipole = -alpha_q * dI_dz

    total = dk_neutral + dk_plasma + dk_gouy + dk_dipole
    return {
        "neutral": float(dk_neutral),
        "xuv": float(dk_xuv),
        "plasma": float(dk_plasma),
        "gouy": float(dk_gouy),
        "dipole": float(dk_dipole),
        "total": float(total),
        "coherence_length": coherence_length(total),
    }


def constant_yield(L: float, L_abs: float, L_coh: float = np.inf) -> float:
    """Constant et al. (PRL 82, 1668 (1999)) absorption-limited yield.

    With Δk = π/L_coh::

        F(L) = [1 + e^{−L/L_abs} − 2 cos(πL/L_coh) e^{−L/2L_abs}] / (Δk² + 1/(4 L_abs²))

    Analytic limits (regression anchors):

    * Δk → 0:  ``F = 4 L_abs² (1 − e^{−L/2L_abs})²`` → saturates at
      ``4 L_abs²`` for L ≫ L_abs (yield becomes density-independent).
    * L_abs → ∞:  ``F = L² sinc²(ΔkL/2)`` (Maker fringes).
    """
    dk = np.pi / L_coh if np.isfinite(L_coh) else 0.0
    x = L / L_abs if np.isfinite(L_abs) else 0.0
    if np.isfinite(L_abs):
        num = 1.0 + np.exp(-x) - 2.0 * np.cos(dk * L) * np.exp(-x / 2.0)
        den = dk**2 + 1.0 / (4.0 * L_abs**2)
        return float(num / den)
    # lossless limit
    if dk == 0.0:
        return float(L**2)
    return float(4.0 * np.sin(dk * L / 2.0) ** 2 / dk**2)


HC_EV_NM = 1239.84198                 # h c [eV nm]: the photon energy of a wavelength in nm is HC_EV_NM / lambda


def phase_matching_report(
    q: int, gas: str, pressure_bar: float, ionization_fraction: float,
    medium_length: float, photon_ev_per_order: Optional[float] = None,
    **budget_kwargs,
) -> dict:
    """One-call phase-matching health check for harmonic q.

    Returns the Δk budget (:func:`delta_k_budget`; ``budget_kwargs`` such as ``wavelength_nm``, ``w0_um`` or
    ``xuv_index`` pass to it), L_coh, L_abs, the Constant yield factor, the two Constant-1999 design criteria ``L_med >
    3 L_abs`` and ``L_coh > 5 L_abs`` as booleans, and the critical ionization fraction, all for one driver: the
    absorption cross-section is taken at the harmonic's photon energy ``q × photon_ev_per_order`` with
    ``photon_ev_per_order = hc/λ`` of the budget's ``wavelength_nm`` (default 800 nm, 1.5498 eV) unless it is given, and
    ``eta_critical`` at that wavelength (and with the budget's ``xuv_index``). A harmonic below the first ionization
    threshold of the gas is not absorbed (:func:`xuv_cross_section`): its ``L_abs`` is infinite, its yield factor the
    lossless ``L² sinc²(ΔkL/2)``, and neither criterion, both multiples of ``L_abs``, is met.
    """
    budget = delta_k_budget(q, gas=gas, pressure_bar=pressure_bar,
                            ionization_fraction=ionization_fraction,
                            **budget_kwargs)
    wavelength_nm = float(budget_kwargs.get("wavelength_nm", 800.0))
    if photon_ev_per_order is None:
        photon_ev_per_order = HC_EV_NM / wavelength_nm
    rho = pressure_bar * RHO_ATM
    sigma = xuv_cross_section(gas, q * photon_ev_per_order)
    l_abs = absorption_length(rho, sigma)
    l_coh = budget["coherence_length"]
    xuv = budget_kwargs.get("xuv_index", "none")
    return {
        "budget": budget,
        "L_abs": l_abs,
        "L_coh": l_coh,
        "yield_factor": constant_yield(medium_length, l_abs, l_coh),
        "criterion_length": bool(medium_length > 3.0 * l_abs),
        "criterion_coherence": bool(l_coh > 5.0 * l_abs),
        "eta_critical": critical_ionization(gas, wavelength_nm, q=int(q) if xuv == "henke" else None, xuv_index=xuv),
        "photon_ev": float(q * photon_ev_per_order),
    }
