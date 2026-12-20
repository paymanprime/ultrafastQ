# SPDX-License-Identifier: MIT
"""Plasma as an interaction medium: relativistic HHG spectra and quantum
parametric/QED processes.

This module implements two layers, following four recent studies plus the
standard relativistic plasma-HHG literature:

**Classical spectrum layer** — :class:`PlasmaMirror` (a
:class:`~ultrafastq.media.targets.Medium`): power-law relativistic
harmonic spectra from laser–plasma surfaces, with regime selection via the
similarity parameter ``a0/N``:

* ROM/BGP: ``I(n) ∝ n^{−8/3}`` with cutoff ``n_c = √(8 α_t) γ_max³``
  (Baeva, Gordienko & Pukhov, PRE 74, 046404 (2006)),
* CSE: Airy-type synchrotron spectrum ``I(ω) ∝ ω^{−4/3} Ai′[(ω/ω_γ)^{2/3}]²``
  (an der Brügge & Pukhov, Phys. Plasmas 17, 033110 (2010)),
* CWE: hard cutoff at the maximum plasma frequency,
  ``n_c = √(n_max/n_crit)`` (Quéré et al., PRL 96, 125004 (2006)),
* variable exponent ``p ≈ 2 ln(N/a0) + C`` interpolation
  (Edwards & Mikhailova, Sci. Rep. 10, 5154 (2020)).

**Quantum layer** — parametric and QED processes in plasma:

* :class:`PlasmaFWM` — relativistic four-wave mixing producing entangled
  photon pairs / two-mode squeezing (Qu & Fisch, PRE 110, 065211 (2024)),
* :class:`PlasmaSRSqueezer` — stimulated-Raman-mediated ultra-strong
  two-mode squeezing with thermal-noise tolerance (Qu & Fisch,
  arXiv:2507.12288 (2025); **preprint**),
* :func:`nlc_squeezing_factor` — control of nonlinear Compton scattering by
  a squeezed vacuum (Di Piazza & Qu, PRL 136, 085001 (2026)),
* :func:`two_photon_synchrotron_rate` — correlated photon-pair emission
  from laser-driven plasma electrons (Dewan, Zheltikov & Mikhailova,
  Phys. Rev. Research (2026), doi:10.1103/ycbs-ksxh; arXiv:2604.20672).

Caveats: the SRS-squeezing model derives from a preprint, and both quantum
models use idealized closed-form limits (zero slippage, order-of-magnitude
QED rates); classical exponents are regime-dependent.  Validity
thresholds from the papers are enforced with warnings/errors where they
matter.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import airy

FINE_STRUCTURE = 1.0 / 137.035999084


# ---------------------------------------------------------------------------
# Classical layer: relativistic plasma-mirror harmonic spectra
# ---------------------------------------------------------------------------

def gamma_max_surface(a0: float) -> float:
    """Peak Lorentz factor of the oscillating plasma surface, ``√(1+a0²)``.

    The standard relativistic-mirror estimate used in cutoff laws.
    """
    return float(np.sqrt(1.0 + a0**2))


def rom_cutoff_order(a0: float, alpha_t: float = 1.0) -> float:
    """BGP γ³ cutoff of the relativistic oscillating mirror.

    ``n_c = √(8 α_t) γ_max³`` — parametrically beyond the 4γ² oscillating-
    mirror estimate (Baeva-Gordienko-Pukhov 2006).  ``α_t`` is the O(1)
    trajectory coefficient.
    """
    return float(np.sqrt(8.0 * alpha_t) * gamma_max_surface(a0) ** 3)


def cwe_cutoff_order(density_ratio: float) -> float:
    """Coherent-wake-emission cutoff ``n_c = √(n_max/n_crit)``.

    Set by the maximum plasma frequency in the density gradient (Quéré et
    al. 2006); independent of intensity, unlike ROM.
    """
    if density_ratio <= 0:
        raise ValueError("density_ratio must be positive")
    return float(np.sqrt(density_ratio))


def rom_spectrum_exponent(a0: float, N: float, C: float = 1.0) -> float:
    """Regime-dependent ROM power-law exponent (Edwards & Mikhailova 2020).

    ``p ≈ 2 ln(N/a0) + C`` for ``a0/N < 0.5``; clipped to the synchrotron
    limiting efficiency ``p = 4/3`` from below and returned alongside the
    canonical 8/3 in :class:`PlasmaMirror` when requested.

    Parameters
    ----------
    a0 : float
        Normalized vector potential.
    N : float
        Density in critical units, ``n_e/n_crit``.
    C : float
        O(1) fit constant.
    """
    if a0 <= 0 or N <= 0:
        raise ValueError("a0 and N must be positive")
    p = 2.0 * np.log(N / a0) + C
    return float(max(p, 4.0 / 3.0))


@dataclass
class PlasmaMirror:
    """Overdense laser-plasma surface: relativistic harmonic spectra.

    A :class:`~ultrafastq.media.targets.Medium`-compatible target whose
    ``spectrum(E0, omega, ...)`` returns plasma-mirror harmonics in the
    regime selected by ``mechanism``:

    * ``"rom"`` — power law ``n^{−p}`` up to the BGP γ³ cutoff, then
      exponential rolloff.  ``p`` defaults to the canonical 8/3 or, with
      ``variable_exponent=True``, to the Edwards-Mikhailova
      ``2 ln(N/a0) + C`` fit.
    * ``"cse"`` — Airy-type coherent-synchrotron-emission spectrum with
      limiting ``ω^{−4/3}`` scaling and cutoff ``ω_γ = √(8 α_t) γ³``.
    * ``"cwe"`` — flat harmonic comb with a hard cutoff at
      ``√(density_ratio)``; the sub-relativistic (a0 ≲ 1) mechanism.
    * ``"auto"`` — CWE below ``a0 = 1``, ROM above.

    The driver's field amplitude enters through ``a0 = E0 / E_rel``: since
    ``E0`` in this library is in atomic units and plasma physics uses the
    relativistic unit, pass ``a0_per_field`` as the conversion factor
    (``a0 = a0_per_field · E0``), or drive the class directly with a0 by
    leaving ``a0_per_field = 1`` and supplying ``E0 = a0``.

    Parameters
    ----------
    density_ratio : float
        ``n_e / n_crit`` (hundreds for solid-density mirrors).
    mechanism : {"auto", "rom", "cse", "cwe"}
    a0_per_field : float
        Conversion from the ensemble machinery's field amplitude to a0.
    alpha_t : float
        O(1) BGP trajectory coefficient in the γ³ cutoff.
    variable_exponent : bool
        Use the Edwards-Mikhailova regime-dependent exponent for ROM.
    """

    density_ratio: float = 400.0
    mechanism: str = "auto"
    a0_per_field: float = 1.0
    alpha_t: float = 1.0
    variable_exponent: bool = False
    name: str = "plasma mirror"

    def _mechanism_for(self, a0: float) -> str:
        if self.mechanism != "auto":
            return self.mechanism
        return "cwe" if a0 < 1.0 else "rom"

    def spectrum(
        self,
        E0: float,
        omega: float,
        harmonic_max: Optional[float] = None,
        n_points: int = 2000,
        **kwargs,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Harmonic spectrum ``(orders, intensity)`` at field amplitude E0.

        Accepts and ignores the gas/solid kwargs (``n_cycles``,
        ``pts_per_cycle``, ``field_fn``) so it composes with
        :func:`ultrafastq.experiment.run_experiment` unchanged; the
        intensity dependence enters through the a0-dependent cutoff and
        exponent, which is what quantum-driver ensembles average over.
        """
        a0 = self.a0_per_field * E0
        mech = self._mechanism_for(a0)
        if harmonic_max is None:
            harmonic_max = max(4.0 * rom_cutoff_order(a0, self.alpha_t), 50.0)
        n = np.linspace(1.0, harmonic_max, n_points)

        if mech == "rom":
            n_c = rom_cutoff_order(a0, self.alpha_t)
            p = (
                rom_spectrum_exponent(a0, self.density_ratio)
                if self.variable_exponent
                else 8.0 / 3.0
            )
            S = n ** (-p) * np.where(n <= n_c, 1.0, np.exp(-(n - n_c) / (0.1 * n_c)))
        elif mech == "cse":
            gam = gamma_max_surface(a0)
            w_gamma = np.sqrt(8.0 * self.alpha_t) * gam**3
            _, aip, _, _ = airy((n / w_gamma) ** (2.0 / 3.0))
            S = n ** (-4.0 / 3.0) * aip**2
        elif mech == "cwe":
            n_c = cwe_cutoff_order(self.density_ratio)
            S = np.where(n <= n_c, 1.0 / n, 1e-30)
        else:
            raise ValueError(f"unknown mechanism: {mech!r}")
        return n, S / S.max()

    def cutoff_order(self, E0: float) -> float:
        """Analytic cutoff for the active mechanism at field amplitude E0."""
        a0 = self.a0_per_field * E0
        mech = self._mechanism_for(a0)
        if mech in ("rom", "cse"):
            return rom_cutoff_order(a0, self.alpha_t)
        return cwe_cutoff_order(self.density_ratio)


# ---------------------------------------------------------------------------
# Quantum layer 1: relativistic four-wave mixing (Qu & Fisch, PRE 2024)
# ---------------------------------------------------------------------------

@dataclass
class PlasmaFWM:
    """Entangled photon pairs / squeezing from relativistic FWM in plasma.

    Two classical pumps (normalized amplitudes ``alpha1, alpha2 < 1``, the
    plasma-community a0) in underdense plasma with plasma/laser frequency
    ratio ``omega_p_ratio = ω_p/ω₁ < 1`` produce signal/idler photons via
    the relativistic-mass χ⁽³⁾ nonlinearity (Qu & Fisch, PRE 110, 065211
    (2024)).

    All frequencies are expressed in units of the first pump frequency ω₁.
    """

    alpha1: float = 0.1
    alpha2: float = 0.1
    omega_p_ratio: float = 0.1
    name: str = "plasma fwm"

    def __post_init__(self):
        if not (0 < self.alpha1 < 1 and 0 < self.alpha2 < 1):
            raise ValueError(
                "pump amplitudes must satisfy 0 < alpha < 1 "
                "(non-relativistic pump validity condition)"
            )
        if not 0 < self.omega_p_ratio < 0.5:
            raise ValueError("omega_p_ratio must be in (0, 0.5) (underdense)")

    def growth_rate(self, omega3_ratio: Optional[float] = None) -> float:
        """Degenerate FWM amplitude growth rate ``Γ α₁ α₂`` in units of ω₁.

        ``Γ = 3 ω_p² / (2 ω₃)`` for identical-polarization degenerate output
        at ω₃ (default: the paper's ω₃ = ω₄ configuration with
        ω₃ = ω₁ − 2ω_p).
        """
        w3 = omega3_ratio if omega3_ratio is not None else 1.0 - 2.0 * self.omega_p_ratio
        Gamma = 3.0 * self.omega_p_ratio**2 / (2.0 * w3)
        return float(Gamma * self.alpha1 * self.alpha2)

    def srs_rate(self, omega3_ratio: Optional[float] = None) -> float:
        """Classical SRS (noise) growth rate ``α g ≈ α ω_p^{3/2}/(2√ω₃)``.

        The competing Raman instability seeded by thermal density ripples;
        for ω_p ≈ ω₃/10 and α ≈ 0.1 it exceeds the FWM rate ~10× — the
        reason paper 2's SRS-based scheme is faster.
        """
        w3 = omega3_ratio if omega3_ratio is not None else 1.0 - 2.0 * self.omega_p_ratio
        g = 0.5 * self.omega_p_ratio ** 1.5 / np.sqrt(w3)
        return float(max(self.alpha1, self.alpha2) * g)

    def emission_angle(self) -> float:
        """Pair emission half-angle (radians) from phase matching.

        ``cos θ = c(k₁+k₂) / √((ω₁+ω₂)² − 4ω_p²)`` with collinear pumps at ω₁ and ω₂ = ω₁ − 4ω_p, ω₃ = ω₄ = ω₁ − 2ω_p.
        The second pump propagates only if ω₂ > ω_p, i.e. ω_p < 0.2 ω₁; beyond, a ValueError.
        """
        wp = self.omega_p_ratio
        w1, w2 = 1.0, 1.0 - 4.0 * wp
        if w2 <= wp:
            raise ValueError(f"the second pump, omega_2 = omega_1 - 4 omega_p = {w2:.3g} omega_1, does not propagate in the plasma "
                             "(it needs omega_2 > omega_p): the pair geometry needs omega_p_ratio < 0.2")
        k1 = np.sqrt(w1**2 - wp**2)
        k2 = np.sqrt(w2**2 - wp**2)
        cosang = (k1 + k2) / np.sqrt((w1 + w2) ** 2 - 4.0 * wp**2)
        return float(np.arccos(np.clip(cosang, -1.0, 1.0)))

    def orthogonal_growth_rate(self, omega3_ratio: Optional[float] = None) -> float:
        """Orthogonally polarized pumps: only the cross terms survive.

        ``Γ_F = ω_p²/(2√(ω₃ω₄)) (f₁,₋₃ + f₁,₋₄)`` reduces, for the paper's
        worked configuration (ω₃ = ω₄ = ω₁ − 2ω_p, collinear pumps), to a
        rate below the degenerate identical-polarization case; the
        PRE 110, 065211 benchmark is ``Γ_F α₁ α₂ ≈ 1e−4 ω₁`` at
        ω_p = 0.1 ω₁, α₁α₂ = 0.01 — used here as the calibration anchor
        for the entangled-pair (polarization) configuration.
        """
        w3 = omega3_ratio if omega3_ratio is not None else 1.0 - 2.0 * self.omega_p_ratio
        Gamma = self.omega_p_ratio**2 / w3  # = (2/3) of the degenerate rate
        return float(Gamma * self.alpha1 * self.alpha2)

    def squeeze_parameter(
        self, length_over_wavelength: float, polarization: str = "orthogonal"
    ) -> float:
        """Two-mode squeeze parameter accumulated over ``L/λ₁`` pump periods.

        ``r = Γ_F α₁ α₂ [ω₁ units] × (L/λ₁)`` — the period-count convention
        matching the paper's worked example (Γ_F α₁α₂ = 1e−4 ω₁ over
        L = 1.5 mm of λ₁ = 1 µm plasma → r ≈ 0.15, a single pair).

        Parameters
        ----------
        length_over_wavelength : float
            Plasma length in units of the pump wavelength λ₁.
        polarization : {"orthogonal", "identical"}
            Pump polarization configuration; "orthogonal" (default) is the
            entangled-pair geometry and uses :meth:`orthogonal_growth_rate`.
        """
        rate = (
            self.orthogonal_growth_rate()
            if polarization == "orthogonal"
            else self.growth_rate()
        )
        return float(rate * length_over_wavelength)

    def pair_number(self, length_over_wavelength: float) -> float:
        """Mean photon pairs per mode, ``sinh² r``."""
        return float(np.sinh(self.squeeze_parameter(length_over_wavelength)) ** 2)

    def polarization_state(self) -> np.ndarray:
        """Two-photon polarization state of the pair collected at the emission angle θ (:meth:`emission_angle`) and
        polar angle π/4 (orthogonally polarized pumps; Qu & Fisch, PRE 110, 065211 (2024), Eqs. 23-24):
        ``|Ψ⟩ = [cos Δ (|HV⟩ + |VH⟩) + sin Δ (|HH⟩ + |VV⟩)]/√2``, ``Δ = φ₃₀ − φ₄₀``, ``tan φ₃₀ = cos θ``,
        ``tan(φ₄₀ + π/2) = 1/cos θ``; amplitudes in the order HH, HV, VH, VV."""
        c = np.cos(self.emission_angle())
        phi30 = np.arctan(c)
        phi40 = np.arctan2(1.0, c) - np.pi / 2.0          # tan(φ₄₀ + π/2) = 1/cos θ
        d = phi30 - phi40
        return np.array([np.sin(d), np.cos(d), np.cos(d), np.sin(d)]) / np.sqrt(2.0)

    def log_negativity(self) -> float:
        """Polarization-entanglement logarithmic negativity ``E_N = log₂‖ρ^{T_A}‖₁`` of the pair state
        :meth:`polarization_state`.  Its Schmidt coefficients are ``|cos Δ ± sin Δ|/√2``, so
        ``E_N = log₂(1 + |cos 2Δ|)``: 1 (one ebit) for the Bell states at Δ = 0 and π/2, 0 for the product state at
        Δ = π/4.  For pumps of nearly equal frequency the emission angle is small and Δ ≈ π/2: the pair is close to
        (|HH⟩ + |VV⟩)/√2.

"""
        a = self.polarization_state()
        d = np.arctan2(a[0], a[1])                          # Δ from sin Δ, cos Δ
        return float(np.log2(1.0 + abs(np.cos(2.0 * d))))


# ---------------------------------------------------------------------------
# Quantum layer 2: SRS-mediated squeezing (Qu & Fisch, arXiv:2507.12288)
# ---------------------------------------------------------------------------

@dataclass
class PlasmaSRSqueezer:
    """Ultra-strong two-mode squeezing mediated by plasma waves (SRS).

    Two copropagating pumps detuned by 2ω_p drive Stokes/anti-Stokes
    sidebands whose Bogoliubov superposition squeezes; the squeeze
    parameter is fixed by the *pump amplitude ratio* and thermal phonons
    only bound — not destroy — the attainable squeezing (Qu & Fisch,
    arXiv:2507.12288; preprint).

    Parameters
    ----------
    alpha1, alpha2 : float
        Pump normalized amplitudes, ``alpha1 < alpha2 < 1``.
    omega_p_ratio : float
        ω_p/ω₃ (output-frequency units), < 1 (underdense).
    temperature_ev : float
        Electron temperature (eV) setting the thermal phonon number.
    hbar_omega_p_ev : float
        Plasma-wave quantum (eV); with ``temperature_ev`` gives
        ``n̄_th = k_B T / (ħω_p)``.
    """

    alpha1: float = 0.0999
    alpha2: float = 0.1
    omega_p_ratio: float = 0.05
    temperature_ev: float = 1.0
    hbar_omega_p_ev: float = 0.1
    name: str = "plasma srs squeezer"

    def __post_init__(self):
        if not (0 < self.alpha1 < self.alpha2 < 1):
            raise ValueError(
                "require 0 < alpha1 < alpha2 < 1 (Bogoliubov r finite, "
                "non-relativistic pumps)"
            )

    @property
    def bogoliubov_r(self) -> float:
        """Squeeze parameter ``r = arctanh(α₁/α₂)``."""
        return float(np.arctanh(self.alpha1 / self.alpha2))

    @property
    def thermal_phonons(self) -> float:
        """``n̄_th = k_B T / (ħ ω_p)`` — small for high plasma frequency."""
        return float(self.temperature_ev / self.hbar_omega_p_ev)

    def coupling_g(self) -> float:
        """Photon–phonon coupling ``g ≈ (ω_p/2) √(ω_p/ω₃)`` (units of ω₃)."""
        return float(0.5 * self.omega_p_ratio * np.sqrt(self.omega_p_ratio))

    def effective_growth_rate(self) -> float:
        """Bogoliubov-mode growth ``G = √(α₂² − α₁²) · g`` (units of ω₃).

        Note the trade-off: r → ∞ requires α₁ → α₂, which drives G → 0.
        """
        return float(
            np.sqrt(self.alpha2**2 - self.alpha1**2) * self.coupling_g()
        )

    def squeezing_condition(self) -> bool:
        """Output squeezed below vacuum iff ``(2 n̄_th + 1) < e^{2r}``."""
        return bool((2.0 * self.thermal_phonons + 1.0) < np.exp(2.0 * self.bogoliubov_r))

    def asymptotic_quadrature_variance(self) -> float:
        """Long-time squeezed-quadrature variance (vacuum = 1/2).

        ``⟨X²⟩ → (n̄_th + 1/2) e^{−2r}`` — finite Landau damping
        *stabilizes* the squeezing at this floor rather than destroying it.
        """
        return float((self.thermal_phonons + 0.5) * np.exp(-2.0 * self.bogoliubov_r))

    def squeezing_db(self) -> float:
        """Asymptotic squeezing relative to vacuum, in dB (negative = squeezed)."""
        return float(10.0 * np.log10(self.asymptotic_quadrature_variance() / 0.5))

    def mode_photon_number(self) -> float:
        """Asymptotic per-mode occupancy
        ``⟨n⟩ = n̄_th cosh²r + (n̄_th + 1) sinh²r``."""
        r, nth = self.bogoliubov_r, self.thermal_phonons
        return float(nth * np.cosh(r) ** 2 + (nth + 1.0) * np.sinh(r) ** 2)


# ---------------------------------------------------------------------------
# Quantum layer 3: nonlinear Compton in a squeezed vacuum (Di Piazza & Qu)
# ---------------------------------------------------------------------------

def nlc_squeezing_factor(zeta0: float, theta0: float) -> float:
    """Control factor for nonlinear Compton scattering in a squeezed vacuum.

    ``C = 1 + F₁`` with
    ``F₁ = 2 sinh ζ₀ [e^{ζ₀} sin²(θ₀/2) − e^{−ζ₀} cos²(θ₀/2)]``
    (Di Piazza & Qu, PRL 136, 085001 (2026)): the emission probability into
    a squeezed mode of amplitude ζ₀ and angle θ₀ is the classical
    probability multiplied by C.

    Analytic limits (test anchors): ``C(ζ₀, 0) = e^{−2ζ₀}`` (suppression — 0.1 at 10 dB, 0.032 at 15 dB) and ``C(ζ₀, π)
    = e^{2ζ₀}`` (enhancement — 10 at 10 dB, 32 at 15 dB), i.e. 10^{∓dB/10} with the dB convention below; ``C(0, θ) =
    1``.

    Parameters
    ----------
    zeta0 : float
        Squeezing amplitude (ζ₀ ≥ 0); dB level = ``20 ζ₀ / ln 10``.
    theta0 : float
        Squeezing angle (radians); 0 = aligned (suppress), π = anti-aligned
        (enhance).
    """
    if zeta0 < 0:
        raise ValueError("zeta0 must be non-negative")
    F1 = 2.0 * np.sinh(zeta0) * (
        np.exp(zeta0) * np.sin(theta0 / 2.0) ** 2
        - np.exp(-zeta0) * np.cos(theta0 / 2.0) ** 2
    )
    return float(1.0 + F1)


def squeezing_db_to_zeta(s_db: float) -> float:
    """Convert a squeezing level in dB to the amplitude ζ₀ = s·ln10/20."""
    return float(s_db * np.log(10.0) / 20.0)


def nlc_validity_xi(zeta0: float, omega_sq_over_m: float) -> float:
    """Effective squeezed-field nonlinearity ``ξ_sq ≈ √α (ω_sq/m) e^{ζ₀}``.

    The perturbative treatment behind :func:`nlc_squeezing_factor` requires
    ``ξ_sq ≪ 1``; a warning is emitted above 0.1.
    """
    xi = np.sqrt(FINE_STRUCTURE) * omega_sq_over_m * np.exp(zeta0)
    if xi > 0.1:
        warnings.warn(
            "squeezed-vacuum NLC control factor outside perturbative "
            f"validity (xi_sq = {xi:.3g} > 0.1)", stacklevel=2
        )
    return float(xi)


# ---------------------------------------------------------------------------
# Quantum layer 4: two-photon synchrotron emission (Dewan et al. 2026)
# ---------------------------------------------------------------------------

def two_photon_synchrotron_rate(
    gamma: float,
    omega_turn: float,
    E_perp_over_schwinger: Optional[float] = None,
) -> dict:
    """Correlated photon-pair emission rate from a plasma-driven electron.

    Headline scalings of Dewan, Zheltikov & Mikhailova (Phys. Rev. Research
    (2026), arXiv:2604.20672; order-of-magnitude rates):

    * total two-photon rate ``w ≈ α² γ ω_turn``,
    * coherent (entangled) pair rate ``w_c ≈ η w`` with the quantum
      smallness parameter ``η = γ E⊥ / E_S`` (E_S the Schwinger field).

    The classical inputs γ (electron Lorentz factor) and ω_turn (turning
    frequency ``v∥/ρ``) come from any trajectory backend — PIC data or the
    library's own models; this function isolates the *quantum* content.

    Parameters
    ----------
    gamma : float
        Electron Lorentz factor.
    omega_turn : float
        Turning frequency (s⁻¹ or any rate unit; output rate inherits it).
    E_perp_over_schwinger : float, optional
        Transverse rest-frame force field in Schwinger units; when given,
        the coherent-pair rate and η are also returned.

    Returns
    -------
    dict
        ``"total_rate"`` = α²γω_turn; and, if the field ratio is given,
        ``"eta"`` = γ·E⊥/E_S (perturbativity warning above 0.1) and
        ``"coherent_rate"`` = η · total.
    """
    if gamma < 1.0:
        raise ValueError("gamma must be >= 1")
    w = FINE_STRUCTURE**2 * gamma * omega_turn
    out = {"total_rate": float(w)}
    if E_perp_over_schwinger is not None:
        eta = gamma * E_perp_over_schwinger
        if eta > 0.1:
            warnings.warn(
                f"two-photon rate outside perturbative QED (eta = {eta:.3g})",
                stacklevel=2,
            )
        out["eta"] = float(eta)
        out["coherent_rate"] = float(eta * w)
    return out
