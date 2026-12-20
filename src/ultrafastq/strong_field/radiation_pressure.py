# SPDX-License-Identifier: MIT
"""Anomalous radiation pressure in strong-field ionization driven by bright squeezed vacuum (Mao, He & He,
arXiv:2608.15859).

Beyond the dipole approximation a photoelectron carries part of the photons' momentum along the propagation
direction.  For a circularly polarized driver of vector-potential amplitude A the light-front picture gives, on the
ring |p_⊥| = |A| of the momentum distribution, a longitudinal momentum p_z ≈ A²/(2c) plus a nearly field-independent
sub-barrier offset I_p/(3c).  A coherent driver fixes A, so this value grows linearly with the intensity:
⟨p_z⟩_COH ≃ I/(4ω²c) + I_p/(3c) in the convention I = 2ω²A² of the reference.

The coherent law is thus the value of p_z on the ring |p_⊥| = |A|, not the maximum of the distribution: in the
tunnelling limit the maximum lies at p² = A² + 2I_p/3 (the nonadiabatic exit velocity), where p_z = A²/(2c) +
2I_p/(3c), I_p/(3c) above the coherent law (:mod:`strong_field.nondipole` gives both, with their corrections of order
γ² and those of the prefactor).  The offset I_p/(3c) is that of Klaiber, Yakaboylu and Hatsagortsyan, PRA 87, 023418
(2013) (part II) and of Klaiber, Yakaboylu, Bauke, Hatsagortsyan and Keitel, PRL 110, 153004 (2013); part I, PRA 87,
023417 (2013), treats the dipole approximation and does not contain it.  Chelkowski, Bandrauk and Corkum, PRL 113,
263005 (2014) fit ⟨p_z⟩ = ⟨E⟩/c + 0.3 I_p/c (E the photoelectron energy).

Bright squeezed vacuum carries its field in one quadrature with a Gaussian amplitude distribution of width A_rms
(paper Eq. 1, I = 2ω²A_rms²), and the photoelectrons sample that distribution weighted by the tunneling probability
exp[−2κ³/(3ω|A|)] (κ = √(2I_p), adiabatic, vanishing transverse exit velocity).  The product of the two has two
maxima of equal magnitude and opposite sign — two field configurations half a cycle apart — at

    A_s³ = 2κ³ A_rms² / (3ω),          so    A_s² ∝ I^{2/3},

and the photon-traced mean momentum follows the anomalous law ⟨p_z⟩_BSV − I_p/(3c) ∝ I^{2/3}, with a prefactor that
now depends on the target through I_p.  :func:`radiation_pressure_bsv` evaluates the average exactly (the
field-amplitude integral of paper Eq. 1 with the adiabatic weight) alongside the saddle formula, so the approach to
the I^{2/3} law and its corrections are visible.

On the prefactor: the saddle condition above follows from the Gaussian weight of Eq. 1 and the adiabatic exponent
2κ³/(3ω|A|) of circular polarization.  The reference's Eq. 6 reads A_s = κ(4A_rms²/(3ω))^{1/3}, larger by 2^{1/3};
we could not reproduce that factor from those two ingredients, and report both.  The exponent 2/3 is the same.

Photon-number resolution keeps the two branches coherent: the conditional spectrum is
P_n = P_n^inc + 2(−1)^n |M₊M₋| cos Δφ_n with Δφ_n = π(p̃² + κ² + A_n²)/(2ωΛ) (paper Eqs. 10–11), so extrema at
Δφ_n = Nπ are constructive only for N ≡ n (mod 2) and neighbouring photon numbers enhance complementary
above-threshold combs, each spaced by 2ω (:func:`parity_comb_energies`)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

C_LIGHT = 137.035999084                 # speed of light in atomic units
AU_INTENSITY_W_CM2 = 3.50944758e16      # one atomic unit of intensity in W/cm²


def intensity_au(w_per_cm2: float) -> float:
    return float(w_per_cm2) / AU_INTENSITY_W_CM2


def rms_amplitude(intensity: float, omega: float) -> float:
    """A_rms from the mean intensity, I = 2ω²A_rms² (the reference's convention)."""
    return float(np.sqrt(float(intensity) / (2.0 * float(omega) ** 2)))


def tunneling_exponent(amplitude: np.ndarray, ip: float, omega: float) -> np.ndarray:
    """2κ³/(3ω|A|): the adiabatic tunneling exponent of a circularly polarized field of vector-potential amplitude A
    (field strength ω|A|) for vanishing transverse exit velocity."""
    kappa = np.sqrt(2.0 * float(ip))
    a = np.maximum(np.abs(np.asarray(amplitude, float)), 1e-300)
    return 2.0 * kappa**3 / (3.0 * float(omega) * a)


def bsv_amplitude_weight(amplitude: np.ndarray, a_rms: float) -> np.ndarray:
    """The Gaussian quadrature distribution of a bright squeezed vacuum, exp(−A²/2A_rms²)/(√(2π)A_rms) (paper Eq. 1)."""
    a = np.asarray(amplitude, float)
    return np.exp(-(a**2) / (2.0 * a_rms**2)) / (np.sqrt(2 * np.pi) * a_rms)


def ionization_weight(intensity: float, ip: float, omega: float, *, n_grid: int = 40001,
                      span: float = 12.0) -> dict:
    """The photon-traced ionization weight over the field amplitude, w(A) ∝ exp[−A²/2A_rms² − 2κ³/(3ω|A|)], with
    its two maxima at ±A_s."""
    a_rms = rms_amplitude(intensity, omega)
    A = np.linspace(-span * a_rms, span * a_rms, int(n_grid))
    logw = -(A**2) / (2 * a_rms**2) - tunneling_exponent(A, ip, omega)
    w = np.exp(logw - logw.max())
    pos = A > 0
    a_pos = float(A[pos][np.argmax(w[pos])])
    a_neg = float(A[~pos][np.argmax(w[~pos])])
    return {"amplitude": A, "weight": w, "a_rms": a_rms, "maxima": (a_neg, a_pos)}


def field_amplitude_saddle(intensity: float, ip: float, omega: float) -> dict:
    """The dominant field amplitudes ±A_s from the stationarity of the photon-traced exponent, A_s³ = 2κ³A_rms²/(3ω),
    together with the reference's Eq. 6 value κ(4A_rms²/(3ω))^{1/3} for comparison."""
    kappa = np.sqrt(2.0 * float(ip))
    a_rms = rms_amplitude(intensity, omega)
    a_s = kappa * (2.0 * a_rms**2 / (3.0 * float(omega))) ** (1.0 / 3.0)
    a_ref = kappa * (4.0 * a_rms**2 / (3.0 * float(omega))) ** (1.0 / 3.0)
    return {"a_s": float(a_s), "a_s_reference_eq6": float(a_ref), "ratio_reference": float(a_ref / a_s),
            "a_rms": a_rms, "keldysh_at_saddle": float(float(omega) * kappa / (float(omega) * a_s))}


def radiation_pressure_coherent(intensity: float, ip: float, omega: float) -> float:
    """⟨p_z⟩ for a coherent driver: I/(4ω²c) + I_p/(3c) (paper Eq. 7, first line).

    This is p_z = A²/(2c) + I_p/(3c) on the ring |p_⊥| = |A| of circular polarization (the tunnelling limit), not the
    maximum of the momentum distribution, which lies I_p/(3c) higher, at p² = A² + 2I_p/3
    (:func:`strong_field.nondipole.distribution_peak`).  I_p/(3c) is the sub-barrier offset of Klaiber et al., PRA 87,
    023418 (2013) (part II) and PRL 110, 153004 (2013), not of part I (PRA 87, 023417); Chelkowski, Bandrauk and
    Corkum, PRL 113, 263005 (2014) fit ⟨p_z⟩ = ⟨E⟩/c + 0.3 I_p/c."""
    return float(float(intensity) / (4.0 * float(omega) ** 2 * C_LIGHT) + float(ip) / (3.0 * C_LIGHT))


def radiation_pressure_bsv(intensity: float, ip: float, omega: float, *, n_grid: int = 40001) -> dict:
    """Photon-traced ⟨p_z⟩ for bright squeezed vacuum: the exact average of A²/(2c) + I_p/(3c) over the ionization
    weight, the saddle value A_s²/(2c) + I_p/(3c), and the reference's closed form
    I_p(2/3)^{2/3}I^{2/3}/(ω²c) + I_p/(3c)."""
    iw = ionization_weight(intensity, ip, omega, n_grid=n_grid)
    A, w = iw["amplitude"], iw["weight"]
    mean_a2 = float(np.sum(w * A**2) / np.sum(w))
    offset = float(ip) / (3.0 * C_LIGHT)
    sad = field_amplitude_saddle(intensity, ip, omega)
    exact = mean_a2 / (2.0 * C_LIGHT) + offset
    return {"exact": exact, "saddle": sad["a_s"] ** 2 / (2.0 * C_LIGHT) + offset,
            "reference_closed_form": float(float(ip) / (float(omega) ** 2 * C_LIGHT) * (2.0 / 3.0) ** (2.0 / 3.0)
                                           * float(intensity) ** (2.0 / 3.0) + offset),
            "offset": offset, "field_part_exact": exact - offset, "mean_a2": mean_a2,
            "coherent": radiation_pressure_coherent(intensity, ip, omega)}


def scaling_exponent(intensities: Sequence[float], ip: float, omega: float, *, driver: str = "bsv") -> float:
    """Fitted exponent of the field-dependent part of ⟨p_z⟩ against intensity: 1 for a coherent driver, → 2/3 for
    bright squeezed vacuum in the tunneling regime."""
    I = np.asarray(intensities, float)
    off = float(ip) / (3.0 * C_LIGHT)
    if driver == "coherent":
        y = np.array([radiation_pressure_coherent(i, ip, omega) - off for i in I])
    else:
        y = np.array([radiation_pressure_bsv(i, ip, omega)["field_part_exact"] for i in I])
    return float(np.polyfit(np.log(I), np.log(y), 1)[0])


def mean_tunneling_rate_over_amplitudes(intensity: float, ip: float, omega: float, *, n_grid: int = 40001) -> float:
    """⟨exp[−2κ³/(3ω|A|)]⟩ over the Gaussian amplitude distribution of paper Eq. 1 — the photon-traced ionization
    yield of the adiabatic model, by direct quadrature over the field amplitude."""
    a_rms = rms_amplitude(intensity, omega)
    A = np.linspace(-12 * a_rms, 12 * a_rms, int(n_grid))
    f = bsv_amplitude_weight(A, a_rms) * np.exp(-tunneling_exponent(A, ip, omega))
    return float(np.sum(f) * (A[1] - A[0]))


def parity_interference(n: int, energy: np.ndarray, *, ip: float, omega: float, a_n: float,
                        lam: float = 1.0) -> np.ndarray:
    """(−1)^n cos Δφ_n with Δφ_n = π(2E + κ² + A_n²)/(2ωΛ): the sign and size of the two-branch interference term of
    paper Eq. 10 relative to its maximum, for photoelectron energy E = p̃²/2."""
    kappa2 = 2.0 * float(ip)
    phi = np.pi * (2.0 * np.asarray(energy, float) + kappa2 + float(a_n) ** 2) / (2.0 * float(omega) * float(lam))
    return (-1.0) ** int(n) * np.cos(phi)


def parity_comb_energies(n: int, *, ip: float, omega: float, a_n: float, lam: float = 1.0,
                         n_orders: int = 20) -> np.ndarray:
    """Energies of the constructive extrema for photon number n: (E + I_p + A_n²/2)/Λ = Nω with N ≡ n (mod 2)
    (paper Eq. 12) — a comb of spacing 2ωΛ, shifted by ωΛ between even and odd n."""
    base = float(ip) + float(a_n) ** 2 / 2.0
    N = np.arange(0, 4 * int(n_orders) + 400)
    E = N * float(omega) * float(lam) - base
    keep = (E > 0) & (N % 2 == int(n) % 2)
    return E[keep][: int(n_orders)]


__all__ = ["AU_INTENSITY_W_CM2", "C_LIGHT", "bsv_amplitude_weight", "field_amplitude_saddle", "intensity_au",
           "ionization_weight", "mean_tunneling_rate_over_amplitudes", "parity_comb_energies", "parity_interference",
           "radiation_pressure_bsv", "radiation_pressure_coherent", "rms_amplitude", "scaling_exponent",
           "tunneling_exponent"]
