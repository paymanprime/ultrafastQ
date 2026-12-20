# SPDX-License-Identifier: MIT
"""High-harmonic generation in solids driven by bright squeezed vacuum (Rasputnyi, Chen, Birk, Cohen, Kaminer,
Krüger, Seletskiy, Chekhova & Tani, 'High harmonic generation by a bright squeezed vacuum', Nat. Phys. 20, 1960
(2024); arXiv:2403.15337).

Single-mode BSV at 1.6 µm (25 fs, ⟨N⟩ = 2×10¹² photons per pulse, the distribution reaching 2×10¹³ — 9 µJ — in a
30 µm spot, so ~2 TW/cm² on average) drives harmonics 4 to 7 in 6 µm x-cut Mg:LiNbO₃ and harmonics 5 and 7 in 1 µm
amorphous silicon, and is compared with 70 fs coherent pulses of the same mean intensity.

The reference's own simulations average the semiclassical response over the driver's Husimi function (its Eqs. 6–7),

    Q(ε_α) = 2/√(2π ε̄²) · exp(−ε_α²/2ε̄²),       S^BSV(ω) = ∫dε_α Q(ε_α) S^coh(ω, ε_α),

taken along the anti-squeezed quadrature, since the squeezed one carries no field amplitude.  In intensity that is a
chi-square law of one degree of freedom, whose normally ordered moments are the superbunching
g⁽ⁿ⁾_BSV = (2n−1)!! — 15 at n = 3 and 945 at n = 5, against n! for thermal light.  Three consequences are what the
paper measures: an order-p process is enhanced by g⁽ᵖ⁾ at equal mean intensity (measured 5 to 15 times for harmonics
4 to 7); the averaging multiplies the yield without moving the power-law exponent, so the exponents seen are the
material's; and because the driver's photon number spans zero to ten times its mean, a single shot-to-shot
measurement traces the whole power dependence, where a coherent beam of 2×10¹² photons covers a relative range of
7×10⁻⁷.  The same sparsity keeps the sample alive: the mean intensity stays below the damage threshold while rare
events reach beyond 10 TW/cm²."""

from __future__ import annotations

import numpy as np

RASPUTNYI = {"wavelength_nm": 1600.0, "bsv_duration_fs": 25.0, "coherent_duration_fs": 70.0,
             "mean_photons": 2e12, "max_photons": 2e13, "max_pulse_energy_uj": 9.0, "spot_um": 30.0,
             "mean_intensity_tw_cm2": 2.0, "damage_intensity_tw_cm2": 3.0, "damage_intensity_1khz_tw_cm2": 1.5,
             "bsv_reach_tw_cm2": 10.0, "enhancement_range": (5.0, 15.0), "harmonics_ln": (4, 5, 6, 7),
             "harmonics_asi": (5, 7), "ln_thickness_um": 6.0, "ln_gap_ev": 4.2, "asi_thickness_um": 1.0,
             "exponent_h6_both": 3.4, "exponent_h7_coherent": 2.0, "exponent_h7_bsv": 3.4,
             "exponent_asi_h5_coherent": 2.8, "exponent_asi_h7_coherent": 2.7, "exponent_asi_h5_bsv": 5.0,
             # from the published Source Data (docs/data/rasputnyi2024): the power-law exponents of the
             # coherent yields of Fig. 3a-d (H4-H7 in LN, fitted by the library: averaging_test.json), and the BSV over
             # coherent enhancement at the same mean intensity, 0.69 TW/cm², of Supplementary Fig. S2c
             "exponents_ln_coherent": {4: 2.80, 5: 4.42, 6: 3.27, 7: 1.98},
             "enhancement_s2c": {4: 2.45, 5: 7.50, 6: 3.10, 7: 2.07}, "enhancement_s2c_intensity_tw_cm2": 0.69,
             # the exponents of the shot-resolved BSV yields, each shot's yield against its own peak intensity, least
             # squares in log-log below 2 TW/cm² (above it they saturate), fitted by the library to Figs. 3e-h (LN) and
             # 4c,d (a-Si) of the Source Data, and the range of those shots' intensities (TW/cm²;
             # tests/test_viz_explain.py refits them)
             "exponents_ln_bsv_shots": {4: 3.83, 5: 5.98, 6: 2.89, 7: 3.16},
             "exponents_asi_bsv_shots": {5: 4.70, 7: 3.28},
             "shot_intensity_range_ln_tw_cm2": (0.60, 13.6), "shot_intensity_range_asi_tw_cm2": (0.53, 5.78)}


def husimi_field_density(field, mean_field: float = 1.0):
    """The reference's Eq. (6): a folded Gaussian in the anti-squeezed field amplitude, normalised on ε ≥ 0."""
    e = np.asarray(field, float)
    return 2.0 / np.sqrt(2 * np.pi * mean_field**2) * np.exp(-(e**2) / (2 * mean_field**2))


def intensity_density(intensity, mean_intensity: float = 1.0):
    """The same law in intensity: a chi-square of one degree of freedom, P(I) ∝ I^{−1/2}e^{−I/2Ī_q}, whose mean is
    the given mean intensity."""
    i = np.asarray(intensity, float)
    scale = float(mean_intensity)
    return np.where(i > 0, np.exp(-i / (2 * scale)) / np.sqrt(2 * np.pi * scale * np.maximum(i, 1e-300)), 0.0)


def superbunching(order: float) -> float:
    """g⁽ⁿ⁾ of single-mode BSV, 2ⁿΓ(n + ½)/Γ(½), which is (2n − 1)!! at integer n."""
    from scipy.special import gammaln
    n = float(order)
    return float(np.exp(n * np.log(2.0) + gammaln(n + 0.5) - gammaln(0.5)))


def thermal_bunching(order: float) -> float:
    """g⁽ⁿ⁾ = n! of thermal light, for contrast."""
    from scipy.special import gammaln
    return float(np.exp(gammaln(float(order) + 1)))


def bsv_husimi_average(response, mean_intensity: float = 1.0, *, n_grid: int = 200001, reach: float = 60.0) -> float:
    """∫dε Q(ε) S(ε²) of the reference's Eq. (7), with the quadrature taken in the field amplitude so that the
    intensity law's singularity at the origin is regular."""
    mean_field = np.sqrt(float(mean_intensity))
    e = np.linspace(0.0, np.sqrt(reach) * mean_field, int(n_grid))
    q = husimi_field_density(e, mean_field)
    return float(np.trapezoid(q * np.asarray(response(e**2), float), e))


def enhancement_factor(exponent: float) -> float:
    """⟨I^p⟩/⟨I⟩^p for the BSV driver: the factor by which an order-p process is boosted at equal mean intensity."""
    return superbunching(exponent)


def harmonic_yield(mean_intensity: float, exponent: float, *, saturation_intensity: float | None = None,
                   driver: str = "bsv") -> float:
    """Harmonic yield of a power-law (optionally saturating) response, averaged over the driver's statistics."""
    p = float(exponent)

    def response(i):
        y = np.asarray(i, float) ** p
        if saturation_intensity is not None:
            y = y / (1 + np.asarray(i, float) / float(saturation_intensity)) ** p
        return y
    if driver == "coherent":
        return float(response(np.array([float(mean_intensity)]))[0])
    return bsv_husimi_average(response, mean_intensity)


def effective_exponent(exponent: float, *, driver: str = "bsv", mean_intensities=(0.5, 1.0, 2.0),
                       saturation_intensity: float | None = None) -> float:
    """Slope of log yield against log mean intensity — the exponent an experiment would fit."""
    i = np.asarray(mean_intensities, float)
    y = np.array([harmonic_yield(float(m), exponent, saturation_intensity=saturation_intensity, driver=driver) for m in i])
    return float(np.polyfit(np.log(i), np.log(y), 1)[0])


def photon_number_span(driver: str = "bsv", mean_photons: float = RASPUTNYI["mean_photons"],
                       quantile: float = 0.99) -> dict:
    """Relative spread of the driver's photon number: 1/√⟨N⟩ for coherent light against the BSV law's reach."""
    if driver == "coherent":
        rel = 1.0 / np.sqrt(float(mean_photons))
        return {"relative_width": float(rel), "reach_over_mean": float(1 + 5 * rel)}
    from scipy.stats import chi2
    reach = float(chi2.ppf(quantile, df=1))
    return {"relative_width": float(np.sqrt(2.0)), "reach_over_mean": reach,
            "max_over_mean": RASPUTNYI["max_photons"] / RASPUTNYI["mean_photons"]}


def joint_photon_distribution(exponent: float, *, mean_photons: float = RASPUTNYI["mean_photons"], n_bins: int = 400,
                              reach: float = 12.0) -> dict:
    """Joint law of the driver photon number and a harmonic that follows N_h ∝ N^p, as the reference measures it
    shot to shot: the driver's chi-square law carries the whole power dependence."""
    x = np.linspace(1e-6, reach, int(n_bins))                       # N/⟨N⟩
    w = intensity_density(x, 1.0)
    w = w / w.sum()
    return {"pump": x * float(mean_photons), "weight": w, "harmonic": (x ** float(exponent)) * float(mean_photons) ** 0,
            "exponent": float(exponent)}


def recover_exponent(joint: dict) -> float:
    """Slope fitted to the joint distribution's ridge — the exponent a single BSV measurement reveals."""
    x = np.asarray(joint["pump"], float)
    y = np.asarray(joint["harmonic"], float)
    w = np.asarray(joint["weight"], float)
    sel = (x > 0) & (y > 0) & (w > 1e-12)
    return float(np.polyfit(np.log(x[sel]), np.log(y[sel]), 1, w=np.sqrt(w[sel]))[0])


def damage_statistics(mean_intensity: float = RASPUTNYI["mean_intensity_tw_cm2"],
                      damage_intensity: float = RASPUTNYI["damage_intensity_tw_cm2"]) -> dict:
    """Fraction of BSV shots above a damage threshold, and the mean number of shots between them, against a coherent
    beam of the same mean intensity, which sits at its threshold on every shot."""
    from scipy.stats import chi2
    frac = float(chi2.sf(float(damage_intensity) / float(mean_intensity), df=1))
    reach = float(chi2.sf(RASPUTNYI["bsv_reach_tw_cm2"] / float(mean_intensity), df=1))
    return {"fraction_above_threshold": frac, "shots_between": float(1 / frac) if frac > 0 else float("inf"),
            "fraction_above_reach": reach, "coherent_above_threshold": float(mean_intensity >= damage_intensity)}


__all__ = ["RASPUTNYI", "damage_statistics", "effective_exponent", "enhancement_factor", "harmonic_yield",
           "bsv_husimi_average", "husimi_field_density", "intensity_density", "joint_photon_distribution",
           "photon_number_span", "recover_exponent", "superbunching", "thermal_bunching"]
