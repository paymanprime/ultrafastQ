# SPDX-License-Identifier: MIT
"""Strong-field ionization by thermal, bright-squeezed-vacuum and squeezed coherent light (Milošević & Becker,
'High-order above-threshold ionization by thermal light', Ann. Phys. (Berlin) 538, e00620 (2026); Habibović &
Milošević, 'Intensity-dependent enhancements in strong-field ionization by quantum light', Phys. Rev. A 112, L051103
(2025); Habibović & Milošević, 'High-order above-threshold ionization by squeezed coherent light', Phys. Rev. A 113,
043124 (2026)).

All three references treat the driver as a superposition of coherent states and average the strong-field ionization
probability over its Husimi–Kano distribution.  For intensity-dependent observables that average is over the
intensity law the state implies: exponential for thermal light, a chi-square of one degree of freedom for single-mode
bright squeezed vacuum, and, for squeezed coherent light of squeeze amplitude s and displacement β, the intensity of a
Gaussian field whose mean is set by β and whose two quadrature widths are e^{±s}.

Three consequences are what the references compute.  A K-photon rate I^K is enhanced at equal mean intensity by K! for
thermal light and (2K − 1)!! for BSV in the perturbative regime.  The ionization probability, computed with PPT rates
valid across the Keldysh parameter and saturating over the pulse, is enhanced by orders of magnitude when the mean
intensity is low, because the rare strong shots approach saturation — the thermal-light paper's headline — and is
suppressed once the coherent pulse itself saturates.  And the
rescattering plateau, ending at 10 U_p of each component, is spread far beyond 10 U_p of the mean, so the photoelectron
spectrum broadens; at the same time the channel-closing enhancements of coherent-light ATI, which sit at particular
intensities, are shared among many components.  For squeezed coherent light the amplitudes s and |β| set the
enhancement, from the BSV value at β = 0 down to one as the coherent part dominates."""

from __future__ import annotations

import numpy as np


def intensity_samples(driver: str, mean_intensity: float = 1.0, *, n: int = 400000, seed: int = 0,
                      squeeze: float = 0.0, displacement: float = 0.0, squeeze_phase: float = 0.0) -> np.ndarray:
    """Draws of the instantaneous intensity (in units of the mean for thermal and BSV light) from the Husimi–Kano
    picture of the driver.  For squeezed coherent light the field is a Gaussian with mean √2·β along x and widths
    e^{±s}/√2 rotated by the squeeze phase, and the intensity is its squared magnitude, rescaled to the given mean."""
    rng = np.random.default_rng(int(seed))
    if driver == "coherent":
        return np.full(int(n), float(mean_intensity))
    if driver == "thermal":
        return rng.exponential(float(mean_intensity), int(n))
    if driver == "bsv":
        return float(mean_intensity) * rng.normal(size=int(n)) ** 2
    if driver == "squeezed_coherent":
        s, b, th = float(squeeze), float(displacement), float(squeeze_phase)
        u = rng.normal(size=int(n)) * np.exp(s) / np.sqrt(2)
        v = rng.normal(size=int(n)) * np.exp(-s) / np.sqrt(2)
        x = np.cos(th / 2) * u - np.sin(th / 2) * v + np.sqrt(2) * b
        field = x                                        # the field quadrature that drives the electron
        inten = field**2
        return float(mean_intensity) * inten / float(np.mean(inten))
    raise ValueError(driver)


def multiphoton_enhancement(order: float, driver: str) -> float:
    """⟨I^K⟩/⟨I⟩^K in closed form: K! (thermal), 2^K Γ(K+½)/Γ(½) = (2K−1)!! (BSV), 1 (coherent)."""
    from scipy.special import gammaln
    k = float(order)
    if driver == "thermal":
        return float(np.exp(gammaln(k + 1)))
    if driver == "bsv":
        return float(np.exp(k * np.log(2.0) + gammaln(k + 0.5) - gammaln(0.5)))
    return 1.0


def tunneling_rate(intensity, ionization_potential: float = 0.5) -> np.ndarray:
    """Quasi-static tunnelling exponent exp(−2(2I_p)^{3/2}/3E) with E = √I (atomic units, prefactor dropped).

    Valid only for Keldysh parameter γ ≪ 1 and fields below the barrier-suppression field; it neither saturates nor
    describes the multiphoton regime, so it must not be averaged over a driver's intensity law.  Ionization under
    quantum light is computed by :func:`tunneling_enhancement` from PPT probabilities with saturation."""
    e = np.sqrt(np.maximum(np.asarray(intensity, float), 1e-300))
    return np.exp(-2.0 * (2.0 * float(ionization_potential)) ** 1.5 / (3.0 * e))


def tunneling_enhancement(mean_intensity: float, driver: str, *, ionization_potential: float = 0.5,
                          omega: float = 0.057, fwhm_fs: float = 30.0, modes: float = 1.0, n: int = 100000,
                          seed: int = 0, details: bool = False):
    """Enhancement of the ionization *probability* by a quantum driver over a coherent pulse of the same mean
    intensity (atomic units): cycle-averaged PPT rates valid from the multiphoton to the tunnelling regime, saturation
    over a Gaussian pulse, and shots above the barrier-suppression field counted as fully ionized.  With
    ``details=True`` the validity diagnostics of :func:`ultrafastq.strong_field.ionization_rates.probability_enhancement`
    are returned as well."""
    from .ionization_rates import RateTable, probability_enhancement
    table = RateTable(float(omega), float(ionization_potential))
    drv = "bsv" if driver == "bsv" else driver
    out = probability_enhancement(float(mean_intensity), drv, table, modes=modes, fwhm_fs=fwhm_fs, n=n, seed=seed)
    return out if details else float(out["enhancement"])


def cutoff_spread(driver: str, *, quantile: float = 0.99, n: int = 400000, seed: int = 0) -> dict:
    """The 10 U_p rescattering cutoff of each component relative to 10 U_p of the mean: its quantile and the
    fraction of components beyond twice the mean cutoff — how far the plateau is broadened."""
    s = intensity_samples(driver, 1.0, n=n, seed=seed)
    return {"quantile_over_mean": float(np.quantile(s, float(quantile))),
            "fraction_beyond_twice": float(np.mean(s > 2.0))}


def channel_closings(ionization_potential: float, omega: float, intensities_au) -> np.ndarray:
    """Distance of I_p + U_p from the nearest multiple of ω for each intensity (U_p = I/4ω²); zero at a channel
    closing, where coherent-light ATI shows its intensity-dependent enhancements."""
    up = np.asarray(intensities_au, float) / (4 * float(omega) ** 2)
    x = (float(ionization_potential) + up) / float(omega)
    return np.abs(x - np.round(x)) * float(omega)


def channel_closing_weight(driver: str, mean_intensity_au: float, *, ionization_potential: float = 0.5,
                           omega: float = 0.057, window: float = 0.1, n: int = 200000, seed: int = 0) -> float:
    """Fraction of the driver's components within ``window``·ω of a channel closing — one for a coherent driver tuned
    to a closing, a small share for fluctuating light, which spreads the resonant enhancement over intensities."""
    s = intensity_samples(driver, mean_intensity_au, n=n, seed=seed)
    return float(np.mean(channel_closings(ionization_potential, omega, s) < float(window) * float(omega)))


def squeezed_coherent_enhancement(order: float, squeeze: float, displacement: float, *, squeeze_phase: float = 0.0,
                                  n: int = 400000, seed: int = 0) -> float:
    """K-photon enhancement of squeezed coherent light at equal mean intensity, by sampling."""
    s = intensity_samples("squeezed_coherent", 1.0, n=n, seed=seed, squeeze=squeeze, displacement=displacement,
                          squeeze_phase=squeeze_phase)
    return float(np.mean(s ** float(order)))


__all__ = ["channel_closing_weight", "channel_closings", "cutoff_spread", "intensity_samples",
           "multiphoton_enhancement", "squeezed_coherent_enhancement", "tunneling_enhancement", "tunneling_rate"]
