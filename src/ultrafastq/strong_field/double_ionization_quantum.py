# SPDX-License-Identifier: MIT
"""Double ionization driven by quantum light: the knee under a fluctuating driver (Liu, Zhang, Wang & Yuan, 'Atomic
double ionization with quantum light', Phys. Rev. Lett. 134, 123202 (2025)).

With coherent light the double-to-single ionization ratio of a two-electron atom shows the famous knee: at moderate
intensity the second electron is released non-sequentially, by the first electron's recollision, once the returning
energy 3.17 U_p approaches the ion's ionization potential; at high intensity the sequential channel takes over.  A
driver in a quantum state — bright squeezed vacuum or thermal light — mixes intensities, and every observable is the
average of the coherent-light one over the driver's intensity law, as in the reference's treatment of a two-electron
atom in light of arbitrary quantum state.

This module gives an illustrative knee model — PPT probabilities with saturation for the atom and the ion, and a
smooth phenomenological recollision threshold — and its average over the intensity laws of
:mod:`ultrafastq.strong_field.quantum_light_ionization`.  It is qualitative: three consequences follow, the
non-sequential channel opens at a lower mean intensity, because the tail of the distribution reaches the recollision
threshold; the ratio at low mean intensity is raised by orders of magnitude; and the knee is smeared, since no single
intensity sets it."""

from __future__ import annotations

import numpy as np

from .quantum_light_ionization import intensity_samples


def recollision_factor(intensity, second_ip: float = 2.0, omega: float = 0.057, *, width: float = 0.25,
                       efficiency: float = 1e-2) -> np.ndarray:
    """Probability that the returning electron frees the second one: a smooth step in 3.17 U_p / I_p2 (phenomenological;
    recollision excitation below the threshold is not included)."""
    up = np.asarray(intensity, float) / (4 * float(omega) ** 2)
    x = 3.17 * up / float(second_ip)
    return float(efficiency) / (1 + np.exp(-(x - 1) / float(width)))


_TABLES: dict = {}


def _table(omega, ip, charge):
    from .ionization_rates import RateTable
    key = (round(float(omega), 6), round(float(ip), 6), round(float(charge), 3))
    if key not in _TABLES:
        _TABLES[key] = RateTable(float(omega), float(ip), float(charge))
    return _TABLES[key]


def yields(intensity, *, first_ip: float = 0.9036, second_ip: float = 2.0, omega: float = 0.057,
           fwhm_fs: float = 30.0, **kw) -> dict:
    """Single, non-sequential and sequential double-ionization probabilities for peak intensities in atomic units:
    PPT probabilities with saturation for the atom (charge 1) and the ion (charge 2), and the phenomenological
    recollision step for the non-sequential channel.  An illustrative model of the knee, not a quantitative one."""
    from .ionization_rates import pulse_probability
    i = np.asarray(intensity, float)
    p1 = pulse_probability(i, _table(omega, first_ip, 1.0), fwhm_fs)
    p2 = pulse_probability(i, _table(omega, second_ip, 2.0), fwhm_fs)
    ns = p1 * recollision_factor(i, second_ip, omega, **kw)
    seq = p1 * p2
    return {"single": p1, "nonsequential": ns, "sequential": seq, "ratio": (ns + seq) / np.maximum(p1, 1e-300)}


def ensemble_ratio(mean_intensity: float, driver: str = "coherent", *, n: int = 60000, seed: int = 0, **kw) -> dict:
    """Double-to-single ratio averaged over the driver's intensity law: ⟨P₂⟩/⟨P₁⟩."""
    samples = intensity_samples(driver, mean_intensity, n=n, seed=seed)
    y = yields(samples, **kw)
    single = float(np.mean(y["single"]))
    ns, seq = float(np.mean(y["nonsequential"])), float(np.mean(y["sequential"]))
    return {"ratio": (ns + seq) / max(single, 1e-300), "nonsequential_share": ns / max(ns + seq, 1e-300),
            "single": single}


def knee_curve(intensities, driver: str = "coherent", **kw) -> dict:
    """The ratio against mean intensity for one driver."""
    r = np.array([ensemble_ratio(float(i), driver, **kw)["ratio"] for i in intensities])
    return {"intensity": np.asarray(intensities, float), "ratio": r}


def knee_onset(intensities, driver: str = "coherent", *, threshold: float = 1e-4, **kw) -> float:
    """Lowest mean intensity at which the ratio exceeds a threshold — where double ionization becomes visible."""
    c = knee_curve(intensities, driver, **kw)
    above = np.where(c["ratio"] > float(threshold))[0]
    return float(c["intensity"][above[0]]) if above.size else float("nan")


def knee_sharpness(intensities, driver: str = "coherent", **kw) -> float:
    """Largest slope of log ratio against log mean intensity — steep for a coherent knee, softened by fluctuations."""
    c = knee_curve(intensities, driver, **kw)
    lr, li = np.log(np.maximum(c["ratio"], 1e-300)), np.log(c["intensity"])
    return float(np.max(np.diff(lr) / np.diff(li)))


__all__ = ["ensemble_ratio", "knee_curve", "knee_onset", "knee_sharpness", "recollision_factor", "yields"]
