# SPDX-License-Identifier: MIT
"""Electronic sensing of vacuum fluctuations in a mesoscopic conductor.

Farley, Pinsolle and Reulet (Phys. Rev. Lett. 134, 166301 (2025); arXiv:2404.06594) measure vacuum fluctuations without
counting photons. The shot noise of a tunnel junction depends on its bias, so a fluctuating bias modulates the noise the
junction produces. When the fluctuations come from a resistor at ultralow temperature — a one-dimensional vacuum for
microwave modes — the amplified vacuum fluctuations correlate with the junction's own noise and contribute to the
**third** moment of the detected voltage.

That third moment is the point of the experiment: the noise the
amplification chain adds is statistically independent of the junction and
of the resistor, so it drops out of a third cumulant of a symmetric
distribution.  The measurement is therefore *absolute* — it is not offset
by the added noise that limits every second-moment measurement.

This module carries the statistics of that scheme, not a circuit
simulator: the junction's quantum shot noise, the environment's spectral
density including its zero-point part, the resulting third cumulant, and
the exact cancellation of independent added noise.
"""

from __future__ import annotations

import numpy as np

# atomic-unit-free module: everything here is in laboratory units (V, K, Hz, ohm)
_E = 1.602176634e-19
_KB = 1.380649e-23
_H = 6.62607015e-34


def junction_shot_noise(voltage: float, temperature: float, resistance: float = 50.0) -> dict:
    """Current-noise spectral density of a tunnel junction,
    ``S₂ = (2eV/R) coth(eV/2k_BT)``.

    Reduces to Johnson–Nyquist ``4k_BT/R`` at zero bias and to full shot
    noise ``2e|V|/R`` at zero temperature."""
    V, T, R = float(voltage), float(temperature), float(resistance)
    x = _E * V / (2.0 * _KB * T) if T > 0 else np.inf
    coth = (1.0 / np.tanh(x)) if np.isfinite(x) and x != 0 else (np.sign(V) if T == 0 else np.inf)
    s2 = (2.0 * _E * V / R) * coth if (T > 0 and V != 0) else (4.0 * _KB * T / R if V == 0 else 2.0 * _E * abs(V) / R)
    return {"S2": float(s2), "voltage": V, "temperature": T, "resistance": R,
            "johnson_limit": float(4.0 * _KB * T / R), "shot_limit": float(2.0 * _E * abs(V) / R),
            "scope": "tunnel-junction quantum shot noise; no frequency dependence, no heating, no charging effects"}


def environment_spectral_density(frequency: float, temperature: float, resistance: float = 50.0) -> dict:
    """Voltage-noise spectral density of a resistor,
    ``S_V = (2hν/R)·(n̄ + ½)·2``, written as ``(hν/R) coth(hν/2k_BT)``.

    The half-quantum survives at zero temperature: that residue is the
    vacuum fluctuation the experiment senses."""
    nu, T, R = float(frequency), float(temperature), float(resistance)
    q = _H * nu
    if T > 0:
        s = (q / R) / np.tanh(q / (2.0 * _KB * T))
        nbar = 1.0 / np.expm1(q / (_KB * T))
    else:
        s, nbar = q / R, 0.0
    return {"S_V": float(s), "vacuum_part": float(q / R), "thermal_part": float(s - q / R),
            "n_thermal": float(nbar), "frequency": nu, "temperature": T, "resistance": R,
            "vacuum_dominated": bool(s < 2.0 * q / R),
            "scope": "single-mode resistor noise with its zero-point half quantum retained"}


def vacuum_third_cumulant(voltage: float, temperature: float, frequency: float, resistance: float = 50.0,
                          gain: float = 1.0, dV: float = 1e-7) -> dict:
    """Third cumulant of the detected voltage from the junction noise being
    modulated by the environment's fluctuations.

    To leading order ``S₃ ∝ (dS₂/dV) · S_V``, so the vacuum part of ``S_V``
    contributes a term that survives at zero temperature."""
    d = (junction_shot_noise(voltage + dV, temperature, resistance)["S2"]
         - junction_shot_noise(voltage - dV, temperature, resistance)["S2"]) / (2.0 * dV)
    env = environment_spectral_density(frequency, temperature, resistance)
    s3 = float(gain) * d * env["S_V"]
    s3_vac = float(gain) * d * env["vacuum_part"]
    return {"S3": float(s3), "S3_vacuum_part": float(s3_vac), "S3_thermal_part": float(s3 - s3_vac),
            "dS2_dV": float(d), "environment": env, "voltage": float(voltage), "gain": float(gain),
            "vacuum_fraction": float(s3_vac / s3) if s3 != 0 else float("nan"),
            "scope": ("leading-order modulation of the junction noise by the environment; the third cumulant is taken "
                      "of the detected voltage, so noise added downstream and independent of the source cancels")}


def added_noise_cancellation(samples_source: np.ndarray, samples_added: np.ndarray) -> dict:
    """The exact statement the experiment rests on: an independent,
    symmetric added noise leaves the third cumulant unchanged.

    ``⟨(x+n)³⟩_c = ⟨x³⟩_c + ⟨n³⟩_c`` for independent ``x`` and ``n``, and
    the second term vanishes for any symmetric distribution — whereas the
    second moment picks up ``⟨n²⟩`` in full."""
    x = np.asarray(samples_source, float)
    n = np.asarray(samples_added, float)
    tot = x + n

    def cum3(a):
        a = a - a.mean()
        return float(np.mean(a**3))
    return {"third_cumulant_source": cum3(x), "third_cumulant_total": cum3(tot),
            "third_cumulant_added": cum3(n),
            "variance_source": float(np.var(x)), "variance_total": float(np.var(tot)),
            "third_cumulant_shift": float(cum3(tot) - cum3(x)),
            "variance_shift": float(np.var(tot) - np.var(x)),
            "scope": "finite-sample check of the cancellation; the shift falls as the sample size grows"}
