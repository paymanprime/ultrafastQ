# SPDX-License-Identifier: MIT
"""Leaky cavities with unwanted noise: wanted output coupling and unwanted absorption on an equal footing
(Semenov, Vasylyev, Vogel, Khanbekyan & Welsch, Phys. Rev. A 74, 033803 (2006); the same bookkeeping is what the
modified Langevin-noise formalism of macroscopic QED formalizes for material absorption and radiative leakage).

A cavity mode that leaks through its coupling mirror at rate κ_out and is absorbed or scattered at rate κ_abs sees
two reservoirs, each with its own Langevin noise tied to its own damping by the fluctuation–dissipation relation.
Three consequences carry most of the practical weight, and each is exact here:

* **Noise currents on an equal footing.**  With thermal occupations n_out and n_abs, the steady-state photon number
  of the mode is the *rate-weighted* average (κ_out n_out + κ_abs n_abs)/κ with κ = κ_out + κ_abs — neither bath is
  privileged (:func:`rate_weighted_occupation`), and a Lindblad generator with one pair of jump operators per bath
  reproduces it (`benchmarks.identities`).
* **On resonance the leaky cavity is a beam splitter.**  The input–output relation at zero detuning is
  a_out = r a_in + t b_in with r = (κ_out − κ_abs)/κ and t = 2√(κ_out κ_abs)/κ, and |r|² + |t|² = 1: the unwanted
  port behaves exactly as the extra beam-splitter input of the paper's replacement scheme
  (:func:`resonant_scattering`, :func:`resonant_channel`).
* **Unwanted loss caps the squeezing of the outgoing field.**  For a degenerate parametric oscillator below
  threshold (pump parameter x) the output quadrature spectra are S_±(ω) = 1 ± 4ηx/[(1 ∓ x)² + (2ω/κ)²] with the
  escape efficiency η = κ_out/κ, so the best achievable squeezing is 1 − η at threshold — the intracavity field can
  be strongly squeezed while the field that leaves carries only what the coupling mirror lets out
  (:func:`opo_output_spectrum`).  Unwanted losses of the same order as the wanted ones, which the paper notes are
  typical of high-Q optical cavities, cap the output at 3 dB.

The full-wave Green's-function machinery of the Langevin-noise papers (non-Markovian, dispersive, collective) is not
reproduced; this module carries the single-mode Markovian content that those treatments reduce to."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def escape_efficiency(kappa_out: float, kappa_abs: float) -> float:
    """η = κ_out / (κ_out + κ_abs): the fraction of intracavity photons that leave through the coupling mirror."""
    k = float(kappa_out) + float(kappa_abs)
    return float(kappa_out) / k if k > 0 else 0.0


def rate_weighted_occupation(rates: Sequence[float], occupations: Sequence[float]) -> dict:
    """Steady-state photon number of a mode damped into several thermal reservoirs: Σ κ_j n_j / Σ κ_j.  Each bath's
    noise enters with the weight of its own damping — absorption and leakage on an equal footing."""
    k = np.asarray(rates, float)
    n = np.asarray(occupations, float)
    total = float(k.sum())
    return {"occupation": float(np.dot(k, n) / total) if total > 0 else 0.0, "total_rate": total,
            "weights": k / total if total > 0 else np.zeros_like(k)}


def resonant_scattering(kappa_out: float, kappa_abs: float, *, detuning: float = 0.0) -> dict:
    """Input–output amplitudes of the two-port cavity, a_out = r a_in + t b_in, with
    r(Δ) = [(κ_out − κ_abs)/2 + iΔ] / [κ/2 − iΔ] and t(Δ) = √(κ_out κ_abs) / [κ/2 − iΔ]; unitary at every Δ."""
    ko, ka = float(kappa_out), float(kappa_abs)
    k = ko + ka
    den = 0.5 * k - 1j * float(detuning)
    r = (0.5 * (ko - ka) + 1j * float(detuning)) / den
    t = np.sqrt(ko * ka) / den
    return {"r": complex(r), "t": complex(t), "reflectivity": float(abs(r) ** 2),
            "absorptivity": float(abs(t) ** 2), "unitarity": float(abs(r) ** 2 + abs(t) ** 2)}


def resonant_channel(kappa_out: float, kappa_abs: float, *, n_abs: float = 0.0):
    """The resonant two-port cavity as a library Gaussian loss channel of transmissivity |r|² whose environment
    carries the absorption bath's occupation — the beam-splitter replacement scheme made explicit.  The reflection
    amplitude r = (κ_out − κ_abs)/κ is negative for an under-coupled cavity: the channel then turns the reflected
    field by π (X = r·1), which the covariance does not see and the mean does."""
    from .gaussian import GaussianChannel
    sc = resonant_scattering(kappa_out, kappa_abs)
    loss = GaussianChannel.loss([sc["reflectivity"]], thermal=float(n_abs))
    if sc["r"].real >= 0.0:
        return loss
    return GaussianChannel(-loss.X, loss.Y, loss.d, modes=loss.modes, name="loss")


def output_quadrature_variance(input_variance: float, kappa_out: float, kappa_abs: float, *,
                               n_abs: float = 0.0) -> float:
    """Quadrature variance (vacuum = ½) of the field reflected on resonance: |r|² V_in + |t|² (n_abs + ½)."""
    sc = resonant_scattering(kappa_out, kappa_abs)
    return float(sc["reflectivity"] * float(input_variance) + sc["absorptivity"] * (float(n_abs) + 0.5))


def opo_output_spectrum(pump_parameter: float, omega_over_kappa: np.ndarray | float, *, eta: float = 1.0) -> dict:
    """Output quadrature spectra of a degenerate parametric oscillator below threshold, normalized to shot noise:
    S_±(ω) = 1 ± 4ηx / [(1 ∓ x)² + (2ω/κ)²] (Collett–Gardiner), with the escape efficiency η."""
    x = float(pump_parameter)
    w = np.asarray(omega_over_kappa, float)
    s_minus = 1.0 - 4.0 * float(eta) * x / ((1.0 + x) ** 2 + (2.0 * w) ** 2)
    s_plus = 1.0 + 4.0 * float(eta) * x / ((1.0 - x) ** 2 + (2.0 * w) ** 2)
    return {"S_minus": s_minus, "S_plus": s_plus, "squeezing_db": -10 * np.log10(np.maximum(s_minus, 1e-300)),
            "threshold_limit": 1.0 - float(eta)}


def intracavity_squeezing(pump_parameter: float) -> dict:
    """Intracavity quadrature variances of the same oscillator, relative to vacuum: 1/(1 + x) and 1/(1 − x) — the
    intracavity field is never squeezed by more than 3 dB, while an ideal output can approach perfect squeezing."""
    x = float(pump_parameter)
    v_minus = 1.0 / (1.0 + x)
    return {"relative_minus": v_minus, "relative_plus": 1.0 / (1.0 - x) if x < 1 else np.inf,
            "squeezing_db": float(-10 * np.log10(v_minus))}


def squeezing_bandwidth(pump_parameter: float, *, eta: float = 1.0) -> float:
    """Half-width (in units of κ) at which the output squeezing S_− falls to half its zero-frequency depth:
    ω_½ = (1 + x)/2 · κ, set by the cavity linewidth and independent of the escape efficiency."""
    return float((1.0 + float(pump_parameter)) / 2.0)


__all__ = ["escape_efficiency", "intracavity_squeezing", "opo_output_spectrum", "output_quadrature_variance",
           "rate_weighted_occupation", "resonant_channel", "resonant_scattering", "squeezing_bandwidth"]
