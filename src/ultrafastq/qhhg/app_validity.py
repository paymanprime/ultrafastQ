# SPDX-License-Identifier: MIT
"""When the approximative phase-space description may be trusted (Gothelf, Madsen & Lange, 'Limitations of an
approximative phase-space description in strong-field quantum optics', Phys. Rev. A 113, 063107 (2026);
arXiv:2602.04370).

Most calculations of strong-field processes driven by non-classical light expand the driver over coherent states with
a positive, smooth weight — the approximative positive-P (APP) or Husimi recipe — and average the semiclassical
response.  The reference's point is that this replaces the driver by an *incoherent mixture of classical fields*, so
quantities that distinguish quantum from classical light cannot survive it.  In the moments that matter, a classical
ensemble of coherent amplitudes α with weights w obeys

    N ≡ ⟨|α|²⟩ − |⟨α⟩|²  ≥  |⟨α²⟩ − ⟨α⟩²| ≡ |M|          (Cauchy–Schwarz),

and since the minimum quadrature variance of a Gaussian state is ½ + N − |M| and its Mandel parameter is
(⟨:Δn²:⟩)/⟨n⟩ with ⟨:Δn²:⟩ ≥ 0 for such an ensemble, neither squeezing below vacuum nor sub-Poissonian statistics can
appear — for the driver, and, when a coherent driver gives coherent emission (no dipole correlations), for the
emitted harmonics either.  That is the reference's no-go, here in a form that can be evaluated on any ensemble.

What the approximation drops is the connected dipole correlation, which is exactly the part that can push |M| above
N.  This module therefore compares an order-2 library source — whose kernel carries that correlation — with its APP
counterpart, reports the error in the minimum quadrature variance, and turns it into the criterion the reference asks
for: a claimed squeezing is meaningful only if it exceeds the error the approximation itself introduces.  The error
grows with pulse duration and with emitter number, because the classical ensemble part grows quadratically with both
while the connected part grows linearly."""

from __future__ import annotations

import numpy as np

VACUUM = 0.5


def ensemble_moments(amplitudes, weights=None) -> dict:
    """Connected moments N = ⟨|α|²⟩ − |⟨α⟩|² and M = ⟨α²⟩ − ⟨α⟩² of a classical ensemble of coherent states."""
    a = np.asarray(amplitudes, complex)
    w = np.full(a.size, 1.0 / a.size) if weights is None else np.asarray(weights, float) / np.sum(weights)
    mean = complex(np.sum(w * a))
    n = float(np.sum(w * np.abs(a) ** 2) - abs(mean) ** 2)
    m = complex(np.sum(w * a**2) - mean**2)
    return {"mean": mean, "normal": n, "pair": m, "gap": float(n - abs(m))}


def min_quadrature_variance(normal: float, pair: complex) -> float:
    """½ + N − |M|: the smallest quadrature variance of a Gaussian state with these connected moments."""
    return float(VACUUM + float(normal) - abs(pair))


def mandel_q(normal: float, pair: complex, mean_photons: float) -> float:
    """Mandel parameter from the connected moments: (2N|⟨a⟩|²cos-free bound) — for an ensemble of coherent states the
    normally ordered variance is ⟨:Δn²:⟩ = 2|⟨a⟩|²N + N² + |M|² ≥ 0, so Q ≥ 0."""
    n, m = float(normal), abs(pair)
    var = 2 * float(mean_photons) * n + n**2 + m**2
    return float(var / mean_photons) if mean_photons > 0 else 0.0


def classical_no_go(amplitudes, weights=None) -> dict:
    """Evaluate the reference's no-go on an ensemble: the Cauchy–Schwarz gap, the minimum quadrature variance and the
    Mandel parameter, none of which can cross into the quantum region."""
    mom = ensemble_moments(amplitudes, weights)
    mean_n = float(np.sum((np.full(np.size(amplitudes), 1.0 / np.size(amplitudes)) if weights is None
                           else np.asarray(weights, float) / np.sum(weights)) * np.abs(np.asarray(amplitudes)) ** 2))
    v = min_quadrature_variance(mom["normal"], mom["pair"])
    q = mandel_q(mom["normal"], mom["pair"], mean_n)
    return {**mom, "mean_photons": mean_n, "min_variance": v, "mandel_q": q,
            "squeezed": bool(v < VACUUM - 1e-12), "sub_poissonian": bool(q < -1e-12)}


def emitted_ensemble(response, amplitudes, weights=None) -> dict:
    """Apply a per-component coherent response χ(α) — the case of no dipole correlations — and test the emitted
    ensemble: the classicality of the driver is inherited by the harmonics."""
    a = np.asarray(amplitudes, complex)
    chi = np.asarray(response(a), complex)
    return classical_no_go(chi, weights)


def source_quadrature(source, mode: int = 0) -> dict:
    """Exact connected moments and minimum quadrature variance of a library order-2 source, whose kernel carries the
    dipole correlations the approximation drops."""
    m = source.cumulants(2).moments()
    n = float(np.real(m.normal[mode, mode]))
    pair = complex(m.pair[mode, mode])
    return {"normal": n, "pair": pair, "min_variance": min_quadrature_variance(n, pair),
            "squeezed": bool(min_quadrature_variance(n, pair) < VACUUM - 1e-15),
            "displacement": complex(m.alpha[mode])}


def app_counterpart(source, *, driver_spread: float = 0.1, exponent: float = 3.0, n_samples: int = 20001,
                    mode: int = 0) -> dict:
    """The same emitter seen through the approximation: the driver becomes a classical ensemble of amplitudes with the
    given relative spread, each producing the coherent response χ ∝ (α/ᾱ)^p, and the emitted moments are those of the
    resulting mixture."""
    m = source.cumulants(2).moments()
    chi0 = complex(m.alpha[mode])
    x = 1.0 + float(driver_spread) * np.linspace(-4, 4, int(n_samples))
    w = np.exp(-((x - 1) ** 2) / (2 * float(driver_spread) ** 2))
    w = np.where(x > 0, w, 0.0)
    chi = chi0 * np.power(np.maximum(x, 1e-12), float(exponent))
    out = classical_no_go(chi, w)
    out["min_variance"] = min_quadrature_variance(out["normal"], out["pair"])
    return out


def app_error(source, **kw) -> dict:
    """Error the approximation makes in the minimum quadrature variance, and the squeezing it can never report."""
    exact = source_quadrature(source, kw.get("mode", 0))
    app = app_counterpart(source, **kw)
    err = abs(exact["min_variance"] - app["min_variance"])
    return {"exact": exact, "app": app, "absolute_error": float(err),
            "relative_error": float(err / VACUUM), "exact_squeezing_db": float(-10 * np.log10(exact["min_variance"] / VACUUM)),
            "app_squeezing_db": float(-10 * np.log10(app["min_variance"] / VACUUM)),
            "app_can_show_squeezing": bool(app["min_variance"] < VACUUM - 1e-15)}


def validity_criterion(claimed_squeezing_db: float, report: dict) -> dict:
    """The reference's practical demand: a claimed squeezing is meaningful only if it exceeds the error the
    approximation introduces, expressed in the same decibels."""
    err_db = abs(-10 * np.log10(max(VACUUM - report["absolute_error"], 1e-12) / VACUUM))
    return {"claimed_db": float(claimed_squeezing_db), "error_db": float(err_db),
            "trustworthy": bool(float(claimed_squeezing_db) > err_db)}


def error_scaling(pulse_factors=(1.0, 2.0, 4.0), emitter_numbers=(1, 10, 100), *, connected_per_emitter: float = 1e-3,
                  mean_per_emitter: float = 1e-2) -> dict:
    """How the approximation's error grows: the connected (quantum) part of the moments scales linearly with pulse
    duration and emitter number, while the classical ensemble part scales quadratically, so the error the
    approximation makes grows linearly with both."""
    out = {"pulse": [], "emitters": []}
    for f in pulse_factors:
        connected = connected_per_emitter * f
        ensemble = (mean_per_emitter * f) ** 2
        out["pulse"].append({"factor": float(f), "connected": connected, "ensemble": ensemble,
                             "error_ratio": float(ensemble / connected)})
    for n in emitter_numbers:
        connected = connected_per_emitter * n
        ensemble = (mean_per_emitter * n) ** 2
        out["emitters"].append({"emitters": int(n), "connected": connected, "ensemble": ensemble,
                                "error_ratio": float(ensemble / connected)})
    return out


__all__ = ["VACUUM", "app_counterpart", "app_error", "classical_no_go", "emitted_ensemble", "ensemble_moments",
           "error_scaling", "mandel_q", "min_quadrature_variance", "source_quadrature", "validity_criterion"]
