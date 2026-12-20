# SPDX-License-Identifier: MIT
"""Strong-field ionization driven by bright squeezed vacuum.

Anchor: **Jiang et al., Nature 654, 356 (2026)** (arXiv:2604.05783) — nonlinear tunnelling ionization of sodium
vapour boosted by BSV, measured by angular-streaking photoelectron momentum spectra against a 70 fs / 1580 nm
coherent reference: a BSV pulse of 300 nJ average energy ionizes like a coherent pulse of 7.1 μJ, a more than
twenty-fold quantum boost at fixed average energy, tunable through the driver's correlation function.  Companion
preprints implemented alongside it: strong-field ionization of atoms with BSV (arXiv:2604.06703), interferometrically
enhanced asymmetry (arXiv:2604.12646), photon erasure by above-threshold ionization (arXiv:2605.31160) and anomalous
Autler--Townes splitting in resonant multiphoton ionization (arXiv:2606.07324).

The mechanism is one the library already carries in two places, and this module joins them.  A strongly nonlinear
rate samples the *whole* intensity distribution of the driver, so the yield is ⟨Γ(I)⟩ rather than Γ(⟨I⟩)
(`strong_field.intensity_ensemble_rate`), and BSV has by far the widest distribution of any bright source
(`bsv_source`).  For gamma-distributed intensity of shape M (M temporal/spatial modes; M = 1 is single-mode thermal,
M → ∞ is coherent) and a rate Γ ∝ Iⁿ,

    ⟨Iⁿ⟩ / ⟨I⟩ⁿ = Γ(M + n) / (Γ(M) Mⁿ),        effective-intensity ratio = [⟨Iⁿ⟩/⟨I⟩ⁿ]^{1/n},

which is n! at M = 1 and 1 as M → ∞.  The measured boost is therefore a *measurement of the driver's statistics*:
:func:`infer_mode_number` inverts it.  Doing that on the published 23.7-fold ratio returns a mode number well below
one — thermal statistics cannot produce a boost that large — which is consistent with the heavy-tailed BSV photon
statistics the library already records (`bsv_source.heavy_tail`, Pareto exponent 1.31, g⁽²⁾ = 3).  That same tail
carries a warning this module surfaces rather than hides: with an exponent that low, *every* moment of order ≥ 1
diverges, so a boost computed from the measured tail is set by the truncation, not by the fit
(:func:`heavy_tail_boost_validity`).

The phase side uses the conserved-quadrature picture of a BSV driver (`qhhg.bsv_driven_tls`): in the infinite-photon
limit the emitter sees the classical field of one rotated quadrature p with the vacuum's Gaussian weight, so
  * any observable odd in the field averages to zero — a photoelectron asymmetry vanishes under pure BSV driving
    unless a phase reference is interfered in.  Singh, Rook, Rivera-Dean & Figueira de Morisson Faria
    (arXiv:2604.12646) use exactly that geometry, a strong coherent driver with a weak BSV second colour, and find
    asymmetries orders of magnitude above a classical field of comparable intensity; :func:`asymmetry_under_bsv`
    reproduces the mechanism by averaging the tunnelling asymmetry over the fluctuating amplitude instead of the
    deterministic one of the same root-mean-square;
  * the Autler--Townes splitting is √2 Ω_R |p|.  Unconditioned it is half-normal — root-mean-square exactly the
    coherent Rabi frequency Ω_R but *peaked at zero*, so the doublet becomes one broadened line.  Conditioned on an
    ATI order n the absorption weight |E|^{2n} tilts the branch distribution to the high-field tail, giving a mean
    splitting √2 Ω_R Γ(n+1)/Γ(n+½) and a root-mean-square Ω_R √(2n+1) that *grow with the order*, against the
    order-independent splitting of a coherent driver — the anomaly reported by Zhang et al. (arXiv:2606.07324).
Above-threshold ionization removes photons from the driver, which acts on the BSV mode as photon subtraction
(:func:`ati_photon_erasure`): one subtracted photon turns squeezed vacuum into a state with better than 0.99 fidelity
to an odd cat over the useful squeezing range."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln


def intensity_moment_ratio(order: float, modes: float = 1.0) -> float:
    """⟨Iⁿ⟩/⟨I⟩ⁿ for gamma-distributed intensity of shape ``modes``: Γ(M+n)/(Γ(M) Mⁿ); n! for single-mode thermal."""
    n, m = float(order), float(modes)
    return float(np.exp(gammaln(m + n) - gammaln(m) - n * np.log(m)))


def quantum_boost(order: float, modes: float = 1.0) -> dict:
    """Yield boost ⟨Iⁿ⟩/⟨I⟩ⁿ of a rate Γ ∝ Iⁿ and the equivalent *effective-intensity* ratio (the factor by which a
    coherent driver's intensity must be raised to match the BSV yield at equal average intensity)."""
    ratio = intensity_moment_ratio(order, modes)
    return {"order": float(order), "modes": float(modes), "yield_boost": ratio,
            "effective_intensity_ratio": float(ratio ** (1.0 / float(order))),
            "note": "gamma intensity statistics; M = 1 thermal, M -> infinity coherent"}


def infer_mode_number(effective_intensity_ratio: float, order: float, *, bracket=(1e-3, 1e4)) -> dict:
    """Invert the boost: the mode number M whose gamma statistics reproduce a measured effective-intensity ratio at a
    given nonlinearity.  M < 1 means the driver is *super-thermal* — no thermal or coherent source can do it."""
    target = float(effective_intensity_ratio) ** float(order)

    def f(m):
        return np.log(intensity_moment_ratio(order, m)) - np.log(target)

    lo, hi = bracket
    if f(lo) * f(hi) > 0:
        return {"modes": float("nan"), "order": float(order), "ratio": float(effective_intensity_ratio),
                "note": "no gamma mode number reproduces this ratio in the bracket"}
    m = float(brentq(f, lo, hi, xtol=1e-10))
    return {"modes": m, "order": float(order), "ratio": float(effective_intensity_ratio),
            "super_thermal": bool(m < 1.0),
            "note": "M < 1: beyond thermal statistics, consistent with the measured heavy-tailed BSV photon distribution"
                    if m < 1.0 else "M >= 1: thermal or narrower statistics suffice"}


def effective_intensity(rate_law: Callable[[float], float], mean_intensity: float, *, modes: float = 1.0,
                        n_nodes: int = 160, bracket=(1e-6, 1e6)) -> dict:
    """Numerically: average an arbitrary rate law over the gamma intensity distribution (the library's own
    `ensembles.gauss_gamma_nodes` quadrature through `strong_field.intensity_ensemble_rate`) and solve
    Γ(I_eff) = ⟨Γ(I)⟩ for the coherent intensity that would match it."""
    from ..ensembles.core import gauss_gamma_nodes
    from . import intensity_ensemble_rate
    ens = gauss_gamma_nodes(float(modes), float(mean_intensity), int(n_nodes))
    res = intensity_ensemble_rate(rate_law, ens)
    target = res["ensemble_rate"]

    def f(x):
        return float(rate_law(x)) - target

    lo, hi = float(mean_intensity) * bracket[0], float(mean_intensity) * bracket[1]
    i_eff = float(brentq(f, lo, hi, xtol=1e-12 * hi)) if f(lo) * f(hi) < 0 else float("nan")
    return {"mean_intensity": float(mean_intensity), "ensemble_rate": res["ensemble_rate"],
            "coherent_rate": res["coherent_rate"], "yield_boost": res["boost"], "effective_intensity": i_eff,
            "effective_intensity_ratio": i_eff / float(mean_intensity), "modes": float(modes)}


def heavy_tail_boost_validity(exponent: float = 1.31, order: float = 1.0) -> dict:
    """Whether the boost of an order-n process is defined for the *measured* heavy-tailed BSV photon distribution:
    the moment of order n of a power law with exponent β exists only for β > n + 1, and the measured β ≈ 1.31 fails
    that for every n ≥ 1.  A finite boost from such a fit is set by the truncation, not by the data."""
    from ..bsv_source.heavy_tail import moment_existence
    me = moment_existence(float(exponent), int(np.ceil(order)))
    return {"exponent": float(exponent), "order": float(order), "moment_exists": bool(me["exists"]),
            "tail_index": me["tail_index"], "reason": me["reason"],
            "boost_is_cutoff_set": not bool(me["exists"])}


# ------------------------------------------------------------------ the phase side: one conserved quadrature

def local_nonlinearity(rate_law: Callable[[float], float], intensity: float, *, rel: float = 1e-4) -> float:
    """Effective nonlinearity n_eff = d ln Γ / d ln I of an arbitrary rate law at a working intensity: the order of
    the power law that a tunnelling or multiphoton rate looks like locally, and the order that sets its boost."""
    i0 = float(intensity)
    h = rel * i0
    return float((np.log(rate_law(i0 + h)) - np.log(rate_law(i0 - h))) / (np.log(i0 + h) - np.log(i0 - h)))


def _quadrature_nodes(n_nodes: int = 96):
    """Gauss--Hermite nodes and weights for the vacuum marginal of the conserved quadrature, |⟨p|0⟩|² = e^{−p²}/√π."""
    from scipy.special import roots_hermite
    x, w = roots_hermite(int(n_nodes))
    return x, w / np.sqrt(np.pi)


def asymmetry_under_bsv(asymmetry_law: Callable[[float], float], rabi: float, *, reference_amplitude: float = 0.0,
                        n_nodes: int = 96) -> dict:
    """A photoelectron asymmetry (any function of the instantaneous field amplitude) averaged over the BSV driver's
    conserved quadrature, in the bichromatic geometry of arXiv:2604.12646: a coherent driver of amplitude
    ``reference_amplitude`` plus a weak BSV component whose amplitude is √2 Ω_R p with p Gaussian.

    Two things follow.  With no coherent reference the field distribution is even, so an odd asymmetry law averages
    to exactly zero — BSV alone cannot steer electrons.  With a reference, the comparison that matters is against a
    *classical* second colour of the same root-mean-square amplitude, whose sign alternates between half cycles:
    ``classical_asymmetry`` is that ½[A(d+Ω_R) + A(d−Ω_R)] average.  For a strongly nonlinear law the Gaussian tail
    of the BSV amplitude dominates and the ratio ``enhancement`` runs to orders of magnitude."""
    p, w = _quadrature_nodes(n_nodes)
    field = np.sqrt(2.0) * float(rabi) * p + float(reference_amplitude)
    vals = np.array([float(asymmetry_law(e)) for e in field])
    mean = float(np.dot(w, vals))
    rms = float(np.sqrt(np.dot(w, vals**2)))
    d, om = float(reference_amplitude), float(rabi)
    classical = 0.5 * (float(asymmetry_law(d + om)) + float(asymmetry_law(d - om)))
    return {"asymmetry": mean, "rms_asymmetry": rms, "reference_amplitude": d,
            "classical_asymmetry": classical, "rms_field": om,
            "enhancement": float(mean / classical) if classical != 0 else float("inf"),
            "visibility": float(abs(mean) / rms) if rms > 0 else 0.0,
            "note": "BSV alone is phase-symmetric; the enhancement is against a classical second colour of the same rms amplitude"}


def autler_townes_bsv(rabi: float, *, order: int = 0, n_grid: int = 600) -> dict:
    """Distribution of Autler--Townes splittings under BSV driving, conditioned on the ATI order.

    Each branch of the conserved quadrature splits by s = √2 Ω_R |p| with p Gaussian.  Detecting an order-n
    above-threshold peak weights the branches by the n-photon absorption probability ∝ |E|^{2n}, so the conditional
    density is ∝ s^{2n} e^{−s²/c²} with c = √2 Ω_R.  Closed forms follow:

        ⟨s⟩_n = c Γ(n+1)/Γ(n+½),     ⟨s²⟩_n^{1/2} = c √(n+½) = Ω_R √(2n+1),     mode = c √n  (zero at n = 0).

    At n = 0 that is the half-normal law — same root-mean-square as the coherent doublet but peaked at zero — and the
    splitting then grows with the order, against a coherent driver whose splitting is order-independent
    (arXiv:2606.07324)."""
    n = int(order)
    c = np.sqrt(2.0) * float(rabi)
    mean = float(c * np.exp(gammaln(n + 1) - gammaln(n + 0.5)))
    rms = float(c * np.sqrt(n + 0.5))
    grid = np.linspace(0.0, 6.0 * max(float(rabi), 1e-12) * np.sqrt(n + 1), int(n_grid))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_d = 2 * n * np.log(np.where(grid > 0, grid, 1.0)) - (grid / c) ** 2 if c > 0 else np.zeros_like(grid)
    density = np.exp(log_d - log_d.max()) if c > 0 else np.zeros_like(grid)
    if n == 0:
        density[0] = np.exp(-0.0)
    else:
        density[0] = 0.0
    norm = np.trapezoid(density, grid)
    density = density / norm if norm > 0 else density
    return {"order": n, "mean_splitting": mean, "rms_splitting": rms, "coherent_splitting": float(rabi),
            "mode_splitting": float(c * np.sqrt(n)), "grid": grid, "density": density,
            "peaks_at_zero": bool(n == 0), "mean_over_rabi": mean / float(rabi) if rabi else float("nan"),
            "rms_over_rabi": rms / float(rabi) if rabi else float("nan"),
            "note": "conditional on the ATI order: the coherent driver's splitting does not depend on it"}


# ------------------------------------------------------------------ ATI as photon subtraction

def _squeezed_vacuum_amplitudes(r: float, n_max: int) -> np.ndarray:
    """Amplitudes c_n of single-mode squeezed vacuum with the phase chosen so that every even amplitude is positive:
    c_{2m} = (tanh r)^m √((2m)!) / (2^m m! √cosh r)."""
    c = np.zeros(int(n_max) + 1)
    t, ch = np.tanh(float(r)), np.cosh(float(r))
    for m in range(0, int(n_max) // 2 + 1):
        log = m * np.log(t) + 0.5 * gammaln(2 * m + 1) - m * np.log(2.0) - gammaln(m + 1) - 0.5 * np.log(ch)
        c[2 * m] = np.exp(log)
    return c


def _cat_amplitudes(alpha: float, n_max: int, parity: str = "odd") -> np.ndarray:
    n = np.arange(int(n_max) + 1)
    with np.errstate(divide="ignore"):
        log = n * np.log(abs(alpha)) - 0.5 * gammaln(n + 1)
    c = np.exp(log) * (np.sign(alpha) ** n)
    c[n % 2 == (0 if parity == "odd" else 1)] = 0.0
    return c / np.linalg.norm(c)


def ati_photon_erasure(r: float, *, subtracted: int = 1, n_max: int = 400) -> dict:
    """Above-threshold ionization removes photons from the driving mode, acting on it as photon subtraction
    (arXiv:2605.31160).  Subtracting k photons from squeezed vacuum, c_n → √(n!/(n−k)!) c_n on |n−k⟩, leaves a state
    of definite parity; for k = 1 it is an odd cat to better than 1% over the useful squeezing range, so ATI heralds
    cat states.  Returns the heralded amplitudes, the best-fit cat amplitude and the fidelity."""
    k = int(subtracted)
    c = _squeezed_vacuum_amplitudes(float(r), int(n_max))
    n = np.arange(c.size)
    amp = np.zeros_like(c)
    if k:
        w = np.exp(0.5 * (gammaln(n + 1) - gammaln(np.maximum(n - k, 0) + 1)))
        amp[: c.size - k] = (c * w)[k:]
    else:
        amp = c.copy()
    norm = np.linalg.norm(amp)
    amp = amp / max(norm, 1e-300)
    parity = "odd" if k % 2 else "even"
    grid = np.linspace(0.05, 6.0, 600)
    fid = np.array([float(np.dot(amp, _cat_amplitudes(a, int(n_max), parity))) ** 2 for a in grid])
    j = int(np.argmax(fid))
    mean_n = float(np.dot(amp**2, n))
    return {"amplitudes": amp, "subtracted": k, "parity": parity, "cat_alpha": float(grid[j]),
            "cat_fidelity": float(fid[j]), "mean_photon_number": mean_n, "norm_squared": float(norm**2),
            "note": "for k = 1 the norm squared is the driver's mean photon number sinh^2 r, so the subtraction "
                    "probability follows the BSV brightness"}


__all__ = ["asymmetry_under_bsv", "ati_photon_erasure", "autler_townes_bsv", "effective_intensity",
           "heavy_tail_boost_validity", "infer_mode_number", "intensity_moment_ratio", "local_nonlinearity",
           "quantum_boost"]
