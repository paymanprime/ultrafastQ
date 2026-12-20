# SPDX-License-Identifier: MIT
"""High-gain PDC / bright-squeezed-vacuum source (Bogoliubov–Schmidt).

Generates the library's BSV drivers from first principles instead of
assuming them: joint spectral amplitude → Schmidt decomposition →
per-mode Bogoliubov squeezers → multimode Gaussian state, photon
statistics with EXPLICIT g² conventions, gain-dependent mode
narrowing, and Kern-style single-shot temporal structure.

Peer-reviewed backbone: Sharapova et al., PRA 91, 043816 (2015)
(Schmidt-mode picture of high-gain PDC); Sharapova et al., PRR 2,
013371 (2020) (beyond-fixed-shape corrections — see caveat);
Kern et al., Optica 13, 395 (2026) (single-shot femtosecond BSV pulse
structure, peer-reviewed).

* :func:`schmidt_spectrum` — double-Gaussian JSA with the ANALYTIC
  geometric Schmidt law λₙ = (1−μ)μⁿ, K = (a+b)/(2√(ab)); per-mode
  gains r_k = G√(λ_k/λ_0) and the gain-narrowed effective mode number
  M(G) = (Σn_k)²/Σn_k² (→ K at low gain, → 1 at high gain: dominant
  modes are amplified exponentially).
* :func:`bogoliubov_evolve` — ``a_out,k = cosh r_k a_k + sinh r_k b†_k``
  as exact symplectic two-mode (twin-beam) or single-mode (degenerate)
  squeezers; ⟨n_k⟩ = sinh²r_k; Schmidt pairs are pure TMSV with
  E_N = 2r_k/ln 2.
* :func:`g2_and_modenumber` — THE CONVENTION TRAP, exposed:
  ``convention="degenerate"`` (single-beam BSV): per-mode g² = 3 + 1/n̄;
  multimode exact g² = 1 + 2/M + 1/n̄_tot; bright M = 2/(g²−1).
  ``convention="twin_beam"`` (one arm): per-mode thermal g² = 2 EXACTLY;
  multimode g² = 1 + 1/M exactly (no shot term); M = 1/(g²−1).
* :func:`single_shot_pulse` / :func:`single_shot_ensemble` — stochastic
  Schmidt superposition E(t) = Σ c_k u_k(t) on Hermite–Gauss temporal
  modes, with c_k ~ CN(0, sinh²r_k) (one arm of a twin beam, the
  default) or real c_k ~ N(0, sinh²r_k) (``statistics="degenerate"``,
  single-beam BSV): per-shot durations fluctuate
  (Kern anchors: mean 27.2 fs, shot-to-shot std 5.5 fs via
  :func:`kern2026_preset`, whose converged statistics are stated
  there), and single-beam BSV's E → −E invariance gives the π-rad
  global phase ambiguity exactly.
* :func:`photons_per_pulse` — total ⟨N⟩ = Σ sinh²r_k; HHG-grade BSV
  (r₀ ≈ 15) reaches the reported 10¹²–10¹³ photons/pulse.

CAVEAT (fixed-shape Schmidt approximation): mode SHAPES are held
gain-independent here; at very high gain individual modes broaden
spectrally/angularly (PRR 2, 013371 integro-differential model). The
mode-NUMBER narrowing M(G) is captured; shape broadening is not.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from numpy.polynomial.hermite import hermval
from scipy.special import gammaln

from ..gaussian_multimode import (
    MultimodeGaussianState,
    squeezer_symplectic,
    two_mode_squeezer_symplectic,
)

# ---------------------------------------------------------------------------
# Schmidt structure of the double-Gaussian JSA
# ---------------------------------------------------------------------------

#: the Schmidt weight that the modes left out by ``schmidt_spectrum`` may hold before it warns
SCHMIDT_TRUNCATION_TOLERANCE = 1e-2


def _schmidt_spectrum_quiet(gain: float, pump_sigma: float, phasematch_sigma: float, n_modes: int) -> dict:
    """:func:`schmidt_spectrum` inside a scan of the phase-matching width: the scan's callers check the truncated
    weight of the solution they return, so its intermediate points do not warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return schmidt_spectrum(gain, pump_sigma, phasematch_sigma, n_modes)


def schmidt_spectrum(
    gain: float,
    pump_sigma: float = 1.0,
    phasematch_sigma: float = 0.25,
    n_modes: int = 40,
) -> dict:
    """Schmidt spectrum and gain-dependent mode structure of the source.

    JSA ∝ exp[−(ω_s+ω_i)²/(4σ_p²)]·exp[−(ω_s−ω_i)²/(4σ_pm²)] has the
    exact geometric Schmidt spectrum λₙ = (1−μ)μⁿ with
    μ = ((√a−√b)/(√a+√b))², a = 1/(4σ_p²), b = 1/(4σ_pm²), and
    K = (1+μ)/(1−μ) = (a+b)/(2√(ab)). Per-mode gains
    ``r_k = gain · √(λ_k/λ_0)``.

    The first ``n_modes`` modes are kept and their weights renormalized;
    the modes left out hold the weight ``μ^n_modes`` of the geometric law
    (``"truncated_weight"``). ``"schmidt_K"`` is the closed form of the
    whole law, so the kept modes reproduce it at low gain only while that
    weight is small: above 1 % (K ≳ 17 with the default 40 modes) a
    ``RuntimeWarning`` names the number of modes that keeps all but 1 %.
    One mode alone (``n_modes = 1``) is the single-mode source and does
    not warn.

    Returns
    -------
    dict
        ``"lambdas"``, ``"mu"``, ``"schmidt_K"`` (low-gain mode
        number), ``"r_k"``, ``"n_k"`` = sinh²r_k, ``"m_eff"`` —
        gain-narrowed effective mode number (Σn)²/Σn² of the kept
        modes, ``"truncated_weight"``.
    """
    a = 1.0 / (4.0 * pump_sigma**2)
    b = 1.0 / (4.0 * phasematch_sigma**2)
    mu = ((np.sqrt(a) - np.sqrt(b)) / (np.sqrt(a) + np.sqrt(b))) ** 2
    n = np.arange(n_modes)
    truncated = float(mu ** int(n_modes))
    if truncated > SCHMIDT_TRUNCATION_TOLERANCE and int(n_modes) > 1:
        needed = int(np.ceil(np.log(SCHMIDT_TRUNCATION_TOLERANCE) / np.log(mu)))
        warnings.warn(f"schmidt_spectrum: the {int(n_modes)} modes kept leave out {truncated:.1%} of the Schmidt weight "
                      f"(K = {(1.0 + mu) / (1.0 - mu):.1f}); n_modes = {needed} keeps all but "
                      f"{SCHMIDT_TRUNCATION_TOLERANCE:.0%}", RuntimeWarning, stacklevel=2)
    lam = (1.0 - mu) * mu**n
    lam = lam / lam.sum()
    r_k = gain * np.sqrt(lam / lam[0])
    n_k = np.sinh(r_k) ** 2
    m_eff = float(n_k.sum() ** 2 / np.sum(n_k**2)) if n_k.sum() > 0 \
        else float("nan")
    return {
        "lambdas": lam,
        "mu": float(mu),
        "schmidt_K": float((1.0 + mu) / (1.0 - mu)),
        "r_k": r_k,
        "n_k": n_k,
        "m_eff": m_eff,
        "truncated_weight": truncated,
        "fixed_shape_approximation": True,
    }


# ---------------------------------------------------------------------------
# Bogoliubov evolution -> multimode Gaussian state
# ---------------------------------------------------------------------------

def bogoliubov_evolve(r_k: np.ndarray,
                      kind: str = "twin_beam") -> MultimodeGaussianState:
    """Exact Bogoliubov output ``a_out = cosh r a + sinh r b†``.

    ``kind="twin_beam"``: 2K modes, Schmidt pair k = (signal_k,
    idler_k) two-mode squeezed (each pair a pure TMSV,
    E_N = 2r_k/ln 2). ``kind="degenerate"``: K single-mode squeezed
    vacua (single-beam BSV). ⟨n_k⟩ = sinh²r_k per generated mode.
    """
    from ..modes import Mode
    r_k = np.asarray(r_k, dtype=float)
    K = len(r_k)
    if kind == "twin_beam":
        st = MultimodeGaussianState.vacuum(2 * K)
        for k, r in enumerate(r_k):
            st = st.apply_symplectic(
                two_mode_squeezer_symplectic(2 * K, 2 * k, 2 * k + 1, r))
        st.modes = tuple(Mode("frequency", (k, arm), basis="schmidt", meta={"gain": float(r_k[k])})
                         for k in range(K) for arm in ("signal", "idler"))
        return st
    if kind == "degenerate":
        st = MultimodeGaussianState.vacuum(K)
        st = st.apply_symplectic(squeezer_symplectic(list(r_k)))
        st.modes = tuple(Mode("frequency", k, basis="schmidt", meta={"gain": float(r_k[k])}) for k in range(K))
        return st
    raise ValueError("kind must be 'twin_beam' or 'degenerate'")


def g2_and_modenumber(n_k: np.ndarray, convention: str) -> dict:
    """Photon statistics of the total beam — with the convention trap
    made explicit.

    ``convention="degenerate"`` (single-beam BSV: K squeezed-vacuum
    modes in ONE beam): exact ``g² = 1 + 2/M + 1/n̄_tot``, inverted
    exactly by ``M = 2/(g² − 1 − 1/n̄_tot)`` (``2/(g²−1)`` in the bright
    limit). Single mode → g² = 3 (+1/n̄).
    ``convention="twin_beam"`` (ONE arm of a twin beam: K thermal
    modes): exact ``g² = 1 + 1/M`` (NO shot term — thermal g² = 2 is
    exact); inversion ``M = 1/(g²−1)``. Single mode → g² = 2 exactly.

    M = (Σn_k)²/Σn_k² is the participation (effective Schmidt) number.
    ``"m_from_g2"`` is the exact inversion of the convention's law
    applied to its ``g²``, shot term included: it returns ``m_eff`` (a
    round trip of the convention), and the mode number of an experiment
    when its ``g²`` is read with the matching convention. Vacuum (all
    occupations zero) has no photon statistics: ``g2``, ``m_eff`` and
    ``m_from_g2`` are nan.
    """
    if convention not in ("degenerate", "twin_beam"):
        raise ValueError("convention must be 'degenerate' or "
                         "'twin_beam'")
    n_k = np.asarray(n_k, dtype=float)
    n_tot = float(n_k.sum())
    if not n_tot > 0.0:
        nan = float("nan")
        return {"g2": nan, "m_eff": nan, "n_total": n_tot, "m_from_g2": nan, "convention": convention}
    m_eff = float(n_tot**2 / np.sum(n_k**2))
    if convention == "degenerate":
        g2 = 1.0 + 2.0 / m_eff + 1.0 / n_tot
        m_from_g2 = 2.0 / (g2 - 1.0 - 1.0 / n_tot)
    else:
        g2 = 1.0 + 1.0 / m_eff
        m_from_g2 = 1.0 / (g2 - 1.0)
    return {
        "g2": float(g2),
        "m_eff": m_eff,
        "n_total": n_tot,
        "m_from_g2": float(m_from_g2),
        "convention": convention,
    }


def photons_per_pulse(r_k: np.ndarray) -> float:
    """Total mean photon number ⟨N⟩ = Σ sinh²r_k (HHG-grade BSV with
    r₀ ≈ 15 reaches ~10¹²–10¹³)."""
    return float(np.sum(np.sinh(np.asarray(r_k, dtype=float)) ** 2))


# ---------------------------------------------------------------------------
# single-shot temporal structure (Kern et al., Optica 13, 395 (2026))
# ---------------------------------------------------------------------------

def _hermite_gauss(t: np.ndarray, n: int, t0: float) -> np.ndarray:
    x = t / t0
    c = np.zeros(n + 1)
    c[n] = 1.0
    h = hermval(x, c)
    lognorm = -0.5 * (n * np.log(2.0) + gammaln(n + 1)
                      + 0.5 * np.log(np.pi)) - 0.5 * np.log(t0)
    return h * np.exp(-0.5 * x**2 + lognorm)


SHOT_STATISTICS = ("twin_beam", "degenerate")


def single_shot_pulse(
    n_k: np.ndarray,
    t_char_fs: float,
    n_time: int = 1200,
    rng: Optional[np.random.Generator] = None,
    *,
    statistics: str = "twin_beam",
) -> dict:
    """One stochastic BSV shot: E(t) = Σ_k c_k u_k(t) on Hermite–Gauss
    temporal modes of characteristic time t_char, in the bright limit.

    ``statistics`` sets the Schmidt amplitudes:

    * ``"twin_beam"`` (the default):
      complex thermal amplitudes c_k ~ CN(0, n_k), one arm of a twin beam,
      whose global phase is uniformly random;
    * ``"degenerate"``: real amplitudes c_k = √n_k ξ_k,
      ξ_k ~ N(0, 1), the anti-squeezed quadrature of each squeezed Schmidt
      mode of single-beam (degenerate) BSV, as for the degenerate
      ``drivers.BSVDriver``: the field is fixed up to its sign, E → −E, so
      the global phase is 0 or π at random.

    Kern et al. (Optica 13, 395 (2026)) measured single-beam BSV (an unseeded
    collinear, frequency-degenerate OPA; g² → 3 at the centre of the
    spectrum; a binary random phase, 0.525 ± 0.035): their pulses are the
    ``"degenerate"`` law, which the record ``kern2026`` passes.  The
    default is ``"twin_beam"``.

    Returns the complex field, intensity, FWHM-equivalent duration
    (2√(2 ln2)·RMS width), the global phase ``"global_phase_rad"`` (the
    phase of the largest amplitude, in [0, 2π): 0 or π for degenerate BSV)
    and ``"global_phase_mod_pi"`` (which is 0 for degenerate BSV: its phase
    is defined mod π — the Kern π-rad ambiguity; for twin-beam amplitudes
    it is uniform in [0, π) and carries no information).
    """
    if statistics not in SHOT_STATISTICS:
        raise ValueError(f"statistics must be one of {SHOT_STATISTICS}")
    rng = rng or np.random.default_rng()
    n_k = np.asarray(n_k, dtype=float)
    t = np.linspace(-6 * t_char_fs * np.sqrt(len(n_k)),
                    6 * t_char_fs * np.sqrt(len(n_k)), n_time)
    if statistics == "twin_beam":
        c = (rng.normal(size=len(n_k)) + 1j * rng.normal(size=len(n_k))) \
            * np.sqrt(n_k / 2.0)
    else:
        c = rng.normal(size=len(n_k)) * np.sqrt(n_k) + 0j
    E = np.zeros_like(t, dtype=complex)
    for k, ck in enumerate(c):
        E += ck * _hermite_gauss(t, k, t_char_fs)
    I = np.abs(E) ** 2
    w = I / I.sum()
    tbar = float(np.sum(w * t))
    sig = float(np.sqrt(np.sum(w * (t - tbar) ** 2)))
    phase = float(np.angle(c[np.argmax(np.abs(c))]))
    return {
        "t_fs": t,
        "field": E,
        "intensity": I,
        "duration_fs": float(2.0 * np.sqrt(2.0 * np.log(2.0)) * sig),
        "global_phase_rad": float(phase % (2 * np.pi)),
        "global_phase_mod_pi": float(phase % np.pi),
    }


def single_shot_ensemble(
    n_k: np.ndarray,
    t_char_fs: float,
    n_shots: int = 400,
    rng: Optional[np.random.Generator] = None,
    *,
    statistics: str = "twin_beam",
) -> dict:
    """Shot-to-shot duration statistics of the stochastic BSV pulse
    (:func:`single_shot_pulse`, whose ``statistics`` it passes on: the
    default ``"twin_beam"`` amplitudes are one arm of a twin beam, single-beam
    BSV is ``"degenerate"``).  The statistics of ``n_shots`` shots carry
    sampling errors of about ``std/√n`` (mean) and somewhat more than
    ``std/√(2n)`` (std; the duration law is skewed): 0.30 and 0.25 fs at 400
    shots of :func:`kern2026_preset`.

    The shots are those of :func:`single_shot_pulse` called ``n_shots`` times with ``rng`` (the same draws, in the same
    order, and the same grid, modes and estimator), computed at once on the modes evaluated once."""
    if statistics not in SHOT_STATISTICS:
        raise ValueError(f"statistics must be one of {SHOT_STATISTICS}")
    rng = rng or np.random.default_rng(0)
    n_k = np.asarray(n_k, dtype=float)
    K, n_time = len(n_k), 1200
    t = np.linspace(-6 * t_char_fs * np.sqrt(K), 6 * t_char_fs * np.sqrt(K), n_time)
    U = np.array([_hermite_gauss(t, k, t_char_fs) for k in range(K)])
    if statistics == "twin_beam":                     # per shot: its K real parts, then its K imaginary parts
        z = rng.normal(size=(int(n_shots), 2, K))
        c = (z[:, 0] + 1j * z[:, 1]) * np.sqrt(n_k / 2.0)
    else:
        c = rng.normal(size=(int(n_shots), K)) * np.sqrt(n_k) + 0j
    chunks = []
    for i in range(0, int(n_shots), 500):
        I = np.abs(c[i:i + 500] @ U) ** 2
        w = I / I.sum(axis=1, keepdims=True)
        tbar = w @ t
        sig = np.sqrt(np.sum(w * (t[None, :] - tbar[:, None]) ** 2, axis=1))
        chunks.append(2.0 * np.sqrt(2.0 * np.log(2.0)) * sig)
    durs = np.concatenate(chunks) if chunks else np.zeros(0)
    return {
        "durations_fs": durs,
        "mean_fs": float(durs.mean()),
        "std_fs": float(durs.std()),
        "relative_fluctuation": float(durs.std() / durs.mean()),
    }


def kern2026_preset(statistics: str = "twin_beam") -> dict:
    """Source parameters fitted to the Kern et al. (Optica 13, 395 (2026),
    peer-reviewed) single-shot femtosecond-BSV anchors: mean duration
    27.2 fs with shot-to-shot std 5.5 fs (relative fluctuation 0.20) over
    the 1009 single-peak spectra of 16,000 shots, retrieved phase 0 or π.

    ``statistics`` names the amplitude law of :func:`single_shot_pulse` the
    parameters are fitted for; pass the same to :func:`single_shot_ensemble`.

    * ``"twin_beam"`` (default): gain 1.6, σ_pm = 0.28 (participation number
      1.52), t_char = 13.36 fs.  With its complex (twin-beam) amplitudes it
      gives 27.75 and 6.02 fs over 3×10⁵ shots (±0.02 fs), not 27.2 and 5.5:
      it was fitted to one draw of 300 shots (27.07 and 5.41 fs), whose
      sampling errors are 0.36 and 0.29 fs (400 shots scatter
      by 0.30 and 0.25 fs; the default ``single_shot_ensemble`` call gives
      28.51 and 6.37 fs).  Its amplitude
      law is one arm of a twin beam, not the single-beam BSV that Kern et al.
      measured.
    * ``"degenerate"`` (the preset of the record ``kern2026``): the same
      source fitted with the
      real amplitudes of single-beam BSV: σ_pm = 0.558, t_char = 15.81 fs,
      27.20 and 5.47 fs over 10⁵ shots (±0.03 fs).  Its participation number,
      1.08, is below the 1.62 spectral modes Kern et al. infer, because their
      statistics are those of the 6 % of shots with single-peak spectra,
      which an unselected ensemble does not reproduce: with 1.62 modes the
      degenerate law gives a std of 8.3 fs at the same mean.
    """
    if statistics not in SHOT_STATISTICS:
        raise ValueError(f"statistics must be one of {SHOT_STATISTICS}")
    pm, t_char = (0.28, 13.36) if statistics == "twin_beam" else (0.558, 15.81)
    spec = schmidt_spectrum(gain=1.6, pump_sigma=1.0,
                            phasematch_sigma=pm, n_modes=25)
    return {
        "n_k": spec["n_k"],
        "t_char_fs": t_char,
        "m_eff": spec["m_eff"],
        "statistics": statistics,
        "phasematch_sigma": pm,
        "reference": "Optica 13, 395 (2026)",
    }


def peak_intensity_from_photons(photons: float, *, wavelength_nm: float, fwhm_fs: float, waist_um: float,
                                envelope: str = "sin2") -> float:
    """Peak intensity (W/cm²) at the focus of a pulse carrying ``photons`` photons, with intensity FWHM ``fwhm_fs`` and
    Gaussian waist ``waist_um``: I = E / [(pi w0^2 / 2) * T_eff], with T_eff = 3 tau / 8 for a sin² field envelope of
    full duration tau = FWHM / 0.3640 (the library's pulse), or FWHM * sqrt(pi / (4 ln 2)) for a Gaussian envelope.
    For a BSV pulse the photon number is the shot's, so the mean photon number gives the mean peak intensity."""
    energy = float(photons) * 1239.84193 / float(wavelength_nm) * 1.602176634e-19
    area = np.pi * (float(waist_um) * 1e-4) ** 2 / 2.0
    if envelope == "sin2":
        t_eff = 3.0 * (float(fwhm_fs) / 0.36397) / 8.0 * 1e-15
    else:
        t_eff = float(fwhm_fs) * np.sqrt(np.pi / (4 * np.log(2))) * 1e-15
    return float(energy / (area * t_eff))


def photons_for_peak_intensity(intensity_wcm2: float, *, wavelength_nm: float, fwhm_fs: float, waist_um: float,
                               envelope: str = "sin2") -> float:
    """Photons per pulse that give ``intensity_wcm2`` at the focus (inverse of :func:`peak_intensity_from_photons`)."""
    one = peak_intensity_from_photons(1.0, wavelength_nm=wavelength_nm, fwhm_fs=fwhm_fs, waist_um=waist_um,
                                      envelope=envelope)
    return float(intensity_wcm2) / one


def bright_intensity_correlations(n_k, orders=(2, 3, 4)) -> dict:
    """g^(n) = <I^n>/<I>^n of a beam made of independent single-mode squeezed vacua with mean photon numbers ``n_k``
    (degenerate BSV, bright limit). Each component is n_k chi^2_1, whose cumulants are n_k^m 2^(m-1) (m-1)!; cumulants
    add, and the moments follow from mu_n = sum_k C(n-1, k-1) K_k mu_(n-k). One mode gives (2n - 1)!! (3, 15, 105, ...)."""
    from math import comb, factorial
    n_k = np.asarray(n_k, float)
    top = int(max(orders))
    K = [0.0] + [2.0 ** (m - 1) * factorial(m - 1) * float(np.sum(n_k**m)) for m in range(1, top + 1)]
    mu = [1.0]
    for n in range(1, top + 1):
        mu.append(sum(comb(n - 1, k - 1) * K[k] * mu[n - k] for k in range(1, n + 1)))
    return {int(n): float(mu[n] / mu[1] ** n) for n in orders}


def fit_source_to_g2(g2: float, gain: float, *, pump_sigma: float = 1.0, n_modes: int = 40, orders=(2, 3, 4)) -> dict:
    """The double-Gaussian source (``schmidt_spectrum``) whose bright-limit g^(2) equals ``g2`` at the given gain:
    solves for the phase-matching width and returns it with the Schmidt number, the participation number at that gain
    and the predicted g^(n) (measured statistics through the source model). ``truncated_weight`` is the Schmidt weight
    that the ``n_modes`` modes of the solution leave out (``schmidt_spectrum`` warns above 1 %)."""
    from scipy.optimize import brentq

    def g2_of(pm):
        return bright_intensity_correlations(_schmidt_spectrum_quiet(gain, pump_sigma, pm, n_modes)["n_k"], (2,))[2]
    lo, hi = 1e-3 * pump_sigma, pump_sigma * (1 - 1e-9)
    if not (g2_of(lo) - g2) * (g2_of(hi) - g2) < 0:
        raise ValueError(f"g2 = {g2} is not reachable at gain {gain} with this joint spectral amplitude")
    pm = brentq(lambda x: g2_of(x) - g2, lo, hi, xtol=1e-12)
    sp = schmidt_spectrum(gain, pump_sigma, pm, n_modes)
    return {"phasematch_sigma": float(pm), "schmidt_K": float(sp["schmidt_K"]), "m_eff": float(sp["m_eff"]),
            "g": bright_intensity_correlations(sp["n_k"], orders), "gain": float(gain),
            "truncated_weight": float(sp["truncated_weight"])}


def calibrate_to_duration_statistics(mean_fs: float, std_fs: float, *, gain: float = 1.6, pump_sigma: float = 1.0,
                                     n_modes: int = 40, n_shots: int = 1000, seed: int = 0, n_boot: int = 200,
                                     branch: str = "few-mode", n_scan: int = 24, statistics: str = "twin_beam") -> dict:
    """Calibrate the double-Gaussian source to measured single-shot duration statistics.

    The relative fluctuation std/mean depends on the mode structure only; the mean duration is proportional to the
    characteristic time of the temporal modes. The relative fluctuation vanishes for one mode (a fixed pulse shape) and
    falls again for many modes (averaging), so it peaks in between and a measured value is in general reached on two
    branches, a few-mode one (large phase-matching width) and a many-mode one: duration statistics alone do not identify
    the source, and a measured mode number (or spectrum) has to choose. Both solutions are returned (``branches``);
    ``branch`` selects the one whose characteristic time and statistics are reported. Common random numbers (the same
    ``seed`` for every evaluation) make the relative fluctuation a smooth function of the width; the interval of the
    width is the finite-shot part of the uncertainty (bootstrap over the simulated shots; the measured statistics are
    taken as exact) and is ONE standard error, ``width ± σ_boot/|d(rel)/d(width)|``, a 68 % interval: with ``n_shots =
    600`` and the default law the few-mode branch of 27.2 / 5.5 fs is sigma_pm = 0.319 ± 0.020, and the width that
    reproduces the anchors with 20,000 shots, 0.336, lies within one standard error. ``statistics`` is
    passed to :func:`single_shot_ensemble`: ``"twin_beam"`` (the default) or ``"degenerate"``, the single-beam BSV that
    Kern et al. measured. The law decides the branches: 27.2 / 5.5 fs is reached at 1.09 and 7.9 effective modes with
    the real amplitudes of the degenerate law (16,000 shots), and near 1.36 and 3.4 with twin-beam amplitudes (4000
    shots). The source keeps ``n_modes`` Schmidt modes at every width (the same random numbers at every point need one
    number of modes); each branch reports the Schmidt weight they leave out (``truncated_weight``), below 1 % on the
    whole scan with the default 40."""
    from scipy.optimize import brentq
    target = float(std_fs) / float(mean_fs)

    def stats_at(pm, t_char=1.0):
        sp = _schmidt_spectrum_quiet(gain, pump_sigma, pm, n_modes)
        ens = single_shot_ensemble(sp["n_k"], t_char, n_shots=int(n_shots), rng=np.random.default_rng(int(seed)),
                                   statistics=statistics)
        return ens, sp

    def rel(pm):
        return stats_at(pm)[0]["relative_fluctuation"]
    grid = pump_sigma * np.geomspace(0.03, 0.97, int(n_scan))
    vals = np.array([rel(x) for x in grid]) - target
    roots = [brentq(lambda x: rel(x) - target, grid[k], grid[k + 1], xtol=1e-6)
             for k in range(len(grid) - 1) if vals[k] * vals[k + 1] < 0]
    if not roots:
        raise ValueError(f"relative fluctuation {target:.3f} is not reached at gain {gain} (maximum {vals.max() + target:.3f})")
    branches = []
    for pm in roots:
        ens1, _ = stats_at(pm)
        sp = schmidt_spectrum(gain, pump_sigma, pm, n_modes)        # warns when the branch's modes are truncated
        t_char = float(mean_fs) / ens1["mean_fs"]
        ens = single_shot_ensemble(sp["n_k"], t_char, n_shots=int(n_shots), rng=np.random.default_rng(int(seed)),
                                   statistics=statistics)
        d = ens["durations_fs"]
        rng = np.random.default_rng(int(seed) + 1)
        boot = np.array([(lambda x: x.std() / x.mean())(d[rng.integers(0, d.size, d.size)]) for _ in range(int(n_boot))])
        dpm = 1e-3 * pump_sigma
        slope = (rel(pm + dpm) - rel(pm - dpm)) / (2 * dpm)
        half = float(np.std(boot) / abs(slope)) if slope != 0 else float("nan")
        branches.append({"phasematch_sigma": float(pm), "phasematch_sigma_interval": (float(pm - half), float(pm + half)),
                         "t_char_fs": t_char, "m_eff": float(sp["m_eff"]), "schmidt_K": float(sp["schmidt_K"]),
                         "mean_fs": ens["mean_fs"], "std_fs": ens["std_fs"], "relative_fluctuation": ens["relative_fluctuation"],
                         "n_k": sp["n_k"], "truncated_weight": float(sp["truncated_weight"])})
    branches.sort(key=lambda b: b["phasematch_sigma"])          # many-mode first, few-mode last
    if branch not in ("few-mode", "many-mode"):
        raise ValueError("branch must be few-mode or many-mode")
    chosen = branches[-1] if branch == "few-mode" else branches[0]
    return {**chosen, "gain": float(gain), "branch": branch, "branches": branches, "identifiable": len(branches) == 1,
            "n_shots": int(n_shots)}
