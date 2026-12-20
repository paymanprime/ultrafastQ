# SPDX-License-Identifier: MIT
"""Realistic detector models.

All detectors act on photon-number distributions (or spectra) and return
the distribution of what is recorded, so that every witness and
certification of the library can be evaluated with detector
imperfections:

* :class:`ClickDetector` — efficiency, dark-count probability per gate,
  afterpulsing (an extra click in the next gate with probability p_ap
  after a click), dead time (a click blinds the next ``dead_gates`` gates)
  and timing jitter (mis-assignment between adjacent time bins).
  :func:`multiplexed_clicks` gives the click-number distribution of a
  spatially multiplexed array with dark counts and afterpulsing.
* :class:`PNRDetector` — photon-number-resolving detector (TES/SNSPD-like)
  with efficiency and a Gaussian resolution in photon-number units
  (stochastic assignment matrix).
* :class:`EMCCDCamera` — gain-register statistics: an electron produces a
  Gamma-distributed output with mean gain g and variance g² (excess noise
  factor 2), plus Gaussian read noise; thresholded photon counting and the
  effective quantum efficiency for shot-noise measurements.
* :class:`XUVDetector` — MCP or photodiode response per harmonic order:
  energy-dependent quantum efficiency, gain and gain noise.
* :class:`Spectrometer` — Gaussian instrument resolution and a spectral
  filter.  :func:`filtered_mode_number_svd` gives the effective Schmidt-
  mode number of a multimode field after spectral filtering from the SVD
  of the filtered joint spectral amplitude (re-orthogonalized modes);
  :func:`filtered_mode_number`, from the transmissions of the unfiltered
  Hermite–Gauss modes, ``M_eff = (Σ λ_k t_k)² / Σ (λ_k t_k)²``, is its
  low-filtering approximation and is kept for that purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.special import comb
from scipy.stats import binom, norm
from scipy.stats import gamma as gamma_dist


def _thin(pn: np.ndarray, eta: float) -> np.ndarray:
    """Binomial thinning of a photon-number distribution by the efficiency ``eta`` (the binomial weights from
    ``scipy.stats.binom``, finite for any length of ``pn``)."""
    pn = np.asarray(pn, float)
    n = len(pn)
    out = np.zeros(n)
    for m in range(n):
        ks = np.arange(m, n)
        out[m] = np.sum(pn[m:] * binom.pmf(m, ks, eta))
    return out


# ---------------------------------------------------------------------------
# click detectors
# ---------------------------------------------------------------------------

@dataclass
class ClickDetector:
    efficiency: float = 0.5
    dark_count_prob: float = 0.0        # probability of a dark click per gate
    afterpulse_prob: float = 0.0        # probability of an afterpulse in the gate following a click
    dead_gates: int = 0                 # gates blinded after a click (dead time / gate spacing)
    jitter_sigma: float = 0.0           # timing jitter in units of the bin width

    def click_probability(self, pn: np.ndarray) -> float:
        """P(click) for one gate: 1 − (1 − p_dark) Σ_n P(n)(1−η)^n."""
        pn = np.asarray(pn, float)
        n = np.arange(len(pn))
        return float(1.0 - (1.0 - self.dark_count_prob) * np.sum(pn * (1 - self.efficiency) ** n))

    def bin_mixing_matrix(self, n_bins: int) -> np.ndarray:
        """Probability that a photon of bin i is recorded in bin j (Gaussian
        timing jitter in bin units); rows sum to one."""
        if self.jitter_sigma <= 0:
            return np.eye(n_bins)
        M = np.zeros((n_bins, n_bins))
        for i in range(n_bins):
            edges = np.arange(n_bins + 1) - 0.5 - i
            cdf = norm.cdf(edges / self.jitter_sigma)
            M[i] = np.diff(cdf)
            M[i, 0] += cdf[0]
            M[i, -1] += 1 - cdf[-1]
        return M

    def time_binned_clicks(self, pn_bins: Sequence[np.ndarray], rng: Optional[np.random.Generator] = None,
                           n_shots: int = 10000, jitter_on_clicks: bool = False) -> dict:
        """Monte-Carlo click record over consecutive gates with dead time,
        afterpulsing and jitter; ``pn_bins`` is the per-gate photon-number
        distribution.  Returns the click rate per gate of the record
        (``click_rate``, with dead time, afterpulsing and jitter), the click
        probability of each gate alone, without them (``ideal_click_rate``),
        and the jitter's ``mixing_matrix``.

        Jitter redistributes *photons* between bins before the click
        threshold (:class:`ultrafastq.povm.JitterChannel`); ``jitter_on_clicks``
        mixes the thresholded click probabilities instead, which understates
        the click rate of bright bins."""
        rng = np.random.default_rng(0) if rng is None else rng
        n_bins = len(pn_bins)
        M = self.bin_mixing_matrix(n_bins)
        p_click_ideal = np.array([self.click_probability(p) for p in pn_bins])
        if jitter_on_clicks or self.jitter_sigma <= 0:
            # photons mis-assigned between bins act on the arrival probability
            p_click = np.clip(M.T @ (p_click_ideal - self.dark_count_prob) + self.dark_count_prob, 0, 1)
        else:
            from ..povm.distributions import JitterChannel, thin
            jittered = JitterChannel(M).on([thin(np.asarray(p, float), self.efficiency) for p in pn_bins])
            unit = type(self)(efficiency=1.0, dark_count_prob=self.dark_count_prob)
            p_click = np.array([unit.click_probability(p) for p in jittered])
        clicks = np.zeros(n_bins)
        for _ in range(n_shots):
            dead = 0
            after = False
            for b in range(n_bins):
                if dead > 0:
                    dead -= 1
                    continue
                fired = rng.random() < p_click[b] or (after and rng.random() < self.afterpulse_prob)
                after = False
                if fired:
                    clicks[b] += 1
                    dead = self.dead_gates
                    after = True
        return {"click_rate": clicks / n_shots, "ideal_click_rate": p_click_ideal,
                "mixing_matrix": M}


def multiplexed_clicks(pn: np.ndarray, n_detectors: int, detector: ClickDetector,
                       afterpulse_mode: str = "next_gate") -> dict:
    """Click-number distribution of an N-fold spatially multiplexed array:
    photons are thinned by the efficiency and split uniformly, each silent
    detector fires with the dark-count probability, and afterpulses are
    handled by a two-gate record:

    * ``afterpulse_mode="next_gate"`` (default): a detector that clicked in
      gate 1 fires in gate 2 with probability p_ap; the witness ``Q_B`` is
      evaluated on gate 1 only, so afterpulsing does not contaminate it
      (the gate-2 histogram is returned for completeness).  Approximation
      of the gate-2 histogram: the afterpulsing detectors are treated as
      occupied and the gate-2 photon clicks are redistributed over the
      remaining detectors by truncating the click distribution; photons
      that land on an occupied detector are not explicitly discarded.
      The effect on the gate-2 statistics is second order in p_ap;
    * ``afterpulse_mode="effective_dark"``: gates are integrated, so an
      afterpulse of the previous gate adds to the dark-count probability of
      the current one, ``p_dark,eff = p_dark + p_ap·p_click``, with
      ``p_click`` the probability that the same detector clicked in the
      previous gate (the mean number of clicks without afterpulses over N:
      first order in p_ap); ``Q_B`` is evaluated on this contaminated
      single-gate histogram.

    Histograms are always of length N + 1, so ``Q_B`` is well defined.  The
    probability that m photons fire k of the N detectors is built photon by
    photon (the next photon lands on one of the k detectors already hit or on
    one of the N − k others), which stays finite and positive for any length
    of ``pn``.
    """
    pn = np.asarray(pn, float)
    n_max = len(pn) - 1
    N = int(n_detectors)
    P_k_given_m = np.zeros((n_max + 1, N + 1))
    P_k_given_m[0, 0] = 1.0
    hit = np.arange(N + 1)
    for m in range(n_max):
        P_k_given_m[m + 1] = P_k_given_m[m] * hit / N                        # on a detector already hit
        P_k_given_m[m + 1, 1:] += P_k_given_m[m, :-1] * (N - hit[:-1]) / N   # on a new one
    pm = _thin(pn, detector.efficiency)
    pk_photons = pm @ P_k_given_m
    ks = np.arange(N + 1)

    def add_dark(pk, pd):
        out = np.zeros(N + 1)
        for k in range(N + 1):
            for d in range(N - k + 1):
                out[k + d] += pk[k] * comb(N - k, d) * pd**d * (1 - pd) ** (N - k - d)
        return out

    def stats(pk):
        mean = float((ks * pk).sum())
        var = float((ks**2 * pk).sum() - mean**2)
        qb = float(N * var / (mean * (N - mean)) - 1.0) if 0 < mean < N else float("nan")
        return mean, var, qb
    pd = detector.dark_count_prob
    pa = detector.afterpulse_prob
    if afterpulse_mode == "next_gate":
        pk1 = add_dark(pk_photons, pd)
        # gate 2: each gate-1 click afterpulses with probability p_ap (on a detector that is
        # otherwise silent), plus photons and dark counts of gate 2
        pk2 = np.zeros(N + 1)
        for k1 in range(N + 1):
            for a in range(k1 + 1):
                p_after = comb(k1, a) * pa**a * (1 - pa) ** (k1 - a)
                # the a afterpulsing detectors are occupied; the remaining N−a detectors see the gate-2 photons
                pk2_given = pk_photons if a == 0 else np.concatenate([np.zeros(a), pk_photons[: N + 1 - a]])
                pk2 += pk1[k1] * p_after * pk2_given
        pk2 = add_dark(pk2 / max(pk2.sum(), 1e-300), pd)
        mean, var, qb = stats(pk1)
        mean2, var2, qb2 = stats(pk2)
        return {"pk": pk1, "mean_clicks": mean, "var_clicks": var, "q_binomial": qb,
                "pk_gate2": pk2, "q_binomial_gate2": qb2, "afterpulse_mode": afterpulse_mode}
    if afterpulse_mode == "effective_dark":
        p_click = stats(add_dark(pk_photons, pd))[0] / N                 # one detector's click probability without afterpulses
        pd_eff = min(pd + pa * p_click, 1.0)                             # per-detector effective dark-count probability
        pk = add_dark(pk_photons, pd_eff)
        mean, var, qb = stats(pk)
        return {"pk": pk, "mean_clicks": mean, "var_clicks": var, "q_binomial": qb,
                "effective_dark_count_prob": pd_eff, "afterpulse_mode": afterpulse_mode}
    raise ValueError("afterpulse_mode must be 'next_gate' or 'effective_dark'")


# ---------------------------------------------------------------------------
# PNR, EMCCD, XUV detectors
# ---------------------------------------------------------------------------

@dataclass
class PNRDetector:
    efficiency: float = 0.9
    resolution_sigma: float = 0.3       # photon-number resolution (Gaussian, in photons)

    def assignment_matrix(self, n_max: int) -> np.ndarray:
        A = np.zeros((n_max + 1, n_max + 1))
        for n in range(n_max + 1):
            if self.resolution_sigma <= 0:
                A[n, n] = 1.0
                continue
            edges = np.arange(n_max + 2) - 0.5
            cdf = norm.cdf((edges - n) / self.resolution_sigma)
            A[n] = np.diff(cdf)
            A[n, 0] += cdf[0]
            A[n, -1] += 1 - cdf[-1]
        return A

    def measured_distribution(self, pn: np.ndarray) -> np.ndarray:
        pm = _thin(pn, self.efficiency)
        return pm @ self.assignment_matrix(len(pn) - 1)

    def misassignment_probability(self, n_max: int) -> float:
        A = self.assignment_matrix(n_max)
        return float(1.0 - np.mean(np.diag(A)))


@dataclass
class EMCCDCamera:
    gain: float = 100.0
    read_noise_e: float = 3.0
    quantum_efficiency: float = 0.9

    def output_distribution(self, pn: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
        """Output (ADU) distribution: Σ_m P(m) Gamma(m, g) ⊛ N(0, σ_read)."""
        pm = _thin(pn, self.quantum_efficiency)
        out = pm[0] * norm.pdf(x_grid, 0.0, self.read_noise_e)
        dx = x_grid[1] - x_grid[0]
        for m in range(1, len(pm)):
            if pm[m] <= 0:
                continue
            g = gamma_dist.pdf(x_grid, a=m, scale=self.gain)
            g = np.convolve(g, norm.pdf(x_grid - x_grid.mean(), 0, self.read_noise_e), mode="same") * dx
            out += pm[m] * g
        return out

    def statistics(self, pn: np.ndarray) -> dict:
        """Mean and variance of the output and the effective quantum
        efficiency for shot-noise measurements: the gain register's excess
        noise factor F² = 2 halves the information, η_eff = η/2 (plus read
        noise)."""
        pm = _thin(pn, self.quantum_efficiency)
        n = np.arange(len(pm))
        mean_m = float((n * pm).sum())
        var_m = float((n**2 * pm).sum() - mean_m**2)
        mean = self.gain * mean_m
        var = self.gain**2 * (var_m + mean_m) + self.read_noise_e**2      # Var(Gamma) = m g² adds g²⟨m⟩
        fano_out = var / (self.gain * mean) if mean > 0 else float("nan")
        eta_eff = self.quantum_efficiency / (2.0 + self.read_noise_e**2 / (self.gain**2 * max(mean_m, 1e-12)))
        return {"mean_adu": mean, "var_adu": var, "excess_noise_factor": 2.0,
                "fano_output": fano_out, "effective_qe_shot_noise": float(eta_eff)}

    def thresholded_click_probability(self, pn: np.ndarray, threshold_adu: float) -> float:
        x = np.linspace(-5 * self.read_noise_e, self.gain * (len(pn) + 5), 4001)
        out = self.output_distribution(pn, x)
        return float(np.trapezoid(out[x > threshold_adu], x[x > threshold_adu]))


@dataclass
class XUVDetector:
    kind: str = "MCP"                   # "MCP" or "photodiode"
    gain: float = 1e4
    gain_noise_rel: float = 0.5         # relative std of the single-photon gain (MCP pulse-height distribution)

    def quantum_efficiency(self, photon_ev: np.ndarray) -> np.ndarray:
        E = np.asarray(photon_ev, float)
        if self.kind == "MCP":
            # typical MCP QE: ~0.1 at 10 eV rising to ~0.5 around 30–100 eV then falling: a log-normal of width 1
            # (0.10 at 10 eV, 0.39 at 30, 0.50 at 60, 0.44 at 100)
            return 0.5 * np.exp(-((np.log(E) - np.log(60.0)) ** 2) / 2.0)
        # photodiode (e.g. AXUV): QE ~ E/3.65 eV electrons per photon (silicon pair energy)
        return E / 3.65

    def signal(self, photon_numbers: np.ndarray, photon_ev: np.ndarray) -> dict:
        n = np.asarray(photon_numbers, float)
        qe = self.quantum_efficiency(photon_ev)
        mean = self.gain * qe * n
        var = self.gain**2 * qe * n * (1.0 + self.gain_noise_rel**2)
        return {"mean": mean, "var": var, "qe": qe, "snr": mean / np.sqrt(np.maximum(var, 1e-300))}


# ---------------------------------------------------------------------------
# spectrometer and filtering
# ---------------------------------------------------------------------------

@dataclass
class Spectrometer:
    resolution_sigma: float = 0.1       # Gaussian resolution (same units as the frequency axis)
    filter_center: Optional[float] = None
    filter_width: Optional[float] = None   # Gaussian filter rms width

    def apply(self, freqs: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
        f = np.asarray(freqs, float)
        s = np.asarray(spectrum, float).copy()
        if self.filter_center is not None and self.filter_width is not None:
            s = s * np.exp(-0.5 * ((f - self.filter_center) / self.filter_width) ** 2)
        if self.resolution_sigma > 0:
            df = f[1] - f[0]
            k = np.arange(-int(5 * self.resolution_sigma / df) - 1, int(5 * self.resolution_sigma / df) + 2) * df
            kern = np.exp(-0.5 * (k / self.resolution_sigma) ** 2)
            kern /= kern.sum()
            s = np.convolve(s, kern, mode="same")
        return s


def filtered_mode_number(schmidt_weights: Sequence[float], mode_width: float, filter_width: float,
                         n_grid: int = 4001) -> dict:
    """Effective mode number of a multimode field whose Schmidt modes are
    Hermite–Gauss frequency modes of width ``mode_width`` (rms of the
    fundamental) after a Gaussian intensity filter of rms width
    ``filter_width``: ``t_k = ∫|HG_k(ω)|² F(ω) dω`` and
    ``M_eff = (Σ λ_k t_k)² / Σ (λ_k t_k)²`` (weights λ_k normalized to Σλ = 1).
    Without a filter this is the Schmidt number 1/Σλ_k²."""
    lam = np.asarray(schmidt_weights, float)
    lam = lam / lam.sum()
    w = np.linspace(-10 * mode_width, 10 * mode_width, n_grid)
    F = np.exp(-0.5 * (w / filter_width) ** 2) if np.isfinite(filter_width) else np.ones_like(w)
    from numpy.polynomial.hermite import hermval
    t = np.zeros(len(lam))
    x = w / mode_width
    for k in range(len(lam)):
        c = np.zeros(k + 1)
        c[k] = 1.0
        hg = hermval(x, c) * np.exp(-x**2 / 2)
        hg2 = hg**2 / np.trapezoid(hg**2, w)
        t[k] = np.trapezoid(hg2 * F, w)
    lt = lam * t
    return {"transmissions": t, "M_eff": float(lt.sum() ** 2 / np.sum(lt**2)),
            "M_unfiltered": float(1.0 / np.sum(lam**2)), "transmitted_fraction": float(lt.sum())}


def filtered_mode_number_svd(jsa: np.ndarray, omega: np.ndarray, filter_width: float, filter_center: float = 0.0,
                             filter_width_idler: Optional[float] = None, filter_center_idler: Optional[float] = None) -> dict:
    """Effective Schmidt-mode number after spectral filtering from the SVD
    of the *filtered* joint spectral amplitude ``F′ = √T_s(ω_s) √T_i(ω_i) ⊙ F``
    with Gaussian intensity transmissions ``T = exp[−(ω − ω_c)²/(2σ²)]`` on
    the signal (and, if given, idler) arm.  The filtered modes are the
    singular vectors of F′ — re-orthogonalized, unlike the transmissions of
    the unfiltered modes used by :func:`filtered_mode_number`, which is the
    low-filtering limit of this result.  Returns the mode number
    ``K′ = 1/Σλ_k′⁴`` (weights normalized), the unfiltered K, the
    transmitted fraction ``‖F′‖²/‖F‖²`` and the Schmidt weights."""
    F = np.asarray(jsa, complex)
    w = np.asarray(omega, float)
    Ts = np.exp(-((w - filter_center) ** 2) / (2 * filter_width**2)) if np.isfinite(filter_width) else np.ones_like(w)
    if filter_width_idler is None:
        Ti = np.ones_like(w)
    else:
        ci = filter_center if filter_center_idler is None else filter_center_idler
        Ti = np.exp(-((w - ci) ** 2) / (2 * filter_width_idler**2))
    Fp = np.sqrt(Ts)[:, None] * F * np.sqrt(Ti)[None, :]
    sv0 = np.linalg.svd(F, compute_uv=False)
    sv = np.linalg.svd(Fp, compute_uv=False)
    lam0 = sv0**2 / np.sum(sv0**2)
    lam = sv**2 / np.sum(sv**2)
    return {"M_eff": float(1.0 / np.sum(lam**2)), "M_unfiltered": float(1.0 / np.sum(lam0**2)),
            "transmitted_fraction": float(np.sum(np.abs(Fp) ** 2) / np.sum(np.abs(F) ** 2)),
            "schmidt_weights": lam, "schmidt_weights_unfiltered": lam0}
