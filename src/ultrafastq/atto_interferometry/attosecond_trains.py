# SPDX-License-Identifier: MIT
"""Attosecond pulse trains shot by shot under a fluctuating driver.

**Emission times.** In the classical picture, an electron born at phase phi_b of a field E0 cos(omega t) returns at
phi_r with the kinetic energy 2 Up g(phi_r) (g peaks at 1.585, the 3.17 Up cutoff). On the short branch (returns
before the cutoff's) g rises monotonically, so harmonic Omega is emitted at

    t_e(Omega) = g_short^{-1}((Omega - Ip) / 2 Up) / omega,

measured from the field maximum. The attochirp dt_e/dOmega = 1 / (2 Up omega g'(phi_r)) scales exactly as 1/I at fixed
Omega - Ip relative to Up. The phase of harmonic q follows by integration, phi_q = int t_e dOmega.

**A shot.** Short-trajectory phases at the shot's intensity, and their sum over one period of the train (a half-cycle
for odd orders) centred on the harmonics' mean emission time, E(t) = sum_q a_q exp(-i(q omega t - phi_q)). From
|E(t)|^2: the timing (the intensity centroid), the duration (FWHM), the peak and the burst energy (the integral over
the period, period x sum_q a_q^2). The amplitudes a_q are a flat plateau by default: phase matching selects the short
trajectories and leaves a smooth plateau. Argon H13-H25 at 1.5e14 W/cm^2 gives a burst of 184.5 as at half maximum (the
Fourier limit of these harmonics is 170 as) on a pedestal that the uncompensated attochirp spreads over the emission
times, 1.19-1.63 fs after the field maximum. A single-atom SFA
spectrum (``amplitude_fn``: the peaks of :func:`~ultrafastq.semiclassical.sfa.sfa_dipole_spectrum` at the orders, 8
cycles) still carries the short-long interference, which makes adjacent orders differ by orders of magnitude; its
bursts are as short (191 as for H13-H25, 209 as for H11-H25, against 184.5 and 213.7 as for the flat plateau). The
half-maximum crossings are interpolated between the window's samples.
:func:`train_profile` returns |E(t)|^2 on the window.

**Statistics over a driver law** (:func:`train_statistics`): the means and standard deviations of timing and duration
over the shots, each weighted by the energy of its train (what a detector integrates), and the mean peak.
* Stronger shots emit a given harmonic earlier on the short branch (a smaller g^{-1} at a smaller (Omega - Ip)/2Up).
* Their attochirp is smaller, so their bursts are shorter.

Harmonics above a shot's cutoff are dropped from that shot. Long trajectories are taken as removed by phase matching.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Optional, Sequence

import numpy as np

__all__ = ["short_branch", "emission_time", "attochirp", "shot_train", "train_profile", "train_statistics"]

_AU_I = 3.50944758e16


@lru_cache(maxsize=4)
def short_branch(n: int = 20001) -> tuple:
    """(g, phi_r) on the short branch: the return phase phi_r (radians after the field maximum) against
    g = E_kin/(2 Up), from the birth phase phi_b in (0, phi_b at the cutoff)."""
    from scipy.optimize import brentq
    pb = np.linspace(1e-4, 0.5 * np.pi - 1e-4, int(n))
    pr = np.empty_like(pb)
    for i, b in enumerate(pb):                                      # x(phi) = cos(phi) - cos(b) + (phi - b) sin(b) = 0
        f = lambda p, b=b: np.cos(p) - np.cos(b) + (p - b) * np.sin(b)   # noqa: E731
        lo, hi = b + 1e-6, b + 2 * np.pi
        grid = np.linspace(lo, hi, 400)
        v = f(grid)
        k = np.nonzero(np.sign(v[1:]) * np.sign(v[:-1]) < 0)[0]
        pr[i] = brentq(f, grid[k[0]], grid[k[0] + 1]) if k.size else np.nan
    g = (np.sin(pr) - np.sin(pb)) ** 2                              # E_kin / 2Up with A = -(E0/omega) sin
    ok = np.isfinite(pr)
    pb, pr, g = pb[ok], pr[ok], g[ok]
    ic = int(np.argmax(g))                                          # the cutoff: births before it are the long branch
    gs, prs = g[ic:][::-1], pr[ic:][::-1]                           # short branch: births after the cutoff's, g rising with phi_r
    order = np.argsort(prs)
    return gs[order], prs[order]


def emission_time(omega_q: np.ndarray, intensity_wcm2: float, Ip: float, omega: float) -> np.ndarray:
    """t_e of harmonics with photon energies ``omega_q`` (a.u.) on the short branch; nan above the cutoff."""
    g, pr = short_branch()
    up = float(intensity_wcm2) / _AU_I / (4 * omega**2)
    x = (np.asarray(omega_q, float) - Ip) / (2 * up)
    return np.where((x >= g.min()) & (x <= g.max()), np.interp(x, g, pr) / omega, np.nan)


def attochirp(omega_q: np.ndarray, intensity_wcm2: float, Ip: float, omega: float) -> np.ndarray:
    """dt_e/dOmega on the short branch (a.u. of time per a.u. of energy)."""
    oq = np.asarray(omega_q, float)
    h = 1e-4
    return (emission_time(oq + h, intensity_wcm2, Ip, omega) - emission_time(oq - h, intensity_wcm2, Ip, omega)) / (2 * h)


def _burst(amplitude_fn: Optional[Callable], orders: Sequence[int], intensity_wcm2: float, Ip: float, omega: float,
           n_t: int) -> tuple:
    """The step :func:`shot_train` and :func:`train_profile` share: ``(summary, t, P)``, the summary dict of
    :func:`shot_train`, the window's time grid ``t`` (a.u. from the field maximum) and the intensity ``P = |E(t)|^2`` on
    it; ``t`` and ``P`` are None for an empty shot (fewer than two harmonics below the cutoff).

    For integer orders the sum over the harmonics is one discrete Fourier transform: on the window's grid t_k = t_0 +
    k period/n_t the phase q omega t_k is q omega t_0 + 2 pi (q/d) k/n_t for orders spaced by d, so E(t_k) is, up to a
    phase common to the orders, the transform of the amplitudes a_q exp(i(phi_q - q omega t_0)) placed at (q - q_min)/d.
    Other orders are summed term by term."""
    q = np.asarray(orders, float)
    oq = q * omega
    te = emission_time(oq, intensity_wcm2, Ip, omega)
    keep = np.isfinite(te)
    if keep.sum() < 2:
        return ({"timing": np.nan, "fwhm": np.nan, "peak": 0.0, "energy": 0.0, "period": np.nan, "n_harmonics": int(keep.sum()),
                 "window": (np.nan, np.nan)}, None, None)
    oq, te, qk = oq[keep], te[keep], q[keep]
    amp = (np.ones(int(keep.sum())) if amplitude_fn is None
           else np.sqrt(np.maximum(np.asarray(amplitude_fn(intensity_wcm2), float)[keep], 0.0)))
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (te[1:] + te[:-1]) * np.diff(oq))])   # phi_q = int t_e dOmega
    step = int(np.gcd.reduce(np.abs(np.diff(np.sort(np.round(qk).astype(int))))))
    period = 2.0 * np.pi / (max(step, 1) * omega)
    w2 = amp ** 2
    centre = float(np.sum(w2 * te) / np.sum(w2)) if np.sum(w2) > 0 else float(np.mean(te))
    n_t = int(n_t)
    t = centre + np.linspace(-0.5 * period, 0.5 * period, n_t, endpoint=False)
    if step >= 1 and np.array_equal(qk, np.round(qk)):
        coefficients = np.zeros(n_t, complex)
        np.add.at(coefficients, np.round((qk - qk.min()) / step).astype(int) % n_t, amp * np.exp(1j * (phi - oq * t[0])))
        P = np.abs(np.fft.fft(coefficients)) ** 2
    else:
        P = np.abs((amp[None, :] * np.exp(-1j * (np.outer(t, oq) - phi[None, :]))).sum(axis=1)) ** 2
    k = int(np.argmax(P))
    half = 0.5 * P[k]
    above = np.nonzero(P >= half)[0]
    # the half-maximum crossings interpolated between the grid's samples
    i0, i1 = int(above[0]), int(above[-1])
    left = t[i0] if i0 == 0 else t[i0 - 1] + (half - P[i0 - 1]) / (P[i0] - P[i0 - 1]) * (t[i0] - t[i0 - 1])
    right = t[i1] if i1 == t.size - 1 else t[i1] + (P[i1] - half) / (P[i1] - P[i1 + 1]) * (t[i1 + 1] - t[i1])
    return ({"timing": float(np.sum(t * P) / np.sum(P)), "fwhm": float(right - left), "peak": float(P[k]),
             "energy": float(np.sum(P) * period / n_t), "period": float(period),
             "n_harmonics": int(keep.sum()), "window": (float(t[0]), float(t[-1]))}, t, P)


def shot_train(amplitude_fn: Optional[Callable], orders: Sequence[int], intensity_wcm2: float, Ip: float, omega: float, n_t: int = 2048) -> dict:
    """The burst of one shot over one period of the train: timing (intensity centroid, a.u. from the field maximum),
    FWHM, peak, energy, and the window (``window``: its start and end, a.u.). ``amplitude_fn(I)`` returns the harmonic
    intensities S_q(I) at ``orders``; None is the flat plateau.

    The period (``period``, a.u.) is 2 pi / (d omega) for orders spaced by d (pi/omega for the odd orders: one burst per
    half-cycle), and the window is centred on the harmonics' mean emission time (weighted by their intensities), so that
    it holds one whole burst. ``energy`` is the burst's energy, the integral of |E(t)|^2 over the period (in a.u. of time
    times the units of S_q): period x sum_q S_q over the orders below the shot's cutoff, for the flat plateau the period
    times their number. ``peak`` is the largest |E(t)|^2 on the window. An empty shot (fewer than two harmonics below its
    cutoff) has energy 0 and a NaN timing, FWHM, period and window. :func:`train_profile` returns the intensity on the
    window as well."""
    return _burst(amplitude_fn, orders, intensity_wcm2, Ip, omega, n_t)[0]


def train_profile(amplitude_fn: Optional[Callable], orders: Sequence[int], intensity_wcm2: float, Ip: float, omega: float,
                  n_t: int = 2048) -> dict:
    """The intensity in time of the burst of one shot, computed by the step of :func:`shot_train`.

    E(t) = sum_q a_q exp(-i(q omega t - phi_q)) over the orders below the shot's cutoff, with the short-branch phases
    phi_q = int t_e dOmega and the amplitudes a_q = sqrt(S_q(I)) of ``amplitude_fn`` (1 for the flat plateau, None).

    Returns
    -------
    dict
        ``"t"``: the ``n_t`` times of the window (a.u., measured from the field maximum: the time origin of the timing),
        one period of the train centred on the harmonics' mean emission time, ``endpoint=False``, so that
        ``"window"`` is ``(t[0], t[-1])``; ``"intensity"``: |E(t)|^2 on ``t`` (in the units of S_q: the flat plateau
        has a_q = 1); and the keys of :func:`shot_train` (``"timing"``, ``"fwhm"``, ``"peak"``, ``"energy"``,
        ``"period"``, ``"n_harmonics"``, ``"window"``), equal to its values bit for bit. An empty shot (fewer than two
        harmonics below its cutoff) has empty ``"t"`` and ``"intensity"``, as :func:`shot_train` has a NaN timing and
        window for it.
    """
    summary, t, P = _burst(amplitude_fn, orders, intensity_wcm2, Ip, omega, n_t)
    if t is None:
        t, P = np.empty(0), np.empty(0)
    return {"t": t, "intensity": P, **summary}


def train_statistics(amplitude_fn: Optional[Callable], orders: Sequence[int], mean_wcm2: float, Ip: float, omega: float, *, n_modes: float = 1.0,
                     n_shots: int = 384, tail: float = 1e-5, shots: bool = False) -> dict:
    """Means and standard deviations of the burst timing and FWHM, and the mean peak, over the M-mode BSV law
    (quadrature in the probability, geometric in the tail). Shots with fewer than two harmonics below their cutoff are
    counted as empty (no burst) and reported.

    The quadrature: ``n_shots // 2`` probabilities p spaced evenly in [1e-4, 0.5) and ``n_shots // 2`` geometrically
    in 1 - p from 0.5 down to ``tail``, the shot intensities their quantiles of the law, and each shot the weight
    ``gradient(p)`` normalized to sum 1 over all the shots (the probability below p = 1e-4 and above 1 - ``tail`` is not
    sampled; the normalization spreads it over the shots). Empty shots enter ``probability_empty`` (the sum of their
    weights) and nothing else.

    The weights of the statistics: ``timing_mean``, ``timing_std``, ``fwhm_mean`` and ``fwhm_std`` weight each non-empty
    shot by its quadrature weight times the energy its train radiates per unit time, the burst energy over the period
    (``energy / period`` of :func:`shot_train`, the sum of S_q over the orders below the shot's cutoff: for the flat
    plateau their number), renormalized over the non-empty shots. A detector that integrates the trains of many shots
    weights their bursts so; for orders of one spacing every shot has the same period and the weight is the burst
    energy. ``peak_mean`` weights the non-empty shots by their quadrature weight alone.

    The timing and the weight jump where a harmonic crosses a shot's cutoff, so the jitter converges slowly with the
    number of shots: single-mode BSV on argon H13-H25 at 1.5e14 W/cm^2 (I_p = 0.579, omega = 0.057 a.u.) gives 131.0,
    138.3, 136.7, 137.2, 138.7 and 138.0 as at 48, 96, 192, 384, 768 and 1536 shots.

    ``shots=True`` adds ``"shots"``: arrays over the shots, in the order of their probabilities (rising intensity),
    ``"intensity_wcm2"``, ``"timing"`` and ``"fwhm"`` (a.u., as :func:`shot_train` returns them), ``"peak"``,
    ``"energy"`` and ``"period"`` (of :func:`shot_train`), ``"weight"`` (the quadrature weight above),
    ``"energy_weight"`` (the weight of the shot in the timing and FWHM statistics, summing to 1; 0 for an empty shot),
    ``"n_harmonics"`` (the orders below the shot's cutoff, as :func:`shot_train` counts them) and ``"empty"`` (bool: a
    shot without a burst, whose timing is NaN and peak 0: fewer than two harmonics below its cutoff, or
    ``amplitude_fn`` intensities that all vanish). The other keys are the same with and without it.
    """
    from ..ensembles.estimators import GammaIntensityLaw
    law = GammaIntensityLaw(float(mean_wcm2), float(n_modes))
    qq = np.geomspace(float(tail), 0.5, int(n_shots) // 2)
    p = np.concatenate([np.linspace(1e-4, 0.5, int(n_shots) // 2, endpoint=False), (1 - qq)[::-1]])
    w = np.gradient(p)
    w = w / w.sum()
    I = law.ppf(p)
    rows = [shot_train(amplitude_fn, orders, float(i), Ip, omega) for i in I]
    tim = np.array([r["timing"] for r in rows])
    dur = np.array([r["fwhm"] for r in rows])
    pk = np.array([r["peak"] for r in rows])
    en = np.array([r["energy"] for r in rows])
    per = np.array([r["period"] for r in rows])
    ok = np.isfinite(tim)
    wo = w[ok] / w[ok].sum()
    we = np.zeros_like(w)
    we[ok] = w[ok] * en[ok] / per[ok]                               # the energy of the shot's train per unit time
    we = we / we.sum()

    def stats(x, ww):
        m = float(ww @ x)
        return m, float(np.sqrt(max(ww @ (x - m) ** 2, 0.0)))
    tm, ts = stats(tim[ok], we[ok])
    dm, ds = stats(dur[ok], we[ok])
    out = {"timing_mean": tm, "timing_std": ts, "fwhm_mean": dm, "fwhm_std": ds, "peak_mean": float(wo @ pk[ok]),
           "probability_empty": float(np.sum(w[~ok])), "intensities": I.tolist(), "timing": tim.tolist(), "fwhm": dur.tolist()}
    if shots:
        out["shots"] = {"intensity_wcm2": np.array(I, float), "timing": tim.copy(), "fwhm": dur.copy(), "peak": pk.copy(),
                        "energy": en.copy(), "period": per.copy(), "weight": w.copy(), "energy_weight": we,
                        "n_harmonics": np.array([int(r["n_harmonics"]) for r in rows]), "empty": ~ok}
    return out
