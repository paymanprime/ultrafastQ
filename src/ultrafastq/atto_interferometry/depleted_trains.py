# SPDX-License-Identifier: MIT
"""Attosecond pulse trains shot by shot with depletion.

The trains of :mod:`atto_interferometry.attosecond_trains` take the classical short-branch emission times at a shot's
peak intensity over one half-cycle, with a flat plateau.  Here every shot is the depleted single-atom response over
its whole sin^2 pulse, from the quantum orbits (:mod:`semiclassical.quantum_orbit_sfa`): the radiated amplitude of the
short branch D_s(Omega) (the long orbits taken as removed by phase matching), filtered to the band of orders
[q_lo - 1/2, q_hi + 1/2] with cos^2 edges half an order wide, gives the XUV field over the pulse as an analytic signal,

    E_xuv(t) = (1/pi) int_0^inf dOmega F(Omega) D_s(Omega) e^{i Omega t}.

**Per shot** (:func:`depleted_shot_train`).  The pulse is cut into half-cycle windows centred on the reference phase
phi_ref (the classical short-branch emission phase of the band's centre at a reference intensity, measured from each
crest omega t = k pi of the cos carrier).  In each window: the burst energy int |E|^2 dt, its centroid and FWHM.  The
delay of a burst is its centroid minus (k pi + phi_ref)/omega.  Reported: the energy-weighted delay over the train,
the dominant burst's delay and FWHM, the train's centroid in the envelope and rms width, the number of bursts above
10 % of the strongest, and the ionization of the shot.

**Over a fluctuating driver** (:func:`depleted_train_statistics`; the M-mode BSV law by quadrature in the probability,
geometric in the tail as in ``train_statistics``): the energy-weighted means and standard deviations of those delays
(the timing jitter within the half-cycle) and of the train centroid (the jitter of the train in its envelope), and the
share of the XUV energy carried by shots above the saturation intensity of the pulse (90 % depletion).  Depletion
empties the ground state in the leading edge of a strong shot, whose later half-cycles then emit little: its train
moves to the leading edge, where the field is weaker than the shot's peak.  Whether the strongest shots, which carry
the tail of the cutoff law, also set the timing statistics (tail), or depletion holds them at the saturation
intensity (clamp), is the question of the attosecond-metrology showcase; the comparison with ``depletion=False`` answers it.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["band_filter", "depleted_shot_train", "depleted_train_statistics"]

_AU_I = 3.50944758e16


def band_filter(orders: np.ndarray, lo: float, hi: float, edge: float = 0.5) -> np.ndarray:
    """1 on [lo - 1/2, hi + 1/2] (harmonic orders), cos^2 edges ``edge`` orders wide outside, 0 beyond."""
    h = np.asarray(orders, float)
    a, b = float(lo) - 0.5, float(hi) + 0.5
    f = np.where((h >= a) & (h <= b), 1.0, 0.0)
    if edge > 0:
        m = (h >= a - edge) & (h < a)
        f[m] = np.sin(0.5 * np.pi * (h[m] - (a - edge)) / edge) ** 2
        m = (h > b) & (h <= b + edge)
        f[m] = np.cos(0.5 * np.pi * (h[m] - b) / edge) ** 2
    return f


def _reference_phase(orders, intensity_wcm2: float, Ip: float, omega: float) -> float:
    """The classical short-branch emission phase (radians after the crest) of the band's centre at the reference
    intensity (``attosecond_trains.emission_time``); the band's centre is clipped to the cutoff of that intensity."""
    from .attosecond_trains import emission_time, short_branch
    g, pr = short_branch()
    up = float(intensity_wcm2) / _AU_I / (4 * omega**2)
    oq = 0.5 * (float(orders[0]) + float(orders[1])) * omega
    oq = min(max(oq, Ip + 2 * up * g.min()), Ip + 2 * up * g.max())
    return float(emission_time(np.array([oq]), intensity_wcm2, Ip, omega)[0] * omega)


def depleted_shot_train(E0: float, omega: float, Ip: float, *, orders: Sequence[int] = (13, 25), n_cycles: float = 8.0,
                        pts_per_cycle: Optional[int] = None, rate_model: str = "adk", depletion: bool = True, cep: float = 0.0,
                        phi_ref: Optional[float] = None, points_per_cycle_out: int = 512, response: Optional[dict] = None) -> dict:
    """The attosecond train of one shot (peak field ``E0``) from the short branch of the quantum orbits with depletion
    (module docstring).  ``phi_ref`` is the reference emission phase (default: the classical short branch of the band's
    centre at this shot's intensity); ``response`` a precomputed short-branch response of
    ``quantum_orbit_dipole_response`` (its grid fixes the frequencies).  Times in a.u. from the start of the pulse."""
    from ..semiclassical.quantum_orbit_sfa import quantum_orbit_dipole_response
    E0 = float(E0)
    lo, hi = float(orders[0]), float(orders[1])
    I = E0**2 * _AU_I
    if response is None:
        Nc = (Ip + 3.17 * E0**2 / (4 * omega**2)) / omega
        ppc = int(pts_per_cycle) if pts_per_cycle else int(max(200, np.ceil(2.2 * max(Nc, hi + 10.0))))
        response = quantum_orbit_dipole_response(E0, omega, Ip, n_cycles=n_cycles, pts_per_cycle=ppc, cep=cep, depletion=depletion,
                                                 rate_model=rate_model, branch="short")
    h = np.asarray(response["harmonics"], float)
    D = np.asarray(response["amplitude"], complex)
    F = band_filter(h, lo, hi)
    band = F > 0
    T = 2 * np.pi / omega
    t_end = float(np.asarray(response["t"])[-1])
    dOm = (h[1] - h[0]) * omega
    t = np.linspace(0.0, t_end, int(points_per_cycle_out * t_end / T) + 1)
    Om = h[band] * omega
    E = (dOm / np.pi) * (np.exp(1j * np.outer(t, Om)) @ (F[band] * D[band]))
    P = np.abs(E) ** 2
    dt = t[1] - t[0]
    total = float(P.sum() * dt)
    if phi_ref is None:
        phi_ref = _reference_phase((lo, hi), I, Ip, omega)
    out = {"intensity_wcm2": I, "phi_ref": float(phi_ref), "energy": total, "ionization_fraction": float(response["ionization_fraction"]),
           "t": t, "intensity_profile": P}
    if not total > 0:
        out.update({"bursts": [], "train_delay": np.nan, "dominant_delay": np.nan, "dominant_fwhm": np.nan, "centroid": np.nan,
                    "rms_width": np.nan, "n_bursts": 0})
        return out
    centres = (np.arange(int(np.floor(t_end * omega / np.pi)) + 2) * np.pi + phi_ref) / omega
    bursts = []
    for k, c in enumerate(centres):
        m = (t >= c - 0.5 * T / 2) & (t < c + 0.5 * T / 2)
        if m.sum() < 3:
            continue
        e = float(P[m].sum() * dt)
        if e <= 1e-12 * total:
            continue
        tm, pm = t[m], P[m]
        cen = float(np.sum(tm * pm) / np.sum(pm))
        j = int(np.argmax(pm))
        above = np.nonzero(pm >= 0.5 * pm[j])[0]
        bursts.append({"half_cycle": k, "energy": e, "time": cen, "delay": cen - c, "fwhm": float(tm[above[-1]] - tm[above[0]]),
                       "peak": float(pm[j])})
    en = np.array([b["energy"] for b in bursts])
    dl = np.array([b["delay"] for b in bursts])
    dom = bursts[int(np.argmax(en))]
    cen = float(np.sum(t * P) / np.sum(P))
    out.update({"bursts": bursts, "train_delay": float(np.sum(en * dl) / en.sum()), "dominant_delay": dom["delay"],
                "dominant_fwhm": dom["fwhm"], "centroid": cen, "rms_width": float(np.sqrt(np.sum((t - cen) ** 2 * P) / np.sum(P))),
                "n_bursts": int(np.sum(en >= 0.1 * en.max()))})
    return out


def depleted_train_statistics(mean_wcm2: float, omega: float, Ip: float, *, orders: Sequence[int] = (13, 25), n_modes: float = 1.0,
                              n_cycles: float = 8.0, rate_model: str = "adk", depletion: bool = True, n_shots: int = 192,
                              tail: float = 1e-5, saturation_level: float = 0.9, keep_shots: bool = False) -> dict:
    """Statistics of :func:`depleted_shot_train` over the M-mode BSV law of mean ``mean_wcm2``: quadrature in the
    probability (``n_shots`` nodes, half of them geometric in the tail down to ``tail``), the shots weighted by their
    probability and, for the timing statistics, by their XUV energy (what a detector integrates).  The reference phase
    is that of the mean intensity for every shot, so the delays of different shots are comparable.  Also the share of
    the XUV energy from shots above the pulse's saturation intensity (``saturation_level`` of the ground state ionized,
    interpolated over the shots), the probability of a shot with no XUV in the band, and the means of the per-shot
    quantities."""
    from ..ensembles.estimators import GammaIntensityLaw
    law = GammaIntensityLaw(float(mean_wcm2), float(n_modes))
    qq = np.geomspace(float(tail), 0.5, int(n_shots) // 2)
    p = np.concatenate([np.linspace(1e-4, 0.5, int(n_shots) // 2, endpoint=False), (1 - qq)[::-1]])
    w = np.gradient(p)
    w = w / w.sum()
    I = law.ppf(p)
    phi_ref = _reference_phase(orders, float(mean_wcm2), Ip, omega)
    rows = [depleted_shot_train(np.sqrt(i / _AU_I), omega, Ip, orders=orders, n_cycles=n_cycles, rate_model=rate_model,
                                depletion=depletion, phi_ref=phi_ref) for i in I]
    en = np.array([r["energy"] for r in rows])
    ion = np.array([r["ionization_fraction"] for r in rows])
    ok = (en > 1e-9 * np.max(en)) & np.isfinite([r["train_delay"] for r in rows])
    we = w * np.where(ok, en, 0.0)
    we = we / we.sum()

    def stats(key):
        x = np.array([r[key] for r in rows], float)
        m = float(np.sum(we[ok] * x[ok]))
        return m, float(np.sqrt(max(np.sum(we[ok] * (x[ok] - m) ** 2), 0.0)))
    out = {"mean_wcm2": float(mean_wcm2), "n_modes": float(n_modes), "orders": [int(orders[0]), int(orders[1])], "depletion": bool(depletion),
           "phi_ref": phi_ref, "n_shots": int(n_shots)}
    for key in ("train_delay", "dominant_delay", "dominant_fwhm", "centroid", "rms_width", "n_bursts"):
        out[key + "_mean"], out[key + "_std"] = stats(key)
    i_sat = float(np.interp(saturation_level, np.maximum.accumulate(ion), I)) if ion.max() >= saturation_level else float("nan")
    above = I > i_sat if np.isfinite(i_sat) else np.zeros(I.size, bool)
    out.update({"I_sat_wcm2": i_sat, "energy_share_above_saturation": float(np.sum((w * en)[above]) / np.sum(w * en)),
                "probability_above_saturation": float(np.sum(w[above])), "probability_empty": float(np.sum(w[~ok])),
                "mean_energy": float(np.sum(w * en))})
    if keep_shots:
        out["shots"] = [{k: v for k, v in r.items() if k not in ("t", "intensity_profile", "bursts")} | {"weight": float(wk)}
                        for r, wk in zip(rows, w)]
    return out
