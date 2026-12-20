# SPDX-License-Identifier: MIT
"""Orbit-level theory of the clamp of the BSV cutoff extension.

A shot of peak intensity I emits, in each half-cycle j of a sin^2 pulse, along the classical cutoff orbit: born at the
phase phi_b ~ 18 degrees after the field extremum and returning at phi_r ~ 252 degrees (``return_curve``).  The orbit
reaches the quantum cutoff order N_j = (1.32 I_p + 3.173 U_p(t_b)) / omega (Lewenstein et al. 1994) and carries the
weight s_j = Gamma(t_b) P(t_b) P(t_r): the tunnelling rate at birth times the ground-state population at birth and at
return (the depletion of both ends of the orbit, P = a^2 from ``semiclassical.sfa.ground_state_survival`` with the
model's own rate).  Beyond its cutoff a half-cycle's amplitude falls as an Airy tail, exp(-(2/3) xi^{3/2}) with
xi = (q - N_j)/dq_j and dq_j = (kappa/2)^{1/3}/omega, kappa = c_1 U_p omega^2 the curvature of the return energy at its
maximum (c_1 from the classical return curve).

The harmonic intensity of the shot is |sum_j sqrt(s_j) A_j(q) exp(i phi_j(q))|^2 with three coherence models:

* ``"incoherent"`` — half-cycles add in intensity;
* ``"coherent"`` — they add in amplitude with equal phases;
* ``"action-phase"`` (default) — they add in amplitude with the short-orbit dipole phase -beta(q, j) U_p,j / omega,
  beta rising linearly from 0 at the bottom of the half-cycle's plateau to 3.2 at its cutoff, so that half-cycles of a
  rapidly changing envelope decohere and those of a slow one add coherently.

Shots add in intensity with the BSV intensity law; the -25 dB end of the ensemble against the plateau band
[H11, N_c(<I>)], the level (mean of the ends at 0.35 and 0.5 I_sat) and c = I(level)/I_sat follow the definitions of
``casestudies.clamp_factor``, with I_sat the 90 % depletion intensity of the coherent pulse in the same model.

Validation (``docs/clamp_theory.py``, ``docs/data/clamp_theory.json``). Against the 18 stored single-mode strong-field
points, whose c the midpoint nodes of the ensembles biased (the native 3D TDSE runs of 2026-10-09), the action-phase
model reproduces the point-to-point variation of c (relative spread 4-7 %, depending on the end measure) but its
absolute c is 15-20 % low; that offset and the spread are reported as model contributions of the returned value. The
like-for-like test against the native 3D TDSE runs' unbiased c (12 points up to 32 cycles, each read
with the end measure of the SFA ensemble and the native 3D TDSE runs' I_sat): with the peak-envelope end the model gives
the 16- and 32-cycle points within 4.7 % rms (mean ratio 1.00), the target (5 %), but the 8-cycle points 15 % low; with
the dense-spectrum median measure on synthesized comb spectra it gives the 8-cycle points within 6.4 % rms, while the
coherent comb's valleys are too deep for longer pulses (cells ``orbit-sfa-c-*`` of ``hierarchy.consistency_matrix``). A
second (long) orbit per half-cycle does not improve the model.

Uniform tails. With ``tail="uniform"`` each half-cycle's cutoff is the one of the uniform (Airy) approximation of the
short and long orbits (:mod:`~ultrafastq.semiclassical.uniform`) instead of the Airy tail joined at N_j: the pair's
amplitude over the short orbit's plateau level, as a running maximum from above (one on the plateau, the exact tail
beyond the last Airy maximum), tabulated against x = (q - N_j)/dq_j at twelve values of U_p
(:func:`uniform_tail_table`). The re-score of the cells with this tail is ``docs/clamp_theory.py uniform``.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np

from ..uq import Budget, Contribution, UncertainValue

__all__ = ["return_curve", "half_cycle_emission", "orbit_spectrum", "orbit_spectrum_dense", "saturation_intensity",
           "clamp_factor_orbit", "uniform_tail_table", "COHERENCE_MODELS", "TAILS"]

AU_INTENSITY = 3.50944758e16
COHERENCE_MODELS = ("incoherent", "coherent", "action-phase")
TAILS = ("airy", "uniform")


@lru_cache(maxsize=1)
def return_curve() -> dict:
    """Classical return energy 2 U_p (sin phi_r - sin phi_b)^2 of electrons born at rest at phase phi_b of the field
    cos(phi) and returning (x = 0) at phi_r: its maximum E_max/U_p (3.173), the birth and return phases there, and the
    curvature c_1 = -d^2(E/U_p)/d phi_r^2 at the maximum."""
    from scipy.optimize import brentq

    def phi_r_of(pb):
        def x(pr):
            return (np.cos(pr) - np.cos(pb)) + (pr - pb) * np.sin(pb)
        g = np.linspace(pb + 0.05, pb + 2 * np.pi, 4000)
        v = x(g)
        k = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        return brentq(x, g[k[0]], g[k[0] + 1]) if k.size else np.nan
    pbs = np.linspace(0.02, 1.4, 4000)
    prs = np.array([phi_r_of(p) for p in pbs])
    E = 2 * (np.sin(prs) - np.sin(pbs)) ** 2
    i = int(np.nanargmax(E))
    sl = slice(max(i - 40, 0), i + 41)
    co = np.polyfit(prs[sl] - prs[i], E[sl], 2)
    return {"E_max_over_Up": float(E[i]), "phi_birth": float(pbs[i]), "phi_return": float(prs[i]), "c1": float(-2 * co[0])}


def half_cycle_emission(intensity_wcm2: float, Ip: float, omega: float, n_cycles: float, rate_model: str = "adk",
                        pts_per_cycle: int = 64) -> dict:
    """Per half-cycle of a sin^2 pulse: cutoff order N_j, weight s_j = Gamma(t_b) P(t_b) P(t_r), U_p at birth and the
    Airy width dq_j (see the module docstring)."""
    from ..utils import intensity_wcm2_to_E0_au
    from .sfa import ground_state_survival
    rc = return_curve()
    E0 = intensity_wcm2_to_E0_au(float(intensity_wcm2))
    T = 2 * np.pi / omega
    t = np.linspace(0.0, n_cycles * T, int(n_cycles * pts_per_cycle) + 1)
    env = np.sin(np.pi * t / t[-1]) ** 2
    r = ground_state_survival(t, E0 * env * np.cos(omega * t), Ip, rate_model=rate_model, omega=omega)
    P = np.asarray(r["population"])
    G = np.asarray(r["rate"])
    jb = np.arange(pts_per_cycle // 2, t.size - 1, pts_per_cycle // 2)
    tb = t[jb] + rc["phi_birth"] / omega
    tr = t[jb] + rc["phi_return"] / omega
    keep = tr < t[-1]
    tb, tr = tb[keep], tr[keep]
    Up = (E0 * np.interp(tb, t, env)) ** 2 / (4 * omega * omega)
    s = np.interp(tb, t, G) * np.interp(tb, t, P) * np.interp(tr, t, P)
    N = (1.32 * Ip + rc["E_max_over_Up"] * Up) / omega
    dq = (rc["c1"] * Up * omega * omega / 2.0) ** (1.0 / 3.0) / omega
    return {"N": N, "s": s, "Up": Up, "dq": dq, "t_peak": t[jb][keep]}


@lru_cache(maxsize=8)
def uniform_tail_table(Ip: float, omega: float, up_min: float = 4.0, up_max: float = 240.0, n_up: int = 12) -> dict:
    """The cutoff of one half-cycle from the uniform pair: for a monochromatic driver of the same I_p and omega at
    ``n_up`` values of U_p/omega (geometric, ``up_min`` to ``up_max``), |uniform pair| over the short orbit's plateau
    level (its median over x in [-6, -3]) as a running maximum from above, capped at one, against x = (q - N)/dq with
    the orbit model's N and dq. The pair is computed without a matrix element
    (:class:`~ultrafastq.semiclassical.uniform.UnitDipole`), like the model it replaces the tail of. Beyond the computed
    points the model's Airy decay continues the last value. U_p values whose pair does not converge are skipped (below
    U_p/omega ~ 3-5 there is no plateau to seed from)."""
    from .uniform import UnitDipole, uniform_spectrum
    rc = return_curve()
    X = np.round(np.arange(-8.0, 8.0 + 1e-9, 0.02), 10)
    ups, rows, last = [], [], []
    for upw in np.geomspace(float(up_min), float(up_max), int(n_up)):
        Up = upw * omega
        E0 = float(np.sqrt(4.0 * omega * omega * Up))
        N = (1.32 * Ip + rc["E_max_over_Up"] * Up) / omega
        dq = (rc["c1"] * Up * omega * omega / 2.0) ** (1.0 / 3.0) / omega
        q = np.arange(max((Ip + 1.8 * Up) / omega, N - 8.0 * dq), N + 8.0 * dq + 0.05, 0.05)
        try:
            u = uniform_spectrum(E0, omega, UnitDipole(Ip), q)
        except RuntimeError:
            continue
        ok = np.asarray(u["ok"], bool)
        if not ok.any() or not ok[0]:
            continue
        n_ok = int(np.argmin(ok)) if not ok.all() else ok.size          # the contiguous stretch from the lowest order
        x = (q[:n_ok] - N) / dq
        ref = (x >= -6.0) & (x <= -3.0)
        if not ref.any():
            ref = x <= -3.0
        if not ref.any() or x[-1] <= 0.5:
            continue
        a = np.abs(u["uniform"][:n_ok]) / float(np.median(np.abs(u["short"][:n_ok][ref])))
        g = np.minimum(np.maximum.accumulate(a[::-1])[::-1], 1.0)
        row = np.interp(X, x, g, left=1.0)
        beyond = X > x[-1]
        row[beyond] = g[-1] * np.exp(-(2.0 / 3.0) * (X[beyond] ** 1.5 - x[-1] ** 1.5))
        ups.append(Up)
        rows.append(row)
        last.append(float(x[-1]))
    if not rows:
        raise RuntimeError("no U_p value gave a converged uniform pair")
    return {"x": X, "Up": np.array(ups), "rows": np.array(rows), "computed_to": np.array(last), "Ip": float(Ip), "omega": float(omega)}


def _tail_amplitudes(hc: dict, orders: np.ndarray, tail: str, Ip: float, omega: float) -> np.ndarray:
    """sqrt(s_j) times half-cycle j's cutoff factor at every order, shape (half-cycles, orders)."""
    N, s, Up, dq = hc["N"], hc["s"], hc["Up"], hc["dq"]
    a = np.sqrt(s)
    q = np.asarray(orders, float)
    x = (q[None, :] - N[:, None]) / np.maximum(dq, 1e-300)[:, None]
    if tail == "airy":
        return a[:, None] * np.exp(-(2.0 / 3.0) * np.clip(x, 0.0, None) ** 1.5)
    if tail != "uniform":
        raise ValueError(f"tail must be one of {TAILS}")
    tab = uniform_tail_table(float(Ip), float(omega))
    X, lu, rows = tab["x"], np.log(tab["Up"]), tab["rows"]
    out = np.empty(x.shape)
    for j in range(N.size):
        lj = np.log(max(float(Up[j]), 1e-300))
        k = int(np.clip(np.searchsorted(lu, lj) - 1, 0, max(lu.size - 2, 0)))
        if lu.size == 1:
            row = rows[0]
        else:
            t = float(np.clip((lj - lu[k]) / (lu[k + 1] - lu[k]), 0.0, 1.0))
            row = (1.0 - t) * rows[k] + t * rows[k + 1]
        f = np.interp(x[j], X, row, left=1.0)
        far = x[j] > X[-1]
        f[far] = row[-1] * np.exp(-(2.0 / 3.0) * (x[j][far] ** 1.5 - X[-1] ** 1.5))
        out[j] = a[j] * f
    return out


def orbit_spectrum(hc: dict, Ip: float, omega: float, orders: np.ndarray, coherence: str = "action-phase",
                   beta_cutoff: float = 3.2, tail: str = "airy") -> np.ndarray:
    """Harmonic intensity of one shot at ``orders`` from its half-cycle table (``tail``: ``"airy"``, the model's tail
    joined at N_j, or ``"uniform"``, the cutoff of the uniform orbit pair, :func:`uniform_tail_table`)."""
    if coherence not in COHERENCE_MODELS:
        raise ValueError(f"coherence must be one of {COHERENCE_MODELS}")
    if tail not in TAILS:
        raise ValueError(f"tail must be one of {TAILS}")
    N, s, Up, dq = hc["N"], hc["s"], hc["Up"], hc["dq"]
    a = np.sqrt(s)
    out = np.zeros(len(orders))
    E_max = return_curve()["E_max_over_Up"]
    amps = _tail_amplitudes(hc, np.asarray(orders, float), tail, Ip, omega) if tail != "airy" else None
    for i, q in enumerate(orders):
        if amps is None:
            xi = np.clip((q - N) / np.maximum(dq, 1e-300), 0.0, None)
            amp = a * np.exp(-(2.0 / 3.0) * xi**1.5)
        else:
            amp = amps[:, i]
        m = amp > 1e-12 * max(a.max(), 1e-300)
        if not m.any():
            continue
        if coherence == "incoherent":
            out[i] = float(np.sum(amp[m] ** 2))
        elif coherence == "coherent":
            out[i] = float(np.sum(amp[m]) ** 2)
        else:
            frac = np.clip((q * omega - 1.32 * Ip) / (E_max * Up[m]), 0.0, 1.0)
            out[i] = float(np.abs(np.sum(amp[m] * np.exp(-1j * beta_cutoff * frac * Up[m] / omega))) ** 2)
    return out


def orbit_spectrum_dense(hc: dict, Ip: float, omega: float, orders: np.ndarray, beta_cutoff: float = 3.2,
                         tail: str = "airy") -> np.ndarray:
    """The action-phase model on a dense grid of (non-integer) orders: half-cycle j adds with the comb phase
    (-1)^j exp(i q omega t_j) of its field extremum t_j, so that odd-harmonic peaks and the valleys between them emerge
    as in a computed spectrum.  Used with the SFA's own end measure (``measure="sfa"``); ``tail`` as in
    :func:`orbit_spectrum`."""
    if tail not in TAILS:
        raise ValueError(f"tail must be one of {TAILS}")
    N, s, Up, dq, tp = hc["N"], hc["s"], hc["Up"], hc["dq"], hc["t_peak"]
    a = np.sqrt(s)
    E_max = return_curve()["E_max_over_Up"]
    q = np.asarray(orders, float)
    amp = np.zeros(q.size, complex)
    amps = _tail_amplitudes(hc, q, tail, Ip, omega) if tail != "airy" else None
    for j in range(N.size):
        frac = np.clip((q * omega - 1.32 * Ip) / (E_max * Up[j]), 0.0, 1.0)
        if amps is None:
            xi = np.clip((q - N[j]) / max(dq[j], 1e-300), 0.0, None)
            amp += (a[j] * np.exp(-(2.0 / 3.0) * xi**1.5) * np.exp(-1j * beta_cutoff * frac * Up[j] / omega)
                    * ((-1) ** j) * np.exp(1j * q * omega * tp[j]))
        else:
            amp += amps[j] * np.exp(-1j * beta_cutoff * frac * Up[j] / omega) * ((-1) ** j) * np.exp(1j * q * omega * tp[j])
    return np.abs(amp) ** 2


def saturation_intensity(Ip: float, omega: float, n_cycles: float, rate_model: str = "adk", depletion: float = 0.9) -> float:
    """Peak intensity (W/cm^2) at which a sin^2 pulse of the model's own rate leaves 1 - ``depletion`` of the ground
    state."""
    from scipy.optimize import brentq

    from ..utils import intensity_wcm2_to_E0_au
    from .sfa import ground_state_survival
    T = 2 * np.pi / omega
    t = np.linspace(0.0, n_cycles * T, int(n_cycles * 64) + 1)
    env = np.sin(np.pi * t / t[-1]) ** 2

    def f(I):
        E0 = intensity_wcm2_to_E0_au(I)
        return float(np.asarray(ground_state_survival(t, E0 * env * np.cos(omega * t), Ip, rate_model=rate_model,
                                                      omega=omega)["population"])[-1]) - (1.0 - depletion)
    return float(brentq(f, 1e12, 1e17, xtol=1e9, rtol=1e-7))


def _end(S, q, top, measure: str = "mean"):
    """-25 dB end of an orbit-model spectrum against the band [11, top].  ``"mean"``: the linear mean of the band and
    the last order above threshold (the measure of the 2.5.3 validation); ``"peak-envelope"``: the median of the band
    in dB and the crossing interpolated between orders in dB, the measure of ``semiclassical.sfa.peak_envelope_cutoff``
    (finer, and the one to compare with SFA values computed with ``end_measure="peak-envelope"``); ``"sfa"``: the
    SFA's own ``spectrum_cutoff`` (median of the smoothed log spectrum over the band) on a dense comb spectrum
    (``orbit_spectrum_dense``), the measure of the stored c."""
    band = (q >= 11) & (q <= top)
    if not band.any():
        return np.nan
    if measure == "sfa":
        from .sfa import spectrum_cutoff
        with np.errstate(divide="ignore"):
            return float(spectrum_cutoff(q, S, plateau_band=(11.0, float(top))))
    if measure == "mean":
        lvl = S[band].mean()
        ok = np.nonzero(S >= lvl * 10 ** (-2.5))[0]
        return float(q[ok[-1]]) if ok.size else np.nan
    if measure != "peak-envelope":
        raise ValueError("measure must be 'mean', 'peak-envelope' or 'sfa'")
    s_db = 10 * np.log10(np.maximum(S, 1e-300) / max(S.max(), 1e-300))
    thr = float(np.median(s_db[band])) - 25.0
    above = np.nonzero(s_db >= thr)[0]
    if not above.size:
        return np.nan
    k = int(above[-1])
    if k + 1 >= q.size:
        return float(q[k])
    return float(q[k] + (q[k + 1] - q[k]) * (s_db[k] - thr) / (s_db[k] - s_db[k + 1]))


def clamp_factor_orbit(Ip: float, omega: float, n_cycles: float, rate_model: str = "adk", *, coherence: str = "action-phase",
                       n_modes: float = 1.0, i_sat_wcm2: Optional[float] = None, n_grid: int = 90, n_quantiles: int = 300,
                       model_offset: Optional[float] = None, model_spread: Optional[float] = None, measure: str = "mean",
                       tail: str = "airy") -> dict:
    """The clamp factor c in the orbit-level model (see the module docstring), for an ``n_modes`` equal-mode BSV
    intensity law. Returns c, the level, the ensemble ends at 0.35 and 0.5 I_sat, I_sat, and ``value`` as an
    ``UncertainValue`` whose model contributions are the systematic offset and the ratio spread found against the stored
    points (``model_offset``, ``model_spread``; defaults from ``docs/data/clamp_theory.json`` when given).
    ``tail="uniform"`` gives every half-cycle the cutoff of the uniform orbit pair."""
    from scipy.special import gammaincinv
    isat = float(i_sat_wcm2) if i_sat_wcm2 is not None else saturation_intensity(Ip, omega, n_cycles, rate_model)
    grid = np.geomspace(0.02 * isat, 30 * isat, int(n_grid))
    hcs = [half_cycle_emission(I, Ip, omega, n_cycles, rate_model) for I in grid]
    ncut = lambda I: (Ip + 3.17 * np.asarray(I) / AU_INTENSITY / (4 * omega * omega)) / omega   # noqa: E731
    qmax = float(max((h["N"] + 6 * h["dq"]).max() for h in hcs)) + 5
    if measure == "sfa":
        if coherence != "action-phase":
            raise ValueError("measure='sfa' uses the action-phase comb model")
        q = np.arange(1.0 / float(n_cycles), qmax, 1.0 / float(n_cycles))     # the SFA's spectral spacing in orders
        specs = np.array([orbit_spectrum_dense(h, Ip, omega, q, tail=tail) for h in hcs])
    else:
        q = np.arange(1.0, qmax, 1.0)
        specs = np.array([orbit_spectrum(h, Ip, omega, q, coherence, tail=tail) for h in hcs])
    u = (np.arange(int(n_quantiles)) + 0.5) / int(n_quantiles)
    k_shape = float(n_modes) / 2.0
    ends = {}
    for x in (0.35, 0.5):
        mean = x * isat
        k = np.clip(np.searchsorted(grid, mean * gammaincinv(k_shape, u) / k_shape), 0, grid.size - 1)
        ends[x] = _end(np.bincount(k, minlength=grid.size) @ specs / len(u), q, float(ncut(mean)), measure)
    level = 0.5 * (ends[0.35] + ends[0.5])
    sa = np.array([_end(specs[i], q, float(ncut(I)), measure) for i, I in enumerate(grid)])
    ok = np.isfinite(sa) & (ncut(grid) >= 15)
    mono = np.maximum.accumulate(sa[ok])
    c = float(np.exp(np.interp(level, mono, np.log(grid[ok]))) / isat)
    contribs = []
    if model_offset is not None:
        contribs.append(Contribution("orbit model: systematic offset against the SFA", "model",
                                     max(0.0, -model_offset) * c, max(0.0, model_offset) * c))
    if model_spread is not None:
        contribs.append(Contribution.symmetric("orbit model: point-to-point spread", "model", model_spread * c))
    return {"c": c, "level": level, "ends": ends, "I_sat": isat, "coherence": coherence, "tail": tail,
            "value": UncertainValue(c, Budget(tuple(contribs)), (), f"c (orbit model, {coherence})")}
