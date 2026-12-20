# SPDX-License-Identifier: MIT
"""The electron clamp: depletion and the end of the rescattering plateau under bright squeezed vacuum.

The paper's clamp result for harmonics is that depletion bounds the ensemble cutoff extension: the ensemble end equals the
single-shot end at c I_sat. This module asks the same of the photoelectrons' rescattering plateau, and defines c_e.

**Why an orbit model.** The clamp is defined on the classical orbits, as the harmonic clamp is in
``semiclassical.clamp_theory``: the orbit model is cheap enough for the exact intensity law, and its spectra have one
plateau and one end per half-cycle. The SFA at the same definitions is below.

**Orbits.** A sin^2 pulse of peak field E0. Every birth time t0 starts a trajectory with zero velocity,
x(t) = int_{t0}^{t} (A - A(t0)). At its returns t1 (zeros of x within ``max_return_cycles``, interpolated between the
time samples: ``semiclassical.sfa_photoelectrons._backscattered_energies``) the electron backscatters
elastically and leaves with the energy E_b = (A(t0) - 2 A(t1))^2 / 2. In each half-cycle j of the field, the cutoff
orbit maximizes E_b over the births of that half-cycle (the first return or the later ones). It reaches
E_j + 0.538 Ip, the quantum-orbit shift of the cutoff law (Busuladzic, Gazibegovic-Busuladzic & Milosevic,
Laser Phys. 16, 289 (2006)).

**Scaling.** For a fixed pulse shape the classical orbits do not depend on the intensity: E_j and the curvature kappa_j
of E_b(t0) at its maximum scale with E0^2, and the birth times are fixed. The orbits are computed once at unit field.

**Weights.** s_j = Gamma(E(t_b)) P(t_b): the tunnelling rate at the birth of the cutoff orbit times the ground-state
population then, with the model's own rate (``semiclassical.sfa.ground_state_survival``). The electron does not
recombine, so there is no factor at the return. The constant backscattering probability cancels in the clamp.

**Spectrum.** S(E) = sum_j s_j T_j(E), a sum of probabilities:
* T_j = 1 up to E_j + 0.538 Ip;
* beyond it the tail of the squared Airy function, exp(-(4/3) xi^{3/2}), with xi = (E - E_j - 0.538 Ip) / dE_j and
  dE_j = (kappa_j / 2)^{1/3}: near its maximum the phase of the births is (E - E_j) tau + kappa_j tau^3 / 6, whose
  integral is Ai(xi), an amplitude falling as exp(-(2/3) xi^{3/2}); the weights s_j are probabilities and take its
  square (the harmonic model of ``semiclassical.clamp_theory`` applies the amplitude tail to sqrt(s_j)).

**Ensembles** over the BSV intensity law (``ensembles.GammaIntensityLaw``) by quadrature in the probability u:
uniform below the median and geometric in the tail probability 1 - u down to 1e-9, which the high-energy end probes.
The orbit model is cheap enough for the exact law. ``depletion=False`` sets P = 1 in the ensemble, for comparison; the
inversion always uses depleted single shots.

**End and clamp factor (the definitions of the clamp).**
* The end (``end_half``, the default): the highest energy E with S(E) >= 10^-2.5 S(E/2). E/2 lies in the middle of the
  plateau of any shot or ensemble, so no external energy scale enters. A fixed reference energy
  (``measure="reference"``: 2.5 decades below the level at 3 Up(<I>)) falls below the plateau of the strong shots,
  where the SFA with the Yukawa core rises above it.
* c_e(x): the single-shot intensity whose end (the same measure) equals the ensemble end at <I> = x I_sat, in units of
  I_sat.
* The level: the mean of c_e at x = 0.35 and 0.5.
* I_sat: the 90 % depletion intensity of the pulse with the same rate (``clamp_theory.saturation_intensity``).

**The SFA at the same definitions** (:func:`sfa_clamp_factors`). Depleted SFA shots
(``semiclassical.sfa_photoelectron_amplitudes``) on one energy grid, alias-free up to its top, rescatter on the
zero-range core: their rescattered density is a plateau from low energies to its end, as the orbit model's. It is read
along the polarization axis in both directions, since the orbit model adds every half-cycle and one direction sees
every other one (in a strongly depleted shot the dominant half-cycle may emit either way). The SFA's plateau carries
interference minima (half-cycles and orbits add coherently), so each spectrum's end is ``end_half`` of its
:func:`falling_envelope`, which leaves the orbit model's non-increasing spectra unchanged: the definitions are the same.

**Results** (``docs/sfa_electron_clamp.py``; 800 nm, 8 cycles, 24 nodes, the single shots refined where c_e lies): the
level of c_e is 2.02 for four-mode BSV of hydrogen with ADK, 4.1 % above the orbit model on the same nodes and single
shots (1.95); under single-mode BSV it is 4.96 for hydrogen with the exact rates (-7.0 %) and 4.29 for argon with ppt_p
(-33.7 %): argon far outside the model term of the photoelectron predictions (6 %), hydrogen just beyond it, four
modes inside it (``photoelectrons/sfa_electron_clamp_against_the_orbit_model``). For a single mode the SFA's ensemble
ends lie 7-9 % (hydrogen) and 24-26 % (argon) below the orbit model's on the same nodes (within 4 % for four modes),
which lowers c_e, and its single-shot ends lie below too, which raises it. A single-mode ensemble ends where shots of several I_sat do, and there the SFA's spectrum is
a main plateau with shoulders up to four decades lower from the later half-cycles; its end jumps between them (argon:
26.3, 21.2 and 22.9 a.u. at 4.7, 5.1 and 5.6 I_sat), so c_e (:func:`c_e_from_ends`) depends on the single-shot grid
there (argon: 3.36 and 5.22 at x = 0.35 and 0.5 on the 13 registered shots, 3.60 and 4.98 with 15 more; the changes at
the two means nearly cancel in the level).
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

__all__ = ["cutoff_orbits", "half_cycle_weights", "orbit_electron_spectrum", "end_half", "electron_end", "single_shot_end",
           "ensemble_end", "electron_clamp_factor", "rising_ends", "c_e_from_ends", "orbit_c_e_on", "sfa_rescattered_envelope",
           "comb_average", "falling_envelope", "sfa_clamp_factors", "sfa_clamp_factor"]

_AU_I = 3.50944758e16
_SHIFT = 0.538          # the Ip term of the cutoff law


@lru_cache(maxsize=16)
def cutoff_orbits(omega: float, n_cycles: float, pts_per_cycle: int = 400, max_return_cycles: float = 1.5) -> dict:
    """The backscattering cutoff orbit of every half-cycle of a unit-field sin^2 pulse: birth time, return time, the
    energy e_j (in units of E0^2, a.u.) and the curvature k_j of E_b(t0) at its maximum (units E0^2 per time^2)."""
    T = 2 * np.pi / omega
    t = np.linspace(0.0, n_cycles * T, int(round(n_cycles * pts_per_cycle)) + 1)
    dt = t[1] - t[0]
    E = np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * dt)])
    A = A - A[-1]
    IA = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * dt)])
    W = int(round(max_return_cycles * pts_per_cycle))
    Eb = np.full(t.size, -1.0)
    tr = np.full(t.size, np.nan)
    from ..semiclassical.sfa_photoelectrons import _backscattered_energies
    for i in range(t.size - 2):
        e, t1 = _backscattered_energies(A, IA, t, i, min(t.size, i + W))       # the returns, interpolated between samples
        if e.size:
            k = int(np.argmax(e))
            Eb[i], tr[i] = float(e[k]), float(t1[k])
    zeros = np.nonzero(np.sign(E[1:]) * np.sign(E[:-1]) < 0)[0]          # half-cycle boundaries
    edges = np.concatenate([[0], zeros + 1, [t.size - 1]])
    tb, trr, ej, kj = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = np.arange(a, b)
        seg = seg[Eb[seg] > 0]
        if seg.size < 3:
            continue
        m = seg[int(np.argmax(Eb[seg]))]
        if m == seg[0] or m == seg[-1]:
            continue
        c = (Eb[m + 1] - 2 * Eb[m] + Eb[m - 1]) / dt**2
        tb.append(t[m])
        trr.append(tr[m])
        ej.append(Eb[m])
        kj.append(abs(c))
    return {"t": t, "E_unit": E, "t_birth": np.array(tb), "t_return": np.array(trr), "e": np.array(ej), "kappa": np.array(kj),
            "omega": omega, "n_cycles": n_cycles}


def half_cycle_weights(orbits: dict, intensity_wcm2: float, Ip: float, rate_model: str = "adk", depletion: bool = True) -> np.ndarray:
    """s_j = Gamma(E(t_b)) P(t_b) for a shot of peak intensity ``intensity_wcm2`` (P = 1 without ``depletion``)."""
    from ..semiclassical.sfa import ground_state_survival
    E0 = math.sqrt(float(intensity_wcm2) / _AU_I)
    t = orbits["t"]
    g = ground_state_survival(t, E0 * orbits["E_unit"], Ip, rate_model=rate_model, omega=orbits["omega"])
    rate = np.interp(orbits["t_birth"], t, np.asarray(g["rate"], float))
    pop = np.interp(orbits["t_birth"], t, np.asarray(g["population"], float)) if depletion else 1.0
    return rate * pop


def orbit_electron_spectrum(orbits: dict, intensity_wcm2: float, Ip: float, energies: np.ndarray, rate_model: str = "adk",
                            weights: Optional[np.ndarray] = None, depletion: bool = True) -> np.ndarray:
    """S(E) = sum_j s_j T_j(E) of one shot: the probability weights s_j times a plateau to each half-cycle's cutoff and
    the squared Airy tail exp(-(4/3) xi^{3/2}) beyond it (see the module docstring)."""
    E0sq = float(intensity_wcm2) / _AU_I
    s = half_cycle_weights(orbits, intensity_wcm2, Ip, rate_model, depletion) if weights is None else weights
    ends = orbits["e"] * E0sq + _SHIFT * Ip
    dE = (orbits["kappa"] * E0sq / 2.0) ** (1.0 / 3.0)
    x = (np.asarray(energies, float)[:, None] - ends[None, :]) / dE[None, :]
    T = np.where(x <= 0, 1.0, np.exp(-(4.0 / 3.0) * np.maximum(x, 0.0) ** 1.5))      # |Ai|^2 on the weights s_j
    return T @ s


def end_half(energies: np.ndarray, S: np.ndarray, decades: float = 2.5, entry: float = 1.0) -> float:
    """The scale-free end, found by scanning upward in energy:
    1. the plateau entry: the first energy where S(E) >= 10^-entry S(E/2) (past the steep fall of a low-energy hump; immediate for a flat plateau);
    2. the end: from there, the first energy where S(E) < 10^-decades S(E/2) (log-linear interpolation).
    E/2 lies inside the plateau of any shot or ensemble, so no external energy scale enters. The upward scan never
    reaches the numerical floor far beyond the cutoff, where the ratio returns towards one."""
    E = np.asarray(energies, float)
    y = np.log10(np.maximum(np.asarray(S, float), 1e-300))
    g = y - np.interp(0.5 * E, E, y)                             # log10 S(E)/S(E/2)
    m = E > 2 * E[0]
    ent = np.nonzero(m & (g >= -entry))[0]
    if ent.size == 0:
        return float("nan")
    k0 = ent[0]
    drop = np.nonzero(g[k0:] < -decades)[0]
    if drop.size == 0:
        return float("nan")
    k = k0 + drop[0]
    return float(np.interp(-decades, [g[k], g[k - 1]], [E[k], E[k - 1]]))


def electron_end(energies: np.ndarray, S: np.ndarray, E_ref: float, decades: float = 2.5) -> float:
    """The energy beyond E_ref where S falls to 10^-decades of S(E_ref) (log-linear interpolation); nan if it does not."""
    E = np.asarray(energies, float)
    y = np.log10(np.maximum(np.asarray(S, float), 1e-300))
    ref = float(np.interp(E_ref, E, y))
    m = E > E_ref
    below = np.nonzero(m & (y < ref - decades))[0]
    if below.size == 0:
        return float("nan")
    k = below[0]
    if k == 0 or not m[k - 1]:
        return float(E[k])
    return float(np.interp(ref - decades, [y[k], y[k - 1]], [E[k], E[k - 1]]))


def _grid(Ip, omega, top_intensity, orbits: Optional[dict] = None):
    """Energies up to beyond the highest cutoff of the strongest shot by twelve widths of its Airy tail (the spectrum
    of that half-cycle has fallen by 24 decades there)."""
    e0sq = top_intensity / _AU_I
    if orbits is not None:
        top = float(np.max(orbits["e"]) * e0sq + _SHIFT * Ip + 12.0 * np.max((orbits["kappa"] * e0sq / 2.0) ** (1.0 / 3.0)))
    else:
        top = 14.0 * e0sq / (4 * omega**2) + 2.0 * Ip
    return np.linspace(0.0, top, 4000)


def single_shot_end(orbits: dict, intensity_wcm2: float, Ip: float, E_ref: Optional[float] = None, rate_model: str = "adk",
                    decades: float = 2.5,
                    energies: Optional[np.ndarray] = None, depletion: bool = True) -> float:
    en = _grid(Ip, orbits["omega"], intensity_wcm2, orbits) if energies is None else energies
    S = orbit_electron_spectrum(orbits, intensity_wcm2, Ip, en, rate_model, depletion=depletion)
    return end_half(en, S, decades) if E_ref is None else electron_end(en, S, E_ref, decades)


def _gamma_quadrature(law, n_nodes: int):
    """Nodes and weights of E[f(I)] under the Gamma law in the probability u: uniform for u < 1/2 and geometric in the
    tail probability 1 - u down to 1e-9, which the high-energy end probes (trapezoid in u)."""
    q = np.geomspace(1e-9, 0.5, int(n_nodes) // 2)
    u = np.concatenate([np.linspace(1e-6, 0.5, int(n_nodes) // 2, endpoint=False), (1.0 - q)[::-1]])
    w = np.gradient(u)
    w = w / w.sum()
    return law.ppf(u), w


def ensemble_end(orbits: dict, mean_intensity_wcm2: float, Ip: float, *, n_modes: float = 1.0, rate_model: str = "adk",
                 n_nodes: int = 400, decades: float = 2.5, E_ref: Optional[float] = None, coherent: bool = False,
                 depletion: bool = True, measure: str = "half") -> dict:
    """The end of the ensemble orbit spectrum under M-mode BSV of mean ``mean_intensity_wcm2`` (``_gamma_quadrature``;
    ``coherent`` gives the single shot at the mean)."""
    from ..ensembles.estimators import GammaIntensityLaw
    w = orbits["omega"]
    E_ref = 3.0 * mean_intensity_wcm2 / _AU_I / (4 * w**2) if E_ref is None else E_ref
    if coherent:
        nodes, wts = np.array([float(mean_intensity_wcm2)]), np.ones(1)
    else:
        nodes, wts = _gamma_quadrature(GammaIntensityLaw(float(mean_intensity_wcm2), float(n_modes)), n_nodes)
    en = _grid(Ip, w, float(np.max(nodes)), orbits)
    S = np.zeros_like(en)
    for I, wt in zip(nodes, wts):
        S += wt * orbit_electron_spectrum(orbits, float(I), Ip, en, rate_model, depletion=depletion)
    return {"end": end_half(en, S, decades) if measure == "half" else electron_end(en, S, E_ref, decades), "E_ref": E_ref,
            "energies": en, "spectrum": S, "nodes": nodes, "measure": measure}


def electron_clamp_factor(Ip: float, omega: float, n_cycles: float, rate_model: str = "adk", *, n_modes: float = 1.0,
                          xs: Sequence[float] = (0.35, 0.5), n_nodes: int = 400, decades: float = 2.5, coherent: bool = False,
                          pts_per_cycle: int = 400, depletion: bool = True, measure: str = "half") -> dict:
    """c_e(x) for each x = <I>/I_sat and the level (their mean); see the module docstring."""
    from ..semiclassical.clamp_theory import saturation_intensity
    orb = cutoff_orbits(float(omega), float(n_cycles), int(pts_per_cycle))
    isat = float(saturation_intensity(Ip, omega, n_cycles, rate_model=rate_model, depletion=0.9))
    out = {}
    for x in xs:
        ens = ensemble_end(orb, x * isat, Ip, n_modes=n_modes, rate_model=rate_model, n_nodes=n_nodes, decades=decades, coherent=coherent,
                           depletion=depletion, measure=measure)
        grid_I = np.geomspace(0.05 * isat, 60.0 * isat, 300)
        eref = None if measure == "half" else ens["E_ref"]
        ends = np.array([single_shot_end(orb, I, Ip, eref, rate_model, decades, depletion=True) for I in grid_I])
        ok = np.isfinite(ends)
        mono = ok & (np.maximum.accumulate(np.where(ok, ends, -np.inf)) <= ends + 1e-12)
        gi, ge = grid_I[mono], ends[mono]
        if not np.isfinite(ens["end"]) or ge.size < 2 or ens["end"] > ge.max():
            c = float("nan")
        else:
            c = float(np.exp(np.interp(ens["end"], ge, np.log(gi))) / isat)
        out[x] = {"c_e": c, "ensemble_end": ens["end"], "E_ref": ens["E_ref"], "single_shot_ceiling": float(np.nanmax(ends))}
    finite = [v["c_e"] for v in out.values() if np.isfinite(v["c_e"])]
    return {"c_e": out, "level": float(np.mean(finite)) if finite else float("nan"), "I_sat": isat, "n_modes": n_modes, "rate_model": rate_model,
            "n_cycles": n_cycles, "omega": omega, "Ip": Ip}


def rising_ends(ends: Sequence[float]) -> np.ndarray:
    """The mask of the single-shot ends, on an ascending intensity grid, that are finite and not below an earlier end."""
    e = np.asarray(ends, float)
    ok = np.isfinite(e)
    return ok & (np.maximum.accumulate(np.where(ok, e, -np.inf)) <= e + 1e-12)


def c_e_from_ends(ensemble_end: float, intensities: Sequence[float], ends: Sequence[float]) -> float:
    """The single-shot intensity (in the units of ``intensities``, ascending) whose end equals ``ensemble_end``: log-linear
    interpolation through the shots of :func:`rising_ends`, so the lowest intensity that reaches the ensemble end when the
    ends do not rise monotonically (strongly depleted SFA shots); nan beyond the highest end or with fewer than two
    rising shots."""
    g = np.asarray(intensities, float)
    e = np.asarray(ends, float)
    m = rising_ends(e)
    if not np.isfinite(ensemble_end) or m.sum() < 2 or ensemble_end > e[m].max():
        return float("nan")
    return float(np.exp(np.interp(ensemble_end, e[m], np.log(g[m]))))


def orbit_c_e_on(Ip: float, omega: float, n_cycles: float, rate_model: str, intensities: Sequence[float], weights: Sequence[float],
                 single_intensities: Sequence[float], decades: float = 2.5, pts_per_cycle: int = 400) -> dict:
    """c_e of the orbit model on a given quadrature of the ensemble (``intensities``, ``weights``) and a given grid of
    single shots for the inversion (W/cm^2, ascending; :func:`c_e_from_ends`): the like-for-like reference of an SFA or
    TDSE clamp computed on the same shots. Returns the ensemble end, the single-shot ends and c_e in W/cm^2 (divide by
    I_sat)."""
    orb = cutoff_orbits(float(omega), float(n_cycles), int(pts_per_cycle))
    I = np.asarray(intensities, float)
    w = np.asarray(weights, float) / float(np.sum(weights))
    en = _grid(Ip, orb["omega"], float(max(I.max(), np.max(single_intensities))), orb)
    S = np.zeros_like(en)
    for Ik, wk in zip(I, w):
        S += wk * orbit_electron_spectrum(orb, float(Ik), Ip, en, rate_model)
    e_ens = end_half(en, S, decades)
    g = np.asarray(single_intensities, float)
    ends = np.array([end_half(en, orbit_electron_spectrum(orb, float(v), Ip, en, rate_model), decades) for v in g])
    return {"c_e_wcm2": c_e_from_ends(e_ens, g, ends), "ensemble_end": e_ens, "single_ends": ends.tolist()}


# ------------------------------------------------------------------------------------------- the SFA at the same definitions
def sfa_rescattered_envelope(intensity_wcm2: float, Ip: float, omega: float, n_cycles: float, energies: np.ndarray,
                             rate_model: str = "adk", curvature: float = 0.1, core="zero_range", chunk: int = 100,
                             axis: str = "both") -> np.ndarray:
    """The comb-averaged rescattered density p |M1|^2 along the polarization axis of one depleted SFA shot
    (``semiclassical.sfa_photoelectron_amplitudes``) on ``energies``.
    * ``axis``: ``"both"`` (default) adds the two directions along the axis (theta = 0 and pi), as the
      orbit model adds every half-cycle and an experiment along the axis records both; ``"forward"`` keeps theta = 0, a
      one-sided definition, which sees every other half-cycle: in a strongly depleted shot the dominant half-cycle
      may emit the other way.
    * The core: the zero-range core by default, whose rescattered density is a plateau from low
      energies to its end, as the orbit model's; ``core=None`` gives the Yukawa core, whose soft forward
      rescattering rises above the plateau at low energies (see the module docstring).
    * The time step: the phase-curvature criterion (curvature x dt^2 = ``curvature``) and, the
      alias condition up to the top of ``energies`` (``semiclassical.sfa_photoelectrons.alias_free_points``). """
    from ..semiclassical.sfa_photoelectrons import alias_free_points, sfa_photoelectron_amplitudes
    if axis not in ("both", "forward"):
        raise ValueError("axis: 'both' or 'forward'")
    E0 = math.sqrt(float(intensity_wcm2) / _AU_I)
    en = np.asarray(energies, float)
    A = E0 / omega
    rate = max(2 * A, math.sqrt(2 * en.max()) + A) * E0
    T = n_cycles * 2 * np.pi / omega
    n = max(int(np.ceil(T / math.sqrt(curvature / rate))) + 1, alias_free_points(T, A, Ip, float(en.max())), int(n_cycles * 200) + 1)
    t = np.linspace(0.0, T, n)
    F = E0 * np.sin(np.pi * t / T) ** 2 * np.cos(omega * t)
    th = np.array([0.0, np.pi]) if axis == "both" else np.array([0.0])
    r = sfa_photoelectron_amplitudes(F, t, Ip, en, th, rescattering=True, omega=omega, rate_model=rate_model, core=core, chunk=chunk)
    d = np.sqrt(2 * en) * np.sum(np.abs(r["M1"]) ** 2, axis=1)
    return comb_average(en, d, omega)


def comb_average(energies: np.ndarray, density: np.ndarray, omega: float) -> np.ndarray:
    """The geometric mean of ``density`` over one photon energy (the ATI comb), centred, over the points inside the grid
    at its two ends."""
    y = np.log10(np.maximum(np.asarray(density, float), 1e-300))
    k = max(int(round(omega / float(np.mean(np.diff(np.asarray(energies, float)))))), 1)
    box = np.ones(k)
    return 10 ** (np.convolve(y, box, mode="same") / np.convolve(np.ones_like(y), box, mode="same"))


def falling_envelope(S: np.ndarray) -> np.ndarray:
    """The non-increasing upper envelope of a spectrum on an ascending energy grid: max of S over E' >= E. The orbit
    model's spectra (sums of plateaus with falling tails) are non-increasing, so it leaves them unchanged; on SFA spectra
    it removes the interference minima inside the plateau, which the scale-free end would otherwise take for the end."""
    return np.maximum.accumulate(np.asarray(S, float)[::-1])[::-1]


def sfa_clamp_factors(Ip: float, omega: float, n_cycles: float, rate_model: str = "adk", *, xs: Sequence[float] = (0.35, 0.5),
                      n_modes: float = 4.0, n_nodes: int = 24, tail: float = 1e-5,
                      single_grid: Sequence[float] = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8), decades: float = 2.5,
                      de: float = 0.012, core="zero_range", e_top: Optional[float] = None, chunk: int = 100, axis: str = "both") -> dict:
    """c_e in the SFA at each mean ``x`` of ``xs``, with the definitions of :func:`electron_clamp_factor` applied to the
    comb-averaged rescattered density along the axis (:func:`sfa_rescattered_envelope`: both directions, the zero-range
    core by default): the ensemble over the Gamma law (``n_nodes`` nodes, tail probability down to ``tail``), its
    scale-free end (:func:`end_half` of the :func:`falling_envelope`, which leaves the orbit model's spectra unchanged;
    ``E_ref`` = 3 Up(<I>) is returned for the fixed-reference measure), and the inversion through depleted SFA single
    shots at ``single_grid`` x I_sat (:func:`c_e_from_ends`; computed once for all means). Every shot runs on one energy
    grid (``de`` apart, to ``e_top``; by default 1.25 times the orbit model's single-shot end of the strongest shot,
    ensemble node or single), alias-free up to its top. ``orbit_c_e_same_quadrature``: the orbit model on the same nodes
    and single shots (:func:`orbit_c_e_on`), the like-for-like comparison; its difference from the orbit model's
    converged c_e (:func:`electron_clamp_factor`) estimates the error of the nodes. Beyond a few I_sat the ends of the
    SFA's single shots jump between a main plateau and its shoulders, so its c_e also depends on ``single_grid`` there:
    refine the grid where c_e lies (``refine`` in docs/sfa_electron_clamp.py adds three shots inside every interval).

    Returns {x: result} with the keys of :func:`sfa_clamp_factor`."""
    from ..ensembles.estimators import GammaIntensityLaw
    from ..semiclassical.clamp_theory import saturation_intensity
    isat = float(saturation_intensity(Ip, omega, n_cycles, rate_model=rate_model, depletion=0.9))
    q = np.geomspace(float(tail), 0.5, int(n_nodes) // 2)
    u = np.concatenate([np.linspace(1e-4, 0.5, int(n_nodes) // 2, endpoint=False), (1.0 - q)[::-1]])
    w = np.gradient(u)
    w = w / w.sum()
    laws = {float(x): GammaIntensityLaw(float(x) * isat, float(n_modes)) for x in xs}
    nodes = {x: law.ppf(u) for x, law in laws.items()}
    I_top = max([float(np.max(single_grid)) * isat] + [float(v.max()) for v in nodes.values()])
    if e_top is None:
        e_top = 1.25 * single_shot_end(cutoff_orbits(float(omega), float(n_cycles), 400), I_top, Ip, rate_model=rate_model)
    en = np.arange(de, float(e_top), de)
    kw = dict(core=core, chunk=chunk, axis=axis)
    singles = [sfa_rescattered_envelope(f * isat, Ip, omega, n_cycles, en, rate_model, **kw) for f in single_grid]
    ends = np.array([end_half(en, falling_envelope(sp), decades) for sp in singles])
    g = np.asarray(single_grid, float)
    mono = rising_ends(ends)
    out = {}
    for x, nd in nodes.items():
        S = np.zeros_like(en)
        for I, wt in zip(nd, w):
            S += wt * sfa_rescattered_envelope(float(I), Ip, omega, n_cycles, en, rate_model, **kw)
        e_ens = end_half(en, falling_envelope(S), decades)
        c = c_e_from_ends(e_ens, g, ends)
        orb = orbit_c_e_on(Ip, omega, n_cycles, rate_model, nd, w, g * isat, decades)
        out[x] = {"c_e": c, "ensemble_end": e_ens, "E_ref": 3.0 * x * isat / _AU_I / (4 * omega**2),
                  "single_ends": dict(zip([float(v) for v in g], ends.tolist())), "I_sat": isat,
                  "orbit_c_e_same_quadrature": orb["c_e_wcm2"] / isat, "orbit_ensemble_end_same_quadrature": orb["ensemble_end"],
                  "orbit_single_ends": dict(zip([float(v) for v in g], orb["single_ends"])),
                  "x": x, "n_modes": n_modes, "n_nodes": n_nodes, "tail": tail, "max_node_intensity_over_isat": float(nd.max() / isat),
                  "rising_singles": int(mono.sum()), "core": core if isinstance(core, str) else ("yukawa" if core is None else getattr(core, "name", "tong_lin")),
                  "axis": axis, "rate_model": rate_model, "e_top": float(en[-1]), "energies": en, "ensemble_spectrum": S,
                  "single_spectra": np.array(singles), "node_intensities": nd, "node_weights": w, "measure": "half"}
    return out


def sfa_clamp_factor(Ip: float, omega: float, n_cycles: float, rate_model: str = "adk", *, x: float = 0.35, n_modes: float = 4.0,
                     n_nodes: int = 24, tail: float = 1e-5, single_grid: Sequence[float] = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8),
                     decades: float = 2.5, de: float = 0.012, core="zero_range", e_top: Optional[float] = None, chunk: int = 100,
                     axis: str = "both") -> dict:
    """c_e in the SFA at one mean ``x`` (:func:`sfa_clamp_factors`, whose docstring gives the definitions)."""
    return sfa_clamp_factors(Ip, omega, n_cycles, rate_model, xs=(x,), n_modes=n_modes, n_nodes=n_nodes, tail=tail, single_grid=single_grid,
                             decades=decades, de=de, core=core, e_top=e_top, chunk=chunk, axis=axis)[float(x)]
