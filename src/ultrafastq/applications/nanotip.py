# SPDX-License-Identifier: MIT
"""Strong-field photoemission from a metal needle tip under a quantum driver,
with post-selection on the per-shot photon number.

The tip is modelled as a single emitter with the work function as its
binding energy and a field-enhancement factor: the local field drives
direct (2U_p) and rescattered (≈10U_p) electrons, whose spectrum is built
from the shape of the SFA direct amplitude and a classical rescattering
plateau, times one emission weight per shot.  The emission of a shot is
counted once: the direct density |M(p)|² gives the distribution of the
electrons over energy, normalized to unit integral over the energy grid,
and the static tunnelling rate at the local field
(``semiclassical.sfa.adk_rate_absolute`` for a level bound by the work
function) gives their number.  That weight is a tunnelling formula: it
applies for local fields below the barrier-suppression field
F_BSI = I_p²/4 (0.0068 a.u. = 3.5 V/nm for a work function of 4.5 eV);
above it the formula is an extrapolation, whose logarithmic slope
2κ³/3E − 1 keeps falling (4.3 at 3.5 F_BSI), and ``spectrum`` returns the
ratio ``"E_local_over_bsi"``.  A bright quantum driver is an
ensemble of shots with different amplitudes; the shot-averaged spectrum
smears the plateau edge over the amplitude distribution, whereas
post-selecting shots by their photon number restores a plateau with a
sharp cutoff at 10U_p of the selected amplitude — the observation of
Heimerl *et al.*, Nat. Phys. 21, 1899 (2025) at a tungsten tip under
bright squeezed vacuum (1600 nm, ~25 fs, ~10¹¹ photons per pulse), where
the plateau appears only under post-selection.  Their two scalings with
the pulse energy are different quantities: the 5 %-cut-off of the
shot-averaged spectra (where the count rate has dropped to 5 % of each
spectrum's maximum) grows sub-linearly with the mean pulse energy, with a
fitted exponent of 0.65 ± 0.2 (Fig. 2b), while the cutoff of the
post-selected spectra grows linearly with the post-selected photon number,
as under coherent driving (Fig. 3c).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..media.tdse1d import ati_direct_amplitude
from ..semiclassical.sfa import adk_rate_absolute


@dataclass
class NanotipMedium:
    work_function_ev: float = 4.5          # tungsten
    enhancement: float = 5.0               # local field enhancement at the apex
    rescatter_fraction: float = 0.05       # plateau height relative to the direct yield at 2U_p
    edge_width_up: float = 0.5             # smoothness of the 10U_p cutoff in units of U_p
    name: str = "nanotip"

    @property
    def Ip(self) -> float:
        return self.work_function_ev / 27.211386

    def spectrum(self, E0: float, omega: float, energies_au: np.ndarray, n_cycles: float = 6.0, pts_per_cycle: int = 80) -> dict:
        """Electron energy spectrum for a shot of field amplitude E0 (before
        enhancement): the shape of the direct electrons from the SFA amplitude
        at the local field (unit integral over ``energies_au``, an ascending
        grid that covers them, 0 to 2U_p) plus a classical rescattering plateau
        up to 10U_p (``rescatter_fraction`` of the direct shape's maximum),
        times the tunnelling rate at the local field (``"weight"``), which
        counts the shot's emission once.  ``"E_local_over_bsi"`` is the local
        field over the barrier-suppression field I_p²/4, below which the
        tunnelling weight applies."""
        E_loc = self.enhancement * E0
        Up = E_loc**2 / (4 * omega**2)
        T = 2 * np.pi / omega
        t = np.linspace(0, n_cycles * T, int(n_cycles * pts_per_cycle), endpoint=False)
        field = E_loc * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
        p = np.sqrt(2 * np.maximum(energies_au, 1e-9))
        direct = np.abs(ati_direct_amplitude(field, t, p, self.Ip)) ** 2
        # the shape of the direct electrons: the SFA density carries the emission probability of the shot, which the
        # weight below supplies, so it is normalized (unit integral over the grid; unit maximum on a single energy)
        norm = float(np.trapezoid(direct, energies_au)) if np.size(energies_au) > 1 else float(np.max(direct))
        direct = direct / norm if norm > 0 else np.zeros_like(direct)
        direct_ref = float(np.max(direct))
        cutoff = 10.007 * Up + 0.538 * self.Ip
        plateau = self.rescatter_fraction * direct_ref * 0.5 * (1 - np.tanh((energies_au - cutoff) / (self.edge_width_up * Up))) * (energies_au > 2 * Up)
        weight = float(adk_rate_absolute(E_loc, self.Ip))
        spec = (direct + plateau) * weight
        return {"energies": energies_au, "spectrum": spec, "direct": direct * weight, "plateau": plateau * weight, "Up_local": Up,
                "cutoff_classical": cutoff, "E_local": E_loc, "weight": weight, "E_local_over_bsi": float(E_loc / (self.Ip**2 / 4.0))}


def spectrum_cutoff_energy(energies: np.ndarray, spectrum: np.ndarray, level_db: float = 10.0, plateau_from: Optional[float] = None,
                           fraction_of_max: Optional[float] = None) -> float:
    """Operational cutoff: the highest energy at which the spectrum stays within ``level_db`` of its plateau level, the
    maximum above ``plateau_from`` (default: the upper half of the energy grid's lower decade, i.e. the rescattering
    region). With ``fraction_of_max`` it is instead the highest energy at which the spectrum is at least that fraction
    of its maximum over the whole grid: 0.05 is the 5 %-cut-off of Heimerl et al. (2025). A value at the top of the grid
    means the grid ends before the cutoff."""
    s = np.asarray(spectrum, float)
    e = np.asarray(energies, float)
    if fraction_of_max is not None:
        if s.max() <= 0:
            return 0.0
        return float(e[np.nonzero(s >= float(fraction_of_max) * s.max())[0][-1]])
    start = plateau_from if plateau_from is not None else e[0] + 0.15 * (e[-1] - e[0])
    region = e >= start
    if not np.any(region) or s[region].max() <= 0:
        return 0.0
    thr = s[region].max() * 10 ** (-level_db / 10)
    above = np.where(region & (s >= thr))[0]
    return float(e[above[-1]]) if len(above) else 0.0


def postselected_spectra(driver, tip: NanotipMedium, E0_mean: float, omega: float, energies_au: np.ndarray, n_samples: int = 24,
                         photon_bins: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 4.0, 100.0), level_db: float = 10.0, **kw) -> dict:
    """Shot-averaged and photon-number-post-selected electron spectra of a
    quantum driver.  Shots are the ensemble nodes; the photon number of a
    shot is proportional to its intensity, ``N/⟨N⟩ = (E/E₀)²``, and the bins
    are given in units of ⟨N⟩."""
    from ..experiment import _stratified_nodes
    nodes, weights, _, _ = _stratified_nodes(driver, E0_mean, n_samples)
    nodes = np.asarray(nodes, float)
    weights = np.asarray(weights, float)
    spectra = np.array([tip.spectrum(float(E), omega, energies_au, **kw)["spectrum"] for E in nodes])
    avg = np.einsum("k,ke->e", weights, spectra)
    N_rel = (nodes / E0_mean) ** 2
    bins = []
    for lo, hi in zip(photon_bins[:-1], photon_bins[1:]):
        sel = (N_rel >= lo) & (N_rel < hi)
        if not np.any(sel):
            continue
        w = weights[sel] / weights[sel].sum()
        s = np.einsum("k,ke->e", w, spectra[sel])
        E_sel = float(np.sqrt(np.sum(w * nodes[sel] ** 2)))
        Up = (tip.enhancement * E_sel) ** 2 / (4 * omega**2)
        bins.append({"N_over_mean": (float(lo), float(hi)), "weight": float(weights[sel].sum()), "spectrum": s,
                     "cutoff": spectrum_cutoff_energy(energies_au, s, level_db), "cutoff_classical": 10.007 * Up + 0.538 * tip.Ip,
                     "E_selected": E_sel})
    coh = tip.spectrum(E0_mean, omega, energies_au, **kw)
    return {"energies": energies_au, "shot_averaged": avg, "coherent": coh["spectrum"], "bins": bins, "nodes": nodes, "weights": weights,
            "cutoff_shot_averaged": spectrum_cutoff_energy(energies_au, avg, level_db), "cutoff_coherent": spectrum_cutoff_energy(energies_au, coh["spectrum"], level_db),
            "cutoff_classical_mean": coh["cutoff_classical"],
            "scope": "single emitter with field enhancement; SFA direct electrons plus a classical rescattering plateau; ensemble of shots, post-selected by photon number"}


def cutoff_energy_scaling(driver, tip: NanotipMedium, E0_values: Sequence[float], omega: float, energies_au: np.ndarray, n_samples: int = 16,
                          level_db: float = 10.0, fraction_of_max: Optional[float] = 0.05, max_top_share: float = 0.5, **kw) -> dict:
    """Cutoff of the shot-averaged spectrum (``exponent``) and of the coherent spectrum at the mean field
    (``exponent_coherent``) versus pulse energy (∝ E₀²), with the fitted power-law exponents.

    The cutoff is the 5 %-cut-off of Heimerl et al. (2025), the highest energy at which the count rate is at least
    ``fraction_of_max`` of the spectrum's maximum; their measured exponent, 0.65 ± 0.2, is that of the
    shot-averaged spectra against the mean pulse energy, while their post-selected cutoffs scale linearly, as under
    coherent driving.  ``fraction_of_max=None`` gives the operational cutoff ``level_db`` below the plateau level of
    :func:`spectrum_cutoff_energy`, whose plateau region is tied to the energy grid.

    The shot average is a tail average: the tunnelling weight favours shots well above the mean intensity, so its
    cutoff needs an energy grid that contains it and enough nodes to resolve the bright tail.  Each row reports
    ``at_grid_top`` (a cutoff at the top of ``energies_au``) and ``top_node_share`` (the brightest node's share of
    the shot-averaged spectrum at its cutoff); ``valid`` is False, with a warning, when a shot-averaged cutoff sits
    at the grid top or the brightest node carries more than ``max_top_share`` of it, and ``valid_coherent`` when a
    coherent cutoff sits at the grid top.

"""
    import warnings

    e = np.asarray(energies_au, float)
    step = float(e[1] - e[0]) if e.size > 1 else 0.0
    rows = []
    for E0 in E0_values:
        ps = postselected_spectra(driver, tip, float(E0), omega, e, n_samples=n_samples, level_db=level_db, **kw)
        avg, coh = ps["shot_averaged"], ps["coherent"]
        if fraction_of_max is None:
            c_avg, c_coh = ps["cutoff_shot_averaged"], ps["cutoff_coherent"]
        else:
            c_avg = spectrum_cutoff_energy(e, avg, fraction_of_max=fraction_of_max)
            c_coh = spectrum_cutoff_energy(e, coh, fraction_of_max=fraction_of_max)
        i_c = int(np.clip(np.searchsorted(e, c_avg), 0, e.size - 1))
        if len(ps["nodes"]) > 1:                     # a single node (a coherent driver) is the whole ensemble
            spec_kw = {k: v for k, v in kw.items() if k in ("n_cycles", "pts_per_cycle")}
            top = ps["weights"][-1] * tip.spectrum(float(ps["nodes"][-1]), omega, e, **spec_kw)["spectrum"]
            share = float(top[i_c] / avg[i_c]) if avg[i_c] > 0 else 1.0
        else:
            share = 0.0
        rows.append({"E0": float(E0), "pulse_energy_rel": float(E0) ** 2, "cutoff": c_avg, "cutoff_coherent": c_coh,
                     "at_grid_top": bool(c_avg >= e[-1] - step), "coherent_at_grid_top": bool(c_coh >= e[-1] - step),
                     "top_node_share": share})
    x = np.log([r["pulse_energy_rel"] for r in rows])
    y = np.log([max(r["cutoff"], 1e-12) for r in rows])
    yc = np.log([max(r["cutoff_coherent"], 1e-12) for r in rows])
    valid = not any(r["at_grid_top"] or r["top_node_share"] > max_top_share for r in rows)
    valid_coh = not any(r["coherent_at_grid_top"] for r in rows)
    if not (valid and valid_coh):
        warnings.warn("cutoff_energy_scaling: " + ("a shot-averaged cutoff sits at the top of the energy grid or is carried by the "
                                                   "brightest node (raise the grid's top or n_samples); " if not valid else "")
                      + ("a coherent cutoff sits at the top of the energy grid; " if not valid_coh else "")
                      + "the exponent is not a measurement of the scaling", UserWarning, stacklevel=2)
    return {"rows": rows, "exponent": float(np.polyfit(x, y, 1)[0]), "exponent_coherent": float(np.polyfit(x, yc, 1)[0]),
            "valid": bool(valid), "valid_coherent": bool(valid_coh),
            "definition": f"{fraction_of_max:g} of the maximum" if fraction_of_max is not None else f"{level_db:g} dB below the plateau level"}


def edge_sharpness(energies: np.ndarray, spectrum: np.ndarray, window_ev: float = 5.0) -> float:
    """Steepness of the plateau edge: the most negative logarithmic slope
    of the spectrum (per eV) over any window of ``window_ev``; a sharp
    cutoff gives a large value, a superposition of plateaus with different
    cutoffs a small one."""
    e = np.asarray(energies, float) * 27.211386
    s = np.log(np.maximum(np.asarray(spectrum, float), 1e-300))
    n = max(2, int(window_ev / max(e[1] - e[0], 1e-9)))
    slopes = (s[n:] - s[:-n]) / (e[n:] - e[:-n])
    region = (e[:-n] > 0.2 * e[-1]) & (e[:-n] < 0.95 * e[-1])
    return float(-slopes[region].min()) if np.any(region) else 0.0
