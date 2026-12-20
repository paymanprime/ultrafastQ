# SPDX-License-Identifier: MIT
"""Quantum phase matching: the photon statistics of macroscopic harmonics under a fluctuating driver.

**The model.** Every shot of a quantum driver has its own peak intensity I, the node of its intensity law. A thin target
at focus sees I u across its Gaussian profile, with area weights du/u (u = exp(-2 r^2/w^2)). Each element radiates the
single-atom harmonic intensity S_q(I u) (``macroscopic_bsv.single_atom_grid``: SFA with depletion, or a medium of ``ultrafastq.media``)
and builds it up over the jet with the phase-matching factor F_q(eta) at its local ionization eta
(``macroscopic_bsv.phase_matching_factor``: neutral and plasma dispersion, absorption, normalized to one). The shot's
macroscopic harmonic is a coherent state of mean photon number

    Y_q(I) = sum_u w_u S_q(I u) F_q(eta(I u)),

since the elements add in intensity across the profile. Over shots, a mixture of coherent states has
g2 = <Y^2>/<Y>^2 and the same tails as Y.

**Why the driver's statistics survive the macroscopic sum.** The fluctuation of a shot is the driver's, which every atom
sees. It is common to all emitters (c = 1 in ``theory.correlated_emitters``), so it is not diluted by their number. Only
independent single-atom quantum noise dilutes, by the coherence law (``propagation.n_emitter_scaling``).

**What phase matching adds.** F_q depends on the shot through the plasma (eta grows with I). Strong shots are
phase-mismatched by their own free electrons, so phase matching filters the tail of the driver's law and lowers g2.

**References computed with the same shots** (``macroscopic_statistics``):
* ``single_atom``: F = 1 (the focal-averaged single-atom statistics);
* ``no_plasma``: F at eta = 0, independent of the shot. It factors out of g2, so g2 equals the single-atom value
  exactly. This identity is the module's closed-form check.

**A focused jet** (``focused_jet_statistics``). The thin-target model has no length or position of the jet beyond its 1D
phase matching. A jet of length L centred at z0 in the focus of a Gaussian beam of waist w0 is put through
``macroscopic_bsv.focused_spectrum`` shot by shot (straight lines with the longitudinal intensity, the Gouy and dipole
phases, the plasma and absorption, the phase integrated within each slice; the model of the paper's focusing tables), or
through the diffraction model ``harmonic_rz.macroscopic_hhg``. Each shot's yield is tabulated at log-spaced peak
intensities and interpolated. A short, dilute jet at the focus radiates the focal integral, so g2 tends to the
thin-target value without phase matching (``thin``); the jet's length and position move g2 through the local intensity
(away from the focus a harmonic lies nearer its cutoff and rises more steeply with the shot's energy) and through the
intensity dependence of the phase matching.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["focal_nodes", "macroscopic_shot_yields", "macroscopic_statistics", "focused_jet_statistics", "focused_jet_table",
           "coherence_slices"]


def focal_nodes(n: int = 48, u_min: float = 1e-3) -> tuple:
    """Relative intensities u in [u_min, 1] of a thin target at focus and their area weights (du/u, normalized)."""
    lu = np.linspace(np.log(u_min), 0.0, int(n))
    u = np.exp(lu)
    w = np.gradient(lu)                                   # du/u = d ln u
    return u, w / w.sum()


def macroscopic_shot_yields(grid: dict, shot_intensities_wcm2: Sequence[float], harmonics: Sequence[int], *, plasma: str = "peak",
                            phase_matching: str = "full", gas: str = "Ar", pressure_bar: float = 0.01, length_m: float = 1e-3,
                            wavelength_nm: float = 800.0, n_focal: int = 48, focal: str = "exact", u_min: float = 1e-3,
                            n_fine: int = 4000) -> np.ndarray:
    """Y_q(I) for every shot intensity (rows) and harmonic (columns).

    ``phase_matching``: ``"full"`` (F at the local ionization), ``"no_plasma"`` (F at eta = 0) or ``"none"`` (F = 1).

    ``focal``: ``"exact"`` (default) integrates the focal average in the log of the local intensity, x = ln(I u): with
    area weights du/u, Y_q(I) = int_{ln(I u_min)}^{ln I} S_q(e^x) F_q(eta(e^x)) dx / ln(1/u_min), a difference of one
    cumulative integral over the grid (``n_fine`` log-spaced points; the integrand vanishes below the grid's bottom).
    ``"nodes"`` is a quadrature of ``n_focal`` nodes uniform in ln u, which the step of the
    integrand at the grid's bottom leaves converging as 1/n_focal: for H19 of argon under single-mode BSV at 1.5e14
    W/cm^2 and 0.1 bar, g2 = 3.74, 3.85, 3.92, 3.95, 3.97 at 48-800 nodes against 3.98 exact."""
    from .macroscopic_bsv import _interp_log, phase_matching_factor
    h = np.asarray(grid["harmonics"], float)
    cols = [int(np.argmin(np.abs(h - q))) for q in harmonics]
    eta_key = "eta_peak" if plasma == "peak" else "eta_end"

    def pm(eta):
        if phase_matching == "none":
            return np.ones((np.size(eta), len(cols)))
        e = np.zeros_like(eta) if phase_matching == "no_plasma" else eta
        return phase_matching_factor(np.asarray(harmonics, float), e, gas=gas, pressure_bar=pressure_bar, length_m=length_m,
                                     wavelength_nm=wavelength_nm)
    if focal == "exact":
        Ig = np.asarray(grid["intensities"], float)
        x = np.linspace(np.log(Ig[0]), np.log(Ig[-1]), int(n_fine))
        spec, _, _ = _interp_log(grid, np.exp(x))
        eta = np.interp(x, np.log(Ig), grid[eta_key])
        f = spec[:, cols] * pm(eta)
        C = np.concatenate([np.zeros((1, len(cols))), np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x)[:, None], axis=0)])
        I = np.asarray(shot_intensities_wcm2, float)
        hi = np.log(np.clip(I, Ig[0], Ig[-1]))
        lo = np.log(np.clip(I * float(u_min), Ig[0], Ig[-1]))
        Y = np.array([np.interp(hi, x, C[:, j]) - np.interp(lo, x, C[:, j]) for j in range(len(cols))]).T
        return Y / np.log(1.0 / float(u_min))
    if focal != "nodes":
        raise ValueError("focal must be 'exact' or 'nodes'")
    u, wu = focal_nodes(n_focal, u_min)
    out = []
    for I in np.asarray(shot_intensities_wcm2, float):
        loc = I * u
        spec, k, f = _interp_log(grid, loc)
        S = spec[:, cols]
        eta = np.interp(np.log(np.clip(loc, grid["intensities"][0], grid["intensities"][-1])), np.log(grid["intensities"]), grid[eta_key])
        out.append(wu @ (S * pm(eta)))
    return np.array(out)


def macroscopic_statistics(grid: dict, mean_wcm2: float, harmonics: Sequence[int], *, n_modes: float = 1.0, n_nodes: int = 400,
                           tail: float = 1e-7, **kw) -> dict:
    """g2 and the mean yield of each harmonic under M-mode BSV of mean ``mean_wcm2``, for the full phase matching and the
    two references (see the module docstring); the shot quadrature is uniform in the probability below the median and
    geometric in the tail probability. Shots above the grid's last intensity are clipped to it (reported).

    g2 rests on the tail of the driver's law, so the quadrature needs many nodes: for H19 of argon under single-mode BSV
    at 1.5e14 W/cm^2 (0.1 bar) it gives 2.91, 3.54, 3.72, 3.74, 3.74 at 40, 80, 160, 320, 640 nodes. The registered
    prediction 9cadea5c (2.92), computed at 40 nodes, is a quadrature artefact and is superseded."""
    from ..ensembles.estimators import GammaIntensityLaw
    law = GammaIntensityLaw(float(mean_wcm2), float(n_modes))
    q = np.geomspace(float(tail), 0.5, int(n_nodes) // 2)
    p = np.concatenate([np.linspace(1e-6, 0.5, int(n_nodes) // 2, endpoint=False), (1 - q)[::-1]])
    w = np.gradient(p)
    w = w / w.sum()
    I = law.ppf(p)
    clipped = float(np.sum(w[I > grid["intensities"][-1]]))
    out = {"mean_wcm2": float(mean_wcm2), "n_modes": float(n_modes), "harmonics": list(harmonics), "probability_clipped": clipped}
    for mode in ("full", "no_plasma", "none"):
        Y = macroscopic_shot_yields(grid, np.minimum(I, grid["intensities"][-1]), harmonics, phase_matching=mode, **kw)
        m1, m2 = w @ Y, w @ Y**2
        key = {"full": "macroscopic", "no_plasma": "no_plasma", "none": "single_atom"}[mode]
        out[key] = {"mean": m1, "g2": m2 / np.maximum(m1, 1e-300) ** 2}
    return out


def _shot_quadrature(mean_wcm2: float, n_modes: float, n_nodes: int, tail: float) -> tuple:
    """Shot intensities and weights of the Gamma law: uniform in the probability below the median, geometric in the
    tail probability (the quadrature of :func:`macroscopic_statistics`)."""
    from ..ensembles.estimators import GammaIntensityLaw
    law = GammaIntensityLaw(float(mean_wcm2), float(n_modes))
    q = np.geomspace(float(tail), 0.5, int(n_nodes) // 2)
    p = np.concatenate([np.linspace(1e-6, 0.5, int(n_nodes) // 2, endpoint=False), (1 - q)[::-1]])
    w = np.gradient(p)
    return law.ppf(p), w / w.sum()


def coherence_slices(harmonics: Sequence[int], jet_length_m: float, *, pressure_bar: float, wavelength_m: float, minimum: int = 60) -> int:
    """Slices of a jet that resolve the plasma coherence length of fully ionized gas, pi / ((q - 1/q) r_e lambda rho),
    at the highest harmonic, one slice per coherence length (at least ``minimum``): the rule for the midpoint slices of
    ``harmonic_rz.macroscopic_hhg``. For H19 at 0.1 bar and 800 nm that length is 30 um: a 4-mm jet at 60 slices gave g2
    = 16.7, at 120 and 240 slices 5.11 and 5.10."""
    from .phasematching import R_E, RHO_ATM
    q = float(max(harmonics))
    dk = (q - 1.0 / q) * R_E * float(wavelength_m) * float(pressure_bar) * RHO_ATM
    lc = np.pi / dk if dk > 0 else np.inf
    return int(max(int(minimum), np.ceil(float(jet_length_m) / lc)))


def focused_jet_table(grid: dict, harmonics: Sequence[int], intensities_wcm2: Sequence[float], *, w0_m: float, jet_length_m: float,
                      jet_position_m: float = 0.0, pressure_bar: float = 0.01, gas: str = "Ar", wavelength_m: float = 800e-9,
                      model: str = "lines", n_r: Optional[int] = None, n_z: Optional[int] = None, trajectory: str = "short",
                      plasma: str = "peak", **kw) -> dict:
    """The macroscopic yield of each harmonic and its thin-jet focal reference at each peak intensity of
    ``intensities_wcm2`` (at the focus): the table behind :func:`focused_jet_statistics`.

    * ``model="lines"`` (default): ``macroscopic_bsv.focused_spectrum`` for one shot: straight lines through the jet,
      each with the longitudinal intensity, the Gouy phase, the dipole-phase gradient, neutral and plasma dispersion and
      absorption, the phase integrated exactly within each slice, lines added in intensity (no diffraction). The yield is
      the spectral density at q, as in the thin-target model, and its thin reference the same model in a jet of 0.01 z_R
      at 1e-4 bar at the jet's centre (the local intensity without phase matching). Converges fast: H19 of argon in a 1-mm jet at 0.1 bar, focus of a 30-um waist, g2 = 3.502,
      3.496, 3.499, 3.499, 3.499 at 24, 48, 96, 192, 384 lines (n_z 32 and 64 alike); defaults n_r = 96, n_z = 32.
    * ``model="rz"``: ``harmonic_rz.macroscopic_hhg`` (diffraction on a Hankel grid); the yield of the band q +- 1/2 and
      its own incoherent focal integral (``thin_limit``). Shots that ionize the gas fully carry radial phase structure the
      grid does not resolve: at 1e15 and 3e15 W/cm^2 the yields of H19 changed by factors up to 3.5 between 64 and 512
      radial points, so its g2 is uncertain by several per cent where strong shots matter; defaults
      n_r = 128 and :func:`coherence_slices`."""
    I_tab = np.asarray(intensities_wcm2, float)
    if model == "lines":
        from .macroscopic_bsv import focused_spectrum
        nr, nz = int(n_r or 96), int(n_z or 32)
        cols = [int(np.argmin(np.abs(np.asarray(grid["harmonics"], float) - q))) for q in harmonics]
        z_r = np.pi * float(w0_m) ** 2 / float(wavelength_m)
        common = dict(n_modes=0, gas=gas, wavelength_nm=float(wavelength_m) * 1e9, waist_um=float(w0_m) * 1e6, n_r=nr, plasma=plasma,
                      trajectory=trajectory)
        rows = [focused_spectrum(grid, float(It), pressure_bar=float(pressure_bar), length_m=float(jet_length_m),
                                 z_center_m=float(jet_position_m), n_z=nz, **common)["spectrum"][cols] for It in I_tab]
        thin = [focused_spectrum(grid, float(It), pressure_bar=1e-4, length_m=0.01 * z_r, z_center_m=float(jet_position_m), n_z=8,
                                 **common)["spectrum"][cols] for It in I_tab]
        eta_tab = np.asarray(grid["eta_peak"] if plasma == "peak" else grid["eta_end"], float)
        peak_eta = np.interp(np.log(np.clip(I_tab, grid["intensities"][0], grid["intensities"][-1])), np.log(grid["intensities"]), eta_tab)
        return {"intensities": I_tab, "yield": np.array(rows), "thin": np.array(thin), "peak_ionization": peak_eta, "n_r": nr, "n_z": nz,
                "harmonics": [int(q) for q in harmonics], "model": "lines", "observable": "spectral density at q"}
    if model != "rz":
        raise ValueError("model must be 'lines' or 'rz'")
    from .harmonic_rz import macroscopic_hhg
    nr = int(n_r or 128)
    nz = coherence_slices(harmonics, jet_length_m, pressure_bar=pressure_bar, wavelength_m=wavelength_m) if n_z is None else int(n_z)
    rows, thin, peak_eta = [], [], []
    for It in I_tab:
        r = macroscopic_hhg(grid, I_peak_wcm2=float(It), w0=float(w0_m), jet_length=float(jet_length_m), jet_position=float(jet_position_m),
                            pressure_bar=float(pressure_bar), gas=gas, wavelength=float(wavelength_m), orders=[int(q) for q in harmonics],
                            trajectory=trajectory, n_r=nr, n_z=nz, plasma=plasma != "none", ionization="end" if plasma == "end" else "peak",
                            **{"dipole_phase_intensity": "emission", **kw})
        rows.append(r["yield"])
        thin.append(r["thin_limit"])
        peak_eta.append(r["peak_ionization"])
    return {"intensities": I_tab, "yield": np.array(rows), "thin": np.array(thin), "peak_ionization": np.array(peak_eta), "n_r": nr, "n_z": nz,
            "harmonics": [int(q) for q in harmonics], "model": "rz", "observable": "yield of the band q +- 1/2"}


def focused_jet_statistics(grid: dict, mean_wcm2: float, harmonics: Sequence[int], *, w0_m: float, jet_length_m: float,
                           jet_position_m: float = 0.0, pressure_bar: float = 0.01, gas: str = "Ar", wavelength_m: float = 800e-9,
                           n_modes: float = 1.0, n_nodes: int = 160, tail: float = 1e-7, n_table: int = 24, model: str = "lines",
                           n_r: Optional[int] = None, n_z: Optional[int] = None, trajectory: str = "short", plasma: str = "peak",
                           table: Optional[dict] = None, **kw) -> dict:
    """g2 and the mean yield of each harmonic from a gas jet of length ``jet_length_m`` centred at ``jet_position_m``
    (positive after the focus) in the focus of a Gaussian beam of waist ``w0_m``, under M-mode BSV of mean peak intensity
    ``mean_wcm2`` at the focus (see the module docstring).

    The shots are the Gamma-law nodes of :func:`macroscopic_statistics` (shots above the grid's top are clipped to it,
    reported); each shot's yield comes from :func:`focused_jet_table` (``model``: the lines of ``focused_spectrum`` by
    default, or the diffraction model of ``harmonic_rz``) at ``n_table`` log-spaced peak intensities spanning the shots,
    interpolated log-log (a shot whose peak lies below the grid's bottom radiates nothing), or from a given ``table`` of
    the same geometry (a different shot quadrature then costs nothing). ``thin`` is the same statistics of the table's
    thin-jet reference."""
    I, w = _shot_quadrature(mean_wcm2, n_modes, n_nodes, tail)
    Ig = np.asarray(grid["intensities"], float)
    clipped = float(np.sum(w[I > Ig[-1]]))
    I_used = np.minimum(I, Ig[-1])
    if table is None:
        tab_I = np.geomspace(max(float(I_used.min()), float(Ig[0])), float(I_used.max()), int(n_table))
        table = focused_jet_table(grid, harmonics, tab_I, w0_m=w0_m, jet_length_m=jet_length_m, jet_position_m=jet_position_m,
                                  pressure_bar=pressure_bar, gas=gas, wavelength_m=wavelength_m, model=model, n_r=n_r, n_z=n_z,
                                  trajectory=trajectory, plasma=plasma, **kw)
    tab = np.asarray(table["intensities"], float)

    def per_shot(values):
        lt = np.log(np.maximum(np.asarray(values, float), 1e-300))
        x = np.log(np.clip(I_used, tab[0], tab[-1]))
        Y = np.array([np.exp(np.interp(x, np.log(tab), lt[:, j])) for j in range(lt.shape[1])]).T
        Y[I_used < Ig[0]] = 0.0
        return Y
    out = {"mean_wcm2": float(mean_wcm2), "n_modes": float(n_modes), "harmonics": [int(q) for q in harmonics], "probability_clipped": clipped,
           "table": table, "table_intensities": tab, "table_yields": table["yield"], "table_peak_ionization": table["peak_ionization"],
           "beyond_table": float(np.sum(w[(I_used > tab[-1] * (1 + 1e-9)) | ((I_used < tab[0] * (1 - 1e-9)) & (I_used >= Ig[0]))])),
           "geometry": {"w0_m": float(w0_m), "jet_length_m": float(jet_length_m), "jet_position_m": float(jet_position_m),
                        "z_R_m": float(np.pi * w0_m**2 / wavelength_m), "pressure_bar": float(pressure_bar), "gas": gas,
                        "n_r": int(table["n_r"]), "n_z": int(table["n_z"]), "model": table.get("model", model)}}
    for key, values in (("macroscopic", table["yield"]), ("thin", table["thin"])):
        Y = per_shot(values)
        m1, m2 = w @ Y, w @ Y**2
        out[key] = {"mean": m1, "g2": m2 / np.maximum(m1, 1e-300) ** 2}
    return out
