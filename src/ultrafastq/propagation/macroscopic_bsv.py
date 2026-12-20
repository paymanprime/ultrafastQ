# SPDX-License-Identifier: MIT
"""What a spectrometer records from a BSV-driven gas target: the single-atom ensemble put through focal-volume averaging
and longitudinal phase matching.

Every shot of a quantum driver has its own peak intensity (the node of the BSV intensity law); within the shot the
thin target in the focal plane sees the Gaussian profile I_shot u, with the fraction of the target at relative
intensity u distributed as du/u (:func:`ultrafastq.ensembles.core.focal_volume`, ``geometry="thin"``).  Each element
radiates the single-atom harmonic intensity S_q(I) of the strong-field approximation with ground-state depletion, and its
contribution builds up over the jet length L with the Constant et al. factor
F_q = [1 + e^(-L/L_abs) - 2 cos(Delta k L) e^(-L/2L_abs)] / (Delta k^2 + 1/4L_abs^2), normalized to L^2, where
Delta k = q k_1 Delta n rho (1 - eta) - (q - 1/q) r_e lambda eta rho holds neutral and plasma dispersion at the local
ionization eta and L_abs = 1/(rho sigma_q).  Elements add in intensity (radially incoherent) and shots add in
intensity (the spectrometer integrates over shots).  The plasma seen at emission is bracketed by the ionization at the
pulse peak and at its end.  Neglected: driver reshaping by the plasma, transverse phase structure and the Gouy and
dipole-phase gradients (a jet short compared with the confocal parameter, at focus)."""

from __future__ import annotations

from typing import Optional

import numpy as np


def single_atom_grid(intensities_wcm2, *, Ip: float = 0.5792, omega: float = 0.057, n_cycles: float = 8.0,
                     pts_per_cycle: int = 500, rate_model: str = "adk", medium=None) -> dict:
    """Single-atom SFA spectra with ground-state depletion on an intensity grid, with the ground-state depletion at the
    pulse peak and at the end of the pulse (one common harmonic grid).

    ``medium`` (e.g. :class:`media.TDSEAtom3D`) takes the spectra and depletions from the medium's responses instead of
    the SFA: the depletion at the end is ``ground_state_depletion`` and at the peak 1 - P_ground at the middle of the
    pulse (``record_ground``). Such a grid has no SFA rate model (``rate_model`` None): a propagated driver
    (:func:`harmonic_rz.macroscopic_hhg`) then needs one explicitly, e.g. a map of :mod:`strong_field.calibration`
    fitted to the medium's depletion curve."""
    from ..semiclassical.sfa import ground_state_survival, sfa_dipole_response
    from ..utils import intensity_wcm2_to_E0_au
    spectra, eta_end, eta_peak, h0 = [], [], [], None
    if medium is not None:
        for i in np.asarray(intensities_wcm2, float):
            r = medium.response(intensity_wcm2_to_E0_au(i), omega, n_cycles=n_cycles, pts_per_cycle=int(pts_per_cycle),
                                record_ground=True)
            h = np.asarray(r["harmonics"])
            if h0 is None:
                h0 = h
            spectra.append(np.interp(h0, h, np.asarray(r["spectrum"]), left=0.0, right=0.0))
            pt = np.asarray(r["ground_population_t"])
            eta_end.append(float(r["ground_state_depletion"]))
            eta_peak.append(float(1 - pt[len(pt) // 2]))
        return {"intensities": np.asarray(intensities_wcm2, float), "harmonics": h0, "spectra": np.array(spectra),
                "eta_end": np.array(eta_end), "eta_peak": np.array(eta_peak), "Ip": Ip, "omega": omega, "n_cycles": n_cycles,
                "rate_model": None, "medium": getattr(medium, "name", type(medium).__name__)}
    for i in np.asarray(intensities_wcm2, float):
        e0 = intensity_wcm2_to_E0_au(i)
        g = sfa_dipole_response(e0, omega, Ip, n_cycles=n_cycles, pts_per_cycle=int(pts_per_cycle), depletion=True,
                                rate_model=rate_model)
        h = np.asarray(g["harmonics"])
        if h0 is None:
            h0 = h
        spectra.append(np.interp(h0, h, np.asarray(g["spectrum"])))
        t = np.asarray(g["t"])
        field = e0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
        pop = np.asarray(ground_state_survival(t, field, Ip, rate_model=rate_model, omega=omega)["population"])
        eta_end.append(float(1 - pop[-1]))
        eta_peak.append(float(1 - pop[len(pop) // 2]))
    return {"intensities": np.asarray(intensities_wcm2, float), "harmonics": h0, "spectra": np.array(spectra),
            "eta_end": np.array(eta_end), "eta_peak": np.array(eta_peak), "Ip": Ip, "omega": omega, "n_cycles": n_cycles,
            "rate_model": rate_model}


MAX_LOCAL_ELEMENTS = 16384         # shots times focal shells in one batch of macroscopic_spectrum


def _interp_log(grid: dict, local_i: np.ndarray):
    """Log-log interpolation of the grid spectra (rows) and depletions at local intensities."""
    li = np.log(grid["intensities"])
    x = np.log(np.clip(local_i, grid["intensities"][0], grid["intensities"][-1]))
    k = np.clip(np.searchsorted(li, x) - 1, 0, li.size - 2)
    f = ((x - li[k]) / (li[k + 1] - li[k]))[:, None]
    ls = np.log(np.maximum(grid["spectra"], 1e-300))
    spec = np.exp((1 - f) * ls[k] + f * ls[k + 1])
    spec[local_i < grid["intensities"][0]] = 0.0
    return spec, k, f[:, 0]


def phase_matching_factor(harmonics, eta, *, gas: str = "Ar", pressure_bar: float = 0.01, length_m: float = 1e-3,
                          wavelength_nm: float = 800.0) -> np.ndarray:
    """Normalized longitudinal build-up F_q/L^2 (one for perfect phase matching without absorption) for each harmonic
    (columns) at each local ionization eta (rows)."""
    from .phasematching import GAS_DELTA_N_800, R_E, RHO_ATM, xuv_cross_section
    q = np.maximum(np.asarray(harmonics, float), 1.0)
    eta = np.atleast_1d(np.asarray(eta, float))[:, None]
    lam = wavelength_nm * 1e-9
    k1 = 2 * np.pi / lam
    rho = pressure_bar * RHO_ATM
    dn = GAS_DELTA_N_800[gas] * pressure_bar
    dk = q * k1 * dn * (1 - eta) - (q - 1 / q) * R_E * lam * eta * rho
    sigma = np.array([xuv_cross_section(gas, float(x) * 1239.84193 / wavelength_nm) for x in q])
    absorbed = rho * sigma > 0                         # false for a harmonic below the ionization threshold of the gas
    with np.errstate(divide="ignore"):
        l_abs = 1.0 / (rho * sigma)
    L = float(length_m)
    x = L / l_abs
    num = 1 + np.exp(-x) - 2 * np.cos(dk * L) * np.exp(-x / 2)
    den = dk**2 + 1 / (4 * l_abs**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = num / den / L**2
    if not np.all(absorbed):                           # without absorption: sinc^2(Delta k L / 2), one at Delta k = 0
        f[:, ~absorbed] = np.sinc(dk[:, ~absorbed] * L / (2 * np.pi)) ** 2
    return f


def phase_matching_amplitude(harmonics, eta, *, gas: str = "Ar", pressure_bar: float = 0.01, length_m: float = 1e-3,
                             wavelength_nm: float = 800.0) -> dict:
    """The complex longitudinal build-up of :func:`phase_matching_factor`: the field at the exit of the jet, b_q = (1/L)
    int_0^L exp(i Delta k z) exp(-(L - z)/(2 L_abs)) dz = [1 - exp(-(i Delta k + 1/2L_abs) L)] / [(i Delta k + 1/2L_abs)
    L] up to the exit phase, with |b_q|^2 the factor; and the mean transmission of light emitted uniformly along the
    jet, tau_q = (L_abs/L)(1 - exp(-L/L_abs)), which attenuates emission that adds in intensity (``correlations.jet``).
    Returns ``b`` (rows: eta; columns: harmonics), ``tau`` (per harmonic), ``delta_k`` and ``l_abs``."""
    from .phasematching import GAS_DELTA_N_800, R_E, RHO_ATM, xuv_cross_section
    q = np.maximum(np.asarray(harmonics, float), 1.0)
    eta = np.atleast_1d(np.asarray(eta, float))[:, None]
    lam = wavelength_nm * 1e-9
    k1 = 2 * np.pi / lam
    rho = pressure_bar * RHO_ATM
    dn = GAS_DELTA_N_800[gas] * pressure_bar
    dk = q * k1 * dn * (1 - eta) - (q - 1 / q) * R_E * lam * eta * rho
    sigma = np.array([xuv_cross_section(gas, float(x) * 1239.84193 / wavelength_nm) for x in q])
    with np.errstate(divide="ignore"):
        l_abs = 1.0 / (rho * sigma)                    # infinite below the ionization threshold of the gas
    L = float(length_m)
    z = (1j * dk + 0.5 / l_abs) * L
    flat = z == 0                                      # neither mismatch nor absorption: b = 1
    zs = np.where(flat, 1.0, z)
    b = np.where(flat, 1.0, -np.expm1(-zs) / zs)
    with np.errstate(invalid="ignore"):
        tau = np.where(rho * sigma > 0, l_abs / L * -np.expm1(-L / l_abs), 1.0)
    return {"b": b, "tau": tau, "delta_k": dk, "l_abs": l_abs}


def macroscopic_spectrum(grid: dict, mean_wcm2: float, *, n_modes: int = 1, n_nodes: int = 24, gas: str = "Ar",
                         pressure_bar: float = 0.01, length_m: float = 1e-3, wavelength_nm: float = 800.0,
                         focal_nodes: int = 24, i_min_fraction: float = 0.01, plasma: str = "peak",
                         focal: bool = True, phase_matching: bool = True, estimator=None, rng=None,
                         shot_table: Optional[int] = None) -> dict:
    """Shot-averaged spectrum of a BSV (``n_modes`` >= 1) or coherent (``n_modes = 0``) driver after focal averaging
    over a thin target and longitudinal phase matching.  ``plasma`` = "peak" or "end" selects the ionization that
    sets the plasma dispersion.

    ``estimator`` (``None`` keeps the ``n_nodes`` stratified nodes): ``"plain"``, ``"importance"``, ``"stratified"`` or
    ``"qmc"``, or a dict with ``kappa``, ``self_normalized`` and ``n_boot``, draws ``n_nodes`` shots from the Gamma law
    of the ``n_modes`` modes with their weights; the result then carries ``"estimate"`` with bootstrap replicas of the
    spectrum over shots and ``beyond_grid_fraction``, the weighted share of shots above the top of the single-atom grid
    (their spectra are those of the top grid point).

    Large ensembles are summed in batches of shots, so that the memory scales with a batch and not with the shots times
    the focal shells. ``shot_table`` (with an estimator) tabulates the response of one shot (its focal average and phase
    matching) at that many log-spaced intensities, from the smallest shot (or the bottom of the single-atom grid, below
    which a shot radiates nothing) to the largest, and interpolates it log-log, so that the cost does not grow with the
    number of shots (with 200 points the 20-40 dB ends of the thin-target tables move by at most one step of the
    harmonic grid, 0.125 order, against the direct sum, and the spectra by at most 2 %)."""
    from ..drivers import BSVDriver
    from ..ensembles.core import focal_volume
    from ..experiment import _stratified_nodes
    from ..utils import E0_au_to_intensity_wcm2, intensity_wcm2_to_E0_au
    est_info = None
    if n_modes >= 1 and estimator is not None:
        from ..ensembles.estimators import GammaIntensityLaw, sample_intensities
        spec_e = {"method": estimator} if isinstance(estimator, str) else dict(estimator)
        spec_e.setdefault("kappa", 2.0)
        spec_e.setdefault("self_normalized", False)
        spec_e.setdefault("n_boot", 200)
        sh = sample_intensities(GammaIntensityLaw(float(mean_wcm2), float(n_modes)), int(n_nodes), spec_e["method"],
                                rng=np.random.default_rng() if rng is None else rng, kappa=float(spec_e["kappa"]),
                                self_normalized=bool(spec_e["self_normalized"]))
        shots, w_shot = sh.intensities, sh.weights
        est_info = {**spec_e, "n": int(n_nodes), "ess": sh.ess,
                    "beyond_grid_fraction": float(np.sum(w_shot[shots > np.max(grid["intensities"])]) / np.sum(w_shot))}
    elif n_modes >= 1:
        amps, w_shot, _, _ = _stratified_nodes(BSVDriver(int(n_modes)), intensity_wcm2_to_E0_au(mean_wcm2), int(n_nodes))
        shots = np.array([E0_au_to_intensity_wcm2(float(a)) for a in amps])
        w_shot = np.asarray(w_shot, float)
    else:
        shots, w_shot = np.array([float(mean_wcm2)]), np.array([1.0])
    if focal:
        ens = focal_volume(int(focal_nodes), peak=1.0, geometry="thin", i_min_fraction=float(i_min_fraction))
        u = np.array([p["intensity"] for p in ens.members])
        wu = np.asarray(ens.weights, float)
    else:
        u, wu = np.array([1.0]), np.array([1.0])
    eta_tab = grid["eta_peak"] if plasma == "peak" else grid["eta_end"]
    n_u, n_h = len(u), np.asarray(grid["harmonics"]).size

    def local_response(local):
        spec, k, f = _interp_log(grid, local)
        eta = (1 - f) * eta_tab[k] + f * eta_tab[np.minimum(k + 1, eta_tab.size - 1)]
        if phase_matching:
            spec = spec * phase_matching_factor(grid["harmonics"], eta, gas=gas, pressure_bar=pressure_bar, length_m=length_m,
                                                wavelength_nm=wavelength_nm)
        return spec, eta

    per_shot = None
    if len(shots) * n_u <= MAX_LOCAL_ELEMENTS and not (shot_table and est_info is not None):
        local = (shots[:, None] * u[None, :]).ravel()          # one batch
        weight = (w_shot[:, None] * wu[None, :]).ravel()
        spec, eta = local_response(local)
        total = np.sum(weight[:, None] * spec, axis=0)
        eta_mean = float(np.sum(weight * eta) / np.sum(weight))
        if est_info is not None:
            per_shot = (wu[None, :, None] * spec.reshape(len(shots), n_u, -1)).sum(axis=1)
    else:
        def responses(intensities):                           # per shot: sum_u wu S(u I) F_q and sum_u wu eta(u I), in batches
            step = max(1, MAX_LOCAL_ELEMENTS // n_u)
            R, E = np.empty((len(intensities), n_h)), np.empty(len(intensities))
            for b in range(0, len(intensities), step):
                spec, eta = local_response((intensities[b:b + step, None] * u[None, :]).ravel())
                R[b:b + step] = (wu[None, :, None] * spec.reshape(-1, n_u, n_h)).sum(axis=1)
                E[b:b + step] = (wu[None, :] * eta.reshape(-1, n_u)).sum(axis=1)
            return R, E
        lo = max(float(np.min(shots)), float(grid["intensities"][0]))      # a shot below the grid radiates nothing
        if shot_table and est_info is not None and len(shots) > int(shot_table) and float(np.max(shots)) > lo:
            tab = np.geomspace(lo, float(np.max(shots)), int(shot_table))
            R, E = responses(tab)
            lt = np.log(tab)
            x = np.log(np.clip(shots, tab[0], tab[-1]))
            k = np.clip(np.searchsorted(lt, x) - 1, 0, lt.size - 2)
            f = (x - lt[k]) / (lt[k + 1] - lt[k])
            lr = np.log(np.maximum(R, 1e-300))
            per_shot = np.exp((1 - f)[:, None] * lr[k] + f[:, None] * lr[k + 1])
            per_shot[((R[k] <= 0) & (R[k + 1] <= 0)) | (shots < float(grid["intensities"][0]))[:, None]] = 0.0
            eta_shot = (1 - f) * E[k] + f * E[k + 1]
            est_info["shot_table"] = int(shot_table)
        else:
            per_shot, eta_shot = responses(shots)
        total = w_shot @ per_shot
        eta_mean = float(np.sum(w_shot * eta_shot) / (np.sum(w_shot) * np.sum(wu)))
    out = {"harmonics": grid["harmonics"], "spectrum": total, "mean_wcm2": float(mean_wcm2), "n_modes": int(n_modes),
           "local_eta_mean": eta_mean}
    if est_info is not None:                         # per-shot spectra (focal points summed) and their bootstrap
        from ..ensembles.estimators import IID_DESIGNS, estimate_spectrum
        if est_info["method"] in IID_DESIGNS:
            _, reps = estimate_spectrum(per_shot, w_shot, n_boot=int(est_info["n_boot"]), rng=np.random.default_rng(12345),
                                        self_normalized=bool(est_info["self_normalized"]), design=est_info["method"])
        else:                                        # stratified or qmc shots: no bootstrap interval
            reps = None
            est_info["interval"] = "none: the bootstrap over shots needs independent shots (plain or importance)"
        est_info["replicas"] = reps
        out["estimate"] = est_info
    return out



def focused_spectrum(grid: dict, mean_wcm2: float, *, n_modes: int = 1, n_nodes: int = 24, gas: str = "Ar",
                     pressure_bar: float = 0.01, length_m: float = 1e-3, wavelength_nm: float = 800.0,
                     waist_um: float = 30.0, z_center_m: float = 0.0, n_z: int = 16, n_r: int = 12,
                     r_max_w0: float = 1.6, plasma: str = "peak", dipole_phase: bool = True,
                     trajectory: str = "short", spatial_modes: float = 1.0) -> dict:
    """Shot-averaged spectrum of a medium of length ``length_m`` centred at ``z_center_m`` from the focus of a Gaussian
    beam of waist ``waist_um``, with the longitudinal intensity variation, the Gouy phase and the dipole-phase gradient.

    Along each transverse line at radius r the harmonic field builds up coherently,
    ``E_q(r) = (1/L) sum_z sqrt(S_q(I(r, z))) exp(i phi_q(r, z)) exp(-(z_end - z)/2L_abs) dz``, with
    ``phi_q = int dk_q dz`` and ``dk_q = q k_1 dn rho (1 - eta) - (q - 1/q) r_e lambda eta rho - (q - 1)/(z_R (1 + zeta^2))
    - alpha_q dI/dz`` (neutral and plasma dispersion at the local ionization eta; the Gouy phase of the driver times q
    less the harmonic's own, which has the same confocal parameter, (q - 1)/z_R; the short-trajectory dipole phase of
    :func:`~ultrafastq.propagation.phasematching.dipole_phase_coefficient` at 800 nm, scaled as lambda^3), and
    ``I(r, z) = I_shot exp(-2 r^2 / w(z)^2) / (1 + zeta^2)``, ``zeta = z/z_R``, ``z_R = pi w_0^2/lambda``.  Lines add
    in intensity over the transverse plane (weights 2 pi r dr up to ``r_max_w0`` w_0) and shots add in intensity.  The
    lines are straight (paraxial, a medium up to about 2 z_R).  For a medium short compared with z_R, at focus and
    without dispersion, the result tends to the thin-target focal average of :func:`macroscopic_spectrum`.

    The slices integrate the phase exactly within each slice (:func:`slice_sum`), so a slice may span many radians of a
    harmonic's mismatch without aliasing; ``max_phase_step`` reports the largest phase a slice spans over the harmonics
    within 60 dB of each line's brightest.

    ``spatial_modes`` K_s: a speckled focus of K_s independent coherence areas holding the same photon number has a
    K_s times lower mean intensity per area; at a given local mean the shot-averaged spectrum equals the single-mode
    one, so the variant is this function at ``mean_wcm2 / K_s`` (coherence areas add in intensity, as lines do here)."""
    from ..drivers import BSVDriver
    from ..experiment import _stratified_nodes
    from ..utils import E0_au_to_intensity_wcm2, intensity_wcm2_to_E0_au
    from .phasematching import GAS_DELTA_N_800, R_E, RHO_ATM, dipole_phase_coefficient, xuv_cross_section
    mean = float(mean_wcm2) / float(spatial_modes)
    if n_modes >= 1:
        amps, w_shot, _, _ = _stratified_nodes(BSVDriver(int(n_modes)), intensity_wcm2_to_E0_au(mean), int(n_nodes))
        shots = np.array([E0_au_to_intensity_wcm2(float(a)) for a in amps])
        w_shot = np.asarray(w_shot, float)
    else:
        shots, w_shot = np.array([mean]), np.array([1.0])
    lam = wavelength_nm * 1e-9
    k1 = 2 * np.pi / lam
    w0 = waist_um * 1e-6
    z_r = np.pi * w0**2 / lam
    L = float(length_m)
    z = float(z_center_m) - L / 2 + (np.arange(int(n_z)) + 0.5) * L / int(n_z)
    dz = L / int(n_z)
    zeta = z / z_r
    r = (np.arange(int(n_r)) + 0.5) * (r_max_w0 * w0 / int(n_r))
    w_r = 2 * np.pi * r * (r_max_w0 * w0 / int(n_r))
    w_r = w_r / w_r.sum()
    q = np.maximum(np.asarray(grid["harmonics"], float), 1.0)
    rho = pressure_bar * RHO_ATM
    dn = GAS_DELTA_N_800[gas] * pressure_bar
    sigma = np.array([xuv_cross_section(gas, float(x) * 1239.84193 / wavelength_nm) for x in q])
    att = np.exp(-(z[-1] + dz / 2 - z)[:, None] * rho * sigma[None, :] / 2)          # amplitude absorption to the exit
    gouy = -(q - 1)[None, :] / (z_r * (1 + zeta**2))[:, None]      # driver Gouy times q minus the harmonic's own (same z_R)
    alpha = dipole_phase_coefficient(trajectory, None) * (wavelength_nm / 800.0) ** 3 if dipole_phase else 0.0
    eta_tab = grid["eta_peak"] if plasma == "peak" else grid["eta_end"]
    total = np.zeros(q.size)
    max_step = 0.0
    for i_s, I_shot in enumerate(shots):
        for i_r, rr in enumerate(r):
            prof = np.exp(-2 * rr**2 / (w0**2 * (1 + zeta**2))) / (1 + zeta**2)
            I_loc = I_shot * prof                                                      # W/cm^2 along the line
            spec, k, f = _interp_log(grid, I_loc)
            eta = (1 - f) * eta_tab[k] + f * eta_tab[np.minimum(k + 1, eta_tab.size - 1)]
            dk = q[None, :] * k1 * dn * (1 - eta)[:, None] - (q - 1 / q)[None, :] * R_E * lam * (eta * rho)[:, None] + gouy
            if alpha:
                dIdz = np.gradient(I_loc * 1e4, z) if z.size > 1 else np.zeros(1)      # W/m^2 per m
                dk = dk - alpha * dIdz[:, None]
            phi = np.cumsum(dk, axis=0) * dz - 0.5 * dk * dz
            field = slice_sum(np.sqrt(spec) * att, phi, dk, dz) / L
            total += w_shot[i_s] * w_r[i_r] * np.abs(field) ** 2
            band = spec >= 1e-6 * spec.max(axis=1, keepdims=True) if spec.size else spec > 0
            if np.any(band):
                max_step = max(max_step, float(np.max(np.abs(dk[band])) * dz))
    return {"harmonics": grid["harmonics"], "spectrum": total, "mean_wcm2": float(mean_wcm2), "n_modes": int(n_modes),
            "z_R_m": float(z_r), "length_over_zR": L / z_r, "spatial_modes": float(spatial_modes),
            "max_phase_step": max_step}


def slice_sum(amplitude, phi, dk, dz):
    """The coherent build-up sum_z a(z) exp(i phi(z)) dz over slices of length dz, with the phase integrated exactly
    within each slice: a slice centred at phi with the mismatch dk contributes a exp(i phi) dz sinc(dk dz / 2), exact
    when a and dk are constant over the slice. The midpoint sum (sinc = 1) aliases once dk dz exceeds about one radian:
    a mismatched harmonic then builds up as if phase-matched. Arrays: (n_z, n_q)."""
    return (np.asarray(amplitude) * np.exp(1j * np.asarray(phi)) * np.sinc(np.asarray(dk) * dz / (2 * np.pi))).sum(axis=0) * dz

def plateau_ends(harmonics, spectrum, mean_wcm2: float, *, Ip: float, omega: float, drops=(20.0, 25.0, 30.0, 40.0)) -> dict:
    """End of the plateau at several dynamic ranges, with the plateau level over H11 .. N_c(mean)."""
    from ..semiclassical.sfa import spectrum_cutoff
    from ..utils import intensity_wcm2_to_E0_au
    nc = (Ip + 3.17 * intensity_wcm2_to_E0_au(mean_wcm2) ** 2 / (4 * omega**2)) / omega
    return {float(d): float(spectrum_cutoff(np.asarray(harmonics), np.asarray(spectrum), drop_db=float(d),
                                            plateau_band=(11.0, nc))) for d in drops}


__all__ = ["focused_spectrum", "macroscopic_spectrum", "phase_matching_amplitude", "phase_matching_factor", "plateau_ends",
           "single_atom_grid", "slice_sum"]
