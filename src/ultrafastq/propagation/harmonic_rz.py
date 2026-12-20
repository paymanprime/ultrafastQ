# SPDX-License-Identifier: MIT
"""Harmonic fields in a cylindrically symmetric gas target, with diffraction.

For one harmonic order the envelope E_q(r, z) (relative to exp(i k_q z), k_q = 2 pi / lambda_q in vacuum) obeys the
paraxial equation with a source,

    dE_q/dz = (i / 2k_q) laplacian_perp E_q + [i dk_q(r, z) - alpha_q(r, z) / 2] E_q + S_q(r, z),

where dk_q is the wave-vector correction of the medium at the harmonic (neutral gas, plasma), alpha_q the intensity
absorption coefficient, and S_q the nonlinear polarization relative to exp(i k_q z), whose phase carries the driver's
propagation (its Gouy phase and dispersion).  :func:`propagate_harmonic` integrates it with a Strang splitting on the
points of a :class:`hankel.QDHT`: half a diffraction step in Hankel space, the exact exponential step of the local terms
(E -> E e^{g dz} + S (e^{g dz} - 1)/g, g = i dk - alpha/2, with S at the middle of the step), half a diffraction step.

Closed-form checks (``tests/test_harmonic_propagation_rz.py``): the plane-wave build-up (e^{i dk L} - 1)/(i dk); the
absorption-limited yield of Constant et al. (1999); and perturbative q-th harmonic generation by a focused Gaussian
driver, whose source E_1^q is a Gaussian beam of waist w0/sqrt(q) and the same confocal parameter b, so that the
harmonic amplitude in that mode is the integral of Bjorklund (1975),
H_q(z) = int exp(i dk z') / (1 + 2 i z'/b)^(q-1) dz'.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .hankel import QDHT

__all__ = ["propagate_harmonic", "far_field", "bjorklund_integral", "gaussian_driver", "emission_intensity"]


def propagate_harmonic(source: Callable, z: np.ndarray, wavelength: float, qdht: QDHT, *, delta_k: Optional[Callable] = None,
                       alpha: Optional[Callable] = None, E0: Optional[np.ndarray] = None) -> dict:
    """Integrate the harmonic envelope over the grid ``z`` (lengths in one unit throughout).  ``source(r, z)``,
    ``delta_k(r, z)`` and ``alpha(r, z)`` return arrays on the radial points; returns the final field, the on-axis field
    E(r_1, z) at every z, and the radial points."""
    z = np.asarray(z, float)
    r = qdht.r
    E = np.zeros(qdht.n, complex) if E0 is None else np.asarray(E0, complex).copy()
    on_axis = [E[0]]
    for i in range(len(z) - 1):
        dz = z[i + 1] - z[i]
        zm = 0.5 * (z[i] + z[i + 1])
        half = np.exp(-1j * np.pi * float(wavelength) * (0.5 * dz) * qdht.nu**2)
        E = qdht.inverse(qdht.forward(E) * half)
        g = np.zeros(qdht.n, complex)
        if delta_k is not None:
            g = g + 1j * np.asarray(delta_k(r, zm), float)
        if alpha is not None:
            g = g - 0.5 * np.asarray(alpha(r, zm), float)
        S = np.asarray(source(r, zm), complex)
        eg = np.exp(g * dz)
        small = np.abs(g * dz) < 1e-8
        frac = np.where(small, dz * (1 + 0.5 * g * dz), (eg - 1) / np.where(small, 1.0, g))
        E = E * eg + S * frac
        E = qdht.inverse(qdht.forward(E) * half)
        on_axis.append(E[0])
    return {"E": E, "r": r, "z": z, "on_axis": np.array(on_axis)}


def far_field(E: np.ndarray, wavelength: float, qdht: QDHT) -> tuple:
    """The far-field angular amplitude of a near field E(r): the Hankel transform at spatial frequency nu, i.e. at the
    angle theta = lambda nu.  Returns (theta, amplitude)."""
    return float(wavelength) * qdht.nu, qdht.forward(np.asarray(E, complex))


def gaussian_driver(r: np.ndarray, z: np.ndarray, w0: float, b: float) -> np.ndarray:
    """The normalized paraxial Gaussian driver (1/(1 + i zeta)) exp(-r^2 / (w0^2 (1 + i zeta))), zeta = 2z/b, with its
    Gouy phase and curvature (b = 2 z_R the confocal parameter; the focus at z = 0)."""
    zeta = 2.0 * np.asarray(z, float) / float(b)
    return np.exp(-np.asarray(r, float) ** 2 / (w0**2 * (1 + 1j * zeta))) / (1 + 1j * zeta)


def bjorklund_integral(q: int, b: float, delta_k: float, z_start: float, z_end: float, n: int = 20001) -> complex:
    """H_q = int_{z_start}^{z_end} exp(i dk z) / (1 + 2 i z / b)^(q - 1) dz (Bjorklund, IEEE J. Quantum Electron. 11, 287
    (1975)): the amplitude of the q-th harmonic in its Gaussian mode for a focused Gaussian driver (perturbative, no
    depletion), by quadrature."""
    zz = np.linspace(float(z_start), float(z_end), int(n))
    f = np.exp(1j * float(delta_k) * zz) / (1 + 2j * zz / float(b)) ** (int(q) - 1)
    return complex(np.trapezoid(f, zz))


def _band_yields(grid: dict, orders: np.ndarray) -> np.ndarray:
    """Single-atom yields of each odd order (spectrum integrated over [q - 1/2, q + 1/2]) at every grid intensity."""
    h = np.asarray(grid["harmonics"], float)
    S = np.asarray(grid["spectra"], float)
    out = np.zeros((S.shape[0], len(orders)))
    for j, qq in enumerate(orders):
        m = (h >= qq - 0.5) & (h < qq + 0.5)
        out[:, j] = np.trapezoid(S[:, m], h[m], axis=1) if m.sum() > 1 else 0.0
    return out


def emission_intensity(I_peak_wcm2, pulse_fwhm: float, *, Ip: float = 0.5792, wavelength: float = 800e-9,
                       rate_model: str = "ppt_p", level: float = 0.5) -> np.ndarray:
    """The envelope intensity (W/cm^2) at which an atom driven by a Gaussian pulse of local peak ``I_peak_wcm2`` and
    intensity FWHM ``pulse_fwhm`` (s) has lost ``level`` of its ground state on the rising edge (cycle-averaged
    ``rate_model``), or the peak itself where it keeps more than that at the pulse centre. A depleted atom radiates its
    plateau before its ground state is gone, so this is the intensity of its dipole phase."""
    from .driver_rzt import cycle_averaged_rate
    I_peak = np.asarray(I_peak_wcm2, float)
    top = float(max(np.max(I_peak) if I_peak.size else 0.0, 1e10))
    T0 = float(pulse_fwhm) / (2 * np.sqrt(np.log(2)))
    tt = np.linspace(-4 * T0, 0.0, 801)
    env = np.exp(-tt**2 / T0**2)
    Itab = np.geomspace(max(1e-6 * top, 1e9), 2 * top, 160)
    omega_au = 2 * np.pi * 299792458.0 / wavelength * 2.4188843265857e-17
    W = cycle_averaged_rate((Itab[:, None] * env[None, :]).ravel() * 1e4, float(Ip), omega_au, rate_model).reshape(len(Itab), -1)
    cum = np.concatenate([np.zeros((len(Itab), 1)), np.cumsum(0.5 * (W[:, 1:] + W[:, :-1]) * np.diff(tt)[None, :], axis=1)], axis=1)
    target = -np.log(1.0 - float(level))
    Iem = Itab.copy()
    for k in range(len(Itab)):
        if cum[k, -1] >= target:
            j = int(np.argmax(cum[k] >= target))
            tj = tt[0] if j == 0 else tt[j - 1] + (target - cum[k, j - 1]) / max(cum[k, j] - cum[k, j - 1], 1e-300) * (tt[j] - tt[j - 1])
            Iem[k] = Itab[k] * np.exp(-tj**2 / T0**2)
    out = np.exp(np.interp(np.log(np.clip(I_peak, Itab[0], Itab[-1])), np.log(Itab), np.log(Iem)))
    return np.where(I_peak > 0, np.minimum(out, I_peak), 0.0)


def macroscopic_hhg(grid: dict, *, I_peak_wcm2: float, w0: float, jet_length: float, jet_position: float = 0.0,
                    pressure_bar: float = 0.01, gas: str = "Ar", wavelength: float = 800e-9, orders=None,
                    trajectory: str = "short", plasma: bool = True, neutral_dispersion: bool = True, absorption: bool = True,
                    dipole_phase: bool = True, ionization: str = "peak", n_r: int = 128, radius_factor: float = 4.0,
                    n_z: int = 200, driver: str = "gaussian", n2_per_bar: float = 1.0e-23, k2_per_bar: float = 2.0e-29,
                    rate_model: Optional[str] = None, pulse_fwhm: Optional[float] = None, n_t: int = 97,
                    dipole_phase_intensity: str = "peak", table=None) -> dict:
    """Macroscopic harmonic yields of a gas jet in the focus of a Gaussian driver, with diffraction.

    The driver is the focused Gaussian beam of waist ``w0`` (m, focus at z = 0) and peak intensity ``I_peak_wcm2``,
    without reshaping by the medium (the reshaped driver of :mod:`driver_rzt` is the next step).  The source of order q is
    rho_nt sqrt(S_q(I)) exp(i [q phi_1 + Dk_neutral z - alpha_q I + q phi_plasma]) with the single-atom band yield S_q
    (which already contains the ground-state depletion) and the ionization eta of the grid (:func:`macroscopic_bsv.single_atom_grid`), the driver's Gouy phase
    phi_1, the neutral mismatch of :func:`phasematching.delta_k_budget`, the dipole phase alpha_q I
    (:func:`phasematching.dipole_phase_coefficient`) and the plasma phase of the driver
    -(q k1 / 2 rho_c) int rho_e dz; the harmonic propagates with its own plasma term -k1 rho_e / (2 q rho_c) and the
    absorption rho_nt (1 - eta) sigma_q.  The yield is the far-field energy int |E_q|^2 2 pi r dr at the exit of the jet
    (relative units).  ``thin_limit`` is L^2 int rho_nt^2 S_q 2 pi r dr at the middle of the jet: the incoherent
    focal integral of the thin-target model, which the yield equals for a jet much thinner than the Rayleigh and
    coherence lengths (Parseval).

    ``driver="propagated"`` replaces the analytic focus by the driver propagated through the jet
    (:func:`driver_rzt.propagate_driver`, from the vacuum Gaussian field at the jet entrance; Kerr n2 and dispersion k''
    proportional to the pressure, plasma and losses from the cycle-averaged ``rate_model``, by default the grid's): the local
    peak intensity, the
    driver phase at the pulse centre (Gouy, plasma and Kerr phases) and the electron density come from the propagation,
    so the plasma phase of the driver is not added separately.  The pulse is Gaussian with the intensity FWHM
    ``pulse_fwhm`` (default: that of the grid's pulse, 0.364 times the n-cycle sin^2 duration).  At vanishing density the
    propagated driver is the analytic focus and the yields coincide.  ``ionization="propagation"`` gives the analytic
    focus the ionization of the propagated driver (the same cycle-averaged rate over the same Gaussian pulse, at its
    centre), so that the two drivers differ only by the reshaping of the driver (Kerr, defocusing, losses); ``"peak"``
    and ``"end"`` take the grid's ionization at the middle and the end of its sin^2 pulse.

    ``dipole_phase_intensity`` sets the intensity of the dipole phase alpha_q I: ``"peak"`` (the local peak intensity) or
    ``"emission"``, the envelope intensity at which the atom has lost half of its ground state
    on the rising edge (:func:`emission_intensity`; the local peak where it keeps more than half).  A depleted atom radiates
    its plateau on the rising edge, before its ground state is gone, so its dipole phase is that of the emission
    intensity, which saturates near I_sat however bright the shot: with the peak intensity, the phase of a bright shot
    varies across the focus as its peak does, and its high orders dephase.

    ``table`` (a :class:`media.response_table.ResponseTable` with one CEP and one wavelength node) replaces the source
    amplitude sqrt(S_q) and the model dipole phase alpha_q I by the table's complex amplitude D_q(I_loc), the
    coefficient of exp(-i q omega t) at the local peak intensity (zero below the table; the table must reach the largest
    local intensity): its phase is the atom's own. ``grid`` still supplies the ionization tables and the scalars
    (``table.to_grid`` of a table built with ``keep_spectra=True``, or the grid the table came from)."""
    from ..propagation.phasematching import RHO_ATM, delta_k_budget, dipole_phase_coefficient, xuv_cross_section
    from .driver_rzt import EPS0, ME, QE, C
    from .hankel import QDHT
    h = np.asarray(grid["harmonics"], float)
    if orders is None:
        orders = np.arange(11, int(h.max()) - 1, 2)
    orders = np.asarray(orders, int)
    q_r = QDHT(int(n_r), float(radius_factor) * float(w0))
    r = q_r.r
    k1 = 2 * np.pi / wavelength
    b = k1 * w0**2
    rho_nt = float(pressure_bar) * RHO_ATM
    omega1 = 2 * np.pi * C / wavelength
    rho_c = EPS0 * ME * omega1**2 / QE**2
    z = np.linspace(jet_position - 0.5 * jet_length, jet_position + 0.5 * jet_length, int(n_z) + 1)
    zm = 0.5 * (z[1:] + z[:-1])
    Ig = np.asarray(grid["intensities"], float)
    dz = z[1] - z[0]
    if pulse_fwhm is None:
        pulse_fwhm = 0.364 * float(grid.get("n_cycles", 8.0)) * 2 * np.pi / float(grid.get("omega", 0.057)) * 2.4188843265857e-17
    T0 = float(pulse_fwhm) / (2 * np.sqrt(np.log(2)))
    t = np.linspace(-4 * T0, 4 * T0, int(n_t) | 1)                               # odd: t = 0 is on the grid
    model = rate_model or grid.get("rate_model", "adk")
    if model is None and (driver == "propagated" or ionization == "propagation"):
        raise ValueError("this single-atom grid comes from a medium (no SFA rate model): pass rate_model= for the driver's "
                         "ionization, e.g. a calibrated map fitted to the medium's depletion curve")
    if driver == "gaussian":                                                      # analytic focus on the (z-midpoint, r) grid
        drv = np.array([gaussian_driver(r, zz, w0, b) for zz in zm])             # (n_z, n_r)
        I_loc = float(I_peak_wcm2) * np.abs(drv) ** 2                            # W/cm^2
        phi1 = np.angle(drv)
        if ionization == "propagation":         # as the propagated driver ionizes: cycle-averaged rate, Gaussian pulse, centre
            from .driver_rzt import cycle_averaged_rate
            Itab = np.geomspace(max(1e-6 * float(I_peak_wcm2), 1e9), 2 * float(I_peak_wcm2), 200)
            env = np.exp(-t[t <= 0] ** 2 / T0**2)
            W = cycle_averaged_rate((Itab[:, None] * env[None, :]).ravel() * 1e4, float(grid.get("Ip", 0.5792)),
                                    2 * np.pi * 299792458.0 / wavelength * 2.4188843265857e-17, model).reshape(len(Itab), -1)
            eta_t = 1 - np.exp(-np.trapezoid(W, t[t <= 0], axis=1))
            eta = np.interp(np.log(np.clip(I_loc, Itab[0], Itab[-1])), np.log(Itab), eta_t) * (I_loc >= Itab[0])
        else:
            eta_tab = np.asarray(grid["eta_peak"] if ionization == "peak" else grid["eta_end"], float)
            eta = np.interp(np.log(np.clip(I_loc, Ig[0], Ig[-1])), np.log(Ig), eta_tab) * (I_loc >= Ig[0])
        rho_e = rho_nt * eta
        plasma_cum = np.cumsum(rho_e, axis=0) * dz - 0.5 * rho_e * dz             # int rho_e dz up to each midpoint
    elif driver == "propagated":
        from .driver_rzt import Gas, propagate_driver
        A0 = np.sqrt(float(I_peak_wcm2) * 1e4) * gaussian_driver(r, z[0], w0, b)[:, None] * np.exp(-t**2 / (2 * T0**2))[None, :]
        gas_d = Gas(n2=float(n2_per_bar) * float(pressure_bar), k2=float(k2_per_bar) * float(pressure_bar), rho_nt=rho_nt,
                    Ip=float(grid.get("Ip", 0.5792)), rate_model=model, plasma=bool(plasma), losses=True)
        dr = propagate_driver(A0, t, q_r, z, gas_d, wavelength=wavelength, record_fields=True)
        Ac = np.array(dr["A_center"])                                             # (n_z + 1, n_r)
        drv = 0.5 * (Ac[1:] + Ac[:-1])
        phi1 = np.angle(drv)
        Ip_r = np.array(dr["I_peak_r"])
        I_loc = 0.5 * (Ip_r[1:] + Ip_r[:-1]) / 1e4                                # W/cm^2
        rc = np.array(dr["rho_center"])
        rho_e = 0.5 * (rc[1:] + rc[:-1])
        eta = rho_e / max(rho_nt, 1e-300)
        plasma_cum = np.zeros_like(rho_e)                                          # already in the driver's phase
    else:
        raise ValueError("driver must be gaussian or propagated")
    if dipole_phase_intensity == "peak":
        I_phase = I_loc
    elif dipole_phase_intensity == "emission":
        I_phase = emission_intensity(I_loc, pulse_fwhm, Ip=float(grid.get("Ip", 0.5792)), wavelength=wavelength,
                                     rate_model=model or "adk")
    else:
        raise ValueError("dipole_phase_intensity must be 'peak' or 'emission'")
    B = _band_yields(grid, orders)                                                # (n_I, n_orders)
    Dtab = None
    if table is not None:                       # complex single-atom amplitudes of media.response_table
        if table.ceps.size > 1 or table.wavelengths.size > 1:
            raise ValueError("macroscopic_hhg takes a table with one CEP and one wavelength node")
        Dtab = np.zeros(I_loc.shape + (table.orders.size,), complex)
        inside = I_loc >= table.intensities[0]
        Dtab[inside] = table(I_loc[inside])
    logB = np.log(np.maximum(B, 1e-300))
    yields, thin = [], []
    for j, qq in enumerate(orders):
        lq = wavelength / qq
        amp = np.sqrt(np.exp(np.interp(np.log(np.clip(I_loc, Ig[0], Ig[-1])), np.log(Ig), logB[:, j]))) * (I_loc >= Ig[0])
        # the single-atom spectrum already contains the depletion of the ground state (SFA with depletion), so the
        # neutral fraction enters the absorption and the plasma density only (multiplying the source by it as well
        # would count the depletion twice)
        src_amp = rho_nt * amp
        phase = qq * phi1
        if neutral_dispersion:
            phase = phase + delta_k_budget(int(qq), gas=gas, pressure_bar=pressure_bar, wavelength_nm=wavelength * 1e9)["neutral"] * zm[:, None]
        if Dtab is not None:                    # the table's amplitude and intrinsic phase
            jt = int(np.argmin(np.abs(table.orders - qq)))
            if abs(table.orders[jt] - qq) > 1e-9:
                raise ValueError(f"the table has no order {qq}")
            src_amp = rho_nt * np.abs(Dtab[..., jt])
            phase = phase + np.angle(Dtab[..., jt])
        if dipole_phase and Dtab is None:
            phase = phase - dipole_phase_coefficient(trajectory, int(qq)) * I_phase * 1e4    # W/cm^2 -> W/m^2
        if plasma and driver == "gaussian":
            phase = phase - qq * k1 / (2 * rho_c) * plasma_cum
        src = src_amp * np.exp(1j * phase)
        dk_h = (-k1 * rho_e / (2 * qq * rho_c)) if plasma else np.zeros_like(rho_e)
        a_h = (rho_nt * (1 - eta) * xuv_cross_section(gas, qq * 1239.84198 / (wavelength * 1e9))) if absorption else np.zeros_like(rho_e)
        idx = {float(v): i for i, v in enumerate(zm)}
        res = propagate_harmonic(lambda rr, zz, s=src: s[idx[float(zz)]], z, lq, q_r,
                                 delta_k=lambda rr, zz, d=dk_h: d[idx[float(zz)]], alpha=lambda rr, zz, a=a_h: a[idx[float(zz)]])
        from .driver_rzt import radial_weights
        w = radial_weights(q_r)
        yields.append(float(2 * np.pi * np.sum(w * np.abs(res["E"]) ** 2)))
        mid = len(zm) // 2
        thin.append(float(jet_length**2 * 2 * np.pi * np.sum(w * src_amp[mid] ** 2)))
    return {"orders": orders, "yield": np.array(yields), "thin_limit": np.array(thin), "z": z, "r": r,
            "peak_ionization": float(eta.max()), "rho_c": rho_c, "driver": driver,
            "peak_intensity_wcm2": float(I_loc.max()), "I_loc": I_loc, "phi1": phi1, "dipole_phase_intensity": dipole_phase_intensity}


def macroscopic_hhg_ensemble(grid: dict, *, mean_I_peak_wcm2: float, n_modes: int = 1, n_shots: int = 64,
                             estimator="importance", kappa: float = 3.0, seed: int = 0, n_boot: int = 200, **kw) -> dict:
    """Macroscopic yields averaged over BSV shots: every shot's peak intensity is drawn from the Gamma
    law of ``n_modes`` modes (:func:`ensembles.estimators.sample_intensities`, ``estimator`` plain, importance, stratified
    or qmc) and the shot is put through :func:`macroscopic_hhg` with its own driver (``driver="propagated"`` reshapes
    each shot separately, since the reshaping is nonlinear in the shot energy).  Returns the weighted yields per order,
    bootstrap replicas over shots, the shot intensities and weights, and the yields of each shot."""
    from ..ensembles.estimators import GammaIntensityLaw, estimate_spectrum, sample_intensities
    shots = sample_intensities(GammaIntensityLaw(float(mean_I_peak_wcm2), float(n_modes)), int(n_shots),
                               estimator if isinstance(estimator, str) else estimator["method"],
                               rng=np.random.default_rng(int(seed)), kappa=float(kappa))
    rows, orders = [], None
    for I in shots.intensities:
        r = macroscopic_hhg(grid, I_peak_wcm2=float(I), **kw)
        rows.append(r["yield"])
        orders = r["orders"]
    rows = np.asarray(rows)
    mean, reps = estimate_spectrum(rows, shots.weights, n_boot=int(n_boot), rng=np.random.default_rng(int(seed) + 1),
                                   design=shots.method)
    return {"orders": orders, "yield": mean, "replicas": reps, "intensities": shots.intensities, "weights": shots.weights,
            "ess": shots.ess, "shot_yields": rows}
