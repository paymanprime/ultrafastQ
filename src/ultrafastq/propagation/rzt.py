# SPDX-License-Identifier: MIT
"""The (r, z, t) level of macroscopic HHG: time-resolved single-atom sources in the propagated driver.

:func:`harmonic_rz.macroscopic_hhg` builds the harmonic sources from a single-atom grid at the local *peak* intensity,
with a model dipole phase alpha I.  Here the source at every point (r, z) of the jet is the single-atom response to the
*local waveform* of the driver: the envelope A(r, z, tau) of :func:`driver_rzt.propagate_driver` (moving frame, Kerr,
plasma and ionization losses included) gives E(tau) = Re[A e^{-i omega0 tau}], the SFA with depletion gives the dipole
d(tau), and the source of order q is the coefficient of e^{-i q omega0 tau} of d (the conjugate of numpy's rfft, since the
harmonic envelope is relative to exp(i (k_q z - q omega0 t))).  The driver's phases (Gouy, plasma, Kerr) and reshaping,
and the intrinsic dipole phase of the atom, enter without a model.  The harmonics then propagate with
:func:`harmonic_rz.propagate_harmonic` (their own plasma term and absorption), and the yield is the far-field energy.

The analytic focus (``driver="gaussian"``: a Gaussian beam with a Gaussian pulse, no medium) is the reference of the
checks: in a thin jet the far-field yield equals the incoherent focal integral L^2 sum |S_q|^2 2 pi r dr (Parseval).

**Sources from a response table**. With ``sources="table"`` the source of every point is read from a
:class:`~ultrafastq.media.response_table.ResponseTable` at the local peak intensity and the local carrier-envelope phase
of the driver, in place of one SFA run per point: at the envelope's peak tau_p (on the window's clock, atomic units) the
local field is |A| cos[omega0 (tau - tau_p) + phi] with phi = omega0 tau_p - arg A(tau_p), and S_q = rho D_q(I, phi)
exp(i q omega0 tau_p), the table's coefficient (time origin at the envelope peak) moved to the window's origin. The
table must have been built with the driver's own pulse shape (:func:`gaussian_table_response` gives the Gaussian pulse
of this function's driver), the gas and the orders asked for; points below its lowest intensity radiate nothing, as
below ``I_min_wcm2``; a point above its highest intensity is refused. The table carries its interpolation error to every
source (``error_at``), and the result reports the yields that error moves. ``source_read="exact"`` reads the SFA path's
sources as the table does (the windowed coefficient of the dipole at q omega0) instead of interpolating the FFT samples
at the orders; the two paths then differ only by the table's interpolation in intensity and phase.
"""
from __future__ import annotations

import numpy as np

__all__ = ["macroscopic_hhg_rzt", "gaussian_table_response"]

AU_TIME = 2.4188843265857e-17
AU_I_WM2 = 3.50944758e20


def macroscopic_hhg_rzt(*, I_peak_wcm2: float, w0: float, jet_length: float, jet_position: float = 0.0, pressure_bar: float = 0.01,
                        Ip: float = 0.5792, gas: str = "Ar", rate_model: str = "ppt_p", wavelength: float = 800e-9,
                        pulse_fwhm: float = 7.8e-15, orders=None, n_r: int = 48, radius_factor: float = 3.0, n_z: int = 40,
                        n_t: int = 97, driver: str = "propagated", pts_per_cycle="auto", plasma: bool = True,
                        absorption: bool = True, I_min_wcm2: float = 5e12, n2_per_bar: float = 1e-23, k2_per_bar: float = 2e-29,
                        sources: str = "sfa", table=None, table_error=None, source_read: str = "exact",
                        trajectories: str = "all") -> dict:
    """Far-field harmonic yields of a jet with time-resolved SFA sources at every (r, z) (see the module docstring).
    Lengths in m; the driver's Gaussian pulse has the intensity FWHM ``pulse_fwhm``.  Returns the orders, the yields, the
    thin-jet integral, the source map S_q(z, r) and the peak intensities.

    ``pts_per_cycle="auto"`` takes the headroom of the three-step cutoff at ``I_peak_wcm2``, at least 160 and at most
    640: with depletion, a bright atom emits its highest orders on the rising edge, and at 3e15 W/cm^2 the band yields
    at 160 and 640 samples per cycle agree within 5 % at H41 and 27 % at H61
    (docs/long_runs/2026-10-09_native_tdse3d/data/rzt_pairing.json). A shot whose jet never reaches ``I_min_wcm2``
    radiates nothing: zero yields and ``below_threshold`` True (the native 3D TDSE runs' workers raised, and the merge
    dropped those shots' weights).

    ``sources="table"`` reads the sources from ``table`` (module docstring; ``table_error``, the dict of
    ``media.response_table.interpolation_error``, adds ``yield_error``: the change of each yield when every source moves
    by its error estimate, the larger of the two signs). ``source_read="exact"`` (the default) takes each source as the
    coefficient of the dipole at q omega0 (``media.response_table.windowed_coefficients``, time origin at the window's
    start); ``"interp"`` interpolates the SFA's FFT samples linearly at the orders (the reading of the stored headroom and
    replica runs).
    Those samples are referred to the window's start while the emission lies near its middle, so their phase turns by
    about pi from one sample to the next (the window spans 8 T0, about 14 cycles of an 800 nm, 7.8 fs pulse: 14 samples
    per order), and the interpolated amplitude lies between 0.04 and 1.06 times the coefficient, depending on where the
    order lies between two samples (a thin argon jet at 2e14 W/cm^2: yields at 0.008-0.87 of the exact reading's, order
    by order; docs/engine_numbers_molecules_uq.py rzt_table). ``trajectories`` ``"short"`` or ``"long"`` weights the
    SFA's excursion times at every point with the partition of :func:`semiclassical.sfa.orbit_partition` at the point's
    peak field (``"all"``: no weight), as ``media.response_table.sfa_response`` does at a table's nodes."""
    if trajectories not in ("all", "short", "long"):
        raise ValueError("trajectories must be 'all', 'short' or 'long'")
    if sources not in ("sfa", "table"):
        raise ValueError("sources must be 'sfa' or 'table'")
    if sources == "table" and table is None:
        raise ValueError("sources='table' needs a ResponseTable")
    if source_read not in ("interp", "exact"):
        raise ValueError("source_read must be 'interp' or 'exact'")
    from ..media import GasJet
    from .driver_rzt import EPS0, ME, QE, C, Gas, propagate_driver
    from .hankel import QDHT
    from .harmonic_rz import gaussian_driver
    from .phasematching import RHO_ATM
    q_r = QDHT(int(n_r), float(radius_factor) * float(w0))
    r = q_r.r
    k1 = 2 * np.pi / wavelength
    b = k1 * w0**2
    omega0_si = 2 * np.pi * C / wavelength
    omega0 = omega0_si * AU_TIME
    rho_nt = float(pressure_bar) * RHO_ATM
    rho_c = EPS0 * ME * omega0_si**2 / QE**2
    T0 = float(pulse_fwhm) / (2 * np.sqrt(np.log(2)))
    t = np.linspace(-4 * T0, 4 * T0, int(n_t) | 1)
    z = np.linspace(jet_position - 0.5 * jet_length, jet_position + 0.5 * jet_length, int(n_z) + 1)
    zm = 0.5 * (z[1:] + z[:-1])
    if driver == "propagated":
        A0 = np.sqrt(float(I_peak_wcm2) * 1e4) * gaussian_driver(r, z[0], w0, b)[:, None] * np.exp(-t**2 / (2 * T0**2))[None, :]
        gas_d = Gas(n2=n2_per_bar * pressure_bar, k2=k2_per_bar * pressure_bar, rho_nt=rho_nt, Ip=Ip, rate_model=rate_model,
                    plasma=bool(plasma), losses=True)
        dr_ = propagate_driver(A0, t, q_r, z, gas_d, wavelength=wavelength, record_fields="full")
        Af = np.array(dr_["A_full"])                                           # (n_z + 1, n_r, n_t)
        A_mid = 0.5 * (Af[1:] + Af[:-1])
        rc = np.array(dr_["rho_center"])
        rho_e = 0.5 * (rc[1:] + rc[:-1])
    elif driver == "gaussian":
        A_mid = np.array([np.sqrt(float(I_peak_wcm2) * 1e4) * gaussian_driver(r, zz, w0, b)[:, None] * np.exp(-t**2 / (2 * T0**2))[None, :]
                          for zz in zm])
        rho_e = np.zeros((len(zm), r.size))
    else:
        raise ValueError("driver must be propagated or gaussian")
    if pts_per_cycle == "auto":
        from ..semiclassical.sfa import headroom_pts_per_cycle
        n_c_top = (Ip + 3.17 * (float(I_peak_wcm2) / 3.50944758e16) / (4 * omega0**2)) / omega0
        pts_per_cycle = int(min(max(160, headroom_pts_per_cycle(n_c_top, minimum=2)), 640))
    pts_per_cycle = int(pts_per_cycle)
    # the SFA on the moving-frame window [t0, t_end] shifted to [0, tau]
    tau_win = t[-1] - t[0]
    n_cyc = tau_win / (2 * np.pi / omega0_si)
    t_au = (t - t[0]) / AU_TIME
    med = GasJet(Ip=Ip, depletion=True, rate_model=rate_model)
    peak = np.max(np.abs(A_mid) ** 2, axis=2) / 1e4                             # W/cm^2, (n_z, n_r)
    if sources == "table":
        return _table_sources(table, table_error, A_mid, peak, t_au, omega0, orders, I_min_wcm2, rho_nt, rho_e, rho_c, k1, z, zm, r,
                              q_r, wavelength, gas, plasma, absorption, jet_length, driver)
    h_ref, amps = None, {}
    for iz in range(len(zm)):
        for jr in range(r.size):
            if peak[iz, jr] < I_min_wcm2:
                continue
            env = A_mid[iz, jr] / np.sqrt(AU_I_WM2)                             # complex envelope in a.u.

            def fn(tt, env=env):
                tt = np.asarray(tt, float)
                e = np.interp(tt, t_au, env.real) + 1j * np.interp(tt, t_au, env.imag)
                return np.real(e * np.exp(-1j * omega0 * tt))
            kw = {}
            if trajectories != "all":
                from ..semiclassical.sfa import orbit_partition
                kw["excursion_weight"] = orbit_partition(omega0, Ip=float(Ip), E0=float(np.sqrt(peak[iz, jr] / 3.50944758e16)))[trajectories]
            res = med.response(float(np.sqrt(peak[iz, jr] / 3.50944758e16)), omega0, n_cycles=n_cyc, pts_per_cycle=pts_per_cycle, field_fn=fn,
                               **kw)
            h = np.asarray(res["harmonics"])
            if h_ref is None:
                h_ref = h
            if source_read == "exact":                    # the record, read at q omega0 once the orders are known
                amps[(iz, jr)] = (np.asarray(res["t"], float), np.real(np.asarray(res["dipole"])))
                continue
            amps[(iz, jr)] = np.conj(np.asarray(res["amplitude"]))                # e^{-i q omega0 t} coefficients
    if orders is None:
        orders = np.arange(11, int(min(h_ref.max() if h_ref is not None else 0.5 * pts_per_cycle, 101)), 2)
    orders = np.asarray(orders, int)
    if h_ref is None:                                   # no point of the jet reaches I_min_wcm2: the shot radiates nothing
        zeros = np.zeros(orders.size)
        return {"orders": orders, "yield": zeros, "thin_limit": zeros.copy(), "z": z, "r": r,
                "sources": np.zeros((orders.size, len(zm), r.size), complex), "peak_intensity_wcm2": peak, "driver": driver,
                "n_sfa_runs": 0, "below_threshold": True, "pts_per_cycle": pts_per_cycle}
    S = np.zeros((orders.size, len(zm), r.size), complex)
    if source_read == "exact":
        from ..media.response_table import windowed_coefficients
    for (iz, jr), a in amps.items():
        if source_read == "exact":
            S[:, iz, jr] = rho_nt * windowed_coefficients(a[0], a[1], omega0, orders.astype(float), t_center=0.0, kind="dipole")
        else:
            S[:, iz, jr] = rho_nt * np.interp(orders, h_ref, a.real) + 1j * rho_nt * np.interp(orders, h_ref, a.imag)
    yields, thin = _harmonic_yields(S, orders, z, zm, r, q_r, wavelength, gas, rho_nt, rho_e, rho_c, k1, plasma, absorption, jet_length)
    return {"orders": orders, "yield": yields, "thin_limit": thin, "z": z, "r": r, "sources": S,
            "peak_intensity_wcm2": peak, "driver": driver, "n_sfa_runs": len(amps), "below_threshold": False, "pts_per_cycle": pts_per_cycle,
            "source_read": source_read}


def _harmonic_yields(S, orders, z, zm, r, q_r, wavelength, gas, rho_nt, rho_e, rho_c, k1, plasma, absorption, jet_length):
    """Far-field yields and thin-jet integrals of the sources S (orders, n_z, n_r): the propagation of
    :func:`macroscopic_hhg_rzt`."""
    from .driver_rzt import radial_weights
    from .harmonic_rz import propagate_harmonic
    from .phasematching import xuv_cross_section
    w_r = radial_weights(q_r)
    eta = rho_e / max(rho_nt, 1e-300)
    idx = {float(v): i for i, v in enumerate(zm)}
    yields, thin = [], []
    for j, qq in enumerate(orders):
        lq = wavelength / qq
        dk_h = (-k1 * rho_e / (2 * qq * rho_c)) if plasma else np.zeros_like(rho_e)
        a_h = (rho_nt * (1 - eta) * xuv_cross_section(gas, qq * 1239.84198 / (wavelength * 1e9))) if absorption else np.zeros_like(rho_e)
        res = propagate_harmonic(lambda rr, zz, s_=S[j]: s_[idx[float(zz)]], z, lq, q_r,
                                 delta_k=lambda rr, zz, d=dk_h: d[idx[float(zz)]], alpha=lambda rr, zz, a=a_h: a[idx[float(zz)]])
        yields.append(float(2 * np.pi * np.sum(w_r * np.abs(res["E"]) ** 2)))
        thin.append(float(jet_length**2 * 2 * np.pi * np.sum(w_r * np.abs(S[j, len(zm) // 2]) ** 2)))
    return np.array(yields), np.array(thin)


def _table_sources(table, table_error, A_mid, peak, t_au, omega0, orders, I_min_wcm2, rho_nt, rho_e, rho_c, k1, z, zm, r, q_r,
                   wavelength, gas, plasma, absorption, jet_length, driver) -> dict:
    """The sources of :func:`macroscopic_hhg_rzt` read from a response table (module docstring)."""
    tq = np.asarray(table.orders, float)
    if orders is None:
        orders = tq[(tq >= 11) & (np.abs(tq - np.rint(tq)) < 1e-9) & (np.rint(tq) % 2 == 1)].astype(int)
    orders = np.asarray(orders, int)
    col = []
    for q in orders:
        hit = np.nonzero(np.abs(tq - q) < 1e-9)[0]
        if not hit.size:
            raise ValueError(f"the table has no order {q}")
        col.append(int(hit[0]))
    lam_nm = wavelength * 1e9
    wl = np.asarray(table.wavelengths, float)
    if wl.size == 1 and abs(wl[0] - lam_nm) <= 1e-9 * lam_nm:          # the table's own node, not a rounding of it
        lam_nm = float(wl[0])
    I_lo, I_hi = float(np.min(table.intensities)), float(np.max(table.intensities))
    on = (peak >= max(float(I_min_wcm2), I_lo))
    if np.any(peak[on] > I_hi * (1 + 1e-12)):
        raise ValueError(f"the jet reaches {float(peak.max()):.3e} W/cm^2, above the table's highest node {I_hi:.3e}")
    iz, jr = np.nonzero(on)
    S = np.zeros((orders.size, len(zm), r.size), complex)
    E = np.zeros_like(S, dtype=float)
    if iz.size:
        env = A_mid[iz, jr]                                                       # (n_points, n_t)
        kp = np.argmax(np.abs(env), axis=1)
        tp = t_au[kp]
        theta = np.angle(env[np.arange(kp.size), kp])
        phi = np.mod(omega0 * tp - theta, 2 * np.pi)
        D = np.asarray(table(peak[iz, jr], phi, np.full(iz.size, lam_nm)))[:, col]
        S[:, iz, jr] = (rho_nt * D * np.exp(1j * orders[None, :] * omega0 * tp[:, None])).T
        if table_error is not None:
            E[:, iz, jr] = (rho_nt * np.asarray(table.error_at(table_error, peak[iz, jr], phi, np.full(iz.size, lam_nm)))[:, col]).T
    y, thin = _harmonic_yields(S, orders, z, zm, r, q_r, wavelength, gas, rho_nt, rho_e, rho_c, k1, plasma, absorption, jet_length)
    out = {"orders": orders, "yield": y, "thin_limit": thin, "z": z, "r": r, "sources": S, "peak_intensity_wcm2": peak,
           "driver": driver, "n_sfa_runs": 0, "n_table_points": int(iz.size), "below_threshold": not bool(iz.size), "sources_from": "table"}
    if table_error is not None and iz.size:
        mag = np.where(np.abs(S) > 0, S / np.where(np.abs(S) > 0, np.abs(S), 1.0), 1.0)
        up, _ = _harmonic_yields(S + E * mag, orders, z, zm, r, q_r, wavelength, gas, rho_nt, rho_e, rho_c, k1, plasma, absorption, jet_length)
        dn, _ = _harmonic_yields(S - E * mag, orders, z, zm, r, q_r, wavelength, gas, rho_nt, rho_e, rho_c, k1, plasma, absorption, jet_length)
        out["yield_error"] = np.maximum(np.abs(up - y), np.abs(dn - y))
    return out


def gaussian_table_response(*, Ip: float = 0.5792, rate_model: str = "ppt_p", pulse_fwhm: float = 7.8e-15,
                            wavelength: float = 800e-9, pts_per_cycle: int = 160, n_t: int = 97, trajectories: str = "all"):
    """The single-atom response of :func:`macroscopic_hhg_rzt`'s Gaussian driver for
    :meth:`~ultrafastq.media.response_table.ResponseTable.build`: the SFA with depletion (``media.GasJet``) driven by
    E(t) = E0 exp[-(t - t_c)^2 / (2 T0^2)] cos[omega0 (t - t_c) + cep] on the driver's window of 8 T0 (t_c its middle,
    T0 = pulse_fwhm / (2 sqrt(ln 2))), the window's field sampled as macroscopic_hhg_rzt samples the envelope (``n_t``
    points, interpolated), and the dipole's coefficients (``merged_spectrum``, ``kind="dipole"``) with time origin
    t_c; ``trajectories`` as in macroscopic_hhg_rzt (the partition at the node's peak field)."""
    from ..media import GasJet
    from ..media.response_table import _Response, merged_spectrum
    C = 299792458.0
    T0 = float(pulse_fwhm) / (2 * np.sqrt(np.log(2)))
    t = np.linspace(-4 * T0, 4 * T0, int(n_t) | 1)
    t_au = (t - t[0]) / AU_TIME
    omega0 = 2 * np.pi * C / float(wavelength) * AU_TIME
    n_cyc = (t[-1] - t[0]) / (2 * np.pi / (2 * np.pi * C / float(wavelength)))
    t_c = 0.5 * t_au[-1]
    med = GasJet(Ip=float(Ip), depletion=True, rate_model=rate_model)
    shape = np.exp(-t**2 / (2 * T0**2))

    def fn(intensity: float, cep: float, wl: float) -> tuple:
        E0 = float(np.sqrt(float(intensity) / 3.50944758e16))
        env = E0 * shape * np.exp(1j * (omega0 * t_c - float(cep)))           # A with arg A(t_c) = omega0 t_c - cep

        def field(tt, env=env):
            tt = np.asarray(tt, float)
            e = np.interp(tt, t_au, env.real) + 1j * np.interp(tt, t_au, env.imag)
            return np.real(e * np.exp(-1j * omega0 * tt))
        kw = {}
        if trajectories != "all":
            from ..semiclassical.sfa import orbit_partition
            kw["excursion_weight"] = orbit_partition(omega0, Ip=float(Ip), E0=E0)[trajectories]
        res = med.response(E0, omega0, n_cycles=n_cyc, pts_per_cycle=int(pts_per_cycle), field_fn=field, **kw)
        axis, vals = merged_spectrum(np.asarray(res["t"], float), np.real(np.asarray(res["dipole"])), omega0, t_center=t_c, kind="dipole")
        return axis, vals, {"ionization_fraction": float(res["ionization_fraction"])}
    return _Response(fn, {"medium": "atom (single active electron)", "model": "SFA (media.GasJet), the Gaussian driver of "
                          "propagation.rzt", "Ip": float(Ip), "rate_model": rate_model, "pulse_fwhm": float(pulse_fwhm),
                          "wavelength_m": float(wavelength), "pts_per_cycle": int(pts_per_cycle), "n_t": int(n_t) | 1,
                          "trajectories": trajectories,
                          "signal": "dipole", "window": "hann over the record"})
