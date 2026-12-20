# SPDX-License-Identifier: MIT
"""The driver pulse in a gas: envelope propagation in (r, t, z) with diffraction, dispersion, Kerr effect, plasma and
ionization losses.

The model is the standard envelope equation of intense pulses in gases (Couairon and Mysyrowicz, Phys. Rep. 441, 47
(2007)) in cylindrical symmetry, in the frame moving at the group velocity, with A(r, t) in sqrt(W/m^2) (I = |A|^2):

    dA/dz = (i / 2k0) laplacian_perp A - i (k''/2) [d^2/dt^2 -> -Omega^2] A + i k0 n2 |A|^2 A
            - i (k0 / 2 rho_c) rho A - (W(I) rho_nt U_p / 2 I) A,

    rho(r, t) = rho_nt (1 - exp(-int W dt)),   rho_c = eps0 m_e omega0^2 / e^2,

where W(I) is the cycle-averaged ionization rate of the gas (ADK or PPT of :mod:`strong_field.ionization_rates`, averaged
over the optical cycle), U_p the ionization potential, and the last term the energy taken by ionization (the electrons'
kinetic energy and inverse bremsstrahlung are neglected).  A step is a Strang splitting: half the linear step in
(nu, Omega) (Hankel and Fourier transforms; diffraction at the central wavelength, no space-time focusing), the exact
nonlinear step in (r, t) with rho integrated along t from the field at the middle of the step, the other half linear step.

Checks (``tests/test_driver_propagation_rzt.py``): the cycle average of ADK against its tunnelling closed form; dispersive
broadening of a Gaussian pulse; self-phase modulation without diffraction (phase k0 n2 I z, profile unchanged); energy
conservation without ionization; and the energy taken by ionization equal to U_p times the number of electrons.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j1

from .hankel import QDHT

__all__ = ["Gas", "cycle_averaged_rate", "propagate_driver", "radial_weights", "pulse_energy"]

C = 299792458.0
EPS0 = 8.8541878128e-12
ME = 9.1093837015e-31
QE = 1.602176634e-19
AU_TIME = 2.4188843265857e-17
AU_INTENSITY_WM2 = 3.50944758e20            # W/m^2 for E = 1 a.u.
HARTREE_J = 4.3597447222071e-18


@dataclass
class Gas:
    """Gas parameters in SI: n2 (m^2/W), k2 = k'' (s^2/m), neutral density rho_nt (m^-3), ionization potential Ip
    (hartree) and the rate model (``"adk"`` or ``"ppt"``) for the cycle-averaged rate. The defaults are argon at one
    pressure, 1 atm and 293 K: n2 ≈ 1e-23 m²/W, k2 ≈ 20 fs²/m and rho_nt = p/k_BT = 2.5e25 m^-3."""
    n2: float = 1.0e-23
    k2: float = 2.0e-29
    rho_nt: float = 2.5e25
    Ip: float = 0.5792
    rate_model: str = "adk"
    plasma: bool = True
    losses: bool = True


def cycle_averaged_rate(I_wm2: np.ndarray, Ip: float, omega0_au: float, model: str = "adk", n_phase: int = 256) -> np.ndarray:
    """The ionization rate averaged over the optical cycle (s^-1) at peak intensities I (W/m^2): the instantaneous rate
    at |E cos phi| averaged over phi.  ``model`` takes the rate-model names of the SFA (``"adk"``: the SFA's absolute
    ADK rate; any other name, e.g. ``"ppt_p"``, ``"adk_p"``, ``"ppt_exact"`` or ``"calibrated:<name>"``, through
    :func:`strong_field.ionization_rates.instantaneous_rate`), so that a propagated driver ionizes as the single-atom
    grid it is combined with; ``"adk_s"`` is the s-state ADK of :func:`strong_field.ionization_rates.adk_rate`;
    ``"calibrated:<name>"`` is K(E) times the cycle-averaged base rate of the map (K depends on the envelope only)."""
    I = np.atleast_1d(np.asarray(I_wm2, float))
    E = np.sqrt(np.maximum(I, 0.0) / AU_INTENSITY_WM2)
    ph = (np.arange(n_phase) + 0.5) * np.pi / n_phase
    F = np.maximum(np.abs(E[:, None] * np.cos(ph)[None, :]), 1e-12)
    if model == "adk":
        from ..semiclassical.sfa import adk_rate_absolute
        w = adk_rate_absolute(F, Ip)
    elif model == "adk_s":
        from ..strong_field.ionization_rates import adk_rate
        w = adk_rate(F, Ip)
    elif model in ("adk_p", "adk_p1", "exact_static"):           # pointwise in the field
        from ..strong_field.ionization_rates import instantaneous_rate
        w = np.asarray(instantaneous_rate(F.ravel(), ionization_potential=Ip, omega=omega0_au, model=model)).reshape(F.shape)
    elif model in ("ppt_p", "ppt_p1", "ppt_exact"):
        # the static rate times the nonadiabatic factor K at the envelope, which over one optical cycle is the amplitude
        # E of the row (instantaneous_rate takes the envelope from the analytic signal of a pulse; the concatenated
        # half-cycles of a table are not a pulse, and passing them gave rates 27 % low at 2e14 W/cm^2 for argon)
        from ..strong_field.ionization_rates import _ppt_factor_table, instantaneous_rate
        static = {"ppt_p": "adk_p", "ppt_p1": "adk_p1", "ppt_exact": "exact_static"}[model]
        w = np.asarray(instantaneous_rate(F.ravel(), ionization_potential=Ip, omega=omega0_au, model=static)).reshape(F.shape)
        g, k = _ppt_factor_table(float(omega0_au), float(Ip))
        K = np.exp(np.interp(np.log(np.clip(E, g[0], g[-1])), np.log(g), np.log(k)))
        w = w * K[:, None]
    elif model.startswith("calibrated:"):
        # a map K(F_env) on a base rate: K depends on the envelope only, the amplitude E over one cycle, so the cycle
        # average is K(E) times the cycle average of the base (with the map's own ionization potential)
        from ..strong_field.calibration import load_rate_calibration
        cal = load_rate_calibration(model.split(":", 1)[1])
        return cycle_averaged_rate(I_wm2, cal.ionization_potential, omega0_au, cal.base_model, n_phase) * cal.K(E)
    else:
        raise ValueError(f"unknown rate model {model!r}")
    return np.mean(np.where(F > 1e-11, w, 0.0), axis=1) / AU_TIME


def radial_weights(q: QDHT) -> np.ndarray:
    """Quadrature weights w_j with int f(r) r dr = sum_j w_j f(r_j) on the points of the transform."""
    return 2 * q.R**2 / (q.S**2 * j1(q.alpha) ** 2)


def pulse_energy(A: np.ndarray, q: QDHT, t: np.ndarray) -> float:
    """int int |A|^2 2 pi r dr dt (J)."""
    return float(2 * np.pi * np.sum(radial_weights(q)[:, None] * np.abs(A) ** 2) * (t[1] - t[0]))


def _rate_table(gas: Gas, omega0_au: float):
    Ig = np.geomspace(1e14, 1e20, 400)                  # W/m^2 (1e10 ... 1e16 W/cm^2)
    Wg = cycle_averaged_rate(Ig, gas.Ip, omega0_au, gas.rate_model)
    lw = np.log(np.maximum(Wg, 1e-300))

    def W(I):
        I = np.asarray(I, float)
        out = np.exp(np.interp(np.log(np.clip(I, Ig[0], Ig[-1])), np.log(Ig), lw))
        return np.where(I < Ig[0], 0.0, out)
    return W


def propagate_driver(A0: np.ndarray, t: np.ndarray, q: QDHT, z: np.ndarray, gas: Gas, *, wavelength: float = 800e-9,
                     diffraction: bool = True, kerr: bool = True, record_every: int = 1, record_fields: bool = False) -> dict:
    """Propagate the envelope A0(r_j, t) (sqrt(W/m^2); time grid t in s, uniform) over the grid z (m).  Returns the
    final field and, along z, the energy, the energy taken by ionization so far, the peak on-axis intensity and the
    largest electron density.  ``record_fields`` adds, at every recorded z, the field at the pulse centre t = 0
    (``A_center``, (r,); its phase carries the Gouy, plasma and Kerr phases), the peak intensity over t (``I_peak_r``) and
    the electron density at the pulse centre (``rho_center``): the driver map of :func:`harmonic_rz.macroscopic_hhg`.
    ``record_fields="full"`` also keeps the whole envelope A(r, t) at every recorded z (``A_full``), the input of the
    time-resolved sources of :mod:`rzt`."""
    A = np.asarray(A0, complex).copy()
    t = np.asarray(t, float)
    dt = t[1] - t[0]
    omega0 = 2 * np.pi * C / wavelength
    k0 = omega0 / C
    rho_c = EPS0 * ME * omega0**2 / QE**2
    Om = 2 * np.pi * np.fft.fftfreq(t.size, dt)
    W = _rate_table(gas, omega0 * AU_TIME) if (gas.plasma or gas.losses) else None
    rw = radial_weights(q)
    Up = gas.Ip * HARTREE_J
    out = {"z": [], "energy": [], "ionization_energy": [], "peak_intensity": [], "rho_max": []}
    if record_fields:
        out.update({"A_center": [], "I_peak_r": [], "rho_center": []})
    it0 = int(np.argmin(np.abs(t)))
    lost = 0.0

    def linear(A, dz):
        Af = np.fft.fft(A, axis=1)
        Af = Af * np.exp(1j * 0.5 * gas.k2 * Om**2 * dz)[None, :]
        if diffraction:
            Af = q.inverse(q.forward(Af) * np.exp(-1j * np.pi * wavelength * dz * q.nu**2)[:, None])
        return np.fft.ifft(Af, axis=1)

    def record(zz, rho):
        out["z"].append(zz)
        out["energy"].append(pulse_energy(A, q, t))
        out["ionization_energy"].append(lost)
        out["peak_intensity"].append(float(np.max(np.abs(A[0]) ** 2)))
        out["rho_max"].append(float(np.max(rho)) if rho is not None else 0.0)
        if record_fields == "full":
            out.setdefault("A_full", []).append(A.copy())
        if record_fields:
            out["A_center"].append(A[:, it0].copy())
            out["I_peak_r"].append(np.max(np.abs(A) ** 2, axis=1))
            out["rho_center"].append(rho[:, it0].copy() if rho is not None else np.zeros(A.shape[0]))

    z = np.asarray(z, float)
    record(z[0], None)
    for i in range(len(z) - 1):
        dz = z[i + 1] - z[i]
        A = linear(A, 0.5 * dz)
        I = np.abs(A) ** 2
        g = np.zeros_like(A)
        rho = None
        if kerr:
            g = g + 1j * k0 * gas.n2 * I
        if W is not None:
            Wt = W(I)
            # trapezoidal cumulative integral of the rate (a running sum including the current point is first order
            # and put the density at the pulse centre 9 % high at 2e14 W/cm^2 for argon)
            cum = np.concatenate([np.zeros((Wt.shape[0], 1)), np.cumsum(0.5 * (Wt[:, 1:] + Wt[:, :-1]), axis=1) * dt], axis=1)
            rho = gas.rho_nt * (1.0 - np.exp(-cum))
            if gas.plasma:
                g = g - 1j * k0 / (2 * rho_c) * rho
            if gas.losses:
                dndt = Wt * (gas.rho_nt - rho)                       # electrons created per volume and time
                beta = np.where(I > 0, dndt * Up / (2 * np.maximum(I, 1e-300)), 0.0)
                g = g - beta
                lost += float(2 * np.pi * np.sum(rw[:, None] * dndt * Up) * dt * dz)
        A = A * np.exp(g * dz)
        A = linear(A, 0.5 * dz)
        if (i + 1) % record_every == 0 or i == len(z) - 2:
            record(z[i + 1], rho)
    return {"A": A, **{k: np.array(v) for k, v in out.items()}, "rho_c": rho_c, "k0": k0}
