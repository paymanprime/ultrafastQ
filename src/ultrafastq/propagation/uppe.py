# SPDX-License-Identifier: MIT
"""Carrier-resolved driver propagation in gases: the unidirectional pulse propagation equation.

:mod:`~ultrafastq.propagation.driver_rzt` propagates the envelope of the driver at its central frequency.  Here the real
field E(r, t) of a linearly polarized, cylindrically symmetric pulse is propagated itself, mode by mode, with the
unidirectional pulse propagation equation (UPPE; Kolesik and Moloney, Phys. Rev. E 70, 036604 (2004); Couairon,
Brambilla, Corti, Majus, de J. Ramirez-Gongora and Kolesik, Eur. Phys. J. Special Topics 199, 5 (2011)):

    dE^/dz = i (k_z - omega/v) E^ + (i omega^2 / (2 eps0 c^2 k_z)) P^ - (omega / (2 eps0 c^2 k_z)) J^,
    k_z = sqrt(k(omega)^2 - k_perp^2),   k(omega) = n(omega) omega / c,

for every transverse wavenumber k_perp = 2 pi nu of the quasi-discrete Hankel transform (:class:`hankel.QDHT`) and every
positive frequency of the FFT, in the frame tau = t - z/v that moves at v (by default the group velocity at the carrier).
The nonlinear terms are evaluated from the field in (r, tau) at every stage of the step:

* Kerr: P = eps0 chi3 E^3 with chi3 = (4/3) eps0 c n2, so that the fundamental acquires the phase k0 n2 I z with
  I = (eps0 c / 2) |E_a|^2, the cycle-averaged intensity of :mod:`driver_rzt` (n0 = 1);
* ionization: rho(tau) = rho_0 + (rho_nt - rho_0) (1 - exp(-int w(|E|) dtau)) with the instantaneous (quasi-static) rate
  w of the gas's rate model (the names of :func:`driver_rzt.cycle_averaged_rate`, whose cycle average this rate is; the
  PPT and calibrated factors are taken at the envelope |E_a|); the cumulative integral is the mean rate times the elapsed
  time plus the periodic antiderivative of the rest, spectrally accurate inside the sub-cycle bursts (the trapezoidal
  rule, ``density_quadrature="trapezoid"``, is second order there: for argon at 2e14 W/cm^2 it puts the drift energy of
  the electrons 30 % high at 16 samples per cycle, where the spectral form is within 1e-4);
* free electrons (Drude): dJ/dt + nu_c J = (e^2 / m_e) rho E, i.e. J^ = (e^2 / m_e) (rho E)^ / (nu_c - i omega) with
  nu_c = 1 / tau_c (``collision_time``; collisionless by default), which for a constant density gives the plasma term
  -i (omega_p^2 / 2 c^2 k_z) and, with collisions, inverse bremsstrahlung;
* ionization loss: J_loss = I_p (rho_nt - rho) w E / E^2, whose work J_loss E = I_p d rho/dt is the ionization energy;
* optionally any further polarization P(E, rho_nt - rho, t), such as the harmonic dipoles of the atoms from response
  tables (``polarization``; the library's :mod:`media` is not imported here).

The linear part is integrated exactly in the interaction picture (within a step E^ = exp(i D (z - z_n)) A^,
D = k_z - omega/v; Hult, J. Lightwave Technol. 25, 3770 (2007)) and the nonlinear part with the embedded Runge-Kutta pair
of Dormand and Prince (J. Comput. Appl. Math. 6, 19 (1980)), with the step adapted to a relative error ``rtol`` in the
energy norm and set to land on the output positions.  A run without nonlinear terms is the exact exponential.

The gas index is n(omega)^2 = 1 + (rho_nt / rho_ref) sum_i B_i lambda^2 / (lambda^2 - C_i) (lambda in um) with the
two-term Sellmeier coefficients of Borzsonyi, Heiner, Kalashnikov, Kovacs and Osvay (Appl. Opt. 47, 4856 (2008)) at
1 bar and 273.15 K, the conditions of :data:`phasematching.GAS_DELTA_N_800`, so that rho_ref is the ideal-gas density
there, 1 bar / (k_B 273.15 K) = 2.652e25 m^-3 (``BORZSONYI_DENSITY``; the library's ``RHO_ATM`` = 2.5e25 m^-3 is
1 atm at 293.6 K), i.e. the lossless oscillators B_i Omega_i^2 / (Omega_i^2 - omega^2) with Omega_i = 2 pi c / sqrt(C_i);
the vacuum index when the density is zero.  The fit is valid in the near infrared and visible; the propagated band stops
below half the lowest pole by default.  ``dispersion="gvd"`` uses k = omega/c + (k''/2)(omega - omega0)^2 with the
envelope model's k'' (``Gas.k2``), and a callable k(omega) (complex, Im k > 0 absorbing) any other medium.

Conventions: SI units as :mod:`driver_rzt` (I_p in hartree; the rates in atomic units converted); the time window is
periodic, so the field must vanish at its edges; spectral amplitudes are
E^(omega_m) = sum_n E(t_n) exp(+i omega_m (t_n - t_0)), the complex conjugate of numpy's ``rfft``, so that a forward wave is
exp(i (k z - omega t)); the analytic field E_a (E = Re E_a, positive frequencies only) has the envelope
A = sqrt(eps0 c / 2) E_a exp(i omega0 t) of :mod:`driver_rzt` (I = |A|^2).  The propagated band (``omega_window``)
excludes the zero frequency and stops by default below a quarter of the sampling rate, where the cubic Kerr product is not
aliased into the band, and starts at omega0/4; modes beyond the angle ``max_angle`` (k_perp > k sin(max_angle)) are not
propagated.

The energy is the Poynting flux through the plane, U = eps0 c (dt/N) sum 2 (c Re k_z / omega) |E^|^2 dA (dA: the QDHT's
Parseval weights; eps0 c int int E^2 dA dt for paraxial beams in vacuum), and the scheme keeps the energy theorem of the
UPPE, dU/dz = -int int E (dP/dt + J) dt dA, exactly: the instantaneous Kerr term does no net work (in the de-aliased band),
a constant electron density without collisions none, the loss current I_p per electron, and the free-electron current
of a density created by ionization gives the electrons their drift energy (``plasma_work``).  The works are integrated
along z with the same Runge-Kutta weights as the field, so that U(0) - U(z) = kerr_work + ionization_energy + plasma_work
(+ polarization_work) to the step tolerance.

Closed-form checks (``tests/test_uppe.py``): the focused Gaussian beam in vacuum (the exact angular-spectrum integral on
axis to 1e-11, and the paraxial width w(z) and Gouy phase within the first-order non-paraxial bound 40/(k w0)^2); the
group delay (k' - 1/v) L + k''' L <Omega^2>/2, the time-frequency covariance k'' L <Omega^2> and the duration of a short
pulse in argon from the closed-form derivatives of the Sellmeier index, to the first neglected Taylor terms; the plane
wave with Kerr only in vacuum, whose exact solution is the carrier-wave steepening E(z, tau) = E(0, tau - 2 eps0 n2 E^2 z)
(method of characteristics; Rosen, Phys. Rev. 139, A539 (1965)) and whose fundamental has the phase
x - atan(J1(x)/J0(x)) = k0 n2 I z (1 - phi^2/6 + ...), x = 2 k0 n2 I z; the plasma blue shift of a plane wave,
d omega = (k0 / 2 rho_c) d/dtau int rho dz with the cycle-averaged density; the exact transfer
exp(-(omega_p^2 z / 2c) / (nu_c - i omega)) of a uniform collisional plasma; the energy theorem with and without losses,
the ionization energy I_p per electron and the work of the free-electron current equal to the drift energy
(e^2 / 2 m_e) int rho'(tau) (int_tau^inf E dt)^2 dtau of electrons born at rest; the cycle average of the instantaneous
rate equal to the envelope model's rate; and the envelope limit, where the on-axis peak intensity and the energy approach
:func:`driver_rzt.propagate_driver` as 1/(omega0 T) at fixed nonlinear phases, the energies differing by the drift
energy that the envelope model omits (consistency cell uppe-envelope-limit, part "against (r, z, t)").

Self-phase modulation against the envelope law.  The textbook rms broadening of a Gaussian pulse by pure SPM,
d omega_rms / d omega_rms(0) = sqrt(1 + 4 phi^2 / (3 sqrt 3)) at the peak phase phi = k0 n2 I0 L, holds here only
without two terms that the full field carries:

* the third harmonic of the cubic polarization, (1/4) Re E_a^3. Its phase mismatch dk_THG = Re k(3 omega0) - 3 k(omega0)
  is set by the gas dispersion, and it feeds back on the fundamental's phase, a cascaded correction of relative size
  of order k0 n2 I0 / dk_THG;
* self-steepening, the factor omega of the source term.

For a 30 fs (intensity FWHM) Gaussian plane wave at I0 = 1e18 W/m^2, n2 = 1e-23 m^2/W in argon at 2.5e25 m^-3
(dk_THG = 447 /m), the rms width of the band 0.5-1.5 omega0 comes out 6 % below the law at phi = pi/2 and 10 % below at
1.5 pi and 2.5 pi. The three parts, each the change when one term is removed, add up to that. At pi/2, 1.5 pi and
2.5 pi the third harmonic gives 6 %, 11 % and 13 % less broadening, self-steepening 0.2 %, 2 % and 5 % more, and the
group-velocity dispersion 0.1 %, 0.9 % and 2.5 % less. The third harmonic's part falls roughly as 1/dk_THG at larger
mismatch (4 % less at 1.5 pi and dk_THG = 1.8e3 /m).

Without the third harmonic (a ``polarization`` (3/4) eps0 chi3 |E_a|^2 E with ``kerr=False``) and without
self-steepening (that polarization scaled by omega0/omega), a run in vacuum reproduces the law within 1e-4
(``tests/test_uppe.py``). In vacuum the third harmonic is phase-matched, and the full cubic term steepens the carrier of
a plane wave into a shock at k0 n2 I0 z = 1/4, beyond which no envelope law applies.

Two further media are in :mod:`~ultrafastq.propagation.xuv_optics`: the XUV index of the Henke tables
(``dispersion=xuv_wavenumber`` callables for an XUV band, ``broadband_wavenumber`` for a band holding the driver and its
harmonics) and hollow capillaries (``waveguide=Capillary(a)`` with the transform of radius a: the modes EH_1m of
Marcatili and Schmeltzer with their losses).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import scipy.fft as sfft

from .driver_rzt import AU_INTENSITY_WM2, AU_TIME, EPS0, HARTREE_J, ME, QE, C, Gas, radial_weights
from .hankel import QDHT

__all__ = ["BORZSONYI_SELLMEIER", "BORZSONYI_DENSITY", "E_AU", "gas_susceptibility", "gas_index", "gas_wavenumber",
           "dispersion_coefficients", "analytic_signal", "field_from_envelope", "envelope_from_field", "propagate_uppe"]

#: V/m per atomic unit of field (the field of :data:`driver_rzt.AU_INTENSITY_WM2`, I = eps0 c E^2 / 2)
E_AU = math.sqrt(2.0 * AU_INTENSITY_WM2 / (EPS0 * C))

#: Two-term Sellmeier coefficients (C1, C2), C in um^2, of n^2 - 1 = B1 l^2/(l^2 - C1) + B2 l^2/(l^2 - C2) at
#: 1 bar and 273 K (Borzsonyi et al., Appl. Opt. 47, 4856 (2008); a fit for the near infrared and visible).  Xenon is
#: left out: its C2 could not be checked against the paper.
BORZSONYI_SELLMEIER: dict[str, tuple[float, float, float, float]] = {
    "He": (4977.77e-8, 28.54e-6, 1856.94e-8, 7.76e-3),
    "Ne": (9154.48e-8, 656.97e-6, 4018.63e-8, 5.728e-3),
    "Ar": (20332.29e-8, 206.12e-6, 34458.31e-8, 8.066e-3),
    "Kr": (26102.88e-8, 2.01e-6, 56946.82e-8, 10.043e-3),
}

#: Number density (m^-3) of the Sellmeier coefficients: an ideal gas at 1 bar and 273.15 K (k_B exact, SI 2019)
BORZSONYI_DENSITY = 1.0e5 / (1.380649e-23 * 273.15)

_F_LO, _F_HI = 2e-4, 5.0           # a.u.: the rate tables span this field range; below it the rates are zero

# Dormand-Prince 5(4): nodes, stage coefficients, fifth-order weights, error weights (fifth minus fourth order)
_DP_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_DP_A = ((), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9),
         (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
         (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
         (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
_DP_B = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
_DP_E = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)


# --------------------------------------------------------------------------------------------------- gas dispersion
def _oscillators(species: str) -> tuple[np.ndarray, np.ndarray]:
    """Strengths B_i and pole frequencies Omega_i = 2 pi c / sqrt(C_i) (rad/s) of a Sellmeier gas."""
    if species not in BORZSONYI_SELLMEIER:
        raise KeyError(f"no Sellmeier coefficients for {species!r}; known: {sorted(BORZSONYI_SELLMEIER)}")
    B1, C1, B2, C2 = BORZSONYI_SELLMEIER[species]
    return np.array([B1, B2]), 2 * np.pi * C / (np.sqrt(np.array([C1, C2])) * 1e-6)


def gas_susceptibility(omega: Any, species: str, density: float, *, reference_density: float = BORZSONYI_DENSITY,
                       derivative: int = 0) -> np.ndarray:
    """chi(omega) = n^2 - 1 of the gas at ``density`` (m^-3; the Sellmeier value scales as density/reference_density) or
    its ``derivative``-th derivative in omega (rad/s): (rho/rho_ref) sum_i (B_i Omega_i / 2) m! [(Omega_i - omega)^-(m+1)
    + (-1)^m (Omega_i + omega)^-(m+1)].  Raises at or beyond the lowest pole, where the fit has no meaning."""
    w = np.asarray(omega, float)
    B, Om = _oscillators(species)
    if np.any(np.abs(w) >= Om.min()):
        raise ValueError(f"frequencies at or beyond the lowest Sellmeier pole ({Om.min():.4g} rad/s) of {species}")
    m = int(derivative)
    s = float(density) / float(reference_density)
    out = np.zeros_like(w)
    for b, o in zip(B, Om):
        out = out + 0.5 * b * o * math.factorial(m) * ((o - w) ** -(m + 1) + (-1) ** m * (o + w) ** -(m + 1))
    return s * out


def gas_index(omega: Any, species: str, density: float, *,
              reference_density: float = BORZSONYI_DENSITY) -> np.ndarray:
    """The refractive index n(omega) = sqrt(1 + chi) of the gas (Borzsonyi et al. 2008; omega in rad/s, density in
    m^-3, n = 1 at zero density)."""
    return np.sqrt(1.0 + gas_susceptibility(omega, species, density, reference_density=reference_density))


def gas_wavenumber(omega: Any, species: Optional[str] = None, density: float = 0.0, *,
                   reference_density: float = BORZSONYI_DENSITY) -> np.ndarray:
    """k(omega) = n(omega) omega / c (1/m); the vacuum k = omega / c without a species or at zero density."""
    w = np.asarray(omega, float)
    if species is None or float(density) == 0.0:
        return w / C
    return gas_index(w, species, density, reference_density=reference_density) * w / C


def dispersion_coefficients(species: Optional[str], density: float, wavelength: float = 800e-9, *, order: int = 5,
                            reference_density: float = BORZSONYI_DENSITY) -> dict[str, Any]:
    """The Taylor coefficients of k(omega) at omega0 = 2 pi c / wavelength in closed form: ``k[m]`` = d^m k / d omega^m
    (s^m / m) for m = 0 .. order (k[1] = 1 / v_g, k[2] = k'', the group-velocity dispersion), from the derivatives of
    n^2 = 1 + chi (2 n n^(m) = chi^(m) - sum_{0<j<m} binom(m, j) n^(j) n^(m-j)) and k^(m) = (omega n^(m) + m n^(m-1)) / c.
    Returns ``k``, ``n``, the group index ``n_group`` = c k[1], ``v_group`` and ``omega0``."""
    w0 = 2 * np.pi * C / float(wavelength)
    M = int(order)
    if species is None or float(density) == 0.0:
        chi = [0.0] * (M + 1)
    else:
        chi = [float(gas_susceptibility(w0, species, density, reference_density=reference_density, derivative=m))
               for m in range(M + 1)]
    n = [math.sqrt(1.0 + chi[0])]
    for m in range(1, M + 1):
        cross = sum(math.comb(m, j) * n[j] * n[m - j] for j in range(1, m))
        n.append((chi[m] - cross) / (2 * n[0]))
    k = [n[0] * w0 / C] + [(w0 * n[m] + m * n[m - 1]) / C for m in range(1, M + 1)]
    return {"k": np.array(k), "n": n[0], "n_group": C * k[1], "v_group": 1.0 / k[1], "omega0": w0}


# ------------------------------------------------------------------------------------------------ analytic signals
def analytic_signal(E: Any, t: Optional[Any] = None, band: Optional[tuple[float, float]] = None) -> np.ndarray:
    """The analytic field E_a(t) along the last axis: E = Re E_a with positive frequencies only, in the e^{-i omega t}
    convention (the instantaneous frequency is -d arg E_a / dt).  ``band`` = (omega_lo, omega_hi) (rad/s, needs the
    uniform time grid ``t``) keeps only that band of positive frequencies."""
    x = np.asarray(E, float)
    N = x.shape[-1]
    X = sfft.rfft(x, axis=-1)
    h = np.full(X.shape[-1], 2.0)
    h[0] = 1.0
    if N % 2 == 0:
        h[-1] = 1.0
    if band is not None:
        if t is None:
            raise ValueError("a band needs the time grid")
        tt = np.asarray(t, float)
        om = 2 * np.pi * sfft.rfftfreq(N, tt[1] - tt[0])
        h = np.where((om > band[0]) & (om < band[1]), h, 0.0)
    Z = np.zeros(x.shape[:-1] + (N,), complex)
    Z[..., : X.shape[-1]] = X * h
    return np.asarray(np.conj(sfft.ifft(Z, axis=-1)))


def field_from_envelope(A: Any, t: Any, wavelength: float = 800e-9) -> np.ndarray:
    """The real field E = Re[sqrt(2 / (eps0 c)) A exp(-i omega0 t)] (V/m) of the envelope A (sqrt(W/m^2), I = |A|^2) of
    :mod:`driver_rzt` on the time grid ``t`` (s; last axis)."""
    w0 = 2 * np.pi * C / float(wavelength)
    return np.asarray(np.real(math.sqrt(2.0 / (EPS0 * C)) * np.asarray(A, complex) * np.exp(-1j * w0 * np.asarray(t, float))))


def envelope_from_field(E: Any, t: Any, wavelength: float = 800e-9, band: Optional[tuple[float, float]] = None) -> np.ndarray:
    """The envelope A = sqrt(eps0 c / 2) E_a exp(i omega0 t) (sqrt(W/m^2)) of a real field (V/m) on the time grid ``t``,
    optionally of one band of positive frequencies (rad/s); the inverse of :func:`field_from_envelope`."""
    w0 = 2 * np.pi * C / float(wavelength)
    tt = np.asarray(t, float)
    return np.asarray(math.sqrt(EPS0 * C / 2.0) * analytic_signal(E, tt, band) * np.exp(1j * w0 * tt))


# -------------------------------------------------------------------------------------------------- ionization rate
_Fn = Callable[[np.ndarray], np.ndarray]


def _rate_parts(model: Any, Ip: float, omega_au: float) -> tuple[_Fn, Optional[_Fn]]:
    """(static rate of the field, factor of the envelope or None), atomic units, for the rate-model names of
    :func:`driver_rzt.cycle_averaged_rate` (pointwise forms) or a callable rate(F)."""
    if callable(model):
        return model, None
    name = str(model)
    if name == "adk":
        from ..semiclassical.sfa import adk_rate_absolute
        return (lambda F: np.asarray(adk_rate_absolute(F, Ip))), None
    if name == "adk_s":
        from ..strong_field.ionization_rates import adk_rate
        return (lambda F: np.asarray(adk_rate(F, Ip))), None
    from ..strong_field.ionization_rates import instantaneous_rate
    if name in ("adk_p", "adk_p1", "exact_static"):
        return (lambda F: np.asarray(instantaneous_rate(F, ionization_potential=Ip, omega=omega_au, model=name))), None
    if name in ("ppt_p", "ppt_p1", "ppt_exact"):
        from ..strong_field.ionization_rates import _ppt_factor_table
        static = {"ppt_p": "adk_p", "ppt_p1": "adk_p1", "ppt_exact": "exact_static"}[name]
        g, kk = _ppt_factor_table(float(omega_au), float(Ip))
        lg, lk = np.log(g), np.log(kk)

        def ppt_factor(env: np.ndarray) -> np.ndarray:
            return np.asarray(np.exp(np.interp(np.log(np.clip(env, g[0], g[-1])), lg, lk)))
        return (lambda F: np.asarray(instantaneous_rate(F, ionization_potential=Ip, omega=omega_au, model=static))), ppt_factor
    if name.startswith("calibrated:"):
        from ..strong_field.calibration import load_rate_calibration
        cal = load_rate_calibration(name.split(":", 1)[1])
        base, f0 = _rate_parts(cal.base_model, cal.ionization_potential, omega_au)

        def cal_factor(env: np.ndarray) -> np.ndarray:
            return np.asarray(cal.K(env)) * (f0(env) if f0 is not None else 1.0)
        return base, cal_factor
    raise ValueError(f"unknown rate model {model!r}")


class _RateTable:
    """The instantaneous rate w(|E|) (s^-1) interpolated in log-log on ``n`` fields between _F_LO and _F_HI (a.u.)."""

    def __init__(self, model: Any, Ip: float, omega_au: float, n: int):
        static, self.factor = _rate_parts(model, Ip, omega_au)
        F = np.geomspace(_F_LO, _F_HI, int(n))
        with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
            w = np.asarray(static(F), float)
        self.lF = np.log(F)
        self.lw = np.log(np.maximum(np.where(np.isfinite(w), w, 0.0), 1e-300))

    def __call__(self, F: np.ndarray, env: Optional[np.ndarray] = None) -> np.ndarray:
        w = np.exp(np.interp(np.log(np.maximum(F, _F_LO)), self.lF, self.lw))
        w = np.where(F >= _F_LO, w, 0.0)
        if self.factor is not None:
            w = w * self.factor(env if env is not None else F)
        return np.asarray(w / AU_TIME)


# ------------------------------------------------------------------------------------------------------ the operator
def _real_matmul(M: np.ndarray, X: np.ndarray) -> np.ndarray:
    """M @ X for a real matrix and a complex array (one real product on the interleaved parts)."""
    Xc = np.ascontiguousarray(X, dtype=complex)
    return np.ascontiguousarray(M @ Xc.view(np.float64)).view(np.complex128)


class _UPPE:
    """Grids, linear operator, nonlinear sources and diagnostics of one propagation."""

    def __init__(self, t: np.ndarray, q: Optional[QDHT], n_points: int, gas: Gas, *, wavelength: float,
                 species: Optional[str], dispersion: Union[str, _Fn], kerr: bool, ionization: bool,
                 electron_density0: float, collision_time: Optional[float], diffraction: bool,
                 frame_velocity: Optional[float], omega_window: Optional[tuple[float, float]], max_angle: float,
                 rate_points: int, density_quadrature: str = "spectral",
                 polarization: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
                 waveguide: Any = None):
        t = np.asarray(t, float)
        self.t = t
        self.extra = polarization
        self.nt = t.size
        self.dt = float(t[1] - t[0])
        if np.max(np.abs(np.diff(t) - self.dt)) > 1e-9 * abs(self.dt):
            raise ValueError("the time grid must be uniform")
        self.omega0 = 2 * np.pi * C / float(wavelength)
        om_all = 2 * np.pi * sfft.rfftfreq(self.nt, self.dt)
        self.om_all = om_all
        if density_quadrature not in ("spectral", "trapezoid"):
            raise ValueError("density_quadrature must be 'spectral' or 'trapezoid'")
        self.trapezoid = density_quadrature == "trapezoid"
        # ---- dispersion
        rho_nt = float(gas.rho_nt)
        pole = np.inf
        if callable(dispersion):
            kfun: Callable[[np.ndarray], np.ndarray] = dispersion
            hh = 1e-4 * self.omega0
            k1 = float(np.real(kfun(np.array([self.omega0 + hh])) - kfun(np.array([self.omega0 - hh])))[0] / (2 * hh))
        elif dispersion == "vacuum" or (dispersion == "sellmeier" and (species is None or rho_nt == 0.0)):
            def kfun(w: np.ndarray) -> np.ndarray:
                return np.asarray(w, float) / C
            k1 = 1.0 / C
        elif dispersion == "sellmeier":
            sp = str(species)
            pole = float(_oscillators(sp)[1].min())

            def kfun(w: np.ndarray) -> np.ndarray:
                return gas_wavenumber(w, sp, rho_nt)
            k1 = float(dispersion_coefficients(sp, rho_nt, wavelength, order=1)["k"][1])
        elif dispersion == "gvd":
            k2, w0 = float(gas.k2), self.omega0

            def kfun(w: np.ndarray) -> np.ndarray:
                ww = np.asarray(w, float)
                return ww / C + 0.5 * k2 * (ww - w0) ** 2
            k1 = 1.0 / C
        else:
            raise ValueError("dispersion must be 'sellmeier', 'vacuum', 'gvd' or a callable k(omega)")
        self.k1 = k1
        self.v = float(frame_velocity) if frame_velocity is not None else 1.0 / k1
        # ---- propagated band: from omega0/4 (the far infrared, where the plasma term grows as 1/omega, is left out) to
        # below a quarter of the sampling rate (no aliasing of E^3 into the band) and half the lowest pole of the index
        nyq = om_all[-1] if self.nt % 2 == 0 else om_all[-1] + 0.5 * (om_all[1] - om_all[0])
        if omega_window is None:
            lo, hi = 0.25 * self.omega0, min(0.5 * nyq, 0.5 * pole)
        else:
            lo, hi = float(omega_window[0]), float(omega_window[1])
        if hi >= pole:
            raise ValueError(f"the band reaches the Sellmeier pole at {pole:.4g} rad/s")
        sel = np.nonzero((om_all > max(lo, 0.0)) & (om_all < hi) & (np.arange(om_all.size) < (self.nt + 1) // 2))[0]
        if sel.size == 0:
            raise ValueError("no frequency of the grid in the band")
        self.win = slice(int(sel[0]), int(sel[-1]) + 1)
        self.omega = om_all[self.win]
        self.dw = float(om_all[1] - om_all[0])
        # ---- transverse grid
        self.hankel = q is not None and bool(diffraction)
        if q is not None:
            area = 2 * np.pi * radial_weights(q)
            self.r = q.r
        else:
            area = np.ones(int(n_points))
            self.r = None
        self.area = area
        if self.hankel:
            assert q is not None
            J1 = q._J1
            self.Mf = (J1 / q.V)[:, None] * q.T * (q.R / J1)[None, :]
            self.Mi = (J1 / q.R)[:, None] * q.T * (q.V / J1)[None, :]
            self.W = 4 * np.pi * q.V**2 / (q.S**2 * J1**2)
            kperp = 2 * np.pi * q.nu
        else:
            self.W = area
            kperp = np.zeros(1)
        kw = np.asarray(kfun(self.omega), complex)
        self.waveguide = waveguide
        if waveguide is not None:
            if q is None or not self.hankel:
                raise ValueError("a waveguide needs the transform of its bore (q) and diffraction=True")
            if abs(float(q.R) - float(waveguide.radius)) > 1e-12 * float(waveguide.radius):
                raise ValueError("the transform's radius must equal the bore radius of the waveguide")
            kz = waveguide.kz(self.omega, kw, kperp)
        else:
            kz = np.sqrt(kw[None, :] ** 2 - (kperp**2)[:, None])
        self.mask = (kperp[:, None] <= np.real(kw)[None, :] * math.sin(float(max_angle)) + 1e-300) & (np.real(kz) > 0)
        self.D = np.where(self.mask, kz - self.omega[None, :] / self.v, 0.0)
        self.real_D = bool(np.all(np.abs(np.imag(self.D)) == 0.0))
        self.inv_kz = np.where(self.mask, 1.0 / np.where(self.mask, kz, 1.0), 0.0)
        self.flux_w = np.where(self.mask, C * np.real(kz) / self.omega[None, :], 0.0)
        self.kz = kz
        self.loss_w = np.where(self.mask, self.flux_w * np.imag(kz), 0.0)
        self.lossy = bool(np.any(self.loss_w != 0.0))
        # ---- nonlinear terms
        self.kerr = bool(kerr) and float(gas.n2) != 0.0
        self.eps0_chi3 = EPS0 * (4.0 / 3.0) * EPS0 * C * float(gas.n2)
        self.plasma = bool(gas.plasma)
        self.rho0 = float(electron_density0)
        self.rho_nt = rho_nt
        self.ionizing = bool(ionization) and (self.plasma or bool(gas.losses)) and rho_nt > self.rho0
        self.losses = bool(gas.losses) and self.ionizing
        self.density = self.plasma or self.losses
        self.Ip_J = float(gas.Ip) * HARTREE_J
        self.nu = 0.0 if collision_time is None else 1.0 / float(collision_time)
        self.pref = self.omega / (2 * EPS0 * C**2)
        self.drude = (QE**2 / ME) / (self.nu - 1j * self.omega)
        self.rate = _RateTable(gas.rate_model, float(gas.Ip), self.omega0 * AU_TIME, rate_points) if self.ionizing else None
        self.needs_envelope = self.rate is not None and self.rate.factor is not None
        self.nonlinear = (self.kerr or (self.plasma and (self.ionizing or self.rho0 > 0.0)) or self.losses
                          or self.extra is not None)
        self.n_points = int(n_points)

    # ---- transforms
    def project(self, E0: np.ndarray) -> np.ndarray:
        """Spectral state (modes, band) of a real field (points, time)."""
        Eh = np.conj(sfft.rfft(E0, axis=1)[:, self.win])
        if self.hankel:
            Eh = _real_matmul(self.Mf, Eh)
        return np.where(self.mask, Eh, 0.0)

    def to_points(self, Eh: np.ndarray) -> np.ndarray:
        return _real_matmul(self.Mi, Eh) if self.hankel else Eh

    def to_time(self, Er: np.ndarray) -> np.ndarray:
        X = np.zeros((Er.shape[0], self.nt // 2 + 1), complex)
        X[:, self.win] = np.conj(Er)
        return np.asarray(sfft.irfft(X, n=self.nt, axis=1))

    def analytic(self, Er: np.ndarray) -> np.ndarray:
        Z = np.zeros((Er.shape[0], self.nt), complex)
        Z[:, self.win] = 2.0 * np.conj(Er)
        return np.asarray(np.conj(sfft.ifft(Z, axis=1)))

    def flux(self, Eh: np.ndarray) -> float:
        """The energy (J; J/m^2 for plane waves) through the plane."""
        return float(EPS0 * C * self.dt / self.nt * 2.0 * np.sum(self.W[:, None] * self.flux_w * np.abs(Eh) ** 2))

    def norm2(self, X: np.ndarray) -> float:
        return float(np.sum(self.W[:, None] * np.abs(X) ** 2))

    # ---- medium
    def medium(self, E: np.ndarray, Er: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Electron density, neutral density and rate on (points, time)."""
        if not self.ionizing:
            rho = np.full(E.shape, self.rho0)
            return rho, self.rho_nt - rho, np.zeros(E.shape)
        assert self.rate is not None
        F = np.abs(E) / E_AU
        env = np.abs(self.analytic(Er)) / E_AU if self.needs_envelope else None
        w = self.rate(F, env)
        neutral = (self.rho_nt - self.rho0) * np.exp(-self.cumulative(w))
        return self.rho_nt - neutral, neutral, w

    def cumulative(self, w: np.ndarray) -> np.ndarray:
        """int_{t_0}^{t_n} w dt along the last axis: the mean of w times the elapsed time plus the periodic
        antiderivative of its zero-mean part (spectrally accurate for a smooth rate that vanishes at the window edges),
        or the trapezoidal rule."""
        if self.trapezoid:
            cum = np.zeros(w.shape)
            cum[:, 1:] = np.cumsum(0.5 * (w[:, 1:] + w[:, :-1]), axis=1) * self.dt
            return cum
        Wf = sfft.rfft(w, axis=1)
        G = np.zeros_like(Wf)
        G[:, 1:] = Wf[:, 1:] / (1j * self.om_all[1:])
        if self.nt % 2 == 0:
            G[:, -1] = 0.0
        Fp = sfft.irfft(G, n=self.nt, axis=1)
        cum = (np.real(Wf[:, :1]) / self.nt) * (np.arange(self.nt) * self.dt)[None, :] + Fp - Fp[:, :1]
        return np.asarray(np.maximum(cum, 0.0))

    def source(self, Eh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The nonlinear term of dE^/dz on the modes and the rates of the bookkeeping per unit length: Kerr work,
        ionization energy, free-electron work, electrons created, work of the additional polarization, linear loss
        (absorption by Im k_z: the walls of a waveguide, an absorbing index)."""
        g = np.zeros(6)
        if self.lossy:
            g[5] = float(EPS0 * C * self.dt / self.nt * 4.0 * np.sum(self.W[:, None] * self.loss_w * np.abs(Eh) ** 2))
        Er = self.to_points(Eh)
        E = self.to_time(Er)
        spec = np.zeros(Er.shape, complex)
        par = self.dt / self.nt
        if self.kerr:
            Ph = np.conj(sfft.rfft(self.eps0_chi3 * (E * E * E), axis=1)[:, self.win])
            spec += 1j * self.omega * Ph
            g[0] = par * 2.0 * float(np.sum(self.area[:, None] * self.omega * np.imag(np.conj(Er) * Ph)))
        if self.density or self.extra is not None:
            rho, neutral, w = self.medium(E, Er)
        if self.extra is not None:
            Ph = np.conj(sfft.rfft(np.asarray(self.extra(E, neutral, self.t), float), axis=1)[:, self.win])
            spec += 1j * self.omega * Ph
            g[4] = par * 2.0 * float(np.sum(self.area[:, None] * self.omega * np.imag(np.conj(Er) * Ph)))
        if self.density:
            if self.losses:
                aE = np.abs(E)
                J = np.divide(self.Ip_J * w * neutral, E, out=np.zeros_like(E), where=aE >= _F_LO * E_AU)
                spec -= np.conj(sfft.rfft(J, axis=1)[:, self.win])
                g[1] = self.dt * float(np.sum(self.area * np.sum(J * E, axis=1)))
            if self.plasma:
                Jp = self.drude * np.conj(sfft.rfft(rho * E, axis=1)[:, self.win])
                spec -= Jp
                g[2] = par * 2.0 * float(np.sum(self.area[:, None] * np.real(np.conj(Jp) * Er)))
            g[3] = float(np.sum(self.area * (rho[:, -1] - self.rho0)))
        S = spec * self.pref[None, :]
        if self.hankel:
            S = _real_matmul(self.Mf, S)
        return S * self.inv_kz, g

    # ---- records
    def axis(self, Eh: np.ndarray) -> np.ndarray:
        """Spectral amplitudes on the axis r = 0: f(0) = 2 pi int F(nu) nu dnu = sum_k W_k F_k (the first point
        without the transform)."""
        return np.sum(self.W[:, None] * Eh, axis=0, keepdims=True) if self.hankel else Eh[:1]

    def diagnostics(self, Eh: np.ndarray) -> dict[str, Any]:
        Er = self.to_points(Eh)
        E = self.to_time(Er)
        Ia = 0.5 * EPS0 * C * np.abs(self.analytic(Er)) ** 2
        Ex = self.axis(Eh)
        E0x = self.to_time(Ex)
        Ix = 0.5 * EPS0 * C * np.abs(self.analytic(Ex)[0]) ** 2
        out: dict[str, Any] = {"E": E, "energy": self.flux(Eh), "on_axis_intensity": Ix, "peak_intensity": float(Ix.max()),
                               "I_peak_r": Ia.max(axis=1), "fluence": EPS0 * C * self.dt * np.sum(E**2, axis=1)}
        if self.density:
            rho, _, _ = self.medium(E, Er)
            out.update({"rho_final": rho[:, -1].copy(), "rho_axis": self.medium(E0x, Ex)[0][0].copy(), "rho_max": float(rho.max())})
        else:
            out.update({"rho_final": np.zeros(E.shape[0]), "rho_axis": np.zeros(self.nt), "rho_max": 0.0})
        out["spectrum"] = EPS0 * C * self.dt / self.nt * 2.0 * np.sum(self.W[:, None] * self.flux_w * np.abs(Eh) ** 2, axis=0) / self.dw
        out["axis_amplitude"] = self.dt * Ex[0]
        return out


def _combine(coefficients: Sequence[float], arrays: Sequence[np.ndarray]) -> np.ndarray:
    """sum_j c_j a_j over the nonzero coefficients."""
    out = np.zeros_like(arrays[0])
    for c, a in zip(coefficients, arrays):
        if c != 0.0:
            out += c * a
    return out


def _phases(op: _UPPE, h: float) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray]]:
    """exp(+- i D c h) at the distinct nodes of the pair."""
    P, Pi = {}, {}
    for c in sorted(set(_DP_C[1:])):
        x = op.D * (c * h)
        if not op.real_D:
            x = np.real(x) + 1j * np.minimum(np.imag(x), 300.0)
        P[c] = np.exp(1j * x)
        Pi[c] = np.conj(P[c]) if op.real_D else np.exp(-1j * x)
    return P, Pi


# --------------------------------------------------------------------------------------------------- propagation
def propagate_uppe(E0: Any, t: Any, q: Optional[QDHT], z: Sequence[float], gas: Gas, *, wavelength: float = 800e-9,
                   species: Optional[str] = "Ar", dispersion: Union[str, Callable[[np.ndarray], np.ndarray]] = "sellmeier",
                   kerr: bool = True, ionization: bool = True, electron_density0: float = 0.0,
                   collision_time: Optional[float] = None, diffraction: bool = True,
                   frame_velocity: Optional[float] = None, omega_window: Optional[tuple[float, float]] = None,
                   max_angle: float = np.pi / 3, rtol: float = 1e-7, h_initial: Optional[float] = None,
                   max_steps: int = 100000, record_fields: bool = False, rate_points: int = 8192,
                   density_quadrature: str = "spectral",
                   polarization: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
                   waveguide: Any = None) -> dict[str, Any]:
    """Propagate the real field ``E0`` (V/m) given on the points of ``q`` (axis 0) and the uniform moving-frame time grid
    ``t`` (s, last axis) from z[0] through the output positions ``z`` (m) in the gas ``gas`` (:class:`driver_rzt.Gas`:
    n2, rho_nt, I_p, rate model, plasma and loss switches; ``k2`` only for ``dispersion="gvd"``).  ``q=None`` propagates
    plane waves (``E0`` of shape (N_t,) or (M, N_t), energies per unit area); ``diffraction=False`` keeps k_perp = 0 at
    every radial point.  ``species`` selects the Sellmeier index (``None``: vacuum), ``electron_density0`` a uniform
    pre-formed plasma (m^-3), ``ionization=False`` switches the creation of electrons off, ``collision_time`` (s) the
    Drude collisions, ``omega_window`` the propagated band (rad/s; by default from omega0/4 to below a quarter of the
    sampling rate and half the lowest pole of the index).  The field must vanish at the edges of the time window.  The
    step adapts to the relative error ``rtol``; ``density_quadrature`` is ``"spectral"`` (default) or ``"trapezoid"``.
    ``polarization(E, rho_neutral, t)`` adds a polarization (C/m^2) on (points, time) computed from the real field
    (V/m) and the neutral density (m^-3), e.g. the dipole response of the atoms from response tables; it enters as the
    Kerr term does and its work is booked as ``polarization_work``.  ``waveguide`` (a
    :class:`~ultrafastq.propagation.xuv_optics.Capillary` whose bore radius is that of ``q``) propagates the modes
    EH_1m of a hollow capillary with their complex propagation constants instead of free space.

    Returns, at every output position: ``energy`` (J; J/m^2 summed over the waves for plane waves), ``peak_intensity``
    (peak of (eps0 c/2)|E_a|^2 on the axis r = 0, at the first point without the transform; W/m^2),
    ``on_axis_intensity`` (W/m^2 against tau), ``I_peak_r`` (peak intensity at the points of ``q``), ``fluence``
    (J/m^2 at the points), ``rho_final`` (electron density after the pulse at the points), ``rho_axis`` (on the axis
    against tau), ``rho_max``, ``spectrum`` (dU/d omega, J s/rad, on ``omega``), ``axis_amplitude`` (dt E^(0, omega),
    V s/m), the bookkeeping ``kerr_work``, ``ionization_energy``, ``plasma_work``, ``polarization_work``,
    ``linear_loss`` (J given to the medium since z[0], the last by Im k_z: the walls of a waveguide or an absorbing
    index; U(z[0]) - U(z) is their sum) and ``electrons`` (created since z[0]), and ``fields``
    (E(r, t), with ``record_fields``); and the final field ``E``, its modes ``Ehat``, the frame velocity, the critical
    density ``rho_c`` at the carrier, and the numbers of accepted and rejected steps."""
    t = np.asarray(t, float)
    E_in = np.asarray(E0, float)
    plane_shape = E_in.ndim == 1
    if plane_shape:
        E_in = E_in[None, :]
    if q is not None and E_in.shape[0] != q.n:
        raise ValueError("E0 must have one row per point of the transform")
    if E_in.shape[1] != t.size:
        raise ValueError("E0 and t disagree in length")
    op = _UPPE(t, q, E_in.shape[0], gas, wavelength=wavelength, species=species, dispersion=dispersion, kerr=kerr,
               ionization=ionization, electron_density0=electron_density0, collision_time=collision_time,
               diffraction=diffraction, frame_velocity=frame_velocity, omega_window=omega_window, max_angle=max_angle,
               rate_points=rate_points, density_quadrature=density_quadrature, polarization=polarization,
               waveguide=waveguide)
    zz = np.asarray(z, float)
    if zz.ndim != 1 or zz.size < 2 or np.any(np.diff(zz) <= 0):
        raise ValueError("z must hold at least two increasing positions")
    keys = ("energy", "peak_intensity", "on_axis_intensity", "I_peak_r", "fluence", "rho_final", "rho_axis", "rho_max",
            "spectrum", "axis_amplitude")
    books = ("kerr_work", "ionization_energy", "plasma_work", "electrons", "polarization_work", "linear_loss")
    rec: dict[str, list[Any]] = {k: [] for k in keys + books + ("fields",)}
    acc = np.zeros(6)

    def record(Eh: np.ndarray) -> None:
        d = op.diagnostics(Eh)
        for k in keys:
            rec[k].append(d[k])
        for i, k in enumerate(books):
            rec[k].append(float(acc[i]))
        if record_fields:
            rec["fields"].append(d["E"])

    Eh = op.project(E_in)
    record(Eh)
    n_acc = n_rej = 0
    if not op.nonlinear:
        Eh0 = Eh
        U0 = op.flux(Eh0)
        for zo in zz[1:]:
            Eh = Eh0 * np.exp(1j * op.D * (zo - zz[0]))
            acc[5] = U0 - op.flux(Eh)                             # exact: the only change of the energy
            record(Eh)
    else:
        N1, g1 = op.source(Eh)
        nrm = math.sqrt(op.norm2(Eh))
        rate = math.sqrt(op.norm2(N1)) / nrm if nrm > 0 else 0.0
        h = float(h_initial) if h_initial is not None else min(zz[1] - zz[0], 0.02 / rate if rate > 0 else np.inf)
        zc = float(zz[0])
        cache: tuple[float, Any] = (-1.0, None)
        for zo in zz[1:]:
            while zc < zo:
                rest = float(zo - zc)
                land = h >= 0.99 * rest                           # no sliver of a step before an output position
                hh = rest if land else h
                if hh <= 1e-13 * max(abs(zo), abs(zz[-1] - zz[0])):
                    raise RuntimeError("step size underflow in propagate_uppe")
                if cache[0] != hh:
                    cache = (hh, _phases(op, hh))
                P, Pi = cache[1]
                ks = [N1]                                         # derivatives of the interaction-picture state
                gs = [g1]
                Ai, Ni = Eh, N1
                for i in range(1, 7):                             # the seventh stage is the fifth-order solution at z + h (FSAL)
                    Ai = Eh + hh * _combine(_DP_A[i], ks)
                    ci = _DP_C[i]
                    Ni, gi = op.source(P[ci] * Ai)
                    ks.append(Pi[ci] * Ni)
                    gs.append(gi)
                A5, N7 = Ai, Ni
                err_v = hh * _combine(_DP_E, ks)
                n5 = math.sqrt(op.norm2(A5))
                err = math.sqrt(op.norm2(err_v)) / n5 if n5 > 0 else 0.0
                fac = 5.0 if err == 0.0 else min(5.0, max(0.2, 0.9 * (float(rtol) / err) ** 0.2))
                if err <= rtol:
                    acc = acc + hh * _combine(_DP_B, gs)
                    Eh = P[1.0] * A5
                    N1, g1 = N7, gs[6]
                    zc = float(zo) if land else zc + hh
                    h = max(h, hh * fac) if land else hh * fac
                    n_acc += 1
                else:
                    h = hh * fac
                    n_rej += 1
                if n_acc + n_rej > int(max_steps):
                    raise RuntimeError("propagate_uppe: too many steps (raise max_steps or rtol)")
            record(Eh)
    out: dict[str, Any] = {k: np.array(v) for k, v in rec.items() if k != "fields"}
    if record_fields:
        out["fields"] = np.array(rec["fields"])
    E_fin = op.to_time(op.to_points(Eh))
    out.update({"z": zz, "t": t, "r": op.r, "omega": op.omega, "E": E_fin[0] if plane_shape else E_fin, "Ehat": Eh,
                "frame_velocity": op.v, "k1": op.k1, "omega0": op.omega0, "rho_c": EPS0 * ME * op.omega0**2 / QE**2,
                "steps": n_acc, "rejected": n_rej, "mask": op.mask})
    return out
