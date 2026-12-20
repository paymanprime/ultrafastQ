# SPDX-License-Identifier: MIT
"""XUV optical constants from the Henke tables, and the modes of a hollow capillary, for the UPPE.

**The XUV index.**  The atomic scattering factors f1 + i f2 of Henke, Gullikson and Davis (At. Data Nucl. Data Tables 54,
181 (1993); the tables of the Center for X-Ray Optics, Lawrence Berkeley Laboratory, 10-30000 eV, f1 from 29.3 eV, as
distributed with the public-domain package ``periodictable`` 2.1.0; ``data/henke``, with the tables' ``read.me``) give
the index of a medium of N atoms per m^3

    n(omega) = 1 - delta + i beta,   delta = N r_e lambda^2 f1 / (2 pi),   beta = N r_e lambda^2 f2 / (2 pi),

with r_e the classical electron radius and lambda the vacuum wavelength, and the photoabsorption cross-section
sigma = 2 r_e lambda f2 per atom.  The sign of beta is that of waves exp(i (k z - omega t)), the convention of
:mod:`~ultrafastq.propagation.uppe`, so that Im k > 0 absorbs and the intensity falls as exp(-N sigma z); the tables'
own form 1 - N r_e lambda^2 (f1 + i f2) / (2 pi) belongs to waves exp(i (omega t - k z)).  f2 is interpolated
log-log, f1 linearly in log E (the tables put points 0.1 eV on both sides of every sharp edge); the index needs f1 and is
defined from 29.3 eV, the cross-section from 10 eV.  A molecule or a mixture is a sum over its atoms (``"N2"``,
``"CO2"``, ``{"Ar": 0.9, "N": 0.2}``), the tables' independent-atom model, good away from the absorption edges; the
mass densities of the two usual filter metals are in :data:`FILTER_DENSITIES`.

The XUV term enters phase matching through the neutral mismatch q k(omega0) - k(q omega0) = q (omega0 / c)
(n(omega0) - n(q omega0)): :func:`neutral_index_difference` adds delta(q omega0) to the infrared n - 1, which
:func:`~ultrafastq.propagation.phasematching.delta_k_budget` takes with ``xuv_index="henke"`` (the default ``"none"``
keeps n(q omega0) = 1).  For argon at H21 of 800 nm (32.5 eV) delta is 63 % of the
Sellmeier infrared n - 1 at the same density and 59 % of the tabulated n - 1 (at 273 K against the density at 290 K)
that :func:`~ultrafastq.propagation.phasematching.critical_ionization` takes, which rises from 3.8 to 5.8 %.  :func:`broadband_wavenumber` joins the Sellmeier index of the UPPE (below half its lowest pole) and the Henke index
(from 29.3 eV) for a band that holds the driver and its harmonics; in the gap between them the medium is taken as vacuum
(``gap="vacuum"``; the resonances there have no tabulated index).

**Capillary modes.**  In a hollow dielectric capillary of bore radius a (Marcatili and Schmeltzer, Bell Syst. Tech. J.
43, 1783 (1964)) the hybrid modes EH_1m have the profiles J0(u_m r / a), u_m the m-th zero of J0, which are the basis of
the quasi-discrete Hankel transform of radius a (:class:`~ultrafastq.propagation.hankel.QDHT`: k_perp = u_m / a), and the
propagation constants

    gamma_1m = k [1 - (1/2) (u_m / (k a))^2 (1 - 2 i nu_1 / (k a))],   nu_1 = (nu^2 + 1) / (2 sqrt(nu^2 - 1)),

with k the wavenumber of the gas in the bore and nu = n_wall / n_gas.  :class:`Capillary` keeps the ideal-guide real part
sqrt(k^2 - k_perp^2) (the free-space k_z of the UPPE, equal to Marcatili and Schmeltzer's to their order) and adds their
loss Im gamma = k_perp^2 nu_1 / (k^2 a): the field of EH_11 decays as exp(-alpha_11 z) with
alpha_11 = (u_1 / 2 pi)^2 lambda^2 (nu^2 + 1) / (2 a^3 sqrt(nu^2 - 1)) (0.071 / m for a = 125 um at 800 nm in fused
silica).  The wall is fused silica by default (the Sellmeier index of Malitson, J. Opt. Soc. Am. 55, 1205 (1965)), or any
index.  ``propagate_uppe(..., waveguide=Capillary(a))`` propagates in the capillary with the QDHT of radius a: every
mode with its own complex k_z(omega), the nonlinear terms in (r, tau) as in free space.  A Gaussian beam of waist
w0 = 0.6435 a couples 98.1 % of its power into EH_11 (Abrams, IEEE J. Quantum Electron. 8, 838 (1972); :meth:`Capillary.coupling`).

Checks (``tests/test_xuv_capillary.py``): f1 recomputed from f2 by the Kramers-Kronig relation
f1(E) = Z* - (2/pi) P int e f2(e) / (e^2 - E^2) de with the tables' relativistic Z* = Z - (Z / 82.5)^2.37 (helium, neon,
nitrogen and argon at 60-1000 eV, to 0.02); the transmission of an XUV pulse through argon in the UPPE equal to
exp(-N sigma L) frequency by frequency; the energy of EH_11 in an empty capillary equal to exp(-2 alpha_11 z) and its
group delay to the closed form; the coupling of the Gaussian of waist 0.6435 a.
"""
from __future__ import annotations

import functools
import math
import os
import re
from typing import Any, Callable, Mapping, Optional, Union

import numpy as np

__all__ = ["R_E", "HC_EV_M", "HENKE_DIR", "HENKE_ELEMENTS", "FILTER_DENSITIES", "henke_table", "scattering_factors",
           "composition", "kramers_kronig_f1", "xuv_index", "xuv_wavenumber", "henke_cross_section", "henke_transmission",
           "number_density", "neutral_index_difference", "broadband_wavenumber", "fused_silica_index", "Capillary",
           "capillary_zeros"]

R_E = 2.8179403262e-15                  # classical electron radius (m; CODATA 2018)
HC_EV_M = 1.239841984e-6                # h c (eV m)
_C = 2.99792458e8
_NA = 6.02214076e23

HENKE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "henke")
#: Elements with a shipped table (file ``<symbol lower>.nff``)
HENKE_ELEMENTS = ("H", "He", "C", "N", "O", "Ne", "Al", "Ar", "Kr", "Zr", "Xe")
_Z = {"H": 1, "He": 2, "C": 6, "N": 7, "O": 8, "Ne": 10, "Al": 13, "Ar": 18, "Kr": 36, "Zr": 40, "Xe": 54}
#: Mass density (g/cm^3) and molar mass (g/mol) of the filter metals (CRC Handbook values)
FILTER_DENSITIES: dict[str, tuple[float, float]] = {"Al": (2.699, 26.9815), "Zr": (6.506, 91.224)}


@functools.lru_cache(maxsize=None)
def henke_table(element: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Henke table of ``element``: photon energies (eV), f1 (NaN where the table has -9999, below 29.3 eV) and f2."""
    el = str(element).strip()
    el = el[:1].upper() + el[1:].lower()
    if el not in _Z:
        raise KeyError(f"no Henke table for {element!r}; shipped: {', '.join(HENKE_ELEMENTS)}")
    a = np.loadtxt(os.path.join(HENKE_DIR, el.lower() + ".nff"), skiprows=1)
    E, f1, f2 = a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy()
    f1[f1 < -9000] = np.nan
    for arr in (E, f1, f2):
        arr.setflags(write=False)
    return E, f1, f2


def composition(medium: Union[str, Mapping[str, float]]) -> dict[str, float]:
    """Atoms per formula unit: an element (``"Ar"``), a formula (``"N2"``, ``"CO2"``, ``"H2O"``) or a mapping."""
    if isinstance(medium, Mapping):
        return {str(k): float(v) for k, v in medium.items()}
    s = str(medium).strip()
    parts = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", s)
    if not parts or "".join(a + b for a, b in parts) != s:
        raise ValueError(f"cannot read the formula {medium!r}")
    out: dict[str, float] = {}
    for el, n in parts:
        out[el] = out.get(el, 0.0) + (float(n) if n else 1.0)
    return out


def scattering_factors(medium: Union[str, Mapping[str, float]], photon_ev: Any) -> tuple[np.ndarray, np.ndarray]:
    """f1 and f2 of ``medium`` (summed over its atoms) at the photon energies ``photon_ev`` (eV); f1 is NaN below
    29.3 eV and both raise outside 10-30000 eV."""
    E = np.asarray(photon_ev, float)
    if np.any(E < 10.0) or np.any(E > 30000.0):
        raise ValueError("the Henke tables span 10-30000 eV")
    lx = np.log(E)
    f1 = np.zeros_like(E)
    f2 = np.zeros_like(E)
    for el, n in composition(medium).items():
        Et, t1, t2 = henke_table(el)
        lt = np.log(Et)
        ok = np.isfinite(t1)
        a1 = np.interp(lx, lt[ok], t1[ok], left=np.nan)
        f1 = f1 + n * a1
        f2 = f2 + n * np.exp(np.interp(lx, lt, np.log(t2)))
    return f1, f2


def kramers_kronig_f1(element: str, photon_ev: Any, *, n_grid: int = 200001) -> np.ndarray:
    """f1 recomputed from the tabulated f2 of ``element`` by the Kramers-Kronig relation
    f1(E) = Z* - (2/pi) P int e f2(e) / (e^2 - E^2) de, Z* = Z - (Z / 82.5)^2.37 (the tables' relativistic charge): f2
    log-log on a fine grid from 10 eV, continued as E^-2.5 from 30 keV to 3 MeV, the pole subtracted (a check of the
    tables and of their reading; the K edges above 30 keV of Kr and Xe are missing from the continuation)."""
    el = str(element).strip()
    el = el[:1].upper() + el[1:].lower()
    Z = _Z[el]
    E, _, f2 = henke_table(el)
    zs = Z - (Z / 82.5) ** 2.37
    x = np.linspace(math.log(E[0]), math.log(3e6), int(n_grid))
    eps = np.exp(x)
    lf2 = np.interp(x, np.log(E), np.log(f2))
    hi = eps > E[-1]
    lf2[hi] = math.log(f2[-1]) - 2.5 * (x[hi] - math.log(E[-1]))
    g = eps * np.exp(lf2)
    out = []
    for Et in np.atleast_1d(np.asarray(photon_ev, float)):
        ge = math.exp(float(np.interp(math.log(Et), x, np.log(g))))
        d = eps - Et
        safe = np.where(np.abs(d) > 1e-12, d, 1.0)
        integrand = np.where(np.abs(d) > 1e-12, (g - ge) / safe, 0.0)
        pv1 = np.trapezoid(integrand * eps, x) + ge * math.log((eps[-1] - Et) / (Et - eps[0]))
        pv2 = np.trapezoid(g / (eps + Et) * eps, x)
        out.append(zs - 2 / math.pi * (pv1 - pv2) / (2 * Et))
    return np.array(out)


def _energy(omega: Any) -> np.ndarray:
    """Photon energy (eV) of the angular frequencies ``omega`` (rad/s)."""
    return HC_EV_M * np.asarray(omega, float) / (2 * np.pi * _C)


def xuv_index(omega: Any, medium: Union[str, Mapping[str, float]], density: float) -> np.ndarray:
    """n(omega) = 1 - delta + i beta of ``density`` formula units per m^3 of ``medium`` (module docstring; omega in
    rad/s, 29.3-30000 eV)."""
    w = np.asarray(omega, float)
    E = _energy(w)
    f1, f2 = scattering_factors(medium, E)
    if np.any(~np.isfinite(f1)):
        raise ValueError("f1 is tabulated from 29.3 eV; the XUV index is not defined below")
    lam = 2 * np.pi * _C / w
    pref = float(density) * R_E * lam**2 / (2 * np.pi)
    return 1.0 - pref * f1 + 1j * pref * f2


def xuv_wavenumber(omega: Any, medium: Union[str, Mapping[str, float]], density: float) -> np.ndarray:
    """k(omega) = n(omega) omega / c (1/m; complex, Im k > 0 absorbs): the ``dispersion`` callable of
    :func:`~ultrafastq.propagation.uppe.propagate_uppe` for a band inside 29.3-30000 eV."""
    w = np.asarray(omega, float)
    return xuv_index(w, medium, density) * w / _C


def henke_cross_section(medium: Union[str, Mapping[str, float]], photon_ev: Any) -> np.ndarray:
    """Photoabsorption cross-section sigma = 2 r_e lambda f2 (m^2 per formula unit; 10-30000 eV)."""
    E = np.asarray(photon_ev, float)
    _, f2 = scattering_factors(medium, E)
    return 2 * R_E * (HC_EV_M / E) * f2


def henke_transmission(medium: Union[str, Mapping[str, float]], density: float, length: float, photon_ev: Any) -> np.ndarray:
    """Intensity transmission exp(-N sigma L) of ``length`` (m) of the medium at ``density`` (m^-3)."""
    return np.exp(-float(density) * henke_cross_section(medium, photon_ev) * float(length))


def number_density(mass_density: float, molar_mass: float) -> float:
    """Formula units per m^3 of a solid of ``mass_density`` (g/cm^3) and ``molar_mass`` (g/mol)."""
    return float(mass_density) * 1e6 / float(molar_mass) * _NA


def neutral_index_difference(q: int, gas: str, density: float, wavelength: float = 800e-9, *,
                             infrared: Optional[float] = None) -> dict[str, float]:
    """n(omega0) - n(q omega0) of the neutral gas: the infrared n - 1 (``infrared``, or the Sellmeier value of
    :func:`~ultrafastq.propagation.uppe.gas_index` at ``density``) plus delta(q omega0) from the Henke f1 (requires
    q hbar omega0 >= 29.3 eV).  Returns the two terms and their sum."""
    w0 = 2 * np.pi * _C / float(wavelength)
    if infrared is None:
        from .uppe import gas_index
        ir = float(gas_index(w0, gas, density)) - 1.0
    else:
        ir = float(infrared)
    n_q = xuv_index(int(q) * w0, gas, density)
    delta = float(1.0 - np.real(n_q))
    return {"infrared": ir, "xuv": delta, "total": ir + delta, "photon_ev": float(_energy(int(q) * w0))}


def broadband_wavenumber(species: str, density: float, *, gap: str = "vacuum") -> Callable[[np.ndarray], np.ndarray]:
    """A k(omega) for the UPPE over the driver and its harmonics: the Sellmeier index below half its lowest pole, the
    Henke index from 29.3 eV, and in between the vacuum (``gap="vacuum"``, the only treatment offered: the resonances
    there have no tabulated index)."""
    if gap != "vacuum":
        raise ValueError("gap must be 'vacuum'")
    from .uppe import _oscillators, gas_wavenumber
    pole = float(_oscillators(species)[1].min())
    w_xuv = 2 * np.pi * _C * 29.3 / HC_EV_M

    def k(omega: np.ndarray) -> np.ndarray:
        w = np.asarray(omega, float)
        out = (w / _C).astype(complex)
        lo = w < 0.5 * pole
        hi = w >= w_xuv
        if np.any(lo):
            out[lo] = gas_wavenumber(w[lo], species, density)
        if np.any(hi):
            out[hi] = xuv_wavenumber(w[hi], species, density)
        return out
    return k


# ----------------------------------------------------------------------------------------------------- capillaries
#: Sellmeier coefficients (B_i, lambda_i in um) of fused silica (Malitson 1965; 0.21-3.71 um)
MALITSON_SILICA = ((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161))


def fused_silica_index(omega: Any) -> np.ndarray:
    """The index of fused silica, n^2 - 1 = sum_i B_i lambda^2 / (lambda^2 - lambda_i^2) (Malitson 1965; lambda in
    um from omega in rad/s)."""
    lam = 2 * np.pi * _C / np.asarray(omega, float) * 1e6
    n2 = 1.0 + sum(b * lam**2 / (lam**2 - c**2) for b, c in MALITSON_SILICA)
    return np.sqrt(n2)


def capillary_zeros(n: int) -> np.ndarray:
    """The first ``n`` zeros u_m of J0 (the EH_1m mode constants)."""
    from scipy.special import jn_zeros
    return np.asarray(jn_zeros(0, int(n)), float)


class Capillary:
    """A hollow capillary of bore ``radius`` (m) with the wall index ``wall`` (``"fused_silica"``, a number, or a callable
    n(omega)); the modes EH_1m of the module docstring."""

    def __init__(self, radius: float, wall: Union[str, float, Callable[[np.ndarray], np.ndarray]] = "fused_silica"):
        self.radius = float(radius)
        if self.radius <= 0:
            raise ValueError("the bore radius must be positive")
        self.wall = wall

    def wall_index(self, omega: Any) -> np.ndarray:
        w = np.asarray(omega, float)
        if isinstance(self.wall, str):
            if self.wall != "fused_silica":
                raise ValueError("wall must be 'fused_silica', a number or a callable n(omega)")
            return fused_silica_index(w)
        if callable(self.wall):
            return np.asarray(self.wall(w), float)
        return np.full_like(w, float(self.wall))

    def nu1(self, omega: Any, core_index: Any = 1.0) -> np.ndarray:
        """nu_1 = (nu^2 + 1) / (2 sqrt(nu^2 - 1)) with nu = n_wall / n_core."""
        nu = self.wall_index(omega) / np.real(np.asarray(core_index))
        if np.any(nu <= 1.0):
            raise ValueError("the wall index must exceed the core index")
        return (nu**2 + 1) / (2 * np.sqrt(nu**2 - 1))

    def kz(self, omega: Any, k_core: Any, k_perp: Any) -> np.ndarray:
        """Propagation constants on (modes, frequencies): sqrt(k^2 - k_perp^2) + i k_perp^2 nu_1 / (k^2 a) for the
        core wavenumbers ``k_core`` (frequencies) and the transverse wavenumbers ``k_perp`` = u_m / a (modes)."""
        w = np.asarray(omega, float)
        k = np.asarray(k_core, complex)
        kp = np.asarray(k_perp, float)[:, None]
        n_core = np.real(k) * _C / w
        loss = kp**2 * self.nu1(w, n_core)[None, :] / (np.real(k)[None, :] ** 2 * self.radius)
        return np.sqrt(k[None, :] ** 2 - kp**2) + 1j * loss

    def attenuation(self, omega: Any, mode: int = 1, k_core: Optional[Any] = None) -> np.ndarray:
        """The field attenuation constant Im gamma_1m (1/m) of mode EH_1m (vacuum core by default)."""
        w = np.asarray(omega, float)
        k = w / _C if k_core is None else np.real(np.asarray(k_core))
        u = capillary_zeros(int(mode))[-1]
        return (u / self.radius) ** 2 * self.nu1(w, k * _C / w) / (k**2 * self.radius)

    def profile(self, r: Any, mode: int = 1) -> np.ndarray:
        """J0(u_m r / a) inside the bore, 0 outside."""
        from scipy.special import j0
        rr = np.asarray(r, float)
        u = capillary_zeros(int(mode))[-1]
        return np.where(rr <= self.radius, j0(u * rr / self.radius), 0.0)

    def coupling(self, w0: float, mode: int = 1) -> float:
        """The power fraction of a Gaussian exp(-r^2 / w0^2) at the entrance coupled into EH_1m (the overlap over the
        bore, normalized by the Gaussian's whole power)."""
        from scipy.integrate import quad
        a = self.radius

        def f(r: float) -> float:
            return float(math.exp(-r * r / w0**2) * self.profile(r, mode) * r)
        num = quad(f, 0.0, a, limit=200)[0] ** 2
        den_g = w0**2 / 4.0
        den_m = quad(lambda r: float(self.profile(r, mode)) ** 2 * r, 0.0, a, limit=200)[0]
        return float(num / (den_g * den_m))
