# SPDX-License-Identifier: MIT
"""Sellmeier and Tauc-Lorentz dielectric functions and their Lorentz poles.

The Maxwell solver of :mod:`ultrafastq.solids.maxwell_thick` needs the linear response of a crystal as a sum of Lorentz
poles, each advanced by an auxiliary differential equation.  This module gives the dielectric functions and the poles.

**Lorentz poles.**  A set of poles with background eps_inf is

    eps(omega) = eps_inf + sum_j Delta_j omega_j^2 / (omega_j^2 - omega^2 - i gamma_j omega),

the response of P_j'' + gamma_j P_j' + omega_j^2 P_j = (Delta_j omega_j^2 / 4 pi) E with D = eps_inf E + 4 pi sum_j P_j
(Gaussian atomic units, time dependence e^{-i omega t}, Im eps >= 0 for an absorbing medium).

**Sellmeier.**  n^2(lambda) = A + sum_j B_j lambda^2 / (lambda^2 - C_j), lambda in micrometres and C_j in um^2.  With
lambda = 2 pi c / omega every term is exactly an undamped pole:

    B lambda^2 / (lambda^2 - C) = B omega_0^2 / (omega_0^2 - omega^2),    omega_0 = 2 pi c / sqrt(C),

so Delta = B, gamma = 0 and eps_inf = A (:meth:`Sellmeier.poles`).  The form A + sum_j B_j / (lambda^2 - C_j) maps
exactly onto it through B / (lambda^2 - C) = (B / C) [lambda^2 / (lambda^2 - C) - 1]
(:meth:`Sellmeier.from_inverse_form`).  Both mappings are identities (checked to round-off).

**Tauc-Lorentz** (Jellison and Modine, Appl. Phys. Lett. 69, 371 (1996); erratum Appl. Phys. Lett. 69, 2137 (1996)),
photon energy E in eV:

    eps_2(E) = A E_0 C (E - E_g)^2 / [((E^2 - E_0^2)^2 + C^2 E^2) E]   for E > E_g,  0 below,

and eps_1 = eps_1(inf) + (2/pi) P int_{E_g}^inf xi eps_2(xi) / (xi^2 - E^2) d xi, which the paper (with its erratum)
gives in closed form (:meth:`TaucLorentz.epsilon1`); :meth:`TaucLorentz.epsilon1_kramers_kronig` evaluates the
principal value numerically, the check of the closed form.  A Tauc-Lorentz medium has no finite set of poles; it enters
the Maxwell solver through damped poles fitted over a stated window (:func:`fit_lorentz_poles`, which reports the
largest deviation of the fit over the window).  Lorentz tails put absorption below the gap, which the Tauc onset
(E - E_g)^2 does not have: over a window that straddles the gap a few poles leave errors of several per cent (for
E_g = 1.3 eV, E_0 = 3.5 eV, C = 2.5 eV over 0.4-3 eV: 7.6 % of |eps| with two poles, 6.0 % with three), below the
gap 3e-4 with two.

**Nonlinear coefficients.**  The instantaneous polarization of the solver is P_NL = chi2 E^2 + chi3 E^3 in Gaussian
atomic units.  In SI, P = eps_0 chi^(2) E^2 with chi^(2) = 2 d for the coefficient d of second-harmonic generation
(fields written E(t) = E(omega) e^{-i omega t} + c.c.), so chi2 = 2 d E_au / (4 pi) and chi3 = chi^(3) E_au^2 / (4 pi)
with E_au = 5.14220675e11 V/m (:func:`chi2_from_d`, :func:`chi3_from_si`).

**Published parameter sets** (the coefficients as tabulated by the refractiveindex.info database, which cites the
papers; database files ``LiNbO3/nk/Zelmon-e.yml``, ``Zelmon-o.yml``, ``GaSe/nk/Kato-o.yml``, ``Kato-e.yml``):

* :data:`LINBO3_E_ZELMON`, :data:`LINBO3_O_ZELMON`: congruent LiNbO3 at 21 C, extraordinary and ordinary rays,
  n^2 - 1 = sum_j B_j lambda^2 / (lambda^2 - C_j), B = (2.9804, 0.5981, 8.9543), C = (0.02047, 0.0666, 416.08) um^2 (e)
  and B = (2.6734, 1.2290, 12.614), C = (0.01764, 0.05914, 474.60) um^2 (o), valid 0.4-5.0 um; Zelmon, Small and
  Jundt, J. Opt. Soc. Am. B 14, 3319 (1997).  Two ultraviolet poles (0.143 and 0.258 um for e) and one infrared pole
  (20.4 um) of the fit.
* :data:`GASE_O_KATO`, :data:`GASE_E_KATO`: GaSe at 20 C, n^2 = A + B_1 / (lambda^2 - C_1) + B_2 / (lambda^2 - C_2),
  A = 10.6409, B = (0.3788, 7090.7), C = (0.1232, 2216.3) (o) and A = 8.2477, B = (0.2881, 4927.5),
  C = (0.1669, 1990.1) (e); Kato, Tanno and Umemura, Appl. Opt. 52, 2325 (2013).  The database lists 0.8-1620 um; the
  second pole (47.1 um for o, 44.6 um for e) is undamped, so the reststrahlen band around it is not described.
* :data:`LINBO3_D_SHOJI`: d33 and d31 of congruent LiNbO3 from second-harmonic generation, d33 = 19.5, 25.2 and
  25.7 pm/V at 1.313, 1.064 and 0.852 um, d31 = 3.2, 4.6 and 4.8 pm/V; Shoji, Kondo, Kitamoto, Shirane and Ito,
  J. Opt. Soc. Am. B 14, 2268 (1997), Table 6.  An instantaneous chi2 takes one of them (the value at the driver).

**Not included.**  The Tauc-Lorentz parameters of amorphous silicon in Table I of Jellison and Modine (1996) could not be
verified from an accessible copy of the paper, so no a-Si set is shipped; :class:`TaucLorentz` takes the parameters as
inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from ..units import AU_ENERGY_EV, AU_FIELD_V_PER_M, AU_LENGTH_M
from .maxwell_film import C_AU

__all__ = ["BOHR_PER_MICRON", "omega_from_wavelength", "wavelength_from_omega", "LorentzPoles", "sellmeier_pole", "Sellmeier",
           "TaucLorentz", "fit_lorentz_poles", "chi2_from_d", "chi3_from_si", "LINBO3_E_ZELMON", "LINBO3_O_ZELMON",
           "GASE_O_KATO", "GASE_E_KATO", "LINBO3_D_SHOJI", "published_sellmeier"]

#: bohr per micrometre
BOHR_PER_MICRON = 1e-6 / AU_LENGTH_M


def omega_from_wavelength(wavelength_um: Any) -> np.ndarray:
    """The angular frequency (a.u.) of a vacuum wavelength in micrometres, omega = 2 pi c / lambda."""
    return 2 * np.pi * C_AU / (np.asarray(wavelength_um, float) * BOHR_PER_MICRON)


def wavelength_from_omega(omega: Any) -> np.ndarray:
    """The vacuum wavelength (micrometres) of an angular frequency (a.u.)."""
    return 2 * np.pi * C_AU / (np.asarray(omega, float) * BOHR_PER_MICRON)


# ------------------------------------------------------------------------------------------------------ Lorentz poles
@dataclass(frozen=True)
class LorentzPoles:
    """eps(omega) = eps_inf + sum_j strength_j omega0_j^2 / (omega0_j^2 - omega^2 - i gamma_j omega) (module docstring);
    frequencies in a.u., strengths dimensionless."""
    eps_inf: float
    omega0: tuple[float, ...]
    strength: tuple[float, ...]
    gamma: tuple[float, ...] = ()
    name: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        g = self.gamma if len(self.gamma) else (0.0,) * len(self.omega0)
        object.__setattr__(self, "omega0", tuple(float(x) for x in self.omega0))
        object.__setattr__(self, "strength", tuple(float(x) for x in self.strength))
        object.__setattr__(self, "gamma", tuple(float(x) for x in g))
        if not len(self.omega0) == len(self.strength) == len(self.gamma):
            raise ValueError("omega0, strength and gamma need one entry per pole")
        if any(w <= 0 for w in self.omega0):
            raise ValueError("pole frequencies must be positive")

    @property
    def n_poles(self) -> int:
        return len(self.omega0)

    @property
    def plasma_frequency(self) -> np.ndarray:
        """omega_p,j = sqrt(strength_j) omega0_j (a.u.): the ``plasma_frequency`` of maxwell_film.LorentzMedium."""
        return np.asarray(np.sqrt(np.asarray(self.strength)) * np.asarray(self.omega0))

    def epsilon(self, omega: Any) -> np.ndarray:
        """The complex dielectric function at the angular frequencies ``omega`` (a.u.)."""
        w = np.asarray(omega, float)[..., None]
        w0, s, g = (np.asarray(x) for x in (self.omega0, self.strength, self.gamma))
        return self.eps_inf + np.sum(s * w0**2 / (w0**2 - w**2 - 1j * g * w), axis=-1)

    def refractive_index(self, omega: Any) -> np.ndarray:
        """sqrt(eps) with Im n >= 0."""
        n = np.sqrt(np.asarray(self.epsilon(omega), complex))
        return np.where(n.imag < 0, -n, n)


def sellmeier_pole(B: float, C_um2: float) -> tuple[float, float]:
    """The exact Lorentz pole of the Sellmeier term B lambda^2 / (lambda^2 - C): (omega_0, strength) =
    (2 pi c / sqrt(C), B), omega_0 in a.u. for C in um^2."""
    if C_um2 <= 0:
        raise ValueError("C must be positive (a resonance at lambda_0 = sqrt(C))")
    return float(2 * np.pi * C_AU / (math.sqrt(C_um2) * BOHR_PER_MICRON)), float(B)


# ---------------------------------------------------------------------------------------------------------- Sellmeier
@dataclass(frozen=True)
class Sellmeier:
    """n^2(lambda) = A + sum_j B_j lambda^2 / (lambda^2 - C_j) (lambda in um, C_j in um^2), with its source."""
    A: float
    B: tuple[float, ...]
    C: tuple[float, ...]
    name: str = ""
    reference: str = ""
    wavelength_range_um: tuple[float, float] = (0.0, math.inf)
    temperature_K: Optional[float] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.B) != len(self.C):
            raise ValueError("one C per B")

    @classmethod
    def from_inverse_form(cls, A: float, B: Sequence[float], C: Sequence[float], **kw: Any) -> "Sellmeier":
        """n^2 = A + sum_j B_j / (lambda^2 - C_j) rewritten exactly as A - sum_j B_j / C_j + sum_j (B_j / C_j)
        lambda^2 / (lambda^2 - C_j)."""
        Bs = tuple(float(b) / float(c) for b, c in zip(B, C))
        meta = dict(kw.pop("meta", {}))
        meta["inverse_form"] = {"A": float(A), "B": tuple(float(b) for b in B), "C": tuple(float(c) for c in C)}
        return cls(float(A) - sum(Bs), Bs, tuple(float(c) for c in C), meta=meta, **kw)

    def n_squared(self, wavelength_um: Any) -> np.ndarray:
        """n^2 at the vacuum wavelengths (um), from the formula."""
        lam2 = np.asarray(wavelength_um, float)[..., None] ** 2
        return self.A + np.sum(np.asarray(self.B) * lam2 / (lam2 - np.asarray(self.C)), axis=-1)

    def index(self, wavelength_um: Any) -> np.ndarray:
        """n at the vacuum wavelengths (um) (real in the transparent range)."""
        return np.sqrt(self.n_squared(wavelength_um))

    def poles(self) -> LorentzPoles:
        """The exact undamped Lorentz poles of the formula (module docstring)."""
        w0, s = zip(*(sellmeier_pole(b, c) for b, c in zip(self.B, self.C))) if self.B else ((), ())
        return LorentzPoles(float(self.A), tuple(w0), tuple(s), (0.0,) * len(self.B), name=self.name,
                            meta={"reference": self.reference, "wavelength_range_um": self.wavelength_range_um})

    def epsilon(self, omega: Any) -> np.ndarray:
        """n^2 at the angular frequencies ``omega`` (a.u.), through the poles."""
        return self.poles().epsilon(omega)


# ------------------------------------------------------------------------------------------------------ Tauc-Lorentz
@dataclass(frozen=True)
class TaucLorentz:
    """The Tauc-Lorentz dielectric function (module docstring): ``A``, ``E0``, ``C``, ``Eg`` in eV, ``eps_inf`` the
    constant eps_1(inf)."""
    A: float
    E0: float
    C: float
    Eg: float
    eps_inf: float
    name: str = ""
    reference: str = ""

    def __post_init__(self) -> None:
        if not (self.C < 2 * self.E0 and self.Eg > 0 and self.C > 0):
            raise ValueError("Tauc-Lorentz needs 0 < C < 2 E0 and Eg > 0")

    def epsilon2(self, E_eV: Any) -> np.ndarray:
        """eps_2 at the photon energies ``E_eV`` (zero at and below the gap)."""
        E = np.asarray(E_eV, float)
        above = E > self.Eg
        Es = np.where(above, E, 2 * self.Eg + 1.0)
        val = self.A * self.E0 * self.C * (Es - self.Eg) ** 2 / (((Es**2 - self.E0**2) ** 2 + self.C**2 * Es**2) * Es)
        return np.where(above, val, 0.0)

    def epsilon1(self, E_eV: Any) -> np.ndarray:
        """eps_1 in the closed form of Jellison and Modine (1996) with the erratum (E > 0, E != Eg)."""
        E = np.asarray(E_eV, float)
        A, E0, C, Eg = self.A, self.E0, self.C, self.Eg
        al = math.sqrt(4 * E0**2 - C**2)
        ga2 = E0**2 - C**2 / 2
        z4 = (E**2 - ga2) ** 2 + al**2 * C**2 / 4
        aln = (Eg**2 - E0**2) * E**2 + Eg**2 * C**2 - E0**2 * (E0**2 + 3 * Eg**2)
        aat = (E**2 - E0**2) * (E0**2 + Eg**2) + Eg**2 * C**2
        t1 = A * C * aln / (2 * np.pi * z4 * al * E0) * math.log((E0**2 + Eg**2 + al * Eg) / (E0**2 + Eg**2 - al * Eg))
        t2 = -A * aat / (np.pi * z4 * E0) * (np.pi - math.atan((2 * Eg + al) / C) + math.atan((al - 2 * Eg) / C))
        t3 = 2 * A * E0 * Eg * (E**2 - ga2) / (np.pi * z4 * al) * (np.pi + 2 * math.atan(2 * (ga2 - Eg**2) / (al * C)))
        t4 = -A * E0 * C * (E**2 + Eg**2) / (np.pi * z4 * E) * np.log(np.abs(E - Eg) / (E + Eg))
        t5 = 2 * A * E0 * C * Eg / (np.pi * z4) * np.log(np.abs(E - Eg) * (E + Eg) / math.sqrt((E0**2 - Eg**2) ** 2 + Eg**2 * C**2))
        return self.eps_inf + t1 + t2 + t3 + t4 + t5

    def epsilon1_kramers_kronig(self, E_eV: Any, *, epsabs: float = 1e-13) -> np.ndarray:
        """eps_1 from the principal value of the Kramers-Kronig integral of eps_2 (numerical; the singularity
        subtracted: P int xi eps2(xi) / (xi^2 - E^2) = int [xi eps2(xi) - E eps2(E)] / (xi^2 - E^2) + E eps2(E)
        ln((E + Eg) / |E - Eg|) / (2 E))."""
        from scipy.integrate import quad
        out = []
        for e in np.atleast_1d(np.asarray(E_eV, float)):
            f0 = float(e * self.epsilon2(e))

            def g(x: float, e: float = float(e), f0: float = f0) -> float:
                d = x * x - e * e
                if abs(d) < 1e-14 * e * e:
                    h = 1e-6 * e
                    return float(((x + h) * self.epsilon2(x + h) - (x - h) * self.epsilon2(x - h)) / (2 * h) / (2 * e))
                return float((x * self.epsilon2(x) - f0) / d)
            pts = [self.Eg, max(e, self.Eg), max(self.E0, self.Eg), 4 * max(self.E0, e, self.Eg)]
            pts = sorted(set(pts))
            val = 0.0
            for a, b in zip(pts[:-1], pts[1:]):
                val += quad(g, a, b, epsabs=epsabs, epsrel=1e-12, limit=400)[0]
            val += quad(g, pts[-1], np.inf, epsabs=epsabs, epsrel=1e-12, limit=400)[0]
            if f0 != 0.0:
                val += f0 / (2 * e) * math.log((e + self.Eg) / abs(e - self.Eg))
            out.append(self.eps_inf + 2 / np.pi * val)
        return np.asarray(out)

    def epsilon(self, omega: Any) -> np.ndarray:
        """eps_1 + i eps_2 at the angular frequencies ``omega`` (a.u.)."""
        E = np.asarray(omega, float) * AU_ENERGY_EV
        return self.epsilon1(E) + 1j * self.epsilon2(E)


# ------------------------------------------------------------------------------------------------------- pole fitting
def _projected(w0: np.ndarray, g: np.ndarray, w: np.ndarray, target: np.ndarray, wt: np.ndarray,
               eps_inf: Optional[float]) -> tuple[np.ndarray, np.ndarray]:
    """For fixed pole frequencies and widths the model is linear in eps_inf and the strengths: their non-negative
    least-squares values (eps_inf free in sign) and the residual (real and imaginary parts stacked)."""
    from scipy.optimize import nnls
    phi = w0**2 / (w0**2 - w[:, None] ** 2 - 1j * g * w[:, None])
    y = target if eps_inf is None else target - eps_inf
    cols = phi if eps_inf is not None else np.column_stack([np.ones(w.size), -np.ones(w.size), phi])
    A = np.vstack([(cols * wt[:, None]).real, (cols * wt[:, None]).imag])
    b = np.concatenate([(y * wt).real, (y * wt).imag])
    x, _ = nnls(A, b, maxiter=50 * A.shape[1])
    return x, A @ x - b


def _starts(w: np.ndarray, target: np.ndarray, n: int, n_starts: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Starting (omega0, gamma) sets: the peaks of Im eps inside the window (width from the half maximum), the remaining
    poles above the window; then poles spread geometrically over and above the window."""
    lo, hi = float(w.min()), float(w.max())
    im = np.imag(target)
    pk = [i for i in range(1, w.size - 1) if im[i] > im[i - 1] and im[i] >= im[i + 1] and im[i] > 0]
    pk = sorted(pk, key=lambda i: -im[i])[:n]
    w0, g = [], []
    for i in pk:
        half = np.nonzero(im < 0.5 * im[i])[0]
        left, right = half[half < i], half[half > i]
        width = (w[right[0]] if right.size else hi) - (w[left[-1]] if left.size else lo)
        w0.append(float(w[i]))
        g.append(max(float(width), 1e-3 * float(w[i])))
    k = 1
    while len(w0) < n:
        w0.append(hi * 1.5 ** k)
        g.append(0.1 * hi * 1.5 ** k)
        k += 1
    out = [(np.array(w0), np.array(g))]
    for j in range(int(n_starts)):
        a = np.geomspace(lo * (1.0 + 0.5 * j), 4 * hi, n) if n > 1 else np.array([hi * (1.5 + j)])
        out.append((a, a * (0.3 if j % 2 == 0 else 0.05)))
    return out


def fit_lorentz_poles(epsilon: Any, omega: Any, n_poles: int, *, eps_inf: Optional[float] = None,
                      initial: Optional[LorentzPoles] = None, weights: Any = None, n_starts: int = 4,
                      check_points: int = 2001) -> dict[str, Any]:
    """Damped Lorentz poles fitted to a dielectric function over a window.

    ``epsilon`` is a callable of omega (a.u.) or the complex values at ``omega``; ``omega`` the frequencies of the
    window (a.u.).  The fit minimizes sum |eps_fit - eps|^2 w (``weights``, default 1) by variable projection: for given
    pole frequencies and widths the strengths (non-negative: a passive medium) and, unless ``eps_inf`` is given, the
    background follow by non-negative least squares, and the frequencies and widths (in logarithms, the frequencies
    within [lo / 20, 50 hi] of the window and the widths within [1e-4 hi, 20 hi]) by trust-region least squares from
    ``initial``, from the peaks of Im eps in the window and from ``n_starts`` geometric spreads.  Returns
    ``poles`` (:class:`LorentzPoles`), the largest and rms absolute deviation and the largest relative deviation
    |eps_fit - eps| / |eps| over the window (on ``check_points`` frequencies when ``epsilon`` is a callable, else on the
    samples), and the window."""
    from scipy.optimize import least_squares
    w = np.asarray(omega, float)
    target = np.asarray(epsilon(w) if callable(epsilon) else epsilon, complex)
    wt = np.ones(w.size) if weights is None else np.sqrt(np.asarray(weights, float))
    n = int(n_poles)
    lo, hi = float(w.min()), float(w.max())

    def resid(p: np.ndarray) -> np.ndarray:
        r = _projected(np.exp(p[:n]), np.exp(p[n:]), w, target, wt, eps_inf)[1]
        return r if np.all(np.isfinite(r)) else np.full(r.size, 1e6)
    # poles between a twentieth of the window's lowest and fifty times its highest frequency, widths 1e-4 to 20 times
    # the highest: a pole far outside the window is a background, which eps_inf already is
    lb = np.log(np.concatenate([np.full(n, lo / 20), np.full(n, 1e-4 * hi)]))
    ub = np.log(np.concatenate([np.full(n, 50 * hi), np.full(n, 20 * hi)]))
    starts = _starts(w, target, n, n_starts)
    if initial is not None:
        starts.insert(0, (np.asarray(initial.omega0, float), np.maximum(np.asarray(initial.gamma, float), 1e-6 * hi)))
    best = None
    for w0, g in starts:
        x0 = np.clip(np.log(np.concatenate([w0, g])), lb + 1e-9, ub - 1e-9)
        try:
            r = least_squares(resid, x0, bounds=(lb, ub), method="trf", x_scale="jac", max_nfev=200 * n,
                              xtol=1e-12, ftol=1e-12, gtol=1e-12)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise RuntimeError("the pole fit failed from every start")
    w0, g = np.exp(best.x[:n]), np.exp(best.x[n:])
    x, _ = _projected(w0, g, w, target, wt, eps_inf)
    ei = float(x[0] - x[1]) if eps_inf is None else float(eps_inf)
    s = x[2:] if eps_inf is None else x
    poles = LorentzPoles(ei, tuple(w0), tuple(s), tuple(g), name="fitted Lorentz poles", meta={"window": (lo, hi)})
    wc = np.linspace(lo, hi, int(check_points)) if callable(epsilon) else w
    tc = np.asarray(epsilon(wc), complex) if callable(epsilon) else target
    dev = np.abs(poles.epsilon(wc) - tc)
    return {"poles": poles, "max_abs_error": float(dev.max()), "rms_abs_error": float(np.sqrt(np.mean(dev**2))),
            "max_rel_error": float(np.max(dev / np.abs(tc))), "window": (lo, hi), "cost": float(best.cost)}


# ------------------------------------------------------------------------------------------------ nonlinear coefficients
def chi2_from_d(d_pm_per_V: Any) -> np.ndarray:
    """The instantaneous chi2 (Gaussian a.u., P_NL = chi2 E^2) of a second-harmonic coefficient d (pm/V):
    chi2 = 2 d E_au / (4 pi) (module docstring)."""
    return 2.0 * np.asarray(d_pm_per_V, float) * 1e-12 * AU_FIELD_V_PER_M / (4 * np.pi)


def chi3_from_si(chi3_m2_per_V2: Any) -> np.ndarray:
    """The instantaneous chi3 (Gaussian a.u., P_NL = chi3 E^3) of an SI chi^(3) (m^2/V^2): chi^(3) E_au^2 / (4 pi)."""
    return np.asarray(chi3_m2_per_V2, float) * AU_FIELD_V_PER_M**2 / (4 * np.pi)


# ------------------------------------------------------------------------------------------------ published parameters
_ZELMON = ("Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997); coefficients as tabulated by refractiveindex.info "
           "(LiNbO3/Zelmon-e, Zelmon-o)")
_KATO = ("Kato, Tanno and Umemura, Appl. Opt. 52, 2325 (2013); coefficients as tabulated by refractiveindex.info "
         "(GaSe/Kato-o, Kato-e)")

#: congruent LiNbO3, extraordinary ray, 21 C (Zelmon et al. 1997)
LINBO3_E_ZELMON = Sellmeier(1.0, (2.9804, 0.5981, 8.9543), (0.02047, 0.0666, 416.08), name="LiNbO3 (congruent) e", reference=_ZELMON,
                            wavelength_range_um=(0.4, 5.0), temperature_K=294.0)
#: congruent LiNbO3, ordinary ray, 21 C (Zelmon et al. 1997)
LINBO3_O_ZELMON = Sellmeier(1.0, (2.6734, 1.2290, 12.614), (0.01764, 0.05914, 474.60), name="LiNbO3 (congruent) o", reference=_ZELMON,
                            wavelength_range_um=(0.4, 5.0), temperature_K=294.0)
#: GaSe, ordinary ray, 20 C (Kato et al. 2013), mapped exactly from n^2 = A + sum B / (lambda^2 - C)
GASE_O_KATO = Sellmeier.from_inverse_form(10.6409, (0.3788, 7090.7), (0.1232, 2216.3), name="GaSe o", reference=_KATO,
                                          wavelength_range_um=(0.8, 1620.0), temperature_K=293.0)
#: GaSe, extraordinary ray, 20 C (Kato et al. 2013)
GASE_E_KATO = Sellmeier.from_inverse_form(8.2477, (0.2881, 4927.5), (0.1669, 1990.1), name="GaSe e", reference=_KATO,
                                          wavelength_range_um=(0.8, 1620.0), temperature_K=293.0)
#: d33 and d31 (pm/V) of congruent LiNbO3 by wavelength (um) of second-harmonic generation; Shoji et al. (1997), Table 6
LINBO3_D_SHOJI = {"d33": {1.313: 19.5, 1.064: 25.2, 0.852: 25.7}, "d31": {1.313: 3.2, 1.064: 4.6, 0.852: 4.8},
                  "reference": "Shoji, Kondo, Kitamoto, Shirane and Ito, J. Opt. Soc. Am. B 14, 2268 (1997), Table 6"}


def published_sellmeier() -> dict[str, Sellmeier]:
    """The published Sellmeier sets of this module by name."""
    return {s.name: s for s in (LINBO3_E_ZELMON, LINBO3_O_ZELMON, GASE_O_KATO, GASE_E_KATO)}
