# SPDX-License-Identifier: MIT
"""Tunnelling rates for any shell, m-resolved.

For a level of binding energy I_p = kappa^2/2, charge Z of the residual ion, effective principal quantum number
n* = Z/kappa and angular momentum l, the static (instantaneous) tunnelling rate of the m component is (ADK, Perelomov-
Popov-Terent'ev, Smirnov-Chibisov; atomic units)

    w_lm(F) = C^2_{n* l*} f(l, m) I_p (2 kappa^3 / F)^(2 n* - |m| - 1) exp(-2 kappa^3 / 3F),
    C^2_{n* l*} = 2^(2 n*) / [n* Gamma(n* + l* + 1) Gamma(n* - l*)],
    f(l, m) = (2l + 1)(l + |m|)! / [2^|m| |m|! (l - |m|)!].

``l_star="effective"`` uses the ADK choice l* = n* - 1 (the coefficient of the shell does not depend on l);
``l_star="hydrogenic"`` uses l* = l, the exact asymptotic coefficient of a hydrogenic state with integer n = n*,
C^2 = 2^(2n) / [n (n + l)! (n - l - 1)!].  A shell sums its m components with the number of electrons in each orbital
(``occupation``; a closed shell has two in every orbital, the independent-electron picture).

The cycle-averaged forms multiply each m component by sqrt(3F / (pi kappa^3)) (ADK, the gamma -> 0 limit), or apply a
PPT nonadiabatic correction, (1 + gamma^2)^(|m|/2 + 3/4) A_0(omega, gamma) exp[-(2 kappa^3/3F)(g(gamma) - 1)]: the power
of 1 + gamma^2 is that of the component's |m|, and the photon-channel sum is the one of the m = 0 kernel (the Dawson
function; :func:`~ultrafastq.strong_field.ionization_rates.ppt_rate`, the sum taken from the next integer threshold)
for every component.  The channel sum of the |m| = 1 kernel is 0.988, 0.972, 0.958 and 0.949 of it at gamma = 0.3,
0.6, 1.0 and 1.5, which would lower the rate of a closed p shell by 0.2-0.3 % (argon, 800 nm).
"""
from __future__ import annotations

from math import factorial
from typing import Mapping, Optional

import numpy as np
from scipy.special import gamma as _gamma

__all__ = ["adk_coefficient", "angular_factor", "shell_occupation", "shell_static_rate", "shell_adk_rate", "shell_ppt_rate"]


def adk_coefficient(ionization_potential: float, charge: float = 1.0, l: int = 0, l_star: str = "effective") -> float:
    """|C_{n* l*}|^2 with n* = Z / kappa and l* = n* - 1 (``"effective"``) or l* = l (``"hydrogenic"``)."""
    kappa = np.sqrt(2.0 * float(ionization_potential))
    ns = float(charge) / kappa
    ls = ns - 1.0 if l_star == "effective" else float(l)
    if l_star not in ("effective", "hydrogenic"):
        raise ValueError("l_star must be 'effective' or 'hydrogenic'")
    return float(2 ** (2 * ns) / (ns * _gamma(ns + ls + 1) * _gamma(ns - ls)))


def angular_factor(l: int, m: int) -> float:
    """f(l, m) = (2l + 1)(l + |m|)! / [2^|m| |m|! (l - |m|)!]."""
    am = abs(int(m))
    if am > int(l):
        raise ValueError("|m| must not exceed l")
    return float((2 * l + 1) * factorial(l + am) / (2**am * factorial(am) * factorial(l - am)))


def shell_occupation(l: int, electrons: Optional[int] = None) -> dict:
    """Electrons per orbital m of an l shell: a closed shell (default) has two in each of the 2l + 1 orbitals; an open
    shell with ``electrons`` < 2(2l + 1) fills the orbitals of smallest |m| first (they ionize fastest), one electron
    per orbital before pairing, which is the occupation that maximizes the rate and is stated as such."""
    orbitals = sorted(range(-l, l + 1), key=lambda m: (abs(m), -m))
    if electrons is None:
        return {m: 2 for m in orbitals}
    n = int(electrons)
    if not 0 <= n <= 2 * len(orbitals):
        raise ValueError("electrons must lie between 0 and 2(2l + 1)")
    occ = {m: 0 for m in orbitals}
    for k in range(n):
        occ[orbitals[k % len(orbitals)]] += 1
    return occ


def _components(ionization_potential, charge, l, occupation, l_star):
    occ = shell_occupation(l) if occupation is None else dict(occupation)
    c2 = adk_coefficient(ionization_potential, charge, l, l_star)
    ns = float(charge) / np.sqrt(2.0 * float(ionization_potential))
    return [(m, float(n_e), c2 * angular_factor(l, m), ns) for m, n_e in occ.items() if n_e]


def shell_static_rate(F, ionization_potential: float, l: int, *, charge: float = 1.0,
                      occupation: Optional[Mapping[int, float]] = None, l_star: str = "effective", per_m: bool = False):
    """Static tunnelling rate of a shell (a.u.), summed over m with the occupation; ``per_m=True`` returns {m: rate}."""
    F = np.maximum(np.abs(np.asarray(F, float)), 1e-12)
    ip = float(ionization_potential)
    kappa = np.sqrt(2 * ip)
    x = 2 * kappa**3 / F
    parts = {m: n_e * cf * ip * x ** (2 * ns - abs(m) - 1) * np.exp(-x / 3.0)
             for m, n_e, cf, ns in _components(ip, charge, l, occupation, l_star)}
    return parts if per_m else sum(parts.values())


def shell_adk_rate(F, ionization_potential: float, l: int, *, charge: float = 1.0,
                   occupation: Optional[Mapping[int, float]] = None, l_star: str = "effective", per_m: bool = False):
    """Cycle-averaged ADK rate of a shell: each m component of :func:`shell_static_rate` times sqrt(3F/(pi kappa^3))."""
    F = np.maximum(np.abs(np.asarray(F, float)), 1e-12)
    kappa = np.sqrt(2 * float(ionization_potential))
    fac = np.sqrt(3 * F / (np.pi * kappa**3))
    parts = shell_static_rate(F, ionization_potential, l, charge=charge, occupation=occupation, l_star=l_star, per_m=True)
    parts = {m: v * fac for m, v in parts.items()}
    return parts if per_m else sum(parts.values())


def shell_ppt_rate(F, omega: float, ionization_potential: float, l: int, *, charge: float = 1.0,
                   occupation: Optional[Mapping[int, float]] = None, l_star: str = "effective", per_m: bool = False):
    """Cycle-averaged PPT rate of a shell: each m component of the ADK rate times (1 + gamma^2)^(|m|/2 + 3/4) with its
    own |m|, the photon-channel sum of the m = 0 kernel and the nonadiabatic exponent (see the module docstring)."""
    from .ionization_rates import _a_m, _g
    F = np.atleast_1d(np.maximum(np.abs(np.asarray(F, float)), 1e-12))
    ip = float(ionization_potential)
    kappa = np.sqrt(2 * ip)
    adk = shell_adk_rate(F, ip, l, charge=charge, occupation=occupation, l_star=l_star, per_m=True)
    parts = {}
    for m, base in adk.items():
        out = np.empty_like(F)
        for i, e in enumerate(F):
            gam = float(omega) * kappa / e
            out[i] = base[i] * (1 + gam**2) ** (abs(m) / 2 + 0.75) * _a_m(float(omega), ip, e, gam) \
                * np.exp(-2 * kappa**3 / (3 * e) * (_g(gam) - 1.0))
        parts[m] = out
    if np.ndim(np.asarray(F)) == 0:
        parts = {m: float(v[0]) for m, v in parts.items()}
    return parts if per_m else sum(parts.values())
