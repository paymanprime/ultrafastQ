# SPDX-License-Identifier: MIT
"""Strong-field photoemission from a metal surface, after Yalunin, Gulde & Ropers, Phys. Rev. B 84, 195426 (2011) (YGR
below; equation numbers refer to that paper). Atomic units.

**Model.**
* Free electrons in a metal: Fermi energy E_F, work function W, potential step U = -(E_F + W) at z = 0.
* A local field F cos(omega t) normal to the surface, pointing into the vacuum, in the length gauge (e = -1). No image
  potential and no field penetration (YGR's model).
* An electron of perpendicular momentum k has energy E = k^2/2 + U and decay constant alpha = sqrt(-2E).
* The n-photon channel is open when p_n^2/2 + Up = E + n omega (Eq. 10), with Up = F^2/(4 omega^2).

**Channel probability** (the modified SFA with surface reflection, Eqs. 22-24):

    w_n(k) = k / (alpha^2 + k^2) / p_n |I_n(p_n) + R1_n R2_n I_n(-p_n)|^2,
    I_n(p) = (1/2 pi) int_0^{2 pi} (i alpha + p + (eF/omega) sin q) exp(i S(q)) dq,
    S(q) = n q - (p eF / omega^2) cos q - (e^2 F^2 / 8 omega^3) sin 2q,

with R1_n = -(k_n - p_n)/(k_n + p_n), k_n = sqrt(p_n^2 + 2(Up - U)), and R2_n = J0(2 p_n eF / omega^2) (Eqs. 13-15). The
prefactor reproduces YGR's Eq. 38 when I_n is taken at its saddle point and the sum over n is turned into an integral
(Eq. 39). The integrand is smooth and periodic, so the trapezoid rule on enough nodes is spectrally accurate.

**Limits** (the checks of the module; they are consequences of the formula, not inputs):
* **strong field:** the cycle-averaged WKB tunnelling probability, Eq. 42,
  w = (1/pi) (2 alpha k/(alpha^2 + k^2)) int_{pi/2}^{pi} exp(-2 alpha^3 / (3 |F cos q0|)) dq0.
  YGR note that cycle-averaging the static WKB formula (Eq. 43) gives twice this.
* **weak field:** the lowest open channel N alone, w ~ F^{2N} (the multiphoton power law).

**Current per unit area** (Eqs. 30-31): J = int_0^inf sum_n k w_n(k) F(k) dk, with
F(k) = (2/(2 pi)^2) (1/beta) ln(1 + exp(beta (E_F - k^2/2))). At zero temperature F(k) = (2/(2 pi)^2)(E_F - k^2/2) for
k < k_F.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.special import j0

__all__ = ["channel_probabilities", "transmission_probability", "emission_current", "tunneling_limit_probability",
           "static_wkb_probability", "keldysh_gamma"]

_E = -1.0       # the electron charge


def keldysh_gamma(F: float, omega: float, W: float) -> float:
    """gamma = sqrt(W / (2 Up)) (YGR, Sec. VII)."""
    up = F**2 / (4 * omega**2)
    return math.sqrt(W / (2 * up))


def _I_n(n: int, p: float, alpha: float, F: float, omega: float, nodes: int) -> complex:
    q = 2 * np.pi * np.arange(nodes) / nodes
    eF = _E * F
    S = n * q - p * eF / omega**2 * np.cos(q) - eF**2 / (8 * omega**3) * np.sin(2 * q)
    return complex(np.mean((1j * alpha + p + eF / omega * np.sin(q)) * np.exp(1j * S)))


def channel_probabilities(k: float, F: float, omega: float, W: float, EF: float, *, n_extra: int = 40, reflection: bool = True,
                          nodes: Optional[int] = None) -> dict:
    """w_n(k) for the open channels N(k) <= n <= N(k) + n_extra (Eq. 22); see the module docstring."""
    U = -(EF + W)
    E = 0.5 * k * k + U
    if E >= 0:
        raise ValueError("the initial state must be bound (k^2/2 < E_F + W)")
    alpha = math.sqrt(-2 * E)
    up = F**2 / (4 * omega**2)
    N = int(math.floor((up - E) / omega)) + 1                  # p_n^2/2 = E + n omega - Up > 0
    ns = np.arange(N, N + int(n_extra) + 1)
    out = []
    for n in ns:
        pn = math.sqrt(2 * (E + n * omega - up))
        m = nodes or int(4 * (n + pn * F / omega**2 + F**2 / (8 * omega**3)) + 256)
        m = 1 << int(math.ceil(math.log2(m)))
        Ip = _I_n(int(n), pn, alpha, F, omega, m)
        amp = Ip
        if reflection:
            kn = math.sqrt(pn**2 + 2 * (up - U))
            R1 = -(kn - pn) / (kn + pn)
            R2 = float(j0(2 * pn * _E * F / omega**2))
            amp = Ip + R1 * R2 * _I_n(int(n), -pn, alpha, F, omega, m)
        out.append(k / (alpha**2 + k**2) / pn * abs(amp) ** 2)
    return {"n": ns, "w": np.array(out), "N": N, "alpha": alpha, "Up": up}


def transmission_probability(k: float, F: float, omega: float, W: float, EF: float, *, n_extra: int = 40, reflection: bool = True) -> float:
    """w(k) = sum_n w_n(k) over the open channels (Eq. 19)."""
    return float(np.sum(channel_probabilities(k, F, omega, W, EF, n_extra=n_extra, reflection=reflection)["w"]))


def tunneling_limit_probability(k: float, F: float, W: float, EF: float, n_q: int = 4000) -> float:
    """YGR Eq. 42: the strong-field limit, (1/pi)(2 alpha k/(alpha^2 + k^2)) int_{pi/2}^{pi} exp(-2 alpha^3/(3|F cos q0|)) dq0."""
    U = -(EF + W)
    alpha = math.sqrt(-2 * (0.5 * k * k + U))
    q = np.linspace(np.pi / 2, np.pi, n_q)
    c = np.abs(np.cos(q))
    f = np.where(c > 0, np.exp(-2 * alpha**3 / (3 * F * np.maximum(c, 1e-300))), 0.0)
    return float(1 / np.pi * 2 * alpha * k / (alpha**2 + k**2) * np.trapezoid(f, q))


def static_wkb_probability(k: float, F: float, W: float, EF: float) -> float:
    """YGR Eq. 43, the WKB probability through a static triangular barrier, 4 alpha k/(alpha^2 + k^2) exp(-2 alpha^3/(3F))."""
    U = -(EF + W)
    alpha = math.sqrt(-2 * (0.5 * k * k + U))
    return float(4 * alpha * k / (alpha**2 + k**2) * math.exp(-2 * alpha**3 / (3 * F)))


def emission_current(F: float, omega: float, W: float, EF: float, *, temperature_au: float = 0.0, n_k: int = 48, n_extra: int = 40,
                     reflection: bool = True) -> float:
    """The emitted current per unit area, J = int k w(k) F(k) dk over the Fermi sea (Eqs. 30-31); zero temperature by
    default (Gauss-Legendre nodes on [0, k_F])."""
    kF = math.sqrt(2 * EF)
    if temperature_au > 0:
        kmax = math.sqrt(2 * (EF + 30 * temperature_au))
        kmax = min(kmax, math.sqrt(2 * (EF + W)) * 0.999)
    else:
        kmax = kF
    x, wq = np.polynomial.legendre.leggauss(int(n_k))
    ks = 0.5 * kmax * (x + 1)
    wk = 0.5 * kmax * wq
    tot = 0.0
    for kk, ww in zip(ks, wk):
        if temperature_au > 0:
            Fk = 2 / (2 * np.pi) ** 2 * temperature_au * math.log1p(math.exp(min((EF - 0.5 * kk * kk) / temperature_au, 700.0)))
        else:
            Fk = 2 / (2 * np.pi) ** 2 * (EF - 0.5 * kk * kk)
        tot += ww * kk * transmission_probability(kk, F, omega, W, EF, n_extra=n_extra, reflection=reflection) * Fk
    return float(tot)
