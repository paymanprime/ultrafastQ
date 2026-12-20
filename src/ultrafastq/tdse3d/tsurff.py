# SPDX-License-Identifier: MIT
"""Photoelectron spectra by the time-dependent surface flux method (tSURFF; Tao and Scrinzi, New J. Phys. 14, 013021
(2012)).

Outside the surface radius R the electron is free (the potential is switched off before R, :class:`potentials.
TruncatedPotential`), and the Volkov waves of the velocity gauge (A^2 dropped, as in the propagation) are
chi_k = (2 pi)^(-3/2) exp(i k.r) exp(-i Phi_k(t)), Phi_k = int (k^2/2 + k_z A) dt.  The amplitude of momentum k is the
flux of the state through R,

    b(k) = i int dt <chi_k(t)| [H_V(t), Theta(r - R)] |psi(t)>,
    [H_V, Theta] -> R^2 { -1/2 [chi* d_r psi - psi d_r chi*] - i A cos(theta) chi* psi } on the sphere r = R,

which with psi = sum_l (phi_l / r) Y_lm and exp(i k.r) = 4 pi sum_l i^l j_l(kr) Y_lm*(k^) Y_lm(r^) becomes

    b(k, theta_k) = i (2 pi)^(-3/2) 4 pi R^2 sum_l (-i)^l Y_lm(theta_k) int dt exp(i Phi_k(t))
                    { j_l(kR) X_l(t) + k j_l'(kR) Y_l(t) },
    X_l = -1/2 (phi_l'(R)/R - phi_l(R)/R^2) - i A(t) [c_{l-1} phi_{l-1}(R) + c_l phi_{l+1}(R)] / R,   Y_l = phi_l(R) / (2R).

dP/dE dOmega = k |b|^2, integrated over the angles with Gauss-Legendre nodes in cos(theta).  The surface record comes from
``TDSE3D.run(surface=R, post_time=...)``.

**Length gauge** (the record's ``gauge``). The Volkov waves of H = p^2/2 + E(t) z are chi_k = (2 pi)^(-3/2) exp(i
q(t).r) exp(-i Phi_k(t)) with the kinetic momentum q(t) = k + A(t) z and Phi_k = int |q|^2 / 2 dt (A^2 included). E z
commutes with Theta(r - R), so the flux has no A term, and the projection on the state's partial waves keeps only its l:

    b(k, theta_k) = i (2 pi)^(-3/2) 4 pi R^2 sum_l (-i)^l int dt exp(i Phi_k(t)) Y_lm(theta_q(t))
                    { j_l(|q| R) X_l(t) + |q| j_l'(|q| R) Y_l(t) },   X_l = -1/2 (phi_l'(R)/R - phi_l(R)/R^2),

with cos theta_q = (k cos theta_k + A) / |q|. The direction and length of q change during the pulse. j_l, j_l' and Y_lm
are therefore tabulated on fine grids in |q| (spacing pi / (40 R), well below the period 2 pi / R of j_l) and in
cos theta_q, and interpolated linearly. The record is strided in time so that the fastest phase rate |q|^2 / 2 advances
by at most 0.2 rad per used step (the trapezoid rule on the strided nodes; its relative error is about (0.2)^2/12). Converting the record to the velocity gauge
instead (exp(-i A R cos theta) at the surface) would need partial waves up to about A R beyond those of the state.

**Cost of the length-gauge projection.** For every (energy, angle) pair, every used time node and every partial wave it
interpolates Y_lm, j_l and j_l' and adds one term, so the cost is proportional to n_E n_theta x (n_t / stride) x L:
linear in the number of (energy, angle) pairs. The stride, floor(0.4 / (q_max^2 dt)) and at least 1 with q_max = k_max +
max|A|, falls as the energy range grows, so the used nodes grow as q_max^2 until every sample is used. Measured on one
thread on the 400-nm ATI record of hydrogen (1e14 W/cm^2, 8 cycles, 13 partial waves, 13956 samples, max|A| = 0.47):
about 65 ns per pair, node and partial wave. That is 5.8 ms per pair for energies up to 1 hartree (stride 2) and 11.7 ms
up to 2 hartree (stride 1), so a grid of 200 energies x 31 angles takes about 36 s.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import numpy.typing as npt
from scipy.special import sph_harm_y, spherical_jn

__all__ = ["tsurff_spectrum"]


def tsurff_spectrum(record: dict[str, Any], energies: np.ndarray, n_theta: int = 48, chunk: int = 4000,
                    angles: Optional[npt.ArrayLike] = None) -> dict[str, Any]:
    """The photoelectron spectrum from a surface record: energies E = k^2/2 (a.u.).  Returns the amplitudes b(k, theta)
    on Gauss-Legendre nodes in cos(theta), dP/dE dOmega, the angle-integrated dP/dE and the total yield (trapezoid over
    the energies).  The Volkov waves follow the record's gauge (velocity by default, length for length-gauge records).  With
    ``angles`` (rad), the amplitudes are computed at those angles instead, and dP/dE and the yield are not formed.
    In the length gauge the cost grows linearly with the number of (energy, angle) pairs and with the used time nodes,
    whose number grows with the top of the energy range (module docstring: about 6 ms per pair on the 400-nm ATI
    record of hydrogen with 13 partial waves).  Choose the two grids for the question asked."""
    if record.get("gauge", "velocity") == "length":
        return _tsurff_length(record, energies, n_theta, chunk, angles)
    R = float(record["R"])
    t = np.asarray(record["t"], float)
    phi = np.asarray(record["phi"], complex)              # (n_t, L)
    dphi = np.asarray(record["dphi"], complex)
    A = np.asarray(record["A"], float)
    m = int(record["m"])
    lv = np.asarray(record["l_values"], int)
    c = np.asarray(record["c"], float)                    # c[i] couples index i and i+1
    E = np.asarray(energies, float)
    k = np.sqrt(2 * E)
    w = np.zeros_like(phi)
    w[:, 1:] += c[None, :] * phi[:, :-1]
    w[:, :-1] += c[None, :] * phi[:, 1:]
    X = -0.5 * (dphi / R - phi / R**2) - 1j * A[:, None] * w / R
    Y = phi / (2 * R)
    J = spherical_jn(lv[None, :], k[:, None] * R)                         # (n_k, L)
    Jp = spherical_jn(lv[None, :], k[:, None] * R, derivative=True) * k[:, None]
    intA = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * np.diff(t))])
    wt = np.empty_like(t)                                                  # trapezoid weights in time
    wt[1:-1] = 0.5 * (t[2:] - t[:-2])
    wt[0], wt[-1] = 0.5 * (t[1] - t[0]), 0.5 * (t[-1] - t[-2])
    x, gw = _angle_nodes(n_theta, angles)
    theta = np.arccos(x)
    pref = 1j * (2 * np.pi) ** -1.5 * 4 * np.pi * R**2
    b = np.zeros((k.size, theta.size), complex)
    for it, th in enumerate(theta):
        Ylm = np.array([sph_harm_y(int(l), m, th, 0.0) for l in lv]) * (-1j) ** lv         # (L,)
        Mj = (J * Ylm[None, :]).T                                          # (L, n_k)
        Mp = (Jp * Ylm[None, :]).T
        acc = np.zeros(k.size, complex)
        for a in range(0, t.size, int(chunk)):
            sl = slice(a, min(t.size, a + int(chunk)))
            G = X[sl] @ Mj + Y[sl] @ Mp                                    # (n_t, n_k)
            ph = np.exp(1j * (np.outer(t[sl], 0.5 * k**2) + np.outer(intA[sl], k * np.cos(th))))
            acc += (wt[sl, None] * ph * G).sum(axis=0)
        b[:, it] = pref * acc
    return _assemble(E, k, x, theta, gw, b, R, {})


def _angle_nodes(n_theta: int, angles: Optional[npt.ArrayLike]) -> tuple[np.ndarray, Optional[np.ndarray]]:
    if angles is None:
        return np.polynomial.legendre.leggauss(int(n_theta))
    x = np.cos(np.asarray(angles, float))
    return x, None


def _assemble(E: np.ndarray, k: np.ndarray, x: np.ndarray, theta: np.ndarray, gw: Optional[np.ndarray], b: np.ndarray, R: float,
              extra: dict[str, Any]) -> dict[str, Any]:
    dPdEdO = k[:, None] * np.abs(b) ** 2
    if gw is not None:
        dPdE = 2 * np.pi * (dPdEdO * gw[None, :]).sum(axis=1)
        total = float(np.trapezoid(dPdE, E)) if E.size > 1 else float("nan")
    else:
        dPdE, total = None, float("nan")
    return {"energies": E, "k": k, "cos_theta": x, "theta": theta, "weights": gw, "amplitude": b, "dPdE_dOmega": dPdEdO,
            "dPdE": dPdE, "yield": total, "R": R, **extra}


def _tsurff_length(record: dict[str, Any], energies: np.ndarray, n_theta: int, chunk: int,
                   angles: Optional[npt.ArrayLike] = None) -> dict[str, Any]:
    """tSURFF with the length-gauge Volkov waves (see the module docstring)."""
    R = float(record["R"])
    t_all = np.asarray(record["t"], float)
    phi_all = np.asarray(record["phi"], complex)
    dphi_all = np.asarray(record["dphi"], complex)
    A_all = np.asarray(record["A"], float)
    m = int(record["m"])
    lv = np.asarray(record["l_values"], int)
    E = np.asarray(energies, float)
    k = np.sqrt(2 * E)
    qmax = float(k.max() + np.max(np.abs(A_all))) + 1e-9
    dt0 = float(np.median(np.diff(t_all)))
    stride = max(1, int(0.2 / (0.5 * qmax**2 * dt0)))
    idx = np.arange(0, t_all.size, stride)
    if idx[-1] != t_all.size - 1:
        idx = np.append(idx, t_all.size - 1)
    t, phi, dphi, A = t_all[idx], phi_all[idx], dphi_all[idx], A_all[idx]
    X = -0.5 * (dphi / R - phi / R**2)
    Yl = phi / (2 * R)
    intA = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * np.diff(t))])
    intA2 = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] ** 2 + A[:-1] ** 2) * np.diff(t))])
    wt = np.empty_like(t)
    wt[1:-1] = 0.5 * (t[2:] - t[:-2])
    wt[0], wt[-1] = 0.5 * (t[1] - t[0]), 0.5 * (t[-1] - t[-2])
    qg = np.linspace(0.0, qmax, int(np.ceil(qmax / (np.pi / (40 * R)))) + 2)
    Jt = np.array([spherical_jn(int(l), qg * R) for l in lv])
    Jpt = np.array([spherical_jn(int(l), qg * R, derivative=True) for l in lv]) * qg[None, :]
    cg = np.linspace(-1.0, 1.0, 4001)
    Yt = np.array([sph_harm_y(int(l), m, np.arccos(cg), 0.0) for l in lv]) * ((-1j) ** lv)[:, None]
    x, gw = _angle_nodes(n_theta, angles)
    theta = np.arccos(x)
    pref = 1j * (2 * np.pi) ** -1.5 * 4 * np.pi * R**2
    b = np.zeros((k.size, theta.size), complex)
    for it, th in enumerate(theta):
        kz, kp = k * np.cos(th), k * np.sin(th)
        acc = np.zeros(k.size, complex)
        for a in range(0, t.size, int(chunk)):
            sl = slice(a, min(t.size, a + int(chunk)))
            qz = kz[None, :] + A[sl, None]                                   # (n_t, n_k)
            q = np.sqrt(qz**2 + kp[None, :] ** 2)
            cq = np.clip(np.where(q > 0, qz / np.where(q > 0, q, 1.0), 1.0), -1.0, 1.0)
            G = np.zeros(q.shape, complex)
            for j in range(lv.size):
                yv = np.interp(cq, cg, Yt[j].real) + 1j * np.interp(cq, cg, Yt[j].imag)
                G += yv * (np.interp(q, qg, Jt[j]) * X[sl, j][:, None] + np.interp(q, qg, Jpt[j]) * Yl[sl, j][:, None])
            ph = np.exp(1j * (np.outer(t[sl], 0.5 * k**2) + np.outer(intA[sl], kz) + 0.5 * intA2[sl][:, None]))
            acc += (wt[sl, None] * ph * G).sum(axis=0)
        b[:, it] = pref * acc
    return _assemble(E, k, x, theta, gw, b, R, {"gauge": "length", "time_stride": int(stride)})
