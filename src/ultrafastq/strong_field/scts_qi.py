# SPDX-License-Identifier: MIT
"""The semiclassical two-step model with quantum input (SCTS-QI) and quantum-light orbit weights.

**SCTS-QI** (after N. I. Shvetsov-Shilovski and M. Lein, Phys. Rev. A 100, 053411 (2019)).  The 3D TDSE
(:class:`~ultrafastq.tdse3d.TDSE3D`, m = 0) runs inside a sphere of radius R; its surface record (phi_l(R, t), d
phi_l/dr (R, t), A(t)) gives the wavefunction psi(R, theta, t) = sum_l phi_l/R Y_l0(theta) and its gradient.  Every
surface element of outgoing flux starts one classical orbit: at r0 = R (sin theta, cos theta) in the x-z plane, time
t0, velocity the local kinetic momentum v0 = grad S (S = arg psi of the length gauge; a velocity-gauge record adds
A(t) z to the gradient and A(t) z.r to the phase), and weight the probability that crosses the element, w = j_r R^2 2
pi sin(theta) d theta dt (j_r > 0).  The orbit then moves in the field and the ionic potential (the orbits of
:mod:`~ultrafastq.strong_field.orbits`, to infinity by the Kepler map), and its phase is that of the stationary-phase
Fourier transform of the semiclassical wave,

    Phi = S(r0, t0) - v0.r0 - int_{t0} [v^2/2 + V - r.grad V] dt + (the Kepler phase and the SFA constant),

the SCTS phase with the bound state's I_p t0 replaced by the TDSE's phase at the surface.  Spectra: the incoherent sum
of the weights per bin (the classical transport of the flux, whose total is the outgoing flux through R: a check), and
the coherent SCTS sum |sum sqrt(w) e^(i Phi)|^2 per bin normalized to the same total (no preexponential factor).

**Quantum-light orbit weights** (:func:`quantum_light_orbit_map`).  For a driver in a quantum state of one mode, the
photoelectron distribution is the average of the classical distributions over the field amplitude with the driver's
quasiprobability (A. Gorlach, M. E. Tzur, M. Birk, M. Kruger, N. Rivera, O. Cohen and I. Kaminer, Nat. Phys. 19, 1689
(2023); the library's ``strong_field.quantum_light_ionization``): the orbit ensembles are computed at the nodes of a
quadrature in the amplitude scale s (E -> s E) and summed with the distribution's weights.  Distributions:
``"coherent"`` (one node), ``"thermal"`` (intensity exponential), ``"bsv"`` (bright squeezed vacuum: the amplitude
Gaussian, the intensity a chi-square of one degree), or nodes and weights given.  Checks (record ``scts_qi``): a
coherent driver reproduces the classical map; the averaged yield of the quasi-static rate against its direct quadrature
over the distribution.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy.special import sph_harm_y

__all__ = ["qi_initial_conditions", "scts_qi_ensemble", "qi_energy_spectrum", "amplitude_quadrature",
           "quantum_light_orbit_map"]


def _ylm0(l_values: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Y_l0(theta) and d Y_l0/d theta (rows l, columns theta)."""
    Y = np.array([np.real(sph_harm_y(int(l), 0, theta, 0.0)) for l in l_values])
    dY = np.zeros_like(Y)
    # d Y_l0/d theta = sqrt(l(l+1)) Y_l1 e^{-i phi} (Condon-Shortley; real at phi = 0)
    for i, l in enumerate(l_values):
        if l > 0:
            dY[i] = math.sqrt(l * (l + 1)) * np.real(sph_harm_y(int(l), 1, theta, 0.0))
    return Y, dY


def qi_initial_conditions(record: dict[str, Any], *, n_theta: int = 48, time_stride: int = 4,
                          weight_cut: float = 1e-10) -> dict[str, np.ndarray]:
    """The starts of SCTS-QI from a TDSE surface record (module docstring): t0, r0 (n, 2) in (x, z), v0 (n, 2), the
    phase S(r0, t0) of the length gauge, the weight w (probability), and the total outgoing flux of the record (the
    sum of w over every element with j_r > 0, before the cut ``weight_cut`` relative to the largest)."""
    R = float(record["R"])
    t = np.asarray(record["t"], float)
    phi = np.asarray(record["phi"], complex)              # (n_t, L)
    dphi = np.asarray(record["dphi"], complex)
    A = np.asarray(record["A"], float)
    ls = np.asarray(record["l_values"], int)
    if int(record.get("m", 0)) != 0:
        raise ValueError("SCTS-QI needs an m = 0 record")
    gauge = record.get("gauge", "velocity")
    x, wx = np.polynomial.legendre.leggauss(int(n_theta))
    theta = np.arccos(x)
    Y, dY = _ylm0(ls, theta)
    idx = np.arange(0, t.size, int(time_stride))
    dt = np.gradient(t)[idx] * int(time_stride)
    psi = (phi[idx] / R) @ Y                               # (n_sel, n_theta)
    dpsi_r = (dphi[idx] / R - phi[idx] / R**2) @ Y
    dpsi_t = (phi[idx] / R) @ dY
    with np.errstate(divide="ignore", invalid="ignore"):
        vr = np.imag(dpsi_r / psi)
        vt = np.imag(dpsi_t / psi) / R
    S = np.angle(psi)
    if gauge == "velocity":                                # psi_L = exp(i A z) psi_V
        Az = A[idx][:, None]
        vr = vr + Az * np.cos(theta)[None, :]
        vt = vt - Az * np.sin(theta)[None, :]
        S = S + Az * R * np.cos(theta)[None, :]
    jr = np.abs(psi) ** 2 * vr
    # the measure: R^2 2 pi sin(theta) d theta = R^2 2 pi d(cos theta) (Gauss-Legendre weights in cos theta)
    w = np.where(jr > 0, jr, 0.0) * (2 * math.pi * R * R) * wx[None, :] * dt[:, None]
    total = float(np.sum(w))
    keep = w > float(weight_cut) * float(np.max(w)) if np.max(w) > 0 else np.zeros_like(w, bool)
    ii, jj = np.nonzero(keep)
    st, ct = np.sin(theta[jj]), np.cos(theta[jj])
    r0 = R * np.stack([st, ct], axis=1)
    vrr, vtt = vr[ii, jj], vt[ii, jj]
    v0 = np.stack([vrr * st + vtt * ct, vrr * ct - vtt * st], axis=1)
    return {"t0": t[idx][ii], "r0": r0, "v0": v0, "S": S[ii, jj], "weight": w[ii, jj], "theta": theta[jj],
            "outgoing_flux": total, "kept_flux": float(np.sum(w[ii, jj])), "R": R}


def scts_qi_ensemble(pulse: Any, record: dict[str, Any], *, potential: Any = None, n_theta: int = 48, time_stride: int = 4,
                     weight_cut: float = 1e-10, rtol: float = 1e-8, atol: float = 1e-10, r_far: Optional[float] = None,
                     batch: int = 20000) -> dict[str, Any]:
    """SCTS-QI orbits from the surface record (``pulse``: the :class:`~ultrafastq.strong_field.orbits.Sin2Pulse` of the
    run, linear polarization).  Returns the final momenta p (n, 2) in (x, z), the phases, the weights, the coherent
    amplitudes sqrt(w) e^(i Phi), and the flags ``good`` (unbound, integrated) and ``bound``."""
    from .orbits import as_central_potential, run_orbits
    ic = qi_initial_conditions(record, n_theta=n_theta, time_stride=time_stride, weight_cut=weight_cut)
    pot = as_central_potential(potential)
    orb = run_orbits(pulse, pot, ic["t0"], ic["r0"], ic["v0"], rtol=rtol, atol=atol, r_far=r_far, batch=batch)
    phase = ic["S"] - np.sum(ic["v0"] * ic["r0"], axis=1) + np.asarray(orb["phase"])
    good = np.asarray(orb["ok"]) & ~np.asarray(orb["bound"])
    a = np.where(good, np.sqrt(ic["weight"]) * np.exp(1j * np.nan_to_num(phase)), 0.0)
    return {"p": np.asarray(orb["p"]), "phase": phase, "weight": ic["weight"], "a": a, "good": good,
            "bound": np.asarray(orb["bound"]), "t0": ic["t0"], "r0": ic["r0"], "v0": ic["v0"], "outgoing_flux": ic["outgoing_flux"],
            "kept_flux": ic["kept_flux"], "R": ic["R"]}


def qi_energy_spectrum(ens: dict[str, Any], edges: Sequence[float]) -> dict[str, np.ndarray]:
    """dP/dE on the energy bins ``edges``: incoherent (the weights) and coherent (|sum a|^2 per bin, normalized to the
    incoherent total), and the bound and lost weights."""
    e = np.asarray(edges, float)
    good = ens["good"]
    p = ens["p"][good]
    E = 0.5 * np.sum(p * p, axis=1)
    w = ens["weight"][good]
    a = ens["a"][good]
    k = np.digitize(E, e) - 1
    inside = (k >= 0) & (k < e.size - 1)
    inc = np.bincount(k[inside], weights=w[inside], minlength=e.size - 1)[: e.size - 1]
    coh = np.zeros(e.size - 1)
    for b in range(e.size - 1):
        sel = inside & (k == b)
        if np.any(sel):
            coh[b] = abs(np.sum(a[sel])) ** 2
    if coh.sum() > 0:
        coh *= inc.sum() / coh.sum()
    de = np.diff(e)
    return {"E": 0.5 * (e[1:] + e[:-1]), "incoherent": inc / de, "coherent": coh / de,
            "bound_weight": float(np.sum(ens["weight"][ens["bound"]])), "unbound_weight": float(np.sum(w))}


# ------------------------------------------------------------------------------------------- quantum-light weights
def amplitude_quadrature(kind: str, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Nodes s >= 0 (field amplitude scale, <s^2> = 1: the mean intensity of the classical pulse) and weights (sum 1)
    of a driver's amplitude distribution: "coherent" (s = 1), "thermal" (I = s^2 exponential: Gauss-Laguerre in I),
    "bsv" (the amplitude a normal variable of variance 1: I = s^2 chi-square of one degree; Gauss-Hermite on the
    half-line folded)."""
    if kind == "coherent":
        return np.array([1.0]), np.array([1.0])
    if kind == "thermal":
        x, w = np.polynomial.laguerre.laggauss(int(n))
        return np.sqrt(x), w / w.sum()
    if kind == "bsv":
        x, w = np.polynomial.hermite_e.hermegauss(2 * int(n))
        pos = x > 0
        return x[pos], 2 * w[pos] / math.sqrt(2 * math.pi)
    raise ValueError("kind must be 'coherent', 'thermal' or 'bsv'")


def quantum_light_orbit_map(make_map: Callable[[float], np.ndarray], kind: str = "bsv", *, n: int = 24,
                            nodes: Optional[np.ndarray] = None, weights: Optional[np.ndarray] = None) -> dict[str, Any]:
    """The average sum_k w_k M(s_k) of a classical map M(s) = ``make_map(s)`` (any array: an orbit ensemble's momentum
    map, a yield) computed at the field scale s, over the driver's amplitude distribution (``kind``, or explicit
    ``nodes`` and ``weights``)."""
    if nodes is None:
        s, w = amplitude_quadrature(kind, n)
    else:
        s, w = np.asarray(nodes, float), np.asarray(weights, float)
    maps = [np.asarray(make_map(float(x))) for x in s]
    avg = sum(wk * m for wk, m in zip(w, maps))
    return {"map": avg, "nodes": s, "weights": w, "maps": maps}
