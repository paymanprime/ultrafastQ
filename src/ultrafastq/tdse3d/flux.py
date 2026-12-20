# SPDX-License-Identifier: MIT
"""Photoelectron spectra on the irECS grid: tSURFF, iSURF, window operators and partial-wave channels.

:mod:`~ultrafastq.tdse3d.irecs` absorbs the outgoing electrons by exterior complex scaling; this module turns the
inner-region solution into spectra.

* :func:`irecs_surface_run` -- the propagation of :class:`~ultrafastq.tdse3d.irecs.ECSVelocityAtom` with a surface
  record at a radius R of the unscaled region (an element boundary): phi_l(R), d phi_l/dr(R) (the average of the two
  elements that meet at R) and A(t) at every step, in the record format of :func:`~ultrafastq.tdse3d.tsurff.
  tsurff_spectrum`.  The potential must vanish beyond R (``potentials.TruncatedPotential``), as for tSURFF on the
  Numerov grid (Tao and Scrinzi, New J. Phys. 14, 013021 (2012); on irECS: Scrinzi, New J. Phys. 14, 085008 (2012)).
* :func:`isurf_spectrum` -- tSURFF up to the end of the pulse plus the field-free remainder in closed form
  (Morales, Bredtmann and Patchkovskii, J. Phys. B 49, 245001 (2016)): after the pulse phi(t) = exp(-iH(t - T)) phi(T),
  and the time integral of the flux to infinity is the resolvent, int_T^inf e^{iE(t - T)} phi(t) dt = i (E - H)^{-1}
  phi(T).  With exterior complex scaling the resolvent of the scaled Hamiltonian is regular at every real E > 0, so one
  linear solve per energy and partial wave replaces the long post-pulse propagation that slow electrons need.
* :func:`partial_wave_spectrum` -- the angle-integrated spectrum resolved by the photoelectron's angular momentum
  (the channels of a one-electron atom; ionic channels need many-electron cores).
* :func:`window_spectrum` -- the window operator of Schafer and Kulander (Phys. Rev. A 42, 5794 (1990)),
  P(E) = <phi| gamma^4 / ((H - E)^4 + gamma^4) |phi>, for states on an unscaled box (theta = 0): spectra without a
  surface, for checks and for bound-state populations.

The first-order check: for a weak pulse the spectrum is sigma(omega) |E(omega)|^2 / (4 pi^2 alpha omega) with the
cross-section of the same (truncated) potential from :func:`~ultrafastq.tdse3d.continuum.photoionization_cross_section`.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from .fedvr import _gauss_lobatto, _lobatto_derivative

__all__ = ["irecs_surface_run", "isurf_spectrum", "partial_wave_spectrum", "window_spectrum", "surface_values"]


def _boundary_index(basis: Any, R: float) -> int:
    zr = np.real(basis.z)
    a = int(np.argmin(np.abs(zr - float(R))))
    if abs(zr[a] - float(R)) > 1e-9 or not basis.inner[a]:
        raise ValueError("the surface must be a node of the unscaled region (an element boundary below R0)")
    n = basis.order
    if (a + 1) % (n - 1) != 0:
        raise ValueError("the surface must be an element boundary")
    return a


def surface_values(basis: Any, phi: np.ndarray, R: float) -> tuple[np.ndarray, np.ndarray]:
    """phi_l(R) and d phi_l/dr(R) of the partial waves ``phi`` (channels, N) at the element boundary R: values from the
    node, derivatives from the Lagrange polynomials of the two elements that meet at R, averaged."""
    a = _boundary_index(basis, R)
    n = basis.order
    x, _ = _gauss_lobatto(n)
    D = _lobatto_derivative(x)
    zr = np.real(basis.z)
    sq = np.sqrt(basis.W)
    vals = phi[:, a] / sq[a]
    ders = []
    for idx, row in ((np.arange(a - (n - 1), a + 1), n - 1), (np.arange(a, a + n), 0)):
        if idx[0] < -1 or idx[-1] >= basis.n or not np.all(basis.inner[np.clip(idx, 0, None)] | (idx == a)):
            continue
        f = np.zeros((phi.shape[0], n), complex)
        r_nodes = np.zeros(n)
        for j, i in enumerate(idx):
            if i < 0:                                           # the node at r = 0 (dropped: phi = 0)
                continue
            f[:, j] = phi[:, i] / sq[i]
            r_nodes[j] = zr[i]
        h = 0.5 * (r_nodes[-1] - r_nodes[0])
        ders.append(f @ D[row, :] / h)
    if not ders:
        raise ValueError("no element of the unscaled region ends at R")
    return vals, sum(ders) / len(ders)


def irecs_surface_run(atom: Any, pulse: Any, R: float, *, dt: float = 0.05, pts_per_cycle: int = 100, post_time: float = 0.0) -> dict[str, Any]:
    """:meth:`ECSVelocityAtom.run` with a surface record at ``R`` at every step (the module docstring).  Returns the
    final state ``phi``, the record (``R``, ``t``, ``phi``, ``dphi``, ``A``, ``m``, ``l_values``, ``c``, ``gauge``) and
    the time of the last step."""
    from .fedvr import _band_cn_sweep, _band_lu
    bs = atom.basis
    _boundary_index(bs, R)
    omega = float(pulse.omega)
    T_end = 2 * np.pi * pulse.n_cycles / omega + float(post_time)
    n_t = int(round(pulse.n_cycles * pts_per_cycle * T_end / (2 * np.pi * pulse.n_cycles / omega)))
    sample = T_end / n_t
    n_sub = int(np.ceil(sample / float(dt) - 1e-9))
    h = sample / n_sub
    w = bs.bandwidth
    a = 0.25 * h
    Hb = np.array([bs.band(H) for H in atom.H])
    LU = 1j * a * Hb
    LU[:, :, w] += 1.0
    for l in range(LU.shape[0]):
        _band_lu(LU[l], w)
    if atom.phi_init is None:
        raise ValueError("the atom was built with n_bound = 0: no initial state")
    phi = np.zeros((len(atom.l_values), bs.n), complex)
    phi[atom.l_init - abs(atom.m)] = atom.phi_init
    ts: list[float] = []
    vals: list[np.ndarray] = []
    ders: list[np.ndarray] = []
    As: list[float] = []

    def rec(tt: float) -> None:
        v, d = surface_values(bs, phi, R)
        ts.append(tt)
        vals.append(v)
        ders.append(d)
        As.append(float(pulse.vector_potential(np.array([tt]))[0]) if tt <= pulse.tau else 0.0)
    rec(0.0)
    n_steps = n_t * n_sub
    for s in range(n_steps):
        tm = (s + 0.5) * h
        _band_cn_sweep(phi, LU, Hb, a, w)
        A = float(pulse.vector_potential(np.array([tm]))[0]) if tm <= pulse.tau else 0.0
        if A != 0.0:
            phi = atom._expv(phi, -1j * h * A)
        _band_cn_sweep(phi, LU, Hb, a, w)
        rec((s + 1) * h)
    record = {"R": float(R), "t": np.array(ts), "phi": np.array(vals), "dphi": np.array(ders), "A": np.array(As),
              "m": int(atom.m), "l_values": np.array(atom.l_values), "c": np.array(atom.c), "gauge": "velocity"}
    return {"phi": phi, "record": record, "T": float(n_steps * h), "dt": h}


def isurf_spectrum(atom: Any, run: dict[str, Any], energies: Sequence[float], *, n_theta: int = 48,
                   angles: Optional[Sequence[float]] = None) -> dict[str, Any]:
    """tSURFF over the record of ``run`` (:func:`irecs_surface_run`, which should end after the pulse) plus the
    field-free remainder from the resolvent of the scaled Hamiltonian (the module docstring).  Returns the spectrum of
    :func:`~ultrafastq.tdse3d.tsurff.tsurff_spectrum` with ``amplitude_tsurff`` (the record alone), ``amplitude_post``
    (the remainder) and the partial-wave amplitudes ``a_l`` (k, channels) of the total."""
    from scipy.special import sph_harm_y, spherical_jn

    from .tsurff import _angle_nodes, _assemble, tsurff_spectrum
    rec = run["record"]
    R, T = float(rec["R"]), float(rec["t"][-1])
    if abs(rec["A"][-1]) > 1e-12:
        raise ValueError("the record must end after the pulse (A = 0)")
    E = np.asarray(energies, float)
    k = np.sqrt(2 * E)
    base = tsurff_spectrum(rec, E, n_theta=n_theta, angles=angles)
    bs = atom.basis
    lv = np.asarray(rec["l_values"], int)
    t = np.asarray(rec["t"], float)
    A = np.asarray(rec["A"], float)
    intA_T = float(np.sum(0.5 * (A[1:] + A[:-1]) * np.diff(t)))
    phiT = run["phi"]
    # resolvent surface terms: chi_l = (E - H_l)^-1 phi_l(T), per energy and channel
    X = np.zeros((E.size, lv.size), complex)
    Y = np.zeros((E.size, lv.size), complex)
    I_N = np.eye(bs.n)
    for il in range(lv.size):
        Hl = atom.H[il]
        for ie, e in enumerate(E):
            chi = np.linalg.solve(e * I_N - Hl, phiT[il])
            v, d = surface_values(bs, chi[None, :], R)
            X[ie, il] = -0.5 * (d[0] / R - v[0] / R**2)
            Y[ie, il] = v[0] / (2 * R)
    J = spherical_jn(lv[None, :], k[:, None] * R)
    Jp = spherical_jn(lv[None, :], k[:, None] * R, derivative=True) * k[:, None]
    pref = 1j * (2 * np.pi) ** -1.5 * 4 * np.pi * R**2
    radial_post = pref * 1j * (J * X + Jp * Y)                       # (n_k, L): the remainder's partial-wave factors
    x, gw = _angle_nodes(n_theta, angles)
    theta = np.arccos(x)
    m = int(rec["m"])
    post = np.zeros((E.size, theta.size), complex)
    for it, th in enumerate(theta):
        Ylm = np.array([sph_harm_y(int(l), m, th, 0.0) for l in lv]) * (-1j) ** lv
        phase = np.exp(1j * (0.5 * k**2 * T + k * np.cos(th) * intA_T))
        post[:, it] = phase * (radial_post @ Ylm)
    b = base["amplitude"] + post
    out = _assemble(E, k, x, theta, gw, b, R, {})
    out["amplitude_tsurff"] = base["amplitude"]
    out["amplitude_post"] = post
    # partial-wave amplitudes of the total by projection on Y_lm (Gauss-Legendre nodes only)
    if gw is not None:
        Yt = np.array([[sph_harm_y(int(l), m, th, 0.0) for l in lv] for th in theta])   # (n_theta, L)
        out["a_l"] = 2 * np.pi * (b * gw[None, :]) @ np.conj(Yt)                         # (n_k, L)
    return out


def partial_wave_spectrum(spec: dict[str, Any], l_values: Sequence[int]) -> dict[str, np.ndarray]:
    """The angle-integrated spectrum per photoelectron angular momentum, k |a_l(k)|^2, from the partial-wave
    amplitudes of :func:`isurf_spectrum`; their sum is the angle-integrated dP/dE."""
    a = np.asarray(spec["a_l"])
    k = np.asarray(spec["k"])
    per_l = k[:, None] * np.abs(a) ** 2
    return {"l": np.asarray(l_values, int), "dPdE_l": per_l, "dPdE": per_l.sum(axis=1)}


def window_spectrum(H: np.ndarray, phi: np.ndarray, energies: Sequence[float], gamma: float) -> dict[str, np.ndarray]:
    """Schafer and Kulander's window operator of order n = 2 on a Hermitian (unscaled) Hamiltonian ``H`` (dense, one
    partial wave): P(E) = gamma^4 || (H - E - gamma e^{3i pi/4})^-1 (H - E - gamma e^{i pi/4})^-1 phi ||^2, the
    probability in a window of width about 2 gamma around E; ``density`` divides by the window's integral
    pi gamma / sqrt(2)."""
    H = np.asarray(H)
    v = np.asarray(phi, complex)
    I_N = np.eye(H.shape[0])
    vals = []
    for e in np.asarray(energies, float):
        y = np.linalg.solve(H - (e + gamma * np.exp(0.25j * np.pi)) * I_N, v)
        y = np.linalg.solve(H - (e + gamma * np.exp(0.75j * np.pi)) * I_N, y)
        vals.append(float(gamma**4 * np.real(np.vdot(y, y))))
    P = np.array(vals)
    return {"energies": np.asarray(energies, float), "P": P, "density": P * np.sqrt(2.0) / (np.pi * gamma)}
