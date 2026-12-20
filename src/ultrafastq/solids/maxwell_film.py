# SPDX-License-Identifier: MIT
"""Maxwell propagation of the driver through a thin film with the SBE as its current.

**The field.**  One dimension, normal incidence: E along x, B along y, propagation along z, Gaussian atomic units,

    dE/dt = -c dB/dz - 4 pi J,      dB/dt = -c dE/dz,

on a Yee grid (E on the nodes and integer times, B on the half nodes and J at the half times) with c dt = S dz, S below
one (default 1/2: a dispersive medium makes the magic step S = 1 unstable).  The incident pulse enters through a
total-field/scattered-field boundary (so the field in front of it is the reflected field alone), and both ends are
open (first-order Mur conditions).  The transmitted field is recorded behind the film, the reflected field in front of the source.

**The medium** occupies the nodes of [z_film, z_film + d]; every node carries its own state, driven by the field at
that node, and returns the current density J at the half time steps:

* :class:`LorentzMedium`: P'' + gamma P' + omega_0^2 P = (omega_p^2 / 4 pi) E (auxiliary-differential-equation update,
  second order), the dielectric function eps(omega) = 1 + omega_p^2 / (omega_0^2 - omega^2 - i gamma omega): the
  closed-form check of the propagation (the slab's transmission, :func:`slab_transmission`);
* :class:`SBEMedium`: the velocity-gauge SBE of a crystal at every node (the exact unitary of H(k + A e) with the
  node's own vector potential, the relaxation in the band basis, ``n_sub`` sub-steps per field step), J = n_cell j
  with j the current per unit cell (``sbe.sbe_velocity_gauge``) and n_cell the cells per bohr^3.  The state lives at
  the half time steps, so the field at the integer step is the midpoint field of its update: the coupling is second
  order like the grid.

**Bookkeeping** (:func:`propagate_film`).  The fluences of the incident, transmitted and reflected fields
(c/4pi int E^2 dt per unit area) and the work the field does on the medium, int dt sum dz J E: their balance closes to
the discretization error.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

__all__ = ["C_AU", "LorentzMedium", "SBEMedium", "propagate_film", "slab_transmission"]

C_AU = 137.035999084


class LorentzMedium:
    """Lorentz oscillators at every node of the film (module docstring)."""

    def __init__(self, omega0: float, gamma: float, plasma_frequency: float):
        self.w0, self.g, self.wp2 = float(omega0), float(gamma), float(plasma_frequency) ** 2

    def start(self, n_nodes: int, dt: float) -> None:
        self.P = np.zeros(n_nodes)
        self.J = np.zeros(n_nodes)
        self.dt = float(dt)

    def step(self, E: np.ndarray) -> np.ndarray:
        """J at t + dt/2 from J at t - dt/2, P and E at t; then P at t + dt."""
        dt = self.dt
        self.J = ((1 - 0.5 * self.g * dt) * self.J + dt * (-(self.w0**2) * self.P + self.wp2 / (4 * np.pi) * E)) / (1 + 0.5 * self.g * dt)
        self.P = self.P + dt * self.J
        return self.J

    def epsilon(self, omega) -> np.ndarray:
        w = np.asarray(omega, float)
        return 1.0 + self.wp2 / (self.w0**2 - w**2 - 1j * self.g * w)


class SBEMedium:
    """The velocity-gauge SBE of a crystal at every node (module docstring).  ``model`` a ``TightBinding`` without
    off-diagonal position elements, its axis ``direction`` along the field, ``cell_density`` unit cells per bohr^3."""

    def __init__(self, model, *, cell_density: float, direction=None, n_k=32, k_points=None, k_weights=None, n_occupied: int = 1,
                 T2: Optional[float] = None, T1: Optional[float] = None, n_sub: int = 1):
        from .sbe import check_relaxation_times
        from .tight_binding import monkhorst_pack
        if getattr(model, "has_connection", False):
            raise ValueError("off-diagonal Wannier position elements are not supported in the film")
        check_relaxation_times(T2, T1)
        self.model = model
        e = np.zeros(model.dim) if direction is None else np.asarray(direction, float)
        if direction is None:
            e[0] = 1.0
        self.e = e / np.linalg.norm(e)
        if k_points is None:
            self.k, self.w = monkhorst_pack(model, n_k)
        else:
            self.k = np.atleast_2d(k_points)
            self.w = np.full(len(self.k), 1.0 / len(self.k))
        if k_weights is not None:
            self.w = np.asarray(k_weights, float) / float(np.sum(k_weights))
        self.n_occ, self.T1, self.T2 = int(n_occupied), T1, T2
        self.n_cell, self.n_sub = float(cell_density), int(n_sub)

    def start(self, n_nodes: int, dt: float) -> None:
        m = self.model
        _, V = m.bands(self.k)
        occ = np.zeros(m.n_bands)
        occ[: self.n_occ] = 1.0
        self.occ = occ
        rho0 = np.einsum("kab,b,kcb->kac", V, occ, V.conj())
        self.rho = np.repeat(rho0[None], n_nodes, axis=0)                  # (nodes, k, b, b), at the half steps
        self.A = np.zeros(n_nodes)                                         # the vector potential at the half steps
        self.dt = float(dt)

    def _current(self, rho: np.ndarray, A: np.ndarray) -> np.ndarray:
        m = self.model
        out = np.empty(rho.shape[0])
        for i in range(rho.shape[0]):
            v = np.einsum("d,kdab->kab", self.e, m.grad_H(self.k + A[i] * self.e))
            out[i] = -float(np.real(np.einsum("k,kab,kba->", self.w, rho[i], v)))
        return out

    def step(self, E: np.ndarray) -> np.ndarray:
        """rho and A from t - dt/2 to t + dt/2 with the field E(t) of every node; returns J(t + dt/2)."""
        m = self.model
        h = self.dt / self.n_sub
        for i in range(E.size):
            A0 = self.A[i]
            r = self.rho[i]
            for s in range(self.n_sub):
                Am = A0 - E[i] * h * (s + 0.5)
                Em, Vm = m.bands(self.k + Am * self.e)
                U = (Vm * np.exp(-1j * Em * h)[:, None, :]) @ np.conj(np.swapaxes(Vm, -1, -2))
                r = U @ r @ np.conj(np.swapaxes(U, -1, -2))
                if self.T2 is not None or self.T1 is not None:
                    rb = np.conj(np.swapaxes(Vm, -1, -2)) @ r @ Vm
                    if self.T2 is not None:
                        off = ~np.eye(m.n_bands, dtype=bool)
                        rb[:, off] *= np.exp(-h / float(self.T2))
                    if self.T1 is not None:
                        dg = np.einsum("kbb->kb", rb)
                        idx = np.arange(m.n_bands)
                        rb[:, idx, idx] = self.occ + (dg - self.occ) * np.exp(-h / float(self.T1))
                    r = Vm @ rb @ np.conj(np.swapaxes(Vm, -1, -2))
            self.rho[i] = r
            self.A[i] = A0 - E[i] * self.dt
        return self.n_cell * self._current(self.rho, self.A)


def propagate_film(medium, incident: Callable, t_end: float, *, thickness: float, dz: float, margin: int = 20,
                   courant: float = 0.5, record_layers: bool = False) -> dict:
    """The incident pulse ``incident(t)`` (the field at the film's front face in vacuum, travelling +z) through a film of
    ``thickness`` (bohr) on a grid of spacing ``dz`` with c dt = ``courant`` dz (below one: a dispersive medium makes the
    magic step c dt = dz unstable; the vacuum dispersion of the grid is then (k dz)^2 (1 - S^2) / 24 in the phase, and the
    Mur conditions are first order), until ``t_end`` (a.u.).  Returns t, the incident, transmitted and reflected fields
    (the transmitted recorded ``margin`` nodes behind the film and shifted back to the front face, the reflected
    ``margin`` nodes in front of the source and shifted to the front face), the current of the nodes (with
    ``record_layers``) and the energy bookkeeping."""
    dz = float(dz)
    S = float(courant)
    dt = S * dz / C_AU
    n_film = max(int(round(float(thickness) / dz)), 1)
    i_src = int(margin) + 2
    i_f0 = i_src + int(margin)
    i_f1 = i_f0 + n_film                                             # film nodes i_f0 .. i_f1 - 1
    i_tr = i_f1 + int(margin)
    N = i_tr + int(margin) + 2
    E = np.zeros(N)
    B = np.zeros(N - 1)                                              # B[i] at node i + 1/2
    n_t = int(np.ceil(float(t_end) / dt)) + 1
    t = np.arange(n_t) * dt
    medium.start(n_film, dt)
    mur = (S - 1.0) / (S + 1.0)

    def e_inc(i, tt):                                                # the incident field at node i (front face: node i_f0)
        return float(incident(tt - (i - i_f0) * dz / C_AU))

    rec_t, rec_r, rec_i = np.zeros(n_t), np.zeros(n_t), np.zeros(n_t)
    work = 0.0
    layers = [] if record_layers else None
    J = np.zeros(n_film)
    for n in range(n_t):
        tn = n * dt
        rec_t[n] = E[i_tr]
        rec_r[n] = E[i_src - int(margin)]
        rec_i[n] = e_inc(i_f0, tn)
        Ef = E[i_f0:i_f1].copy()
        J_new = medium.step(Ef)                                      # J(t + dt/2) from the field at t
        work += float(np.sum(0.5 * (J + J_new) * Ef)) * dz * dt
        J = J_new
        if layers is not None:
            layers.append(J.copy())
        B -= S * (E[1:] - E[:-1])                                     # B to t + dt/2
        B[i_src - 1] += S * e_inc(i_src, tn)                          # TF/SF: B at i_src - 1/2 sees the scattered field
        E0_old, E1_old, EN_old, EM_old = E[0], E[1], E[-1], E[-2]
        E[1:-1] -= S * (B[1:] - B[:-1])                               # E to t + dt
        E[i_src] += S * e_inc(i_src - 0.5, tn + 0.5 * dt)             # the incident B (= E for +z) at i_src - 1/2
        E[i_f0:i_f1] -= 4 * np.pi * dt * J
        E[0] = E1_old + mur * (E[1] - E0_old)                         # first-order Mur (exact at S = 1)
        E[-1] = EM_old + mur * (E[-2] - EN_old)
    shift_t = (i_tr - i_f0) * dz / C_AU
    shift_r = (i_f0 - (i_src - int(margin))) * dz / C_AU
    T = np.interp(t, t - shift_t, rec_t, left=0.0, right=0.0)
    R = np.interp(t, t - shift_r, rec_r, left=0.0, right=0.0)
    flu = C_AU / (4 * np.pi) * dt
    out = {"t": t, "incident": rec_i, "transmitted": T, "reflected": R, "dz": dz, "dt": dt, "courant": S, "n_film_nodes": n_film,
           "fluence": {"incident": flu * float(np.sum(rec_i**2)), "transmitted": flu * float(np.sum(rec_t**2)),
                       "reflected": flu * float(np.sum(rec_r**2)), "work_on_medium": work}}
    if layers is not None:
        out["layer_current"] = np.array(layers)
    return out


def slab_transmission(eps, omega, thickness: float):
    """The field transmission of a slab of dielectric function ``eps`` (at the angular frequencies ``omega``) and
    ``thickness`` at normal incidence, referred to the same plane as the incident field: t = e^{-i k d}
    4 n e^{i n k d} / [(n + 1)^2 - (n - 1)^2 e^{2 i n k d}], k = omega / c (the time dependence e^{-i omega t})."""
    w = np.asarray(omega, float)
    n = np.sqrt(np.asarray(eps, complex))
    n = np.where(n.imag < 0, -n, n)
    k = w / C_AU
    d = float(thickness)
    return np.exp(-1j * k * d) * 4 * n * np.exp(1j * n * k * d) / ((n + 1) ** 2 - (n - 1) ** 2 * np.exp(2j * n * k * d))
