# SPDX-License-Identifier: MIT
"""Photoelectron spectra of the strong-field approximation with rescattering.

Linear polarization along z, length gauge, atomic units. The electron starts in a hydrogen-like s state with ionization
potential Ip (kappa = sqrt(2 Ip)). Its dipole matrix element with a plane wave of kinetic momentum v is the hydrogenic one,
scaled with kappa:

    d_z(v) = i 2^{7/2} kappa^{5/2} v_z / (pi (v^2 + kappa^2)^3).

The vector potential is A(t) = -int E, with A(t_end) = 0, so the measured momentum p is the canonical one. The action is

    S_v(t) = int_0^t [ (v + A)^2 / 2 + Ip ] dtau.

**Direct electrons:**

    M0(p) = -i int dt E(t) d_z(p + A(t)) exp(i S_p(t)).

**Rescattered electrons** (improved SFA). First order in the core potential V. The intermediate momentum k is replaced by
its saddle, the stationary point of the excursion action between ionization at t' and rescattering at t:

    M1(p) = - int dt int_{t - tau_max}^{t} dt' (2 pi / (i tau))^{3/2} V(p - k_s) E(t') d_z(k_s + A(t'))
            exp(i [S_p(t) - Phi(t, t')]),      tau = t - t',

where k_s = -(Int A(t) - Int A(t')) / tau, and the excursion action is
Phi = -(Delta Int A)^2 / (2 tau) + (Delta Int A^2) / 2 + Ip tau (Int A and Int A^2 are running integrals).

The core is a Yukawa potential, V(r) = -Z exp(-r / a) / r, with V(q) = (2 pi)^-3 int e^{-i q.r} V(r) d^3r = -Z / (2 pi^2
(q^2 + a^-2)). The screening a and the excursion window tau_max are model parameters. ``core=`` takes the Tong-Lin
potential of the 3D TDSE instead (:func:`tong_lin_form_factor`): in the photoelectron and bunching runs the first-Born
plateau of argon stayed about ten times below the 3D TDSE's even with the 3D TDSE's own potential, and 100-300 times
below with the Yukawa core of unit charge. Rescattering at the instant of birth is excluded: the window starts one time
step after it.

**The zero-range core** (``core="zero_range"``): V(q) = -Z a^2 / (2 pi^2) at every q, the Yukawa core's q -> 0 limit
(the contact potential with the same volume integral; the model of the backscattered plateau of Becker, Lohr & Kleber,
J. Phys. B 27, L325 (1994)). The inner integral then does not depend on the final momentum, so M1 costs as much as M0.
Without the weight that the Yukawa transform puts on small momentum transfers, the soft forward rescattering no longer
dominates low energies: a depleted shot's rescattered density is a plateau from low energies to its end, as the orbit
model of ``strong_field.electron_clamp`` assumes. With the Yukawa core it rises at low energies by up to four decades
above the plateau in hydrogen shots above about 0.5 I_sat at 800 nm, and the scale-free end of a single shot stops in
that rise (the electron clamp of the photoelectron and bunching runs).

**Spectrum:** the energy-angle density dP / dE dOmega = p |M0 + M1|^2. Direct electrons alone end near 2 Up and the
rescattered plateau near 10 Up. :func:`classical_cutoffs` gives both ends for the same pulse from the simple-man
model: direct E = A(t0)^2 / 2, backscattered E = (A(t0) - 2 A(t1))^2 / 2 at the first returns t1.

**Time grid.** Two conditions on the uniform step dt:
* the phase curvature (the local-frequency Filon rule linearizes the phase on each step): curvature x dt^2 <= 0.5,
  checked for the rescattering integrals (a ``ValueError`` names the number of points needed);
* the alias condition: the integrand's largest local frequency, (sqrt(2 E) + A_max)^2 / 2 + Ip, stays
  below 2 pi / dt. Above the energy where it reaches 2 pi / dt (:func:`alias_onset_energy`) the linearized phase
  restarts at every node in step with the carrier of the integrand, and the spectrum carries images of the plateau at
  about n 2 pi / dt (direct and rescattered amplitudes alike), up to the plateau's own level. They move with dt and
  vanish when it is refined. Found in the electron clamp of the photoelectron and bunching runs, where they set the single-shot
  ends; the rule that the time step resolves the phase curvature does not exclude them. An energy grid beyond the
  alias-free energy (with a 10 % margin) runs as asked, with an :class:`SFAAliasWarning` and ``alias["ok"]`` False;
  :func:`alias_free_points` gives the number of time points that is free of images up to a stated energy.
"""
from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np

__all__ = ["vector_potential", "classical_cutoffs", "sfa_photoelectron_amplitudes", "ati_comb_phase", "plateau_end",
           "SFAAliasWarning", "alias_onset_energy", "alias_free_points", "tong_lin_form_factor"]

ALIAS_MARGIN = 1.1          # 2 pi / dt at least 10 % above the largest local frequency of the integrand


class SFAAliasWarning(UserWarning):
    """An SFA energy grid beyond the alias-free energy of the time step (see the module docstring, Time grid)."""


def alias_onset_energy(dt: float, A_max: float, Ip: float, margin: float = 1.0) -> float:
    """The energy above which the time step ``dt`` aliases the spectrum: (sqrt(2 E) + A_max)^2 / 2 + Ip = 2 pi /
    (margin dt). 0 when even E = 0 lies beyond it."""
    rate = 2 * np.pi / (float(margin) * float(dt)) - float(Ip)
    if rate <= 0:
        return 0.0
    p = math.sqrt(2 * rate) - float(A_max)
    return 0.5 * p * p if p > 0 else 0.0


def alias_free_points(duration: float, A_max: float, Ip: float, e_max: float, margin: float = ALIAS_MARGIN) -> int:
    """The number of uniform time points over ``duration`` whose step keeps the spectrum free of alias images up to
    ``e_max`` (with ``margin`` on the largest local frequency (sqrt(2 e_max) + A_max)^2 / 2 + Ip)."""
    omega_max = 0.5 * (math.sqrt(2 * float(e_max)) + float(A_max)) ** 2 + float(Ip)
    return int(np.ceil(float(duration) * float(margin) * omega_max / (2 * np.pi))) + 1


def vector_potential(field: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A(t) = -int_0^t E, shifted so that A(t_end) = 0 (trapezoid rule)."""
    E = np.asarray(field, float)
    t = np.asarray(t, float)
    A = -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * np.diff(t))])
    return A - A[-1]


def _backscattered_energies(A: np.ndarray, IA: np.ndarray, t: np.ndarray, i: int, j1: int, interpolate: bool = True) -> tuple:
    """The backscattered energies (A(t0) - 2 A(t1))^2 / 2 of the electron born at rest at the sample ``i`` and its
    return times t1, for the returns before the sample ``j1``: the zeros of x(t) = int_{t0}^{t} (A - A(t0)) (``IA`` is
    the running integral of ``A``). With ``interpolate`` each zero is located by linear interpolation between the two
    samples that bracket the change of sign, with A interpolated to the same time, and the energies carry an error of
    second order in the time step; without it the return is read at the sample before the change of sign, which
    leaves an error of first order (0.5 % of 10 Up at 300 points per cycle)."""
    x = IA[i + 1:j1] - IA[i] - A[i] * (t[i + 1:j1] - t[i])
    s = np.sign(x)
    cross = np.nonzero(s[1:] * s[:-1] < 0)[0]
    if cross.size == 0:
        return np.empty(0), np.empty(0)
    r = i + 1 + cross
    if not interpolate:
        return 0.5 * (A[i] - 2 * A[r]) ** 2, t[r]
    f = x[cross] / (x[cross] - x[cross + 1])                 # the zero lies at t[r] + f (t[r + 1] - t[r])
    a1 = A[r] + f * (A[r + 1] - A[r])
    return 0.5 * (A[i] - 2 * a1) ** 2, t[r] + f * (t[r + 1] - t[r])


def classical_cutoffs(field: np.ndarray, t: np.ndarray, *, max_return_cycles: float = 1.5, omega: Optional[float] = None,
                      interpolate: bool = False) -> dict:
    """Simple-man cutoffs of the pulse: the largest direct energy max A(t0)^2/2 and the largest backscattered energy
    (A(t0) - 2 A(t1))^2 / 2 over birth times t0 and the electron's returns t1 to the core (x(t1) = 0 with
    x(t) = int_{t0}^{t} (A - A(t0))), within ``max_return_cycles`` after birth. Also Up of the peak field.

    By default each return is read at the time sample before x changes sign, so the backscattered end carries an error
    of first order in the time step (an 8-cycle pulse at 800 nm on 300 points per cycle: 9.970 Up against 9.981 Up;
    16 cycles: 9.948 against 9.998). ``interpolate=True`` locates each return between the two samples and interpolates
    A there (second order in the step), as the orbit model of ``strong_field.electron_clamp`` does."""
    t = np.asarray(t, float)
    A = vector_potential(field, t)
    dt = np.diff(t)
    IA = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * dt)])
    E0 = float(np.max(np.abs(field)))
    if omega is None:
        up, window = float("nan"), len(t)                  # without the carrier: all returns, Up undefined
    else:
        up = E0**2 / (4 * omega**2)
        window = int(round(max_return_cycles * 2 * np.pi / omega / float(np.mean(dt))))
    e_dir = float(np.max(0.5 * A**2))
    e_res = 0.0
    for i in range(len(t) - 2):
        e, _ = _backscattered_energies(A, IA, t, i, min(len(t), i + window), interpolate)
        if e.size:
            e_res = max(e_res, float(np.max(e)))
    return {"direct_end": e_dir, "rescattered_end": e_res, "up_peak": up, "peak_field": E0}


def _dipole_z(vz, v2, kappa):
    return 1j * 2**3.5 * kappa**2.5 * vz / (np.pi * (v2 + kappa**2) ** 3)


def _local_filon_weights(Phi: np.ndarray, Om: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Weights w (n, N) with sum_k w[:, k] g_k approximating int g(t) exp(i Phi(t)) dt for g linear between the nodes:
    on each step the phase is linearized at its left node, Phi ~ Phi_k + Om_k (t - t_k), with the instantaneous rate
    Om_k = dPhi/dt (local-frequency Filon). The rate may oscillate (the p.A term); the error is of order Phi'' h^2."""
    h = float(t[1] - t[0])
    u = Om[:, :-1] * h
    eu = np.exp(1j * u)
    small = np.abs(u) < 1e-3
    us = np.where(small, 1.0, u)
    I0 = np.where(small, h * (1 + 0.5j * u - u**2 / 6), (eu - 1) / (1j * us / h))
    I1 = np.where(small, h * h * (0.5 + 1j * u / 3 - u**2 / 8), h * eu / (1j * us / h) + (eu - 1) / (us / h) ** 2)
    ek = np.exp(1j * Phi[:, :-1])
    w = np.zeros(Phi.shape, complex)
    w[:, :-1] += ek * (I0 - I1 / h)
    w[:, 1:] += ek * (I1 / h)
    return w


def _filon_weights(Omega: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Weights w (n, N) with sum_k w[:, k] g_k = int g(t) exp(i Omega t) dt exactly for g linear between the nodes of
    the uniform grid t (Filon). Used for the fast phase (p^2/2 + Ip) t of the final state, which a node sum would alias."""
    Om = np.asarray(Omega, float)[:, None]
    h = float(t[1] - t[0])
    u = Om * h
    eu = np.exp(1j * u)
    small = np.abs(u) < 1e-3
    us = np.where(small, 1.0, u)
    I0 = np.where(small, h * (1 + 0.5j * u - u**2 / 6), (eu - 1) / (1j * us / h))
    I1 = np.where(small, h * h * (0.5 + 1j * u / 3 - u**2 / 8), h * eu / (1j * us / h) + (eu - 1) / (us / h) ** 2)
    ek = np.exp(1j * Om * t[None, :])
    w = np.zeros((Om.shape[0], t.size), complex)
    w[:, :-1] += ek[:, :-1] * (I0 - I1 / h)
    w[:, 1:] += ek[:, :-1] * (I1 / h)
    return w


def _full_window_returns(t, A, IA, IA2, Ea, Ip, kappa, W, block_elements=400_000):
    """sum_j G w over the full excursion window (W points before t_i) for every i >= W, in blocks of rows: the inner
    integral of the zero-range core (the same terms as the per-time loop; the factor (2 pi / (i tau))^{3/2} depends on
    i - j alone and is computed once)."""
    n = t.size
    out = np.zeros(max(n - W, 0), complex)
    if n <= W:
        return out
    dt = float(t[1] - t[0])
    k = np.arange(W)
    tau = (W - k) * dt                                           # t_i - t_j for j = i - W + k
    pref = (2 * np.pi / (1j * tau)) ** 1.5
    B = max(1, int(block_elements) // W)
    for i0 in range(W, n, B):
        i = np.arange(i0, min(i0 + B, n))
        J = i[:, None] - W + k[None, :]
        dIA = IA[i][:, None] - IA[J]
        ks = -dIA / tau[None, :]
        phi = -0.5 * dIA**2 / tau[None, :] + 0.5 * (IA2[i][:, None] - IA2[J]) + Ip * tau[None, :]
        vk = ks + A[J]
        G = pref[None, :] * Ea[J] * _dipole_z(vk, vk**2, kappa)
        w = _local_filon_weights(-phi, 0.5 * vk**2 + Ip, t[:W])
        out[i - W] = np.sum(G * w, axis=1)
    return out


def tong_lin_form_factor(q2: np.ndarray, params, screening: float = 1.0) -> np.ndarray:
    """V(q) = (2 pi)^-3 int exp(-i q.r) V(r) d^3r of the Tong-Lin potential
    V(r) = -[Zc + a1 exp(-a2 r) + a3 r exp(-a4 r) + a5 exp(-a6 r)] / r, with its Coulomb tail Zc / r screened at
    ``screening`` (as the Yukawa core): -(1 / 2 pi^2) [Zc / (q^2 + s^-2) + a1 / (q^2 + a2^2) + a5 / (q^2 + a6^2)
    + 2 a3 a4 / (q^2 + a4^2)^2], at q^2 = ``q2``. With a1 = a3 = a5 = 0 it is the Yukawa core of charge Zc."""
    Zc, a1, a2, a3, a4, a5, a6 = (float(v) for v in params)
    q2 = np.asarray(q2, float)
    return -(Zc / (q2 + 1.0 / screening**2) + a1 / (q2 + a2**2) + a5 / (q2 + a6**2) + 2 * a3 * a4 / (q2 + a4**2) ** 2) / (2 * np.pi**2)


def sfa_photoelectron_amplitudes(field: np.ndarray, t: np.ndarray, Ip: float, energies: np.ndarray, angles: np.ndarray, *,
                                 rescattering: bool = True, screening: float = 1.0, Z: float = 1.0,
                                 max_excursion: Optional[float] = None, omega: Optional[float] = None,
                                 rate_model: Optional[str] = None, core=None, chunk: Optional[int] = None) -> dict:
    """Direct and rescattered SFA amplitudes on the grid of final ``energies`` (a.u.) and ``angles`` (rad, from the
    polarization axis); see the module docstring. ``max_excursion`` (a.u. of time; default one optical cycle when
    ``omega`` is given, else the whole pulse) limits the excursion time. ``rate_model`` (e.g. ``"adk"``, ``"ppt_p"``)
    depletes the ground state: the ionization at the birth time (t for direct, t' for rescattered electrons) is weighted
    by the survival amplitude a = exp(-1/2 int Gamma) of ``semiclassical.sfa.ground_state_survival``. ``core``: the
    rescattering potential; None for the Yukawa core (``Z``, ``screening``), or a model potential with the Tong-Lin
    parameters (``tdse3d.TongLin``: ``params`` = Zc, a1..a6), whose transform is :func:`tong_lin_form_factor` with the
    Coulomb tail screened at ``screening`` (the potential of the 3D TDSE), or ``"zero_range"``: the contact potential
    with the volume integral of the Yukawa core, V(q) = -Z ``screening``^2 / (2 pi^2) at every q. ``chunk``: the number
    of energies per block of final momenta (all at once by default), which bounds the memory of the time-by-momentum
    arrays to about 15 x 16 bytes x chunk x n_t x n_theta; the result does not depend on it beyond rounding (to the last
    bit where NumPy's vector kernels round every block alike; on a CPU with AVX-512, blocks aligned differently in
    memory differ by up to about 1e-14 of the largest amplitude).

    Returns M0, M1 and M (shape (n_E, n_theta)), the density p|M|^2, the grids, and ``alias``: the energy where the
    time step starts to alias the spectrum (``onset_energy``), the alias-free energy with the 10 % margin
    (``free_up_to``), whether the energy grid stays below it (``ok``; otherwise an :class:`SFAAliasWarning`), and the
    number of time points that would (``points_needed``)."""
    t = np.asarray(t, float)
    E = np.asarray(field, float)
    dt = float(np.mean(np.diff(t)))
    if not np.allclose(np.diff(t), dt, rtol=1e-9, atol=0):
        raise ValueError("the time grid must be uniform")
    A = vector_potential(E, t)
    kappa = math.sqrt(2.0 * Ip)
    en = np.asarray(energies, float)
    th = np.asarray(angles, float)
    if np.any(en <= 0):
        raise ValueError("energies must be positive")
    A_max = float(np.max(np.abs(A)))
    free = alias_onset_energy(dt, A_max, Ip, ALIAS_MARGIN)
    alias = {"onset_energy": alias_onset_energy(dt, A_max, Ip), "free_up_to": free, "ok": bool(en.max() <= free),
             "points_needed": alias_free_points(t[-1] - t[0], A_max, Ip, float(en.max()))}
    if not alias["ok"]:
        warnings.warn(f"energies up to {en.max():.3g} a.u. exceed the alias-free energy {free:.3g} a.u. of this time step "
                      f"({t.size} points; {alias['points_needed']} keep the spectrum free of alias images up to the top of the grid)",
                      SFAAliasWarning, stacklevel=2)
    IA = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * dt)])
    IA2 = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] ** 2 + A[:-1] ** 2) * dt)])
    a_ion = np.ones_like(t)
    if rate_model is not None:
        from .sfa import ground_state_survival
        a_ion = np.asarray(ground_state_survival(t, E, Ip, rate_model=rate_model, omega=omega if omega is not None else 0.057)["amplitude"], float)
    Ea = E * a_ion
    zero_range = isinstance(core, str)
    if rescattering:
        if zero_range and core != "zero_range":
            raise ValueError("core: None (Yukawa), 'zero_range' or a Tong-Lin potential")
        core_params = None if core is None or zero_range else tuple(float(v) for v in getattr(core, "params", core))
        if core_params is not None and len(core_params) != 7:
            raise ValueError("core: a Tong-Lin potential (Zc, a1, a2, a3, a4, a5, a6)")
        if max_excursion is None:
            max_excursion = 2 * np.pi / omega if omega is not None else t[-1] - t[0]
        W = max(int(round(max_excursion / dt)), 2)
        # local-frequency Filon in t' and in t: the error is set by the curvature of the phases times dt^2, at most
        # 2 A_max E_max for the excursion phase and (p_max + A_max) E_max for the final-state phase
        Amax, Emax = float(np.max(np.abs(A))), float(np.max(np.abs(E)))
        curv = max(2 * Amax, float(np.sqrt(2 * en.max())) + Amax) * Emax * dt * dt
        if curv > 0.5:
            need = int(np.ceil((t[-1] - t[0]) / np.sqrt(0.5 / max(2 * Amax, float(np.sqrt(2 * en.max())) + Amax) / Emax))) + 1
            raise ValueError(f"the time step {dt:.3g} is too coarse for these energies and fields (phase curvature x dt^2 = {curv:.2f} > 0.5); "
                             f"use at least {need} time points over the pulse")
        a2 = 1.0 / screening**2

        def excursion(i):
            """k_s and the weighted smooth part G w of the inner integral over t' at the rescattering time t_i."""
            j = np.arange(max(0, i - W), i)                      # t' strictly before t
            tau = t[i] - t[j]
            dIA = IA[i] - IA[j]
            ks = -dIA / tau
            phi = -0.5 * dIA**2 / tau + 0.5 * (IA2[i] - IA2[j]) + Ip * tau
            vk = ks + A[j]
            G = (2 * np.pi / (1j * tau)) ** 1.5 * Ea[j] * _dipole_z(vk, vk**2, kappa)                     # (W,) smooth part
            if j.size >= 2:                                      # the phase -phi has the rate (k_s + A(t'))^2 / 2 + Ip in t'
                wj = _local_filon_weights((-phi)[None, :], (0.5 * vk**2 + Ip)[None, :], t[j])[0]
            else:
                wj = np.exp(-1j * phi) * dt
            return ks, G * wj
        if zero_range:                                           # V(q) is constant: one inner integral per t for every p
            R0 = np.zeros(t.size, complex)
            for i in range(1, min(W, t.size)):                   # windows cut by the start of the pulse
                R0[i] = np.sum(excursion(i)[1])
            R0[W:] = _full_window_returns(t, A, IA, IA2, Ea, Ip, kappa, W)
    P = np.sqrt(2.0 * en)[:, None]
    ppar_all = (P * np.cos(th)[None, :]).ravel()
    pperp_all = (P * np.sin(th)[None, :]).ravel()
    step = ppar_all.size if chunk is None else max(int(chunk), 1) * th.size
    M0 = np.zeros(ppar_all.size, complex)
    M1 = np.zeros(ppar_all.size, complex)
    for b0 in range(0, ppar_all.size, step):                     # blocks of final momenta (``chunk`` energies)
        blk = slice(b0, b0 + step)
        ppar, pperp = ppar_all[blk], pperp_all[blk]
        vz = ppar[:, None] + A[None, :]
        v2 = pperp[:, None] ** 2 + vz**2
        # S_p(t) = int [(p + A)^2/2 + Ip]: local-frequency Filon weights with the instantaneous rate (p + A)^2/2 + Ip, which
        # includes the oscillating p.A term (a fixed-frequency rule aliases it at high momenta and fields)
        Omega = 0.5 * (ppar**2 + pperp**2) + Ip
        Sp = Omega[:, None] * t[None, :] + ppar[:, None] * IA[None, :] + 0.5 * IA2[None, :]
        Om_t = 0.5 * v2 + Ip
        wF = _local_filon_weights(Sp, Om_t, t)
        M0[blk] = -1j * np.sum(wF * Ea[None, :] * _dipole_z(vz, v2, kappa), axis=1)
        if not rescattering:
            continue
        if zero_range:
            M1[blk] = Z * screening**2 / (2 * np.pi**2) * np.sum(wF * R0[None, :], axis=1)      # V = -Z screening^2 / (2 pi^2)
            continue
        R = np.zeros((ppar.size, t.size), complex)               # the inner integral over t' at every rescattering time t
        for i in range(1, t.size):
            ks, Gw = excursion(i)
            q2 = pperp[:, None] ** 2 + (ppar[:, None] - ks[None, :]) ** 2
            Vq = -Z / (2 * np.pi**2 * (q2 + a2)) if core is None else tong_lin_form_factor(q2, core_params, screening)   # (n_p, W)
            R[:, i] = Vq @ Gw
        M1[blk] = -np.sum(wF * R, axis=1)
    M = M0 + M1
    shape = (en.size, th.size)
    return {"energies": en, "angles": th, "M0": M0.reshape(shape), "M1": M1.reshape(shape), "M": M.reshape(shape),
            "density": (P * np.abs(M.reshape(shape)) ** 2), "density_direct": (P * np.abs(M0.reshape(shape)) ** 2),
            "model": {"Ip": Ip, "screening": screening, "Z": Z, "max_excursion": max_excursion if rescattering else None,
                      "core": "yukawa" if core is None else core if isinstance(core, str) else getattr(core, "name", "tong_lin"),
                      "gauge": "length", "ground_state": "hydrogen-like s, scaled with kappa", "depletion": rate_model},
            "survival_amplitude": a_ion, "alias": alias}


def ati_comb_phase(energies: np.ndarray, density: np.ndarray, omega: float, offset: float) -> tuple:
    """The phase of the ATI comb relative to the peaks expected at n omega - offset (for direct electrons in a flat-top
    pulse, offset = Ip + Up): the log density, detrended by its running mean over one photon energy, is projected on
    exp(2 pi i (E + offset) / omega).

    Returns (phase in units of omega, in [-1/2, 1/2); coherence R = |sum z e^{i theta}| / sum |z|). The phase is near 0
    when the peaks sit at n omega - offset. It is linear in the offset by construction, so a test of the ponderomotive
    shift must compare spectra at different intensities, not offsets on one spectrum. Over a few ATI orders R hardly
    distinguishes the period."""
    en = np.asarray(energies, float)
    y = np.log(np.maximum(np.asarray(density, float), 1e-300))
    k = max(int(round(omega / float(np.mean(np.diff(en))))), 3)
    z = y - np.convolve(y, np.ones(k) / k, mode="same")
    m = (en > en[0] + omega) & (en < en[-1] - omega)            # away from the edges of the running mean
    c = np.sum(z[m] * np.exp(2j * np.pi * (en[m] + offset) / omega))
    return float(np.angle(c) / (2 * np.pi)), float(np.abs(c) / np.sum(np.abs(z[m])))


def plateau_end(energies: np.ndarray, density: np.ndarray, omega: float, window: tuple) -> float:
    """The end of the rescattering plateau: the break point of a continuous two-segment linear fit to the comb-averaged
    log density inside ``window`` (a plateau and an exponential decay), by least squares over the break position."""
    en = np.asarray(energies, float)
    y = np.log10(np.maximum(np.asarray(density, float), 1e-300))
    k = max(int(round(omega / float(np.mean(np.diff(en))))), 1)
    env = np.convolve(y, np.ones(k) / k, mode="same")
    m = (en >= window[0]) & (en <= window[1])
    x, z = en[m], env[m]
    best, eb = np.inf, float("nan")
    for b in x[3:-3]:
        X = np.column_stack([np.ones_like(x), x - b, np.maximum(x - b, 0.0)])
        coef, res, *_ = np.linalg.lstsq(X, z, rcond=None)
        r = float(np.sum((X @ coef - z) ** 2))
        if r < best and coef[2] < 0:
            best, eb = r, float(b)
    return eb
