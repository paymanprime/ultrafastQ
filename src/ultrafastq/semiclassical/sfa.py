# SPDX-License-Identifier: MIT
"""Semiclassical strong-field baseline: three-step model and SFA spectra.

This module provides the *classical-driver* limit that both quantum
subpackages must recover:

* :func:`ponderomotive_energy`, :func:`cutoff_energy` — the ``Ip + 3.17 Up``
  cutoff law of the three-step model (Corkum 1993; Lewenstein et al. 1994).
* :func:`classical_trajectories` — electron return energies vs. ionization
  phase from Newtonian propagation in the laser field.
* :func:`sfa_dipole_spectrum` — a numerically integrated Lewenstein-model
  (SFA) dipole radiation spectrum for a hydrogenic 1s target.

Everything uses **atomic units** (ħ = e = mₑ = 1); helpers for conversion
live in :mod:`ultrafastq.utils.units`.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import cumulative_trapezoid


def ponderomotive_energy(E0: float, omega: float) -> float:
    """Ponderomotive energy ``Up = E0² / (4 ω²)`` (atomic units).

    Parameters
    ----------
    E0 : float
        Peak electric-field amplitude (a.u.).
    omega : float
        Carrier angular frequency (a.u.).
    """
    return E0**2 / (4.0 * omega**2)


def cutoff_energy(Ip: float, E0: float, omega: float) -> float:
    """Three-step-model HHG cutoff ``Ip + 3.17 Up`` (a.u.)."""
    return Ip + 3.17 * ponderomotive_energy(E0, omega)


def classical_trajectories(
    E0: float,
    omega: float,
    n_phases: int = 2000,
    n_t: int = 4000,
) -> dict:
    """Classical three-step trajectories in a monochromatic field.

    Electrons born at rest at ionization phase ``φᵢ`` are propagated in
    ``E(t) = E0 cos(ωt)``; the first return to the origin defines the
    recollision time and kinetic return energy.

    Parameters
    ----------
    E0, omega : float
        Field amplitude and frequency (a.u.).
    n_phases : int
        Number of ionization phases sampled over one half cycle.
    n_t : int
        Time-grid points per trajectory (up to 1.5 optical cycles).

    Returns
    -------
    dict
        Keys ``"phase"`` (ionization phase, rad), ``"return_energy"``
        (kinetic energy at first return, a.u.; ``nan`` if no return),
        ``"return_time"`` (a.u.; ``nan`` if no return), and
        ``"max_return_energy"`` (float, ≈ 3.17 Up).

    Notes
    -----
    The return is read at the first time sample past the origin, so the
    return energies carry the time grid's resolution: at the defaults the
    largest is 3.1760 Up against the exact 3.17314 Up (finer grids converge
    to it). The electron born at the field's crest (phase 0) comes back to
    the origin at rest after one period and is counted as returning with
    zero energy.
    """
    phases = np.linspace(0.0, np.pi, n_phases, endpoint=False)
    T = 2 * np.pi / omega
    ret_E = np.full(n_phases, np.nan)
    ret_t = np.full(n_phases, np.nan)
    for i, phi in enumerate(phases):
        t0 = phi / omega
        t = np.linspace(t0, t0 + 1.5 * T, n_t)
        # v(t) = -(E0/ω)(sin ωt − sin ωt0); x(t) from analytic integration
        v = -(E0 / omega) * (np.sin(omega * t) - np.sin(omega * t0))
        x = (E0 / omega**2) * (
            np.cos(omega * t) - np.cos(omega * t0)
        ) + (E0 / omega) * np.sin(omega * t0) * (t - t0)
        # first sign change of x after birth = first return
        s = np.signbit(x[1:]) != np.signbit(x[1])
        idx = np.argmax(s) + 1 if s.any() else 0
        if idx > 1:
            ret_E[i] = 0.5 * v[idx] ** 2
            ret_t[i] = t[idx] - t0
    return {
        "phase": phases,
        "return_energy": ret_E,
        "return_time": ret_t,
        "max_return_energy": float(np.nanmax(ret_E)),
    }



def classical_paths(E0: float, omega: float, phases, t) -> dict:
    """The paths x(t) and velocities v(t) of the electrons that :func:`classical_trajectories` propagates: born at rest
    at the origin at the ionization phases ``phases`` (ωt₀, rad) in ``E(t) = E0 cos(ωt)``,

        v(t) = −(E0/ω)(sin ωt − sin ωt₀),    x(t) = (E0/ω²)(cos ωt − cos ωt₀) + (E0/ω) sin(ωt₀)(t − t₀),

    the closed forms that :func:`classical_trajectories` evaluates, with its rule for the first return (the first
    sign change of x after the first sample past the birth).  ``t`` is a time grid (a.u.) common to every phase,
    shape ``(n_t,)``, or one grid per phase, shape ``(n_phases, n_t)``; on the grids ``t0 + [0, 1.5 T]`` of
    :func:`classical_trajectories` the return energies are its own, bit for bit.

    Returns ``"phase"``, ``"t"`` (shape ``(n_phases, n_t)``), ``"x"`` and ``"v"`` (NaN before an electron's birth),
    ``"born"`` (``t >= t0``), and per phase ``"return_index"`` (the first sample at or past the return, −1 without
    one), ``"return_time"`` (after the birth, a.u.) and ``"return_energy"`` (½v², a.u.; NaN without a return)."""
    phi = np.atleast_1d(np.asarray(phases, dtype=float))
    tt = np.asarray(t, dtype=float)
    T = np.broadcast_to(tt, (phi.size, tt.size)) if tt.ndim == 1 else tt
    if T.ndim != 2 or T.shape[0] != phi.size:
        raise ValueError(f"t is one time grid or one grid per phase: shape (n_t,) or ({phi.size}, n_t), not {tt.shape}")
    t0 = (phi / omega)[:, None]
    v = -(E0 / omega) * (np.sin(omega * T) - np.sin(omega * t0))
    x = (E0 / omega**2) * (
        np.cos(omega * T) - np.cos(omega * t0)
    ) + (E0 / omega) * np.sin(omega * t0) * (T - t0)
    born = T >= t0
    ret_i = np.full(phi.size, -1)
    ret_t = np.full(phi.size, np.nan)
    ret_E = np.full(phi.size, np.nan)
    for i in range(phi.size):
        after = np.nonzero(T[i] > t0[i, 0])[0]
        if after.size < 2:
            continue
        k = int(after[0])
        s = np.signbit(x[i, k:]) != np.signbit(x[i, k])
        idx = int(np.argmax(s)) + k if s.any() else 0
        if idx > k:
            ret_i[i] = idx
            ret_t[i] = T[i, idx] - t0[i, 0]
            ret_E[i] = 0.5 * v[i, idx] ** 2
    nan = np.nan
    return {"phase": phi, "t": np.array(T), "x": np.where(born, x, nan), "v": np.where(born, v, nan), "born": born,
            "return_index": ret_i, "return_time": ret_t, "return_energy": ret_E}


def adk_rate_absolute(E: np.ndarray, Ip: float = 0.5) -> np.ndarray:
    """Absolute static tunneling rate of a hydrogen-like 1s state (a.u.).

    ``Γ(E) = 4 κ⁵ / |E| · exp(−2 κ³ / (3 |E|))`` with ``κ = √(2 Ip)`` — the
    Landau–Lifshitz/ADK ground-state rate that reduces to
    ``4/E · exp(−2/3E)`` for hydrogen.  Unlike
    :func:`ultrafastq.theory.frameworks.adk_rate` (a *relative* rate used for
    enhancement ratios) this carries the absolute prefactor needed to
    integrate ground-state depletion over a pulse.
    """
    E = np.abs(np.asarray(E, dtype=float))
    kappa = np.sqrt(2.0 * Ip)
    E_safe = np.maximum(E, 1e-12)
    w = 4.0 * kappa**5 / E_safe * np.exp(-2.0 * kappa**3 / (3.0 * E_safe))
    return np.where(E > 1e-12, w, 0.0)


def envelope_intensity(E_t: np.ndarray) -> np.ndarray:
    """F(t)^2 = 4 E_+(t) E_-(t), from the positive- and negative-frequency parts of the field sampled on a uniform grid
    : for a real field |2 E_+|^2, the square of its envelope (the analytic signal's modulus, no smoothing, never
    negative), and for a complex field (the positive-P field) its analytic continuation, bilinear in the field's two
    frequency halves (4 eps^2 u(t)^2 alpha beta for one mode of envelope u)."""
    E = np.asarray(E_t)
    X = np.fft.fft(E)
    f = np.fft.fftfreq(E.size)
    zero = f == 0
    Ep = np.fft.ifft(np.where(f > 0, X, 0) + 0.5 * np.where(zero, X, 0))
    En = np.fft.ifft(np.where(f < 0, X, 0) + 0.5 * np.where(zero, X, 0))
    F2 = 4.0 * Ep * En
    return np.real(F2) if np.isrealobj(E) else F2


def adk_rate_cycle_averaged_continued(F2: np.ndarray, Ip: float = 0.5) -> np.ndarray:
    """The cycle-averaged ADK rate of a hydrogen-like 1s state in the envelope amplitude F, sqrt(3 F / (pi kappa^3)) 4
    kappa^5 / F exp(-2 kappa^3 / (3 F)) with F = sqrt(F2) on the principal branch: the linearly polarized cycle average
    of :func:`adk_rate_absolute`, real for F2 >= 0 and analytic in F2 off the negative real axis (zero at F2 = 0, where
    it has an essential singularity)."""
    F2 = np.asarray(F2)
    kappa = np.sqrt(2.0 * Ip)
    cplx = np.iscomplexobj(F2)
    F = np.sqrt(F2.astype(complex)) if cplx else np.sqrt(np.maximum(F2, 0.0))
    small = np.abs(F) < 1e-12
    Fs = np.where(small, 1.0, F)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        w = np.sqrt(3.0 * Fs / (np.pi * kappa**3)) * 4.0 * kappa**5 / Fs * np.exp(-2.0 * kappa**3 / (3.0 * Fs))
    return np.where(small, 0.0, w)


def ground_state_survival(
    t: np.ndarray, E_t: np.ndarray, Ip: float = 0.5, rate_model: str = "adk", omega: float = 0.057
) -> dict:
    """Ground-state survival amplitude under tunneling depletion.

    ``a(t) = exp(−½ ∫₀ᵗ Γ[E(t')] dt')`` with the absolute ADK rate (``rate_model="adk"``) or, for hydrogen, the
    exact static rates with or without the PPT nonadiabatic factor (``"exact_static"``, ``"ppt_exact"``; see
    :func:`ultrafastq.strong_field.ionization_rates.instantaneous_rate`), so that
    the ground-state population is ``a(t)²``.  In the depletion-corrected
    SFA the dipole integrand is weighted by ``a(t') a(t)`` (ionization from,
    and recombination to, a depleted ground state).  For a constant field
    the population decays as ``exp(−Γ t)`` exactly (regression anchor).
    ``rate_model="adk_cycle"`` is the cycle-averaged ADK rate in the envelope intensity
    (:func:`envelope_intensity`, :func:`adk_rate_cycle_averaged_continued`): a depletion without the sub-cycle steps,
    the model that continues to the complex fields of the positive-P route (``semiclassical.sfa_complex``).

    Returns
    -------
    dict
        ``"amplitude"`` a(t), ``"population"`` a(t)², ``"rate"`` Γ(t),
        ``"ionization_fraction"`` 1 − a(t_end)².
    """
    t = np.asarray(t, dtype=float)
    if rate_model == "adk":
        gamma = adk_rate_absolute(E_t, Ip)
    elif rate_model == "adk_cycle":
        gamma = adk_rate_cycle_averaged_continued(envelope_intensity(np.asarray(E_t, float)), Ip)
    else:                                   # exact static rates of hydrogen, optionally with the PPT nonadiabatic factor
        from ..strong_field.ionization_rates import instantaneous_rate
        gamma = instantaneous_rate(E_t, ionization_potential=Ip, omega=omega, model=rate_model)
    integral = cumulative_trapezoid(gamma, t, initial=0.0)
    amp = np.exp(-0.5 * integral)
    return {
        "amplitude": amp,
        "population": amp**2,
        "rate": gamma,
        "ionization_fraction": float(1.0 - amp[-1] ** 2),
    }


_KERNEL_BACKEND = "auto"


def set_sfa_kernel_backend(name: str) -> None:
    """Select the SFA time-integration kernel: ``"loop"`` (reference),
    ``"blocked"`` (vectorized over blocks of recombination times) or
    ``"numba"`` (JIT-compiled, if numba is installed); ``"auto"`` picks
    numba when available, otherwise blocked."""
    global _KERNEL_BACKEND
    if name not in ("auto", "loop", "blocked", "numba"):
        raise ValueError("backend must be auto, loop, blocked or numba")
    _KERNEL_BACKEND = name


def _dip(p, Ip, model: str = "hydrogenic"):
    if model == "gaussian":                      # Lewenstein's Gaussian bound state, α = 2 Ip
        a = 2.0 * Ip
        return 1j * (np.pi * a) ** (-0.75) * (p / a) * np.exp(-p**2 / (2 * a))
    return p / (p**2 + 2.0 * Ip) ** 3


def _kernel_loop(t, E, A, intA, intA2, a_t, Ip, model: str = "hydrogenic", excursion=None, weight=None):
    n_t = len(t)
    d_t = np.zeros(n_t, dtype=complex)
    eps = 1e-6
    for j in range(1, n_t):
        ti = t[:j]
        tau = t[j] - ti
        if excursion is not None:                     # trajectory window on the excursion time
            win = (tau >= excursion[0]) & (tau <= excursion[1])
            if not np.any(win):
                continue
        ps = -(intA[j] - intA[:j]) / np.maximum(tau, eps)
        S = Ip * tau + 0.5 * ps**2 * tau + ps * (intA[j] - intA[:j]) + 0.5 * (intA2[j] - intA2[:j])
        pref = (eps + 0.5j * tau) ** (-1.5)
        amp = pref * np.conj(_dip(ps + A[j], Ip, model)) * E[:j] * _dip(ps + A[:j], Ip, model) * np.exp(-1j * S) * a_t[:j] * a_t[j]
        if excursion is not None:
            amp = np.where(win, amp, 0.0)
        if weight is not None:                        # smooth excursion-time weight (no end-point contributions)
            amp = amp * weight(tau)
        d_t[j] = 1j * np.trapezoid(amp, ti)
    return d_t


def _kernel_blocked(t, E, A, intA, intA2, a_t, Ip, block: int = 64):
    """Same integrals evaluated for blocks of recombination times at once
    (a (block × n_t) triangular tile per step); identical to the loop to
    round-off."""
    n_t = len(t)
    d_t = np.zeros(n_t, dtype=complex)
    eps = 1e-6
    for j0 in range(1, n_t, block):
        j1 = min(j0 + block, n_t)
        J = np.arange(j0, j1)[:, None]
        I = np.arange(0, j1)[None, :]
        mask = I < J
        tau = t[J] - t[I]
        dA = intA[J] - intA[I]
        ps = -dA / np.maximum(tau, eps)
        S = Ip * tau + 0.5 * ps**2 * tau + ps * dA + 0.5 * (intA2[J] - intA2[I])
        pref = (eps + 0.5j * tau) ** (-1.5)
        amp = pref * np.conj(_dip(ps + A[J], Ip)) * E[I] * _dip(ps + A[I], Ip) * np.exp(-1j * S) * a_t[I] * a_t[J]
        amp = np.where(mask, amp, 0.0)
        # trapezoid over i in [0, j) for each row j: weights dt with half ends
        dt = t[1] - t[0]
        w = np.where(mask, dt, 0.0)
        # endpoints of each row: i = 0 and i = j − 1 get half weight
        w[:, 0] *= 0.5
        rows = np.arange(j1 - j0)
        w[rows, (J[:, 0] - 1)] *= 0.5
        d_t[j0:j1] = 1j * np.sum(amp * w, axis=1)
    return d_t


try:  # optional JIT path
    import numba as _nb

    @_nb.njit(cache=True)
    def _kernel_numba(t, E, A, intA, intA2, a_t, Ip):  # pragma: no cover - exercised only with numba
        n_t = len(t)
        d_t = np.zeros(n_t, dtype=np.complex128)
        eps = 1e-6
        dt = t[1] - t[0]
        for j in range(1, n_t):
            acc = 0.0 + 0.0j
            for i in range(j):
                tau = t[j] - t[i]
                dA = intA[j] - intA[i]
                ps = -dA / max(tau, eps)
                S = Ip * tau + 0.5 * ps * ps * tau + ps * dA + 0.5 * (intA2[j] - intA2[i])
                pref = (eps + 0.5j * tau) ** (-1.5)
                pj = ps + A[j]
                pi = ps + A[i]
                dj = pj / (pj * pj + 2.0 * Ip) ** 3
                di = pi / (pi * pi + 2.0 * Ip) ** 3
                w = dt * (0.5 if (i == 0 or i == j - 1) else 1.0)
                acc += w * pref * np.conj(dj) * E[i] * di * np.exp(-1j * S) * a_t[i] * a_t[j]
            d_t[j] = 1j * acc
        return d_t

    @_nb.njit(cache=True)
    def _kernel_numba_window(t, E, A, intA, intA2, a_t, Ip, n_win, n_taper):  # pragma: no cover - numba only
        """The kernel of _kernel_numba with excursion times limited to n_win samples: the inner sum runs over i >= j -
        n_win only, and the outermost n_taper samples of the window are weighted by a cos^2 roll-off to zero, so that
        the cut leaves no end-point contribution. Cost O(n_t n_win) instead of O(n_t^2). With n_win - n_taper >= n_t - 1
        every weight is one and the result equals _kernel_numba."""
        n_t = len(t)
        d_t = np.zeros(n_t, dtype=np.complex128)
        eps = 1e-6
        dt = t[1] - t[0]
        flat = n_win - n_taper
        for j in range(1, n_t):
            acc = 0.0 + 0.0j
            i0 = j - n_win
            if i0 < 0:
                i0 = 0
            for i in range(i0, j):
                k = j - i
                tw = 1.0
                if n_taper > 0 and k > flat:
                    x = (k - flat) / n_taper
                    tw = np.cos(0.5 * np.pi * x) ** 2
                tau = t[j] - t[i]
                dA = intA[j] - intA[i]
                ps = -dA / max(tau, eps)
                S = Ip * tau + 0.5 * ps * ps * tau + ps * dA + 0.5 * (intA2[j] - intA2[i])
                pref = (eps + 0.5j * tau) ** (-1.5)
                pj = ps + A[j]
                pi = ps + A[i]
                dj = pj / (pj * pj + 2.0 * Ip) ** 3
                di = pi / (pi * pi + 2.0 * Ip) ** 3
                w = dt * (0.5 if (i == 0 or i == j - 1) else 1.0)
                acc += w * tw * pref * np.conj(dj) * E[i] * di * np.exp(-1j * S) * a_t[i] * a_t[j]
            d_t[j] = 1j * acc
        return d_t
    @_nb.njit(cache=True, parallel=True)
    def _kernel_numba_batch(t, E, A, intA, intA2, a_t, Ip):  # pragma: no cover - numba only
        """_kernel_numba for every row of E, A, intA, intA2 and a_t (shots on one time grid), the rows in parallel
        threads: each row is computed by the single kernel, so it equals the single response bit for bit."""
        out = np.zeros(E.shape, dtype=np.complex128)
        for b in _nb.prange(E.shape[0]):
            out[b] = _kernel_numba(t, E[b], A[b], intA[b], intA2[b], a_t[b], Ip)
        return out

    @_nb.njit(cache=True, parallel=True)
    def _kernel_numba_window_batch(t, E, A, intA, intA2, a_t, Ip, n_win, n_taper):  # pragma: no cover - numba only
        """_kernel_numba_window for every row (shots on one time grid), the rows in parallel threads."""
        out = np.zeros(E.shape, dtype=np.complex128)
        for b in _nb.prange(E.shape[0]):
            out[b] = _kernel_numba_window(t, E[b], A[b], intA[b], intA2[b], a_t[b], Ip, n_win, n_taper)
        return out
    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False


def _window_weight(n_win: int, n_taper: int, dt: float):
    """The excursion-time weight of the windowed kernel as a function of tau (for the loop fallback)."""
    flat = n_win - n_taper

    def weight(tau):
        k = np.rint(np.asarray(tau) / dt)
        x = np.clip((k - flat) / max(n_taper, 1), 0.0, 1.0)
        w = np.where(k > flat, np.cos(0.5 * np.pi * x) ** 2, 1.0) if n_taper > 0 else np.ones_like(k)
        return np.where(k > n_win, 0.0, w)
    return weight


def _dipole_kernel(t, E, A, intA, intA2, a_t, Ip, backend: str = "auto", model: str = "hydrogenic", excursion=None, weight=None,
                   window=None):
    b = _KERNEL_BACKEND if backend == "auto" else backend
    if b == "auto":
        b = "numba" if _HAVE_NUMBA else "loop"      # the loop is already vectorized over birth times
    if window is not None:                          # (n_win, n_taper) in samples: the windowed kernel
        n_win, n_taper = int(window[0]), int(window[1])
        if model == "hydrogenic" and excursion is None and weight is None and _HAVE_NUMBA:
            return _kernel_numba_window(np.ascontiguousarray(t, float), np.ascontiguousarray(E, float),
                                        np.ascontiguousarray(A, float), np.ascontiguousarray(intA, float),
                                        np.ascontiguousarray(intA2, float), np.ascontiguousarray(a_t, complex), float(Ip),
                                        n_win, n_taper)
        ww = _window_weight(n_win, n_taper, float(t[1] - t[0]))
        wfn = ww if weight is None else (lambda tau: ww(tau) * weight(tau))
        return _kernel_loop(t, E, A, intA, intA2, a_t, Ip, model, excursion, wfn)
    if model != "hydrogenic" or excursion is not None or weight is not None:
        return _kernel_loop(t, E, A, intA, intA2, a_t, Ip, model, excursion, weight)
    if b == "numba":
        if not _HAVE_NUMBA:
            raise RuntimeError("numba is not installed; use the blocked or loop backend")
        return _kernel_numba(np.ascontiguousarray(t, float), np.ascontiguousarray(E, float), np.ascontiguousarray(A, float),
                             np.ascontiguousarray(intA, float), np.ascontiguousarray(intA2, float),
                             np.ascontiguousarray(a_t, complex), float(Ip))
    if b == "loop":
        return _kernel_loop(t, E, A, intA, intA2, a_t, Ip)
    return _kernel_blocked(t, E, A, intA, intA2, a_t, Ip)


def _cycle_emission_weights(dipole: np.ndarray, t: np.ndarray, omega: float) -> np.ndarray:
    """Ionization-gated emission per optical cycle: the fraction of the
    time-integrated |d(t)|² (after depletion weighting) emitted in each
    cycle (the cycle-resolved weights)."""
    T = 2 * np.pi / omega
    idx = np.floor(np.asarray(t) / T).astype(int)
    n = int(idx.max()) + 1
    w = np.array([np.sum(dipole[idx == c] ** 2) for c in range(n)])
    tot = w.sum()
    return w / tot if tot > 0 else w


def sfa_dipole_response(
    E0: float,
    omega: float,
    Ip: float,
    n_cycles: float = 8.0,
    pts_per_cycle: int = 220,
    envelope: str = "sin2",
    harmonic_max: Optional[float] = None,
    field_fn=None,
    depletion: bool = False,
    kernel_backend: str = "auto",
    matrix_element: str = "hydrogenic",
    excursion_window=None,
    excursion_weight=None,
    excursion_max: Optional[float] = None,
    excursion_taper: Optional[float] = None,
    rate_model: str = "adk",
    cep: float = 0.0,
) -> dict:
    """Lewenstein-model (SFA) single-atom response with optional depletion.

    ``matrix_element`` selects the bound-continuum dipole: ``"hydrogenic"`` (1s, default) or ``"gaussian"``
    (Lewenstein's Gaussian bound state, the model shared with the saddle-point engine for validation).
    ``excursion_weight`` (a callable of the excursion time τ) weights the birth-recombination integrand smoothly, the
    well-defined way to separate short and long orbits (a hard window adds end-point contributions that interfere with
    each orbit); ``excursion_max`` (optical cycles) limits the excursion time with the windowed kernel (cost O(n_t
    n_win) instead of O(n_t^2)): the outermost ``excursion_taper`` cycles of the window (default min(1, max/2)) are
    rolled off smoothly; a window longer than the pulse reproduces the full kernel exactly, and the truncation of a
    shorter one is measured by :func:`window_truncation`. ``excursion_window=(τ_min, τ_max)`` restricts the
    birth-recombination delay (trajectory-resolved SFA: short orbits τ ≤ 0.65 T, long orbits 0.65 T < τ ≤ T).

    Same model as :func:`sfa_dipole_spectrum` (which wraps this function),
    but returns the complex spectral *amplitude* of the dipole acceleration
    in addition to its modulus squared, so that ensembles can form both the
    incoherent (photon-counting) spectrum ``⟨|D(ω)|²⟩`` and the coherent
    mean-field spectrum ``|⟨D(ω)⟩|²`` (see
    :func:`ultrafastq.experiment.run_experiment`), and optionally includes
    ground-state depletion.

    Parameters
    ----------
    depletion : bool
        If True, weight the dipole integrand by the ground-state survival
        amplitudes ``a(t') a(t)`` from :func:`ground_state_survival`
        (absolute ADK rate).  Without it, a hydrogen-like atom driven at
        several times 10¹⁴ W/cm² keeps radiating from a ground state that
        would in reality be empty — the artefact that inflates cutoff
        extensions of heavy-tailed quantum drivers.

    Returns
    -------
    dict
        ``"harmonics"``, ``"spectrum"`` (|D|²), ``"amplitude"`` (complex D),
        ``"t"``, ``"field"``, ``"dipole"`` (d(t)),
        ``"survival_amplitude"`` (a(t); ones if ``depletion`` is False),
        ``"ionization_fraction"``.
    """
    st = _sfa_setup(E0, omega, Ip, n_cycles, pts_per_cycle, envelope, field_fn, depletion, rate_model, cep, excursion_max,
                    excursion_taper)
    d_t = _dipole_kernel(st["t"], st["E"], st["A"], st["intA"], st["intA2"], st["a_t"], Ip, backend=kernel_backend,
                         model=matrix_element, excursion=excursion_window, weight=excursion_weight, window=st["window"])
    return _sfa_finish(st, d_t, omega, harmonic_max)


def _sfa_setup(E0, omega, Ip, n_cycles, pts_per_cycle, envelope, field_fn, depletion, rate_model, cep, excursion_max,
               excursion_taper) -> dict:
    """The grid, the field, the survival amplitude, the vector potential and its integrals, and the window of the
    kernel, for :func:`sfa_dipole_response` and :func:`sfa_dipole_response_batch`."""
    n_t = int(n_cycles * pts_per_cycle)
    T = 2 * np.pi / omega
    t = np.linspace(0.0, n_cycles * T, n_t)
    dt = t[1] - t[0]

    if field_fn is not None:
        E = np.asarray(field_fn(t), dtype=float)
        if E.shape != t.shape:
            raise ValueError("field_fn must return an array matching t")
    else:
        if envelope == "sin2":
            env = np.sin(np.pi * t / t[-1]) ** 2
        elif envelope == "flat":
            env = np.ones_like(t)
        else:
            raise ValueError(f"unknown envelope: {envelope!r}")
        # cep: carrier-envelope phase, the carrier phase at the envelope peak (t = tau/2, integer cycles)
        E = E0 * env * np.cos(omega * t + cep)

    if depletion:
        surv = ground_state_survival(t, E, Ip, rate_model=rate_model, omega=omega)
        a_t = surv["amplitude"]
        ion_frac = surv["ionization_fraction"]
    else:
        a_t = np.ones_like(t)
        ion_frac = 0.0

    # Vector potential and its integrals
    A = -cumulative_trapezoid(E, t, initial=0.0)
    intA = cumulative_trapezoid(A, t, initial=0.0)
    intA2 = cumulative_trapezoid(A**2, t, initial=0.0)

    window = None
    if excursion_max is not None:                   # windowed kernel: excursion times up to excursion_max cycles
        spc = (t[1] - t[0]) * omega / (2 * np.pi)      # cycles per sample
        n_win = int(round(float(excursion_max) / spc))
        taper = float(excursion_taper) if excursion_taper is not None else min(1.0, 0.5 * float(excursion_max))
        window = (max(n_win, 1), int(round(taper / spc)))
    return {"n_t": n_t, "t": t, "dt": dt, "E": E, "a_t": a_t, "ion_frac": ion_frac, "A": A, "intA": intA, "intA2": intA2,
            "window": window}


def _sfa_finish(st: dict, d_t: np.ndarray, omega: float, harmonic_max) -> dict:
    """The response from the dipole of the kernel: the radiated spectrum and the record of the shot."""
    n_t, dt, t, E, a_t, ion_frac = st["n_t"], st["dt"], st["t"], st["E"], st["a_t"], st["ion_frac"]
    d_t = d_t + np.conj(d_t)

    # Radiated spectrum from the dipole acceleration, taken spectrally as −Ω² d(Ω): a double finite-difference
    # gradient would multiply the spectrum by (sin Ωdt / Ωdt)⁴ (−9.5 dB at H60 with 220 points per cycle).
    # dt-normalized so that D approximates the continuous Fourier transform.
    window = np.hanning(n_t)
    omega_grid = np.fft.rfftfreq(n_t, dt) * 2 * np.pi
    D = -(omega_grid**2) * np.fft.rfft(d_t.real * window) * dt
    spec = np.abs(D) ** 2
    freqs = np.fft.rfftfreq(n_t, dt) * 2 * np.pi / omega  # harmonic order

    if harmonic_max is not None:
        keep = freqs <= harmonic_max
        freqs, spec, D = freqs[keep], spec[keep], D[keep]
    return {
        "harmonics": freqs,
        "spectrum": spec,
        "amplitude": D,
        "t": t,
        "field": E,
        "dipole": d_t.real,
        "survival_amplitude": a_t,
        "ionization_fraction": ion_frac,
        "cycle_emission_weights": _cycle_emission_weights(d_t.real, t, omega),
    }



def sfa_dipole_response_batch(E0s, omega: float, Ip: float, **kwargs) -> list:
    """:func:`sfa_dipole_response` at several field amplitudes ``E0s`` on one grid, as a list in their order, each equal
    bit for bit to the single response.  With numba and the 1s dipole (no excursion window or weight), the
    O(n_t²) kernels of all shots run in one call of a batched kernel whose threads (``NUMBA_NUM_THREADS``) take the
    shots in parallel; otherwise, and on one thread, the shots run one after the other."""
    E0s = [float(e) for e in E0s]
    batched = (_HAVE_NUMBA and kwargs.get("field_fn") is None and kwargs.get("kernel_backend", "auto") in ("auto", "numba")
               and (_KERNEL_BACKEND in ("auto", "numba") or kwargs.get("kernel_backend") == "numba")
               and kwargs.get("matrix_element", "hydrogenic") == "hydrogenic" and kwargs.get("excursion_window") is None
               and kwargs.get("excursion_weight") is None and len(E0s) > 1)
    if batched and _nb.get_num_threads() == 1:
        # on one thread the batched kernel (compiled parallel) runs about 30 % slower than the serial kernel shot by
        # shot (1.88 against 1.45 s for 24 shots): the shots run one after the other
        batched = False
    if not batched:
        return [sfa_dipole_response(e, omega, Ip, **kwargs) for e in E0s]
    names = ("n_cycles", "pts_per_cycle", "envelope", "field_fn", "depletion", "rate_model", "cep", "excursion_max",
             "excursion_taper")
    defaults = {n: p.default for n, p in inspect.signature(sfa_dipole_response).parameters.items()}
    args = [kwargs.get(n, defaults[n]) for n in names]
    unknown = set(kwargs) - set(names) - {"harmonic_max", "kernel_backend", "matrix_element", "excursion_window",
                                          "excursion_weight"}
    if unknown:
        raise TypeError(f"sfa_dipole_response_batch got unexpected arguments {sorted(unknown)}")
    sts = [_sfa_setup(e, omega, Ip, *args) for e in E0s]
    t = np.ascontiguousarray(sts[0]["t"], float)
    stack = {k: np.ascontiguousarray(np.stack([st[k] for st in sts]), complex if k == "a_t" else float)
             for k in ("E", "A", "intA", "intA2", "a_t")}
    window = sts[0]["window"]
    if window is None:
        d = _kernel_numba_batch(t, stack["E"], stack["A"], stack["intA"], stack["intA2"], stack["a_t"], float(Ip))
    else:
        d = _kernel_numba_window_batch(t, stack["E"], stack["A"], stack["intA"], stack["intA2"], stack["a_t"], float(Ip),
                                       int(window[0]), int(window[1]))
    return [_sfa_finish(st, d[b], omega, kwargs.get("harmonic_max")) for b, st in enumerate(sts)]


def sfa_dipole_spectrum(
    E0: float,
    omega: float,
    Ip: float,
    n_cycles: float = 8.0,
    pts_per_cycle: int = 220,
    envelope: str = "sin2",
    harmonic_max: Optional[float] = None,
    field_fn=None,
    depletion: bool = False,
    cep: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Lewenstein-model (SFA) single-atom HHG spectrum.

    Numerically evaluates the time-dependent SFA dipole

    ``d(t) = i ∫₀ᵗ dt' d*(p_s + A(t)) E(t') d(p_s + A(t'))
    × exp(−i S(p_s, t, t')) + c.c.``

    with the stationary momentum ``p_s = −∫ A / (t − t')`` and hydrogenic 1s
    dipole matrix elements, then returns ``|FFT[d̈]|²`` as the radiated
    spectrum.  The result exhibits a plateau ending at ``Ip + 3.17 Up`` — the
    analytic limit checked in the test suite.

    Parameters
    ----------
    E0 : float
        Peak field amplitude (a.u.).
    omega : float
        Carrier frequency (a.u.).
    Ip : float
        Ionization potential (a.u.).
    n_cycles : float
        Pulse duration in optical cycles.
    pts_per_cycle : int
        Time-grid density; total grid is ``n_cycles * pts_per_cycle``.
    envelope : {"sin2", "flat"}
        Pulse envelope shape (ignored if ``field_fn`` is given).
    harmonic_max : float, optional
        Truncate the returned spectrum at this harmonic order.
    field_fn : callable, optional
        Custom field waveform ``E(t)`` evaluated on the internal time grid
        (a.u. → a.u.).  This is the hook used by multi-color / pump–probe
        drivers: any waveform can be propagated through the same SFA
        machinery.  When given, ``E0`` only sets the overall amplitude scale
        used for grid heuristics and ``envelope`` is not applied.

    depletion : bool
        Include ground-state depletion (absolute ADK rate); see
        :func:`sfa_dipole_response`.  Off by default so that the
        analytic-limit anchors of the undepleted Lewenstein model are
        preserved; :class:`ultrafastq.media.GasJet` turns it on.

    Returns
    -------
    (harmonics, spectrum) : tuple of numpy.ndarray
        Harmonic-order axis (ω units) and spectral intensity (arb. units).

    Notes
    -----
    This is a compact research implementation: excursion integrals are
    evaluated on the full time grid with cumulative trapezoids, the (t, t')
    double sum is vectorized, and a ``(ε + i(t−t')/2)^{-3/2}`` regularized
    saddle prefactor is used.  It is quantitatively adequate for cutoff and
    plateau studies, which is what the quantum ensemble layer needs.
    """
    out = sfa_dipole_response(
        E0, omega, Ip, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle,
        envelope=envelope, harmonic_max=harmonic_max, field_fn=field_fn, cep=cep,
        depletion=depletion,
    )
    return out["harmonics"], out["spectrum"]


def harmonic_peak_envelope(
    harmonics: np.ndarray, spectrum: np.ndarray, step: int = 2,
    h_min: float = 3.0, half_width: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Peak intensity of each harmonic order (odd orders by default)."""
    orders = np.arange(int(np.ceil(h_min)) | 1 if step == 2 else int(np.ceil(h_min)),
                       int(harmonics.max()) + 1, step)
    hp, sp = [], []
    for q in orders:
        m = (harmonics > q - half_width) & (harmonics < q + half_width)
        if m.any() and spectrum[m].max() > 0:
            hp.append(float(q))
            sp.append(float(spectrum[m].max()))
    return np.array(hp), np.array(sp)


def plateau_knee(
    harmonics: np.ndarray, spectrum: np.ndarray, h_min: float = 5.0,
    floor_db: float = -80.0, min_points: int = 3, details: bool = False,
):
    """Plateau end from a two-segment fit of the harmonic-peak envelope.

    The log-scale odd-harmonic peak envelope is fitted by two straight lines
    (plateau and fall-off) with the breakpoint chosen to minimize the total
    squared residual; the returned knee is the intersection of the two
    lines.  For the coherent-driver SFA spectrum this estimator agrees with
    the three-step law ``I_p + 3.17 U_p`` to within ~10 % (regression
    anchor), whereas the ``drop_db`` criterion of :func:`spectrum_cutoff`
    marks the *end* of the fall-off region, several orders beyond it.  For
    heavy-tailed quantum drivers the fall-off is broad and the two numbers
    differ strongly; report both.  The ~10 % is the SFA spectrum's: on a 3D
    TDSE spectrum near Keldysh gamma ~ 1 the knee lies above the law
    (:func:`spectrum_cutoff`, ``method="knee"``).

    Parameters
    ----------
    harmonics, spectrum : numpy.ndarray
        Spectrum on a harmonic-order axis.
    h_min : float
        Lowest order included in the fit (excludes the perturbative region).
    floor_db : float
        Points below this level (relative to the maximum) are excluded.
    min_points : int
        Minimum number of points per segment.
    details : bool
        If True, return a dict with the knee, the breakpoint order, the two
        slopes (dB/order), the fitted envelope and ``at_boundary``.

    Returns
    -------
    float or dict

    Notes
    -----
    When the spectrum has no knee inside the fitted orders, the estimator
    returns a boundary of the range: the two fitted lines cross outside it
    (the knee is clipped to the lowest or the highest fitted order), or there
    are too few orders for the fit (the top of the range).  This happens when
    the cutoff lies beyond the computed range: at 8e14 W/cm² (800 nm,
    hydrogen, 220 points per cycle, top order H110 against the law's H106) the
    knee is H5, the lowest fitted order.  Such a value is not a cutoff;
    ``details=True`` reports it as ``at_boundary``: ``"low"`` or ``"high"``
    (``None`` for a knee inside the range).  The float returned without
    ``details`` is the fitted knee in either case.
    """
    hp, sp = harmonic_peak_envelope(harmonics, spectrum, h_min=h_min)
    if len(hp) < 2 * min_points + 1:
        val = float(harmonics[-1])
        return {"knee": val, "breakpoint": val, "slope_plateau": np.nan,
                "slope_falloff": np.nan, "orders": hp, "envelope_db": sp, "at_boundary": "high"} if details else val
    db = 10.0 * np.log10(sp / sp.max())
    keep = db > floor_db
    hp, db = hp[keep], db[keep]
    best = None
    for i in range(min_points, len(hp) - min_points):
        A = np.polyfit(hp[: i + 1], db[: i + 1], 1)
        B = np.polyfit(hp[i:], db[i:], 1)
        res = (np.sum((np.polyval(A, hp[: i + 1]) - db[: i + 1]) ** 2)
               + np.sum((np.polyval(B, hp[i:]) - db[i:]) ** 2))
        if best is None or res < best[0]:
            best = (res, i, A, B)
    if best is None:
        val = float(hp[-1])
        return {"knee": val, "breakpoint": val, "slope_plateau": np.nan,
                "slope_falloff": np.nan, "orders": hp, "envelope_db": db, "at_boundary": "high"} if details else val
    _, i, A, B = best
    at_boundary = None
    if abs(A[0] - B[0]) > 1e-9:
        knee = float((B[1] - A[1]) / (A[0] - B[0]))
        if knee <= hp[0]:
            at_boundary = "low"
        elif knee >= hp[-1]:
            at_boundary = "high"
        knee = float(np.clip(knee, hp[0], hp[-1]))
    else:
        knee = float(hp[i])
    if not details:
        return knee
    return {"knee": knee, "breakpoint": float(hp[i]),
            "slope_plateau": float(A[0]), "slope_falloff": float(B[0]),
            "orders": hp, "envelope_db": db, "at_boundary": at_boundary}


def spectrum_cutoff(
    harmonics: np.ndarray,
    spectrum: np.ndarray,
    drop_db: float = 25.0,
    smooth: int = 5,
    method: str = "drop",
    plateau_band=None,
    edges: str = "zero",
) -> float:
    """Estimate the plateau cutoff harmonic from a spectrum.

    Two definitions are available and they measure different things:

    ``method="drop"`` (default)
        The harmonic where the (smoothed, log-scale) spectrum first falls
        ``drop_db`` decibels below the plateau median and stays below — the
        *end of the fall-off region*.  For the coherent-driver SFA spectrum
        it lies ~7 orders beyond the three-step law.
    ``method="knee"``
        The plateau end from the two-segment fit of :func:`plateau_knee`.
        On SFA spectra in the tunnelling regime it agrees with
        ``I_p + 3.17 U_p`` to ~10 % (the regression anchors: hydrogen at
        800 nm, 1-3e14 W/cm^2, Keldysh gamma 1.07-0.62).  That is a property
        of the SFA spectrum, not of the estimator: on a 3D TDSE spectrum near
        gamma ~ 1 the knee lies above the law (hydrogen at 800 nm and
        1e14 W/cm^2, gamma = 1.07, :class:`~ultrafastq.media.TDSEAtom3D` over
        8 cycles: H23.3 against H21.0, +11 %).

    Parameters
    ----------
    harmonics, spectrum : numpy.ndarray
        Output of :func:`sfa_dipole_spectrum` (or the qhhg ensemble version).
    drop_db : float
        Threshold below the plateau level defining the cutoff (``"drop"``).
    smooth : int
        Moving-average window (in samples) applied to the log spectrum.
    method : {"drop", "knee"}
        Cutoff definition.
    edges : {"zero", "shortened"}
        How the moving average treats the two ends of the range.  ``"zero"`` (default) pads with zeros, as every stored
        table of the library was measured: on the log spectrum this pulls the first and last two samples toward the
        maximum, which can read a floor at the top of the range as plateau (an end at the top) and, on a grid of odd
        orders from H11, raises the plateau level of a band that starts at its first samples (the end moves by one
        sample, two orders).  ``"shortened"`` averages the samples the window covers there
        (:func:`ultrafastq.numerics.spectra.moving_average`); :func:`measured_end` uses it.
    plateau_band : (float, float), optional
        Harmonic orders over which the plateau level is taken (``"drop"``).  By default it is the median over the
        lower half of the computed range, which ties the result to the time step: doubling the samples per cycle
        doubles the range and can move the drop point by ten orders for heavy-tailed ensembles.  A band fixed in
        physical orders — for an ensemble, from H11 to the cutoff of the mean intensity — removes that dependence.

    Returns
    -------
    float
        Estimated cutoff harmonic order.
    """
    if method == "knee":
        return plateau_knee(harmonics, spectrum)
    if method != "drop":
        raise ValueError("method must be 'drop' or 'knee'")
    m = (harmonics > 3.0) & (spectrum > 0)
    h, s = harmonics[m], 10.0 * np.log10(spectrum[m] / spectrum[m].max())
    if smooth > 1:
        if edges == "shortened":
            from ..numerics.spectra import moving_average
            s = moving_average(s, smooth)
        elif edges == "zero":
            kern = np.ones(smooth) / smooth
            s = np.convolve(s, kern, mode="same")
        else:
            raise ValueError("edges must be 'zero' or 'shortened'")
    if plateau_band is not None:
        # plateau level over a band fixed in harmonic order (independent of the sampling)
        band = (h >= float(plateau_band[0])) & (h <= float(plateau_band[1]))
        plateau = np.median(s[band]) if band.any() else np.median(s)
    else:
        # without a band: the median over the low-order half of the visible range, which excludes the noise floor beyond the
        # cutoff but depends on the time step through the extent of that range
        lower_half = s[: max(len(s) // 2, 1)]
        plateau = np.median(lower_half[lower_half > s.max() - 60.0])
    thresh = plateau - drop_db
    # Cutoff: first index after which the spectrum *stays* below threshold.
    below = s < thresh
    if not below.any():
        return float(h[-1])
    # find the last run of "not below" and take its end
    not_below_idx = np.where(~below)[0]
    if len(not_below_idx) == 0:
        return float(h[0])
    return float(h[not_below_idx[-1]])


def peak_envelope_cutoff(harmonics: np.ndarray, spectrum: np.ndarray, drop_db: float = 25.0, plateau_band=(11.0, None),
                         half_width: float = 0.5) -> float:
    """The -``drop_db`` end measured on the odd-harmonic peak envelope (``harmonic_peak_envelope``) instead of the dense
    spectrum: the plateau level is the median, in dB, of the peaks inside ``plateau_band``, and the end is the last peak
    at or above the threshold, continued to the next peak by log-linear interpolation.  Unlike ``spectrum_cutoff``,
    whose plateau median includes the valleys between harmonics, it does not depend on how deep those valleys are."""
    hp, sp = harmonic_peak_envelope(np.asarray(harmonics, float), np.asarray(spectrum, float), half_width=half_width)
    hp, sp = np.asarray(hp, float), np.asarray(sp, float)
    if hp.size == 0:
        return float("nan")
    s_db = 10.0 * np.log10(np.maximum(sp, 1e-300) / sp.max())
    lo, hi = float(plateau_band[0]), float(plateau_band[1]) if plateau_band[1] is not None else float(hp.max())
    band = (hp >= lo) & (hp <= hi)
    plateau = float(np.median(s_db[band])) if band.any() else float(np.median(s_db))
    thr = plateau - float(drop_db)
    above = np.nonzero(s_db >= thr)[0]
    if not above.size:
        return float(hp[0])
    k = int(above[-1])
    if k + 1 >= hp.size:
        return float(hp[k])
    return float(hp[k] + (hp[k + 1] - hp[k]) * (s_db[k] - thr) / (s_db[k] - s_db[k + 1]))


def orbit_partition(omega: float, *, split: float = 0.65, width: float = 0.03, tail: float = 0.3,
                    Ip: Optional[float] = None, E0: Optional[float] = None, suppression: float = 1e-3,
                    birth_field: float = 0.6) -> dict:
    """Smooth partition of the excursion time τ into short and long first-return orbits: w_short = ½[1 − tanh((τ −
    split·T)/(width·T))], w_long = 1 − w_short, both tapered by cos² between T and (1 + tail)·T.  Returns the two
    weights, their sum and the largest excursion time.

    A window in τ adds an edge contribution to the dipole: on the real τ axis the phase of ``e^{−iS}`` advances at
    ``∂S/∂τ = ½(p_s + A(t − τ))² + I_p ≥ I_p``, so a window edge of width w leaves a term reduced only by the Fourier
    transform of its derivative at that rate (``~e^{−π I_p w/2}`` for tanh) and not by tunnelling, while the orbits are
    reduced by the tunnelling factor ``~e^{−(2I_p)^{3/2}/(3E)}``. The tanh partition of fixed width (``width = 0.03``) is clean where
    ``U_p/ω`` is large (1600 nm) but at 800 nm and 10¹⁴ W/cm² its edge outweighs the orbits and fixes the emission times
    of the 'short' branch at the edge. With ``Ip`` and ``E0`` (a.u.) the partition is instead error-function shaped,
    ``w_short = ½ erfc((τ − split·T)/(√2 σ))`` and an erfc end at ``(1 + tail)·T``, with the width ``σ = √(2[κ +
    ln(1/suppression)])/I_p`` that suppresses the edge (``e^{−I_p²σ²/2}``) by ``suppression`` below the tunnelling
    factor of the field ``birth_field · E₀`` (``κ = (2I_p)^{3/2}/(3 b E₀)``): the returned dict then also has
    ``"width"`` (σ/T), ``"shape"`` = ``"erf"`` and ``"tau_max_short"``."""
    T = 2 * np.pi / float(omega)
    if Ip is not None and E0 is not None:
        from scipy.special import erfc

        kappa = (2 * float(Ip)) ** 1.5 / (3 * float(birth_field) * float(E0))
        sig = float(np.sqrt(2 * (kappa + np.log(1 / float(suppression)))) / float(Ip))
        t_end = (1 + tail) * T

        def end(tau):
            return 0.5 * erfc((np.asarray(tau, float) - t_end) / (np.sqrt(2) * sig))

        def short_erf(tau):
            return 0.5 * erfc((np.asarray(tau, float) - split * T) / (np.sqrt(2) * sig)) * end(tau)

        def long_erf(tau):
            return (1 - 0.5 * erfc((np.asarray(tau, float) - split * T) / (np.sqrt(2) * sig))) * end(tau)

        return {"short": short_erf, "long": long_erf, "total": end, "tau_max": t_end + 6 * sig,
                "tau_max_short": split * T + 6 * sig, "width": sig / T, "shape": "erf"}

    def taper(tau):
        return np.where(tau <= T, 1.0, np.cos(0.5 * np.pi * np.clip((tau - T) / (tail * T), 0.0, 1.0)) ** 2)

    def short(tau):
        return 0.5 * (1 - np.tanh((tau - split * T) / (width * T))) * taper(tau)

    def long(tau):
        return (1 - 0.5 * (1 - np.tanh((tau - split * T) / (width * T)))) * taper(tau)

    return {"short": short, "long": long, "total": taper, "tau_max": (1 + tail) * T}


def periodic_sfa_amplitudes(E0: float, omega: float, Ip: float, orders, *, excursion_weight=None,
                            tau_max: Optional[float] = None, matrix_element: str = "gaussian",
                            pts_per_cycle: int = 512, n_tau: int = 1600, eps: float = 1e-3) -> np.ndarray:
    """Harmonic amplitudes of the dipole acceleration, (qω)² d_q, of the Lewenstein model in the periodic steady state
    of the monochromatic field E₀ cos ωt: the dipole is periodic, its Fourier coefficients over one period have no
    pulse, ramp, window or leakage effects, and the excursion time is weighted by ``excursion_weight`` (smooth, see
    :func:`orbit_partition`) up to ``tau_max`` (default one period).  This is the reference for the quantum-orbit
    amplitudes of :mod:`ultrafastq.semiclassical.saddlepoint`."""
    w = float(omega)
    T = 2 * np.pi / w
    tau_max = T if tau_max is None else float(tau_max)
    t = np.arange(int(pts_per_cycle)) * T / int(pts_per_cycle)
    tau = (np.arange(1, int(n_tau) + 1) / int(n_tau)) * tau_max
    dtau = tau[1] - tau[0]
    tt, TT = np.meshgrid(t, tau, indexing="ij")
    tp = tt - TT
    alpha_t, alpha_tp = (E0 / w**2) * np.cos(w * tt), (E0 / w**2) * np.cos(w * tp)
    ps = -(alpha_t - alpha_tp) / TT
    int_A = alpha_t - alpha_tp
    int_A2 = (E0 / w) ** 2 * (TT / 2 - (np.sin(2 * w * tt) - np.sin(2 * w * tp)) / (4 * w))
    S = 0.5 * ps**2 * TT + ps * int_A + 0.5 * int_A2 + Ip * TT
    A_t, A_tp = -(E0 / w) * np.sin(w * tt), -(E0 / w) * np.sin(w * tp)
    integ = ((np.pi / (eps + 0.5j * TT)) ** 1.5 * np.conj(_dip(ps + A_t, Ip, matrix_element)) * (E0 * np.cos(w * tp))
             * _dip(ps + A_tp, Ip, matrix_element) * np.exp(-1j * S))
    weight = np.ones_like(tau) if excursion_weight is None else np.asarray(excursion_weight(tau), float)
    x = 1j * np.sum(integ * weight[None, :], axis=1) * dtau
    d = 2 * np.real(x)
    return np.array([(q * w) ** 2 * np.mean(d * np.exp(1j * q * w * t)) for q in orders])


# ---------------------------------------------------------------------------------------------------------------------
# One spectral measure without range artefacts
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EndMeasurement:
    """A -25 dB end with its status: ``"ok"``; ``"capped"`` (the range is too short: the end lies within ``cap_margin``
    orders of the top of the computed range, or the strongest member's cutoff lies beyond the top, so the true end may
    lie beyond it); ``"floor"`` (the end lies at the top although the range has the headroom 1.3 (N_c + 30) of the
    strongest member: the spectrum does not fall ``drop_db`` below its plateau before the top, as for fully depleted
    shots, whose plateau is gone); ``"undefined"`` (the plateau band [H11, N_c] is too narrow, N_c < 13). Only ``"ok"``
    ends are numbers to use."""
    value: float
    status: str
    nyquist_order: float
    plateau_band: tuple
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def measured_end(harmonics, spectrum, *, plateau_band, drop_db: float = 25.0, smooth: int = 5, nyquist_order=None,
                 cap_margin: float = 1.0, min_band_top: float = 13.0, measure: str = "median", n_c_max=None,
                 headroom: tuple = (1.3, 30.0)) -> EndMeasurement:
    """The end of :func:`spectrum_cutoff` (``measure="median"``, its moving average shortened at the ends of the range )
    or :func:`peak_envelope_cutoff` (``"peak-envelope"``) with the flags. The top of the computed range is
    ``nyquist_order`` (default the largest harmonic). Without ``n_c_max`` an end within ``cap_margin`` orders of the top
    is ``capped``. With ``n_c_max``, the largest cutoff order N_c among the spectra summed (a single shot's own N_c, an
    ensemble's strongest member's), the status tells why: an end at the top is ``capped`` when the top lies below the
    headroom ``headroom[0] * (n_c_max + headroom[1])`` (a longer range would move it) and ``floor`` when it does not
    (the spectrum keeps within ``drop_db`` of its plateau up to the top, as for fully depleted shots: there is no end to
    read), and a spectrum whose strongest member's cutoff lies beyond the top is ``capped`` where its end lies above 2
    top - n_c_max (that member's plateau is cut by the range, and what it emits above the top is missing or, from output
    sampled without a low-pass filter, folded back to 2 top - q: an end below the images is not moved by them). A band
    whose top is below ``min_band_top`` gives ``undefined`` and no number."""
    h = np.asarray(harmonics, float)
    band = (float(plateau_band[0]), float(plateau_band[1]))
    top = float(nyquist_order) if nyquist_order is not None else float(h.max())
    if band[1] < float(min_band_top):
        return EndMeasurement(float("nan"), "undefined", top, band, f"plateau band top {band[1]:.1f} < {min_band_top:g}")
    if measure == "peak-envelope":
        v = float(peak_envelope_cutoff(h, np.asarray(spectrum, float), drop_db=drop_db, plateau_band=band))
    elif measure == "median":
        v = float(spectrum_cutoff(h, np.asarray(spectrum, float), drop_db=drop_db, smooth=smooth, plateau_band=band,
                                  edges="shortened"))
    else:
        raise ValueError("measure must be 'median' or 'peak-envelope'")
    if n_c_max is None:
        if v >= top - float(cap_margin):
            return EndMeasurement(v, "capped", top, band, f"end {v:.1f} within {cap_margin:g} of the top of the range {top:.1f}")
        return EndMeasurement(v, "ok", top, band)
    ncm = float(n_c_max)
    need = float(headroom[0]) * (ncm + float(headroom[1]))
    if ncm > top - float(cap_margin) and v >= 2.0 * top - ncm - float(cap_margin):
        return EndMeasurement(v, "capped", top, band, f"the strongest member's cutoff N_c {ncm:.1f} lies beyond the top of the "
                                                      f"range {top:.1f}, and the end lies where its plateau's images fold back "
                                                      f"(above {2.0 * top - ncm:.1f})")
    if v >= top - float(cap_margin):
        if top >= need:
            return EndMeasurement(v, "floor", top, band, f"end {v:.1f} at the top of the range {top:.1f} although the range has "
                                                         f"the headroom {need:.1f} of N_c {ncm:.1f}: no fall of {drop_db:g} dB "
                                                         "below the plateau")
        return EndMeasurement(v, "capped", top, band, f"end {v:.1f} within {cap_margin:g} of the top of the range {top:.1f}, "
                                                      f"below the headroom {need:.1f} of N_c {ncm:.1f}")
    return EndMeasurement(v, "ok", top, band)


def headroom_pts_per_cycle(n_c_max: float, factor: float = 1.3, extra: float = 30.0, minimum: int = 200) -> int:
    """Samples per cycle with the headroom: the Nyquist order (half the samples per cycle) at least ``factor * (N_c +
    extra)`` of the strongest member (rather than 2.2 N_c), rounded up to an even number."""
    n = int(np.ceil(2.0 * float(factor) * (float(n_c_max) + float(extra))))
    n += n % 2
    return int(max(n, int(minimum)))


def window_truncation(E0: float, omega: float, Ip: float, *, excursion_max: float, n_cycles: float = 8.0,
                      pts_per_cycle: int = 220, plateau_band=(11.0, None), **kw) -> dict:
    """Truncation estimate of the windowed kernel: the -25 dB end (dense-median measure) and the spectrum with the
    window W = ``excursion_max`` and with 2W; their difference is the estimate (a certificate input)."""
    out = {}
    for name, w in (("W", float(excursion_max)), ("2W", 2.0 * float(excursion_max))):
        r = sfa_dipole_response(E0, omega, Ip, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle, excursion_max=w, **kw)
        top = plateau_band[1] if plateau_band[1] is not None else (Ip + E0**2 / (4 * omega**2) * 3.17) / omega
        out[name] = {"end": float(spectrum_cutoff(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]),
                                                  plateau_band=(plateau_band[0], top))), "spectrum": r["spectrum"],
                     "harmonics": r["harmonics"]}
    out["end_difference"] = abs(out["W"]["end"] - out["2W"]["end"])
    return out
