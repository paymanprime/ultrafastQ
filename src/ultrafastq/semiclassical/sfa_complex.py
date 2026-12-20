# SPDX-License-Identifier: MIT
"""The SFA dipole continued to complex fields, for the positive-P route.

For a real field the Lewenstein dipole of ``semiclassical.sfa`` is d = X[E] + conj(X[E]) with

    X[E](t) = i int_0^t dt' (eps + i tau/2)^{-3/2} d(p_s + A(t)) E(t') d(p_s + A(t')) exp(-i S),

d(p) = p/(p^2 + 2 I_p)^3 (hydrogenic, real for real p, so the conjugate on the recombination element of the reference
kernel is the identity on the real section), A = -int E, p_s = -(int A|_t' ^t)/tau and S = I_p tau + p_s^2 tau/2 +
p_s int A + int A^2/2.  Every factor is analytic in E, so X continues to complex fields as written, and the physical
dipole continues to

    d_c[E] = X[E] + conj(X[E^*]),

which equals d for a real field.  For the positive-P field E_ab = sum_k eps_k u_k (alpha_k e^{-i phi} + beta_k e^{+i phi})
the partner field E^* is again of this form, with (alpha, beta) -> (beta^*, alpha^*).  The radiated amplitude
D(Omega) = -Omega^2 FT[d_c w] dt (Hann window w, as in ``sfa_dipole_response``) and the harmonic intensity continues to
D(Omega) D(-Omega), equal to |D(Omega)|^2 for a real field.

Depletion: the instantaneous tunnelling rate depends on |E|, which is not analytic, and is not continued. The
cycle-averaged ADK rate in the envelope intensity (``depletion="adk_cycle"``) is: the envelope intensity F(t)^2 = 4 E_+
E_- (``sfa.envelope_intensity``) is bilinear in the field's two frequency halves (4 eps^2 u^2 alpha beta for one mode,
|alpha|^2 -> alpha beta), the rate is analytic in it off the negative real axis
(``sfa.adk_rate_cycle_averaged_continued``), and the survival amplitude a(t) = exp(-1/2 int Gamma dt') weights the
integrand by a(t) a(t') as in the real SFA; for a real field it is ``sfa_dipole_response(depletion=True,
rate_model="adk_cycle")``. It is a different depletion model from the instantaneous one (no sub-cycle steps).

``backend="numba"`` uses a compiled kernel that agrees with the numpy loop to 1e-13; on one core it is no faster (the
numpy loop is vectorized over birth times and the cost is in the complex exponentials and powers), so the numpy loop
stays the default; the compiled kernel is parallel over recombination times (multi-core nodes).

``excursion_max`` (optical cycles) limits the excursion time as the windowed kernel of ``sfa_dipole_response`` does (the
outermost ``excursion_taper`` cycles, default min(1, max/2), rolled off by cos^2), so that on the real section the
continued spectrum equals the windowed SFA's. The window removes the multi-cycle returns, whose phases (U_p tau over
many cycles) make the response oscillate on a field scale far below the noise of any phase-space average; with it the
averages converge by quadrature.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.integrate import cumulative_trapezoid

__all__ = ["sfa_dipole_complex", "continued_spectrum", "continued_survival"]


def _dip(p, Ip):
    return p / (p**2 + 2.0 * Ip) ** 3


def _taper_weights(k, n_win: int, n_taper: int):
    """The excursion-time weight of the windowed kernel at excursion k samples (as in ``sfa._kernel_numba_window``):
    one up to n_win - n_taper, a cos^2 roll-off to zero over the last n_taper samples, zero beyond n_win."""
    k = np.asarray(k, float)
    flat = n_win - n_taper
    w = np.ones_like(k)
    if n_taper > 0:
        x = np.clip((k - flat) / n_taper, 0.0, 1.0)
        w = np.where(k > flat, np.cos(0.5 * np.pi * x) ** 2, 1.0)
    return np.where(k > n_win, 0.0, w)


def _x_kernel(t, E, Ip, window=None, E_int=None):
    """X[E](t) for a complex field sampled on t (the reference loop of semiclassical.sfa, without the conjugate);
    ``window`` = (n_win, n_taper) samples limits the excursion time (the inner sum over i >= j - n_win, the outermost
    n_taper samples rolled off), with the composite-trapezoid weights of the full kernel (half at i = 0 and i = j - 1).
    ``E_int``: the field factor of the integrand when it differs from E (E times the survival amplitude)."""
    E_i = E if E_int is None else E_int
    A = -cumulative_trapezoid(E, t, initial=0.0)
    intA = cumulative_trapezoid(A, t, initial=0.0)
    intA2 = cumulative_trapezoid(A * A, t, initial=0.0)
    n_t = len(t)
    X = np.zeros(n_t, dtype=complex)
    eps = 1e-6
    dt = t[1] - t[0]
    for j in range(1, n_t):
        i0 = 0 if window is None else max(0, j - int(window[0]))
        ti = t[i0:j]
        tau = t[j] - ti
        dI = intA[j] - intA[i0:j]
        ps = -dI / np.maximum(tau, eps)
        S = Ip * tau + 0.5 * ps**2 * tau + ps * dI + 0.5 * (intA2[j] - intA2[i0:j])
        pref = (eps + 0.5j * tau) ** (-1.5)
        amp = pref * _dip(ps + A[j], Ip) * E_i[i0:j] * _dip(ps + A[i0:j], Ip) * np.exp(-1j * S)
        if window is None:
            X[j] = 1j * np.trapezoid(amp, ti)
        else:
            idx = np.arange(i0, j)
            w = np.where((idx == 0) | (idx == j - 1), 0.5, 1.0) * dt * _taper_weights(j - idx, int(window[0]), int(window[1]))
            X[j] = 1j * np.sum(w * amp)
    return X


try:  # compiled path: the same sums as _x_kernel
    import numba as _nb

    @_nb.njit(cache=True, parallel=True)
    def _x_kernel_numba(t, E, A, intA, intA2, Ip):  # pragma: no cover - numba only
        n_t = len(t)
        X = np.zeros(n_t, dtype=np.complex128)
        eps = 1e-6
        dt = t[1] - t[0]
        pref_k = np.empty(n_t, dtype=np.complex128)        # (eps + i tau/2)^(-3/2) for tau = k dt (uniform grid)
        for k in range(n_t):
            pref_k[k] = (eps + 0.5j * (t[k] - t[0])) ** (-1.5)
        for j in _nb.prange(2, n_t):             # j = 1 has a single birth time: the trapezoid over it is zero
                                                 # (parallel over recombination times: each sum keeps its order)
            acc = 0.0 + 0.0j
            for i in range(j):
                tau = t[j] - t[i]
                dI = intA[j] - intA[i]
                ps = -dI / max(tau, eps)
                S = Ip * tau + 0.5 * ps * ps * tau + ps * dI + 0.5 * (intA2[j] - intA2[i])
                pref = pref_k[j - i]
                pj = ps + A[j]
                pi = ps + A[i]
                dj = pj / (pj * pj + 2.0 * Ip) ** 3
                di = pi / (pi * pi + 2.0 * Ip) ** 3
                w = dt * (0.5 if (i == 0 or i == j - 1) else 1.0)
                acc += w * pref * dj * E[i] * di * np.exp(-1j * S)
            X[j] = 1j * acc
        return X

    @_nb.njit(cache=True, parallel=True)
    def _x_kernel_numba_window(t, E, A, intA, intA2, Ip, n_win, n_taper):  # pragma: no cover - numba only
        """_x_kernel_numba with excursion times limited to n_win samples, the outermost n_taper rolled off by cos^2
        (the weights of ``sfa._kernel_numba_window``); cost O(n_t n_win)."""
        n_t = len(t)
        X = np.zeros(n_t, dtype=np.complex128)
        eps = 1e-6
        dt = t[1] - t[0]
        flat = n_win - n_taper
        for j in _nb.prange(1, n_t):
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
                dI = intA[j] - intA[i]
                ps = -dI / max(tau, eps)
                S = Ip * tau + 0.5 * ps * ps * tau + ps * dI + 0.5 * (intA2[j] - intA2[i])
                pref = (eps + 0.5j * tau) ** (-1.5)
                pj = ps + A[j]
                pi = ps + A[i]
                dj = pj / (pj * pj + 2.0 * Ip) ** 3
                di = pi / (pi * pi + 2.0 * Ip) ** 3
                w = dt * (0.5 if (i == 0 or i == j - 1) else 1.0)
                acc += w * tw * pref * dj * E[i] * di * np.exp(-1j * S)
            X[j] = 1j * acc
        return X
    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False


def _window(t, omega: float, excursion_max, excursion_taper=None):
    """(n_win, n_taper) samples of an excursion window of ``excursion_max`` cycles (None: the full kernel), as
    ``sfa._sfa_setup`` builds it; a window at least as long as the grid is the full kernel."""
    if excursion_max is None:
        return None
    spc = (t[1] - t[0]) * omega / (2 * np.pi)
    n_win = max(int(round(float(excursion_max) / spc)), 1)
    taper = float(excursion_taper) if excursion_taper is not None else min(1.0, 0.5 * float(excursion_max))
    n_taper = int(round(taper / spc))
    if n_win - n_taper >= len(t) - 1:
        return None
    return n_win, n_taper


def _x(t, E, Ip, backend: str = "auto", window=None, survival=None):
    """X[E]; with ``survival`` a(t) the integrand carries a(t) a(t') (the field factor E(t') a(t'), the result times
    a(t))."""
    E_int = None if survival is None else E * survival
    if backend == "numba" or (backend == "auto" and _HAVE_NUMBA):
        if not _HAVE_NUMBA:
            raise RuntimeError("numba is not installed")
        A = -cumulative_trapezoid(E, t, initial=0.0)
        intA = cumulative_trapezoid(A, t, initial=0.0)
        intA2 = cumulative_trapezoid(A * A, t, initial=0.0)
        args = (np.ascontiguousarray(t, float), np.ascontiguousarray(E if E_int is None else E_int, complex),
                np.ascontiguousarray(A, complex), np.ascontiguousarray(intA, complex), np.ascontiguousarray(intA2, complex),
                float(Ip))
        if window is not None:
            X = _x_kernel_numba_window(*args, int(window[0]), int(window[1]))
        else:
            X = _x_kernel_numba(*args)
        return X if survival is None else X * survival
    if backend not in ("auto", "numpy"):
        raise ValueError("backend must be auto, numba or numpy")
    X = _x_kernel(t, E, Ip, window, E_int)
    return X if survival is None else X * survival


def continued_survival(t: np.ndarray, E: np.ndarray, Ip: float, model: str = "adk_cycle") -> np.ndarray:
    """The survival amplitude a(t) = exp(-1/2 int_0^t Gamma dt') of the cycle-averaged ADK rate in the continued
    envelope intensity of a complex field (the positive-P field); for a real field it equals
    ``sfa.ground_state_survival(rate_model="adk_cycle")["amplitude"]``."""
    from .sfa import adk_rate_cycle_averaged_continued, envelope_intensity
    if model != "adk_cycle":
        raise ValueError("only the cycle-averaged rate in the envelope intensity ('adk_cycle') continues to complex fields")
    gamma = adk_rate_cycle_averaged_continued(envelope_intensity(np.asarray(E, complex)), Ip)
    return np.exp(-0.5 * cumulative_trapezoid(gamma, t, initial=0.0))


def sfa_dipole_complex(field: Callable, partner: Optional[Callable], omega: float, Ip: float, *, n_cycles: float = 8.0,
                       pts_per_cycle: int = 200, backend: str = "numpy", excursion_max: Optional[float] = None,
                       excursion_taper: Optional[float] = None, depletion: Optional[str] = None) -> dict:
    """The continued dipole d_c[E] = X[E] + conj(X[E^*]) for a complex field ``field`` with partner field ``partner``
    (the field of the conjugated amplitudes; for a real field, the field itself, or None: one kernel call), on the
    time grid of ``sfa_dipole_response``, with that function's excursion window (``excursion_max`` cycles, the outermost
    ``excursion_taper`` rolled off), and the continued cycle-averaged depletion (``depletion="adk_cycle"``; None: no
    depletion).  Returns t, the complex dipole, the survival amplitude and the radiated amplitude D on the full
    (two-sided) FFT grid."""
    n_t = int(n_cycles * pts_per_cycle)
    T = 2 * np.pi / omega
    t = np.linspace(0.0, n_cycles * T, n_t)
    win = _window(t, omega, excursion_max, excursion_taper)
    E = np.asarray(field(t), complex)
    a = None if depletion is None else continued_survival(t, E, Ip, depletion)
    X = _x(t, E, Ip, backend, win, a)
    if partner is None:
        d = X + np.conj(X)
    else:
        Ep = np.asarray(partner(t), complex)
        ap = None if depletion is None else continued_survival(t, Ep, Ip, depletion)
        d = X + np.conj(_x(t, Ep, Ip, backend, win, ap))
    dt = t[1] - t[0]
    w = np.hanning(n_t)
    Om = np.fft.fftfreq(n_t, dt) * 2 * np.pi
    D = -(Om**2) * np.fft.fft(d * w) * dt
    return {"t": t, "dipole": d, "omega_grid": Om, "amplitude": D, "harmonics": Om / omega,
            "survival_amplitude": np.ones(n_t) if a is None else a}


def continued_spectrum(res: dict) -> tuple:
    """The continued harmonic intensity D(Omega) D(-Omega) on the non-negative frequencies (the order of
    ``sfa_dipole_response``'s rfft grid), and those harmonic orders."""
    D = res["amplitude"]
    n = D.size
    pos = np.arange(n // 2 + 1)
    neg = (-pos) % n
    return np.abs(res["harmonics"][pos]), D[pos] * D[neg]
