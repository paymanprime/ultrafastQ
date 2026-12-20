# SPDX-License-Identifier: MIT
"""Exact derivatives of phase-space functionals by automatic differentiation in JAX. JAX is an optional dependency.

The Moyal series of :mod:`theory.expansion` needs the mode Laplacian Delta F = 1/4 sum_k (d^2/dx_k^2 + d^2/dy_k^2) of a
functional F(alpha), alpha_k = x_k + i y_k, and its powers.  The expansion takes them by central differences with
Richardson extrapolation (an error estimate per derivative).  A functional written in ``jax.numpy`` has them exactly
(to round-off): :class:`JaxFunctional` wraps one, so that it is called like any batched functional, and
:func:`jax_mode_laplacian` / :func:`jax_laplacian_power` give Delta F and Delta^m F by forward-over-reverse
differentiation (the diagonal of the Hessian in the 2M real coordinates; nested for the powers).
``normal_order_average(..., spec=DerivativeSpec(autodiff=True))`` uses them for such functionals; the derivative error
is then zero, and the series' other errors (sampling, truncation) are unchanged.

:func:`sfa_intensity_functional_jax` is the windowed SFA harmonic intensity of ``semiclassical.sfa_complex`` (the
Lewenstein dipole with the excursion window, Hann window and -Omega^2 FT) in JAX, on the time grid of the library's
kernel; on real fields it equals the numpy kernel to round-off (the check of the tests).  Double precision is switched
on (``jax_enable_x64``) when JAX is first used here.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

__all__ = ["JAX_AVAILABLE", "JaxFunctional", "jax_mode_laplacian", "jax_laplacian_power", "sfa_intensity_functional_jax"]

try:
    import jax  # noqa: F401
    JAX_AVAILABLE = True
except Exception:                                                    # pragma: no cover
    JAX_AVAILABLE = False


def _jax():
    if not JAX_AVAILABLE:                                            # pragma: no cover
        raise ImportError("JAX is an optional dependency: pip install jax")
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


class JaxFunctional:
    """A functional F(alpha) of M complex amplitudes written in ``jax.numpy`` (``fn``: alpha (M,) complex -> (K,) or
    scalar real), callable on a batch alpha (n, M) like the functionals of the expansion (returns (n, K)).  Write |z|^2
    as Re(z)^2 + Im(z)^2: ``jnp.abs`` has no derivative at zero, and JAX's convention there (zero) would remove the
    higher derivatives of |z|^{2k} at z = 0."""

    def __init__(self, fn: Callable, n_modes: int):
        self.jax_fn = fn
        self.n_modes = int(n_modes)
        self._batched = None
        self._laplacians: dict = {}                                  # compiled Delta^m, built once per power

    def _real_fn(self):
        jax = _jax()
        import jax.numpy as jnp
        M, f = self.n_modes, self.jax_fn

        def g(u):
            return jnp.atleast_1d(f(u[:M] + 1j * u[M:]))
        return jax, jnp, g

    def __call__(self, alpha: np.ndarray) -> np.ndarray:
        jax, jnp, g = self._real_fn()
        if self._batched is None:
            self._batched = jax.jit(jax.vmap(g))
        a = np.asarray(alpha, complex).reshape(np.shape(alpha)[0], -1)
        return np.asarray(self._batched(jnp.asarray(np.concatenate([a.real, a.imag], axis=1))))


def _laplacian_of(g, n_real: int):
    """u -> 1/4 sum_i d^2 g / du_i^2 (forward-over-reverse, one Hessian-vector product per coordinate)."""
    jax = _jax()
    import jax.numpy as jnp
    eye = jnp.eye(n_real)

    def lap(u):
        def hv(e):
            return jax.jvp(lambda v: jax.jacrev(g)(v) @ e, (u,), (e,))[1]
        return 0.25 * jnp.sum(jax.vmap(hv)(eye), axis=0)
    return lap


def jax_laplacian_power(F: JaxFunctional, alpha: np.ndarray, m: int = 1, chunk: int = 4) -> np.ndarray:
    """Delta^m F at the samples ``alpha`` (n, M), exact to round-off, shape (n, K).  The samples go through in chunks of
    ``chunk`` (the last one padded), so that one compilation serves every call and the memory of reverse mode stays
    bounded."""
    jax, jnp, g = F._real_fn()
    if int(m) not in F._laplacians:
        n_real = 2 * F.n_modes
        h = g
        for _ in range(int(m)):
            h = _laplacian_of(h, n_real)
        F._laplacians[int(m)] = jax.jit(jax.vmap(h))
    a = np.asarray(alpha, complex).reshape(np.shape(alpha)[0], -1)
    u = np.concatenate([a.real, a.imag], axis=1)
    n, c = u.shape[0], int(chunk)
    pad = (-n) % c
    if pad:
        u = np.concatenate([u, np.repeat(u[-1:], pad, axis=0)])
    out = [np.asarray(F._laplacians[int(m)](jnp.asarray(u[i:i + c]))) for i in range(0, u.shape[0], c)]
    return np.concatenate(out)[:n]


def jax_mode_laplacian(F: JaxFunctional, alpha: np.ndarray) -> np.ndarray:
    """Delta F at the samples (the first power of :func:`jax_laplacian_power`)."""
    return jax_laplacian_power(F, alpha, 1)


def sfa_intensity_functional_jax(field_map, Ip: float, orders: Sequence[float], *, n_cycles: float = 4.0, pts_per_cycle: int = 200,
                                 excursion_max: Optional[float] = None, excursion_taper: Optional[float] = None) -> JaxFunctional:
    """The SFA harmonic intensities |D(q omega)|^2 at the rfft bins nearest the ``orders`` q, for the real field
    ``field_map.field_fn(alpha)``, as a :class:`JaxFunctional` (module docstring).  The time grid, the windows and the
    dipole are those of ``semiclassical.sfa_complex.sfa_dipole_complex`` and ``continued_spectrum``."""
    _jax()                                                            # JAX with 64-bit floats, or the error that names the extra
    import jax.numpy as jnp

    from ..semiclassical.sfa_complex import _taper_weights, _window
    omega = float(field_map.omega)
    n_t = int(n_cycles * pts_per_cycle)
    t = np.linspace(0.0, n_cycles * 2 * np.pi / omega, n_t)
    dt = float(t[1] - t[0])
    win = _window(t, omega, excursion_max, excursion_taper)
    n_win = n_t - 1 if win is None else int(win[0])
    K = np.arange(1, n_win + 1)                                      # excursion in samples
    J = np.arange(n_t)
    I = J[:, None] - K[None, :]                                      # birth index of (j, k)
    valid = I >= 0
    Ic = np.clip(I, 0, None)
    taper = np.ones(K.size) if win is None else _taper_weights(K, int(win[0]), int(win[1]))
    wts = dt * taper[None, :] * np.where((I == 0) | (I == J[:, None] - 1), 0.5, 1.0) * valid
    ph = omega * t + float(field_map.cep)
    U = np.array([2.0 * e * np.asarray(u(t), float) for e, u in zip(field_map.eps, field_map.envelopes)])   # (M, n_t)
    cosp, sinp = jnp.asarray(U * np.cos(ph)[None, :]), jnp.asarray(U * np.sin(ph)[None, :])
    hann = jnp.asarray(np.hanning(n_t))
    Om = 2 * np.pi * np.fft.rfftfreq(n_t, dt)
    bins = np.array([int(np.argmin(np.abs(Om / omega - q))) for q in orders])
    Omb = jnp.asarray(Om[bins])
    tau = jnp.asarray(K * dt)
    Ic_j, wts_j = jnp.asarray(Ic), jnp.asarray(wts)
    eps0 = 1e-6

    def ctrap(y):                                                    # cumulative trapezoid with initial 0
        return jnp.concatenate([jnp.zeros(1, y.dtype), jnp.cumsum(0.5 * (y[1:] + y[:-1]) * dt)])

    def dip(p):
        return p / (p**2 + 2.0 * Ip) ** 3

    def fn(alpha):
        E = jnp.real(alpha) @ cosp + jnp.imag(alpha) @ sinp            # (n_t,), real
        A = -ctrap(E)
        iA, iA2 = ctrap(A), ctrap(A * A)
        dI = iA[:, None] - iA[Ic_j]
        ps = -dI / tau[None, :]
        S = Ip * tau[None, :] + 0.5 * ps**2 * tau[None, :] + ps * dI + 0.5 * (iA2[:, None] - iA2[Ic_j])
        pref = (eps0 + 0.5j * tau[None, :]) ** (-1.5)
        amp = pref * dip(ps + A[:, None]) * E[Ic_j] * dip(ps + A[Ic_j]) * jnp.exp(-1j * S)
        X = 1j * jnp.sum(wts_j * amp, axis=1)
        d = 2.0 * jnp.real(X)
        D = -(Omb**2) * jnp.fft.rfft(d * hann)[bins] * dt
        return jnp.real(D) ** 2 + jnp.imag(D) ** 2
    out = JaxFunctional(fn, field_map.n_modes)
    out.time_grid, out.bins = t, bins
    return out
