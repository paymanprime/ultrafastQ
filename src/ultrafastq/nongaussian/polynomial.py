# SPDX-License-Identifier: MIT
"""General-degree polynomial×Gaussian states.

The LCoG of :mod:`.states` carries prefactors of degree ≤ 2.  This module
provides the single-mode generalization: components ``c · q(z) · N(z; μ, Σ)``
with ``q`` a polynomial in ``(x, p)`` of any degree, stored as a
coefficient array ``q[i, j]`` for ``x^i p^j``.  Everything reduces to two
primitives — polynomial substitution ``q(Az + b)`` (for symplectic maps,
displacements and the loss channel) and the Gaussian expectation
``E[q(z)]`` for ``z ~ N(μ, Σ)`` with complex ``μ`` (by whitening and the
standard-normal moments ``E[w^a] = (a−1)!!``), which give the Wigner
function, norm, moments of any order, photon-number statistics and the
phase quantum Fisher information ``4 Var(n̂)`` of pure states.

Constructors: Fock states ``|n⟩`` (``W_n = (−1)^n L_n(2|z|²) e^{−|z|²}/π``,
degree 2n), photon-added coherent states from the Fock expansion, and
finite GKP states as squeezed superpositions (which the degree-2 LCoG
already represents exactly and are provided there).

Scope of the monomial basis.  The coefficients of ``W_n`` alternate in sign and grow with n, so every sum over them
(norm, moments, overlaps) cancels: a Fock state's norm is a sum of terms of size 3ⁿ.  The Fock-state polynomials are
therefore built up to ``n = FOCK_DEGREE_LIMIT`` only, and the photon-number distribution of a state does not use
them: it is the Fourier transform of the characteristic function of the photon number, whose kernel is a Gaussian
(:meth:`PolyGaussianState.photon_distribution`), with the rounding error of the state's own polynomial sums estimated
and refused above 10⁻⁶.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial
from typing import Optional, Sequence

import numpy as np
from scipy.special import comb
from scipy.special import gammaln as _gammaln

#: the largest n for which :meth:`PolyGaussianState.fock` builds ``W_n`` in the monomial basis: the norm of ``W_n`` is a
#: sum of terms of size 3ⁿ and the photon-number variance one of size n²3ⁿ, which keeps 10⁻⁶ up to here in double precision
FOCK_DEGREE_LIMIT = 16
#: the rounding error above which :meth:`PolyGaussianState.photon_distribution` refuses a state's polynomial sums
ROUNDING_TOLERANCE = 1e-6

# ---------------------------------------------------------------------------
# 2-D polynomial arithmetic on coefficient arrays q[i, j] ↔ x^i p^j
# ---------------------------------------------------------------------------

def poly_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _poly_mul_direct(a, b)


def _poly_mul_direct(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, complex)
    b = np.asarray(b, complex)
    out = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1), complex)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if a[i, j] != 0:
                out[i:i + b.shape[0], j:j + b.shape[1]] += a[i, j] * b
    return out


def poly_pow_linear(c: Sequence[complex], n: int) -> np.ndarray:
    """(c0 + c1 x + c2 p)^n as a coefficient array."""
    base = np.zeros((2, 2), complex)
    base[0, 0], base[1, 0], base[0, 1] = c[0], c[1], c[2]
    out = np.ones((1, 1), complex)
    for _ in range(n):
        out = _poly_mul_direct(out, base)
    return out


def poly_substitute(q: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """q(z') with z' = A z + b, i.e. x' = A00 x + A01 p + b0, p' = A10 x + A11 p + b1."""
    q = np.asarray(q, complex)
    A = np.asarray(A, complex)
    b = np.asarray(b, complex)
    deg = q.shape[0] + q.shape[1] - 2
    out = np.zeros((deg + 1, deg + 1), complex)
    xp = [poly_pow_linear([b[0], A[0, 0], A[0, 1]], i) for i in range(q.shape[0])]
    pp = [poly_pow_linear([b[1], A[1, 0], A[1, 1]], j) for j in range(q.shape[1])]
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            if q[i, j] != 0:
                term = q[i, j] * _poly_mul_direct(xp[i], pp[j])
                out[:term.shape[0], :term.shape[1]] += term
    return out


def poly_eval(q: np.ndarray, X: np.ndarray, P: np.ndarray) -> np.ndarray:
    out = np.zeros(np.broadcast(X, P).shape, complex)
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            if q[i, j] != 0:
                out = out + q[i, j] * X**i * P**j
    return out


def _double_factorial_moment(a: int) -> float:
    """E[w^a] for w ~ N(0,1): (a−1)!! for even a, 0 for odd a."""
    if a % 2:
        return 0.0
    return float(np.prod(np.arange(a - 1, 0, -2, dtype=float))) if a > 0 else 1.0      # in floats: 35!! exceeds int64


def gaussian_expectation(q: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> complex:
    """E[q(z)] for z ~ N(μ, Σ) with complex μ (analytic continuation)."""
    L = np.linalg.cholesky(np.asarray(sigma, float))
    qw = poly_substitute(q, L, np.asarray(mu, complex))          # q(μ + L w), w standard normal
    tot = 0j
    for i in range(qw.shape[0]):
        for j in range(qw.shape[1]):
            if qw[i, j] != 0:
                tot += qw[i, j] * _double_factorial_moment(i) * _double_factorial_moment(j)
    return complex(tot)


# ---------------------------------------------------------------------------
# fast primitives: the products as 2-D convolutions, Gaussian moments by Stein's recurrence; used by the photon-number
# distribution and the conditioning of ``heralding`` (the functions above keep the arithmetic of the stored results)
# ---------------------------------------------------------------------------

def _trim(q: np.ndarray) -> np.ndarray:
    """The coefficient array without trailing all-zero rows and columns (at least 1 x 1)."""
    q = np.asarray(q, complex)
    nz = np.argwhere(q != 0)
    if nz.size == 0:
        return np.zeros((1, 1), complex)
    return q[:nz[:, 0].max() + 1, :nz[:, 1].max() + 1]


def _conv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product of two coefficient arrays: their full 2-D convolution."""
    from scipy.signal import convolve2d
    return convolve2d(np.asarray(a, complex), np.asarray(b, complex))


def gaussian_moments(mu: np.ndarray, sigma: np.ndarray, imax: int, jmax: int) -> np.ndarray:
    """M[i, j] = E[x^i p^j] for (x, p) ~ N(mu, sigma), mu complex (analytic continuation), by Stein's identity
    E[(x - mu_x) f] = s_xx E[d_x f] + s_xp E[d_p f]:
    M[i, j] = mu_x M[i-1, j] + (i-1) s_xx M[i-2, j] + j s_xp M[i-1, j-1], and the same in p for i = 0."""
    mx, mp = complex(mu[0]), complex(mu[1])
    sxx, sxp, spp = float(sigma[0, 0]), float(0.5 * (sigma[0, 1] + sigma[1, 0])), float(sigma[1, 1])
    M = np.zeros((imax + 1, jmax + 1), complex)
    M[0, 0] = 1.0
    for j in range(1, jmax + 1):
        M[0, j] = mp * M[0, j - 1] + ((j - 1) * spp * M[0, j - 2] if j >= 2 else 0.0)
    for i in range(1, imax + 1):
        M[i, :] = mx * M[i - 1, :]
        if i >= 2:
            M[i, :] += (i - 1) * sxx * M[i - 2, :]
        M[i, 1:] += np.arange(1, jmax + 1) * sxp * M[i - 1, :-1]
    return M


def _expect(q: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> complex:
    q = np.asarray(q, complex)
    M = gaussian_moments(mu, sigma, q.shape[0] - 1, q.shape[1] - 1)
    return complex(np.sum(q * M))


def _expect_with_scale(q: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> tuple:
    """(E[q(z)], sum of the magnitudes of the terms of that sum) for z ~ N(mu, sigma): the second number times the
    machine epsilon estimates the rounding error of the first."""
    q = _trim(q)
    M = gaussian_moments(mu, sigma, q.shape[0] - 1, q.shape[1] - 1)
    return complex(np.sum(q * M)), float(np.sum(np.abs(q * M)))


def _moments_on_circle(mx: np.ndarray, mp: np.ndarray, sxx: np.ndarray, sxp: np.ndarray, spp: np.ndarray,
                       imax: int, jmax: int) -> np.ndarray:
    """``gaussian_moments`` for arrays of complex means and complex covariance entries (one Gaussian per array entry):
    M[i, j, ...] = E[x^i p^j], by the same recurrence."""
    M = np.zeros((imax + 1, jmax + 1) + np.shape(mx), complex)
    M[0, 0] = 1.0
    for j in range(1, jmax + 1):
        M[0, j] = mp * M[0, j - 1] + ((j - 1) * spp * M[0, j - 2] if j >= 2 else 0.0)
    for i in range(1, imax + 1):
        M[i] = mx * M[i - 1]
        if i >= 2:
            M[i] += (i - 1) * sxx * M[i - 2]
        for j in range(1, jmax + 1):
            M[i, j] += j * sxp * M[i - 1, j - 1]
    return M


def _ddir(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(v . grad) q, vectorized."""
    q = np.asarray(q, complex)
    out = np.zeros_like(q)
    if q.shape[0] > 1:
        out[:-1, :] += v[0] * np.arange(1, q.shape[0])[:, None] * q[1:, :]
    if q.shape[1] > 1:
        out[:, :-1] += v[1] * np.arange(1, q.shape[1])[None, :] * q[:, 1:]
    return out


def _smooth(q: np.ndarray, Sc: np.ndarray) -> np.ndarray:
    """Q(u) = E_w[q(u + L w)], L L^T = Sc, w standard normal: sum_ab E[w1^a] E[w2^b] / (a! b!) d^a_{L e1} d^b_{L e2} q."""
    q = np.asarray(q, complex)
    L = np.linalg.cholesky(np.asarray(Sc, float))
    deg = q.shape[0] + q.shape[1] - 2
    q = _trim(q)
    deg = q.shape[0] + q.shape[1] - 2
    out = np.zeros_like(q)
    da = q.copy()
    for a in range(deg + 1):
        if a % 2 == 0:
            db = da.copy()
            for b in range(deg + 1 - a):
                if b % 2 == 0 and np.any(db):
                    out += db * (_double_factorial_moment(a) * _double_factorial_moment(b) / (factorial(a) * factorial(b)))
                db = _ddir(db, L[:, 1])
        da = _ddir(da, L[:, 0])
        if not np.any(da):
            break
    return out


def _subst(q: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """q(A z + b) by convolutions of the powers of the two linear forms."""
    q = np.asarray(q, complex)
    A = np.asarray(A, complex)
    b = np.asarray(b, complex)
    deg = q.shape[0] + q.shape[1] - 2
    lx = np.zeros((2, 2), complex)
    lx[0, 0], lx[1, 0], lx[0, 1] = b[0], A[0, 0], A[0, 1]
    lp = np.zeros((2, 2), complex)
    lp[0, 0], lp[1, 0], lp[0, 1] = b[1], A[1, 0], A[1, 1]
    xp = [np.ones((1, 1), complex)]
    for _ in range(1, q.shape[0]):
        xp.append(_conv(xp[-1], lx))
    pp = [np.ones((1, 1), complex)]
    for _ in range(1, q.shape[1]):
        pp.append(_conv(pp[-1], lp))
    out = np.zeros((deg + 1, deg + 1), complex)
    for j in range(q.shape[1]):
        col = q[:, j]
        if not np.any(col):
            continue
        acc = np.zeros((q.shape[0], q.shape[0]), complex)
        for i in range(q.shape[0]):
            if col[i] != 0:
                acc[:xp[i].shape[0], :xp[i].shape[1]] += col[i] * xp[i]
        term = _conv(acc, pp[j])
        out[:term.shape[0], :term.shape[1]] += term[:deg + 1, :deg + 1]
    return _trim(out)


def _fock_polynomial(n: int) -> np.ndarray:
    """The coefficient array of (−1)^n L_n(2(x² + p²)): the polynomial of W_n = q N(z; 0, ½𝟙)."""
    # Laguerre L_n(u) = Σ_k (−1)^k C(n,k) u^k / k!, u = 2(x²+p²)
    q = np.zeros((2 * n + 1, 2 * n + 1), complex)
    r2 = np.zeros((3, 3), complex)
    r2[2, 0] = 1.0
    r2[0, 2] = 1.0
    term = np.ones((1, 1), complex)
    for k in range(n + 1):
        coef = (-1) ** k * comb(n, k, exact=True) * 2.0**k / factorial(k)
        q[:term.shape[0], :term.shape[1]] += coef * term
        term = _poly_mul_direct(term, r2)
    q *= (-1) ** n
    return q


def fock_diagonal(components: Sequence, origin: np.ndarray, n_max: int, reach: float = 0.0) -> tuple:
    """(⟨k|A|k⟩ for k = 0..n_max, the estimated rounding error) of the operator A whose Wigner function is the sum of the
    polynomial × Gaussian ``components`` about ``origin`` (complex for a non-Hermitian sum, such as one cross term of a
    superposition), from the characteristic function of the photon number,

        G(θ) = Tr[A e^{iθn̂}] = Σ_k ⟨k|A|k⟩ e^{ikθ} = ∫ W_A(z) · 2/(1+t) · exp[−(1−t)/(1+t) |z|²] d²z,   t = e^{iθ}.

    The Weyl symbol of t^n̂ is a Gaussian, so each component contributes a closed-form Gaussian integral times the mean
    of its polynomial under the tilted Gaussian, both regular on the whole unit circle.  G is sampled on N_θ points and
    the diagonal elements are its discrete Fourier transform: no Fock-state polynomial enters, and the values carry
    round-off only, at any ``n_max`` and any displacement.  N_θ is a power of two that covers ``n_max`` and ``reach``
    (the photon numbers the operator is known to hold), doubled until the aliased weight at its upper end is below
    10⁻¹² (at most 2²² points).  The rounding error is the machine epsilon times the mean magnitude of the terms of
    the polynomial sums; it is absolute, so a probability far below it has no digits.  A Gaussian component of vacuum
    covariance (a coherent state, or the cross term of two) needs no Fourier sum: its diagonal is the Poisson law
    λ^k e^{−λ}/k! of the complex parameter λ = (μ_abs·μ_abs)/2, evaluated in logarithms with relative accuracy at any
    count."""
    n_max = int(n_max)
    if n_max < 0:
        raise ValueError("n_max is not negative")
    o = np.asarray(origin, float)
    comps, closed = [], np.zeros(n_max + 1, complex)
    ks = np.arange(n_max + 1)
    for cp in components:
        if cp.c == 0:
            continue
        qc = _trim(cp.q)
        if qc.shape == (1, 1) and np.allclose(cp.sigma, 0.5 * np.eye(2), rtol=0.0, atol=1e-15):
            m_abs = np.asarray(cp.mu, complex) + o
            lam = 0.5 * (m_abs[0] ** 2 + m_abs[1] ** 2)
            if lam == 0:
                closed[0] += cp.c * qc[0, 0]
            else:
                closed += cp.c * qc[0, 0] * np.exp(ks * np.log(lam) - lam - _gammaln(ks + 1.0))
        else:
            comps.append(cp)
    if not comps:
        return closed, 0.0
    n_theta = 1 << int(np.ceil(np.log2(max(n_max + 1, reach, 64.0))))
    eps = np.finfo(float).eps
    while True:
        t = np.exp(2j * np.pi * np.arange(n_theta) / n_theta)
        G = np.zeros(n_theta, complex)
        scale = np.zeros(n_theta)
        for cp in comps:
            sig, U = np.linalg.eigh(0.5 * (np.asarray(cp.sigma, float) + np.asarray(cp.sigma, float).T))
            d = (1.0 + 2.0 * sig)[:, None] + t[None, :] * (1.0 - 2.0 * sig)[:, None]         # Re d > 0 on the circle
            v = U.T @ (np.asarray(cp.mu, complex) + o)
            amp = cp.c * 2.0 / (np.sqrt(d[0]) * np.sqrt(d[1])) * np.exp(-(1.0 - t) * (v[0] ** 2 / d[0] + v[1] ** 2 / d[1]))
            qc = _trim(cp.q)
            if qc.shape == (1, 1):
                G += amp * qc[0, 0]
                scale += np.abs(amp * qc[0, 0])
                continue
            w = U.T @ np.asarray(cp.mu, complex)
            so = U.T @ (np.asarray(cp.sigma, float) @ o)
            me = ((1.0 + t)[None, :] * w[:, None] - 2.0 * (1.0 - t)[None, :] * so[:, None]) / d          # tilted mean
            se = (1.0 + t)[None, :] * sig[:, None] / d                                                   # ... covariance
            mx, mp = U[0, 0] * me[0] + U[0, 1] * me[1], U[1, 0] * me[0] + U[1, 1] * me[1]
            sxx = U[0, 0] ** 2 * se[0] + U[0, 1] ** 2 * se[1]
            sxp = U[0, 0] * U[1, 0] * se[0] + U[0, 1] * U[1, 1] * se[1]
            spp = U[1, 0] ** 2 * se[0] + U[1, 1] ** 2 * se[1]
            terms = qc[:, :, None] * _moments_on_circle(mx, mp, sxx, sxp, spp, qc.shape[0] - 1, qc.shape[1] - 1)
            G += amp * np.sum(terms, axis=(0, 1))
            scale += np.abs(amp) * np.sum(np.abs(terms), axis=(0, 1))
        rounding = float(eps * np.mean(scale))
        P = np.fft.fft(G) / n_theta
        tail = float(np.sum(np.abs(P[n_theta - n_theta // 8:])))
        if tail < 1e-12 + 64.0 * rounding or n_theta >= (1 << 22):
            break
        n_theta *= 2
    return P[:n_max + 1] + closed, rounding


# ---------------------------------------------------------------------------
# components and state
# ---------------------------------------------------------------------------

@dataclass
class PolyComponent:
    c: complex
    mu: np.ndarray            # complex (2,)
    sigma: np.ndarray         # real (2,2)
    q: np.ndarray = field(default_factory=lambda: np.ones((1, 1), complex))

    @property
    def degree(self) -> int:
        return self.q.shape[0] + self.q.shape[1] - 2


class PolyGaussianState:
    """Single-mode linear combination of general-degree polynomial×Gaussian
    components with a real origin (displaced frame as in the LCoG)."""

    def __init__(self, components: Sequence[PolyComponent], origin: Optional[np.ndarray] = None):
        self.components = list(components)
        self.origin = np.zeros(2) if origin is None else np.asarray(origin, float)

    # -------------------------------------------------------------- builders
    @classmethod
    def fock(cls, n: int) -> "PolyGaussianState":
        """|n⟩: W_n = (−1)^n L_n(2 r²) N(z; 0, ½𝟙) with r² = x² + p², for n up to ``FOCK_DEGREE_LIMIT``.

        The monomial coefficients of ``L_n`` alternate, and sums over them cancel (the norm is a sum of terms of size
        3ⁿ, the photon-number variance one of size n²3ⁿ): above the limit the digits of every derived quantity are
        lost, so a larger n raises ``ValueError``.  Photon-number distributions of low-degree states need no Fock
        polynomial at any n (:meth:`photon_distribution`)."""
        n = int(n)
        if n < 0:
            raise ValueError("a photon number is not negative")
        if n > FOCK_DEGREE_LIMIT:
            raise ValueError(f"the Wigner polynomial of |{n}> is not representable in the monomial basis in double "
                             f"precision: sums over its coefficients cancel as 3^n, and n is limited to "
                             f"{FOCK_DEGREE_LIMIT}")
        return cls([PolyComponent(1.0, np.zeros(2, complex), 0.5 * np.eye(2), _fock_polynomial(n))])

    @classmethod
    def from_lcog(cls, state) -> "PolyGaussianState":
        """Import a degree-≤2 :class:`SumOfGaussians`."""
        comps = []
        for cp in state.components:
            q = np.zeros((3, 3), complex)
            q[0, 0] = cp.a0
            q[1, 0] = cp.b[0]
            q[0, 1] = cp.b[1]
            q[2, 0] = cp.M[0, 0]
            q[0, 2] = cp.M[1, 1]
            q[1, 1] = cp.M[0, 1] + cp.M[1, 0]
            comps.append(PolyComponent(cp.c, cp.mu.copy(), cp.sigma.copy(), q))
        return cls(comps, origin=state.origin.copy())

    # -------------------------------------------------------------- evaluation
    def wigner(self, x: np.ndarray, p: np.ndarray, *, indexing: str = "ij") -> np.ndarray:
        """W on the grid of the quadrature axes; ``indexing="ij"`` (default) has rows x and columns p, ``"xy"`` rows p
        and columns x, as on every ``wigner`` of the two state cores."""
        X, P = np.meshgrid(np.asarray(x, float) - self.origin[0], np.asarray(p, float) - self.origin[1],
                           indexing=indexing)
        W = np.zeros_like(X, dtype=complex)
        for cp in self.components:
            Si = np.linalg.inv(cp.sigma)
            dx, dp = X - cp.mu[0], P - cp.mu[1]
            expo = -0.5 * (Si[0, 0] * dx * dx + (Si[0, 1] + Si[1, 0]) * dx * dp + Si[1, 1] * dp * dp)
            if cp.c == 0:
                continue
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                g = np.exp(np.log(abs(cp.c)) + expo + 1j * np.angle(cp.c)) / (2 * np.pi * np.sqrt(np.linalg.det(cp.sigma)))
                W += poly_eval(cp.q, X, P) * g
        return np.real(np.nan_to_num(W))

    def moment(self, i: int, j: int) -> complex:
        """∫ x^i p^j W(z) d²z (relative to the origin)."""
        mono = np.zeros((i + 1, j + 1), complex)
        mono[i, j] = 1.0
        tot = 0j
        for cp in self.components:
            tot += cp.c * gaussian_expectation(_poly_mul_direct(cp.q, mono), cp.mu, cp.sigma)
        return tot

    def norm(self) -> float:
        return float(np.real(self.moment(0, 0)))

    def normalized(self) -> "PolyGaussianState":
        n = self.norm()
        return PolyGaussianState([PolyComponent(cp.c / n, cp.mu, cp.sigma, cp.q) for cp in self.components], self.origin)

    def photon_statistics(self) -> dict:
        """⟨n⟩ and Var n from the symmetric moments of R = x² + p² (absolute coordinates): ⟨R⟩_W = 2⟨n⟩ + 1 and
        ⟨R²⟩_W = 4⟨n²⟩ + 4⟨n⟩ + 2, so that Var n = (Var_W R − 1)/4.

        With the origin o and z relative to it, R = |o|² + B, B = 2 o·z + |z|², and Var_W R = Var_W B: the variance
        is formed from terms of size |o|² at most, never from differences of |o|⁴-sized numbers, and is accurate at
        any brightness.  The rounding error of the polynomial sums is estimated from the magnitudes of their terms;
        ``ArithmeticError`` when it exceeds ``ROUNDING_TOLERANCE`` relative to the variance scale ⟨n⟩ + 1 (a
        polynomial of high degree, whose monomial coefficients cancel)."""
        o = np.asarray(self.origin, float)
        q_b = np.zeros((3, 3), complex)                      # B = 2 o.z + x^2 + p^2
        q_b[1, 0], q_b[0, 1], q_b[2, 0], q_b[0, 2] = 2 * o[0], 2 * o[1], 1.0, 1.0
        q_b2 = _poly_mul_direct(q_b, q_b)
        m0 = b1 = b2 = 0j
        scale = 0.0
        for cp in self.components:
            if cp.c == 0:
                continue
            qc = _trim(cp.q)
            v0, _ = _expect_with_scale(qc, cp.mu, cp.sigma)
            v1, _ = _expect_with_scale(_conv(qc, q_b), cp.mu, cp.sigma)
            v2, a2 = _expect_with_scale(_conv(qc, q_b2), cp.mu, cp.sigma)
            m0 += cp.c * v0
            b1 += cp.c * v1
            b2 += cp.c * v2
            scale += abs(cp.c) * a2
        m = float(np.real(m0))
        eb = float(np.real(b1)) / m
        eb2 = float(np.real(b2)) / m
        mean_n = (float(o @ o) + eb - 1.0) / 2.0
        var = (eb2 - eb**2 - 1.0) / 4.0
        rounding = np.finfo(float).eps * scale / (4.0 * abs(m))
        if rounding > ROUNDING_TOLERANCE * (abs(mean_n) + 1.0):
            raise ArithmeticError(f"the photon-number variance is a sum of polynomial terms of size {scale / abs(m):.2e} "
                                  f"(estimated rounding error {rounding:.1e}): the monomial coefficients of a polynomial "
                                  f"of degree {max(cp.degree for cp in self.components)} cancel beyond double precision")
        return {"mean_n": float(mean_n), "var_n": float(var),
                "mandel_q": float((var - mean_n) / mean_n) if mean_n > 0 else float("nan"),
                "qfi_phase_pure": float(4 * var)}

    def photon_distribution(self, n_max: int) -> np.ndarray:
        """P(k) = ⟨k|ρ|k⟩ for k = 0..n_max, as the Fourier coefficients of the characteristic function of the photon
        number, G(θ) = Tr[ρ e^{iθn̂}] = Σ_k P(k) e^{ikθ} (:func:`fock_diagonal`): each component contributes a Gaussian
        integral and the mean of its polynomial, and no Fock-state polynomial enters, so the values carry round-off only
        at any ``n_max`` and any displacement (a coherent state gives its Poisson law to 10⁻¹⁵ at n = 60).

        Raises ``ArithmeticError`` when the rounding error of the state's own polynomial sums, estimated from the
        magnitudes of their terms, exceeds ``ROUNDING_TOLERANCE`` (a polynomial of high degree, whose monomial
        coefficients cancel), or when a probability is negative beyond that tolerance (the components are not a
        state)."""
        try:
            ps = self.photon_statistics()
            reach = ps["mean_n"] + 12.0 * np.sqrt(max(ps["var_n"], 0.0)) + 32.0
        except ArithmeticError:
            reach = 0.0
        P, rounding = fock_diagonal(self.components, self.origin, n_max, reach)
        if rounding > ROUNDING_TOLERANCE:
            raise ArithmeticError(f"the polynomial sums of this state carry an estimated rounding error of {rounding:.1e}: "
                                  f"the monomial coefficients of a polynomial of degree "
                                  f"{max(cp.degree for cp in self.components)} cancel beyond double precision")
        out = np.real(P)
        if out.min() < -(ROUNDING_TOLERANCE + 1e3 * rounding) * max(1.0, float(np.abs(out).max())):
            raise ArithmeticError(f"a probability of {out.min():.2e}: the components are not a state")
        return out

    # -------------------------------------------------------------- channels
    def apply_symplectic(self, S: np.ndarray) -> "PolyGaussianState":
        S = np.asarray(S, float)
        Si = np.linalg.inv(S)
        out = [PolyComponent(cp.c, S @ cp.mu, S @ cp.sigma @ S.T, poly_substitute(cp.q, Si, np.zeros(2)))
               for cp in self.components]
        return PolyGaussianState(out, S @ self.origin)

    def displace(self, d: np.ndarray) -> "PolyGaussianState":
        return PolyGaussianState([PolyComponent(cp.c, cp.mu, cp.sigma, cp.q) for cp in self.components],
                                 self.origin + np.asarray(d, float))

    def loss(self, eta: float) -> "PolyGaussianState":
        """Pure loss: W'(z) = ∫ W((z − √(1−η) ξ)/√η)/η · N(ξ; 0, ½𝟙) dξ; each
        polynomial×Gaussian component maps to a polynomial×Gaussian with
        μ → √η μ, Σ → ηΣ + (1−η)½𝟙 and the polynomial given by the Gaussian
        expectation of q over the conditional variable.  ``eta`` lies in [0, 1] (``ValueError`` otherwise: a
        transmission above one is not a channel)."""
        eta = float(eta)
        if not 0.0 <= eta <= 1.0:
            raise ValueError("the transmission of a loss channel lies in [0, 1]")
        s = np.sqrt(eta)
        out = []
        for cp in self.components:
            Sig2 = eta * cp.sigma + (1 - eta) * 0.5 * np.eye(2)
            mu2 = s * cp.mu
            # z_old | z_new ~ N(m(z_new), Sc): m = cp.mu + K (z_new − mu2), K = s Σ Sig2^{-1}
            K = s * cp.sigma @ np.linalg.inv(Sig2)
            Sc = cp.sigma - K @ (s * cp.sigma)          # Σ − ηΣΣ₂⁻¹Σ
            Sc = 0.5 * (Sc + Sc.T) + 1e-15 * np.eye(2)
            # q evaluated at z_old = m(z_new) + L w  → polynomial in z_new and w; average over w
            A = K
            b0 = cp.mu - K @ mu2
            qz = _gaussian_smooth(cp.q, A, b0, Sc)     # E_w[q(A z + b0 + L w)] as a polynomial in z
            out.append(PolyComponent(cp.c, mu2, Sig2, qz))
        return PolyGaussianState(out, s * self.origin)

    def _window(self, pad: float = 6.0) -> tuple:
        """(half-width, largest grid step) of a square grid about the origin that holds and resolves every component:
        the largest real mean plus ``pad`` + √degree standard deviations along the widest axis (a polynomial of degree d
        moves the weight out to about √d standard deviations), and a step of a quarter of the narrowest standard
        deviation or an eighth of the shortest interference fringe 2π/|Σ⁻¹ Im μ| (the cross terms of a superposition
        oscillate with their imaginary means)."""
        ext, step = 1.0, np.inf
        for cp in self.components:
            if cp.c == 0:
                continue
            ev = np.linalg.eigvalsh(0.5 * (cp.sigma + cp.sigma.T))
            q = _trim(cp.q)
            deg = max((i + j for i in range(q.shape[0]) for j in range(q.shape[1]) if q[i, j] != 0), default=0)
            ext = max(ext, float(np.max(np.abs(np.real(cp.mu))) + (pad + np.sqrt(deg)) * np.sqrt(ev.max())))
            step = min(step, float(np.sqrt(ev.min())) / 4.0)
            k = float(np.linalg.norm(np.linalg.solve(cp.sigma, np.imag(cp.mu))))
            if k > 0:
                step = min(step, 2.0 * np.pi / (8.0 * k))
        return ext, step

    def negativity_volume(self, half_width: Optional[float] = None, n: int = 301, *,
                          definition: str = "kenfack_zyczkowski") -> float:
        """Wigner negativity on a square grid about the origin, in one of two definitions that differ by a factor of two:

        * ``definition="kenfack_zyczkowski"`` (default): δ = ∫|W| − ∫W, which is ∫|W| − 1 for a normalized state
          (Kenfack and Życzkowski, J. Opt. B 6, 396 (2004));
        * ``definition="negative_part"``: N_V = ∫_{W<0}|W| = δ/2, the volume
          :func:`ultrafastq.nongaussian.negativity_volume` returns as ``"negativity_volume"`` (that function's
          ``"kz_delta"`` is this method's default).

        With ``half_width=None`` the window holds every component (:meth:`_window`) and the number of points per axis
        is raised above ``n`` where the narrowest Gaussian or the fastest interference fringe needs it (at most 1601).
        The integral of W inside the window is compared with the closed-form norm: the automatic window is enlarged
        until they agree to 10⁻⁶, and a given ``half_width`` that leaves more than that outside raises
        ``ValueError``, because the negativity of a cut state is not the state's."""
        if definition not in ("kenfack_zyczkowski", "negative_part"):
            raise ValueError("definition is 'kenfack_zyczkowski' (the integral of |W| minus the norm) or 'negative_part'")
        norm = self.norm()
        tol = 1e-6 * max(1.0, abs(norm))
        ext, step = self._window()
        if half_width is not None:
            ext = float(half_width)
        n_pts = int(min(max(int(n), 2 * int(np.ceil(ext / step)) + 1), 1601)) if np.isfinite(step) else int(n)
        for attempt in range(4):
            v = np.linspace(-ext, ext, n_pts)
            W = self.wigner(v + self.origin[0], v + self.origin[1])
            tot = float(np.trapezoid(np.trapezoid(W, v, axis=1), v))
            if abs(tot - norm) <= tol:
                break
            if half_width is not None:
                raise ValueError(f"the window of half-width {ext:g} holds {tot:.6f} of the norm {norm:.6f}: the negativity "
                                 "of a cut Wigner function is not the state's; widen it, or leave half_width=None")
            ext, n_pts = 1.5 * ext, int(min(int(1.5 * n_pts) | 1, 1601))
        else:
            raise ArithmeticError(f"the grid integral of W ({tot:.6f}) does not reach the norm ({norm:.6f}): the state is "
                                  "not resolved by 1601 points per axis")
        delta = float(np.trapezoid(np.trapezoid(np.abs(W), v, axis=1), v)) - tot
        return delta if definition == "kenfack_zyczkowski" else 0.5 * delta


def _gaussian_smooth(q: np.ndarray, A: np.ndarray, b0: np.ndarray, Sc: np.ndarray) -> np.ndarray:
    """E_w[q(A z + b0 + L w)] with w ~ N(0,1), L Lᵀ = Sc, as a polynomial in z:
    expand q(m + L w) in monomials of w with coefficients polynomial in z."""
    L = np.linalg.cholesky(Sc)
    deg = q.shape[0] + q.shape[1] - 2
    # variables: (x, p, w1, w2) → build q as polynomial in 4 variables is heavy; use the
    # identity E_w[f(m + Lw)] = Σ_{a,b} (1/a!b!) E[w1^a w2^b] ∂^a_1 ∂^b_2 f(m) — Taylor in the
    # noise directions with Gaussian moments: exact for polynomials.
    out = np.zeros((deg + 1, deg + 1), complex)
    # f(m) with m = A z + b0 as polynomial in z; derivatives along L e1, L e2
    from math import factorial as fac
    for a in range(0, deg + 1):
        for bb in range(0, deg + 1 - a):
            ma, mb = _double_factorial_moment(a), _double_factorial_moment(bb)
            if ma == 0 or mb == 0:
                continue
            dq = _directional_derivative(q, L[:, 0], a)
            dq = _directional_derivative(dq, L[:, 1], bb)
            if not np.any(dq):
                continue
            term = poly_substitute(dq, A, b0) * (ma * mb / (fac(a) * fac(bb)))
            out[:term.shape[0], :term.shape[1]] += term
    return out


def _directional_derivative(q: np.ndarray, v: np.ndarray, order: int) -> np.ndarray:
    """(v·∇)^order q for a polynomial q(x, p)."""
    q = np.asarray(q, complex)
    for _ in range(order):
        dq = np.zeros_like(q)
        for i in range(q.shape[0]):
            for j in range(q.shape[1]):
                if i > 0:
                    dq[i - 1, j] += i * v[0] * q[i, j]
                if j > 0:
                    dq[i, j - 1] += j * v[1] * q[i, j]
        q = dq
    return q
