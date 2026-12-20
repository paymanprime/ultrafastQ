# SPDX-License-Identifier: MIT
"""Multimode truncated Wigner with the third-order (Moyal) diagnostic.

**Hamiltonian.**  M bosonic modes with

    H = sum_ij J_ij a_i^dag a_j + (i/2) sum_ij (G_ij a_i^dag a_j^dag - G_ij^* a_i a_j)
        + sum_i (chi_ii/2) a_i^dag2 a_i^2 + sum_{i<j} chi_ij a_i^dag a_i a_j^dag a_j,

J Hermitian (frequencies and linear couplings), G symmetric (parametric gain) and chi symmetric (self- and cross-Kerr),
and losses kappa_i.  Its Weyl symbol H_W (a_i^dag a_j -> alpha_i^* alpha_j - delta_ij/2, a^dag2 a^2 -> |alpha|^4 -
2|alpha|^2 + 1/2, n_i n_j -> (|alpha_i|^2 - 1/2)(|alpha_j|^2 - 1/2)) is built symbolically.

**Truncated Wigner.**  The Wigner function obeys dW/dt = -2i H_W sinh(D/2) W, D = sum_i (<d_a_i d_a_i*> - <d_a_i* d_a_i>)
(arrows: H to the left, W to the right), plus the loss.  Keeping the first order gives the Ito equations

    d alpha_i = [-i dH_W/d alpha_i^* - (kappa_i/2) alpha_i] dt + sqrt(kappa_i/2) dW_i,   <dW_i dW_j^*> = delta_ij dt,

integrated by Heun's predictor-corrector for the drift (Ito noise), from samples of the initial Gaussian Wigner function.
For a quadratic Hamiltonian (chi = 0) the method is exact; the module's single-mode predecessor
(``dynamics.backaction.truncated_wigner``) is the case M = 1.

**The third-order diagnostic.**  The first neglected term is -(i/24) D^3 acting between H_W and W.  Its instantaneous
contribution to the mean of an observable f(alpha, alpha^*) follows by three integrations by parts,

    d<f>/dt|_3 = (i/24) < sum over the terms of D^3 of (-1)^3 d^3(f H^(3)) >_W,

with H^(3) the third derivatives of H_W (linear in the amplitudes for Kerr terms).  It is evaluated on a subset of the
trajectories at the recorded times for probe observables (the moments alpha_i^a alpha_i^*b with a + b <= 4 and the pair
moments of the modes, among them the photon-number-dependent phases of cross-Kerr), and compared with the first-order rate d<f>/dt|_1 = i <f_{a*} H_a - f_a H_{a*}> of the same
probes: the ratio R(t) = |rate_3| / |rate_1| (root-sum-square over the probes) is the instantaneous truncation
diagnostic, zero for a quadratic Hamiltonian and O(1/n) per mode for Kerr; its time integral relative to the probes'
size, I_3 = int |rate_3| dt / |<f>|, estimates the accumulated relative error of the probes (the measure that follows the
error of the mean amplitude of a Kerr-evolved coherent state, within a factor of three over coherent amplitudes 1.5-5
and chi t up to 2.4).  ``valid`` when I_3 stays below ``tol``.

**Ordering of the quadratures.**  The equations of this module are written in the block ordering (x_1..x_M, p_1..p_M),
``"xxpp"``, and that is the ordering in which the functions take and return a covariance by default.  The ordering of
the library, ``conventions.QUADRATURE``, is the interleaved one (x_1, p_1, ..., x_M, p_M), ``"xpxp"``, in which a
``MultimodeGaussianState`` holds its moments.  ``ordering="xpxp"`` makes the functions take and return covariances in
the library's ordering, and a ``MultimodeGaussianState`` given in the place of the covariance is read in the library's
ordering whatever the keyword says.  The two orderings differ by a permutation of rows and columns, and an array of one
read as the other is the covariance of another state: a two-mode squeezed vacuum in the library's ordering, read as a
block covariance, is a pair of uncorrelated single-mode squeezed states with the same photon numbers.  Both orderings
use x = (a + a^dag)/sqrt2, p = (a - a^dag)/(i sqrt2), vacuum I/2.

The symbolic derivatives need sympy (the ``validation`` extra).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .. import conventions
from ..gaussian_multimode import MultimodeGaussianState

__all__ = ["MultimodeHamiltonian", "truncated_wigner_multimode", "gaussian_covariance_evolution"]

_BLOCK = "xxpp"                                                         # (x_1..x_M, p_1..p_M), this module's equations
_ORDERINGS = (_BLOCK, conventions.QUADRATURE)


def _to_block(n_modes: int) -> np.ndarray:
    """The indices that take a vector of the library's ordering (x_1, p_1, ..., x_M, p_M) to the block ordering
    (x_1..x_M, p_1..p_M): ``v_block = v[_to_block(M)]``, ``V_block = V[np.ix_(p, p)]``."""
    idx = np.arange(2 * int(n_modes))
    return np.concatenate([idx[0::2], idx[1::2]])


def _check_ordering(ordering: str) -> None:
    if ordering not in _ORDERINGS:
        raise ValueError(f"ordering must be one of {_ORDERINGS}, the second being conventions.QUADRATURE; got {ordering!r}")


def _block_covariance(cov, n_modes: int, ordering: str) -> np.ndarray:
    """The covariance of ``n_modes`` modes in the block ordering, from an array in ``ordering`` or from a
    ``MultimodeGaussianState`` (read in the library's ordering)."""
    is_state = isinstance(cov, MultimodeGaussianState)
    v = np.asarray(cov.cov if is_state else cov, float)
    if v.shape != (2 * n_modes, 2 * n_modes):
        raise ValueError(f"the covariance of {n_modes} modes is {2 * n_modes} x {2 * n_modes}; got the shape {v.shape}")
    if is_state or ordering == conventions.QUADRATURE:
        p = _to_block(n_modes)
        v = v[np.ix_(p, p)]
    return v


def _from_block(cov: np.ndarray, ordering: str) -> np.ndarray:
    """A covariance of the block ordering in ``ordering``."""
    if ordering == _BLOCK:
        return cov
    q = np.argsort(_to_block(cov.shape[0] // 2))
    return cov[np.ix_(q, q)]


class MultimodeHamiltonian:
    """The Weyl symbol of H (module docstring) and its derivatives, symbolic (sympy) and as numpy functions."""

    def __init__(self, J: Optional[np.ndarray] = None, G: Optional[np.ndarray] = None, chi: Optional[np.ndarray] = None,
                 n_modes: Optional[int] = None):
        import sympy as sp
        mats = [np.atleast_2d(np.asarray(x, complex)) for x in (J, G, chi) if x is not None]
        M = int(n_modes if n_modes is not None else mats[0].shape[0])
        self.M = M
        self.J = np.zeros((M, M), complex) if J is None else np.atleast_2d(np.asarray(J, complex))
        self.G = np.zeros((M, M), complex) if G is None else np.atleast_2d(np.asarray(G, complex))
        self.chi = np.zeros((M, M)) if chi is None else np.atleast_2d(np.asarray(chi, float))
        if not np.allclose(self.J, self.J.conj().T) or not np.allclose(self.G, self.G.T) or not np.allclose(self.chi, self.chi.T):
            raise ValueError("J must be Hermitian, G and chi symmetric")
        a = sp.symbols(f"a0:{M}")
        b = sp.symbols(f"b0:{M}")                                       # b_i stands for alpha_i^* (independent symbol)
        H = 0
        for i in range(M):
            for j in range(M):
                Jij = complex(self.J[i, j])
                if Jij != 0:
                    H += sp.nsimplify(Jij.real) * (b[i] * a[j] - (sp.Rational(1, 2) if i == j else 0)) \
                        + sp.I * sp.nsimplify(Jij.imag) * (b[i] * a[j] - (sp.Rational(1, 2) if i == j else 0))
                Gij = complex(self.G[i, j])
                if Gij != 0:
                    g = sp.nsimplify(Gij.real) + sp.I * sp.nsimplify(Gij.imag)
                    H += sp.I / 2 * (g * b[i] * b[j] - sp.conjugate(g) * a[i] * a[j])
            if self.chi[i, i] != 0:
                n = a[i] * b[i]
                H += sp.nsimplify(self.chi[i, i]) / 2 * (n**2 - 2 * n + sp.Rational(1, 2))
            for j in range(i + 1, M):
                if self.chi[i, j] != 0:
                    H += sp.nsimplify(self.chi[i, j]) * (a[i] * b[i] - sp.Rational(1, 2)) * (a[j] * b[j] - sp.Rational(1, 2))
        self.a, self.b, self.H = a, b, sp.expand(H)
        args = list(a) + list(b)
        self._drift = [sp.lambdify(args, -sp.I * sp.diff(self.H, b[i]), "numpy") for i in range(M)]
        self._args = args

    def drift(self, alpha: np.ndarray) -> np.ndarray:
        """-i dH_W/d alpha^* for samples alpha (n, M)."""
        cols = [alpha[:, i] for i in range(self.M)] + [np.conj(alpha[:, i]) for i in range(self.M)]
        return np.stack([np.broadcast_to(np.asarray(f(*cols), complex), alpha.shape[:1]) for f in self._drift], axis=1)

    def is_quadratic(self) -> bool:
        return not np.any(self.chi)

    def rates(self, probes: Sequence) -> tuple:
        """numpy functions of the samples for the first- and third-order rates of the probe observables (sympy
        expressions in the symbols a_i, b_i)."""
        import itertools

        import sympy as sp
        a, b, H = self.a, self.b, self.H
        first, third = [], []
        for f in probes:
            r1 = sp.I * sum(sp.diff(f, b[i]) * sp.diff(H, a[i]) - sp.diff(f, a[i]) * sp.diff(H, b[i]) for i in range(self.M))
            # D = sum_i (dH/da_i dW/db_i - dH/db_i dW/da_i); D^3 = sum over ordered triples of the six one-mode operators
            ops = [(a[i], b[i], 1) for i in range(self.M)] + [(b[i], a[i], -1) for i in range(self.M)]
            r3 = 0
            for (h1, w1, s1), (h2, w2, s2), (h3, w3, s3) in itertools.product(ops, repeat=3):
                Hd = sp.diff(H, h1, h2, h3)
                if Hd == 0:
                    continue
                # <f T3 W>: T3 W = -(i/24) sum s1 s2 s3 H_{h1 h2 h3} W_{w1 w2 w3}; by parts: (-1)^3 d_{w1 w2 w3}(f H...)
                r3 += sp.I / 24 * s1 * s2 * s3 * sp.diff(f * Hd, w1, w2, w3)
            first.append(sp.lambdify(self._args, sp.expand(r1), "numpy"))
            third.append(sp.lambdify(self._args, sp.expand(r3), "numpy"))
        return first, third


def _probes(ham: MultimodeHamiltonian) -> list:
    """The moments alpha_i^p alpha_i^*q (1 <= p + q <= 4) of every mode, and for every pair the moments alpha_i alpha_j^*,
    alpha_i alpha_j, |alpha_i|^2 |alpha_j|^2 and |alpha_i|^2 alpha_j, |alpha_i|^2 alpha_j^* (the photon-number-dependent
    phase of the other mode, which a cross-Kerr term creates)."""
    a, b = ham.a, ham.b
    out = []
    for i in range(ham.M):
        for p in range(5):
            for q in range(5 - p):
                if 1 <= p + q <= 4:
                    out.append(a[i] ** p * b[i] ** q)
        for j in range(ham.M):
            if j > i:
                out += [a[i] * b[j], a[i] * a[j], a[i] * b[i] * a[j] * b[j]]
            if j != i:
                out += [a[i] * b[i] * a[j], a[i] * b[i] * b[j]]
    return out


def gaussian_covariance_evolution(J: np.ndarray, G: np.ndarray, kappa: np.ndarray, cov0, t: float, *,
                                  ordering: str = _BLOCK) -> np.ndarray:
    """The exact quadrature covariance at time t of the quadratic dynamics (chi = 0) with loss: dV/dt = A V + V A^T + D,
    vacuum V = I/2; A from the linear equations of the amplitudes, D = diag(kappa) / 2 on both quadratures.  Solved by
    the vectorized linear ODE (exact matrix exponential).

    ``cov0`` and the returned covariance are in ``ordering``: ``"xxpp"`` (the default), quadratures (x_1..x_M,
    p_1..p_M), or ``"xpxp"``, the library's ordering ``conventions.QUADRATURE``, (x_1, p_1, ..., x_M, p_M).  ``cov0``
    may be a ``MultimodeGaussianState``, whose covariance is read in the library's ordering whatever ``ordering``
    says; the returned covariance is in ``ordering`` (module docstring)."""
    from scipy.linalg import expm
    _check_ordering(ordering)
    J, G = np.asarray(J, complex), np.asarray(G, complex)
    M = J.shape[0]
    kap = np.asarray(kappa, float) * np.ones(M)
    # d alpha/dt = -i J alpha + G alpha^* - kappa/2 alpha;  alpha = (x + i p)/sqrt2
    L = -1j * J - 0.5 * np.diag(kap)
    A = np.block([[L.real + G.real, -L.imag + G.imag], [L.imag + G.imag, L.real - G.real]])
    D = 0.5 * np.diag(np.concatenate([kap, kap]))
    n = 2 * M
    big = np.kron(np.eye(n), A) + np.kron(A, np.eye(n))
    v0 = _block_covariance(cov0, M, ordering).reshape(-1, order="F")
    # V(t) = e^{At} V0 e^{A^T t} + int_0^t e^{As} D e^{A^T s} ds, via the augmented exponential
    aug = np.zeros((n * n + 1, n * n + 1))
    aug[: n * n, : n * n] = big
    aug[: n * n, -1] = D.reshape(-1, order="F")
    e = expm(aug * float(t))
    v = e[: n * n, : n * n] @ v0 + e[: n * n, -1]
    return _from_block(v.reshape(n, n, order="F"), ordering)


def truncated_wigner_multimode(mean: Optional[Sequence[complex]], cov, t_final: float, *, J: Optional[np.ndarray] = None,
                               G: Optional[np.ndarray] = None, chi: Optional[np.ndarray] = None, kappa=0.0, n_traj: int = 4000,
                               n_steps: int = 400, n_record: int = 10, diagnostic_subset: int = 256, tol: float = 0.05,
                               rng: Optional[np.random.Generator] = None, ordering: str = _BLOCK) -> dict:
    """Truncated-Wigner trajectories of M modes (module docstring).  ``mean`` the initial amplitudes <a_i>, ``cov`` the
    initial quadrature covariance (2M x 2M, vacuum I/2).  Returns the final samples, the symmetric-ordered mean and
    covariance, the photon numbers and g2 of every mode, the recorded times with the means and photon numbers, and the
    third-order diagnostic (the ratio of the neglected to the kept rate of the probe observables at every recorded time,
    on ``diagnostic_subset`` trajectories).

    ``cov`` and the returned ``"cov"`` are in ``ordering``: ``"xxpp"`` (the default), quadratures (x_1..x_M, p_1..p_M),
    or ``"xpxp"``, the library's ordering ``conventions.QUADRATURE``, (x_1, p_1, ..., x_M, p_M); the result names it
    under ``"ordering"``.  ``cov`` may be a ``MultimodeGaussianState``: its covariance is read in the library's ordering
    whatever ``ordering`` says, and its mean is the initial mean when ``mean`` is None.  The amplitudes (``mean``,
    ``"alpha"``, ``"mean"``) are complex numbers, one a mode, and have no ordering of quadratures."""
    _check_ordering(ordering)
    rng = np.random.default_rng(0) if rng is None else rng
    if mean is None:
        if not isinstance(cov, MultimodeGaussianState):
            raise ValueError("mean is None: give the initial amplitudes, or a MultimodeGaussianState as cov")
        d = np.asarray(cov.mean, float)
        mean = (d[0::2] + 1j * d[1::2]) / np.sqrt(2)
    mean = np.atleast_1d(np.asarray(mean, complex))
    M = mean.size
    ham = MultimodeHamiltonian(J, G, chi, n_modes=M)
    kap = np.asarray(kappa, float) * np.ones(M)
    m0 = np.concatenate([np.sqrt(2) * mean.real, np.sqrt(2) * mean.imag])
    xp = rng.multivariate_normal(m0, _block_covariance(cov, M, ordering), size=int(n_traj))
    alpha = (xp[:, :M] + 1j * xp[:, M:]) / np.sqrt(2)
    dt = float(t_final) / int(n_steps)
    every = max(int(n_steps) // max(int(n_record), 1), 1)
    probes = _probes(ham)
    r1f, r3f = ham.rates(probes)
    import sympy as _sp
    valf = [_sp.lambdify(ham._args, f, "numpy") for f in probes]
    sub = slice(0, min(int(diagnostic_subset), int(n_traj)))
    times, ratios, means, numbers, rate3, sizes = [], [], [], [], [], []

    def diagnose(al, t):
        s = al[sub]
        cols = [s[:, i] for i in range(M)] + [np.conj(s[:, i]) for i in range(M)]

        def avg(fs):
            return np.array([np.mean(np.broadcast_to(np.asarray(f(*cols), complex), s.shape[:1])) for f in fs])
        r1, r3, v = avg(r1f), avg(r3f), avg(valf)
        n1 = float(np.sqrt(np.sum(np.abs(r1) ** 2)))
        n3 = float(np.sqrt(np.sum(np.abs(r3) ** 2)))
        times.append(t)
        ratios.append(n3 / n1 if n1 > 0 else (0.0 if n3 == 0 else float("inf")))
        rate3.append(n3)
        sizes.append(float(np.sqrt(np.sum(np.abs(v) ** 2))))
        means.append(np.mean(al, axis=0))
        numbers.append(np.mean(np.abs(al) ** 2, axis=0) - 0.5)
    for k in range(int(n_steps)):
        if k % every == 0:
            diagnose(alpha, k * dt)
        drift = ham.drift(alpha) - 0.5 * kap[None, :] * alpha
        noise = np.sqrt(0.5 * kap[None, :] * dt) * (rng.normal(size=alpha.shape) + 1j * rng.normal(size=alpha.shape)) / np.sqrt(2)
        pred = alpha + drift * dt + noise
        drift2 = ham.drift(pred) - 0.5 * kap[None, :] * pred
        alpha = alpha + 0.5 * (drift + drift2) * dt + noise
    diagnose(alpha, float(t_final))
    x, p = np.sqrt(2) * alpha.real, np.sqrt(2) * alpha.imag
    cov_out = _from_block(np.cov(np.hstack([x, p]).T), ordering)
    n_sym = np.mean(np.abs(alpha) ** 2, axis=0)
    n_bar = n_sym - 0.5
    n2 = np.mean(np.abs(alpha) ** 4, axis=0) - 2 * n_sym + 0.5
    worst = float(np.max(ratios))
    tt, r3a = np.array(times), np.array(rate3)
    integrated = float(np.sum(0.5 * (r3a[1:] + r3a[:-1]) * np.diff(tt)) / max(min(sizes), 1e-300)) if tt.size > 1 else 0.0
    return {"alpha": alpha, "mean": np.mean(alpha, axis=0), "cov": cov_out, "ordering": ordering, "mean_n": n_bar,
            "third_order_integrated": integrated,
            "g2": np.where(n_bar > 0, n2 / np.where(n_bar > 0, n_bar, 1.0) ** 2, np.nan), "dt": dt,
            "times": np.array(times), "means_t": np.array(means), "numbers_t": np.array(numbers),
            "third_order_ratio": np.array(ratios), "third_order_max": worst, "valid": bool(integrated <= tol),
            "quadratic": ham.is_quadratic(), "n_probes": len(probes),
            "scope": "truncated Wigner: exact for quadratic dynamics; the third-order diagnostic measures the neglected Moyal term"}
