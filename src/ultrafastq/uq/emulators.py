# SPDX-License-Identifier: MIT
"""Emulators of expensive model levels: polynomial chaos, Gaussian processes, multi-fidelity co-kriging and Sobol
indices, with their averages returned as certified uncertain values.

**Inputs** (:class:`Input`). Each input has a distribution: ``uniform`` on [a, b] (Legendre polynomials; an intensity
averaged over a thin target's focal plane is uniform in log I below the peak, since dA/dI = pi w0^2 / (2 I)), ``normal``
(mean, std; probabilists' Hermite polynomials) or ``periodic`` on [a, b) (a carrier-envelope phase; the real Fourier
basis), each basis orthonormal under its measure.

**Polynomial chaos** (:class:`PolynomialChaos`).  f(x) ~ sum_alpha c_alpha Psi_alpha(x) over a total-degree set of
multi-indices (a periodic input's index n is the Fourier term of order ceil(n/2)), by least squares on a design; the
mean is c_0, the variance sum_{alpha != 0} c_alpha^2, the first-order and total Sobol indices the sums of c_alpha^2 over
the multi-indices that involve only input i, or input i at all, over the variance (Sudret, Reliab. Eng. Syst. Saf. 93,
964 (2008)).  The error of the surrogate is the leave-one-out residual (exact for least squares,
e_i = r_i / (1 - h_ii)); the stated error of the mean is the regression error of c_0 with the residual variance taken
from the leave-one-out residuals.

**Gaussian process** (:class:`GaussianProcess`).  A zero-mean process plus a constant, Matern 5/2 or squared-exponential
kernel with one length scale per input (a periodic input uses sin^2 of the half difference), a nugget, the
hyperparameters by maximum marginal likelihood (L-BFGS from several starts).  Averages over the inputs' distribution
are Bayesian quadrature on a tensor quadrature: the mean of the posterior integral and its standard deviation from the
posterior covariance at the nodes.

**Co-kriging** (:class:`CoKriging`; M. C. Kennedy and A. O'Hagan, Biometrika 87, 1 (2000)). The expensive level is
f_hi(x) = rho f_lo(x) + delta(x) with independent processes for the cheap level (the SFA) and for delta; rho is the
maximum of the profile likelihood of the expensive data given the cheap level's posterior mean (the likelihood of delta
maximized over its hyperparameters at every rho) over the admissible interval [-2, 3] s_hi/s_lo (s_hi and s_lo the
standard deviations of the expensive data and of the cheap mean at the expensive points), to 1e-4 s_hi/s_lo (the search
is described with the class); then delta is refitted at that rho. The prediction is rho m_lo + m_delta
with variance rho^2 s_lo^2 + s_delta^2, for rho and the hyperparameters as fitted. The error of an average therefore
takes them as known, and it is too small when the expensive points do not resolve the structure of delta: in record
``emulators`` (the 1D TDSE's ionization over 0.5-1.5e14 W/cm^2 on the ADK yield, whose channel closings the ADK trend
lacks) co-kriging on six TDSE points lies 3.3 standard deviations from the direct average (a limit of validity), and over
40 other Latin hypercube designs of six points the two-standard-deviation interval covers it in 60 % (the Gaussian
process of the six points alone in 65 %), over 20 designs of twelve in 90 %.

**Averages** (:func:`emulated_average`) come back as :class:`~ultrafastq.uq.UncertainValue` with the emulator's error
as a numerical contribution and a :class:`~ultrafastq.uq.Certificate` over the design sizes (converged when the last
two designs agree within the tolerance).  Checks (record ``emulators``): the Ishigami function's Sobol indices in
closed form; the CEP and intensity average of an ADK yield against a dense quadrature; the co-kriged intensity average
of the 1D TDSE's ionization against its direct quadrature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import eval_hermitenorm, eval_legendre

from .core import Budget, Certificate, Contribution, UncertainValue

__all__ = ["Input", "latin_hypercube", "PolynomialChaos", "GaussianProcess", "CoKriging", "emulated_average",
           "ishigami", "ISHIGAMI_SOBOL", "saltelli_sobol"]


# ------------------------------------------------------------------------------------------------ inputs and designs
@dataclass(frozen=True)
class Input:
    """One input: ``kind`` "uniform" (a, b), "normal" (mean, std) or "periodic" (a, b); ``name`` for reports."""
    kind: str
    a: float
    b: float
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("uniform", "normal", "periodic"):
            raise ValueError("kind must be 'uniform', 'normal' or 'periodic'")
        if self.kind != "normal" and not self.b > self.a:
            raise ValueError("b must exceed a")

    def standard(self, x: np.ndarray) -> np.ndarray:
        """To the standard variable: [-1, 1] (uniform), N(0, 1) (normal), [0, 2 pi) (periodic)."""
        x = np.asarray(x, float)
        if self.kind == "uniform":
            return 2.0 * (x - self.a) / (self.b - self.a) - 1.0
        if self.kind == "normal":
            return (x - self.a) / self.b
        return 2 * math.pi * (x - self.a) / (self.b - self.a)

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        """From u in [0, 1) (a design or quantile) to the input."""
        u = np.asarray(u, float)
        if self.kind == "normal":
            from scipy.special import ndtri
            return np.asarray(self.a + self.b * ndtri(np.clip(u, 1e-12, 1 - 1e-12)))
        return self.a + (self.b - self.a) * u

    def quadrature(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Nodes and weights (sum 1) exact for the basis: Gauss-Legendre, Gauss-Hermite (probabilists') or the
        trapezoid rule of the periodic interval."""
        n = int(n)
        if self.kind == "uniform":
            x, w = np.polynomial.legendre.leggauss(n)
            return self.a + 0.5 * (self.b - self.a) * (x + 1.0), 0.5 * w
        if self.kind == "normal":
            x, w = np.polynomial.hermite_e.hermegauss(n)
            return self.a + self.b * x, w / math.sqrt(2 * math.pi)
        return self.a + (self.b - self.a) * np.arange(n) / n, np.full(n, 1.0 / n)

    def basis(self, n: int, x: np.ndarray) -> np.ndarray:
        """The orthonormal basis function of index n at x."""
        s = self.standard(x)
        if self.kind == "uniform":
            return np.asarray(math.sqrt(2 * n + 1) * eval_legendre(n, s))
        if self.kind == "normal":
            return np.asarray(eval_hermitenorm(n, s) / math.sqrt(math.factorial(n)))
        if n == 0:
            return np.ones_like(s)
        k = (n + 1) // 2
        return math.sqrt(2.0) * (np.cos(k * s) if n % 2 else np.sin(k * s))

    def degree(self, n: int) -> int:
        return (n + 1) // 2 if self.kind == "periodic" else n


def latin_hypercube(inputs: Sequence[Input], n: int, rng: np.random.Generator) -> np.ndarray:
    """A Latin hypercube design of n points (one stratum per point and input, random within strata)."""
    d = len(inputs)
    U = (np.argsort(rng.random((d, int(n))), axis=1).T + rng.random((int(n), d))) / n
    return np.column_stack([inp.from_unit(U[:, i]) for i, inp in enumerate(inputs)])


def _tensor_quadrature(inputs: Sequence[Input], n: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    qs = [inp.quadrature(k) for inp, k in zip(inputs, n)]
    X = np.array(list(product(*[q[0] for q in qs])))
    W = np.array([np.prod(w) for w in product(*[q[1] for q in qs])])
    return X, W


# ------------------------------------------------------------------------------------------------ polynomial chaos
class PolynomialChaos:
    """The polynomial chaos expansion of the module docstring over ``inputs`` up to total degree ``degree``."""

    def __init__(self, inputs: Sequence[Input], degree: int) -> None:
        self.inputs = list(inputs)
        self.degree = int(degree)
        d = len(self.inputs)
        idx = []
        for alpha in product(*[range(2 * self.degree + 1 if inp.kind == "periodic" else self.degree + 1) for inp in self.inputs]):
            if sum(inp.degree(a) for inp, a in zip(self.inputs, alpha)) <= self.degree:
                idx.append(alpha)
        idx.sort(key=lambda a: (sum(inp.degree(x) for inp, x in zip(self.inputs, a)), a))
        self.alphas = np.array(idx, int).reshape(-1, d)
        self.coef: Optional[np.ndarray] = None

    def design_matrix(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        cols = []
        cache: dict[tuple[int, int], np.ndarray] = {}
        for alpha in self.alphas:
            v = np.ones(X.shape[0])
            for i, a in enumerate(alpha):
                if a:
                    key = (i, int(a))
                    if key not in cache:
                        cache[key] = self.inputs[i].basis(int(a), X[:, i])
                    v = v * cache[key]
            cols.append(v)
        return np.column_stack(cols)

    def fit(self, X: np.ndarray, y: np.ndarray, *, ridge: float = 0.0) -> "PolynomialChaos":
        """Least squares (optionally ridge-regularized) on the design X (N, d) with values y (N,)."""
        Psi = self.design_matrix(X)
        y = np.asarray(y, float)
        if Psi.shape[0] < Psi.shape[1]:
            raise ValueError(f"{Psi.shape[0]} design points for {Psi.shape[1]} terms: lower the degree or add points")
        G = Psi.T @ Psi + float(ridge) * np.eye(Psi.shape[1])
        Ginv = np.linalg.inv(G)
        self.coef = Ginv @ Psi.T @ y
        H = Psi @ Ginv @ Psi.T
        r = y - Psi @ self.coef
        h = np.clip(np.diag(H), 0.0, 1.0 - 1e-12)
        self.loo_residuals = r / (1.0 - h)
        self.loo_rms = float(np.sqrt(np.mean(self.loo_residuals**2)))
        self.loo_relative = float(self.loo_rms / max(np.std(y), 1e-300))
        self.mean_error = float(self.loo_rms * math.sqrt(max(Ginv[0, 0], 0.0)))
        self.n_design = int(Psi.shape[0])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef is not None, "fit first"
        return np.asarray(self.design_matrix(X) @ self.coef)

    @property
    def mean(self) -> float:
        assert self.coef is not None
        return float(self.coef[0])

    @property
    def variance(self) -> float:
        assert self.coef is not None
        return float(np.sum(self.coef[1:] ** 2))

    def sobol(self) -> dict[str, np.ndarray]:
        """First-order and total Sobol indices of every input."""
        assert self.coef is not None
        c2 = self.coef**2
        V = float(np.sum(c2[1:]))
        d = len(self.inputs)
        first, total = np.zeros(d), np.zeros(d)
        nz = self.alphas != 0
        for i in range(d):
            only = nz[:, i] & (nz.sum(axis=1) == 1)
            first[i] = float(np.sum(c2[only])) / V
            total[i] = float(np.sum(c2[nz[:, i]])) / V
        return {"first": first, "total": total, "variance": np.array(V)}


# ------------------------------------------------------------------------------------------------ Gaussian processes
#: the box of a process's hyperparameters (natural logarithms): the length scales in the standard variables, the
#: variance in units of the data's variance, the nugget relative to the variance
_LOG_ELL = (math.log(0.02), math.log(20.0))
_LOG_VAR = (math.log(1e-2), math.log(1e2))
_LOG_NUG = (math.log(1e-10), math.log(1e-1))


def _kernel(X1: np.ndarray, X2: np.ndarray, ell: np.ndarray, var: float, periodic: np.ndarray, kind: str) -> np.ndarray:
    D = X1[:, None, :] - X2[None, :, :]
    D = np.where(periodic[None, None, :], 2.0 * np.sin(0.5 * D), D)
    r2 = np.sum((D / ell[None, None, :]) ** 2, axis=-1)
    if kind == "se":
        return var * np.exp(-0.5 * r2)
    r = np.sqrt(5.0 * r2)
    return var * (1.0 + r + r * r / 3.0) * np.exp(-r)


def _kernel_grad(Z: np.ndarray, ell: np.ndarray, periodic: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """The unit-variance kernel matrix of the design Z (as :func:`_kernel`) and its derivatives with respect to the
    log length scales (the last axis)."""
    D = Z[:, None, :] - Z[None, :, :]
    D = np.where(periodic[None, None, :], 2.0 * np.sin(0.5 * D), D)
    W = (D / ell[None, None, :]) ** 2
    r2 = np.sum(W, axis=-1)
    if kind == "se":
        R = np.exp(-0.5 * r2)
        return R, R[:, :, None] * W
    r = np.sqrt(5.0 * r2)
    e = np.exp(-r)
    return (1.0 + r + r * r / 3.0) * e, ((5.0 / 3.0) * (1.0 + r) * e)[:, :, None] * W


class GaussianProcess:
    """The Gaussian process of the module docstring over ``inputs`` (periodic inputs on their standard angle)."""

    def __init__(self, inputs: Sequence[Input], *, kernel: str = "matern52", nugget: Optional[float] = None,
                 n_restarts: int = 4, seed: int = 0, transform: Optional[str] = None) -> None:
        if kernel not in ("matern52", "se"):
            raise ValueError("kernel must be 'matern52' or 'se'")
        if transform not in (None, "log"):
            raise ValueError("transform must be None or 'log'")
        self.transform = transform
        self.inputs = list(inputs)
        self.kind = kernel
        self.fixed_nugget = nugget
        self.n_restarts = int(n_restarts)
        self.seed = int(seed)
        self.periodic = np.array([inp.kind == "periodic" for inp in self.inputs])

    def _z(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return np.column_stack([inp.standard(X[:, i]) for i, inp in enumerate(self.inputs)])

    def _nll(self, theta: np.ndarray, Z: np.ndarray, y: np.ndarray) -> float:
        d = Z.shape[1]
        ell = np.exp(theta[:d])
        var = math.exp(theta[d])
        nug = self.fixed_nugget if self.fixed_nugget is not None else math.exp(theta[d + 1])
        K = _kernel(Z, Z, ell, var, self.periodic, self.kind) + (nug * var + 1e-12 * var) * np.eye(Z.shape[0])
        try:
            Lc = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e30
        one = np.ones(Z.shape[0])
        a1 = np.linalg.solve(Lc, one)
        ay = np.linalg.solve(Lc, y)
        mu = float(a1 @ ay) / float(a1 @ a1)                               # the GLS constant mean
        r = np.linalg.solve(Lc, y - mu)
        return float(0.5 * r @ r + np.sum(np.log(np.diag(Lc))))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcess":
        return self._fit(X, y)

    def _fit(self, X: np.ndarray, y: np.ndarray, starts: Sequence[np.ndarray] = ()) -> "GaussianProcess":
        """:meth:`fit`, with the hyperparameter vectors ``starts`` (log length scales, log variance and log nugget in
        the standardized units of this fit) tried after the process's own starts."""
        Z = self._z(X)
        y = np.asarray(y, float)
        if self.transform == "log":
            if np.any(y <= 0):
                raise ValueError("transform='log' needs positive observations")
            y = np.log(y)
        self.scale = float(np.std(y)) or 1.0
        self.shift = float(np.mean(y))
        ys = (y - self.shift) / self.scale
        d = Z.shape[1]
        rng = np.random.default_rng(self.seed)
        best = None
        nth = d + 1 + (0 if self.fixed_nugget is not None else 1)
        lo = np.array([_LOG_ELL[0]] * d + [_LOG_VAR[0]] + ([] if self.fixed_nugget is not None else [_LOG_NUG[0]]))
        hi = np.array([_LOG_ELL[1]] * d + [_LOG_VAR[1]] + ([] if self.fixed_nugget is not None else [_LOG_NUG[1]]))
        for k in range(max(1, self.n_restarts)):
            th0 = lo + (hi - lo) * rng.random(nth) if k else np.array([0.0] * d + [0.0] + ([] if self.fixed_nugget is not None else [math.log(1e-6)]))
            res = minimize(self._nll, th0, args=(Z, ys), method="L-BFGS-B", bounds=list(zip(lo, hi)))
            if best is None or res.fun < best.fun:
                best = res
        for th0 in starts:
            res = minimize(self._nll, np.clip(np.asarray(th0, float), lo, hi), args=(Z, ys), method="L-BFGS-B",
                           bounds=list(zip(lo, hi)))
            if best is None or res.fun < best.fun:
                best = res
        assert best is not None
        th = best.x
        self.ell = np.exp(th[:d])
        self.var = math.exp(th[d])
        self.nugget = self.fixed_nugget if self.fixed_nugget is not None else math.exp(th[d + 1])
        K = _kernel(Z, Z, self.ell, self.var, self.periodic, self.kind) + (self.nugget * self.var + 1e-12 * self.var) * np.eye(Z.shape[0])
        self.L = np.linalg.cholesky(K)
        one = np.ones(Z.shape[0])
        a1 = np.linalg.solve(self.L, one)
        ay = np.linalg.solve(self.L, ys)
        self.mu = float(a1 @ ay) / float(a1 @ a1)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, ys - self.mu))
        self.Z = Z
        self.n_design = int(Z.shape[0])
        self.nll = float(best.fun)
        # leave-one-out residuals (Rasmussen and Williams, Eq. 5.12)
        Kinv = np.linalg.inv(K)
        self.loo_residuals = self.scale * (self.alpha / np.diag(Kinv))
        self.loo_rms = float(np.sqrt(np.mean(self.loo_residuals**2)))
        # the leave-one-out residuals in units of their own predictive standard deviations,
        # z_i = r_i / sqrt(1 / [K^-1]_ii) (unit variance if the posterior variance is calibrated), and the variance
        # inflation s = max(1, rms z) that :meth:`integral` applies with ``calibrated=True``
        self.loo_z = (self.alpha / np.diag(Kinv)) * np.sqrt(np.diag(Kinv))
        self.loo_scale = float(max(1.0, np.sqrt(np.mean(self.loo_z**2))))
        return self

    def predict(self, X: np.ndarray, *, return_std: bool = False, return_cov: bool = False) -> Any:
        """The posterior mean (and standard deviation or covariance) of f; with ``transform="log"`` of log f (the
        latent process), see :meth:`predict_value` for f itself."""
        Zs = self._z(X)
        Ks = _kernel(Zs, self.Z, self.ell, self.var, self.periodic, self.kind)
        m = self.shift + self.scale * (self.mu + Ks @ self.alpha)
        if not (return_std or return_cov):
            return m
        V = np.linalg.solve(self.L, Ks.T)
        if return_cov:
            Kss = _kernel(Zs, Zs, self.ell, self.var, self.periodic, self.kind)
            return m, self.scale**2 * (Kss - V.T @ V)
        s2 = self.var - np.sum(V * V, axis=0)
        return m, self.scale * np.sqrt(np.clip(s2, 0.0, None))

    def predict_value(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The posterior mean and standard deviation of the observable itself: those of :meth:`predict`, or with
        ``transform="log"`` the lognormal ones, exp(m + s^2/2) and its sd."""
        m, sd = self.predict(X, return_std=True)
        if self.transform != "log":
            return m, sd
        mean = np.exp(m + 0.5 * sd ** 2)
        return mean, mean * np.sqrt(np.expm1(sd ** 2))

    def integral(self, nodes: np.ndarray, weights: np.ndarray, *, calibrated: bool = False) -> tuple[float, float]:
        """Bayesian quadrature: the mean and the standard deviation of sum_k w_k f(x_k) under the posterior. With
        ``transform="log"`` f = exp(g) with g Gaussian: the lognormal moments in closed form, E = sum_k w_k exp(m_k +
        C_kk/2), Var = sum_kl w_k w_l exp(m_k + m_l + (C_kk + C_ll)/2) (exp(C_kl) - 1). With ``calibrated`` the standard
        deviation is multiplied by the leave-one-out inflation ``loo_scale``: the rms of the design's leave-one-out
        residuals in units of their predictive standard deviations, when it exceeds one (a posterior whose
        hyperparameters are fitted to the same points tends to be overconfident)."""
        m, C = self.predict(nodes, return_cov=True)
        w = np.asarray(weights, float)
        if self.transform == "log":
            dC = np.diag(C)
            mu = np.exp(m + 0.5 * dC)
            mean = float(w @ mu)
            var = float((w * mu) @ np.expm1(C) @ (w * mu))
            return mean, math.sqrt(max(var, 0.0)) * (self.loo_scale if calibrated else 1.0)
        sd = float(math.sqrt(max(float(w @ C @ w), 0.0)))
        return float(w @ m), sd * (self.loo_scale if calibrated else 1.0)


class _RhoProfile:
    """The profile negative log-likelihood of :class:`CoKriging`'s rho: the negative log-likelihood of delta (the
    process ``gp`` on the data y_hi - rho m_lo) minimized over its hyperparameters, plus n log of the data's standard
    deviation (the units of y_hi), as ``GaussianProcess.nll + n log(scale)`` of a fit at that rho.  The variance takes
    its maximum-likelihood value within its bounds in closed form; the length scales and the nugget are found by
    L-BFGS-B with the analytic gradient (envelope theorem) from the process's deterministic starts (its default start
    and uniform draws of its seed, the same at every rho) on the first visit of a rho and from the optima given in
    ``warm``.  ``seen`` maps every rho visited to (the lowest value found, its log length scales and log nugget)."""

    def __init__(self, gp: GaussianProcess, X_hi: np.ndarray, y_hi: np.ndarray, m_lo: np.ndarray, n_starts: int) -> None:
        self.gp = gp
        self.Z = gp._z(X_hi)
        self.y, self.m = np.asarray(y_hi, float), np.asarray(m_lo, float)
        self.n, self.d = self.Z.shape
        self.fixed = gp.fixed_nugget is not None
        self.lo = np.array([_LOG_ELL[0]] * self.d + ([] if self.fixed else [_LOG_NUG[0]]))
        self.hi = np.array([_LOG_ELL[1]] * self.d + ([] if self.fixed else [_LOG_NUG[1]]))
        rng = np.random.default_rng(gp.seed)
        first = np.array([0.0] * self.d + ([] if self.fixed else [math.log(1e-6)]))
        self.starts = [first] + [self.lo + (self.hi - self.lo) * rng.random(first.size) for _ in range(max(1, n_starts) - 1)]
        self.seen: dict[float, tuple[float, np.ndarray]] = {}

    def standard(self, rho: float) -> tuple[np.ndarray, float]:
        """The data y_hi - rho m_lo standardized as :meth:`GaussianProcess.fit` does, and their standard deviation."""
        r = self.y - rho * self.m
        scale = float(np.std(r)) or 1.0
        return (r - float(np.mean(r))) / scale, scale

    def _factor(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """The Cholesky factor of the correlation matrix plus nugget at phi, the kernel's derivatives, the nugget."""
        nug = float(self.gp.fixed_nugget) if self.gp.fixed_nugget is not None else math.exp(phi[self.d])
        R, G = _kernel_grad(self.Z, np.exp(phi[: self.d]), self.gp.periodic, self.gp.kind)
        return np.linalg.cholesky(R + (nug + 1e-12) * np.eye(self.n)), G, nug

    def nll(self, phi: np.ndarray, ys: np.ndarray) -> tuple[float, np.ndarray, float]:
        """delta's negative log-likelihood of the standardized data ys at the log length scales and log nugget phi
        with its GLS constant mean and the variance at its maximum within its bounds, the gradient, the log variance:
        :meth:`GaussianProcess._nll` at (phi, that log variance)."""
        try:
            L, G, nug = self._factor(phi)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros(phi.size), 0.0
        one = np.ones(self.n)
        a1, ay = np.linalg.solve(L, one), np.linalg.solve(L, ys)
        r = np.linalg.solve(L, ys - float(a1 @ ay) / float(a1 @ a1))
        Q = float(r @ r)
        lv = min(max(math.log(Q / self.n), _LOG_VAR[0]), _LOG_VAR[1]) if Q > 0 else _LOG_VAR[0]
        V = math.exp(lv)
        f = 0.5 * Q / V + 0.5 * self.n * lv + float(np.sum(np.log(np.diag(L))))
        Li = np.linalg.solve(L, np.eye(self.n))
        b = Li.T @ r                                                       # A^-1 (ys - mu)
        M = 0.5 * (Li.T @ Li - np.outer(b, b) / V)
        g = [float(np.sum(M * G[:, :, j])) for j in range(self.d)] + ([] if self.fixed else [nug * float(np.trace(M))])
        return f, np.array(g), lv

    def value(self, rho: float, warm: Sequence[np.ndarray] = (), own: bool = True) -> tuple[float, np.ndarray]:
        """The lowest profile value found at rho and its log length scales and log nugget, after searching from the
        own starts (unless rho was visited before, or ``own`` is false) and from ``warm``."""
        rho = float(rho)
        ys, scale = self.standard(rho)
        best = self.seen.get(rho)
        starts = (self.starts if own and best is None else []) + [np.asarray(w, float) for w in warm]
        for s in starts:
            res = minimize(lambda p: self.nll(p, ys)[:2], np.clip(s, self.lo, self.hi), jac=True, method="L-BFGS-B",
                           bounds=list(zip(self.lo, self.hi)), options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500})
            v = float(res.fun) + self.n * math.log(scale)
            if best is None or v < best[0]:
                best = (v, np.array(res.x))
        assert best is not None
        self.seen[rho] = best
        return best

    def theta(self, rho: float) -> np.ndarray:
        """delta's hyperparameters at the optimum found at rho, as :meth:`GaussianProcess.fit` takes them."""
        phi = self.seen[float(rho)][1]
        lv = self.nll(phi, self.standard(rho)[0])[2]
        return np.concatenate([phi[: self.d], [lv], phi[self.d:]])

    def gls_rho(self, phi: np.ndarray) -> float:
        """rho (with the constant mean) by generalized least squares for the kernel at phi: the minimum of the
        likelihood over rho at fixed kernel shape while the variance is inside its bounds (the scale cancels)."""
        try:
            L = self._factor(phi)[0]
        except np.linalg.LinAlgError:
            return float("nan")
        am, a1, ay = (np.linalg.solve(L, x) for x in (self.m, np.ones(self.n), self.y))
        return float(np.linalg.lstsq(np.column_stack([am, a1]), ay, rcond=None)[0][0])


class CoKriging:
    """The AR(1) co-kriging of the module docstring: ``cheap`` and ``delta`` are :class:`GaussianProcess` objects
    (fitted by :meth:`fit`) with the keywords ``gp_kw`` (``transform`` is refused: delta's data change sign).

    :meth:`fit` takes rho at the maximum of the profile likelihood, the likelihood of delta for the
    data y_hi - rho m_lo maximized over delta's hyperparameters.  At each trial rho, delta's variance is at its maximum
    in closed form and the length scales and nugget come from L-BFGS-B with the analytic gradient, started from
    ``profile_starts`` (8, or the process's ``n_restarts`` if more) deterministic points (the process's default start
    and uniform draws of its ``seed``, the same at every rho) and from the optimum at the neighbouring trial rho.  The
    profile is evaluated on ``n_grid`` (41) trial rho over the admissible interval [-2, 3] s_hi/s_lo (s_hi and s_lo the
    standard deviations of y_hi and of the cheap mean at X_hi), up the grid and back down, so that a branch of optima
    found at one trial rho is followed to the others; then by coordinate descent from the three best local minima of
    the grid profile (rho the generalized-least-squares value for the current kernel, in closed form, and the kernel
    refitted at that rho), which finds a narrow well between grid points; then by a bounded Brent search within one
    grid step of the best point found, to ``rho_xtol`` (1e-4) s_hi/s_lo.  The lowest profile value found wins, and delta
    is refitted at that rho from its own starts and the optimum found there.  ``rho_grid`` and ``rho_profile`` hold the
    trial rho and their profile negative log-likelihood, ``rho_profile_nll`` its value at rho (delta's ``nll`` plus n
    log of the scale of its data), and ``rho_at_bound`` says whether rho lies at an end of the admissible interval (the
    maximum may then lie outside it).  A fit takes a few seconds (2 s for 6 expensive points in one input, 4 s for 16 in
    two).

"""

    #: trial rho of the grid over the admissible interval, deterministic starts of delta's fit at each, and the
    #: tolerance of the bounded search in units of s_hi / s_lo
    n_grid = 41
    profile_starts = 8
    rho_xtol = 1e-4

    def __init__(self, inputs: Sequence[Input], **gp_kw: Any) -> None:
        if gp_kw.get("transform") is not None:
            raise ValueError("CoKriging takes no transform: the discrepancy y_hi - rho m_lo changes sign with rho")
        self.inputs = list(inputs)
        self.gp_kw = gp_kw

    def fit(self, X_lo: np.ndarray, y_lo: np.ndarray, X_hi: np.ndarray, y_hi: np.ndarray) -> "CoKriging":
        from scipy.optimize import minimize_scalar
        self.cheap = GaussianProcess(self.inputs, **self.gp_kw).fit(X_lo, y_lo)
        m_lo = self.cheap.predict(X_hi)
        y_hi = np.asarray(y_hi, float)
        gp = GaussianProcess(self.inputs, **self.gp_kw)
        prof = _RhoProfile(gp, X_hi, y_hi, m_lo, max(int(self.profile_starts), gp.n_restarts))
        unit = float(np.std(y_hi) / max(float(np.std(m_lo)), 1e-300))
        grid = np.linspace(-2.0, 3.0, int(self.n_grid)) * unit
        phis: list[np.ndarray] = []
        for r in grid:                                       # up the grid: the own starts and the optimum below
            phis.append(prof.value(r, phis[-1:])[1])
        for i in range(len(grid) - 2, -1, -1):               # down the grid: the optimum above
            phis[i] = prof.value(grid[i], [phis[i + 1]], own=False)[1]
        vals = np.array([prof.seen[float(r)][0] for r in grid])
        # coordinate descent of the joint likelihood from the three best local minima of the grid profile
        minima = [i for i in range(len(grid)) if (i == 0 or vals[i] <= vals[i - 1]) and (i == len(grid) - 1 or vals[i] <= vals[i + 1])]
        for i in sorted(minima, key=lambda j: vals[j])[:3]:
            rho, v, phi = float(grid[i]), float(vals[i]), phis[i]
            for _ in range(30):
                rho_new = prof.gls_rho(phi)
                if not grid[0] <= rho_new <= grid[-1] or abs(rho_new - rho) < 1e-9 * (1.0 + abs(rho)):
                    break
                v_new, phi_new = prof.value(rho_new, [phi])
                if v_new > v - 1e-9:
                    break
                rho, v, phi = rho_new, v_new, phi_new

        def nll(r: float) -> float:
            near = sorted(prof.seen, key=lambda x: abs(x - r))[:2]
            return prof.value(r, [prof.seen[x][1] for x in near])[0]
        best = min(prof.seen, key=lambda x: prof.seen[x][0])
        step = float(grid[1] - grid[0])
        minimize_scalar(nll, bounds=(max(float(grid[0]), best - step), min(float(grid[-1]), best + step)), method="bounded",
                        options={"xatol": float(self.rho_xtol) * unit})
        self.rho = float(min(prof.seen, key=lambda x: prof.seen[x][0]))
        self.rho_profile_nll = float(prof.seen[self.rho][0])
        self.rho_grid, self.rho_profile = grid, vals
        self.rho_at_bound = bool(min(abs(self.rho - grid[0]), abs(self.rho - grid[-1])) <= 2.0 * float(self.rho_xtol) * unit)
        self.delta = GaussianProcess(self.inputs, **self.gp_kw)._fit(X_hi, y_hi - self.rho * m_lo, [prof.theta(self.rho)])
        return self

    def predict(self, X: np.ndarray, *, return_std: bool = False) -> Any:
        m1, s1 = self.cheap.predict(X, return_std=True)
        m2, s2 = self.delta.predict(X, return_std=True)
        m = self.rho * m1 + m2
        if return_std:
            return m, np.sqrt(self.rho**2 * s1**2 + s2**2)
        return m

    def integral(self, nodes: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
        a1, e1 = self.cheap.integral(nodes, weights)
        a2, e2 = self.delta.integral(nodes, weights)
        return self.rho * a1 + a2, math.sqrt(self.rho**2 * e1**2 + e2**2)


# ------------------------------------------------------------------------------------------------ averages
def emulated_average(model: Callable[[np.ndarray], np.ndarray], inputs: Sequence[Input], designs: Sequence[int], *,
                     method: str = "gp", degree: int = 6, quad: Optional[Sequence[int]] = None, tolerance: float = 0.01,
                     seed: int = 0, n_sigma: float = 2.0, label: str = "") -> tuple[UncertainValue, dict[str, Any]]:
    """The average of ``model`` (vectorized over rows of X) over the inputs' distribution from emulators trained on
    Latin hypercube designs of the sizes ``designs`` (nested by seed): ``method`` "gp" (Bayesian quadrature on the
    tensor rule ``quad``) or "pce" (the coefficient c_0; the total degree lowered to ``degree`` or less so that the design
    holds at least twice as many points as terms).  Returns the value of the largest design with the emulator's
    error (``n_sigma`` standard deviations) as a numerical contribution and the certificate over the design sizes
    (relative tolerance), and the per-design details."""
    rng = np.random.default_rng(int(seed))
    vals, errs, rows = [], [], []
    quad = list(quad) if quad is not None else [24 if inp.kind != "normal" else 16 for inp in inputs]
    nodes, weights = _tensor_quadrature(inputs, quad)
    for n in designs:
        X = latin_hypercube(inputs, int(n), rng)
        y = np.asarray(model(X), float)
        if method == "gp":
            gp = GaussianProcess(inputs, seed=int(seed)).fit(X, y)
            v, e = gp.integral(nodes, weights)
            rows.append({"n": int(n), "value": v, "std": e, "loo_rms": gp.loo_rms, "length_scales": gp.ell.tolist()})
        elif method == "pce":
            deg = int(degree)
            while deg > 1 and PolynomialChaos(inputs, deg).alphas.shape[0] > n / 2:      # oversampling of two
                deg -= 1
            pc = PolynomialChaos(inputs, deg).fit(X, y)
            v, e = pc.mean, pc.mean_error
            rows.append({"n": int(n), "value": v, "std": e, "loo_relative": pc.loo_relative, "terms": int(pc.alphas.shape[0]),
                         "degree": deg})
        else:
            raise ValueError("method must be 'gp' or 'pce'")
        vals.append(v)
        errs.append(e)
    cert = Certificate("design size", tuple(int(n) for n in designs), tuple(vals), float(tolerance),
                       bool(len(vals) >= 2 and abs(vals[-1] - vals[-2]) <= tolerance * abs(vals[-1])),
                       note=f"{method} emulator; relative tolerance")
    budget = Budget((Contribution.symmetric(f"{method} emulator", "numerical", n_sigma * errs[-1],
                                            note=f"{n_sigma:g} standard deviations of the emulator's average"),))
    return UncertainValue(vals[-1], budget, (cert,), label), {"designs": rows}


# ------------------------------------------------------------------------------------------------ test functions
def ishigami(X: np.ndarray, a: float = 7.0, b: float = 0.1) -> np.ndarray:
    """f = sin x1 + a sin^2 x2 + b x3^4 sin x1 on [-pi, pi]^3 (Ishigami and Homma 1990)."""
    X = np.atleast_2d(X)
    return np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2 + b * X[:, 2] ** 4 * np.sin(X[:, 0])


def _ishigami_sobol(a: float = 7.0, b: float = 0.1) -> dict[str, Any]:
    V1 = 0.5 * (1 + b * math.pi**4 / 5) ** 2
    V2 = a * a / 8
    V13 = b * b * math.pi**8 * (1 / 18 - 1 / 50)
    V = V1 + V2 + V13
    return {"mean": a / 2, "variance": V, "first": np.array([V1 / V, V2 / V, 0.0]), "total": np.array([(V1 + V13) / V, V2 / V, V13 / V])}


#: The closed-form mean, variance and Sobol indices of :func:`ishigami` (a = 7, b = 0.1)
ISHIGAMI_SOBOL = _ishigami_sobol()


def saltelli_sobol(model: Callable[[np.ndarray], np.ndarray], inputs: Sequence[Input], n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Monte Carlo first-order (Saltelli 2010) and total (Jansen) Sobol indices with n (d + 2) evaluations."""
    d = len(inputs)
    A = np.column_stack([inp.from_unit(rng.random(n)) for inp in inputs])
    B = np.column_stack([inp.from_unit(rng.random(n)) for inp in inputs])
    fA, fB = model(A), model(B)
    V = np.var(np.concatenate([fA, fB]))
    S, T = np.zeros(d), np.zeros(d)
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fABi = model(ABi)
        S[i] = np.mean(fB * (fABi - fA)) / V
        T[i] = 0.5 * np.mean((fA - fABi) ** 2) / V
    return {"first": S, "total": T, "variance": np.array(V)}
