# SPDX-License-Identifier: MIT
"""Retrieval: gradient-based and simulation-based inversion of attosecond measurements.

**Problem** (:class:`InverseProblem`).  Data d with Gaussian noise of standard deviation sigma (per point), a forward
model f(theta) and a Gaussian prior (mean mu_0, standard deviations s_0; bounds optional): the negative log posterior
is ||(f(theta) - d)/sigma||^2/2 + ||(theta - mu_0)/s_0||^2/2.  The maximum a posteriori point comes from
Levenberg-Marquardt on the stacked residual with its Jacobian (supplied, from JAX's forward-mode derivative of a JAX
forward model, from an adjoint, or central differences), and the Laplace approximation of the posterior covariance is
(J^T J)^-1 of the stacked residual at that point.  :meth:`InverseProblem.sample` draws from the posterior by random-
walk Metropolis with the Laplace covariance as the proposal (for non-Gaussian posteriors).

**Linear-Gaussian special case** (:func:`linear_gaussian_posterior`): A x = b with prior covariance (sigma/lam)^2 (L^T
L)^-1 about x_p has the posterior mean of Tikhonov regularization, x_p + (A^T A + lam^2 L^T L)^-1 A^T (b - A x_p):
stochastic spectroscopy (:func:`~ultrafastq.expdata.stochastic_spectroscopy.tikhonov`) is this case, with the posterior
covariance sigma^2 (A^T A + lam^2 L^T L)^-1 as its error bars.

**Simulation-based inference** (:class:`AmortizedGaussian`).  Pairs (theta_i, d_i) simulated from the prior train a
regression of the parameters on summaries of the data (features: the summaries and, optionally, their squares; ridge
least squares); the residual covariance is the width of the amortized Gaussian posterior, which then applies to any
new data set without new simulations (an amortized posterior in the simplest form; neural density estimators are the
general form and are not included).

**Forward models.**  :func:`rabbitt_sidebands_model` (sideband oscillations S_q(tau) = a_q + b_q cos(2 omega tau -
phi_q) with the emission times of a linearly chirped train plus atomic delays), :func:`streaking_spectrogram_model`
(the SFA amplitude of a Gaussian, linearly chirped attosecond pulse in a near-infrared vector potential, in JAX when it
is installed, so that its Jacobian is exact), :func:`ata_model` (the optical density of a resonance whose dipole decay is
phase-shifted by a delayed near-infrared pulse) and :func:`tdse_yield_model` (ionization yields of the 3D TDSE for an
attenuation scan, with the gradient of every yield from the adjoint of :mod:`~ultrafastq.tdse3d.adjoint`).

Checks (record ``retrieval``): synthetic RABBITT, streaking and ATA data recovered within their posterior widths (the
largest |theta_MAP - theta_true|/sigma, and the coverage of the one-sigma intervals over noise realizations), the 3D
TDSE's attenuation scan inverted with adjoint gradients, Tikhonov's solution and error bars as the linear-Gaussian
posterior, and the amortized posterior's coverage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

__all__ = ["InverseProblem", "linear_gaussian_posterior", "AmortizedGaussian", "rabbitt_sidebands_model",
           "streaking_spectrogram_model", "ata_model", "tdse_yield_model", "recovery"]


def _fd_jacobian(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, rel: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, float)
    f0 = np.asarray(f(x), float)
    J = np.empty((f0.size, x.size))
    for i in range(x.size):
        h = rel * max(1.0, abs(x[i]))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        J[:, i] = (np.asarray(f(xp), float).ravel() - np.asarray(f(xm), float).ravel()) / (2 * h)
    return J


@dataclass
class InverseProblem:
    """The inverse problem of the module docstring.  ``forward(theta)`` returns the predicted data (any shape, flattened
    here); ``jacobian(theta)`` (optional) its Jacobian (n_data, n_params); ``sigma`` scalar or per point."""
    forward: Callable[[np.ndarray], Any]
    data: np.ndarray
    sigma: Any
    prior_mean: np.ndarray
    prior_std: np.ndarray
    names: Sequence[str] = ()
    jacobian: Optional[Callable[[np.ndarray], np.ndarray]] = None
    bounds: Optional[tuple[np.ndarray, np.ndarray]] = None
    calls: dict = field(default_factory=lambda: {"forward": 0, "jacobian": 0})

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, float).ravel()
        self.sigma_v = np.broadcast_to(np.asarray(self.sigma, float), self.data.shape).ravel()
        self.prior_mean = np.asarray(self.prior_mean, float)
        self.prior_std = np.asarray(self.prior_std, float)

    def residual(self, theta: np.ndarray) -> np.ndarray:
        self.calls["forward"] += 1
        r = (np.asarray(self.forward(theta), float).ravel() - self.data) / self.sigma_v
        return np.concatenate([r, (np.asarray(theta, float) - self.prior_mean) / self.prior_std])

    def residual_jacobian(self, theta: np.ndarray) -> np.ndarray:
        self.calls["jacobian"] += 1
        if self.jacobian is not None:
            J = np.asarray(self.jacobian(np.asarray(theta, float)), float).reshape(self.data.size, -1)
        else:
            J = _fd_jacobian(lambda x: np.asarray(self.forward(x), float).ravel(), np.asarray(theta, float))
        return np.vstack([J / self.sigma_v[:, None], np.diag(1.0 / self.prior_std)])

    def neg_log_posterior(self, theta: np.ndarray) -> float:
        r = self.residual(theta)
        return 0.5 * float(r @ r)

    def map(self, theta0: Sequence[float], **kw: Any) -> dict[str, Any]:
        """The maximum a posteriori point (trust-region least squares) and the Laplace covariance there."""
        b = (-np.inf, np.inf) if self.bounds is None else self.bounds
        res = least_squares(self.residual, np.asarray(theta0, float), jac=self.residual_jacobian, bounds=b,
                            method="trf" if self.bounds is not None else "lm", x_scale="jac", **kw)
        J = self.residual_jacobian(res.x)
        cov = np.linalg.inv(J.T @ J)
        chi2 = float(np.sum(((np.asarray(self.forward(res.x), float).ravel() - self.data) / self.sigma_v) ** 2))
        return {"theta": res.x, "cov": cov, "std": np.sqrt(np.diag(cov)), "chi2": chi2, "dof": int(self.data.size - res.x.size),
                "nfev": int(res.nfev), "success": bool(res.success), "names": list(self.names)}

    def sample(self, theta0: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator, *, scale: float = 2.38,
               burn: int = 200) -> dict[str, Any]:
        """Random-walk Metropolis with proposal covariance (scale^2/d) cov from ``theta0``; returns the samples after
        ``burn`` steps and the acceptance rate."""
        d = len(theta0)
        Lc = np.linalg.cholesky((scale**2 / d) * np.asarray(cov, float))
        x = np.asarray(theta0, float).copy()
        lp = -self.neg_log_posterior(x)
        out, acc = [], 0
        for k in range(int(n) + int(burn)):
            y = x + Lc @ rng.standard_normal(d)
            if self.bounds is not None and (np.any(y < self.bounds[0]) or np.any(y > self.bounds[1])):
                ly = -np.inf
            else:
                ly = -self.neg_log_posterior(y)
            if math.log(rng.random()) < ly - lp:
                x, lp = y, ly
                acc += int(k >= burn)
            if k >= burn:
                out.append(x.copy())
        S = np.array(out)
        return {"samples": S, "mean": S.mean(axis=0), "std": S.std(axis=0), "acceptance": acc / max(int(n), 1)}


def linear_gaussian_posterior(A: np.ndarray, b: np.ndarray, sigma: float, lam: float, *, L: Optional[np.ndarray] = None,
                              x_prior: Optional[np.ndarray] = None) -> dict[str, np.ndarray]:
    """The posterior of A x = b + noise (std sigma) under the Gaussian prior x ~ N(x_p, (sigma/lam)^2 (L^T L)^-1): the
    Tikhonov solution as its mean and sigma^2 (A^T A + lam^2 L^T L)^-1 as its covariance."""
    A = np.asarray(A, float)
    n = A.shape[1]
    L = np.eye(n) if L is None else np.asarray(L, float)
    xp = np.zeros(n) if x_prior is None else np.asarray(x_prior, float)
    G = A.T @ A + lam * lam * (L.T @ L)
    mean = xp + np.linalg.solve(G, A.T @ (np.asarray(b, float) - A @ xp))
    cov = sigma * sigma * np.linalg.inv(G)
    return {"mean": mean, "cov": cov, "std": np.sqrt(np.diag(cov))}


class AmortizedGaussian:
    """The amortized Gaussian posterior of the module docstring: ``summary(d)`` maps a data set to a feature vector."""

    def __init__(self, summary: Callable[[np.ndarray], np.ndarray], *, quadratic: bool = False, ridge: float = 1e-8) -> None:
        self.summary = summary
        self.quadratic = bool(quadratic)
        self.ridge = float(ridge)

    def _features(self, d: np.ndarray) -> np.ndarray:
        s = np.asarray(self.summary(d), float).ravel()
        f = [np.ones(1), s]
        if self.quadratic:
            f.append(np.outer(s, s)[np.triu_indices(s.size)])
        return np.concatenate(f)

    def fit(self, thetas: np.ndarray, datasets: Sequence[np.ndarray]) -> "AmortizedGaussian":
        F = np.array([self._features(d) for d in datasets])
        self.f_mean, self.f_std = F.mean(axis=0), F.std(axis=0)
        self.f_std[self.f_std == 0] = 1.0
        self.f_mean[0], self.f_std[0] = 0.0, 1.0
        Fz = (F - self.f_mean) / self.f_std
        T = np.asarray(thetas, float)
        G = Fz.T @ Fz + self.ridge * np.eye(Fz.shape[1])
        self.W = np.linalg.solve(G, Fz.T @ T)
        R = T - Fz @ self.W
        self.cov = (R.T @ R) / max(T.shape[0] - Fz.shape[1], 1)
        self.n_train = int(T.shape[0])
        return self

    def posterior(self, d: np.ndarray) -> dict[str, np.ndarray]:
        fz = (self._features(d) - self.f_mean) / self.f_std
        mean = fz @ self.W
        return {"mean": mean, "cov": self.cov, "std": np.sqrt(np.diag(self.cov))}


def recovery(theta_true: np.ndarray, est: dict[str, Any]) -> dict[str, Any]:
    """|theta_MAP - theta_true| / sigma for every parameter and the largest."""
    z = np.abs(np.asarray(est["theta"] if "theta" in est else est["mean"]) - np.asarray(theta_true)) / np.asarray(est["std"])
    return {"z": z, "z_max": float(np.max(z))}


# ----------------------------------------------------------------------------------------------- forward models
def rabbitt_sidebands_model(theta: np.ndarray, tau: np.ndarray, orders: Sequence[int], omega: float, *,
                            atomic_delay: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> np.ndarray:
    """Sideband signals (n_orders, n_tau): S_q(tau) = a (1 + c cos(2 omega (tau - t_q))) with the emission-time
    difference of the adjacent harmonics t_q = t0 + gdd (q - q_ref) plus an atomic delay tau_A(q) (fs-free a.u.);
    theta = (t0, gdd, a, c)."""
    t0, gdd, a, c = (float(x) for x in theta)
    q = np.asarray(orders, float)
    tq = t0 + gdd * (q - q.mean())
    if atomic_delay is not None:
        tq = tq + np.asarray(atomic_delay(q), float)
    return a * (1.0 + c * np.cos(2 * omega * (np.asarray(tau)[None, :] - tq[:, None])))


def streaking_spectrogram_model(theta: Any, p: np.ndarray, tau: np.ndarray, *, omega: float = 0.057, Ip: float = 0.904,
                                T_ir: float = 220.0, n_t: int = 512, use_jax: Optional[bool] = None) -> Any:
    """The streaking spectrogram |a(p, tau)|^2 (n_p, n_tau) in the SFA, one dimension along the polarization: a(p, tau)
    = int dt E_X(t - tau) exp(i (p^2/2 + Ip) t + i Phi(p, t)), Phi(p, t) = int_t^inf (p A + A^2/2) dt', with the
    near-infrared vector potential A(t) = A0 exp(-t^2/T_ir^2) cos(omega t) and the attosecond pulse E_X(t) = exp(-t^2/(2
    s^2) (1 - i beta)) exp(-i w_X t); theta = (s, beta, w_X, t0), t0 the zero of the delay. The constant dipole matrix
    element and the overall scale are left out (a normalized spectrogram). JAX (when installed, or ``use_jax``) makes
    the function differentiable."""
    if use_jax is None:
        try:
            import jax  # noqa: F401
            use_jax = True
        except ImportError:                                            # pragma: no cover
            use_jax = False
    if use_jax:
        import jax.numpy as xp
    else:
        xp = np                                                         # type: ignore[assignment]
    A0, s, beta, wX, t0 = theta[0], theta[1], theta[2], theta[3], theta[4]
    p = xp.asarray(p)
    tau = xp.asarray(tau) - t0
    tmax = 6.0 * 40.0
    t = xp.linspace(-tmax, tmax, n_t)
    dt = t[1] - t[0]
    A = A0 * xp.exp(-(t / T_ir) ** 2) * xp.cos(omega * t)
    # Phi(p, t) = int_t^inf (p A + A^2/2): reverse cumulative trapezoid on the grid (A is negligible beyond it)
    def rcum(f):
        c = xp.cumsum((f[1:] + f[:-1])[::-1] * 0.5 * dt)[::-1]
        return xp.concatenate([c, xp.zeros(1)])
    IA, IA2 = rcum(A), rcum(0.5 * A * A)
    Phi = p[:, None] * IA[None, :] + IA2[None, :]                       # (n_p, n_t)
    base = xp.exp(1j * (0.5 * p[:, None] ** 2 + Ip) * t[None, :] + 1j * Phi)
    tt = t[None, :] - tau[:, None]                                      # (n_tau, n_t)
    EX = xp.exp(-(tt**2) / (2 * s * s) * (1 - 1j * beta) - 1j * wX * tt)
    amp = (base @ EX.T) * dt                                            # (n_p, n_tau)
    S = xp.abs(amp) ** 2
    return S / xp.max(S)


def ata_model(theta: np.ndarray, omega: np.ndarray, tau: np.ndarray, *, t_max: float = 4000.0, n_t: int = 8192) -> np.ndarray:
    """The optical density change of a resonance (n_omega, n_tau): the dipole after an attosecond kick decays as
    exp(-i w_r t - g t / 2), and a near-infrared pulse at delay tau shifts its phase by dphi and its amplitude by the
    factor (1 - eta) for t > tau; OD(omega) ~ A omega Im[d(omega)], minus the undisturbed one; theta =
    (w_r, g, dphi, eta, A)."""
    wr, g, dphi, eta, Amp = (float(x) for x in theta)
    t = np.linspace(0.0, t_max, n_t)
    dt = t[1] - t[0]
    base = np.exp(-1j * wr * t - 0.5 * g * t)
    E = np.exp(1j * np.outer(omega, t)) * dt
    d0 = E @ base
    out = np.empty((omega.size, np.size(tau)))
    for k, tk in enumerate(np.atleast_1d(tau)):
        f = np.where(t > tk, (1 - eta) * np.exp(1j * dphi), 1.0)
        out[:, k] = Amp * omega * np.imag(E @ (base * f) - d0)
    return out


def tdse_yield_model(solver: Any, E_t: Callable[[np.ndarray, np.ndarray], np.ndarray], t: np.ndarray,
                     attenuation: Sequence[float], h: float) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """The 3D TDSE's ionization yields 1 - P_ground for the attenuated fields a_k E(t; theta) (``E_t(t, theta)`` the
    field samples at the step midpoints t), and their Jacobian with respect to theta from the adjoint gradients
    dP/dE_k of :func:`~ultrafastq.tdse3d.adjoint.fedvr_field_gradient` and the chain rule through central differences
    of the field in theta (cheap: the field is analytic)."""
    from ..tdse3d.adjoint import fedvr_field_gradient, fedvr_propagate_samples
    att = [float(a) for a in attenuation]

    def forward(theta: np.ndarray) -> np.ndarray:
        E = np.asarray(E_t(t, theta), float)
        i0 = solver.l_init - abs(solver.m)
        out = []
        for a in att:
            phi = np.asarray(fedvr_propagate_samples(solver, a * E, h))
            out.append(1.0 - float(abs(np.vdot(solver.phi_init, phi[i0])) ** 2))
        return np.array(out)

    def jac(theta: np.ndarray) -> np.ndarray:
        E = np.asarray(E_t(t, theta), float)
        dE = np.empty((np.size(theta), E.size))
        for i in range(np.size(theta)):
            hh = 1e-6 * max(1.0, abs(float(theta[i])))
            tp, tm = np.array(theta, float), np.array(theta, float)
            tp[i] += hh
            tm[i] -= hh
            dE[i] = (np.asarray(E_t(t, tp), float) - np.asarray(E_t(t, tm), float)) / (2 * hh)
        J = np.empty((len(att), np.size(theta)))
        for k, a in enumerate(att):
            grad = np.asarray(fedvr_field_gradient(solver, a * E, h, objective="ground")["gradient"], float)
            J[k] = -a * (dE @ grad)                                     # d(1 - P)/d theta
        return J
    return forward, jac
