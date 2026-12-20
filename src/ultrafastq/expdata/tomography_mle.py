# SPDX-License-Identifier: MIT
"""Homodyne tomography and systematic-error budgets (E.4).

E.3  :func:`gaussian_homodyne_mle` estimates the covariance matrix of an
N-mode Gaussian state from quadrature samples taken at several
local-oscillator angle settings (per-mode angles plus joint quadratures
``x_i cos θ + x_j sin θ`` for the correlations) by least squares on the
sample variances (the Gaussian MLE for each setting), with the
uncertainty of every covariance element from the sampling variance of the
variance estimates and the derived squeezing/log-negativity.
:func:`fock_homodyne_mle` reconstructs a single-mode density matrix in a
truncated Fock basis from binned quadrature histograms at several LO
angles by the iterative ``ρ ← R(ρ)ρR(ρ)`` maximum-likelihood algorithm
(Lvovsky), with a rank-``r`` truncation after each step (the compressed-
sensing prior that the state is low rank) and
:func:`cross_validated_rank` chooses the rank that maximizes the
held-out log-likelihood over LO angles.

E.4  :class:`SystematicBudget` collects named systematic sources with
values, standard uncertainties and a correlation matrix; ``propagate``
maps them through any figure-of-merit function by correlated Monte Carlo
and returns the total systematic uncertainty, the per-source
contributions (sensitivity × σ) and the correlated cross terms, so that
:mod:`ultrafastq.optimize` and :mod:`ultrafastq.applications` can carry a
calibration chain's uncertainties into their outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from numpy.polynomial.hermite import hermval
from scipy.special import gammaln

# ---------------------------------------------------------------------------
# E.3 Gaussian multimode homodyne MLE
# ---------------------------------------------------------------------------

def homodyne_settings(n_modes: int, n_angles: int = 3) -> list:
    """Measurement settings: per-mode quadratures at ``n_angles`` angles and,
    for every pair, the joint quadratures (x_i + x_j)/√2, (x_i + p_j)/√2,
    (p_i + x_j)/√2, (p_i + p_j)/√2.  Each setting is a unit vector u in the
    2N-dimensional quadrature space; the measured variable is uᵀz."""
    settings = []
    for i in range(n_modes):
        for th in np.linspace(0, np.pi, n_angles, endpoint=False):
            u = np.zeros(2 * n_modes)
            u[2 * i] = np.cos(th)
            u[2 * i + 1] = np.sin(th)
            settings.append(u)
    for i in range(n_modes):
        for j in range(i + 1, n_modes):
            for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
                u = np.zeros(2 * n_modes)
                u[2 * i + a] = 1 / np.sqrt(2)
                u[2 * j + b] = 1 / np.sqrt(2)
                settings.append(u)
    return settings


def gaussian_homodyne_mle(samples: Sequence[np.ndarray], settings: Sequence[np.ndarray], n_modes: int) -> dict:
    """Covariance MLE from quadrature samples: for setting u the sample
    variance estimates uᵀΣu with variance 2(uᵀΣu)²/(n−1); weighted least
    squares for the symmetric Σ (N(2N+1) parameters) with covariance."""
    n = 2 * n_modes
    idx = [(i, j) for i in range(n) for j in range(i, n)]
    rows, y, w = [], [], []
    for s, u in zip(samples, settings):
        s = np.asarray(s, float)
        v = float(np.var(s, ddof=1))
        m = len(s)
        row = np.array([(u[i] * u[j] * (1.0 if i == j else 2.0)) for i, j in idx])
        rows.append(row)
        y.append(v)
        w.append(1.0 / (2 * v**2 / (m - 1)))
    A, y, w = np.array(rows), np.array(y), np.array(w)
    Aw = A * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    theta, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    cov_theta = np.linalg.pinv(Aw.T @ Aw)
    Sigma = np.zeros((n, n))
    for k, (i, j) in enumerate(idx):
        Sigma[i, j] = Sigma[j, i] = theta[k]
    ev = np.linalg.eigvalsh(Sigma)
    from ..gaussian_multimode import MultimodeGaussianState
    st = MultimodeGaussianState(np.zeros(n), Sigma) if ev.min() > 0 else None
    return {"covariance": Sigma, "cov_of_parameters": cov_theta, "parameter_index": idx,
            "min_variance": float(ev.min()), "physical": bool(st is not None and np.all(st.symplectic_eigenvalues() >= 0.5 - 1e-6)),
            "log_negativity_0_vs_rest": (float(st.log_negativity([0])) if (st is not None and n_modes > 1) else float("nan")),
            "n_settings": len(settings), "residual": float(np.linalg.norm(Aw @ theta - yw) / max(np.linalg.norm(yw), 1e-300))}


def sample_homodyne(state, settings: Sequence[np.ndarray], n_per_setting: int,
                    rng: Optional[np.random.Generator] = None) -> list:
    """Gaussian quadrature samples of a MultimodeGaussianState for the settings."""
    rng = np.random.default_rng(0) if rng is None else rng
    out = []
    for u in settings:
        m = float(u @ state.mean)
        v = float(u @ state.cov @ u)
        out.append(rng.normal(m, np.sqrt(v), int(n_per_setting)))
    return out


# ---------------------------------------------------------------------------
# E.3 Fock-basis homodyne MLE with rank truncation and cross-validation
# ---------------------------------------------------------------------------

def _quadrature_wavefunctions(x: np.ndarray, dim: int) -> np.ndarray:
    """⟨n|x⟩ for the x quadrature (vacuum variance ½): Hermite functions."""
    out = np.zeros((dim, len(x)))
    for nn in range(dim):
        c = np.zeros(nn + 1)
        c[nn] = 1.0
        norm = 1.0 / np.sqrt(np.sqrt(np.pi) * 2**nn * np.exp(gammaln(nn + 1)))
        out[nn] = norm * hermval(x, c) * np.exp(-x**2 / 2)
    return out


def homodyne_povm(x_edges: np.ndarray, thetas: Sequence[float], dim: int, n_sub: int = 8) -> list:
    """Binned quadrature POVM elements Π_{θ,b} = ∫_bin |x,θ⟩⟨x,θ| dx in the
    Fock basis (|x,θ⟩ = e^{iθn}|x⟩ rotation), one list entry per angle."""
    povms = []
    for th in thetas:
        phase = np.exp(1j * th * np.arange(dim))
        els = []
        for b in range(len(x_edges) - 1):
            xs = np.linspace(x_edges[b], x_edges[b + 1], n_sub + 1)
            psi = _quadrature_wavefunctions(xs, dim)
            proj = np.einsum("nx,mx->nmx", psi, psi)
            P = np.trapezoid(proj, xs, axis=2)
            P = (phase[:, None] * P * np.conj(phase)[None, :])
            els.append(P)
        povms.append(els)
    return povms


def fock_homodyne_mle(histograms: Sequence[np.ndarray], x_edges: np.ndarray, thetas: Sequence[float], dim: int = 12,
                      n_iter: int = 150, rank: Optional[int] = None, rho0: Optional[np.ndarray] = None) -> dict:
    """Iterative MLE ρ ← R ρ R / Tr, R = Σ_{θ,b} f_{θ,b}/p_{θ,b} Π_{θ,b}, with
    optional rank truncation after each iteration (compressed sensing)."""
    povms = homodyne_povm(x_edges, thetas, dim)
    rho = np.eye(dim, dtype=complex) / dim if rho0 is None else rho0.copy()
    freqs = [np.asarray(h, float) / max(np.sum(h), 1e-300) for h in histograms]
    ll_path = []
    for _ in range(n_iter):
        R = np.zeros((dim, dim), complex)
        ll = 0.0
        for els, f in zip(povms, freqs):
            for P, fb in zip(els, f):
                if fb <= 0:
                    continue
                p = max(np.real(np.trace(P @ rho)), 1e-12)
                R += (fb / p) * P
                ll += fb * np.log(p)
        rho = R @ rho @ R
        rho = 0.5 * (rho + rho.conj().T)
        if rank is not None:
            w, V = np.linalg.eigh(rho)
            keep = np.argsort(w)[::-1][:rank]
            rho = (V[:, keep] * np.clip(w[keep], 0, None)) @ V[:, keep].conj().T
        rho = rho / np.real(np.trace(rho))
        ll_path.append(ll)
    return {"rho": rho, "loglik_path": np.array(ll_path), "loglik": float(ll_path[-1]), "rank": rank, "dim": dim}


def heldout_loglik(rho: np.ndarray, histograms: Sequence[np.ndarray], x_edges: np.ndarray, thetas: Sequence[float]) -> float:
    povms = homodyne_povm(x_edges, thetas, rho.shape[0])
    ll = 0.0
    for els, h in zip(povms, histograms):
        f = np.asarray(h, float) / max(np.sum(h), 1e-300)
        for P, fb in zip(els, f):
            if fb > 0:
                ll += fb * np.log(max(np.real(np.trace(P @ rho)), 1e-12))
    return float(ll)


def cross_validated_rank(histograms: Sequence[np.ndarray], x_edges: np.ndarray, thetas: Sequence[float],
                         ranks: Sequence[int] = (1, 2, 3, 4), dim: int = 12, n_iter: int = 100) -> dict:
    """Leave-one-angle-out cross-validation of the rank truncation: the rank
    with the highest mean held-out log-likelihood wins."""
    scores = {}
    for r in ranks:
        sc = []
        for k in range(len(thetas)):
            tr_h = [h for i, h in enumerate(histograms) if i != k]
            tr_t = [t for i, t in enumerate(thetas) if i != k]
            fit = fock_homodyne_mle(tr_h, x_edges, tr_t, dim=dim, n_iter=n_iter, rank=r)
            sc.append(heldout_loglik(fit["rho"], [histograms[k]], x_edges, [thetas[k]]))
        scores[int(r)] = float(np.mean(sc))
    best = max(scores, key=scores.get)
    return {"scores": scores, "best_rank": best}


def simulate_homodyne_histograms(rho: np.ndarray, x_edges: np.ndarray, thetas: Sequence[float], n_shots: int,
                                 rng: Optional[np.random.Generator] = None) -> list:
    rng = np.random.default_rng(0) if rng is None else rng
    povms = homodyne_povm(x_edges, thetas, rho.shape[0])
    hists = []
    for els in povms:
        p = np.array([max(np.real(np.trace(P @ rho)), 0.0) for P in els])
        p = p / p.sum()
        hists.append(rng.multinomial(int(n_shots), p))
    return hists


# ---------------------------------------------------------------------------
# E.4 systematic budgets
# ---------------------------------------------------------------------------

@dataclass
class SystematicSource:
    name: str
    value: float
    sigma: float
    note: str = ""


@dataclass
class SystematicBudget:
    """Named systematic sources with correlations, propagated through a
    figure of merit ``fn(**values) -> float``."""
    sources: list = field(default_factory=list)
    correlation: Optional[np.ndarray] = None

    def add(self, name: str, value: float, sigma: float, note: str = "") -> "SystematicBudget":
        self.sources.append(SystematicSource(name, float(value), float(sigma), note))
        return self

    def set_correlation(self, name_a: str, name_b: str, rho: float) -> "SystematicBudget":
        n = len(self.sources)
        if self.correlation is None or self.correlation.shape != (n, n):
            C = np.eye(n)
            if self.correlation is not None:
                m = self.correlation.shape[0]
                C[:m, :m] = self.correlation
            self.correlation = C
        names = [s.name for s in self.sources]
        i, j = names.index(name_a), names.index(name_b)
        self.correlation[i, j] = self.correlation[j, i] = float(rho)
        return self

    def _corr(self) -> np.ndarray:
        n = len(self.sources)
        if self.correlation is None:
            return np.eye(n)
        C = np.eye(n)
        m = self.correlation.shape[0]
        C[:m, :m] = self.correlation
        return C

    def propagate(self, fn: Callable[..., float], n_samples: int = 4000, rng: Optional[np.random.Generator] = None) -> dict:
        """Correlated Monte-Carlo propagation plus a linear (sensitivity)
        breakdown: per-source contributions σ_k |∂f/∂x_k| and the
        correlated cross term (total linear variance minus Σ contributions²)."""
        rng = np.random.default_rng(0) if rng is None else rng
        names = [s.name for s in self.sources]
        mu = np.array([s.value for s in self.sources])
        sig = np.array([s.sigma for s in self.sources])
        C = self._corr()
        L = np.linalg.cholesky(C * np.outer(sig, sig) + 1e-18 * np.eye(len(mu)))
        f0 = float(fn(**dict(zip(names, mu))))
        vals = np.array([fn(**dict(zip(names, mu + L @ rng.normal(size=len(mu))))) for _ in range(int(n_samples))])
        # sensitivities
        grad = np.zeros(len(mu))
        for k in range(len(mu)):
            h = max(sig[k] * 0.1, 1e-9 * max(abs(mu[k]), 1.0))
            xp, xm = mu.copy(), mu.copy()
            xp[k] += h
            xm[k] -= h
            grad[k] = (fn(**dict(zip(names, xp))) - fn(**dict(zip(names, xm)))) / (2 * h)
        contrib = np.abs(grad) * sig
        lin_var = float(grad @ (C * np.outer(sig, sig)) @ grad)
        cross = lin_var - float(np.sum(contrib**2))
        order = np.argsort(contrib)[::-1]
        return {"nominal": f0, "mc_mean": float(np.mean(vals)), "mc_sigma": float(np.std(vals)),
                "mc_interval_95": (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))),
                "linear_sigma": float(np.sqrt(max(lin_var, 0.0))),
                "contributions": {names[k]: float(contrib[k]) for k in order},
                "correlated_cross_term_variance": float(cross), "dominant_source": names[order[0]],
                "samples": vals}

    def table(self, fmt: str = "rows"):
        rows = [{"name": s.name, "value": s.value, "sigma": s.sigma, "note": s.note} for s in self.sources]
        if fmt == "rows":
            return rows
        return "\n".join(f"{r['name']:24s} {r['value']:12.5g} ± {r['sigma']:<10.3g} {r['note']}" for r in rows)


def streaking_certification_budget(kappa: float, kappa_sigma: float, sigma0_sq: float, sigma0_sigma: float,
                                   efficiency: float, efficiency_sigma: float, var_min_measured_momentum: float,
                                   kappa_efficiency_corr: float = 0.0) -> dict:
    """Ready-made budget for the vacuum-units streaking retrieval:
    V_min = (var_min − σ₀²)/(κ² η) with correlated κ and η if the coupling is
    calibrated through the same detector."""
    b = (SystematicBudget().add("kappa", kappa, kappa_sigma, "coupling from calibration run")
         .add("sigma0_sq", sigma0_sq, sigma0_sigma, "photoelectron width from unstreaked spectrum")
         .add("efficiency", efficiency, efficiency_sigma, "detection efficiency"))
    if kappa_efficiency_corr:
        b.set_correlation("kappa", "efficiency", kappa_efficiency_corr)
    out = b.propagate(lambda kappa, sigma0_sq, efficiency: (var_min_measured_momentum - sigma0_sq) / (kappa**2 * efficiency))
    out["budget"] = b
    return out
