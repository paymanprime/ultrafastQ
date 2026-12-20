# SPDX-License-Identifier: MIT
"""Stochastic-inversion spectroscopy: ghost transient absorption.

A spectrometer before the sample records the incident spectrum S_i(omega) of every shot i; behind the sample the
detector records one number per shot (the transmitted energy in a window, an ion or electron yield: the "bucket" of
ghost imaging) or a spectrum at a resolution that does not resolve the absorption.  When the incident spectra fluctuate
from shot to shot (the spikes of SASE light, the BSV-driven harmonics of
:mod:`~ultrafastq.atto_interferometry.transient_absorption`), the response follows from a linear inverse problem.
Atomic units for frequencies and times, unless stated.

* **bucket (ghost) model** -- y_i = sum_j S_ij w_j r_j + sum_q z_iq c_q + n_i, with w_j the trapezoid weights of the
  incident grid, r(omega) the response per unit incident spectral density (the transmission T = exp(-OD) when the
  bucket is the transmitted energy; a quantity proportional to the absorption cross-section when it is a yield) and
  z_iq nuisance variables with free coefficients c_q: Driver et al., Phys. Chem. Chem. Phys. 22, 2704 (2020), Eq. 2,
  the background proportional to the pulse energy (b = A x + P x_0);
* **transfer (response-matrix) model** -- Y_ik = sum_j K_kj S_ij r_j + sum_q z_iq c_qk + n_ik for a second
  spectrometer with m channels and instrument response K (m rows, one column per incident channel), all channels and
  shots stacked into one system.  It is the matrix formalism of Kayser et al., Nature Communications 10, 4761 (2019)
  (S = J R, the incident SASE spectra J, reconstructed column-wise with Tikhonov regularization and the L-curve), for
  one response vector seen through K.

Regularization is Tikhonov's, about a prior x_p (zero, or the flat response that reproduces the summed signal):

    x_lam = argmin ||A x - b||^2 + lam^2 ||L (x - x_p)||^2 = x_p + (A^T A + lam^2 L^T L)^{-1} A^T (b - A x_p),

with L the identity or a difference operator.  :func:`tikhonov` solves the stacked least-squares problem
[A; lam L] x = [b; 0].  For a scan of lam the design is first reduced, leaving ||A x - b|| unchanged for every x, to a
small factor (the QR factor of [A | b], or a square root of the Gram matrix of [A | b]); the general form is brought
to standard form with the A-weighted generalized inverse of L (the transformation of ``std_form`` in Regularization
Tools; Hansen, Numer. Algorithms 6, 1 (1994)), and the SVD of the transformed matrix gives every lam in closed form
through the filter factors f_i = s_i^2 / (s_i^2 + lam^2).

The regularization parameter is the corner of the L-curve (log ||A x_lam - b||, log ||L x_lam||) (Hansen, SIAM
Review 34, 561 (1992)), its point of maximum curvature (Hansen and O'Leary, SIAM J. Sci. Comput. 14, 1487 (1993)).
With rho = ||A x - b||^2, eta = ||L x||^2 and eta' = d eta / d lam the normal equations give rho' = -lam^2 eta', so
the curvature needs first derivatives only:

    kappa = -2 (rho eta / eta') (lam^2 eta' rho + 2 lam eta rho + lam^4 eta eta') / (lam^4 eta^2 + rho^2)^{3/2},
    eta = sum f_i^2 beta_i^2 / s_i^2,   rho = sum (1 - f_i)^2 beta_i^2 + rho_perp,
    eta' = -(4 / lam) sum (1 - f_i) f_i^2 beta_i^2 / s_i^2,

with beta the right-hand side in the singular basis of the standard form and rho_perp the part no lam can fit; kappa
is positive at a corner.  The scan spans [max(s_min, 16 eps s_max), s_max] (as in Regularization Tools), the discrete
maximum is refined by a bounded search in log lam, and without a positive maximum (consistent data) the smallest lam
of the scan is taken.

Resolution and convergence.  The incident spectra resolve structure down to the width of their spikes; finer
components of r lie in singular values that fall like the Fourier transform of the spike correlation (a severely
ill-posed part), where the error falls slowly with the number of shots N.  A line several spikes wide converges
statistically: in the SASE studies of this module (line FWHM 0.6 on a band of FWHM 6, 2 % bucket noise, 16 seeds)
the fitted width of a line six spikes wide approaches the true one as N^-0.52 with least squares from 250 to 64000
shots.  At the L-curve corner the convergence slows once the regularization bias dominates, since the corner
over-regularizes as the noise falls (Hanke, BIT 36, 287 (1996)): lam_L / lam_opt rises from 0.5 at 250 shots to 2.8
at 64000, and the width error falls as N^-0.42 overall (17 % to 1.7 %).  For a line 1.5 spikes wide the error at the
corner stalls near 3 % (N^-0.24; N^-0.33 at the lam of least true error).

Partial covariance.  Projecting a constant (``intercept``) and the nuisance variables out of the shots before the
inversion makes the normal equations the partial covariance maps of :mod:`~ultrafastq.expdata.covariance_mapping`
(Frasinski et al., PRL 111, 073002 (2013)): A'^T A' = (N - 1) pCov(S w, S w | z) and
A'^T y' = (N - 1) pCov(S w, y | z).  For a bucket linear in z (y = A r + c z) the projection removes c z exactly.

Errors are the bootstrap over shots (Efron, Ann. Statist. 7, 1 (1979)): the shots are resampled, the partial Gram
matrices recomputed with the multiplicities and solved at the same lam.  The resolution matrix
Res_lam = (A^T A + lam^2 L^T L)^{-1} A^T A maps a true response onto the expected reconstruction; for noise-free data
of a local response it is exact, x_lam - x_p = Res_lam (r - x_p).

SASE shots.  :func:`synthetic_sase` draws chaotic light with an exact mean spectrum Sbar and the cross-spectral
density W(omega, omega') = sqrt(Sbar(omega) Sbar(omega')) exp(-(omega - omega')^2 T^2 / (16 ln 2)): the spectral field
of white noise under a Gaussian intensity envelope of FWHM T (the pulse duration), filtered by the mean spectrum.
These are the spectral spikes of the partial-coherence method (Pfeifer et al., Opt. Lett. 35, 3441 (2010), whose
inputs are the bandwidth and the pulse duration) with the mean spectrum imposed exactly.  The intensity at every
frequency is exponentially distributed (thermal statistics, g2 = 2), Cov(I(omega), I(omega')) = |W(omega, omega')|^2
(the Gaussian moment theorem), the shot energy is gamma distributed with M = 1/sigma_W^2 modes, and the coherence time
is tau_c = int |g1(tau)|^2 d tau = 2 pi int Sbar^2 d omega / (int Sbar d omega)^2 (Saldin, Schneidmiller and Yurkov,
New J. Phys. 12, 035010 (2010), Eq. 9; the second form by the Wiener-Khinchin theorem and Parseval).  The mean
spectrum fixes tau_c, so the free parameter of the spikes is the duration T, not the coherence time.

Ghost transient absorption.  :func:`ata_ghost` applies the bucket route to the shots of
:func:`~ultrafastq.atto_interferometry.transient_absorption.ata_shots`: the incident spectra |E_in|^2 in a window,
the bucket the transmitted energy integrated over it, the transmission reconstructed without a spectrometer behind
the sample.  The same shots give the directly resolved transmission T_direct = <I>/<|E_in|^2>.  The two agree through
the resolution matrix up to the part of the transmitted spectra that a local response does not explain: with
dI_i(omega) = I_i(omega) - T_direct(omega) |E_in,i(omega)|^2 and dy_i = sum_j dI_ij w_j,
T_ghost - [x_p + Res_lam (T_direct - x_p)] = X_lam dy exactly (X_lam the solution operator of zero prior).  For
helium (n <= 5, l <= 2) and 12 BSV sub-teeth around H14.5 of 800 nm (2000 shots) the response with the IR 48 fs
before the XUV is local to 1.8e-5 and the two routes agree to 2.4e-6 (cell ata-ghost-local); the IR overlapping the
XUV (2e12 W/cm^2, 10 fs) mixes frequencies (||dI|| / ||I|| = 1 %), and the bucket regression then differs from the
ratio of the mean spectra by a systematic 1.0-1.2 % from 1000 to 16000 shots (cell ata-ghost-dressed).  A harmonic
tooth of fixed spectral shape (single-mode BSV) gives one incident shape per tooth, so the inversion recovers only the
incident-weighted transmission of each tooth (the returned rank and resolution matrix show it); a multimode BSV
(sub-teeth at the frequencies of its modes with independent squeezed-vacuum amplitudes) gives speckled incident
spectra and the transmission at the resolution of the speckle.

Non-negative and sparse inversion. :func:`admm_nonnegative` solves min ||A x - b||^2/2 + mu ||x||_1 + (lam^2/2) ||L
x||^2 subject to x >= 0 by the alternating direction method of multipliers (Boyd, Parikh, Chu, Peleato and Eckstein,
Found. Trends Mach. Learn. 3, 1 (2011), Sec. 6.1): the x step solves (A^T A + lam^2 L^T L + r I) x = A^T b + r (z - u)
with one Cholesky factor, the z step is the non-negative soft threshold z = max(0, x + u - mu/r), u <- u + x - z, until
the primal and dual residuals fall below their tolerances, r balanced between the two residuals every ten steps (Boyd et
al., Sec. 3.4.1). With mu = lam = 0 it is non-negative least squares (scipy.optimize.nnls), the check of the solver; a
response made of a few lines on a zero background (absorption lines of a dilute gas, the spikes of a spectrum) is
recovered with its support where Tikhonov smears it. :func:`discrepancy_lambda` picks mu by Morozov's discrepancy
principle, ||A x_mu - b|| = tau sqrt(m) sigma for a known noise level sigma.

Checks (``tests/test_stochastic_spectroscopy.py``): Tikhonov against its closed form (identity, difference and square
operators) and the standard-form scan against the stacked solver; the closed-form curvature against finite
differences of the L-curve; noise-free full-rank data recover the response to round-off (bucket, transfer by QR and
by the Gram matrix); with noise the L-curve lam lies within a factor 10 of the lam that minimizes the true error; the
width of a narrow line converges as the number of shots grows; partial covariance removes a background linear in the
pulse energy exactly and equals the solution of the partial covariance maps of covariance_mapping; the bootstrap error
agrees with least-squares error propagation; the SASE shots have their mean, g2 = 2, the shot-energy variance 1/M,
and the closed forms tau_c = sqrt(pi) / sigma and M = sqrt(1 + sigma^2 T^2 / (2 ln 2)) of a Gaussian band of rms
sigma; the transfer resolves a line below the resolution of the second spectrometer; ghost transient absorption of
helium: the rank 2M - 1 of M sub-teeth, the identity T_ghost - direct_blurred = X_lam dy, a local response without
the IR; seeded reproducibility.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

__all__ = ["tikhonov", "l_curve", "difference_operator", "response_matrix", "synthetic_sase", "sase_modes",
           "ghost_absorption", "stochastic_transfer", "ata_ghost", "admm_nonnegative", "discrepancy_lambda"]

_EPS = float(np.finfo(float).eps)
_LN2 = math.log(2.0)
ArrayLike = Union[Sequence[float], np.ndarray]


# ------------------------------------------------------------------------------------------------------ helpers
def _rng(rng: Any) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(0 if rng is None else rng)


def _quadrature_weights(omega: ArrayLike) -> np.ndarray:
    """Trapezoid weights of a grid (sum_j f_j w_j = np.trapezoid(f, omega) for increasing grids)."""
    w = np.asarray(omega, float)
    if w.ndim != 1 or w.size < 2:
        raise ValueError("omega must be a one-dimensional grid of at least two points")
    d = np.abs(np.diff(w))
    q = np.zeros(w.size)
    q[:-1] += 0.5 * d
    q[1:] += 0.5 * d
    return q


def difference_operator(n: int, order: int = 1) -> np.ndarray:
    """The (n - order) x n matrix of forward differences of the given order (order 0 is the identity)."""
    n, order = int(n), int(order)
    if not 0 <= order < n:
        raise ValueError("order must lie in [0, n)")
    return np.diff(np.eye(n), order, axis=0)


def _operator(L: Any, n: int) -> Optional[np.ndarray]:
    """The regularization operator as a matrix with n columns (None for the identity)."""
    if L is None:
        return None
    if isinstance(L, str):
        orders = {"identity": 0, "first": 1, "second": 2}
        if L not in orders:
            raise ValueError("L: None, 'identity', 'first', 'second', a difference order or a matrix")
        return None if orders[L] == 0 else difference_operator(n, orders[L])
    if isinstance(L, (int, np.integer)):
        return None if int(L) == 0 else difference_operator(n, int(L))
    Lm = np.atleast_2d(np.asarray(L, float))
    if Lm.shape[1] != n:
        raise ValueError(f"L has {Lm.shape[1]} columns for {n} unknowns")
    return Lm


# ------------------------------------------------------------------------------------------------------ Tikhonov
def tikhonov(A: ArrayLike, b: ArrayLike, lam: float, L: Any = None) -> np.ndarray:
    """The Tikhonov solution x = argmin ||A x - b||^2 + lam^2 ||L x||^2 = (A^T A + lam^2 L^T L)^{-1} A^T b.

    ``A`` is (m, n), ``b`` (m,) or (m, k) for k right-hand sides, ``lam`` >= 0 (lam = 0 gives the minimum-norm
    least-squares solution); ``L`` is None (identity), ``"first"`` or ``"second"`` (difference operators), a difference
    order or a matrix with n columns.  Solved as the least-squares problem [A; lam L] x = [b; 0] (SVD, backward
    stable, no normal equations).  Returns x, (n,) or (n, k)."""
    A = np.asarray(A, float)
    bb = np.asarray(b, float)
    lam = float(lam)
    if lam < 0:
        raise ValueError("lam must be non-negative")
    n = A.shape[1]
    Lm = _operator(L, n)
    if lam == 0.0:
        return np.asarray(np.linalg.lstsq(A, bb, rcond=None)[0])
    Lm = np.eye(n) if Lm is None else Lm
    M = np.vstack([A, lam * Lm])
    rhs = np.concatenate([bb, np.zeros((Lm.shape[0],) + bb.shape[1:])])
    return np.asarray(np.linalg.lstsq(M, rhs, rcond=None)[0])


def _curvature(lam: np.ndarray, rho: np.ndarray, eta: np.ndarray, deta: np.ndarray) -> np.ndarray:
    """kappa of the L-curve (log sqrt(rho), log sqrt(eta)) from rho, eta and d eta / d lam (see the module docstring);
    -inf where it is undefined."""
    lm = np.asarray(lam, float).reshape((-1,) + (1,) * (np.ndim(rho) - 1))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        num = lm**2 * deta * rho + 2.0 * lm * eta * rho + lm**4 * eta * deta
        k = -2.0 * (rho * eta / deta) * num / (lm**4 * eta**2 + rho**2) ** 1.5
    return np.where(np.isfinite(k), k, -np.inf)


class _StandardForm:
    """min ||R x - B[:, d]||^2 + lam^2 ||L x||^2 for every column d of B, in standard form.

    L (any matrix with n columns) is replaced by a full-row-rank factor with the same seminorm, Lf = S V^T; with the
    null space W of L and T = R W, the A-weighted generalized inverse L_A = (I - W T^+ R) Lf^+ and x0 = W T^+ B give
    x = L_A xbar + x0, ||R x - B|| = ||Abar xbar - Bbar|| and ||L x|| = ||xbar|| with Abar = R L_A, Bbar = B - R x0.
    The SVD of Abar then gives every lam in closed form."""

    def __init__(self, R: np.ndarray, B: np.ndarray, L: Optional[np.ndarray]) -> None:
        n = R.shape[1]
        self.n = n
        self.r = B.shape[1]
        self.LA: Optional[np.ndarray] = None
        self.Lf: Optional[np.ndarray] = None
        self.P0: Optional[np.ndarray] = None
        self.X0 = np.zeros((n, self.r))
        Abar, Bbar = R, B
        if L is not None:
            _, sL, VtL = np.linalg.svd(L, full_matrices=True)
            rank = int(np.sum(sL > max(L.shape) * _EPS * (sL[0] if sL.size else 0.0)))
            Lf = sL[:rank, None] * VtL[:rank]
            Lpinv = VtL[:rank].T / sL[:rank]
            W = VtL[rank:].T
            if W.shape[1]:
                T = R @ W
                sT = np.linalg.svd(T, compute_uv=False)
                if sT.size < W.shape[1] or sT[-1] <= max(T.shape) * _EPS * sT[0]:
                    raise ValueError("the null spaces of the design and of L intersect: "
                                     "the regularized solution is not unique")
                Tp = np.linalg.pinv(T)
                self.LA = Lpinv - W @ (Tp @ (R @ Lpinv))
                self.X0 = W @ (Tp @ B)
                self.P0 = W @ (Tp @ R)
            else:
                self.LA = Lpinv
            self.Lf = Lf
            Abar, Bbar = R @ self.LA, B - R @ self.X0
        U, s, Vt = np.linalg.svd(Abar, full_matrices=False)
        keep = s > max(Abar.shape) * _EPS * (s[0] if s.size else 0.0)
        if not keep.any():
            raise ValueError("the design is zero")
        self.U, self.s, self.Vt = U[:, keep], s[keep], Vt[keep]
        self.beta = self.U.T @ Bbar                                         # (p, r)
        self.rho_perp = np.sum((Bbar - self.U @ self.beta) ** 2, axis=0)   # the part no lam fits

    def default_lams(self, n_lams: int = 100) -> np.ndarray:
        """Hansen's scan: log-spaced from max(s_min, 16 eps s_max) to s_max."""
        hi = float(self.s[0])
        lo = max(float(self.s[-1]), 16.0 * _EPS * hi)
        if lo >= hi:
            lo = hi * 1e-6
        return np.geomspace(lo, hi, int(n_lams))

    def norms(self, lams: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """eta = ||L x||^2, rho = ||R x - B||^2 and d eta / d lam on the scan, each (n_lams, r)."""
        lam = np.asarray(lams, float)[:, None, None]
        s2 = (self.s**2)[None, :, None]
        f = s2 / (s2 + lam**2)
        g = lam**2 / (s2 + lam**2)                                         # 1 - f without cancellation
        b2 = (self.beta**2)[None]
        eta = np.sum(f**2 * b2 / s2, axis=1)
        rho = np.sum(g**2 * b2, axis=1) + self.rho_perp[None, :]
        deta = -(4.0 / lam[:, :, 0]) * np.sum(g * f**2 * b2 / s2, axis=1)
        return eta, rho, deta

    def curvature(self, lams: ArrayLike) -> np.ndarray:
        """kappa on the scan, (n_lams, r); computed in units where s_max = 1 (kappa is scale invariant)."""
        lam = np.asarray(lams, float)
        sc = float(self.s[0])
        eta, rho, deta = self.norms(lam)
        bn = np.maximum(np.sum(self.beta**2, axis=0) + self.rho_perp, 1e-300)[None, :]
        return _curvature(lam / sc, rho / bn, eta * sc**2 / bn, deta * sc**3 / bn)

    def corner(self, lams: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The lam of maximum curvature for every right-hand side: (lam, grid index, found, kappa on the scan)."""
        from scipy.optimize import minimize_scalar
        kap = self.curvature(lams)
        nl = lams.size
        lam_c = np.zeros(self.r)
        idx = np.zeros(self.r, int)
        found = np.zeros(self.r, bool)
        for d in range(self.r):
            k = int(np.argmax(kap[:, d]))
            idx[d] = k
            if not kap[k, d] > 0:
                lam_c[d] = lams[0]
                continue
            found[d] = True
            lo, hi = math.log(lams[max(k - 1, 0)]), math.log(lams[min(k + 1, nl - 1)])
            if hi - lo < 1e-12:
                lam_c[d] = lams[k]
                continue

            def neg(u: float, d: int = d) -> float:
                return -float(self.curvature(np.array([math.exp(u)]))[0, d])
            res = minimize_scalar(neg, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
            lam_c[d] = math.exp(float(res.x)) if -float(res.fun) >= kap[k, d] else lams[k]
        return lam_c, idx, found, kap

    def solve(self, lam: ArrayLike) -> np.ndarray:
        """x (n, r) at lam (scalar or one per right-hand side; 0 gives the least-squares solution)."""
        lv = np.broadcast_to(np.asarray(lam, float), (self.r,))
        s = self.s[:, None]
        y = self.Vt.T @ (s / (s**2 + lv[None, :] ** 2) * self.beta)
        x = y if self.LA is None else self.LA @ y
        return np.asarray(x + self.X0)

    def solutions(self, lams: ArrayLike) -> np.ndarray:
        """x on the scan, (n_lams, r, n)."""
        lam = np.asarray(lams, float)
        s = self.s[None, :, None]
        coef = s / (s**2 + lam[:, None, None] ** 2) * self.beta[None]       # (n_lams, p, r)
        y = np.einsum("pj,lpd->ldj", self.Vt, coef)
        x = y if self.LA is None else np.einsum("nj,ldj->ldn", self.LA, y)
        return np.asarray(x + self.X0.T[None])

    def resolution(self, lam: float) -> np.ndarray:
        """Res_lam = (R^T R + lam^2 L^T L)^{-1} R^T R (n, n)."""
        f = self.s**2 / (self.s**2 + float(lam) ** 2)
        if self.LA is None:
            return np.asarray((self.Vt.T * f) @ self.Vt)
        assert self.Lf is not None
        res = self.LA @ ((self.Vt.T * f) @ (self.Vt @ self.Lf))
        return np.asarray(res if self.P0 is None else res + self.P0)


def l_curve(A: ArrayLike, b: ArrayLike, lams: Optional[ArrayLike] = None, L: Any = None, *,
            n_lams: int = 100) -> dict[str, Any]:
    """The L-curve of min ||A x - b||^2 + lam^2 ||L x||^2 and its corner of maximum curvature.

    ``lams`` defaults to ``n_lams`` values log-spaced over [max(s_min, 16 eps s_max), s_max] of the standard-form matrix
    (Hansen's Regularization Tools); ``L`` as in :func:`tikhonov`.  Returns ``"lams"``, ``"residual_norm"``
    ||A x - b||, ``"solution_norm"`` ||L x||, ``"curvature"`` (see the module docstring), ``"lam_corner"`` (refined
    between the neighbours of the discrete maximum), ``"index"`` (the discrete maximum), ``"corner_found"`` (False:
    no positive curvature, the smallest lam is returned), ``"solution"`` at the corner and ``"solutions"`` on the
    scan ((n_lams, n))."""
    A = np.asarray(A, float)
    bb = np.asarray(b, float).reshape(-1)
    n = A.shape[1]
    Rext = np.linalg.qr(np.column_stack([A, bb]), mode="r")
    sf = _StandardForm(Rext[:, :n], Rext[:, n:], _operator(L, n))
    grid = sf.default_lams(n_lams) if lams is None else np.sort(np.asarray(lams, float))
    eta, rho, _ = sf.norms(grid)
    lam_c, idx, found, kap = sf.corner(grid)
    return {"lams": grid, "residual_norm": np.sqrt(rho[:, 0]), "solution_norm": np.sqrt(eta[:, 0]),
            "curvature": kap[:, 0], "lam_corner": float(lam_c[0]), "index": int(idx[0]), "corner_found": bool(found[0]),
            "solution": sf.solve(lam_c[0])[:, 0], "solutions": sf.solutions(grid)[:, 0, :],
            "singular_values": sf.s.copy()}


# --------------------------------------------------------------------------------------- the stochastic inversion
def _nuisance_matrix(N: int, nuisance: Any, intercept: bool) -> Optional[np.ndarray]:
    cols = []
    if intercept:
        cols.append(np.ones((N, 1)))
    if nuisance is not None:
        z = np.asarray(nuisance, float)
        if z.ndim > 2 or z.shape[0] != N:
            raise ValueError("nuisance must be (n_shots,) or (n_shots, q)")
        cols.append(z.reshape(N, -1))
    return np.hstack(cols) if cols else None


def _reduce(S: np.ndarray, Y: np.ndarray, K: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    """(R, B) with ||R x - B[:, d]||^2 = sum_ik (Y_ikd - sum_j K_kj S_ij x_j)^2 for every x and d.

    ``"qr"``: the triangular factor of the stacked design [M | Y] (rows (i, k), M_(ik)j = K_kj S_ij), accumulated over
    blocks of shots (relative round-off ~ cond(M) eps).  ``"gram"``: a square root of the Gram matrix
    [[G, C], [C^T, Y^T Y]] with G = (K^T K) o (S^T S) (Hadamard product) and C_jd = sum_k K_kj (S^T Y_d)_jk, built in
    N n^2 operations (relative round-off ~ cond(M)^2 eps)."""
    N, n = S.shape
    m, r = K.shape[0], Y.shape[2]
    if method == "qr":
        bs = max(1, int(4_000_000 // max(1, m * (n + r))))
        Rext = np.zeros((0, n + r))
        for i0 in range(0, N, bs):
            Sb = S[i0:i0 + bs]
            blk = np.hstack([(Sb[:, None, :] * K[None, :, :]).reshape(-1, n), Y[i0:i0 + bs].reshape(-1, r)])
            Rext = np.linalg.qr(np.vstack([Rext, blk]), mode="r")
        return Rext[:, :n], Rext[:, n:]
    if method == "gram":
        G = (K.T @ K) * (S.T @ S)
        SY = (S.T @ Y.reshape(N, m * r)).reshape(n, m, r)
        C = np.einsum("kj,jkd->jd", K, SY)
        YY = np.einsum("ikd,ike->de", Y, Y)
        Gext = np.block([[G, C], [C.T, YY]])
        vals, vecs = np.linalg.eigh(0.5 * (Gext + Gext.T))
        Rext = np.sqrt(np.clip(vals, 0.0, None))[:, None] * vecs.T
        return Rext[:, :n], Rext[:, n:]
    raise ValueError("method must be 'qr' or 'gram'")


def _project(Z: Optional[np.ndarray], X: np.ndarray) -> np.ndarray:
    """X with the columns of Z projected out along the shot axis (the residual of the regression on Z)."""
    if Z is None:
        return X
    flat = X.reshape(X.shape[0], -1)
    coef = np.linalg.lstsq(Z, flat, rcond=None)[0]
    return np.asarray((flat - Z @ coef).reshape(X.shape))


def _weighted_system(S: np.ndarray, Y: np.ndarray, K: np.ndarray, Z: Optional[np.ndarray],
                     c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal matrix G (n, n) and right-hand sides C (n, r) of the shots with multiplicities c, the nuisance variables
    projected out with the same multiplicities (partial Gram matrices)."""
    N, n = S.shape
    m, r = K.shape[0], Y.shape[2]
    Yf = Y.reshape(N, m * r)
    Sw = S * c[:, None]
    SS = Sw.T @ S
    SY = Sw.T @ Yf
    if Z is not None:
        Zw = Z * c[:, None]
        ZZ = Zw.T @ Z
        SZ = Sw.T @ Z
        ZY = Zw.T @ Yf
        sol = np.linalg.lstsq(ZZ, np.hstack([SZ.T, ZY]), rcond=None)[0]
        SS = SS - SZ @ sol[:, :n]
        SY = SY - SZ @ sol[:, n:]
    G = (K.T @ K) * SS
    C = np.einsum("kj,jkd->jd", K, SY.reshape(n, m, r))
    return G, C


def _stochastic(S: np.ndarray, Y: np.ndarray, K: np.ndarray, *, lam: Optional[float], lams: Optional[ArrayLike], L: Any,
                prior: Any, nuisance: Any, intercept: bool, n_boot: int, rng: Any, method: str,
                n_lams: int = 100) -> dict[str, Any]:
    """The shared machinery of :func:`ghost_absorption` and :func:`stochastic_transfer`: S (N, n), Y (N, m, r),
    K (m, n)."""
    N, n = S.shape
    m, r = K.shape[0], Y.shape[2]
    if Y.shape[:2] != (N, m):
        raise ValueError("the measured signals need one row per shot and one column per channel of the response")
    Z = _nuisance_matrix(N, nuisance, intercept)
    pred = S @ K.T                                                      # (N, m): the signal of a unit flat response
    if prior is None:
        P = np.zeros((n, r))
    elif isinstance(prior, str):
        if prior != "flat":
            raise ValueError("prior: None, 'flat', a number or an array over the incident grid")
        P = np.ones((n, 1)) * (Y.sum(axis=(0, 1)) / pred.sum())[None, :]
    else:
        col = np.asarray(prior, float).reshape(-1, 1) if np.ndim(prior) else np.full((n, 1), float(prior))
        P = np.broadcast_to(col, (n, r)).copy()
    Ys = Y - np.einsum("ij,kj,jd->ikd", S, K, P)                        # the data the prior does not explain
    Rr, B = _reduce(_project(Z, S), _project(Z, Ys), K, method)
    Lm = _operator(L, n)
    sf = _StandardForm(Rr, B, Lm)
    lc: Optional[dict[str, Any]] = None
    if lam is None:
        grid = sf.default_lams(n_lams) if lams is None else np.sort(np.asarray(lams, float))
        lam_v, idx, found, kap = sf.corner(grid)
        eta, rho, _ = sf.norms(grid)
        lc = {"lams": grid, "residual_norm": np.sqrt(rho), "solution_norm": np.sqrt(eta), "curvature": kap,
              "lam_corner": lam_v.copy(), "index": idx, "corner_found": found,
              "solutions": sf.solutions(grid) + P.T[None]}
    else:
        if float(lam) < 0:
            raise ValueError("lam must be non-negative")
        lam_v = np.full(r, float(lam))
    dX = sf.solve(lam_v)                                                 # (n, r), the departure from the prior
    X = dX + P
    resid = np.sqrt(np.sum((Rr @ dX - B) ** 2, axis=0) / (N * m))        # ||A x - y|| per bucket value (reduced system)
    resolution = np.stack([sf.resolution(lv) for lv in lam_v])
    err = None
    boot = None
    if int(n_boot) > 0:
        g = _rng(rng)
        H = np.eye(n) if Lm is None else Lm.T @ Lm
        boot = np.zeros((int(n_boot), r, n))
        for bi in range(int(n_boot)):
            cnt = np.bincount(g.integers(0, N, size=N), minlength=N).astype(float)
            G, C = _weighted_system(S, Ys, K, Z, cnt)
            for d in range(r):
                Mx = G + lam_v[d] ** 2 * H
                try:
                    xb = np.linalg.solve(Mx, C[:, d])
                except np.linalg.LinAlgError:
                    xb = np.linalg.lstsq(Mx, C[:, d], rcond=None)[0]
                boot[bi, d] = xb + P[:, d]
        err = boot.std(axis=0, ddof=1)                                   # (r, n)
    return {"response": X.T, "error": err, "lam": lam_v, "l_curve": lc, "resolution": resolution, "residual_rms": resid,
            "rank": int(sf.s.size), "condition": float(sf.s[0] / sf.s[-1]), "singular_values": sf.s.copy(),
            "prior": P.T, "n_shots": N, "boot": boot}


def _finish(out: dict[str, Any], single: bool, kind: str) -> dict[str, Any]:
    """Squeeze the right-hand-side axis of a single measurement and add the absorbance of a transmission."""
    if kind == "transmission":
        T = out["response"]
        with np.errstate(divide="ignore", invalid="ignore"):
            out["absorbance"] = np.where(T > 0, -np.log(np.where(T > 0, T, 1.0)), np.nan)
            out["absorbance_error"] = None if out["error"] is None else out["error"] / np.abs(T)
    if single:
        for k in ("response", "error", "absorbance", "absorbance_error", "prior", "resolution"):
            if out.get(k) is not None:
                out[k] = out[k][0]
        out["lam"] = float(out["lam"][0])
        out["residual_rms"] = float(out["residual_rms"][0])
        if out["boot"] is not None:
            out["boot"] = out["boot"][:, 0]
        lc = out["l_curve"]
        if lc is not None:
            for k in ("residual_norm", "solution_norm", "curvature"):
                lc[k] = lc[k][:, 0]
            lc["lam_corner"] = float(lc["lam_corner"][0])
            lc["index"] = int(lc["index"][0])
            lc["corner_found"] = bool(lc["corner_found"][0])
            lc["solutions"] = lc["solutions"][:, 0]
    return out


def ghost_absorption(incident: ArrayLike, bucket: ArrayLike, *, omega: Optional[ArrayLike] = None,
                     lam: Optional[float] = None, lams: Optional[ArrayLike] = None, L: Any = None, prior: Any = "auto",
                     nuisance: Any = None, intercept: bool = False, kind: str = "transmission", n_boot: int = 100,
                     rng: Any = None, method: str = "qr") -> dict[str, Any]:
    """The response r(omega) from per-shot incident spectra and one scalar per shot (ghost spectroscopy).

    Model y_i = sum_j S_ij w_j r_j (+ nuisance terms), ``incident`` S (N, n) on the grid ``omega`` (trapezoid weights w; without ``omega`` w = 1 and r is per channel), ``bucket`` y (N,) or (N, r) for r buckets with the same shots (for
    instance several delays).  ``kind="transmission"``: the bucket is the transmitted energy, r the transmission T and
    the absorbance -ln T is returned; ``"yield"``: r is proportional to the absorption cross-section.  ``lam`` fixes
    the regularization (0: least squares), otherwise the L-curve corner over ``lams`` is taken; ``L`` as in
    :func:`tikhonov`; ``prior``: ``"auto"`` (``"flat"`` for a transmission, zero for a yield), ``"flat"`` (the flat
    response that reproduces the summed bucket), None, a number or an array; ``nuisance`` (N,) or (N, q) per-shot
    variables with free coefficients (the pulse energy of Driver et al. 2020) and ``intercept`` (a constant pedestal)
    are projected out (partial covariance); ``n_boot`` bootstrap replicas over shots (seeded by ``rng``); ``method`` the
    reduction (``"qr"`` or ``"gram"``, see the module docstring).

    Returns ``"response"``, ``"error"`` (the bootstrap standard deviation at the chosen lam: the statistical error,
    without the regularization bias x_p + Res_lam (r - x_p) - r), ``"lam"``, ``"l_curve"`` (the scan, the norms
    ||A x - y|| and ||L (x - x_p)||, the curvature, the corner and the solutions on the scan; None for a given lam),
    ``"resolution"`` (Res_lam), ``"residual_rms"`` (per bucket value), ``"rank"`` and ``"condition"`` of the
    standard-form design, ``"singular_values"``, ``"prior"``, ``"boot"`` (the replicas) and, for a transmission,
    ``"absorbance"`` and ``"absorbance_error"`` (first-order propagation, error / T)."""
    S = np.asarray(incident, float)
    y = np.asarray(bucket, float)
    if S.ndim != 2 or y.shape[0] != S.shape[0]:
        raise ValueError("incident must be (n_shots, n_channels) and bucket (n_shots,) or (n_shots, n_buckets)")
    single = y.ndim == 1
    Y = y.reshape(S.shape[0], 1, -1)
    w = np.ones(S.shape[1]) if omega is None else _quadrature_weights(omega)
    if w.size != S.shape[1]:
        raise ValueError("omega must match the incident channels")
    if kind not in ("transmission", "yield"):
        raise ValueError("kind must be 'transmission' or 'yield'")
    pr = ("flat" if kind == "transmission" else None) if isinstance(prior, str) and prior == "auto" else prior
    out = _stochastic(S, Y, w[None, :], lam=lam, lams=lams, L=L, prior=pr, nuisance=nuisance, intercept=intercept,
                      n_boot=n_boot, rng=rng, method=method)
    out["weights"] = w
    return _finish(out, single, kind)


def response_matrix(omega: ArrayLike, centers: ArrayLike, fwhm: float, *, shape: str = "gaussian") -> np.ndarray:
    """The response K (m, n) of a spectrometer of resolution ``fwhm`` with channels at ``centers``, on the incident grid
    ``omega``: K_kj = g(omega_j - c_k) w_j with g a unit-area Gaussian of that FWHM (``shape="gaussian"``) or a box of
    that width (``"box"``) and w the trapezoid weights, so that sum_j K_kj f_j = int g(omega - c_k) f(omega) d omega."""
    w = np.asarray(omega, float)
    c = np.asarray(centers, float)
    q = _quadrature_weights(w)
    d = w[None, :] - c[:, None]
    if shape == "gaussian":
        sig = float(fwhm) / (2.0 * math.sqrt(2.0 * _LN2))
        g = np.exp(-0.5 * (d / sig) ** 2) / (sig * math.sqrt(2.0 * np.pi))
    elif shape == "box":
        g = (np.abs(d) <= 0.5 * float(fwhm)).astype(float) / float(fwhm)
    else:
        raise ValueError("shape must be 'gaussian' or 'box'")
    return np.asarray(g * q[None, :])


def stochastic_transfer(incident: ArrayLike, transmitted: ArrayLike, response: ArrayLike, *,
                        lam: Optional[float] = None, lams: Optional[ArrayLike] = None, L: Any = None,
                        prior: Any = "auto", nuisance: Any = None, intercept: bool = False, kind: str = "transmission",
                        n_boot: int = 100, rng: Any = None, method: str = "gram") -> dict[str, Any]:
    """The response at the resolution of the incident spectrometer from shot-resolved incident spectra and transmitted
    spectra measured at lower resolution (a response-matrix model).

    Model Y_ik = sum_j K_kj S_ij r_j (+ nuisance terms with free coefficients per channel): ``incident`` S (N, n),
    ``transmitted`` Y (N, m), ``response`` K (m, n) (:func:`response_matrix` builds a Gaussian or box instrument on the
    incident grid).  All channels and shots form one system, solved with the machinery of :func:`ghost_absorption`
    (same keywords; ``method="gram"`` by default: N n^2 operations, relative round-off cond^2 eps; ``"qr"`` stacks the
    N m rows, round-off cond eps).  Returns the keys of :func:`ghost_absorption` plus ``"low_resolution"``, the
    directly measured transmission at the second spectrometer's resolution, sum_i Y_ik / sum_ij K_kj S_ij, and
    ``"predicted_low"``, the same ratio for the reconstructed response, sum_ij K_kj S_ij r_j / sum_ij K_kj S_ij."""
    S = np.asarray(incident, float)
    Yt = np.asarray(transmitted, float)
    K = np.asarray(response, float)
    if S.ndim != 2 or Yt.ndim != 2 or K.shape != (Yt.shape[1], S.shape[1]) or Yt.shape[0] != S.shape[0]:
        raise ValueError("incident (N, n), transmitted (N, m) and response (m, n) do not match")
    if kind not in ("transmission", "yield"):
        raise ValueError("kind must be 'transmission' or 'yield'")
    pr = ("flat" if kind == "transmission" else None) if isinstance(prior, str) and prior == "auto" else prior
    out = _stochastic(S, Yt[:, :, None], K, lam=lam, lams=lams, L=L, prior=pr, nuisance=nuisance, intercept=intercept,
                      n_boot=n_boot, rng=rng, method=method)
    out = _finish(out, True, kind)
    den = (S @ K.T).sum(axis=0)
    out["low_resolution"] = Yt.sum(axis=0) / den
    out["predicted_low"] = (S @ (K * out["response"][None, :]).T).sum(axis=0) / den
    return out


# --------------------------------------------------------------------------------------------------- SASE shots
def _sase_correlation(omega: np.ndarray, duration: Optional[float]) -> np.ndarray:
    if duration is None or not np.isfinite(float(duration)):
        return np.eye(omega.size)
    d = omega[:, None] - omega[None, :]
    return np.asarray(np.exp(-(d * float(duration)) ** 2 / (16.0 * _LN2)))


def _mean_spectrum(omega: np.ndarray, mean_spectrum: Union[ArrayLike, Callable[[np.ndarray], Any]]) -> np.ndarray:
    S = np.asarray(mean_spectrum(omega) if callable(mean_spectrum) else mean_spectrum, float)
    if S.shape != omega.shape or np.any(S < 0):
        raise ValueError("mean_spectrum must be non-negative on the grid")
    return S


def synthetic_sase(n_shots: int, omega: ArrayLike, mean_spectrum: Union[ArrayLike, Callable[[np.ndarray], Any]],
                   duration: Optional[float], rng: Any = None, *, return_field: bool = False) -> Any:
    """Spiky shot spectra of chaotic (SASE-like) light with thermal statistics, (n_shots, n_omega).

    The spectral field is E(omega) = sqrt(Sbar(omega)) xi(omega), xi a circular complex Gaussian process with
    <xi(omega) xi*(omega')> = exp(-(omega - omega')^2 T^2 / (16 ln 2)): white noise under a Gaussian intensity
    envelope of FWHM T = ``duration`` (a.u. of time for omega in a.u.), filtered by the mean spectrum
    ``mean_spectrum`` (an array on ``omega`` or a function of it).  <|E|^2> = Sbar exactly, every |E(omega)|^2 is
    exponentially distributed and the spikes have the width of the intensity correlation
    exp(-(omega - omega')^2 T^2 / (8 ln 2)) (FWHM 4 sqrt(2) ln 2 / T).  ``duration=None`` gives independent
    channels.  The draw uses the eigenvectors of the correlation matrix above 1e-13 of its largest eigenvalue, seeded
    by ``rng`` (a Generator, a seed, or None for seed 0).  With ``return_field`` returns (spectra, complex fields).
    The mean spectrum fixes the coherence time (:func:`sase_modes`), so the second parameter of the spikes is the
    pulse duration, not the coherence time."""
    w = np.asarray(omega, float)
    S = _mean_spectrum(w, mean_spectrum)
    C = _sase_correlation(w, duration)
    vals, vecs = np.linalg.eigh(C)
    keep = vals > 1e-13 * vals.max()
    root = vecs[:, keep] * np.sqrt(vals[keep])[None, :]
    g = _rng(rng)
    N, k = int(n_shots), int(keep.sum())
    z = (g.standard_normal((N, k)) + 1j * g.standard_normal((N, k))) / math.sqrt(2.0)
    E = (z @ root.T) * np.sqrt(S)[None, :]
    I = np.abs(E) ** 2
    return (I, E) if return_field else I


def sase_modes(omega: ArrayLike, mean_spectrum: Union[ArrayLike, Callable[[np.ndarray], Any]],
               duration: Optional[float]) -> dict[str, float]:
    """Statistics of the shots of :func:`synthetic_sase`: the coherence time tau_c = 2 pi int Sbar^2 / (int Sbar)^2
    (Saldin et al. 2010, Eq. 9), the number of modes M = <W>^2 / Var(W) of the shot energy W = sum_j I_j w_j (trapezoid
    weights; Var(W) = sum_jk w_j w_k Sbar_j Sbar_k |c_jk|^2), the FWHM of the spectral spikes 4 sqrt(2) ln 2 / T and the
    ratio T / tau_c."""
    w = np.asarray(omega, float)
    S = _mean_spectrum(w, mean_spectrum)
    q = _quadrature_weights(w)
    C = _sase_correlation(w, duration)
    a = S * q
    tau_c = 2.0 * np.pi * float(np.sum(S**2 * q)) / float(np.sum(a)) ** 2
    M = float(np.sum(a)) ** 2 / float(a @ (C**2) @ a)
    T = float("inf") if duration is None else float(duration)
    return {"coherence_time": tau_c, "modes": M, "spike_width": 4.0 * math.sqrt(2.0) * _LN2 / T,
            "duration_over_tau_c": T / tau_c}


# -------------------------------------------------------------------------------------- ghost transient absorption
def ata_ghost(kernel: dict[str, Any], tooth_amplitudes: np.ndarray, window: tuple[float, float], *,
              density_length: float = 0.02, delay_indices: Sequence[int] = (0,), noise: float = 0.0,
              lam: Optional[float] = None, lams: Optional[ArrayLike] = None, L: Any = None, prior: Any = "flat",
              n_boot: int = 0, rng: Any = None, lit: float = 0.01) -> dict[str, Any]:
    """Ghost transient absorption: the transmission of the dressed atom in ``window`` from the incident spectra of the
    shots and the transmitted energy in the window (one number per shot and delay), against the directly resolved
    transmission of the same shots.

    ``kernel`` from :func:`~ultrafastq.atto_interferometry.transient_absorption.dressed_kernel` (or
    :func:`~ultrafastq.atto_interferometry.fano.dressed_kernel_fano`), ``tooth_amplitudes`` (n_shots, n_teeth) as for
    :func:`~ultrafastq.atto_interferometry.transient_absorption.ata_shots`, ``window`` (lo, hi) in a.u. on the kernel's
    frequency grid, ``density_length`` NL (atoms per a.u.^2), ``delay_indices`` the delays.  The bucket of shot i at
    delay d is y_id = sum_j I_idj w_j over the window (trapezoid weights), plus Gaussian noise of standard deviation
    ``noise`` times its mean (seeded by ``rng``).  The reconstruction is :func:`ghost_absorption` with ``prior``
    (default the flat transmission), every delay with its own L-curve.

    Returns ``"omega"``, ``"delays"``, ``"incident"`` (N, n_w), ``"bucket"`` (N, n_d), ``"transmission"``, ``"error"``,
    ``"lam"``, ``"absorbance"`` (n_d, n_w) from the buckets; ``"direct"`` <I>/<|E_in|^2> and ``"direct_absorbance"``
    from the resolved spectra; ``"direct_blurred"`` = x_p + Res_lam (T_direct - x_p), what the inversion returns for
    buckets of the local response T_direct; ``"nonlocal_bucket"`` dy (N, n_d), the bucket of the part of I that
    T_direct does not explain, with T_ghost - direct_blurred = X_lam dy exactly, and ``"nonlocality"`` ||dI|| / ||I||
    per delay; ``"lit"``, the channels whose mean incident density exceeds ``lit`` times its maximum (T_direct is
    undefined where no light falls), and ``"deviation"`` ||T_ghost - direct_blurred|| / ||direct_blurred|| over them;
    ``"rank"`` of the design in the inversion (2 M - 1 for M sub-teeth of one Gaussian shape); and the full result of
    :func:`ghost_absorption` under ``"ghost"``."""
    from ..atto_interferometry.transient_absorption import ata_shots

    om = np.asarray(kernel["omega"], float)
    lo, hi = float(min(window)), float(max(window))
    sel = (om >= lo) & (om <= hi)
    if sel.sum() < 2:
        raise ValueError("the window holds fewer than two points of the kernel's grid")
    sh = ata_shots(kernel, tooth_amplitudes, density_length=density_length, delay_indices=delay_indices)
    S = np.abs(sh["E_in"][:, sel]) ** 2                                  # (N, n_w)
    Iw = np.asarray(sh["I"][:, :, sel], float)                           # (N, n_d, n_w)
    w = _quadrature_weights(om[sel])
    y = Iw @ w                                                           # (N, n_d)
    g = _rng(rng)
    if float(noise) > 0:
        y = y + float(noise) * y.mean(axis=0)[None, :] * g.standard_normal(y.shape)
    gh = ghost_absorption(S, y, omega=om[sel], lam=lam, lams=lams, L=L, prior=prior, kind="transmission", n_boot=n_boot,
                          rng=g)
    T = gh["response"]                                                   # (n_d, n_w)
    Sm = S.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = np.where(Sm > 0, Iw.mean(axis=0) / np.where(Sm > 0, Sm, 1.0), 0.0)
    P = gh["prior"]
    blurred = P + np.einsum("dij,dj->di", gh["resolution"], direct - P)
    dI = Iw - direct[None, :, :] * S[:, None, :]
    nonloc = np.sqrt(np.sum(dI**2, axis=(0, 2)) / np.sum(Iw**2, axis=(0, 2)))
    on = Sm >= float(lit) * Sm.max()
    dev = np.linalg.norm((T - blurred)[:, on], axis=1) / np.linalg.norm(blurred[:, on], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dab = np.where(direct > 0, -np.log(np.where(direct > 0, direct, 1.0)), np.nan)
    return {"omega": om[sel], "delays": sh["delays"], "incident": S, "bucket": y, "transmission": T,
            "error": gh["error"], "lam": gh["lam"], "absorbance": gh["absorbance"], "direct": direct,
            "direct_absorbance": dab, "direct_blurred": blurred, "nonlocal_bucket": dI @ w, "nonlocality": nonloc,
            "lit": on, "deviation": dev, "rank": gh["rank"], "ghost": gh}


# ----------------------------------------------------------------------------------- non-negative and sparse (ADMM)
def admm_nonnegative(A: ArrayLike, b: ArrayLike, *, mu: float = 0.0, lam: float = 0.0, L: Any = None, rho: Optional[float] = None,
                     x0: Optional[ArrayLike] = None, max_iter: int = 20000, abs_tol: float = 1e-10, rel_tol: float = 1e-9) -> dict[str, Any]:
    """min ||A x - b||^2/2 + mu ||x||_1 + (lam^2/2)||L x||^2 subject to x >= 0 by ADMM (module docstring).  ``rho`` the
    augmented-Lagrangian parameter (default: the geometric mean of the extreme eigenvalues of the normal matrix, then
    balanced); ``L`` as in :func:`tikhonov`.  Returns x (the
    non-negative iterate z), the iterations, the residuals and whether they converged."""
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    n = A.shape[1]
    G = A.T @ A
    Lm = _operator(L, n)
    if lam:
        Lm = np.eye(n) if Lm is None else Lm
        G = G + float(lam) ** 2 * (Lm.T @ Lm)
    ev = np.linalg.eigvalsh(G)
    r = float(math.sqrt(max(ev[-1], 1e-300) * max(ev[0], 1e-12 * ev[-1]))) if rho is None else float(rho)
    from scipy.linalg import cho_factor, cho_solve
    cf = cho_factor(G + r * np.eye(n))
    Atb = A.T @ b
    z = np.zeros(n) if x0 is None else np.maximum(np.asarray(x0, float), 0.0)
    u = np.zeros(n)
    it, conv = 0, False
    rp = rd = np.inf
    for it in range(1, int(max_iter) + 1):
        x = cho_solve(cf, Atb + r * (z - u))
        z_old = z
        z = np.maximum(0.0, x + u - float(mu) / r)
        u = u + x - z
        rp = float(np.linalg.norm(x - z))
        rd = float(r * np.linalg.norm(z - z_old))
        eps_p = math.sqrt(n) * abs_tol + rel_tol * max(float(np.linalg.norm(x)), float(np.linalg.norm(z)))
        eps_d = math.sqrt(n) * abs_tol + rel_tol * r * float(np.linalg.norm(u))
        if rp < eps_p and rd < eps_d:
            conv = True
            break
        if rho is None and it % 10 == 0 and (rp > 10 * rd or rd > 10 * rp):      # residual balancing (Boyd 3.4.1)
            f = 2.0 if rp > 10 * rd else 0.5
            r *= f
            u /= f
            cf = cho_factor(G + r * np.eye(n))
    return {"x": z, "iterations": it, "primal_residual": rp, "dual_residual": rd, "converged": conv, "rho": r,
            "residual_norm": float(np.linalg.norm(A @ z - b))}


def discrepancy_lambda(A: ArrayLike, b: ArrayLike, sigma: float, *, tau: float = 1.0, lam: float = 0.0, L: Any = None,
                       mus: Optional[ArrayLike] = None, **kw: Any) -> dict[str, Any]:
    """The sparsity weight mu of :func:`admm_nonnegative` by the discrepancy principle: the largest mu on the scan
    ``mus`` (default 48 values, log-spaced from 1e-6 to 1 times max |A^T b|) with ||A x_mu - b|| <= tau sqrt(m) sigma
    (the noise level known).  Returns mu, the solution and the scan."""
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    m = A.shape[0]
    top = float(np.max(np.abs(A.T @ b)))
    grid = np.logspace(-6, 0, 48) * top if mus is None else np.asarray(mus, float)
    target = float(tau) * math.sqrt(m) * float(sigma)
    best = None
    scan = []
    x0 = None
    for mu in sorted(grid):
        sol = admm_nonnegative(A, b, mu=float(mu), lam=lam, L=L, x0=x0, **kw)
        x0 = sol["x"]
        scan.append((float(mu), sol["residual_norm"]))
        if sol["residual_norm"] <= target:
            best = (float(mu), sol)
    if best is None:
        mu0 = float(min(grid))
        best = (mu0, admm_nonnegative(A, b, mu=mu0, lam=lam, L=L, **kw))
    return {"mu": best[0], "solution": best[1], "scan": scan, "target": target}
