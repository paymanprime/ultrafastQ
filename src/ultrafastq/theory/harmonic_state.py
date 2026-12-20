# SPDX-License-Identifier: MIT
"""The harmonic quantum state as a mixture of Gaussians from local linearization.

To first order in the electron-harmonic coupling, every coherent component |alpha> of the driver produces the coherent
harmonic state |G(alpha)>, where G(alpha) are the complex harmonic amplitudes of the electron model driven by the
classical field of alpha.  The harmonic state is therefore rho_h = int P(alpha) |G(alpha)><G(alpha)| d^2 alpha, and its
Wigner function a mixture of vacuum-width Gaussians centred at (x_q, p_q) = (sqrt(2) Re G_q, sqrt(2) Im G_q) (quadratures
with vacuum variance 1/2, the library's convention).

Decompositions of the driver:

* ``"P"`` (coherent, thermal, twin-beam arms): samples from P; each component is the coherent state |G(alpha_s)> (exact at
  first order in the coupling).
* ``"W"`` or ``"Q"`` (any Gaussian driver, squeezed vacuum included): samples from W or Q, which carry the driver's
  vacuum noise.  The conversion to normal order, P = W * G_{-1/2} (or Q * G_{-1}), is applied locally: around each
  sample, G is linearized, G(alpha_s + d) = G(alpha_s) + J d + L d^* (``theory.expansion.local_jacobians``), and the
  driver's vacuum cell (real covariance 1/4 I for W, 1/2 I for Q) is subtracted after mapping it with

      A = [[Re(J + L), -Im(J - L)], [Im(J + L), Re(J - L)]],   component covariance = 1/2 I - 2 A Sigma_vac A^T.

  This is the first term of the Moyal series of ``theory.expansion`` applied to the harmonic Wigner function; it is exact
  when G is linear over a vacuum cell (a beam splitter: for G = c alpha the total covariance is |c|^2 Sigma_driver +
  (1 - |c|^2) I/2 for any Gaussian driver).  ``local_correction=False`` gives the plain truncated-Wigner mixture (the
  driver's vacuum noise kept, an error of order |dG/d alpha|^2).  Components whose covariance has a negative
  eigenvalue are counted in ``meta["unphysical_components"]`` (the linearization has failed there; a positive
  covariance below the vacuum's in every direction is not counted).

An explicit ``local_cov`` (with ``points``) replaces the vacuum-cell term by 2 A local_cov A^T added to the vacuum: for
one component at the mean of a bright driver with local_cov equal to the driver's Wigner covariance this is the
linearized expansion of ``qhhg.fluctuation_operator`` (an internal consistency check).

Entanglement between two orders is reported by the covariance PPT criterion (the smallest symplectic eigenvalue of the
partially transposed two-mode covariance below 1/2 certifies entanglement for any state) and by the logarithmic
negativity of the Gaussian state with the same covariance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .expansion import DerivativeSpec, _points, _state_scale, local_jacobians

__all__ = ["HarmonicMixture", "harmonic_mixture"]


def _interleave(block: np.ndarray, nq: int) -> np.ndarray:
    """Reorder (x_1..x_n, p_1..p_n) to (x_1, p_1, x_2, p_2, ...) along every axis."""
    order = np.ravel(np.column_stack([np.arange(nq), nq + np.arange(nq)]))
    if block.ndim == 1:
        return block[order]
    return block[np.ix_(order, order)]


@dataclass
class HarmonicMixture:
    """Weighted Gaussian components over n_q harmonic modes, in interleaved quadratures (x_1, p_1, x_2, p_2, ...),
    vacuum variance 1/2."""
    orders: tuple
    weights: np.ndarray
    means: np.ndarray                    # (n, 2 n_q) real
    covs: np.ndarray                     # (n, 2 n_q, 2 n_q)
    meta: dict = field(default_factory=dict)

    @property
    def n_modes(self) -> int:
        return self.means.shape[1] // 2

    def mean(self) -> np.ndarray:
        return np.tensordot(self.weights, self.means, axes=1)

    def total_covariance(self) -> np.ndarray:
        """Law of total covariance: sum_s w_s (cov_s + m_s m_s^T) - m m^T."""
        m = self.mean()
        second = np.tensordot(self.weights, self.covs, axes=1) + np.einsum("s,si,sj->ij", self.weights, self.means, self.means)
        return second - np.outer(m, m)

    def photon_numbers(self) -> np.ndarray:
        """<a_q^dag a_q> = (<x^2> + <p^2> - 1)/2 per mode."""
        C, m = self.total_covariance(), self.mean()
        return np.array([0.5 * (C[2 * q, 2 * q] + C[2 * q + 1, 2 * q + 1] + m[2 * q] ** 2 + m[2 * q + 1] ** 2 - 1.0)
                         for q in range(self.n_modes)])

    def two_mode_covariance(self, i: int, j: int) -> np.ndarray:
        idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        return self.total_covariance()[np.ix_(idx, idx)]

    def entanglement(self, i: int, j: int) -> dict:
        """Covariance PPT criterion (valid for any state: nu_min < 1/2 certifies entanglement) and the logarithmic
        negativity of the Gaussian state with the same covariance, E_N = max(0, -ln 2 nu_min) (natural logarithm: nats;
        ``hybrid.operations.entanglement`` uses base 2, bits), from Simon's closed form
        for two modes: with sigma = [[A, C], [C^T, B]], Delta~ = det A + det B - 2 det C and
        nu_min^2 = (Delta~ - sqrt(Delta~^2 - 4 det sigma)) / 2."""
        S = self.two_mode_covariance(i, j)
        A, B, C = S[:2, :2], S[2:, 2:], S[:2, 2:]
        dt = np.linalg.det(A) + np.linalg.det(B) - 2.0 * np.linalg.det(C)
        disc = max(dt * dt - 4.0 * np.linalg.det(S), 0.0)
        nu = float(np.sqrt(max((dt - np.sqrt(disc)) / 2.0, 0.0)))
        return {"orders": (self.orders[i], self.orders[j]), "ppt_symplectic_eigenvalue": nu,
                "entangled_by_covariance": bool(nu < 0.5), "log_negativity_gaussian_reference": float(max(0.0, -np.log(2.0 * nu)))}

    def squeezing_db(self, i: int) -> float:
        """10 log10(lambda_min / (1/2)) of mode i's quadrature covariance (negative: squeezed below vacuum)."""
        C = self.total_covariance()[2 * i:2 * i + 2, 2 * i:2 * i + 2]
        return float(10 * np.log10(np.linalg.eigvalsh(C).min() / 0.5))

    def to_lcog(self):
        """The mixture as a ``nongaussian.MultimodeLCoG`` (weights, interleaved means, covariances)."""
        from ..nongaussian.multimode_lcog import MultimodeLCoG, _MComponent
        comps = [_MComponent(complex(w), np.asarray(mu, complex), np.asarray(S, float)) for w, mu, S in zip(self.weights, self.means, self.covs)]
        return MultimodeLCoG(comps, self.n_modes)


def harmonic_mixture(G: Callable, state, *, decomposition: str = "W", n: int = 64, method: str = "stratified",
                     orders: tuple = (), rng=None, spec: DerivativeSpec = DerivativeSpec(), points: Optional[np.ndarray] = None,
                     weights: Optional[np.ndarray] = None, local_correction: bool = True,
                     local_cov: Optional[np.ndarray] = None, harmonic_vacuum: bool = True, n_per_dim: int = 8) -> HarmonicMixture:
    """The harmonic state of complex amplitudes G(alpha) (n, M) -> (n, n_q) as a Gaussian mixture; see the module
    docstring.  ``points``/``weights`` override the sampling; ``local_cov`` (2M x 2M, real (x, y) coordinates of alpha)
    adds 2 A local_cov A^T to every component instead of the vacuum-cell correction. With ``method="quadrature"``,
    ``n_per_dim`` Gauss-Hermite points per real coordinate integrate polynomials up to degree 2 n_per_dim - 1 exactly."""
    rng = np.random.default_rng(0) if rng is None else rng
    if decomposition not in ("P", "W", "Q"):
        raise ValueError("decomposition must be 'P', 'W' or 'Q'")
    if points is None:
        if decomposition == "P" and not state.is_positive("P"):
            raise ValueError("this state has no positive P function; use 'W' or 'Q' with the local correction")
        if method == "quadrature":
            pts, w = state.quadrature(decomposition, int(n_per_dim))
        else:
            pts, w = _points(state, decomposition, method, n, rng, int(n_per_dim))
    else:
        pts = np.asarray(points, complex).reshape(len(points), -1)
        w = np.full(pts.shape[0], 1.0 / pts.shape[0]) if weights is None else np.asarray(weights, float) / np.sum(weights)
    M = pts.shape[1]
    if local_cov is not None:
        S_loc = np.asarray(local_cov, float)
    elif local_correction and decomposition in ("W", "Q"):
        S_loc = -(0.25 if decomposition == "W" else 0.5) * np.eye(2 * M)
    else:
        S_loc = np.zeros((2 * M, 2 * M))
    h = spec.steps(pts, _state_scale(state))
    if np.any(S_loc):
        J, L, g0, err = local_jacobians(G, pts, h, spec.levels)
    else:
        g0 = np.asarray(G(pts), complex).reshape(pts.shape[0], -1)
        J = L = None
        err = None
    nq = g0.shape[1]
    means = np.stack([_interleave(np.concatenate([np.sqrt(2) * g.real, np.sqrt(2) * g.imag]), nq) for g in g0])
    covs = np.zeros((pts.shape[0], 2 * nq, 2 * nq))
    bad = 0
    for s in range(pts.shape[0]):
        C = 0.5 * np.eye(2 * nq) if harmonic_vacuum else np.zeros((2 * nq, 2 * nq))
        if J is not None:
            JpL, JmL = J[s] + L[s], J[s] - L[s]
            A = np.block([[JpL.real, -JmL.imag], [JpL.imag, JmL.real]])
            C = C + _interleave(2.0 * A @ S_loc @ A.T, nq)
        covs[s] = C
        if harmonic_vacuum and np.linalg.eigvalsh(C).min() < 0.0:
            bad += 1
    return HarmonicMixture(tuple(orders) if orders else tuple(range(nq)), w, means, covs,
                           {"decomposition": decomposition, "local_correction": bool(local_correction and local_cov is None),
                            "method": method if points is None else "explicit points", "unphysical_components": bad,
                            "jacobian_error": None if err is None else float(np.nanmax(np.abs(err)))})
