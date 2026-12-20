# SPDX-License-Identifier: MIT
"""Sum-of-Gaussians (linear combination of Gaussians, LCoG) state
representation: the exact non-Gaussian core of ultrafastQ.

A single-mode state is represented in phase space (x, p), vacuum
variance ½, as

    W(z) = Re Σ_k c_k · q_k(z) · N(z; μ_k, Σ_k),

with complex weights c_k, complex mean vectors μ_k (complex means
encode coherent-superposition cross terms |α_i⟩⟨α_j|), real
covariances Σ_k, and optional quadratic polynomial prefactors
q_k(z) = a0 + bᵀz + zᵀMz, z counted from the origin of the displaced
frame (see :class:`SumOfGaussians`) (polynomials encode
Fock-1-type components: photon-subtracted/added Gaussian states).
This is exact for the states of strong-field quantum optics —
HHG-conditioned cat and kitten states, coherent-state superpositions,
photon-subtracted/added squeezed vacuum — and it scales with the
number of components, not Hilbert-space dimension, so bright
amplitudes cost nothing (the failure mode of Fock truncation).

Gaussian channels act in closed form: symplectics and displacements
map (μ, Σ, q) covariantly; the loss channel maps each
polynomial×Gaussian to a polynomial×Gaussian of the same degree via
the exact conditional-moment transfer
E[q(z₀)|z] = a0 + bᵀm + mᵀMm + tr(M P) with the Gaussian posterior
(m, P). All three maps are validated against QuTiP at machine
precision in the test suite.

Anchors: Bourassa, Quesada et al., "Fast simulation of bosonic qubits
via Gaussian functions in phase space," PRX Quantum 2, 040315 (2021);
Marshall & Anand, Optica Quantum 1, 78 (2023). Grid-based integrals
(norm checks, purity, overlap, mean photon number) use an adaptive
extent set by the components and are anchored to closed forms in the
tests.

Scope: single mode. Multimode non-Gaussian states and the macroscopic-brightness regime remain with the Gaussian core
and the ensemble/Husimi machinery (kerr_bsv).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

_VAC = 0.5 * np.eye(2)


@dataclass
class _Component:
    c: complex
    mu: np.ndarray                       # complex (2,)
    sigma: np.ndarray                    # real (2, 2)
    a0: complex = 1.0
    b: np.ndarray = field(default_factory=lambda: np.zeros(2, complex))
    M: np.ndarray = field(default_factory=lambda: np.zeros((2, 2),
                                                           complex))


class SumOfGaussians:
    """Linear combination of (polynomial ×) Gaussians in phase space.

    DISPLACED FRAME.  Every component mean ``mu`` and polynomial
    prefactor is stored RELATIVE to a real phase-space ``origin`` (the
    centroid of the state).  Bright states (|α| ~ 10³–10⁶, the HHG-cat
    regime) are therefore represented by O(1) numbers around a large real
    offset: exponents never involve differences of |α|²-sized terms, the
    cross-term phases are formed from centroid-relative amplitudes, and
    displacements and loss act on the origin exactly.  The usable range is
    set by the phase term Im[ᾱ*(d_i − d_j)] of the cross terms, whose
    absolute rounding error is ~ε|ᾱ||Δα|: 3×10⁻¹⁰ at |α| = 10⁶ and 10⁻⁶ at
    |α| ≈ 3×10⁹ for |Δα| = 1.  :meth:`numerical_report` estimates the error
    for a given state and sets ``"usable"`` to False above 10⁻⁶.
    """

    def __init__(self, components: Sequence[_Component],
                 origin: Optional[np.ndarray] = None):
        self.components = list(components)
        self.origin = (np.zeros(2) if origin is None
                       else np.asarray(origin, dtype=float).reshape(2))

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------

    @classmethod
    def vacuum(cls) -> "SumOfGaussians":
        return cls([_Component(1.0, np.zeros(2, complex), _VAC.copy())])

    @classmethod
    def coherent(cls, alpha: complex) -> "SumOfGaussians":
        origin = np.array([np.sqrt(2) * np.real(alpha),
                           np.sqrt(2) * np.imag(alpha)], dtype=float)
        return cls([_Component(1.0, np.zeros(2, complex), _VAC.copy())],
                   origin=origin)

    @classmethod
    def from_gaussian(cls, mean: np.ndarray,
                      cov: np.ndarray) -> "SumOfGaussians":
        mean = np.asarray(mean, complex)
        origin = np.real(mean).astype(float)
        return cls([_Component(1.0, mean - origin,
                               np.asarray(cov, float))], origin=origin)

    @classmethod
    def fock1(cls) -> "SumOfGaussians":
        """The single-photon state |1⟩: W = (2 zᵀz − 1) N(z; 0, ½I)."""
        return cls([_Component(1.0, np.zeros(2, complex), _VAC.copy(),
                               a0=-1.0, M=2.0 * np.eye(2))])

    @classmethod
    def coherent_superposition(cls, amplitudes: Sequence[complex],
                               coeffs: Sequence[complex]
                               ) -> "SumOfGaussians":
        """Normalized pure CSS Σ a_i |α_i⟩ as its exact Wigner LCoG
        (all |α_i⟩⟨α_j| cross terms with complex means)."""
        amps = [complex(a) for a in amplitudes]
        cs = [complex(a) for a in coeffs]
        center = complex(np.mean(amps))          # centroid → real origin
        origin = np.array([np.sqrt(2) * center.real, np.sqrt(2) * center.imag])
        norm = 0.0
        comps = []
        for i, (ai, ci) in enumerate(zip(amps, cs)):
            for j, (aj, cj) in enumerate(zip(amps, cs)):
                ov = _stable_overlap(ai, aj, center)
                norm += (ci * np.conj(cj) * ov).real
                comps.append(_coherent_projector(ai, aj, ci * np.conj(cj),
                                                 center=center))
        for cp in comps:
            cp.c /= norm
        return cls(comps, origin=origin)

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------

    def wigner(self, x: np.ndarray, p: np.ndarray, *, indexing: str = "ij") -> np.ndarray:
        """W on the grid of the quadrature axes ``x`` and ``p``; real by
        construction for Hermitian component sets.

        ``indexing`` is the orientation of the returned array, as in
        ``numpy.meshgrid``: ``"ij"`` (the default of the non-Gaussian core)
        has rows x and columns p, shape ``(len(x), len(p))``; ``"xy"`` has
        rows p and columns x, the default of the Gaussian core
        (:meth:`ultrafastq.states.GaussianState.wigner`)."""
        X, P = np.meshgrid(np.asarray(x, float) - self.origin[0],
                           np.asarray(p, float) - self.origin[1],
                           indexing=indexing)
        W = np.zeros_like(X, dtype=complex)
        for cp in self.components:
            det = np.linalg.det(cp.sigma)
            Si = np.linalg.inv(cp.sigma)
            dx, dp = X - cp.mu[0], P - cp.mu[1]
            quad = (Si[0, 0] * dx * dx
                    + (Si[0, 1] + Si[1, 0]) * dx * dp
                    + Si[1, 1] * dp * dp)
            poly = (cp.a0 + cp.b[0] * X + cp.b[1] * P
                    + cp.M[0, 0] * X * X
                    + (cp.M[0, 1] + cp.M[1, 0]) * X * P
                    + cp.M[1, 1] * P * P)
            # log-domain weights (C.1): the weight of a cross term between
            # distant components underflows while its complex-mean Gaussian
            # overflows; combining the logarithms keeps the finite product
            if cp.c == 0:
                continue
            log_c = np.log(abs(cp.c))
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                W += poly * np.exp(log_c - 0.5 * quad + 1j * np.angle(cp.c)) \
                    / (2 * np.pi * np.sqrt(det))
        return np.real(np.nan_to_num(W))

    def _grid(self, n: int = 401, pad: float = 6.0):
        """Absolute-coordinate grid centred on the origin and covering
        every component's real mean plus ``pad`` standard deviations."""
        ext = 1.0
        for cp in self.components:
            ext = max(ext, np.max(np.abs(np.real(cp.mu)))
                      + pad * np.sqrt(np.max(np.linalg.eigvalsh(
                          cp.sigma))))
        v = np.linspace(-ext, ext, n)
        return self.origin[0] + v, self.origin[1] + v

    def wigner_relative(self, x_rel: np.ndarray, p_rel: np.ndarray, *, indexing: str = "ij") -> np.ndarray:
        """W on a grid of coordinates relative to the origin (``indexing``
        as in :meth:`wigner`: rows x and columns p by default)."""
        return self.wigner(np.asarray(x_rel, float) + self.origin[0],
                           np.asarray(p_rel, float) + self.origin[1], indexing=indexing)

    # ------------------------------------------------------------------
    # scalar quantities (analytic norm; grid integrals elsewhere)
    # ------------------------------------------------------------------

    def norm(self) -> float:
        """∫W dx dp, in closed form per component."""
        tot = 0.0 + 0.0j
        for cp in self.components:
            val = (cp.a0 + cp.b @ cp.mu + cp.mu @ cp.M @ cp.mu
                   + np.trace(cp.M @ cp.sigma))
            tot += cp.c * val
        return float(np.real(tot))

    def normalized(self) -> "SumOfGaussians":
        n = self.norm()
        out = [_Component(cp.c / n, cp.mu.copy(), cp.sigma.copy(),
                          cp.a0, cp.b.copy(), cp.M.copy())
               for cp in self.components]
        return SumOfGaussians(out, origin=self.origin.copy())

    def moments(self) -> dict:
        """Closed-form first and second phase-space moments (absolute
        coordinates) from the polynomial×Gaussian components: Isserlis
        moments of each Gaussian with its (complex) relative mean."""
        m0 = 0.0j
        m1 = np.zeros(2, complex)
        m2 = np.zeros((2, 2), complex)
        for cp in self.components:
            mu, S, b, M = cp.mu, cp.sigma, cp.b, cp.M
            e3 = np.zeros((2, 2, 2), complex)
            for k in range(2):
                for l in range(2):
                    for m in range(2):
                        e3[k, l, m] = (mu[k] * mu[l] * mu[m] + mu[k] * S[l, m]
                                       + mu[l] * S[k, m] + mu[m] * S[k, l])
            e2 = S + np.outer(mu, mu)
            e4 = np.zeros((2, 2, 2, 2), complex)
            for k in range(2):
                for j in range(2):
                    for l in range(2):
                        for m in range(2):
                            e4[k, j, l, m] = (
                                mu[k] * mu[j] * mu[l] * mu[m]
                                + mu[k] * mu[j] * S[l, m] + mu[k] * mu[l] * S[j, m]
                                + mu[k] * mu[m] * S[j, l] + mu[j] * mu[l] * S[k, m]
                                + mu[j] * mu[m] * S[k, l] + mu[l] * mu[m] * S[k, j]
                                + S[k, j] * S[l, m] + S[k, l] * S[j, m] + S[k, m] * S[j, l])
            c0 = cp.a0 + b @ mu + mu @ M @ mu + np.trace(M @ S)
            c1 = (cp.a0 * mu + e2 @ b
                  + np.einsum("lm,klm->k", M, e3))
            c2 = (cp.a0 * e2 + np.einsum("l,kjl->kj", b, e3)
                  + np.einsum("lm,kjlm->kj", M, e4))
            m0 += cp.c * c0
            m1 += cp.c * c1
            m2 += cp.c * c2
        m0 = float(np.real(m0))
        mean_rel = np.real(m1) / m0
        sec_rel = np.real(m2) / m0
        o = self.origin
        mean = o + mean_rel
        second = np.outer(o, o) + np.outer(o, mean_rel) + np.outer(mean_rel, o) + sec_rel
        return {"norm": m0, "mean": mean, "second_moment": second,
                "covariance": second - np.outer(mean, mean),
                "mean_relative": mean_rel}

    def mean_photon_number(self) -> float:
        """⟨n⟩ = (⟨x²⟩ + ⟨p²⟩ − 1)/2 in closed form."""
        sec = self.moments()["second_moment"]
        return float((sec[0, 0] + sec[1, 1] - 1.0) / 2.0)

    def purity(self, n_grid: int = 601) -> float:
        x, p = self._grid(n_grid)
        W = self.wigner(x, p)
        return float(2 * np.pi * np.trapezoid(
            np.trapezoid(W * W, p, axis=1), x))

    def overlap(self, other: "SumOfGaussians",
                n_grid: int = 601) -> float:
        """Hilbert-Schmidt overlap 2π∫W₁W₂ (=|⟨ψ|φ⟩|² for pure)."""
        x, p = self._grid(n_grid)
        W1 = self.wigner(x, p)
        W2 = other.wigner(x, p)
        return float(2 * np.pi * np.trapezoid(
            np.trapezoid(W1 * W2, p, axis=1), x))

    def wigner_minimum(self, n_grid: int = 601) -> float:
        x, p = self._grid(n_grid)
        return float(np.min(self.wigner(x, p)))

    # ------------------------------------------------------------------
    # Gaussian channels (exact, componentwise)
    # ------------------------------------------------------------------

    def apply_symplectic(self, S: np.ndarray) -> "SumOfGaussians":
        S = np.asarray(S, float)
        Si = np.linalg.inv(S)
        out = []
        for cp in self.components:
            out.append(_Component(
                cp.c, S @ cp.mu, S @ cp.sigma @ S.T,
                cp.a0, Si.T @ cp.b, Si.T @ cp.M @ Si))
        return SumOfGaussians(out, origin=S @ self.origin)

    def displace(self, d: np.ndarray) -> "SumOfGaussians":
        """Phase-space displacement z → z + d (d real (2,)): acts on the
        origin exactly, whatever the magnitude of d."""
        d = np.asarray(d, float)
        out = [_Component(cp.c, cp.mu.copy(), cp.sigma.copy(), cp.a0,
                          cp.b.copy(), cp.M.copy()) for cp in self.components]
        return SumOfGaussians(out, origin=self.origin + d)

    def recentered(self, origin: np.ndarray) -> "SumOfGaussians":
        """Equivalent state with a different origin (components shifted)."""
        origin = np.asarray(origin, float)
        d = self.origin - origin          # relative means move by +d
        out = []
        for cp in self.components:
            a0 = cp.a0 - cp.b @ d + d @ cp.M @ d
            b = cp.b - (cp.M + cp.M.T) @ d
            out.append(_Component(cp.c, cp.mu + d, cp.sigma.copy(),
                                  a0, b, cp.M.copy()))
        return SumOfGaussians(out, origin=origin)

    def absolute_frame(self) -> "SumOfGaussians":
        """Equivalent state with origin 0 (the absolute representation; loses the numerical protection of the
        displaced frame)."""
        return self.recentered(np.zeros(2))

    def prune(self, rel_tol: float = 1e-14) -> "SumOfGaussians":
        """Drop components whose peak magnitude envelope
        ``|c| exp(½ Im μᵀ Σ⁻¹ Im μ)/(2π√det Σ)`` is below ``rel_tol`` times
        the largest one (cross terms of a cat are never pruned: their
        envelope equals the diagonal terms' at the fringe)."""
        env = []
        for cp in self.components:
            im = np.imag(cp.mu)
            Si = np.linalg.inv(cp.sigma)
            env.append(abs(cp.c) * np.exp(0.5 * im @ Si @ im)
                       / (2 * np.pi * np.sqrt(np.linalg.det(cp.sigma))))
        env = np.array(env)
        keep = env >= rel_tol * env.max()
        out = [cp for cp, k in zip(self.components, keep) if k]
        return SumOfGaussians(out, origin=self.origin.copy())

    def merge_duplicates(self, atol: float = 1e-12) -> "SumOfGaussians":
        """Exactly merge components with identical mean, covariance and
        polynomial (weights add; error zero)."""
        groups = []
        for cp in self.components:
            for g in groups:
                r = g[0]
                if (np.allclose(cp.mu, r.mu, atol=atol) and np.allclose(cp.sigma, r.sigma, atol=atol)
                        and np.isclose(cp.a0, r.a0, atol=atol) and np.allclose(cp.b, r.b, atol=atol)
                        and np.allclose(cp.M, r.M, atol=atol)):
                    g.append(cp)
                    break
            else:
                groups.append([cp])
        out = [_Component(sum(c.c for c in g), g[0].mu.copy(), g[0].sigma.copy(), g[0].a0, g[0].b.copy(), g[0].M.copy())
               for g in groups]
        return SumOfGaussians(out, origin=self.origin.copy())

    def reduce(self, tol: float = 1e-6, n_grid: int = 161) -> dict:
        """Error-controlled reduction: greedily merge pairs of pure-Gaussian
        components (a0 = 1, no polynomial) with equal covariance into the
        weight-summed component at the weighted mean, accepting a merge only
        if the maximum change of the Wigner function on the local grid is
        below ``tol`` × max|W|.  Returns the reduced state and the accumulated
        error bound."""
        comps = list(self.components)
        x, p = self._grid(n_grid)
        W_ref = self.wigner(x, p)
        scale = float(np.max(np.abs(W_ref))) if np.max(np.abs(W_ref)) > 0 else 1.0
        err_total = 0.0
        merged = True
        while merged and len(comps) > 1:
            merged = False
            for i in range(len(comps)):
                for j in range(i + 1, len(comps)):
                    a, b = comps[i], comps[j]
                    if not (a.a0 == 1 and b.a0 == 1 and not np.any(a.b) and not np.any(b.b)
                            and not np.any(a.M) and not np.any(b.M) and np.allclose(a.sigma, b.sigma)):
                        continue
                    if abs(a.c + b.c) < 1e-300:
                        continue
                    mu = (a.c * a.mu + b.c * b.mu) / (a.c + b.c)
                    cand = _Component(a.c + b.c, mu, a.sigma.copy())
                    trial = SumOfGaussians([c for k, c in enumerate(comps) if k not in (i, j)] + [cand], origin=self.origin.copy())
                    err = float(np.max(np.abs(trial.wigner(x, p) - W_ref))) / scale
                    if err < tol:
                        comps = trial.components
                        err_total += err
                        merged = True
                        break
                if merged:
                    break
        return {"state": SumOfGaussians(comps, origin=self.origin.copy()), "n_components": len(comps),
                "error_bound": err_total, "n_before": len(self.components)}

    def cancellation_monitor(self, x: np.ndarray, p: np.ndarray) -> dict:
        """Catastrophic-cancellation indicator on a grid: the ratio of the
        largest component magnitude to |W| at each point; a large ratio means
        the value results from cancellation of large terms."""
        X, P = np.meshgrid(np.asarray(x, float) - self.origin[0], np.asarray(p, float) - self.origin[1], indexing="ij")
        biggest = np.zeros_like(X)
        W = np.zeros_like(X, dtype=complex)
        for cp in self.components:
            Si = np.linalg.inv(cp.sigma)
            dx, dp = X - cp.mu[0], P - cp.mu[1]
            expo = -0.5 * (Si[0, 0] * dx * dx + (Si[0, 1] + Si[1, 0]) * dx * dp + Si[1, 1] * dp * dp)
            q = cp.a0 + cp.b[0] * X + cp.b[1] * P + cp.M[0, 0] * X * X + (cp.M[0, 1] + cp.M[1, 0]) * X * P + cp.M[1, 1] * P * P
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                term = q * np.exp(np.log(abs(cp.c)) + expo + 1j * np.angle(cp.c)) / (2 * np.pi * np.sqrt(np.linalg.det(cp.sigma)))
            term = np.nan_to_num(term)
            biggest = np.maximum(biggest, np.abs(term))
            W += term
        ratio = biggest / np.maximum(np.abs(W), 1e-300)
        return {"max_ratio": float(ratio.max()), "ratio": ratio, "digits_lost": float(np.log10(max(ratio.max(), 1.0))),
                "wigner": np.real(W)}

    def numerical_report(self) -> dict:
        """Numerical scope of the representation for this state.

        Reports the origin, the largest relative mean, the exponent scale
        (largest quadratic form that appears in an evaluation), the
        estimated rounding error of exponents ``ε·exponent_scale`` and of
        the cross-term phases ``ε·|origin|·max|Im μ|·√2`` (ε = 2.2×10⁻¹⁶),
        the weight dynamic range, and the deviation of the analytic norm
        from 1; ``"usable"`` is True when both error estimates are below
        10⁻⁶.
        """
        eps = 2.2e-16
        mus = np.array([cp.mu for cp in self.components]) if self.components else np.zeros((1, 2), complex)
        max_re = float(np.max(np.abs(np.real(mus))))
        max_im = float(np.max(np.abs(np.imag(mus))))
        exp_scale = 0.0
        for cp in self.components:
            Si = np.linalg.inv(cp.sigma)
            v = np.abs(np.real(cp.mu)) + np.abs(np.imag(cp.mu))
            exp_scale = max(exp_scale, float(0.5 * v @ Si @ v))
        cs = np.array([abs(cp.c) for cp in self.components])
        rng_w = float(cs.max() / max(cs[cs > 0].min(), 1e-300)) if len(cs) else 1.0
        phase_err = eps * float(np.linalg.norm(self.origin)) * max_im * np.sqrt(2.0)
        exp_err = eps * exp_scale
        return {"origin": self.origin.copy(), "n_components": len(self.components),
                "max_relative_mean": max_re, "max_imag_mean": max_im,
                "exponent_scale": exp_scale, "exponent_error_estimate": exp_err,
                "phase_error_estimate": phase_err, "weight_dynamic_range": rng_w,
                "norm_deviation": abs(self.norm() - 1.0),
                "usable": bool(exp_err < 1e-6 and phase_err < 1e-6)}

    def loss(self, eta: float) -> "SumOfGaussians":
        """Pure-loss channel: exact polynomial×Gaussian transfer via
        Gaussian conditional moments (validated vs QuTiP).  ``eta`` is a
        transmission in [0, 1] (``ValueError`` otherwise: outside it the
        map is not a channel and its output not a state)."""
        eta = float(eta)
        if not 0.0 <= eta <= 1.0:
            raise ValueError("the transmission of a loss channel lies in [0, 1]")
        out = []
        for cp in self.components:
            sig2 = eta * cp.sigma + (1 - eta) * _VAC
            mu2 = np.sqrt(eta) * cp.mu
            S2i = np.linalg.inv(sig2)
            A = np.sqrt(eta) * cp.sigma @ S2i
            Pc = cp.sigma - eta * cp.sigma @ S2i @ cp.sigma
            # E[q(z0)|z] with m = mu + A (z - mu2): expand in z
            # m = (mu - A mu2) + A z  =: m0 + A z
            m0 = cp.mu - A @ mu2
            a0 = (cp.a0 + cp.b @ m0 + m0 @ cp.M @ m0
                  + np.trace(cp.M @ Pc))
            b = A.T @ cp.b + A.T @ (cp.M + cp.M.T) @ m0
            M = A.T @ cp.M @ A
            out.append(_Component(cp.c, mu2, sig2, a0, b, M))
        return SumOfGaussians(out, origin=np.sqrt(eta) * self.origin)


def _stable_overlap(alpha_i: complex, alpha_j: complex,
                    center: complex = 0.0) -> complex:
    """⟨α_j|α_i⟩ = exp(−|α_i−α_j|²/2 + i Im(α_j* α_i)) with the phase formed
    from centroid-relative amplitudes: Im(α_j*α_i) = Im[c̄(d_i−d_j)] +
    Im(d_j* d_i) for α = c + d — no |α|²-sized intermediate terms."""
    di, dj = alpha_i - center, alpha_j - center
    phase = np.imag(np.conj(center) * (di - dj)) + np.imag(np.conj(dj) * di)
    return np.exp(-abs(di - dj) ** 2 / 2.0) * np.exp(1j * phase)


def _coherent_projector(alpha_i: complex, alpha_j: complex,
                        coeff: complex = 1.0, center: complex = 0.0) -> _Component:
    """Exact Wigner component of coeff·|α_i⟩⟨α_j|: a Gaussian with
    complex mean, RELATIVE to the centroid ``center`` (validated vs QuTiP
    at machine precision).  Integrates to coeff·⟨α_j|α_i⟩.  The factor
    exp(μ·μ − 2α_iα_j*) is identically 1 and is not evaluated (it
    would carry a cancellation error ~ε|α|²)."""
    di, dj = alpha_i - center, alpha_j - center
    xi, pi_ = np.sqrt(2) * di.real, np.sqrt(2) * di.imag
    xj, pj = np.sqrt(2) * dj.real, np.sqrt(2) * dj.imag
    mu = np.array([(xi + xj) / 2 + 1j * (pi_ - pj) / 2,
                   (pi_ + pj) / 2 + 1j * (xj - xi) / 2])
    c = coeff * _stable_overlap(alpha_i, alpha_j, center)
    return _Component(c, mu, _VAC.copy())
