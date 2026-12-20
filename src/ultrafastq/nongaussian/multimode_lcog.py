# SPDX-License-Identifier: MIT
"""Multimode LCoG, GKP states and non-Gaussianity diagnostics (C.2, C.3).

``MultimodeLCoG`` holds an N-mode linear combination of Gaussians with
complex means (Gaussian components only, which is exact for
superpositions of multimode coherent states and their Gaussian channels):
partial traces are the marginals of the components (exact), purities and
overlaps are Gaussian–Gaussian integrals (exact), so that the linear
entropy of a reduced state — a non-Gaussian entanglement measure for pure
states — and the covariance-based Simon witness are available for
entangled coherent states, two-mode cats and their lossy versions.

``gkp_state`` builds a finite GKP state exactly in the degree-2 LCoG as a
squeezed superposition of coherent states.

Diagnostics (C.3): :func:`gaussian_reference` (the Gaussian with the
state's first and second moments), :func:`hs_non_gaussianity`
(Hilbert–Schmidt non-Gaussianity ``Tr[(ρ−τ)²]/2Trρ²`` of Genoni–Paris,
from Wigner overlaps), :func:`gaussian_unitary_distance` (for pure states,
``1 − max_G |⟨G|ψ⟩|²`` over pure Gaussian states, by optimizing the
analytic overlap), and :func:`negativity_under_loss`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from .states import SumOfGaussians, _Component, _stable_overlap

# ---------------------------------------------------------------------------
# GKP
# ---------------------------------------------------------------------------

def gkp_state(delta: float = 0.3, n_peaks: int = 5, logical: int = 0) -> SumOfGaussians:
    """Finite-energy GKP |0⟩_L (peaks at x = 2k√π) or |1⟩_L (x = (2k+1)√π)
    with peak width Δ: ``Σ_k e^{−Δ²x_k²/2} |x_k⟩_{squeezed}``, built as a
    coherent superposition squeezed by e^{−r} = Δ (exact in the LCoG)."""
    r = -np.log(delta)
    ks = np.arange(-(n_peaks // 2), n_peaks // 2 + 1)
    xk = (2 * ks + logical) * np.sqrt(np.pi)
    amps = xk * np.exp(r) / np.sqrt(2.0)                  # positions before squeezing
    coeffs = np.exp(-0.5 * delta**2 * xk**2)
    st = SumOfGaussians.coherent_superposition(amps, coeffs)
    return st.apply_symplectic(np.diag([np.exp(-r), np.exp(r)])).normalized()


# ---------------------------------------------------------------------------
# multimode LCoG (Gaussian components)
# ---------------------------------------------------------------------------

@dataclass
class _MComponent:
    c: complex
    mu: np.ndarray          # complex (2N,)
    sigma: np.ndarray       # real (2N, 2N)


class MultimodeLCoG:
    """N-mode sum of Gaussians with complex means."""

    def __init__(self, components: Sequence[_MComponent], n_modes: int):
        self.components = list(components)
        self.n_modes = int(n_modes)

    @classmethod
    def from_coherent_superposition(cls, amplitudes: Sequence[Sequence[complex]],
                                    coeffs: Sequence[complex]) -> "MultimodeLCoG":
        """Σ_i c_i |α_i1⟩|α_i2⟩…: cross terms |α_i⟩⟨α_j| per mode multiply."""
        amps = [np.asarray(a, complex) for a in amplitudes]
        n = len(amps[0])
        cs = [complex(c) for c in coeffs]
        comps, norm = [], 0.0
        for ai, ci in zip(amps, cs):
            for aj, cj in zip(amps, cs):
                w = ci * np.conj(cj)
                mu = np.zeros(2 * n, complex)
                for k in range(n):
                    xi, pi_ = np.sqrt(2) * ai[k].real, np.sqrt(2) * ai[k].imag
                    xj, pj = np.sqrt(2) * aj[k].real, np.sqrt(2) * aj[k].imag
                    mu[2 * k] = (xi + xj) / 2 + 1j * (pi_ - pj) / 2
                    mu[2 * k + 1] = (pi_ + pj) / 2 + 1j * (xj - xi) / 2
                    w = w * _stable_overlap(ai[k], aj[k], 0.0)
                norm += w.real
                comps.append(_MComponent(w, mu, 0.5 * np.eye(2 * n)))
        for cp in comps:
            cp.c /= norm
        return cls(comps, n)

    def norm(self) -> float:
        return float(np.real(sum(cp.c for cp in self.components)))

    def partial_trace(self, keep: int) -> SumOfGaussians:
        """Reduced single-mode state (exact marginal of each component)."""
        idx = [2 * keep, 2 * keep + 1]
        out = [_Component(cp.c, cp.mu[idx].copy(), cp.sigma[np.ix_(idx, idx)].copy()) for cp in self.components]
        return SumOfGaussians(out)

    def purity(self) -> float:
        """Tr ρ² = (2π)^N ∫ W² = Σ_ij c_i c_j* ∫ N_i N_j (Gaussian integrals with complex means)."""
        tot = 0j
        for a in self.components:
            for b in self.components:
                S = a.sigma + b.sigma
                d = a.mu - np.conj(b.mu)
                tot += a.c * np.conj(b.c) * np.exp(-0.5 * d @ np.linalg.solve(S, d)) / np.sqrt(np.linalg.det(2 * np.pi * S))
        return float(np.real(tot) * (2 * np.pi) ** self.n_modes)

    def reduced_linear_entropy(self, keep: int) -> float:
        """1 − Tr ρ_keep², an entanglement measure for pure global states."""
        red = MultimodeLCoG([_MComponent(cp.c, cp.mu[[2 * keep, 2 * keep + 1]], cp.sigma[np.ix_([2 * keep, 2 * keep + 1], [2 * keep, 2 * keep + 1])]) for cp in self.components], 1)
        return float(1.0 - red.purity())

    def loss(self, etas: Sequence[float]) -> "MultimodeLCoG":
        """Pure loss on every mode, one transmission per mode, each in [0, 1] (``ValueError`` otherwise)."""
        etas = np.asarray(etas, float)
        if not np.all((etas >= 0.0) & (etas <= 1.0)):
            raise ValueError("the transmission of a loss channel lies in [0, 1]")
        G = np.diag(np.repeat(np.sqrt(etas), 2))
        N = np.diag(np.repeat(1.0 - etas, 2)) * 0.5
        return MultimodeLCoG([_MComponent(cp.c, G @ cp.mu, G @ cp.sigma @ G + N) for cp in self.components], self.n_modes)

    def moments(self) -> dict:
        mean = sum(cp.c * cp.mu for cp in self.components)
        sec = sum(cp.c * (cp.sigma + np.outer(cp.mu, cp.mu)) for cp in self.components)
        mean = np.real(mean)
        cov = np.real(sec) - np.outer(mean, mean)
        return {"mean": mean, "covariance": cov}

    def covariance_witness(self, partition: Sequence[int]) -> dict:
        """Log-negativity of the covariance matrix across ``partition``
        (Simon/Werner–Wolf): > 0 certifies entanglement of the non-Gaussian
        state, 0 is inconclusive."""
        from ..gaussian_multimode import MultimodeGaussianState
        m = self.moments()
        st = MultimodeGaussianState(m["mean"], m["covariance"])
        en = float(st.log_negativity(list(partition)))
        return {"log_negativity_covariance": en, "entangled_certified": bool(en > 1e-6)}


def entangled_coherent_state(alpha: complex, beta: complex, phase: float = 0.0) -> MultimodeLCoG:
    """(|α⟩|β⟩ + e^{iφ}|−α⟩|−β⟩)/√N."""
    return MultimodeLCoG.from_coherent_superposition([[alpha, beta], [-alpha, -beta]], [1.0, np.exp(1j * phase)])


# ---------------------------------------------------------------------------
# C.3 diagnostics
# ---------------------------------------------------------------------------

def gaussian_reference(state: SumOfGaussians) -> SumOfGaussians:
    """Gaussian state with the same first and second moments."""
    m = state.moments()
    return SumOfGaussians.from_gaussian(m["mean"].astype(complex), m["covariance"])


def hilbert_schmidt_overlap(a: SumOfGaussians, b: SumOfGaussians, n_grid: int = 401) -> float:
    """Tr[ab] = 2π ∫ W_a W_b (grid)."""
    x, p = a._grid(n_grid)
    Wa, Wb = a.wigner(x, p), b.wigner(x, p)
    return float(2 * np.pi * np.trapezoid(np.trapezoid(Wa * Wb, p, axis=1), x))


def hs_non_gaussianity(state: SumOfGaussians, n_grid: int = 401) -> dict:
    """δ_HS = Tr[(ρ − τ_G)²]/(2 Tr ρ²) with τ_G the Gaussian reference."""
    tau = gaussian_reference(state)
    rr = hilbert_schmidt_overlap(state, state, n_grid)
    tt = hilbert_schmidt_overlap(tau, tau, n_grid)
    rt = hilbert_schmidt_overlap(state, tau, n_grid)
    return {"delta_hs": float((rr + tt - 2 * rt) / (2 * rr)), "purity": rr, "reference_purity": tt,
            "overlap_with_reference": rt}


def _pure_gaussian_overlap(state: SumOfGaussians, alpha: complex, r: float, phi: float) -> float:
    """|⟨G|ψ⟩|² = 2π ∫ W_ψ W_G for the pure Gaussian G = D(α)S(r e^{iφ})|0⟩ (analytic)."""
    c, s = np.cos(phi / 2), np.sin(phi / 2)
    R = np.array([[c, -s], [s, c]])
    Sg = R @ np.diag([np.exp(-2 * r), np.exp(2 * r)]) @ R.T * 0.5
    mg = np.array([np.sqrt(2) * alpha.real, np.sqrt(2) * alpha.imag]) - state.origin
    tot = 0j
    for cp in state.components:
        S = cp.sigma + Sg
        d = cp.mu - mg
        g = np.exp(-0.5 * d @ np.linalg.solve(S, d)) / np.sqrt(np.linalg.det(2 * np.pi * S))
        # polynomial factor: expectation of q under the product Gaussian N(m', S')
        Sp = np.linalg.inv(np.linalg.inv(cp.sigma) + np.linalg.inv(Sg))
        mp = Sp @ (np.linalg.solve(cp.sigma, cp.mu) + np.linalg.solve(Sg, mg))
        q = cp.a0 + cp.b @ mp + mp @ cp.M @ mp + np.trace(cp.M @ Sp)
        tot += cp.c * q * g
    return float(np.real(tot) * 2 * np.pi)


def gaussian_unitary_distance(state: SumOfGaussians, n_starts: int = 6, rng: Optional[np.random.Generator] = None) -> dict:
    """For a pure state: ``1 − max_G |⟨G|ψ⟩|²`` over pure Gaussian states
    (displacement, squeezing, angle) by multi-start Nelder–Mead on the
    analytic overlap."""
    rng = np.random.default_rng(0) if rng is None else rng
    m = state.moments()
    a0 = (m["mean"][0] + 1j * m["mean"][1]) / np.sqrt(2)
    best = None
    for k in range(n_starts):
        x0 = [a0.real + 0.3 * rng.normal() * (k > 0), a0.imag + 0.3 * rng.normal() * (k > 0),
              0.3 * rng.normal() * (k > 0), np.pi * rng.uniform() * (k > 0)]
        res = minimize(lambda x: -_pure_gaussian_overlap(state, x[0] + 1j * x[1], x[2], x[3]), x0,
                       method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    F = -best.fun
    return {"distance": float(1.0 - F), "max_fidelity": float(F),
            "alpha": complex(best.x[0], best.x[1]), "r": float(best.x[2]), "phi": float(best.x[3] % (2 * np.pi))}


def negativity_under_loss(state: SumOfGaussians, etas: Sequence[float]) -> dict:
    from .witnesses import negativity_volume
    out = []
    for eta in etas:
        st = state.loss(float(eta)) if eta < 1.0 else state
        nv = negativity_volume(st)
        out.append(nv["negativity_volume"] if isinstance(nv, dict) else nv)
    return {"etas": np.asarray(etas, float), "negativity_volume": np.asarray(out)}
