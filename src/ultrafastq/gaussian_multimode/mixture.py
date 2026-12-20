# SPDX-License-Identifier: MIT
"""Mixtures of multimode Gaussian states.

The harmonic quantum state under a quantum driver, in the photon-statistics
ensemble picture, is a *classical mixture* of the Gaussian harmonic states
produced by each driver amplitude (:func:`ultrafastq.experiment.harmonic_quantum_state`):
``ρ = Σ_k w_k ρ_k`` with Gaussian ``ρ_k``.  Such a mixture is non-Gaussian
in general.  This class carries the components and provides the
quantities that are exact for a mixture of Gaussians:

* mixture mean and covariance ``Σ = Σ_k w_k (Σ_k + μ_kμ_kᵀ) − μ̄μ̄ᵀ``
  (the "Gaussian shadow" of the state);
* per-mode photon statistics from the component Gaussian moments
  (``⟨n⟩ = Σ w_k⟨n⟩_k``, ``⟨n²⟩ = Σ w_k⟨n²⟩_k``);
* a squeezing report separating the components' squeezing (conditional
  on the driver amplitude) from the mixture's (what a measurement that
  does not resolve the driver sees): the minimum quadrature variance of
  the mixture covariance is what homodyne detection measures, and a
  mixture of displaced squeezed states with random displacement is not
  squeezed even though every component is;
* the covariance-based entanglement witness: a covariance matrix that
  violates the partial-transpose condition certifies entanglement for
  *any* state (Simon; Werner–Wolf), so the log-negativity of the mixture
  covariance is a valid witness for the non-Gaussian mixture (a zero is
  inconclusive).
"""

from __future__ import annotations

from typing import Any, Sequence, Union, cast

import numpy as np

from ..states.core import GaussianState
from .core import MultimodeGaussianState, symplectic_eigenvalues


def gaussian_mode_moments(state: GaussianState) -> dict[str, float]:
    """⟨n⟩ and ⟨n²⟩ of a single-mode Gaussian state (exact Gaussian
    moment formulas; same algebra as
    :func:`ultrafastq.hhg_click_statistics.gaussian_photon_statistics`)."""
    m, V = state.mean, state.cov
    alpha = (m[0] + 1j * m[1]) / np.sqrt(2.0)
    mm = 0.5 * (V[0, 0] + V[1, 1] - 1.0)
    ss = 0.5 * (V[0, 0] - V[1, 1] + 1j * (V[0, 1] + V[1, 0]))
    nbar = abs(alpha) ** 2 + mm
    var = (abs(mm) ** 2 + abs(ss) ** 2
           + 2 * np.real(np.conj(alpha) * mm * alpha + np.conj(alpha) * ss * np.conj(alpha)) + nbar)
    return {"mean_n": float(nbar), "var_n": float(var), "mean_n2": float(var + nbar**2)}


class GaussianMixture:
    """``ρ = Σ_k w_k ρ_k`` with ``ρ_k`` multimode Gaussian states."""

    def __init__(self, weights: Union[Sequence[float], np.ndarray], states: Sequence[MultimodeGaussianState]) -> None:
        w = np.asarray(weights, dtype=float)
        if len(w) != len(states) or len(w) == 0:
            raise ValueError("weights and states must have the same nonzero length")
        if np.any(w < 0):
            raise ValueError("weights must be non-negative")
        self.weights = w / w.sum()
        self.states = list(states)
        n = self.states[0].n_modes
        if any(s.n_modes != n for s in self.states):
            raise ValueError("all components must have the same number of modes")
        self.n_modes = n

    # ---------------------------------------------------------------- moments
    @property
    def mean(self) -> np.ndarray:
        return np.sum([w * s.mean for w, s in zip(self.weights, self.states)], axis=0)

    @property
    def cov(self) -> np.ndarray:
        mu = self.mean
        out = np.zeros((2 * self.n_modes, 2 * self.n_modes))
        for w, s in zip(self.weights, self.states):
            out += w * (s.cov + np.outer(s.mean, s.mean))
        return out - np.outer(mu, mu)

    def covariance_state(self) -> MultimodeGaussianState:
        """Gaussian state with the mixture's mean and covariance."""
        return MultimodeGaussianState(self.mean, self.cov)

    def reduced_single(self, mode: int) -> "GaussianMixture":
        comps = [MultimodeGaussianState(s.reduced_single(mode).mean, s.reduced_single(mode).cov)
                 for s in self.states]
        return GaussianMixture(self.weights, comps)

    # ------------------------------------------------------ photon statistics
    def photon_statistics(self, mode: int) -> dict[str, float]:
        """Mixture photon statistics of one mode: mean, variance, Mandel Q,
        g²(0), and the decomposition of the variance into the average
        component variance and the spread of the component means."""
        n1, n2, var_comp = 0.0, 0.0, 0.0
        for w, s in zip(self.weights, self.states):
            mm = gaussian_mode_moments(s.reduced_single(mode))
            n1 += w * mm["mean_n"]
            n2 += w * mm["mean_n2"]
            var_comp += w * mm["var_n"]
        var = n2 - n1**2
        return {"mean_n": n1, "var_n": var, "component_var_n": var_comp,
                "spread_var_n": var - var_comp,
                "mandel_q": (var - n1) / n1 if n1 > 0 else float("nan"),
                "g2": (n2 - n1) / n1**2 if n1 > 0 else float("nan")}

    def cross_moment(self, i: int, j: int) -> dict[str, float]:
        """⟨n_i n_j⟩ of the mixture from the components' Gaussian two-mode
        moments; returns the cross-g² ``⟨n_i n_j⟩/(⟨n_i⟩⟨n_j⟩)``."""
        ni = self.photon_statistics(i)["mean_n"]
        nj = self.photon_statistics(j)["mean_n"]
        nij = 0.0
        for w, s in zip(self.weights, self.states):
            nij += w * _gaussian_nn(s, i, j)
        return {"mean_ninj": nij, "cross_g2": nij / (ni * nj) if ni * nj > 0 else float("nan")}

    # ---------------------------------------------------------- squeezing
    def squeezing_report(self, mode: int) -> dict[str, Any]:
        """Component (conditional) versus mixture (measured) squeezing of a
        mode.  ``genuine_squeezing`` is the mixture criterion (a homodyne
        measurement without knowledge of the driver amplitude sees the
        mixture covariance)."""
        comp_min = np.array([np.linalg.eigvalsh(s.reduced_single(mode).cov)[0] for s in self.states])
        mix_cov = self.reduced_single(mode).cov
        mix_min = float(np.linalg.eigvalsh(mix_cov)[0])
        return {"component_min_variance": comp_min,
                "component_min_variance_mean": float(np.sum(self.weights * comp_min)),
                "mixture_min_variance": mix_min,
                "mixture_squeezing_db": float(-10 * np.log10(2 * mix_min)),
                "genuine_squeezing": bool(mix_min < 0.5 - 1e-12),
                "all_components_squeezed": bool(np.all(comp_min < 0.5 - 1e-12)),
                "mean_spread_variance": float(np.linalg.eigvalsh(
                    mix_cov - sum(w * s.reduced_single(mode).cov
                                  for w, s in zip(self.weights, self.states)))[1])}

    def covariance_witness(self, partition: Sequence[int]) -> dict[str, Any]:
        """Log-negativity of the mixture covariance across ``partition``:
        > 0 certifies entanglement of the (non-Gaussian) mixture; 0 is
        inconclusive."""
        cs = self.covariance_state()
        en = float(cs.log_negativity(list(partition)))
        return {"log_negativity_covariance": en, "entangled_certified": bool(en > 1e-12),
                "note": "covariance-based PT criterion (Simon/Werner-Wolf): necessary for "
                        "separability of any state, hence a witness for the mixture"}

    def purity_bound(self) -> float:
        """Purity of the Gaussian shadow (an upper bound on the mixture's
        Gaussian-covariance purity, not the mixture purity)."""
        nu = symplectic_eigenvalues(self.cov)
        return float(np.prod(1.0 / (2.0 * nu)))


def _gaussian_nn(state: MultimodeGaussianState, i: int, j: int) -> float:
    """⟨n_i n_j⟩ for a Gaussian state (i ≠ j) via Isserlis on the
    quadratures: n = (x² + p² − 1)/2."""
    if i == j:
        mm = gaussian_mode_moments(state.reduced_single(i))
        return mm["mean_n2"]
    idx = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
    mu = state.mean[idx]
    S = state.cov[np.ix_(idx, idx)]

    def e2(a: int, b: int) -> float:
        return cast(float, S[a, b] + mu[a] * mu[b])

    def e4(a: int, b: int, c: int, d: int) -> float:
        return cast(float, (mu[a] * mu[b] * mu[c] * mu[d]
                            + mu[a] * mu[b] * S[c, d] + mu[a] * mu[c] * S[b, d] + mu[a] * mu[d] * S[b, c]
                            + mu[b] * mu[c] * S[a, d] + mu[b] * mu[d] * S[a, c] + mu[c] * mu[d] * S[a, b]
                            + S[a, b] * S[c, d] + S[a, c] * S[b, d] + S[a, d] * S[b, c]))

    # n_i n_j = ¼ (x_i²+p_i²−1)(x_j²+p_j²−1)
    qi, qj = (0, 1), (2, 3)
    tot = 0.0
    for a in qi:
        for b in qj:
            tot += e4(a, a, b, b)
    tot -= sum(e2(a, a) for a in qi) + sum(e2(b, b) for b in qj) - 1.0
    return float(0.25 * tot)
