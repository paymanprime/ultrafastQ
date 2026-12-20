# SPDX-License-Identifier: MIT
"""The Edgeworth rung of the ladder: a Gaussian times a cubic Hermite correction built from third cumulants.

W(x, p) = 𝒩(z; μ, Σ) [1 + (1/6) Σ_{ijk} κ_ijk He_ijk(Σ^{-1/2}(z − μ))] — the first non-Gaussian correction a
source's third connected cumulants determine.  It answers the LCoG construction requirement of the architecture
(§12) without changing the existing polynomial-Gaussian type: a separate representation ("L" through the
Edgeworth branch) with its own Wigner function, moments, negativity and a stated validity (the correction is
perturbative; a state whose third cumulants are large relative to Σ^{3/2} is refused).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..capability import RegimeViolation


def _hermite3(y: np.ndarray) -> np.ndarray:
    """Probabilists' Hermite tensor He_ijk(y) = y_i y_j y_k − (y_i δ_jk + y_j δ_ik + y_k δ_ij) for y of shape (..., 2)."""
    yi = y[..., :, None, None]
    yj = y[..., None, :, None]
    yk = y[..., None, None, :]
    d = np.eye(2)
    return yi * yj * yk - (yi * d[None, :, :] + yj * d[:, None, :] + yk * d[:, :, None])


@dataclass(frozen=True)
class EdgeworthState:
    mean: np.ndarray                   # (2,) quadrature means (x, p)
    cov: np.ndarray                    # (2, 2)
    kappa3: np.ndarray                 # (2, 2, 2) third quadrature cumulants, symmetric
    modes: Optional[tuple] = None
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        k = np.asarray(self.kappa3, float)
        object.__setattr__(self, "kappa3", k)
        object.__setattr__(self, "mean", np.asarray(self.mean, float))
        object.__setattr__(self, "cov", np.asarray(self.cov, float))
        if self.deficit() > 1.0:
            raise RegimeViolation(f"third cumulants too large for an Edgeworth correction (deficit {self.deficit():.2f} > 1)")

    # ---- construction --------------------------------------------------------------------------------------
    @classmethod
    def from_moments(cls, alpha: complex, N: float, M: complex, third: dict, modes: Optional[tuple] = None) -> "EdgeworthState":
        """From the field cumulants: κ₁ = α, κ₂ = (N, M) and the third quadrature cumulants ``third`` with keys
        'xxx', 'xxp', 'xpp', 'ppp'."""
        a = complex(alpha)
        mean = np.array([np.sqrt(2) * a.real, np.sqrt(2) * a.imag])
        n, m = float(np.real(N)), complex(M)
        cov = np.array([[0.5 + n + m.real, m.imag], [m.imag, 0.5 + n - m.real]])
        k = np.zeros((2, 2, 2))
        k[0, 0, 0] = third["xxx"]
        k[1, 1, 1] = third["ppp"]
        k[0, 0, 1] = k[0, 1, 0] = k[1, 0, 0] = third["xxp"]
        k[0, 1, 1] = k[1, 0, 1] = k[1, 1, 0] = third["xpp"]
        return cls(mean, cov, k, modes)

    @classmethod
    def from_hybrid(cls, state: Any) -> "EdgeworthState":
        """From a hybrid state's reduced field: the exact first three quadrature cumulants of the field."""
        rho = state.reduced_field_dm()
        d = rho.shape[0]
        a = np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)
        x = (a + a.conj().T) / np.sqrt(2)
        p = (a - a.conj().T) / (1j * np.sqrt(2))
        if getattr(state.field, "displacement", None):
            al = complex(state.field.displacement)
            x = x + np.sqrt(2) * al.real * np.eye(d)
            p = p + np.sqrt(2) * al.imag * np.eye(d)
        ops = [x, p]

        def ex(*ms):
            prod = np.eye(d, dtype=complex)
            for o in ms:
                prod = prod @ o
            return float(np.real(np.trace(rho @ prod)))

        mean = np.array([ex(x), ex(p)])
        cov = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                cov[i, j] = 0.5 * (ex(ops[i], ops[j]) + ex(ops[j], ops[i])) - mean[i] * mean[j]
        k = np.zeros((2, 2, 2))
        import itertools
        for i, j, l in itertools.product(range(2), repeat=3):
            # fully symmetrized third moment, then the cumulant
            sym = np.mean([ex(ops[pi], ops[pj], ops[pl]) for pi, pj, pl in itertools.permutations((i, j, l))])
            k[i, j, l] = sym - (mean[i] * cov[j, l] + mean[j] * cov[i, l] + mean[l] * cov[i, j]) - mean[i] * mean[j] * mean[l]
        return cls(mean, cov, k, getattr(state, "modes", None), {"source": "hybrid"})

    @classmethod
    def from_cumulants(cls, cum: Any, *, third: Optional[dict] = None, mode: int = 0) -> "EdgeworthState":
        """From a Cumulants object: κ₃ = ⟨(δa)³⟩ fixes the combination κ_xxx − 3κ_xpp + i(3κ_xxp − κ_ppp); the mixed
        normally-ordered cumulant is needed for the rest and must be supplied as ``third`` (refused otherwise)."""
        m = cum.moments()
        if third is None:
            try:
                third = cum.third_quadrature_cumulants(mode)          # needs kappa_3 and the mixed kappa_21 (order -3)
            except Exception as exc:
                raise RegimeViolation("the Edgeworth state needs all four third quadrature cumulants: the source provides "
                                      "kappa_3 but no mixed three-point provider for kappa_21 — pass `third`, add the "
                                      "provider, or use the hybrid route") from exc
        return cls.from_moments(m.alpha[mode], m.normal[mode, mode], m.pair[mode, mode], third, cum.modes)

    # ---- evaluation ----------------------------------------------------------------------------------------
    def deficit(self) -> float:
        """‖κ₃‖ / ‖Σ‖^{3/2}: the size of the correction relative to the Gaussian."""
        return float(np.linalg.norm(self.kappa3) / max(np.linalg.norm(self.cov), 1e-300) ** 1.5)

    def gaussian_part(self) -> Any:
        from ..gaussian_multimode import MultimodeGaussianState
        return MultimodeGaussianState(self.mean, self.cov)

    def wigner(self, x: np.ndarray, p: np.ndarray, *, indexing: str = "ij") -> np.ndarray:
        """W on the grid of the quadrature axes; ``indexing="ij"`` (default) has rows x and columns p, ``"xy"`` rows p
        and columns x, as on every ``wigner`` of the two state cores."""
        X, P = np.meshgrid(np.asarray(x, float), np.asarray(p, float), indexing=indexing)
        z = np.stack([X, P], axis=-1) - self.mean
        inv = np.linalg.inv(self.cov)
        gauss = np.exp(-0.5 * np.einsum("...i,ij,...j->...", z, inv, z)) / (2 * np.pi * np.sqrt(np.linalg.det(self.cov)))
        L = np.linalg.cholesky(self.cov)
        Linv = np.linalg.inv(L)
        y = np.einsum("ij,...j->...i", Linv, z)                        # standardized coordinates
        k_std = np.einsum("ia,jb,kc,abc->ijk", Linv, Linv, Linv, self.kappa3)
        corr = np.einsum("ijk,...ijk->...", k_std, _hermite3(y)) / 6.0
        return gauss * (1.0 + corr)

    def moments(self, order: int = 2) -> Any:
        from ..states.protocol import Moments
        alpha = (self.mean[0] + 1j * self.mean[1]) / np.sqrt(2)
        n = 0.5 * (self.cov[0, 0] + self.cov[1, 1]) - 0.5
        m = 0.5 * (self.cov[0, 0] - self.cov[1, 1]) + 1j * self.cov[0, 1]
        return Moments(np.array([alpha]), np.array([[n]], dtype=complex), np.array([[m]], dtype=complex), 2, self.modes)

    def negativity_volume(self, extent: float = 6.0, n: int = 401) -> float:
        """The negative-part volume N_V = ∫_{W<0}|W| on a grid of ``extent`` standard deviations about the mean: the
        definition of :func:`ultrafastq.nongaussian.negativity_volume` (the Kenfack–Życzkowski δ = ∫|W| − 1 is 2 N_V)."""
        s = np.sqrt(np.max(np.linalg.eigvalsh(self.cov)))
        x = np.linspace(self.mean[0] - extent * s, self.mean[0] + extent * s, n)
        p = np.linspace(self.mean[1] - extent * s, self.mean[1] + extent * s, n)
        W = self.wigner(x, p)
        dx, dp = x[1] - x[0], p[1] - p[0]
        return float(np.sum(np.clip(-W, 0.0, None)) * dx * dp)

    def wigner_minimum(self, extent: float = 6.0, n: int = 401) -> float:
        s = np.sqrt(np.max(np.linalg.eigvalsh(self.cov)))
        x = np.linspace(self.mean[0] - extent * s, self.mean[0] + extent * s, n)
        p = np.linspace(self.mean[1] - extent * s, self.mean[1] + extent * s, n)
        return float(self.wigner(x, p).min())


__all__ = ["EdgeworthState"]
