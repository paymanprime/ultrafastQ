# SPDX-License-Identifier: MIT
"""Strong-field pair generation: the pair moment of a driven medium on a joint frequency grid as a two-photon
amplitude, with its Schmidt structure and entanglement — assembly on the cumulant ladder and the mode algebra."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..correlations import cumulants_from_kernel
from ..gaussian_multimode import MultimodeGaussianState
from ..modes import harmonic_spec, schmidt


@dataclass(frozen=True)
class PairSource:
    """A dipole source (mean ⟨d(t)⟩ and connected kernel K(t, t')) emitting into the harmonic modes ``orders`` of ``omega``."""

    d_mean: np.ndarray
    kernel: np.ndarray
    t: np.ndarray
    omega: float
    orders: Sequence[int]
    coupling: float

    def cumulants(self):
        return cumulants_from_kernel(self.d_mean, self.kernel, self.t, harmonic_spec(self.omega, self.orders), self.coupling)

    def pair_amplitude(self) -> np.ndarray:
        """ξ_qq' = M_qq' = ⟨δa_q δa_q'⟩: the two-photon amplitude between harmonic modes (time-ordered)."""
        return np.asarray(self.cumulants().moments().pair)

    def state(self) -> MultimodeGaussianState:
        return self.cumulants().to_state("G")

    def pair_rate(self) -> dict:
        """Mean pair numbers per shot: |ξ_qq'|² summed off the diagonal, and the single-mode (degenerate) part."""
        xi = self.pair_amplitude()
        off = np.abs(xi) ** 2 - np.diag(np.diag(np.abs(xi) ** 2))
        return {"pairs_per_shot": float(off.sum() / 2.0), "degenerate_pairs_per_shot": float(np.sum(np.abs(np.diag(xi)) ** 2)),
                "matrix": np.abs(xi) ** 2}

    def joint_schmidt(self, n_modes: int = 6):
        return schmidt(self.pair_amplitude(), "frequency", n_modes=n_modes, convention="amplitude",
                       labels=list(self.orders)[: n_modes])

    def pair_entanglement(self, cut: Sequence[int]) -> float:
        return float(self.state().log_negativity(list(cut)))

    def heralded_single_photon(self, signal: int, idler: int, *, efficiency: float = 1.0) -> dict:
        """The signal harmonic conditioned on a click in the idler harmonic (the SFPG heralding of attosecond photons)
        as a signed sum of Gaussians, with the herald probability and the Wigner value at the origin (negative for a
        photon-like conditional state)."""
        from ..nongaussian import herald_click
        st = self.state().reduced([signal, idler])
        out = herald_click(st, [0], [1], efficiency=efficiency)
        w0 = float(out["state"].wigner(np.array([0.0]), np.array([0.0]))[0, 0])
        out["wigner_origin"] = w0
        out["photon_like"] = bool(w0 < 0.0)
        return out


def single_mode_limit(source: PairSource, order: int) -> dict:
    """Collapse the joint grid to one harmonic: the pair amplitude's diagonal element is the single-mode pair moment
    of the connected-kernel route, and the state's squeezing coefficient follows."""
    xi = source.pair_amplitude()
    k = list(source.orders).index(order)
    st = source.state().reduced([k])
    m = st.reduced_single(0)
    return {"pair_moment": complex(xi[k, k]), "min_variance": float(np.linalg.eigvalsh(m.cov).min())}


__all__ = ["PairSource", "single_mode_limit"]
