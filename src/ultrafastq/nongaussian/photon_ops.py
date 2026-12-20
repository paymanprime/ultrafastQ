# SPDX-License-Identifier: MIT
"""Exact photon subtraction and addition on Gaussian states, within
the SumOfGaussians representation.

Closed-form facts encoded (and enforced as anchors):

* On squeezed vacuum S(r)|0⟩ (θ = 0 convention matching
  Biswas-Agarwal: x anti-squeezed, p squeezed; equal to QuTiP's
  squeeze(-r) — QuTiP's real-r squeeze acts on x, a sign convention
  pinned by the test suite): both â S|0⟩ ∝ S|1⟩ and â† S|0⟩ ∝ S|1⟩ — photon-SUBTRACTED
  and photon-ADDED squeezed vacuum are the SAME state, the squeezed
  single photon, with success weights Tr[âρâ†] = sinh²r and
  Tr[â†ρâ] = cosh²r respectively.
* Its Wigner is the Biswas-Agarwal closed form (x-p measure):
  W(β) = (1/π)(4|α̃|² − 1) e^{−2|α̃|²}, α̃ = β cosh r − β̄ e^{iθ} sinh r,
  negative iff |α̃|² < 1/4, and W(0) = −1/π for ALL r (odd state).
* Photon addition on vacuum gives |1⟩ exactly (weight 1).
* Photon subtraction on a coherent state is trivial: â|α⟩ = α|α⟩
  (state unchanged, weight |α|²).

Anchors: Biswas & Agarwal, quant-ph/0612024 (PRA 75, 032104, 2007);
Barnett, Ferenczi, Gilson, Speirits, PRA 98, 013809 (2018).

Note on conventions: the squeeze here uses the symplectic
diag(e^{+r}, e^{−r}) for θ = 0 so the Biswas-Agarwal α̃ formula holds
verbatim (QuTiP equivalent: squeeze(-r)); the library's
gaussian_multimode.squeezer_symplectic places the squeezed axis at
φ/2 instead — the mapping is documented and cross-checked in tests.
"""

from __future__ import annotations

import numpy as np

from .states import SumOfGaussians


def _squeeze_symplectic(r: float, theta: float = 0.0) -> np.ndarray:
    """Symplectic of S(ξ), ξ = r e^{iθ}: for θ = 0, x → e^{r}x,
    p → e^{−r}p (the convention of Biswas and Agarwal; QuTiP's ``squeeze(-r)``, see the module docstring)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    R = np.array([[c, -s], [s, c]])
    D = np.diag([np.exp(r), np.exp(-r)])
    return R @ D @ R.T


def photon_subtract(kind: str = "squeezed_vacuum", r: float = 0.5,
                    theta: float = 0.0,
                    alpha: complex = 0.0) -> dict:
    """Apply â (unnormalized weight Tr[âρâ†] = ⟨n⟩) to a Gaussian
    state; returns the normalized output state and the success
    weight."""
    if kind == "squeezed_vacuum":
        st = SumOfGaussians.fock1().apply_symplectic(
            _squeeze_symplectic(r, theta))
        return {"state": st, "success_weight": float(np.sinh(r)**2),
                "kind": "squeezed_single_photon"}
    if kind == "coherent":
        return {"state": SumOfGaussians.coherent(alpha),
                "success_weight": float(abs(alpha)**2),
                "kind": "coherent (unchanged: a|α⟩ = α|α⟩)"}
    raise ValueError("kind must be 'squeezed_vacuum' or 'coherent'")


def photon_add(kind: str = "vacuum", r: float = 0.5,
               theta: float = 0.0) -> dict:
    """Apply â† (weight Tr[â†ρâ] = ⟨n⟩ + 1) to a Gaussian state."""
    if kind == "vacuum":
        return {"state": SumOfGaussians.fock1(),
                "success_weight": 1.0, "kind": "fock1"}
    if kind == "squeezed_vacuum":
        st = SumOfGaussians.fock1().apply_symplectic(
            _squeeze_symplectic(r, theta))
        return {"state": st, "success_weight": float(np.cosh(r)**2),
                "kind": "squeezed_single_photon"}
    raise ValueError("kind must be 'vacuum' or 'squeezed_vacuum'")


def pssv_wigner_reference(x: np.ndarray, p: np.ndarray, r: float,
                          theta: float = 0.0, *, indexing: str = "ij") -> np.ndarray:
    """Biswas-Agarwal closed form for the photon-subtracted squeezed
    vacuum (x-p measure): (1/π)(4|α̃|²−1)e^{−2|α̃|²},
    α̃ = β cosh r − β̄ e^{iθ} sinh r. ``indexing="ij"`` (default): rows x,
    columns p; ``"xy"``: rows p, columns x."""
    X, P = np.meshgrid(np.asarray(x, float), np.asarray(p, float),
                       indexing=indexing)
    beta = (X + 1j * P) / np.sqrt(2)
    at = beta * np.cosh(r) - np.conj(beta) * np.exp(1j * theta) \
        * np.sinh(r)
    a2 = np.abs(at)**2
    return (1.0 / np.pi) * (4 * a2 - 1) * np.exp(-2 * a2)
