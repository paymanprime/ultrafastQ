# SPDX-License-Identifier: MIT
"""Stellar rank of the library's non-Gaussian states (Chabaud,
Markham, Grosshans, PRL 124, 063605, 2020).

The stellar rank counts the single-photon additions needed to prepare
a state from the Gaussian sector; it is invariant under Gaussian
UNITARIES (not channels: loss can only lower it or destroy purity)
and equals the polynomial degree of the core state: a pure state of
finite rank n is (polynomial of degree n in â†) × Gaussian. Hence:

* Gaussian states: rank 0.
* Fock |n⟩: rank n.
* Kitten D(α)|1⟩ and photon-subtracted/added squeezed vacuum S|1⟩:
  rank 1 (their Wigner polynomial degree is 2 = 2×rank).
* Genuine coherent-state superpositions (cats): rank ∞ — the stellar
  function of a finite CSS is a finite sum of exponentials with
  infinitely many zeros; cats sit at the top of the hierarchy and are
  only approximated by finite-rank states.

The structural classifier below reads these facts off the
SumOfGaussians representation: Wigner polynomial degree d on a single
Gaussian family ⇒ rank d/2; multiple distinct coherent components ⇒
rank ∞. It is exact for every state the Stage-1 core produces and is
enforced (including Gaussian-unitary invariance) in the tests.
"""

from __future__ import annotations

import numpy as np

from .states import SumOfGaussians


def stellar_rank_upper(state: SumOfGaussians,
                       tol: float = 1e-12) -> float:
    """Stellar rank read structurally from the LCoG representation:
    0 for Gaussian, poly_degree/2 for polynomial×(single Gaussian),
    inf for genuine multi-Gaussian superpositions (cats)."""
    comps = state.components
    # distinct Gaussian frames (mu real parts / sigma) present?
    keys = set()
    max_deg = 0
    for cp in comps:
        keys.add((tuple(np.round(np.real(cp.mu), 9)),
                  tuple(np.round(cp.sigma.ravel(), 9))))
        deg = 0
        if np.max(np.abs(cp.b)) > tol:
            deg = 1
        if np.max(np.abs(cp.M)) > tol:
            deg = 2
        max_deg = max(max_deg, deg)
        if np.max(np.abs(np.imag(cp.mu))) > tol:
            return float("inf")     # coherent cross terms: a CSS
    if len(keys) > 1:
        return float("inf")
    return max_deg / 2.0 if max_deg else 0.0


def stellar_hierarchy_table() -> dict:
    """Reference ranks of the canonical states (Chabaud et al.)."""
    return {
        "gaussian": 0,
        "fock_n": "n",
        "kitten": 1,
        "photon_subtracted_squeezed_vacuum": 1,
        "cat": float("inf"),
        "reference": "Chabaud-Markham-Grosshans PRL 124, 063605 "
        "(2020)",
    }
