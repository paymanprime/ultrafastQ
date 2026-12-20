# SPDX-License-Identifier: MIT
"""Multipartite structure of Gaussian combs.

"Every single-mode-vs-rest bipartition is entangled" is automatic for a
pure state built from one squeezed supermode distributed over N modes by a
passive network, and says nothing about how many independent squeezers the
state contains.  This module quantifies the structure with quantities that
distinguish the two situations:

* the number of **squeezed supermodes** — the Bloch–Messiah rank of the
  state (for a pure state: the number of covariance eigenvalues below the
  vacuum value 1/2 by more than a threshold; for a mixed state: the
  squeezers of the Williamson symplectic);
* the log-negativity of **every** bipartition (enumerated for N ≤ 12);
* for a single squeezed supermode, the closed form
  ``E_N(A|B) = E_N^{BS}(r, w_A)`` of one squeezer split by a beam splitter
  of transmissivity ``w_A = Σ_{q∈A} |u_q|²`` — if the comb's bipartition
  negativities all follow it, the entanglement is that of one squeezer;
* genuine multipartite entanglement in the pure-state sense (a pure state
  is genuinely multipartite entangled iff every bipartition is entangled);
  for mixed states the flag is not claimed.

The classification string names the structure ("one squeezed supermode
distributed by a passive network", "k independent squeezers", ...); the
word "massive" is not used.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from .core import (
    MultimodeGaussianState,
    beamsplitter_symplectic,
    bloch_messiah,
    squeezer_symplectic,
    symplectic_eigenvalues,
    williamson,
)


def single_squeezer_bipartition_negativity(r: float, w_A: float) -> float:
    """Log-negativity across (A|B) of one squeezed supermode (parameter r)
    whose weight fraction on side A is ``w_A`` — a squeezed vacuum split by
    a beam splitter of transmissivity ``w_A``; all other modes are vacuum
    and factor out."""
    w_A = float(np.clip(w_A, 0.0, 1.0))
    st = MultimodeGaussianState.vacuum(2)
    st = st.apply_symplectic(squeezer_symplectic([float(r), 0.0]))
    st = st.apply_symplectic(beamsplitter_symplectic(2, 0, 1, float(np.arccos(np.sqrt(w_A)))))
    return float(st.log_negativity([0]))


def squeezed_supermodes(state: MultimodeGaussianState, threshold: float = 1e-6) -> dict[str, Any]:
    """Squeezing parameters and mode vectors of the state's squeezers.

    Pure state: the covariance eigenvalues come in pairs ``e^{±2r_k}/2``;
    each eigenvalue below ``(1 − threshold)/2`` is a squeezed quadrature
    with ``r_k = −½ ln(2λ)`` and eigenvector ``u`` (a direction in the
    2N-dimensional phase space).  The mode weights of the supermode are
    ``w_q = u_{x_q}² + u_{p_q}²``.  Mixed state: Williamson
    ``σ = S D Sᵀ`` and the Bloch–Messiah squeezers of ``S``.
    """
    cov = np.asarray(state.cov, dtype=float)
    n = cov.shape[0] // 2
    nu = symplectic_eigenvalues(cov)
    pure = bool(np.allclose(nu, 0.5, atol=1e-6))
    if pure:
        ev, vec = np.linalg.eigh(cov)
        sq = ev < 0.5 * (1.0 - threshold)
        rs = -0.5 * np.log(2.0 * ev[sq])
        order = np.argsort(rs)[::-1]
        rs = rs[order]
        vecs = vec[:, sq][:, order]
        weights = np.array([[v[2 * q] ** 2 + v[2 * q + 1] ** 2 for q in range(n)]
                            for v in vecs.T])
    else:
        S, _ = williamson(cov)
        _, D, _ = bloch_messiah(S)          # D = diag(e^{r_1}, e^{-r_1}, ...)
        rs_all = np.abs(np.log(np.diag(np.asarray(D, dtype=float))[0::2]))
        rs = np.sort(rs_all[rs_all > threshold])[::-1]
        weights = None
    return {"r": np.asarray(rs, dtype=float), "n_squeezed": int(len(rs)),
            "mode_weights": weights, "pure": pure,
            "symplectic_eigenvalues": nu}


def multipartite_structure(state: MultimodeGaussianState, threshold: float = 1e-6,
                           entangled_tol: float = 1e-9,
                           max_modes_enumerate: int = 12) -> dict[str, Any]:
    """Multipartite structure of a Gaussian comb.

    Returns
    -------
    dict
        ``"n_modes"``, ``"pure"``, ``"n_squeezed_supermodes"``,
        ``"supermode_r"`` (descending), ``"bipartitions"`` — mapping
        ``frozenset(A) -> E_N(A|B)`` for every bipartition with mode 0 in A
        (all of them when ``n_modes <= max_modes_enumerate``, otherwise the
        one-vs-rest set), ``"one_vs_rest"`` (array over modes),
        ``"all_bipartitions_entangled"``, ``"genuine_multipartite"``
        (pure and all bipartitions entangled; ``None`` for mixed states),
        ``"single_squeezer_max_deviation"`` — for one squeezed supermode,
        the largest deviation of any bipartition's E_N from the
        one-squeezer closed form (``None`` otherwise),
        ``"resource_count"`` — number of squeezers needed to synthesize the
        state, and ``"classification"`` — a one-line structural
        description.
    """
    n = state.n_modes
    sm = squeezed_supermodes(state, threshold)
    n_sq = sm["n_squeezed"]
    modes = list(range(n))
    parts = []
    if n <= max_modes_enumerate:
        for k in range(0, n - 1):
            for rest in combinations(modes[1:], k):
                parts.append(frozenset((0,) + rest))
    else:
        parts = [frozenset([m]) for m in modes]
    bip = {}
    for A in parts:
        bip[A] = float(state.log_negativity(sorted(A)))
    one_vs_rest = np.array([float(state.log_negativity([m])) for m in modes])
    all_ent = bool(all(v > entangled_tol for v in bip.values()) and np.all(one_vs_rest > entangled_tol))
    gme = (bool(sm["pure"] and all_ent)) if sm["pure"] else None
    dev = None
    if n_sq == 1 and sm["mode_weights"] is not None:
        r, w = float(sm["r"][0]), sm["mode_weights"][0]
        devs = []
        for A, e in bip.items():
            wA = float(sum(w[q] for q in A))
            devs.append(abs(e - single_squeezer_bipartition_negativity(r, wA)))
        for m in modes:
            devs.append(abs(one_vs_rest[m] - single_squeezer_bipartition_negativity(r, float(w[m]))))
        dev = float(max(devs)) if devs else 0.0
    if n_sq == 0:
        cls = "no squeezing: product of coherent/thermal modes (separable)"
    elif n_sq == 1:
        cls = ("one squeezed supermode distributed over %d modes by a passive network: "
               "every bipartition entangled%s, but the resource is a single squeezer"
               % (n, " (genuine multipartite, pure)" if gme else ""))
        if dev is not None and dev > 1e-6:
            cls += " [bipartition negativities deviate from the one-squeezer form by %.2e]" % dev
    else:
        cls = ("%d squeezed supermodes over %d modes: %s"
               % (n_sq, n, "every bipartition entangled" if all_ent
                  else "not every bipartition entangled (separable cuts exist)"))
    return {"n_modes": n, "pure": sm["pure"], "n_squeezed_supermodes": n_sq,
            "supermode_r": sm["r"], "supermode_weights": sm["mode_weights"],
            "bipartitions": bip, "one_vs_rest": one_vs_rest,
            "all_bipartitions_entangled": all_ent, "genuine_multipartite": gme,
            "single_squeezer_max_deviation": dev, "resource_count": n_sq,
            "classification": cls}
