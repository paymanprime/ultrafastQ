# SPDX-License-Identifier: MIT
"""Gaussian harmonic state from the current operator's first and connected
second moments (second-order quantum-optical response of a many-electron
emitter).

For a field mode at frequency Ω coupled linearly to the current, the
emitted state to second order in the coupling ``g`` is Gaussian with
displacement ``α = −i g ⟨Ĵ(Ω)⟩`` and fluctuations set by the connected
correlations of the Slater determinant (Wick's theorem):
``n = g² ⟨Ĵ(Ω)†Ĵ(Ω)⟩_c = g² Tr[J̃†(1−ρ₀)J̃ρ₀]`` and
``m = g² ⟨Ĵ(Ω)Ĵ(Ω)⟩_c = g² Tr[J̃(1−ρ₀)J̃ρ₀]``, giving quadrature variances
``½ + n ± |m|`` along the axis set by ``arg m``; squeezing appears when
``|m| > n``.  A single independent electron has no connected part and
emits a coherent state.  When the second-order variances violate the
uncertainty principle (a symptom of the perturbative treatment at strong
coupling) the minimal isotropic noise is added and the result is flagged.
The route is the many-electron counterpart of the linearized transfer of
:func:`ultrafastq.experiment.harmonic_quantum_state` (Lange, Hansen,
Madsen, Phys. Rev. A 109, 033110 (2024); Lange and Madsen,
arXiv:2602.16454).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def gaussian_state_from_moments(alpha: complex, n: float, m: complex) -> dict:
    """Single-mode Gaussian state from a displacement and the normally
    ordered fluctuation moments ``n = <a-dagger a>_c`` and ``m = <a a>_c``.

    The single-mode face of :meth:`ultrafastq.gaussian_multimode.MultimodeGaussianState.from_moments`,
    which it calls: the Wick route of :func:`gaussian_state_from_correlations`,
    the exact many-body route of :func:`ultrafastq.theory.hubbard_quantum_state`,
    the cavity route and the connected-kernel route of
    :func:`ultrafastq.gaussian_multimode.joint_harmonic_state_from_kernel` all
    build their covariance in one place, so the engines cannot drift apart in
    their conventions.  When the second-order moments violate the uncertainty
    principle (``|m|² > n(n+1)``, which precedes an indefinite covariance at
    ``|m| > n + ½``) the builder adds the minimal isotropic noise that restores
    it and reports the amount in ``added_noise``.
    """
    from ..gaussian_multimode import MultimodeGaussianState

    n = float(n)
    m = complex(m)
    alpha = complex(alpha)
    st = MultimodeGaussianState.from_moments([alpha], [[n]], [[m]])
    cov = st.cov
    added = float(st.added_noise)
    ev = np.linalg.eigvalsh(cov)
    ev0 = max(float(ev[0]), 1e-300)
    return {"alpha": alpha, "n": n, "m": m, "cov": cov, "min_variance": float(ev[0]), "max_variance": float(ev[1]),
            "squeezed": bool(ev[0] < 0.5 - 1e-12), "squeezing_db": float(-10 * np.log10(2 * ev0)), "added_noise": float(added),
            "physical_without_noise": bool(added == 0.0), "second_order_small": bool(n + abs(m) < 0.25),
            "mean_photons": float(abs(alpha) ** 2 + n)}


def gaussian_state_from_correlations(J_mean: complex, J_tilde: np.ndarray, rho0: np.ndarray, coupling: float,
                                     pair_sum_ordered: Optional[complex] = None) -> dict:
    """Wick route: the connected moments of a Slater determinant, then the
    shared builder.

    ``n = g² tr[J̃†(1−ρ₀)J̃ρ₀]`` is the unordered double integral of the
    connected correlation; the pair moment of the emitted mode is the double
    integral of the *time-ordered* correlator with the factor ``(−i)²``,
    ``m = −g² Σ_{kj} e^{iΩ(t_k+t_j)} C_T(t_k,t_j)``, which the chain
    propagation accumulates as ``pair_sum_ordered`` (see
    :meth:`ultrafastq.media.SSHChain.response`).  Without it the unordered
    ``tr[J̃(1−ρ₀)J̃ρ₀]`` is used and the result is marked
    ``pair_moment="unordered"`` (an O(1) error of the squeezing magnitude,
    fixed against the exact emitter–mode oracle)."""
    one_minus = np.eye(rho0.shape[0]) - rho0
    n = float(np.real(np.trace(J_tilde.conj().T @ one_minus @ J_tilde @ rho0))) * coupling**2
    if pair_sum_ordered is None:
        m = -complex(np.trace(J_tilde @ one_minus @ J_tilde @ rho0)) * coupling**2
        ordered = "unordered"
    else:
        m = -complex(pair_sum_ordered) * coupling**2
        ordered = "time-ordered"
    out = gaussian_state_from_moments(-1j * coupling * complex(J_mean), n, m)
    out["pair_moment"] = ordered
    return out


def harmonic_state_from_current(resp: dict, coupling: float = 1e-3, indices: Optional[Sequence[int]] = None) -> dict:
    """Gaussian state of every mode on the frequency grid of a chain response
    computed with ``keep_correlations=True``."""
    if "J_tilde" not in resp:
        raise ValueError("run the chain response with keep_correlations=True")
    idx = range(len(resp["omega_grid"])) if indices is None else indices
    pso = resp.get("pair_sum_ordered")
    states = [gaussian_state_from_correlations(resp["J_mean"][i], resp["J_tilde"][i], resp["rho0"], coupling,
                                               None if pso is None else pso[i]) for i in idx]
    om = np.asarray(resp["omega_grid"])[list(idx)]
    return {"omega": om, "states": states, "min_variance": np.array([s["min_variance"] for s in states]),
            "max_variance": np.array([s["max_variance"] for s in states]), "n": np.array([s["n"] for s in states]),
            "abs_m": np.array([abs(s["m"]) for s in states]), "alpha": np.array([s["alpha"] for s in states]),
            "coupling": coupling, "added_noise": np.array([s["added_noise"] for s in states]),
            "scope": "second-order (Gaussian) quantum-optical response from the connected current correlations of a Slater determinant; linearized emission, provisional"}


def squeezing_spectrum(chain, E0: float, omega: float, omega_grid: np.ndarray, coupling: float = 1e-3, gap_window: float = 0.015, **kw) -> dict:
    """Minimum quadrature variance versus emitted frequency for a chain; ``min_variance_near_gap`` is the minimum within
    ``gap_window`` of the band-gap frequency (the value at the single nearest grid point sits on fine structure and is
    reported separately); ``"drive"`` records the field it was driven with."""
    resp = chain.response(E0, omega, keep_correlations=True, omega_grid=np.asarray(omega_grid, float), **kw)
    st = harmonic_state_from_current(resp, coupling)
    gap = chain.band_gap()
    i_gap = int(np.argmin(np.abs(st["omega"] - gap)))
    i_min = int(np.argmin(st["min_variance"]))
    near = np.abs(st["omega"] - gap) <= gap_window
    v_near = float(st["min_variance"][near].min()) if np.any(near) else float(st["min_variance"][i_gap])
    drive = {"E0": float(E0), "omega": float(omega), **{k: float(v) for k, v in kw.items() if k in ("n_cycles", "pts_per_cycle")}}
    return {**st, "gap": gap, "min_variance_at_gap": float(st["min_variance"][i_gap]), "min_variance_near_gap": v_near,
            "omega_of_minimum": float(st["omega"][i_min]), "spectrum": resp["spectrum"], "harmonics": resp["harmonics"], "response": resp,
            "drive": drive}


def phase_discrimination(n_cells_list: Sequence[int], v_top: float, w_top: float, E0: float, omega: float,
                         omega_grid: np.ndarray, coupling: float = 1e-3, **kw) -> dict:
    """Contrast between the topological (v_top < w_top) and trivial (hoppings
    swapped) phases of the SSH chain versus chain length: spectral contrast
    (log-ratio of the low-order harmonic yields) and squeezing contrast
    (difference of the minimum variance at the band-gap frequency)."""
    from ..media.finite_chain import SSHChain
    from ..media.sbe_multiband import harmonic_yields
    rows = []
    for N in n_cells_list:
        out = {}
        for label, (v, w) in (("topological", (v_top, w_top)), ("trivial", (w_top, v_top))):
            ch = SSHChain(n_cells=int(N), v=v, w=w, **{k: kw[k] for k in ("a", "intracell_offset", "onsite") if k in kw})
            run_kw = {k: val for k, val in kw.items() if k not in ("a", "intracell_offset", "onsite")}
            sq = squeezing_spectrum(ch, E0, omega, omega_grid, coupling, **run_kw)
            y = harmonic_yields({"harmonics": sq["harmonics"], "spectrum": sq["spectrum"]}, (1, 3, 5))
            out[label] = {"yields": y, "vmin_gap": sq["min_variance_near_gap"], "vmin_overall": float(np.min(sq["min_variance"])),
                          "edge": ch.edge_states()["n_edge"]}
        spec_contrast = float(np.log10(out["topological"]["yields"][3] / max(out["trivial"]["yields"][3], 1e-300)))
        rows.append({"n_cells": int(N), "spectral_contrast_log10_H3": spec_contrast,
                     "squeezing_contrast": float(out["trivial"]["vmin_gap"] - out["topological"]["vmin_gap"]),
                     "vmin_gap_topological": out["topological"]["vmin_gap"], "vmin_gap_trivial": out["trivial"]["vmin_gap"],
                     "n_edge_topological": out["topological"]["edge"], "n_edge_trivial": out["trivial"]["edge"]})
    return {"rows": rows, "scope": "independent electrons; second-order Gaussian response; contrasts at fixed coupling"}
