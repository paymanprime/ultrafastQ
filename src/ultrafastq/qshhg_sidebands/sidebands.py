# SPDX-License-Identifier: MIT
"""QSHHG sideband entanglement engine.

Quantum-seeded HHG: a strong CLASSICAL pump drives the emitter while a
weak PERTURBATIVE QUANTUM mode (squeezed vacuum / BSV at ω_p) seeds
the process, opening sidebands at ``q ω ± ω_p``. Closed-form theory:
Boroumand, Thorpe, Bart, Wang, Purschke, Vampa & Brabec,
"Quantum engineering of high harmonic generation"
(arXiv:2505.22536, 2025 — PREPRINT, flagged per house convention).
Experimental benchmark: Lemieux et al., "Photon bunching in
high-harmonic emission controlled by quantum light", Nature Photonics
19, 767 (2025) — PEER-REVIEWED: ZnO harmonic sidebands perturbed by
BSV show SUPER-BUNCHED statistics.

The channel structure, implemented exactly at the Gaussian level:

* LOWER sidebands (q ω − ω_p): pump photons split into a sideband
  photon AND a seed photon — a TWO-MODE-SQUEEZING channel
  ``exp[r_k(s† b_k† − h.c.)]``: creates seed–sideband EPR entanglement
  and nonclassicality EVEN FROM A VACUUM SEED.
* UPPER sidebands (q ω + ω_p): a seed photon is up-converted — a
  BEAM-SPLITTER channel ``exp[θ_k(s† b_k − h.c.)]``: TRANSFERS the
  seed statistics to the sideband; with a vacuum seed nothing happens
  (passive optics on vacuum = vacuum) — the Boroumand condition for
  non-classical sidebands made sharp: the conversion channel requires
  a nonclassical seed, the pair channel does not.

* :func:`sideband_modes` — build the (seed + K sidebands) multimode
  Gaussian state from the channel list, perturbation gain, and
  per-sideband pump weights.
* :func:`multimode_entanglement` — log-negativity table (seed vs all,
  each sideband vs rest) + Duan–Simon per seed–sideband pair.
* :func:`projective_state_engineering` — measurement-based state
  engineering: exact Gaussian HOMODYNE conditioning on any mode
  (measurement-induced squeezing of the partners), and Fock HERALDING
  on a lower sideband (vacuum-seed pair = exact TMSV ladder: heralding
  n projects the seed onto a loss-smeared Fock state, Q = −η).
* :func:`sideband_g2_cascade` — the exact super-bunching law for an
  m-photon sideband of an M-mode single-quadrature seed:
  ``g²_m = Γ(M/2+2m)Γ(M/2) / Γ(M/2+m)²`` — M = 1: 3, 105/9, 46.2, …
  (the Lemieux super-bunched comb; g² ≥ 2 for M ≤ 2, with equality only
  at M = 2, m = 1, where g²_1 = 1 + 2/M is thermal, and growing with the
  mixing order).

Reuses: multimode Gaussian machinery (two-mode squeezers,
beamsplitters, log-negativity), :func:`duan_simon_criterion` and the
twin-beam heralding ladder from :mod:`ultrafastq.hhg_click_statistics`,
and :func:`gaussian_photon_statistics` for sideband statistics.

SCOPE: this is a STRUCTURAL model. The channel network (two-mode squeezers
for lower sidebands, beam splitters for upper sidebands, pump weights) fixes
the symplectic form of the seed+sideband state; the conversion gain
``perturbation_gain`` and the seed squeezing are inputs, not derived from a
dipole response, a medium density or an interaction length. Outputs carry
``"model_scope"`` and ``"magnitude_provenance"``.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.special import gammaln

from ..gaussian_multimode import (
    MultimodeGaussianState,
    beamsplitter_symplectic,
    two_mode_squeezer_symplectic,
)

# ---------------------------------------------------------------------------
# the seed + sideband network
# ---------------------------------------------------------------------------

def sideband_modes(
    perturbation_gain: float,
    orders: Sequence[int] = (11, 13, 15),
    kinds: Optional[Sequence[str]] = None,
    pump_weights: Optional[Sequence[float]] = None,
    seed_r: float = 0.0,
    seed_phi: float = 0.0,
    omega: float = 0.057,
    seed_omega_ratio: float = 0.5,
) -> dict:
    """Seed + sideband multimode Gaussian state from the QSHHG channels.

    Mode 0 is the seed (squeezed vacuum ``seed_r``); modes 1..K the
    sidebands of the listed harmonic ``orders``. ``kinds[k]`` ∈
    {"lower", "upper"}: lower → TMS coupling ``r_k = gain·w_k``;
    upper → BS coupling ``θ_k = gain·w_k`` (w_k = normalized pump
    weights, default equal). Frequencies: ``q ω ∓/± ω_p`` with
    ω_p = seed_omega_ratio·ω.

    Returns
    -------
    dict
        ``"state"``, ``"frequencies"``, ``"kinds"``, ``"couplings"``.
    """
    q = np.asarray(orders, dtype=float)
    K = len(q)
    kinds = list(kinds) if kinds is not None else ["lower"] * K
    if len(kinds) != K:
        raise ValueError("kinds must match orders")
    w = (np.ones(K) if pump_weights is None
         else np.asarray(pump_weights, dtype=float))
    w = w / np.abs(w).max()
    st = MultimodeGaussianState.vacuum(K + 1)
    if seed_r != 0.0:
        from ..gaussian_multimode import squeezer_symplectic

        rs = [0.0] * (K + 1)
        rs[0] = seed_r
        ph = [0.0] * (K + 1)
        ph[0] = seed_phi
        st = st.apply_symplectic(squeezer_symplectic(rs, ph))
    couplings = perturbation_gain * w
    om_p = seed_omega_ratio * omega
    freqs = []
    for k, (kind, g) in enumerate(zip(kinds, couplings)):
        if kind == "lower":
            st = st.apply_symplectic(
                two_mode_squeezer_symplectic(K + 1, 0, k + 1, g))
            freqs.append(q[k] * omega - om_p)
        elif kind == "upper":
            st = st.apply_symplectic(
                beamsplitter_symplectic(K + 1, 0, k + 1, g))
            freqs.append(q[k] * omega + om_p)
        else:
            raise ValueError("kind must be 'lower' or 'upper'")
    from ..modes import Mode
    st.modes = (Mode("frequency", "seed", center=float(om_p)),) + tuple(
        Mode("frequency", int(q[k]), center=float(freqs[k]), meta={"kind": kinds[k]}) for k in range(K))
    return {
        "state": st,
        "frequencies": np.array(freqs),
        "kinds": kinds,
        "couplings": couplings,
        "seed_omega": float(om_p),
        "provenance": "preprint:arXiv-2505.22536 (channel structure)",
        "model_scope": "structural: channel network fixes the symplectic form; "
                       "perturbation_gain and seed_r are inputs",
        "magnitude_provenance": "input: perturbation_gain, seed_r, pump_weights",
    }


def multimode_entanglement(state: MultimodeGaussianState) -> dict:
    """Entanglement table of the seed + sideband network.

    Log-negativity of (seed | all sidebands) and of every
    (sideband_k | rest); Duan–Simon value for each seed–sideband pair
    (violated ⇒ EPR-entangled pair).
    """
    from ..hhg_click_statistics import duan_simon_criterion

    n = state.n_modes
    en_seed = state.log_negativity([0])
    en_side = [state.log_negativity([k]) for k in range(1, n)]
    ds = []
    for k in range(1, n):
        pair = state.reduced([0, k])
        ds.append(duan_simon_criterion(pair.cov))
    return {
        "logneg_seed_vs_sidebands": float(en_seed),
        "logneg_sideband_vs_rest": np.array(en_side),
        "duan_simon_pairs": ds,
        "purity": float(state.purity),
    }


# ---------------------------------------------------------------------------
# measurement-based state engineering
# ---------------------------------------------------------------------------

def _condition_homodyne(state: MultimodeGaussianState, mode: int,
                        theta: float = 0.0) -> MultimodeGaussianState:
    """Exact Gaussian conditioning on a homodyne measurement of
    quadrature X_θ of one mode (outcome-independent conditional
    covariance; conditional means set at the zero outcome)."""
    n = state.n_modes
    keep = [k for k in range(n) if k != mode]
    ia = np.concatenate([[2 * k, 2 * k + 1] for k in keep])
    ib = np.array([2 * mode, 2 * mode + 1])
    V = state.cov
    A = V[np.ix_(ia, ia)]
    B = V[np.ix_(ib, ib)]
    C = V[np.ix_(ia, ib)]
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, s], [-s, c]])
    Brot = R @ B @ R.T
    Crot = C @ R.T
    P = np.diag([1.0, 0.0])
    cond = A - Crot @ P @ np.linalg.pinv(P @ Brot @ P,
                                         rcond=1e-12) @ P @ Crot.T
    mean = state.mean[ia]
    return MultimodeGaussianState(mean, cond)


def projective_state_engineering(
    network: dict,
    measurement: str = "homodyne_seed",
    theta: float = 0.0,
    herald_sideband: int = 1,
    herald_n: int = 1,
    eta: float = 1.0,
    n_max: int = 40,
) -> dict:
    """Engineer nonclassical states by measuring part of the network.

    ``"homodyne_seed"`` — exact Gaussian conditioning on the seed
    quadrature X_θ: for TMS-coupled (lower) sidebands the conditional
    sideband variance drops BELOW VACUUM (measurement-induced
    squeezing). ``"homodyne_sideband"`` — the converse, conditioning
    on sideband ``herald_sideband``. ``"fock_herald"`` — photon-number
    heralding on a LOWER sideband of a vacuum-seed network: the
    seed–sideband pair is an exact TMSV, so heralding n projects the
    seed onto a loss-smeared Fock state with the exact ladder
    Q = −η (delegates to
    :func:`ultrafastq.hhg_click_statistics.heralded_interorder_stats`).
    The pair is a TMSV only when no other sideband is coupled and the
    seed starts in vacuum; the reduced seed–sideband state is compared
    with the TMSV of the sideband's coupling, and any other network
    raises ``ValueError``.
    For such a network and n ≤ 1,
    :func:`ultrafastq.qed.harmonic_conditioning.condition_on_harmonic`
    on ``state.reduced([0, k])`` gives the heralded seed exactly (η = 1).
    """
    st = network["state"]
    if measurement == "homodyne_seed":
        out = _condition_homodyne(st, 0, theta)
        variances = np.array([np.linalg.eigvalsh(
            out.cov[2 * k:2 * k + 2, 2 * k:2 * k + 2])[0]
            for k in range(out.n_modes)])
        return {
            "conditional_state": out,
            "min_variances": variances,
            "measurement_induced_squeezing": bool(
                variances.min() < 0.5 - 1e-9),
        }
    if measurement == "homodyne_sideband":
        out = _condition_homodyne(st, herald_sideband, theta)
        v_seed = float(np.linalg.eigvalsh(out.cov[0:2, 0:2])[0])
        return {
            "conditional_state": out,
            "seed_min_variance": v_seed,
            "measurement_induced_squeezing": bool(v_seed < 0.5 - 1e-9),
        }
    if measurement == "fock_herald":
        from ..hhg_click_statistics import heralded_interorder_stats

        k = herald_sideband - 1
        if network["kinds"][k] != "lower":
            raise ValueError("Fock heralding needs a lower (TMS) "
                             "sideband")
        r_k = float(network["couplings"][k])
        pair = st.reduced([0, herald_sideband])
        tmsv = MultimodeGaussianState.vacuum(2).apply_symplectic(
            two_mode_squeezer_symplectic(2, 0, 1, r_k))
        if not (np.allclose(pair.cov, tmsv.cov, atol=1e-9)
                and np.allclose(pair.mean, 0.0, atol=1e-9)):
            others = [j + 1 for j, c in enumerate(network["couplings"])
                      if j != k and abs(float(c)) > 0.0]
            why = (f"this network also couples sidebands {others}"
                   if others else "this network's seed is not in vacuum")
            raise ValueError(
                "Fock heralding is exact when the seed-sideband pair is a "
                "two-mode squeezed vacuum (a vacuum seed and no other "
                f"coupled sideband); {why}. For herald_n <= 1 use "
                "qed.harmonic_conditioning.condition_on_harmonic on "
                "state.reduced([0, herald_sideband]).")
        her = heralded_interorder_stats(r_k, herald_n, eta_a=eta,
                                        eta_b=1.0, n_max=n_max)
        return {
            "seed_p_conditional": her["p_conditional"],
            "seed_mandel_q": her["mandel_q"],
            "seed_g2": her["g2"],
            "herald_probability": her["herald_probability"],
        }
    raise ValueError("unknown measurement")


# ---------------------------------------------------------------------------
# the super-bunching cascade (Lemieux anchor)
# ---------------------------------------------------------------------------

def sideband_g2_cascade(orders_m: Sequence[int],
                        n_modes: float = 1.0) -> dict:
    """Exact g² of the m-photon-mixing sideband of an M-mode
    single-quadrature (BSV) seed.

    Sideband intensity ∝ S^m with S ~ χ²_M (the seed's squeezed quadrature power): ``g²_m = Γ(M/2+2m)Γ(M/2)/Γ(M/2+m)²``.
    M = 1: g² = 3, 105/9 ≈ 11.67, 46.2, … — the SUPER-BUNCHED sideband comb (Lemieux et al., Nature Photonics 19, 767
    (2025), peer-reviewed): at least thermal (g² ≥ 2) for M ≤ 2, with equality only at M = 2, m = 1 (``g²_1 = 1 +
    2/M``), and growing steeply with the mixing order m. ``"super_bunched"`` is the strict ``g² > 2``, so it is False at
    M = 2, m = 1.
    """
    m = np.asarray(orders_m, dtype=int)
    M = float(n_modes)
    h = M / 2.0
    g2 = np.exp(gammaln(h + 2 * m) + gammaln(h) - 2 * gammaln(h + m))
    return {
        "orders_m": m,
        "g2": g2,
        "n_modes": M,
        "super_bunched": g2 > 2.0,
    }
