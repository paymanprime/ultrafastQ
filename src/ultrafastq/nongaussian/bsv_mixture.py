# SPDX-License-Identifier: MIT
"""The bright-squeezed-vacuum mixture, formalized: lossy BSV as a
Gaussian mixture of pure squeezed-coherent states, with per-component
Kerr-induced Wigner negativity — the macroscopic regime handled at a
documented validity edge.

Rasputnyi et al. (Optica 13, 1232 (2026); arXiv:2512.17797 — PEER-REVIEWED, per
house rules) decompose the experimentally relevant lossy BSV as
ρ_BSV = ∫d²β P̃(β) |β, r⟩⟨β, r|: a mixture of pure squeezed coherent
states. This module provides the closed forms, in the library's
Var(vac) = ½ convention, for a BSV of source squeezing r₀ through
transmission T (anti-squeezed axis x):

    V_x = T·½e^{2r₀} + (1−T)/2,    V_p = T·½e^{−2r₀} + (1−T)/2,
    component squeezing   r_c = −½ ln(2 V_p),
    spread (x-quadrature) s²  = V_x − 1/(4 V_p)  (≥ 0 by uncertainty),

so that Σ_mixture = Σ_component + diag(s², 0) EXACTLY, and the
mixture purity is 1/(2√(V_x V_p)) — inversely proportional to the
product of quadrature uncertainties. These closed forms reproduce the
existing kerr_bsv.squeezed_coherent_mixture_decomposition to machine
precision (cross-module identity, test-enforced).

The Kerr physics at a small-scale exact demonstrator (qutip Fock
space): each PURE component develops Wigner negativity under Kerr
evolution and that negativity is LOSS-TOLERANT, while the β-averaged
MIXTURE suppresses it — the mechanism behind the statement (inherited
from the preprint, valid asymptotically at N ~ 10^12 where loss ~ 1/N
already halves purity) that macroscopic Wigner negativity is
unobservable for the mixture even though every component carries it.
The library demonstrates the ordering exactly at toy photon numbers
and DOCUMENTS, rather than simulates, the macroscopic limit — the
Stage-3 validity edge.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

ANCHOR_LABEL = "Optica 13, 1232 (2026); arXiv:2512.17797 (published)"


def bsv_mixture_decomposition(r0: float, transmission: float = 1.0
                              ) -> dict:
    """Closed-form squeezed-coherent mixture decomposition of lossy
    BSV (Var = ½ convention; anti-squeezed axis x)."""
    T = float(transmission)
    Vx = T * 0.5 * np.exp(2 * r0) + (1 - T) * 0.5
    Vp = T * 0.5 * np.exp(-2 * r0) + (1 - T) * 0.5
    r_c = -0.5 * np.log(2 * Vp)
    s2 = Vx - 1.0 / (4 * Vp)
    return {
        "component_squeezing": float(r_c),
        "spread_var_x": float(s2),
        "spread_var_beta": float(s2 / 2.0),
        "V_x": float(Vx),
        "V_p": float(Vp),
        "purity": float(0.5 / np.sqrt(Vx * Vp)),
        "mean_n": float((Vx + Vp - 1.0) / 2.0),
        "valid": bool(s2 >= -1e-12),
        "pure_limit": bool(abs(T - 1.0) < 1e-12),
        "anchored_to": ANCHOR_LABEL,
    }


def mixture_covariance_residual(dec: dict) -> float:
    """|Σ_mixture − (Σ_component + diag(s², 0))| — zero by
    construction; exposed as the machine-precision identity."""
    r_c, s2 = dec["component_squeezing"], dec["spread_var_x"]
    comp = np.diag([0.5 * np.exp(2 * r_c), 0.5 * np.exp(-2 * r_c)])
    mix = np.diag([dec["V_x"], dec["V_p"]])
    return float(np.max(np.abs(mix - (comp + np.diag([s2, 0.0])))))


def component_state(beta: float, component_r: float):
    """A pure squeezed-coherent mixture component as a Stage-1
    SumOfGaussians (β real: displacement along the anti-squeezed x
    axis)."""
    from .states import SumOfGaussians

    S = np.diag([np.exp(component_r), np.exp(-component_r)])
    return SumOfGaussians.vacuum().apply_symplectic(S).displace(
        np.array([np.sqrt(2) * float(beta), 0.0]))


def kerr_component_negativity(beta: float, component_r: float,
                              kerr_phase: float,
                              loss: Optional[float] = None,
                              dim: int = 60,
                              extent: float = 6.0,
                              n_grid: int = 121) -> dict:
    """Exact (Fock-space) Wigner minimum of a Kerr-evolved PURE
    mixture component, optionally through loss — the loss-tolerance
    demonstrator."""
    import qutip as qt

    U = (1j * kerr_phase * (qt.num(dim) ** 2)).expm()
    psi = (qt.displace(dim, float(beta))
           * qt.squeeze(dim, -component_r) * qt.basis(dim, 0)).unit()
    rho = qt.ket2dm(U * psi)
    if loss is not None and loss < 1.0:
        # the exact pure-loss channel by Kraus operators in Fock space (the same result as the dense two-mode
        # beam-splitter exponential)
        from scipy.special import gammaln
        eta = float(loss)
        R = rho.full()
        out = np.zeros_like(R)
        n = np.arange(dim)
        for k in range(dim):
            m = n[k:]                                  # input photon numbers n >= k
            amp = np.exp(0.5 * (gammaln(m + 1) - gammaln(k + 1) - gammaln(m - k + 1))
                         + 0.5 * (m - k) * np.log(eta) + 0.5 * k * np.log(1.0 - eta))
            K = np.zeros((dim, dim))
            K[m - k, m] = amp                          # |n-k><n|
            out += K @ R @ K.T
        rho = qt.Qobj(out)
    xv = np.linspace(-extent, extent, n_grid)
    W = qt.wigner(rho, xv, xv, g=np.sqrt(2))
    return {"wigner_min": float(W.min()),
            "negative": bool(W.min() < -1e-6)}


def kerr_mixture_negativity(r0: float, transmission: float,
                            kerr_phase: float, n_samples: int = 60,
                            dim: int = 60, extent: float = 6.0,
                            n_grid: int = 121,
                            rng: Optional[np.random.Generator] = None
                            ) -> dict:
    """Sampled Kerr-evolved MIXTURE Wigner minimum vs the pure
    component at β = 1: the suppression ratio demonstrating (at toy
    scale) why the mixture's macroscopic negativity is unobservable.
    """
    import qutip as qt

    rng = rng or np.random.default_rng(0)
    dec = bsv_mixture_decomposition(r0, transmission)
    r_c = dec["component_squeezing"]
    U = (1j * kerr_phase * (qt.num(dim) ** 2)).expm()
    sq = qt.squeeze(dim, -r_c)
    betas = rng.normal(0.0, np.sqrt(dec["spread_var_beta"]),
                       int(n_samples))
    rho = 0
    for b in betas:
        psi = (qt.displace(dim, float(b)) * sq
               * qt.basis(dim, 0)).unit()
        rho = rho + qt.ket2dm(U * psi) / len(betas)
    xv = np.linspace(-extent, extent, n_grid)
    wmin_mix = float(qt.wigner(rho, xv, xv, g=np.sqrt(2)).min())
    wmin_pure = kerr_component_negativity(1.0, r_c, kerr_phase,
                                          dim=dim, extent=extent,
                                          n_grid=n_grid)["wigner_min"]
    return {
        "wigner_min_mixture": wmin_mix,
        "wigner_min_pure_component": wmin_pure,
        "suppression_ratio": float(wmin_mix / wmin_pure)
        if wmin_pure < 0 else float("nan"),
        "decomposition": dec,
        "anchored_to": ANCHOR_LABEL,
        "note": "toy-scale exact demonstrator; the macroscopic "
        "N~1e12 statement is inherited from the preprint "
        "(documented validity edge)",
    }
