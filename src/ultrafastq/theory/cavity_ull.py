# SPDX-License-Identifier: MIT
"""One-sided cavity mode driven by the current fluctuations of a solid.

Ilin, Solntsev and Iorsh (arXiv:2604.20388) write a universal
Lindblad-type equation for the joint photon–matter density matrix in a
weak-correlation expansion and rotate the photon space onto the driving
laser, which separates the problem into a classically pumped lattice and a
photonic vacuum.  The field then evolves under the material's
current–current fluctuations, and no separate Kerr term is needed: in the
mesoscopic regime the genuine quantum Kerr contribution is higher order in
the light–matter coupling.

For a single cavity mode at frequency ``Ω`` with one-sided output coupling
``κ`` the Gaussian moments obey

    dα/dt = −(κ/2)α − i g ⟨J(t)⟩ e^{iΩt} ,
    dn/dt = −κ n + g² (emission rate) ,
    dm/dt = −κ m + g² (anomalous rate) ,

so integrating over the pulse inserts the cavity memory kernel
``e^{−κ(T−t)/2}`` into exactly the integrals the free-space route already
performs:

    α = −i g ∫dt K(t) ⟨J(t)⟩ e^{iΩt} ,
    n = g² ∫∫dt dt′ K(t)K(t′) C(t,t′) e^{−iΩ(t−t′)} ,
    m = g² ∫∫dt dt′ K(t)K(t′) C(t,t′) e^{+iΩ(t+t′)} ,   K(t) = e^{−κ(T−t)/2} .

Setting ``κ = 0`` makes ``K ≡ 1`` and returns the free-space state of
:func:`ultrafastq.theory.hubbard_quantum_state`, which is the identity the
cross-check enforces.  The output field of a one-sided cavity follows from
input–output, ``a_out = √κ a``, so the emitted flux is ``κ n``.  Because
the state is accumulated over a finite pulse rather than in a steady
state, opening the cavity does not give a ``1/κ`` Purcell law: the stored
population falls as ``κ`` grows and saturates once the cavity memory
``2/κ`` drops below the memory of the current correlation, while the
emitted flux rises monotonically.

Input is a time-domain connected correlation ``C(t,t′)`` — the object
:func:`ultrafastq.theory.hubbard_current_correlation` returns — so the
cavity sits on top of any medium that can supply one.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..numerics import quadrature


def cavity_kernel(t: np.ndarray, kappa: float) -> np.ndarray:
    """Cavity memory kernel ``K(t) = exp(−κ(T−t)/2)`` over the pulse; unity
    for ``κ = 0``."""
    t = np.asarray(t, float)
    return np.exp(-0.5 * float(kappa) * (t[-1] - t))


def cavity_ull_state(corr: dict, Omega: float, kappa: float = 0.0, coupling: float = 1e-3, allow_aliased: bool = False) -> dict:
    """Gaussian state of a one-sided cavity mode fed by the current
    fluctuations in ``corr``.

    ``corr`` is the output of
    :func:`ultrafastq.theory.hubbard_current_correlation` (keys ``t``,
    ``J_mean``, ``C``); ``Omega`` must lie below 0.8 x the Nyquist frequency
    of its retained grid (``corr["nyquist_omega"]``), otherwise the Fourier
    sums alias and a ``ValueError`` is raised."""
    from ..qed import gaussian_state_from_moments
    from .hubbard_hhg import _check_frequencies
    _check_frequencies(corr, np.array([float(Omega)]), 0.8, allow_aliased, "cavity_ull_state")
    t = np.asarray(corr["t"], float)
    C = np.asarray(corr["C"])
    Jm = np.asarray(corr["J_mean"])
    K = cavity_kernel(t, kappa)
    dt = float(t[1] - t[0])
    e = np.exp(1j * float(Omega) * t)
    alpha = -1j * float(coupling) * complex(np.trapezoid(K * Jm * e, t))
    wq = quadrature.weights(t)                     # numerics.quadrature: the shared trapezoid rule
    memory = float("inf") if float(kappa) == 0.0 else 2.0 / float(kappa)
    ke = K * e * wq
    n = coupling**2 * complex(ke.conj() @ C @ ke)
    CT = np.tril(C, -1)
    CT = CT + CT.T + np.diag(np.diag(C))          # time-ordered correlator for the pair moment
    m = -coupling**2 * complex(ke @ CT @ ke)
    st = gaussian_state_from_moments(alpha, float(np.real(n)), m)
    n_out = float(kappa) * st["mean_photons"]
    return {**st, "Omega": float(Omega), "kappa": float(kappa), "coupling": float(coupling),
            "intracavity_photons": st["mean_photons"], "output_flux": n_out,
            "kernel_weight": float(np.trapezoid(K, t) / (t[-1] - t[0])),
            "free_space": bool(float(kappa) == 0.0),
            "dt_retained": dt, "kernel_memory": memory, "kernel_points": float(memory / dt),
            "kernel_resolved": bool(memory / dt >= 4.0),
            "scope": ("one-sided cavity mode fed by a time-domain connected current correlation; the cavity enters as "
                      "the memory kernel exp(-kappa (T - t)/2) inside the same integrals as the free-space route, so "
                      "kappa = 0 returns that route exactly. Single mode, no cavity-induced back-action on the matter, "
                      "and no Kerr term, which is higher order in the coupling in this regime. The cavity memory 2/kappa "
                      "must be resolved by the retained correlation grid (kernel_points = (2/kappa)/dt, kernel_resolved "
                      "at four samples); the frequency guard alone does not ensure it, and the absolute moments of the "
                      "double Fourier integral are converged only on a grid checked with theory.hubbard_convergence")}


def cavity_purcell_scan(corr: dict, Omega: float, kappas: Sequence[float], coupling: float = 1e-3) -> dict:
    """Intracavity population and output flux against the output coupling.

    The stored population falls as the cavity is opened and saturates once
    the cavity memory drops below the memory of the correlation, while the
    emitted flux rises: the trade the cavity makes over a finite pulse.  The
    trends are evaluated on the couplings whose memory the correlation grid
    resolves (``kernel_resolved``); an unresolved kernel is carried in the
    rows and reported through ``all_resolved`` but excluded from the flags."""
    rows = [cavity_ull_state(corr, Omega, float(k), coupling) for k in kappas]
    ks = np.asarray(kappas, float)
    n = np.array([r["intracavity_photons"] for r in rows])
    keep = np.array([bool(r["kernel_resolved"]) for r in rows])
    return {"kappa": ks, "intracavity_photons": n, "output_flux": np.array([r["output_flux"] for r in rows]),
            "min_variance": np.array([r["min_variance"] for r in rows]),
            "g2": np.array([1.0 + (0.5 * np.trace(np.asarray(r["cov"]) @ np.asarray(r["cov"])) - 0.25
                                   + 2.0 * np.asarray([r["alpha"].real, r["alpha"].imag])
                                   @ (np.asarray(r["cov"]) @ np.asarray([r["alpha"].real, r["alpha"].imag]))
                                   - r["mean_photons"]) / max(r["mean_photons"], 1e-300) ** 2 for r in rows]),
            "monotone_decreasing": bool(np.all(np.diff(n[keep]) <= 1e-12)),
            "flux_increasing": bool(np.all(np.diff(np.array([r["output_flux"] for r in rows])[keep]) > 0)),
            "kernel_points": np.array([r["kernel_points"] for r in rows]), "resolved": keep,
            "all_resolved": bool(np.all(keep)), "n_resolved": int(np.count_nonzero(keep)), "rows": rows,
            "scope": ("scan of the output coupling at fixed drive over a finite pulse, so there is no steady state and "
                      "no 1/kappa Purcell law: the stored population falls and saturates once the cavity memory drops "
                      "below the memory of the current correlation, while the emitted flux rises; the trends are read "
                      "on the couplings whose memory the retained grid resolves")}
