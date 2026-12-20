# SPDX-License-Identifier: MIT
"""Chiral-only harmonic channels under a fluctuating field component.

A synthetic chiral field (``symmetry.improper``) has channels that its improper dynamical symmetries forbid to
achiral media. Only a chiral medium emits there, with an amplitude proportional to its enantiomeric excess. A quantum
component of the driver fluctuates shot by shot. This module asks which chiral-only channels survive the fluctuation,
and which the fluctuation opens to achiral media, where it becomes a background to the chiral signal.

**Amplitude and phase noise protect every channel.** A component (m, eps_m) whose complex amplitude fluctuates keeps
its polarization vector. Every eigen-relation R eps_m = e^{i m omega tau} eps_m, and with it the whole dynamical symmetry
group, survives at all orders, whatever the quantum state of that component (:func:`noisy_chiral_channels` with
``noise`` equal to an existing component).

**New components open channels, at first order selectively.** A fluctuating mode (m_f, eps_f) with a random complex
amplitude beta enters the emission at first order as chi_+ beta + chi_- beta* (``qhhg.noise_symmetry_breaking``). An
operation g = (R, tau) of the mean field constrains that emission only if it maps the mode onto itself,
R eps_f = lambda_g e^{i m_f omega tau} eps_f. Then the beta term obeys R d_q = lambda_g e^{i q omega tau} d_q and the
beta* term the same with lambda_g*. The first-order channel is the span of the two common eigenspaces over the
operations the medium shares (:func:`first_order_channel_dimension`). An operation that maps eps_f elsewhere relates
responses to different modes and constrains nothing.

**Odd-harmonic noise protects the even chiral-only channels at all orders.** A field made only of odd harmonics of
omega, in any polarizations, is invariant under inversion with a half-period shift: -eps_m e^{i m pi} = eps_m for odd m.
That improper operation forbids even harmonics to achiral media (-d = d for even q), while a chiral medium, lacking
inversion, still emits them. Noise confined to odd harmonics, in any polarization and any quantum state (squeezed vacuum
or BSV at omega or 3 omega), keeps every shot odd-only. It cannot open the even chiral channels of, e.g.,
omega + 3 omega synthetic chiral light, while noise at even harmonics (2 omega leakage) opens them at first order.

A chiral-only channel is **protected** when its achiral first-order dimension is still zero, and **opened** otherwise.
The check: at first order a channel cannot open beyond what the full field allows with a fixed coherent perturbation
(the group computed directly).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .improper import channel_dimension, dynamical_symmetry_group

__all__ = ["perturbation_eigenphase", "first_order_channel_dimension", "noisy_chiral_channels"]


def perturbation_eigenphase(g: dict, m_f: int, eps_f) -> complex | None:
    """lambda with R eps_f = lambda e^{i m_f 2 pi tau} eps_f, or None if eps_f is not an eigenvector of R."""
    e = np.asarray(eps_f, complex)
    v = g["R"] @ e
    ref = np.exp(2j * np.pi * int(m_f) * g["tau"]) * e
    k = int(np.argmax(np.abs(ref)))
    lam = v[k] / ref[k]
    return complex(lam) if np.allclose(v, lam * ref, atol=1e-9) else None


def _eigenspace(rows: list) -> np.ndarray:
    """Orthonormal basis of the common null space of the stacked matrices (3 x k)."""
    if not rows:
        return np.eye(3, dtype=complex)
    a = np.vstack(rows)
    u, s, vh = np.linalg.svd(a)
    rank = int(np.sum(s > 1e-8))
    return vh[rank:].conj().T


def first_order_channel_dimension(group: list, m_f: int, eps_f, q: int, *, medium: str = "achiral") -> int:
    """Dimension of the dipole subspace at harmonic q emitted at first order in a fluctuating mode (m_f, eps_f)."""
    ops = [g for g in group if medium == "achiral" or g["proper"]]
    rows_b, rows_bc = [], []
    for g in ops:
        lam = perturbation_eigenphase(g, m_f, eps_f)
        if lam is None:
            continue
        ph = np.exp(2j * np.pi * int(q) * g["tau"])
        rows_b.append(g["R"] - lam * ph * np.eye(3))
        rows_bc.append(g["R"] - np.conj(lam) * ph * np.eye(3))
    span = np.hstack([_eigenspace(rows_b), _eigenspace(rows_bc)])
    if span.size == 0:
        return 0
    return int(np.linalg.matrix_rank(span, tol=1e-8))


def noisy_chiral_channels(mean_components: Sequence[tuple], noise: Sequence[tuple], q_max: int = 12, **kw) -> dict:
    """Per harmonic: the mean field's (achiral, chiral) dimensions, the largest achiral dimension at first order over
    the fluctuating modes (a lower bound on their joint span, enough to call a channel opened), and the chiral-only
    channels that stay protected or are opened."""
    group = dynamical_symmetry_group(mean_components, **kw)
    rows = {}
    for q in range(1, int(q_max) + 1):
        a0, c0 = channel_dimension(group, q, medium="achiral"), channel_dimension(group, q, medium="chiral")
        a1 = max((first_order_channel_dimension(group, m_f, eps_f, q, medium="achiral") for m_f, eps_f in noise), default=0)
        rows[q] = {"achiral": a0, "chiral": c0, "achiral_first_order": a1}
    chiral_only = [q for q, r in rows.items() if r["achiral"] == 0 and r["chiral"] > 0]
    return {"group_size": len(group), "rows": rows, "chiral_only": chiral_only,
            "protected": [q for q in chiral_only if rows[q]["achiral_first_order"] == 0],
            "opened": [q for q in chiral_only if rows[q]["achiral_first_order"] > 0]}
