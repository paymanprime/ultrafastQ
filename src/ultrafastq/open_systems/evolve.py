# SPDX-License-Identifier: MIT
"""Open-system evolution: the superoperator (reference) and Monte-Carlo trajectories on the generalized ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import expm

from ..capability import UnsupportedCapability
from ..ensembles import Ensemble
from .generators import LindbladGenerator


@dataclass(frozen=True)
class OpenResult:
    t: np.ndarray
    states: Optional[list]
    expect: dict
    backend: str
    n_trajectories: int = 0
    sampling_error: Optional[dict] = None


def evolve_superoperator(gen: LindbladGenerator, rho0: np.ndarray, t: np.ndarray, *, observables: Optional[dict] = None,
                         store: bool = False) -> OpenResult:
    """Dense vectorized propagation ρ(t) = exp(L Δt) ρ (midpoint for time-dependent H). A time-independent generator
    builds its superoperator once and exponentiates it once per distinct step."""
    gen.require_markov()
    t = np.asarray(t, dtype=float)
    d = rho0.shape[0]
    vec = np.asarray(rho0, dtype=complex).reshape(-1)
    states = [vec.reshape(d, d).copy()] if store else None
    expect = {k: [complex(np.trace(rho0 @ op))] for k, op in (observables or {}).items()}
    const = not callable(gen.h)
    L0 = gen.superoperator(0.0) if const else None
    steps: dict[float, np.ndarray] = {}
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        if const:
            U = steps.get(float(dt))
            if U is None:
                U = steps[float(dt)] = expm(L0 * dt)
        else:
            U = expm(gen.superoperator(0.5 * (t[k] + t[k - 1])) * dt)
        vec = U @ vec
        rho = vec.reshape(d, d)
        if store:
            states.append(rho.copy())
        for name, op in (observables or {}).items():
            expect[name].append(complex(np.trace(rho @ op)))
    return OpenResult(t, states, {k: np.array(v) for k, v in expect.items()}, "superoperator")


def _jump_step(psi: np.ndarray, gen: LindbladGenerator, t: float, dt: float, rng: np.random.Generator) -> np.ndarray:
    """One Monte-Carlo wave-function step (first-order jump / no-jump split)."""
    c_ops = [np.asarray(L, dtype=complex) for L in gen.c_ops]
    rates = np.array([np.real(np.vdot(psi, L.conj().T @ L @ psi)) for L in c_ops])
    p_jump = rates.sum() * dt
    if rng.random() < p_jump and p_jump > 0:
        k = rng.choice(len(c_ops), p=rates / rates.sum())
        psi = c_ops[k] @ psi
    else:
        psi = expm(-1j * dt * gen.effective_hamiltonian(t)) @ psi
    return psi / np.linalg.norm(psi)


def evolve_trajectories(gen: LindbladGenerator, psi0: np.ndarray, t: np.ndarray, *, n_trajectories: int = 400,
                        observables: Optional[dict] = None, seed: int = 0) -> OpenResult:
    """Monte-Carlo wave-function unravelling; the trajectories are members of a generalized ``Ensemble``, so the
    average and the sampling error come from the ensemble machinery (per-trajectory seeding: worker-independent).

    Each grid step is a first-order jump/no-jump split, so a mean carries a bias of order (decay rate) x dt besides
    its sampling error: for resonance fluorescence about 0.2 G dt in the excited population (measured against QuTiP's
    master equation, ``benchmarks.independent.qutip_open.compare_trajectories``).  Keep dt small against the inverse
    rates, or compare the bias with the standard error the result reports."""
    gen.require_markov()
    t = np.asarray(t, dtype=float)
    obs = observables or {}
    per_traj = []
    finals = []
    for n in range(int(n_trajectories)):
        rng = np.random.default_rng([seed, n])
        psi = np.asarray(psi0, dtype=complex).copy()
        vals = {k: [complex(np.vdot(psi, op @ psi))] for k, op in obs.items()}
        for k in range(1, t.size):
            psi = _jump_step(psi, gen, 0.5 * (t[k] + t[k - 1]), t[k] - t[k - 1], rng)
            for name, op in obs.items():
                vals[name].append(complex(np.vdot(psi, op @ psi)))
        per_traj.append({k: np.array(v) for k, v in vals.items()})
        finals.append(psi)
    ens = Ensemble(np.ones(len(finals)), tuple({"index": i} for i in range(len(finals))), "parameter",
                   {"scheme": "monte_carlo_wavefunction"})
    expect, err = {}, {}
    for name in obs:
        arr = np.array([p[name] for p in per_traj])
        expect[name] = arr.mean(axis=0)
        err[name] = arr.std(axis=0, ddof=1) / np.sqrt(len(finals)) if len(finals) > 1 else np.zeros(t.size)
    return OpenResult(t, None, expect, "trajectories", len(finals), {"standard_error": err, "ensemble": ens})


def evolve(gen: LindbladGenerator, state0: np.ndarray, t: np.ndarray, *, backend: str = "auto", **kw) -> OpenResult:
    state0 = np.asarray(state0, dtype=complex)
    if backend == "auto":
        backend = "superoperator" if gen.dim <= 24 else "trajectories"
    if backend == "superoperator":
        rho0 = np.outer(state0, state0.conj()) if state0.ndim == 1 else state0
        return evolve_superoperator(gen, rho0, t, **kw)
    if backend == "trajectories":
        if state0.ndim != 1:
            raise UnsupportedCapability("trajectories unravel pure initial states; pass a ket")
        return evolve_trajectories(gen, state0, t, **kw)
    raise ValueError("backend must be 'superoperator', 'trajectories' or 'auto'")


__all__ = ["OpenResult", "evolve_superoperator", "evolve_trajectories", "evolve"]
