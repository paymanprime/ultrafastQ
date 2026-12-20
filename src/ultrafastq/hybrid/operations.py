# SPDX-License-Identifier: MIT
"""Operations on hybrid states: reductions, conditioning, entanglement, correlators, joint distributions."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ..capability import ConventionMismatch, UnsupportedCapability
from ..gaussian_multimode import MultimodeGaussianState
from .state import HybridState


def reduce_matter(state: HybridState) -> np.ndarray:
    return state.reduced_matter_dm()


def reduce_field(state: HybridState, *, rep: str = "F", tol: float = 1e-8) -> Any:
    """The field's reduced state as a density matrix (``"F"``) or, when its Gaussianity deficit allows, as a Gaussian."""
    rho = state.reduced_field_dm()
    if rep == "F":
        return rho
    if rep == "G":
        m = state.field_moments()
        k3 = abs(state.third_cumulant())
        k2 = max(abs(m.pair[0, 0]), float(np.real(m.normal[0, 0])))
        if k2 > 1e-12 and k3 / k2**1.5 > tol:                          # below 1e-12 the second cumulant is round-off
            raise UnsupportedCapability(f"the reduced field is not Gaussian (deficit {k3 / k2**1.5:.2e} > {tol})")
        delta = nongaussianity(state)                                  # odd cumulants miss Fock states and cats
        if delta > max(tol, 1e-8):
            raise UnsupportedCapability(f"the reduced field is not Gaussian (relative entropy of non-Gaussianity {delta:.2e} nats)")
        return MultimodeGaussianState.from_moments(m.alpha, m.normal, m.pair)
    raise UnsupportedCapability(f"reduction to representation {rep} is not available")


def nongaussianity(state: HybridState) -> float:
    """The relative entropy of non-Gaussianity of the reduced field, delta = S(rho_G) - S(rho) >= 0 in nats (Genoni,
    Paris and Banaszek, Phys. Rev. A 78, 060303(R) (2008)): rho_G is the Gaussian state with the field's first and second
    moments, whose entropy (nu + 1/2) ln(nu + 1/2) - (nu - 1/2) ln(nu - 1/2) follows from the symplectic eigenvalue
    nu = sqrt((N + 1/2)^2 - |M|^2) of the centred moments N = <da^dag da>, M = <da da>.  It vanishes only for a Gaussian
    field, so it catches what a third cumulant misses (a Fock state, a cat, a mixture of coherent states)."""
    m = state.field_moments()
    N, M = float(np.real(m.normal[0, 0])), complex(m.pair[0, 0])
    nu = float(np.sqrt(max((N + 0.5) ** 2 - abs(M) ** 2, 0.25)))
    s_g = (nu + 0.5) * np.log(nu + 0.5) - (nu - 0.5) * np.log(nu - 0.5) if nu > 0.5 + 1e-15 else 0.0
    return float(max(s_g - entropy(state.reduced_field_dm(), base=float(np.e)), 0.0))


def purity(rho: np.ndarray) -> float:
    return float(np.real(np.trace(rho @ rho)))


def entropy(rho: np.ndarray, base: float = 2.0) -> float:
    w = np.clip(np.real(np.linalg.eigvalsh(rho)), 0.0, None)
    w = w[w > 1e-15]
    return float(-np.sum(w * np.log(w)) / np.log(base))


def coherence(rho: np.ndarray, pairs: Sequence[tuple]) -> np.ndarray:
    return np.array([abs(rho[i, j]) for i, j in pairs])


def condition(state: HybridState, projector: np.ndarray, side: str = "matter") -> tuple:
    """Project one subsystem on ``projector`` (a matrix on that subsystem); returns the conditional state and its probability."""
    P = np.asarray(projector, dtype=complex)
    dm, df = state.dims
    if side == "matter":
        if P.shape != (dm, dm):
            raise ConventionMismatch(f"matter projector must be {dm} x {dm}")
        full = np.kron(P, np.eye(df))
    elif side == "field":
        if P.shape != (df, df):
            raise ConventionMismatch(f"field projector must be {df} x {df}")
        full = np.kron(np.eye(dm), P)
    else:
        raise ValueError("side must be 'matter' or 'field'")
    if state.pure:
        v = full @ state.data
        p = float(np.real(np.vdot(v, v)))
        if p <= 0.0:
            raise ValueError("the outcome has zero probability")
        return HybridState(v / np.sqrt(p), state.matter, state.field, pure=True), p
    rho = full @ state.data @ full.conj().T
    p = float(np.real(np.trace(rho)))
    if p <= 0.0:
        raise ValueError("the outcome has zero probability")
    return HybridState(rho / p, state.matter, state.field, pure=False), p


def entanglement(state: HybridState, measure: str = "entropy") -> float:
    """Entanglement across the matter|field cut: entropy of entanglement (pure), log-negativity (any), Schmidt rank.

    The entropy and the log-negativity use the logarithm to base 2 (bits: one for a maximally entangled pair of
    two-level systems); the Gaussian engines (``HarmonicState.entanglement``, ``log_negativity`` of the multimode
    states) use the natural logarithm, so their values are larger by 1/ln 2 for the same state."""
    if measure == "entropy":
        if not state.pure:
            raise UnsupportedCapability("the entropy of entanglement is defined for pure states; use log_negativity")
        w = state.schmidt()
        w = w[w > 1e-15]
        return float(-np.sum(w * np.log2(w)))
    if measure == "schmidt_rank":
        return float(state.diagnostics.matter_rank)
    if measure == "log_negativity":
        dm, df = state.dims
        rho = state.density_matrix().reshape(dm, df, dm, df)
        pt = np.transpose(rho, (0, 3, 2, 1)).reshape(dm * df, dm * df)      # partial transpose on the field
        ev = np.linalg.eigvalsh(0.5 * (pt + pt.conj().T))
        return float(np.log2(np.sum(np.abs(ev))))
    raise ValueError("measure must be 'entropy', 'log_negativity' or 'schmidt_rank'")


#: a violation of the CHSH bound must exceed round-off: states at the bound |S| = 2 (products measured along their own
#: axes) land on either side of it by parts in 1e16
CHSH_TOLERANCE = 1e-9


def chsh(state: HybridState, settings_matter: Sequence[np.ndarray], settings_field: Sequence[np.ndarray]) -> dict:
    """CHSH from two ±1-valued observables per side (matrices on each subsystem): S = E(a,b) − E(a,b') + E(a',b) + E(a',b').

    ``"violates_local_realism"`` requires the signed ``"margin"`` |S| − 2 to exceed the round-off ``"tolerance"``
    (1e-9), the rule of :func:`ultrafastq.gaussian_multimode.cross_g2` for its Cauchy–Schwarz bound: a state at the
    bound is not reported as violating it.  For measured correlators compare the margin with its standard error."""
    if len(settings_matter) != 2 or len(settings_field) != 2:
        raise ValueError("two settings per side")
    rho = state.density_matrix()
    E = np.zeros((2, 2))
    for i, A in enumerate(settings_matter):
        for j, B in enumerate(settings_field):
            E[i, j] = float(np.real(np.trace(rho @ np.kron(A, B))))
    S = E[0, 0] - E[0, 1] + E[1, 0] + E[1, 1]
    margin = float(abs(S) - 2.0)
    return {"S": float(S), "correlators": E, "margin": margin, "tolerance": CHSH_TOLERANCE,
            "violates_local_realism": bool(margin > CHSH_TOLERANCE)}


def joint_distribution(state: HybridState, povm_matter: Sequence[np.ndarray], povm_field: Sequence[np.ndarray]) -> np.ndarray:
    """P(i, j) for POVM elements (matrices) on the matter and on the field."""
    rho = state.density_matrix()
    out = np.zeros((len(povm_matter), len(povm_field)))
    for i, A in enumerate(povm_matter):
        for j, B in enumerate(povm_field):
            out[i, j] = float(np.real(np.trace(rho @ np.kron(A, B))))
    return out


def fock_projectors(dim: int, levels: Optional[Sequence[int]] = None) -> list:
    levels = range(dim) if levels is None else levels
    out = []
    for n in levels:
        P = np.zeros((dim, dim), dtype=complex)
        P[n, n] = 1.0
        out.append(P)
    return out


def from_channel_amplitudes(amplitudes: np.ndarray, matter_labels: Sequence, energy_grid: np.ndarray, *, matter_import: Any = None,
                            energy_weights: Optional[np.ndarray] = None) -> HybridState:
    """A joint ion ⊗ photoelectron state from imported channel amplitudes A[c, E] (channel c of the ion — vibrational,
    electronic or spin-orbit — and photoelectron energy E on the ``electron_energy`` carrier), normalized with the
    energy-grid weights; the import's provenance travels with the matter spec (quarantined from quantitative checks)."""
    from ..modes import Mode
    from ..numerics import quadrature
    from .spec import FieldSpec, MatterLevel, MatterSpec
    A = np.asarray(amplitudes, dtype=complex)
    E = np.asarray(energy_grid, float)
    w = quadrature.weights(E) if energy_weights is None else np.asarray(energy_weights, float)
    psi = A * np.sqrt(w)[None, :]
    psi = psi / np.linalg.norm(psi)
    matter = MatterSpec(tuple(MatterLevel(lab) for lab in matter_labels), "channels", imports=(matter_import,) if matter_import else ())
    field = FieldSpec(rep="F", modes=tuple(Mode("electron_energy", k, center=float(e)) for k, e in enumerate(E)), dims=(E.size,))
    return HybridState(psi.reshape(-1), matter, field, pure=True)


def purity_vs_parameter(builder: Any, values: Sequence[float]) -> dict:
    """Purity and entropy of the reduced matter (ion) state as a parameter (e.g. the pump-probe delay) varies."""
    out = {"values": np.asarray(values, float), "purity": [], "entropy": [], "schmidt_rank": []}
    for v in values:
        st = builder(v)
        rho = st.reduced_matter_dm()
        out["purity"].append(purity(rho))
        out["entropy"].append(entropy(rho))
        out["schmidt_rank"].append(st.diagnostics.matter_rank)
    return {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in out.items()}


__all__ = ["reduce_matter", "reduce_field", "purity", "entropy", "coherence", "condition", "entanglement", "chsh",
           "joint_distribution", "fock_projectors", "from_channel_amplitudes", "purity_vs_parameter"]
