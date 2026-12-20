# SPDX-License-Identifier: MIT
"""Temporal modes and the quantum pulse gate: Hermite–Gauss and Schmidt temporal bases on the ``time`` and ``frequency``
carriers, gate selectivity from mode overlaps, and the mode-selective POVM of a QPG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from scipy.special import eval_hermite, factorial

from ..numerics import quadrature
from .algebra import SchmidtResult, mode_selective_povm, overlap_matrix, schmidt
from .spec import Mode


def hermite_gauss_modes(grid: np.ndarray, center: float, width: float, n_modes: int, *, carrier: str = "time",
                        basis: str = "hermite_gauss") -> tuple:
    """Orthonormal Hermite–Gauss temporal (or spectral) modes u_n(x) ∝ H_n((x − c)/σ) e^{−(x−c)²/2σ²} on a grid,
    with the physicists' Hermite polynomials H_n, returned as a ModeSpec whose entries carry their sampled
    functions."""
    x = (np.asarray(grid, float) - float(center)) / float(width)
    w = quadrature.weights(np.asarray(grid, float))
    out = []
    for n in range(int(n_modes)):
        u = eval_hermite(n, x) * np.exp(-0.5 * x**2) / np.sqrt(2**n * factorial(n) * np.sqrt(np.pi) * width)
        u = u / np.sqrt(np.sum(w * u**2))
        out.append(Mode(carrier, n, center=float(center), width=float(width), basis=basis, meta={"function": u}))
    return tuple(out)


def temporal_schmidt_modes(jsa: np.ndarray, omega_s: np.ndarray, omega_i: np.ndarray, n_modes: int = 6, *,
                           indexing: str = "signal_idler") -> SchmidtResult:
    """Schmidt (Hermite–Gauss-like) modes of a joint spectral amplitude on the frequency carrier, with the sampled
    signal and idler functions attached to the modes.

    ``indexing`` states the order of the JSA's axes: ``"signal_idler"`` (rows = ω_s, shape (len(omega_s), len(omega_i)),
    the default) or ``"idler_signal"`` (rows = ω_i, the order :func:`ultrafastq.theory.sfpg_jsa` returns). A shape that
    does not match the grids in that order is refused."""
    jsa = np.asarray(jsa)
    ws_n, wi_n = len(np.atleast_1d(omega_s)), len(np.atleast_1d(omega_i))
    if indexing == "idler_signal":
        if jsa.shape != (wi_n, ws_n):
            raise ValueError(f"indexing='idler_signal' needs a JSA of shape (len(omega_i), len(omega_s)) = "
                             f"{(wi_n, ws_n)}, not {jsa.shape}")
        jsa = jsa.T
    elif indexing == "signal_idler":
        if jsa.shape != (ws_n, wi_n):
            hint = " (theory.sfpg_jsa returns rows = omega_i: pass indexing='idler_signal')" \
                if jsa.shape == (wi_n, ws_n) else ""
            raise ValueError(f"the JSA has shape {jsa.shape}, not (len(omega_s), len(omega_i)) = {(ws_n, wi_n)}{hint}")
    else:
        raise ValueError("indexing is 'signal_idler' (rows = omega_s) or 'idler_signal' (rows = omega_i)")
    res = schmidt(jsa, "frequency", n_modes=n_modes, convention="amplitude")
    ws = quadrature.weights(np.asarray(omega_s, float))
    modes = []
    for k, m in enumerate(res.modes):
        u = res.left[:, k]
        u = u / np.sqrt(np.sum(ws * np.abs(u) ** 2))
        modes.append(Mode("frequency", k, center=float(np.sum(ws * np.abs(u) ** 2 * omega_s)), basis="schmidt",
                          meta={**dict(m.meta), "function": u, "idler_function": res.right[:, k]}))
    return SchmidtResult(res.weights, res.left, res.right, res.K, res.convention, res.carrier, tuple(modes), dict(res.meta))


@dataclass(frozen=True)
class QuantumPulseGate:
    """A sum-frequency (dispersion-engineered) gate whose pump defines the converted mode.

    In the single-conversion picture the gate converts the input mode u_k with efficiency
    η_k = conversion · |⟨u_gate|u_k⟩|²; the *selectivity* is the fraction of converted photons that came from
    the target, η_target / Σ_k η_k.  Time-ordering corrections at high conversion are not included and the
    capability says so (regime: conversion ≤ 0.5).
    """

    gate_mode: Mode
    conversion: float = 1.0
    weights: Optional[np.ndarray] = None

    def efficiencies(self, input_modes: Sequence[Mode]) -> np.ndarray:
        O = overlap_matrix((self.gate_mode,), tuple(input_modes), weights=self.weights)
        return float(self.conversion) * np.abs(O[0]) ** 2

    def selectivity(self, input_modes: Sequence[Mode], target: int = 0) -> float:
        eta = self.efficiencies(input_modes)
        return float(eta[target] / eta.sum()) if eta.sum() > 0 else 0.0

    def povm(self, input_modes: Sequence[Mode], base: Any, target: int = 0) -> Any:
        """The QPG as a mode-selective measurement: ``base`` applied to the target through a filter of transmissivity
        η_target (the conversion of the target mode)."""
        eta = self.efficiencies(input_modes)
        out = mode_selective_povm(input_modes[target], float(min(eta[target], 1.0)), base=base)
        out.meta["selectivity"] = self.selectivity(input_modes, target)
        out.meta["conversion"] = float(self.conversion)
        return out

    def capability(self):
        from ..capability import Capability, CostModel
        return Capability("modes.QuantumPulseGate", frozenset({"mode_selective_measurement", "temporal_modes"}),
                          frozenset({"carrier:" + self.gate_mode.carrier}), {"conversion": (0.0, 0.5)},
                          CostModel("n_modes * n_grid", 1.0), flags=("single_conversion", "no_time_ordering"))


def multi_output_qpg(gate_modes: Sequence[Mode], input_modes: Sequence[Mode], *, conversion: float = 1.0,
                     weights: Optional[np.ndarray] = None) -> dict:
    """A cascade of gates, one per output: the efficiency matrix η[g, k] and the per-output selectivities."""
    gates = [QuantumPulseGate(g, conversion, weights) for g in gate_modes]
    E = np.array([g.efficiencies(input_modes) for g in gates])
    sel = np.array([E[i, i] / E[i].sum() if E[i].sum() > 0 else 0.0 for i in range(min(E.shape))])
    return {"efficiency_matrix": E, "selectivities": sel, "mean_selectivity": float(sel.mean()) if sel.size else 0.0}


def selectivity_vs_gate_width(target: Mode, grid: np.ndarray, widths: Sequence[float], n_modes: int, *,
                              center: Optional[float] = None) -> dict:
    """Selectivity of a Gaussian gate against a Hermite–Gauss family as the gate width is detuned from the target's."""
    center = float(target.center) if center is None else float(center)
    fam = hermite_gauss_modes(grid, center, target.width, n_modes, carrier=target.carrier)
    w = quadrature.weights(np.asarray(grid, float))
    out = []
    for s in widths:
        gate = hermite_gauss_modes(grid, center, float(s), 1, carrier=target.carrier)[0]
        out.append(QuantumPulseGate(gate, 1.0, w).selectivity(fam, 0))
    return {"widths": np.asarray(widths, float), "selectivity": np.array(out)}


def temporal_profile(function: np.ndarray, omega: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The time profile of a mode given on a frequency grid: ``ũ(t) = (2π)^(-1/2) ∫ u(ω) e^(−iωt) dω``, the integral
    taken with the grid's trapezoid weights, in the convention ``e^(−iωt)`` of a positive-frequency field. A mode
    normalized on its grid, ``∫ |u(ω)|² dω = 1`` (as :func:`temporal_schmidt_modes` attaches them,
    ``Mode.meta["function"]``), keeps ``∫ |ũ(t)|² dt = 1`` over one period of the grid, ``|t| ≤ π/Δω``, where it
    vanishes at the grid's ends (Parseval). Returns ``ũ`` at the times ``t`` (complex)."""
    om = np.asarray(omega, float)
    u = np.asarray(function, complex)
    if u.shape != om.shape:
        raise ValueError(f"the mode has shape {u.shape}, its frequency grid {om.shape}")
    w = quadrature.weights(om)
    return np.exp(-1j * np.outer(np.asarray(t, float), om)) @ (w * u) / np.sqrt(2.0 * np.pi)


__all__ = ["hermite_gauss_modes", "temporal_schmidt_modes", "temporal_profile", "QuantumPulseGate", "multi_output_qpg",
           "selectivity_vs_gate_width"]
