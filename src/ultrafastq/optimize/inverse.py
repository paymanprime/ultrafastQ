# SPDX-License-Identifier: MIT
"""Inverse design: from target figure of merit to source parameters.

A thin, calibrated orchestration layer over the library's physics
engines: pick an objective — quantum Fisher information, comb
log-negativity, pair-supermode number K_pair, Mollow cross-comb
entanglement, streaking certification margin, or a Schmidt
mode-number target — and a bounded global optimizer returns the
design parameters that maximize it. Also: two-objective Pareto
trade-off scans and local robustness (sensitivity) analysis around an
optimum.

Built-in objectives (see :data:`OBJECTIVES`; all are MAXIMIZED):

* ``"su11_qfi_lossy"`` — scanned at-detector QFI of the SU(1,1)
  interferometer (params: r1, unbalance; fixed: eta_detection, …) —
  the Manceau design question "which gain unbalance at my loss?".
* ``"entangler_logneg"`` — E_N of the resonant harmonic comb
  (params: rabi_peak, detuning, flat_fraction).
* ``"entangler_k_pair"`` — pair-supermode number of the multipath
  comb (params: chirp, rabi_peak; fixed: n_time_slices).
* ``"mollow_epr"`` — E_N between the two Mollow sideband combs
  (params: rabi_peak, detuning).
* ``"streaking_margin"`` — deterministic certification z-score at a
  fixed electron budget (params: coupling, n_cycles) — experiment
  design for :mod:`ultrafastq.expdata`.
* ``"bsv_mode_target"`` — hit a target effective mode number
  (params: gain, phasematch_sigma; fixed: target_m; objective
  −|m_eff − target|).

No physics-paper benchmark record: like :mod:`ultrafastq.expdata`,
this module's anchors are KNOWN-OPTIMUM RECOVERY tests — the
optimizer must rediscover results the library has already proven
(near-resonant-strongest Δ* = 0, monotone-in-k loss protection, …).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.optimize import differential_evolution, minimize

# ---------------------------------------------------------------------------
# objective builders
# ---------------------------------------------------------------------------

def _obj_su11_qfi(fixed: dict) -> Callable[[dict], float]:
    from ..su11_interferometer import quantum_fisher_information

    def f(p: dict) -> float:
        return quantum_fisher_information(
            p.get("r1", fixed.get("r1", 0.7)),
            unbalance=p.get("unbalance", fixed.get("unbalance", 1.0)),
            eta_internal=fixed.get("eta_internal", 1.0),
            eta_detection=fixed.get("eta_detection", 1.0),
            stage="at_detector", scan_phi=True)["qfi"]
    return f


def _obj_entangler_logneg(fixed: dict) -> Callable[[dict], float]:
    from ..resonant_hhg_entangler import entangled_harmonic_state

    def f(p: dict) -> float:
        out = entangled_harmonic_state(
            fixed.get("harmonic_orders", [11, 13, 15, 17, 19]),
            rabi_peak=p.get("rabi_peak", fixed.get("rabi_peak", 0.5)),
            detuning=p.get("detuning", fixed.get("detuning", 0.0)),
            envelope_kind=fixed.get("envelope_kind", "flat_top"),
            flat_fraction=p.get("flat_fraction",
                                fixed.get("flat_fraction", 0.5)))
        return out["state"].log_negativity(
            fixed.get("partition", [0]))
    return f


def _obj_entangler_k_pair(fixed: dict) -> Callable[[dict], float]:
    from ..resonant_hhg_entangler import multipath_harmonic_state

    def f(p: dict) -> float:
        out = multipath_harmonic_state(
            fixed.get("harmonic_orders", [11, 13, 15, 17, 19]),
            n_time_slices=fixed.get("n_time_slices", 6),
            chirp=p.get("chirp", fixed.get("chirp", 0.0)),
            rabi_peak=p.get("rabi_peak", fixed.get("rabi_peak", 0.5)),
            detuning=fixed.get("detuning", 0.3))
        return out["rank"]["k_pair"]
    return f


def _obj_mollow_epr(fixed: dict) -> Callable[[dict], float]:
    from ..resonant_hhg_entangler import mollow_pair_state

    def f(p: dict) -> float:
        m = mollow_pair_state(
            fixed.get("harmonic_orders", [11, 13, 15, 17, 19]),
            rabi_peak=p.get("rabi_peak", fixed.get("rabi_peak", 0.5)),
            detuning=p.get("detuning", fixed.get("detuning", 0.0)))
        return m["state"].log_negativity(m["upper_modes"])
    return f


def _obj_streaking_margin(fixed: dict) -> Callable[[dict], float]:
    from ..expdata import fit_moments_with_uncertainty
    from ..quantum_streaking import streaking_trace
    from ..states import GaussianState

    def f(p: dict) -> float:
        omega = fixed.get("omega", 0.057)
        n_delays = int(fixed.get("n_delays", 200))
        n_cyc = p.get("n_cycles", fixed.get("n_cycles", 6.0))
        tau = np.linspace(0.0, n_cyc * 2 * np.pi / omega, n_delays)
        st = GaussianState.squeezed_vacuum(
            fixed.get("r_true", 0.3),
            phi=fixed.get("squeeze_phase", 0.0) / 2)
        tr = streaking_trace(
            st, tau, omega=omega,
            coupling=p.get("coupling", fixed.get("coupling", 0.08)),
            sigma0_sq=fixed.get("sigma0_sq", 2e-4))
        tr["n_per_delay"] = np.full(
            n_delays, int(fixed.get("electrons_per_delay", 200)))
        fit = fit_moments_with_uncertainty(tr)
        return (0.5 - fit["var_min"]) / fit["se_var_min"]
    return f


def _obj_bsv_mode_target(fixed: dict) -> Callable[[dict], float]:
    from ..bsv_source import schmidt_spectrum

    target = float(fixed.get("target_m", 2.0))

    def f(p: dict) -> float:
        spec = schmidt_spectrum(
            gain=p.get("gain", fixed.get("gain", 1.0)),
            pump_sigma=fixed.get("pump_sigma", 1.0),
            phasematch_sigma=p.get("phasematch_sigma",
                                   fixed.get("phasematch_sigma",
                                             0.25)))
        return -abs(spec["m_eff"] - target)
    return f


OBJECTIVES: dict[str, dict] = {
    "su11_qfi_lossy": {
        "builder": _obj_su11_qfi,
        "default_bounds": {"r1": (0.2, 1.5), "unbalance": (1.0, 4.0)},
        "description": "scanned at-detector QFI of the SU(1,1) "
                       "interferometer",
    },
    "entangler_logneg": {
        "builder": _obj_entangler_logneg,
        "default_bounds": {"rabi_peak": (0.1, 0.8),
                           "detuning": (0.0, 1.5),
                           "flat_fraction": (0.05, 0.9)},
        "description": "log-negativity of the resonant harmonic comb",
    },
    "entangler_k_pair": {
        "builder": _obj_entangler_k_pair,
        "default_bounds": {"chirp": (0.0, 0.01),
                           "rabi_peak": (0.2, 0.8)},
        "description": "pair-supermode number of the multipath comb",
    },
    "mollow_epr": {
        "builder": _obj_mollow_epr,
        "default_bounds": {"rabi_peak": (0.1, 0.8),
                           "detuning": (0.0, 1.5)},
        "description": "E_N between the Mollow sideband combs",
    },
    "streaking_margin": {
        "builder": _obj_streaking_margin,
        "default_bounds": {"coupling": (0.02, 0.15),
                           "n_cycles": (2.0, 10.0)},
        "description": "certification z-score at fixed electron "
                       "budget",
    },
    "bsv_mode_target": {
        "builder": _obj_bsv_mode_target,
        "default_bounds": {"gain": (0.05, 8.0),
                           "phasematch_sigma": (0.1, 0.9)},
        "description": "-|m_eff - target| of the BSV source",
    },
}


# ---------------------------------------------------------------------------
# the optimizer
# ---------------------------------------------------------------------------

def optimize_design(
    objective,
    bounds: Optional[dict] = None,
    fixed: Optional[dict] = None,
    method: str = "differential_evolution",
    seed: int = 0,
    maxiter: int = 40,
    popsize: int = 10,
) -> dict:
    """Maximize a named or custom objective over bounded parameters.

    ``objective``: a key of :data:`OBJECTIVES` or a callable
    ``params_dict → float`` (then ``bounds`` is required).
    ``bounds``: dict name → (lo, hi); defaults from the registry;
    passing a SUBSET optimizes only those parameters (others from
    ``fixed``). Deterministic for fixed ``seed``.
    """
    fixed = dict(fixed or {})
    if isinstance(objective, str):
        entry = OBJECTIVES[objective]
        fn = entry["builder"](fixed)
        bounds = dict(bounds if bounds is not None
                      else entry["default_bounds"])
        name = objective
    else:
        if bounds is None:
            raise ValueError("custom objectives need explicit bounds")
        fn = objective
        bounds = dict(bounds)
        name = getattr(objective, "__name__", "custom")
    keys = list(bounds)
    box = [tuple(map(float, bounds[k])) for k in keys]

    def neg(x: np.ndarray) -> float:
        return -float(fn({k: float(v) for k, v in zip(keys, x)}))

    if method == "differential_evolution":
        res = differential_evolution(neg, box, seed=seed,
                                     maxiter=maxiter, popsize=popsize,
                                     tol=1e-7, polish=True)
    elif method == "nelder-mead":
        x0 = np.array([(lo + hi) / 2 for lo, hi in box])
        res = minimize(neg, x0, method="Nelder-Mead",
                       options={"maxiter": 400, "xatol": 1e-6,
                                "fatol": 1e-9})
        res.x = np.clip(res.x, [b[0] for b in box],
                        [b[1] for b in box])
    else:
        raise ValueError("method must be 'differential_evolution' or "
                         "'nelder-mead'")
    best = {k: float(v) for k, v in zip(keys, res.x)}
    return {
        "best_params": best,
        "best_value": float(-res.fun),
        "objective": name,
        "n_evaluations": int(res.nfev),
        "bounds": bounds,
    }


def pareto_front(
    objective_a,
    objective_b,
    bounds: dict,
    fixed: Optional[dict] = None,
    n_grid: int = 12,
) -> dict:
    """Two-objective trade-off on a parameter grid: evaluate both
    objectives everywhere, return all points plus the non-dominated
    (Pareto-optimal, both maximized) subset."""
    fixed = dict(fixed or {})

    def build(obj):
        if isinstance(obj, str):
            return OBJECTIVES[obj]["builder"](fixed)
        return obj

    fa, fb = build(objective_a), build(objective_b)
    keys = list(bounds)
    axes = [np.linspace(*bounds[k], n_grid) for k in keys]
    mesh = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([m.ravel() for m in mesh], axis=1)
    va = np.array([fa({k: float(v) for k, v in zip(keys, x)})
                   for x in pts])
    vb = np.array([fb({k: float(v) for k, v in zip(keys, x)})
                   for x in pts])
    dominated = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        dominated[i] = bool(np.any(
            (va >= va[i]) & (vb >= vb[i])
            & ((va > va[i]) | (vb > vb[i]))))
    front = ~dominated
    order = np.argsort(va[front])
    return {
        "params": pts, "keys": keys,
        "values_a": va, "values_b": vb,
        "pareto_mask": front,
        "pareto_a": va[front][order],
        "pareto_b": vb[front][order],
        "pareto_params": pts[front][order],
    }


def sensitivity_scan(
    objective,
    best_params: dict,
    spans: Optional[dict] = None,
    fixed: Optional[dict] = None,
    n_points: int = 15,
    rel_span: float = 0.2,
) -> dict:
    """Local robustness curves around an optimum: 1D scans per
    parameter (±rel_span of its value or explicit spans) with a
    quadratic curvature estimate — how flat is the design?"""
    fixed = dict(fixed or {})
    fn = (OBJECTIVES[objective]["builder"](fixed)
          if isinstance(objective, str) else objective)
    out = {}
    f0 = fn(best_params)
    for k, v0 in best_params.items():
        half = (spans or {}).get(
            k, max(abs(v0) * rel_span, 1e-3))
        xs = np.linspace(v0 - half, v0 + half, n_points)
        ys = np.array([fn({**best_params, k: float(x)}) for x in xs])
        c = np.polyfit(xs - v0, ys - f0, 2)[0]
        out[k] = {"values": xs, "objective": ys,
                  "curvature": float(2 * c)}
    return {"scans": out, "value_at_optimum": float(f0)}
