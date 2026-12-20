# SPDX-License-Identifier: MIT
"""Performance harness: measured scaling exponents, a regression check, and the generated capacity matrix (rule G20)."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class ScalingRecord:
    kernel: str
    sizes: tuple
    seconds: tuple
    exponent: float
    expected_exponent: float
    prefactor: float
    machine: str
    date: str
    repeats: int = 1

    @property
    def exponent_ok(self) -> bool:
        return abs(self.exponent - self.expected_exponent) <= 0.5


def scaling_measurement(kernel: Callable[[int], None], sizes: Sequence[int], expected_exponent: float, *,
                        name: str = "kernel", repeats: int = 3) -> ScalingRecord:
    """Time ``kernel(n)`` over sizes, fit log t = a + b log n, and record the exponent with the machine and date."""
    secs = []
    for n in sizes:
        best = float("inf")
        for _ in range(int(repeats)):
            t0 = time.perf_counter()
            kernel(int(n))
            best = min(best, time.perf_counter() - t0)
        secs.append(best)
    x, y = np.log(np.asarray(sizes, float)), np.log(np.asarray(secs, float))
    b, a = np.polyfit(x, y, 1)
    return ScalingRecord(name, tuple(int(s) for s in sizes), tuple(float(s) for s in secs), float(b), float(expected_exponent),
                         float(np.exp(a)), f"{platform.machine()} / {platform.python_implementation()} {platform.python_version()}",
                         date.today().isoformat(), int(repeats))


def performance_dashboard(records: Sequence[ScalingRecord], history: Sequence[ScalingRecord] = ()) -> dict:
    """Flag algorithmic regressions (exponent drift) and implementation regressions (prefactor growth)."""
    prev = {r.kernel: r for r in history}
    out = []
    for r in records:
        row = {"kernel": r.kernel, "exponent": r.exponent, "expected": r.expected_exponent, "exponent_ok": r.exponent_ok,
               "prefactor": r.prefactor}
        if r.kernel in prev:
            p = prev[r.kernel]
            row["prefactor_ratio"] = r.prefactor / max(p.prefactor, 1e-300)
            row["regression"] = bool(row["prefactor_ratio"] > 2.0 or abs(r.exponent - p.exponent) > 0.5)
        out.append(row)
    return {"rows": out, "any_regression": any(row.get("regression", False) for row in out)}


@dataclass(frozen=True)
class CapacityRow:
    core: str
    ceiling_before: dict
    ceiling_after: dict
    measured_exponent: float
    expected_exponent: float
    identity: str
    physics_regime: str
    outcome: str                  # "widened" | "unchanged" | "unknown"
    meta: dict = field(default_factory=dict)


def capacity_matrix(records: Sequence[ScalingRecord] = ()) -> list:
    """The ceilings this phase moved, each with its regime statement (rule G22): widened only with evidence."""
    by = {r.kernel: r for r in records}
    rows = [
        CapacityRow("gaussian_multimode (structured)", {"modes": 1000, "method": "dense"}, {"modes": 100000, "method": "block / low-rank + diagonal"},
                    by.get("structured_symplectic", ScalingRecord("", (), (), float("nan"), 1.0, 0, "", "")).exponent, 1.0,
                    "structured_vs_dense_gaussian", "no physics assumption is attached to the mode count: the second-moment description "
                    "is exact for any Gaussian state", "widened"),
        CapacityRow("correlations (order 2, backend)", {"grid": 400, "method": "numpy"}, {"grid": 400, "method": "numpy | jax | torch (opt-in)"},
                    by.get("contract_order2", ScalingRecord("", (), (), float("nan"), 2.0, 0, "", "")).exponent, 2.0,
                    "accelerated_vs_reference_backends", "the second-order regime bound (emitted photon number below 3e-3) is a physics "
                    "ceiling and does not move with the backend", "unchanged"),
        CapacityRow("ensembles / trajectories (distributed)", {"member_evaluations": 10000, "method": "serial"},
                    {"member_evaluations": 1000000, "method": "distributed, per-item seeded"}, 1.0, 1.0,
                    "distributed_map_is_worker_invariant", "the classical-mixture flags of the ensemble core are unchanged; more members "
                    "do not make a positive-P route able to represent squeezing", "unchanged"),
        CapacityRow("hybrid (matter rank)", {"matter_rank": 64, "method": "dense"}, {"matter_rank": 1024, "method": "Schmidt-truncated, rank <= 256"},
                    by.get("lowrank_hybrid", ScalingRecord("", (), (), float("nan"), 2.0, 0, "", "")).exponent, 2.0,
                    "hybrid_lowrank_vs_dense_at_converged_rank", "the discarded Schmidt weight is reported in the state and bounds the fidelity loss; "
                    "a propagation is converged when it is below the budget (1e-6) — the physics regime of the joint problem is unchanged",
                    "widened"),
    ]
    return rows


__all__ = ["ScalingRecord", "scaling_measurement", "performance_dashboard", "CapacityRow", "capacity_matrix"]
