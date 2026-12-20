# SPDX-License-Identifier: MIT
"""MeasurementPlan: state + POVM + shots + estimator, giving Fisher information, budgets and simulated certifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from scipy.stats import norm

from .pvalues import PValue


@dataclass(frozen=True)
class Certification:
    estimate: float
    standard_error: float
    p_value: PValue
    shots: int
    detail: dict = field(default_factory=dict)


@dataclass(frozen=True)
class MeasurementPlan:
    state_fn: Callable[[float], Any]        # parameter -> state
    povm: Any
    shots: int
    parameter: float
    estimator: str = "moments"
    test: str = "fixed"                     # "fixed" | "anytime"

    def fisher(self, *, step: float = 1e-5) -> float:
        return float(self.povm.fisher(self.state_fn, self.parameter, step=step))

    def fisher_matrix(self, parameters: dict, *, step: float = 1e-5) -> np.ndarray:
        keys = list(parameters)
        base = dict(parameters)

        def state_of(vals):
            return self.state_fn(**{k: v for k, v in zip(keys, vals)})

        p0 = self.povm.probability(state_of([base[k] for k in keys]))
        derivs = []
        for k in keys:
            up = dict(base)
            dn = dict(base)
            up[k] += step
            dn[k] -= step
            derivs.append((self.povm.probability(state_of([up[j] for j in keys])) - self.povm.probability(state_of([dn[j] for j in keys]))) / (2 * step))
        mask = p0 > 1e-15
        scale = float(np.gradient(self.povm.outcomes.grid).mean()) if self.povm.outcomes.kind == "continuous" else 1.0
        F = np.zeros((len(keys), len(keys)))
        for i in range(len(keys)):
            for j in range(len(keys)):
                F[i, j] = np.sum(derivs[i][mask] * derivs[j][mask] / p0[mask]) * scale
        return F

    def cramer_rao(self) -> float:
        return float(1.0 / np.sqrt(self.shots * self.fisher()))

    def budget(self, target_precision: float, *, alpha: float = 0.05, power: float = 0.9) -> dict:
        """Shots for the Cramér–Rao standard error to resolve ``target_precision`` at the stated size and power."""
        F = self.fisher()
        z = norm.isf(alpha) + norm.isf(1 - power)
        n = int(np.ceil((z / (target_precision * np.sqrt(F))) ** 2))
        return {"shots": n, "fisher_per_shot": F, "alpha": alpha, "power": power, "target_precision": target_precision}

    def simulate(self, rng: np.random.Generator, *, mu0: Optional[float] = None) -> Certification:
        """Sample the POVM, estimate the parameter by the local Cramér–Rao score, and test H0: parameter ≤ ``mu0``
        (one-sided: the z-test at the planned number of shots, or the anytime-valid e-process over the shots)."""
        st = self.state_fn(self.parameter)
        p = self.povm.probability(st)
        outcomes = self.povm.sample(st, self.shots, rng)
        grid = self.povm.outcomes.grid if self.povm.outcomes.kind == "continuous" else np.arange(p.size)
        step = 1e-5
        dp = (self.povm.probability(self.state_fn(self.parameter + step)) - self.povm.probability(self.state_fn(self.parameter - step))) / (2 * step)
        score = np.zeros_like(p)
        mask = p > 1e-15
        score[mask] = dp[mask] / p[mask]
        F = self.fisher()
        idx = np.searchsorted(grid, outcomes) if self.povm.outcomes.kind == "continuous" else outcomes
        idx = np.clip(idx, 0, p.size - 1)
        estimate = self.parameter + float(np.mean(score[idx]) / F)
        se = float(1.0 / np.sqrt(self.shots * F))
        ref = self.parameter if mu0 is None else mu0
        if self.test == "anytime":
            from .anytime import anytime_test
            res = anytime_test(self.parameter + score[idx] / F, ref, 1.0 / np.sqrt(F))
            pv = res.p_value
        else:
            z = (estimate - ref) / se
            pv = PValue(float(norm.sf(z)), "iid_asymptotic", "one-sided z on the score estimator", self.shots)
        return Certification(estimate, se, pv, self.shots, {"fisher": F})


__all__ = ["Certification", "MeasurementPlan"]
