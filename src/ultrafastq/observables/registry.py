# SPDX-License-Identifier: MIT
"""The observable registry and the built-in observables of the Gaussian moments layer."""

from __future__ import annotations

from typing import Any, Dict

from .base import Observable, Requirements, _g2, _mean_photons, _min_variance, _moments

OBSERVABLES: Dict[str, Observable] = {}


def register_observable(obs: Observable, *, replace: bool = False) -> Observable:
    if obs.name in OBSERVABLES and not replace:
        raise ValueError(f"observable {obs.name!r} already registered")
    OBSERVABLES[obs.name] = obs
    return obs


def evaluate(name: str, state: Any, **kw: Any):
    return OBSERVABLES[name](state, **kw)


def _log_negativity(state: Any, cut=None) -> float:
    from ..gaussian_multimode import MultimodeGaussianState
    st = state if isinstance(state, MultimodeGaussianState) else MultimodeGaussianState(state.mean, state.cov)
    cut = [0] if cut is None else list(cut)
    return float(st.log_negativity(cut))


def _squeezing_coefficient(state: Any, mode: int = 0) -> float:
    return _moments(state).squeezing_coefficient(mode)


register_observable(Observable("min_variance", Requirements(2, ("G",)), _min_variance,
                               "minimum quadrature variance of a mode (vacuum = 1/2)"))
register_observable(Observable("mean_photons", Requirements(2, ("G",)), _mean_photons, "mean photon number per mode"))
register_observable(Observable("g2", Requirements(2, ("G",)), _g2, "normalized second-order correlation of a mode"))
register_observable(Observable("log_negativity", Requirements(2, ("G",), min_modes=2), _log_negativity,
                               "logarithmic negativity across a bipartition"))
register_observable(Observable("squeezing_coefficient", Requirements(2, ("G",)), _squeezing_coefficient,
                               "|M| - N = 1/2 - V_min to second order"))


def _hybrid_entanglement(state: Any, measure: str = "entropy") -> float:
    from ..hybrid import entanglement
    return float(entanglement(state, measure))


def _hybrid_matter_purity(state: Any) -> float:
    from ..hybrid import purity, reduce_matter
    return float(purity(reduce_matter(state)))


def _hybrid_third_cumulant(state: Any) -> complex:
    return complex(state.third_cumulant())


register_observable(Observable("entanglement", Requirements(2, ("H",)), _hybrid_entanglement,
                               "entanglement across the matter|field cut (entropy, log-negativity or Schmidt rank)"))
register_observable(Observable("matter_purity", Requirements(2, ("H",)), _hybrid_matter_purity,
                               "purity of the reduced matter state"))
register_observable(Observable("third_cumulant", Requirements(3, ("H",)), _hybrid_third_cumulant,
                               "third connected cumulant of the field amplitude"))

__all__ = ["OBSERVABLES", "register_observable", "evaluate"]
