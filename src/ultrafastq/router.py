# SPDX-License-Identifier: MIT
"""The routed entry point: one call that plans a route over the capability registry, runs it, and stamps the result with
the route — so a reader can reconstruct which engine, approximation and numerics produced each number without reading
the source."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from .capability import Budget, Request, Route, UnsupportedCapability, plan


@dataclass(frozen=True)
class RoutedResult:
    value: Any
    route: Route
    target: str
    provenance: dict = field(default_factory=dict)


def _regime_params(source: Any) -> dict:
    """The regime quantities the router evaluates on the source itself: ``n_emitted``, the largest mean photon number
    of its second-order moments. A source whose moments cannot be evaluated gives none, and :func:`solve` then refuses
    an engine whose regime names the quantity."""
    params = {}
    try:
        m = source.cumulants(2).moments()
        params["n_emitted"] = float(max(abs(m.normal.diagonal().real).max(), 0.0))
    except Exception:
        pass
    return params


_GAUSSIAN_TARGETS = ("squeezing_coefficient", "min_variance", "mean_photons", "g2", "log_negativity")


def solve(target: str, source: Any, *, budget: Optional[Budget] = None, params: Optional[Mapping[str, float]] = None,
          available: Optional[frozenset] = None, **kw: Any) -> RoutedResult:
    """Plan and run: ``state:G`` (the Gaussian field of a source), ``state:L`` (the Edgeworth field of an exact joint
    source), ``state:H`` (the exact joint state), ``squeezing_coefficient`` and ``third_cumulant`` are routed here.

    The value is computed by the source: through its cumulants (``state:G``, ``third_cumulant``, ``state:L`` without an
    exact joint route, and the observables of its Gaussian state: ``squeezing_coefficient``, ``min_variance``,
    ``mean_photons``, ``g2``, ``log_negativity``), or through the exact joint engine it names (``state:H``, and
    ``state:L`` when it has one). The plan ranges over that engine alone, and the stamp names it (``engine``; the
    source's own engine is ``source``). The route's engine, cost, flags and rejections land in the result; a target no
    route can serve is refused with the rejections listed.

    **The regime is checked for every target.** The regime quantities are those the router evaluates on the source
    (``n_emitted``), which ``params`` cannot replace, then those the caller states in ``params`` and, for the exact
    joint engine, ``n_fock``. An engine whose regime names a quantity that is neither evaluated nor stated is refused
    ("regime: ... not stated"): the router returns no value whose regime it could not check.
    """
    from .capability import CAPABILITIES, register_capability
    from .observables import evaluate
    p = {**dict(params or {}), **_regime_params(source)}
    cap = source.capability()
    if cap.engine not in CAPABILITIES:
        register_capability(cap)
    avail = available if available is not None else frozenset(r for r in cap.requires) | frozenset({"markov"})
    meta = getattr(source, "meta", None)
    joint = meta.get("exact_joint") if isinstance(meta, Mapping) else None
    joint_engine = joint if joint in CAPABILITIES else (cap.engine if joint else None)
    sizes = {"n": float(len(getattr(source, "t", [1] * 100)))}

    def route_for(engine: str, req_target: str, values: Mapping[str, float]):
        try:
            return plan(Request(req_target, dict(values), avail, sizes), budget, engines=(engine,), strict=True)
        except UnsupportedCapability as exc:
            raise UnsupportedCapability(f"no route for {target!r}: {exc}") from exc

    def stamp(route) -> dict:
        return {"engine": route.engine, "source": cap.engine, "route": route.as_provenance(),
                "capability_flags": list(cap.flags), "provenance": cap.provenance, "conventions": _conventions_stamp()}

    if target in ("state:H", "state:L") and joint_engine is not None:
        values = {**p, **({"n_fock": float(kw["n_fock"])} if "n_fock" in kw else {})}
        route = route_for(joint_engine, "state:H", values)
        if not hasattr(source, "exact_joint"):
            raise UnsupportedCapability(f"{cap.engine} has no exact joint route")
        try:
            value = source.exact_joint(**kw)
        except UnsupportedCapability:
            if target == "state:H":
                raise
            value = None
        if value is not None:
            if target == "state:L":
                from .nongaussian import EdgeworthState
                value = EdgeworthState.from_hybrid(value)
            return RoutedResult(value, route, target, stamp(route))
        target_engine, req_target = cap.engine, "state:L"            # the joint route refused: the cumulant ladder
    elif target in _GAUSSIAN_TARGETS:
        target_engine, req_target = cap.engine, "state:G"
    elif target in ("state:G", "state:H", "state:L", "third_cumulant"):
        target_engine, req_target = cap.engine, target
    else:
        raise UnsupportedCapability(f"target {target!r} is not routed; use the engine directly")
    route = route_for(target_engine, req_target, p)
    if target == "state:G":
        value = source.cumulants(2).to_state("G")
    elif target == "state:H":
        if not hasattr(source, "exact_joint"):
            raise UnsupportedCapability(f"{cap.engine} has no exact joint route")
        value = source.exact_joint(**kw)
    elif target == "state:L":
        from .nongaussian import EdgeworthState
        value = EdgeworthState.from_cumulants(source.cumulants(3), third=kw.get("third"))
    elif target in _GAUSSIAN_TARGETS:
        value = evaluate(target, source.cumulants(2).to_state("G")).value
    else:
        value = source.cumulants(3).third(0)
    return RoutedResult(value, route, target, stamp(route))


def _conventions_stamp() -> dict:
    """The conventions a routed value is stated in."""
    from .conventions import describe
    d = describe()
    return {k: d[k] for k in ("quadrature", "vacuum_variance", "time_order") if k in d}


__all__ = ["RoutedResult", "solve"]
