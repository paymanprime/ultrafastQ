# SPDX-License-Identifier: MIT
"""Every medium in the library as an EmissionSource (level 3): adapters, not rewrites.

A source exposes ``cumulants(order)`` (contractions of its connected correlation functions), ``capability()``
and, where an exact joint route exists, ``exact_joint()``.  Every field route consumes sources, so the pairing
of a medium with a field representation is not hand-wired.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import numpy as np

from ..capability import Capability, CostModel, UnsupportedCapability
from ..correlations import Cumulants, cumulants_from_kernel
from ..modes import Mode, harmonic_spec


@dataclass(frozen=True)
class KernelSource:
    """A dipole or current source given by its mean and connected two-time kernel on a grid (order 2, or 3 with a
    three-point provider)."""

    d_mean: np.ndarray
    kernel: np.ndarray
    t: np.ndarray
    modes: tuple
    coupling: float
    name: str = "kernel"
    three_point: Optional[Callable] = None
    meta: Mapping[str, Any] = field(default_factory=dict)
    three_point_mixed: Optional[Callable] = None

    @property
    def order(self) -> int:
        return 3 if self.three_point is not None else 2

    def cumulants(self, order: int = 2) -> Cumulants:
        if order > self.order:
            raise UnsupportedCapability(f"{self.name} provides cumulants to order {self.order}, not {order}")
        return cumulants_from_kernel(self.d_mean, self.kernel, self.t, self.modes, self.coupling, three_point=self.three_point,
                                     three_point_mixed=self.three_point_mixed)

    def exact_joint(self, **kw: Any) -> Any:
        """The exact joint matter–field route when the source names one (hybrid core), refused otherwise."""
        if self.meta.get("exact_joint") == "hybrid.TwoLevelEmitterSource":
            from ..hybrid import TwoLevelEmitterSource
            return TwoLevelEmitterSource(g=self.coupling, omega_c=float(self.modes[0].center), **kw).exact_joint()
        raise UnsupportedCapability(f"{self.name} has no exact joint route; its ladder ends at order {self.order}")

    def capability(self) -> Capability:
        provides = {f"source:{self.order}", "state:G"} | ({"cumulants:3", "state:L", "third_cumulant"} if self.order >= 3 else set()) \
            | ({"state:H", "exact_joint"} if self.meta.get("exact_joint") else set())
        return Capability(f"sources.{self.name}", frozenset(provides),
                          frozenset({"carrier:" + self.modes[0].carrier}), {"n_emitted": (0.0, 3e-3)},
                          CostModel("n_t^2 * n_modes^2", 2.0), provenance=str(self.meta.get("provenance", "derived")),
                          flags=("second_order",) if self.order == 2 else ("third_order", "contraction_only"))


def two_level_source(g: float = 0.0025, omega_c: float = 1.0, **oracle_kw: Any) -> KernelSource:
    """The driven two-level emitter of the identity registry's oracle as a source of order 3, with ``exact_joint``
    available through :class:`ultrafastq.hybrid.TwoLevelEmitterSource`."""
    from ..correlations.cumulants import two_level_three_point
    from ..hybrid import TwoLevelEmitterSource
    o = TwoLevelEmitterSource(g=g, omega_c=omega_c, **oracle_kw).emitter_correlations()
    tp = two_level_three_point(o["psi"], o["propagators"], o["t"])
    return KernelSource(o["d_mean"], o["kernel"], o["t"], (Mode("frequency", 0, center=float(omega_c)),), float(g),
                        "two_level", tp, {"provenance": "peer-reviewed", "oracle": True, "exact_joint": "hybrid.TwoLevelEmitterSource"},
                        three_point_mixed=tp.mixed)


def hubbard_source(model: Any, E0: float, omega: float, orders: Any, coupling: float = 1e-3, **kw: Any) -> KernelSource:
    """A driven Hubbard chain as an order-2 source: the exact connected current correlation (no Wick's theorem)."""
    from ..theory.hubbard_hhg import hubbard_current_correlation
    c = hubbard_current_correlation(model, E0, omega, **kw)
    return KernelSource(c["J_mean"], c["C"], c["t"], harmonic_spec(omega, list(orders)), float(coupling), "hubbard",
                        meta={"provenance": "peer-reviewed", "dt_retained": c.get("dt_retained"), "correlation": "exact"})


def lindblad_source(generator: Any, rho0: np.ndarray, coupling_op: np.ndarray, grid: np.ndarray, modes: tuple,
                    coupling: float) -> Any:
    """A dissipative emitter as a source through the quantum regression theorem."""
    from ..open_systems import cumulants_from_lindblad

    class _LindbladSource:
        order = 2

        def __init__(self):
            self.modes = tuple(modes)
            self.coupling = float(coupling)

        def cumulants(self, order: int = 2) -> Cumulants:
            if order > 2:
                raise UnsupportedCapability("the regression route provides cumulants to order 2")
            return cumulants_from_lindblad(generator, rho0, coupling_op, grid, self.modes, self.coupling)

        def capability(self) -> Capability:
            return Capability("sources.lindblad", frozenset({"source:2", "state:G", "two_time"}), frozenset({"markov"}),
                              {"markov_ratio": (0.0, 0.1)}, CostModel("n_t^2 * d^4", 2.0), flags=("born_markov",))

    return _LindbladSource()


SOURCES: dict = {"two_level": two_level_source, "hubbard": hubbard_source, "lindblad": lindblad_source}


def _intraband(*args, **kw):
    from .intraband import intraband_source
    return intraband_source(*args, **kw)


SOURCES["intraband"] = _intraband


def _tdse_atomic(*args, **kw):
    """The driven one-dimensional atom: :func:`ultrafastq.sources.atomic.tdse_source`."""
    from .atomic import tdse_source
    return tdse_source(*args, **kw)


SOURCES["tdse_atomic"] = _tdse_atomic


def _tdse3d_atomic(*args, **kw):
    """The driven three-dimensional atom: :func:`ultrafastq.sources.atomic3d.tdse3d_source`."""
    from .atomic3d import tdse3d_source
    return tdse3d_source(*args, **kw)


SOURCES["tdse3d_atomic"] = _tdse3d_atomic


def register_source(name: str, factory: Callable, *, replace: bool = False) -> None:
    if name in SOURCES and not replace:
        raise ValueError(f"source {name!r} already registered")
    SOURCES[name] = factory


def source_from_medium(name: str, *args: Any, **kw: Any) -> Any:
    """Build a source by name from the registry (plugins add their own with ``register_source``)."""
    if name not in SOURCES:
        raise UnsupportedCapability(f"no source factory named {name!r}; registered: {sorted(SOURCES)}")
    return SOURCES[name](*args, **kw)


from .protocol import (  # noqa: E402
    check_source,
    example_source,
    kernel_export,
    protocol_report,
    route_recommendation_for_source,
    route_table_for_source,
)

__all__ = ["KernelSource", "two_level_source", "hubbard_source", "lindblad_source", "SOURCES", "register_source",
           "source_from_medium", "check_source", "example_source", "kernel_export", "protocol_report",
           "route_recommendation_for_source", "route_table_for_source"]

# N emitters with a partial correlation at the package level (the visual layer draws it)
from .collective import CollectiveSource  # noqa: E402

__all__ += ["CollectiveSource"]
