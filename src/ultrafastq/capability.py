# SPDX-License-Identifier: MIT
"""Error taxonomy, budgets and the capability registry (infrastructure).

Every engine declares what it provides, what it requires and the regime in
which it is valid; a request is planned against these declarations rather
than guessed.  The planner arrives with the hybrid core; this module holds
the data model, the registry and a query, plus the error classes every core
raises when it refuses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, FrozenSet, Iterable, Mapping, Optional, Tuple


class UltrafastQError(Exception):
    """Base class of every deliberate refusal."""


class UnsupportedCapability(UltrafastQError):
    """The engine cannot do this at all."""


class BudgetExceeded(UltrafastQError):
    """It could, but not within the stated budget."""


class RegimeViolation(UltrafastQError):
    """Outside the declared validity regime; never silently approximated."""


class ConvergenceFailure(UltrafastQError):
    """A refinement did not stabilize; carries the history."""

    def __init__(self, message: str, history: Optional[list] = None):
        super().__init__(message)
        self.history = list(history or [])


class ConventionMismatch(UltrafastQError):
    """Mode specs, units or orderings are incompatible: a structural bug."""


@dataclass(frozen=True)
class Budget:
    """Resource budget a route must respect.

    The planner (:func:`plan`) holds a route to ``seconds`` through the engine's cost model and to ``fock_dimension``,
    ``components``, ``rank`` and ``photons`` where the request states the quantity of that name; a limit it cannot
    compare with anything (``memory_gb``, ``extra``, or a quantity the request does not state) is listed in the
    route as unchecked. The state cores read ``fock_dimension`` and ``components`` themselves when they build or
    convert a state."""

    seconds: Optional[float] = None
    memory_gb: Optional[float] = None
    fock_dimension: Optional[int] = None
    components: Optional[int] = None
    rank: Optional[int] = None
    photons: Optional[float] = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CostModel:
    """Analytic scaling of an engine in its relevant sizes (measured exponents arrive with the harness)."""

    scaling: str = ""                 # e.g. "N^3", "n_t^2", "K"
    exponent: Optional[float] = None
    measured: bool = False
    note: str = ""


@dataclass(frozen=True)
class Capability:
    engine: str
    provides: FrozenSet[str]
    requires: FrozenSet[str] = frozenset()
    regime: Mapping[str, Tuple[float, float]] = field(default_factory=dict)
    cost: CostModel = field(default_factory=CostModel)
    provenance: str = "derived"
    flags: Tuple[str, ...] = ()

    def supports(self, target: str) -> bool:
        return target in self.provides

    def in_regime(self, **values: float) -> Tuple[bool, Tuple[str, ...]]:
        """Whether the given quantities lie inside the declared regime bounds. Only the quantities given are tested:
        :meth:`unstated` names the regime quantities that are not among them."""
        out = []
        for key, val in values.items():
            if key in self.regime:
                lo, hi = self.regime[key]
                if not (lo <= float(val) <= hi):
                    out.append(f"{key}={val} outside [{lo}, {hi}]")
        return (not out, tuple(out))

    def unstated(self, **values: float) -> Tuple[str, ...]:
        """The quantities of the declared regime that are not among ``values``: what :meth:`in_regime` cannot test."""
        return tuple(key for key in self.regime if key not in values)


CAPABILITIES: dict = {}


def register_capability(cap: Capability, *, replace: bool = False) -> Capability:
    if cap.engine in CAPABILITIES and not replace:
        raise ValueError(f"capability for {cap.engine!r} already registered")
    CAPABILITIES[cap.engine] = cap
    return cap


def query(target: str, *, available: Optional[Iterable[str]] = None, strict: bool = False, **regime_values: float) -> list:
    """Capabilities that provide ``target``, whose requirements are met and whose regime contains the values. A regime
    quantity that is not among the values is not tested; with ``strict=True`` an engine whose regime names such a
    quantity is left out."""
    avail = set(available or ())
    out = []
    for cap in CAPABILITIES.values():
        if not cap.supports(target):
            continue
        if available is not None and not set(cap.requires) <= avail:
            continue
        ok, _ = cap.in_regime(**regime_values)
        if ok and not (strict and cap.unstated(**regime_values)):
            out.append(cap)
    return out


def _seed_defaults() -> None:
    """Capability entries for the engines that ship with the library."""
    seeds = [
        Capability("gaussian_multimode.joint_harmonic_state_from_kernel", frozenset({"state:G", "source:2"}),
                   frozenset({"carrier:frequency"}), {"n_emitted": (0.0, 3e-3)},
                   CostModel("n_t^2 per mode pair", 2.0),
                   flags=("second_order", "time_ordered")),
        Capability("theory.hubbard_quantum_state", frozenset({"state:G", "source:2"}), frozenset({"carrier:frequency"}),
                   {"n_plus_m": (0.0, 0.1)}, CostModel("n_t^2 * 4^L", 2.0), flags=("second_order", "nyquist_guarded")),
        Capability("theory.cavity_ull_state", frozenset({"state:G", "source:2"}), frozenset({"carrier:frequency"}),
                   {"kernel_points": (4.0, float("inf"))}, CostModel("n_t^2", 2.0), flags=("second_order",)),
        Capability("qed.gaussian_state_from_correlations", frozenset({"state:G", "source:2"}),
                   frozenset({"carrier:frequency"}), {}, CostModel("n_t^2 * N_cells", 2.0), flags=("wick", "second_order")),
        Capability("experiment.run_experiment", frozenset({"spectrum", "ensemble"}), frozenset(),
                   {"finite_moments": (1.0, 1.0)}, CostModel("n_nodes * n_t^2", 1.0),
                   flags=("classical_mixture", "no_squeezing_from_positive_p")),
        Capability("quantum_streaking.streaking_trace", frozenset({"spectrogram", "certification"}), frozenset(),
                   {"rho": (1e-12, 10.0)}, CostModel("n_delays", 1.0), flags=("linear_in_quadrature",)),
        Capability("nongaussian.SumOfGaussians", frozenset({"state:L"}), frozenset(), {"components": (1, 16384)},
                   CostModel("K components", 1.0)),
        Capability("qutip_bridge", frozenset({"state:F"}), frozenset({"qutip"}), {"fock_dimension": (2, 4096)},
                   CostModel("d^(2N)", 6.0), flags=("oracle",)),
        Capability("correlations.cumulants_from_kernel", frozenset({"cumulants:2", "cumulants:3", "state:G"}),
                   frozenset({"carrier:frequency"}), {"n_emitted": (0.0, 3e-3)}, CostModel("n_t^2 per order", 2.0),
                   flags=("time_ordered", "contraction_only")),
        Capability("modes.schmidt", frozenset({"schmidt", "supermodes"}), frozenset(), {"n_modes": (1, 4096)},
                   CostModel("n^3 (SVD)", 3.0)),
        Capability("ensembles.Ensemble", frozenset({"ensemble", "bias_report"}), frozenset(), {"n_members": (1, 1e6)},
                   CostModel("n_members", 1.0), flags=("classical_mixture",)),
        Capability("hybrid.TwoLevelEmitterSource", frozenset({"state:H", "exact_joint", "squeezing_spectrum", "joint_distribution"}),
                   frozenset(), {"n_fock": (4, 64)}, CostModel("n_t * d^3", 3.0), flags=("closed_system", "exact_joint")),
        Capability("open_systems.cumulants_from_lindblad", frozenset({"cumulants:2", "state:G", "two_time"}),
                   frozenset({"markov"}), {"markov_ratio": (0.0, 0.1)}, CostModel("n_t^2 * d^4", 2.0),
                   flags=("born_markov", "regression_theorem")),
        Capability("open_systems.few_mode_generator", frozenset({"few_mode_io", "collective_lamb_shift"}), frozenset(),
                   {"residual": (0.0, 5e-2)}, CostModel("n_modes^3", 3.0), flags=("single_excitation", "reduction_reported")),
        Capability("xray_qo.NuclearCavity", frozenset({"collective_lamb_shift"}), frozenset(),
                   {"kappa_over_g_sqrtN": (10.0, float("inf"))}, CostModel("1", 0.0), flags=("adiabatic_elimination",)),
        Capability("open_systems.DetectorDynamicsChannel", frozenset({"detector_dynamics", "g2_bias"}), frozenset(),
                   {"rate_times_dead_time": (0.0, 0.5)}, CostModel("n_gates", 1.0), flags=("renewal_process",)),
        Capability("measure.ConfusionMatrix", frozenset({"detector_response", "unfolding"}), frozenset(),
                   {"condition_number": (1.0, 1e12)}, CostModel("n_max^2", 2.0), flags=("static_response",)),
        Capability("measure.EMCCDModel", frozenset({"camera_frames", "correlation_bias"}), frozenset(),
                   {"photons_per_pixel": (0.0, 50.0)}, CostModel("n_frames * n_pixels", 1.0), flags=("stochastic_gain", "correlated_readout")),
        Capability("expdata.reconstruct_povm", frozenset({"detector_tomography"}), frozenset(),
                   {"condition_number": (1.0, 1e10)}, CostModel("(K n_max)^3", 3.0), flags=("phase_insensitive",)),
        Capability("expdata.anytime_test", frozenset({"certification", "anytime_valid"}), frozenset(), {},
                   CostModel("n", 1.0), flags=("valid_under_optional_stopping",)),
        Capability("expdata.MeasurementPlan", frozenset({"fisher", "shot_budget", "certification"}), frozenset(), {},
                   CostModel("n_outcomes", 1.0)),
        Capability("hybrid.IonizationBackActionSource", frozenset({"state:H", "exact_joint", "back_action"}), frozenset(),
                   {"n_fock": (4, 128)}, CostModel("n_steps * (2 n_fock)^3", 3.0), flags=("linearized_rate", "displaced_frame")),
        # the domain engines: their `requires` sets are the core dependency declarations of the coverage matrix
        Capability("qhhg.PairSource", frozenset({"pair_amplitude", "joint_schmidt", "pair_entanglement"}),
                   frozenset({"core:correlations", "core:modes", "core:gaussian_multimode"}), {"n_emitted": (0.0, 3e-3)},
                   CostModel("n_t^2 * n_modes^2", 2.0), flags=("second_order", "assembly")),
        Capability("xray_qo.ChaoticSource", frozenset({"chaotic_statistics", "hbt_contrast"}),
                   frozenset({"core:states", "core:ensembles"}), {"n_modes": (1.0, 1e6)}, CostModel("n_max", 1.0), flags=("assembly",)),
        Capability("atom_optics.MatterWaveTwinBeams", frozenset({"twin_beams", "number_difference_variance"}),
                   frozenset({"core:gaussian_multimode", "core:modes", "carrier:atom"}), {"gain": (0.0, 3.0)},
                   CostModel("1", 0.0), flags=("assembly", "bosonic_only")),
        Capability("symmetry.symmetry_from_field", frozenset({"selection_rules"}), frozenset(), {"n_max": (1, 10000)},
                   CostModel("n_max", 1.0), flags=("dipole_approximation",)),
        Capability("structured_light.chirality_distribution", frozenset({"chirality", "chirality_distribution"}),
                   frozenset({"core:ensembles"}), {}, CostModel("n_members", 1.0), flags=("assembly",)),
        Capability("applications.etpa_detectability", frozenset({"etpa_detectability"}), frozenset({"core:expdata"}), {},
                   CostModel("1", 0.0), flags=("integrity",)),
        Capability("applications.key_rate_with_ceiling", frozenset({"plob_check"}), frozenset({"core:channels"}), {},
                   CostModel("1", 0.0), flags=("integrity",)),
        Capability("hybrid.propagate_lowrank", frozenset({"state:H", "many_channel_matter", "exact_joint"}), frozenset(),
                   {"discarded_weight": (0.0, 1e-6), "rank": (1, 256)}, CostModel("n_t * (d_m^2 d_f + d_m d_f^2)", 2.0),
                   flags=("schmidt_truncated", "discarded_weight_reported")),
        # validity-flag layer (survey 7 tier 1 #5): representation-level routes with the targets they cannot serve
        Capability("representations.q_function_route", frozenset({"husimi_q", "single_mode_spectrum"}), frozenset(),
                   {"joint_electron_photon_spectrum": (0, 0)}, CostModel("n_grid^2", 2.0),
                   flags=("q_representation", "no_joint_spectra"), provenance="peer-reviewed"),
        # the positive-P sampler *returns* numbers for squeezing and sub-Poissonian targets; they are wrong (Gothelf,
        # Madsen & Lange), so the route claims them and the planner bars them with the reference
        Capability("representations.positive_p_route", frozenset({"mean_photons", "intensity_moments", "min_variance", "squeezing_coefficient", "g2"}),
                   frozenset(), {}, CostModel("n_samples", 1.0),
                   flags=("positive_p", "no_squeezing_claims", "no_sub_poissonian_claims"), provenance="peer-reviewed"),
        Capability("hybrid.PINEMSource", frozenset({"state:H", "exact_joint", "energy_comb"}), frozenset(),
                   {"n_sidebands": (1, 200)}, CostModel("n_sidebands * n_fock", 1.0), flags=("closed_system", "shift_structure")),
    ]
    for cap in seeds:
        if cap.engine not in CAPABILITIES:
            CAPABILITIES[cap.engine] = cap



# ---------------------------------------------------------------------------
# the planner: choose a route by capability, regime and budget, and say why the others were rejected
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Request:
    target: str
    params: Mapping[str, float] = field(default_factory=dict)      # regime quantities (coupling, n_emitted, ...)
    available: FrozenSet[str] = frozenset()                         # installed extras and carriers present
    sizes: Mapping[str, float] = field(default_factory=dict)        # problem sizes for the cost estimate


@dataclass(frozen=True)
class Route:
    """A planned route. ``unchecked`` names what the plan could not test: the regime quantities of the engine that the
    request does not state (``"regime: n_emitted"``) and the limits of the budget that it could compare with nothing
    (``"budget: memory_gb"``)."""
    engine: str
    provides: FrozenSet[str]
    flags: Tuple[str, ...]
    estimated_cost: float
    rejected: Tuple[Tuple[str, str], ...]
    provenance: str
    unchecked: Tuple[str, ...] = ()

    def as_provenance(self) -> dict:
        return {"engine": self.engine, "flags": list(self.flags), "estimated_cost": self.estimated_cost,
                "rejected": [list(r) for r in self.rejected], "provenance": self.provenance,
                "unchecked": list(self.unchecked)}


def _estimate_cost(cap: Capability, sizes: Mapping[str, float]) -> float:
    """n to the engine's cost exponent (an engine of constant cost has the exponent 0; one that states none counts as
    linear)."""
    n = float(sizes.get("n", sizes.get("size", 1.0)))
    exponent = cap.cost.exponent if cap.cost.exponent is not None else 1.0
    return float(n ** exponent)


#: the limits of a budget that the planner compares with the request, and the names under which a request states them
_BUDGET_QUANTITIES = {"fock_dimension": ("fock_dimension", "n_fock"), "components": ("components",), "rank": ("rank",),
                      "photons": ("photons",)}


def _budget_limits(request: Request, budget: Budget) -> Tuple[list, list]:
    """(the limits of the budget that the request exceeds, the limits that could not be compared with the request)."""
    stated = {**dict(request.sizes), **dict(request.params)}
    exceeded, unchecked = [], []
    for name, keys in _BUDGET_QUANTITIES.items():
        limit = getattr(budget, name)
        if limit is None:
            continue
        values = [float(stated[k]) for k in keys if k in stated]
        if not values:
            unchecked.append(f"budget: {name}")
        elif max(values) > float(limit):
            exceeded.append(f"{name} {max(values):g} exceeds the budget {float(limit):g}")
    if budget.memory_gb is not None:
        unchecked.append("budget: memory_gb")                     # no engine declares a memory model
    unchecked.extend(f"budget: extra[{key!r}]" for key in budget.extra)
    return exceeded, unchecked


def plan(request: Request, budget: Optional[Budget] = None, *, engines: Optional[Iterable[str]] = None,
         strict: bool = False) -> Route:
    """Cheapest engine that provides the target, meets its requirements, contains the request in its regime and fits the
    budget; every rejection is recorded with its reason. ``engines`` limits the candidates to the named engines. Of two
    engines with the same estimated cost the first registered is chosen, and the other is rejected as "as expensive".

    **Regime.** An engine is tested on the regime quantities the request states (``Request.params``). The quantities
    of the chosen engine's regime that the request leaves out are listed in ``Route.unchecked``; with ``strict=True``
    an engine whose regime names such a quantity is rejected instead ("regime: ... not stated").

    **Budget.** ``seconds`` bounds the estimated cost (n to the cost exponent, in units of 1e-6 s). ``fock_dimension``,
    ``components``, ``rank`` and ``photons`` are compared with the request's value of that name (``n_fock`` also counts
    for ``fock_dimension``), in its ``params`` or ``sizes``: a request above a limit raises :class:`BudgetExceeded`. A
    limit that can be compared with nothing (the request does not state the quantity; ``memory_gb`` and ``extra``, for
    which no engine declares a model) is listed in ``Route.unchecked``."""
    budget = budget or Budget()
    exceeded, budget_unchecked = _budget_limits(request, budget)
    if exceeded:
        raise BudgetExceeded(f"{request.target!r} cannot be planned within the budget: " + "; ".join(exceeded))
    rejected = []
    candidates = []
    allowed = None if engines is None else set(engines)
    barred = {"no_squeezing_claims": ("squeezing_coefficient", "min_variance", "state:G", "log_negativity"),
              "no_sub_poissonian_claims": ("g2", "fano", "sub_poissonian"),
              "no_joint_spectra": ("joint_distribution", "joint_spectrum")}
    for cap in CAPABILITIES.values():
        if allowed is not None and cap.engine not in allowed:
            continue
        if not cap.supports(request.target):
            continue
        bar = [f for f, targets in barred.items() if f in cap.flags and request.target in targets]
        if bar:
            rejected.append((cap.engine, f"validity flag {bar[0]}: this representation cannot serve {request.target!r} "
                                         "(Mao & He; Gothelf, Madsen & Lange)"))
            continue
        missing = set(cap.requires) - set(request.available)
        missing = {m for m in missing if not m.startswith("carrier:")} if not any(a.startswith("carrier:") for a in request.available) else missing
        if missing:
            rejected.append((cap.engine, f"requires {sorted(missing)}"))
            continue
        ok, why = cap.in_regime(**request.params)
        if not ok:
            rejected.append((cap.engine, "regime: " + "; ".join(why)))
            continue
        unstated = cap.unstated(**request.params)
        if strict and unstated:
            rejected.append((cap.engine, "regime: " + ", ".join(unstated) + " not stated"))
            continue
        cost = _estimate_cost(cap, request.sizes)
        if budget.seconds is not None and cost > budget.seconds * 1e6:
            rejected.append((cap.engine, f"cost {cost:.2e} exceeds the budget"))
            continue
        candidates.append((cost, cap))
    if not candidates:
        raise UnsupportedCapability(f"no route provides {request.target!r} under these constraints; rejected: {rejected}")
    cost, cap = min(candidates, key=lambda c: c[0])
    for other_cost, other in candidates:
        if other is not cap:
            rejected.append((other.engine, f"more expensive ({other_cost:.2e} > {cost:.2e})" if other_cost > cost else
                             f"as expensive ({other_cost:.2e}); {cap.engine} is registered first"))
    unchecked = tuple(f"regime: {key}" for key in cap.unstated(**request.params)) + tuple(budget_unchecked)
    return Route(cap.engine, cap.provides, cap.flags, cost, tuple(rejected), cap.provenance, unchecked)


def explain(route: Route) -> str:
    lines = [f"route: {route.engine} (flags: {', '.join(route.flags) or 'none'}; estimated cost {route.estimated_cost:.3g}; "
             f"provenance {route.provenance})"]
    if route.unchecked:
        lines.append(f"  not checked: {', '.join(route.unchecked)}")
    for eng, why in route.rejected:
        lines.append(f"  rejected {eng}: {why}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# refusal telemetry: the backlog of the scale-out phase, measured rather than guessed (opt-in, local, sizes only)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RefusalEvent:
    kind: str
    engine: str
    target: str
    limiting: str
    requested: float
    ceiling: float
    context: Mapping[str, Any] = field(default_factory=dict)      # sizes and knobs only, never data
    timestamp: str = ""


_REFUSALS: list = []
TELEMETRY_ENABLED = False


def enable_telemetry(flag: bool = True) -> None:
    global TELEMETRY_ENABLED
    TELEMETRY_ENABLED = bool(flag)


def record_refusal(event: RefusalEvent) -> None:
    """Append a refusal to the local log (a side channel of the raise site; the error itself is unchanged)."""
    if TELEMETRY_ENABLED:
        _REFUSALS.append(event)


def refusal_log() -> list:
    return list(_REFUSALS)


def clear_refusals() -> None:
    _REFUSALS.clear()


def refusal_report(events: Optional[Iterable[RefusalEvent]] = None) -> dict:
    """Ceilings ranked by how often they bind and by how far past them the requests went (requested/ceiling)."""
    evs = list(events if events is not None else _REFUSALS)
    by_limit: dict = {}
    for e in evs:
        d = by_limit.setdefault(e.limiting, {"count": 0, "max_ratio": 0.0, "engines": set()})
        d["count"] += 1
        d["max_ratio"] = max(d["max_ratio"], float(e.requested) / max(float(e.ceiling), 1e-300))
        d["engines"].add(e.engine)
    ranked = sorted(by_limit.items(), key=lambda kv: (-kv[1]["count"], -kv[1]["max_ratio"]))
    return {"n_events": len(evs),
            "ranked": [(k, {"count": v["count"], "max_ratio": v["max_ratio"], "engines": sorted(v["engines"])}) for k, v in ranked],
            "seeded_backlog": SEEDED_BACKLOG}


SEEDED_BACKLOG = (
    RefusalEvent("BudgetExceeded", "hybrid.HybridState", "state:H", "matter_rank", 256, 64, {"note": "many-channel matter"}),
    RefusalEvent("BudgetExceeded", "qhhg.PairSource", "pair_amplitude", "grid_points", 800, 400, {"note": "joint spectral-angular grid"}),
    RefusalEvent("BudgetExceeded", "theory.hubbard_quantum_state", "state:G", "sites", 40, 16, {"note": "exact diagonalization"}),
    RefusalEvent("BudgetExceeded", "gaussian_multimode.MultimodeGaussianState", "log_negativity", "modes", 1e5, 1e3, {"note": "camera pixels"}),
)


_seed_defaults()

__all__ = ["UltrafastQError", "UnsupportedCapability", "BudgetExceeded", "RegimeViolation", "ConvergenceFailure",
           "ConventionMismatch", "Budget", "CostModel", "Capability", "CAPABILITIES", "register_capability", "query",
           "Request", "Route", "plan", "explain", "RefusalEvent", "enable_telemetry", "record_refusal", "refusal_log",
           "clear_refusals", "refusal_report", "SEEDED_BACKLOG"]
