# SPDX-License-Identifier: MIT
"""The result-view registry: what each view draws, what it applies to, its producers, the shared panels it draws with,
where its badge and its strip come from, and its anchor test.

A view applies to classes, named by their public path below ``ultrafastq`` (``"results.Spectrum"``,
``"qo_core.ValidityReport"``), or to the dict a library function returns, named ``"dict:<producer>"`` with the keys
that identify it (``keys``). Registering a view imports nothing: a view's classes are resolved, and its builder
imported, when an object is drawn. :data:`RESULT_VIEWS` lists the 32 views of the visual layer;
:data:`PROVIDED` the views a package of layer 4 registers when it is imported (``expdata``'s reconstructions), so that
:func:`list_result_views` names them whatever has been imported.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional

__all__ = ["ResultView", "RESULT_VIEWS", "PROVIDED", "register_result_view", "registered", "get_result_view",
           "list_result_views", "GROUPS"]

#: where a view's badge comes from: the result's ``extra["validity"]`` (or a dict's ``validity``), the object's own
#: statement, a field of the object (``field:<name>``), or none
ValiditySource = str
#: where a view's strip comes from: the inputs record, ``PropagationResult.record``, ``DriveSamples.meta``, or none
#: (a caller may still give ``setup=``)
StripSource = Literal["inputs", "record", "meta", "none"]
#: the groups of views, in the order the documentation lists them
GROUPS: Mapping[str, str] = MappingProxyType({"schema": "typed schemas (ultrafastq.results)",
                                              "report": "results and reports",
                                              "function": "function outputs (dicts)"})


@dataclass(frozen=True)
class ResultView:
    """A registered result view.

    ``applies_to`` names classes by public path below ``ultrafastq`` (``"results.Spectrum"``) or a function's dict
    (``"dict:experiment.run_experiment"``, identified by ``keys``: a dict holding all of them is that function's);
    ``producers`` are the library functions that make the result; ``builder`` the function that builds the view's panels
    (``"ultrafastq.viz.result_views.schemas:spectrum"``); ``panels`` the shared panels it draws with; ``validity`` where
    its badge comes from (``"extra"``, ``"statement"``, ``"field:<name>"``, ``"none"``); ``strip`` where its setup strip
    comes from; ``anchor`` its anchor test; ``provider`` the package that registers it; ``example`` the code that makes
    a result and draws it, which the gallery prints and draws and the view's baseline draws."""

    name: str
    applies_to: tuple[str, ...]
    producers: tuple[str, ...]
    keys: frozenset[str] = frozenset()
    builder: str = ""
    panels: tuple[str, ...] = ()
    validity: ValiditySource = "none"
    strip: StripSource = "none"
    anchor: str = ""
    provider: str = "ultrafastq.viz"
    group: str = "report"
    title: str = ""
    example: str = ""

    @property
    def dicts(self) -> tuple[str, ...]:
        """The producers whose dicts the view draws (``applies_to`` entries ``dict:<producer>``)."""
        return tuple(a[len("dict:"):] for a in self.applies_to if a.startswith("dict:"))

    @property
    def classes(self) -> tuple[str, ...]:
        """The classes the view draws (public paths below ``ultrafastq``)."""
        return tuple(a for a in self.applies_to if not a.startswith("dict:"))


_S = "ultrafastq.viz.result_views.schemas"
_R = "ultrafastq.viz.result_views.reports"
_F = "ultrafastq.viz.result_views.functions"
_T = "tests/test_viz_result_views.py::"


def _v(name: str, applies_to: tuple[str, ...], producers: tuple[str, ...], builder: str, panels: tuple[str, ...],
       title: str, group: str, *, keys: tuple[str, ...] = (), validity: str = "none", strip: str = "none") -> ResultView:
    from .examples import RESULT_EXAMPLE_CODE
    return ResultView(name=name, applies_to=applies_to, producers=producers, keys=frozenset(keys), builder=builder,
                      panels=panels, validity=validity, strip=strip, anchor=f"{_T}test_view_checks[{name}]",  # type: ignore[arg-type]
                      group=group, title=title, example=RESULT_EXAMPLE_CODE[name])


#: the 32 result views of the visual layer: name → view
RESULT_VIEWS: Mapping[str, ResultView] = MappingProxyType({v.name: v for v in (
    # the typed schemas of ultrafastq.results
    _v("spectrum", ("results.Spectrum",), ("experiment.run_experiment", "results.Spectrum.from_run"),
       f"{_S}:spectrum", ("spectrum_panel",), "harmonic spectra: the ensemble and the mean field, joint normalization",
       "schema", validity="extra", strip="inputs"),
    _v("gaussian_result", ("results.GaussianResult",),
       ("experiment.harmonic_quantum_state", "results.GaussianResult.from_harmonic_state"), f"{_S}:gaussian_result",
       ("ellipse_panel",), "the covariance ellipse of each harmonic mode, with its squeezing", "schema"),
    _v("certification", ("results.Certification",),
       ("expdata.certify_squeezing_calibrated", "expdata.certify_against_calibration", "results.Certification.from_test"),
       f"{_S}:certification", ("statistic_panel",), "a certification test: its statistic and p-value, certified or not",
       "schema", validity="statement"),
    _v("design_estimate", ("results.DesignEstimate",),
       ("hhg_click_statistics.shots_to_certify_antibunching", "qhhg.shots_to_certify_sub_sql",
        "applications.fluctuation_sensitivity", "results.DesignEstimate.from_band"),
       f"{_S}:design_estimate", ("band_panel",), "a design number with its band and method", "schema"),
    _v("helicity_spectrum", ("results.HelicitySpectrum",),
       ("applications.forbidden_harmonic_spectrum", "results.HelicitySpectrum.from_dict"), f"{_S}:helicity_spectrum",
       ("spectrum_panel",), "helicity-resolved yields, the forbidden orders marked", "schema"),
    _v("chain_response", ("results.ChainResponse",), ("results.ChainResponse.from_squeezing",),
       f"{_S}:chain_response", ("spectrum_panel", "buildup_panel"),
       "a chain's harmonic spectrum and the squeezing of its emission", "schema"),
    _v("propagation_record", ("results.PropagationRecord",),
       ("propagation.propagate_driver_state", "results.PropagationRecord.from_propagation"),
       f"{_S}:propagation_record", ("buildup_panel",), "coherence, purity and minimum variance along the medium",
       "schema"),
    _v("mode_spectrum", ("results.ModeSpectrum",),
       ("bsv_source.gain_dependent_modes", "results.ModeSpectrum.from_gain_dependent"), f"{_S}:mode_spectrum",
       ("buildup_panel",), "the mode number and the marginal width along the crystal", "schema"),
    # results and reports
    _v("drive_samples", ("drivers.DriveSamples",), ("drivers.sample_drive",), f"{_R}:drive_samples",
       ("phase_scatter_panel", "intensity_law_panel"), "a driver's weighted draws and their intensity histogram",
       "report", strip="meta"),
    _v("drive_estimate", ("drivers.DriveEstimate",), ("drivers.normal_order_moment", "drivers.estimate"),
       f"{_R}:drive_estimate", ("value_panel",), "an estimate with its standard error and effective sample size",
       "report"),
    _v("unfolding", ("measure.UnfoldingReport",), ("measure.response.ConfusionMatrix.invert",), f"{_R}:unfolding",
       ("pn_panel",), "the measured and the unfolded distributions, with the unfolding's diagnostics", "report"),
    _v("mixture_moments", ("channels.MixtureMoments",),
       ("channels.MixtureMoments.through", "propagation.quantum_open.propagate_open"), f"{_R}:mixture_moments",
       ("ellipse_panel",), "the covariance ellipse of a Gaussian mixture, its internal and mean parts", "report"),
    _v("propagation_result", ("channels.PropagationResult",), ("channels.propagate",), f"{_R}:propagation_result",
       ("ellipse_panel",), "the state after a channel chain, the chain as the strip", "report", strip="record"),
    _v("response_batch", ("qo_core.ResponseBatch",), ("qo_core.adapters.MediumResponse.response",),
       f"{_R}:response_batch", ("spectrum_panel",), "per-sample spectra on the batch's harmonics", "report"),
    _v("validity_report", ("qo_core.ValidityReport",), ("qhhg.routes.run_route", "questions.route_validity"),
       f"{_R}:validity_report", ("diagnostic_panel",), "a validity report: its verdict and diagnostics", "report",
       validity="statement"),
    _v("route_result", ("qo_core.RouteResult",), ("qhhg.routes.run_route",), f"{_R}:route_result",
       ("value_panel",), "a route's value with its budget and corrections", "report", validity="field:validity"),
    _v("observable_result", ("observables.ObservableResult",), ("observables.evaluate",), f"{_R}:observable_result",
       ("value_panel",), "an observable's value with its representation", "report"),
    _v("markov_report", ("open_systems.MarkovReport",),
       ("open_systems.MarkovReport.from_bath", "open_systems.few_mode_generator"), f"{_R}:markov_report",
       ("diagnostic_panel",), "the bath correlation time against the system's timescale", "report",
       validity="statement"),
    _v("open_result", ("open_systems.OpenResult",), ("open_systems.evolve",), f"{_R}:open_result",
       ("buildup_panel",), "expectation values in time, with their sampling bands", "report"),
    _v("few_mode_fit", ("open_systems.FewModeReport",), ("open_systems.io_modes.few_mode_fit",),
       f"{_R}:few_mode_fit", ("spectrum_panel",), "the fitted Lorentzian sum and its poles", "report"),
    _v("mqed_report", ("open_systems.MQEDReport",), ("open_systems.macroscopic.channel_from_green_function",),
       f"{_R}:mqed_report", ("diagnostic_panel",), "a macroscopic-QED channel: transmissivity, added noise, conditions",
       "report", validity="statement"),
    _v("hybrid_diagnostics", ("hybrid.HybridDiagnostics",),
       ("hybrid.HybridState", "hybrid.propagate", "hybrid.propagate_converged"), f"{_R}:hybrid_diagnostics",
       ("diagnostic_panel",), "the truncation evidence of a matter-field state", "report", validity="statement"),
    _v("compatibility", ("modes.CompatibilityReport",), ("modes.compatible",), f"{_R}:compatibility",
       ("diagnostic_panel",), "two mode specs and their mismatches", "report", validity="statement"),
    _v("amortized_gaussian", ("analysis.AmortizedGaussian",), ("analysis.AmortizedGaussian.fit",),
       f"{_R}:amortized_gaussian", ("value_panel",), "a fitted amortized posterior: its mean and 2σ band", "report"),
    _v("inverse_problem", ("analysis.InverseProblem",), ("analysis.InverseProblem.map",), f"{_R}:inverse_problem",
       ("spectrum_panel",), "the data against the forward model at the posterior mode", "report"),
    _v("detector_model", ("povm.DetectorModel",), ("povm.POVM.adjoint",), f"{_R}:detector_model",
       ("pn_panel",), "a detector's probes and the outcome probabilities its POVM predicts for them", "report"),
    # the dicts of six library functions
    _v("experiment", ("dict:experiment.run_experiment",), ("experiment.run_experiment",), f"{_S}:spectrum",
       ("spectrum_panel",), "harmonic spectra of a run: the ensemble and the mean field, joint normalization",
       "function", keys=("harmonics", "spectrum", "classical_spectrum", "validity"), validity="extra",
       strip="inputs"),
    _v("trajectories", ("dict:semiclassical.classical_trajectories",), ("semiclassical.classical_trajectories",),
       f"{_F}:trajectories", ("return_map_panel",), "return energy against birth phase", "function",
       keys=("phase", "return_energy", "return_time", "max_return_energy")),
    _v("force_panels", ("dict:qhhg.photon_statistics_force",), ("qhhg.photon_statistics_force",),
       f"{_F}:force_panels", ("buildup_panel",), "the excursions for E0 and E0 ± δE", "function",
       keys=("t", "x_mean", "x_plus", "x_minus", "return_energy_spread_up")),
    _v("buildup_result", ("dict:dynamics.harmonic_buildup",), ("dynamics.harmonic_buildup",), f"{_F}:buildup_result",
       ("buildup_panel",), "⟨n⟩, g² and squeezing of a harmonic in time", "function",
       keys=("times", "mean_n", "g2", "squeezing_db")),
    _v("rabbitt_trace", ("dict:expdesign.rabbitt_sidebands",), ("expdesign.rabbitt_sidebands",),
       f"{_F}:rabbitt_trace", ("sideband_trace_panel",), "a sideband's yield against delay, with its visibility",
       "function", keys=("signal", "visibility", "visibility_coherent")),
    _v("schmidt_weights", ("dict:theory.sfpg_schmidt_analysis", "dict:expdesign.schmidt_mode_decomposition"),
       ("theory.sfpg_schmidt_analysis", "expdesign.schmidt_mode_decomposition"), f"{_F}:schmidt_weights",
       ("schmidt_panel",), "Schmidt weights and the Schmidt number", "function", keys=("weights", "schmidt_number")),
)})

#: the views a package of layer 4 provides: name → (provider, title); listed whether or not the package is imported
PROVIDED: Mapping[str, tuple[str, str]] = MappingProxyType({
    "detector_reconstruction": ("ultrafastq.expdata", "a detector reconstructed from its probes: the POVM elements "
                                                      "and their fidelity"),
    "inference_result": ("ultrafastq.expdata", "an inference's posterior against its data"),
})

_REGISTRY: dict[str, ResultView] = dict(RESULT_VIEWS)


def register_result_view(view: ResultView) -> None:
    """Register a view (a later registration of the same name replaces the earlier one). A package of layer 4
    registers the views it provides when it is imported; their provider is that package."""
    if not isinstance(view, ResultView):
        raise TypeError(f"register_result_view takes a ResultView, not {type(view).__name__}")
    if ":" not in view.builder:
        raise ValueError(f"view {view.name!r}: the builder is a path \"package.module:function\", not "
                         f"{view.builder!r}")
    if not view.applies_to:
        raise ValueError(f"view {view.name!r}: it applies to no class and no dict")
    for a in view.applies_to:
        if a.startswith("dict:") and not view.keys:
            raise ValueError(f"view {view.name!r}: a dict view names the keys that identify its producer's dict")
    if view.strip not in ("inputs", "record", "meta", "none"):
        raise ValueError(f"view {view.name!r}: unknown strip source {view.strip!r}")
    _REGISTRY[view.name] = view


def registered() -> Mapping[str, ResultView]:
    """The registered views, read-only."""
    return MappingProxyType(_REGISTRY)


def get_result_view(name: str) -> ResultView:
    """The registered view ``name``; ``NotDrawable`` naming the provider to import, or the views near the name."""
    from ..adapters import NotDrawable
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in PROVIDED:
        raise NotDrawable(f"the result view {name!r} is provided by {PROVIDED[name][0]}: import it to register the view")
    from ..mechanisms.registry import _distance
    near = sorted(_REGISTRY, key=lambda n: _distance(n, name))[:3]
    raise NotDrawable(f"no result view {name!r}; views near it: {', '.join(near)} (viz.list_result_views())")


def list_result_views(obj: Any = None, *, group: Optional[str] = None) -> list[ResultView]:
    """The registered views, in registry order: those that draw ``obj`` (a result, a report, a function's dict), or
    those of ``group`` (``"schema"``, ``"report"``, ``"function"``). Views a package of layer 4 provides are listed
    once that package is imported (:data:`PROVIDED` names them all)."""
    out = list(_REGISTRY.values())
    if group is not None:
        if group not in GROUPS and group != "provided":
            raise ValueError(f"unknown group {group!r}; choose from {', '.join(GROUPS)}")
        out = [v for v in out if v.group == group]
    if obj is not None:
        from .dispatch import views_for
        names = {v.name for v in views_for(obj)}
        out = [v for v in out if v.name in names]
    return out
