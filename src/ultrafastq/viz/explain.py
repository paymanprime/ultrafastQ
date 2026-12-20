# SPDX-License-Identifier: MIT
"""``viz.explain``: setup, mechanism and observable as one figure.

A user sees one story: what they built (the setup), what it does (the mechanism) and what it gives (the observable).

* **The setup** is the scenario's drawing (``Scenario.scene()``), its notes numbered on the drawing and listed
  under the whole figure.
* **The mechanism** is a mechanism view, chosen by the table of defaults (:data:`TARGET_VIEWS`,
  :data:`SFA_DRIVER_VIEWS`) for the scenario's (target kind, driver kind) and computed from the values the scenario
  states (``Scenario.mechanism_inputs``). A view that draws objects rather than scenarios (:data:`OBJECT_VIEWS`) draws
  the scenario's driver or target, built alone once its own values are stated.
* **The observable** is computed with the scenario's own model and settings by the route of :data:`OBSERVABLES`:
  ``run_experiment`` for atoms (the SFA at the sampling rule of ``semiclassical.sfa.headroom_pts_per_cycle``, the 1D
  and the 3D TDSE on the kind's own grid; :data:`N_NODES` intensity nodes for a quantum driver), the single-trajectory
  burst spectra of a molecule, the band model's response for a crystal, the yield law of a phenomenological solid, the
  g(n) of a perturbative one, the electron statistics of a tip, the single-shot durations of a free field. Every
  route the visual layer can call is computed, however long it takes: a 3D TDSE run takes a minute or more, H2+'s
  single trajectory about 45 s. The result is cached by the
  scenario's fingerprint, so a second draw computes nothing. ``observable="outline"`` draws the observable's axis with
  what the library gives in closed form instead (the three-step cutoff, the two-centre minimum, the stated
  conditions) and names the call that computes it. Questions of layer 4 (the photon statistics a counting detector
  records, a gas jet's macroscopic g2) are computed by ``questions.explain(name, scenario)``, which passes its Answer
  here (``answer=``).

Each panel states how it came about (``ExplainScene.modes``): computed, given (a result or an Answer passed in),
outline, needs (the values the scenario leaves unstated, with how to set them), refused (with the library's reason),
not_implemented. A panel never fails the figure, and ``build()`` is called only once every value the panel needs is
stated. Each element keeps one colour in every panel (:class:`ElementKey`, the ``element`` tags): the driver's beam
in the setup, its field, law and nodes in the mechanism, its cutoffs in the observable; the emitted light keeps the
harmonic colour, and references are quiet and dashed.

``viz`` never imports ``scenario``: a scenario is recognised by its methods, and the tables are keyed by the kind
names of ``Scenario.to_dict()``.
"""

from __future__ import annotations

import dataclasses
import math
import re
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, Sequence

import numpy as np

from .scene import (
    Axis,
    Card,
    ElementKey,
    ExplainScene,
    Label,
    Mark,
    MechanismScene,
    Plot,
    ResultScene,
    Scene,
    Series,
    Validity,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["explain", "explain_scene", "TARGET_VIEWS", "SFA_DRIVER_VIEWS", "OBJECT_VIEWS", "OBSERVABLES", "MEDIA",
           "DETECTORS", "CLASS_KINDS", "N_NODES", "kind_rows", "clear_cache", "is_scenario", "cache_info"]

#: the mechanism view of each target kind (``None``: chosen by the driver, :data:`SFA_DRIVER_VIEWS`)
TARGET_VIEWS: Mapping[str, Optional[str]] = {
    "atom/sfa": None, "atom/tdse1d": "three_step", "atom/tdse3d": "orbitals", "molecule/tdse3d": "two_centre",
    "material/sbe": "band_transitions", "material/phenomenological": "intensity_law",
    "material/perturbative": "photon_ladder", "tip/multiphoton": "electron_counting",
    "tip/metal_emission": "electron_counting", "free_field/none": None}
#: the mechanism view of an atom in the SFA (and of a free field), by the driver's kind (``None``: the library has
#: no such driver yet)
SFA_DRIVER_VIEWS: Mapping[str, Optional[str]] = {
    "coherent": "three_step", "bsv": "intensity_ensemble", "thermal": "intensity_ensemble",
    "bsv_schmidt": "single_shots", "amplitude_squeezed": "phase_space", "phase_squeezed": "phase_space",
    "two_colour": "field_object", "bicircular": "bicircular_rosette", "heavy_tail": "intensity_law",
    "pump_plus_bsv_seed": None}
#: the views that draw library objects, not scenarios (or a scenario's kinds only in part: ``intensity_law`` reads
#: the laws of BSV, thermal and coherent drivers from the scenario, a heavy tail's from the driver): the part of the
#: scenario they draw
OBJECT_VIEWS: Mapping[str, str] = {"single_shots": "driver", "phase_space": "driver", "field_object": "driver",
                                   "photon_ladder": "driver", "band_transitions": "target", "intensity_law": "driver"}
#: the views whose quantum-light curves depict the driver itself (its law, its photon ladder, its shots, its field's
#: fluctuations): an explanation draws them in the driver's colour
DRIVER_LIGHT_VIEWS = frozenset({"intensity_law", "intensity_ensemble", "photon_ladder", "single_shots",
                                "field_object"})
#: the observable of each target kind: (what it is, the route, the call that computes it)
OBSERVABLES: Mapping[str, tuple[str, str, str]] = {
    "atom/sfa": ("harmonic spectrum", "run", "experiment.run_experiment (the SFA at the sampling rule)"),
    "atom/tdse1d": ("harmonic spectrum", "run", "experiment.run_experiment (the 1D TDSE, seconds per shot)"),
    "atom/tdse3d": ("harmonic spectrum", "run", "experiment.run_experiment (the 3D TDSE, a minute or more per shot)"),
    "molecule/tdse3d": ("burst spectra and the two-centre minimum", "molecule",
                        "tdse3d.molecular_spectra.single_trajectory_spectra (about 45 s)"),
    "material/sbe": ("harmonic spectrum", "solid", "solids.SolidResponse.response"),
    "material/phenomenological": ("yield against mean intensity", "yield", "qhhg.bsv_solid_hhg.harmonic_yield"),
    "material/perturbative": ("g(n) enhancement", "superbunching", "qhhg.superbunching"),
    "tip/multiphoton": ("electron number P(N)", "photoemission", "theory.bsv_photoemission_statistics"),
    "tip/metal_emission": ("electron number P(N)", "tip", "strong_field.tip_statistics.electron_statistics"),
    "free_field/none": ("pulse durations", "durations", "bsv_source.single_shot_ensemble")}
#: what a medium changes
MEDIA: Mapping[str, str] = {
    "gas_jet": "the observable is the single atom's; the jet's macroscopic g2 is "
               "questions.explain('macroscopic_harmonic_g2', scenario)",
    "film": "the geometry only"}
#: how a detector records the observable
DETECTORS: Mapping[str, str] = {
    "spectrometer": "the spectrum as the spectrometer records it (its record, drawn dotted)",
    "pnr": "the harmonic photon statistics a PNR detector records: questions.explain('harmonic_statistics', "
           "scenario, order=..., coupling=...)",
    "click": "the harmonic click statistics: questions.explain('harmonic_statistics', scenario, order=..., "
             "coupling=...)",
    "homodyne": "the quadrature statistics: no route of the library computes them for a scenario yet",
    "electron_counter": "P(N) through the counter (drawn dotted)"}
#: the kinds of library objects (by class name), for a result or a setup: what ``Scenario.build()`` builds
CLASS_KINDS: Mapping[str, str] = {
    "CoherentDriver": "driver/coherent", "BSVDriver": "driver/bsv", "ThermalDriver": "driver/thermal",
    "AmplitudeSqueezedDriver": "driver/amplitude_squeezed", "PhaseSqueezedDriver": "driver/phase_squeezed",
    "PumpProbeDriver": "driver/two_colour", "BicircularDriver": "driver/bicircular",
    "HeavyTailDriver": "driver/heavy_tail", "GasJet": "target/atom/sfa", "TDSEAtom1D": "target/atom/tdse1d",
    "TDSEAtom3D": "target/atom/tdse3d", "Material": "target/material/sbe", "NanotipMedium": "target/tip/multiphoton"}
#: the intensity nodes of a quantum driver's ensemble
N_NODES = 8
#: the nodes of a crystal's ensemble (each a band-model run)
SOLID_NODES = 4

ObservableMode = Literal["auto", "compute", "outline"]
_CACHE: "OrderedDict[tuple[Any, ...], tuple[Any, str, float]]" = OrderedDict()
_CACHE_SIZE = 32
_COMPUTED: list[tuple[Any, ...]] = []        # the keys computed (not served from the cache), for the cache test


def clear_cache() -> None:
    """Forget the observables computed so far."""
    _CACHE.clear()
    _COMPUTED.clear()


def cache_info() -> dict[str, Any]:
    """The cache of observables: its size and the keys computed so far (each computed once until cleared)."""
    return {"size": len(_CACHE), "computed": list(_COMPUTED)}


def is_scenario(obj: Any) -> bool:
    """A scenario, recognised by its methods (``viz`` never imports ``scenario``)."""
    return all(callable(getattr(obj, n, None)) for n in ("to_dict", "unstated", "fingerprint", "mechanism_inputs",
                                                        "scene"))


def kind_rows() -> list[tuple[str, str, str, str]]:
    """The table of defaults as rows (kind, mechanism, observable, route), for the documentation and the tests."""
    rows = []
    for k, v in SFA_DRIVER_VIEWS.items():
        if k == "bicircular":
            obs, route = "allowed orders and helicities", "structured_light.bicircular_allowed_harmonics (outline: " \
                                                          "run_experiment refuses a rotating field)"
        elif k == "heavy_tail":
            obs, route = "refused", "run_experiment refuses a law whose mean and variance diverge"
        elif v is None:
            obs, route = "not implemented", "build() raises NotImplementedError"
        else:
            obs, route = "harmonic spectrum", OBSERVABLES["atom/sfa"][2]
        rows.append((f"driver/{k}", f"{v or 'not-implemented card'} (on atom/sfa)", obs, route))
    for k, v in TARGET_VIEWS.items():
        what, _, call = OBSERVABLES[k]
        rows.append((f"target/{k}", v or "by the driver", what, call))
    for k, v in MEDIA.items():
        rows.append((f"medium/{k}", "the target's", v, "—"))
    for k, v in DETECTORS.items():
        rows.append((f"detector/{k}", "—", v, "—"))
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# cards and lines
# ---------------------------------------------------------------------------------------------------------------------

def _line(text: str, source: str, provenance: str = "computed", cid: str = "card", role: str = "note") -> Label:
    return Label(text=text, value=None, unit=None, source=source, provenance=provenance,  # type: ignore[arg-type]
                 anchor=cid, role=role)  # type: ignore[arg-type]


def _fix(field: str) -> str:
    head, _, rest = field.partition(".")
    if head == "driver" and rest.startswith("params."):
        return f"Scenario.with_(driver_params={{{rest[len('params.'):]!r}: ...}})"
    if head == "driver" and "." not in rest:
        return f"Scenario.with_({rest}=...)"
    if head == "conditions":
        return f"Scenario.with_(conditions={{..., {rest!r}: ...}})"
    return f"Scenario.with_({head}=...)"


def _needs_card(cid: str, title: str, fields: Sequence[tuple[str, Optional[str]]], *, axis: Optional[Axis] = None,
                marks: tuple[Mark, ...] = ()) -> Card:
    seen: dict[str, Optional[str]] = {}
    for f, fix in fields:
        seen.setdefault(f, fix)
    lines = tuple(Label(text=f"{f} is unstated: set it with {fix or _fix(f)}", value=None, unit=None, source=f,
                        provenance="unstated", anchor=cid, role="note") for f, fix in seen.items())
    return Card(kind="needs", title=title, lines=lines, id=cid, axis=axis, marks=marks)


def _refused_card(cid: str, title: str, reason: str, source: str) -> Card:
    return Card(kind="refused", title=title, id=cid, lines=(_line(reason, source, "computed", cid),))


def _not_implemented_card(cid: str, title: str, reason: str) -> Card:
    return Card(kind="not_implemented", title=title, id=cid,
                lines=(_line(reason, "scenario.kind_table", "computed", cid),))


class _Needs(Exception):
    """A route needs values the scenario leaves unstated: (field, fix) each."""

    def __init__(self, fields: Sequence[tuple[str, Optional[str]]], extra: Optional[dict[str, Any]] = None) -> None:
        super().__init__(", ".join(f for f, _ in fields))
        self.fields = list(fields)
        self.extra = extra or {}


class _Refused(Exception):
    def __init__(self, reason: str, source: str) -> None:
        super().__init__(reason)
        self.reason, self.source = reason, source


# ---------------------------------------------------------------------------------------------------------------------
# reading a scenario without building it
# ---------------------------------------------------------------------------------------------------------------------

def _kinds(d: Mapping[str, Any]) -> tuple[str, str, Optional[str], Optional[str]]:
    drv = (d.get("driver") or {}).get("kind") or ""
    tgt = d.get("target") or {}
    target = f"{tgt.get('kind')}/{tgt.get('model') or 'none'}"
    med = (d.get("medium") or {}).get("kind") if d.get("medium") else None
    det = (d.get("detector") or {}).get("kind") if d.get("detector") else None
    return drv, target, med, det


def _inputs(sc: Any, needs: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """``Scenario.mechanism_inputs`` (never builds)."""
    return dict(sc.mechanism_inputs(dict(needs))) if needs else {}


def _value(sc: Any, field: str) -> Any:
    """The scenario's value of a field or derived quantity, or ``None`` where it is unstated or absent."""
    rec = _inputs(sc, {"x": field}).get("x", {})
    if rec.get("provenance") in ("unstated", "absent"):
        return None
    return rec.get("value")


def _require(sc: Any, *fields: str) -> dict[str, Any]:
    """The values of ``fields`` (fields of ``to_dict`` or derived quantities); :class:`_Needs` names the unstated
    ones with their fixes."""
    recs = _inputs(sc, {f: f for f in fields})
    missing = [(str(r.get("source") or f), r.get("fix")) for f, r in recs.items()
               if r.get("provenance") == "unstated" or (r.get("value") is None and r.get("provenance") != "absent")]
    if missing:
        raise _Needs(missing)
    return {f: r.get("value") for f, r in recs.items()}


def _unstated_of(unstated: Sequence[str], *prefixes: str) -> list[tuple[str, Optional[str]]]:
    return [(f, None) for f in unstated if f.startswith(prefixes)]


def _condition(d: Mapping[str, Any], name: str) -> Any:
    return (d.get("conditions") or {}).get(name)


def _gamma_modes(d: Mapping[str, Any]) -> Optional[float]:
    """The mode number M of the Gamma intensity law (shape M/2) of the scenario's driver: M for degenerate BSV, 2M for
    one arm of a twin beam, 2 for thermal light, ``inf`` for coherent light; ``None`` for a driver without one."""
    drv = d["driver"]
    p = dict(drv.get("params") or {})
    kind = p.get("base") if drv["kind"] == "two_colour" else drv["kind"]
    if kind == "bsv":
        m = p.get("n_modes")
        if m is None:
            return None
        return float(m) if p.get("statistics", "degenerate") == "degenerate" else 2.0 * float(m)
    if kind == "thermal":
        return 2.0
    if kind == "coherent":
        return math.inf
    return None


# ---------------------------------------------------------------------------------------------------------------------
# the mechanism panel
# ---------------------------------------------------------------------------------------------------------------------

def _mechanism_view(driver: str, target: str) -> Optional[str]:
    if target in ("atom/sfa", "free_field/none"):
        return SFA_DRIVER_VIEWS.get(driver)
    return TARGET_VIEWS.get(target)


def _implemented(kinds: Mapping[str, Any], key: str) -> bool:
    return bool((kinds.get(key) or {}).get("implemented", True))


def _kind_table(sc: Any) -> Mapping[str, Any]:
    import importlib
    try:
        return importlib.import_module(type(sc).__module__).kind_table()  # type: ignore[no-any-return]
    except Exception:                                    # noqa: BLE001 - a scenario of another provider: all built
        return {}


def _driver_reason(sc: Any) -> Optional[str]:
    """Why the scenario's driver cannot be built (its kind's NotImplementedError), or ``None``."""
    try:
        sc.driver.build()
    except NotImplementedError as exc:
        return str(exc)
    except Exception:                                    # noqa: BLE001 - another reason: not this card's
        return None
    return None


def _sampling_rule(sc: Any, d: Mapping[str, Any]) -> int:
    """The SFA's points per cycle at the sampling rule: the headroom above the three-step cutoff of the
    mean field (coherent and squeezed drivers) or of three times the mean intensity (BSV and thermal light), at least
    the library's floor of 200 (``semiclassical.sfa.headroom_pts_per_cycle``)."""
    from ..semiclassical.sfa import headroom_pts_per_cycle
    v = _require(sc, "target.Ip", "driver.ponderomotive_au", "driver.omega_au")
    kind = d["driver"]["kind"]
    if kind == "two_colour":
        kind = (d["driver"].get("params") or {}).get("base", "coherent")
    k = 1.0 if kind in ("coherent", "amplitude_squeezed", "phase_squeezed") else 3.0
    nc = (float(v["target.Ip"]) + 3.17 * k * float(v["driver.ponderomotive_au"])) / float(v["driver.omega_au"])
    return int(headroom_pts_per_cycle(nc))


def _object_params(name: str, sc: Any, built: Any) -> dict[str, Any]:
    """What a view of objects reads from the scenario: the stated field, carrier and duration; the driver's modes."""
    out: dict[str, Any] = {}
    e0, om, nc = _value(sc, "driver.E0_au"), _value(sc, "driver.omega_au"), _value(sc, "driver.n_cycles")
    if name == "single_shots":                   # the modes and the law are the driver's own, read from it
        if e0 is not None:
            out["mean_E0"] = float(e0)
        if om is not None:
            out["omega"] = float(om)
    elif name == "field_object":
        if e0 is not None:
            out["mean_E0"] = float(e0)
        if om is not None:
            out["omega"] = float(om)
        if nc is not None:
            out["n_cycles"] = float(nc)
    elif name == "band_transitions":
        if e0 is not None:
            out["E0"] = float(e0)
        if om is not None:
            out["omega"] = float(om)
        if nc is not None:
            out["n_cycles"] = float(nc)
    return out


def _derived_params(scene: Any, name: str, given: Mapping[str, Any]) -> Any:
    """The parameters the explanation sets by a rule, labelled derived."""
    if name != "intensity_ensemble" or "pts_per_cycle" in given:
        return scene
    labs = tuple(dataclasses.replace(lab, text=f"{lab.text} (the sampling rule)", provenance="derived",
                                     source="sfa.headroom_pts_per_cycle")
                 if lab.source == "intensity_ensemble.pts_per_cycle" else lab for lab in scene.parameters)
    return dataclasses.replace(scene, parameters=labs)


def _driver_words(drv: str) -> str:
    """A driver kind in words, as the scenario's drawing names it."""
    from .scenario import DRIVER_NAMES
    if drv == "pump_plus_bsv_seed":
        return "coherent pump + BSV seed"
    name = DRIVER_NAMES.get(drv)
    return name if name is not None else f"{drv.replace('_', ' ')} driver"


def _mechanism(sc: Any, d: Mapping[str, Any], name: Optional[str], unstated: Sequence[str],
               params: Mapping[str, Any], kinds: Mapping[str, Any]) -> tuple[Any, str]:
    """The mechanism panel of a scenario and its mode."""
    from .adapters import NotDrawable
    from .mechanisms import mechanism_scene
    from .mechanisms.registry import _applies, get_view
    drv, target, _, _ = _kinds(d)
    if not _implemented(kinds, f"driver/{drv}"):
        reason = _driver_reason(sc) or f"the {drv} driver is not a library driver yet"
        return _not_implemented_card("mechanism", f"no mechanism: the {_driver_words(drv)}", reason), "not_implemented"
    if name is None:
        if not _implemented(kinds, f"driver/{drv}"):
            reason = _driver_reason(sc) or f"the {drv} driver is not a library driver yet"
            return _not_implemented_card("mechanism", f"no mechanism: the {_driver_words(drv)}", reason), "not_implemented"
        return _refused_card("mechanism", "no mechanism view", f"no view draws a {drv} driver on a {target} target",
                             "viz.explain.TARGET_VIEWS"), "refused"
    try:
        view = get_view(name)
    except (KeyError, ValueError, NotDrawable) as exc:
        return _refused_card("mechanism", f"{name}: no such view", str(exc), "viz.list_mechanisms"), "refused"
    extra = dict(params)
    if _applies(view, sc):
        needs = {}
        for p in view.params:
            if p.name in extra or p.optional:
                continue
            src = next((s for s in p.sources if s.startswith("scenario:")), None)
            if src is not None:
                needs[p.name] = src[len("scenario:"):]
        recs = _inputs(sc, needs)
        # an unstated value, or a condition the scenario does not hold
        missing = [(str(r.get("source")), r.get("fix")) for r in recs.values() if r.get("provenance") == "unstated"
                   or (r.get("provenance") == "absent" and str(r.get("source", "")).startswith("conditions."))]
        if missing:
            return _needs_card("mechanism", f"{name}: needs", missing), "needs"
        if name == "intensity_ensemble":
            # the observable's sampling rule, so that the nodes' spectra reach their cutoffs as the observable's run
            # does (the view's own 4-cycle pulses: 0.45 s for argon-bsv, against 1.7 s at its 8 cycles)
            try:
                extra.setdefault("pts_per_cycle", _sampling_rule(sc, d))
            except _Needs:
                pass
        try:
            return _derived_params(mechanism_scene(sc, name, **extra), name, params), "computed"
        except NotDrawable as exc:
            if name not in OBJECT_VIEWS:
                return _refused_card("mechanism", f"{name}: refused", str(exc), f"viz.mechanism.{name}"), "refused"
            extra = dict(params)              # the view draws the object (a heavy tail's law), not the scenario's kind
    part = OBJECT_VIEWS.get(name)
    if part is None:
        return _refused_card("mechanism", f"{name}: refused", f"the view {name!r} does not draw this scenario "
                             f"(it applies to {', '.join(view.applies_to) or 'parameters only'})",
                             "viz.list_mechanisms"), "refused"
    if part == "driver" and not _implemented(kinds, f"driver/{drv}"):
        reason = _driver_reason(sc) or f"the {drv} driver is not a library driver yet"
        return _not_implemented_card("mechanism", f"no mechanism: the {_driver_words(drv)}", reason), "not_implemented"
    missing = _unstated_of(unstated, f"{part}.params.")
    if missing:
        return _needs_card("mechanism", f"{name}: needs", missing), "needs"
    try:
        built = sc.driver.build() if part == "driver" else sc.target.build()
    except NotImplementedError as exc:
        return _not_implemented_card("mechanism", f"no mechanism: {part}", str(exc)), "not_implemented"
    except (ValueError, TypeError, KeyError) as exc:
        return _refused_card("mechanism", f"{name}: refused", str(exc), f"{part}.build"), "refused"
    if built is None:
        return _refused_card("mechanism", f"{name}: refused", f"the {part} of this kind is no library object",
                             f"{part}.build"), "refused"
    for k, v in _object_params(name, sc, built).items():
        extra.setdefault(k, v)
    try:
        return mechanism_scene(built, name, **extra), "computed"
    except NotDrawable as exc:
        return _refused_card("mechanism", f"{name}: refused", str(exc), f"viz.mechanism.{name}"), "refused"
    except NotImplementedError as exc:
        return _not_implemented_card("mechanism", f"{name}: not implemented", str(exc)), "not_implemented"


# ---------------------------------------------------------------------------------------------------------------------
# result scenes the explanation builds
# ---------------------------------------------------------------------------------------------------------------------

def _scene(view: str, title: str, description: str, panels: Sequence[Any], caption: str, validity: Validity, *,
           parameters: Sequence[Label] = (), notes: Sequence[str] = (), ncols: int = 1) -> ResultScene:
    return ResultScene(view=view, title=title, description=description, panels=tuple(panels), ncols=ncols,
                       validity=validity, parameters=tuple(parameters), caption=caption, footnotes=tuple(notes))


def _stated(text: str, value: Any, source: str, anchor: str) -> Label:
    return Label(text=text, value=value, unit=None, source=source, provenance="stated", anchor=anchor,  # type: ignore[arg-type]
                 role="param")


def _stated_mark(kind: str, at: float, text: str, source: str, anchor: str, *, role: str = "ink",
                 style: str = "dotted") -> Mark:
    return Mark(kind=kind, at=(float(at),), label=_stated(text, float(at), source, anchor),  # type: ignore[arg-type]
                role=role, style=style)  # type: ignore[arg-type]


def _three_step_mark(sc: Any, anchor: str) -> Optional[Mark]:
    """The mean field's three-step cutoff (Ip + 3.17 Up)/ω, in the driver's colour, dotted: a closed form, apart from
    the run's knees (the ensemble's solid, the coherent drive's dashed)."""
    from .mechanisms.panels import mark
    try:
        v = _require(sc, "target.Ip", "driver.E0_au", "driver.omega_au")
    except _Needs:
        return None
    from ..semiclassical import cutoff_energy
    w = float(v["driver.omega_au"])
    hc = float(cutoff_energy(float(v["target.Ip"]), float(v["driver.E0_au"]), w)) / w
    return mark("vline", (hc,), f"H{hc:.1f} = (Ip + 3.17 Up)/ω, mean field", "semiclassical.cutoff_energy",
                anchor=anchor, role="driver", style="dotted", value=hc)


def _with_series(scene: ResultScene, panel_id: str, series: Sequence[Series] = (), marks: Sequence[Mark] = (),
                 notes: Sequence[str] = ()) -> ResultScene:
    panels = []
    for p in scene.panels:
        if isinstance(p, Plot) and p.id == panel_id:
            p = dataclasses.replace(p, series=p.series + tuple(series), marks=p.marks + tuple(marks))
        panels.append(p)
    return dataclasses.replace(scene, panels=tuple(panels), footnotes=scene.footnotes + tuple(notes))


def _obs_run(sc: Any, d: Mapping[str, Any], unstated: Sequence[str]) -> ResultScene:
    """An atom's spectrum: ``run_experiment`` with the scenario's own medium, at its cycles (the SFA at the sampling
    rule), :data:`N_NODES` nodes for a quantum driver; the spectrometer's record of it."""
    from .result_views import result_scene
    _drv, target, med, det = _kinds(d)
    missing = _unstated_of(unstated, "driver.", "target.")
    if missing:
        raise _Needs(missing)
    from ..experiment import run_experiment
    b = sc.build()
    kw: dict[str, Any] = {"n_cycles": float(b.n_cycles)}
    if target == "atom/sfa":
        kw["pts_per_cycle"] = _sampling_rule(sc, d)
    try:
        out = run_experiment(b.driver, b.medium, b.E0_au, b.omega_au, n_samples=N_NODES, rng=np.random.default_rng(0),
                             **kw)
    except (ValueError, TypeError) as exc:
        raise _Refused(str(exc), "experiment.run_experiment") from None
    h = np.asarray(out["harmonics"], float)
    ends = [float(v) for v in (out.get("cutoff"), out.get("classical_cutoff")) if v is not None and np.isfinite(v)]
    cut = _three_step_mark(sc, "spectra")
    if cut is not None:
        ends.append(float(cut.at[0]))
    x_hi = float(min(h.max(), max(1.6 * max(ends, default=h.max()), 30.0)))       # the spectrum, not the empty range
    scene = result_scene(out, strip=False, xlim=(float(h.min()), x_hi))
    marks = [m for m in (cut,) if m is not None]
    series: list[Series] = []
    notes = []
    if det == "spectrometer" and b.detector is not None and callable(getattr(b.detector, "record", None)):
        from .mechanisms.panels import lab
        h, S = np.asarray(out["harmonics"], float), np.asarray(out["spectrum"], float)
        rec = b.detector.record(h, S)
        r = np.asarray(rec["recorded"], float)
        C = out.get("classical_spectrum")
        top = float(max(np.max(S), np.max(np.asarray(C, float)) if C is not None else 0.0))
        keep = r > 0
        if keep.any() and top > 0:
            series.append(Series("line", {"x": h[keep], "y": np.maximum(r[keep] / top, 1e-10)}, "harmonic",
                                 "povm.spectrometer.record", label=lab("as the spectrometer records it",
                                                                       "povm.spectrometer.record", anchor="spectra"),
                                 style="dotted"))
    if med == "gas_jet":
        notes.append("Single atom: the gas jet's macroscopic response (its phase matching and g2) is "
                     "questions.explain('macroscopic_harmonic_g2', scenario).")
    if det in ("pnr", "click"):
        notes.append(f"The {det} detector's photon statistics are questions.explain('harmonic_statistics', scenario, "
                     f"order=..., coupling=...).")
    scene = _with_series(scene, "spectra", series, marks, notes)
    scene = _ensemble_limits(scene, out, b, d)
    # the nodes and their weights are the mechanism's (intensity_ensemble draws them): the observable keeps its spectra
    if len(scene.panels) > 1:
        scene = dataclasses.replace(scene, panels=tuple(p for p in scene.panels if getattr(p, "id", "") != "nodes"))
    if target != "atom/sfa":
        scene = dataclasses.replace(scene, title=f"{scene.title or 'harmonic spectra'} "
                                                 f"({target.split('/')[1].upper()})")
    return scene


def _ensemble_limits(scene: ResultScene, out: Mapping[str, Any], b: Any, d: Mapping[str, Any]) -> ResultScene:
    """The limits of a quantum driver's node ensemble, carried onto the observable's badge: the top node against barrier
    suppression, the nodes' mean intensity against the stated one, and the cutoffs of the nodes' fall-off said
    unconverged at so few nodes."""
    from .mechanisms.validity import check, verdict_check
    from .result_views.common import computed
    nodes, w = out.get("amplitude_nodes"), out.get("weights")
    if nodes is None or w is None or np.size(nodes) < 2:
        return scene
    E = np.abs(np.asarray(nodes, float))
    wn = np.asarray(w, float) / max(float(np.sum(w)), 1e-300)
    rel = (E / float(b.E0_au)) ** 2
    m1 = float(np.sum(wn * rel))
    checks = list(scene.validity.checks)
    have = {c.name for c in checks}                      # the run's badge already carries them
    # as the run's own badge: the strong-field approximation's gas jet only (result_views.validity.run_limits)
    if "top node I/I_BSI" not in have and type(b.medium).__name__ == "GasJet":
        try:
            from ..strong_field.ionization_rates import barrier_suppression_field
            top = (float(E.max()) / float(barrier_suppression_field(float(getattr(b.medium, "Ip", 0.5))))) ** 2
            checks.append(check("top node I/I_BSI", top, (0.0, 1.0), "strong_field.ionization_rates"))
        except Exception:                                # noqa: BLE001 - no barrier-suppression field for this medium
            pass
    if "the cutoffs of the fall-off" not in have:
        checks.append(verdict_check("the cutoffs of the fall-off", f"{E.size} nodes: not converged",
                                    "experiment.run_experiment", statuses={f"{E.size} nodes: not converged": "edge"}))
    from .scene import worst_status
    # the clause once
    clause = f"the {E.size} stratified nodes' own limits"
    model = scene.validity.model if clause in scene.validity.model else (
        scene.validity.model + f"; {clause} (the mechanism's checks)")
    v = dataclasses.replace(scene.validity, checks=tuple(checks), status=worst_status(c.status for c in checks),
                            model=model, word=None)
    params = tuple(dataclasses.replace(lab, text=f"{lab.text} ({E.size} nodes, not converged)")
                   if "−25 dB" in lab.text else lab for lab in scene.parameters)
    if not any(lab.text.startswith("Σ w I/⟨I⟩ of the nodes") for lab in params):    # printed once
        params += (computed(f"⟨I⟩ of the nodes / the stated ⟨I⟩ = {m1:.3f}", m1, "experiment.ensemble_nodes"),)
    # the knee's label stays short, at its own line: the check and the note say what its nodes leave unconverged
    panels = list(scene.panels)
    notes = scene.footnotes
    if abs(m1 - 1.0) > 0.02:
        notes += (f"The {E.size} stratified nodes average {m1:.3f} of the stated mean intensity: the ensemble runs "
                  f"{100 * abs(1 - m1):.1f} % {'below' if m1 < 1 else 'above'} the mean-field reference, which biases "
                  f"their ratio.",)
    return dataclasses.replace(scene, validity=v, parameters=params, panels=tuple(panels), footnotes=notes)


def _obs_bicircular(sc: Any, d: Mapping[str, Any]) -> ResultScene:
    """The orders and helicities a bicircular field allows (its dynamical symmetry): ``run_experiment`` refuses the
    rotating field (it needs a two-dimensional target), so the spectrum is outlined by the selection rule."""
    from ..structured_light import bicircular_allowed_harmonics
    from .mechanisms.panels import lab
    from .mechanisms.validity import verdict_check
    p = dict(d["driver"].get("params") or {})
    q_top = 25
    try:
        v = _require(sc, "target.Ip", "driver.E0_au", "driver.omega_au")
        from ..semiclassical import cutoff_energy
        w = float(v["driver.omega_au"])
        q_top = int(max(13, min(40, math.ceil(1.2 * cutoff_energy(float(v["target.Ip"]), float(v["driver.E0_au"]), w)
                                                / w))))
    except _Needs:
        pass
    rule = bicircular_allowed_harmonics(q_top)
    src = "structured_light.bicircular_allowed_harmonics"
    plus = [q for q in rule["allowed"] if rule["helicity"][q] > 0]
    minus = [q for q in rule["allowed"] if rule["helicity"][q] < 0]
    s_plus = Series("bars", {"x": np.asarray(plus, float), "y": np.ones(len(plus)), "width": np.full(len(plus), 0.5)},
                    "harmonic", src, label=lab("helicity +1 (3n + 1)", src, anchor="orders"))
    s_minus = Series("bars", {"x": np.asarray(minus, float), "y": -np.ones(len(minus)),
                              "width": np.full(len(minus), 0.5)}, "harmonic", src,
                     label=lab("helicity −1 (3n − 1)", src, anchor="orders"))
    forb = Series("scatter", {"x": np.asarray(rule["forbidden"], float), "y": np.zeros(len(rule["forbidden"]))},
                  "quiet", src, label=lab("forbidden (3n)", src, anchor="orders"))
    panel = Plot("orders", (s_plus, s_minus, forb), Axis("harmonic order", limits=(0.0, q_top + 1.0)),
                 Axis("helicity", limits=(-1.6, 1.6), ticks=((-1.0, "−1"), (0.0, "0"), (1.0, "+1"))),
                 title="allowed orders and helicities")
    flat = str(p.get("envelope", "flat")) == "flat"
    chk = verdict_check("dynamical symmetry", "exact" if flat else "approximate", src)
    validity = Validity(model="the selection rule of counter-rotating ω and 2ω fields: 3n ± 1 allowed with helicity "
                              "±1, 3n forbidden (exact for a flat envelope; a ramp breaks the symmetry weakly)",
                        checks=(chk,), status=chk.status, word="selection rule" if flat else "approximate rule")
    notes = ("run_experiment refuses a bicircular field: its field rotates in the plane, while run_experiment's media "
             "respond to a linearly polarized field. The intensities need a two-dimensional target "
             "(applications.forbidden_harmonic_spectrum, media.vector_response on a lattice).",)
    return _scene("observable:bicircular_orders", "allowed orders and helicities",
                  f"The harmonic orders a bicircular field allows up to H{q_top}: {len(plus)} of helicity +1, "
                  f"{len(minus)} of helicity −1, and the forbidden multiples of 3.", (panel,),
                  f"made by {src} (the selection rule; no spectrum is computed)", validity, notes=notes)


def _obs_molecule(sc: Any, d: Mapping[str, Any], unstated: Sequence[str]) -> ResultScene:
    """A molecule's single short trajectory at the mean intensity: the molecule's and the same-Ip atom's burst spectra
    and their ratio, its minimum against the k R = π bracket, whose edges are the two LCAO readings of the recombining
    electron's energy (Ω = k²/2 and Ω = Ip + k²/2). One cue per quantity, as in the mechanism: the three-step cutoff
    in the driver's colour, the LCAO edges in the harmonic colour (dotted and dashed), the solver's minimum in ink."""
    from ..semiclassical import cutoff_energy
    from ..tdse3d.molecular_spectra import minimum_of_spectra, single_trajectory_spectra
    from .mechanisms.panels import lab, mark, spectrum_panel
    from .mechanisms.validity import check, verdict_check
    from .result_views.common import computed, param
    missing = _unstated_of(unstated, "driver.", "target.")
    if missing:
        raise _Needs(missing)
    t = sc.target.build()
    centres = t["centres"]
    i0, w = float(_value(sc, "driver.mean_intensity_wcm2")), float(_value(sc, "driver.omega_au"))
    l_max = int(t.get("l_max", 50))
    r = single_trajectory_spectra(centres, i0, w, l_max=l_max)
    mn = minimum_of_spectra(r)
    om = np.asarray(r["omega"], float)
    q = om / w
    Ip, R, E0 = float(r["Ip"]), float(r["R"]), float(r["E0"])
    hc = float(cutoff_energy(Ip, E0, w)) / w
    x_hi = 1.3 * hc
    sel = (q > 0.5) & (q < x_hi)
    mol, atom = np.asarray(r["molecule"], float)[sel], np.asarray(r["atom"], float)[sel]
    top = float(max(mol.max(), atom.max())) or 1.0
    src = "tdse3d.molecular_spectra.single_trajectory_spectra"
    lo, hi = (float(x) / w for x in mn["bracket"])
    q_min = float(mn["minimum_au"]) / w
    msrc = "tdse3d.molecular_spectra.minimum_of_spectra"

    def edges(anchor: str) -> list[Mark]:
        out = [mark("vline", (hc,), f"H{hc:.1f} = (Ip + 3.17 Up)/ω", "semiclassical.cutoff_energy", anchor=anchor,
                    role="driver", style="solid", value=hc)]
        if 0.5 < lo < x_hi:
            out.append(mark("vline", (lo,), f"Ω = k²/2: H{lo:.1f}", msrc, anchor=anchor, role="harmonic",
                            style="dotted", value=lo))
        if 0.5 < hi < x_hi:
            out.append(mark("vline", (hi,), f"Ω = Ip + k²/2: H{hi:.1f}", msrc, anchor=anchor, role="harmonic",
                            style="dashed", value=hi))
        return out
    p1 = spectrum_panel("bursts", [(q[sel], np.maximum(mol / top, 1e-12), f"{src}['molecule']", "molecule",
                                    "harmonic", "solid", "thin"),
                                   (q[sel], np.maximum(atom / top, 1e-12), f"{src}['atom']",
                                    "one-centre reference, same Ip", "quiet", "dashed", "thin")],
                        title="burst spectra (one trajectory, mean intensity)", xlabel="photon energy / ω",
                        ylabel="|B(Ω)|² (joint normalization)", marks=edges("bursts"), xlim=(0.5, x_hi),
                        ylim=(1e-11, 3.0))
    sm = np.asarray(r["smoothed"], float)[sel]
    rmarks = [mark("span", (lo, min(hi, x_hi)), "k R = π", msrc, anchor="ratio", role="quiet")] + edges("ratio")
    rmarks.append(mark("vline", (q_min,), f"solver's minimum H{q_min:.1f}", msrc, anchor="ratio", role="ink",
                       style="solid", value=q_min))
    finite = np.isfinite(sm)
    p2 = Plot("ratio", (Series("line", {"x": q[sel][finite], "y": sm[finite]}, "harmonic", f"{src}['smoothed']",
                               label=lab("ln(molecule / reference), smoothed", f"{src}['smoothed']",
                                         anchor="ratio")),),
              Axis("photon energy / ω", limits=(0.5, x_hi)), Axis("ln ratio"), marks=tuple(rmarks),
              title="the two-centre minimum", legend=False)
    recs = _inputs(sc, {"R": "target.params.R_bohr", "l": "target.params.l_max"})

    def prov(key: str) -> str:
        p_ = str(recs.get(key, {}).get("provenance") or "stated")
        return p_ if p_ in ("stated", "assumed", "derived", "set", "default") else "stated"
    params = [param(f"R = {R:g} bohr", R, "target.params.R_bohr", provenance=prov("R")),
              param(f"l_max = {l_max}", l_max, "target.params.l_max", provenance=prov("l")),
              computed(f"Ip = {Ip:.4f} a.u.", Ip, f"{src}['Ip']"),
              computed("drive: one 1.25-cycle sine of constant amplitude at the mean intensity (not the stated pulse)",
                       1.25, src),
              computed(f"minimum at {float(mn['minimum_au']):.3f} a.u., depth {float(mn['depth']):.3g}",
                       float(mn["minimum_au"]), msrc)]
    frac = float(mn["fraction_of_bracket"])
    checks = (check("minimum inside the k R = π bracket", frac, (0.0, 1.0), msrc),
              verdict_check("the driver's law", "a coherent single-trajectory proxy at ⟨I⟩", src,
                            statuses={"a coherent single-trajectory proxy at ⟨I⟩": "edge"}))
    v = Validity(model="the 3D partial-wave solver on one short trajectory at the mean intensity (the route of the "
                       "question two_centre_minimum): a coherent proxy, neither the driver's intensity law nor its "
                       "stated pulse enters", checks=checks, status="edge", word="coherent proxy at ⟨I⟩")
    return _scene("observable:two_centre_minimum", "burst spectra and the two-centre minimum",
                  f"The single short trajectory of the molecule at the mean intensity: its burst spectrum against a "
                  f"one-centre atom of the same Ip, and their ratio, whose minimum lies at Ω = "
                  f"{float(mn['minimum_au']):.3f} a.u. ({frac:.2f} of the way through the k R = π bracket, from "
                  f"Ω = k²/2 at H{lo:.1f} to Ω = Ip + k²/2 at H{hi:.1f}).",
                  (p1, p2), f"made by {src} (the question two_centre_minimum's route)", v, parameters=params, ncols=1)


def _obs_solid(sc: Any, d: Mapping[str, Any], unstated: Sequence[str]) -> ResultScene:
    """A crystal's harmonic intensities from the band model (``solids.SolidResponse``, n_k 16, 200 points per
    cycle): one shot of a coherent driver, or :data:`SOLID_NODES` intensity nodes of a quantum driver."""
    from ..solids.response import SolidResponse
    from .mechanisms.panels import lab
    from .result_views.common import computed
    missing = _unstated_of(unstated, "driver.", "target.")
    if missing:
        raise _Needs(missing)
    b = sc.build()
    w, E0, nc = float(b.omega_au), float(b.E0_au), float(b.n_cycles)
    orders = tuple(range(1, 42))
    T = nc * 2 * np.pi / w
    kind = d["driver"]["kind"]
    if kind == "coherent":
        amps, weights = np.array([E0]), np.array([1.0])
    else:
        from ..experiment import ensemble_nodes
        try:
            nodes = ensemble_nodes(b.driver, E0, SOLID_NODES)
        except (ValueError, TypeError) as exc:
            raise _Refused(str(exc), "experiment.ensemble_nodes") from None
        amps, weights = np.abs(np.asarray(nodes["E0"], float)), np.asarray(nodes["weights"], float)

    def pulse(a: float) -> Any:
        return lambda t: a * np.sin(np.pi * np.asarray(t, float) / T) ** 2 * np.cos(w * np.asarray(t, float))
    sr = SolidResponse(b.medium, w, n_cycles=nc, pts_per_cycle=200, orders=orders, n_k=16)
    batch = sr.response([pulse(float(a)) for a in amps])
    intens = np.asarray(batch["harmonic_intensities"], float).reshape(len(amps), len(orders))
    mean = weights @ intens / weights.sum()
    q = np.asarray(orders, float)
    top = float(mean.max()) or 1.0
    src = "solids.SolidResponse.response"
    series = []
    if len(amps) > 1:
        for i in range(len(amps)):
            series.append(Series("line", {"x": q, "y": np.maximum(intens[i] / top, 1e-14)}, "quiet", src,
                                 label=lab("node spectra", src, anchor="spectra") if i == 0 else None,
                                 weight="fine"))
    series.append(Series("line", {"x": q, "y": np.maximum(mean / top, 1e-14)}, "harmonic", src,
                         label=lab("weighted mean" if len(amps) > 1 else "one shot", src, anchor="spectra"),
                         weight="thin"))
    panel = Plot("spectra", tuple(series), Axis("harmonic order", limits=(0.0, float(q[-1]) + 1.0)),
                 Axis("intensity (to the largest)", scale="log", limits=(1e-12, 3.0)),
                 title="harmonic intensities of the crystal")
    params = [computed(f"{len(amps)} intensity node{'s' if len(amps) > 1 else ''}", int(len(amps)),
                       "experiment.ensemble_nodes" if len(amps) > 1 else src),
              computed("n_k = 16, 200 points per cycle", 16, src)]
    v = Validity(model="the moving-frame Bloch equations of the band model (n_k 16, 200 points per cycle) on a sin² "
                       "pulse at each intensity node; the response states no validity of its own", checks=(),
                 status="unknown", word="no validity statement")
    return _scene("observable:solid_spectrum", "harmonic intensities of the crystal",
                  f"The harmonic intensities of {getattr(b.medium, 'name', 'the crystal')} at orders 1–{orders[-1]}"
                  + (f", the weighted mean of {len(amps)} intensity nodes of the driver." if len(amps) > 1 else
                     ", one shot of the coherent driver."), (panel,), f"made by {src}", v, parameters=params)


def _obs_yield(sc: Any, d: Mapping[str, Any]) -> ResultScene:
    """A phenomenological solid's harmonic yields against the mean intensity: a power-law response averaged over the
    driver's intensity law, each order's exponent the coherent one the scenario states (``conditions.coherent_exponents``,
    from the record) or else its order (the perturbative law, assumed). Where the scenario states the measured
    BSV/coherent enhancement at an intensity, it is overlaid and checked; the scan ends at the damage intensity."""
    from ..ensembles.estimators import GammaIntensityLaw
    from ..qhhg.bsv_solid_hhg import harmonic_yield
    from .mechanisms.panels import lab
    from .mechanisms.validity import check
    from .result_views.common import computed, param
    orders = _condition(d, "harmonic_orders")
    if not orders:
        raise _Needs([("conditions.harmonic_orders", None)])
    orders = [int(q) for q in (orders if isinstance(orders, (list, tuple)) else [orders])]
    M = _gamma_modes(d)
    if M is None:
        raise _Refused(f"the yield law averages over a Gamma intensity law (BSV, thermal or coherent light); a "
                       f"{d['driver']['kind']} driver has none", "qhhg.bsv_solid_hhg.harmonic_yield")
    raw = _condition(d, "coherent_exponents")
    stated_exp = raw is not None and len(tuple(raw)) == len(orders)
    exps = [float(x) for x in raw] if stated_exp else [float(q) for q in orders]
    i0 = d["driver"].get("mean_intensity_wcm2")
    ref_i = float(i0) if i0 else 1e12
    damage = _condition(d, "damage_intensity_wcm2")
    top_i = min(ref_i * 10.0, float(damage)) if damage else ref_i * 10.0
    span = _condition(d, "shot_intensity_range_wcm2")
    if span is not None and len(tuple(span)) == 2:
        top_i = min(top_i, float(tuple(span)[1]))           # the scan ends where the measured shots end
    scan = np.geomspace(ref_i / 10.0, top_i, 40)
    src = "qhhg.bsv_solid_hhg.harmonic_yield"

    def law_yield(x: float, p_: float) -> float:            # the driver's mean yield at mean intensity x (of ref_i)
        if M == math.inf:
            return float(harmonic_yield(x, p_, driver="coherent"))
        if M == 1.0:
            return float(harmonic_yield(x, p_, driver="bsv"))
        return float(GammaIntensityLaw(x, float(M)).moment(p_))
    law_src = src if M in (math.inf, 1.0) else "ensembles.estimators.GammaIntensityLaw.moment"
    styles = ("solid", "dashed", "dotted")
    series: list[Series] = []
    for k, (q, p_) in enumerate(zip(orders, exps)):
        y = np.array([law_yield(float(x), p_) for x in scan / ref_i])
        series.append(Series("line", {"x": scan, "y": y}, "harmonic", law_src,
                             label=lab(f"H{q} (exponent {p_:.3g})", law_src, anchor="yield"),
                             style=styles[k % 3], weight="thin" if k < 3 else "fine"))  # type: ignore[arg-type]
    marks = []
    if i0:
        marks.append(_stated_mark("vline", float(i0), f"stated {float(i0):.2g} W/cm²", "driver.mean_intensity_wcm2",
                                  "yield", role="driver", style="dashed"))
    if damage and float(damage) <= top_i * (1 + 1e-9):
        marks.append(_stated_mark("vline", float(damage), f"damage {float(damage):.2g} W/cm²",
                                  "conditions.damage_intensity_wcm2", "yield", role="critical", style="dotted"))
    params = [param(f"orders {', '.join(f'H{q}' for q in orders)}", ", ".join(str(q) for q in orders),
                    "conditions.harmonic_orders", provenance="stated")]
    # each condition printed with the provenance its preset gives it
    provs = {k: str(r.get("provenance") or "stated") for k, r in
             _inputs(sc, {k: f"conditions.{k}" for k in ("coherent_exponents", "shot_exponents",
                                                         "measured_enhancement")}).items()}

    def prov(k: str) -> str:
        return provs.get(k) if provs.get(k) in ("stated", "assumed", "derived") else "stated"   # type: ignore[return-value]
    if stated_exp:
        params.append(param("coherent exponents " + ", ".join(f"H{q} {p_:.3g}" for q, p_ in zip(orders, exps)),
                            ", ".join(f"{p_:g}" for p_ in exps), "conditions.coherent_exponents",
                            provenance=prov("coherent_exponents")))
    else:
        params.append(param("exponent of H_q = q (the perturbative law)", "q", "harmonic_yield.exponent",
                            provenance="assumed"))
    if not i0:
        params.append(param("reference 10¹² W/cm²: no operating point is stated", 1e12,
                            "explain.reference_intensity", provenance="default"))
    checks = []
    notes = []
    meas, i_meas = _condition(d, "measured_enhancement"), _condition(d, "enhancement_intensity_wcm2")
    if meas is not None and i_meas is not None and len(tuple(meas)) == len(orders):
        x_m = float(i_meas) / ref_i
        model = [law_yield(x_m, p_) / float(harmonic_yield(x_m, p_, driver="coherent")) for p_ in exps]
        meas_f = [float(v) for v in meas]
        # the measured BSV yield in the panel's units: its enhancement times the coherent yield there
        y_meas = [mv * float(harmonic_yield(x_m, p_, driver="coherent")) for mv, p_ in zip(meas_f, exps)]
        series.append(Series("scatter", {"x": np.full(len(orders), float(i_meas)), "y": np.asarray(y_meas)}, "ink",
                             "conditions.measured_enhancement",
                             label=lab("measured BSV/coherent", "conditions.measured_enhancement", anchor="yield",
                                       provenance=prov("measured_enhancement"))))
        dev = max(abs(math.log10(mo / mv)) for mo, mv in zip(model, meas_f))
        checks.append(check("largest |log₁₀(model/measured)| of the enhancement", dev, (0.0, 0.3),
                            "conditions.measured_enhancement"))
        params.append(computed("model/measured enhancement " + ", ".join(
            f"H{q} {mo / mv:.3g}" for q, mo, mv in zip(orders, model, meas_f)), dev, law_src))
        notes.append("The coherent power law averaged over the single-mode BSV law overstates the measured enhancement "
                     "(the library's averaging test on the paper's Source Data, "
                     "docs/data/rasputnyi2024/averaging_test.json); the paper reproduces its BSV data by averaging "
                     "simulated coherent spectra over the Husimi function, which a power law does not capture.")
    shots = _condition(d, "shot_exponents")
    if shots is not None and len(tuple(shots)) == len(orders):
        sh = [float(v) for v in shots]
        # a power law averaged over a scale family keeps its exponent: the model gives each shot the coherent one
        worst = max(abs(p_ - q_) for p_, q_ in zip(exps, sh))
        checks.append(check("largest |model − measured| exponent of the shot-resolved BSV yields", worst, (0.0, 0.5),
                            "conditions.shot_exponents"))
        params.append(param("shot-resolved BSV exponents " + ", ".join(f"H{q} {v:.3g}" for q, v in zip(orders, sh)),
                            ", ".join(f"{v:g}" for v in sh), "conditions.shot_exponents",
                            provenance=prov("shot_exponents")))
        notes.append("Each shot's yield against its own intensity scales with exponents "
                     + ", ".join(f"H{q} {v:.2g}" for q, v in zip(orders, sh))
                     + " below 2 TW/cm² (and saturates above), not with the coherent "
                     + ", ".join(f"{p_:.2g}" for p_ in exps) + " that the averaged power law gives every shot.")
    ylabel = "yield / coherent yield at the stated intensity" if i0 else "yield / coherent yield at 10¹² W/cm²"
    panel = Plot("yield", tuple(series), Axis("mean intensity (W/cm²)", scale="log"), Axis(ylabel, scale="log"),
                 marks=tuple(marks), title="yield against mean intensity")
    from .mechanisms.validity import validity as _validity
    exp_from = ("the coherent ones the library fitted to the record's Source Data"
                if prov("coherent_exponents") == "derived" else "the coherent ones the record states")
    v = _validity("a power-law response averaged over the driver's intensity law, the exponents "
                  + (exp_from if stated_exp else "taken as the orders (assumed)")
                  + ("" if checks else "; not checked: the scenario states no measured enhancement and no "
                                       "shot-resolved exponents"), checks)
    law = "coherent light" if M == math.inf else f"Gamma intensity law of M = {M:g}"
    return _scene("observable:yield", "yield against mean intensity",
                  f"Harmonic yields of orders {', '.join(str(q) for q in orders)} against the mean intensity, averaged "
                  f"over the driver's {law}" + (f", the stated {float(i0):.2g} W/cm² marked." if i0 else
                                                 "; the scenario states no operating point."), (panel,),
                  f"made by {src}", v, parameters=params, notes=notes)


def _obs_superbunching(sc: Any, d: Mapping[str, Any]) -> ResultScene:
    """The enhancement g(n) = ⟨I^n⟩/⟨I⟩^n of an order-n process under the driver's light (perturbative response), over
    the comparison source's own g(n) where the scenario states it (a pseudo-coherent source is not quite coherent), with
    the measured enhancements and the ratio of the light's g(n) under each harmonic's conditions to the comparison's,
    each checked against the model within two standard errors."""
    from ..ensembles.estimators import GammaIntensityLaw
    from ..qhhg.bsv_solid_hhg import superbunching, thermal_bunching
    from .mechanisms.panels import lab, mark
    from .mechanisms.validity import check
    from .mechanisms.validity import validity as _validity
    from .result_views.common import computed, param
    raw = _condition(d, "harmonic_orders")
    stated = bool(raw)
    orders = [int(q) for q in (raw if isinstance(raw, (list, tuple)) else [raw])] if raw else [2, 3, 4]
    M = _gamma_modes(d)
    if M is None:
        raise _Refused(f"g(n) is computed for a Gamma intensity law (BSV, thermal or coherent light); a "
                       f"{d['driver']['kind']} driver has none", "qhhg.superbunching")
    if M == math.inf:
        g, src = [1.0 for _ in orders], "closed form: coherent light (g(n) = 1)"
    elif M == 1.0:
        g, src = [superbunching(q) for q in orders], "qhhg.superbunching"
    elif M == 2.0:
        g, src = [thermal_bunching(q) for q in orders], "qhhg.thermal_bunching"
    else:
        g = [GammaIntensityLaw(1.0, float(M)).moment(float(q)) for q in orders]
        src = "ensembles.estimators.GammaIntensityLaw.moment"
    g = [float(x) for x in g]

    def tup(key: str) -> Optional[np.ndarray]:
        v = _condition(d, key)
        return np.asarray(v, float) if v is not None and len(tuple(v)) == len(orders) else None
    ref, ref_s = tup("comparison_gn"), tup("comparison_gn_sigma")
    if ref is None:
        ref, ref_s = np.ones(len(orders)), np.zeros(len(orders))
    elif ref_s is None:
        ref_s = np.zeros(len(orders))
    over = bool(np.any(ref != 1.0))
    model = [gv / rv for gv, rv in zip(g, ref)]                       # the model's enhancement over the comparison
    n = np.asarray(orders, float)
    series = [Series("bars", {"x": n, "y": np.asarray(model), "width": np.full(n.size, 0.5)}, "harmonic", src,
                     label=lab("model: the driver's law" + (" over the comparison's g(n)" if over else ""), src,
                               anchor="gn"))]
    checks = []
    tops = list(model)
    meas, meas_s = tup("measured_enhancement"), tup("measured_enhancement_sigma")
    light, light_s = tup("measured_gn"), tup("measured_gn_sigma")
    sets = []
    if meas is not None:
        sets.append(("measured_enhancement", "measured enhancement", "ink", -0.12, meas,
                     meas_s if meas_s is not None else np.zeros(n.size)))
    if light is not None:
        ls_ = light_s if light_s is not None else np.zeros(n.size)
        ratio = light / ref
        rs = ratio * np.sqrt((ls_ / light) ** 2 + (ref_s / ref) ** 2)
        sets.append(("measured_gn", "the light's g(n)" + (" over the comparison's" if over else ""), "quiet", 0.12,
                     ratio, rs))
    for key, name, role, dx, v_, s_ in sets:
        tops += list(v_ + s_)
        series.append(Series("segments", {"x0": n + dx, "y0": v_ - s_, "x1": n + dx, "y1": v_ + s_}, role,
                             f"conditions.{key}", weight="thin"))
        series.append(Series("scatter", {"x": n + dx, "y": v_}, role, f"conditions.{key}",
                             label=lab(name, f"conditions.{key}", anchor="gn", provenance="stated")))
    if meas is not None:
        ms_ = meas_s if meas_s is not None else np.zeros(n.size)
        for q, mo, mv, sv in zip(orders, model, meas, ms_):
            if sv > 0:
                checks.append(check(f"g({q}) of the driver's law against the measured enhancement, in standard errors",
                                    (mo - mv) / sv, (-2.0, 2.0), "conditions.measured_enhancement"))
        if light is not None:
            for (q, mv, sv), r_, rsv in zip(zip(orders, meas, ms_), sets[-1][4], sets[-1][5]):
                tot = math.hypot(float(sv), float(rsv))
                if tot > 0:
                    checks.append(check(f"the measured enhancement of H{q} against the light's g({q})"
                                        + (" over the comparison's" if over else "") + ", in standard errors",
                                        (float(mv) - float(r_)) / tot, (-2.0, 2.0), "conditions.measured_gn"))
    ref_mark = mark("hline", (1.0,), "coherent light: 1", "closed form: coherent light (g(n) = 1)", anchor="gn",
                    role="quiet", style="dashed", value=1.0)
    text = tuple(mark("text", (float(q), mo * 1.3), f"{mo:.3g}", src, anchor="gn", value=mo)
                 for q, mo in zip(orders, model))
    ylabel = "enhancement over the comparison source" if over else "g(n) = ⟨Iⁿ⟩/⟨I⟩ⁿ"
    panel = Plot("gn", tuple(series), Axis("order n", limits=(min(orders) - 0.8, max(orders) + 0.8),
                                           ticks=tuple((float(q), str(q)) for q in orders)),
                 Axis(ylabel, scale="log", limits=(0.5, max(tops) * 4.0)), marks=(ref_mark,) + text,
                 title="enhancement of an order-n process", legend=len(series) > 1)
    params = [param(f"orders {', '.join(str(q) for q in orders)}", ", ".join(str(q) for q in orders),
                    "conditions.harmonic_orders" if stated else "explain.orders",
                    provenance="stated" if stated else "default")]
    params += [computed(f"g({q}) = {gv:g}" + (f", over the comparison's {rv:g}: {mo:.3g}" if over else ""), mo, src)
               for q, gv, rv, mo in zip(orders, g, ref, model)]
    v = _validity("the moments of the driver's intensity law: exact for a perturbative order-n response of ideal light "
                  "of this law (the response's regime is assumed)"
                  + ("" if checks else "; not checked: the scenario states no measured enhancement"), checks)
    notes = []
    if any(c.status == "outside" for c in checks if "driver's law" in c.name) and light is not None \
            and all(c.status == "inside" for c in checks if "light's" in c.name):
        notes.append("Against the light's own g(n) under each harmonic's conditions the measured enhancements agree; "
                     "against the ideal law they do not where the light was not of that law (the fourth harmonic was "
                     "generated at a reduced g4: the scenario's note on conditions.measured_gn says why).")
    elif any(c.status == "outside" for c in checks):
        notes.append("Where a measured enhancement falls outside two standard errors of the model, the light at that "
                     "order was not of the ideal law: the scenario's note on conditions.measured_enhancement says why.")
    rel = [float(se / v) for *_, v_, s_ in sets for v, se in zip(v_, s_) if v > 0 and se > 0]
    if rel and max(rel) < 0.15:
        # bars of a few per cent are shorter than the markers on a log axis
        notes.append(f"The standard errors ({100 * min(rel):.0f} to {100 * max(rel):.0f} % of the values) are shorter "
                     f"than the markers on this log axis; the checks give each deviation in standard errors.")
    return _scene("observable:superbunching", "g(n) enhancement",
                  f"The enhancement of an order-n process under the driver's light for n = "
                  f"{', '.join(str(q) for q in orders)}: g(n) = {', '.join(f'{x:g}' for x in g)} (coherent light: 1)"
                  + (", over the comparison source's g(n)" if over else "")
                  + (", against the measured values." if checks else "."),
                  (panel,), f"made by {src}", v, parameters=params, notes=notes)


def _counter(sc: Any, d: Mapping[str, Any], unstated: Sequence[str]) -> Any:
    """The electron counter's POVM, when the scenario has one with its values stated."""
    if _kinds(d)[3] != "electron_counter" or _unstated_of(unstated, "detector."):
        return None
    try:
        return sc.detector.build(sc.driver)
    except Exception:                                    # noqa: BLE001 - no counter: the emitted distribution only
        return None


def _detected(povm: Any, pmf: np.ndarray) -> Optional[np.ndarray]:
    try:
        x = np.asarray(pmf, float)
        for ch in getattr(povm, "pre", ()):
            x = ch.on(x)
        return np.asarray(povm.kernel(x), float)
    except Exception:                                    # noqa: BLE001 - a counter that does not take it
        return None


def _pn_scene(view: str, title: str, pe: np.ndarray, ref: Optional[np.ndarray], mean: float, src: str, caption: str,
              validity: Validity, params: Sequence[Label], description: str,
              detected: Optional[np.ndarray] = None, n_stated_max: Optional[int] = None) -> ResultScene:
    from .mechanisms.panels import lab
    n = np.arange(pe.size, dtype=float)
    keep = pe > 1e-16
    top = int(n[keep].max()) if keep.any() else 10
    series = [Series("bars", {"x": n[keep], "y": pe[keep], "width": np.full(int(keep.sum()), 0.8)}, "electron", src,
                     label=lab("emitted", src, anchor="pn"))]
    if ref is not None:
        rk = ref > 1e-16
        series.append(Series("line", {"x": np.arange(ref.size, dtype=float)[rk], "y": ref[rk]}, "quiet", src,
                             label=lab("coherent light, the same mean", src, anchor="pn"), style="dashed"))
    if detected is not None:
        dk = detected > 1e-16
        series.append(Series("line", {"x": np.arange(detected.size, dtype=float)[dk], "y": detected[dk]}, "electron",
                             "povm.counting", label=lab("through the counter", "povm.counting", anchor="pn"),
                             style="dotted"))
    marks: tuple[Mark, ...] = (_stated_mark("vline", mean, f"stated ⟨N⟩ = {mean:g}", "conditions.mean_electrons_per_pulse",
                                            "pn"),)
    if n_stated_max is not None:
        marks += (_stated_mark("vline", float(n_stated_max), f"{n_stated_max} electrons in one pulse (stated)",
                               "conditions.max_electrons_per_pulse", "pn", role="ink", style="dashed"),)
        top = max(top, int(n_stated_max) + 5)
    panel = Plot("pn", tuple(series), Axis("electrons per pulse N", limits=(-0.7, min(top, 120) + 0.7)),
                 Axis("P(N)", scale="log", limits=(max(float(pe[keep].min()) * 0.3, 1e-16), 2.0)), marks=marks,
                 title="electron number per pulse")
    return _scene(view, title, description, (panel,), caption, validity, parameters=params)


def _mean_electrons(d: Mapping[str, Any]) -> float:
    mean = _condition(d, "mean_electrons_per_pulse")
    if mean is None:
        raise _Needs([("conditions.mean_electrons_per_pulse", None)])
    return float(mean)


def _obs_photoemission(sc: Any, d: Mapping[str, Any], unstated: Sequence[str]) -> ResultScene:
    """An order-n multiphoton tip under the driver's photon statistics (``theory.bsv_photoemission_statistics``)."""
    from ..theory import bsv_photoemission_statistics
    from .result_views.common import computed, param
    need = [(f, None) for f in ("target.params.nonlinearity_order", "driver.params.n_modes") if f in unstated]
    mean = None
    try:
        mean = _mean_electrons(d)
    except _Needs as exc:
        need += exc.fields
    if need or mean is None:
        raise _Needs(need, {"mean": _condition(d, "mean_electrons_per_pulse")})
    order = int(d["target"]["params"]["nonlinearity_order"])
    kind = d["driver"]["kind"]
    p = dict(d["driver"].get("params") or {})
    if kind not in ("coherent", "thermal", "bsv"):
        raise _Refused(f"bsv_photoemission_statistics takes coherent, thermal or BSV light, not a {kind} driver",
                       "theory.bsv_photoemission_statistics")
    m = int(p.get("n_modes") or 1)
    src = "theory.bsv_photoemission_statistics"
    out = bsv_photoemission_statistics(kind, mean, order, n_modes=m)
    ref = None if kind == "coherent" else np.asarray(bsv_photoemission_statistics("coherent", mean, order)["pe"], float)
    pe = np.asarray(out["pe"], float)
    povm = _counter(sc, d, unstated)
    det = _detected(povm, pe) if povm is not None else None
    params = [param(f"order {order}", order, "target.params.nonlinearity_order", provenance="stated"),
              computed(f"g2 = {float(out['g2_electrons']):.4g}", float(out["g2_electrons"]), f"{src}['g2_electrons']"),
              computed(f"P(N ≥ 30) = {float(out['p_extreme']):.3g} (Poisson {float(out['p_extreme_poisson']):.3g})",
                       float(out["p_extreme"]), f"{src}['p_extreme']")]
    n_hi = _condition(d, "max_electrons_per_pulse")
    if n_hi is not None and int(n_hi) < pe.size:
        tail = float(np.sum(pe[int(n_hi):]) + float(out.get("p_beyond", 0.0)))
        params.append(computed(f"P(N ≥ {int(n_hi)}) = {tail:.3g} per pulse", tail, f"{src}['pe']"))
    # an assumed law with nothing to check it against is unknown, not a caution (the visual language's rule)
    v = Validity(model="an order-n emission law Iⁿ compounded with Poisson emission at each intensity of the driver's "
                       "law; the order is the scenario's, assumed, not computed", checks=(), status="unknown",
                 word="assumed Iⁿ law")
    return _pn_scene("observable:photoemission", "electron number per pulse", pe, ref, mean, src, f"made by {src}", v,
                     params, f"The electrons a tip emits per pulse (order {order}, mean {mean:g}) under the {kind} "
                     f"driver{f' (M = {m})' if kind == 'bsv' else ''}, against coherent light of the same mean: g2 = "
                     f"{float(out['g2_electrons']):.3g}.", det, None if n_hi is None else int(n_hi))


def _obs_tip(sc: Any, d: Mapping[str, Any], unstated: Sequence[str]) -> ResultScene:
    """A metal tip in the first-principles emission model: the stored J(F) curve where the scenario matches it,
    otherwise computed (``strong_field.tip_statistics``, about 10 s per frequency); its electron statistics under the
    driver's Gamma law (Poisson for coherent light)."""
    from ..strong_field import tip_statistics as T
    from .result_views.common import computed, param
    p = dict(d["target"].get("params") or {})
    need = [(f"target.params.{k}", None) for k in ("work_function_ev", "fermi_energy_ev", "local_field_vnm")
            if p.get(k) is None]
    need += [(f, None) for f in ("driver.omega_au", "driver.params.n_modes") if f in unstated]
    mean = None
    try:
        mean = _mean_electrons(d)
    except _Needs as exc:
        need += exc.fields
    if need or mean is None:
        raise _Needs(need, {"mean": _condition(d, "mean_electrons_per_pulse")})
    M = _gamma_modes(d)
    if M is None:
        raise _Refused(f"the tip's statistics average over a Gamma intensity law (BSV, thermal or coherent light); a "
                       f"{d['driver']['kind']} driver has none", "strong_field.tip_statistics.electron_statistics")
    W, EF, bw = float(p["work_function_ev"]), float(p["fermi_energy_ev"]), float(p.get("rel_bandwidth_fwhm") or 0.0)
    w = float(d["driver"]["omega_au"])
    curve: Optional[dict[str, Any]] = None
    try:
        c = T.stored_curve("tungsten", fermi_energy_ev=EF, bandwidth=bw)
        if abs(w / c["omega"] - 1.0) < 1e-3 and abs(W / 27.211386 - c["W"]) < 1e-6:
            curve = c
    except ValueError:
        curve = None
    if curve is None:
        curve = dict(T.bandwidth_smoothed_curve(w, W / 27.211386, EF / 27.211386, bw) if bw > 0 else
                     T.current_curve(w, W / 27.211386, EF / 27.211386))
        curve["source"] = "computed (strong_field.tip_statistics)"
    F = float(p["local_field_vnm"]) * T._VNM
    src = "strong_field.tip_statistics.electron_statistics"
    povm = _counter(sc, d, unstated)
    from scipy.stats import poisson
    if M == math.inf:
        pe = poisson.pmf(np.arange(0, 60), mean)
        g2, ref, eff = 1.0, None, float(T.effective_order(curve, F))
    else:
        st = T.electron_statistics(curve, F, mean, M)
        pe, g2, eff = np.asarray(st["pmf"], float), float(st["g2"]), float(st["effective_order_at_mean"])
        ref = poisson.pmf(np.arange(pe.size), mean)
    det = _detected(povm, pe) if povm is not None else None
    params = [param(f"local field {float(p['local_field_vnm']):g} V/nm", float(p["local_field_vnm"]),
                    "target.params.local_field_vnm", provenance="stated"),
              computed(f"effective order at the mean field = {eff:.3g}", eff,
                       "strong_field.tip_statistics.effective_order"),
              computed(f"g2 = {g2:.4g}", g2, f"{src}['g2']"),
              computed(f"curve: {curve.get('source', 'computed')}", str(curve.get("source", "computed")),
                       "strong_field.tip_statistics.stored_curve")]
    v = Validity(model="emission on the first-principles J(F) curve, averaged over the driver's intensity law at the "
                       "scenario's local field; the producer states no validity", checks=(), status="unknown",
                 word="no validity statement")
    return _pn_scene("observable:tip", "electron number per pulse", pe, ref, mean, src, f"made by {src}", v, params,
                     f"The electrons a metal tip emits per pulse at the local field {float(p['local_field_vnm']):g} "
                     f"V/nm (mean {mean:g}): g2 = {g2:.3g}.", det)


def _obs_durations(sc: Any, d: Mapping[str, Any]) -> ResultScene:
    """The durations of 1000 single shots of BSV in the Schmidt modes of ``bsv_source.kern2026_preset``."""
    from ..bsv_source import kern2026_preset, single_shot_ensemble
    from .mechanisms.panels import lab, mark
    from .mechanisms.validity import check, validity, verdict_check
    from .result_views.common import computed
    if d["driver"]["kind"] != "bsv_schmidt":
        raise _Refused(f"the free field's observable is the driver's own pulse, which the mechanism panel draws; "
                       f"single-shot durations need BSV in its Schmidt modes, not a {d['driver']['kind']} driver",
                       "viz.explain.OBSERVABLES")
    stat = str((d["driver"].get("params") or {}).get("statistics") or "degenerate")
    pre = kern2026_preset(stat)
    n_shots = 1000                 # the std's sampling error 2 %
    out = single_shot_ensemble(np.asarray(pre["n_k"], float), float(pre["t_char_fs"]), n_shots=n_shots,
                               rng=np.random.default_rng(0), statistics=stat)
    durs = np.asarray(out["durations_fs"], float)
    hist, edges = np.histogram(durs, bins=24)
    src = "bsv_source.single_shot_ensemble"
    m_, s_ = float(out["mean_fs"]), float(out["std_fs"])
    # the std's sampling error from the law's own kurtosis κ, s √((κ − 1)/4n)
    kurt = float(np.mean((durs - m_) ** 4) / s_ ** 4) if s_ > 0 else 3.0
    se_m, se_s = s_ / math.sqrt(n_shots), s_ * math.sqrt(max(kurt - 1.0, 0.0) / (4.0 * n_shots))
    marks = [mark("vline", (m_,), f"model {m_:.1f} ± {s_:.1f} fs ({n_shots} shots)", src, anchor="durations",
                  role="driver", style="dashed", value=m_)]
    stated, sstd = _condition(d, "mean_duration_fs"), _condition(d, "duration_std_fs")
    if stated is not None:
        marks.append(_stated_mark("vline", float(stated), f"stated {float(stated):g}" +
                                  (f" ± {float(sstd):g} fs" if sstd is not None else " fs") + " (the preset's fit)",
                                  "conditions.mean_duration_fs", "durations", role="ink", style="dotted"))
    bars = Series("bars", {"x": 0.5 * (edges[1:] + edges[:-1]), "y": hist.astype(float),
                           "width": np.diff(edges) * 0.9}, "driver", src,
                  label=lab("single shots", src, anchor="durations"))
    panel = Plot("durations", (bars,), Axis("pulse duration 2√(2 ln 2) σ_rms (fs)"), Axis("shots"),
                 marks=tuple(marks), title=f"durations of {n_shots} single shots", legend=False)
    v = validity(f"the stochastic single-shot pulse of the Schmidt modes (kern2026_preset), {n_shots} shots, seed 0; "
                 "the preset's parameters were fitted to the stated mean and spread, so their agreement is a "
                 "calibration, not a test",
                 [check("standard error of the mean / mean", se_m / m_, (0.0, 0.05), src),
                  check("sampling error of the std / std", se_s / s_, (0.0, 0.05), src),
                  # the model was fitted to these durations: nothing tests it
                  verdict_check("the model against the record", "calibrated, not tested", "bsv_source.kern2026_preset",
                                {"calibrated, not tested": "unknown"})])
    params = [computed(f"mean = {m_:.2f} ± {se_m:.2f} fs", m_, f"{src}['mean_fs']"),
              computed(f"std = {s_:.2f} ± {se_s:.2f} fs (the law's kurtosis {kurt:.2g})", s_, f"{src}['std_fs']"),
              computed(f"m_eff = {float(pre['m_eff']):.3g} (preset)", float(pre["m_eff"]),
                       "bsv_source.kern2026_preset")]
    notes = ("A duration is 2√(2 ln 2) times a shot's rms width σ_rms, not the width of its main peak. The paper's "
             "statistics are those of its single-peak shots (6 % of all); the model's shots are not selected.",)
    return _scene("observable:durations", "pulse durations",
                  f"The durations of {n_shots} single BSV shots: {m_:.1f} ± {s_:.1f} fs" +
                  (f", beside the stated {float(stated):g} fs the preset was fitted to." if stated is not None else "."),
                  (panel,), f"made by {src} ({n_shots} shots, seed 0)", v, parameters=params, notes=notes)


def _compute(sc: Any, d: Mapping[str, Any], unstated: Sequence[str], route: str) -> ResultScene:
    if route == "run" and d["driver"]["kind"] == "bicircular":
        return _obs_bicircular(sc, d)
    if route == "run":
        return _obs_run(sc, d, unstated)
    if route == "molecule":
        return _obs_molecule(sc, d, unstated)
    if route == "solid":
        return _obs_solid(sc, d, unstated)
    if route == "yield":
        return _obs_yield(sc, d)
    if route == "superbunching":
        return _obs_superbunching(sc, d)
    if route == "photoemission":
        return _obs_photoemission(sc, d, unstated)
    if route == "tip":
        return _obs_tip(sc, d, unstated)
    if route == "durations":
        return _obs_durations(sc, d)
    raise ValueError(f"no observable route {route!r}")                    # pragma: no cover


def _molecule_ip(species: str, R: float) -> tuple[float, str]:
    """A one-electron molecule's binding (a.u.): H2+ at R = 2 stored, else its 1sσg from the molecular solver."""
    from ..tdse3d.molecular import H2PLUS_R2, molecular_bound_states
    if species == "H2+" and R == 2.0:
        return -float(H2PLUS_R2["1s_sigma_g"]), "tdse3d.molecular.H2PLUS_R2"
    if species != "H2+":
        raise ValueError(f"no one-electron model of {species!r}")
    st = molecular_bound_states([(R / 2, 1.0), (-R / 2, 1.0)], l_max=12, dr=0.05, n_states=1, parity=1)
    return -float(np.asarray(st["energies"], float)[0]), "tdse3d.molecular.molecular_bound_states"


def _outline(sc: Any, d: Mapping[str, Any], what: str, call: str) -> Card:
    """The observable outlined: its axis, what the library gives in closed form (the three-step cutoff of the mean
    field, a molecule's LCAO two-centre minimum), the stated conditions, and the call that computes it."""
    from .mechanisms.panels import mark
    _drv, target, _med, _det = _kinds(d)
    lines = [_line(f"computed by {call}; explain(..., observable='auto') runs it", "viz.explain.OBSERVABLES",
                   "computed", "observable")]
    marks: list[Mark] = []
    axis: Optional[Axis] = None
    if target.startswith("atom/"):
        cut = _three_step_mark(sc, "observable")
        if cut is not None:
            marks.append(cut)
            axis = Axis("harmonic order", limits=(0.0, max(1.6 * float(cut.at[0]), 10.0)))
    elif target.startswith("molecule/"):
        try:
            v = _require(sc, "driver.ponderomotive_au", "driver.omega_au")
            R = float((d["target"].get("params") or {}).get("R_bohr"))
            ip, ip_src = _molecule_ip(str(d["target"].get("species")), R)
            w = float(v["driver.omega_au"])
            hc = (ip + 3.17 * float(v["driver.ponderomotive_au"])) / w
            marks.append(mark("vline", (hc,), f"H{hc:.1f} = (Ip + 3.17 Up)/ω, mean field", ip_src,
                              anchor="observable", role="driver", style="solid", value=hc))
            from ..semiclassical import LCAODiatomic
            q = float(LCAODiatomic(ip, R).interference_minimum_energy()) / w
            marks.append(mark("vline", (q,), f"two-centre minimum H{q:.1f} (LCAO)",
                              "semiclassical.LCAODiatomic.interference_minimum_energy", anchor="observable",
                              role="harmonic", style="dashed", value=q))
            axis = Axis("harmonic order", limits=(0.0, max(1.6 * max(hc, q), 10.0)))
        except (_Needs, ValueError, TypeError, KeyError):
            marks, axis = [], None
    for k, v in (d.get("conditions") or {}).items():
        if isinstance(v, (int, float, str)) and not isinstance(v, bool):
            lines.append(_line(f"{k} = {v}", f"conditions.{k}", "stated", "observable"))
    return Card(kind="outline", title=f"{what}: outline", lines=tuple(lines[:6]), marks=tuple(marks), axis=axis,
                id="observable")


def _stated_observable(sc: Any, d: Mapping[str, Any], stated: str, what: str, call: str) -> Card:
    """The observable a scenario states and no route of the library computes for it: titled by the stated observable,
    with what the library can say of it in closed form."""
    from .mechanisms.panels import mark
    drv, target, _med, det = _kinds(d)
    lines = [_line(f"no route of the library computes {stated}; the route of a {target} target gives {what} "
                   f"({call}), another quantity", "viz.explain.OBSERVABLES", "computed", "observable")]
    marks: list[Mark] = []
    axis: Optional[Axis] = None
    p = dict(d["driver"].get("params") or {})
    if drv == "pump_plus_bsv_seed":
        m = p.get("seed_n_modes")
        lines.append(_line("the record's closed form: a first-order sideband inherits g2 = 1 + 2/M of an M-mode seed "
                           + (f"(M = {m}: {1 + 2 / float(m):.3g})" if m else "(3 for one mode; the seed's M is "
                              "unstated: Scenario.with_(driver_params={'seed_n_modes': ...}))"),
                           "lemieux2025.sideband_g2_first_order", "stated", "observable"))
    if target.startswith("tip/") and "cut-off" in stated:
        try:
            v = _require(sc, "driver.omega_au")
            F = float((d["target"].get("params") or {}).get("local_field_vnm") or 0.0)
            if F > 0:
                from ..semiclassical import ponderomotive_energy
                from ..units import AU_FIELD_V_PER_M
                up_ev = float(ponderomotive_energy(F * 1e9 / float(AU_FIELD_V_PER_M), float(v["driver.omega_au"]))) \
                    * 27.211386
                marks.append(mark("vline", (10 * up_ev,), f"10 Up = {10 * up_ev:.2g} eV (mean field)",
                                  "semiclassical.ponderomotive_energy", anchor="observable", role="electron",
                                  style="dashed", value=10 * up_ev))
                lines.append(_line(f"the closed form: the rescattered electrons' cut-off 10 Up = {10 * up_ev:.2g} eV "
                                   f"at the mean local field ({F:g} V/nm, derived from the stated intensity at the "
                                   f"apex)", "semiclassical.ponderomotive_energy", "computed", "observable"))
                top = 15 * up_ev
                M = _gamma_modes(d)
                if M is not None and M != math.inf:
                    # each shot's cut-off is 10 Up at its own intensity: the driver's intensity law, scaled
                    from ..ensembles.estimators import GammaIntensityLaw
                    law = GammaIntensityLaw(1.0, float(M))
                    qs = [(0.5, "median shot"), (0.9, "1 in 10 above"), (0.99, "1 in 100 above")]
                    cuts = [float(law.ppf(u)) * 10 * up_ev for u, _ in qs]
                    for (u, name), e in zip(qs, cuts):
                        marks.append(mark("vline", (e,), f"{name} {e:.2g} eV", "ensembles.estimators."
                                          "GammaIntensityLaw.ppf", anchor="observable", role="electron",
                                          style="dotted", value=e))
                    lines.append(_line(f"each shot's cut-off is 10 Up at its own field: they spread with the "
                                       f"driver's intensity law (M = {M:g}), dotted", "ensembles.estimators."
                                       "GammaIntensityLaw.ppf", "computed", "observable"))
                    top = 1.15 * cuts[-1]
                axis = Axis("electron energy (eV)", limits=(0.0, top))
        except (_Needs, ImportError, ValueError, TypeError):
            pass
    if det is None and any(k in stated for k in ("photon statistics", "cross-correlation", "squeezing")):
        lines.append(_line("a counting detector's photon statistics of a harmonic are questions.explain("
                           "'harmonic_statistics', scenario, order=..., coupling=...) once the detector is stated",
                           "viz.explain.DETECTORS", "computed", "observable"))
    return Card(kind="outline" if marks else "not_implemented", title=f"{stated}: no route computes it",
                lines=tuple(lines), marks=tuple(marks), axis=axis, id="observable")


def _observable(sc: Any, d: Mapping[str, Any], unstated: Sequence[str], mode: str,
                kinds: Mapping[str, Any]) -> tuple[Any, str, float]:
    """The observable panel, its mode and its cost (seconds; negative when it came from the cache)."""
    drv, target, _med, _det = _kinds(d)
    what, route, call = OBSERVABLES.get(target, ("observable", "none", "—"))
    stated = _condition(d, "observable")
    if stated:                                  # the experiment's own quantity, which no route computes
        card = _stated_observable(sc, d, str(stated), what, call)
        return card, card.kind, 0.0
    if not _implemented(kinds, f"driver/{drv}"):
        reason = _driver_reason(sc) or f"the {drv} driver is not a library driver yet"
        return _not_implemented_card("observable", f"{what}: not implemented", reason), "not_implemented", 0.0
    if mode == "outline":
        return _outline(sc, d, what, call), "outline", 0.0
    key = (sc.fingerprint(), route)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        out, kind, _secs = _CACHE[key]
        return out, kind, -1.0
    t0 = time.perf_counter()
    out: Any
    try:
        out = _compute(sc, d, unstated, route)
        kind = "outline" if getattr(out, "view", "") == "observable:bicircular_orders" else "computed"
    except _Needs as n:
        axis, marks = None, ()
        mean = n.extra.get("mean")
        if mean is not None:
            n_hi = _condition(d, "max_electrons_per_pulse")
            axis = Axis("electrons per pulse N", limits=(0.0, max(5.0, 4.0 * float(mean),
                                                                  1.1 * float(n_hi) if n_hi else 0.0)))
            marks = (_stated_mark("vline", float(mean), f"stated ⟨N⟩ = {float(mean):g}",
                                  "conditions.mean_electrons_per_pulse", "observable"),)
            if n_hi:
                marks += (_stated_mark("vline", float(n_hi), f"{int(n_hi)} in one pulse (stated)",
                                       "conditions.max_electrons_per_pulse", "observable", style="dashed"),)
        out, kind = _needs_card("observable", f"{what}: needs", n.fields, axis=axis, marks=marks), "needs"
    except _Refused as r:
        out, kind = _refused_card("observable", f"{what}: refused", r.reason, r.source), "refused"
    except NotImplementedError as exc:
        out, kind = _not_implemented_card("observable", f"{what}: not implemented", str(exc)), "not_implemented"
    seconds = time.perf_counter() - t0
    _COMPUTED.append(key)
    _CACHE[key] = (out, kind, seconds)
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return out, kind, seconds


# ---------------------------------------------------------------------------------------------------------------------
# one colour per element
# ---------------------------------------------------------------------------------------------------------------------

_ROLE_ELEMENT = {"driver": "driver", "field2": "field2", "harmonic": "harmonic", "electron": "electron",
                 "matter_line": "target"}


def _retag(scene: Any, driver_light: bool) -> Any:
    """Tag each series and mark of a panel with the element it depicts or derives from, by its colour role: the
    driver (with ``driver_light``, its quantum-light curves too: the driver's own law, shots and fluctuations), the
    second field, the emitted light, the electrons, the target's matter."""

    def role_of(role: str) -> str:
        return "driver" if driver_light and role == "quantum" else role

    def mapped(s: Series) -> bool:                 # coloured by a colour map (by value), not by its role
        return s.cmap is not None or s.kind in ("image", "contour") or any(k in s.data for k in ("c", "z", "values"))

    def fix(p: Any) -> Any:
        if isinstance(p, Plot):
            ss = tuple(s if mapped(s) else
                       dataclasses.replace(s, role=role_of(s.role), element=_ROLE_ELEMENT.get(role_of(s.role)))
                       for s in p.series)
            ms = tuple(dataclasses.replace(m, role=role_of(m.role), element=_ROLE_ELEMENT.get(role_of(m.role)))
                       for m in p.marks)
            return dataclasses.replace(p, series=ss, marks=ms)
        if isinstance(p, Card):
            return dataclasses.replace(p, marks=tuple(dataclasses.replace(m, element=_ROLE_ELEMENT.get(m.role))
                                                      for m in p.marks))
        return p
    if isinstance(scene, (MechanismScene, ResultScene)):
        return dataclasses.replace(scene, panels=tuple(fix(p) for p in scene.panels))
    if isinstance(scene, Card):
        return fix(scene)
    return scene


def _keys(setup: Scene, parts: Sequence[Any], th_name: str) -> tuple[ElementKey, ...]:
    """The key: each element drawn in the setup or tagged in a panel, with its colour, its second cue and its name."""
    from .style import STYLE_CUES, tokens
    tok = tokens(th_name)  # type: ignore[arg-type]
    names = {e.id: next((lab.text for lab in e.labels if lab.role == "name"), e.id) for e in setup.elements}
    used = {b.carries for b in setup.beams}
    for p in parts:
        if isinstance(p, (MechanismScene, ResultScene)):
            used |= {s.element for s in p.series() if s.element} | {m.element for m in p.marks() if m.element}
        elif isinstance(p, Card):
            used |= {m.element for m in p.marks if m.element}
    driver_id = "driver" if "driver" in names else next(iter(names), "driver")
    out = [ElementKey("driver", "driver", tok["driver"], STYLE_CUES["driver"].describe, names.get(driver_id, "driver"))]
    if "field2" in used:
        out.append(ElementKey("field2", "field2", tok["field2"], STYLE_CUES["field2"].describe, "the second field"))
    target = names.get("target") or next((n for i, n in names.items() if i not in ("driver", "detector",
                                                                                    "conditions")), "target")
    # the target as its glyph draws it
    from .glyphs import glyph_info
    tgt_el = next((e for e in setup.elements if e.id == "target"), None)

    def summary(g: Optional[str]) -> str:
        try:
            return glyph_info(str(g)).summary if g else ""
        except (KeyError, ValueError):
            return ""
    look = summary(tgt_el.glyph) if tgt_el is not None else ""
    # a target drawn inside its medium: the medium's glyph and, inside it, the target's (one element, one entry)
    micro_el = next((e for e in setup.elements if e.id == "target_micro"), None)
    inner = summary(micro_el.glyph) if micro_el is not None else ""
    if inner:
        look = f"{look}; inside it, {inner}" if look else inner
    # the matter colour, in which every target glyph draws its body
    out.append(ElementKey("target", "matter_line", tok["matter_line"], look or STYLE_CUES["matter_line"].describe,
                          target))
    for b in setup.beams:                     # quantum light of its own in the setup (a seed): the element it leaves
        src = b.src[0]
        if b.carries == "quantum" and src not in {k.id for k in out} and not src.startswith(("target", "detector")):
            out.append(ElementKey(src, "quantum", tok["quantum"], STYLE_CUES["quantum"].describe,
                                  names.get(src, "quantum light")))
    # a role's second cue is its beam's in the setup; a role drawn only in the panels is keyed by its colour there
    beams = {b.carries for b in setup.beams}
    if "harmonic" in used:
        out.append(ElementKey("harmonic", "harmonic", tok["harmonic"],
                              STYLE_CUES["harmonic"].describe if "harmonic" in beams else "its colour in the panels",
                              "the emitted light"))
    if "electron" in used:
        out.append(ElementKey("electron", "electron", tok["electron"],
                              STYLE_CUES["electron"].describe if "electron" in beams else "their colour in the panels",
                              "electrons"))
    return tuple(out)


# ---------------------------------------------------------------------------------------------------------------------
# the scene and the figure
# ---------------------------------------------------------------------------------------------------------------------

def _answer_axis(answer: Any, units: str) -> str:
    """The axis of a drawn answer: what its value is (``Answer.output``, its question's catalogue text, up to its
    extras), in its units ("normally ordered g2 of the order", not "value"); "value" for an answer that does not say."""
    out = str(getattr(answer, "output", "") or "")
    head = out.split(" (", 1)[0].split("; extras", 1)[0].strip().rstrip(";,")
    if not head:
        return units or "value"
    # the order an answer is of, from its inputs
    order = _answer_inputs(answer).get("order")
    if isinstance(order, (int, float)) and not isinstance(order, bool) and float(order).is_integer():
        head = head.replace("of the order", f"of H{int(order)}").replace("at the order", f"at H{int(order)}")
    return f"{head} ({units})" if units and units not in head else head


def _answer_inputs(answer: Any) -> dict[str, Any]:
    """The inputs an Answer records (``Answer.provenance["inputs"]``), or none."""
    prov = getattr(answer, "provenance", None)
    vals = prov.get("inputs") if isinstance(prov, Mapping) else None
    return dict(vals) if isinstance(vals, Mapping) else {}


def _input_labels(answer: Any, q: str) -> list[Label]:
    """The inputs an Answer records as the observable's parameters, ``stated`` by the answer: numbers, words and flags,
    in order."""
    from .result_views.common import param
    out = []
    for k, v in _answer_inputs(answer).items():
        if v is None or isinstance(v, (Mapping, list, tuple, np.ndarray)):
            continue
        shown = f"{v:.4g}" if isinstance(v, float) else str(v)
        out.append(param(f"{k} = {shown}", v if isinstance(v, (int, float, str, bool)) else str(v),
                         f"questions.Answer.provenance.inputs.{k}", provenance="stated"))
    return out


def _given(result: Any = None, answer: Any = None, view: Optional[str] = None, role: str = "harmonic") -> ResultScene:
    """The observable passed in: a result drawn by its result view, or an Answer by its value with its route's
    validity (in the colour of what it is about: ``role``)."""
    from .result_views import badge_of, result_scene
    if result is not None:
        return result_scene(result, strip=False, view=view)
    from .mechanisms.panels import value_panel
    from .result_views.common import computed
    q = str(getattr(answer, "question", "answer"))
    v = getattr(answer, "value", None)
    try:
        x = float(np.real(np.asarray(v, dtype=complex).reshape(-1)[0]))
    except (TypeError, ValueError, IndexError):
        x = float("nan")
    lo, hi = None, None
    try:                                                  # the Answer's combined interval (questions.Answer.interval)
        a, b = (float(v_) for v_ in getattr(answer, "interval"))
        if np.isfinite(a) and np.isfinite(b) and b > a:
            lo, hi = a, b
    except (AttributeError, TypeError, ValueError):
        pass
    units = str(getattr(answer, "units", "") or "")
    route = str(getattr(answer, "route", "?"))
    panel = value_panel("answer", [(q, x, lo, hi, f"questions.ask('{q}')", role)], title=q,
                        xlabel=_answer_axis(answer, units))
    # the question's diagnostics with the route's
    from .result_views.validity import answer_validity
    validity = answer_validity(answer) if answer is not None else badge_of({})
    params = (computed(f"route {route}", route, "questions.Answer.route"),
              computed(f"{q} = {x:.6g}{' ' + units if units else ''}", x, "questions.Answer.value"),
              *_input_labels(answer, q))
    return _scene(f"answer:{q}", q, f"The answer to the question {q}: {x:.6g} {units}, by the route {route}.",
                  (panel,), f"made by questions.ask('{q}') · route {route}", validity, parameters=params)


def _setup_of_scenario(sc: Any) -> tuple[Scene, tuple[str, ...]]:
    """The scenario's drawing with its notes numbered on it, and the notes (an explanation lists them under the whole
    figure, not under the drawing; the key replaces the drawing's legend)."""
    from .layout import superscript
    setup = sc.scene(notes="numbered")
    notes = tuple(f"{superscript(i)} {n}" for i, n in enumerate(setup.footnotes, 1))
    return dataclasses.replace(setup, legend=()), notes


def answer_drive(answer: Any) -> Optional[Mapping[str, Any]]:
    """The drive an Answer's route used, when it records one (``Answer.provenance["drive"]``)."""
    prov = getattr(answer, "provenance", None)
    drive = prov.get("drive") if isinstance(prov, Mapping) else None
    return drive if isinstance(drive, Mapping) else None


def _with_drive(sc: Any, drive: Mapping[str, Any]) -> Any:
    """The scenario with an Answer's drive on its driver (its mean intensity, carrier and cycles), through the
    scenario's own ``with_`` (the visual layer builds no scenario part), when the drive is the scenario's kind of
    driver; the scenario itself otherwise (a route that drives another field than the scenario's, a sine for the molecular questions)."""
    drv = getattr(sc, "driver", None)
    if drv is None or str(drive.get("kind")) != str(getattr(drv, "kind", None)):
        return sc
    changes: dict[str, Any] = {}
    i = drive.get("mean_intensity_wcm2", drive.get("intensity_wcm2"))
    if i is not None:
        changes["mean_intensity_wcm2"] = float(i)
    if drive.get("wavelength_nm") is not None:
        from ..utils.units import wavelength_nm_to_omega_au
        changes["omega_au"] = float(wavelength_nm_to_omega_au(float(drive["wavelength_nm"])))
    if drive.get("n_cycles") is not None:
        changes["n_cycles"] = float(drive["n_cycles"])
    try:
        return sc.with_(**changes) if changes else sc
    except (TypeError, ValueError):
        return sc


def _observed_electrons(setup: Scene) -> Scene:
    """The scenario's drawing for an answer measured on electrons: the target's light into the detector carries its
    electrons instead."""
    beams, seen = [], set()
    for b in setup.beams:
        if b.src[0] == "target" and b.dst[0] == "detector" and b.carries in ("harmonic", "electron"):
            b = dataclasses.replace(b, carries="electron")
        key = (b.src, b.dst, b.carries)
        if key not in seen:
            seen.add(key)
            beams.append(b)
    return dataclasses.replace(setup, beams=tuple(beams),
                               description=f"{setup.description} The answer is measured on the target's electrons.")


def _with_answer_drive(setup: Scene, drive: Mapping[str, Any], scenario_driver: Mapping[str, Any]) -> Scene:
    """The scenario's drawing with the drive an Answer's route used on the driver: its kind, intensity (and the
    reference it is a fraction of), wavelength and cycles, each computed by the route (``Answer.provenance``), and a
    note that the scenario's own driver is not used by this answer."""
    from .scenario import DRIVER_GLYPHS, DRIVER_NAMES
    kind = str(drive.get("kind", "?"))
    src = "questions.Answer.provenance"
    words = {"sine": "constant-amplitude sine"}.get(kind, DRIVER_NAMES.get(kind, kind))

    def lab(text: str, value: Any, role: str = "param", prov: str = "computed") -> Label:
        return Label(text=text, value=value, unit=None, source=src, provenance=prov, anchor="driver",  # type: ignore
                     role=role)
    labels = [lab(f"{words}: the answer's drive", kind, "name", "stated")]
    i = drive.get("mean_intensity_wcm2", drive.get("intensity_wcm2"))
    if i is not None:
        word = "⟨I⟩" if "mean_intensity_wcm2" in drive else "I"
        labels.append(lab(f"{word} = {float(i):.3g} W/cm²", float(i)))
    if drive.get("x") is not None and drive.get("reference_intensity_wcm2") is not None:
        labels.append(lab(f"x = {float(drive['x']):g} of {drive.get('reference', 'the reference')} = "
                          f"{float(drive['reference_intensity_wcm2']):.3g} W/cm²", float(drive["x"])))
    if drive.get("wavelength_nm") is not None:
        labels.append(lab(f"λ = {float(drive['wavelength_nm']):.4g} nm", float(drive["wavelength_nm"])))
    if drive.get("n_cycles") is not None:
        labels.append(lab(f"cycles = {float(drive['n_cycles']):g}", float(drive["n_cycles"])))
    if drive.get("n_modes") is not None and kind.startswith("bsv"):
        labels.append(lab(f"M = {float(drive['n_modes']):g}", float(drive["n_modes"])))
    if drive.get("note"):
        labels.append(lab(str(drive["note"]), str(drive["note"]), "note", "stated"))
    dk = str(scenario_driver.get("kind", "?"))
    di = scenario_driver.get("mean_intensity_wcm2")
    labels.append(lab(f"not used by this answer: the scenario's {DRIVER_NAMES.get(dk, dk)}"
                      + (f" at {float(di):.3g} W/cm²" if di is not None else ""), dk, "note", "stated"))
    els = []
    glyph = DRIVER_GLYPHS.get(kind, "laser_pulse")
    # a constant-amplitude sine is drawn flat
    gparams = {"envelope": "flat", "cycles": float(drive.get("n_cycles") or 3.0)} \
        if kind == "sine" and glyph == "laser_pulse" else {}
    for e in setup.elements:
        if e.id == "driver":
            e = dataclasses.replace(e, glyph=glyph, labels=tuple(labels), params=gparams)
        els.append(e)
    return dataclasses.replace(setup, elements=tuple(els),
                               description=f"{setup.description} The answer's route drives {words}"
                                           + (f" at {float(i):.3g} W/cm²" if i is not None else "") + ".")


def _answer_values(setup: Scene, answer: Any) -> Scene:
    """The scenario's drawing with a note on each part whose printed value the Answer's route did not use, where the
    answer records an input of the same name with another value."""
    vals = _answer_inputs(answer)
    if not vals:
        return setup
    els = []
    for e in setup.elements:
        extra = []
        for lab in e.labels:
            name = str(lab.text).split(" = ", 1)[0].strip() if " = " in str(lab.text) else None
            if lab.role != "param" or name not in vals or vals[name] is None:
                continue
            v = vals[name]
            same = False
            try:
                same = float(v) == float(lab.value)          # type: ignore[arg-type]
            except (TypeError, ValueError):
                same = str(v) == str(lab.value)
            if not same:
                extra.append(Label(text=f"the answer ran at {name} = {v}", value=v, unit=None,
                                   source=f"questions.Answer.provenance.inputs.{name}", provenance="stated",
                                   anchor=e.id, role="note"))
        els.append(dataclasses.replace(e, labels=e.labels + tuple(extra)) if extra else e)
    return dataclasses.replace(setup, elements=tuple(els))


def _renumbered(setup: Scene) -> tuple[Scene, tuple[str, ...]]:
    """The drawing's footnotes that its labels still point at, renumbered in reading order, with the notes listed under
    an explanation."""
    from .layout import superscript
    order: dict[int, int] = {}
    for e in setup.elements:
        for lab in e.labels:
            if lab.note is not None and lab.note not in order and 1 <= lab.note <= len(setup.footnotes):
                order[lab.note] = len(order) + 1
    els = tuple(dataclasses.replace(e, labels=tuple(dataclasses.replace(lab, note=order.get(lab.note))
                                                    if lab.note is not None else lab for lab in e.labels))
                for e in setup.elements)
    kept = tuple(setup.footnotes[k - 1] for k in sorted(order, key=order.__getitem__))
    return (dataclasses.replace(setup, elements=els, footnotes=kept),
            tuple(f"{superscript(i)} {n}" for i, n in enumerate(kept, 1)))


def explain_scene(obj: Any, *, result: Any = None, answer: Any = None,
                  panels: Optional[tuple[Optional[str], Optional[str], Optional[str]]] = None,
                  observable: ObservableMode = "auto", theme: Optional[str] = None, **params: Any) -> ExplainScene:
    """The scene of :func:`explain` (plain data that tests read): setup, mechanism and observable, each with its
    mode, the key of the elements and the notes. ``panels`` = (setup, mechanism, observable): ``None`` keeps the
    table's choice, a view name for the mechanism, a result view's name for a ``result``; ``params`` go to the
    mechanism view."""
    if observable not in ("auto", "compute", "outline"):
        raise ValueError(f"observable is 'auto', 'compute' or 'outline', not {observable!r}")
    if panels is not None and (len(panels) != 3 or panels[0] not in (None, "setup")):
        raise ValueError("panels is (setup, mechanism, observable): the setup is the scenario's drawing ('setup' or "
                         "None), the mechanism a view's name or None, the observable a result view's name or None")
    th = theme or "notebook"
    if not is_scenario(obj):
        return _explain_object(obj, result=result, answer=answer, panels=panels, observable=observable, theme=th,
                               **params)
    sc = obj
    d = sc.to_dict()
    unstated = list(sc.unstated())
    kinds = _kind_table(sc)
    drv, target, med, det = _kinds(d)
    setup, notes = _setup_of_scenario(sc)
    name = panels[1] if panels and panels[1] else _mechanism_view(drv, target)
    drive = answer_drive(answer) if answer is not None else None
    # the mechanism of the drive the Answer's route used, when it is the scenario's kind of driver
    msc = _with_drive(sc, drive) if drive is not None else sc
    mech, mmode = _mechanism(msc, msc.to_dict() if msc is not sc else d, name, unstated, params, kinds)
    secs = 0.0
    if result is not None or answer is not None:
        # what the answer is measured on (Answer.observes), else what the target gives
        observes = str(getattr(answer, "observes", "") or "") if answer is not None else ""
        role = observes or ("electron" if target.startswith("tip/") else "driver" if target == "free_field/none"
                            else "harmonic")
        obs, omode = _given(result, answer, panels[2] if panels else None, role), "given"
        if drive is not None:                       # the drive the Answer's route used, not the scenario's
            setup = _with_answer_drive(setup, drive, dict(d.get("driver") or {}))
        if observes == "electron":
            setup = _observed_electrons(setup)
        if answer is not None:
            setup = _answer_values(setup, answer)
        setup, notes = _renumbered(setup)
    else:
        obs, omode, secs = _observable(sc, d, unstated, observable if observable == "outline" else "auto", kinds)
    mech = _retag(mech, name in DRIVER_LIGHT_VIEWS)
    obs = _retag(obs, False)
    keys = _keys(setup, (mech, obs), th)
    extra = []
    if answer is not None and mmode == "computed" and name == "intensity_ensemble":
        # the mechanism's ensemble is the view's own
        n_nodes = next((lab.value for lab in getattr(mech, "parameters", ()) if str(lab.text).startswith("nodes")),
                       None)
        extra.append("The mechanism draws the intensity_ensemble view's own ensemble"
                     + (f" ({n_nodes} nodes)" if n_nodes is not None else "") + ", which illustrates the mechanism; "
                     "the answer's route sampled the driver as its inputs, printed under the observable, say.")
    if name == "intensity_ensemble" and mmode == "computed" and \
            (d.get("target") or {}).get("params", {}).get("depletion", True) and target == "atom/sfa":
        extra.append("The mechanism's node spectra are the undepleted SFA dipole; the observable's run depletes the "
                     "ground state (the scenario's depletion = True), which lowers the strong nodes' plateaus.")
    # what the medium and the detector do to an observable the explanation computes; a given result or answer says
    # its own
    if med in MEDIA and omode != "given":
        extra.append(f"Medium {med}: {MEDIA[med]}.")
    if det in DETECTORS and omode != "given":
        extra.append(f"Detector {det}: {DETECTORS[det]}.")
    if not isinstance(obs, Card) and omode in ("computed", "outline"):
        extra.append(f"Observable computed in {secs:.2f} s with the scenario's own model, cached by its fingerprint."
                     if secs >= 0 else "Observable from the cache: computed before for this scenario's fingerprint.")
    # a scenario changed from its preset says so
    titled = getattr(sc, "drawing_title", None)
    label = (titled(by="preset") if callable(titled) else (getattr(sc, "preset", None) or d.get("label"))) \
        or f"a {drv} driver on a {target} target"
    what = OBSERVABLES.get(target, ("the observable",))[0]
    if answer is not None and result is None:          # the Answer's own output, named by its own axis
        what = _answer_axis(answer, "") or what
    elif result is not None:
        what = str(getattr(obs, "title", "") or what)
    # what the figure draws, in words: the panels' own titles, their modes, and their badges with the check that sets a
    # badge that is not ✓
    from .scenario import DRIVER_NAMES
    m_title = str(getattr(mech, "title", "") or getattr(mech, "view", "") or name or "none")
    o_title = re.sub(r":\s*(no route computes it|outline|not implemented|needs.*|refused)$", "",
                     str(getattr(obs, "title", "") or what)).strip() or what
    dname = "coherent pump + BSV seed" if drv == "pump_plus_bsv_seed" else DRIVER_NAMES.get(drv, f"{drv} driver")
    desc = (f"Explaining {label}: the setup ({dname} on {_TARGET_WORDS.get(target, target.replace('/', ', '))}); "
            f"the mechanism, {m_title} ({_MODE_WORDS.get(mmode, mmode)}{_badge_words(mech)}); and the observable, "
            f"{o_title} ({_MODE_WORDS.get(omode, omode)}{_badge_words(obs)}).")
    return ExplainScene(title=f"explaining {label}", description=desc, setup=setup, mechanism=mech, observable=obs,
                        modes={"setup": "drawn", "mechanism": mmode, "observable": omode}, key=keys,
                        notes=notes + tuple(extra))


#: the target kinds in words (the description of an explanation)
_TARGET_WORDS: Mapping[str, str] = {
    "atom/sfa": "an atom (strong-field approximation)", "atom/tdse1d": "an atom (1-D TDSE)",
    "atom/tdse3d": "an atom (3-D TDSE)", "molecule/tdse3d": "a molecule (3-D TDSE)",
    "material/perturbative": "a material (perturbative response)",
    "material/phenomenological": "a material (phenomenological response)",
    "material/sbe": "a material (semiconductor Bloch equations)", "tip/metal_emission": "a metal tip (emission)",
    "tip/multiphoton": "a metal tip (multiphoton emission)", "free_field/none": "the free field"}
#: a panel's mode in words
_MODE_WORDS: Mapping[str, str] = {"computed": "computed", "outline": "outlined by its closed forms",
                                  "not_implemented": "not implemented", "needs": "needs values the scenario leaves "
                                  "unstated", "refused": "refused", "given": "given", "drawn": "drawn",
                                  "stated": "stated by the record", "none": "none"}
_BADGE_WORDS: Mapping[str, str] = {"inside": "✓ valid", "edge": "! caution", "outside": "✕ outside validity",
                                   "unknown": "? validity unknown"}


def _badge_words(scene: Any) -> str:
    """A panel's badge in words, with the check that sets it when it is not ✓ (", ✕ outside validity: top node
    I/I_BSI = 2.11")."""
    v = getattr(scene, "validity", None)
    if v is None:
        return ""
    words = _BADGE_WORDS.get(str(v.status), str(v.status))
    worst = next((c for c in v.checks if c.status == v.status and v.status in ("edge", "outside")), None)
    if worst is not None:
        val = worst.value
        shown = f"{val:.3g}" if isinstance(val, float) else str(val)
        words += f": {worst.name} = {shown}" if isinstance(val, (int, float)) else f": {worst.name}, {shown}"
    return f", {words}"


def _object_kinds(*objs: Any) -> tuple[str, str]:
    kinds = [CLASS_KINDS.get(type(o).__name__, "") for o in objs]
    drv = next((k for k in kinds if k.startswith("driver/")), "")
    tgt = next((k for k in kinds if k.startswith("target/")), "")
    return drv.partition("/")[2], tgt.partition("/")[2]


def _explain_object(obj: Any, *, result: Any = None, answer: Any = None, panels: Any = None,
                    observable: str = "auto", theme: str = "notebook", **params: Any) -> ExplainScene:
    """A result with an inputs record (its setup from ``setup_of``, its mechanism from the recorded driver and medium,
    the result itself as the observable), or a Setup or a tuple of elements (``mean_intensity_wcm2`` and
    ``wavelength_nm`` in ``params`` give the run's values)."""
    from .adapters import NotDrawable
    from .layout import superscript
    from .mechanisms import mechanism_scene
    from .mechanisms.registry import _applies, get_view
    from .result_views import result_scene
    from .setup import Setup, _inputs_of, _rebuilt, setup_of, setup_scene
    from .setup import setup as compose
    run_values: dict[str, float] = {}
    given_result = None
    if isinstance(obj, (Setup, tuple, list)):
        try:
            s = obj if isinstance(obj, Setup) else compose(*obj)
        except Exception as exc:                         # noqa: BLE001 - not a setup of library elements
            raise NotDrawable(f"viz.explain takes a scenario, a result that records its inputs, or a Setup or a tuple "
                              f"of elements: {exc}") from None
        parts = [getattr(p, "obj", p) for p in s.parts]
        i0, lam = params.pop("mean_intensity_wcm2", None), params.pop("wavelength_nm", None)
        if i0 is not None:
            from ..utils import intensity_wcm2_to_E0_au
            run_values["mean_E0"] = float(intensity_wcm2_to_E0_au(float(i0)))
        if lam is not None:
            from ..utils import wavelength_nm_to_omega_au
            run_values["omega"] = float(wavelength_nm_to_omega_au(float(lam)))
    else:
        try:
            s = setup_of(obj)
        except NotDrawable:
            raise NotDrawable(f"viz.explain takes a scenario (Scenario, or Scenario.preset(name)), a result that "
                              f"records its inputs (run_experiment's dict, its typed Spectrum), or a Setup or a tuple "
                              f"of elements; not a {type(obj).__name__}") from None
        inputs = _inputs_of(obj)
        parts = [_rebuilt(inputs["driver"], "driver"), _rebuilt(inputs["medium"], "medium")]
        run_values = {"mean_E0": float(inputs.get("mean_E0_au") or 0.0), "omega": float(inputs.get("omega_au") or 0.0)}
        given_result = obj
    setup = dataclasses.replace(setup_scene(s), legend=())
    drv, tgt = _object_kinds(*parts)
    driver = next((p for p in parts if CLASS_KINDS.get(type(p).__name__, "").startswith("driver/")), None)
    medium = next((p for p in parts if CLASS_KINDS.get(type(p).__name__, "").startswith("target/")), None)
    name = panels[1] if panels and panels[1] else (_mechanism_view(drv, tgt) if drv and tgt else None)
    mech: Any
    if name is None:
        mech, mmode = _refused_card("mechanism", "no mechanism view", f"no view of the table draws a "
                                    f"{drv or 'non-library'} driver on a {tgt or 'non-library'} target",
                                    "viz.explain.CLASS_KINDS"), "refused"
    else:
        view = get_view(name)
        target_obj = next((o for o in (medium, driver) if o is not None and _applies(view, o)), None)
        extra = dict(params)
        names = {p.name for p in view.params}
        e0, om = run_values.get("mean_E0"), run_values.get("omega")
        ip = getattr(medium, "Ip", None)
        for k, v in (("mean_E0", e0), ("E0", e0), ("omega", om), ("Ip", ip)):
            if k in names and v:
                extra.setdefault(k, float(v))
        if "intensity_wcm2" in names and e0:
            from ..utils import E0_au_to_intensity_wcm2
            extra.setdefault("intensity_wcm2", float(E0_au_to_intensity_wcm2(float(e0))))
        try:
            mech = mechanism_scene(target_obj, name, **extra)
            mmode = "computed"
        except (NotDrawable, TypeError, ValueError) as exc:
            mech, mmode = _refused_card("mechanism", f"{name}: refused", str(exc), f"viz.mechanism.{name}"), "refused"
    obs: Any
    if given_result is not None or result is not None or answer is not None:
        if answer is not None and result is None and given_result is None:
            obs, omode = _given(None, answer), "given"
        else:
            obs, omode = result_scene(result if result is not None else given_result, strip=False,
                                      view=panels[2] if panels else None), "given"
    elif observable != "outline" and driver is not None and medium is not None and run_values.get("mean_E0") \
            and run_values.get("omega") and callable(getattr(medium, "response", None)):
        from ..experiment import run_experiment
        try:
            out = run_experiment(driver, medium, run_values["mean_E0"], run_values["omega"], n_samples=N_NODES,
                                 rng=np.random.default_rng(0))
            obs, omode = result_scene(out, strip=False), "computed"
        except (ValueError, TypeError) as exc:
            obs, omode = _refused_card("observable", "harmonic spectrum: refused", str(exc),
                                       "experiment.run_experiment"), "refused"
    else:
        need = [k for k in ("mean_intensity_wcm2", "wavelength_nm")
                if not run_values.get("mean_E0" if k == "mean_intensity_wcm2" else "omega")]
        lines = (_line("computed by experiment.run_experiment once the run's values are given"
                       + (f" ({', '.join(need)}=...)" if need else ""), "experiment.run_experiment", "computed",
                       "observable"),)
        obs, omode = Card(kind="outline", title="harmonic spectrum: outline", lines=lines, id="observable"), "outline"
    mech = _retag(mech, name in DRIVER_LIGHT_VIEWS)
    obs = _retag(obs, False)
    keys = _keys(setup, (mech, obs), theme)
    what = "a run of run_experiment" if given_result is not None else "a setup"
    return ExplainScene(title=f"explaining {what}", description=f"Explaining {what}: its setup, the mechanism "
                        f"{name or 'none'} of its {drv or 'unknown'} driver and {tgt or 'unknown'} target, and its "
                        f"observable ({omode}).", setup=setup, mechanism=mech, observable=obs,
                        modes={"setup": "drawn", "mechanism": mmode, "observable": omode}, key=keys,
                        notes=tuple(f"{superscript(i)} {n}" for i, n in enumerate(setup.footnotes, 1)))


def explain(obj: Any, *, result: Any = None, answer: Any = None,
            panels: Optional[tuple[Optional[str], Optional[str], Optional[str]]] = None,
            observable: ObservableMode = "auto", theme: Optional[str] = None, show_equations: bool = False,
            **params: Any) -> "Figure":
    """Setup, mechanism and observable of a scenario (or of a result that records its inputs, or of a setup) as one
    figure.

    ``observable``: ``"auto"`` (the default) and ``"compute"`` compute the observable with the scenario's own model
    wherever the visual layer can call its route, however long it takes (a 3D TDSE run takes a minute or more), and
    cache it by the scenario's fingerprint; ``"outline"`` draws its axis with the closed forms and names the call
    instead. ``result=`` and ``answer=`` (``questions.explain``) supply the observable. ``panels`` overrides the
    table (``(None, "phase_matching", None)``); ``params`` go to the mechanism view. Returns the figure; its scene is
    ``fig.viz_scene``, its record ``fig.viz_record``."""
    from .render import _record, render
    t0 = time.perf_counter()
    scene = explain_scene(obj, result=result, answer=answer, panels=panels, observable=observable, theme=theme,
                          **params)
    scene.validate()
    ax = render(scene, theme=theme, show_equations=show_equations)
    # the record's time is the call's: the scene (an observable computed here included) and its rendering
    ax.figure.viz_record = _record(scene, (time.perf_counter() - t0) * 1e3,  # type: ignore[union-attr]
                                   obj if not isinstance(obj, (tuple, list)) else None)
    return ax.figure  # type: ignore[return-value]
