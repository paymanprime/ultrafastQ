# SPDX-License-Identifier: MIT
"""Layer 0: the pulses and engines the tutorials construct.

The setup cards cover layers 1-3. The tutorials of atoms, molecules and solids also construct layer-0 objects: the
pulses of the TDSE solvers, the solvers themselves and the many-body engines. They draw here:

* **seven pulses** as driver cards with their field E(t) (they hold their own field, so no run-time note):
  ``tdse3d``'s ``LibraryPulse``, ``TwoColourPulse``, ``FlatTopPulse``, ``PolarizedPulse``, ``BicircularPulse`` and
  ``TwoColourVectorPulse``, and ``theory.bloch_quantum_optics.MidInfraredPulse``;
* **twelve engines** as target cards with an engine badge: ``TDSE3D``, ``TDSE3DFEDVR``, ``PolarizedAtom``,
  ``NondipoleAtom`` and ``ECSVelocityAtom`` (an atom, with their radial grid and absorber as an inset), ``TDCIS``,
  ``VectorTDCIS`` and ``TDCASSCF`` (an atom), ``MolecularChannels``, ``SingleCentreHF`` and ``VibronicModel`` (a
  molecule) and ``theory.hubbard_hhg.HubbardHHG`` (a lattice);
* their **potentials, grids and bases** printed on (or drawn in the inset of) their engine's card, the SFA's
  ``GaussianBound`` on the card of its target; the two **tools** ``VelocityPairs`` and ``RunStore`` are not drawn.

The engines give ``electron`` where they compute photoelectrons, so an electron spectrometer may follow them in a setup.
:data:`LAYER0` is the coverage map's layer-0 section: the 37 classes and how each is drawn.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ..cards import (
    _MISSING,
    MAX_POINTS,
    NM,
    W_CM2,
    W_CM2_CIRCULAR,
    FieldSpec,
    UnitSpec,
    _default_of,
    _equal,
    _field_label,
    card_scene,
    computed,
    decimate,
    derived_field,
)
from ..scene import Inset, Label, Scene
from . import Roles, register_adapter

__all__ = ["LAYER0", "pulse_card", "engine_card", "potential_text"]

DRIVER = ("driver",)
TWO_COLOUR = ("driver", "field2")
#: lengths in atomic units (bohr), printed with their unit
BOHR = UnitSpec("a.u.")
ATOM_GIVES = ("same", "harmonic", "electron")
TARGET_GIVES = ("same", "harmonic")

#: the coverage map's layer-0 section: every layer-0 class the tutorials construct, by class path, with its decision
#: (``adapter``, ``printed``, ``not_drawn``) and its detail (the family, the card that prints it, or the reason)
LAYER0: Mapping[str, tuple[str, str]] = {
    # pulses: driver cards with their field
    "ultrafastq.tdse3d.pulses.LibraryPulse": ("adapter", "drivers"),
    "ultrafastq.tdse3d.pulses.TwoColourPulse": ("adapter", "drivers"),
    "ultrafastq.tdse3d.pulses.FlatTopPulse": ("adapter", "drivers"),
    "ultrafastq.tdse3d.polarized.PolarizedPulse": ("adapter", "drivers"),
    "ultrafastq.tdse3d.polarized.BicircularPulse": ("adapter", "drivers"),
    "ultrafastq.tdse3d.polarized.TwoColourVectorPulse": ("adapter", "drivers"),
    "ultrafastq.theory.bloch_quantum_optics.MidInfraredPulse": ("adapter", "drivers"),
    # engines and atom models: target cards with an engine badge
    "ultrafastq.tdse3d.solver.TDSE3D": ("adapter", "media"),
    "ultrafastq.tdse3d.fedvr.TDSE3DFEDVR": ("adapter", "media"),
    "ultrafastq.tdse3d.polarized.PolarizedAtom": ("adapter", "media"),
    "ultrafastq.tdse3d.nondipole3d.NondipoleAtom": ("adapter", "media"),
    "ultrafastq.tdse3d.irecs.ECSVelocityAtom": ("adapter", "media"),
    "ultrafastq.manybody.tdcis.TDCIS": ("adapter", "media"),
    "ultrafastq.manybody.tdcis_vector.VectorTDCIS": ("adapter", "media"),
    "ultrafastq.manybody.tdcasscf.TDCASSCF": ("adapter", "media"),
    "ultrafastq.manybody.molecular_channels.MolecularChannels": ("adapter", "media"),
    "ultrafastq.manybody.molecular_channels.SingleCentreHF": ("adapter", "media"),
    "ultrafastq.manybody.vibronic.VibronicModel": ("adapter", "media"),
    "ultrafastq.theory.hubbard_hhg.HubbardHHG": ("adapter", "media"),
    # potentials: printed on their engine's card
    "ultrafastq.tdse3d.potentials.Coulomb": ("printed", "the card of the engine that holds it (TDSE3D, "
                                                        "TDSE3DFEDVR, PolarizedAtom, NondipoleAtom, ECSVelocityAtom, "
                                                        "TDSEAtom3D)"),
    "ultrafastq.tdse3d.potentials.TongLin": ("printed", "the card of the engine that holds it (TDSE3D, TDSE3DFEDVR, "
                                                        "PolarizedAtom, NondipoleAtom, ECSVelocityAtom)"),
    "ultrafastq.tdse3d.potentials.TruncatedPotential": ("printed", "the card of the engine that holds it (TDSE3D, "
                                                                   "TDSE3DFEDVR, PolarizedAtom, NondipoleAtom)"),
    "ultrafastq.manybody.hartree_fock.CentralPotentialReference": ("printed", "the TDCIS and VectorTDCIS cards (the "
                                                                              "reference)"),
    # grids, bases and solvers: printed on their engine's card, or its inset
    "ultrafastq.tdse3d.fedvr.FEDVRGrid": ("printed", "the inset of its engine's card (TDSE3DFEDVR, PolarizedAtom, "
                                                     "NondipoleAtom: the grid and its absorber)"),
    "ultrafastq.tdse3d.grid.RadialGrid": ("printed", "the inset of its engine's card (TDSE3D: the grid and its "
                                                     "absorber)"),
    "ultrafastq.tdse3d.irecs.ECSRadialBasis": ("printed", "the ECSVelocityAtom card (R0 and the scaling angle)"),
    "ultrafastq.manybody.tdcasscf.PartialWaveSpace": ("printed", "the TDCASSCF card (its partial waves)"),
    "ultrafastq.manybody.tdcis.SAEEigenbasis": ("printed", "the card of its engine (the single-active-electron "
                                                           "basis of the TDCIS comparison)"),
    "ultrafastq.manybody.molecular_channels.SingleCentreBasis": ("printed", "the SingleCentreHF card"),
    "ultrafastq.manybody.hartree_fock.RadialPoisson": ("printed", "the card of the engine whose Coulomb integrals it "
                                                                  "solves (TDCIS, VectorTDCIS, TDCASSCF)"),
    # bound-state model
    "ultrafastq.semiclassical.saddlepoint.GaussianBound": ("printed", "the card of the SFA target that holds it"),
    # states: sources of a setup (viz.sources.state)
    "ultrafastq.states.core.GaussianState": ("adapter", "states"),
    "ultrafastq.qed.conditioning.CoherentSuperposition": ("adapter", "states: viz.sources.state as a source; its "
                                                                     "view phase_space alone"),
    "ultrafastq.states.protocol.Moments": ("adapter", "states: viz.sources.state as a source"),
    "ultrafastq.theory.harmonic_state.HarmonicMixture": ("adapter", "states: viz.sources.state as a source"),
    # tools
    "ultrafastq.tdse3d.propagate.VelocityPairs": ("not_drawn", "a propagation kernel: a step of the solver, not a "
                                                               "thing in a setup"),
    "ultrafastq.tdse3d.store.RunStore": ("not_drawn", "a cache of runs on disk, not a thing in a setup"),
}


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------

def potential_text(pot: Any) -> str:
    """A potential as a card prints it: ``Coulomb, Z = 1``, ``Tong–Lin (Ar)``, ``Coulomb, Z = 1, cut at 30 a.u.``."""
    if pot is None:
        return "Coulomb, Z = 1 (the default)"
    cls = type(pot).__name__
    if cls == "Coulomb":
        return f"Coulomb, Z = {float(getattr(pot, 'Z', 1.0)):g}"
    if cls == "TongLin":
        return f"Tong–Lin ({getattr(pot, 'atom', '?')})"
    if cls == "TruncatedPotential":
        return f"{potential_text(getattr(pot, 'base', None))}, cut at {float(getattr(pot, 'r_cut', 0.0)):g} a.u."
    name = getattr(pot, "name", None) or getattr(pot, "symbol", None)
    return f"{name} ({cls})" if isinstance(name, str) and name != cls else cls


def _stated(text: str, value: Any, source: str) -> Label:
    """A statement printed as a value (a label's names): kept for statements only, never for a parameter."""
    return Label(text=text, value=value, unit=None, source=source, provenance="stated", anchor="", role="param")


def _marked(obj: Any, text: str, value: Any, source: str, *, param: str, cls: Optional[type] = None,
            default: Any = _MISSING, is_default: Optional[bool] = None) -> Label:
    """A value printed in the card's own words, marked ``set`` or ``default`` against the constructor parameter it comes
    from (``param`` of ``cls``, the object's class by default). ``default`` replaces the signature's default when the
    class stores the parameter in another form; ``is_default`` decides outright (a default the constructor computes,
    compared by the caller)."""
    if is_default is None:
        d = _default_of(cls or type(obj), param) if default is _MISSING else default
        is_default = d is not _MISSING and _equal(value, d)
    return Label(text=text, value=value, unit=None, source=source, provenance="default" if is_default else "set",
                 anchor="", role="param")


def _field(obj: Any, attr: str, label: Optional[str] = None, fmt: str = ".4g", unit: Any = None,
           none: str = "not set") -> Optional[Label]:
    """A field of the object, marked ``set`` or ``default`` against its signature (``None`` if it has no such
    attribute)."""
    if not hasattr(obj, attr) or callable(getattr(obj, attr)):
        return None
    try:
        return _field_label(obj, FieldSpec(attr, label=label, fmt=fmt, unit=unit, none=none), {}, "")
    except (AttributeError, TypeError, ValueError):
        return None


def _potential_label(obj: Any, attr: str = "potential", holder: Any = None) -> Label:
    """The potential an engine holds, printed on its card: ``default`` when the constructor's ``potential=None``
    stands for it (the Coulomb potential of Z = 1, which the engines store in its place), else ``set``."""
    pot = getattr(holder if holder is not None else obj, attr, None)
    coulomb_1 = pot is None or (type(pot).__name__ == "Coulomb" and float(getattr(pot, "Z", 1.0)) == 1.0)
    src = f"{type(obj).__name__}.{'base.' if holder is not None else ''}{attr}"
    return _marked(obj, f"potential = {potential_text(pot)}", potential_text(pot), src, param="potential",
                   is_default=coulomb_1 and _default_of(type(obj), "potential") is None)


def _elements_labels(obj: Any, grid: Any, r_abs: float, width: float, prefix: str = "") -> list[Label]:
    """An FE-DVR grid as its engine was given it: the elements (``bounds``; the default the constructor builds is
    ``tdse3d.fedvr.graded_elements(r_abs + width, inner=2, h_inner=0.2, h_outer=2)``) and the order."""
    from ...tdse3d.fedvr import graded_elements
    cls = type(obj).__name__
    b = np.asarray(grid.bounds, float)
    try:
        dflt = np.asarray(graded_elements(float(r_abs) + float(width), inner=2.0, h_inner=0.2, h_outer=2.0), float)
        same = dflt.shape == b.shape and bool(np.allclose(dflt, b))
    except Exception:                                    # noqa: BLE001 - a grid the default rule cannot build
        same = False
    return [_marked(obj, f"elements = {len(b) - 1} to {b[-1]:g} a.u.", len(b) - 1, f"{cls}.{prefix}grid.bounds",
                    param="bounds", is_default=same and _default_of(type(obj), "bounds") is None),
            _marked(obj, f"order = {int(grid.order)}", int(grid.order), f"{cls}.{prefix}grid.order", param="order")]


def _base_field(obj: Any, base: Any, attr: str, fmt: str = ".4g", unit: str = "") -> Optional[Label]:
    """A parameter the object passed to its base engine (``PolarizedAtom``'s ``r_abs`` on its FE-DVR base), marked
    against the object's own constructor."""
    if not hasattr(base, attr):
        return None
    v = getattr(base, attr)
    text = f"{v:{fmt}}" if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) else str(v)
    return _marked(obj, f"{attr} = {text}{(' ' + unit) if unit else ''}", v, f"{type(obj).__name__}.base.{attr}",
                   param=attr)


def _absorber_inset(r: Any, v_abs: Any, r_abs: float, source: str, potential: Any = None) -> Optional[Inset]:
    """The radial grid with its absorber: −Im V_abs(r), the complex absorbing potential the engine adds beyond r_abs
    (``V_abs``), the potential dashed (scaled to the plot)."""
    r = np.asarray(r, float)
    v = -np.imag(np.asarray(v_abs, complex))
    if r.size != v.size or r.size < 2 or not np.any(v > 0):
        return None
    xd, yd = decimate(r, v)
    refs: dict[str, np.ndarray] = {}
    if potential is not None and hasattr(potential, "V"):
        try:
            V = np.asarray(potential.V(np.maximum(xd, 1e-3)), float)
            scale = float(np.max(yd)) / max(float(np.max(np.abs(V[xd > 0.5]))), 1e-12)
            refs["V(r), scaled"] = np.vstack([xd, np.maximum(V * scale, -float(np.max(yd)))])
        except Exception:                                # noqa: BLE001 - a potential that is not a function of r
            refs = {}
    return Inset(kind="line", data={"x": xd, "y": yd}, xlabel="r (a.u.)", ylabel="−Im V_abs (a.u.)", source=source,
                 role="electron", references=refs, xlim=(0.0, float(r.max())))


# ---------------------------------------------------------------------------------------------------------------------
# pulses
# ---------------------------------------------------------------------------------------------------------------------

def pulse_card(obj: Any, *, glyph: Sequence[str], fields: Sequence[Any], vector: bool = False,
               t: Optional[np.ndarray] = None, notes: Sequence[str] = (), beside: Sequence[str] = (),
               params: Optional[Mapping[str, Any]] = None, beside_params: Sequence[Mapping[str, Any]] = ()) -> Scene:
    """A pulse that holds its own field: its parameters (the peak field as an intensity, the frequency as a
    wavelength), its duration, and E(t) over it (E_x solid and E_y dashed for a vector pulse), in femtoseconds."""
    from ...utils.units import AU_TIME_FS
    cls = type(obj).__name__
    tau = float(obj.tau) if hasattr(obj, "tau") else float(t[-1] - t[0]) if t is not None else 0.0
    tt = np.linspace(0.0, tau, MAX_POINTS) if t is None else np.asarray(t, float)
    labels = [computed(f"duration = {tau * AU_TIME_FS:.3g} fs", tau * AU_TIME_FS, f"{cls}.tau", "", "fs")]
    if vector:
        f = np.asarray(obj.field_vector(tt), float)
        data: dict[str, Any] = {"x": tt * AU_TIME_FS, "y": f[:, 0]}
        refs = {"E_y": np.vstack([tt * AU_TIME_FS, f[:, 1]])} if np.any(np.abs(f[:, 1]) > 1e-12) else {}
        # the axis names the field, the legend its y component
        inset = Inset(kind="line", data=data, xlabel="t (fs)", ylabel="E (a.u.)",
                      source=f"{cls}.field_vector(t): E_x" + (", E_y as the reference" if refs else ""),
                      role="driver", references=refs)
    else:
        f = np.asarray(obj.field(tt), float)
        inset = Inset(kind="line", data={"x": tt * AU_TIME_FS, "y": f}, xlabel="t (fs)", ylabel="E(t) (a.u.)",
                      source=f"{cls}.field(t)", role="driver")
    return card_scene(obj, glyph=glyph, fields=fields, labels=labels, inset=inset, notes=list(notes), carries="driver",
                beside=beside, params=params, beside_params=beside_params)


def _ellipse_of_pulse(o: Any) -> dict[str, Any]:
    """The polarization glyph of a vector pulse from its own values: its ellipticity (1 for each circular colour of a
    bicircular pulse) and its handedness."""
    eps = getattr(o, "eps", None)
    e = 1.0 if eps is None else min(max(abs(float(eps)), 0.05), 1.0)
    hel: Any = getattr(o, "helicity", 1)
    hel = hel[0] if isinstance(hel, (tuple, list)) and hel else hel          # the first colour's
    try:
        left = hel is not None and float(hel) < 0
    except (TypeError, ValueError):
        left = False
    return {"ellipticity": e, "handedness": "left" if left else "right"}


def _register_pulse(path: str, example: str, name: str, gives: tuple[str, ...],
                    build: Callable[[Any], Scene]) -> None:
    register_adapter(path, example=example, roles=Roles(gives=gives, name=name), family="drivers")(build)


_register_pulse(
    "ultrafastq.tdse3d.pulses.LibraryPulse", "tdse3d.LibraryPulse(0.0534, 0.057, 4.0)", "pulse", DRIVER,
    lambda o: pulse_card(o, glyph=("laser_pulse",), fields=(
        FieldSpec("E0", label="peak intensity", unit=W_CM2, fmt=".3g"), FieldSpec("omega", label="λ", unit=NM), "n_cycles", "cep",
        "definition")))


def _one_colour(o: Any) -> bool:
    """A two-colour pulse whose second colour is off (ε = 0): one colour, drawn and placed as such."""
    return float(getattr(o, "eps", 0.0)) == 0.0


# a TwoColourPulse with ε = 0 is the ω colour alone (9.12's floor run): it gives a driver only, with a one-colour
# glyph
register_adapter("ultrafastq.tdse3d.pulses.TwoColourPulse",
                 example="tdse3d.pulses.TwoColourPulse(0.0534, 0.057, 4.0, eps=0.2)",
                 roles=lambda o: Roles(gives=DRIVER, name="pulse (ω only, ε = 0)") if _one_colour(o)
                 else Roles(gives=TWO_COLOUR, name="two-colour pulse"), family="drivers")(
    # E0 is the ω colour's amplitude
    lambda o: pulse_card(o, glyph=("laser_pulse",) if _one_colour(o) else ("two_colour_pulse",), fields=(
        FieldSpec("E0", label="ω intensity", unit=W_CM2, fmt=".3g"), FieldSpec("omega", label="λ", unit=NM), "n_cycles",
        FieldSpec("eps", label="ε (2ω field / ω field)"), FieldSpec("phi", label="φ (rad)"), "ramp_cycles",
        "definition")))
_register_pulse(
    "ultrafastq.tdse3d.pulses.FlatTopPulse", "tdse3d.FlatTopPulse(0.0534, 0.057, 110.0, 440.0)", "flat-top pulse",
    DRIVER,
    lambda o: pulse_card(o, glyph=("laser_pulse",), params={"envelope": "flat"}, fields=(
        FieldSpec("F0", label="peak intensity", unit=W_CM2, fmt=".3g"), FieldSpec("omega", label="λ", unit=NM),
        FieldSpec("ramp", label="ramp (a.u.)"), FieldSpec("duration", label="duration (a.u.)"), "ramp_down",
        "definition")))
_register_pulse(
    "ultrafastq.tdse3d.polarized.PolarizedPulse", "tdse3d.polarized.PolarizedPulse(0.0534, 0.057, 4.0, eps=1.0)",
    "polarized pulse", DRIVER,
    lambda o: pulse_card(o, glyph=("laser_pulse",), beside=("polarization_ellipse",), vector=True,
                         beside_params=(_ellipse_of_pulse(o),), fields=(
        FieldSpec("E0", label="peak intensity", unit=W_CM2, fmt=".3g"), FieldSpec("omega", label="λ", unit=NM), "n_cycles",
        FieldSpec("eps", label="ellipticity"), FieldSpec("helicity", fmt="d"), "cep", "axis", "flat")))
_register_pulse(
    "ultrafastq.tdse3d.polarized.BicircularPulse", "tdse3d.polarized.BicircularPulse(0.0534, 0.057, 4.0)",
    "bicircular pulse",
    TWO_COLOUR,
    # each colour is circular, E0 env (cos, ± sin): the ω colour's intensity is twice a linear one's
    lambda o: pulse_card(o, glyph=("two_colour_pulse",), beside=("polarization_ellipse",), vector=True,
                         beside_params=(_ellipse_of_pulse(o),), fields=(
        FieldSpec("E0", label="ω intensity", unit=W_CM2_CIRCULAR, fmt=".3g"), FieldSpec("omega", label="λ", unit=NM),
        "n_cycles", FieldSpec("ratio", label="2ω field / ω field"), FieldSpec("helicity", fmt="d"), "flat")))
_register_pulse(
    "ultrafastq.tdse3d.polarized.TwoColourVectorPulse", "tdse3d.polarized.TwoColourVectorPulse(0.0534, 0.057, 4.0)",
    "two-colour vector pulse", TWO_COLOUR,
    lambda o: pulse_card(o, glyph=("two_colour_pulse",), vector=True, fields=(
        FieldSpec("E0", label="ω intensity", unit=W_CM2, fmt=".3g"), FieldSpec("omega", label="λ", unit=NM), "n_cycles",
        FieldSpec("ratio", label="second colour / first"), FieldSpec("phase", label="phase (rad)"),
        FieldSpec("angle", label="angle between the colours (rad)"), FieldSpec("q", label="frequency ratio", param="frequency_ratio"),
        "cep", "flat", "axis")))


#: the fields a setup shows for a class even at their defaults, after the set ones: what tells the object apart
ALWAYS_SHOWN: dict[str, tuple[str, ...]] = {"TwoColourVectorPulse": ("ratio", "angle"), "SSHChain": ("v", "w"),
                                            "TDCIS": ("l_max", "coupling"), "ContinuumBSV": ("rabi", "coupling"),
                                            "TwoLevelEmitterSource": ("g", "delta", "rabi"),
                                            "SFPGSource": ("gap", "amplitude", "cycles"), "HubbardHHG": ("U",),
                                            "PNRDetector": ("efficiency", "resolution_sigma"),
                                            "ClickDetector": ("efficiency",)}


def _mir_pulse_card(obj: Any, t: np.ndarray) -> Scene:
    from ...utils.units import AU_TIME_FS
    cls = type(obj).__name__
    tt = decimate(t)[0]
    f = np.asarray(obj.field(tt), float)
    labels = [computed(f"duration = {(t[-1] - t[0]) * AU_TIME_FS:.3g} fs", float((t[-1] - t[0]) * AU_TIME_FS),
                       f"{cls}.grid()", "", "fs"),
              computed(f"amplitude = {float(obj.amplitude):.4g} a.u.", float(obj.amplitude), f"{cls}.amplitude", "")]
    inset = Inset(kind="line", data={"x": (tt - tt[0]) * AU_TIME_FS, "y": f}, xlabel="t (fs)", ylabel="E(t) (a.u.)",
                  source=f"{cls}.field(t) on {cls}.grid()", role="driver")
    # its Gaussian envelope
    return card_scene(obj, glyph="laser_pulse", params={"envelope": "gaussian"}, fields=(
        FieldSpec("field_v_per_a", label="peak field (V/Å)"), FieldSpec("wavelength_um", label="λ (µm)"),
        FieldSpec("fwhm_cycles", label="FWHM (cycles)"), FieldSpec("span_fwhm", label="span (FWHM)")),
        labels=labels, inset=inset, carries="driver")


register_adapter("ultrafastq.theory.bloch_quantum_optics.MidInfraredPulse",
                 example="theory.bloch_quantum_optics.MidInfraredPulse()",
                 roles=Roles(gives=DRIVER, name="mid-infrared pulse"), family="drivers")(
    lambda o: _mir_pulse_card(o, np.asarray(o.grid(0.5), float)))


# ---------------------------------------------------------------------------------------------------------------------
# engines
# ---------------------------------------------------------------------------------------------------------------------

def engine_card(obj: Any, *, glyph: str, badge: str, labels: Sequence[Optional[Label]], inset: Optional[Inset] = None,
                notes: Sequence[str] = (), run_time: Sequence[str] = ("run",), beside: Sequence[str] = (),
                params: Optional[Mapping[str, Any]] = None) -> Scene:
    """An engine (a solver of the Schrödinger equation or of a many-body method) as a target card: its badge, what
    it holds (the potential, the grid, the basis, the reference), the values it computed when it was made, its grid
    and absorber as an inset, and its run-time methods (listed, never called)."""
    shown = [lab for lab in labels if lab is not None]
    note = list(notes)
    if run_time:
        note.append(f"available at run time, not computed here: {', '.join(m + '()' for m in run_time)}")
    return card_scene(obj, glyph=glyph, fields=(), labels=shown, inset=inset, notes=note, badge=badge, carries="driver",
                beside=beside, params=params)


def _l_max(obj: Any) -> Optional[Label]:
    if hasattr(obj, "l_values"):
        return derived_field(obj, "l_max", int(len(np.asarray(obj.l_values)) - 1), attr="l_values", param="l_max")
    return _field(obj, "l_max")


def _ground(obj: Any) -> list[Label]:
    cls = type(obj).__name__
    if not hasattr(obj, "E_init"):
        return []
    e = float(obj.E_init)
    from ...utils import HARTREE_EV
    return [computed(f"E₀ = {e:.6g} a.u. (I_p = {-e * float(HARTREE_EV):.4g} eV)", e, f"{cls}.E_init", "")]


def _tdse3d_card(obj: Any, surface: Optional[float] = None) -> Scene:
    """``tdse3d.TDSE3D``: Qprop's uniform radial grid. The potential, l_max, the grid step and extent, the absorber
    (r_abs, width, strength), the gauge, the initial state and its energy (computed when the engine was made), and
    the grid with its absorber; ``surface=`` marks the tSURFF sphere of its photoelectrons (``run(surface=R)``)."""
    cls = type(obj).__name__
    g = obj.grid
    labels = [_potential_label(obj), _l_max(obj),
              derived_field(obj, "dr", float(g.dr), attr="grid", param="dr", unit=BOHR),
              computed(f"r_max = {float(g.r_max):g} a.u. (r_abs + width)", float(g.r_max), f"{cls}.grid.r_max", ""),
              _field(obj, "r_abs", unit=BOHR), _field(obj, "width", unit=BOHR), _field(obj, "imag_ampl"),
              _field(obj, "gauge"), _field(obj, "m"), _field(obj, "n_init"), _field(obj, "l_init"),
              _field(obj, "n_bound"), _field(obj, "l_bound"), _field(obj, "backend"), *_ground(obj)]
    inset = _absorber_inset(g.r, obj.V_abs, float(obj.r_abs), f"{cls}.V_abs on {cls}.grid.r", obj.potential)
    notes = []
    if inset is not None and surface is not None:
        hi = float(np.max(inset.data["y"]))
        inset = dataclasses.replace(inset, references={**dict(inset.references), f"tSURFF sphere, R = {surface:g}":
                                                       np.array([[float(surface)] * 2, [0.0, hi]])})
        notes.append(f"tSURFF: the flux through the sphere R = {surface:g} a.u. gives the photoelectrons "
                     f"(tdse3d.tsurff_spectrum)")
    return engine_card(obj, glyph="atom", badge="TDSE 3D", labels=labels, inset=inset, notes=notes)


def _fedvr_card(obj: Any) -> Scene:
    """``tdse3d.TDSE3DFEDVR``: the FE-DVR radial grid (its elements and order), the absorber and the initial state."""
    cls = type(obj).__name__
    g = obj.grid
    labels = [_potential_label(obj), _l_max(obj), *_elements_labels(obj, g, obj.r_abs, obj.width),
              _field(obj, "r_abs", unit=BOHR), _field(obj, "width", unit=BOHR), _field(obj, "imag_ampl"),
              _field(obj, "m"), _field(obj, "n_bound"), _field(obj, "l_bound"), *_ground(obj)]
    inset = _absorber_inset(g.r, obj.V_abs, float(obj.r_abs), f"{cls}.V_abs on {cls}.grid.r", obj.potential)
    return engine_card(obj, glyph="atom", badge="TDSE 3D (FE-DVR)", labels=labels, inset=inset,
                       run_time=("run", "surface_weights"))


def _vector_atom_card(obj: Any, badge: str, extra: Sequence[Optional[Label]] = ()) -> Scene:
    """An atom in a polarized field (``PolarizedAtom``) or beyond the dipole approximation (``NondipoleAtom``): the
    potential and grid of its base FE-DVR engine, l_max, its channels (computed when it was made), and the base's
    grid with its absorber."""
    cls = type(obj).__name__
    base = obj.base
    g = base.grid
    labels = [_potential_label(obj, holder=base), _field(obj, "l_max"), *extra,
              *_elements_labels(obj, g, base.r_abs, base.width, prefix="base."),
              _base_field(obj, base, "r_abs", "g", "a.u."), _base_field(obj, base, "width", "g", "a.u."),
              _base_field(obj, base, "n_bound"), _base_field(obj, base, "l_bound"),
              computed(f"channels = {int(obj.n_ch)}", int(obj.n_ch), f"{cls}.n_ch", ""), *_ground(base)]
    inset = _absorber_inset(g.r, base.V_abs, float(base.r_abs), f"{cls}.base.V_abs on {cls}.base.grid.r",
                            base.potential)
    return engine_card(obj, glyph="atom", badge=badge, labels=labels, inset=inset)


def _ecs_card(obj: Any) -> Scene:
    """``tdse3d.irecs.ECSVelocityAtom``: an atom in the velocity gauge with exterior complex scaling: its basis's
    scaling radius R0 and angle θ (``ECSRadialBasis``, printed here), l_max and its bound states."""
    cls = type(obj).__name__
    basis = getattr(obj, "basis", None)
    labels: list[Optional[Label]] = [_potential_label(obj), _l_max(obj), _field(obj, "m"),
                                     _field(obj, "l_init"), _field(obj, "n_bound")]
    if basis is not None:
        if hasattr(basis, "bounds"):
            b = np.asarray(basis.bounds, float)
            labels.append(_marked(basis, f"elements = {len(b) - 1} to {b[-1]:g} a.u.", len(b) - 1,
                                  f"{cls}.basis.bounds", param="bounds"))
        for attr, lab, unit in (("order", "order", ""), ("R0", "R0 (scaling radius)", " a.u."),
                                ("theta", "θ (scaling angle)", " rad"), ("n_inf", "n_inf (outer points)", ""),
                                ("alpha", "α (outer decay)", "")):
            if hasattr(basis, attr):
                v = getattr(basis, attr)
                lab_ = _marked(basis, f"{lab} = {float(v):g}{unit}", float(v), f"{cls}.basis.{attr}", param=attr)
                labels.append(lab_)
    if getattr(obj, "E_init", None) is not None:
        from ...utils import HARTREE_EV
        e = float(np.real(complex(obj.E_init)))
        labels.append(computed(f"E₀ = {e:.6g} a.u. (I_p = {-e * float(HARTREE_EV):.4g} eV)", e, f"{cls}.E_init", ""))
    return engine_card(obj, glyph="atom", badge="ECS (velocity gauge)", labels=labels,
                       notes=("exterior complex scaling beyond R0 absorbs the outgoing electron",),
                       run_time=("run", "spectrum", "eigenstates"))


def _reference_text(ref: Any) -> str:
    """A closed-shell reference: the atom and its configuration with the occupations, 2(2l + 1) per shell, as its
    density counts them (``He, 1s²``)."""
    cls = type(ref).__name__
    sym = getattr(ref, "symbol", None)
    conf = getattr(ref, "configuration", None)
    bits = [str(sym) if sym else cls]
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    if conf:
        bits.append(" ".join(f"{n}{'spdfg'[l] if l < 5 else l}{str(2 * (2 * l + 1)).translate(sup)}"
                             for n, l in conf))
    return f"{', '.join(bits)} ({cls})"


def _holes_text(obj: Any, molecular: bool = False) -> str:
    """The holes of a channel engine: an atom's by their labels (``4d5/2``, from ``Hole.label``) or as n and l; a
    molecule's as the orbitals' indices it was given."""
    holes = list(getattr(obj, "holes", None) or [])
    out = []
    for h in holes[:6]:
        label = getattr(h, "label", None)
        if isinstance(label, str) and label:
            out.append(label.split(" mj")[0])
        elif isinstance(h, (tuple, list)) and len(h) >= 2 and not molecular:
            n, l = int(h[0]), int(h[1])
            out.append(f"{n}{'spdfg'[l] if 0 <= l < 5 else l}")
        else:
            out.append(str(tuple(h)) if isinstance(h, (tuple, list)) else str(h))
    out = list(dict.fromkeys(out))
    return ", ".join(out) + (" …" if len(holes) > 6 else "") if out else "none"


def _tdcis_card(obj: Any, badge: str = "TDCIS") -> Scene:
    """A TDCIS engine: its reference (the atom and its configuration), its holes, l_max, coupling and spin, and the
    size of its channel basis (computed when it was made)."""
    cls = type(obj).__name__
    base = getattr(obj, "base", obj)                  # a VectorTDCIS holds its TDCIS (no coupling) as its base
    ref = getattr(base, "ref", None)

    def of_base(attr: str) -> Optional[Label]:
        lab = _field(base, attr)
        if lab is None or base is obj:
            return lab
        # a value of the base that the object's own constructor does not take is fixed by the class
        import inspect
        try:
            own = set(inspect.signature(type(obj)).parameters)
        except (TypeError, ValueError):
            own = {attr}
        if attr not in own:
            lab = dataclasses.replace(lab, text=f"{lab.text} (fixed by {cls})")
        return dataclasses.replace(lab, source=f"{cls}.base.{attr}")     # an attribute the engine holds
    labels = [_marked(obj, f"reference = {_reference_text(ref)}", _reference_text(ref),
                      f"{cls}.ref" if base is obj else f"{cls}.base.ref", param="reference")
              if ref is not None else None,
              _marked(obj, f"holes = {_holes_text(obj)}", _holes_text(obj), f"{cls}.holes", param="holes",
                      is_default=False),
              _field(obj, "l_max"), of_base("coupling") if base is obj else None, _field(obj, "spin"),
              of_base("gauge"), _field(obj, "e_cut", fmt="g", none="none (every orbital)", unit=UnitSpec("a.u.")),
              computed(f"basis size = {int(obj.dim)}", int(obj.dim), f"{cls}.dim", "")]
    if ref is not None and hasattr(ref, "grid") and hasattr(ref.grid, "bounds"):
        b = np.asarray(ref.grid.bounds, float)
        labels.append(_marked(obj, f"grid = {len(b) - 1} elements to {b[-1]:g} a.u., order {int(ref.grid.order)}",
                              float(b[-1]), f"{cls}.ref.grid" if base is obj else f"{cls}.base.ref.grid",
                              param="reference"))
    notes = () if base is obj else ("no particle-hole Coulomb coupling: the vector-field TDCIS propagates its "
                                    "channels uncoupled (manybody.VectorTDCIS)",)
    return engine_card(obj, glyph="atom", badge=badge, labels=labels, notes=notes)


def _tdcasscf_card(obj: Any) -> Scene:
    """``manybody.TDCASSCF``: its space of partial waves (``PartialWaveSpace``, printed here: the reference and L)
    and its orbitals' m."""
    cls = type(obj).__name__
    space = getattr(obj, "space", None) or getattr(obj, "sp", None)
    ms = tuple(int(x) for x in getattr(obj, "m", ()))
    words = ", ".join(str(x) for x in ms)
    labels: list[Optional[Label]] = [_marked(obj, f"active orbitals = {len(ms)}, m = {words}", words, f"{cls}.m",
                                             param="m")]
    if space is not None:
        ref = getattr(space, "reference", None) or getattr(space, "ref", None)
        if ref is not None:
            labels.append(_marked(space, f"reference = {_reference_text(ref)}", _reference_text(ref),
                                  f"{cls}.sp.ref", param="reference"))
        if hasattr(space, "L"):
            labels.append(_marked(space, f"partial waves l ≤ L = {int(space.L)}", int(space.L), f"{cls}.sp.L",
                                  param="L"))
        core = tuple(getattr(space, "core", ()) or ())
        labels.append(_marked(space, f"frozen core = {list(core) if core else 'none'}", core, f"{cls}.sp.core",
                              param="core", default=()))
    return engine_card(obj, glyph="atom", badge="TD-CASSCF", labels=labels, run_time=("propagate", "ground_state"))


def _channels_card(obj: Any) -> Scene:
    """``manybody.MolecularChannels``: the molecule (its nuclei) of its single-centre Hartree-Fock reference, its
    Koopmans holes and its coupling."""
    cls = type(obj).__name__
    hf = getattr(obj, "hf", None)
    labels: list[Optional[Label]] = [_marked(obj, f"holes (m, orbital) = {_holes_text(obj, True)}",
                                             _holes_text(obj, True), f"{cls}.holes", param="holes"),
                                     _field(obj, "coupling"),
                                     _field(obj, "e_cut", fmt="g", none="none (every orbital)", unit=UnitSpec("a.u."))]
    nuc = getattr(hf, "nuclei", None) if hf is not None else None
    if nuc is not None:
        labels.append(_marked(hf, f"nuclei = {len(nuc)} (charges {', '.join(f'{float(z):g}' for _r, z in nuc)})",
                              len(nuc), f"{cls}.hf.nuclei", param="nuclei"))
    one = nuc is not None and len(nuc) == 1                # one nucleus: an atom, though a molecule's method
    return engine_card(obj, glyph="atom" if one else "molecule", badge="molecular channels", labels=labels,
                       run_time=("run", "cross_section", "polarizability"))


def _single_centre_card(obj: Any) -> Scene:
    """``manybody.SingleCentreHF``: Hartree-Fock of a molecule in a single-centre basis (``SingleCentreBasis``,
    printed here): its nuclei and its occupation."""
    cls = type(obj).__name__
    nuc = list(getattr(obj, "nuclei", []))
    occ = getattr(obj, "occupation", {})
    labels = [_marked(obj, f"nuclei = {len(nuc)} (charges {', '.join(f'{float(z):g}' for _r, z in nuc)})", len(nuc),
                      f"{cls}.nuclei", param="nuclei"),
              _marked(obj, f"occupation = {dict(occ)}", str(dict(occ)), f"{cls}.occupation", param="occupation")]
    return engine_card(obj, glyph="atom" if len(nuc) == 1 else "molecule", badge="single-centre HF", labels=labels,
                       run_time=("scf",))


def _vibronic_card(obj: Any) -> Scene:
    """``manybody.VibronicModel``: its electronic states and vibrational modes (computed counts) and their labels."""
    cls = type(obj).__name__
    from ..cards import EV
    labels = [computed(f"states = {int(obj.n_states)}", int(obj.n_states), f"{cls}.n_states", ""),
              computed(f"modes = {int(obj.n_modes)}", int(obj.n_modes), f"{cls}.n_modes", ""),
              _field(obj, "energies", label="state energies", unit=EV), _field(obj, "omega", label="ħω", unit=EV)]
    lin = np.asarray(getattr(obj, "linear", np.zeros((0, 0, 0))), float)
    if lin.ndim == 3 and lin.size:
        off = float(np.max(np.abs(lin - np.einsum("kii->ki", lin)[:, :, None] * np.eye(lin.shape[1])[None])))
        tune = float(np.max(np.abs(np.einsum("kii->ki", lin))))
        from ...utils import HARTREE_EV
        labels.append(_marked(obj, f"largest tuning κ = {tune * float(HARTREE_EV):.4g} eV, coupling λ = "
                                   f"{off * float(HARTREE_EV):.4g} eV", (tune, off), f"{cls}.linear", param="linear"))
    if getattr(obj, "labels", ()):
        labels.append(_marked(obj, "state labels = " + ", ".join(map(str, obj.labels[:6])),
                              ", ".join(map(str, obj.labels)), f"{cls}.labels", param="labels", is_default=False))
    if getattr(obj, "mode_labels", ()):
        labels.append(_marked(obj, "mode labels = " + ", ".join(map(str, obj.mode_labels[:6])),
                              ", ".join(map(str, obj.mode_labels)), f"{cls}.mode_labels", param="mode_labels",
                              is_default=False))
    return engine_card(obj, glyph="molecule", badge="vibronic model", labels=labels, run_time=("propagate",))


def _hubbard_card(obj: Any) -> Scene:
    """``theory.hubbard_hhg.HubbardHHG``: a Hubbard ring of L sites: hopping t0, on-site U, the nearest-neighbour V
    and the lattice constant (a.u.)."""
    # hopping and interaction energies and the lattice constant in atomic units, the lattice constant stored as "a"
    au = UnitSpec("a.u.")
    labels = [_field(obj, "L"), _field(obj, "t0", unit=au), _field(obj, "U", unit=au), _field(obj, "V", unit=au),
              _field_label(obj, FieldSpec("a", label="lattice_a", param="lattice_a", unit=BOHR), {}, "")
              if hasattr(obj, "a") else None]
    return engine_card(obj, glyph="lattice_chain", badge="Hubbard ring", labels=labels,
                       params={"sites": int(getattr(obj, "L", 6))},              # its own sites
                       # the chain glyph draws the ring opened
                       notes=["periodic boundary: the ring is drawn opened, its last site bonded to its first"],
                       run_time=("spectrum", "ground_state", "doublon_number"))


def _register_engine(path: str, example: str, name: str, build: Callable[[Any], Scene],
                     gives: tuple[str, ...] = ATOM_GIVES, takes: tuple[str, ...] = DRIVER,
                     placeable: bool = True) -> None:
    # an engine that runs a two-colour pulse (TwoColourPulse, BicircularPulse, TwoColourVectorPulse: both colours
    # drive it) takes field2 too
    roles = Roles(takes=takes, gives=gives, name=name) if placeable else Roles(placeable=False, name=name)
    register_adapter(path, example=example, roles=roles, family="media")(build)


_register_engine("ultrafastq.tdse3d.solver.TDSE3D", "tdse3d.TDSE3D(l_max=8, dr=0.2, r_abs=30.0, width=15.0, "
                 "n_bound=3, l_bound=2)", "TDSE atom (3D)", _tdse3d_card, takes=TWO_COLOUR)
_register_engine("ultrafastq.tdse3d.fedvr.TDSE3DFEDVR", "tdse3d.TDSE3DFEDVR(l_max=6, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0, n_bound=3, l_bound=2)", "TDSE atom (FE-DVR)", _fedvr_card, takes=TWO_COLOUR)
_register_engine("ultrafastq.tdse3d.polarized.PolarizedAtom", "tdse3d.polarized.PolarizedAtom(l_max=4, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0, n_bound=3, l_bound=2)", "atom (polarized field)",
                 lambda o: _vector_atom_card(o, "TDSE 3D (polarized)"), takes=TWO_COLOUR)
_register_engine("ultrafastq.tdse3d.nondipole3d.NondipoleAtom", "tdse3d.NondipoleAtom(l_max=4, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0, n_bound=3, l_bound=2)",
                 "atom (beyond the dipole approximation)",
                 lambda o: _vector_atom_card(o, "TDSE 3D (nondipole)", (
                     _field(o, "m_max"),
                     _marked(o, f"c = {1.0 / float(o.inv_c):.6g} a.u." if float(o.inv_c) else "c = ∞ (dipole limit)",
                             float(o.inv_c), f"{type(o).__name__}.inv_c", param="c",
                             is_default=_equal(float(o.inv_c), 1.0 / float(_default_of(type(o), "c")))
                             if _default_of(type(o), "c") not in (_MISSING, None) else None),
                     _field(o, "bound_set"))), takes=TWO_COLOUR)
_register_engine("ultrafastq.tdse3d.irecs.ECSVelocityAtom", "tdse3d.irecs.ECSVelocityAtom(basis=tdse3d.irecs.ECSRadialBasis(np.arange(0.0, 20.0 + 1e-9, 2.0), order=8, R0=20.0, theta=0.4, n_inf=20), l_max=1, n_bound=2)", "atom (ECS, velocity gauge)",
                 _ecs_card)
_register_engine("ultrafastq.manybody.tdcis.TDCIS", "manybody.TDCIS(manybody.CentralPotentialReference(tdse3d.Coulomb(1.0), tdse3d.FEDVRGrid(np.arange(0.0, 30.0 + 1e-9, 2.0), 8)), hole_states=[(1, 0, 0.5, 0.5)], spin=\"spin_orbital\", l_max=2, e_cut=30.0)", "TDCIS atom", _tdcis_card, takes=TWO_COLOUR)
_register_engine("ultrafastq.manybody.tdcis_vector.VectorTDCIS", "manybody.VectorTDCIS(manybody.CentralPotentialReference(tdse3d.Coulomb(1.0), tdse3d.FEDVRGrid(np.arange(0.0, 30.0 + 1e-9, 2.0), 8)), hole_states=[(1, 0, 0.5, 0.5)], spin=\"spin_orbital\", l_max=2, e_cut=30.0)",
                 "TDCIS atom (vector field)", lambda o: _tdcis_card(o, "TDCIS (vector field)"), takes=TWO_COLOUR)
_register_engine("ultrafastq.manybody.tdcasscf.TDCASSCF", "manybody.TDCASSCF(manybody.PartialWaveSpace(manybody.hartree_fock(\"He\", r_max=20.0), 1), (0,))", "TD-CASSCF atom",
                 _tdcasscf_card)
_register_engine("ultrafastq.manybody.molecular_channels.MolecularChannels", "he = manybody.hartree_fock(\"He\", r_max=20.0)\nbasis = manybody.SingleCentreBasis(manybody.molecular_channels.space_without_nucleus(he.grid, 2), [0], full_radial=True)\nhf = manybody.SingleCentreHF(basis, [(0.0, 2.0)], {0: 1}).scf(tol=1e-10, comm_tol=1e-8)\nmanybody.MolecularChannels(hf, [(0, 0)], e_cut=3.0)",
                 "molecule (TDCIS channels)", _channels_card)
_register_engine("ultrafastq.manybody.molecular_channels.SingleCentreHF", "he = manybody.hartree_fock(\"He\", r_max=20.0)\nbasis = manybody.SingleCentreBasis(manybody.molecular_channels.space_without_nucleus(he.grid, 2), [0], full_radial=True)\nhf = manybody.SingleCentreHF(basis, [(0.0, 2.0)], {0: 1}).scf(tol=1e-10, comm_tol=1e-8)\nhf",
                 "single-centre Hartree-Fock", _single_centre_card, placeable=False)
_register_engine("ultrafastq.manybody.vibronic.VibronicModel",
                 "manybody.VibronicModel(np.array([0.0, 0.1]), np.array([0.01]), "
                 "np.array([[[-0.02, 0.005], [0.005, 0.02]]]))",
                 "vibronic model", _vibronic_card, placeable=False)
_register_engine("ultrafastq.theory.hubbard_hhg.HubbardHHG", "theory.hubbard_hhg.HubbardHHG()", "Hubbard ring",
                 _hubbard_card, gives=TARGET_GIVES)
