# SPDX-License-Identifier: MIT
"""What the library does not model: twenty optical and electronic elements.

These elements carry no physics in the library. A setup draws them in grey with a small "not modelled" mark (°), and any
parameter they are given prints with that mark, so a figure never suggests that a focal length or a filter's
transmission enters a computation. Each draws a glyph:

``focus(f_mm)`` (a lens), ``lens(f_mm)``, ``flat_mirror()``, ``curved_mirror(f_mm)``, ``beam_splitter(ratio)``,
``dichroic_mirror(reflects=…)``, ``filter(material, blocks=…)``, ``delay_stage(tau, label)``, ``iris()``,
``half_wave_plate(angle)``, ``quarter_wave_plate(angle)``, ``polarizer(angle)``, ``grating()``, ``prism()``,
``fibre()``, ``cavity(*inner, label)`` (mirrors around the elements it holds), ``slm(label)``, ``photodiode(label)``,
``beam_dump()``, and ``element(label, glyph=…, takes=…, gives=…, outputs=…)`` for anything else.

``filter`` and ``dichroic_mirror`` change the beam roles of a setup: a filter passes what it does not block, a
dichroic reflects some roles and transmits the rest. This is drawing logic: the library computes no transmission.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .adapters import PHOTONS, Roles, register_adapter
from .cards import card_scene
from .scene import CARRIES, Label, Scene

__all__ = ["OpticsElement", "focus", "lens", "flat_mirror", "curved_mirror", "beam_splitter", "dichroic_mirror",
           "filter", "delay_stage", "iris", "half_wave_plate", "quarter_wave_plate", "polarizer", "grating", "prism",
           "fibre", "cavity", "slm", "photodiode", "beam_dump", "element", "NOT_MODELLED", "MARK"]

#: the mark of what the library does not model, and its legend
MARK = "°"
NOT_MODELLED = "° not modelled: drawn for orientation; no computation of the library uses it"


def _marked(name: str) -> str:
    """A name with the not-modelled mark before it (``° mirror``), as the legend writes it (``° not modelled``): after a
    name that ends in a value or a symbol the mark read as degrees, so it never follows one."""
    return f"{MARK} {name}"

ANY = ("any",)
SAME = ("same",)


@dataclass(frozen=True)
class OpticsElement:
    """An element the library does not model: its kind (the constructor's name), the name it prints, its glyph (or
    ``None``: a labelled box), its parameters as given (``(name printed, value, unit, argument)``, the value ``None``
    when not given), its beam roles and outputs, the roles a filter blocks or a dichroic reflects, the elements a
    cavity holds, and the glyph's drawn parameters."""

    kind: str
    label: str
    glyph: Optional[str]
    params: tuple[tuple[str, Any, str, str], ...] = ()
    takes: tuple[str, ...] = ANY
    gives: tuple[str, ...] = SAME
    outputs: int = 1
    blocks: tuple[str, ...] = ()
    reflects: tuple[str, ...] = ()
    inner: tuple[Any, ...] = field(default=(), compare=False)
    drawn: tuple[tuple[str, Any], ...] = ()

    @property
    def roles(self) -> Roles:
        return Roles(takes=self.takes, gives=self.gives, outputs=self.outputs, name=self.label)

    def labels(self) -> list[Label]:
        """The element's given parameters (a parameter not given is not printed). The not-modelled mark stands on the
        element's name alone."""
        out = []
        for name, value, unit, arg in self.params:
            if value is None:
                continue
            text = f"{value:g}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)
            out.append(Label(text=f"{name} = {text}{(' ' + unit) if unit else ''}", value=value
                             if isinstance(value, (int, float, str)) else str(value), unit=unit or None,
                             source=f"optics.{self.kind}.{arg}", provenance="set", anchor="", role="param"))
        return out


def _roles_tuple(roles: Sequence[str], what: str, extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    if isinstance(roles, str):
        raise ValueError(f"{what}: a tuple of roles, such as ({roles!r},), not the string {roles!r}")
    out = tuple(roles)
    bad = [r for r in out if r not in CARRIES and r not in extra]
    if bad:
        more = f", or {' or '.join(repr(x) for x in extra)}" if extra else ""
        raise ValueError(f"{what}: unknown beam roles {bad}; the roles are {', '.join(CARRIES)}{more}")
    return out


def focus(f_mm: Optional[float] = None) -> OpticsElement:
    """A focusing element, drawn as a lens; ``f_mm`` its focal length (not modelled)."""
    return OpticsElement("focus", "focus", "lens", (("f", f_mm, "mm", "f_mm"),))


def lens(f_mm: Optional[float] = None) -> OpticsElement:
    """A lens; ``f_mm`` its focal length (not modelled)."""
    return OpticsElement("lens", "lens", "lens", (("f", f_mm, "mm", "f_mm"),))


def flat_mirror() -> OpticsElement:
    """A flat mirror, drawn in the beam path (a fold)."""
    return OpticsElement("flat_mirror", "mirror", "flat_mirror")


def curved_mirror(f_mm: Optional[float] = None) -> OpticsElement:
    """A focusing mirror; ``f_mm`` its focal length (not modelled)."""
    return OpticsElement("curved_mirror", "curved mirror", "curved_mirror", (("f", f_mm, "mm", "f_mm"),))


def beam_splitter(ratio: float = 0.5) -> OpticsElement:
    """A beam splitter: the transmitted beam leaves ``out_t``, the reflected ``out_r``; ``ratio`` its reflectance
    (drawn, not modelled). Followed by two arms, each arm leaves one output; followed by one path, the beam goes on
    transmitted and the reflected output ends in a beam dump."""
    given = None if ratio == 0.5 else ratio
    return OpticsElement("beam_splitter", "beam splitter", "beam_splitter", (("R", given, "", "ratio"),), outputs=2,
                         drawn=(("ratio", float(ratio)),))


def dichroic_mirror(reflects: Sequence[str] = ("harmonic",)) -> OpticsElement:
    """A dichroic mirror: the roles it ``reflects`` leave ``out_r``, the rest ``out_t`` (drawing logic: the library
    computes no reflectance)."""
    r = _roles_tuple(reflects, "dichroic_mirror(reflects=…)")
    return OpticsElement("dichroic_mirror", "dichroic", "dichroic_mirror", (("reflects", ", ".join(r), "", "reflects"),),
                         outputs=2, reflects=r)


def filter(material: str, blocks: Sequence[str] = ("driver",)) -> OpticsElement:  # noqa: A001 - the optics name
    """A filter of ``material`` that blocks the beam roles ``blocks`` and passes the rest (drawing logic: the
    library computes no transmission here; ``povm.SpectrometerResponse`` models a filter's transmission)."""
    b = _roles_tuple(blocks, "filter(blocks=…)")
    return OpticsElement("filter", f"{material} filter", "filter", (("blocks", ", ".join(b), "", "blocks"),), blocks=b)


def delay_stage(tau: Optional[float] = None, label: Optional[str] = None) -> OpticsElement:
    """A delay line; ``tau`` its delay and ``label`` its printed name (``"τ"``)."""
    name = f"delay {label}" if label else "delay"
    return OpticsElement("delay_stage", name, "delay_stage", (("τ", tau, "", "tau"),))


def iris() -> OpticsElement:
    """An iris (aperture)."""
    return OpticsElement("iris", "iris", "iris")


def half_wave_plate(angle: Optional[float] = None) -> OpticsElement:
    """A half-wave plate; ``angle`` its axis in degrees (drawn, not modelled; printed in "deg", since the mark of what
    is not modelled is a degree sign)."""
    return OpticsElement("half_wave_plate", "λ/2 plate", "half_wave_plate", (("θ", angle, "deg", "angle"),),
                         drawn=(("axis_angle", float(angle)),) if angle is not None else ())


def quarter_wave_plate(angle: Optional[float] = None) -> OpticsElement:
    """A quarter-wave plate; ``angle`` its axis in degrees (drawn, not modelled)."""
    return OpticsElement("quarter_wave_plate", "λ/4 plate", "quarter_wave_plate", (("θ", angle, "deg", "angle"),),
                         drawn=(("axis_angle", float(angle)),) if angle is not None else ())


def polarizer(angle: Optional[float] = None) -> OpticsElement:
    """A polarizer; ``angle`` its axis in degrees (drawn, not modelled)."""
    return OpticsElement("polarizer", "polarizer", "polarizer", (("θ", angle, "deg", "angle"),),
                         drawn=(("axis_angle", float(angle)),) if angle is not None else ())


def grating() -> OpticsElement:
    """A diffraction grating."""
    return OpticsElement("grating", "grating", "grating")


def prism() -> OpticsElement:
    """A prism."""
    return OpticsElement("prism", "prism", "prism")


def fibre() -> OpticsElement:
    """An optical fibre (its propagation is not modelled here; ``channels`` models fibre noise)."""
    return OpticsElement("fibre", "fibre", "fibre")


def cavity(*inner: Any, label: Optional[str] = None) -> OpticsElement:
    """A cavity: two mirrors drawn around the elements it holds (``inner``, drawn inside its frame), labelled
    ``label`` (``"cavity mode ω_c, coupling g"``). The roles pass through its inner elements."""
    if not inner:
        raise ValueError("cavity() holds at least one element: cavity(element, …)")
    return OpticsElement("cavity", label or "cavity", None, inner=tuple(inner))


def slm(label: Optional[str] = None) -> OpticsElement:
    """A spatial light modulator (or a mask); ``label`` its printed name (``"object T(x)"``)."""
    return OpticsElement("slm", label or "SLM", "slm")


def photodiode(label: Optional[str] = None) -> OpticsElement:
    """A photodiode (a bucket detector): it detects light and gives a signal, but its response is not modelled
    here (``measure`` models detectors)."""
    return OpticsElement("photodiode", label or "photodiode", "photodiode", takes=PHOTONS, gives=("signal",))


def beam_dump() -> OpticsElement:
    """A beam dump: the beam ends there."""
    return OpticsElement("beam_dump", "beam dump", "beam_dump", gives=())


def element(label: str, *, glyph: Optional[str] = None, takes: Sequence[str] = (), gives: Sequence[str] = (),
            outputs: int = 1) -> OpticsElement:
    """Anything else: a labelled source, target or electronics unit, drawn with any ``glyph`` of the library (or, with
    ``glyph=None``, a labelled box), taking and giving the roles named (``takes`` may say ``"photons"``, any light,
    or ``"any"``; ``gives`` may say ``"same"``, what it receives). An element that takes ``"signal"`` is a signal
    element (coincidence electronics): it attaches to the detectors before it with signal lines."""
    if outputs not in (1, 2):
        raise ValueError(f"element({label!r}): one or two outputs, not {outputs}")
    if glyph is not None:
        from .glyphs import glyph_info
        glyph_info(glyph)
    t = _roles_tuple(takes, f"element({label!r}, takes=…)", extra=("photons", "any"))
    g = _roles_tuple(gives, f"element({label!r}, gives=…)", extra=("same",))
    if "same" in g and not t:
        raise ValueError(f"element({label!r}) gives 'same' (what it receives), so it takes something: takes=('any',)")
    if not t and not g:
        raise ValueError(f"element({label!r}) takes and gives nothing: name what it gives (gives=('quantum',)) or "
                         f"takes (takes=('signal',))")
    return OpticsElement("element", label, glyph, takes=t, gives=g, outputs=outputs)


# ---------------------------------------------------------------------------------------------------------------------
# the card of an optics element
# ---------------------------------------------------------------------------------------------------------------------

def optics_card(el: OpticsElement) -> Scene:
    """An optics element alone: its glyph in grey, its name with the not-modelled mark, its parameters, and the
    legend."""
    import dataclasses
    # a cavity drawn alone: the cavity glyph, and what it holds named
    glyph = el.glyph or ("cavity" if el.kind == "cavity" else "unit" if "signal" in el.takes else "box")
    held = [str(getattr(x, "label", None) or type(x).__name__) for x in el.inner]
    scene = card_scene(el, glyph=glyph, fields=(), labels=el.labels(), title=f"viz.optics.{el.kind}: {_marked(el.label)}",
                 notes=[NOT_MODELLED] + ([f"blocks {', '.join(el.blocks)}; passes the rest"] if el.blocks else [])
                 + ([f"reflects {', '.join(el.reflects)}; transmits the rest"] if el.reflects else [])
                 + ([f"holds {', '.join(held)} (a setup draws the cavity's mirrors around it)"] if held else []),
                 params=dict(el.drawn),
                 description=f"The not-modelled element {el.label} ({el.kind}), drawn grey: "
                             + ("; ".join(lab.text for lab in el.labels()) or "no parameters")
                             + (f"; it holds {', '.join(held)}" if held else "") + ".")
    main = dataclasses.replace(scene.elements[0], look="not_modelled")
    return dataclasses.replace(scene, elements=(main,) + scene.elements[1:])


register_adapter("ultrafastq.viz.optics.OpticsElement", example="viz.optics.focus(f_mm=500)",
                 roles=lambda el: el.roles, family="optics")(lambda el, **opts: optics_card(el))
