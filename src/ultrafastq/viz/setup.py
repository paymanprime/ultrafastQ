# SPDX-License-Identifier: MIT
"""The setup composer: beam paths, arms, merges, signal lines and beam roles.

A setup is a drawing. It composes objects the user holds, checks that its beams make sense, and runs nothing: what
the library computes together is what the user runs (``run_experiment`` with a driver and a medium, a scenario, a
function). A beam in a setup means that light, electrons or a signal passes in the drawing, not that one computation
feeds the next; :func:`setup_of` draws exactly the objects a run used.

How the parts are read:

1. **Parts in order** form the beam path, left to right.
2. **Arms.** A list placed after an element with two outputs (a beam splitter, a dichroic mirror, a pair source, a
   gas jet with its light and its photoelectrons) holds the arms that leave those outputs, at most two: the first
   leaves ``out_t``, the second ``out_r``.
3. **Rejoining.** Arms rejoin at the element that follows them: a beam splitter, a two-input detector (a homodyne)
   or any element with two inputs (an amplifier) takes them at its two inputs, any other element from the left and
   below, so that two arms may end on one detector. At the end of a setup each arm ends in its own last element, or,
   when the arm has a name, as an open beam labelled with it. An arm without elements is a plain beam
   (``viz.arm()``), and an arm may hold a splitter with arms of its own (nested one level).
4. **Merges.** A tuple of inputs (elements or arms) merges at the next element: at a splitter into its two input
   ports, at a two-input detector (a homodyne) into its two inputs, at any other element from the left and below.
5. **Signal elements** (those that take ``signal``: coincidence counting, detector dynamics,
   ``optics.element(takes=("signal",))``) placed after a detector, or after a final list of detectors, attach with
   thin dashed signal lines, routed below the beam path.
6. **One path after a splitter** continues on ``out_t``; ``out_r`` ends in a small beam dump.
7. **Starting a path.** An element that takes a role may start a path; its input is then not drawn. A source (an
   element that takes nothing) placed after another element adds its light to the beam it receives, so a source may
   repeat along a path (emitters slab by slab); an element that gives what it receives and roles of its own may start
   a path with its own.

The roles (``driver``, ``field2``, ``harmonic``, ``electron``, ``quantum``, ``signal``) propagate along the path from
what each element takes and gives; a beam that carries several roles is drawn as parallel lines. :class:`SetupError`
names the elements and roles of a configuration that makes no sense: a detector that receives nothing it can detect,
a card-only object in a beam path, an arm list after an element with one output, more than two arms, a tuple of
inputs at the end, a signal element after no detector. A main path longer than eight elements wraps onto a second
row with a U-turn of two fold mirrors, which belong to the drawing only.
"""

from __future__ import annotations

import dataclasses
import re
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from .adapters import PHOTONS, NotDrawable, Roles, main_card, register_adapter, roles_of, scene_of
from .optics import NOT_MODELLED, OpticsElement, _marked
from .scene import CARRIES, Beam, Element, Group, Label, Port, Scene

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["Setup", "Arm", "setup", "arm", "SetupError", "WRAP_AFTER", "setup_scene", "setup_of", "run_labels",
           "RUN_SOURCE", "RUN_NOTE"]

#: a main path longer than this wraps onto a second row
WRAP_AFTER = 8
#: the set fields an element shows in a setup, at most
BRIEF_FIELDS = 5
#: the size of the beam dump that ends the unused output of a splitter (a small block)
DUMP_SIZE = 0.5


class SetupError(ValueError):
    """A setup that cannot exist: the message names the elements and the roles involved."""


@dataclass(frozen=True)
class Arm:
    """An arm of a setup: the parts on it, and an optional name (an arm that ends open is labelled with it)."""

    parts: tuple[Any, ...]
    name: Optional[str] = None


def arm(*parts: Any, name: Optional[str] = None) -> Arm:
    """An arm: ``viz.arm(viz.optics.delay_stage(label="τ"))``; an arm with a name and no element is an open beam
    labelled with the name, and an arm with neither is a plain beam to the element that follows (two arms that
    rejoin, one of them without elements)."""
    return Arm(tuple(parts), name)


@dataclass(frozen=True, eq=False)
class _RunPart:
    """A part of a setup drawn from a result, with the run's own labels (its intensity and wavelength)."""

    obj: Any
    labels: tuple[Label, ...]


@dataclass(frozen=True)
class _Unbuilt:
    """An element of a result that could not be rebuilt: its class, why, and the place it held."""

    cls: str
    reason: str
    slot: str


@dataclass(frozen=True, eq=False)
class Setup:
    """A setup: its parts and title. :meth:`scene` lays it out; :meth:`draw` draws it (``viz.draw(setup)`` gives the
    same figure); :meth:`validate` raises :class:`SetupError`; :meth:`roles` gives the roles each element
    receives."""

    parts: tuple[Any, ...]
    title: Optional[str] = None
    caption: Optional[str] = None

    def scene(self) -> Scene:
        """The setup's scene: its elements, its beams with their roles, laid out."""
        return setup_scene(self)

    def draw(self, ax: Optional["Axes"] = None, *, theme: Optional[str] = None) -> "Axes":
        """Draw the setup (as ``viz.draw(setup)``)."""
        from .adapters import draw
        return draw(self, ax, theme=theme)

    def validate(self) -> None:
        """Build the setup's graph and check its roles; raise :class:`SetupError` if it cannot exist."""
        _Builder(self).build()

    def roles(self) -> Mapping[str, tuple[str, ...]]:
        """The roles each element receives: ``{element id: roles}`` (an element that starts a path receives
        none)."""
        b = _Builder(self).build()
        return {nid: tuple(r for r in CARRIES if r in b.received.get(nid, set())) for nid in b.nodes}


def setup(*parts: Any, title: Optional[str] = None, caption: Optional[str] = None,
          run: Optional[Mapping[str, Any]] = None) -> Setup:
    """A setup of ``parts`` (drawable objects, ``viz.sources``, ``viz.modelled`` and ``viz.optics`` elements, arms,
    lists of up to two arms after a two-output element, tuples of inputs that merge), checked at once. ``caption`` is
    a line under the drawing (the named schematics name there the functions that compute the technique).

    ``run`` holds the values that a function or a run-time method takes, which the objects drawn do not hold:
    ``run=dict(mean_E0=E0, omega=omega, n_cycles=8)``. They print on the first driver, marked ``set``, their source
    ``run.<name>`` (the notebook's arguments, as the drawing's legend says): ``mean_E0`` (or ``E0``) as an intensity,
    ``omega`` as a wavelength, ``n_cycles`` as cycles, the labels :func:`setup_of` prints from an inputs record; any
    other value as it is."""
    if not parts:
        raise SetupError("a setup has at least one part")
    if run:
        parts = _with_run(tuple(parts), run)
        caption = RUN_NOTE + (f"; {caption}" if caption else "")
    s = Setup(tuple(parts), title, caption)
    s.validate()
    return s


#: the source of the values a setup's ``run=`` prints (``run.mean_E0``), and the legend's line about them
RUN_SOURCE = "run"
RUN_NOTE = "run values: the notebook's arguments, which the functions it calls take"


def a0_labels(a0: float, omega: Any, source: str) -> list[Label]:
    """The labels of a plasma mirror's field: the relativistic amplitude a₀ the run passes (``source``), and the
    intensity it stands for at the run's frequency (linear polarization), when ``omega`` (a.u.) is given."""
    from ..media.plasma import FINE_STRUCTURE
    from ..utils import E0_au_to_intensity_wcm2
    out = [Label(text=f"a₀ = {a0:.4g} (mean_E0 × a0_per_field)" if source.startswith("run_experiment.") else
                 f"a₀ = {a0:.4g}", value=a0, unit=None, source=source, provenance="set", anchor="", role="param")]
    if omega is not None and float(omega) > 0:
        i_a0 = float(E0_au_to_intensity_wcm2(a0 * float(omega) / FINE_STRUCTURE))
        out.append(Label(text=f"its intensity = {i_a0:.3g} W/cm² (a₀ ω c, linear)", value=i_a0, unit="W/cm²",
                         source="utils.E0_au_to_intensity_wcm2", provenance="computed", anchor="", role="param"))
    return out


def run_labels(run: Mapping[str, Any], *, a0_per_field: Optional[float] = None) -> list[Label]:
    """The labels of a setup's ``run=`` values (each ``set``, its source :data:`RUN_SOURCE`). With a plasma mirror in
    the setup (``a0_per_field``) the field is its relativistic amplitude a₀, printed with the
    intensity it stands for (an E0 of 3 read as atomic units printed 3.2e17 W/cm², not a₀ = 3 at 1.9e19)."""
    from ..utils import E0_au_to_intensity_wcm2, omega_au_to_wavelength_nm
    out: list[Label] = []
    for key, v in run.items():
        src = f"{RUN_SOURCE}.{key}"
        if key in ("mean_E0", "E0", "mean_E0_au", "E0_au") and v is not None and a0_per_field is not None:
            out += a0_labels(float(a0_per_field) * float(v), run.get("omega", run.get("omega_au")), src)
        elif key in ("mean_E0", "E0", "mean_E0_au", "E0_au") and v is not None:
            i_wcm2 = float(E0_au_to_intensity_wcm2(float(v)))
            word = "mean intensity" if key.startswith("mean") else "intensity"
            out.append(Label(text=f"{word} = {i_wcm2:.3g} W/cm²", value=i_wcm2, unit="W/cm²", source=src,
                             provenance="set", anchor="", role="param"))
        elif key in ("omega", "omega_au") and v is not None and float(v) > 0:
            lam = float(omega_au_to_wavelength_nm(float(v)))
            out.append(Label(text=f"λ = {lam:.4g} nm", value=lam, unit="nm", source=src, provenance="set",
                             anchor="", role="param"))
        elif key in ("intensity_wcm2", "mean_intensity_wcm2") and v is not None:
            word = "mean intensity" if key.startswith("mean") else "intensity"
            out.append(Label(text=f"{word} = {float(v):.3g} W/cm²", value=float(v), unit="W/cm²", source=src,
                             provenance="set", anchor="", role="param"))
        elif key == "wavelength_nm" and v is not None:
            out.append(Label(text=f"λ = {float(v):.4g} nm", value=float(v), unit="nm", source=src, provenance="set",
                             anchor="", role="param"))
        elif key == "n_cycles" and v is not None:
            out.append(Label(text=f"cycles = {float(v):g}", value=float(v), unit=None, source=src, provenance="set",
                             anchor="", role="param"))
        else:
            text = f"{float(v):.4g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
            out.append(Label(text=f"{key} = {text}", value=v if isinstance(v, (int, float, str)) else str(v),
                             unit=None, source=src, provenance="set", anchor="", role="param"))
    return out


def _with_run(parts: tuple[Any, ...], run: Mapping[str, Any]) -> tuple[Any, ...]:
    """The parts with the run's labels on the first driver (the first part that gives a driver beam, or the first
    driver among parallel sources; the first part when none does)."""
    mirror = next((p for p in parts if type(p).__name__ == "PlasmaMirror" and hasattr(p, "a0_per_field")), None)
    labels = tuple(run_labels(run, a0_per_field=None if mirror is None else float(mirror.a0_per_field)))

    def gives_driver(part: Any) -> bool:
        if isinstance(part, (list, tuple, Arm, OpticsElement)):
            return False
        try:
            return any(g in ("driver", "field2") for g in roles_of(part).gives)
        except Exception:                    # noqa: BLE001 - not an element: not the driver
            return False
    for i, part in enumerate(parts):
        if gives_driver(part):
            return parts[:i] + (_RunPart(part, labels),) + parts[i + 1:]
        if type(part) is tuple:
            # a driver among parallel sources
            j = next((j for j, p in enumerate(part) if gives_driver(p)), None)
            if j is not None:
                return parts[:i] + (part[:j] + (_RunPart(part[j], labels),) + part[j + 1:],) + parts[i + 1:]
    k = next((i for i, part in enumerate(parts) if not isinstance(part, (list, tuple, Arm))), None)
    if k is None:
        raise SetupError("run= prints on the setup's driver; this setup has no element")
    return parts[:k] + (_RunPart(parts[k], labels),) + parts[k + 1:]


# ---------------------------------------------------------------------------------------------------------------------
# the graph
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class _Node:
    id: str
    glyph: str
    name: str
    labels: list[Label]
    takes: tuple[str, ...]
    gives: tuple[str, ...]
    outputs: int = 1
    look: str = "normal"
    params: dict[str, Any] = field(default_factory=dict)
    ports: dict[str, Port] = field(default_factory=dict)
    blocks: tuple[str, ...] = ()
    reflects: tuple[str, ...] = ()
    size: float = 1.0
    splitter: bool = False                  # an optic that splits light: one path after it ends out_r in a dump
    split: Optional[tuple[tuple[str, ...], tuple[str, ...]]] = None   # the roles of each of two outputs
    angle: float = 0.0
    mirror: bool = False
    state: bool = False                     # a quantum state as a source: it starts a path

    @property
    def signal(self) -> bool:
        return "signal" in self.takes

    @property
    def detector(self) -> bool:
        return "signal" in self.gives and not self.signal


@dataclass
class _Edge:
    src: str
    src_port: str
    dst: str
    dst_port: str
    signal: bool = False
    roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Tail:
    node: str
    port: str


def _expand(takes: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for t in takes:
        if t == "photons":
            out |= set(PHOTONS)
        elif t == "any":
            out |= set(CARRIES) - {"signal"}
        else:
            out.add(t)
    return out


def _slug(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()
    return s or "element"


def _glyph_box(glyph: str) -> tuple[float, float]:
    from .glyphs import glyph_info
    return glyph_info(glyph).box


def _glyph_ports(glyph: str) -> Mapping[str, Port]:
    from .glyphs import glyph_info
    return glyph_info(glyph).ports


class _Builder:
    """Reads the parts of a setup into nodes and edges, propagates the roles and checks them."""

    def __init__(self, s: Setup) -> None:
        self.setup = s
        self.nodes: dict[str, _Node] = {}
        self.edges: list[_Edge] = []
        self.groups: list[Group] = []
        self.main: list[str] = []
        self.received: dict[str, set[str]] = {}
        self.warnings: list[str] = []
        self._in_run = False                         # building the element that run= values label

    # -- nodes ----------------------------------------------------------------------------------------------------

    def _new_id(self, name: str) -> str:
        base = _slug(name)
        k, i = base, 2
        while k in self.nodes:
            k, i = f"{base}_{i}", i + 1
        return k

    def _add(self, node: _Node) -> _Node:
        self.nodes[node.id] = node
        return node

    def make(self, part: Any) -> list[_Node]:
        """The nodes of one part: one, or several for a cavity (its mirrors around what it holds) and a composite
        medium (its members)."""
        if isinstance(part, (Setup, Scene)):
            raise SetupError(f"a {type(part).__name__} is not a part of a setup: give its elements")
        if isinstance(part, _RunPart):
            self._in_run = True                     # the run's values name the driver: no field of its own is added
            try:
                nodes = self.make(part.obj)
            finally:
                self._in_run = False
            nodes[0].labels += [dataclasses.replace(lab, anchor=nodes[0].id) for lab in part.labels]
            return nodes
        if isinstance(part, _Unbuilt):
            return [self._unbuilt(part)]
        if isinstance(part, OpticsElement):
            if part.kind == "cavity":
                return self._cavity(part)
            return [self._optics(part)]
        if type(part).__name__ == "CompositeMedium" and type(part).__module__.startswith("ultrafastq.solids"):
            return self._composite(part)
        from .sources import StateSource, is_state, state
        if is_state(part):                          # a state object starts a path as the source of its light
            part = state(part)
        node = self._library(part)
        node.state = isinstance(part, StateSource)
        return [node]

    def _optics(self, el: OpticsElement) -> _Node:
        glyph = el.glyph or ("unit" if "signal" in el.takes else "box")
        nid = self._new_id(el.label)
        labels = [Label(text=_marked(el.label), value=None, unit=None, source=f"optics.{el.kind}",
                        provenance="stated", anchor=nid, role="name")]
        labels += [dataclasses.replace(lab, anchor=nid) for lab in el.labels()]
        return self._add(_Node(nid, glyph, el.label, labels, el.takes, el.gives, el.outputs, look="not_modelled",
                               params=dict(el.drawn), blocks=el.blocks, reflects=el.reflects,
                               splitter=el.kind in ("beam_splitter", "dichroic_mirror")))

    def _library(self, obj: Any) -> _Node:
        try:
            roles = roles_of(obj)
        except NotDrawable as exc:
            raise SetupError(f"{type(obj).__name__} cannot be placed in a setup: {exc}") from None
        name = roles.name or type(obj).__name__
        if not roles.placeable:
            raise SetupError(f"{type(obj).__name__} is {_article(name)} {name}, not an element of a beam path; draw "
                             f"it as a card (viz.draw)")
        card = main_card(scene_of(obj))
        main = card.elements[0]
        # a name the user gave (CoherentDriver(name="local oscillator")) is the element's name, its kind after it
        given = next((lab for lab in main.labels if lab.role == "param" and lab.provenance == "set"
                      and str(lab.source or "").endswith(".name") and isinstance(lab.value, str) and lab.value), None)
        shown = name
        if given is not None and str(given.value).strip().lower() != name.strip().lower():
            shown = f"{given.value} ({name})"
        nid = self._new_id(str(given.value) if given is not None else name)
        labels = [Label(text=shown, value=None, unit=None, source=type(obj).__name__, provenance="stated",
                        anchor=nid, role="name")]
        labels += [dataclasses.replace(lab, anchor=nid, note=None)
                   for lab in _brief(obj, main.labels, has_run=self._in_run)
                   if not str(lab.source or "").endswith(".name") and not _in_name(lab, shown)]
        node = _Node(nid, main.glyph, name, labels, roles.takes, roles.gives, roles.outputs,
                     params=dict(main.params), split=roles.split)
        if getattr(roles, "reflects", False) and roles.outputs == 1:
            # in reflection: the output leaves the face the input arrives at, turning up from it
            w, h = _glyph_box(main.glyph)
            node.ports["out"] = Port("out", (-w / 2, 0.0), 90.0)
        from .modelled import ModelledElement
        if isinstance(obj, ModelledElement) and obj.glyph == "molecule" and dict(obj.values).get("alignment") == "parallel":
            # the molecular axis along the field, which is transverse to the beam, as a scenario's aligned molecule is
            # drawn (viz.scenario): the glyph turned by 90°, its box with it, and its ports moved so that the beam
            # still runs through; a second and a third input arrive from below and from above
            node.angle = 90.0
            node.ports.update({"in": Port("in", (0.0, 0.5), -90.0), "out": Port("out", (0.0, -0.5), -90.0),
                               "in_b": Port("in_b", (-0.5, 0.0), 0.0), "in_a": Port("in_a", (0.5, 0.0), 180.0)})
        return self._add(node)

    def _unbuilt(self, part: _Unbuilt) -> _Node:
        from .adapters.generic import DRIVER_ROLES, MEDIUM_ROLES
        roles = DRIVER_ROLES if part.slot == "driver" else MEDIUM_ROLES
        nid = self._new_id(part.cls)
        labels = [Label(text=part.cls, value=None, unit=None, source=part.cls, provenance="stated", anchor=nid,
                        role="name"),
                  Label(text=f"not rebuilt: {part.reason}", value=None, unit=None, source="viz.setup_of",
                        provenance="stated", anchor=nid, role="note")]
        return self._add(_Node(nid, "placeholder", part.cls, labels, roles.takes, roles.gives, roles.outputs,
                               look="placeholder"))

    def _cavity(self, el: OpticsElement) -> list[_Node]:
        nodes: list[_Node] = []
        # each mirror concave toward the cavity (the glyph faces the beam that comes from its left): the left one
        # turned round
        left = self._add(_Node(self._new_id("cavity mirror"), "curved_mirror", "cavity mirror", [], ("any",),
                               ("same",), look="not_modelled", angle=180.0, mirror=True,
                               ports={"in": Port("in", (0.09, 0.0), 180.0),          # turned round, its beam
                                      "out": Port("out", (-0.09, 0.0), 180.0)}))    # going on right
        nodes.append(left)
        for part in el.inner:
            nodes += self.make(part)
        right = self._add(_Node(self._new_id("cavity mirror"), "curved_mirror", "cavity mirror", [], ("any",),
                                ("same",), look="not_modelled"))
        nodes.append(right)
        gid = f"group_{len(self.groups) + 1}"
        label = Label(text=_marked(el.label), value=None, unit=None, source="optics.cavity", provenance="stated",
                      anchor=left.id, role="name")
        self.groups.append(Group(gid, tuple(n.id for n in nodes), "cavity", label))
        return nodes

    def _composite(self, obj: Any) -> list[_Node]:
        members = list(getattr(obj, "media", []))
        if not members:
            return [self._library(obj)]
        nodes = [n for m in members for n in self.make(m)]
        gid = f"group_{len(self.groups) + 1}"
        label = Label(text=f"{type(obj).__name__}: one film", value=None, unit=None, source=type(obj).__name__,
                      provenance="stated", anchor=nodes[0].id, role="name")
        self.groups.append(Group(gid, tuple(n.id for n in nodes), "container", label))
        return nodes

    def _end(self, name: str) -> _Node:
        nid = self._new_id(f"{name} end")
        labels = [Label(text=name, value=None, unit=None, source="viz.arm", provenance="stated", anchor=nid,
                        role="name")]
        return self._add(_Node(nid, "end", name, labels, ("any",), (), look="normal"))

    def _dump(self) -> _Node:
        return self._add(_Node(self._new_id("beam dump"), "beam_dump", "beam dump", [], ("any",), (),
                               look="not_modelled", size=DUMP_SIZE))

    # -- ports ----------------------------------------------------------------------------------------------------

    def _ports(self, node: _Node) -> dict[str, Port]:
        return {**_glyph_ports(node.glyph), **node.ports}

    def _out(self, node: _Node, second: bool = False) -> str:
        ports = self._ports(node)
        w, h = _glyph_box(node.glyph)
        if node.outputs == 2:
            if "out_t" not in ports:                       # a pair source with a one-output glyph: add both
                node.ports["out_t"] = Port("out_t", (w / 2, 0.0), 0.0)
                node.ports["out_r"] = Port("out_r", (0.0, h / 2), 90.0)
            return "out_r" if second else "out_t"
        if "out" not in ports:                              # a particle glyph, a signal unit
            node.ports["out"] = Port("out", (w / 2, 0.0), 0.0)
        return "out"

    def _in(self, node: _Node, k: int, n: int) -> str:
        """The input port of the k-th of n inputs."""
        ports = self._ports(node)
        w, h = _glyph_box(node.glyph)
        if "in" not in ports:
            node.ports["in"] = Port("in", (-w / 2, 0.0), 0.0)
        if k == 0:
            return "in"
        if k == 1 and "in_r" in ports:
            return "in_r"
        if k == 1:
            if "in_b" not in ports:
                node.ports["in_b"] = Port("in_b", (0.0, -h / 2), 90.0)
            return "in_b"
        if k == 2:
            if "in_a" not in ports:
                node.ports["in_a"] = Port("in_a", (0.0, h / 2), -90.0)
            return "in_a"
        raise SetupError(f"{node.name} takes at most {3 if 'in_r' not in ports else 2} inputs, not {n}")

    def _sig(self, node: _Node) -> str:
        """The port a signal line leaves: a detector's bottom, a signal unit's right side."""
        if node.signal:
            return self._out(node)
        w, h = _glyph_box(node.glyph)
        node.ports["sig"] = Port("sig", (0.0, -h / 2), -90.0)
        return "sig"

    # -- reading the parts ----------------------------------------------------------------------------------------

    def _connect(self, tails: list[_Tail], node: _Node) -> None:
        if node.signal:
            if not tails:
                raise SetupError(f"{node.name} is a signal element: it follows a detector, and follows nothing here")
            for t in tails:
                src = self.nodes[t.node]
                if not (src.detector or src.signal):
                    raise SetupError(f"{node.name} is a signal element: it follows a detector, not {src.name}")
                self.edges.append(_Edge(src.id, self._sig(src), node.id, "in", signal=True))
            return
        if node.state and tails:
            prev = ", ".join(dict.fromkeys(self.nodes[t.node].name for t in tails))
            raise SetupError(f"{node.name} is a state, the source of quantum light: it starts a path (rule 7), and "
                             f"follows nothing (here {prev}); merge it into an element with a tuple of inputs")
        for t in tails:
            src = self.nodes[t.node]
            if src.detector:
                raise SetupError(f"{node.name} receives only signal from {src.name}; it "
                                 f"{_verb(node)}")
        for k, t in enumerate(tails):
            self.edges.append(_Edge(t.node, t.port, node.id, self._in(node, k, len(tails))))

    def chain(self, parts: Sequence[Any], tails: list[_Tail], *, main: bool) -> list[_Tail]:
        i = 0
        while i < len(parts):
            part = parts[i]
            nxt = parts[i + 1] if i + 1 < len(parts) else None
            if isinstance(part, list):
                tails = self._arms(part, tails)
            elif isinstance(part, tuple):
                if nxt is None:
                    raise SetupError("a tuple of inputs at the end of a setup merges into nothing: an element "
                                     "follows it")
                for inp in part:
                    sub = inp.parts if isinstance(inp, Arm) else (inp,)
                    t = self.chain(sub, [], main=False)
                    if isinstance(inp, Arm) and inp.name:
                        t = self._open(t, inp.name)
                    tails = tails + t
            elif isinstance(part, Arm):
                tails = self.chain(part.parts, tails, main=main)
                if part.name:
                    tails = self._open(tails, part.name)
            else:
                nodes = self.make(part)
                self._connect(tails, nodes[0])
                for a, b in zip(nodes, nodes[1:]):
                    self.edges.append(_Edge(a.id, self._out(a), b.id, self._in(b, 0, 1)))
                if main:
                    self.main += [n.id for n in nodes]
                last = nodes[-1]
                if last.signal:
                    tails = [_Tail(last.id, "out")] if last.gives else []
                elif last.detector:
                    tails = [_Tail(last.id, "sig")]
                elif not last.gives:
                    tails = []
                elif last.outputs == 2 and isinstance(nxt, list):
                    tails = [_Tail(last.id, "split")]
                else:
                    tails = [_Tail(last.id, self._out(last))]
                    if last.outputs == 2 and last.splitter and nxt is not None:   # one path: out_r to a dump
                        dump = self._dump()
                        self.edges.append(_Edge(last.id, self._out(last, second=True), dump.id, "in"))
            i += 1
        return tails

    def _arms(self, arms: list[Any], tails: list[_Tail]) -> list[_Tail]:
        if len(tails) != 1 or tails[0].port != "split":
            prev = self.nodes[tails[0].node].name if tails else "nothing"
            raise SetupError(f"an arm list follows an element with two outputs (a beam splitter, a dichroic, a pair "
                             f"source); here it follows {prev}, which has one")
        if not 1 <= len(arms) <= 2:
            raise SetupError(f"at most two arms leave an element, not {len(arms)}")
        src = self.nodes[tails[0].node]
        out: list[_Tail] = []
        for k, a in enumerate(arms):
            a = a if isinstance(a, Arm) else Arm((a,))
            t = self.chain(a.parts, [_Tail(src.id, self._out(src, second=k == 1))], main=False)
            if a.name:
                t = self._open(t, a.name)
            out += t
        if len(arms) == 1 and src.splitter:                  # one arm listed: the other output to a dump
            dump = self._dump()
            self.edges.append(_Edge(src.id, self._out(src, second=True), dump.id, "in"))
        return out

    def _open(self, tails: list[_Tail], name: str) -> list[_Tail]:
        """An arm that ends open: a labelled end after its last element."""
        live = [t for t in tails if not self.nodes[t.node].detector]
        if not live:
            return tails
        end = self._end(name)
        self._connect(live[:1], end)
        return [t for t in tails if t not in live[:1]]

    # -- roles ----------------------------------------------------------------------------------------------------

    def build(self) -> "_Builder":
        if not self.nodes:
            self.chain(self.setup.parts, [], main=True)
            self._propagate()
        return self

    def _order(self) -> list[str]:
        indeg = {n: 0 for n in self.nodes}
        for e in self.edges:
            indeg[e.dst] += 1
        ready = [n for n in self.nodes if indeg[n] == 0]
        out: list[str] = []
        while ready:
            n = ready.pop(0)
            out.append(n)
            for e in self.edges:
                if e.src == n:
                    indeg[e.dst] -= 1
                    if indeg[e.dst] == 0:
                        ready.append(e.dst)
        if len(out) != len(self.nodes):
            raise SetupError("the beam path has a loop")
        return out

    def _propagate(self) -> None:
        out_roles: dict[tuple[str, str], tuple[str, ...]] = {}
        for nid in self._order():
            node = self.nodes[nid]
            inc = [e for e in self.edges if e.dst == nid]
            got: set[str] = set()
            for e in inc:
                e.roles = ("signal",) if e.signal else out_roles.get((e.src, e.src_port), ())
                got |= set(e.roles)
            self.received[nid] = got
            if inc and not got and not node.signal:
                continue                                    # a beam that ended before it (a filter blocked it)
            want = _expand(node.takes)
            if inc and want and not (got & want) and not node.signal:
                srcs = ", ".join(dict.fromkeys(self.nodes[e.src].name for e in inc))
                raise SetupError(f"{node.name} receives only {_list(got)} from {srcs}; it {_verb(node)}")
            if not inc and "same" in node.gives and not set(node.gives) - {"same"}:
                raise SetupError(f"{node.name} passes on what it receives, so it cannot start a path")
            # a source placed after an element adds its light to the beam it receives
            passed = (got - {"signal"}) if "same" in node.gives or (inc and not node.takes) else set()
            gives = set(g for g in node.gives if g != "same") | passed
            if node.blocks:
                gives -= set(node.blocks)
                if not gives:
                    self.warnings.append(f"{node.name} blocks every role it receives ({_list(got)}): the beam ends "
                                         f"there")
                    warnings.warn(self.warnings[-1], stacklevel=4)
            ports = self._ports(node)
            for port in set(ports) | {"out", "out_t", "out_r", "sig"}:
                roles = gives
                if node.split is not None and port in ("out_t", "out_r"):
                    part = set(node.split[port == "out_r"])
                    if "same" in part:                      # the roles it passes on
                        part = (part - {"same"}) | passed
                    roles = gives & part
                elif node.reflects and port == "out_r":
                    roles = gives & set(node.reflects)
                elif node.reflects and port == "out_t":
                    roles = gives - set(node.reflects)
                out_roles[(nid, port)] = tuple(r for r in CARRIES if r in roles)
        for e in self.edges:
            if e.signal:
                e.roles = ("signal",)


def _list(roles: set[str]) -> str:
    shown = [r for r in CARRIES if r in roles]
    return " and ".join(shown) if shown else "nothing"


def _article(name: str) -> str:
    return "an" if name[:1].lower() in "aeiou" else "a"


def _verb(node: _Node) -> str:
    want = _expand(node.takes)
    if node.detector:
        if want >= set(PHOTONS) and "electron" not in want:
            return "detects photons"
        if want == {"electron"}:
            return "detects electrons"
        return f"detects {_list(want)}"
    if want == set(CARRIES) - {"signal"}:
        return "takes any beam"
    return f"takes {_list(want)}"


def _is_target(obj: Any, entry: Any) -> bool:
    """Whether an element is a target: a medium of the library, or an object drawn as a medium by the protocol
    fallback (a plugin's medium)."""
    if entry is not None:
        return bool(entry.family == "media")
    from .. import plugins as P
    return isinstance(obj, P.MediumProtocol)


#: the glyphs of X-ray sources: a setup whose "harmonic" beams all start at one of them keys them "X-ray photons"
XRAY_GLYPHS = frozenset({"fel_undulator", "xray_source"})


def _in_name(lab: Label, name: str) -> bool:
    """Whether an element's name already gives a value of its brief: the value's text, not followed by another digit, in
    the name."""
    text = str(lab.text).split(" (")[0].strip()
    return bool(text) and re.search(re.escape(text) + r"(?![\d.])", name) is not None


def _brief(obj: Any, labels: Sequence[Label], has_run: bool = False) -> list[Label]:
    """The labels an element shows in a setup: its badge, the fields the user set (at most five, in the card's
    order), and the computed values its spec marks brief; a target's first field always, and a driver's when it has
    neither a field set nor ``run=`` values (``has_run``)."""
    from .adapters import _entry_for
    entry = _entry_for(obj)
    brief_calls = set()
    if entry is not None and entry.spec is not None:
        brief_calls = {f"{type(obj).__name__}.{c.call}" for c in entry.spec.computed if c.brief}
    out = [lab for lab in labels if lab.role == "badge"]
    sets = [lab for lab in labels if lab.role == "param" and lab.provenance == "set"][:BRIEF_FIELDS]
    if entry is None:
        # an object drawn through a plugin protocol shows its constructor's values, set or not: their defaults are
        # the plugin's own
        sets = [lab for lab in labels if lab.role == "param" and lab.provenance in ("set", "default")][:BRIEF_FIELDS]
    elif _is_target(obj, entry):                     # a target shows its first field, which names it, before the fields
        first = [lab for lab in labels if lab.role == "param"][:1]   # set: a jet names its gas by its Ip
        if first and first[0] not in sets:
            sets = first + sets[:BRIEF_FIELDS - 1]
    elif not sets and not has_run and entry is not None and entry.family == "drivers":   # a driver at its defaults,
        sets = [lab for lab in labels if lab.role == "param"][:1]         # without run values: its first field (a
    from .adapters.layer0 import ALWAYS_SHOWN
    for attr in ALWAYS_SHOWN.get(type(obj).__name__, ()):               # the fields that tell the object apart, at
        sets += [lab for lab in labels if lab.role == "param" and lab not in sets   # their defaults too
                 and str(lab.source or "").endswith(f".{attr}")]
    out += sets                                                           # DepletedDriver showed nothing)
    out += [lab for lab in labels if lab.role == "param" and lab.provenance == "computed" and lab.source in
            brief_calls]
    # a classical driver that carries a quantum mode shows it
    out += [lab for lab in labels if lab.role == "param" and str(lab.source).endswith(".quantum_component")]
    # a Gaussian channel's main value, from its matrices: η of a loss, G of an amplifier
    out += [lab for lab in labels if lab.role == "param" and lab.provenance == "computed"
            and type(obj).__name__ == "GaussianChannel" and str(lab.source).endswith(".X")]
    from .modelled import ModelledElement
    if isinstance(obj, ModelledElement):              # the function that models it, on the element
        parts = obj.by.split(".")                     # a method by its class: "by QPinemInteraction.electron_zero"
        short = ".".join(parts[-2:]) if len(parts) > 2 and parts[-2][:1].isupper() else parts[-1]
        out.append(Label(text=f"by {short}", value=None, unit=None, source=obj.by,
                         provenance="stated", anchor="", role="param"))
    from .sources import BRIEF, SourceElement, StateSource
    if isinstance(obj, SourceElement):
        keys = BRIEF.get(obj.kind, ())
        out += [lab for lab in labels if lab.provenance == "computed" and any(f'["{k}"]' in (lab.source or "")
                                                                              for k in keys)]
    if type(obj).__name__ == "POVM":
        # the efficiency of the channels a POVM applies first
        shown_eta = False
        for ch in tuple(getattr(obj, "pre", ()) or ()):
            eta = getattr(ch, "eta", None)
            if isinstance(eta, (int, float)) and not isinstance(eta, bool) and float(eta) != 1.0:
                out.append(Label(text=f"η = {float(eta):.4g} (applied first)", value=float(eta), unit=None,
                                 source="POVM.pre.eta", provenance="stated", anchor="", role="param"))
                shown_eta = True
        eff = dict(getattr(obj, "meta", None) or {}).get("efficiency")    # a homodyne's efficiency, in its meta
        if not shown_eta and isinstance(eff, (int, float)) and not isinstance(eff, bool) and float(eff) != 1.0:
            out.append(Label(text=f"η = {float(eff):.4g}", value=float(eff), unit=None, source="POVM.meta.efficiency",
                             provenance="stated", anchor="", role="param"))
    if isinstance(obj, StateSource):
        # a state's squeezing, else its mean photon number
        comp = [lab for lab in labels if lab.role == "param" and lab.provenance == "computed"]
        sq = [lab for lab in comp if str(lab.text).startswith("squeezing = ")
              and not str(lab.text).startswith("squeezing = none")]
        out += sq[:1] or [lab for lab in comp if str(lab.text).startswith("n̄ = ")][:1]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the scene
# ---------------------------------------------------------------------------------------------------------------------

def _wrap(b: _Builder) -> Optional[tuple[str, list[str]]]:
    """Wrap a main path longer than eight elements onto a second row: two fold mirrors after the eighth element;
    returns the first mirror's id and the ids of the second row."""
    main = b.main
    if len(main) <= WRAP_AFTER:
        return None
    a, c = main[WRAP_AFTER - 1], main[WRAP_AFTER]
    links = [e for e in b.edges if e.src == a and e.dst == c and not e.signal]
    if not links:
        return None
    m1 = b._add(_Node(b._new_id("fold"), "flat_mirror", "fold", [], ("any",), ("same",), look="not_modelled",
                      params={"tilt": -45.0},
                      ports={"in": Port("in", (-0.3, 0.0), 0.0), "out": Port("out", (0.0, -0.3), -90.0)}))
    m2 = b._add(_Node(b._new_id("fold"), "flat_mirror", "fold", [], ("any",), ("same",), look="not_modelled",
                      params={"tilt": 45.0},
                      ports={"in": Port("in", (0.0, 0.3), -90.0), "out": Port("out", (-0.3, 0.0), 180.0)}))
    port = links[0].src_port
    roles = links[0].roles
    b.edges = [e for e in b.edges if e not in links]
    b.edges.append(_Edge(a, port, m1.id, "in", roles=roles))
    b.edges.append(_Edge(m1.id, "out", m2.id, "in", roles=roles))
    b.edges.append(_Edge(m2.id, "out", c, links[0].dst_port, roles=roles))
    row2 = [m2.id]
    frontier = [c]
    while frontier:                                     # everything after the fold is on the second row
        n = frontier.pop()
        if n in row2:
            continue
        row2.append(n)
        frontier += [e.dst for e in b.edges if e.src == n]
    for nid in row2[1:]:
        node = b.nodes[nid]
        node.angle, node.mirror = 180.0, True           # drawn right to left: in on the right
    return m1.id, row2


def _shown_name(node: _Node) -> str:
    """An element as its drawing names it (its name label, the user's name first), without the not-modelled mark."""
    import re
    lab = next((x for x in node.labels if x.role == "name"), None)
    text = (str(lab.text) if lab is not None else node.name).replace("°", "").strip()
    return text.replace("_", " ") if re.fullmatch(r"[a-z_]+", text) else text      # an identifier: its words


def _path_text(b: "_Builder") -> str:
    """The elements of a setup in drawing order, by the names they are drawn with: inputs that merge in parentheses
    joined by +, the arms after a splitter in brackets separated by |, a beam dump left out."""
    edges: list[tuple[str, str]] = []
    for e in b.edges:
        if (e.src, e.dst) not in edges:
            edges.append((e.src, e.dst))
    dumps = {n.id for n in b.nodes.values() if n.glyph == "beam_dump"}
    edges = [(s, d) for s, d in edges if s not in dumps and d not in dumps]
    succ: dict[str, list[str]] = {}
    pred: dict[str, list[str]] = {}
    for s, d in edges:
        succ.setdefault(s, []).append(d)
        pred.setdefault(d, []).append(s)
    order = [n for n in b.nodes if n not in dumps]
    done: set[str] = set()

    def run(nid: str, stop_at_merge: bool) -> tuple[str, Optional[str]]:
        """The text of the chain from ``nid``, and the merge node it ends before (if it ends at one)."""
        parts: list[str] = []
        cur: Optional[str] = nid
        while cur is not None and cur not in done:
            done.add(cur)
            parts.append(_shown_name(b.nodes[cur]))
            nxt = [x for x in succ.get(cur, []) if x not in dumps]
            if not nxt:
                return " → ".join(parts), None
            if len(nxt) == 1:
                if len(pred.get(nxt[0], [])) > 1:
                    return " → ".join(parts), nxt[0]
                cur = nxt[0]
                continue
            branches: list[str] = []
            joins: list[Optional[str]] = []
            for x in nxt:
                if len(pred.get(x, [])) > 1:          # an arm without elements: a direct beam to where the arms meet
                    branches.append("direct")         # (the splitter where the arms meet is not the arm's element)
                    joins.append(x)
                    continue
                text, join = run(x, True)
                branches.append(text)
                joins.append(join)
            parts[-1] = f"{parts[-1]} → [{' | '.join(branches)}]"
            join = next((j for j in joins if j is not None), None)
            if join is None or join in done:
                return " → ".join(parts), None
            rest, end = run(join, stop_at_merge)
            return " → ".join(parts) + " → " + rest, end
        return " → ".join(parts), None

    chunks: list[str] = []
    sources = [n for n in order if not pred.get(n)]
    groups: dict[Optional[str], list[str]] = {}
    for s in sources:
        cur, target = s, None                         # follow the chain from the source to the element it merges at
        seen: set[str] = set()
        while cur not in seen:
            seen.add(cur)
            nxt = [x for x in succ.get(cur, []) if x not in dumps]
            if len(nxt) != 1:
                break
            if len(pred.get(nxt[0], [])) > 1:
                target = nxt[0]
                break
            cur = nxt[0]
        groups.setdefault(target if target is not None else s, []).append(s)
    for key, members in groups.items():
        if key in members:                                   # a source that starts its own chain
            text, _ = run(key, False)
            chunks.append(text)
            continue
        heads = []
        for m in members:
            text, _ = run(m, True)
            # an input that passes elements before the merge is a chain of its own
            heads.append(f"({text})" if " → " in text and len(members) > 1 else text)
        rest, _ = run(key, False) if key not in done else ("", None)        # type: ignore[arg-type]
        chunks.append(f"({' + '.join(heads)})" + (f" → {rest}" if rest else ""))
    left = [n for n in order if n not in done]
    for n in left:
        text, _ = run(n, False)
        if text:
            chunks.append(text)
    return "; ".join(c for c in chunks if c)


def setup_scene(s: Setup) -> Scene:
    """The scene of a setup: its elements and beams (one beam per role), its groups, the legend of the roles drawn
    and of the not-modelled mark, laid out left to right."""
    from .layout import layout_beamline
    b = _Builder(s).build()
    wrapped = _wrap(b)
    els = []
    for n in b.nodes.values():
        els.append(Element(id=n.id, glyph=n.glyph, params=n.params, labels=tuple(n.labels), look=n.look,  # type: ignore[arg-type]
                           ports=dict(n.ports), angle=n.angle, mirror=n.mirror, size=n.size))
    beams = []
    for e in b.edges:
        for r in e.roles:
            beams.append(Beam(src=(e.src, e.src_port), dst=(e.dst, e.dst_port), carries=r))  # type: ignore[arg-type]
    drawn = [r for r in CARRIES if any(bm.carries == r for bm in beams)]
    # the "harmonic" role carries harmonics, XUV and X-ray photons: where every element that starts such a beam is an
    # X-ray source, the legend names them so
    emitters = [n for n in b.nodes.values() if "harmonic" in n.gives and "harmonic" not in n.takes]
    xray = bool(emitters) and all(n.glyph in XRAY_GLYPHS for n in emitters)
    legend = tuple("harmonic:X-ray photons" if (r == "harmonic" and xray) else r for r in drawn) + \
        ((NOT_MODELLED,) if any(n.look == "not_modelled" for n in b.nodes.values()) else ())
    if s.caption:
        legend += (s.caption,)
    names = _path_text(b) or "elements"
    # the beams in the legend's words
    words = ["X-ray photons" if (r == "harmonic" and xray) else r for r in drawn]
    desc = f"A setup (a drawing; it runs nothing): {names}; beams carry {', '.join(words) or 'nothing'}."
    scene = Scene(elements=tuple(els), beams=tuple(beams), layout="beamline", title=s.title, description=desc,
                  groups=tuple(b.groups), legend=legend)
    scene = layout_beamline(scene, beside=True)
    if wrapped is not None:
        _, row2 = wrapped
        row1 = [e for e in scene.elements if e.id not in row2]
        stack = max((len(e.labels) for e in row1), default=1)
        drop = 0.5 + 0.24 * stack
        scene = dataclasses.replace(scene, elements=tuple(
            dataclasses.replace(e, at=(e.at[0], e.at[1] - drop)) if e.id in row2 and e.at is not None else e
            for e in scene.elements))
    return scene


def _inputs_of(result: Any) -> Mapping[str, Any]:
    inputs = None
    try:
        inputs = result.get("inputs") if hasattr(result, "get") else None
    except Exception:                        # noqa: BLE001 - a result that cannot be asked: no inputs
        inputs = None
    if not isinstance(inputs, Mapping) or "driver" not in inputs or "medium" not in inputs:
        raise NotDrawable(f"cannot draw the setup of this {type(result).__name__}: it has no inputs record "
                          f"(run_experiment records its inputs; this result carries none); draw the setup with "
                          f"viz.setup(driver, medium)")
    return inputs


def _rebuilt(d: Any, slot: str) -> Any:
    from ..serialization import element_from_description
    path = str(d.get("class", "")) if isinstance(d, Mapping) else ""
    name = path.rpartition(".")[2] or slot
    opaque = list(d.get("opaque", [])) if isinstance(d, Mapping) else []
    if opaque:
        return _Unbuilt(name, f"{', '.join(opaque)} opaque (a callable, a large array, or a value the object does "
                              f"not keep)", slot)
    try:
        return element_from_description(dict(d))
    except Exception as exc:                 # noqa: BLE001 - refused or failing: drawn as a placeholder
        return _Unbuilt(name, str(exc).split(": ", 1)[-1] if "refusing" not in str(exc) else
                        "its class is not one the library rebuilds from a description", slot)


def setup_of(result: Any) -> Setup:
    """The setup of a ``run_experiment`` result, from its inputs record: the driver and the medium the run used,
    rebuilt (``serialization.element_from_description``), with the run's intensity (from ``mean_E0``) and wavelength
    (from ``omega``) printed on the driver, marked ``set``, their sources ``run_experiment.mean_E0`` and
    ``run_experiment.omega``. ``result`` is the dict of ``run_experiment`` or its typed result (``typed=True``).

    An element that cannot be rebuilt (a parameter that is not plain data, such as a callable Hamiltonian) is drawn as
    a placeholder naming its class and why; the rest of the setup is still drawn. A result without an inputs record
    raises :class:`NotDrawable`. The setup is a drawing: it runs nothing."""
    from ..utils import E0_au_to_intensity_wcm2, omega_au_to_wavelength_nm
    inputs = _inputs_of(result)
    driver = _rebuilt(inputs["driver"], "driver")
    medium = _rebuilt(inputs["medium"], "medium")
    run: list[Label] = []
    e0, om = inputs.get("mean_E0_au"), inputs.get("omega_au")
    med_rec = inputs.get("medium")
    med: Mapping[str, Any] = med_rec if isinstance(med_rec, Mapping) else {}
    a0_per_field = None
    if str(med.get("class", "")).endswith(".PlasmaMirror"):
        a0_per_field = float(dict(med.get("params") or {}).get("a0_per_field", 1.0))
    if e0 is not None and a0_per_field is not None:
        # a plasma mirror takes the relativistic amplitude a₀ = a0_per_field · E0 as its field: mean_E0 is not a field
        # in atomic units, and its intensity is that of a₀ at the run's wavelength
        run += a0_labels(a0_per_field * float(e0), om, "run_experiment.mean_E0")
    elif e0 is not None:
        i_wcm2 = float(E0_au_to_intensity_wcm2(float(e0)))
        run.append(Label(text=f"mean intensity = {i_wcm2:.3g} W/cm²", value=i_wcm2, unit="W/cm²",
                         source="run_experiment.mean_E0", provenance="set", anchor="", role="param"))
    if om is not None and float(om) > 0:
        lam = float(omega_au_to_wavelength_nm(float(om)))
        run.append(Label(text=f"λ = {lam:.4g} nm", value=lam, unit="nm", source="run_experiment.omega",
                         provenance="set", anchor="", role="param"))
    words = [f"{k} = {inputs[k]}" for k in ("n_samples", "mode", "damage_policy") if inputs.get(k) is not None]
    est = inputs.get("estimator")
    if isinstance(est, str):
        words.append(f"estimator = {est}")
    elif isinstance(est, Mapping) and "method" in est:
        words.append(f"estimator = {est['method']}")
    kw = inputs.get("medium_kwargs") or {}
    words += [f"{k} = {v}" for k, v in kw.items() if isinstance(v, (int, float, str, bool)) or v is None]
    caption = "drawn from the inputs of run_experiment" + (": " + ", ".join(words) if words else "")
    return setup(_RunPart(driver, tuple(run)), medium, title="the setup of a run_experiment result",
                 caption=caption)


register_adapter("ultrafastq.viz.setup.Setup", example="viz.setup(drivers.BSVDriver(n_modes=2), media.GasJet())",
                 roles=Roles(placeable=False, name="setup"), family="setups")(lambda s, **opts: setup_scene(s))
