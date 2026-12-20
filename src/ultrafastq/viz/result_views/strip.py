# SPDX-License-Identifier: MIT
"""The setup strip above a result: the setup that made the result, in one row.

Its sources, in order:

1. ``setup=``, given by the caller: a :class:`~ultrafastq.viz.Setup`, an element, or a tuple of elements;
2. the view's own source: the ``inputs`` record of a ``run_experiment`` result (its dict, or the typed ``Spectrum``
   that keeps it in ``extra``), rebuilt by :func:`~ultrafastq.viz.setup_of`; a ``PropagationResult``'s ``record``,
   the channel chain (kind, name and class of each item); a ``DriveSamples``' ``meta``, the driver it drew.

Otherwise there is no strip, and the caption says "setup not recorded". The strip compresses the setup: each element
at 60 % of its card size with its name and the one value the result depends on most (the run's intensity and
wavelength on its driver; an element's first stated value), its provenance kept. Fold mirrors and beam dumps belong
to the drawing of a setup, not to the strip. A strip never wraps: more than :data:`STRIP_MAX` elements elide the
middle ones into "… n more" (``viz.setup_of(result)`` draws them all).
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Optional, Sequence

from ..scene import Beam, Element, Label, Scene

__all__ = ["STRIP_MAX", "strip_of", "strip_from_scene", "record_strip", "meta_strip"]

#: the most elements a strip shows: more elide the middle ones
STRIP_MAX = 6
_KEEP_HEAD, _KEEP_TAIL = 3, 2


def _slug(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()
    return s or "element"


def _ports(glyph: str) -> tuple[str, str]:
    """The ports a strip's beam leaves and enters a glyph by."""
    from ..glyphs import glyph_info
    ports = list(glyph_info(glyph).ports)
    out = "out" if "out" in ports else next((p for p in ports if p.startswith("out")), ports[-1] if ports else "out")
    inn = "in" if "in" in ports else next((p for p in ports if p.startswith("in")), ports[0] if ports else "in")
    return out, inn


def _has_out(glyph: str) -> bool:
    from ..glyphs import glyph_info
    return any(p.startswith("out") for p in glyph_info(glyph).ports)


def _value_labels(e: Element) -> list[Label]:
    """The values an element shows in a strip: the run's own labels (its intensity and wavelength, from the result's
    inputs record or from a setup's ``run=`` values) if it has them, else its first stated value; for a placeholder,
    why it was not rebuilt."""
    from ..setup import RUN_SOURCE
    run: list[Label] = []
    after_a0 = False
    for lab in e.labels:
        if str(lab.source or "").startswith(("run_experiment.", f"{RUN_SOURCE}.")):
            run.append(lab)
            after_a0 = str(lab.text).startswith("a₀")
        else:                            # the intensity a plasma mirror's a₀ stands for, computed right after it
            if after_a0 and lab.provenance == "computed" and lab.role == "param":
                run.append(lab)
            after_a0 = False
    # beside the run's values, or the first stated value, the element's first value set apart from them: a BSV
    # driver's M, an undepleted medium's depletion = False
    own_set = [lab for lab in e.labels if lab.role == "param" and lab.provenance == "set" and lab not in run]
    if run:
        shown = run[:3] if any(str(lab.text).startswith("a₀") for lab in run) else run[:2]
        return shown + own_set[:1]
    if e.look == "placeholder":
        return [dataclasses.replace(lab, text="not rebuilt") for lab in e.labels if lab.role == "note"][:1]
    for lab in e.labels:
        if lab.role == "param" and lab.provenance in ("set", "default", "stated", "assumed", "derived"):
            return [lab] + [x for x in own_set if x is not lab][:1]
    return []


def _elide(elements: list[Element], beams: list[Beam]) -> tuple[list[Element], list[Beam]]:
    """Keep the first three and the last two elements of a long strip; the beam that joins them across the gap is
    labelled with what it leaves out."""
    if len(elements) <= STRIP_MAX:
        return elements, beams
    head, tail = elements[:_KEEP_HEAD], elements[-_KEEP_TAIL:]
    gone = len(elements) - _KEEP_HEAD - _KEEP_TAIL
    keep = {e.id for e in head + tail}
    out = [b for b in beams if b.src[0] in keep and b.dst[0] in keep]
    a, b_ = head[-1], tail[0]
    roles = [bm.carries for bm in beams if bm.src[0] == a.id] or ["driver"]
    so, _ = _ports(a.glyph)
    _, si = _ports(b_.glyph)
    label = Label(text=f"… {gone} more", value=float(gone), unit=None, source="viz.setup_of", provenance="computed",
                  anchor=a.id, role="beam")
    out.append(Beam(src=(a.id, so), dst=(b_.id, si), carries=roles[0], label=label))  # type: ignore[arg-type]
    return head + tail, out


def strip_from_scene(scene: Scene, *, description: str) -> Scene:
    """A strip from a setup's scene: its elements in order (fold mirrors and beam dumps left out), each at 60 % of
    its card size with its name and its value, joined in a row by the roles the setup's beams carry."""
    from ..result_render import STRIP_GLYPH
    kept: list[Element] = []
    for e in scene.elements:
        if e.glyph == "beam_dump" or (e.id.startswith("fold") and e.look == "not_modelled"):
            continue
        name = [lab for lab in e.labels if lab.role == "name"][:1]
        labels = tuple(dataclasses.replace(lab, note=None) for lab in name + _value_labels(e))
        kept.append(Element(id=e.id, glyph=e.glyph, params=e.params, labels=labels, size=STRIP_GLYPH, look=e.look))
    beams: list[Beam] = []
    for a, b in zip(kept, kept[1:]):
        if not _has_out(a.glyph):
            continue
        roles = [bm.carries for bm in scene.beams if bm.src[0] == a.id] or \
                [bm.carries for bm in scene.beams if bm.dst[0] == b.id]
        so, _ = _ports(a.glyph)
        _, si = _ports(b.glyph)
        for r in dict.fromkeys(roles):                  # each role once, in order
            beams.append(Beam(src=(a.id, so), dst=(b.id, si), carries=r))
    kept, beams = _elide(kept, beams)
    return Scene(elements=tuple(kept), beams=tuple(beams), layout="beamline", description=description)


def _as_setup(setup: Any) -> Any:
    from ..setup import Setup
    from ..setup import setup as compose
    if isinstance(setup, Setup):
        return setup
    if isinstance(setup, (tuple, list)):
        return compose(*setup)
    return compose(setup)


def _names(scene: Scene) -> str:
    return " → ".join(next((lab.text for lab in e.labels if lab.role == "name"), e.id) for e in scene.elements)


def record_strip(record: Sequence[Any]) -> Optional[Scene]:
    """The strip of a channel chain (``PropagationResult.record``): each item's name, and the class of a Gaussian
    channel (``GaussianChannel.classify``)."""
    from ..result_render import STRIP_GLYPH
    if not record:
        return None
    els: list[Element] = []
    seen: dict[str, int] = {}
    for kind, name, cls in record:
        base = _slug(str(name))
        seen[base] = seen.get(base, 0) + 1
        eid = base if seen[base] == 1 else f"{base}_{seen[base]}"
        labels = [Label(text=str(name), value=None, unit=None, source="PropagationResult.record", provenance="stated",
                        anchor=eid, role="name")]
        if kind == "source":
            glyph = "atom"
            labels.append(Label(text="source", value="source", unit=None, source="PropagationResult.record",
                                provenance="stated", anchor=eid, role="param"))
        elif kind == "stochastic_channel":
            glyph = "box"
            labels.append(Label(text="stochastic: a mixture", value="mixture", unit=None,
                                source="PropagationResult.record", provenance="stated", anchor=eid, role="param"))
        else:
            glyph = "box"
            word = getattr(cls, "kind", None)
            if word:
                labels.append(Label(text=str(word), value=str(word), unit=None, source="GaussianChannel.classify",
                                    provenance="computed", anchor=eid, role="param"))
        els.append(Element(id=eid, glyph=glyph, labels=tuple(labels), size=STRIP_GLYPH))
    beams = [Beam(src=(a.id, "out"), dst=(b.id, "in"), carries="quantum") for a, b in zip(els, els[1:])]
    els, beams = _elide(els, beams)
    sc = Scene(elements=tuple(els), beams=tuple(beams), layout="beamline", description="")
    return dataclasses.replace(sc, description=f"The channel chain the state went through (its record): {_names(sc)}.")


def _class_glyph(entry: Any) -> Optional[str]:
    """The glyph a class's card draws (its spec's, or the card of its registered example): the same glyph as in a
    setup or a run's strip."""
    g = getattr(entry.spec, "glyph", None)
    if g:
        return str(g)
    if not entry.example:
        return None
    try:
        from ..adapters import main_card, scene_of
        from ..adapters.examples import example_object
        return main_card(scene_of(example_object(entry.example))).elements[0].glyph
    except Exception:                                   # noqa: BLE001 - an example that cannot be built: the default
        return None


def meta_strip(samples: Any) -> Optional[Scene]:
    """The strip of a driver's draws (``DriveSamples.meta``): the driver it drew, named by its class, with the draws'
    representation and design."""
    from ..adapters import registry
    from ..result_render import STRIP_GLYPH
    meta = dict(getattr(samples, "meta", {}) or {})
    cls_name = meta.get("label")
    if not cls_name:
        return None
    entry = next((e for k, e in registry().items() if k.rpartition(".")[2] == str(cls_name)), None)
    glyph = "laser_pulse"
    name = str(cls_name)
    if entry is not None:
        glyph = _class_glyph(entry) or glyph
        roles = None if callable(entry.roles) else entry.roles
        name = (roles.name if roles is not None else None) or name
    eid = _slug(str(cls_name))
    design = f"{samples.representation} draws, {meta.get('design', samples.method)}"
    labels = (Label(text=name, value=None, unit=None, source=str(cls_name), provenance="stated", anchor=eid,
                    role="name"),
              Label(text=design, value=design, unit=None, source="DriveSamples.meta", provenance="stated", anchor=eid,
                    role="param"))
    el = Element(id=eid, glyph=glyph, labels=labels, size=STRIP_GLYPH)
    return Scene(elements=(el,), layout="beamline",
                 description=f"The driver the draws were taken of (its class, as the draws record it): {name}.")


def strip_of(result: Any, *, view: Any = None, setup: Any = None) -> Optional[Scene]:
    """The strip of a result: from ``setup=``, else from the view's source (the inputs record, the channel record,
    the draws' meta); ``None`` when the result records no setup."""
    from ..adapters import NotDrawable
    from ..setup import setup_of, setup_scene
    if setup is not None:
        sc = setup_scene(_as_setup(setup))
        return strip_from_scene(sc, description=f"The setup the caller gave for the result: {_names(sc)}.")
    source = getattr(view, "strip", "none")
    if source == "inputs":
        try:
            s = setup_of(result)
        except NotDrawable:
            return None
        sc = strip_from_scene(setup_scene(s), description="")
        return dataclasses.replace(sc, description=f"The setup that made the result, drawn from its inputs record: "
                                                   f"{_names(sc)}.")
    if source == "record":
        return record_strip(getattr(result, "record", ()) or ())
    if source == "meta":
        return meta_strip(result)
    return None
