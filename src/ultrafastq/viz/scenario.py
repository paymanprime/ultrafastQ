# SPDX-License-Identifier: MIT
"""Scenario drawings: a scenario drawn from its plain data.

:func:`scenario_scene` takes only plain data (the scenario's ``to_dict()``, ``Scenario.unstated()``, the notes of each
field, and the kind table: each kind's parameters with their units and defaults, and whether the library implements
it), so the visual layer never imports ``scenario`` (layer 4 calls layer 3, not the reverse) and never builds the
scenario: seven of the ten presets do not build, and a drawing must show them all the same. ``Scenario.draw()``
collects that data and calls it.

What is drawn: the driver (its kind's glyph, its mean intensity, its wavelength through
``utils.omega_au_to_wavelength_nm``, its cycles and CEP, its kind's parameters with their units); the target inside
the medium (the medium's macroscopic glyph, the target's microscopic glyph and its label: kind, species, model,
parameters; without a medium the target stands alone); the detector, or a dashed placeholder with "?" where the
scenario leaves it unstated (without the "?" where its record states a detector the library does not model); the
conditions as a table of key and value exactly as stored; the beams by the roles of
the composer (an atom, molecule or material gives harmonics, a tip electrons, the free field passes the driver on).

Each value's mark comes from the scenario's own records: a note ``stated: …`` → stated, ``derived: …`` → derived,
``assumption: …`` → assumed, ``unstated…`` or a field of ``unstated()`` → unstated (a grey "?"); without a note, a
value equal to its kind's default → default, else set. With ``notes_mode="numbered"`` every note that says more than
its prefix is a numbered footnote, in reading order, listed in two columns under the drawing.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional, Sequence

from .scene import Beam, Element, Label, Provenance, Scene
from .text import typeset

__all__ = ["scenario_scene", "DRIVER_GLYPHS", "TARGET_GLYPHS", "DETECTOR_GLYPHS", "provenance_of"]

#: the glyphs of the scenario kinds: viz maps kind names itself
DRIVER_GLYPHS: Mapping[str, str] = {
    "coherent": "laser_pulse", "thermal": "laser_pulse", "bsv": "bsv_source", "bsv_schmidt": "bsv_source",
    "amplitude_squeezed": "laser_pulse", "phase_squeezed": "laser_pulse", "heavy_tail": "laser_pulse",
    "two_colour": "two_colour_pulse", "bicircular": "two_colour_pulse", "pump_plus_bsv_seed": "laser_pulse"}
DRIVER_NAMES: Mapping[str, str] = {
    "coherent": "coherent driver", "thermal": "thermal driver", "bsv": "BSV driver", "bsv_schmidt": "BSV (Schmidt modes)",
    "amplitude_squeezed": "amplitude-squeezed driver", "phase_squeezed": "phase-squeezed driver",
    "heavy_tail": "heavy-tail driver", "two_colour": "two-colour driver", "bicircular": "bicircular driver",
    "pump_plus_bsv_seed": "coherent pump"}
TARGET_GLYPHS: Mapping[str, str] = {
    "atom/sfa": "atom", "atom/tdse1d": "atom", "atom/tdse3d": "atom", "molecule/tdse3d": "molecule",
    "material/perturbative": "bulk_crystal", "material/phenomenological": "bulk_crystal",
    "material/sbe": "bulk_crystal", "tip/metal_emission": "nanotip", "tip/multiphoton": "nanotip"}
TARGET_BADGES: Mapping[str, str] = {"atom/tdse1d": "1D grid", "atom/tdse3d": "3D"}
MEDIUM_GLYPHS: Mapping[str, str] = {"gas_jet": "gas_jet", "film": "thin_film"}
DETECTOR_GLYPHS: Mapping[str, str] = {
    "spectrometer": "xuv_spectrometer", "click": "click_detector", "pnr": "pnr_detector",
    "homodyne": "balanced_homodyne", "electron_counter": "mcp_phosphor"}
TWO_COLOUR = ("two_colour", "bicircular")
#: the gap between the parts of a scenario drawing (scene units): room for their label stacks
SCENARIO_GAP = 1.7


def provenance_of(note: Optional[str], unstated: bool, value: Any, default: Any, has_default: bool) -> Provenance:
    """A value's mark from its record: the prefix of its note, else unstated, default or set."""
    if note:
        head = note.split(":", 1)[0].strip().lower()
        if head.startswith("stated"):
            return "stated"
        if head.startswith("derived"):
            return "derived"
        if head.startswith("assumption") or head.startswith("assumed"):
            return "assumed"
        if head.startswith("unstated"):
            return "unstated"
    if unstated or value is None:
        return "unstated"
    if has_default and _same(value, default):
        return "default"
    return "set"


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:                        # noqa: BLE001 - values that do not compare
        return False


def _says_more(note: Optional[str]) -> bool:
    """Whether a note says more than its prefix ("stated: …" does; a bare "unstated" does not)."""
    if not note:
        return False
    head, sep, rest = note.partition(":")
    return bool(sep and rest.strip())


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return str(v)


#: the unit a key's suffix names (``work_function_ev``): printed after the value, the suffix left out of the name
_SUFFIX_UNITS: Mapping[str, str] = {"_um": "µm", "_nm": "nm", "_fs": "fs", "_as": "as", "_ps": "ps", "_hz": "Hz",
                                    "_wcm2": "W/cm²", "_nj": "nJ", "_uj": "µJ", "_mj": "mJ", "_ev": "eV",
                                    "_vnm": "V/nm", "_bohr": "a.u.", "_au": "a.u."}
#: the names a few keys print under (others print their words: ``photons_per_pulse`` → "photons per pulse")
_KEY_NAMES: Mapping[str, str] = {"n_modes": "modes M", "cep": "CEP", "fwhm": "FWHM", "rel_bandwidth_fwhm":
                                 "relative bandwidth (FWHM)", "rel_bandwidth": "relative bandwidth"}


def display_key(key: str, unit: str = "") -> tuple[str, str]:
    """A scenario key as a drawing prints it, and its unit: a unit suffix moves to the unit (``spot_um`` → "spot",
    µm), the words are spaced, a few keys keep a familiar name (``n_modes`` → "modes M")."""
    name, u = str(key), str(unit or "")
    low = name.lower()
    for suffix, su in _SUFFIX_UNITS.items():
        if low.endswith(suffix) and len(name) > len(suffix):
            name, u = name[: -len(suffix)], u or su
            break
    if name in _KEY_NAMES:
        return _KEY_NAMES[name], u
    if "_" in name and not any(ch.isupper() for ch in name[1:]):       # snake case: words; R_bohr stays a symbol
        name = name.replace("_", " ")
    return name, u


class _Labels:
    """Builds the labels of one element, each with its mark and its note."""

    def __init__(self, anchor: str, notes: Mapping[str, str], unstated: Sequence[str]) -> None:
        self.anchor = anchor
        self.notes = notes
        self.unstated = set(unstated)
        self.out: list[tuple[Label, Optional[str]]] = []

    def add(self, path: str, name: str, value: Any, *, unit: str = "", default: Any = None, has_default: bool = False,
            role: str = "param", text: Optional[str] = None) -> None:
        note = self.notes.get(path)
        prov = provenance_of(note, path in self.unstated, value, default, has_default)
        if text is None:
            if prov == "unstated" and value is None:
                text = f"{name} =" if role == "param" else name
            else:
                text = f"{name} = {_fmt(value)}{(' ' + unit) if unit and value is not None else ''}" \
                    if role == "param" else name
        shown = value if isinstance(value, (int, float, str)) or value is None else _fmt(value)
        if isinstance(shown, bool):
            shown = str(shown)
        lab = Label(text=text, value=shown, unit=unit or None, source=path, provenance=prov, anchor=self.anchor,
                    role=role)  # type: ignore[arg-type]
        self.out.append((lab, typeset(note) if _says_more(note) and note else None))


def _kind_params(kinds: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    return dict((kinds.get(key) or {}).get("params", {}) or {})


def _param_labels(lab: _Labels, kinds: Mapping[str, Any], key: str, prefix: str, params: Mapping[str, Any]) -> None:
    table = _kind_params(kinds, key)
    order = list(table) + [k for k in params if k not in table]
    for name in order:
        if name not in params:
            continue
        info = table.get(name, {})
        unit = str(info.get("unit") or "")
        unit = {"um": "µm"}.get(unit, unit)
        shown, unit = display_key(name, unit)
        lab.add(f"{prefix}.params.{name}", shown, params[name], unit=unit, default=info.get("default"),
                has_default=bool(info.get("has_default", False)))


def scenario_scene(spec: Mapping[str, Any], *, unstated: Sequence[str] = (), notes: Optional[Mapping[str, str]] = None,
                   kinds: Optional[Mapping[str, Any]] = None, notes_mode: str = "numbered", conditions: bool = True,
                   title: Optional[str] = None) -> Scene:
    """The drawing of a scenario from its plain data: ``spec`` is ``Scenario.to_dict()``, ``unstated`` the dotted
    fields of ``Scenario.unstated()``, ``notes`` the note of each field (``preset_notes``), ``kinds`` the kind table
    (``{"driver/bsv": {"params": {name: {"unit", "default", "has_default"}}, "implemented": bool}, …}``).
    ``notes_mode`` is ``"numbered"`` (footnotes under the drawing) or ``"marks"`` (the marks alone)."""
    from ..utils import omega_au_to_wavelength_nm
    if notes_mode not in ("numbered", "marks"):
        raise ValueError(f"notes_mode is 'numbered' or 'marks', not {notes_mode!r}")
    notes = dict(notes or {})
    kinds = dict(kinds or {})
    drv = dict(spec["driver"])
    tgt = dict(spec["target"])
    med = spec.get("medium")
    det = spec.get("detector")
    elements: list[tuple[str, str, _Labels, dict[str, Any]]] = []     # (id, glyph, labels, extra)
    beams: list[tuple[str, str, str, str, tuple[str, ...]]] = []

    # -- the driver ---------------------------------------------------------------------------------------------------
    dkind = str(drv["kind"])
    dkey = f"driver/{dkind}"
    implemented = bool((kinds.get(dkey) or {}).get("implemented", True))
    dl = _Labels("driver", notes, unstated)
    dl.add("driver.kind", DRIVER_NAMES.get(dkind, dkind), dkind, role="name")
    if not implemented:
        dl.out.append((Label(text="described: not a library driver yet", value=None, unit=None, source="driver.kind",
                             provenance="stated", anchor="driver", role="badge"), None))
    I = drv.get("mean_intensity_wcm2")
    om = drv.get("omega_au")
    dl.add("driver.mean_intensity_wcm2", "intensity", None if I is None else float(I), unit="W/cm²")
    lam = None if om is None else float(omega_au_to_wavelength_nm(float(om)))
    dl.add("driver.omega_au", "λ", None if lam is None else float(f"{lam:.6g}"), unit="nm")
    dl.add("driver.n_cycles", "cycles", drv.get("n_cycles"), default=8.0, has_default=True)
    dl.add("driver.cep", "CEP", drv.get("cep"), default=0.0, has_default=True)
    dparams = dict(drv.get("params") or {})
    if dkind == "pump_plus_bsv_seed":                    # two drivers merging on the target
        sl = _Labels("seed", notes, unstated)
        sl.add("driver.kind", "BSV seed", dkind, role="name", text="BSV seed")
        _param_labels(sl, kinds, dkey, "driver", dparams)
        elements.append(("driver", DRIVER_GLYPHS[dkind], dl, {}))
        elements.append(("seed", "bsv_source", sl, {}))
        sources: list[tuple[str, tuple[str, ...]]] = [("driver", ("driver",)), ("seed", ("quantum",))]
    else:
        _param_labels(dl, kinds, dkey, "driver", dparams)
        elements.append(("driver", DRIVER_GLYPHS.get(dkind, "laser_pulse"), dl, {}))
        sources = [("driver", ("driver", "field2") if dkind in TWO_COLOUR else ("driver",))]
    drive_roles = tuple(dict.fromkeys(r for _, rr in sources for r in rr))

    # -- the target in its medium -------------------------------------------------------------------------------------
    tkey = f"target/{tgt['kind']}/{tgt.get('model', 'sfa')}"
    tk = f"{tgt['kind']}/{tgt.get('model', 'sfa')}"
    free = tgt["kind"] == "free_field"
    last = None
    out_roles: tuple[str, ...] = drive_roles
    if free:                                            # no emitter: the beam passes on; the target's notes stay
        fl = _Labels("target", notes, unstated)
        fl.add("target.kind", "free field", tgt["kind"], role="name", text="free field")
        fl.add("target.species", "species", tgt.get("species"))
        fl.add("target.model", "model", tgt.get("model"))
        if "medium" in notes:
            note: Optional[str] = notes["medium"]
            prov = provenance_of(note, False, None, None, False)
            fl.out.append((Label(text="no macroscopic medium" if prov != "unstated" else "macroscopic medium =",
                                 value=None, unit=None, source="scenario.medium", provenance=prov, anchor="target",
                                 role="param"), note if _says_more(note) else None))
        elements.append(("target", "pass", fl, {}))
        for sid, rr in sources:
            beams.append((sid, "out", "target", "in", rr))
        last = "target"
    else:
        tl = _Labels("target", notes, unstated)
        tl.add("target.kind", str(tgt["kind"]), tgt["kind"], role="name")
        if tk in TARGET_BADGES:
            tl.out.append((Label(text=TARGET_BADGES[tk], value=None, unit=None, source="target.model",
                                 provenance="stated", anchor="target", role="badge"), None))
        tl.add("target.species", "species", tgt.get("species"))
        tl.add("target.model", "model", tgt.get("model"))
        _param_labels(tl, kinds, tkey, "target", dict(tgt.get("params") or {}))
        glyph = TARGET_GLYPHS.get(tk, "atom")
        extra: dict[str, Any] = {}
        if med is not None:
            mkind = str(med["kind"])
            tl.add("medium.kind", "medium", mkind)
            # a medium's parameter that repeats the target's (the same name and value: a film's thickness) is printed
            # once, the target's
            tparams = dict(tgt.get("params") or {})
            mparams = {k: v for k, v in dict(med.get("params") or {}).items() if not (k in tparams and tparams[k] == v)}
            _param_labels(tl, kinds, f"medium/{mkind}", "medium", mparams)
            extra["micro"] = glyph
            glyph = MEDIUM_GLYPHS.get(mkind, "gas_jet")
        elif "medium" in notes:
            note = notes["medium"]
            prov = provenance_of(note, False, None, None, False)
            text = "macroscopic medium =" if prov == "unstated" else "no macroscopic medium"
            tl.out.append((Label(text=text, value=None, unit=None, source="scenario.medium", provenance=prov,
                                 anchor="target", role="param"), note if _says_more(note) else None))
        if glyph == "molecule" and str(dict(tgt.get("params") or {}).get("alignment", "parallel")) == "parallel":
            # the molecular axis along the field, which is transverse to the beam:
            # the glyph turned by 90°, its box with it, and its ports moved so that the beam still runs through
            extra["angle"] = 90.0
            extra["ports"] = {"in": ((0.0, 0.5), -90.0), "out": ((0.0, -0.5), -90.0)}
        if glyph == "molecule":
            # the orientation the kind allows: its alignment parameter's own words
            doc = str((((kinds.get(tkey) or {}).get("params") or {}).get("alignment") or {}).get("doc") or "")
            align = str(dict(tgt.get("params") or {}).get("alignment", "parallel"))
            if doc:
                # marked as the record marks it (its note's prefix: an assumption, stated), else set or default
                note = notes.get("target.params.alignment")
                prov = provenance_of(note, False, align, "parallel", True)
                tl.out.append((Label(text=f"orientation: {align}, {doc}", value=align, unit=None,
                                     source="target.params.alignment", provenance=prov, anchor="target",
                                     role="note"), None))
        elements.append(("target", glyph, tl, extra))
        for sid, rr in sources:
            beams.append((sid, "out", "target", "in", rr))
        last = "target"
        out_roles = ("electron",) if tgt["kind"] == "tip" else tuple(dict.fromkeys(drive_roles + ("harmonic",)))

    # -- the detector -------------------------------------------------------------------------------------------------
    xl = _Labels("detector", notes, unstated)
    if det is not None:
        xkind = str(det["kind"])
        xl.add("detector.kind", xkind.replace("_", " "), xkind, role="name")
        _param_labels(xl, kinds, f"detector/{xkind}", "detector", dict(det.get("params") or {}))
        elements.append(("detector", DETECTOR_GLYPHS.get(xkind, "photodiode"), xl, {}))
    else:
        note = notes.get("detector")
        xl.out.append((Label(text="detector", value=None, unit=None, source="scenario.detector",
                             provenance=provenance_of(note, True, None, None, False) if note else "unstated",
                             anchor="detector", role="name"), note if _says_more(note) else None))
        elements.append(("detector", "placeholder", xl, {"look": "placeholder"}))
    if last is None:
        for sid, rr in sources:
            beams.append((sid, "out", "detector", "in", rr))
    else:
        beams.append((last, "out", "detector", "in", out_roles))

    # -- the conditions -----------------------------------------------------------------------------------------------
    conds = dict(spec.get("conditions") or {})
    if conditions and conds:
        cl = _Labels("conditions", notes, unstated)
        cl.out.append((Label(text="conditions", value=None, unit=None, source="conditions", provenance="stated",
                             anchor="conditions", role="name"), None))
        for k, v in conds.items():
            shown, unit = display_key(k)
            cl.add(f"conditions.{k}", shown, tuple(v) if isinstance(v, list) else v, unit=unit)
        elements.append(("conditions", "table", cl, {}))

    # -- footnotes, in reading order ----------------------------------------------------------------------------------
    footnotes: list[str] = []
    number: dict[tuple[str, str], int] = {}
    els: list[Element] = []
    for eid, glyph, lab, extra in elements:
        labels = []
        for lab_, fnote in lab.out:
            if fnote is not None and notes_mode == "numbered":
                key = (str(lab_.source), fnote)             # one footnote per field, however many labels show it
                if key not in number:
                    footnotes.append(fnote)
                    number[key] = len(footnotes)
                lab_ = dataclasses.replace(lab_, note=number[key])
            labels.append(lab_)
        els.append(Element(id=eid, glyph=glyph, labels=tuple(labels), look=extra.get("look", "normal"),
                           params=dict(extra.get("params") or {}), angle=float(extra.get("angle", 0.0)),
                           ports=dict(extra.get("ports") or {})))
        if "micro" in extra:
            els.append(Element(id=f"{eid}_micro", glyph=extra["micro"], size=0.42))
    scene_beams = tuple(Beam(src=(a, ap), dst=(b, bp), carries=r)  # type: ignore[arg-type]
                        for a, ap, b, bp, rr in beams for r in rr)
    counts = {p: sum(1 for e in els for lab in e.labels if lab.provenance == p and lab.role == "param")
              for p in ("stated", "assumed", "derived", "unstated")}
    name = str(spec.get("label") or "")
    # the driver as drawn: a pump seeded by BSV is both
    dname = "coherent pump + BSV seed" if dkind == "pump_plus_bsv_seed" else DRIVER_NAMES.get(dkind, dkind)
    desc = (f"The scenario {name or 'drawn'}: {dname} → "
            f"{'the free field' if free else tgt['kind']} → {'a detector' if det else 'an unstated detector'}; "
            f"{counts['stated']} values stated, {counts['assumed']} assumed, {counts['derived']} derived, "
            f"{counts['unstated']} unstated.")
    title_ = title if title is not None else (name or None)
    scene = Scene(elements=tuple(els), beams=scene_beams, layout="beamline",
                  title=typeset(title_) if title_ else title_, description=desc, footnotes=tuple(footnotes),
                  legend=tuple(r for r in ("driver", "field2", "harmonic", "electron", "quantum")
                               if any(b.carries == r for b in scene_beams)))
    return _place(scene)


def _place(scene: Scene) -> Scene:
    """Lay the drawing out: the beam path left to right, the medium's microscopic glyph inside its macroscopic one,
    the conditions table under the path."""
    from .glyphs import element_box, glyph_info
    from .layout import layout_beamline
    path = [e for e in scene.elements if not e.id.endswith("_micro") and e.id != "conditions"]
    laid = layout_beamline(dataclasses.replace(scene, elements=tuple(path)), gap=SCENARIO_GAP)
    pos = {e.id: e for e in laid.elements}
    out = []
    for e in scene.elements:
        if e.id in pos:
            out.append(pos[e.id])
        elif e.id.endswith("_micro"):
            host = pos[e.id[:-len("_micro")]]
            assert host.at is not None
            w, h = glyph_info(host.glyph).box
            out.append(dataclasses.replace(e, at=(host.at[0] + 0.32 * w, host.at[1] - 0.3 * h)))
        else:                                           # the conditions: under the path, at its left
            boxes = [element_box(glyph_info(p.glyph), p.at, p.size, p.angle, p.mirror) for p in laid.elements
                     if p.at is not None]
            n_lab = max((len(p.labels) for p in laid.elements), default=1)
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes) - 0.4 - 0.21 * n_lab
            out.append(dataclasses.replace(e, at=(x0 + 0.3, y0)))
    return dataclasses.replace(scene, elements=tuple(out))
