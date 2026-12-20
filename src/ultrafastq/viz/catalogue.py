# SPDX-License-Identifier: MIT
"""What a setup can hold, and the setups the library names:
:func:`list_setups`.

Every drawable part of a setup has an entry: each library class the adapters draw (``element``), the sources the
library models with functions and a state as a source (``source``, :mod:`ultrafastq.viz.sources`), the optics the
library does not model (``optics``, :mod:`ultrafastq.viz.optics`), elements the tutorials draw as modelled by a library
function (``modelled``, :func:`ultrafastq.viz.modelled`), the fourteen setup schematics drawn as compositions
(``named``) and the ten scenario presets (``preset``). An entry carries the code that draws it, which the gallery
prints and runs (:mod:`ultrafastq.viz.snippets`), and the tutorial notebooks that draw it, read from their stored
figure records (:mod:`ultrafastq.viz.drawn_in`).

The visual layer imports no layer-4 package, so the presets are named in a static table (:data:`PRESETS`), which a
test that may import :mod:`ultrafastq.scenario` holds to the registered presets. Listing builds no library object and
draws nothing: an entry's code runs only when it is drawn.

>>> from ultrafastq import viz
>>> [e.name for e in viz.list_setups(kind="preset")][:3]
['heimerl2024', 'heimerl2025', 'kern2026']
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping, Optional

__all__ = ["SetupEntry", "list_setups", "SETUP_KINDS", "PRESETS", "SOURCE_CODE", "OPTICS_CODE", "MODELLED_CODE",
           "CARD_RELEASES", "element_code"]

SetupKind = Literal["element", "source", "optics", "modelled", "named", "preset"]
#: the kinds of entry, in the order the gallery shows them
SETUP_KINDS: tuple[str, ...] = ("element", "source", "optics", "modelled", "named", "preset")

#: the ten scenario presets, each drawn by ``Scenario.preset(name).draw()``
PRESETS: tuple[str, ...] = ("heimerl2024", "heimerl2025", "kern2026", "lemieux2025", "argon-bsv",
                            "h2plus-bsv", "rasputnyi2024-LN", "rasputnyi2024-aSi", "spasibko2017", "theidel2024")

#: the sources the library models with functions, and a state as a source: name -> (code, the version that added it)
SOURCE_CODE: Mapping[str, tuple[str, str]] = MappingProxyType({
    "pdc": ("viz.draw(viz.sources.pdc(gain=1.2))", "2.31.0"),
    "xray_pairs": ("viz.draw(viz.sources.xray_pairs(gain=0.1))", "2.31.0"),
    "fel": ('viz.draw(viz.sources.fel("sase", mean_photons=50, n_longitudinal_modes=4))', "2.31.0"),
    "state": ("from ultrafastq.states import GaussianState\n\n"
              "viz.draw(viz.sources.state(GaussianState.squeezed_vacuum(0.8)))", "2.35.0"),
})

#: the twenty optics the library does not model (drawn grey, marked °): name -> code
OPTICS_CODE: Mapping[str, str] = MappingProxyType({
    "focus": "viz.draw(viz.optics.focus(f_mm=500))",
    "lens": "viz.draw(viz.optics.lens(f_mm=100))",
    "flat_mirror": "viz.draw(viz.optics.flat_mirror())",
    "curved_mirror": "viz.draw(viz.optics.curved_mirror(f_mm=250))",
    "beam_splitter": "viz.draw(viz.optics.beam_splitter(ratio=0.3))",
    "dichroic_mirror": 'viz.draw(viz.optics.dichroic_mirror(reflects=("harmonic",)))',
    "filter": 'viz.draw(viz.optics.filter("Al", blocks=("driver",)))',
    "delay_stage": 'viz.draw(viz.optics.delay_stage(label="τ"))',
    "iris": "viz.draw(viz.optics.iris())",
    "half_wave_plate": "viz.draw(viz.optics.half_wave_plate(angle=22.5))",
    "quarter_wave_plate": "viz.draw(viz.optics.quarter_wave_plate(angle=45))",
    "polarizer": "viz.draw(viz.optics.polarizer(angle=0.0))",
    "grating": "viz.draw(viz.optics.grating())",
    "prism": "viz.draw(viz.optics.prism())",
    "fibre": "viz.draw(viz.optics.fibre())",
    "cavity": ('emitter = viz.optics.element("emitter", glyph="atom", takes=("driver",), gives=("harmonic",))\n'
               'viz.draw(viz.optics.cavity(emitter, label="enhancement cavity"))'),
    "slm": 'viz.draw(viz.optics.slm(label="object T(x)"))',
    "photodiode": 'viz.draw(viz.optics.photodiode(label="bucket detector"))',
    "beam_dump": "viz.draw(viz.optics.beam_dump())",
    "element": ('viz.draw(viz.optics.element("pair medium", glyph="gas_jet", takes=("driver",), gives=("quantum",),\n'
                '                             outputs=2))'),
})

#: twelve elements the tutorials draw as modelled by a library function, each as its notebook writes it: name -> (the
#: notebook, the element's code)
MODELLED_CODE: Mapping[str, tuple[str, str]] = MappingProxyType({
    "kerr_medium": ("0.15", '''\
kerr = viz.modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
                    takes=("driver",), gives=("same",), kerr_gamma=0.1807)
viz.draw(kerr)'''),
    "chi2_crystal": ("1.3", '''\
crystal = viz.modelled("χ(2) crystal", by="ultrafastq.bsv_source.gain_dependent_modes", glyph="thick_crystal",
                       takes=("driver",), gives=("quantum",), gvm=3.0, pump_width=1.0, n_z=30)
viz.draw(crystal)'''),
    "click_detectors": ("2.10", '''\
clicks = viz.modelled("8 click detectors", by="ultrafastq.hhg_click_statistics.click_histogram", glyph="spad_array",
                      takes=("quantum",), gives=("signal",), n_detectors=8, efficiency=1.0)
viz.draw(clicks)'''),
    "eo_crystal": ("3.7", '''\
eo = viz.modelled("EO crystal", by="ultrafastq.atto_interferometry.eos_sampling_variance", glyph="eo_crystal",
                  takes=("driver", "quantum"), gives=("driver",), length="7 µm", waist="3 µm")
viz.draw(eo)'''),
    "seeded_fel": ("3.12", '''\
fel = viz.modelled("seeded FEL", by="ultrafastq.atto_interferometry.dressed_ion_entanglement.fermi_entanglement",
                   glyph="fel_undulator", gives=("harmonic",), intensity="1.25e13 W/cm²", duration="50 fs")
viz.draw(fel)'''),
    "rice_mele_chain": ("4.2", '''\
chain = viz.modelled("Rice-Mele chain", by="ultrafastq.solids.sbe_velocity_gauge", glyph="lattice_chain",
                     takes=("driver",), gives=("same", "harmonic"), n_k=96, gap="1.96-4.65 eV")
viz.draw(chain)'''),
    "argon_jet": ("5.2", '''\
jet = viz.modelled("argon jet", by="ultrafastq.propagation.harmonic_rz.macroscopic_hhg", glyph="gas_jet",
                   takes=("driver",), gives=("same", "harmonic"), length="0.5 mm", pressure="50 mbar",
                   position="−z_R to +z_R")
viz.draw(jet)'''),
    "noiseless_amplifier": ("5.9", '''\
amplifier = viz.modelled("heralded noiseless amplifier", by="ultrafastq.channels.recovery", glyph="su11_amplifier",
                         takes=("quantum",), gives=("same",), gain="1 to 3.3", operation="g^n̂, on success only",
                         success="g^(−2N) at the photon cutoff N")
viz.draw(amplifier)'''),
    "near_field": ("8.1", '''\
near = viz.modelled("near field", by="ultrafastq.dynamics.pinem_amplitudes", glyph="near_field_structure",
                    takes=("electron", "driver"), gives=("electron",), g=2.0, n_max=30)
viz.draw(near)'''),
    "nuclear_cavity_eit": ("8.13", '''\
film = viz.modelled("thin-film cavity, two ensembles", by="ultrafastq.xray_qo.nuclear_eit_spectrum",
                    glyph="nuclear_film", takes=("harmonic",), gives=("harmonic",), n_nuclei=1e4, g=0.3,
                    kappa=500.0, control_coupling="0.5 to 6")
viz.draw(film)'''),
    "chiral_gas": ("9.4", '''\
gas = viz.modelled("one enantiomer", by="ultrafastq.structured_light.chiral_hhg_symmetry.forbidden_amplitude",
                   glyph="chiral_medium", takes=("driver", "field2"), gives=("harmonic",), enantiomeric_excess=1.0)
viz.draw(gas)'''),
    "tsurff_sphere": ("10.3", '''\
sphere = viz.modelled("tSURFF sphere, R = 32 a.u.", by="ultrafastq.tdse3d.tsurff_spectrum", glyph="vmi",
                      takes=("electron",), gives=("signal",), post_time="150 a.u.", n_theta=16)
viz.draw(sphere)'''),
})

#: the version that first drew a library class's card, for the cards that :data:`DEFAULT_CARD_RELEASE` did not draw
CARD_RELEASES: Mapping[str, frozenset[str]] = MappingProxyType({
    "2.30.0": frozenset({
        "ultrafastq.drivers.sources.CoherentDriver", "ultrafastq.drivers.sources.BSVDriver",
        "ultrafastq.media.targets.GasJet", "ultrafastq.measure.detectors.Spectrometer",
        "ultrafastq.states.core.GaussianState"}),
    "2.35.0": frozenset({
        "ultrafastq.atto_interferometry.eos_detection.BalancedDetector",
        "ultrafastq.manybody.molecular_channels.MolecularChannels",
        "ultrafastq.manybody.molecular_channels.SingleCentreHF", "ultrafastq.manybody.tdcasscf.TDCASSCF",
        "ultrafastq.manybody.tdcis.TDCIS", "ultrafastq.manybody.tdcis_vector.VectorTDCIS",
        "ultrafastq.manybody.vibronic.VibronicModel", "ultrafastq.povm.electron_spectrometer.ElectronSpectrometer",
        "ultrafastq.propagation.maxwell_bloch.MaxwellBlochMedium",
        "ultrafastq.qed.conditioning.CoherentSuperposition", "ultrafastq.qedhhg.cylindrical.CylindricalAtom",
        "ultrafastq.qedhhg.mode_chain.MultimodeQEDChain", "ultrafastq.sources.collective.CollectiveSource",
        "ultrafastq.states.protocol.Moments", "ultrafastq.tdse3d.fedvr.TDSE3DFEDVR",
        "ultrafastq.tdse3d.irecs.ECSVelocityAtom", "ultrafastq.tdse3d.nondipole3d.NondipoleAtom",
        "ultrafastq.tdse3d.polarized.BicircularPulse", "ultrafastq.tdse3d.polarized.PolarizedAtom",
        "ultrafastq.tdse3d.polarized.PolarizedPulse", "ultrafastq.tdse3d.polarized.TwoColourVectorPulse",
        "ultrafastq.tdse3d.pulses.FlatTopPulse", "ultrafastq.tdse3d.pulses.LibraryPulse",
        "ultrafastq.tdse3d.pulses.TwoColourPulse", "ultrafastq.tdse3d.solver.TDSE3D",
        "ultrafastq.theory.bloch_quantum_optics.MidInfraredPulse", "ultrafastq.theory.harmonic_state.HarmonicMixture",
        "ultrafastq.theory.hubbard_hhg.HubbardHHG"}),
})
#: the version that first drew every other library card
DEFAULT_CARD_RELEASE = "2.31.0"


@dataclass(frozen=True)
class SetupEntry:
    """A drawable part of a setup, or a setup the library names.

    ``name`` is unique within its kind: a class's name for an element, the function's for a source or an optics
    element (``"pdc"``, ``"focus"``), a short name for a modelled element, a schematic's or a preset's name. ``kind``
    is one of :data:`SETUP_KINDS`; ``target`` what the entry draws (a class's dotted path, ``viz.sources.pdc``,
    ``viz.optics.focus``, the modelling function's dotted path, ``viz.show_schematic("hom")``,
    ``Scenario.preset("spasibko2017")``); ``glyph`` its glyph, when the entry names one (``"xray_source+pdc_crystal"``
    for two); ``family`` the family of cards it belongs to (``drivers``, ``media``, ``detectors``, ``channels``,
    ``sources``, ``states``, ``optics``, ``modelled``, ``setups``, ``presets``); ``example`` the code that draws it,
    run by the gallery after ``import numpy as np`` and ``from ultrafastq import viz``; ``release`` the version that
    first drew it (empty for a plugin's card); ``notebooks`` the tutorial notebooks that draw it
    (``"5.2"``: chapter 5, notebook 2), from their stored figure records."""

    name: str
    kind: SetupKind
    target: str
    glyph: str
    family: str
    example: str
    release: str
    notebooks: tuple[str, ...] = ()


# ---------------------------------------------------------------------------------------------------------------------
# an adapter's example expression, written as a user imports and calls it
# ---------------------------------------------------------------------------------------------------------------------

_PACKAGE = Path(__file__).resolve().parents[1]          # the ultrafastq package directory
#: the width a call is wrapped at
WIDTH = 110


def _is_module(parts: list[str]) -> bool:
    base = _PACKAGE.joinpath(*parts)
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _chain(node: ast.AST) -> list[ast.AST]:
    """The nodes of a dotted name, the name first (``a.b.c``: the name ``a``, then ``a.b``, then ``a.b.c``); empty
    when the chain does not start at a name."""
    out: list[ast.AST] = []
    while isinstance(node, ast.Attribute):
        out.append(node)
        node = node.value
    if not isinstance(node, ast.Name):
        return []
    out.append(node)
    return out[::-1]


def _offsets(src: str) -> list[int]:
    starts, total = [], 0
    for line in src.splitlines(keepends=True):
        starts.append(total)
        total += len(line)
    return starts


def _span(node: ast.AST, starts: list[int]) -> tuple[int, int]:
    return (starts[node.lineno - 1] + node.col_offset,                              # type: ignore[attr-defined]
            starts[node.end_lineno - 1] + node.end_col_offset)                      # type: ignore[attr-defined]


def _pack(head: str, args: list[str], tail: str, width: int = WIDTH) -> str:
    """``head``, the arguments and ``tail`` on one line, or wrapped at the arguments, aligned after ``head``."""
    one = head + ", ".join(args) + tail
    if len(one) <= width or not args:
        return one
    lines, line = [], head
    for i, a in enumerate(args):
        piece = a + (", " if i < len(args) - 1 else tail)
        if line != head and len(line) + len(piece.rstrip()) > width:
            lines.append(line.rstrip())
            line = " " * len(head)
        line += piece
    lines.append(line)
    return "\n".join(lines)


def element_code(expression: str) -> str:
    """The code that draws an adapter's example (``"media.GasJet(Ip=0.579)"``), as a user writes it::

        from ultrafastq.media import GasJet

        viz.draw(GasJet(Ip=0.579))

    Each name the expression reaches through a library namespace (``media.GasJet``, ``tdse3d.pulses.TwoColourPulse``,
    ``solids.sellmeier.LINBO3_E_ZELMON``) is imported from its module, and a helper of
    :mod:`ultrafastq.viz.adapters.examples` (which builds a small engine) from there. The expression's own text is
    kept, so the code builds exactly the registered example; a call longer than a line is wrapped at its arguments."""
    from .adapters.examples import NAMESPACES
    roots = set(NAMESPACES) | {"examples"}
    tree = ast.parse(expression, mode="exec")
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        raise ValueError(f"element_code: an example ends in the expression of its object: {expression!r}")
    starts = _offsets(expression)
    edits: list[tuple[int, int, str]] = []
    imports: dict[str, set[str]] = {}
    bound: dict[str, str] = {}
    seen: set[int] = set()
    for node in ast.walk(tree):
        nodes = _chain(node)
        if len(nodes) < 2 or id(node) in seen or nodes[0].id not in roots:          # type: ignore[attr-defined]
            continue
        seen.update(id(n) for n in nodes)
        names = [nodes[0].id] + [n.attr for n in nodes[1:]]                         # type: ignore[attr-defined]
        module = ["viz", "adapters", "examples"] if names[0] == "examples" else [names[0]]
        i = 1
        while i < len(names) - 1 and _is_module(module + [names[i]]):
            module.append(names[i])
            i += 1
        dotted, name = "ultrafastq." + ".".join(module), names[i]
        if bound.setdefault(name, dotted) != dotted:
            raise ValueError(f"element_code: {name} would be imported from {bound[name]} and from {dotted}")
        imports.setdefault(dotted, set()).add(name)
        a, b = _span(nodes[i], starts)
        edits.append((a, b, name))
    text = expression
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    head = "\n".join(f"from {m} import {', '.join(sorted(ns))}" for m, ns in sorted(imports.items()))
    body = ast.parse(text, mode="exec").body
    last = body[-1]
    steps = text[:_span(last, _offsets(text))[0]].rstrip() if len(body) > 1 else ""    # the statements before it
    call = last.value                                                                   # type: ignore[attr-defined]
    if isinstance(call, ast.Call):
        seg = [ast.get_source_segment(text, x) or ast.unparse(x) for x in call.args]
        seg += [(f"{k.arg}=" if k.arg else "**") + (ast.get_source_segment(text, k.value) or ast.unparse(k.value))
                for k in call.keywords]
        line = _pack(f"viz.draw({ast.get_source_segment(text, call.func)}(", seg, "))")
    else:
        line = f"viz.draw({ast.get_source_segment(text, call) or ast.unparse(call)})"
    return (head + "\n\n" if head else "") + (steps + "\n" if steps else "") + line


# ---------------------------------------------------------------------------------------------------------------------
# the listing
# ---------------------------------------------------------------------------------------------------------------------

def _glyph_of(spec: object) -> str:
    g = getattr(spec, "glyph", None)
    if isinstance(g, str):
        return g
    if isinstance(g, tuple) and all(isinstance(x, str) for x in g):
        return "+".join(g)
    return ""


def card_release(key: str) -> str:
    """The version that first drew the card of the library class ``key`` (its dotted path)."""
    return next((r for r, keys in CARD_RELEASES.items() if key in keys), DEFAULT_CARD_RELEASE)


def _drawn_in(key: str) -> tuple[str, ...]:
    from .drawn_in import DRAWN_IN
    return tuple(DRAWN_IN.get(key, ()))


def list_setups(kind: Optional[str] = None) -> list[SetupEntry]:
    """Every drawable part of a setup and every setup the library names, or those of one ``kind`` (of
    :data:`SETUP_KINDS`), each with the code that draws it, the version that first drew it and the tutorial notebooks
    that draw it.

    The elements are the classes the adapters draw (a plugin's registered cards are listed too, with the plugin's
    example); the sources, optics and modelled elements are the visual layer's own (:mod:`viz.sources
    <ultrafastq.viz.sources>`, :mod:`viz.optics <ultrafastq.viz.optics>`, :func:`~ultrafastq.viz.modelled`); the
    named setups are the fourteen setup schematics; the presets are those of ``Scenario.preset``."""
    if kind is not None and kind not in SETUP_KINDS:
        raise ValueError(f"list_setups: kind is one of {', '.join(SETUP_KINDS)}, not {kind!r}")
    out: list[SetupEntry] = []
    if kind in (None, "element"):
        from .adapters import registry
        for key, e in registry().items():
            if key.startswith("ultrafastq.viz.") or not e.example:
                continue
            library = key.startswith("ultrafastq.")
            out.append(SetupEntry(key.rpartition(".")[2], "element", key, _glyph_of(e.spec), e.family or "cards",
                                  element_code(e.example) if library else f"viz.draw({e.example})",
                                  card_release(key) if library else "", _drawn_in(key)))
    if kind in (None, "source"):
        from .sources import _KINDS
        for name, (code, release) in SOURCE_CODE.items():
            glyph = "+".join(_KINDS[name]["glyph"]) if name in _KINDS else "phase_space_ellipse"
            out.append(SetupEntry(name, "source", f"viz.sources.{name}", glyph, "sources", code, release,
                                  _drawn_in(f"sources.{name}")))
    if kind in (None, "optics"):
        from .snippets import run_snippet
        for name, code in OPTICS_CODE.items():
            element = run_snippet(code).args[0]                 # an optics element: a drawing's data, built at once
            out.append(SetupEntry(name, "optics", f"viz.optics.{name}", element.glyph or "", "optics", code, "2.31.0",
                                  _drawn_in(f"optics.{name}")))
    if kind in (None, "modelled"):
        for name, (_nb, code) in MODELLED_CODE.items():
            call = ast.parse(code).body[0].value                                       # type: ignore[attr-defined]
            kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg in ("by", "glyph")}
            out.append(SetupEntry(name, "modelled", kw["by"], kw["glyph"], "modelled", code, "2.35.0",
                                  _drawn_in("modelled." + kw["by"].replace("ultrafastq.", "", 1))))
    if kind in (None, "named"):
        from .schematic_setups import SETUP_CODE
        for name, code in SETUP_CODE.items():
            out.append(SetupEntry(name, "named", f'viz.show_schematic("{name}")', "", "setups", code, "2.31.0",
                                  _drawn_in(f"schematic.{name}")))
    if kind in (None, "preset"):
        for name in PRESETS:
            code = f'from ultrafastq.scenario import Scenario\n\nScenario.preset("{name}").draw()'
            out.append(SetupEntry(name, "preset", f'Scenario.preset("{name}")', "", "presets", code, "2.31.0",
                                  _drawn_in(f"scenario.{name}")))
    return out

