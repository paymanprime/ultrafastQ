# SPDX-License-Identifier: MIT
"""The fourteen setup-type schematics, drawn as setups.

The elements the library models are library objects with their cards' values; everything else is a
:mod:`ultrafastq.viz.optics` element, drawn grey with the not-modelled mark. The caption under each drawing names the
functions that compute the technique: a setup is a drawing, and its beams do not say that its elements are run
together. Where an object needs a value the technique does not fix, the value is chosen for the drawing and printed as
``set`` (the coupling of ``FreeElectronCatGenerator``, which has no default).

``show_schematic(name)`` draws these compositions for the fourteen names of :data:`NAMES`. :func:`schematic_setup` gives
the :class:`~ultrafastq.viz.setup.Setup` of a name.

The ten mechanism-type schematics are drawn as computed views (:data:`MECHANISM_VIEWS`), from the library's own
functions rather than from drawn data.
:func:`schematic_mechanism_scene` gives the view's scene; a schematic drawn by two views (``phase_matching``: the
budget and the buildup) or by one view of four objects (``squeezed_drivers``) combines their panels. """

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from .setup import Setup

__all__ = ["NAMES", "TITLES", "COMPUTED_BY", "SETUP_CODE", "schematic_setup", "draw_schematic_setup", "MECHANISM_VIEWS",
           "schematic_mechanism_scene", "draw_schematic_mechanism", "combine_scenes"]

#: the titles of the schematics
TITLES: Mapping[str, str] = {
    "hhg_beamline": "HHG beamline (driver × medium × detection)",
    "homodyne": "Balanced homodyne detection",
    "hom": "Hong–Ou–Mandel interference",
    "kraken": "KRAKEN: photoelectron density-matrix tomography",
    "plasma_mirror": "Relativistic plasma mirror (ROM / CWE)",
    "plasma_fwm": "Plasma FWM: entangled photon pairs (Qu–Fisch)",
    "pinem": "PINEM: free-electron–photon interaction",
    "electron_herald_cat": "Electron-heralded photonic cat states",
    "cavity_hhg": "Cavity-embedded HHG (Pauli–Fierz)",
    "nuclear_cavity": "Nuclear cavity QED (thin-film, grazing incidence)",
    "fel_spdc": "X-ray quantum optics: FEL source + SPDC",
    "ghost_imaging": "Ghost imaging with correlated pairs",
    "squeezed_interferometer": "Squeezed-light phase sensing",
    "oam_pairs": "OAM-entangled pairs: ℓ_s + ℓ_i = q ℓ_p",
}

#: the functions that compute each technique (the caption under the drawing)
COMPUTED_BY: Mapping[str, str] = {
    "hhg_beamline": "run_experiment; Spectrometer.apply",
    "homodyne": "measure.homodyne_distribution; the POVM's probability",
    "hom": "measure.hom_coincidence",
    "kraken": "measure.kraken_signal, measure.kraken_reconstruct (from a density matrix, not from these elements)",
    "plasma_mirror": "PlasmaMirror.spectrum",
    "plasma_fwm": "PlasmaFWM.growth_rate, squeeze_parameter, pair_number",
    "pinem": "QPinemInteraction; dynamics.pinem_amplitudes",
    "electron_herald_cat": "FreeElectronCatGenerator.heralded_state",
    "cavity_hhg": "dynamics.cavity_hhg_spectrum",
    "nuclear_cavity": "xray_qo.NuclearCavity",
    "fel_spdc": "xray_qo.fel_photon_statistics (its photon-number law is explicit, so a small mean of 50 photons "
                "stands in for an XFEL pulse's 10¹¹; g⁽²⁾ = 1 + 1/M does not depend on it), xray_qo.xray_pair_source",
    "ghost_imaging": "applications.ghost_imaging (a 1-D object)",
    "squeezed_interferometer": "applications.interferometer_phase_sensitivity",
    "oam_pairs": "structured_light.oam_pair_state",
}


def _caption(name: str) -> str:
    return f"computed by {COMPUTED_BY[name]}: the drawing runs nothing"


def _composition(name: str, imports: str, body: str, call: str) -> str:
    """The code of a schematic: its imports, its parts, and the ``viz.setup`` call with the schematic's title and the
    caption that names what computes it."""
    head = (imports.strip() + "\n\n") if imports.strip() else ""
    parts = (body.strip() + "\n") if body.strip() else ""
    def q(text: str) -> str:
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return (f"{head}{parts}viz.setup({call},\n          title={q(TITLES[name])},\n"
            f"          caption={q(_caption(name))})")


#: the code of each of the fourteen setups: the composition, as the gallery prints and draws it and
#: as :func:`schematic_setup` runs it (``ultrafastq.viz.snippets``)
SETUP_CODE: Mapping[str, str] = {
    "hhg_beamline": _composition(
        "hhg_beamline", """from ultrafastq.drivers import CoherentDriver
from ultrafastq.measure import Spectrometer
from ultrafastq.media import GasJet""", "",
        'CoherentDriver(), viz.optics.focus(), GasJet(Ip=0.579), viz.optics.filter("Al", blocks=("driver",)),\n'
        '          Spectrometer()'),
    "homodyne": _composition(
        "homodyne", """from ultrafastq import povm
from ultrafastq.drivers import CoherentDriver""",
        'signal = viz.optics.element("signal: harmonic mode", glyph="harmonic_comb", gives=("harmonic",))',
        '(signal, CoherentDriver(name="local oscillator")), povm.from_homodyne(theta=0.0)'),
    "hom": _composition(
        "hom", "from ultrafastq.measure import ClickDetector",
        """a = viz.optics.element("photon a", glyph="photon", gives=("quantum",))
b = viz.arm(viz.optics.element("photon b", glyph="photon", gives=("quantum",)), viz.optics.delay_stage(label="τ"))""",
        '(a, b), viz.optics.beam_splitter(), [viz.arm(ClickDetector()), viz.arm(ClickDetector())],\n'
        '          viz.optics.element("coincidences: dip at τ = 0", takes=("signal",))'),
    "kraken": _composition(
        "kraken", "",
        """xuv = viz.optics.element("attosecond XUV pulse", glyph="attosecond_pulse", gives=("harmonic",))
ir = viz.optics.element("bichromatic IR ω ± δω/2, delay τ", glyph="two_colour_pulse", gives=("driver", "field2"))
target = viz.optics.element("atomic target", glyph="atom", takes=("photons",), gives=("electron",))
mbes = viz.optics.element("electron spectrometer (MBES)", glyph="electron_tof", takes=("electron",),
                          gives=("signal",))""",
        "(xuv, ir), target, mbes"),
    "plasma_mirror": _composition(
        "plasma_mirror", """from ultrafastq.drivers import CoherentDriver
from ultrafastq.media import PlasmaMirror""", "",
        'CoherentDriver(), PlasmaMirror(), viz.arm(name="reflected attosecond train")'),
    "plasma_fwm": _composition(
        "plasma_fwm", "from ultrafastq.media import PlasmaFWM",
        """p1 = viz.optics.element("pump ω₁", glyph="laser_pulse", gives=("driver",))
p2 = viz.optics.element("pump ω₂", glyph="laser_pulse", gives=("field2",))""",
        '(p1, p2), PlasmaFWM(), [viz.arm(name="signal"), viz.arm(name="idler")]'),
    "pinem": _composition(
        "pinem", """from ultrafastq.drivers import CoherentDriver
from ultrafastq.dynamics import QPinemInteraction""",
        """beam = viz.optics.element("electron beam", glyph="electron_gun", gives=("electron",))
spectrometer = viz.optics.element("electron spectrometer", glyph="electron_tof", takes=("electron",),
                                  gives=("signal",))""",
        '(beam, CoherentDriver(name="drive |β⟩")), QPinemInteraction(g=0.9),\n'
        '          viz.optics.dichroic_mirror(reflects=("quantum",)), [viz.arm(spectrometer), viz.arm(name="photon mode")]'),
    "electron_herald_cat": _composition(
        "electron_herald_cat", "from ultrafastq.dynamics import FreeElectronCatGenerator",
        """comb = viz.optics.element("shaped electron comb |−1⟩ + |+1⟩", glyph="electron_gun", gives=("electron",))
herald = viz.optics.element("electron spectrometer: herald sideband k", glyph="electron_tof", takes=("electron",),
                            gives=("signal",))
cat = viz.optics.element("photonic cat", glyph="photon", takes=("quantum",))""",
        "comb, FreeElectronCatGenerator(g=1.0), [viz.arm(herald), viz.arm(cat)]"),
    "cavity_hhg": _composition(
        "cavity_hhg", "from ultrafastq.drivers import CoherentDriver",
        'emitter = viz.optics.element("emitter", glyph="atom", takes=("driver",), gives=("harmonic",))',
        'CoherentDriver(name="drive E(t)"), viz.optics.cavity(emitter, label="cavity mode ω_c, coupling g"),\n'
        '          viz.arm(name="loss κ")'),
    "nuclear_cavity": _composition(
        "nuclear_cavity", "from ultrafastq.xray_qo import NuclearCavity",
        'xin = viz.optics.element("X-ray in", glyph="xray_source", gives=("harmonic",))',
        'xin, NuclearCavity(), viz.arm(name="reflected X-rays")'),
    "fel_spdc": _composition(
        "fel_spdc", "",
        'beam = viz.optics.element("electron beam", glyph="electron_gun", gives=("electron",))',
        'beam, viz.sources.fel("sase", mean_photons=50, n_longitudinal_modes=4), viz.sources.xray_pairs(gain=0.1),\n'
        '          [viz.arm(name="signal ω_s"), viz.arm(name="idler ω_i")]'),
    "ghost_imaging": _composition(
        "ghost_imaging", "from ultrafastq.measure import EMCCDModel, PixelGrid",
        """pairs = viz.optics.element("pair source (SPDC / SFPG / plasma FWM)", glyph="pdc_crystal", gives=("quantum",),
                           outputs=2)
bucket = viz.arm(viz.optics.slm(label="object T(x)"), viz.optics.photodiode(label="bucket detector"))
camera = viz.arm(EMCCDModel(grid=PixelGrid(shape=(64,))))""",
        'pairs, [bucket, camera], viz.optics.element("G(x) = ⟨b 1ₓ⟩ − ⟨b⟩⟨1ₓ⟩", takes=("signal",))'),
    "squeezed_interferometer": _composition(
        "squeezed_interferometer", "from ultrafastq.drivers import CoherentDriver",
        """squeezed = viz.optics.element("squeezed vacuum (harmonic / plasma)", glyph="phase_space_ellipse",
                              gives=("quantum",))""",
        '(CoherentDriver(name="carrier |α⟩"), squeezed), viz.optics.beam_splitter(),\n'
        '          [viz.arm(viz.optics.delay_stage(label="φ")), viz.arm()],\n'
        '          viz.optics.beam_splitter(), [viz.arm(viz.optics.photodiode()), viz.arm(viz.optics.photodiode())],\n'
        '          viz.optics.element("intensity difference: Δφ = e^(−r)/|α|", takes=("signal",))'),
    "oam_pairs": _composition(
        "oam_pairs", """from ultrafastq import povm
from ultrafastq.modes import Mode""",
        """pump = viz.optics.element("vortex pump, ℓ_p per photon", glyph="helical_wavefront", gives=("driver",))
medium = viz.optics.element("pair medium", glyph="gas_jet", takes=("driver",), gives=("quantum",), outputs=2)
ports = tuple(Mode("oam", ell) for ell in range(-3, 4))""",
        "pump, medium, [viz.arm(povm.from_mode_sorter(ports)), viz.arm(povm.from_mode_sorter(ports))]"),
}

#: the fourteen setup-type names, drawn as setups
NAMES: tuple[str, ...] = tuple(SETUP_CODE)


def schematic_setup(name: str) -> "Setup":
    """The setup that redraws the schematic ``name`` (one of :data:`NAMES`): its code (:data:`SETUP_CODE`), run."""
    if name not in SETUP_CODE:
        raise KeyError(f"{name!r} is not a setup schematic; the setup schematics are {', '.join(NAMES)}")
    from .snippets import run_snippet
    return run_snippet(SETUP_CODE[name]).result()  # type: ignore[no-any-return]


def draw_schematic_setup(name: str, ax: Optional["Axes"] = None, *, theme: Optional[str] = None) -> "Axes":
    """Draw the schematic ``name``; returns the axes (titled by :data:`TITLES`)."""
    return schematic_setup(name).draw(ax, theme=theme)


def _object_classes(name: str) -> list[str]:
    """The library classes a composition places (``tests/test_viz_schematic_setups.py`` compares them with its table)."""
    from .optics import OpticsElement
    from .setup import Arm

    out: list[str] = []

    def walk(part: Any) -> None:
        if isinstance(part, (list, tuple)):
            for p in part:
                walk(p)
        elif isinstance(part, Arm):
            for p in part.parts:
                walk(p)
        elif isinstance(part, OpticsElement):
            for p in part.inner:
                walk(p)
        else:
            out.append(type(part).__name__)

    walk(schematic_setup(name).parts)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the mechanism-type schematics drawn as computed views
# ---------------------------------------------------------------------------------------------------------------------

#: the ten mechanism-type schematics drawn as computed views: name → the views (with their object, if any)
MECHANISM_VIEWS: Mapping[str, tuple[str, ...]] = {
    "three_step": ("three_step",),
    "quantum_ensemble": ("intensity_ensemble",),
    "squeezed_drivers": ("phase_space",),
    "qed_conditioning": ("conditioning",),
    "rabbitt": ("rabbitt_paths",),
    "sbe_bands": ("band_transitions",),
    "hubbard_chain": ("hubbard_doublon",),
    "sfpg": ("pair_generation",),
    "energy_ladder": ("squeeze_buildup",),
    "phase_matching": ("phase_matching", "buildup"),
}

#: the drivers whose phase space ``squeezed_drivers`` draws (four ellipses)
SQUEEZED_DRIVERS: tuple[str, ...] = ("CoherentDriver", "AmplitudeSqueezedDriver", "PhaseSqueezedDriver", "BSVDriver")
SQUEEZED_NAMES: tuple[str, ...] = ("coherent", "amplitude-squeezed", "phase-squeezed", "bright squeezed vacuum")


def combine_scenes(scenes: Any, title: str, *, ncols: int = 2, names: Optional[Sequence[str]] = None) -> Any:
    """One mechanism scene from several: their panels (ids made unique), their parameters, one validity (the models
    joined, every check, the worst status) and one caption. With ``names`` (one per scene), each panel's title starts
    with its scene's name, and a parameter that differs between the scenes is printed with the name of its scene."""
    from .mechanisms.validity import validity
    from .scene import Graph, LevelScheme, MechanismScene, Plot

    panels: list[Any] = []
    params: list[Any] = []
    checks: list[Any] = []
    models: list[str] = []
    used: list[str] = []
    statuses: list[str] = []
    from dataclasses import replace as _replace
    scenes = list(scenes)
    if names is not None and len(names) != len(scenes):
        raise ValueError(f"combine_scenes: {len(names)} names for {len(scenes)} scenes")
    texts = [{lab.text for lab in sc.parameters} for sc in scenes]
    for k, sc in enumerate(scenes):
        name = names[k] if names is not None else None
        for p in sc.panels:
            if isinstance(p, (Plot, LevelScheme, Graph)):
                p = _replace(p, id=f"{p.id}_{k}")
                if name:
                    p = _replace(p, title=f"{name}: {p.title}" if p.title else name)
            panels.append(p)
        for lab in sc.parameters:
            shared = all(lab.text in t for t in texts)
            if name and not shared:
                lab = _replace(lab, text=f"{name}: {lab.text}")
            if lab not in params:
                params.append(lab)
        assert sc.validity is not None
        checks += list(sc.validity.checks)
        if sc.validity.model not in models:
            models.append(sc.validity.model)
        statuses.append(sc.validity.status)
        for fn in sc.caption.replace("computed with ", "").split(" · "):
            if fn and fn not in used:
                used.append(fn)
    from .scene import worst_status
    v = validity(" · ".join(models), checks, worst_status(statuses))
    if not checks:
        v = validity(" · ".join(models), (), worst_status(statuses))
    return MechanismScene(view="+".join(dict.fromkeys(sc.view for sc in scenes)), title=title,
                          description=" ".join(sc.description for sc in scenes), panels=tuple(panels), ncols=ncols,
                          parameters=tuple(params), validity=v, caption="computed with " + " · ".join(used))


def schematic_mechanism_scene(name: str) -> Any:
    """The scene that draws the mechanism-type schematic ``name`` (one of :data:`MECHANISM_VIEWS`), titled with the
    schematic's title."""
    from .mechanisms import mechanism_scene
    from .schematics import SCHEMATICS
    if name not in MECHANISM_VIEWS:
        raise KeyError(f"{name!r} is not drawn by a mechanism view; those are {', '.join(MECHANISM_VIEWS)}")
    title = SCHEMATICS[name][2]
    if name == "squeezed_drivers":
        import importlib
        drivers = importlib.import_module("ultrafastq.drivers")
        # a grid that resolves the narrow BSV law
        scenes = [mechanism_scene(getattr(drivers, cls)(), "phase_space", alpha=2.0, n_grid=241)
                  for cls in SQUEEZED_DRIVERS]
        out = combine_scenes(scenes, title, ncols=2, names=SQUEEZED_NAMES)
    else:
        scenes = [mechanism_scene(name=v) for v in MECHANISM_VIEWS[name]]
        out = scenes[0] if len(scenes) == 1 else combine_scenes(scenes, title)
    from dataclasses import replace as _replace
    return _replace(out, title=title)


def draw_schematic_mechanism(name: str, ax: Optional["Axes"] = None, *, theme: Optional[str] = None) -> "Axes":
    """Draw the mechanism-type schematic ``name`` as its computed view; returns the axes (titled with the
    schematic's title)."""
    from .render import render
    scene = schematic_mechanism_scene(name)
    scene.validate()
    return render(scene, ax, theme=theme)
