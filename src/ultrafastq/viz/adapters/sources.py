# SPDX-License-Identifier: MIT
"""Sources and interactions: fourteen cards.

A source card shows the source's parameters and what it computes about itself without a run: a g2, a gain, a pair
rate, a cavity's collective shift and width, a PINEM ladder, a kernel. Sources with a parameter-free ``capability()``
print its engine and the regime where their model holds, and the card flags a parameter outside that regime. Methods
that take a state or run a simulation are listed, never called. Pair sources have two outputs.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping

import numpy as np

from ..cards import MAX_POINTS, NM, FieldSpec, card_scene, computed, derived_field
from ..scene import Inset, Label, Scene
from . import Roles, register_adapter
from .generic import capability_labels
from .spec import AdapterSpec, Computed, InsetSpec, block_average, block_average_1d, nested_cards, register_spec

__all__ = ["qpinem_card"]

ELECTRON_INTERACTION = Roles(takes=("electron", "driver"), gives=("electron", "quantum"))


def _with(scene: Scene, labels: list[Label]) -> Scene:
    main = scene.elements[0]
    extra = tuple(dataclasses.replace(lab, anchor=main.id) for lab in labels)
    return dataclasses.replace(scene, elements=(dataclasses.replace(main, labels=main.labels + extra),)
                               + scene.elements[1:])


# ---------------------------------------------------------------------------------------------------------------------
# free electrons
# ---------------------------------------------------------------------------------------------------------------------

def _ladder(g: complex, cls: str) -> Inset:
    """The electron's energy ladder after the interaction with the photon mode in its vacuum: it can only lose energy,
    emitting n photons with the Poisson law P(k = −n) = e^(−|g|²) |g|^(2n)/n!, which is ``sideband_probabilities`` of
    the vacuum."""
    from math import exp, lgamma, log
    gg = abs(complex(g)) ** 2
    n = int(min(max(gg + 6.0 * np.sqrt(gg) + 4.0, 6.0), 40.0))
    ks = np.arange(0, n + 1)
    p = np.array([exp(-gg + (k * log(gg) if gg > 0 else (0.0 if k == 0 else -np.inf)) - lgamma(k + 1)) for k in ks])
    return Inset(kind="bars", data={"x": -ks.astype(float), "y": p}, xlabel="sideband k (photons emitted: −k)",
                 ylabel="P(k), the mode in its vacuum",
                 source=f"the vacuum's ladder e^(−|g|²)|g|^(2n)/n! of {cls}.g" + (
                     " (sideband_probabilities of the vacuum)" if cls == "QPinemInteraction" else ""),
                 role="electron")


@register_adapter("ultrafastq.dynamics.engines.QPinemInteraction", example="dynamics.QPinemInteraction(g=0.9)",
                  roles=dataclasses.replace(ELECTRON_INTERACTION, name="quantum PINEM"), family="sources")
def qpinem_card(obj: Any) -> Scene:
    """Quantum PINEM: the coupling g (modulus and phase), the electron and photon spaces, and the energy ladder of
    the electron with the mode in its vacuum (the Poisson law of ``sideband_probabilities``). Its probabilities with
    another photon state are computed at run time."""
    cls = type(obj).__name__
    labels = [derived_field(obj, "n_electron", int(obj.n_e), attr="n_e", param="n_electron"),
              derived_field(obj, "n_photon", int(obj.n_ph), attr="n_ph", param="n_photon")]
    return card_scene(obj, glyph="near_field_structure", fields=(FieldSpec("g", show="polar"),), labels=labels,
                inset=_ladder(obj.g, cls),
                notes=["with a coherent field |β⟩ the ladder tends to the classical comb J_k(2|gβ|)² in the "
                       "classical limit (|β| ≫ 1 at fixed |gβ|)",
                       "available at run time, not computed here: sideband_probabilities(), "
                       "electron_photon_entanglement(), scatter(), heralded_photon_state()"])


@register_adapter("ultrafastq.dynamics.advanced.FreeElectronCatGenerator",
                  example="dynamics.FreeElectronCatGenerator(g=1.0)",
                  roles=Roles(takes=("electron",), gives=("electron", "quantum"), outputs=2,
                              name="free-electron cat generator", split=(("electron",), ("quantum",))),
                  family="sources")
def free_electron_cat_card(obj: Any) -> Scene:
    """An electron-heralded cat generator: a shaped electron's PINEM interaction with a cavity mode, its coupling
    and spaces; the heralded photonic state needs the electron comb and the herald, computed at run time. Two
    outputs: the electron, the photonic mode."""
    labels = [derived_field(obj, "n_electron", int(obj.n_e), attr="n_e", param="n_electron"),
              derived_field(obj, "n_photon", int(obj.n_ph), attr="n_ph", param="n_photon")]
    return card_scene(obj, glyph="near_field_structure", beside=("cavity",), fields=(FieldSpec("g", show="polar"),),
                labels=labels, inset=_ladder(obj.g, type(obj).__name__),
                # what the inset is, and what it is not
                notes=["the inset is the ladder of an electron of one energy passing the mode in its vacuum, at "
                       "the coupling g; the shaped comb electron the generator uses is computed at run time",
                       "available at run time, not computed here: comb_electron(teeth), heralded_state()"])


# ---------------------------------------------------------------------------------------------------------------------
# X-ray sources and the nuclear cavity
# ---------------------------------------------------------------------------------------------------------------------

def _reflection_inset(obj: Any) -> Mapping[str, Any]:
    w = float(obj.total_linewidth)
    d = np.linspace(-5.0 * w, 5.0 * w, 400)
    return {"x": d, "y": np.asarray(obj.reflection_spectrum(d), float), "ylim": (0.0, 1.05)}   # its peak 1


register_spec(AdapterSpec(
    cls="ultrafastq.xray_qo.nuclear.NuclearCavity", family="sources", glyph="nuclear_film", beside=("cavity",),
    fields=(FieldSpec("N", label="n_nuclei", param="n_nuclei"), "g", "kappa", "delta_c", "gamma"),
    computed=(Computed("collective Lamb shift", "collective_lamb_shift"),
              Computed("superradiant rate", "superradiant_rate"), Computed("total linewidth", "total_linewidth"),
              Computed("κ/(g√N)", "adiabatic_ratio", fmt=".3g", brief=True)),
    inset=InsetSpec("line", _reflection_inset, "NuclearCavity.reflection_spectrum(detunings), ±5 linewidths",
                    "detuning (units of γ)", "line shape (peak 1)", role="harmonic"),
    run_time=("mesolve_decay",), takes=("harmonic",), gives=("harmonic",), name="nuclear cavity",
    notes=("in reflection: X-rays in and out on the same side",
           "the shift, rate and linewidth eliminate the cavity adiabatically: the capability registry asks "
           "κ/(g√N) ≥ 10"), example="xray_qo.NuclearCavity()", reflects=True))


def _chaotic_inset(obj: Any) -> Mapping[str, Any]:
    nbar, M = float(obj.mean_photons), float(obj.n_modes)
    sigma = math.sqrt(nbar + nbar * nbar / M)
    n_max = int(math.ceil(nbar + 8.0 * sigma))
    p = np.asarray(obj.photon_distribution(n_max, truncate=True), float)      # the head of the law, as it is
    return {"x": np.arange(len(p), dtype=float), "y": p}


register_spec(AdapterSpec(
    cls="ultrafastq.xray_qo.chaotic.ChaoticSource", family="sources", glyph="fel_undulator",
    fields=("n_modes", "mean_photons"), computed=(Computed("g⁽²⁾", "g2()", brief=True),),
    inset=InsetSpec("bars", _chaotic_inset, "ChaoticSource.photon_distribution(n_max), n_max = ⌈n̄ + 8σ⌉",
                    "photon number n", "P(n)", role="harmonic"),
    gives=("harmonic",), name="chaotic source", example="xray_qo.ChaoticSource(n_modes=4, mean_photons=10.0)"))


# ---------------------------------------------------------------------------------------------------------------------
# fields and kernel sources
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.fields.core.FieldObject", example="fields.from_driver(drivers.BSVDriver(n_modes=2), 0.05, 0.057, n_t=1024)",
                  roles=Roles(gives=("driver",), name="field"), family="sources")
def field_object_card(obj: Any) -> Scene:
    """A field on a time grid: its label, carrier frequency (as a wavelength), CEP, modes and points, the kind of its
    non-Gaussian part when it has one, and its carrier against time with the mode envelopes (dashed) when set."""
    cls = type(obj).__name__
    t = np.asarray(obj.t, float)
    car = np.real(np.asarray(obj.carrier))
    from ..cards import decimate
    env = getattr(obj, "envelopes", None)
    env = None if env is None else np.asarray(env, float)
    refs = {}
    notes = []
    if np.any(car != 0.0) or env is None:              # the carrier, its envelopes scaled to it, dashed
        td, cd = decimate(t, np.asarray(car, float))
        if env is not None:
            scale = float(np.max(np.abs(car))) / max(float(np.max(np.abs(env))), 1e-300)
            for k in range(min(env.shape[0], 3)):
                refs[f"envelope {k + 1} (scaled)"] = np.vstack(decimate(t, env[k] * scale))
        inset = Inset(kind="line", data={"x": td, "y": cd}, xlabel="t (a.u.)", ylabel="carrier",
                      source=f"{cls}.carrier", references=refs, role="driver")
    else:                                               # a field of fluctuations only: its mode envelopes
        td, e0 = decimate(t, env[0])
        for k in range(1, min(env.shape[0], 3)):
            refs[f"mode {k + 1}"] = np.vstack(decimate(t, env[k]))
        # the axis names the quantity, the legend the modes
        inset = Inset(kind="line", data={"x": td, "y": e0}, xlabel="t (a.u.)", ylabel="mode envelope",
                      source=f"{cls}.envelopes" + ("; mode 1 solid" if refs else ""), references=refs,
                      role="driver")
        notes.append("the carrier is zero: the field is its modes' fluctuations alone")
    labels = []
    if obj.nongaussian is not None:
        kind = type(obj.nongaussian).__name__
        labels.append(Label(text=f"non-Gaussian part = {kind}", value=kind, unit=None, source=f"{cls}.nongaussian",
                            provenance="set", anchor="", role="param"))
    n_modes = int(obj.n_modes)
    return card_scene(obj, glyph="laser_pulse" if n_modes <= 1 else "wave_packet",
                fields=("label", FieldSpec("omega", label="λ", unit=NM, none="none"), "cep"),
                labels=labels + [computed(f"modes = {n_modes}", float(n_modes), f"{cls}.n_modes", ""),
                                 computed(f"time points = {obj.n_t}", float(obj.n_t), f"{cls}.n_t", ""),
                                 computed(f"patterns = {'mode envelopes' if obj.mode_form else 'sampled'}",
                                          "mode envelopes" if obj.mode_form else "sampled", f"{cls}.mode_form", "")],
                inset=inset, notes=notes, params={} if n_modes <= 1 else {"role": "driver"})   # a driver's field


#: the glyph of a kernel source by the kernel it holds: a Hubbard ring is a lattice and an intraband current a crystal's
#: band, not an atom; the emitters and the atoms of the TDSE kernels are atoms
KERNEL_GLYPHS = {"hubbard": "lattice_chain", "intraband": "bulk_crystal", "two_level": "atom", "lindblad": "atom",
                 "tdse_atomic": "atom", "tdse3d_atomic": "atom"}


def kernel_glyph(obj: Any) -> str:
    """The glyph of a kernel source: by its name, else by its engine (``capability().engine``), else an atom."""
    name = str(getattr(obj, "name", "") or "")
    if name in KERNEL_GLYPHS:
        return KERNEL_GLYPHS[name]
    try:
        engine = str(obj.capability().engine)
    except Exception:                                   # noqa: BLE001 - a source without a capability
        engine = ""
    return next((g for k, g in KERNEL_GLYPHS.items() if engine.endswith(k)), "atom")


@register_adapter("ultrafastq.sources.KernelSource", example="sources.two_level_source()",
                  roles=Roles(gives=("harmonic",), name="kernel source"), family="sources")
def kernel_source_card(obj: Any) -> Scene:
    """A source given by its mean and connected two-time kernel: its name, coupling and order, its ``capability()``
    (engine, what it provides, the regime of its model), and |kernel| as an image (block-averaged to 64 × 64); its
    modes are printed on one line when they are plain frequency modes, else drawn as cards under it. ``cumulants``
    and ``exact_joint`` are computed at run time."""
    cls = type(obj).__name__
    K = np.abs(np.asarray(obj.kernel))
    t = np.asarray(obj.t, float)
    zb, fy, fx = block_average(K)
    notes = [f"inset: the {K.shape[0]} × {K.shape[1]} kernel block-averaged to {zb.shape[0]} × {zb.shape[1]}"] \
        if (fy, fx) != (1, 1) else []
    inset = Inset(kind="image", data={"x": block_average_1d(t, fx), "y": block_average_1d(t, fy), "z": zb},
                  xlabel="t′ (a.u.)", ylabel="t (a.u.)", source=f"|{cls}.kernel|", role="harmonic")
    d = np.abs(np.asarray(obj.d_mean))
    labels = [computed(f"|d_mean| max = {float(d.max()):.3g}", float(d.max()), f"max |{cls}.d_mean|", ""),
              computed(f"order = {obj.order}", float(obj.order), f"{cls}.order", "")]
    modes = list(getattr(obj, "modes", ()) or ())
    plain = bool(modes) and all(type(m).__name__ == "Mode" and getattr(m, "carrier", None) == "frequency"
                                and float(getattr(m, "width", 0.0) or 0.0) == 0.0 for m in modes)
    mode_notes: list[str] = []
    if plain:
        # plain frequency modes (a comb of harmonics) printed, not drawn as cards that differ only in their label and
        # centre
        names = [str(m.label) for m in modes]
        centres = [f"{float(m.center):.3g}" for m in modes]
        if len(modes) > 6:
            names, centres = names[:2] + ["…", names[-1]], centres[:2] + ["…", centres[-1]]
        labels.append(Label(text=f"{'mode' if len(modes) == 1 else 'modes'} = {', '.join(names)}",
                            value=", ".join(names), unit=None,
                            source=f"{cls}.modes", provenance="set", anchor="", role="param"))
        mode_notes = [f"modes: frequency modes at ω = {', '.join(centres)} a.u."]
    scene = card_scene(obj, glyph=kernel_glyph(obj), beside=("harmonic_comb",), fields=("name", "coupling"),
                 labels=labels, inset=inset,
                 notes=notes + mode_notes + ["available at run time, not computed here: cumulants(), exact_joint()"])
    scene = _with(scene, [lab for lab in capability_labels(obj)])
    scene = _regime_flags(obj, scene)
    if plain:
        return scene
    panels, _ = nested_cards(obj, ("modes",), at_most=3)
    if panels:
        return Scene(elements=(), layout="grid", panels=(scene,) + tuple(panels), ncols=1,
                     description=f"{scene.description} Its modes: {', '.join(p.title or '' for p in panels)}.")
    return scene


def _regime_flags(obj: Any, scene: Scene) -> Scene:
    from .spec import regime_notes
    return _with(scene, regime_notes(obj))


@register_adapter("ultrafastq.qhhg.pair_generation.PairSource", example="ks = sources.two_level_source()\nqhhg.PairSource(ks.d_mean, ks.kernel, ks.t, 1.0, [1, 2, 3], ks.coupling)",
                  roles=Roles(gives=("quantum",), outputs=2, name="pair source"), family="sources")
def pair_source_card(obj: Any) -> Scene:
    """Photon pairs from an emitter's kernel: the fundamental (as a wavelength), the harmonic orders and coupling,
    the shapes it holds, the pairs per shot (``pair_rate()``) and |ξ_qq′| of ``pair_amplitude()`` over the harmonic
    orders. Two outputs: the two photons of a pair."""
    cls = type(obj).__name__
    A = np.abs(np.asarray(obj.pair_amplitude()))
    orders = np.asarray(list(obj.orders), float)
    rate = obj.pair_rate()
    labels = [Label(text=f"shapes = d_mean {np.shape(obj.d_mean)}, kernel {np.shape(obj.kernel)}, t {np.shape(obj.t)}",
                    value=str(np.shape(obj.kernel)), unit=None, source=f"{cls}.kernel", provenance="set", anchor="",
                    role="param"),
              computed(f"pairs per shot = {float(rate['pairs_per_shot']):.3g} (q ≠ q′), "
                       f"{float(rate['degenerate_pairs_per_shot']):.3g} (degenerate, q = q′)",
                       float(rate["pairs_per_shot"]), f'{cls}.pair_rate()["pairs_per_shot", "degenerate_pairs_per_shot"]',
                       "")]
    # a matrix over the harmonic orders: square, integer ticks, row q at the top
    data: dict[str, Any] = {"x": orders, "y": orders, "z": A, "matrix": True}
    inset = Inset(kind="image", data=data, xlabel="order q′", ylabel="order q",
                  source=f"|{cls}.pair_amplitude()|", role="quantum")
    return card_scene(obj, glyph="atom", fields=(FieldSpec("omega", label="λ", unit=NM), "orders", "coupling"),
                labels=labels, inset=inset,
                notes=["available at run time, not computed here: state(), joint_schmidt(), heralded_single_photon()"])


def _sfpg_inset(obj: Any) -> Mapping[str, Any]:
    from ..cards import decimate
    t = np.asarray(obj.t, float)
    f = np.asarray(obj.field(), float)
    td, fd = decimate(t, f)
    return {"x": td, "y": fd}


register_spec(AdapterSpec(
    cls="ultrafastq.qhhg.strong_field_pairs.SFPGSource", family="sources", glyph="atom", beside=("energy_level",),
    fields=("omega0", "gap", "amplitude", "cycles", "steps_per_cycle", "envelope", "ramp_cycles", "window",
            "second_harmonic", "second_harmonic_phase", FieldSpec("d_mean", show="shape", none="from the model")),
    inset=InsetSpec("line", _sfpg_inset, "SFPGSource.field() on its own grid (t)", "t (a.u.)", "field (a.u.)",
                    role="driver"),
    run_time=("joint_spectral_amplitude", "harmonic_spectrum", "heralded_photon", "pair_correlation_spectrum"),
    gives=("quantum",), outputs=2, name="strong-field pair generation",
    notes=("its spectra take a grid of η: computed at run time",), example="qhhg.SFPGSource()"))


# ---------------------------------------------------------------------------------------------------------------------
# emitters of the hybrid engines
# ---------------------------------------------------------------------------------------------------------------------

CAPABILITY = (Computed("engine", "capability().engine"), Computed("regime", "capability().regime"))

register_spec(AdapterSpec(
    cls="ultrafastq.hybrid.sources.TwoLevelEmitterSource", family="sources", glyph="atom", beside=("energy_level",),
    fields=("g", "omega_c", "delta", "rabi", "n_cycles", "pts_per_cycle", "n_fock"), computed=CAPABILITY,
    run_time=("emitter_correlations", "exact_joint"), gives=("quantum",), name="two-level emitter",
    notes=("a driven two-level emitter coupled to a mode",), example="hybrid.TwoLevelEmitterSource()"))


def _jc_inset(obj: Any) -> Mapping[str, Any]:
    g = float(obj.g)
    t = np.linspace(0.0, 2.0 * math.pi / g, MAX_POINTS)
    return {"x": t * g / math.pi, "y": np.array([float(obj.excited_population(float(v))) for v in t])}


register_spec(AdapterSpec(
    cls="ultrafastq.hybrid.sources.JaynesCummingsSource", family="sources", glyph="atom", beside=("cavity",),
    fields=("g", "detuning", "n_fock"),
    inset=InsetSpec("line", _jc_inset, "JaynesCummingsSource.excited_population(t) over [0, 2π/g]", "g t / π",
                    "excited population", role="quantum"),
    run_time=("exact_joint",), gives=("quantum",), name="Jaynes–Cummings source",
    notes=("an atom in a cavity: vacuum Rabi oscillation",), example="hybrid.JaynesCummingsSource()"))


def _comb_inset(obj: Any) -> Mapping[str, Any]:
    """The electron's energy comb as the source computes it, ``energy_comb(exact_joint())``, with the classical limit
    ``bessel_comb()`` J_k(2|g α|)² as the reference line, and a note when the Fock space cannot hold |α⟩."""
    p = np.asarray(obj.energy_comb(obj.exact_joint()), float)
    c = np.asarray(obj.bessel_comb(), float)
    n = (len(p) - 1) // 2
    k = np.arange(-n, -n + len(p), dtype=float)
    out: dict[str, Any] = {"x": k, "y": p}
    a = abs(complex(obj.field_alpha or 0.0))
    notes = []
    if a > 0:
        out["references"] = {"classical limit J_k(2|g α|)²": np.vstack([k, c])}
        if a * a + 5.0 * a + 5.0 > int(obj.n_fock):
            notes.append(f"the Fock space (n_fock = {int(obj.n_fock)}) cannot hold |α = {a:g}⟩: the exact comb is "
                         f"truncated")
    else:
        notes.append("the field in its vacuum: the electron only loses energy")
    if notes:
        out["notes"] = tuple(notes)
    return out


register_spec(AdapterSpec(
    cls="ultrafastq.hybrid.sources.PINEMSource", family="sources", glyph="near_field_structure",
    fields=(FieldSpec("g_quantum", show="polar"), "n_sidebands", "n_fock", FieldSpec("field_alpha", none="none")),
    computed=CAPABILITY,
    inset=InsetSpec("bars", _comb_inset, "PINEMSource.energy_comb(exact_joint()); bessel_comb() as the line",
                    "sideband k", "probability", role="electron"),
    run_time=("exact_joint",), takes=("electron",), gives=("electron", "quantum"), name="PINEM source",
    example="hybrid.PINEMSource(field_alpha=10.0, n_fock=160)"))

register_spec(AdapterSpec(
    cls="ultrafastq.hybrid.sources.IonizationBackActionSource", family="sources", glyph=("laser_pulse", "atom"),
    fields=("g_ion", "kappa", "alpha", "n_fock", "t_end", "n_steps"), computed=CAPABILITY,
    run_time=("exact_joint", "conditional_driver"), takes=("driver",), gives=("driver",),
    name="ionization back-action", notes=("an ionization event acts back on the bright driver",),
    example="hybrid.IonizationBackActionSource()"))


# ---------------------------------------------------------------------------------------------------------------------
# twin beams of light and of atoms
# ---------------------------------------------------------------------------------------------------------------------

register_spec(AdapterSpec(
    cls="ultrafastq.atom_optics.FourWaveMixingSource", family="sources", glyph="gas_cell",
    fields=("rabi", "detuning", "optical_depth", FieldSpec("omega", label="λ", unit=NM)),
    computed=(Computed("gain r", "gain_parameter()", brief=True),
              Computed("difference squeezing at 90 % detection (dB)", "intensity_difference_squeezing_db(0.9)",
                       fmt=".3g")),
    run_time=("state", "cascaded", "dual_seeded"), takes=("driver",), gives=("quantum",), outputs=2,
    name="four-wave mixing", notes=("probe and conjugate: two outputs",), example="atom_optics.FourWaveMixingSource()"))

register_spec(AdapterSpec(
    cls="ultrafastq.atom_optics.MatterWaveTwinBeams", family="sources", glyph="atom", badge="BEC",
    fields=("collision_coupling", "density", "time", "momentum"),
    computed=(Computed("gain r", "gain_parameter()", brief=True),), run_time=("state",),
    gives=("quantum",), outputs=2, name="matter-wave twin beams",
    notes=("the two outputs are atoms, not light: twin beams of a condensate",),
    example="atom_optics.MatterWaveTwinBeams()"))


# ---------------------------------------------------------------------------------------------------------------------
# N emitters with a partial correlation
# ---------------------------------------------------------------------------------------------------------------------

register_spec(AdapterSpec(
    cls="ultrafastq.sources.collective.CollectiveSource", family="sources", glyph="emitter_ensemble",
    fields=("n_emitters", "correlation"), computed=(Computed("engine", "capability().engine"),),
    nested=("single",), run_time=("cumulants",), gives=("quantum",), name="collective source",
    notes=("correlation 0: N independent emitters; 1: N emitters in phase",),
    example="sources.CollectiveSource(sources.two_level_source(), 8, 0.3)"))
