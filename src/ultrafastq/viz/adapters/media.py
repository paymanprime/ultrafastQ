# SPDX-License-Identifier: MIT
"""Media and targets: twenty-nine cards, the gas jet among them.

A medium card shows the medium's parameters and, where the medium itself defines it without a field, its law: an
ionization rate, a cutoff, a dielectric function, a grid with its absorber, a spectrum of eigenvalues. Everything a
medium computes from a field (its response, its spectrum, a propagation) needs the run's field and is listed as
available at run time, never computed for the card. ``strong_field.RateTable`` is a rate model, not an element of a
beam path: it is drawn as a card only.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping, Optional, Union

import numpy as np

from ..cards import EV, FS, NM, UM, W_CM2, FieldSpec, UnitSpec, card_scene, computed, derived_field
from ..scene import Inset, Label, Scene
from . import Roles, register_adapter, roles_of
from .spec import AdapterSpec, Computed, InsetSpec, block_average, nested_cards, register_spec

__all__ = ["gas_jet_card"]

HARMONIC_TARGET = Roles(takes=("driver",), gives=("same", "harmonic"))
#: an atom whose solver computes photoelectrons as well: an electron detector may follow it
ATOM_TARGET = Roles(takes=("driver",), gives=("same", "harmonic", "electron"))
HOLDS_DRIVE = Roles(gives=("harmonic",))
DAMAGE = FieldSpec("damage_threshold_wcm2", label="damage threshold", unit=UnitSpec("W/cm²"), fmt=".3g", none="none")


def _roles(name: str, base: Roles = HARMONIC_TARGET) -> Roles:
    return dataclasses.replace(base, name=name)


# ---------------------------------------------------------------------------------------------------------------------
# the pilot, unchanged
# ---------------------------------------------------------------------------------------------------------------------

def _jet_rate(obj: Any, E: np.ndarray) -> tuple[np.ndarray, str, Optional[str]]:
    """The instantaneous ionization rate the medium itself uses (``semiclassical.sfa.ground_state_survival``) at the
    field strengths ``E``: its source, and a note when the model needs a run-time value."""
    model, ip = str(obj.rate_model), float(obj.Ip)
    if model == "adk":
        from ...semiclassical import adk_rate_absolute
        return np.asarray(adk_rate_absolute(E, ip), float), "semiclassical.adk_rate_absolute(E, Ip)", None
    if model == "adk_cycle":
        from ...semiclassical.sfa import adk_rate_cycle_averaged_continued
        return (np.asarray(adk_rate_cycle_averaged_continued(E**2, ip), float),
                "semiclassical.sfa.adk_rate_cycle_averaged_continued(E², Ip)", None)
    from ...strong_field.ionization_rates import instantaneous_rate
    omega = 0.057
    # one field strength per call: with eight samples or fewer the call takes the field itself as its envelope
    rate = np.array([float(instantaneous_rate(np.array([e]), ionization_potential=ip, omega=omega, model=model)[0])
                     for e in E])
    note = None
    if model.startswith("ppt") or model.startswith("calibrated"):
        note = f"rate model {model}: depends on the driver's ω, set at run time; drawn at ω = 0.057 a.u. (800 nm)"
    return rate, f"strong_field.instantaneous_rate(E, Ip, model={model!r})", note


#: a gas jet: the driver and the harmonics leave on the beam path (``out_t``), the photoelectrons at a second output
#: (``out_r``, above the jet) that an arm takes; the library computes them from the jet's own Ip and rate model
#: (``strong_field.electron_clamp``, ``strong_field.photoelectron_spectra``)
GAS_JET = Roles(takes=("driver",), gives=("same", "harmonic", "electron"), outputs=2, name="gas jet",
                split=(("same", "harmonic"), ("electron",)))


@register_adapter("ultrafastq.media.targets.GasJet", example="media.GasJet(Ip=0.579)", roles=GAS_JET,
                  family="media")
def gas_jet_card(obj: Any) -> Scene:
    """A gas jet: Ip in eV, its rate model and switches, and the instantaneous ionization rate of its rate model
    against the field strength (log scale), with the intensity on a top axis. In a setup its harmonics continue on
    the beam path and its photoelectrons leave at a second output, which a list of two arms after it takes
    (``[viz.arm(Spectrometer()), viz.arm(ElectronSpectrometer())]``)."""
    from ...utils import HARTREE_EV, E0_au_to_intensity_wcm2, intensity_wcm2_to_E0_au
    fields: list[Union[str, FieldSpec]] = [FieldSpec("Ip", unit=UnitSpec("eV", HARTREE_EV)), "rate_model", "depletion",
                                           "excursion_max"]
    E = np.linspace(0.01, 0.15, 200)
    notes: list[str] = []
    inset = None
    try:
        rate, source, note = _jet_rate(obj, E)
    except ValueError as exc:
        notes.append(f"rate model {obj.rate_model}: {exc}; this medium refuses to run")
    else:
        if note:
            notes.append(note)
        intensities = (1e13, 1e14, 5e14)
        top_x = np.array([float(intensity_wcm2_to_E0_au(i)) for i in intensities])
        top_text = np.array(["10¹³", "10¹⁴", "5·10¹⁴"])
        assert np.allclose([E0_au_to_intensity_wcm2(x) for x in top_x], intensities, rtol=1e-12)
        refs = {}
        thr = getattr(obj, "damage_threshold_wcm2", None)
        if thr is not None:
            Ed = float(intensity_wcm2_to_E0_au(thr))
            refs["damage threshold"] = np.array([[Ed, Ed], [float(rate[rate > 0].min()), float(rate.max())]])
        # where the barrier is suppressed
        from ...strong_field.ionization_rates import barrier_suppression_field
        Eb = barrier_suppression_field(float(obj.Ip))
        if E[0] < Eb < E[-1]:
            refs["E_BSI"] = np.array([[Eb, Eb], [float(rate[rate > 0].min()), float(rate.max())]])
            model = str(obj.rate_model)
            tunnelling = model in ("adk", "adk_cycle") or model.startswith("ppt")
            notes.append(f"E_BSI = {Eb:.3g} a.u., where the barrier is suppressed (strong_field.ionization_rates."
                         f"barrier_suppression_field)" + (f": past it the {model} tunnelling rate is an extrapolation"
                                                          if tunnelling else ""))
        inset = Inset(kind="line", data={"x": E, "y": rate, "top_x": top_x, "top_text": top_text},
                      xlabel="field E (a.u.)", ylabel="rate (a.u.)", source=source, yscale="log", references=refs,
                      top_label="intensity (W/cm²)", role="electron")
    return card_scene(obj, glyph="gas_jet", beside=("atom",), fields=fields, inset=inset, notes=notes)


# ---------------------------------------------------------------------------------------------------------------------
# atoms on grids
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.media.tdse1d.TDSEAtom1D", example="media.TDSEAtom1D()",
                  roles=_roles("TDSE atom (1D)", ATOM_TARGET), family="media")
def tdse_atom_1d_card(obj: Any) -> Scene:
    """A one-dimensional soft-core atom: its soft core, charge, grid, step and absorber, its ground-state energy
    computed by the object (``Ip``, a property that solves for the ground state), and the grid ±x_max to scale with
    the absorbing mask: the mask falls from 1 over the outer ``mask_fraction · x_max`` of each side."""
    cls = type(obj).__name__
    x = np.asarray(obj.x, float)
    ip = float(obj.Ip)
    labels = [computed(f"Ip = {ip * _hartree():.4g} eV", ip * _hartree(), f"{cls}.Ip", "", "eV")]
    mask = np.asarray(obj.mask, float)
    V = np.asarray(obj.V, float)
    edge = x[mask < 1.0]
    inner = float(np.min(np.abs(edge))) if edge.size else float(obj.x_max)
    from ..cards import decimate
    xd, md, vd = decimate(x, mask, V / abs(V.min()))
    inset = Inset(kind="line", data={"x": xd, "y": md}, xlabel="x (a.u.)", ylabel="mask; V / |V(0)| dashed",
                  source=f"{cls}.mask, {cls}.V", references={"V / |V(0)|": np.vstack([xd, vd])}, role="electron",
                  xlim=(float(x[0]), float(-x[0])))
    notes = [f"the absorbing mask falls from 1 on |x| > {inner:.4g} a.u. at each side: mask_fraction of x_max",
             "available at run time, not computed here: response(), propagate()"]
    return card_scene(obj, glyph="atom", badge="1D grid",
                fields=("soft_core_a", "Z", "x_max", "n_x", "dt", "mask_fraction", DAMAGE),
                labels=labels, inset=inset, notes=notes)


def _hartree() -> float:
    from ...utils import HARTREE_EV
    return float(HARTREE_EV)


def _tdse_grid_inset(obj: Any, surface: Optional[float] = None) -> tuple[Optional[Inset], list[str]]:
    """The radial grid and absorber of a ``TDSEAtom3D`` whose grid is given (a dict): −Im V_abs(r) of the TDSE3D engine
    that grid builds (``tdse3d.TDSE3D(..., l_max=0)``: one partial wave, the same grid and absorber), and the
    tSURFF sphere at ``surface`` when it is given. With ``grid="auto"`` the grid follows the run's intensity and
    wavelength (``grid_for``), so there is no inset."""
    spec = obj.grid_spec
    if not isinstance(spec, Mapping):
        return None, ["grid auto: the grid follows the run's intensity and wavelength (grid_for), set at run time"]
    import inspect

    from ...tdse3d.solver import _grid_and_absorber
    from .layer0 import _absorber_inset
    kw = {k: spec[k] for k in ("dr", "r_abs", "width", "imag_ampl") if k in spec}
    grid, v_abs = _grid_and_absorber(obj.potential, **kw)      # the grid and absorber of the engine, without its states
    r_abs = float(kw.get("r_abs", inspect.signature(_grid_and_absorber).parameters["r_abs"].default))
    inset = _absorber_inset(grid.r, v_abs, r_abs, "tdse3d.TDSE3D(potential, l_max=0, grid).V_abs", obj.potential)
    notes = []
    if inset is not None and surface is not None:
        hi = float(np.max(inset.data["y"]))
        refs = dict(inset.references)
        refs[f"tSURFF sphere, R = {float(surface):g}"] = np.array([[float(surface), float(surface)], [0.0, hi]])
        inset = dataclasses.replace(inset, references=refs)
        notes.append(f"tSURFF: the flux through the sphere R = {float(surface):g} a.u. gives the photoelectrons")
    return inset, notes


@register_adapter("ultrafastq.media.tdse3d.TDSEAtom3D", example="media.TDSEAtom3D()",
                  roles=_roles("TDSE atom (3D)", ATOM_TARGET),
                  family="media")
def tdse_atom_3d_card(obj: Any, surface: Optional[float] = None) -> Scene:
    """A three-dimensional single-active-electron atom: its potential, ionization potential, gauge, grid rule (a dict,
    or ``"auto"``), backend, output sampling, shell and radial solver. A given grid draws as its radial grid with the
    absorber, and ``surface=`` marks the tSURFF sphere of the photoelectrons on it."""
    from ...tdse3d.potentials import Coulomb  # noqa: F401  (the default potential of the card's comparison)
    fields: list[Union[str, FieldSpec]] = [
        FieldSpec("potential", show="name", default="instance"), FieldSpec("Ip", unit=EV, default="instance"),
        "gauge", FieldSpec("grid_spec", label="grid", param="grid"), "backend", "pts_per_cycle", "shell", "radial",
        FieldSpec("fedvr", show="count", label="fedvr options", default="instance"), DAMAGE]
    inset, notes = _tdse_grid_inset(obj, surface)
    notes = ["the potential's default (None) is hydrogen's Coulomb potential"] + notes + \
        ["available at run time, not computed here: grid_for(), response(), photoelectrons()"]
    return card_scene(obj, glyph="atom", badge="3D", fields=fields, inset=inset, notes=notes)


# ---------------------------------------------------------------------------------------------------------------------
# solids
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.media.sbe_multiband.SBEMedium",
                  example="media.SBEMedium(media.sbe_multiband.rice_mele_chain())", roles=_roles("SBE medium"),
                  family="media")
def sbe_medium_card(obj: Any) -> Scene:
    """A multiband semiconductor-Bloch medium: its Hamiltonian (by name), k grid, dephasing time, field direction,
    filling and steps. Its bands are drawn by a mechanism view; its response needs a field."""
    k0 = np.asarray(obj.k0)
    e = tuple(float(v) for v in np.asarray(obj.e).ravel())

    def unit_vector(d: Any) -> tuple[float, ...]:     # the medium keeps the direction normalized, in its dimension
        v = np.asarray(d, float).ravel()[:len(e)]
        return tuple(float(x) for x in v / np.linalg.norm(v))

    labels = [derived_field(obj, "n_k", int(k0.shape[0]), attr="k0", param="n_k"),
              derived_field(obj, "direction", e, attr="e", param="direction", default_map=unit_vector)]
    return card_scene(obj, glyph="bulk_crystal",
                fields=(FieldSpec("name", label="hamiltonian"), "T2", "filling", "grid",
                        FieldSpec("dk", label="dk_deriv", param="dk_deriv"), "dt_max", DAMAGE),
                labels=labels, notes=["T2 in a.u.; the band_transitions view draws the bands",
                                      "available at run time, not computed here: response(), propagate()"])


@register_adapter("ultrafastq.media.sbe_multiband.ExternalMedium",
                  example="media.ExternalMedium([0.004, 0.008], np.linspace(0.0, 200.0, 400), "
                          "np.vstack([np.sin(0.057 * np.linspace(0.0, 200.0, 400)), "
                          "2.0 * np.sin(0.057 * np.linspace(0.0, 200.0, 400))]))",
                  roles=_roles("external medium"), family="media")
def external_medium_card(obj: Any) -> Scene:
    """Currents tabulated by an external code: the count and range of its field amplitudes, the length of its time
    grid, and the stored currents J(t) at the lowest and the highest tabulated field (rows of ``currents`` follow
    ``E0_values``)."""
    cls = type(obj).__name__
    E0 = np.asarray(obj.E0_values, float)
    t = np.asarray(obj.t, float)
    J = np.asarray(obj.currents, float)
    lo, hi = int(np.argmin(E0)), int(np.argmax(E0))
    from ..cards import decimate
    td, jlo, jhi = decimate(t, J[lo], J[hi])
    inset = Inset(kind="line", data={"x": td, "y": jhi}, xlabel="t (a.u.)", ylabel=f"J(t) at E0 = {E0[hi]:.3g}",
                  source=f"{cls}.currents[{hi}], {cls}.currents[{lo}] dashed", role="harmonic",
                  references={f"E0 = {E0[lo]:.3g}": np.vstack([td, jlo])} if lo != hi else {})
    return card_scene(obj, glyph="bulk_crystal", badge="external",
                fields=("name", FieldSpec("E0_values", show="range", label="E0 (a.u.)"),
                        FieldSpec("t", show="count", label="time points"), DAMAGE),
                inset=inset, notes=["the response interpolates linearly in E0 between the tabulated currents"])


register_spec(AdapterSpec(
    cls="ultrafastq.media.targets.BlochSolid", family="media", glyph="bulk_crystal",
    fields=("lattice_a", "bandwidth", DAMAGE), run_time=("bloch_cutoff_order", "response"),
    takes=("driver",), gives=("same", "harmonic"), name="Bloch solid",
    notes=("lattice_a and bandwidth in a.u.",), example="media.BlochSolid()"))

register_spec(AdapterSpec(
    cls="ultrafastq.media.targets.SemiconductorMedium", family="media", glyph="bulk_crystal",
    fields=(FieldSpec("E_gap", unit=EV), "lattice_a", "bandwidth", "interband_strength", DAMAGE),
    run_time=("response",), takes=("driver",), gives=("same", "harmonic"), name="semiconductor",
    example="media.SemiconductorMedium()"))

register_spec(AdapterSpec(
    cls="ultrafastq.media.targets.MottInsulator", family="media", glyph="lattice_chain", badge="correlated",
    # the threshold is a field (a.u.), shown as the intensity it stands for
    fields=(FieldSpec("E_threshold", label="threshold intensity", unit=W_CM2), DAMAGE),
    run_time=("response", "total_yield"),
    takes=("driver",), gives=("same", "harmonic"), name="Mott insulator", example="media.MottInsulator()"))


@register_adapter("ultrafastq.media.finite_chain.SSHChain", example="media.SSHChain()", roles=_roles("SSH chain"),
                  family="media")
def ssh_chain_card(obj: Any) -> Scene:
    """A finite Su–Schrieffer–Heeger chain, drawn from its own ``positions()`` and ``bonds()`` (strong bonds solid,
    weak dashed): its hoppings, its winding number, Zak phase and gap, its edge states, and its eigenvalues
    ``edge_states()["energies"]`` by index, the edge energies marked."""
    cls = type(obj).__name__
    pos = np.asarray(obj.positions(), float).ravel()
    bonds = obj.bonds()
    hop = [abs(float(b[2])) for b in bonds]
    strong = tuple(h >= max(hop) - 1e-15 for h in hop) if hop else ()
    shown = 12                                           # the glyph draws the first twelve sites, to scale
    chain_note = [f"the glyph draws the first {shown} of {len(pos)} sites, at their positions"] \
        if len(pos) > shown else []
    pos, strong = pos[:shown], strong[:shown - 1]
    es = obj.edge_states()
    E = np.asarray(es["energies"], float)
    edge = np.asarray(es["edge_energies"], float)
    idx = np.arange(len(E), dtype=float)
    marks = np.array([[float(np.argmin(np.abs(E - e))) for e in edge], [float(e) for e in edge]]) \
        if edge.size else np.zeros((2, 0))
    labels = [computed(f"winding number = {obj.winding_number()}", float(obj.winding_number()),
                       f"{cls}.winding_number()", ""),
              computed(f"Zak phase = {obj.zak_phase():.4g}", float(obj.zak_phase()), f"{cls}.zak_phase()", ""),
              computed(f"band gap = {obj.band_gap():.4g}", float(obj.band_gap()), f"{cls}.band_gap()", ""),
              computed(f"edge states = {es['n_edge']}", float(es["n_edge"]), f'{cls}.edge_states()["n_edge"]', ""),
              computed(f"topological = {bool(es['topological'])}", str(bool(es["topological"])),
                       f'{cls}.edge_states()["topological"]', "")]
    inset = Inset(kind="line", data={"x": idx, "y": E}, xlabel="eigenstate index", ylabel="energy (a.u.)",
                  source=f'{cls}.edge_states()["energies"], edge states marked', marks={"edge states": marks}
                  if edge.size else {}, role="electron")
    return card_scene(obj, glyph="lattice_chain", fields=("n_cells", "v", "w", "a", "onsite", "intracell_offset", "periodic"),
                labels=labels, inset=inset, params={"positions": tuple(float(p) for p in pos), "strong": strong},
                notes=chain_note + ["available at run time, not computed here: response()"])


# ---------------------------------------------------------------------------------------------------------------------
# plasmas
# ---------------------------------------------------------------------------------------------------------------------

def _plasma_mirror_inset(obj: Any) -> Mapping[str, Any]:
    """The cutoff order against a₀; with ``mechanism="auto"``, the switch of its model at a₀ = 1 marked."""
    a0 = np.geomspace(0.1, 30.0, 200)
    E0 = a0 / float(obj.a0_per_field)
    q = np.array([float(obj.cutoff_order(float(e))) for e in E0])
    out: dict[str, Any] = {"x": a0, "y": q}
    if str(obj.mechanism) == "auto":
        out["references"] = {"model switch (CWE | ROM)": np.array([[1.0, 1.0], [float(q.min()), float(q.max())]])}
        out["notes"] = ("mechanism auto: coherent wake emission below a₀ = 1, the relativistic oscillating mirror "
                        "above; the cutoff jumps where the model switches",)
    return out


register_spec(AdapterSpec(
    cls="ultrafastq.media.plasma.PlasmaMirror", family="media", glyph="plasma_slab",
    fields=("density_ratio", "mechanism", "a0_per_field", "alpha_t", "variable_exponent"),
    inset=InsetSpec("line", _plasma_mirror_inset, "PlasmaMirror.cutoff_order(E0), E0 = a₀ / a0_per_field",
                    "a₀", "cutoff order", xscale="log", yscale="log", role="harmonic"),
    run_time=("spectrum",), takes=("driver",), gives=("driver", "harmonic"), name="plasma mirror",
    notes=("in reflection: the driver and its harmonics leave on the side they came from",),
    example="media.PlasmaMirror()", reflects=True))

register_spec(AdapterSpec(
    cls="ultrafastq.media.plasma.PlasmaFWM", family="media", glyph="plasma_slab",
    # the pumps' normalized amplitudes and the density by their symbols
    fields=(FieldSpec("alpha1", label="α₁ (pump 1)"), FieldSpec("alpha2", label="α₂ (pump 2)"),
            FieldSpec("omega_p_ratio", label="ω_p/ω₁")),
    # the units the methods return
    # the rate of the configuration whose pairs the log negativity measures: orthogonally polarized pumps
    computed=(Computed("emission angle", "emission_angle()", unit=UnitSpec("rad")),
              Computed("growth rate (orthogonal pumps)", "orthogonal_growth_rate()", unit=UnitSpec("ω₁")),
              Computed("log negativity", "log_negativity()")),
    takes=("driver",), gives=("quantum",), outputs=2, name="plasma four-wave mixing",
    notes=("two pumps give a signal and an idler beam: two outputs",), example="media.PlasmaFWM()"))

register_spec(AdapterSpec(
    cls="ultrafastq.media.plasma.PlasmaSRSqueezer", family="media", glyph="plasma_slab",
    fields=(FieldSpec("alpha1", label="α₁ (pump 1)"), FieldSpec("alpha2", label="α₂ (pump 2)"),
            FieldSpec("omega_p_ratio", label="ω_p/ω₁"), FieldSpec("temperature_ev", label="temperature",
                                                                unit=UnitSpec("eV")),
            FieldSpec("hbar_omega_p_ev", label="ħω_p", unit=UnitSpec("eV"))),
    computed=(Computed("squeezing (dB)", "squeezing_db()", fmt=".3g"), Computed("Bogoliubov r", "bogoliubov_r"),
              Computed("thermal phonons", "thermal_phonons"), Computed("squeezes", "squeezing_condition()")),
    takes=("driver",), gives=("quantum",), name="plasma SRS squeezer", example="media.PlasmaSRSqueezer()"))


# ---------------------------------------------------------------------------------------------------------------------
# tables and tips
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.media.response_table.ResponseTable",
                  example="media.ResponseTable([11.0, 13.0, 15.0], [1e14, 2e14, 3e14, 4e14], "
                          "np.outer([1.0, 0.5, 0.2], [1.0, 2.0, 3.0, 4.0]).reshape(3, 4, 1, 1))",
                  roles=_roles("response table"), family="media")
def response_table_card(obj: Any) -> Scene:
    """A table of complex harmonic amplitudes D[order, intensity, cep, wavelength]: its shape and axes, the order and
    intensity ranges, and log₁₀ |D|² over orders and intensities at the first CEP and wavelength."""
    cls = type(obj).__name__
    D = np.asarray(obj.D)
    orders = np.asarray(obj.orders, float)
    inten = np.asarray(obj.intensities, float)
    z = np.abs(D[:, :, 0, 0]) ** 2
    with np.errstate(divide="ignore"):
        logz = np.log10(np.where(z > 0, z, np.nan))
    zb, fy, fx = block_average(logz.T)                  # rows: intensities, columns: orders
    from .spec import block_average_1d
    notes = [f"inset: the {logz.shape[1]} × {logz.shape[0]} table block-averaged to {zb.shape[0]} × {zb.shape[1]}"] \
        if (fy, fx) != (1, 1) else []
    data: dict[str, Any] = {"x": block_average_1d(orders, fx), "y": block_average_1d(np.log10(inten), fy), "z": zb,
                            "magnitude": True}
    inset = Inset(kind="image", data=data,
                  xlabel="harmonic order", ylabel="log₁₀ I (W/cm²)",
                  source=f"log₁₀ |{cls}.D[:, :, 0, 0]|² (colour)", role="harmonic")
    labels = [computed(f"shape = {tuple(int(k) for k in obj.shape)}", str(tuple(int(k) for k in obj.shape)),
                       f"{cls}.shape", ""),
              computed(f"axes = {', '.join(obj.axes_present) or 'none'}", ", ".join(obj.axes_present),
                       f"{cls}.axes_present", "")]
    return card_scene(obj, glyph="atom", badge="table",
                fields=(FieldSpec("orders", show="range"), FieldSpec("intensities", show="range", fmt=".3g",
                                                                     label="intensities (W/cm²)"),
                        FieldSpec("ceps", show="range"), FieldSpec("wavelengths", show="range", label="λ (nm)")),
                labels=labels, inset=inset, notes=notes + ["the emitter's response is read from the table: nothing is "
                                                           "solved at run time"])


register_spec(AdapterSpec(
    cls="ultrafastq.applications.nanotip.NanotipMedium", family="media", glyph="nanotip",
    fields=("work_function_ev", "enhancement", "rescatter_fraction", "edge_width_up"),
    computed=(Computed("Ip", "Ip", unit=EV),), run_time=("spectrum",), takes=("driver",), gives=("electron",),
    name="nanotip", example="applications.NanotipMedium()"))


# ---------------------------------------------------------------------------------------------------------------------
# propagation media
# ---------------------------------------------------------------------------------------------------------------------

register_spec(AdapterSpec(
    cls="ultrafastq.propagation.driver_rzt.Gas", family="media", glyph="gas_cell",
    fields=(FieldSpec("n2", label="n2 (m²/W)", fmt=".3g"), FieldSpec("k2", label="k2 (s²/m)", fmt=".3g"),
            FieldSpec("rho_nt", label="ρ (m⁻³)", fmt=".3g"), FieldSpec("Ip", unit=EV), "rate_model", "plasma",
            "losses"),
    takes=("driver",), gives=("same",), name="gas", example="propagation.Gas()",
    notes=("the driver's propagation medium: Kerr effect, dispersion, plasma and losses",)))


def _capillary_inset(obj: Any) -> Mapping[str, Any]:
    r = np.linspace(0.0, float(obj.radius), 200)
    return {"x": r * 1e6, "y": np.asarray(obj.profile(r), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.propagation.xuv_optics.Capillary", family="media", glyph="capillary",
    fields=(FieldSpec("radius", unit=UM), FieldSpec("wall", show="name")),
    inset=InsetSpec("line", _capillary_inset, "Capillary.profile(r, mode=1)", "r (µm)", "EH₁₁ profile",
                    role="driver"),
    takes=("driver",), gives=("same",), name="capillary", example="propagation.Capillary(125e-6)"))


# ---------------------------------------------------------------------------------------------------------------------
# solids of the solids namespace
# ---------------------------------------------------------------------------------------------------------------------

register_spec(AdapterSpec(
    cls="ultrafastq.solids.medium.CrystalMedium", family="media", glyph="bulk_crystal",
    fields=(FieldSpec("material", show="name"), "n_k", "name"),
    computed=(Computed("max field amplitude", "max_field_amplitude()"),),
    run_time=("response",), takes=("driver",), gives=("same", "harmonic"), name="crystal",
    example="solids.CrystalMedium(solids.material('ZnO:Gamma-M'))"))

register_spec(AdapterSpec(
    cls="ultrafastq.solids.response.SolidResponse", family="media", glyph="bulk_crystal",
    fields=(FieldSpec("material", show="name"), FieldSpec("omega", label="λ", unit=NM), "n_cycles", "pts_per_cycle",
            "orders", "coupling", "n_k", FieldSpec("capabilities", show="count"), "free_decay"),
    computed=(Computed("decay time", "decay_time", fmt=".3g", unit=FS),),       # a.u. shown in fs
    run_time=("response",), takes=("driver",), gives=("harmonic",), name="solid response",
    example="solids.SolidResponse(solids.material('ZnO:Gamma-M'), 0.014)"))

register_spec(AdapterSpec(
    cls="ultrafastq.solids.maxwell_thick.BatchedSBEMedium", family="media", glyph="thin_film",
    # the cell density it is given (stored as n_cell)
    # the model by its name, as SBEMedium prints its Hamiltonian
    fields=(FieldSpec("model", show="name"), FieldSpec("n_cell", label="cell density (bohr⁻³)", param="cell_density"),
            "chunk_points"), run_time=("start", "step"),
    takes=("driver",), gives=("same", "harmonic"), name="SBE film",
    example="solids.BatchedSBEMedium(solids.tight_binding.rice_mele(), cell_density=1e-4)"))


def _composite_roles(obj: Any) -> Roles:
    takes: list[str] = []
    gives: list[str] = []
    for m in getattr(obj, "media", []):
        try:
            r = roles_of(m)
        except TypeError:
            continue
        takes += [t for t in r.takes if t not in takes]
        gives += [g for g in r.gives if g not in gives]
    return Roles(takes=tuple(takes), gives=tuple(gives), name="composite medium")


@register_adapter("ultrafastq.solids.maxwell_thick.CompositeMedium",
                  example="solids.CompositeMedium(solids.LorentzPoleMedium(solids.sellmeier.LINBO3_E_ZELMON.poles()), "
                          "solids.BatchedSBEMedium(solids.tight_binding.rice_mele(), cell_density=1e-4))",
                  roles=_composite_roles, family="media")
def composite_medium_card(obj: Any) -> Scene:
    """A medium of several media at once (a polarization summed over its members): its members, each drawn as its
    own card under it, and the background permittivity it keeps."""
    members = list(getattr(obj, "media", []))
    names = ", ".join(type(m).__name__ for m in members) or "none"
    labels = [Label(text=f"members = {names}", value=names, unit=None, source=f"{type(obj).__name__}.media",
                    provenance="set", anchor="", role="param")]
    scene = card_scene(obj, glyph="thin_film", fields=(FieldSpec("eps_inf", label="ε∞", default="instance"),),
                 labels=labels, notes=["the members' polarizations add: one film"])
    panels, _ = nested_cards(obj, ("media",))
    if panels:
        return Scene(elements=(), layout="grid", panels=(scene,) + tuple(panels), ncols=1,
                     description=f"{scene.description} Its members: {names}.")
    return scene


@register_adapter("ultrafastq.solids.maxwell_thick.LorentzPoleMedium",
                  example="solids.LorentzPoleMedium(solids.sellmeier.LINBO3_E_ZELMON.poles())",
                  roles=_roles("Lorentz medium", Roles(takes=("driver",), gives=("same",))), family="media")
def lorentz_pole_medium_card(obj: Any) -> Scene:
    """A dielectric of Lorentz poles: ε∞, each pole's resonance ω₀, strength ω_p² and damping g, and Re ε(ω), Im ε(ω)
    from ``epsilon(ω)`` over [0, 3 max ω₀]."""
    cls = type(obj).__name__
    w0 = np.asarray(obj.w0, float).ravel()
    wp2 = np.asarray(obj.wp2, float).ravel()
    g = np.asarray(obj.g, float).ravel()
    labels = []
    for k in range(min(len(w0), 6)):
        txt = f"ω₀ {w0[k]:.3g}, ω_p² {wp2[k]:.3g}, g {g[k]:.3g}"
        labels.append(Label(text=f"pole {k + 1} = {txt}", value=(float(w0[k]), float(wp2[k]), float(g[k])), unit=None,
                            source=f"{cls}.w0", provenance="set", anchor="", role="param"))
    top = 3.0 * float(w0.max()) if w0.size else 1.0
    w = np.linspace(1e-6 * top, top, 400)
    eps = np.asarray(obj.epsilon(w), complex).ravel()
    keep = np.isfinite(eps.real)
    inset = Inset(kind="line", data={"x": w[keep], "y": eps.real[keep]}, xlabel="ω (a.u.)", ylabel="Re ε; Im ε dashed",
                  source=f"{cls}.epsilon(ω)", references={"Im ε": np.vstack([w[keep], eps.imag[keep]])},
                  role="driver", ylim=(float(np.nanpercentile(eps.real[keep], 2)) - 1.0,
                                       float(np.nanpercentile(eps.real[keep], 98)) + 1.0))
    notes = [f"{len(w0) - 6} more poles not listed"] if len(w0) > 6 else []
    return card_scene(obj, glyph="thin_film", fields=(FieldSpec("eps_inf", label="ε∞", default="instance"),), labels=labels,
                inset=inset, notes=notes)


@register_adapter("ultrafastq.open_systems.io_modes.LayeredStructure",
                  # the indices in units of 1e-6, as the class reads them: a Pt / C / 57Fe / C / Pt cavity, as the tests
                  # build it
                  example="open_systems.LayeredStructure(np.array([3.0, 8.0, 3.0, 8.0, 12.0]), "
                          "np.array([32.0 + 3.2j, 2.0 + 0.01j, 2.0 + 0.01j, 2.0 + 0.01j, 32.0 + 3.2j]), "
                          "resonant_layers=(2,), resonance_strength=40.0, angle_mrad=3.5)",
                  roles=_roles("layered structure", Roles(takes=("harmonic",), gives=("harmonic",))), family="media")
def layered_structure_card(obj: Any) -> Scene:
    """A thin-film stack at grazing incidence, drawn to scale: each layer's thickness and refractive-index decrement δ
    (the colour), the resonant layers outlined; its angle, wavelength and resonance."""
    cls = type(obj).__name__
    th = np.asarray(obj.thicknesses, float)
    idx = np.asarray(obj.indices, complex)
    edges = np.concatenate([[0.0], np.cumsum(th)])
    z = idx.real[None, :]
    refs = {}
    for k in tuple(obj.resonant_layers):
        x0, x1 = edges[k], edges[k + 1]
        refs[f"resonant layer {k}"] = np.array([[x0, x0, x1, x1, x0], [0.0, 1.0, 1.0, 0.0, 0.0]])
    band: dict[str, Any] = {"x": edges, "y": np.array([0.0, 1.0]), "z": z, "band": True}
    inset = Inset(kind="image", data=band, xlabel="depth (nm)", ylabel="δ (10⁻⁶, colour)", source=f"{cls}.thicknesses, {cls}.indices.real (δ)",
                  references=refs, role="harmonic")
    return card_scene(obj, glyph="nuclear_film", params={"layers": int(min(max(len(th), 1), 9))},
                fields=(FieldSpec("thicknesses", label="thicknesses (nm)"), FieldSpec("indices", show="count",
                                                                                      label="layers"),
                        "resonant_layers", "resonance_strength", "gamma0", "angle_mrad", "wavelength_nm"),
                inset=inset, notes=["the stack is drawn to scale; the colour is δ, the real part of the index "
                                    "decrement, in units of 10⁻⁶ as the class reads it; the resonant layers are "
                                    "outlined (dashed)"])


# ---------------------------------------------------------------------------------------------------------------------
# QED-HHG atoms and models
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.qedhhg.atoms.ModelAtom", example="qedhhg.ModelAtom(qedhhg.ElectronGrid(80.0, 0.4))",
                  roles=_roles("model atom"), family="media")
def model_atom_card(obj: Any) -> Scene:
    """A one-dimensional model atom of the QED-HHG engines: its potential, coupling, softening and absorber, its
    grid (length, spacing, points: the ``ElectronGrid`` it holds), and ``static_potential()`` and ``mask()`` against
    the grid."""
    cls = type(obj).__name__
    grid = obj.grid
    x = np.asarray(grid.x, float)
    V = np.asarray(obj.static_potential(), float)
    M = np.asarray(obj.mask(), float)
    labels = [Label(text=f"grid = {grid.length:g} a.u., spacing {grid.spacing:g}, {grid.n} points",
                    value=(float(grid.length), float(grid.spacing), float(grid.n)), unit=None,
                    source=f"{cls}.grid", provenance="set", anchor="", role="param")]
    scale = abs(float(V.min())) or 1.0
    inset = Inset(kind="line", data={"x": x, "y": M}, xlabel="x (a.u.)", ylabel="mask; V / |V|max dashed",
                  source=f"{cls}.mask(), {cls}.static_potential()",
                  references={"V / |V|max": np.vstack([x, V / scale])}, role="electron")
    return card_scene(obj, glyph="atom", badge="1D grid",
                fields=("potential", "coupling", "softening", "absorber_width", "quiver_absorber", "absorber_step"),
                labels=labels, inset=inset)


def _drive_inset(obj: Any) -> Mapping[str, Any]:
    T = float(obj.duration())
    t = np.linspace(0.0, T, 400)
    return {"x": t, "y": np.asarray(obj.drive(t), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.qedhhg.jaynes_cummings.JaynesCummingsHHG", family="media", glyph="atom",
    beside=("energy_level",),
    fields=("omega_eg", "resonance_order", "rabi", "mode_orders", "mode_couplings", "fock_cutoff", "n_cycles",
            "dipole"),
    computed=(Computed("ω_L", "omega_l"), Computed("duration", "duration()")),
    inset=InsetSpec("line", _drive_inset, "JaynesCummingsHHG.drive(t) over [0, duration()]", "t (a.u.)",
                    "drive (a.u.)", role="driver"),
    run_time=("propagate",), gives=("harmonic",), name="Jaynes–Cummings HHG",
    notes=("a two-level emitter coupled to its harmonic modes; it holds its own drive",),
    example="qedhhg.JaynesCummingsHHG()"))


def _envelope_inset(obj: Any) -> Mapping[str, Any]:
    T = float(obj.duration())
    t = np.linspace(0.0, T, 400)
    return {"x": t, "y": np.asarray(obj.envelope(t), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.qedhhg.harmonic_modes.HarmonicModeQED", family="media", glyph="atom",
    beside=("harmonic_comb",),
    fields=(FieldSpec("omega", label="λ", unit=NM), "orders", FieldSpec("intensity_w_cm2", label="I (W/cm²)",
                                                                         fmt=".3g"),
            "fock_cutoff", "dt", FieldSpec("cycles", none="auto")),
    computed=(Computed("mode frequencies", "mode_frequencies()", fmt=".3g"),
              Computed("mode couplings", "mode_couplings()", fmt=".3g"), Computed("coupling", "coupling"),
              Computed("duration", "duration()")),
    inset=InsetSpec("line", _envelope_inset, "HarmonicModeQED.envelope(t) over [0, duration()]", "t (a.u.)",
                    "envelope", role="driver"),
    nested=("atom",), run_time=("propagate",), gives=("harmonic",), name="harmonic-mode QED",
    notes=("the atom emits into its quantized harmonic modes; it holds its own drive",),
    example="qedhhg.HarmonicModeQED(qedhhg.ModelAtom(qedhhg.ElectronGrid(80.0, 0.4)))"))

register_spec(AdapterSpec(
    cls="ultrafastq.qedhhg.single_mode.SingleModeQED", family="media", glyph="atom", beside=("wave_packet",),
    fields=(FieldSpec("omega", label="λ", unit=NM), "alpha0", "squeezing", FieldSpec("photon_points", none="auto"),
            "photon_pad", "dt", FieldSpec("cycles", none="auto")),
    computed=(Computed("coupling", "coupling"), Computed("field amplitude", "field_amplitude"),
              Computed("duration", "duration()")),
    nested=("atom",), run_time=("propagate",), gives=("harmonic",), name="single-mode QED",
    notes=("the atom and one quantized driving mode; it holds its own drive",),
    example="qedhhg.SingleModeQED(qedhhg.ModelAtom(qedhhg.ElectronGrid(40.0, 0.4)))"))


def _tls_inset(obj: Any) -> Mapping[str, Any]:
    return {"x": np.asarray(obj.t, float), "y": np.asarray(obj.coherent_field(), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.qhhg.bsv_driven_tls.BSVDrivenTLS", family="media", glyph="atom", beside=("energy_level",),
    fields=("gap", "omega_L", "rabi", "phi", "cycles", "steps_per_cycle", "envelope"),
    inset=InsetSpec("line", _tls_inset, "BSVDrivenTLS.coherent_field() on its own grid (t)", "t (a.u.)",
                    "coherent field (a.u.)", role="driver"),
    run_time=("quadrature_ensemble", "emission_spectrum"), gives=("harmonic",), name="BSV-driven two-level system",
    notes=("a two-level system driven by BSV, its drive held by the model",), example="qhhg.BSVDrivenTLS(gap=1.0)"))

register_spec(AdapterSpec(
    cls="ultrafastq.qhhg.bsv_continuum.ContinuumBSV", family="media", glyph="atom", beside=("harmonic_comb",),
    fields=("gap", "omega_L", "rabi", "phi", "orders", "coupling", "cutoff", "cycles", "steps", "n_branches",
            "envelope", "n_emitters"),
    run_time=("correlations", "propagate_branch"), gives=("harmonic",), name="continuum BSV emitter",
    notes=("the emitter and its harmonic modes under a BSV drive it holds",), example="qhhg.ContinuumBSV()"))


# ---------------------------------------------------------------------------------------------------------------------
# a rate model: a card only
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.strong_field.ionization_rates.RateTable", example="strong_field.RateTable()",
                  roles=Roles(placeable=False, name="rate table"), family="media")
def rate_table_card(obj: Any) -> Scene:
    """A tabulated ionization rate: its frequency (as a wavelength), ionization potential (eV), charge and model, the
    intensity range and point count of its table, and the stored rate against the intensity on log–log axes (the
    table holds natural logarithms of both, the intensity in atomic units)."""
    from ...utils import AU_INTENSITY_W_CM2
    cls = type(obj).__name__
    li = np.asarray(obj.log_i, float)
    lw = np.asarray(obj.log_w, float)
    I = np.exp(li) * AU_INTENSITY_W_CM2
    import inspect
    sig = inspect.signature(type(obj)).parameters
    default = bool(np.isclose(math.exp(li[0]), sig["i_min"].default, rtol=1e-9)
                   and np.isclose(math.exp(li[-1]), sig["i_max"].default, rtol=1e-9) and len(li) == sig["n"].default)
    labels = [Label(text=f"intensities = {len(li)} values, {I.min():.3g} to {I.max():.3g} W/cm²",
                    value=(float(I.min()), float(I.max())), unit="W/cm²", source=f"{cls}.log_i",
                    provenance="default" if default else "set", anchor="", role="param")]
    from ..cards import decimate
    xd, yd = decimate(I, np.exp(lw))
    # the barrier-suppression intensity
    from ...strong_field.ionization_rates import barrier_suppression_field
    from ...utils import E0_au_to_intensity_wcm2
    Ib = float(E0_au_to_intensity_wcm2(barrier_suppression_field(float(obj.ip), float(obj.charge))))
    refs = {}
    notes = ["a rate model: drawn as a card, not as an element of a beam path"]
    if I.min() < Ib < I.max():
        refs["I_BSI"] = np.array([[Ib, Ib], [float(yd[yd > 0].min()), float(yd.max())]])
        notes.append(f"I_BSI = {Ib:.3g} W/cm², where the barrier is suppressed (strong_field.ionization_rates."
                     f"barrier_suppression_field): past it the {obj.model} tunnelling rate is an extrapolation")
    inset = Inset(kind="line", data={"x": xd, "y": yd}, xlabel="intensity (W/cm²)", ylabel="rate (a.u.)",
                  source=f"exp({cls}.log_w) against exp({cls}.log_i)", xscale="log", yscale="log", role="electron",
                  references=refs)
    return card_scene(obj, glyph="atom", badge="table",
                fields=(FieldSpec("omega", label="λ", unit=NM), FieldSpec("ip", label="Ip", unit=EV,
                                                                          param="ionization_potential"),
                        "charge", "model"),
                labels=labels, inset=inset, notes=notes)


# ---------------------------------------------------------------------------------------------------------------------
# the cylindrical atom, the multimode QED chain and the Maxwell-Bloch medium
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.qedhhg.cylindrical.CylindricalAtom",
                  example="qedhhg.CylindricalAtom(qedhhg.CylindricalGrid(rho_max=30.0, z_max=40.0, spacing=0.4, "
                          "absorber_width=10.0))",
                  roles=Roles(takes=("driver",), gives=("same", "harmonic", "electron"), name="cylindrical atom"),
                  family="media")
def cylindrical_atom_card(obj: Any) -> Scene:
    """A hydrogen-like atom on a cylindrical (ρ, z) grid: its charge and core parameter (``core_parameter()``, fitted
    so that the grid's ground state has I_p = Z²/2 unless ``core`` is set), its grid's extent, spacing and absorber
    (``CylindricalGrid``, printed here), and the grid with its absorbing mask (``CylindricalGrid.mask()``)."""
    from ..cards import _field_label
    cls = type(obj).__name__
    g = obj.grid
    # the grid's fields, set or default against CylindricalGrid's signature, sourced as attributes the atom holds
    labels = [dataclasses.replace(_field_label(g, FieldSpec(a, label=lab), {}, ""), source=f"{cls}.grid.{a}")
              for a, lab in (("rho_max", "ρ_max"), ("z_max", "z_max"), ("spacing", "spacing"),
                             ("absorber_width", "absorber width"))]
    a = float(obj.core_parameter())
    labels.append(computed(f"core parameter a = {a:.4g}", a, f"{cls}.core_parameter()", ""))
    mask = np.asarray(g.mask(), float)
    z, rho = np.asarray(g.z, float), np.asarray(g.rho, float)
    img = mask.T if mask.shape == (len(rho), len(z)) else mask
    zb, fy, fx = block_average(img.T if img.shape == (len(z), len(rho)) else img)
    zs = np.array([z[i:i + fx].mean() for i in range(0, len(z), fx)]) if fx > 1 else z
    rs = np.array([rho[i:i + fy].mean() for i in range(0, len(rho), fy)]) if fy > 1 else rho
    inset = Inset(kind="image", data={"x": zs, "y": rs, "z": zb}, xlabel="z (a.u.)", ylabel="ρ (a.u.)",
                  source=f"{cls}.grid.mask()", role="electron", aspect="equal")       # the grid to scale
    notes = ["exact in three dimensions for m = 0 in a linearly polarized field",
             # the grid's own minimum
             f"the mask, applied every step, falls from 1 to {float(mask.min()):.2g} over the outer "
             f"{g.absorber_width:g} a.u. of the grid",
             "available at run time, not computed here: ground_state(), propagate()"]
    return card_scene(obj, glyph="atom", badge="(ρ, z) grid", fields=("Z", FieldSpec("core", none="fitted")),
                labels=labels, inset=inset, notes=notes)


register_spec(AdapterSpec(
    cls="ultrafastq.qedhhg.mode_chain.MultimodeQEDChain", family="media", glyph="atom", beside=("harmonic_comb",),
    badge="MPS chain",
    fields=(FieldSpec("omega", label="λ", unit=NM), "orders",
            FieldSpec("intensity_w_cm2", label="intensity", unit=UnitSpec("W/cm²")),
            "fock_cutoff", "n_electron_states", "cycles", "coupling_scale", "kinetic"),
    computed=(Computed("mode frequencies", "mode_frequencies()", fmt=".3g"), Computed("Fock cutoffs", "cutoffs()")),
    run_time=("propagate", "chain", "mpo", "photon_correlations"), placeable=False,
    name="multimode QED chain",
    notes=("the electron and the harmonic modes as a chain of sites; the mode_chain view draws it",),
    example="qedhhg.MultimodeQEDChain(qedhhg.ModelAtom(qedhhg.ElectronGrid(80.0, 0.4)), orders=(3, 5), "
            "fock_cutoff=2, n_electron_states=30, cycles=2.0)"))

register_spec(AdapterSpec(
    cls="ultrafastq.propagation.maxwell_bloch.MaxwellBlochMedium", family="media", glyph="emitter_ensemble",
    fields=(FieldSpec("atoms", label="atoms per slice", show="range"), "n_slices", "gamma", "gamma_u",
            FieldSpec("gamma_r", none="gamma_u"), "gamma_l", "gamma_phi", "rho_uu0", "rho_ll0"),
    # Γ₂ = Γ_u + Γ_l + 2γ_φ is the linewidth, twice the coherence's decay rate (ds/dτ = −(Γ₂/2) s)
    computed=(Computed("Γ₂ (linewidth: the coherence decays at Γ₂/2)", "Gamma_2"),
              Computed("Γ_r (radiative)", "Gamma_r")),
    run_time=("simulate",), takes=("quantum",), gives=("same", "quantum"), name="Maxwell-Bloch medium",
    notes=("emitters slab by slab: the field they emit and amplify; the maxwell_bloch view draws it",),
    example="propagation.MaxwellBlochMedium(atoms=200.0, gamma=0.001, gamma_u=1.0, gamma_l=5.0, n_slices=40)"))
