# SPDX-License-Identifier: MIT
"""Drivers and pulses: twelve cards, the two pilots among them.

A driver card shows what the driver holds: its parameters, the g2 of its intensity law (the trapezoid rule over the
tabulated law, whose grid need not be uniform) and the law itself. A driver of the ``drivers`` namespace holds no
wavelength, intensity or duration: those are set at run time, and its card says so. Five objects hold their own
field and print it: ``BicircularDriver``, ``Sin2Pulse``, ``PlaneWavePulse``, ``DepletedDriver`` and
``CorrelationSetup``. ``HeavyTailDriver`` prints no g2 while the moments of its law are not finite.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence, Union, cast

import numpy as np

from ..cards import (
    EV,
    FS,
    MAX_POINTS,
    NM,
    RUN_TIME_NOTE,
    W_CM2,
    W_CM2_CIRCULAR,
    FieldSpec,
    UnitSpec,
    card_scene,
    computed,
    g2_of,
    intensity_law,
)
from ..scene import Inset, Scene
from . import Roles, register_adapter
from .spec import AdapterSpec, Computed, InsetSpec, nested_cards, register_spec

__all__ = ["driver_card", "coherent_driver_card", "bsv_driver_card"]

DRIVER = Roles(gives=("driver",))
TWO_COLOUR = ("driver", "field2")


def driver_card(obj: Any, glyphs: Sequence[str], fields: Sequence[Union[str, FieldSpec]], notes: Sequence[str],
                reference: bool, x_max: Optional[float], yscale: str = "linear",
                xlim: Optional[tuple[float, float]] = None, ylim: Optional[tuple[float, float]] = None,
                params: Optional[Mapping[str, Any]] = None, beside: Sequence[str] = ()) -> Scene:
    """The card of a driver with an intensity law: its fields, the g2 of ``amplitude_distribution(1.0)`` and the law
    P(I/⟨I⟩), the coherent law dashed when ``reference``."""
    cls = type(obj).__name__
    call = f"{cls}.amplitude_distribution(1.0)"
    labels = []
    inset = None
    notes = list(notes)
    try:
        E, P = obj.amplitude_distribution(1.0)
    except NotImplementedError:
        notes.append(f"{cls} defines no amplitude distribution: its intensity law is not drawn")
    else:
        exact = _gamma_g2(obj)
        if exact is not None:            # the gamma laws in closed form (the tabulated law ends at 12⟨I⟩ and
            g2, g2_src = exact               # loses 1e-3 of ⟨I²⟩, so a thermal driver would print 1.999)
        else:
            g2, g2_src = g2_of(np.asarray(E), np.asarray(P)), call
        shown = f"{g2:.4g}" if abs(g2 - round(g2)) > 5e-4 else f"{g2:.3f}"
        labels.append(computed(f"g⁽²⁾ = {shown}", g2, g2_src, "", None))
        x, y = intensity_law(E, P, x_max=x_max)
        refs: dict[str, np.ndarray] = {}
        if reference:
            from ...drivers import CoherentDriver
            Ec, Pc = cast(Any, CoherentDriver()).amplitude_distribution(1.0)
            xc, yc = intensity_law(Ec, Pc)
            refs["coherent"] = np.vstack([xc, yc])
        inset = Inset(kind="line", data={"x": x, "y": y}, xlabel="I / ⟨I⟩", ylabel="P(I / ⟨I⟩)", source=call,
                      yscale=yscale, references=refs, role="driver", xlim=xlim, ylim=ylim)  # type: ignore[arg-type]
    return card_scene(obj, glyph=glyphs, fields=fields, inset=inset, notes=notes, labels=labels, carries="driver",
                params=params, beside=beside)


def _gamma_g2(obj: Any) -> Optional[tuple[float, str]]:
    """⟨I²⟩/⟨I⟩² of a driver whose intensity law is a gamma law, in closed form: thermal light 2, bright squeezed
    vacuum of M modes (shape M/2) 1 + 2/M; None for the others."""
    name = type(obj).__name__
    # the source names the driver's own attribute the closed form reads (a card claims nothing the driver does not
    # hold: tests/test_viz_cards.py)
    if name == "ThermalDriver":
        return 2.0, f"{name}.amplitude_distribution in closed form: the exponential law, ⟨I²⟩/⟨I⟩² = 2"
    if name == "BSVDriver":
        m = float(getattr(obj, "n_modes", 1) or 1)
        return 1.0 + 2.0 / m, f"{name}.n_modes in closed form: the gamma law of shape M/2 = {m / 2:g}, ⟨I²⟩/⟨I⟩² = 1 + 2/M"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# the pilots, unchanged
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.drivers.sources.CoherentDriver", example="drivers.CoherentDriver()",
                  roles=Roles(gives=("driver",), name="coherent driver"), family="drivers")
def coherent_driver_card(obj: Any) -> Scene:
    """A coherent driver: its name, the g2 of its intensity law (1.0001: the library's regularized delta) and the law
    itself, a narrow peak at I/<I> = 1. The field parameters are set at run time."""
    return driver_card(obj, ("laser_pulse",), ("name",), [RUN_TIME_NOTE], reference=False, x_max=None,
                       xlim=(0.0, 2.0))


@register_adapter("ultrafastq.drivers.sources.BSVDriver", example="drivers.BSVDriver(n_modes=2)",
                  roles=Roles(gives=("driver",), name="BSV driver"), family="drivers")
def bsv_driver_card(obj: Any) -> Scene:
    """Bright squeezed vacuum: its mode number M and statistics, the g2 of its intensity law (3 for M = 1, 2 for
    M = 2 in the bright limit) and P(I/<I>) on 0 to 6 <I>, the coherent law dashed for comparison."""
    return driver_card(obj, ("bsv_source", "laser_pulse"), (FieldSpec("n_modes", label="M"), "statistics"),
                       [RUN_TIME_NOTE], reference=True, x_max=6.0, yscale="log", xlim=(0.0, 6.0), ylim=(1e-3, 60.0))


# ---------------------------------------------------------------------------------------------------------------------
# intensity-law drivers
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.drivers.sources.ThermalDriver", example="drivers.ThermalDriver()",
                  roles=Roles(gives=("driver",), name="thermal driver"), family="drivers")
def thermal_driver_card(obj: Any) -> Scene:
    """Chaotic light: the g2 of its exponential intensity law (2 in the bright limit) and P(I/⟨I⟩) on 0 to 6 ⟨I⟩,
    the coherent law dashed."""
    return driver_card(obj, ("laser_pulse",), ("name",), [RUN_TIME_NOTE], reference=True, x_max=6.0, yscale="log",
                       xlim=(0.0, 6.0), ylim=(1e-3, 60.0))


@register_adapter("ultrafastq.drivers.sources.HeavyTailDriver", example="drivers.HeavyTailDriver()",
                  roles=Roles(gives=("driver",), name="heavy-tail driver"), family="drivers")
def heavy_tail_driver_card(obj: Any) -> Scene:
    """A power-law driver: its exponent and dynamic range, whether the moments of its law are finite, the g2 only
    when they are, and the amplitude density P(E) on log–log axes: the power-law tail."""
    cls = type(obj).__name__
    call = f"{cls}.amplitude_distribution(1.0)"
    E, P = obj.amplitude_distribution(1.0)
    E, P = np.asarray(E, float), np.asarray(P, float)
    finite = bool(obj.moments_finite)
    labels = [computed(f"moments finite = {finite}", str(finite), f"{cls}.moments_finite", "")]
    notes = [RUN_TIME_NOTE]
    if finite:
        g2 = g2_of(E, P)
        labels.append(computed(f"g⁽²⁾ = {g2:.4g}", g2, call, ""))
    else:
        notes.append("moments not finite: normalized to the median amplitude, and no g⁽²⁾")
    keep = P > 0
    from ..cards import decimate
    x, y = decimate(E[keep], P[keep])
    inset = Inset(kind="line", data={"x": x, "y": y}, xlabel="E / E_median", ylabel="P(E)", source=call,
                  xscale="log", yscale="log", role="driver")
    return card_scene(obj, glyph="laser_pulse", fields=("exponent", "dynamic_range"), labels=labels, inset=inset,
                notes=notes)


def _squeezed_driver_card(obj: Any) -> Scene:
    """A bright squeezed driver: r and n̄, the squeezing and antisqueezing in dB of its Gaussian state about the
    mean (the eigenvalues of ``gaussian_state(√n̄).cov`` against the vacuum variance ½) and its covariance ellipse
    about the mean, the vacuum circle dashed."""
    cls = type(obj).__name__
    alpha = math.sqrt(float(obj.nbar))
    st = obj.gaussian_state(alpha)
    cov = np.asarray(st.cov, float)
    lam, vec = np.linalg.eigh(cov)
    lo, hi = float(lam[0]), float(lam[1])
    src = f"numpy.linalg.eigh({cls}.gaussian_state(√nbar).cov)"
    angle = math.degrees(math.atan2(vec[1, 1], vec[0, 1]))
    labels = [computed(f"squeezing = {-10 * math.log10(lo / 0.5):.3g} dB", -10 * math.log10(lo / 0.5), src, "", "dB"),
              computed(f"antisqueezing = {10 * math.log10(hi / 0.5):.3g} dB", 10 * math.log10(hi / 0.5), src, "",
                       "dB")]
    t = np.linspace(0.0, 2 * math.pi, 121)
    r0 = 1.0 / math.sqrt(2.0)
    inset = Inset(kind="ellipse", data={"center": np.zeros((1, 2)), "width": np.array([2 * math.sqrt(hi)]),
                                        "height": np.array([2 * math.sqrt(lo)]), "angle": np.array([angle])},
                  xlabel="δx", ylabel="δp", source=src,
                  references={"vacuum": np.vstack([r0 * np.cos(t), r0 * np.sin(t)])}, role="quantum")
    ratio = max(math.sqrt(lo / hi) if hi > 0 else 1.0, 0.05)
    scene = card_scene(obj, glyph="laser_pulse", beside=("phase_space_ellipse",), fields=("r", "nbar"), labels=labels,
                 inset=inset, notes=[RUN_TIME_NOTE, "the ellipse: 1σ of the quadratures about the mean (δx, δp)"])
    return _with_ellipse(scene, ratio, angle)


def _with_ellipse(scene: Scene, ratio: float, angle: float) -> Scene:
    """The scene with its phase-space badge drawn at the state's own ratio and orientation."""
    import dataclasses
    els = tuple(dataclasses.replace(e, params={"ratio": ratio, "orientation": angle})
                if e.glyph == "phase_space_ellipse" else e for e in scene.elements)
    return dataclasses.replace(scene, elements=els)


register_adapter("ultrafastq.drivers.sources.AmplitudeSqueezedDriver", example="drivers.AmplitudeSqueezedDriver()",
                 roles=Roles(gives=("driver",), name="amplitude-squeezed driver"), family="drivers")(
    _squeezed_driver_card)
register_adapter("ultrafastq.drivers.sources.PhaseSqueezedDriver", example="drivers.PhaseSqueezedDriver()",
                 roles=Roles(gives=("driver",), name="phase-squeezed driver"), family="drivers")(_squeezed_driver_card)


# ---------------------------------------------------------------------------------------------------------------------
# two-colour drivers
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.drivers.sources.PumpProbeDriver", example="drivers.PumpProbeDriver(ratio=0.3)",
                  roles=Roles(gives=TWO_COLOUR, name="pump-probe driver"), family="drivers")
def pump_probe_driver_card(obj: Any) -> Scene:
    """A two-colour driver: the ratio, harmonic, delay and phase of its probe, its waveform ``field_fn(1, 1, 4π)``
    over two pump periods (in units of the pump field and period), and its base driver's card under it."""
    cls = type(obj).__name__
    fn = obj.field_fn(1.0, 1.0, 4 * math.pi)
    t = np.linspace(0.0, 4 * math.pi, MAX_POINTS)
    y = np.asarray(fn(t), float)
    inset = Inset(kind="line", data={"x": t / (2 * math.pi), "y": y}, xlabel="t / T (pump periods)",
                  ylabel="E / E_pump", source=f"{cls}.field_fn(1.0, 1.0, 4π)", role="driver")
    scene = card_scene(obj, glyph="two_colour_pulse", fields=("ratio", "harmonic_of_pump", "delay_cycles", "rel_phase",
                                                         "name"),
                 inset=inset, notes=[RUN_TIME_NOTE], params={"ratio": float(min(max(obj.ratio, 0.1), 1.0))})
    panels, _ = nested_cards(obj, ("base",))
    if panels:
        return Scene(elements=(), layout="grid", panels=(scene,) + tuple(panels), ncols=1,
                     description=f"{scene.description} Its base driver: {panels[0].title}.")
    return scene


@register_adapter("ultrafastq.media.quantum_material.BicircularDriver",
                  example="media.BicircularDriver(E1=0.05, E2=0.035, omega=0.057)",
                  roles=Roles(gives=TWO_COLOUR, name="bicircular driver"), family="drivers")
def bicircular_driver_card(obj: Any) -> Scene:
    """A bicircular driver: its two counter-rotating components (as intensities), the fundamental (as a wavelength),
    the relative phase and helicities, its quantum mode, and the rosette E_y against E_x of ``classical_field`` over
    the middle period of a pulse of 2 × ramp + 1 cycles (the flat top, or the peak of a sin² envelope).

    Each colour is circular, E (cos, ± sin) with E = E1 or E2 on both axes, so its intensity is twice that of a linear
    field of the same amplitude (``W_CM2_CIRCULAR``)."""
    cls = type(obj).__name__
    T = 2 * math.pi / float(obj.omega)
    n = 2.0 * float(obj.ramp_cycles) + 1.0
    t0 = (n - 1.0) / 2.0 * T
    t = np.linspace(t0, t0 + T, MAX_POINTS)
    f = np.asarray(obj.classical_field(t, n), float)
    inset = Inset(kind="line", data={"x": f[:, 0], "y": f[:, 1]}, xlabel="E_x (a.u.)", ylabel="E_y (a.u.)",
                  source=f"{cls}.classical_field(t, {n:g}): one period at the middle", role="driver", aspect="equal")
    jones = np.asarray(obj.jones(), complex)
    jtext = "(" + ", ".join(f"{z.real:.3g}" + (f"{z.imag:+.3g}i" if abs(z.imag) > 0 else "") for z in jones) + ")"
    labels = [computed(f"Jones vector = {jtext}", jtext, f"{cls}.jones()", "")] \
        if obj.quantum_frequency is not None else []
    if obj.quantum_frequency is not None:
        # the quantum mode in one line, which a setup shows
        pol = obj.quantum_polarization if isinstance(obj.quantum_polarization, str) else "Jones " + jtext
        what = (f"squeezed vacuum, σ = {float(obj.sigma_max):.3g} / {float(obj.sigma_min):.3g} a.u."
                if obj.state == "squeezed_vacuum" else f"{obj.state} (no fluctuations)")
        labels.append(computed(f"quantum mode = {int(obj.quantum_frequency)}ω, {pol}, {what}", obj.quantum_component,
                               f"{cls}.quantum_component", ""))
    fields: list[Union[str, FieldSpec]] = [
        FieldSpec("E1", label="ω intensity", unit=W_CM2_CIRCULAR, fmt=".3g"),
        FieldSpec("E2", label="2ω intensity", unit=W_CM2_CIRCULAR, fmt=".3g"),
        FieldSpec("omega", label="λ", unit=NM), "phi_rel", FieldSpec("helicity", fmt="d"), "quantum_frequency",
        FieldSpec("quantum_polarization", show="name") if not isinstance(obj.quantum_polarization, str)
        else "quantum_polarization", "state", "sigma_max", "sigma_min", "theta", "envelope", "ramp_cycles"]
    # two circular colours: the polarization glyph a circle, turning with the ω colour's helicity
    hel: Any = getattr(obj, "helicity", 1)
    hel = hel[0] if isinstance(hel, (tuple, list)) and hel else hel          # the ω colour's, of (ω, 2ω)
    return card_scene(obj, glyph="two_colour_pulse", beside=("polarization_ellipse",), fields=fields, labels=labels,
                inset=inset, params={"ratio": float(min(max(obj.E2 / obj.E1 if obj.E1 else 1.0, 0.1), 1.0))},
                beside_params=({"ellipticity": 1.0, "handedness": "left" if (hel is not None and float(hel) < 0)
                                else "right"},))


# ---------------------------------------------------------------------------------------------------------------------
# pulses that hold their field
# ---------------------------------------------------------------------------------------------------------------------

def _sin2_inset(obj: Any) -> Mapping[str, Any]:
    from ...utils.units import AU_TIME_FS
    t = np.linspace(0.0, float(obj.t_end), MAX_POINTS)
    out: dict[str, Any] = {"x": t * AU_TIME_FS, "y": np.asarray(obj.Ez(t), float)}
    if float(obj.ellipticity) != 0.0:
        out["references"] = {"E_x": np.vstack([t * AU_TIME_FS, np.asarray(obj.Ex(t), float)])}
    return out


register_spec(AdapterSpec(
    cls="ultrafastq.strong_field.orbits.Sin2Pulse", family="drivers", glyph="laser_pulse",
    fields=(FieldSpec("E0", label="peak intensity", unit=W_CM2, fmt=".3g"), FieldSpec("omega", label="λ", unit=NM),
            "n_cycles",
            "cep", "ellipticity", "definition"),
    computed=(Computed("Up", "Up", fmt=".3g", unit=EV), Computed("t_end", "t_end", fmt=".3g", unit=FS)),
    inset=InsetSpec("line", _sin2_inset, "Sin2Pulse.Ez(t)", "t (fs)", "E_z (a.u.)", role="driver"),
    gives=("driver",), name="sin² pulse", example="strong_field.Sin2Pulse(E0=0.05, omega=0.057)"))


@register_adapter("ultrafastq.strong_field.nondipole.PlaneWavePulse",
                  # a four-cycle sin² pulse of peak field 0.0534 a.u. (1e14 W/cm²) at 800 nm, built by the class's own
                  # constructor
                  example='strong_field.PlaneWavePulse.sin2(0.0534, 0.057, 4, defined_by="field")',
                  roles=Roles(gives=("driver",), name="plane-wave pulse"), family="drivers")
def plane_wave_pulse_card(obj: Any) -> Scene:
    """A plane-wave pulse beyond the dipole approximation: its fundamental (as a wavelength), the number of its
    frequency components, its support and label, its peak field (as an intensity, ``peak_field()``) and the field
    E_x, E_y over ``window()``."""
    from ...utils import E0_au_to_intensity_wcm2
    cls = type(obj).__name__
    lo, hi = obj.window()
    t = np.linspace(lo, hi, MAX_POINTS)
    f = np.real(np.asarray(obj.field(t)))
    peak = float(obj.peak_field())
    labels = [computed(f"components = {len(obj.w)}", float(len(obj.w)), f"len({cls}.w)", ""),
              computed(f"peak intensity = {E0_au_to_intensity_wcm2(peak):.3g} W/cm² (peak field {peak:.4g} a.u.)",
                       float(E0_au_to_intensity_wcm2(peak)), f"{cls}.peak_field()", "", "W/cm²")]
    refs = {"E_y": np.vstack([t, f[:, 1]])} if np.any(f[:, 1] != 0.0) else {}
    inset = Inset(kind="line", data={"x": t, "y": f[:, 0]}, xlabel="η = t − z/c (a.u.)", ylabel="E_x (a.u.)",
                  source=f"{cls}.field(t) over window()", references=refs, role="driver")
    elliptical = np.any(f[:, 1] != 0.0)
    # a field of infinite support (a monochromatic wave) is a continuous beam, not a pulse
    endless = not all(np.isfinite(obj.support))
    return card_scene(obj, glyph="cw_laser" if endless else "laser_pulse",
                beside=("polarization_ellipse",) if elliptical else (),
                fields=(FieldSpec("omega", label="λ", unit=NM), FieldSpec("support", unit=UnitSpec("a.u.")),
                        FieldSpec("t_ref", unit=UnitSpec("a.u.")), "label"), labels=labels,
                inset=inset)


register_spec(AdapterSpec(
    cls="ultrafastq.strong_field.DepletedDriver", family="drivers", glyph=("laser_pulse", "atom"),
    fields=(FieldSpec("alpha", label="α"), "g", "delta", "omega_c", "n_cycles", "pts_per_cycle", "n_fock"),
    computed=(Computed("engine", "capability().engine"), Computed("regime", "capability().regime")),
    run_time=("run",), gives=("driver",), name="depleted driver",
    notes=("a coherent mode |α⟩ driving a two-level emitter: run() computes the depleted driver",),
    example="strong_field.DepletedDriver()"))


@register_adapter("ultrafastq.atto_interferometry.correlation_interferometry.CorrelationSetup",
                  example="atto_interferometry.CorrelationSetup()",
                  roles=Roles(gives=("harmonic",), name="correlation setup"), family="drivers")
def correlation_setup_card(obj: Any) -> Scene:
    """A strong driver and its twin-beam BSV perturbation on an atom, its harmonics into a spectrometer (the module
    models the harmonic lines the BSV perturbs): the
    intensities, wavelength, ionization potential (eV), signal and idler energies, the spectral modes and the
    orders, and the driver's field, frequency and idler computed from them; the count of ``weak_omegas()``."""
    cls = type(obj).__name__
    labels = [computed(f"E0 = {obj.E0:.4g} a.u.", float(obj.E0), f"{cls}.E0", "", "a.u."),
              computed(f"ω = {obj.omega:.4g} a.u.", float(obj.omega), f"{cls}.omega", "", "a.u."),
              computed(f"idler = {obj.idler:.4g} eV", float(obj.idler), f"{cls}.idler", "", "eV"),
              computed(f"weak modes = {len(obj.weak_omegas())}", float(len(obj.weak_omegas())),
                       f"len({cls}.weak_omegas())", "")]
    fields: list[Union[str, FieldSpec]] = [
        FieldSpec("intensity", label="intensity (W/cm²)", fmt=".3g"),
        FieldSpec("bsv_intensity", label="BSV intensity (W/cm²)", fmt=".3g"), "wavelength_nm",
        FieldSpec("ionization_potential", label="Ip", unit=EV), "signal_ev", FieldSpec("idler_ev", none="from ω − ω_s"),
        "n_spectral", "bandwidth_ev", "q_range", "max_order", "branch", "terms"]
    return card_scene(obj, glyph=("laser_pulse", "atom", "xuv_spectrometer"), beside=("bsv_source",), fields=fields,
                labels=labels, carries="driver",
                notes=["a driver and its twin-beam BSV perturbation merge on the atom; its harmonics, odd and even, "
                       "are analysed shot by shot (the correlation interferometry of atto_interferometry)"])
