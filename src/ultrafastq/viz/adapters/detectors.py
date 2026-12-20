# SPDX-License-Identifier: MIT
"""Detectors: twenty-four cards, the spectrometer among them.

A detector card shows the detector's parameters and its own response to inputs the card states: click probabilities
for Poisson light, an assignment or confusion matrix, an output distribution, a quantum efficiency, a timing window to
scale. A POVM is drawn by the name its factory gives it (``clicks[n]``, ``pnr``, ``homodyne[theta=…]``, ``electron
counter``…), with the channels it applies first (``pre``) as cards under it. Signal elements (coincidence counting,
dead time, afterpulsing, recovery) take the signal of a detector and are drawn as signal units.
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Mapping, Optional, Union, cast

import numpy as np

from ..cards import UM, FieldSpec, UnitSpec, card_scene, comb_input, computed
from ..scene import Inset, Label, Scene
from . import PHOTONS, Roles, register_adapter
from .spec import AdapterSpec, Computed, InsetSpec, block_average, block_average_1d, nested_cards, register_spec

__all__ = ["spectrometer_card", "povm_glyph"]

PHOTON_DETECTOR = Roles(takes=PHOTONS, gives=("signal",))
SIGNAL = Roles(takes=("signal",), gives=("signal",))
# the response models' times and rates are SI (seconds, counts per second); a card prints them in ps, ns, Hz
# (an SNSPD's jitter as 10 ps, not 1e-11)
PS = UnitSpec("ps", 1e12)
NS = UnitSpec("ns", 1e9)
HZ = UnitSpec("Hz", 1.0)


def _roles(name: str, base: Roles = PHOTON_DETECTOR) -> Roles:
    return dataclasses.replace(base, name=name)


def _poisson(mean: float, n_max: Optional[int] = None) -> np.ndarray:
    n_max = n_max if n_max is not None else int(math.ceil(mean + 12.0 * math.sqrt(mean) + 12.0))
    n = np.arange(n_max + 1)
    out: np.ndarray = np.exp(-mean + n * math.log(mean) - np.array([math.lgamma(k + 1.0) for k in n]))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the pilot, unchanged
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.measure.detectors.Spectrometer", example="measure.Spectrometer(resolution_sigma=0.2)",
                  roles=_roles("spectrometer"), family="detectors")
def spectrometer_card(obj: Any) -> Scene:
    """A spectrometer: its resolution and filter, and its own response (``apply``) to a comb of unit lines."""
    fc, fw, sigma = obj.filter_center, obj.filter_width, float(obj.resolution_sigma)
    filtered = fc is not None and fw is not None
    fields: list[Union[str, FieldSpec]] = ["resolution_sigma", FieldSpec("filter_center", none="no filter"),
                                           FieldSpec("filter_width", none="no filter")]
    notes = []
    if (fc is None) != (fw is None):
        notes.append("filter inactive: apply() needs both filter_center and filter_width")
    centre = float(fc) if filtered else 0.0
    scale = sigma if sigma > 0 else (float(fw) if filtered and fw else 1.0)
    f, comb = comb_input(centre, scale)
    resp = np.asarray(obj.apply(f, comb), float)
    inset = Inset(kind="line", data={"x": f, "y": resp}, xlabel="frequency", ylabel="response to unit lines",
                  source=f"{type(obj).__name__}.apply(freqs, comb)", role="harmonic")
    return card_scene(obj, glyph="spectrometer", fields=fields, inset=inset, notes=notes)


# ---------------------------------------------------------------------------------------------------------------------
# photon counters
# ---------------------------------------------------------------------------------------------------------------------

#: the Poisson means of the click-probability inset: 0.01 to 100 photons
CLICK_MEANS = np.geomspace(0.01, 100.0, 60)


def _click_inset(obj: Any) -> Mapping[str, Any]:
    y = np.array([float(obj.click_probability(_poisson(float(m)))) for m in CLICK_MEANS])
    return {"x": CLICK_MEANS, "y": y}


register_spec(AdapterSpec(
    cls="ultrafastq.measure.detectors.ClickDetector", family="detectors", glyph="click_detector",
    fields=("efficiency", "dark_count_prob", "afterpulse_prob", "dead_gates", "jitter_sigma"),
    inset=InsetSpec("line", _click_inset, "ClickDetector.click_probability(Poisson pn), means 0.01 to 100",
                    "mean photon number", "P(click)", xscale="log", role="quantum"),
    takes=PHOTONS, gives=("signal",), name="click detector", example="measure.ClickDetector()"))


def _matrix_inset(matrix: np.ndarray) -> Mapping[str, Any]:
    m = np.asarray(matrix, float)
    return {"x": np.arange(m.shape[1], dtype=float), "y": np.arange(m.shape[0], dtype=float), "z": m,
            "matrix": True}                                      # row 0 at the top


def _lossy_response(readout: np.ndarray, efficiency: float) -> np.ndarray:
    """P(reported m | incident n): the loss of the detector's efficiency (``povm.distributions.thin``, binomial)
    followed by its read-out matrix P(reported m | absorbed k)."""
    from ...povm.distributions import thin
    a = np.asarray(readout, float)
    n = a.shape[0]
    return np.array([thin(np.eye(n)[k], float(efficiency)) @ a for k in range(n)])


def _pnr_response(obj: Any) -> Mapping[str, Any]:
    n = 11
    return _matrix_inset(np.array([obj.measured_distribution(np.eye(n)[k]) for k in range(n)]))


register_spec(AdapterSpec(
    cls="ultrafastq.measure.detectors.PNRDetector", family="detectors", glyph="pnr_detector",
    fields=("efficiency", "resolution_sigma"),
    computed=(Computed("misassignment (n ≤ 10)", "misassignment_probability(10)"),),
    inset=InsetSpec("image", _pnr_response, "PNRDetector.measured_distribution of n = 0 … 10 incident photons "
                    "(the efficiency's loss, then assignment_matrix)", "reported m", "incident n", role="quantum"),
    takes=PHOTONS, gives=("signal",), name="PNR detector", example="measure.PNRDetector()"))


def _emccd_inset(obj: Any) -> Mapping[str, Any]:
    g = float(obj.gain)
    x = np.linspace(-6.0 * float(obj.read_noise_e), 6.0 * g, 400)
    curves = {}
    for n in (0, 1, 2):
        pn = np.zeros(3)
        pn[n] = 1.0
        curves[n] = np.asarray(obj.output_distribution(pn, x), float)
    top = 1.5 * float(np.max(curves[1]))
    notes = []
    # what the axes cut and what the spike at 0 is
    if float(np.max(curves[0])) > top:
        notes.append(f"the 0-photon curve is the read-noise peak (height {float(np.max(curves[0])):.3g}), cut at the "
                     f"top of the axes")
    qe = float(obj.quantum_efficiency)
    if qe < 1.0:
        notes.append(f"the spike at 0 of the 1-photon curve: the {100 * (1 - qe):.3g} % of photons not detected "
                     f"(quantum efficiency {qe:g})")
    out: dict[str, Any] = {"x": x, "y": curves[1], "references": {"0 photons": np.vstack([x, curves[0]]),
                                                                 "2 photons": np.vstack([x, curves[2]])},
                           "ylim": (0.0, top)}
    if notes:
        out["notes"] = tuple(notes)
    return out


register_spec(AdapterSpec(
    cls="ultrafastq.measure.detectors.EMCCDCamera", family="detectors", glyph="emccd_camera",
    fields=("gain", "read_noise_e", "quantum_efficiency"),
    inset=InsetSpec("line", _emccd_inset, "EMCCDCamera.output_distribution(pn, x): 1 photon; 0 and 2 as references",
                    "output (ADU)", "density", role="quantum"),
    takes=PHOTONS, gives=("signal",), name="EMCCD camera", example="measure.EMCCDCamera()"))


def _xuv_glyph(obj: Any) -> str:
    return "photodiode" if str(obj.kind).lower() == "photodiode" else "mcp_phosphor"


def _xuv_inset(obj: Any) -> Mapping[str, Any]:
    e = np.linspace(10.0, 200.0, 300)
    return {"x": e, "y": np.asarray(obj.quantum_efficiency(e), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.measure.detectors.XUVDetector", family="detectors", glyph=_xuv_glyph,
    fields=("kind", "gain", "gain_noise_rel"),
    inset=InsetSpec("line", _xuv_inset, "XUVDetector.quantum_efficiency(photon_ev)", "photon energy (eV)",
                    "quantum efficiency", role="harmonic"),
    takes=("harmonic",), gives=("signal",), name="XUV detector", example="measure.XUVDetector()"))


def calibration_notes(obj: Any, anchor: str = "") -> list[Label]:
    """``calibration_requirements()``: one computed note per parameter (how it is calibrated, to what accuracy)."""
    cls = type(obj).__name__
    out = []
    for req in obj.calibration_requirements():
        out.append(Label(text=f"calibrate {req.parameter}: {req.route} (accuracy {req.accuracy})",
                         value=str(req.parameter), unit=None, source=f"{cls}.calibration_requirements()",
                         provenance="computed", anchor=anchor, role="note"))
    return out


def _with_notes(scene: Scene, labels: list[Label]) -> Scene:
    main = scene.elements[0]
    extra = tuple(dataclasses.replace(lab, anchor=main.id) for lab in labels)
    return dataclasses.replace(scene, elements=(dataclasses.replace(main, labels=main.labels + extra),)
                               + scene.elements[1:])


@register_adapter("ultrafastq.measure.response.SPADResponse", example="measure.SPADResponse()",
                  roles=_roles("SPAD"), family="detectors")
def spad_response_card(obj: Any) -> Scene:
    """A single-photon avalanche diode: efficiency, dark rate, gate and afterpulsing, and what each parameter's
    calibration needs (``calibration_requirements()``)."""
    scene = card_scene(obj, glyph="click_detector", badge="SPAD",
                 fields=("efficiency", FieldSpec("dark_rate", unit=HZ), FieldSpec("gate_window", unit=NS),
                         "afterpulse_probability"))
    return _with_notes(scene, calibration_notes(obj))


@register_adapter("ultrafastq.measure.response.SNSPDResponse", example="measure.SNSPDResponse()",
                  roles=_roles("SNSPD"), family="detectors")
def snspd_response_card(obj: Any) -> Scene:
    """A superconducting nanowire detector: efficiency, jitter, dark rate and recovery, and what each parameter's
    calibration needs."""
    scene = card_scene(obj, glyph="click_detector", badge="SNSPD",
                 fields=("efficiency", FieldSpec("jitter", unit=PS), FieldSpec("dark_rate", unit=HZ),
                         FieldSpec("recovery_time", unit=NS)))
    return _with_notes(scene, calibration_notes(obj))


@register_adapter("ultrafastq.measure.response.TESResponse", example="measure.TESResponse()",
                  roles=_roles("TES"), family="detectors")
def tes_response_card(obj: Any) -> Scene:
    """A transition-edge sensor: efficiency, energy resolution, saturation and compression, its confusion matrix
    ``confusion(10).matrix`` (P(reported m | incident n)) and what its calibration needs."""
    cls = type(obj).__name__
    m = _lossy_response(obj.confusion(10).matrix, float(obj.efficiency))
    inset = Inset(kind="image", data=_matrix_inset(m), xlabel="reported m", ylabel="incident n",
                  source=f"povm.distributions.thin(efficiency) then {cls}.confusion(10).matrix", role="quantum")
    scene = card_scene(obj, glyph="pnr_detector", badge="TES", inset=inset,
                 fields=("efficiency", "energy_resolution", FieldSpec("saturation_n", none="none"), "compression"))
    return _with_notes(scene, calibration_notes(obj))


# ---------------------------------------------------------------------------------------------------------------------
# pixel grids and camera models: one adapter for five classes
# ---------------------------------------------------------------------------------------------------------------------

MAX_PIXELS = 16                      # pixels drawn a side; larger grids are summarized


def _grid_of(obj: Any) -> Any:
    return obj if hasattr(obj, "efficiency_map") and hasattr(obj, "pitch") else obj.grid


def _grid_image(obj: Any, grid: Any) -> tuple[Optional[Inset], list[str]]:
    cls = type(obj).__name__
    where = "" if grid is obj else ".grid"
    if getattr(grid, "efficiency_map", None) is None:
        return None, [f"{cls}{where}: no efficiency map (every pixel equal)"]
    z = np.asarray(grid.efficiency_map, float)
    if z.ndim == 1:
        z = z[None, :]
    zb, fy, fx = block_average(z, MAX_PIXELS)
    notes = [f"inset: the {z.shape[0]} × {z.shape[1]} map block-averaged to {zb.shape[0]} × {zb.shape[1]}"] \
        if (fy, fx) != (1, 1) else []
    return Inset(kind="image", data={"x": np.arange(zb.shape[1], dtype=float), "y": np.arange(zb.shape[0],
                                                                                               dtype=float), "z": zb},
                 xlabel="pixel", ylabel="pixel", source=f"{cls}{where}.efficiency_map", role="quantum"), notes


def _camera_glyph(obj: Any) -> str:
    return "emccd_camera" if type(obj).__name__ in ("EMCCDModel", "QCMOSModel") else "spad_array"


def _grid_params(grid: Any) -> dict[str, int]:
    """The spad_array glyph's rows and columns: the grid's own shape (a line array is one row)."""
    shape = tuple(int(k) for k in np.atleast_1d(grid.shape))
    rows, cols = (1, shape[0]) if len(shape) == 1 else (shape[0], int(np.prod(shape[1:])))
    return {"rows": rows, "cols": cols}


def _default_noise(nz: Any) -> bool:
    """Whether a camera's readout noise is the default ``ReadoutNoise()`` (its default factory)."""
    try:
        d = type(nz)()
    except Exception:                        # noqa: BLE001 - a noise without defaults is set
        return False
    return (float(nz.sigma) == float(d.sigma) and float(nz.cic) == float(d.cic)
            and tuple(getattr(nz, "hot_pixels", ()) or ()) == tuple(getattr(d, "hot_pixels", ()) or ())
            and getattr(nz, "covariance", None) is None and getattr(d, "covariance", None) is None)


def pixel_card(obj: Any) -> Scene:
    """A pixel grid, or a camera or array model with its grid: the grid's shape, pitch (µm) and modes, the number of
    pixels, the model's own parameters, and its map: the grid's efficiency map when set (up to 16 × 16 pixels,
    block-averaged beyond), a qCMOS confusion matrix, a SPAD array's crosstalk."""
    cls = type(obj).__name__
    grid = _grid_of(obj)
    labels: list[Label] = []
    notes: list[str] = []
    shape = tuple(int(k) for k in np.atleast_1d(grid.shape))
    if grid is obj:
        fields: list[Union[str, FieldSpec]] = [FieldSpec("shape", fmt="d"), FieldSpec("pitch", unit=UM, fmt=".3g"),
                                               FieldSpec("modes", none="none")]
        labels.append(computed(f"pixels = {grid.n_pixels}", float(grid.n_pixels), f"{cls}.n_pixels", ""))
    else:
        labels.append(Label(text=f"grid = {' × '.join(map(str, shape))} pixels, pitch {grid.pitch * 1e6:.3g} µm",
                            value=tuple(float(k) for k in shape), unit=None, source=f"{cls}.grid", provenance="set",
                            anchor="", role="param"))
        by_class: dict[str, list[Union[str, FieldSpec]]] = {
            "EMCCDModel": ["gain", "excess_noise_factor", FieldSpec("threshold", none="none")],
            "QCMOSModel": ["read_noise_e", "efficiency"],
            "SPADArrayModel": ["dark_probability", "efficiency"],
            # SI times and rates with their units
            "EventSensorModel": ["efficiency", FieldSpec("jitter", unit=NS), FieldSpec("dark_rate", unit=HZ),
                                 FieldSpec("dead_time", unit=NS)]}
        fields = by_class.get(cls, [])
    inset: Optional[Inset] = None
    if cls == "EMCCDModel":
        nz = obj.noise
        hot = len(tuple(getattr(nz, "hot_pixels", ()) or ()))
        labels.append(Label(text=f"read noise = σ {nz.sigma:.3g}, CIC {nz.cic:.3g}, {hot} hot pixels"
                                 + (", correlated" if getattr(nz, "covariance", None) is not None else ""),
                            value=(float(nz.sigma), float(nz.cic), float(hot)), unit=None, source=f"{cls}.noise",
                            provenance="default" if _default_noise(nz) else "set", anchor="", role="param"))
    if cls == "QCMOSModel":
        m = _lossy_response(obj.confusion(10).matrix, float(obj.efficiency))
        inset = Inset(kind="image", data=_matrix_inset(m), xlabel="reported m", ylabel="incident n",
                      source=f"povm.distributions.thin(efficiency) then {cls}.confusion(10).matrix", role="quantum")
    elif cls == "SPADArrayModel":
        x = np.asarray(obj.crosstalk, float)
        off = x - np.diag(np.diag(x)) if x.ndim == 2 and x.shape[0] == x.shape[1] else x
        labels.append(Label(text=f"crosstalk = up to {float(off.max()):.3g} a pair, {float(off.sum(0).mean()):.3g} "
                                 f"pixels triggered per detection", value=float(off.max()), unit=None,
                            source=f"{cls}.crosstalk", provenance="set", anchor="", role="param"))
        xb, fy, fx = block_average(x)
        # crosstalk[i, j]: a detection in pixel j triggers pixel i (rows i, the triggered; columns j, the firing)
        data: dict[str, Any] = {"x": block_average_1d(np.arange(x.shape[1], dtype=float), fx),
                                "y": block_average_1d(np.arange(x.shape[0], dtype=float), fy), "z": xb,
                                "matrix": True}                    # a matrix: row 0 at the top, as the others
        inset = Inset(kind="image", data=data,
                      xlabel="firing pixel j", ylabel="triggered pixel i", source=f"{cls}.crosstalk", role="quantum")
        if (fy, fx) != (1, 1):
            notes.append(f"inset: the {x.shape[0]} × {x.shape[1]} crosstalk block-averaged to {xb.shape[0]} × "
                         f"{xb.shape[1]}")
    else:
        inset, more = _grid_image(obj, grid)
        notes += more
    if any(k > MAX_PIXELS for k in _grid_params(grid).values()):
        notes.append(f"{' × '.join(map(str, shape))} pixels: the glyph draws up to {MAX_PIXELS} a side")
    camera = _camera_glyph(obj) == "emccd_camera"
    scene = card_scene(obj, glyph=_camera_glyph(obj), fields=fields, labels=labels, inset=inset, notes=notes,
                 beside=("spad_array",) if camera else (), params={} if camera else _grid_params(grid))
    if camera:                                          # the camera's pixel grid, beside it
        scene = dataclasses.replace(scene, elements=tuple(
            dataclasses.replace(e, params=_grid_params(grid), size=0.6) if e.glyph == "spad_array" else e
            for e in scene.elements))
    if cls == "EMCCDModel":
        scene = _with_notes(scene, calibration_notes(obj))
    return scene


for _path, _example, _name in (
        ("ultrafastq.measure.arrays.PixelGrid", "measure.PixelGrid(shape=(8, 8))", "pixel grid"),
        ("ultrafastq.measure.arrays.EMCCDModel", "measure.EMCCDModel(grid=measure.PixelGrid(shape=(8, 8)))",
         "EMCCD model"),
        ("ultrafastq.measure.arrays.QCMOSModel", "measure.QCMOSModel(grid=measure.PixelGrid(shape=(8, 8)))",
         "qCMOS model"),
        ("ultrafastq.measure.arrays.SPADArrayModel",
         "measure.SPADArrayModel(grid=measure.PixelGrid(shape=(4, 4)), crosstalk=0.01 * (np.ones((16, 16)) - "
         "np.eye(16)))", "SPAD array"),
        ("ultrafastq.measure.arrays.EventSensorModel", "measure.EventSensorModel(grid=measure.PixelGrid(shape=(4, 4)))",
         "event sensor")):
    register_adapter(_path, example=_example, roles=_roles(_name), family="detectors")(pixel_card)


# ---------------------------------------------------------------------------------------------------------------------
# timing: coincidence counting by events or by frames
# ---------------------------------------------------------------------------------------------------------------------

@register_adapter("ultrafastq.measure.coincidence.EventBased",
                  example="measure.EventBased(time_resolution=1e-10, window=1e-9)",
                  roles=Roles(takes=("signal",), name="coincidence (events)"), family="detectors")
def event_based_card(obj: Any) -> Scene:
    """Coincidences from time stamps: the time resolution and the window, drawn to scale (the timing jitter, a
    Gaussian of the resolution's width, inside the ±window)."""
    cls = type(obj).__name__
    w, s = float(obj.window), float(obj.time_resolution)
    span = 1.5 * max(w, 4.0 * s)
    t = np.linspace(-span, span, 400)
    jitter = np.exp(-0.5 * (t / s) ** 2) if s > 0 else (np.abs(t) == t.min()).astype(float)
    inset = Inset(kind="line", data={"x": t * 1e9, "y": jitter}, xlabel="τ (ns)", ylabel="timing jitter",
                  source=f"{cls}.time_resolution, {cls}.window (to scale)", role="quantum",
                  references={"±window": np.array([[-w * 1e9, -w * 1e9, w * 1e9, w * 1e9], [0.0, 1.05, 1.05, 0.0]])})
    return card_scene(obj, glyph="unit", fields=(FieldSpec("time_resolution", label="time resolution (s)", fmt=".3g"),
                                           FieldSpec("window", label="window (s)", fmt=".3g")),
                inset=inset, notes=["g⁽²⁾ from time stamps: coincidences within ±window over the accidentals"])


@register_adapter("ultrafastq.measure.coincidence.FrameBased", example="measure.FrameBased(frame_time=1e-3)",
                  roles=Roles(takes=("signal",), name="coincidence (frames)"), family="detectors")
def frame_based_card(obj: Any) -> Scene:
    """Coincidences from frame counts: the frame time, with four frames drawn to scale."""
    cls = type(obj).__name__
    T = float(obj.frame_time)
    t = np.linspace(0.0, 4.0 * T, 400)
    frames = ((t // T) % 2 == 0).astype(float)
    inset = Inset(kind="line", data={"x": t * 1e3, "y": frames}, xlabel="t (ms)", ylabel="frame",
                  source=f"{cls}.frame_time (to scale)", role="quantum", ylim=(-0.2, 1.4))
    return card_scene(obj, glyph="unit", fields=(FieldSpec("frame_time", label="frame time (s)", fmt=".3g"),),
                inset=inset, notes=["g⁽²⁾ from frame counts: ⟨n_a n_b⟩ / (⟨n_a⟩⟨n_b⟩) over frames"])


register_spec(AdapterSpec(
    cls="ultrafastq.measure.response.ConfusionMatrix", family="detectors", glyph="pnr_detector", badge="matrix",
    fields=("model",), computed=(Computed("n_max", "n_max"),),
    inset=InsetSpec("image", lambda o: _matrix_inset(o.matrix), "ConfusionMatrix.matrix", "reported m", "incident n",
                    role="quantum"),
    takes=PHOTONS, gives=("signal",), name="confusion matrix",
    notes=("P(m reported | n incident): each row sums to 1",), example="measure.ConfusionMatrix(matrix=np.eye(4))"))


# ---------------------------------------------------------------------------------------------------------------------
# POVMs
# ---------------------------------------------------------------------------------------------------------------------

_CLICKS = re.compile(r"^clicks\[(\d+)\]$")


def povm_glyph(name: str) -> tuple[str, Optional[str], int]:
    """The glyph of a POVM by its name: ``(glyph, badge, count)``."""
    m = _CLICKS.match(name)
    if m:
        return "click_detector", None, int(m.group(1))
    if name == "pnr":
        return "pnr_detector", None, 1
    if name.startswith("homodyne["):
        return "balanced_homodyne", None, 1
    if name == "heterodyne":
        return "balanced_homodyne", "heterodyne", 1
    if name == "electron counter":
        return "mcp_phosphor", None, 1
    if name == "electron_homodyne":
        return "electron_tof", None, 1
    if name == "mode_sorter":
        return "slm", "sorter", 1
    return "box", None, 1


def povm_display_name(name: str) -> str:
    """A POVM's name as printed."""
    import re
    m = re.fullmatch(r"homodyne\[theta=(-?[0-9.]+)\]", name)
    if m:
        return f"homodyne, θ = {float(m.group(1)):.3g} rad"
    return name


def _povm_roles(obj: Any) -> Roles:
    name = str(obj.name)
    takes = ("electron",) if name in ("electron counter", "electron_homodyne") else PHOTONS
    return Roles(takes=takes, gives=("signal",), name=povm_display_name(name))


def _meta_labels(obj: Any, cls: str) -> list[Label]:
    """The values a POVM's factory recorded in its ``meta``: each plain number, and the fields of its detector that
    differ from that detector's defaults, ``stated`` by the POVM."""
    out: list[Label] = []
    for key, v in dict(getattr(obj, "meta", None) or {}).items():
        src = f"{cls}.meta.{key}"
        if isinstance(v, (bool, int, float, np.integer, np.floating)) and not isinstance(v, complex):
            text = f"{key} = {v}" if isinstance(v, (bool, int, np.integer)) else f"{key} = {float(cast(Any, v)):.4g}"
            out.append(Label(text=text, value=v if isinstance(v, bool) else float(cast(Any, v)), unit=None,
                             source=src,
                             provenance="stated", anchor="", role="param"))
        elif isinstance(v, (complex, np.complexfloating)):
            # a complex coupling by its modulus and phase
            z = complex(cast(Any, v))
            out.append(Label(text=f"{key} = {abs(z):.4g}, phase {float(np.angle(z)):.3g} rad", value=float(abs(z)),
                             unit=None, source=src, provenance="stated", anchor="", role="param"))
        elif isinstance(v, str) and 0 < len(v) <= 32:
            out.append(Label(text=f"{key} = {v}", value=v, unit=None, source=src, provenance="stated", anchor="",
                             role="param"))
        elif dataclasses.is_dataclass(v) and not isinstance(v, type):
            shown = []
            for f in dataclasses.fields(v):
                val = getattr(v, f.name)
                if f.default is not dataclasses.MISSING and val == f.default and f.name != "efficiency":
                    continue
                if isinstance(val, (bool, int, float, np.integer, np.floating)):
                    shown.append(f"{f.name}={val:.4g}" if isinstance(val, float) else f"{f.name}={val}")
            if shown:
                out.append(Label(text=f"{key} = {type(v).__name__}({', '.join(shown)})", value=None, unit=None,
                                 source=src, provenance="stated", anchor="", role="param"))
    return out


@register_adapter("ultrafastq.povm.base.POVM", example="povm.from_click_detector(measure.ClickDetector(), 2)",
                  roles=_povm_roles, family="detectors")
def povm_card(obj: Any) -> Scene:
    """A detector as a POVM: drawn by its name (``clicks[n]``: n click detectors; ``pnr``; ``homodyne[…]``: a balanced
    homodyne; ``electron counter``…), with its outcomes (their kind and number) and modes; the channels it applies
    first (``pre``) are drawn as cards under it. Its probabilities need a state: ``probability(state)`` at run time."""
    cls = type(obj).__name__
    glyph, badge, count = povm_glyph(str(obj.name))
    out = obj.outcomes
    size = "continuous" if out.size is None else f"{out.size}"
    labels = [Label(text=f"outcomes = {out.kind}, {size}", value=f"{out.kind}, {size}", unit=None,
                    source=f"{cls}.outcomes", provenance="set", anchor="", role="param")]
    labels += _meta_labels(obj, cls)
    notes = ["available at run time, not computed here: probability(state)"]
    if count > 1:                                       # n detectors: one glyph and its count
        badge = f"× {count}"
    # the factory's name is the POVM's kind, printed as its title
    scene = card_scene(obj, glyph=glyph, fields=(FieldSpec("modes", none="all"),), labels=labels, badge=badge,
                 notes=notes, title=f"{cls}: {povm_display_name(str(obj.name))}")
    panels, _ = nested_cards(obj, ("pre",))
    if panels:
        return Scene(elements=(), layout="grid", panels=(scene,) + tuple(panels), ncols=1,
                     description=f"{scene.description} Applied first: {', '.join(p.title or '' for p in panels)}.")
    return scene


register_spec(AdapterSpec(
    cls="ultrafastq.povm.spectrometer.SpectrometerDetector", family="detectors", glyph="xuv_spectrometer",
    fields=(FieldSpec("photon_ev_per_order", label="photon energy per order (eV)"),
            FieldSpec("resolution_orders", label="resolution (orders)"),
            FieldSpec("dynamic_range_db", label="dynamic range (dB)"), FieldSpec("saturation", none="none"), "q_min",
            FieldSpec("response", show="name", none="unity")),
    nested=("response",), run_time=("record",), takes=("harmonic",), gives=("signal",), name="XUV spectrometer",
    example="povm.SpectrometerDetector()"))


def _response_inset(obj: Any) -> Mapping[str, Any]:
    """The response from 10 eV to a quarter above the highest absorption edge of its filters, where the library's
    representative filter model holds (``povm.spectrometer.FILTER_WINDOWS``: above an edge it keeps the out-of-band
    attenuation, where a real filter transmits again further up)."""
    from ...povm.spectrometer import FILTER_WINDOWS
    edges = [FILTER_WINDOWS[m][1] for m, _ in (getattr(obj, "filters", ()) or ()) if m in FILTER_WINDOWS]
    hi = 1.25 * max(edges) if edges else 200.0
    e = np.linspace(10.0, hi, 300)
    return {"x": e, "y": np.asarray(obj(e), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.povm.spectrometer.SpectrometerResponse", family="detectors", glyph="xuv_spectrometer",
    fields=(FieldSpec("filters", label="filters (material, nm)"), FieldSpec("grating", show="name", none="unity"),
            FieldSpec("detector", show="name", none="unity")),
    inset=InsetSpec("line", _response_inset, "SpectrometerResponse(photon_ev)", "photon energy (eV)", "response",
                    yscale="log", role="harmonic"),
    placeable=False, name="spectrometer response",
    notes=("the product of the filters' transmissions, the grating's efficiency and the detector's quantum "
           "efficiency",
           "drawn to a quarter above the filters' absorption edges: the representative filter model keeps its "
           "out-of-band attenuation above an edge, where a real filter transmits again further up"),
    example="povm.SpectrometerResponse()"))

register_spec(AdapterSpec(
    cls="ultrafastq.modes.temporal.QuantumPulseGate", family="detectors", glyph="bulk_crystal", badge="QPG",
    fields=(FieldSpec("gate_mode", show="name"), "conversion", FieldSpec("weights", none="none")),
    computed=(Computed("engine", "capability().engine"), Computed("regime", "capability().regime")),
    nested=("gate_mode",), run_time=("efficiencies", "selectivity", "povm"), takes=("quantum",), gives=("quantum",),
    name="quantum pulse gate",
    example="modes.QuantumPulseGate(gate_mode=modes.Mode(carrier='frequency', label='gate', center=0.057, "
            "width=0.005), conversion=0.4)"))


# ---------------------------------------------------------------------------------------------------------------------
# detector dynamics: signal units
# ---------------------------------------------------------------------------------------------------------------------

def _dead_time_inset(obj: Any) -> Mapping[str, Any]:
    tau = float(obj.tau_dead)
    r = np.geomspace(0.01, 10.0, 200) / tau
    return {"x": r * tau, "y": np.array([float(obj.measured_rate(float(v))) for v in r]) * tau,
            "references": {"no dead time": np.vstack([r * tau, r * tau])}}


register_spec(AdapterSpec(
    cls="ultrafastq.open_systems.detectors.DeadTimeModel", family="detectors", glyph="unit",
    fields=("tau_dead", "paralyzable"),
    inset=InsetSpec("line", _dead_time_inset, "DeadTimeModel.measured_rate(r)", "true rate × τ_dead",
                    "measured rate × τ_dead", xscale="log", yscale="log", role="quantum"),
    takes=("signal",), gives=("signal",), name="dead time", example="open_systems.DeadTimeModel(tau_dead=50.0)"))


def _afterpulse_inset(obj: Any) -> Mapping[str, Any]:
    T = float(obj.decay_time)
    tau = np.linspace(0.0, 5.0 * T, 300)
    return {"x": tau / T, "y": np.asarray(obj.kernel(tau), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.open_systems.detectors.AfterpulseModel", family="detectors", glyph="unit",
    fields=("probability", "decay_time"),
    inset=InsetSpec("line", _afterpulse_inset, "AfterpulseModel.kernel(τ) over [0, 5 decay_time]",
                    "τ / decay_time", "afterpulse kernel", role="quantum"),
    takes=("signal",), gives=("signal",), name="afterpulsing",
    example="open_systems.AfterpulseModel(probability=0.01, decay_time=100.0)"))


def _recovery_inset(obj: Any) -> Mapping[str, Any]:
    T = float(obj.recovery_time)
    tau = np.linspace(0.0, 5.0 * T, 300)
    return {"x": tau / T, "y": np.asarray(obj.efficiency(tau), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.open_systems.detectors.RecoveryModel", family="detectors", glyph="unit",
    fields=("recovery_time",),
    inset=InsetSpec("line", _recovery_inset, "RecoveryModel.efficiency(τ) over [0, 5 recovery_time]",
                    "τ / recovery_time", "relative efficiency", role="quantum"),
    takes=("signal",), gives=("signal",), name="recovery", example="open_systems.RecoveryModel(recovery_time=20.0)"))

register_spec(AdapterSpec(
    cls="ultrafastq.open_systems.detectors.DetectorDynamicsChannel", family="detectors", glyph="unit",
    fields=("gate", "name", FieldSpec("modes", none="all"), FieldSpec("dead_time", show="kind", none="none"),
            FieldSpec("afterpulse", show="kind", none="none")),
    nested=("dead_time", "afterpulse"), takes=("signal",), gives=("signal",), name="detector dynamics",
    example="open_systems.DetectorDynamicsChannel(dead_time=open_systems.DeadTimeModel(tau_dead=50.0), "
            "afterpulse=open_systems.AfterpulseModel(probability=0.01, decay_time=100.0))"))


# ---------------------------------------------------------------------------------------------------------------------
# the photoelectron spectrometer and the balanced detector of EOS
# ---------------------------------------------------------------------------------------------------------------------

def _electron_resolution_inset(obj: Any) -> Optional[Mapping[str, Any]]:
    """The rms momentum resolution the spectrometer applies (``ElectronSpectrometer.sigma(p)``) over 0.1 to 3 a.u.,
    or nothing for an ideal one."""
    if obj.resolution == 0.0 and obj.relative_resolution == 0.0:
        return None
    p = np.linspace(0.1, 3.0, 120)
    return {"x": p, "y": np.asarray(obj.sigma(p), float)}


register_spec(AdapterSpec(
    cls="ultrafastq.povm.electron_spectrometer.ElectronSpectrometer", family="detectors", glyph="electron_tof",
    fields=("efficiency", "resolution", "relative_resolution", "background_per_delay",
            FieldSpec("window", none="none")),
    computed=(Computed("ideal", "is_ideal"),),
    inset=InsetSpec("line", _electron_resolution_inset, "ElectronSpectrometer.sigma(p)", "momentum p (a.u.)",
                    "rms resolution σ(p) (a.u.)", role="electron"),
    run_time=("detect", "response_matrix", "moments"), takes=("electron",), gives=("signal",),
    name="electron spectrometer",
    notes=("resolution and window: in the units of the axis the spectrometer acts on (momentum in a.u. for detect, "
           "the grid's units for response_matrix); relative_resolution: dE/E",),
    example="povm.ElectronSpectrometer(efficiency=0.8, resolution=0.3)"))

register_spec(AdapterSpec(
    cls="ultrafastq.atto_interferometry.eos_detection.BalancedDetector", family="detectors",
    glyph="balanced_diodes",
    fields=("efficiency", "electronic_noise", "common_mode_rejection", "laser_rin", "shot_noise_calibration"),
    computed=(Computed("ideal", "is_ideal"),), takes=PHOTONS, gives=("signal",), name="balanced detector",
    notes=("the two photodiodes after the Wollaston prism of electro-optic sampling, subtracted",),
    example="atto_interferometry.BalancedDetector(efficiency=0.8, electronic_noise=0.05)"))
