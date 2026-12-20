# SPDX-License-Identifier: MIT
"""Modes and channels: eight cards.

A channel acts on whatever light passes it and gives the same roles on: in a setup it is a labelled box. Its card
shows its name, the modes it acts on, and what the channel computes about itself without a state: a Gaussian
channel's class (attenuator, amplifier…, whether it is physical, whether it breaks entanglement, the noise it adds)
and its margin of physicality; whether a Kraus channel preserves the trace. A mode is described, not placed: it is a
card only.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from ..cards import FieldSpec, card_scene
from ..scene import Inset, Label, Scene
from . import PHOTONS, Roles, register_adapter
from .spec import AdapterSpec, Computed, InsetSpec, register_spec

__all__ = ["gaussian_channel_card"]

ANY = ("any",)
SAME = ("same",)
MODES = FieldSpec("modes", none="all")


def _mode_profile(obj: Any) -> Optional[Mapping[str, Any]]:
    """The profile of a mode that holds its function on a grid (``meta["function"]`` with ``meta["grid"]``, a space-time
    mode of ``modes.spatiotemporal``): |u|²; nothing for a mode described by its centre and width alone."""
    meta = dict(getattr(obj, "meta", None) or {})
    u = meta.get("function")
    grid = meta.get("grid")
    if u is None or grid is None:
        return None
    u = np.asarray(u)
    if u.ndim != 2 or len(grid) != 2:
        return None
    a, b = (np.asarray(g, float) for g in grid)
    if u.shape != (len(a), len(b)):
        return None
    return {"x": b, "y": a, "z": np.abs(u) ** 2, "aspect": "equal"}


register_spec(AdapterSpec(
    cls="ultrafastq.modes.spec.Mode", family="channels", glyph="wave_packet",
    fields=("carrier", "label", FieldSpec("center", label="centre (a.u.)", none="none"),
            FieldSpec("width", none="none"), FieldSpec("basis", none="none")),
    computed=(Computed("transverse OAM", 'meta["transverse_oam"]', when='meta.get("transverse_oam")'),),
    inset=InsetSpec("image", _mode_profile, 'Mode.meta["function"] on Mode.meta["grid"]: |u|²',
                    "second coordinate (t)", "first coordinate (x)", role="driver"),
    placeable=False, name="mode", notes=("a mode is described, not placed: a card only",),
    example="modes.Mode(carrier='frequency', label='signal', center=0.057, width=0.005)"))


def _margin_text(margin: float) -> str:
    """The margin of physicality: 0 when it is zero to rounding (a channel on the boundary, such as pure loss)."""
    return "0 (to rounding)" if abs(margin) < 1e-12 else f"{margin:.4g}"


def _main_parameter(X: np.ndarray, Y: np.ndarray, kind: str) -> Any:
    """A one-mode channel's main value from its matrices: the transmissivity η = X², with the thermal photons of the
    added noise, of a loss; the gain G = X² of an amplifier; the squeezing r = ln σ_max of a squeezer; the angle of a
    rotation; ``None`` for anything else."""
    if X.shape != (2, 2):
        return None
    sv = np.linalg.svd(X, compute_uv=False)
    noiseless = float(np.max(np.abs(Y))) < 1e-12
    isotropic = abs(sv[0] - sv[1]) < 1e-12 and abs(X[0, 1]) < 1e-12 and abs(X[1, 0]) < 1e-12 and X[0, 0] > 0
    if isotropic and not noiseless:
        t = float(X[0, 0] ** 2)
        if t < 1.0:
            nth = float(Y[0, 0] / (1.0 - t) - 0.5)
            return (f"η = {t:.4g}" + (f", N_th = {nth:.3g}" if nth > 1e-9 else ""), t)
        if t > 1.0:
            return (f"G = {t:.4g}", t)
    if noiseless and abs(abs(np.linalg.det(X)) - 1.0) < 1e-9:
        if sv[0] - sv[1] > 1e-9:
            r = float(np.log(sv[0]))
            return (f"r = {r:.4g}", r)
        ang = float(np.arctan2(X[1, 0], X[0, 0]))
        if abs(ang) > 1e-12:
            return (f"θ = {ang:.4g} rad", ang)
    return None


@register_adapter("ultrafastq.channels.gaussian.GaussianChannel",
                  example="channels.GaussianChannel.loss([0.8])",
                  roles=Roles(takes=ANY, gives=SAME, name="Gaussian channel"), family="channels")
def gaussian_channel_card(obj: Any) -> Scene:
    """A Gaussian channel (X, Y, d): its name, modes and size; its class from ``classify()`` (the kind, whether it
    is physical, whether it breaks entanglement, the noise it adds) and its margin of physicality
    (``physicality_margin()``), and the matrices X and Y side by side."""
    cls = type(obj).__name__
    c = obj.classify()
    margin = float(obj.physicality_margin())
    labels = [Label(text=f"class = {c.kind}", value=str(c.kind), unit=None, source=f"{cls}.classify().kind",
                    provenance="computed", anchor="", role="param"),
              Label(text=f"physical = {bool(c.physical)}", value=str(bool(c.physical)), unit=None,
                    source=f"{cls}.classify().physical", provenance="computed", anchor="", role="param"),
              Label(text=f"entanglement breaking = {bool(c.entanglement_breaking)}",
                    value=str(bool(c.entanglement_breaking)), unit=None,
                    source=f"{cls}.classify().entanglement_breaking", provenance="computed", anchor="", role="param"),
              Label(text=f"added noise = {float(c.added_noise):.4g}", value=float(c.added_noise), unit=None,
                    source=f"{cls}.classify().added_noise", provenance="computed", anchor="", role="param"),
              Label(text=f"physicality margin = {_margin_text(margin)}", value=margin, unit=None,
                    source=f"{cls}.physicality_margin()", provenance="computed", anchor="", role="param"),
              Label(text=f"modes acted on = {obj.n_modes}", value=float(obj.n_modes), unit=None,
                    source=f"{cls}.n_modes", provenance="computed", anchor="", role="param")]
    X, Y = np.asarray(obj.X, float), np.asarray(obj.Y, float)
    n = X.shape[0]
    main = _main_parameter(X, Y, str(c.kind))
    if main is not None:                        # what the channel does, in one value (shown on it in a setup)
        labels.insert(0, Label(text=main[0], value=main[1], unit=None, source=f"{cls}.X", provenance="computed",
                               anchor="", role="param"))
    z = np.full((n, 2 * n + 1), np.nan)
    z[:, :n], z[:, n + 1:] = X, Y
    data: dict[str, Any] = {"x": np.arange(2 * n + 1, dtype=float), "y": np.arange(n, dtype=float), "z": z,
                            "matrix": True}
    inset = Inset(kind="image", data=data,
                  xlabel="columns of X | of Y", ylabel="row", source=f"{cls}.X, {cls}.Y", role="quantum")
    notes = [c.note] if getattr(c, "note", "") else []
    return card_scene(obj, glyph="box", fields=("name", MODES), labels=labels,
                inset=inset, notes=notes + ["acts on what passes it and passes on the roles it receives"])


register_spec(AdapterSpec(
    cls="ultrafastq.channels.other.KrausChannel", family="channels", glyph=None,
    fields=("name", FieldSpec("kraus", show="count", label="Kraus operators"), MODES),
    computed=(Computed("trace preserving", "is_trace_preserving()"),),
    takes=ANY, gives=SAME, name="Kraus channel",
    example="channels.KrausChannel((np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]]), np.array([[0.0, np.sqrt(0.3)], "
            "[0.0, 0.0]])), name=\"amplitude damping\")"))

register_spec(AdapterSpec(
    cls="ultrafastq.channels.other.ComponentChannel", family="channels", glyph=None,
    fields=("name", MODES, FieldSpec("per_component", show="name", label="per component")),
    takes=ANY, gives=SAME, name="component channel",
    notes=("a channel applied to each component of a mixture or hybrid state",),
    example="channels.ComponentChannel(channels.GaussianChannel.loss([0.8]).on, name=\"loss on each component\")"))

register_spec(AdapterSpec(
    cls="ultrafastq.channels.other.StochasticChannel", family="channels", glyph=None,
    fields=("name", "weights", MODES, FieldSpec("members", show="count")),
    nested=("members",), takes=ANY, gives=SAME, name="stochastic channel",
    notes=("one member channel per shot, drawn with the weights",),
    example="channels.StochasticChannel([povm.EfficiencyChannel(0.5), povm.EfficiencyChannel(0.9)], [0.3, 0.7])"))


register_spec(AdapterSpec(
    cls="ultrafastq.channels.other.ProbabilisticMap", family="channels", glyph=None, badge="heralded",
    fields=("name", "success_probability", MODES, FieldSpec("apply", show="name")),
    takes=ANY, gives=SAME, name="heralded map",
    notes=("succeeds with the probability shown; the output is kept only on success",),
    example="channels.noiseless_amplifier(1.5, cutoff=3)"))

register_spec(AdapterSpec(
    cls="ultrafastq.povm.distributions.EfficiencyChannel", family="channels", glyph=None,
    fields=(FieldSpec("eta", label="η"), "name", MODES), takes=PHOTONS, gives=SAME, name="efficiency",
    notes=("binomial loss: each photon passes with probability η",), example="povm.EfficiencyChannel(0.7)"))


def _mixing(obj: Any) -> Mapping[str, Any]:
    m = np.asarray(obj.mixing, float)
    return {"x": np.arange(m.shape[1], dtype=float), "y": np.arange(m.shape[0], dtype=float), "z": m, "matrix": True}


register_spec(AdapterSpec(
    cls="ultrafastq.povm.distributions.JitterChannel", family="channels", glyph=None,
    fields=("name", MODES, FieldSpec("mixing", show="shape")),
    inset=InsetSpec("image", _mixing, "JitterChannel.mixing", "to bin", "from bin", role="quantum"),
    takes=PHOTONS, gives=SAME, name="jitter",
    example="povm.JitterChannel(np.array([[0.8, 0.2, 0.0], [0.1, 0.8, 0.1], [0.0, 0.2, 0.8]]))"))
