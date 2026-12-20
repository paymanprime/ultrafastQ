# SPDX-License-Identifier: MIT
"""Sources the library models with functions: ``pdc``, ``xray_pairs`` and ``fel``.

A user draws them by passing the arguments they would pass to the function. The element calls the function once,
when it is created, and draws its outputs; the defaults are read from the function's signature, never retyped, so an
argument the user passed is marked ``set`` and the others ``default``:

>>> from ultrafastq import viz
>>> src = viz.sources.pdc(gain=1.2)          # bsv_source.schmidt_spectrum(1.2)
>>> ax = viz.draw(src)                        # doctest: +SKIP

======================  ===============================================  =====================================
element                 computed with                                    drawn
======================  ===============================================  =====================================
``pdc``                 ``bsv_source.schmidt_spectrum``                  K of the kept modes, m_eff; λ_k
``xray_pairs``          ``xray_qo.xray_pair_source``                     the pair and herald numbers
``fel``                 ``xray_qo.fel_photon_statistics``                g2 against theory; P(n)
======================  ===============================================  =====================================

A :class:`SourceElement` is drawable alone and inside a setup (:func:`ultrafastq.viz.setup`). The pump such an
element may take is a beam of the drawing: none of the three functions takes the pump as an input. This namespace is
not the library's ``ultrafastq.sources`` (kernel sources), whose ``KernelSource`` has its own card.

**States as sources**. ``state(obj)`` makes a quantum state the source of a setup's quantum light: the nine kinds of
state of the tutorials (a single-mode or multimode Gaussian state, its moments, a mixture of harmonic Gaussians, a
coherent superposition, a sum of Gaussians, a covariance matrix, a photon-number law). Its card prints the mean photon
number, the squeezing in dB below the vacuum, the purity and the number of modes, each with the state's own call, and a
Wigner function or photon-number inset; a two-mode state has two outputs. A setup that starts from a state object wraps
it itself (``viz.setup(GaussianState.squeezed_vacuum(0.5), ...)``); a state starts a path, as every source does. Alone,
``viz.draw(state)`` still draws the state's mechanism view.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional

import numpy as np

from .adapters import Roles, register_adapter
from .cards import _inset_words, card_scene
from .scene import Inset, Label, Scene

__all__ = ["pdc", "xray_pairs", "fel", "SourceElement", "state", "StateSource", "STATE_KINDS", "is_state"]

_UNSET: Any = object()


@dataclass(frozen=True, eq=False)
class SourceElement:
    """A source modelled by a function: the function's dotted name, its arguments (all of them, the defaults read
    from its signature), the names the user passed, the outputs it returned when the element was made, and the
    element's kind (``"pdc"``, ``"xray_pairs"``, ``"fel"``)."""

    function: str
    arguments: Mapping[str, Any]
    given: tuple[str, ...]
    outputs: Mapping[str, Any] = field(repr=False)
    kind: str

    def call(self) -> Mapping[str, Any]:
        """A fresh call of the function with the element's arguments (what the element drew)."""
        out: Mapping[str, Any] = _function(self.function)(**dict(self.arguments))
        return out

    @property
    def scene(self) -> Scene:
        """The element's card."""
        return source_element_card(self)


def _function(dotted: str) -> Any:
    module, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _make(kind: str, dotted: str, given: Mapping[str, Any]) -> SourceElement:
    fn = _function(dotted)
    sig = inspect.signature(fn)
    unknown = set(given) - set(sig.parameters)
    if unknown:
        raise TypeError(f"viz.sources.{kind}: {dotted.rpartition('.')[2]}() has no argument {', '.join(sorted(unknown))}")
    args: dict[str, Any] = {}
    for name, p in sig.parameters.items():
        if name in given:
            args[name] = given[name]
        elif p.default is not inspect.Parameter.empty:
            args[name] = p.default
        else:
            raise TypeError(f"viz.sources.{kind}: the argument {name!r} is required")
    out = fn(**args)
    return SourceElement(function=dotted, arguments=args, given=tuple(given), outputs=out, kind=kind)


def pdc(gain: float, *, pump_sigma: float = _UNSET, phasematch_sigma: float = _UNSET,
        n_modes: int = _UNSET, degenerate: bool = False) -> SourceElement:
    """High-gain parametric down-conversion: ``bsv_source.schmidt_spectrum(gain, pump_sigma, phasematch_sigma,
    n_modes)`` (the defaults are the function's). Drawn with the Schmidt number K of the modes it keeps (the full
    distribution's K noted), its effective mode number m_eff and its Schmidt weights λ_k; it gives quantum light at
    two outputs (signal and idler), or at one with ``degenerate=True`` (signal and idler in one beam: squeezed
    vacuum), and may take a pump."""
    given = {k: v for k, v in (("gain", gain), ("pump_sigma", pump_sigma), ("phasematch_sigma", phasematch_sigma),
                               ("n_modes", n_modes)) if v is not _UNSET}
    return _make("pdc_degenerate" if degenerate else "pdc", "ultrafastq.bsv_source.schmidt_spectrum", given)


def xray_pairs(gain: float, *, phase_mismatch: float = _UNSET, length: float = _UNSET,
               efficiency: float = _UNSET) -> SourceElement:
    """X-ray parametric down-conversion: ``xray_qo.xray_pair_source(gain, phase_mismatch=…, length=…,
    efficiency=…)``. Drawn with its effective gain, pairs per shot, herald probability, the heralded photon number
    and Fano factor, and whether the heralded state is sub-Poissonian and negative at the origin of its Wigner
    function; it gives quantum light at two outputs, and may take X-rays."""
    given = {k: v for k, v in (("gain", gain), ("phase_mismatch", phase_mismatch), ("length", length),
                               ("efficiency", efficiency)) if v is not _UNSET}
    return _make("xray_pairs", "ultrafastq.xray_qo.xray_pair_source", given)


def fel(mode: Literal["sase", "seeded"], mean_photons: float, *, n_longitudinal_modes: int = _UNSET,
        n_max: int = _UNSET) -> SourceElement:
    """A free-electron laser: ``xray_qo.fel_photon_statistics(mode, mean_photons, n_longitudinal_modes, n_max)``.
    Drawn with its g2 against the theory's and its photon-number law P(n); it gives X-rays and may take the electron
    beam. A cutoff ``n_max`` that truncates the law is refused (by the function), naming the cutoff needed."""
    given = {k: v for k, v in (("mode", mode), ("mean_photons", mean_photons),
                               ("n_longitudinal_modes", n_longitudinal_modes), ("n_max", n_max)) if v is not _UNSET}
    return _make("fel", "ultrafastq.xray_qo.fel_photon_statistics", given)


# ---------------------------------------------------------------------------------------------------------------------
# the elements' cards and roles
# ---------------------------------------------------------------------------------------------------------------------

#: per kind: the glyphs, the computed outputs printed (key, printed name, format), the short name, and the roles
_KINDS: Mapping[str, Mapping[str, Any]] = {
    "pdc": {"glyph": ("bsv_source",), "name": "PDC pairs",
            "show": (("m_eff", "m_eff", ".4g"),),
            "roles": Roles(takes=("driver",), gives=("quantum",), outputs=2, name="PDC pairs")},
    # signal and idler in one beam, one output
    "pdc_degenerate": {"glyph": ("bsv_source",), "name": "degenerate PDC",
                       "show": (("m_eff", "m_eff", ".4g"),),
                       "roles": Roles(takes=("driver",), gives=("quantum",), outputs=1, name="degenerate PDC")},
    # the X-ray pump in its own colour into the crystal's two cones
    "xray_pairs": {"glyph": ("xray_pair_crystal",), "name": "X-ray pairs",
                   "show": (("effective_gain", "effective gain", ".4g"), ("pairs_per_shot", "pairs per shot", ".3g"),
                            ("herald_probability", "herald probability", ".3g"),
                            ("heralded_mean_photons", "heralded ⟨n⟩", ".4g"),
                            ("heralded_fano", "heralded Fano factor", ".3g"),
                            ("sub_poissonian", "sub-Poissonian", ""),
                            ("wigner_origin", "W(0) of the heralded state", ".3g")),
                   "roles": Roles(takes=("harmonic",), gives=("quantum",), outputs=2, name="X-ray pairs")},
    "fel": {"glyph": ("fel_undulator",), "name": "FEL",
            "show": (("g2", "g⁽²⁾", ".6g"), ("g2_theory", "g⁽²⁾ in theory", ".6g")),
            "roles": Roles(takes=("electron",), gives=("harmonic",), name="FEL")},
}

#: the outputs shown on the element in a setup
BRIEF = {"pdc": ("lambdas",), "pdc_degenerate": ("lambdas",), "xray_pairs": ("pairs_per_shot",), "fel": ("g2",)}


def _arg_labels(el: SourceElement) -> list[Label]:
    fn = el.function.rpartition(".")[2]
    out = []
    for name, v in el.arguments.items():
        text = f"{v:.4g}" if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else str(v)
        out.append(Label(text=f"{name} = {text}", value=v if isinstance(v, (int, float, str)) else str(v), unit=None,
                         source=f"{fn}.{name}", provenance="set" if name in el.given else "default", anchor="",
                         role="param"))
    return out


def output_labels(el: SourceElement) -> list[Label]:
    """The computed outputs a source element prints: each with its call as source."""
    spec = _KINDS[el.kind]
    fn = el.function.rpartition(".")[2]
    out = []
    for key, name, fmt in spec["show"]:
        v = el.outputs[key]
        text = str(bool(v)) if isinstance(v, (bool, np.bool_)) else format(float(v), fmt)
        out.append(Label(text=f"{name} = {text}", value=text if isinstance(v, (bool, np.bool_)) else float(v),
                         unit=None, source=f'{fn}(…)["{key}"]', provenance="computed", anchor="", role="param"))
    return out


def source_element_card(el: SourceElement) -> Scene:
    """The card of a source element: the function's arguments (set or default), its computed outputs and, for
    ``pdc`` and ``fel``, the Schmidt weights or the photon-number law as bars."""
    spec = _KINDS[el.kind]
    fn = el.function.rpartition(".")[2]
    inset: Optional[Inset] = None
    notes = [f"computed by {el.function.replace('ultrafastq.', '')}, once, when the element was made"]
    extra: list[Label] = []
    if el.kind in ("pdc", "pdc_degenerate"):
        lam = np.asarray(el.outputs["lambdas"], float)
        inset = Inset(kind="bars", data={"x": np.arange(len(lam), dtype=float), "y": lam}, xlabel="Schmidt mode k",
                      ylabel="λ_k", source=f'{fn}(…)["lambdas"]', role="quantum")
        # the K of the modes kept: 1/Σλ² of the weights the function returns (renormalized over
        # the kept modes), and the full distribution's K as a note: one kept mode is K = 1, not the 2.125 of all
        k_kept = float(np.sum(lam) ** 2 / np.sum(lam ** 2))
        extra.append(Label(text=f"Schmidt K ({len(lam)} mode{'' if len(lam) == 1 else 's'}) = {k_kept:.4g}",
                           value=k_kept, unit=None,
                           source=f'{fn}(…)["lambdas"]', provenance="computed", anchor="", role="param"))
        k_full = float(el.outputs["schmidt_K"])
        if abs(k_full - k_kept) > 1e-3 * k_full:
            notes.append(f'the full distribution\'s Schmidt number is K = {k_full:.4g} ({fn}(…)["schmidt_K"]); '
                         f"{len(lam)} of its modes are kept")
        if el.outputs.get("fixed_shape_approximation"):
            notes.append("fixed-shape approximation: the mode shapes are those of low gain and the gain narrows only "
                         "the weights; a JSA that changes along the crystal changes the shapes too "
                         "(bsv_source.gain_dependent_modes, bsv_source.fixed_shape_error)")
        if el.kind == "pdc_degenerate":
            notes.append("degenerate: signal and idler in one beam (one output), a squeezed vacuum of these modes")
    elif el.kind == "fel":
        from .adapters.spec import block_average_1d
        pn = np.asarray(el.outputs["pn"], float)
        x = np.arange(len(pn), dtype=float)
        if len(pn) > 400:
            f = int(np.ceil(len(pn) / 400))
            x, pn = block_average_1d(x, f), block_average_1d(pn, f)
            notes.append(f"inset: the law block-averaged in groups of {f} photon numbers")
        inset = Inset(kind="bars", data={"x": x, "y": pn}, xlabel="photon number n", ylabel="P(n)",
                      source=f'{fn}(…)["pn"]', role="harmonic")
    shown = _arg_labels(el) + extra + output_labels(el)
    title = "viz.sources.pdc (degenerate)" if el.kind == "pdc_degenerate" else f"viz.sources.{el.kind}"
    return card_scene(el, glyph=spec["glyph"], fields=(), labels=shown, inset=inset, notes=notes, title=title,
                carries="quantum",
                description=f"The {spec['name']} source drawn from {fn}: " + "; ".join(lab.text for lab in shown) + ".")


register_adapter("ultrafastq.viz.sources.SourceElement", example="viz.sources.pdc(gain=1.2)",
                 roles=lambda el: _KINDS[el.kind]["roles"], family="sources")(
    lambda el, **opts: source_element_card(el))


# ---------------------------------------------------------------------------------------------------------------------
# states as sources
# ---------------------------------------------------------------------------------------------------------------------

#: the classes of state a setup may start from, and their kinds
STATE_KINDS: Mapping[str, str] = {
    "ultrafastq.states.core.GaussianState": "gaussian",
    "ultrafastq.phasespace.gaussian.GaussianState": "phasespace",
    "ultrafastq.gaussian_multimode.core.MultimodeGaussianState": "multimode",
    "ultrafastq.states.protocol.Moments": "moments",
    "ultrafastq.theory.harmonic_state.HarmonicMixture": "mixture",
    "ultrafastq.qed.conditioning.CoherentSuperposition": "superposition",
    "ultrafastq.nongaussian.states.SumOfGaussians": "sum_of_gaussians",
}
_KIND_WORDS = {"gaussian": "Gaussian state", "phasespace": "Gaussian state", "multimode": "multimode Gaussian state",
               "moments": "state (its moments)", "mixture": "mixture of Gaussians",
               "superposition": "coherent superposition", "sum_of_gaussians": "sum of Gaussians",
               "covariance": "Gaussian state (its covariance)", "photon_numbers": "photon-number law"}


def _state_kind(obj: Any) -> Optional[str]:
    for klass in type(obj).__mro__:
        k = STATE_KINDS.get(f"{klass.__module__}.{klass.__qualname__}")
        if k is not None:
            return k
    return None


def is_state(obj: Any) -> bool:
    """Whether ``obj`` is one of the kinds of state a setup may start from (:data:`STATE_KINDS`)."""
    return _state_kind(obj) is not None


@dataclass(frozen=True, eq=False)
class StateSource:
    """A quantum state as the source of a setup's quantum light: its kind, the state (or the array it was given), its
    printed name and its number of modes."""

    kind: str
    state: Any = field(repr=False)
    label: Optional[str] = None
    modes: int = 1

    @property
    def roles(self) -> Roles:
        return Roles(takes=(), gives=("quantum",), outputs=2 if self.modes == 2 else 1,
                     name=self.label or _KIND_WORDS[self.kind])


def state(obj: Any = None, *, pn: Any = None, cov: Any = None, mean: Any = None,
          label: Optional[str] = None) -> StateSource:
    """A quantum state as a source (``viz.setup(viz.sources.state(sv), ...)``): a state object of one of the kinds
    of :data:`STATE_KINDS`, a covariance matrix ``cov`` (with ``mean``; vacuum variance ½, quadratures interleaved
    ``x₁, p₁, x₂, p₂, …``: a two-mode squeezed vacuum is given so) or a photon-number law ``pn``. ``label`` names it
    in a setup."""
    given = [x is not None for x in (obj, pn, cov)]
    if sum(given) != 1:
        raise ValueError("viz.sources.state takes one of: a state object, cov= (a covariance matrix) or pn= (a "
                         "photon-number law)")
    if obj is not None:
        kind = _state_kind(obj)
        if kind is None:
            raise TypeError(f"viz.sources.state: a {type(obj).__name__} is not a state of the kinds a setup starts "
                            f"from ({', '.join(k.rpartition('.')[2] for k in STATE_KINDS)}); give cov= or pn=")
        return StateSource(kind, obj, label, _modes_of(kind, obj))
    if cov is not None:
        from ..gaussian_multimode import MultimodeGaussianState
        V = np.asarray(cov, float)
        if V.ndim != 2 or V.shape[0] != V.shape[1] or V.shape[0] % 2:
            raise ValueError(f"viz.sources.state(cov=…): a 2N × 2N covariance matrix, not of shape {V.shape}")
        mu = np.zeros(V.shape[0]) if mean is None else np.asarray(mean, float)
        return StateSource("covariance", MultimodeGaussianState(mu, V), label, V.shape[0] // 2)
    P = np.asarray(pn, float).ravel()
    if P.size < 2 or np.any(P < -1e-12) or not np.isfinite(P).all():
        raise ValueError("viz.sources.state(pn=…): a photon-number law: non-negative probabilities P(n), n = 0, 1, …")
    return StateSource("photon_numbers", P, label, 1)


def _modes_of(kind: str, obj: Any) -> int:
    if kind in ("gaussian", "superposition", "sum_of_gaussians"):
        return 1
    if kind == "multimode":
        return int(np.asarray(obj.cov).shape[0] // 2)
    return int(getattr(obj, "n_modes", 1))


def _computed(text: str, value: Any, source: str, unit: Optional[str] = None) -> Label:
    return Label(text=text, value=value, unit=unit, source=source, provenance="computed", anchor="", role="param")


def _db(v_min: float, vac: float) -> float:
    return float(-10.0 * np.log10(v_min / vac)) if v_min > 0 else float("inf")


def _wigner_grid(fn: Any, half: float, n: int = 121) -> tuple[np.ndarray, np.ndarray]:
    """W(x, p) on an n × n grid of ±half, as an image holds it: rows p, columns x (``z[j, i] = W(x_i, p_j)``, the
    layout the library's ``wigner(x, p)`` returns for two axes; a function of points gets the same meshgrid)."""
    x = np.linspace(-half, half, n)
    z = np.asarray(fn(x, x), float)
    if z.shape != (n, n):                                  # a function of points: on the meshgrid, rows p
        X, Pm = np.meshgrid(x, x)
        z = np.asarray(fn(X, Pm), float)
    return x, z


def _wigner_inset(fn: Any, source: str, half: float = 4.0, n: int = 121) -> tuple[Inset, float]:
    """The Wigner function as an inset, and its negativity ∫|W| dx dp − 1 by the library's own measure
    (``states.core.wigner_negativity``)."""
    from ..states.core import wigner_negativity
    x, z = _wigner_grid(fn, half, n)
    neg = float(wigner_negativity(z, x, x))
    from .adapters.spec import block_average
    zb, fy, fx = block_average(z)
    xs = x if fx == 1 else np.array([x[i:i + fx].mean() for i in range(0, n, fx)])
    # the grid it is computed on and the one it is drawn on
    drawn = "" if (fy, fx) == (1, 1) else f", drawn block-averaged to {zb.shape[0]} × {zb.shape[1]}"
    return Inset(kind="image", data={"x": xs, "y": xs, "z": zb}, xlabel="x", ylabel="p",
                 source=f"{source} on a {n} × {n} grid{drawn}", role="quantum"), neg


def _grid_covariance(fn: Any, half: float, n: int = 241) -> np.ndarray:
    """The quadratures' covariance [[Var x, Cov], [Cov, Var p]] of a state given by its Wigner function, from the
    moments of W(x, p) on a grid (the vacuum's variance is ½)."""
    x, z = _wigner_grid(fn, half, n)
    dx = float(x[1] - x[0])
    w = z * dx * dx
    s = float(np.sum(w))
    X, P = np.meshgrid(x, x)                               # rows p, columns x, as the grid
    mx, mp = float(np.sum(X * w)) / s, float(np.sum(P * w)) / s
    vxx = float(np.sum((X - mx) ** 2 * w)) / s
    vpp = float(np.sum((P - mp) ** 2 * w)) / s
    vxp = float(np.sum((X - mx) * (P - mp) * w)) / s
    return np.array([[vxx, vxp], [vxp, vpp]])


def _ellipse_of(cov2: np.ndarray) -> dict[str, float]:
    """The glyph's ellipse from a mode's 2 × 2 quadrature covariance: its axes' ratio √(λ_min/λ_max) and the angle of
    its major axis (degrees from x)."""
    w, v = np.linalg.eigh(np.asarray(cov2, float))
    ratio = float(np.sqrt(max(w[0], 0.0) / w[1])) if w[1] > 0 else 1.0
    ang = float(np.degrees(np.arctan2(v[1, 1], v[0, 1]))) % 180.0
    return {"ratio": max(ratio, 0.05), "orientation": 0.0 if ratio > 0.98 else ang}


def _squeezing(db: float, source: str, suffix: str = "") -> Label:
    """The squeezing of a state's best quadrature in dB below the vacuum; none when no quadrature lies below it."""
    if db > 5e-3:
        return _computed(f"squeezing = {db:.3g} dB{suffix}", db, source, "dB")
    return _computed(f"squeezing = none (the smallest variance {abs(db):.3g} dB above the vacuum's{suffix})", db, source,
                     "dB")


def _ratio(db: float) -> float:
    """The glyph's ellipse when no covariance is at hand: its minor axis over its major for a pure state squeezed
    by ``db`` (10^(−dB/10); a circle when none)."""
    return max(float(10.0 ** (-db / 10.0)), 0.05) if db > 5e-3 else 1.0


def state_card(el: StateSource) -> Scene:
    """The card of a state as a source: its mean photon number, its squeezing in dB below the vacuum, its purity and
    its number of modes, each with the state's own call, and a Wigner function or photon-number inset."""
    obj, kind = el.state, el.kind
    cls = type(obj).__name__ if kind != "photon_numbers" else "P(n)"
    labels: list[Label] = []
    notes: list[str] = []
    inset: Optional[Inset] = None
    params: dict[str, Any] = {"ratio": 1.0, "orientation": 0.0}
    if kind == "gaussian":
        cov = np.asarray(obj.cov, float)
        lam = np.linalg.eigvalsh(cov)
        nbar, purity = float(obj.mean_photon_number), float(obj.purity)
        src = f"numpy.linalg.eigvalsh({cls}.cov)"
        labels += [_computed(f"n̄ = {nbar:.4g}", nbar, f"{cls}.mean_photon_number"),
                   _squeezing(_db(float(lam[0]), 0.5), src),
                   _computed(f"purity = {purity:.4g}", purity, f"{cls}.purity")]
        inset, _ = _wigner_inset(obj.wigner, f"{cls}.wigner(x, p)", half=4.0 * max(float(np.sqrt(lam[1])), 0.71))
        params = _ellipse_of(cov[:2, :2])
    elif kind in ("multimode", "covariance"):
        n = np.asarray(obj.mean_photon_numbers(), float)
        sp = obj.squeezing_spectrum()
        purity = float(obj.purity)
        name = "MultimodeGaussianState"
        labels += [_computed("n̄ = " + ", ".join(f"{v:.4g}" for v in n[:4]) + (" …" if n.size > 4 else "")
                             + (" (per mode)" if n.size > 1 else ""), tuple(float(v) for v in n[:8]),
                             f"{name}.mean_photon_numbers()"),
                   _squeezing(float(sp["joint_squeezing_db"]), f'{name}.squeezing_spectrum()["joint_squeezing_db"]',
                              " (best supermode)"),
                   _computed(f"purity = {purity:.4g}", purity, f"{name}.purity")]
        params = _ellipse_of(np.asarray(obj.cov, float)[:2, :2])         # mode 1 (xpxp ordering)
        if el.modes == 2:
            ln = float(obj.log_negativity([0]))
            labels.append(_computed(f"log-negativity = {ln:.4g}", ln, f"{name}.log_negativity([0])"))
            V = np.asarray(obj.cov, float)[np.ix_([0, 2], [0, 2])]
            w, vec = np.linalg.eigh(V)
            ang = float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1])))
            t = np.linspace(0.0, 2 * np.pi, 121)
            r0 = 1.0 / np.sqrt(2.0)
            inset = Inset(kind="ellipse", data={"center": np.zeros((1, 2)), "width": np.array([2 * np.sqrt(w[1])]),
                                                "height": np.array([2 * np.sqrt(w[0])]), "angle": np.array([ang])},
                          xlabel="x₁", ylabel="x₂", source=f"numpy.linalg.eigh({name}.cov[x₁, x₂])",
                          references={"vacuum": np.vstack([r0 * np.cos(t), r0 * np.sin(t)])}, role="quantum")
    elif kind == "phasespace":
        C, P0 = np.asarray(obj.cov_real("W"), float), np.asarray(obj.cov_real("P"), float)
        vac = float(C[0, 0] - P0[0, 0])                       # the W representation adds the vacuum's variance
        lam = np.linalg.eigvalsh(C)
        nbars = np.atleast_1d(np.asarray(obj.nbar, float))
        purity = float(vac ** el.modes / np.sqrt(np.linalg.det(C)))
        labels += [_computed("n̄ = " + ", ".join(f"{v:.4g}" for v in nbars[:4]), tuple(float(v) for v in nbars[:8]),
                             f"{cls}.nbar"),
                   _squeezing(_db(float(lam[0]), vac), f'numpy.linalg.eigvalsh({cls}.cov_real("W"))'),
                   _computed(f"purity = {purity:.4g}", purity, f'numpy.linalg.det({cls}.cov_real("W"))')]
        m = int(el.modes)
        params = _ellipse_of(C[np.ix_([0, m], [0, m])])                  # mode 1 (x₁ … x_M, y₁ … y_M ordering)
    elif kind == "moments":
        from ..gaussian_multimode import MultimodeGaussianState
        g = MultimodeGaussianState.from_moments(obj.alpha, obj.normal, obj.pair)
        n = np.asarray(g.mean_photon_numbers(), float)
        sp = g.squeezing_spectrum()
        purity = float(g.purity)
        src = "gaussian_multimode.MultimodeGaussianState.from_moments(Moments)"
        labels += [_computed("n̄ = " + ", ".join(f"{v:.4g}" for v in n[:4]), tuple(float(v) for v in n[:8]),
                             f"{src}.mean_photon_numbers()"),
                   _squeezing(float(sp["joint_squeezing_db"]), f"{src}.squeezing_spectrum()", " (best supermode)"),
                   _computed(f"purity = {purity:.4g} (of the Gaussian state of these moments)", purity,
                             f"{src}.purity")]
        params = _ellipse_of(np.asarray(g.cov, float)[:2, :2])          # mode 1 (xpxp ordering)
    elif kind == "mixture":
        n = np.asarray(obj.photon_numbers(), float)
        sq = [-float(obj.squeezing_db(i)) for i in range(int(obj.n_modes))]
        best = int(np.argmax(sq))
        labels += [_computed("n̄ = " + ", ".join(f"{v:.4g}" for v in n[:4]) + (" …" if n.size > 4 else ""),
                             tuple(float(v) for v in n[:8]), f"{cls}.photon_numbers()"),
                   _squeezing(sq[best], f"{cls}.squeezing_db({best})", f" (mode {best + 1})")]
        params = {"ratio": _ratio(sq[best]), "orientation": 0.0}
        notes.append(f"purity: a mixture of {len(np.atleast_1d(obj.weights))} Gaussian components, not computed")
        notes.append(f"orders: {', '.join(str(o) for o in obj.orders)}")
    elif kind == "superposition":
        nbar = float(obj.mean_photon_number())
        labels += [_computed(f"n̄ = {nbar:.4g}", nbar, f"{cls}.mean_photon_number()")]
        amp = np.abs(np.asarray(obj.amplitudes, complex))
        half = max(4.0, 1.5 * float(amp.max()) * 1.42 + 2)
        inset, neg = _wigner_inset(obj.wigner, f"{cls}.wigner(x, p)", half=half)
        cov2 = _grid_covariance(obj.wigner, half)
        lam = np.linalg.eigvalsh(cov2)
        labels += [_squeezing(_db(float(lam[0]), 0.5), f"the variances of {cls}.wigner(x, p) on a 241 × 241 grid",
                              " (its best quadrature)"),
                   _computed(f"Wigner negativity = {neg:.3g} (∫|W| − 1)", neg,
                             f"states.core.wigner_negativity({cls}.wigner(x, p)) on a 121 × 121 grid")]
        params = _ellipse_of(cov2)
        notes.append("purity 1: a superposition of coherent states is a pure state; it is not Gaussian, so its "
                     "squeezing is that of its quadratures' variances, and its Wigner function is negative")
    elif kind == "sum_of_gaussians":
        nbar, purity = float(obj.mean_photon_number()), float(obj.purity())
        labels += [_computed(f"n̄ = {nbar:.4g}", nbar, f"{cls}.mean_photon_number()"),
                   _computed(f"purity = {purity:.4g}", purity, f"{cls}.purity()")]
        inset, neg = _wigner_inset(obj.wigner, f"{cls}.wigner(x, p)", half=max(4.0, 2 * np.sqrt(2 * nbar + 1) + 1))
        labels.append(_computed(f"Wigner negativity = {neg:.3g} (∫|W| − 1)", neg,
                                f"states.core.wigner_negativity({cls}.wigner(x, p)) on a 121 × 121 grid"))
    else:                                                   # a photon-number law
        from ..states import g2_from_pn, mandel_q
        P = np.asarray(obj, float)
        nn = np.arange(P.size, dtype=float)
        nbar = float(np.sum(nn * P) / np.sum(P))
        g2, q = float(g2_from_pn(P)), float(mandel_q(P))
        labels += [_computed(f"n̄ = {nbar:.4g}", nbar, "Σ n P(n) of the law given"),
                   _computed(f"g⁽²⁾ = {g2:.4g}", g2, "states.g2_from_pn(P)"),
                   _computed(f"Mandel Q = {q:.4g}", q, "states.mandel_q(P)")]
        notes.append("purity and squeezing: a photon-number law alone fixes neither")
        x, y = nn, P
        if P.size > 400:
            from .adapters.spec import block_average_1d
            f_ = int(np.ceil(P.size / 400))
            x, y = block_average_1d(nn, f_), block_average_1d(P, f_)
        inset = Inset(kind="bars", data={"x": x, "y": y}, xlabel="photon number n", ylabel="P(n)",
                      source="the photon-number law given", role="quantum")
    labels.append(_computed(f"modes = {el.modes}", el.modes, f"{cls}: its number of modes"))
    if el.modes == 2:
        notes.append("two modes: the state's two outputs carry its two modes")
    name = el.label or _KIND_WORDS[kind]
    return card_scene(el, glyph="phase_space_ellipse", fields=(), labels=labels, inset=inset, notes=notes,
                title=f"viz.sources.state: {name}", carries="quantum", params=params,
                description=f"The {_KIND_WORDS[kind]} {('(' + el.label + ') ') if el.label else ''}as a source of "
                            f"quantum light: " + "; ".join(lab.text for lab in labels) + "."
                            # and its inset, as every card names it
                            + (_inset_words(inset) if inset is not None else ""))


register_adapter("ultrafastq.viz.sources.StateSource",
                 example="viz.sources.state(states.GaussianState.squeezed_vacuum(0.5))",
                 roles=lambda el: el.roles, family="sources")(lambda el, **opts: state_card(el))

# the states with no card or view of their own (the coverage map's layer 0): drawn, and placed in a setup, as the
# card of the state as a source (a state with its own card keeps it, states.GaussianState its card; a
# state a view draws keeps its view, phasespace.GaussianState its phase_space)
for _path, _example in (
        ("ultrafastq.states.protocol.Moments", "states.GaussianState.squeezed_vacuum(0.5).moments()"),
        ("ultrafastq.theory.harmonic_state.HarmonicMixture",
         "theory.harmonic_state.HarmonicMixture((9,), np.array([0.5, 0.5]), np.array([[0.4, 0.0], [-0.4, 0.0]]), "
         "np.array([0.5 * np.eye(2), np.diag([0.3, 0.8])]))"),
        ("ultrafastq.qed.conditioning.CoherentSuperposition", "qed.CoherentSuperposition([1.0, -1.0], [1.0, 1.0])")):
    register_adapter(_path, example=_example, roles=lambda obj: state(obj).roles, family="sources")(
        lambda obj, **opts: state_card(state(obj)))
