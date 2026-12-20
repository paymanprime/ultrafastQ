# SPDX-License-Identifier: MIT
"""The result plots: one plotting function per major data product, in the visual language of every figure of the library
(restyled).

Design rules (uniform across the module):

* every function accepts ``ax=None`` (a new figure is created if omitted) and **returns the matplotlib Axes** (or
  array of Axes for multi-panel figures), so plots compose into user layouts;
* each draws through a shared panel of the mechanism views (:mod:`ultrafastq.viz.mechanisms.panels`), so that a plot,
  a mechanism view and a result view of the same data look the same: colours from the tokens by what a curve carries
  (spectra ``harmonic``, a driver's laws ``driver``, electrons ``electron``, quantum states ``quantum``, references
  dashed in ``quiet``), the diverging map for Wigner functions and the sequential map for densities;
* each draws inside :func:`~ultrafastq.viz.style` (``theme=`` names the theme), so it changes no global rcParam and
  pins ``figure.dpi`` to 100 whatever the environment sets; image meshes are rasterized in SVG, text and lines stay
  vectors;
* they accept the library's objects as well as arrays (a driver, a typed ``Spectrum``, a ``SchmidtResult``, a
  ``QPinemInteraction``…); their arguments after the data are keyword-only;
* matplotlib is an **optional dependency** (``pip install ultrafastq[viz]``), imported on the first plot: importing
  this module costs nothing, and without matplotlib a plot raises a clear error at call time.

Coverage map
------------
states/qed      → :func:`plot_wigner`, :func:`plot_photon_statistics`, :func:`plot_intensity_distribution`
semiclassical   → :func:`plot_trajectories`
qhhg/experiment → :func:`plot_spectra`, :func:`plot_experiment`
measure         → :func:`plot_homodyne_tomogram`, :func:`plot_density_matrix`, :func:`plot_kraken_traces`,
                  :func:`plot_schmidt_weights`
dynamics        → :func:`plot_buildup`, :func:`plot_sideband_comb`
theory (SFPG)   → :func:`plot_jsa`
expdesign       → :func:`plot_rabbitt`

Conventions: ``plot_wigner`` orients each source's array (rows = x in ``nongaussian`` and ``qhhg``) and takes
``indexing=`` for arrays; ``plot_buildup`` lays out its own figure, not pyplot's current one; ``plot_jsa`` draws the
energy-conservation ridge; image plots write their meshes as images, not vectors (an SVG of ``plot_wigner`` takes tens
of kB); ``plot_experiment`` normalizes its two spectra jointly, so that their ratio shows, and carries the run's
validity badge; ``plot_sideband_comb``'s log axis tops out at twice the largest probability.
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..qed.conditioning import CoherentSuperposition
    from ..states.core import GaussianState
    from .scene import Plot

# matplotlib is an optional dependency, imported on the first plot: importing this module costs nothing, and a missing
# matplotlib raises at call time with the install hint
HAS_MPL = importlib.util.find_spec("matplotlib") is not None
plt: Any = None


def _require_mpl() -> None:
    """Import matplotlib's pyplot on first use (this module's ``plt``), or raise with the install hint."""
    global plt
    if not HAS_MPL:
        raise ImportError(
            "plotting requires matplotlib; install with "
            "pip install 'ultrafastq[viz]' or pip install matplotlib"
        )
    if plt is None:
        import matplotlib.pyplot as _plt
        plt = _plt


def _get_ax(ax: Any, **fig_kw: Any) -> Any:
    """An axes to draw into: ``ax``, or a new pyplot figure's (the named schematics of ``viz.show_schematic``)."""
    _require_mpl()
    if ax is None:
        _, ax = plt.subplots(**fig_kw)
    return ax


def _theme(theme: Optional[str], ax: Any = None) -> Any:
    from .style import get_theme
    if theme is not None:
        return get_theme(theme)
    from .style import active_theme
    act = active_theme()
    return act if act is not None else get_theme("notebook")


def _colorbar(ax: "Axes", label: str, th: Any) -> Any:
    """A colour bar for the first colour-mapped artist of the axes, styled by the theme."""
    mappable = next((c for c in ax.collections if getattr(c, "get_array", None) is not None
                     and c.get_array() is not None), None)
    if mappable is None:
        return None
    cb = ax.figure.colorbar(mappable, ax=ax)
    small = th.sizes["small"]
    cb.set_label(label, fontsize=small, color=th.tokens["ink"], labelpad=2.0)
    cb.ax.tick_params(labelsize=small, colors=th.tokens["quiet"], length=2.0, width=0.5, pad=1.5)
    cb.outline.set_edgecolor(th.tokens["quiet"])
    cb.outline.set_linewidth(0.6)
    return cb


def _draw(p: "Plot", ax: Optional["Axes"], figsize: tuple[float, float], theme: Optional[str] = None,
          title: Optional[str] = None) -> "Axes":
    """Draw a shared panel into ``ax`` (a new pyplot figure of ``figsize`` when ``None``), inside the theme's style;
    the panel's colour bar beside it, its title as the axes' title."""
    _require_mpl()
    from .mechanism_render import _draw_plot
    from .style import style
    th = _theme(theme, ax)
    with style(th.name):
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        _draw_plot(ax, p, th, None)
        if p.colorbar:
            _colorbar(ax, p.colorbar, th)
        if title:
            ax.set_title(title, fontsize=th.sizes["label"], color=th.tokens["ink"])
    return ax


def _note(ax: "Axes", text: str, th: Any, *, x: float = 0.02, y: float = 0.98, ha: str = "left",
          colour: str = "ink", gid: Optional[str] = None, frame: Optional[str] = None) -> Any:
    """A text in a corner of the axes, on a paper background (a frame of ``frame``'s colour for a badge)."""
    tok = th.tokens
    bbox: dict[str, Any] = {"boxstyle": "round,pad=0.22", "facecolor": tok["paper"],
                            "edgecolor": tok[frame] if frame else "none", "alpha": 0.85 if not frame else 1.0}
    if frame:
        bbox["linewidth"] = th.lines["fine"] + 0.2
    return ax.text(x, y, text, transform=ax.transAxes, va="top", ha=ha, fontsize=th.sizes["small"],
                   color=tok[colour], bbox=bbox, zorder=6, gid=gid)


#: the line styles that tell apart curves of one colour (a colour is a claim about what a curve is, not an index)
_STYLES = ("solid", "dashed", "dotted")


def _plain(text: str) -> str:
    """A drawn text on one line, its runs of spaces single."""
    return " ".join(str(text).split())


def _is_symbol(word: str) -> bool:
    """Whether a description's first word is a symbol (x, n̄, ω_i, g²(0), ⟨n⟩, dB), whose case means something, rather
    than a word to raise at the start of a sentence."""
    import unicodedata
    w = word.strip(",;:.")
    if not w:
        return False
    if len(w) == 1:
        return w.lower() != "a"                      # x, p, n, t; not the article
    if any(c in w for c in "_^()[]{}⟨⟩|$/=′'·") or any(c.isdigit() for c in w):
        return True
    if any(unicodedata.category(c) in ("No", "Mn", "Lm") for c in w):     # ², ̄ (n̄), ᵢ
        return True
    if any("\u0370" <= c <= "\u03ff" for c in w):                      # Greek: ω, σ, τ
        return True
    return any(c.isupper() for c in w[1:])           # mixed case: dB, SNR, HHG


def _recorded(out: Any, name: str, lead: str, made: bool) -> Any:
    """``out`` (an axes, or a sequence of axes), its figure given a record: the plot's kind and name and a description
    of what it draws, read from the axes as drawn: each one's title, its quantities against each other, its legend's
    entries and its notes (a badge, a negativity). Only a figure the plot opened (``made``) gets one; a caller's figure
    keeps its own."""
    if not made:
        return out
    axes = list(np.ravel(np.asarray(out, dtype=object))) if isinstance(out, (list, tuple, np.ndarray)) else [out]

    def sentence(s: str) -> str:                     # a sentence: its first letter raised, one full stop
        s = s.strip().rstrip(".")
        if not s:
            return ""
        # a sentence that opens with a symbol keeps it as drawn
        return (s if _is_symbol(s.split(" ", 1)[0]) else s[:1].upper() + s[1:]) + "."

    parts = []
    for a in axes:
        bits = []
        xl, yl = _plain(a.get_xlabel()), _plain(a.get_ylabel())
        if xl or yl:
            bits.append(f"{yl or 'the value'} against {xl or 'the index'}")
        leg = a.get_legend()
        if leg is not None and leg.get_texts():
            bits.append("legend: " + ", ".join(_plain(t.get_text()) for t in leg.get_texts()))
        notes = [_plain(t.get_text()) for t in a.texts if t.get_visible() and t.get_text().strip()]
        if notes:
            bits.append("; ".join(notes))
        # a title of several lines keeps them apart
        title = "; ".join(_plain(line) for line in str(a.get_title()).splitlines() if line.strip())
        if bits or title:
            parts.append(sentence((f"{title}: " if title else "") + "; ".join(bits)))
    record = {"kind": "plot", "name": name, "object": None, "params": {}, "badge": None,
              "description": " ".join([sentence(lead)] + [p_ for p_ in parts if p_])}
    setattr(axes[0].figure, "viz_record", record)
    return out


# ---------------------------------------------------------------------------
# Phase space
# ---------------------------------------------------------------------------

def _wigner_array(state: Any, x: np.ndarray, p: np.ndarray, indexing: str) -> np.ndarray:
    """A precomputed Wigner function oriented to rows = p (``indexing="xy"``: rows = p; ``"ij"``: rows = x)."""
    if indexing not in ("xy", "ij"):
        raise ValueError(f"indexing is 'xy' (rows = p) or 'ij' (rows = x), not {indexing!r}")
    W = np.asarray(state, float) if indexing == "xy" else np.asarray(state, float).T
    if W.shape != (p.size, x.size):
        raise ValueError(f"the Wigner array has shape {np.shape(state)}; on these grids it needs "
                         f"{(p.size, x.size) if indexing == 'xy' else (x.size, p.size)} (indexing={indexing!r})")
    return W


def _wigner_source(state: Any, mode: int) -> Any:
    """The Wigner function of a state as the mechanism view ``phase_space`` computes it (``fn(x, p)`` with rows = p,
    the call, the centre and width when known): a ``qutip.Qobj`` through ``qutip.wigner``, any state that view draws
    through its own source (each library class oriented to rows = p)."""
    from .mechanisms.a00_fundamentals import _phase_space_source, _Source
    if type(state).__module__.startswith("qutip"):
        import qutip as qt
        return _Source(lambda x, p: np.asarray(qt.wigner(state, x, p), float), "qutip.wigner", "a QuTiP state")
    from .adapters import NotDrawable
    from .mechanisms.registry import get_view
    from .mechanisms.resolve import resolve
    try:
        ctx = resolve(get_view("phase_space"), state, {"mode": int(mode)})
        return _phase_space_source(ctx)
    except (NotDrawable, KeyError, TypeError) as exc:
        raise TypeError(f"unsupported state type: {type(state).__name__} ({exc})") from None


def plot_wigner(
    state: Union["GaussianState", "CoherentSuperposition", np.ndarray],
    x: Optional[np.ndarray] = None,
    p: Optional[np.ndarray] = None,
    ax: Optional["Axes"] = None,
    title: Optional[str] = None,
    show_negativity: bool = True,
    cmap: Optional[str] = None,
    *,
    mode: int = 0,
    indexing: Literal["xy", "ij"] = "xy",
    theme: Optional[str] = None,
) -> "Axes":
    """Wigner function in the diverging colour map about zero (negativity, the non-classicality witness, in blue).

    Accepts every state the mechanism view ``phase_space`` draws: ``states.GaussianState``,
    ``qed.CoherentSuperposition``, the non-Gaussian states of :mod:`ultrafastq.nongaussian` (``SumOfGaussians``,
    ``PolyGaussianState``, ``EdgeworthState``, ``MultimodeLCoG``), ``qhhg.HarmonicState``,
    ``gaussian_multimode.MultimodeGaussianState`` and ``GaussianMixture``, ``phasespace.GaussianState``, a hybrid
    state's field, a driver (its Gaussian state); ``mode`` picks the mode of a multimode state. The library's ``wigner``
    methods differ in layout (rows = p in ``states`` and ``qed``, rows = x in ``nongaussian`` and ``qhhg``): each is
    drawn with rows = p. A precomputed 2-D array takes ``indexing="xy"`` (rows = p, the default) or ``"ij"`` (rows = x)
    on ``x`` and ``p`` (by default 241 points from -6 to 6); a ``qutip.Qobj`` is converted by ``qutip.wigner``. Without
    ``x`` a state is drawn on a grid around it, as the view ``phase_space`` draws it (±6σ around a Gaussian state's
    mean, otherwise where |W| exceeds 1 % of its peak). The integrated negativity is annotated when ``show_negativity``;
    ``cmap`` (a matplotlib name) replaces the visual language's diverging map."""
    _require_mpl()
    from .mechanisms.panels import wigner_panel
    if isinstance(state, np.ndarray) and state.ndim == 2:
        if x is None:
            x = np.linspace(-6.0, 6.0, 241)
        x = np.asarray(x, float)
        p = np.array(x, copy=True) if p is None else np.asarray(p, float)
        W, source = _wigner_array(state, x, p, indexing), "the caller's array"
    else:
        src = _wigner_source(state, mode)
        if x is None:
            from .mechanisms.a00_fundamentals import _grid
            gx, gp, _, _ = _grid(src, 241)
            x, p = gx, (gp if p is None else p)
        x = np.asarray(x, float)
        p = np.array(x, copy=True) if p is None else np.asarray(p, float)
        W, source = np.asarray(src.fn(x, p), float), src.source
    panel = wigner_panel("wigner", x, p, W, source, title=None)
    th = _theme(theme)
    made = ax is None
    ax = _draw(panel, ax, (5.2, 4.4), th.name, title=title)
    if cmap is not None:
        img = ax.collections[0]
        img.set_cmap(cmap)
    if show_negativity:
        from ..states.core import wigner_negativity
        neg = wigner_negativity(W, x, p)
        _note(ax, f"negativity = {max(neg, 0):.3f}", th, gid="negativity")
    return _recorded(ax, "wigner", "A Wigner function W(x, p), on the diverging map about zero", made)


# ---------------------------------------------------------------------------
# Photon statistics and driver ensembles
# ---------------------------------------------------------------------------

def _photon_distribution(obj: Any, nbar: Optional[float], n_max: int) -> tuple[np.ndarray, str]:
    """A photon-number distribution from an array, a driver (``nbar`` photons), a ``PolyGaussianState`` or a
    ``qhhg.HarmonicState`` (its first mode), and the call that gave it."""
    if isinstance(obj, (list, tuple, np.ndarray)):
        return np.asarray(obj, float), "the caller's distribution"
    name = type(obj).__name__
    if hasattr(obj, "photon_distribution") and name == "HarmonicState":
        out = obj.photon_distribution(0, n_max)                 # (P(n), the weight above n_max)
        return np.asarray(out[0] if isinstance(out, tuple) else out, float), "qhhg.HarmonicState.photon_distribution"
    if hasattr(obj, "photon_distribution") and name == "PolyGaussianState":
        return np.asarray(obj.photon_distribution(n_max), float), "nongaussian.PolyGaussianState.photon_distribution"
    if hasattr(obj, "photon_distribution"):
        if nbar is None:
            raise TypeError(f"a {name} gives its photon-number distribution at a mean photon number: pass nbar=")
        return np.asarray(obj.photon_distribution(float(nbar), n_max), float), f"drivers.{name}.photon_distribution"
    raise TypeError(f"plot_photon_statistics takes arrays, drivers, PolyGaussianState and HarmonicState, not {name}")


def plot_photon_statistics(
    pns: Union[np.ndarray, dict, Any],
    ax: Optional["Axes"] = None,
    log: bool = True,
    n_max_show: Optional[int] = None,
    annotate: bool = True,
    *,
    nbar: Optional[float] = None,
    n_max: int = 60,
    theme: Optional[str] = None,
) -> "Axes":
    """Photon-number distributions with g²/Mandel-Q annotations.

    Parameters
    ----------
    pns : array, object, or {label: array or object}
        One distribution or several to overlay: arrays, drivers (their distribution at ``nbar`` photons, up to
        ``n_max``), a ``nongaussian.PolyGaussianState``, a ``qhhg.HarmonicState`` (its first mode).
    log : bool
        Log-scale the probability axis (heavy BSV tails need it).
    annotate : bool
        Append ``g² =``, ``Q =`` to each legend label.
    """
    _require_mpl()
    from ..states.core import g2_from_pn, mandel_q
    from .mechanisms.panels import lab
    from .scene import Axis, Plot, Series
    if not isinstance(pns, dict):
        pns = {"P(n)": pns}
    series = []
    count: dict[str, int] = {}
    for label, obj in pns.items():
        pn, source = _photon_distribution(obj, nbar, n_max)
        cut = n_max_show or len(pn)
        text = str(label)
        if annotate:
            text += f"  (g²={g2_from_pn(pn):.2f}, Q={mandel_q(pn):.2f})"
        y = pn[:cut]
        if log:
            y = np.where(y > 0, y, np.nan)
        # a colour is a claim: a driver's distribution in the driver's colour, any other in the quantum one, told
        # apart by line style; a step per photon number
        role = "driver" if type(obj).__name__.endswith("Driver") else "quantum"
        k = count.get(role, 0)
        count[role] = k + 1
        xs, ys_ = _steps(np.arange(cut, dtype=float), y)
        series.append(Series("line", {"x": xs, "y": ys_}, role, source, label=lab(text, source, anchor="pn"),
                             style=_STYLES[k % 3], weight="thin" if k < 3 else "fine"))
    ys = np.concatenate([np.asarray(s.data["y"], float) for s in series])
    pos = ys[np.isfinite(ys) & (ys > 0)]
    ylim = (max(1e-12, float(pos.min()) * 0.5), float(pos.max()) * 2.0) if (log and pos.size) else None
    panel = Plot("pn", tuple(series), Axis("photon number n"),
                 Axis("P(n)", scale="log" if log else "linear", limits=ylim), title=None)
    return _recorded(_draw(panel, ax, (6.4, 4.0), theme), "photon_statistics",
                     "Photon-number distributions P(n)", ax is None)


def _steps(n: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A discrete distribution as an outline of steps, one flat step of width 1 centred on each n."""
    x = np.repeat(np.asarray(n, float), 2) + np.tile([-0.5, 0.5], len(n))
    return x, np.repeat(np.asarray(y, float), 2)


def _intensity_kind(obj: Any) -> tuple[str, int, str]:
    """The intensity law of a driver: its kind, its number of modes and its name (a twin-beam arm is thermal
    light)."""
    name = type(obj).__name__
    n = int(getattr(obj, "n_modes", 1) or 1)
    if name == "CoherentDriver":
        return "coherent", 1, getattr(obj, "name", "coherent") or "coherent"
    if name == "ThermalDriver":
        return "thermal", n, getattr(obj, "name", "thermal") or "thermal"
    if name == "BSVDriver":
        kind = "thermal" if getattr(obj, "statistics", "degenerate") == "twin_beam" else "bsv"
        return kind, n, getattr(obj, "name", "bsv") or "bsv"
    raise TypeError(f"plot_intensity_distribution takes (kind, n_modes, label) tuples and the coherent, thermal and "
                    f"BSV drivers, not {name}")


def plot_intensity_distribution(
    kinds: Sequence[Any],
    mean_intensity: float = 1.0,
    ax: Optional["Axes"] = None,
    i_max: float = 8.0,
    *,
    theme: Optional[str] = None,
) -> "Axes":
    """Driver intensity ensembles P(I) for a list of (kind, n_modes, label), or of drivers (``CoherentDriver``,
    ``ThermalDriver``, ``BSVDriver``: their kind and mode number).

    The heavy BSV tail vs thermal vs coherent — the picture behind every quantum-driver cutoff extension in the
    library; each law in the driver's colour, told apart by its line style.
    """
    _require_mpl()
    from dataclasses import replace

    from ..states.core import intensity_distribution
    from .mechanisms.panels import intensity_law_panel, lab
    from .scene import Axis, Mark
    curves, marks = [], []
    for i, k in enumerate(kinds):
        kind, n_modes, label = k if isinstance(k, tuple) else _intensity_kind(k)
        if kind == "coherent":                    # a delta at ⟨I⟩, not a narrow stand-in whose height is arbitrary
            marks.append(Mark("vline", (1.0,), lab(f"{label}: δ(I/⟨I⟩ − 1)", "closed form: a coherent law",
                                                    anchor="law"), role="driver", style=_STYLES[i % 3]))
            continue
        I, P = intensity_distribution(kind, mean_intensity, n_modes=n_modes, n_points=2500,
                                      i_max_factor=max(i_max, 12))
        y = np.where(P * mean_intensity > 0, P * mean_intensity, np.nan)
        curves.append((I / mean_intensity, y, "states.intensity_distribution", str(label), "driver",
                       _STYLES[i % 3]))
    panel = intensity_law_panel("law", curves, title=None, xlabel="I / ⟨I⟩", ylabel="P(I) · ⟨I⟩", log=True,
                                xmax=i_max, marks=marks)
    # the top from what a reader can see: twice the largest value from I = 0.01 ⟨I⟩ on; the divergence leaves the axis,
    # as the coherent law's δ does
    panel = replace(panel, y=Axis("P(I) · ⟨I⟩", scale="log", limits=(1e-6, _top(panel.series, i_max, x_min=0.01))))
    return _recorded(_draw(panel, ax, (6.2, 4.0), theme), "intensity_distribution",
                     "Intensity distributions of the drivers, P(I / ⟨I⟩)", ax is None)


def _top(series: Sequence[Any], x_max: Optional[float] = None, x_min: Optional[float] = None) -> float:
    """Twice the largest value drawn (from ``x_min`` to ``x_max``)."""
    vals = []
    for s_ in series:
        x, y = np.asarray(s_.data["x"], float), np.asarray(s_.data["y"], float)
        keep = np.isfinite(y) & ((x <= x_max) if x_max is not None else True) \
            & ((x >= x_min) if x_min is not None else True)
        vals.append(y[keep])
    ys = np.concatenate(vals) if vals else np.zeros(0)
    return float(ys.max()) * 2.0 if ys.size else 1.0


# ---------------------------------------------------------------------------
# Spectra and experiments
# ---------------------------------------------------------------------------

def _spectrum_pair(obj: Any) -> tuple[np.ndarray, np.ndarray, str]:
    """(harmonics, spectrum, source) of a (h, s) tuple, a ``results.Spectrum`` or a ``run_experiment`` dict."""
    if isinstance(obj, tuple) and len(obj) == 2:
        return np.asarray(obj[0], float), np.asarray(obj[1], float), "the caller's spectrum"
    if isinstance(obj, dict) and "harmonics" in obj and "spectrum" in obj:
        return np.asarray(obj["harmonics"], float), np.asarray(obj["spectrum"], float), "experiment.run_experiment"
    if type(obj).__name__ == "Spectrum" and hasattr(obj, "harmonics"):
        return np.asarray(obj.harmonics, float), np.asarray(obj.spectrum, float), "results.Spectrum"
    raise TypeError(f"plot_spectra takes (harmonics, spectrum) pairs, results.Spectrum and run_experiment dicts, "
                    f"not {type(obj).__name__}")


def plot_spectra(
    spectra: dict,
    ax: Optional["Axes"] = None,
    normalize: Union[bool, Literal["each", "joint"]] = True,
    cutoffs: Optional[dict] = None,
    xlim: Optional[tuple] = None,
    floor: float = 1e-12,
    *,
    reference: Optional[str] = None,
    theme: Optional[str] = None,
) -> "Axes":
    """Overlay harmonic spectra: {label: (harmonics, spectrum)}, or {label: a results.Spectrum or a run_experiment
    dict}, each in the harmonic colour told apart by line style; ``reference`` names the one that is a reference (a
    mean-field spectrum), drawn quiet and dashed.

    ``normalize``: True or ``"each"`` divides each spectrum by its own peak (the default);
    ``"joint"`` divides every spectrum by the largest peak, so that their ratios show; False draws them as given.
    Optional ``cutoffs = {label: order}`` draws vertical markers in the driver's colour (as ``plot_experiment``
    marks a run's cutoffs), each in its spectrum's line style, labelled as the caller's values.
    """
    _require_mpl()
    from .mechanisms.panels import lab, spectrum_panel
    from .scene import Mark
    if reference is not None and reference not in spectra:
        raise ValueError(f"reference {reference!r} is not one of the spectra ({', '.join(map(str, spectra))})")
    pairs = {label: _spectrum_pair(v) for label, v in spectra.items()}
    mode = "each" if normalize is True else ("none" if normalize is False else str(normalize))
    if mode not in ("each", "joint", "none"):
        raise ValueError(f"normalize is True, False, 'each' or 'joint', not {normalize!r}")
    joint = max((float(np.max(s)) for _, s, _ in pairs.values() if s.size), default=1.0) or 1.0
    curves, marks = [], []
    k = 0
    for label, (h, s, src) in pairs.items():
        scale = (float(np.max(s)) or 1.0) if mode == "each" else (joint if mode == "joint" else 1.0)
        if label == reference:
            role, style = "quiet", "dashed"
        else:
            # with a reference drawn, the others leave its dash to it
            cycle = ("solid", "dotted") if reference is not None else _STYLES
            role, style = "harmonic", cycle[k % len(cycle)]
            k += 1
        curves.append((h, np.maximum(s / scale, floor), src, str(label), role, style, "thin"))
        if cutoffs and label in cutoffs:
            c = float(cutoffs[label])
            marks.append(Mark("vline", (c,), lab(f"{label}: H{c:.1f}", "plot_spectra.cutoffs", anchor="spectra",
                                                 provenance="set", value=c), role="driver", style=style))
    ylabel = {"each": "intensity (norm.)", "joint": "intensity (joint normalization)", "none": "intensity"}[mode]
    panel = spectrum_panel("spectra", curves, title=None, ylabel=ylabel, marks=marks,
                           xlim=(float(xlim[0]), float(xlim[1])) if xlim else None)
    return _recorded(_draw(panel, ax, (7.2, 4.4), theme), "spectra", "Harmonic spectra", ax is None)


def plot_experiment(result: Any, ax: Optional["Axes"] = None,
                    xlim: Optional[tuple] = None, *, normalize: Literal["joint", "each"] = "joint",
                    theme: Optional[str] = None) -> "Axes":
    """One-call view of a :func:`ultrafastq.experiment.run_experiment` dict or its typed ``results.Spectrum``.

    The ensemble and the mean-field (classical) spectrum, normalized jointly so that their ratio shows, the knees that
    end a plateau (an ensemble's is left out where its fall-off runs to the end of the range or its knee lies past its
    own −25 dB end, and the title says so), the driver and medium names in the title and the run's validity badge — the
    spectra panel of the result view ``experiment``.
    """
    _require_mpl()
    from dataclasses import replace

    from .mechanism_render import STATUS_TOKEN, badge_reason, badge_text
    from .result_views.schemas import _knee_reading, spectrum
    from .result_views.validity import badge_of
    parts = spectrum(result, normalize=normalize, floor=1e-12, xlim=xlim)
    panel = replace(parts.panels[0], title=None, span=1)
    from .result_views.common import get as field
    # the title quotes the knees the panel marks, by the view's own rules
    kr = _knee_reading(result)
    knee, knee_c = kr["knee"], kr["cknee"]

    def order(name: str) -> Optional[float]:
        v = field(result, name)
        return float(v) if v is not None and np.isfinite(float(v)) else None
    end, end_c = order("cutoff"), order("classical_cutoff")
    h_last = float(np.max(np.asarray(field(result, "harmonics"), float)))
    if kr["single"]:
        cut = (f"knee H{knee:.0f}" if knee is not None else f"−25 dB end H{end:.0f}" if end is not None
               else "no cutoff recorded")
    elif knee is not None and knee_c is not None:
        cut = f"knee H{knee_c:.0f} → H{knee:.0f}"
    elif knee_c is not None and kr["open_end"]:
        cut = f"coherent knee H{knee_c:.0f}; the ensemble's fall-off runs past H{h_last:.0f}"
    elif knee_c is not None and kr["knee_past"]:
        cut = f"coherent knee H{knee_c:.0f}; the ensemble's spectrum has no plateau"
    elif end is not None and end_c is not None:
        cut = f"−25 dB end H{end_c:.0f} → H{end:.0f}"
    else:
        cut = "no cutoff recorded"
    # the caveat the result view prints: a stratified ensemble's knee and end rest on its strongest node
    weights = field(result, "weights")
    n_nodes = int(np.size(weights)) if weights is not None else 1
    caveat = ""
    if 1 < n_nodes < 32:
        what = "its spectrum near that end rests" if kr["open_end"] else "the ensemble's knee rests"
        caveat = f"\n{what} on its strongest of {n_nodes} nodes, not converged"
        nodes = field(result, "amplitude_nodes")
        if nodes is None:
            nodes = field(result, "nodes")
        inputs = field(result, "inputs") or {}
        e0 = inputs.get("mean_E0_au") if isinstance(inputs, dict) else None
        if nodes is not None and e0:
            w_ = np.asarray(weights, float).ravel()
            x_ = np.abs(np.asarray(nodes)).ravel().astype(float) ** 2 / float(e0) ** 2
            caveat += f"; the nodes' mean intensity {float(np.sum(w_ * x_) / np.sum(w_)):.3g} ⟨I⟩"
    from .mechanisms.panels import driver_name
    title = f"{driver_name(field(result, 'driver', '?'))} × {field(result, 'medium', '?')}  |  {cut}{caveat}"
    th = _theme(theme)
    made = ax is None
    ax = _draw(replace(panel, legend=False), ax, (7.2, 4.4), th.name, title=title)
    v = badge_of(result)
    # with the check that sets it, as the result view's validity line gives it, on a line of its own under the badge,
    # clear of the marks' labels along the top
    why = badge_reason(v)
    badge = _note(ax, badge_text(v) + (f"\n{why[2:]}" if why else ""), th, x=0.99, ha="right",
                  colour=STATUS_TOKEN[v.status], gid="badge",
                  frame=STATUS_TOKEN[v.status])
    if panel.legend and any(s_.label is not None for s_ in panel.series):
        # the legend placed after the badge, which it must keep clear of
        from .mechanism_render import _place_legend, _renderer
        from .style import style
        r = _renderer(ax.figure)
        fixed = [t.get_window_extent(r) for t in ax.texts if t.get_visible() and t.get_text().strip()]
        with style(th.name):
            _place_legend(ax, th, fixed + [badge.get_window_extent(r)])
    return _recorded(ax, "experiment",
                     "The harmonic spectra of a run of run_experiment, with its validity badge", made)


# ---------------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------------

def plot_trajectories(result: dict, ax: Optional["Axes"] = None,
                      up: Optional[float] = None, *, theme: Optional[str] = None) -> "Axes":
    """Return-energy map from :func:`classical_trajectories` (in U_p with ``up``, with the classical 3.17 U_p), or
    excursion panels from :func:`photon_statistics_force` (auto-detected)."""
    _require_mpl()
    from dataclasses import replace

    from .mechanisms.panels import return_map_panel
    if "return_energy" in result:
        e = np.asarray(result["return_energy"], float)
        y = e / up if up else e
        panel = return_map_panel("returns", result["phase"], y, "semiclassical.classical_trajectories",
                                 cutoff=(3.17, "closed form: the classical cutoff 3.17 Up") if up else None,
                                 cutoff_text="3.17 Up (closed form)", title=None, xlabel="ionization phase (rad)",
                                 ylabel="return energy" + (" (Up)" if up else " (a.u.)"))
        return _recorded(_draw(panel, ax, (6.4, 4.2), theme), "trajectories",
                         "Classical trajectories of the three-step model", ax is None)
    from .result_views.functions import force_panels
    panel = force_panels(result).panels[0]
    return _recorded(_draw(replace(panel, title=None), ax, (6.4, 4.2), theme, title=panel.title), "trajectories",
                     "Classical trajectories of the three-step model", ax is None)


# ---------------------------------------------------------------------------
# Measurement: tomography, homodyne, Schmidt
# ---------------------------------------------------------------------------

def plot_density_matrix(rho: np.ndarray, energies: np.ndarray,
                        ax: Optional["Axes"] = None,
                        annotate_purity: bool = True, *, theme: Optional[str] = None) -> "Axes":
    """|ρ(ε, ε′)| of a photoelectron density matrix (KRAKEN view) in the sequential map, its purity as the title."""
    _require_mpl()
    from .mechanisms.panels import density_matrix_panel
    panel = density_matrix_panel("rho", energies, rho, "the caller's density matrix", title=None)
    title = None
    if annotate_purity:
        from ..measure.tomography import purity
        title = f"purity = {purity(rho, energies):.3f}"
    return _recorded(_draw(panel, ax, (5.4, 4.6), theme, title=title), "density_matrix",
                     "A photoelectron density matrix |ρ(E, E′)|", ax is None)


def plot_kraken_traces(S: np.ndarray, energies: np.ndarray,
                       delays: np.ndarray,
                       ax: Optional["Axes"] = None, *, theme: Optional[str] = None) -> "Axes":
    """KRAKEN sideband signal S(ε, τ) as a delay–energy map in the sequential map."""
    _require_mpl()
    from .mechanisms.panels import kraken_panel
    panel = kraken_panel("kraken", delays, energies, S, "measure.kraken_signal", title=None)
    return _recorded(_draw(panel, ax, (6.4, 4.2), theme), "kraken_traces", "KRAKEN traces S(E, τ)", ax is None)


def _homodyne_state(state: Any) -> Any:
    """A state ``measure.schemes.homodyne_distribution`` takes: a ``phasespace.GaussianState`` (vacuum variance ¼) as
    the ``states.GaussianState`` of the same covariance (vacuum variance ½)."""
    if type(state).__module__.startswith("ultrafastq.phasespace") and hasattr(state, "cov_real"):
        from ..states.core import GaussianState
        if int(getattr(state, "n_modes", 1)) != 1:
            raise TypeError("plot_homodyne_tomogram draws a single-mode state")
        mean = state.mean_real() if callable(state.mean_real) else state.mean_real
        return GaussianState(np.sqrt(2.0) * np.asarray(mean, float).reshape(2),
                             2.0 * np.asarray(state.cov_real("W"), float).reshape(2, 2))
    return state


def plot_homodyne_tomogram(
    state: Union["GaussianState", "CoherentSuperposition", Any],
    phases: Optional[np.ndarray] = None,
    x_grid: Optional[np.ndarray] = None,
    ax: Optional["Axes"] = None,
    *,
    theme: Optional[str] = None,
) -> "Axes":
    """Full homodyne tomogram P(x_θ) vs LO phase θ (2-D map, sequential).

    The raw data of quadrature tomography: squeezing shows as a phase-dependent breathing of the marginal width; cat
    fringes as oscillatory structure at the interference phase. Takes ``states.GaussianState``,
    ``qed.CoherentSuperposition`` and ``phasespace.GaussianState`` (through its covariance).
    """
    _require_mpl()
    from ..measure.schemes import homodyne_distribution
    from .mechanisms.panels import tomogram_panel
    if phases is None:
        phases = np.linspace(0, np.pi, 61)
    if x_grid is None:
        x_grid = np.linspace(-7, 7, 301)
    st = _homodyne_state(state)
    M = np.zeros((len(x_grid), len(phases)))
    for j, th_ in enumerate(phases):
        _, P = homodyne_distribution(st, theta=float(th_), x_grid=x_grid)
        M[:, j] = P
    panel = tomogram_panel("tomogram", phases, x_grid, M, "measure.schemes.homodyne_distribution", title=None)
    return _recorded(_draw(panel, ax, (6.4, 4.2), theme), "homodyne_tomogram",
                     "A homodyne tomogram P(x_θ)", ax is None)


def _schmidt(decomposition: Any) -> tuple[np.ndarray, Optional[float], str]:
    if isinstance(decomposition, dict):
        return np.asarray(decomposition["weights"], float), decomposition.get("schmidt_number"), "the dict's weights"
    name = type(decomposition).__name__
    if name == "SchmidtResult":
        return np.asarray(decomposition.weights, float), float(decomposition.K), "modes.SchmidtResult"
    if hasattr(decomposition, "schmidt_weights"):
        w = np.asarray(decomposition.schmidt_weights() if callable(decomposition.schmidt_weights)
                       else decomposition.schmidt_weights, float)
        return w, float(1.0 / np.sum(w ** 2)) if w.size else None, f"hybrid.{name}.schmidt_weights"
    raise TypeError(f"plot_schmidt_weights takes dicts with weights, modes.SchmidtResult and "
                    f"hybrid.LowRankHybridState, not {name}")


def plot_schmidt_weights(decomposition: Any,
                         ax: Optional["Axes"] = None,
                         n_show: int = 12, *, theme: Optional[str] = None) -> "Axes":
    """Schmidt weights (from measure or SFPG analyses, a ``modes.SchmidtResult``, a ``hybrid.LowRankHybridState``)
    with K annotated."""
    _require_mpl()
    from dataclasses import replace

    from .mechanisms.panels import schmidt_panel
    from .scene import Axis
    w, K, source = _schmidt(decomposition)
    panel = schmidt_panel("weights", w[:n_show], source, title=None)
    panel = replace(panel, x=Axis("Schmidt mode index"), y=Axis("weight λ"))
    title = f"Schmidt number K = {K:.2f}" if K is not None else None
    return _recorded(_draw(panel, ax, (5.4, 3.8), theme, title=title), "schmidt_weights", "Schmidt weights λ_k",
                     ax is None)


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------

def plot_buildup(result: dict, axes: Any = None, *, theme: Optional[str] = None) -> Any:
    """Three-panel view of :func:`harmonic_buildup`: ⟨n⟩, g², squeezing dB.

    Given ``axes``, it draws into them and lays out their own figure; without them it opens one figure of three panels."""
    _require_mpl()
    from .result_views.functions import buildup_result
    from .style import style
    panels = buildup_result(result).panels             # g² on a log axis against 3 + 1/⟨n⟩ (the result view's panels)
    th = _theme(theme)
    made = axes is None
    with style(th.name):
        if axes is None:
            fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
        for a, panel in zip(axes, panels):
            _draw(panel, a, (3.8, 3.4), th.name)
        axes[0].figure.tight_layout()
    return _recorded(axes, "buildup", "The buildup of the harmonic field: ⟨n⟩, g² and the squeezing in dB", made)


def _sideband_probabilities(P: Any, state: Any) -> tuple[np.ndarray, str]:
    if type(P).__name__ == "QPinemInteraction":
        if state is None:
            raise TypeError("a QPinemInteraction gives its sideband probabilities for a photon state: pass state=")
        return np.asarray(P.sideband_probabilities(state), float), "dynamics.QPinemInteraction.sideband_probabilities"
    a = np.asarray(P)
    if np.iscomplexobj(a):
        return np.abs(a) ** 2, "|c_k|² of the caller's amplitudes"
    return a.astype(float), "the caller's probabilities"


def plot_sideband_comb(P: Any, ax: Optional["Axes"] = None,
                       log: bool = True, *, state: Any = None, theme: Optional[str] = None) -> "Axes":
    """PINEM electron energy comb P(k) around the zero-loss peak: probabilities, complex amplitudes c_k (drawn as
    |c_k|², ``dynamics.pinem_amplitudes``) or a ``dynamics.QPinemInteraction`` with the photon ``state=``. The log
    axis tops out at twice the largest probability."""
    _require_mpl()
    from dataclasses import replace

    from .mechanisms.panels import ladder_panel
    from .scene import Axis
    probs, source = _sideband_probabilities(P, state)
    n = len(probs)
    k = np.arange(n, dtype=float) - n // 2
    panel = ladder_panel("comb", k, probs, source, title=None, xlabel="electron sideband k (ħω gained)",
                         ylabel="P(k)")
    step = max(1, int(np.ceil(n / 12)))                 # an integer index takes integer ticks
    panel = replace(panel, x=replace(panel.x, ticks=tuple((float(v), str(int(v))) for v in k if int(v) % step == 0)))
    if log:
        pos = probs[probs > 0]
        lo = max(float(pos.min()) * 0.5, 1e-12) if pos.size else 1e-12
        panel = replace(panel, y=Axis("P(k)", scale="log", limits=(lo, 2.0 * float(probs.max()))))
    return _recorded(_draw(panel, ax, (6.0, 3.8), theme), "sideband_comb", "PINEM sideband probabilities", ax is None)


# ---------------------------------------------------------------------------
# SFPG and RABBITT
# ---------------------------------------------------------------------------

def plot_jsa(jsa: Any, omega_s: np.ndarray, omega_i: np.ndarray,
             ax: Optional["Axes"] = None, *, ridge: bool = True, theme: Optional[str] = None) -> "Axes":
    """Joint spectral intensity |JSA|² (rows = ω_i, the order ``theory.sfpg_jsa`` returns; a callable ``jsa(ω_s, ω_i)``
    is evaluated on the grids) with the ridge ω_s + ω_i = ⟨ω_s + ω_i⟩, the |JSA|²-weighted mean from
    ``theory.sfpg.sfpg_energy_ridge``, dashed outside the JSA's support (so that the core stays readable), and the mean
    ± its spread printed."""
    _require_mpl()
    from dataclasses import replace

    from .mechanisms.panels import jsa_panel, mark, ridge_lines
    ws, wi = np.asarray(omega_s, float), np.asarray(omega_i, float)
    J = np.asarray(jsa(ws, wi) if callable(jsa) else jsa)
    if J.shape != (wi.size, ws.size):
        raise ValueError(f"the JSA has shape {J.shape}; on these grids it needs (len(omega_i), len(omega_s)) = "
                         f"{(wi.size, ws.size)} (rows = ω_i)")
    panel = jsa_panel("jsa", ws, wi, np.abs(J) ** 2, "theory.sfpg_jsa", title=None, colorbar="|JSA|²")
    if ridge:
        from ..theory.sfpg import sfpg_energy_ridge
        r = sfpg_energy_ridge(J, ws, wi)
        mean = float(r.get("sum_mean", r.get("mean")))
        std = float(r.get("sum_std", r.get("std", 0.0)))
        src = "theory.sfpg.sfpg_energy_ridge"
        I2 = np.abs(J) ** 2
        fine = np.linspace(float(ws.min()), float(ws.max()), 4 * ws.size)
        lines = ridge_lines(fine, mean - fine, src, ws, wi, I2, 0.01)
        sx, sy = float(np.ptp(ws)), float(np.ptp(wi))
        text = mark("text", (float(ws.min()) + 0.04 * sx, float(wi.max()) - 0.07 * sy),
                    f"⟨ω_s + ω_i⟩ = {mean:.4g} ± {std:.2g} (|JSA|²-weighted)", src, anchor="jsa")
        from .scene import Axis
        panel = replace(panel, series=panel.series + tuple(lines), marks=panel.marks + (text,),
                        x=Axis("ω_s", limits=(float(ws.min()), float(ws.max()))),
                        y=Axis("ω_i", limits=(float(wi.min()), float(wi.max()))))
    return _recorded(_draw(panel, ax, (5.4, 4.6), theme), "jsa",
                     "The joint spectral intensity |f(ω_s, ω_i)|² of a joint spectral amplitude", ax is None)


def plot_rabbitt(result: dict, delays: np.ndarray,
                 ax: Optional["Axes"] = None, *, theme: Optional[str] = None) -> "Axes":
    """RABBITT sideband trace with visibility annotation."""
    _require_mpl()
    from .mechanisms.panels import sideband_trace_panel
    panel = sideband_trace_panel("trace", delays, result["signal"], "expdesign.rabbitt_sidebands", title=None,
                                 xlabel="XUV–IR delay (a.u.)", ylabel="sideband yield", role="electron")
    title = f"visibility = {result['visibility']:.3f}  (coherent ref: {result['visibility_coherent']:.3f})"
    return _recorded(_draw(panel, ax, (6.6, 3.8), theme, title=title), "rabbitt",
                     "RABBITT sidebands against the delay", ax is None)
