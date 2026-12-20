# SPDX-License-Identifier: MIT
"""The visual language of the figures.

Colours carry roles. Each role has a colour in the light themes (``notebook``, ``paper``) and the ``dark`` theme, built
on the Okabe–Ito palette, and a second cue (:data:`STYLE_CUES`: a line style, a marker, a hatch, an icon or a word), so
that no meaning rests on colour alone. A :class:`Theme` also fixes the type scale, the line weights and the rcParams of
the figures made inside :func:`style`.

The palette is tested: every pair of the field and particle roles differs by ΔE76 ≥ 25 in CIELAB, and by ≥ 15 under
simulated protanopia, deuteranopia and tritanopia (Machado et al. 2009), in both the light and the dark tokens; ``ink``
on ``paper`` has a contrast ratio of at least 7:1 and ``quiet`` at least 4.5:1. ``docs/visual_language.md`` lists the
tokens and the cues; it is generated from this module (``tools/gen_visual_language.py``).

matplotlib is imported inside :func:`style` only, never at import.
"""

from __future__ import annotations

import contextvars
import math
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterator, Literal, Mapping, Optional, Union, cast, get_args

__all__ = ["Role", "ThemeName", "Theme", "Cue", "TOKENS", "STYLE_CUES", "ROLES", "THEMES", "FIELD_ROLES",
           "style", "tokens", "colour_of", "wavelength_colour", "active_theme", "get_theme", "COLOUR_MAPS",
           "colour_map", "colour_map_colours", "DIVERGING_ENDS"]

Role = Literal["driver", "field2", "harmonic", "electron", "quantum", "optic", "matter_line", "matter_fill",
               "ink", "quiet", "grid", "paper", "good", "warning", "critical"]
ThemeName = Literal["notebook", "paper", "dark"]

ROLES: tuple[str, ...] = get_args(Role)
THEMES: tuple[str, ...] = get_args(ThemeName)
#: the roles of fields and particles: the colours the colour-vision test keeps apart
FIELD_ROLES: tuple[str, ...] = ("driver", "field2", "harmonic", "electron", "quantum", "optic")
#: the roles of text and structure, which carry no meaning of their own and so have no second cue
NEUTRAL_ROLES: tuple[str, ...] = ("ink", "quiet", "grid", "paper")

_LIGHT: dict[str, str] = {
    "driver": "#D55E00", "field2": "#E69F00", "harmonic": "#CC79A7", "electron": "#0072B2", "quantum": "#009E73",
    "optic": "#56B4E9", "matter_line": "#7A7A7A", "matter_fill": "#E6E6E6",
    "ink": "#1A1A1A", "quiet": "#5F5F5F", "grid": "#D9D9D9", "paper": "#FFFFFF",
    "good": "#009E73", "warning": "#E69F00", "critical": "#D55E00",
}
# The dark tokens: the candidate values of :data:`CANDIDATE_DARK`, with the six field and particle roles moved in CIELAB
# lightness only (hue and chroma kept) by the smallest total change that passes the colour-vision test (the candidates
# put electron and optic 15 apart, and 10.5 under tritanopia). The badge colours follow their roles.
_DARK: dict[str, str] = {
    "driver": "#EE8B59", "field2": "#E9B043", "harmonic": "#E0A4C6", "electron": "#3790C7", "quantum": "#2DBD93",
    "optic": "#8AD3FB", "matter_line": "#B0B0B0", "matter_fill": "#3A3A3A",
    "ink": "#EDEDED", "quiet": "#A8A8A8", "grid": "#4A4A4A", "paper": "#1E1E1E",
    "good": "#2DBD93", "warning": "#E9B043", "critical": "#EE8B59",
}
#: the candidate dark tokens before the colour-vision adjustment, which the docs show beside the adjusted ones
CANDIDATE_DARK: Mapping[str, str] = MappingProxyType({
    "driver": "#F28E5C", "field2": "#F2B84B", "harmonic": "#E3A6C9", "electron": "#56A8E0", "quantum": "#3CC79D",
    "optic": "#7FC8EF"})


@dataclass(frozen=True)
class Cue:
    """The second cue of a role: what carries its meaning besides the colour.

    ``linestyle`` and ``width`` (a key of :attr:`Theme.lines`) say how a beam of the role is drawn; ``marker`` the
    marks along it (``"ticks"`` for perpendicular comb ticks, ``"ellipses"`` for small noise ellipses, ``"dots"``); a
    glyph body of the role uses ``hatch``; a badge shows ``icon`` and ``word``."""

    describe: str
    linestyle: Union[str, tuple[float, tuple[float, ...]]] = "-"
    width: str = "beam"
    marker: Optional[str] = None
    hatch: Optional[str] = None
    icon: Optional[str] = None
    word: Optional[str] = None


STYLE_CUES: Mapping[str, Cue] = MappingProxyType({
    "driver": Cue("thick solid beam", "-", "beam"),
    "field2": Cue("dash-dot beam", (0.0, (6.0, 2.0, 1.2, 2.0)), "beam"),
    "harmonic": Cue("thin beam with comb ticks", "-", "thin", marker="ticks"),
    "electron": Cue("dotted trajectory, filled dots", (0.0, (0.1, 2.2)), "beam", marker="dots"),
    "quantum": Cue("ellipses and hatching", "-", "thin", marker="ellipses", hatch="////"),
    "signal": Cue("thin dashed line", (0.0, (3.0, 2.0)), "arrow"),
    "optic": Cue("glass outline", "-", "outline"),
    "matter_line": Cue("grey body outline", "-", "outline"),
    "matter_fill": Cue("grey body", "-", "outline"),
    "good": Cue("an icon and a word", icon="✓", word="valid"),
    "warning": Cue("an icon and a word", icon="!", word="caution"),
    "critical": Cue("an icon and a word", icon="✕", word="outside validity"),
})


@dataclass(frozen=True)
class Theme:
    """A theme: the colour tokens, the default figure width, the inches per scene unit, the type scale (points), the
    line weights (points) and the rcParams that :func:`style` sets."""

    name: ThemeName
    tokens: Mapping[str, str]
    width_in: float
    unit_in: float
    sizes: Mapping[str, float]
    lines: Mapping[str, float]
    rc: Mapping[str, Any]

    @property
    def font(self) -> str:
        """The theme's font family (``DejaVu Sans``; the paper theme's ``DejaVu Serif``)."""
        return self.fonts[0]

    @property
    def fonts(self) -> tuple[str, ...]:
        """The theme's font families, in the order matplotlib takes a glyph from them (the paper theme's DejaVu Serif,
        then DejaVu Sans for the glyphs a serif lacks)."""
        fam = self.rc["font.family"]
        return tuple(str(f) for f in fam) if isinstance(fam, (list, tuple)) else (str(fam),)


_LINES: dict[str, float] = {"outline": 0.8, "beam": 2.4, "halo": 6.0, "arrow": 1.0, "leader": 0.6, "thin": 1.2,
                            "fine": 0.5}


def _rc(tok: Mapping[str, str], sizes: Mapping[str, float], lines: Mapping[str, float],
        serif: bool = False) -> dict[str, Any]:
    ink, quiet, grid, paper = tok["ink"], tok["quiet"], tok["grid"], tok["paper"]
    cycle = ", ".join(repr(tok[r]) for r in ("driver", "electron", "quantum", "harmonic", "field2", "optic"))
    # the paper theme sets its type as the manuscript's figures do: a serif, with Computer Modern mathematics; the
    # screen themes keep DejaVu Sans
    return {
        # DejaVu Serif lacks the badges' ✓ and ✕: matplotlib takes them from DejaVu Sans, glyph by glyph
        "font.family": ["DejaVu Serif", "DejaVu Sans"] if serif else ["DejaVu Sans"], "font.size": sizes["label"],
        "mathtext.fontset": "cm" if serif else "dejavusans",
        "axes.titlesize": sizes["title"], "axes.labelsize": sizes["small"], "xtick.labelsize": sizes["small"],
        "ytick.labelsize": sizes["small"], "legend.fontsize": sizes["small"], "figure.titlesize": sizes["title"],
        "svg.fonttype": "none", "svg.hashsalt": "ultrafastq", "figure.dpi": 100, "savefig.dpi": 100,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "axes.unicode_minus": True,
        "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": quiet, "xtick.color": quiet, "ytick.color": quiet,
        "grid.color": grid, "figure.facecolor": paper, "axes.facecolor": paper, "savefig.facecolor": paper,
        "savefig.edgecolor": paper, "legend.edgecolor": grid, "legend.facecolor": paper,
        "axes.linewidth": lines["fine"] + 0.1, "xtick.major.width": lines["fine"] + 0.1,
        "ytick.major.width": lines["fine"] + 0.1, "xtick.minor.width": lines["fine"],
        "ytick.minor.width": lines["fine"], "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.labelpad": 2.0, "lines.linewidth": lines["thin"], "patch.linewidth": lines["outline"],
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
        "axes.prop_cycle": f"cycler('color', [{cycle}])", "axes.spines.top": True, "axes.spines.right": True,
    }


def _theme(name: ThemeName, tok: Mapping[str, str], width_in: float, unit_in: float,
           sizes: Mapping[str, float], serif: bool = False) -> Theme:
    return Theme(name=name, tokens=MappingProxyType(dict(tok)), width_in=width_in, unit_in=unit_in,
                 sizes=MappingProxyType(dict(sizes)), lines=MappingProxyType(dict(_LINES)),
                 rc=MappingProxyType(_rc(tok, sizes, _LINES, serif)))


_SIZES_SCREEN = {"label": 8.0, "name": 9.0, "title": 10.5, "small": 7.0}
_SIZES_PAPER = {"label": 7.0, "name": 7.5, "title": 8.5, "small": 6.0}

TOKENS: Mapping[str, Theme] = MappingProxyType({
    "notebook": _theme("notebook", _LIGHT, 6.4, 0.9, _SIZES_SCREEN),
    "paper": _theme("paper", _LIGHT, 3.4, 0.55, _SIZES_PAPER, serif=True),
    "dark": _theme("dark", _DARK, 6.4, 0.9, _SIZES_SCREEN),
})

_ACTIVE: contextvars.ContextVar[Optional[Theme]] = contextvars.ContextVar("ultrafastq_viz_theme", default=None)
# rcParams that select or drive a backend: never reset by a theme, so that a theme cannot switch the user's backend
_BACKEND_KEYS = ("backend", "backend_fallback", "interactive", "toolbar", "timezone")
_FULL_RC: dict[str, dict[str, Any]] = {}


def get_theme(name: Optional[str] = None) -> Theme:
    """The theme ``name``, or the active one (the theme of the innermost :func:`style`), or ``notebook``."""
    if name is None:
        active = _ACTIVE.get()
        return active if active is not None else TOKENS["notebook"]
    try:
        return TOKENS[name]
    except KeyError:
        raise ValueError(f"unknown theme {name!r}; choose from {', '.join(THEMES)}") from None


def active_theme() -> Optional[Theme]:
    """The theme of the innermost :func:`style`, or ``None`` outside every one."""
    return _ACTIVE.get()


def _full_rc(th: Theme) -> dict[str, Any]:
    """matplotlib's defaults (without the backend keys) updated with the theme's rcParams: a figure looks the same
    whatever the notebook or the user set globally."""
    rc = _FULL_RC.get(th.name)
    if rc is None:
        import matplotlib as mpl
        rc = {k: v for k, v in mpl.rcParamsDefault.items()
              if k not in _BACKEND_KEYS and not k.startswith(("webagg.", "keymap."))}
        rc.update(th.rc)
        _FULL_RC[th.name] = rc
    return rc


@contextmanager
def style(theme: ThemeName = "notebook") -> Iterator[Theme]:
    """Apply a theme to the figures made inside the context: ``with viz.style("paper"): viz.draw(obj)``.

    The rcParams start from matplotlib's defaults (the backend keys excepted), so a notebook's global settings
    (``axes.grid``, a ``figure.dpi``) never reach a viz figure; on exit the rcParams and the active theme are restored,
    nested contexts and exceptions included."""
    th = get_theme(theme)
    import matplotlib as mpl
    token = _ACTIVE.set(th)
    try:
        with mpl.rc_context(cast(Any, _full_rc(th))):
            yield th
    finally:
        _ACTIVE.reset(token)


def tokens(theme: Optional[ThemeName] = None) -> Mapping[str, str]:
    """The colour tokens of ``theme`` (the active theme when ``None``): ``{role: "#RRGGBB"}``."""
    return get_theme(theme).tokens


_CARRIES_ROLE = {"driver": "driver", "field2": "field2", "harmonic": "harmonic", "electron": "electron",
                 "quantum": "quantum", "signal": "quiet"}


def colour_of(carries: str, theme: Optional[ThemeName] = None) -> str:
    """The colour of what a beam carries (``driver``, ``field2``, ``harmonic``, ``electron``, ``quantum``,
    ``signal``) or of a role: ``colour_of("driver")`` is the driver token of the theme."""
    tok = tokens(theme)
    role = _CARRIES_ROLE.get(carries, carries)
    if role not in tok:
        raise ValueError(f"unknown role {carries!r}; a beam carries one of {', '.join(_CARRIES_ROLE)}, "
                         f"and the roles are {', '.join(ROLES)}")
    return tok[role]


# ---------------------------------------------------------------------------------------------------------------------
# colour conversions (sRGB): also used by viz.testing
# ---------------------------------------------------------------------------------------------------------------------

_M_RGB_XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
_M_XYZ_RGB = ((3.2404542, -1.5371385, -0.4985314), (-0.9692660, 1.8760108, 0.0415560),
              (0.0556434, -0.2040259, 1.0572252))
_WHITE = (0.95047, 1.0, 1.08883)


def hex_to_rgb(hex_colour: str) -> tuple[float, float, float]:
    """``"#RRGGBB"`` to sRGB components in [0, 1]."""
    h = hex_colour.lstrip("#")
    if len(h) == 3:
        h = "".join(c + c for c in h)
    if len(h) != 6:
        raise ValueError(f"not a hex colour: {hex_colour!r}")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    """sRGB components in [0, 1] (clipped) to ``"#RRGGBB"``."""
    return "#" + "".join(f"{int(round(min(max(c, 0.0), 1.0) * 255)):02X}" for c in rgb)


def _to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _to_srgb(c: float) -> float:
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


def _mat(m: tuple[tuple[float, float, float], ...], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def srgb_to_linear(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return (_to_linear(rgb[0]), _to_linear(rgb[1]), _to_linear(rgb[2]))


def linear_to_srgb(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    return (_to_srgb(rgb[0]), _to_srgb(rgb[1]), _to_srgb(rgb[2]))


def relative_luminance(hex_colour: str) -> float:
    """The WCAG relative luminance of a colour."""
    return _mat(_M_RGB_XYZ, srgb_to_linear(hex_to_rgb(hex_colour)))[1]


def contrast_ratio(a: str, b: str) -> float:
    """The WCAG contrast ratio of two colours, from 1 to 21."""
    la, lb = sorted((relative_luminance(a), relative_luminance(b)))
    return (lb + 0.05) / (la + 0.05)


def _f(t: float) -> float:
    return math.copysign(abs(t) ** (1.0 / 3.0), t) if t > (6.0 / 29.0) ** 3 else t / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0


def _finv(f: float) -> float:
    return f ** 3 if f > 6.0 / 29.0 else 3.0 * (6.0 / 29.0) ** 2 * (f - 4.0 / 29.0)


def rgb_to_lab_tuple(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """sRGB in [0, 1] to CIELAB."""
    x, y, z = _mat(_M_RGB_XYZ, srgb_to_linear(rgb))
    fx, fy, fz = _f(x / _WHITE[0]), _f(y / _WHITE[1]), _f(z / _WHITE[2])
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def lab_to_linear(lab: tuple[float, float, float]) -> tuple[float, float, float]:
    """CIELAB to linear sRGB, unclipped (a component outside [0, 1] is out of gamut)."""
    fy = (lab[0] + 16.0) / 116.0
    fx, fz = fy + lab[1] / 500.0, fy - lab[2] / 200.0
    xyz = (_finv(fx) * _WHITE[0], _finv(fy) * _WHITE[1], _finv(fz) * _WHITE[2])
    return _mat(_M_XYZ_RGB, xyz)


def lch_of(hex_colour: str) -> tuple[float, float, float]:
    """A colour's CIELAB lightness L*, chroma C* and hue angle h (degrees)."""
    lab = rgb_to_lab_tuple(hex_to_rgb(hex_colour))
    return (lab[0], math.hypot(lab[1], lab[2]), math.degrees(math.atan2(lab[2], lab[1])) % 360.0)


def from_lch(lightness: float, chroma: float, hue: float) -> str:
    """The colour of CIELAB lightness, chroma and hue, its chroma reduced until it is inside the sRGB gamut, so that
    the hue is kept."""
    lo, hi = 0.0, max(chroma, 0.0)
    h = math.radians(hue)

    def inside(c: float) -> bool:
        rgb = lab_to_linear((lightness, c * math.cos(h), c * math.sin(h)))
        return all(-1e-12 <= v <= 1.0 + 1e-12 for v in rgb)

    if not inside(hi):
        for _ in range(40):                       # bisection on the chroma
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if inside(mid) else (lo, mid)
        hi = lo
    lin = lab_to_linear((lightness, hi * math.cos(h), hi * math.sin(h)))
    lin = (min(max(lin[0], 0.0), 1.0), min(max(lin[1], 0.0), 1.0), min(max(lin[2], 0.0), 1.0))
    return rgb_to_hex(linear_to_srgb(lin))


#: the wavelengths (nm) and CIELAB lightness of :func:`wavelength_colour`: light themes, then dark
WAVELENGTH_RANGE_NM = (400.0, 3200.0)
WAVELENGTH_LIGHTNESS = {"light": (65.0, 40.0), "dark": (85.0, 60.0)}


def wavelength_colour(nm: float, role: Role = "driver", theme: Optional[ThemeName] = None) -> str:
    """The colour of a field of the role at the wavelength ``nm``: the role's hue and chroma, with its CIELAB
    lightness set by the wavelength, linear in log λ from L* = 65 at 400 nm to L* = 40 at 3.2 µm (85 to 60 in the dark
    theme, where darker means less contrast). Wavelengths outside 400 nm to 3.2 µm take the end values.

    Use it only when two fields of the same role and different wavelengths share a figure, and write the wavelength
    as well: lightness alone does not name a wavelength."""
    th = get_theme(theme)
    if not nm > 0:
        raise ValueError(f"the wavelength must be positive, not {nm!r}")
    lo_nm, hi_nm = WAVELENGTH_RANGE_NM
    frac = (math.log(min(max(nm, lo_nm), hi_nm)) - math.log(lo_nm)) / (math.log(hi_nm) - math.log(lo_nm))
    l_short, l_long = WAVELENGTH_LIGHTNESS["dark" if th.name == "dark" else "light"]
    _, chroma, hue = lch_of(th.tokens[role])
    return from_lch(l_short + frac * (l_long - l_short), chroma, hue)


# ---------------------------------------------------------------------------------------------------------------------
# colour maps: sequential, diverging, cyclic
# ---------------------------------------------------------------------------------------------------------------------

#: the three colour maps of the computed panels: ``sequential`` (densities and probabilities: matplotlib's cividis,
#: monotone in lightness and readable under every colour-vision deficiency), ``diverging`` (signed quantities, a
#: Wigner function or ε₁: two Okabe–Ito tokens through the paper colour, drawn with a norm symmetric about zero, so
#: that zero is the paper) and ``cyclic`` (phases: matplotlib's twilight)
COLOUR_MAPS: tuple[str, ...] = ("sequential", "diverging", "cyclic")
#: the tokens at the ends of the diverging map: negative values, positive values
DIVERGING_ENDS: tuple[str, str] = ("electron", "driver")
_CMAP_CACHE: dict[tuple[str, str, int], Any] = {}


def _lab_of(hex_colour: str) -> tuple[float, float, float]:
    return rgb_to_lab_tuple(hex_to_rgb(hex_colour))


def _lab_hex(lab: tuple[float, float, float]) -> str:
    """The colour of a CIELAB triple, its chroma reduced into the sRGB gamut at the same hue and lightness."""
    return from_lch(lab[0], math.hypot(lab[1], lab[2]), math.degrees(math.atan2(lab[2], lab[1])) % 360.0)


def _diverging_colours(th: Theme, n: int) -> list[str]:
    """The diverging map of a theme: the two end tokens at their mean CIELAB lightness (hue and chroma kept), joined
    through the paper colour by straight lines in CIELAB, so that the lightness is symmetric about the middle."""
    neg, pos = (th.tokens[r] for r in DIVERGING_ENDS)
    ln, cn, hn = lch_of(neg)
    lp, cp, hp = lch_of(pos)
    lend = 0.5 * (ln + lp)
    a = _lab_of(from_lch(lend, cn, hn))
    b = _lab_of(from_lch(lend, cp, hp))
    m = _lab_of(th.tokens["paper"])
    out = []
    for i in range(n):
        t = i / (n - 1)
        if t <= 0.5:
            u = t / 0.5
            lab = tuple(a[k] + u * (m[k] - a[k]) for k in range(3))
        else:
            u = (t - 0.5) / 0.5
            lab = tuple(m[k] + u * (b[k] - m[k]) for k in range(3))
        out.append(_lab_hex((lab[0], lab[1], lab[2])))
    return out


def colour_map_colours(name: str, theme: Optional[ThemeName] = None, n: int = 256) -> list[str]:
    """``n`` colours of the colour map ``name`` (:data:`COLOUR_MAPS`) in a theme, from its low end to its high end."""
    th = get_theme(theme)
    if name == "diverging":
        return _diverging_colours(th, n)
    if name not in COLOUR_MAPS:
        raise ValueError(f"unknown colour map {name!r}; choose from {', '.join(COLOUR_MAPS)}")
    import matplotlib
    base = matplotlib.colormaps["cividis" if name == "sequential" else "twilight"]
    return [rgb_to_hex(tuple(float(c) for c in base(i / (n - 1))[:3])) for i in range(n)]  # type: ignore[arg-type]


def colour_map(name: str, theme: Optional[ThemeName] = None) -> Any:
    """The matplotlib colour map ``name`` (:data:`COLOUR_MAPS`) of a theme (imports matplotlib)."""
    th = get_theme(theme)
    key = (name, th.name, 256)
    cm = _CMAP_CACHE.get(key)
    if cm is None:
        from matplotlib.colors import ListedColormap
        cm = ListedColormap(colour_map_colours(name, th.name), name=f"viz_{th.name}_{name}")
        _CMAP_CACHE[key] = cm
    return cm
