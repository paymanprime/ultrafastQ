# SPDX-License-Identifier: MIT
"""Area 1, bright squeezed vacuum: Schmidt modes against gain, intensity laws, single shots, the Husimi function in a
Kerr medium and the instability tongue of a photonic time crystal."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scene import Axis, Plot, Series
from .panels import curve, driver_name, intensity_law_panel, lab, mark, schmidt_panel
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import check, deviation_check, verdict_check

_MOD = "ultrafastq.viz.mechanisms.a01_bsv"
_ROLES = ("quantum", "driver", "electron", "harmonic", "field2", "optic")


def _value(x: Any) -> Any:
    return x() if callable(x) else x


# ---------------------------------------------------------------------------------------------------------------------
# schmidt_modes
# ---------------------------------------------------------------------------------------------------------------------

def schmidt_modes(ctx: Context) -> Drawn:
    obj = ctx.obj
    k = int(ctx["n_modes"])
    if obj is not None and type(obj).__name__ == "SchmidtResult":
        w = np.asarray(obj.weights, float)
        K = float(obj.K)
        ctx.use("modes.SchmidtResult.weights")
        ctx.computed("K", K, "modes.SchmidtResult.K")
        p1 = schmidt_panel("weights", w[:max(k, 1) * 2], "modes.SchmidtResult.weights",
                           K=(K, "modes.SchmidtResult.K"), title="Schmidt weights")
        left = np.asarray(obj.left)
        grid = ctx["grid"]
        x = np.arange(left.shape[0], dtype=float) if grid is None else np.asarray(grid, float)
        if x.shape != (left.shape[0],):
            raise ValueError(f"schmidt_modes: grid has {x.size} points and the modes {left.shape[0]}")
        # equal weights (a degenerate group: k and ℓ − k of a space-time vortex) fix their modes only up to a
        # rotation among themselves, so a group is drawn as its joint profile (Σ|u_k|²)^½, which every such rotation
        # keeps
        groups: list[list[int]] = []
        for j in range(min(w.size, left.shape[1])):
            if w[j] <= 1e-10 * float(w[0]):                            # a mode of no weight is any vector of the null space
                break
            if groups and abs(w[j] - w[groups[-1][0]]) <= 1e-6 * float(w[0]):
                groups[-1].append(j)
            elif j < k:
                groups.append([j])
            else:
                break
        # a discrete carrier (OAM: one mode per integer ℓ) is drawn as bars, not as lines between its values
        discrete = str(getattr(obj, "carrier", "")) == "oam"
        profiles, degenerate = [], []
        for grp in groups:
            if len(grp) == 1:
                profiles.append((np.abs(left[:, grp[0]]), f"|u{grp[0]}|"))
            else:
                profiles.append((np.sqrt(np.sum(np.abs(left[:, grp]) ** 2, axis=1)),
                                 f"(Σ|u|²)^½ of u{grp[0]}–u{grp[-1]}"))
                degenerate.append(grp)
        held = [y > 1e-3 * float(y.max()) for y, _ in profiles]
        used = np.any(held, axis=0) if held else np.zeros(x.size, bool)
        shared = bool(np.any(np.sum(held, axis=0) > 1)) if held else False   # bars that would stand on each other
        width = 0.8 / max(len(groups), 1) if shared else 0.6
        curves = []
        for n, (y, label) in enumerate(profiles):
            if discrete:
                off = (n - (len(groups) - 1) / 2) * width if shared else 0.0
                curves.append(Series("bars", {"x": x + off, "y": y, "width": np.full(x.size, 0.9 * width)},
                                     _ROLES[n % 6], "modes.SchmidtResult.left",
                                     label=lab(label, "modes.SchmidtResult.left", anchor="modes")))
            else:
                curves.append(curve(x, y, "modes.SchmidtResult.left", role=_ROLES[n % 6], label=label,
                                    anchor="modes"))
        top = max((float(y.max()) for y, _ in profiles), default=1.0)
        drawn = [j for grp in groups for j in grp]
        kk = len(drawn)                                                # the drawn modes are orthonormal columns
        cols = left[:, drawn]
        ortho = float(np.max(np.abs(cols.conj().T @ cols - np.eye(kk)))) if kk else 0.0
        span = (float(x[used].min()) - 1.0, float(x[used].max()) + 1.0) if discrete and used.any() else None
        p2 = Plot("modes", tuple(curves), Axis(str(ctx["grid_label"]) if grid is not None else "grid point",
                                               limits=span), Axis("|u_k|", limits=(0.0, 1.45 * top)),
                  title="mode functions")                                   # headroom for the legend
        deg = "".join(f" Modes {grp[0]}–{grp[-1]} share the weight {w[grp[0]]:.4g}: a degenerate group, fixed only up "
                      f"to a rotation among themselves, drawn as its joint profile (Σ|u_k|²)^½." for grp in degenerate)
        return Drawn((p1, p2), "the decomposition as computed", f"The Schmidt weights of a decomposition (K = {K:.4g}) "
                     f"and its first {kk} mode functions on the first index.{deg}",
                     checks=(deviation_check("max |U†U − 1| of the drawn modes", ortho, 0.0, 1e-9,
                                             "modes.SchmidtResult.left"),),
                     title="a Schmidt decomposition")
    if obj is not None and type(obj).__name__ == "LowRankHybridState":
        s = np.asarray(obj.s, float)
        ctx.use("hybrid.LowRankHybridState.s")
        w = s ** 2 / float(np.sum(s ** 2))
        p1 = schmidt_panel("weights", w, "hybrid.LowRankHybridState.s", title="matter–field Schmidt weights")
        return Drawn((p1,), f"a low-rank state of rank {s.size} (discarded weight "
                     f"{float(obj.discarded_weight):.2g})", f"The {s.size} matter–field Schmidt weights of a low-rank "
                     f"hybrid state.", status="inside", title="Schmidt weights of a hybrid state", ncols=1)
    n = int(ctx["n_grid"])
    s_p = float(ctx["pump_sigma"])
    om = np.linspace(-float(ctx["omega_max"]), float(ctx["omega_max"]), n)
    F = ctx.call("bsv_source.double_gaussian_jsa", om, s_p, float(ctx["phasematch_sigma"]))
    g = float(ctx["gain"])
    r = ctx.call("bsv_source.gain_dependent_modes", F, g, n_z=int(ctx["n_z"]), stride=int(ctx["n_z"]))
    w_hi = np.asarray(r["schmidt_weights"], float)[-1][:2 * k]
    w_lo = np.asarray(r["schmidt_weights_lowgain"], float)[:2 * k]
    K_hi = float(np.asarray(r["mode_number"], float)[-1])
    K_lo = float(r["mode_number_lowgain"])
    ctx.computed("K (low gain)", K_lo, "bsv_source.gain_dependent_modes")
    ctx.computed(f"K (gain {g:g})", K_hi, "bsv_source.gain_dependent_modes")
    overlap = float(np.min(np.asarray(r["mode_shape_overlap"], float)[:3]))
    narrow = float(r["broadening"])
    ctx.computed(f"mode-shape overlap at gain {g:g} (k < 3)", overlap, "bsv_source.gain_dependent_modes", fmt=".4f")
    ctx.computed("spectral width σ(G)/σ(0⁺)", narrow, "bsv_source.gain_dependent_modes", fmt=".3g")
    series = []
    for i, (w, lbl, Kx) in enumerate(((w_lo, "low gain", K_lo), (w_hi, f"gain {g:g}", K_hi))):
        series.append(Series("bars", {"x": np.arange(w.size) + (i - 0.5) * 0.36, "y": w,
                                      "width": np.full(w.size, 0.34)}, ("quantum", "driver")[i],
                             "bsv_source.gain_dependent_modes",
                             label=lab(f"{lbl}: K = {Kx:.3g}", "bsv_source.gain_dependent_modes", anchor="weights")))
    p1 = Plot("weights", tuple(series), Axis("mode number k"), Axis("λ_k"), title="Schmidt weights")
    x = om / s_p                                                       # the detuning in units of the pump width
    low = ctx.call("modes.temporal_schmidt_modes", F(0.0), om, om, n_modes=3)
    left = np.asarray(low.left)
    fixed = overlap > 1.0 - 1e-6
    shapes = tuple(curve(x, np.abs(left[:, j]), "modes.temporal_schmidt_modes", role=_ROLES[j % 6], label=f"u{j}",
                         anchor="shapes") for j in range(3))
    p2 = Plot("shapes", shapes, Axis("detuning ω/σ_p", limits=(-3.0, 3.0)), Axis("|u_k(ω)|"),
              title="mode shapes at every gain" if fixed else "mode shapes at low gain")
    env = np.abs(np.asarray(F(0.0))) ** 2
    spec_lo = env.sum(axis=1)                                          # the marginal of |F|²: Σ λ_k |u_k|²
    spec_hi = np.einsum("k,wk->w", np.asarray(r["n_k"], float)[-1], np.abs(np.asarray(r["modes"])[-1]) ** 2)
    p3 = Plot("spectrum", (curve(x, spec_lo / float(spec_lo.max()), "bsv_source.double_gaussian_jsa", role="quiet",
                                 style="dashed", label="low gain", anchor="spectrum"),
                           curve(x, spec_hi / float(spec_hi.max()), "bsv_source.gain_dependent_modes", role="driver",
                                 label=f"gain {g:g}", anchor="spectrum")),
              Axis("detuning ω/σ_p", limits=(-3.0, 3.0)), Axis("⟨n(ω)⟩ / its peak", limits=(0.0, 1.45)),
              title="photon spectrum")                                # headroom for the legend
    # the gain defined
    desc = (f"Schmidt weights of a double-Gaussian source at low gain (K = {K_lo:.3g}) and at gain G = {g:g} "
            f"(K = {K_hi:.3g}; G is the leading mode's squeeze parameter r₀, and r_k = G√(λ_k/λ₀) at low gain): the "
            f"photons gather in the first modes (n_k = sinh² r_k), so the photon spectrum "
            f"narrows to {narrow:.2f} of its low-gain width. "
            + (f"The joint amplitude does not depend on z, so the mode shapes are the same at every gain (overlap "
               f"{overlap:.4f})." if fixed else f"The mode shapes change with gain (overlap {overlap:.4f})."))
    # the residual relative to the transfer's own scale, cosh² r₀ (an absolute residual grows with the gain:
    # 1e-8 at gain 10 is 1e-16 of |U|²)
    resid = float(np.max(np.atleast_1d(np.asarray(r["bogoliubov_residual"], float)))) / float(np.cosh(g) ** 2)
    # the photon spectrum is the spectral panel: spectrum=False leaves it out
    panels = (p1, p2) if ctx.was_given("spectrum") and not bool(ctx["spectrum"]) else (p1, p2, p3)
    return Drawn(panels, "gain-dependent Schmidt modes (frequency-domain Bogoliubov transfer, no transverse "
                 "structure, no loss); a z-independent joint amplitude keeps its mode shapes", desc,
                 checks=(deviation_check("Bogoliubov residual max|UU† − VV† − 1| / cosh² r₀", resid, 0.0, 1e-8,
                                         "bsv_source.gain_dependent_modes"),),
                 title="Schmidt modes against gain", ncols=len(panels))


register_mechanism(MechanismView(
    name="schmidt_modes", area=1, title="Schmidt weights and modes against gain",
    applies_to=("modes.SchmidtResult", "hybrid.LowRankHybridState"),
    computes_with=("bsv_source.double_gaussian_jsa", "bsv_source.gain_dependent_modes", "modes.temporal_schmidt_modes",
                   "modes.SchmidtResult.weights", "modes.SchmidtResult.K", "modes.SchmidtResult.left",
                   "hybrid.LowRankHybridState.s"),
    builder=f"{_MOD}:schmidt_modes",
    params=(ViewParam("gain", 3.0, bounds=(0.5, 4.0), symbol="G"),
            ViewParam("pump_sigma", 1.0, symbol="σ_p"), ViewParam("phasematch_sigma", 0.25, symbol="σ_pm"),
            ViewParam("n_modes", 6, symbol="modes"), ViewParam("n_grid", 65, symbol="grid"),
            ViewParam("omega_max", 4.0, symbol="ω_max"), ViewParam("n_z", 20, symbol="n_z"),
            ViewParam("spectrum", True, symbol="photon spectrum", doc="False: the weights and the mode shapes only"),
            ViewParam("grid", None, symbol="grid of the first index",
                      doc="a SchmidtResult's coordinates on its first index (its modes are drawn against grid points "
                          "without it)"),
            ViewParam("grid_label", "first index", symbol="its axis")),
    validity=("model:gain-dependent Schmidt modes from the frequency-domain Bogoliubov transfer",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_schmidt_modes_low_gain_K", notebooks=('0.4', '1.2', '1.3', '1.13', '9.7', '9.9'),
    slow_options={"n_grid=121": 0.34, "n_z=60": 0.25}, cold_ms=70.0))


# ---------------------------------------------------------------------------------------------------------------------
# intensity_law
# ---------------------------------------------------------------------------------------------------------------------

_DRIVER_KIND = {"BSVDriver": "bsv", "ThermalDriver": "thermal", "CoherentDriver": "coherent",
                "HeavyTailBSVDriver": "bsv"}
_LAW_MODEL = {"bsv": "the bright-limit intensity law of bright squeezed vacuum (a gamma law of shape M/2; the "
                     "photon-number g² adds 1/n̄)",
              "thermal": "the intensity law of thermal light (exponential)",
              "coherent": "coherent light: one intensity"}


def _heavy_tail_law(ctx: Context, obj: Any) -> Drawn:
    """The power law of a heavy-tail driver: P(I) ∝ I^−β over its dynamic range, in units of the median intensity (the
    mean of β ≤ 2 diverges), on logarithmic axes."""
    E, P = ctx.method(obj, "amplitude_distribution")(1.0, int(ctx["n_points"]))
    E, P = np.asarray(E, float), np.asarray(P, float)
    x, PI = E ** 2, P / (2.0 * E)                                         # the density in I = E², median 1
    src = "drivers.HeavyTailDriver.amplitude_distribution"
    beta = float(getattr(obj, "exponent", float("nan")))
    finite = bool(getattr(obj, "moments_finite", True))
    ctx.computed("β", beta, src, text=f"β = {beta:g}: ⟨I⟩ and ⟨I²⟩ {'finite' if finite else 'diverge'}")
    name = getattr(obj, "name", type(obj).__name__)
    p = Plot("law", (curve(x, PI, src, role="quantum", label=name, anchor="law"),),
             Axis("I / median I", scale="log"), Axis("P(I)", scale="log"),
             marks=(mark("vline", (1.0,), "median", src, anchor="law", role="driver"),),
             title="P(I) in units of the median")
    model = (f"a power-law intensity law P(I) ∝ I^−{beta:g} over a dynamic range of {float(obj.dynamic_range):g}, "
             f"normalized to its median" + ("; its mean and variance diverge, so an ensemble over intensity nodes is "
                                            "refused" if not finite else ""))
    desc = (f"The intensity law of the {name} driver in units of its median intensity, on logarithmic axes: a power "
            f"law of exponent −{beta:g}" + (", whose mean and variance diverge." if not finite else "."))
    return Drawn((p,), model, desc, status="inside", title=f"intensity law of the {name} driver", ncols=1)


def _mtext(m: Any) -> str:
    """A mode number as a legend prints it: an integer as it is, an effective one to three digits."""
    x = float(m)
    return str(int(x)) if x.is_integer() else f"{x:.3g}"


def _tail(kind: str, m: float, t: float) -> float:
    """P(I > t⟨I⟩) of a law in closed form: the upper tail of a gamma law of shape M/2 (M-mode BSV; thermal light is
    the shape 1), and coherent light's step at ⟨I⟩."""
    from scipy.special import gammaincc
    if kind == "coherent":
        return 1.0 if t < 1.0 else 0.0
    shape = 1.0 if kind == "thermal" else 0.5 * float(m)
    return float(gammaincc(shape, shape * float(t)))


def _threshold(ctx: Context, laws: list[tuple[str, str, float, Any, Any]], marks: list[Any]) -> tuple[tuple[Any, ...],
                                                                                                         str]:
    """A threshold intensity (``threshold``, in units of the mean: a damage or breakdown threshold):
    marked, with the probability of each law drawn above it in closed form, and the check that the drawn law holds
    that probability (its integral above the threshold on the drawn grid, with the closed-form tail beyond the grid)."""
    if ctx["threshold"] is None or not laws:
        return (), ""
    th = float(ctx["threshold"])
    marks.append(mark("vline", (th,), f"threshold {_mtext(th)}⟨I⟩", "the view's threshold (set)", anchor="law",
                      role="ink", style="dotted"))
    texts = []
    for label, kind, m, _, _ in laws:
        v = _tail(kind, m, th)
        src = ("closed form: e^(−I_th/⟨I⟩)" if kind == "thermal" else "closed form: a step at ⟨I⟩"
               if kind == "coherent" else "closed form: the gamma tail Γ(M/2, M I_th/2⟨I⟩)/Γ(M/2)")
        ctx.computed(f"P(I > {_mtext(th)}⟨I⟩), {label}", v, src, fmt=".3g")
        texts.append(f"{label} {v:.3g}")
    checks: tuple[Any, ...] = ()
    label, kind, m, x, P = laws[0]
    x, P = np.asarray(x, float), np.asarray(P, float)
    if kind != "coherent" and x[0] < th < x[-1]:
        keep = x > th
        xs = np.concatenate([[th], x[keep]])
        ps = np.concatenate([[float(np.interp(th, x, P))], P[keep]])
        drawn = float(np.sum(0.5 * (ps[1:] + ps[:-1]) * np.diff(xs))) + _tail(kind, m, float(x[-1]))
        checks = (deviation_check("|∫ P(I) dI above the threshold, drawn − closed form|", drawn, _tail(kind, m, th),
                                  2e-3, "states.intensity_distribution"),)
    return checks, f" The dotted line is the threshold at {_mtext(th)}⟨I⟩; the probability above it: " \
        + ", ".join(texts) + "."


def _chaotic_law(ctx: Context, obj: Any) -> Drawn:
    """M-mode chaotic light (``xray_qo.ChaoticSource``, a SASE pulse of M longitudinal modes): the gamma law of shape M
    of its pulse energy in units of the mean, for the source's M and the mode numbers ``modes`` given beside it."""
    m_obj = float(obj.n_modes)
    given = [float(m) for m in ctx["modes"]] if ctx.was_given("modes") else [1.0]
    modes = sorted(set(given) | {m_obj})
    x = np.linspace(0.0, float(ctx["i_max"]), int(ctx["n_points"]))
    src = "xray_qo.ChaoticSource.intensity_distribution"
    curves, worst = [], 0.0
    others = iter(_ROLES[1:])
    for m in modes:
        P = np.asarray(ctx.method(ctx.call("xray_qo.ChaoticSource", m, 1.0), "intensity_distribution")(x), float)
        mean = float(np.trapezoid(x * P, x))
        spread = float(np.sqrt(np.trapezoid((x - mean) ** 2 * P, x)))
        worst = max(worst, abs(spread - 1.0 / np.sqrt(m)))
        own = m == m_obj
        curves.append((x, P, src, f"M = {_mtext(m)}" + (" (the source)" if own else "") + f": spread {spread:.3f}",
                       "quantum" if own else next(others), "solid" if own else "dashed"))
    ctx.computed("M", m_obj, "xray_qo.ChaoticSource.n_modes", text=f"the source's M = {_mtext(m_obj)}")
    marks = [mark("vline", (1.0,), "⟨I⟩ (coherent light)", "closed form: coherent light, a δ at ⟨I⟩", anchor="law",
                  role="quiet")]
    p = intensity_law_panel("law", curves, title="P(I) in units of the mean", marks=marks, xmax=float(ctx["x_max"]),
                            log=bool(ctx["log"]))
    if not ctx["log"]:                          # the tallest law whole, unless a height is given
        inside = x <= float(ctx["x_max"])
        top = float(ctx["y_max"]) if ctx.was_given("y_max") else \
            1.12 * max(float(np.max(np.asarray(c[1], float)[inside])) for c in curves)
        p = Plot(p.id, p.series, p.x, Axis(p.y.label, limits=(0.0, top)), marks=p.marks, title=p.title)
    checks = (deviation_check("max |relative spread − 1/√M|", worst, 0.0, 1e-3, src),)
    desc = (f"The pulse-energy law of M-mode chaotic light (a SASE pulse of M longitudinal modes) in units of its mean, "
            f"the gamma law of shape M, for M = {', '.join(_mtext(m) for m in modes)} (the source's M = "
            f"{_mtext(m_obj)} solid); its relative spread is 1/√M, and coherent light is the line at ⟨I⟩.")
    return Drawn((p,), "M independent, equally weighted chaotic modes: the gamma law of shape M of the pulse energy",
                 desc, checks=checks, title="intensity law of M-mode chaotic light", ncols=1)


def intensity_law(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is not None and type(obj).__name__ == "HeavyTailDriver":
        return _heavy_tail_law(ctx, obj)
    if obj is not None and type(obj).__name__ == "ChaoticSource":
        return _chaotic_law(ctx, obj)
    curves = []
    # coherent light's δ at ⟨I⟩: a reference, quiet
    mean_marks = [mark("vline", (1.0,), "⟨I⟩ (coherent light)", "closed form: coherent light, a δ at ⟨I⟩",
                       anchor="law", role="quiet")]
    what = "M-mode bright squeezed vacuum"
    against = ""                             # the reference law drawn dashed beside a driver's own, if one is
    laws: list[tuple[str, str, float, Any, Any]] = []         # (label, kind, M, x, P) of the laws drawn (not references)
    if obj is not None:
        kind = _DRIVER_KIND.get(type(obj).__name__, "bsv")
        # an effective mode number is a real number
        m = float(getattr(obj, "n_modes", 1) or 1)
        x, P = ctx.call("states.intensity_distribution", kind, 1.0, m, n_points=int(ctx["n_points"]),
                        i_max_factor=float(ctx["i_max"]))
        name = driver_name(getattr(obj, "name", type(obj).__name__))
        curves.append((x, P, "states.intensity_distribution",
                       f"{name}" + (f", M = {_mtext(m)}" if kind == "bsv" else ""), "quantum", "solid"))
        laws.append((curves[-1][3], kind, m, x, P))
        for mm, st in ((1.0, "dashed"),):
            if kind == "bsv" and m == mm:
                continue
            x1, P1 = ctx.call("states.intensity_distribution", "bsv", 1.0, mm, n_points=int(ctx["n_points"]),
                              i_max_factor=float(ctx["i_max"]))
            curves.append((x1, P1, "states.intensity_distribution", f"BSV, M = {_mtext(mm)}", "quiet", st))
            against = ", against one-mode bright squeezed vacuum (dashed)"
        what = f"the {name} driver"
        model = _LAW_MODEL[kind]
    elif ctx.was_given("driver_kind"):
        kind = str(ctx["driver_kind"])
        m = float(ctx["n_modes"]) if kind == "bsv" else 1.0
        x, P = ctx.call("states.intensity_distribution", kind, 1.0, m, n_points=int(ctx["n_points"]),
                        i_max_factor=float(ctx["i_max"]))
        curves.append((x, P, "states.intensity_distribution",
                       f"{driver_name(kind)}" + (f", M = {_mtext(m)}" if kind == "bsv" else ""), "quantum", "solid"))
        laws.append((curves[-1][3], kind, m, x, P))
        if not (kind == "bsv" and m == 1.0):
            x1, P1 = ctx.call("states.intensity_distribution", "bsv", 1.0, 1, n_points=int(ctx["n_points"]),
                              i_max_factor=float(ctx["i_max"]))
            curves.append((x1, P1, "states.intensity_distribution", "BSV, M = 1", "quiet", "dashed"))
            against = ", against one-mode bright squeezed vacuum (dashed)"
        # the scenario's driver when drawn for one; else the kind and M given
        shown_kind = "BSV" if kind == "bsv" else kind
        what = (f"the scenario's {shown_kind} driver" if ctx.from_scenario else f"a {shown_kind} driver") + \
            (f", M = {_mtext(m)}" if kind == "bsv" else "")
        model = _LAW_MODEL.get(kind, _LAW_MODEL["bsv"])
    else:
        # BSV of each mode number, and thermal light beside them with thermal=True
        thermal = bool(ctx["thermal"])
        if thermal:
            x, P = ctx.call("states.intensity_distribution", "thermal", 1.0, 1, n_points=int(ctx["n_points"]),
                            i_max_factor=float(ctx["i_max"]))
            curves.append((x, P, "states.intensity_distribution", "thermal", _ROLES[0], "solid"))
            laws.append(("thermal", "thermal", 1.0, x, P))
        for i, m in enumerate(ctx["modes"], start=1 if thermal else 0):
            x, P = ctx.call("states.intensity_distribution", "bsv", 1.0, float(m), n_points=int(ctx["n_points"]),
                            i_max_factor=float(ctx["i_max"]))
            curves.append((x, P, "states.intensity_distribution", f"BSV, M = {_mtext(m)}" if thermal
                           else f"M = {_mtext(m)}",
                           _ROLES[i % 6], "solid"))
            laws.append((curves[-1][3], "bsv", float(m), x, P))
        kind = "bsv" if len(ctx["modes"]) else "thermal"
        model = ("the bright-limit intensity laws of M-mode degenerate BSV (gamma laws of shape M/2; the photon-number "
                 "g² is 1 + 2/M + 1/n̄)" + ("; thermal light's exponential law, exact" if thermal else "")) \
            if kind == "bsv" else _LAW_MODEL["thermal"]
        what = ("M-mode bright squeezed vacuum" + (" and thermal light" if thermal else "")) if kind == "bsv" \
            else "thermal light"
    threshold_checks, threshold_text = _threshold(ctx, laws, mean_marks)
    # the axis reaches a threshold beyond its end
    x_max = float(ctx["x_max"])
    if ctx["threshold"] is not None and float(ctx["threshold"]) >= 0.95 * x_max:
        x_max = 1.25 * float(ctx["threshold"])
        ctx.computed("drawn to I/⟨I⟩ (past the threshold)", x_max, "the view's threshold (set)", fmt=".3g")
    p = intensity_law_panel("law", curves, title="P(I) in units of the mean", marks=mean_marks,
                            xmax=x_max, log=bool(ctx["log"]))
    if not ctx["log"]:
        p = Plot(p.id, p.series, p.x, Axis(p.y.label, limits=(0.0, float(ctx["y_max"]))), marks=p.marks, title=p.title)
    elif ctx["y_min"] is not None:              # a logarithmic axis from y_min (to y_max when given)
        top = float(ctx["y_max"]) if ctx.was_given("y_max") else \
            2.0 * max(float(np.nanmax(np.asarray(c[1], float)[np.asarray(c[0], float) <= x_max]))
                      for c in curves)
        p = Plot(p.id, p.series, p.x, Axis(p.y.label, scale="log", limits=(float(ctx["y_min"]), top)), marks=p.marks,
                 title=p.title)
    desc = f"The intensity law of {what}{',' if 'M = ' in what else ''} in units of its mean{against}; coherent " \
           f"light is the line at ⟨I⟩." + \
           (" The gamma laws are the bright limit: the photon-number law of BSV keeps a vacuum term (g² = "
            "1 + 2/M + 1/n̄)." if kind == "bsv" else "")
    checks = (verdict_check("law", "bright limit", "states.intensity_distribution"),) if kind == "bsv" else \
        (verdict_check("law", "exact", "states.intensity_distribution"),) if kind == "thermal" else ()
    checks = checks + threshold_checks
    return Drawn((p,), model, desc + threshold_text, checks=checks, status=None if checks else "inside",
                 title=f"intensity law of {what}", ncols=1)


register_mechanism(MechanismView(
    name="intensity_law", area=1, title="the intensity law of a driver",
    applies_to=("drivers.CoherentDriver", "drivers.ThermalDriver", "drivers.BSVDriver", "drivers.HeavyTailDriver",
                "xray_qo.ChaoticSource", "scenario:driver/*"),
    computes_with=("states.intensity_distribution", "drivers.HeavyTailDriver.amplitude_distribution",
                   "xray_qo.ChaoticSource", "xray_qo.ChaoticSource.intensity_distribution"),
    builder=f"{_MOD}:intensity_law",
    params=(ViewParam("modes", (1, 2, 4, 10), symbol="M (the curves)"),     # beside a scenario's own M
            ViewParam("driver_kind", "bsv", choices=("bsv", "thermal", "coherent"), symbol="driver",
                      sources=("scenario:driver.kind",)),
            ViewParam("n_modes", 1.0, symbol="M", sources=("scenario:driver.params.n_modes",)),
            ViewParam("n_points", 600, symbol="points"), ViewParam("i_max", 12.0, symbol="I_max/⟨I⟩"),
            ViewParam("x_max", 4.0, symbol="drawn to I/⟨I⟩"), ViewParam("y_max", 1.6, symbol="drawn to P"),
            ViewParam("log", False), ViewParam("y_min", None, symbol="drawn from P",
                                               doc="on a logarithmic axis (log=True): its lower end"),
            ViewParam("thermal", False, symbol="thermal light",
                      doc="True: thermal light's exponential law drawn with the BSV laws of `modes`"),
            ViewParam("threshold", None, symbol="I_th/⟨I⟩",
                      doc="a threshold intensity in units of the mean (a damage or breakdown threshold): marked, "
                          "with the probability of each law above it")),
    validity=("model:bright-limit intensity law of BSV; exact for thermal and coherent light, for a heavy-tail "
              "driver's power law as the driver defines it, and for M-mode chaotic light's gamma law",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_intensity_law_second_moment", notebooks=('0.2', '0.8', '1.1', '1.4', '1.6', '1.7', '2.1', '3.5', '3.13', '4.7', '6.3', '6.7', '6.10', '6.12', '8.9'), cold_ms=0.6))


# ---------------------------------------------------------------------------------------------------------------------
# single_shots
# ---------------------------------------------------------------------------------------------------------------------

def single_shots(ctx: Context) -> Drawn:
    n = int(ctx["n_shots"])
    rng = np.random.default_rng(int(ctx["seed"]))
    obj = ctx.obj
    given = obj is not None and type(obj).__name__ == "BSVDriver"
    law = str(getattr(obj, "statistics", "degenerate")) if given else str(ctx["statistics"])
    what = "degenerate (single-beam)" if law == "degenerate" else "twin-beam (one arm)"
    pre = ctx.call("bsv_source.kern2026_preset", law)
    shots = [ctx.call("bsv_source.single_shot_pulse", np.asarray(pre["n_k"], float), float(pre["t_char_fs"]), rng=rng,
                      statistics=law) for _ in range(n)]
    durs = np.array([float(s["duration_fs"]) for s in shots])
    rest = (f"shots 1–{n - 1}: {durs[1:].min():.1f}–{durs[1:].max():.1f} fs" if n > 2 else
            f"shot 1: {durs[1]:.1f} fs") if n > 1 else None
    series = []
    for i, s in enumerate(shots):                 # the first shot stands out; the others share one entry
        series.append(curve(s["t_fs"], np.asarray(s["intensity"], float) / max(float(np.max(s["intensity"])), 1e-300),
                            "bsv_source.single_shot_pulse", role="quantum" if i else "driver", weight="fine",
                            label=(f"shot 0: {durs[0]:.1f} fs" if i == 0 else (rest if i == 1 else None)),
                            anchor="shots"))
    ctx.computed("m_eff (preset)", float(pre["m_eff"]), "bsv_source.kern2026_preset")
    # the shots' durations, 2.355 σ_t, named in the title so that the legend stays short enough for the empty
    # flanks
    half = 3.0 * float(durs.max())
    p1 = Plot("shots", tuple(series), Axis("t (fs)", limits=(-half, half)), Axis("I(t) / its peak"),
              title=f"{n} shots of {law.replace('_', '-')} BSV (kern2026 preset), durations 2.355 σ_t", span=2)
    drv = obj if given else ctx.call("drivers.BSVDriver", n_modes=float(ctx["n_modes"]), statistics=law)
    # a given driver's own modes (not the view's M, which is then not read, nor printed)
    m = float(drv.n_modes) if getattr(drv, "n_modes", None) is not None else float(ctx["n_modes"])
    w_own = getattr(drv, "schmidt_weights", None)
    pn = float(1.0 / np.sum(np.asarray(w_own, float) ** 2)) if w_own is not None else m
    omega = float(ctx["omega"])
    # the waveforms' window: the driver's dominant mode (its sin² envelope) lasts the shots' mean duration, 2.355 σ_t
    if ctx.was_given("t_total"):
        t_total = float(ctx["t_total"])
    else:
        tt = np.linspace(0.0, 1.0, 4001)
        u0 = np.abs(np.asarray(ctx.call("drivers.ensemble_sampling.temporal_modes", 1.0, 1)(tt), float)[0]) ** 2
        mu = float(np.sum(tt * u0) / np.sum(u0))
        c = float(np.sqrt(np.sum((tt - mu) ** 2 * u0) / np.sum(u0)))        # σ_t / T of the dominant mode
        t_total = float(np.mean(durs)) / (2.0 * np.sqrt(2.0 * np.log(2.0)) * c) / 0.02418884
        ctx.computed("window T", t_total * 0.02418884, "drivers.ensemble_sampling.temporal_modes", unit="fs",
                     fmt=".0f", text=f"window T = {t_total * 0.02418884:.0f} fs (the dominant mode lasts the shots' "
                                     f"mean {float(np.mean(durs)):.1f} fs)")
    fns = ctx.method(drv, "sample_waveforms")(n, float(ctx["mean_E0"]), omega, t_total, rng=rng)
    # 20 samples per carrier period at least, so that the carrier is drawn
    n_t = int(max(1200, 20.0 * t_total * omega / (2.0 * np.pi)))
    t = np.linspace(0.0, t_total, n_t)
    wav = tuple(curve(t * 0.02418884, np.asarray(f(t), float), "drivers.BSVDriver.sample_waveforms", role="quantum",
                      weight="fine", anchor="waveforms", n=max(600, n_t)) for f in fns)
    modes = (f"its {len(np.asarray(w_own))} weighted modes, participation number {pn:.3g}" if w_own is not None else
             f"M = {m:g} equal modes")
    p2 = Plot("waveforms", wav, Axis("t (fs)"), Axis("E(t) (a.u.)"),
              title=f"{n} waveforms of the BSV driver ({modes}; the library's stand-in temporal modes)", span=2)
    desc = (f"{n} single shots of {what} bright squeezed vacuum from the kern2026 preset (m_eff = "
            f"{float(pre['m_eff']):.3g}; durations {durs.min():.1f} to {durs.max():.1f} fs, each 2√(2 ln 2) times the "
            f"shot's rms width σ_t, not the width of its main peak), and {n} sampled waveforms of the BSV driver "
            f"({modes}) with the same amplitude law: the energy law of its weights on the library's polynomial "
            f"stand-in modes under one envelope, not Kern et al.'s temporal modes.")
    return Drawn((p1, p2), f"stochastic shots of a Gaussian source: {'real' if law == 'degenerate' else 'complex'} "
                 f"Schmidt amplitudes sampled per shot ({what} BSV); the preset's source is fitted to Kern et al.'s "
                 f"mean and spread of the durations, not checked against them", desc,
                 title="single shots of bright squeezed vacuum", ncols=2)


register_mechanism(MechanismView(
    name="single_shots", area=1, title="single-shot pulses of bright squeezed vacuum",
    applies_to=("drivers.BSVDriver",),
    computes_with=("bsv_source.kern2026_preset", "bsv_source.single_shot_pulse", "drivers.BSVDriver",
                   "drivers.BSVDriver.sample_waveforms", "drivers.Driver.sample_waveforms",
                   "drivers.ensemble_sampling.temporal_modes"),
    builder=f"{_MOD}:single_shots",
    params=(ViewParam("n_shots", 8, symbol="shots"), ViewParam("seed", 7),
            ViewParam("statistics", "degenerate", choices=("degenerate", "twin_beam"), symbol="amplitudes"),
            ViewParam("n_modes", 4, bounds=(1, 8), symbol="M"),
            ViewParam("mean_E0", 0.05, unit="a.u.", symbol="E0"), ViewParam("omega", 0.057, unit="a.u.", symbol="ω"),
            ViewParam("t_total", 600.0, unit="a.u.", symbol="T")),
    validity=("model:stochastic shots of a Gaussian source",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_single_shots_effective_mode_number", notebooks=('1.5',), cold_ms=21.0))


# ---------------------------------------------------------------------------------------------------------------------
# kerr_husimi
# ---------------------------------------------------------------------------------------------------------------------

def _hist_series(h: dict[str, Any], source: str) -> Series:
    xe, pe = np.asarray(h["x_edges"], float), np.asarray(h["p_edges"], float)
    z = np.asarray(h["histogram"], float)
    xc, pc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (pe[1:] + pe[:-1])
    if z.shape == (xc.size, pc.size) and z.shape[0] != z.shape[1]:
        z = z.T
    elif z.shape == (xc.size, pc.size):
        z = z.T                                   # numpy.histogram2d: rows = x; drawn with rows = p
    return Series("image", {"x": xc, "y": pc, "z": z}, "ink", source, cmap="sequential")


#: the mean photon number from which the mean-field Kerr map of Husimi samples stands for the state's evolution
_KERR_BRIGHT = 20.0


def kerr_husimi(ctx: Context) -> Drawn:
    rng = np.random.default_rng(int(ctx["seed"]))
    r = float(ctx["r"])
    samples = ctx.call("kerr_bsv.sample_bsv_husimi", r, n_samples=int(ctx["n_samples"]), rng=rng)
    zero = ctx.call("kerr_bsv.kerr_map_ensemble", samples, 0.0)
    mean_i = float(np.mean(np.asarray(zero["intensity"], float)))
    # one mean nonlinear phase or several, one panel each after the BSV's own
    given = ctx["gamma_I"]
    phases = tuple(float(g) for g in (given if isinstance(given, (tuple, list, np.ndarray)) else (given,)))
    if not phases or any(not np.isfinite(g) or g < 0 for g in phases):
        raise ValueError(f"kerr_husimi: γ⟨I⟩ is a mean nonlinear phase ≥ 0, or several, not {given!r}")
    several = len(phases) > 1
    before = ctx.call("kerr_bsv.husimi_s_shape", samples)
    ext = max(float(np.max(np.abs(before["x_edges"]))), float(np.max(np.abs(before["p_edges"]))))
    b = _hist_series(before, "kerr_bsv.husimi_s_shape")
    afters = []
    for g in phases:
        gamma = g / mean_i
        ctx.computed("γ" + (f" at γ⟨I⟩ = {g:.3g}" if several else ""), gamma, "kerr_bsv.kerr_map_ensemble",
                     fmt=".3g")
        out = ctx.call("kerr_bsv.kerr_map_ensemble", samples, gamma)
        after = ctx.call("kerr_bsv.husimi_s_shape", out["samples"])
        # drawn on the BSV's grid, so that a spiral wound past its own 3.5 σ is not cut (the fit stays the
        # analysis' own, on the sheared samples' grid, as husimi_s_shape computes it)
        shown = ctx.call("kerr_bsv.husimi_s_shape", out["samples"], grid_extent=ext) if several else after
        afters.append((g, gamma, after, _hist_series(shown, "kerr_bsv.husimi_s_shape")))
    rows_p = []
    for s_ in [b] + [a for *_, a in afters]:
        z = np.asarray(s_.data["z"], float)
        pc = np.asarray(s_.data["y"], float)
        occ = np.nonzero(z.sum(axis=1) > 1e-3 * float(z.sum(axis=1).max()))[0]
        if occ.size:
            rows_p.append(max(abs(float(pc[occ[0]])), abs(float(pc[occ[-1]]))))
    # the BSV's own rows with a margin; several phases also every sheared distribution's rows (a spiral's arms)
    plim = (1.6 * max(rows_p[0], 0.5) if not several else min(ext, max(1.6 * max(rows_p[0], 0.5), 1.1 * max(rows_p)))) \
        if rows_p else ext
    p1 = Plot("before", (b,), Axis("Re α"), Axis("Im α", limits=(-plim, plim)),
              title=f"BSV, r = {r:g} (γ⟨I⟩ = 0)" if several else "Husimi of BSV (antisqueezed along Re α)")
    panels, checks = [p1], [check("γ⟨I⟩", g, (0.0, 0.1), "kerr_bsv.husimi_s_shape") for g in phases]
    # the mean-field map on Husimi samples holds for bright light: below about twenty photons it overstates the twist
    # of the state's quantum evolution (at n̄ = 4.5)
    nbar = float(np.sinh(r) ** 2)
    ctx.computed("n̄", nbar, "kerr_bsv.sample_bsv_husimi", fmt=".3g", text=f"n̄ = sinh² r = {nbar:.3g}")
    bright = "bright" if nbar >= _KERR_BRIGHT else f"dim, n̄ = {nbar:.2g} below {_KERR_BRIGHT:g}"
    checks.append(verdict_check("brightness of the light (mean-field map)", bright, "kerr_bsv.kerr_map_ensemble",
                                {"bright": "inside", bright: "inside" if nbar >= _KERR_BRIGHT else "edge"}))
    for k, (g, gamma, after, a) in enumerate(afters):
        pid = f"after{k}" if several else "after"
        c3, r2 = float(after["cubic_coeff"]), float(after["fit_r2"])
        at = f" at γ⟨I⟩ = {g:.3g}" if several else ""
        ctx.computed("c₃/γ (α units)" + at, c3 / gamma if gamma > 0 else float("nan"), "kerr_bsv.husimi_s_shape",
                     fmt=".4g")
        ctx.computed("fit R²" + at, r2, "kerr_bsv.husimi_s_shape", fmt=".3g")
        xs = np.asarray(a.data["x"], float)
        fit = curve(xs, float(after["linear_coeff"]) * xs + c3 * xs ** 3, "kerr_bsv.husimi_s_shape", role="paper",
                    style="dashed", label="fitted ⟨Im α | Re α⟩", anchor=pid)
        panels.append(Plot(pid, (a, fit), Axis("Re α"), Axis("Im α", limits=(-plim, plim)),
                           title=f"γ⟨I⟩ = {g:.3g}" if several else f"after the Kerr map, γ⟨I⟩ = {g:.3g}",
                           marks=(mark("text", (-0.95 * float(xs.max()), 0.8 * plim),
                                       f"cubic fit: c₃ = {c3:.3g}\nR² = {r2:.3f}" if after["s_shaped"]
                                       else f"not an S: R² = {r2:.2f}", "kerr_bsv.husimi_s_shape", anchor=pid),),
                           legend=False))
        checks.append(check("fit R²" + at, r2, (float(after["r2_min"]), float("inf")), "kerr_bsv.husimi_s_shape"))
    if several:
        fits = "; ".join(f"γ⟨I⟩ = {g:.3g}: c₃/γ = {float(af['cubic_coeff']) / gm:.3g}, R² = {float(af['fit_r2']):.3f}"
                         for g, gm, af, _ in afters if gm > 0)
        desc = (f"Husimi histograms of single-mode BSV (r = {r:g}) in the complex amplitude α, and after the "
                f"mean-field Kerr map α → α exp(iγ|α|²) at γ⟨I⟩ = {', '.join(f'{g:.3g}' for g in phases)}, on one "
                f"grid; the cubic fit of the conditional mean, Im α ≈ c₁ Re α + c₃ (Re α)³, gives {fits} (an S "
                f"while R² ≥ {float(afters[0][2]['r2_min']):g}).")
    else:
        g, gamma, after, _ = afters[0]
        c3, r2 = float(after["cubic_coeff"]), float(after["fit_r2"])
        desc = (f"Husimi histograms of single-mode BSV (r = {r:g}) in the complex amplitude α, before and after the "
                f"mean-field Kerr map α → α exp(iγ|α|²) at γ⟨I⟩ = {g:.3g}; the cubic fit of the conditional mean, "
                f"Im α ≈ c₁ Re α + c₃ (Re α)³, gives c₃/γ = {c3 / gamma:.3g} and R² = {r2:.3f} (in the quadrature "
                f"x = √2 Re α, c₃ halves).")
    return Drawn(tuple(panels), "mean-field Kerr map of Husimi samples (bright light); an S for γ⟨I⟩ ≲ 0.1", desc,
                 checks=tuple(checks), title="BSV in a Kerr medium: the S-shaped Husimi function",
                 ncols=2)


register_mechanism(MechanismView(
    name="kerr_husimi", area=1, title="the Husimi function before and after a Kerr medium",
    applies_to=(),
    computes_with=("kerr_bsv.sample_bsv_husimi", "kerr_bsv.kerr_map_ensemble", "kerr_bsv.husimi_s_shape"),
    builder=f"{_MOD}:kerr_husimi",
    params=(ViewParam("r", 1.5, bounds=(0.8, 3.5)), ViewParam("gamma_I", 0.03, bounds=(0.005, 0.1), symbol="γ⟨I⟩"),
            ViewParam("n_samples", 100_000, symbol="samples"), ViewParam("seed", 3)),
    validity=("model:mean-field Kerr map (bright light)", "function:kerr_bsv.husimi_s_shape"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_kerr_husimi_cubic_coefficient", notebooks=("1.8",), cold_ms=77.0))


# ---------------------------------------------------------------------------------------------------------------------
# floquet_tongue
# ---------------------------------------------------------------------------------------------------------------------

def floquet_tongue(ctx: Context) -> Drawn:
    Om = float(ctx["mod_freq"])
    d0 = float(ctx["mod_depth"])
    dmax = max(2.0 * d0, 0.12)
    om = np.linspace(Om / 2 * (1 - 1.6 * dmax), Om / 2 * (1 + 1.6 * dmax), 241)
    depths = np.linspace(0.0, dmax, 61)
    z = np.vstack([np.asarray(ctx.call("photonic_time_crystal.floquet_band_structure", d, Om, om)["growth"], float)
                   for d in depths])
    fb = ctx.call("photonic_time_crystal.floquet_band_structure", d0, Om, om)
    kappa = float(fb["kappa"])
    ctx.computed("κ = δΩ/2", kappa, "photonic_time_crystal.floquet_band_structure")
    p1 = Plot("tongue", (Series("image", {"x": om / Om, "y": depths, "z": z / Om}, "ink",
                                "photonic_time_crystal.floquet_band_structure", cmap="sequential"),),
              Axis("ω/Ω"), Axis("modulation depth δ"),
              marks=(mark("hline", (d0,), f"δ = {d0:g}", "photonic_time_crystal.floquet_band_structure",
                          anchor="tongue", role="paper"),),
              title="first tongue, n = n₀(1 + 2δ cos Ωt)", colorbar="amplitude growth rate / Ω")
    pts = np.linspace(Om / 2 * (1 - 0.8 * d0), Om / 2 * (1 + 0.8 * d0), int(ctx["n_exact"]))
    ex = ctx.call("photonic_time_crystal.ptc_bands_general", pts, lambda t: (1 + 2 * d0 * np.cos(Om * t)) ** 2,
                  2 * np.pi / Om)
    g_ex = np.maximum(np.asarray(ex["growth_rate"], float), 0.0)
    p2 = Plot("cut", (curve(om / Om, np.asarray(fb["growth"], float) / Om,
                            "photonic_time_crystal.floquet_band_structure", role="quantum", label="first order",
                            anchor="cut"),
                      Series("scatter", {"x": pts / Om, "y": g_ex / Om}, "driver",
                             "photonic_time_crystal.ptc_bands_general",
                             label=lab("exact Floquet", "photonic_time_crystal.ptc_bands_general",
                                       anchor="cut"))),
              Axis("ω/Ω"), Axis("amplitude growth rate / Ω"), title=f"growth at δ = {d0:g}")
    centre = int(np.argmin(np.abs(pts - Om / 2)))
    rel = abs(g_ex[centre] - kappa) / kappa if kappa > 0 else float("nan")
    ctx.computed("|exact − κ|/κ at the centre", rel, "photonic_time_crystal.ptc_bands_general", fmt=".2g")
    checks = (check("δ", d0, (0.0, 0.1), "photonic_time_crystal.floquet_band_structure"),)
    desc = (f"The first instability tongue of a photonic time crystal whose index is modulated as "
            f"n(t) = n₀(1 + 2δ cos Ωt), Ω = {Om:g}: the amplitude growth rate over frequency and depth, centred at "
            f"ω = Ω/2, and at δ = {d0:g} the first-order rate (κ = δΩ/2 at the centre) against the exact numeric "
            f"Floquet rate at {pts.size} frequencies.")
    return Drawn((p1, p2), "first-order tongue of n(t) = n₀(1 + 2δ cos Ωt): amplitude growth κ = δΩ/2 at ω = Ω/2 "
                 "(valid for δ ≪ 1)", desc, checks=checks, title="photonic time crystal: the first tongue")


register_mechanism(MechanismView(
    name="floquet_tongue", area=1, title="the instability tongue of a photonic time crystal",
    applies_to=(),
    computes_with=("photonic_time_crystal.floquet_band_structure", "photonic_time_crystal.ptc_bands_general"),
    builder=f"{_MOD}:floquet_tongue",
    params=(ViewParam("mod_depth", 0.05, bounds=(0.01, 0.1), symbol="δ"),
            ViewParam("mod_freq", 2.0, bounds=(1.0, 3.0), symbol="Ω"),
            ViewParam("n_exact", 5, symbol="exact points")),
    validity=("model:first-order tongue", "function:photonic_time_crystal.ptc_bands_general"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_floquet_tongue_centre_rate", notebooks=("1.10",), cold_ms=40.0))

