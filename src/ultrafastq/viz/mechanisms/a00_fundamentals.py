# SPDX-License-Identifier: MIT
"""Area 0, fundamentals: the Wigner function of a state, the photon-number distribution, mode functions, a field object
and level schemes. The model hierarchy, the sixth view of the area, is provided by ``ultrafastq.hierarchy``.

Each builder takes a :class:`~ultrafastq.viz.mechanisms.Context` and calls only the library functions its view
declares; it chooses grids and ranges from the object's own scales, and computes nothing of its own.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Optional

import numpy as np

from ..scene import Axis, Check, EnergyLevel, LevelScheme, Plot, Series, Transition
from .panels import curve, lab, mark, pn_panel, schmidt_panel, wigner_panel
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import deviation_check, verdict_check

_HARTREE_EV = 27.211386245988
_MOD = "ultrafastq.viz.mechanisms.a00_fundamentals"


#: Drake's 1¹S–n¹P oscillator strengths of helium (Springer Handbook of AMO Physics (2006)), against which the drawn
#: strengths of the rescaled single-active-electron model are stated
_DRAKE_F = {"1s2p": 0.27616, "1s3p": 0.07343, "1s4p": 0.02986}


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _value(x: Any) -> Any:
    """A property or a method's value."""
    return x() if callable(x) else x


# ---------------------------------------------------------------------------------------------------------------------
# phase_space
# ---------------------------------------------------------------------------------------------------------------------

#: how each class's Wigner function orients its array: rows = p (states, qed) or rows = x (nongaussian, qhhg); the
#: view draws every array with rows = p (tests/test_viz_wigner_orientation.py)
WIGNER_ROWS = {"GaussianState": "p", "CoherentSuperposition": "p", "cat_state_wigner": "p", "SumOfGaussians": "x",
               "PolyGaussianState": "x", "EdgeworthState": "x", "HarmonicState": "x"}

_PHASE_SPACE_FUNCS = (
    "states.GaussianState.wigner", "states.GaussianState.coherent", "states.GaussianState.squeezed_vacuum",
    "states.GaussianState.vacuum", "states.GaussianState.purity", "states.GaussianState.mean_photon_number",
    "states.cat_state_wigner", "qed.CoherentSuperposition.wigner", "qed.CoherentSuperposition.mean_photon_number",
    "nongaussian.SumOfGaussians.wigner", "nongaussian.PolyGaussianState.wigner", "nongaussian.EdgeworthState.wigner",
    "nongaussian.MultimodeLCoG.partial_trace", "qhhg.HarmonicState.wigner", "qhhg.HarmonicState.from_gaussian",
    "qhhg.HarmonicState.from_density_matrix", "qhhg.HarmonicState.from_mixture", "phasespace.thermal",
    "phasespace.GaussianState.cov_real", "phasespace.GaussianState.mean_real", "ensembles.Ensemble",
    "ensembles.Ensemble.average",
    "gaussian_multimode.MultimodeGaussianState.reduced_single", "gaussian_multimode.GaussianMixture.reduced_single",
    "qo_core.PhaseSpaceState.gaussian", "hybrid.HybridState.reduced_field_dm", "drivers.Driver.gaussian_state",
    "fields.NonGaussianPart.rho", "gaussian_multimode.MultimodeGaussianState.reduced", "states.GaussianState")


class _Source:
    """A Wigner function to draw: ``fn(x, p)`` with rows = p, its source, the state's centre and widest width (for
    the grid; ``None``: found from the function), the description and the validity."""

    def __init__(self, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], source: str, what: str,
                 centre: Optional[tuple[float, float]] = None, sigma: Optional[float] = None,
                 model: str = "exact Wigner function", status: str = "inside", gaussian: Any = None) -> None:
        self.fn, self.source, self.what, self.centre, self.sigma = fn, source, what, centre, sigma
        self.model, self.status, self.gaussian = model, status, gaussian


def _oriented(ctx: Context, obj: Any, name: str, kind: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    w = ctx.method(obj, name)
    if WIGNER_ROWS[kind] == "p":
        return lambda x, p: np.asarray(w(x, p), float)
    return lambda x, p: np.asarray(w(x, p), float).T


def _harmonic(ctx: Context, hs: Any, mode: int) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    w = ctx.method(hs, "wigner")
    return lambda x, p: np.asarray(w(mode, x, p), float).T


def _gaussian_source(ctx: Context, g: Any, what: str) -> _Source:
    mean = np.asarray(g.mean, float)
    sig = float(np.sqrt(np.max(np.linalg.eigvalsh(np.asarray(g.cov, float)))))
    return _Source(_oriented(ctx, g, "wigner", "GaussianState"), "states.GaussianState.wigner", what,
                   (float(mean[0]), float(mean[1])), sig, gaussian=g)


def _phase_space_source(ctx: Context) -> _Source:
    obj, mode = ctx.obj, int(ctx["mode"])
    if obj is None:
        # α is read only for the states it describes
        kind = ctx["state"]
        if kind == "cat":
            alpha = complex(ctx["alpha"])
            parity = ctx["parity"]
            cat = ctx.fn("states.cat_state_wigner")
            return _Source(lambda x, p: np.asarray(cat(alpha, x, p, parity), float), "states.cat_state_wigner",
                           f"an {parity} cat (α = {abs(alpha):.3g})")
        if kind == "thermal":
            th = ctx.call("phasespace.thermal", float(ctx["nbar"]))
            hs = ctx.call("qhhg.HarmonicState.from_gaussian", th)
            return _Source(_harmonic(ctx, hs, 0), "qhhg.HarmonicState.wigner",
                           f"a thermal state (n̄ = {float(ctx['nbar']):.3g})", (0.0, 0.0),
                           float(np.sqrt(float(ctx["nbar"]) + 0.5)))
        if kind == "squeezed":
            g = ctx.call("states.GaussianState.squeezed_vacuum", float(ctx["r"]), float(ctx["theta"]))
            return _gaussian_source(ctx, g, f"squeezed vacuum (r = {float(ctx['r']):.3g})")
        if kind == "vacuum":
            return _gaussian_source(ctx, ctx.call("states.GaussianState.vacuum"), "the vacuum")
        alpha = complex(ctx["alpha"])
        g = ctx.call("states.GaussianState.coherent", alpha)
        return _gaussian_source(ctx, g, f"a coherent state (α = {abs(alpha):.3g})")
    name = type(obj).__name__
    mro = {c.__name__ for c in type(obj).__mro__}
    if name == "Qobj" and type(obj).__module__.startswith("qutip"):
        # a QuTiP state: its density matrix as a harmonic state of one mode
        rho = np.asarray(obj.full() if not obj.isket else (obj * obj.dag()).full(), complex)
        hs = ctx.call("qhhg.HarmonicState.from_density_matrix", rho, (1,))
        return _Source(_harmonic(ctx, hs, 0), "qhhg.HarmonicState.wigner",
                       f"a QuTiP state (Fock dimension {rho.shape[0]})",
                       model=f"Fock expansion truncated at the state's dimension {rho.shape[0]}")
    if "Driver" in mro and hasattr(obj, "gaussian_state"):
        g = ctx.method(obj, "gaussian_state")(complex(ctx["alpha"]))
        return _gaussian_source(ctx, g, f"the {getattr(obj, 'name', name)} driver at α = {abs(complex(ctx['alpha'])):.3g}")
    if name == "GaussianState" and hasattr(obj, "cov") and hasattr(obj, "wigner"):
        return _gaussian_source(ctx, obj, "a Gaussian state")
    if name == "CoherentSuperposition":
        return _Source(_oriented(ctx, obj, "wigner", "CoherentSuperposition"), "qed.CoherentSuperposition.wigner",
                       f"a superposition of {len(np.atleast_1d(getattr(obj, 'amplitudes', [0])))} coherent states")
    if name in ("SumOfGaussians", "PolyGaussianState"):
        return _Source(_oriented(ctx, obj, "wigner", name), f"nongaussian.{name}.wigner",
                       "a sum of Gaussians" if name == "SumOfGaussians" else "a polynomial-Gaussian state")
    if name == "EdgeworthState":
        return _Source(_oriented(ctx, obj, "wigner", name), "nongaussian.EdgeworthState.wigner",
                       "an Edgeworth state", model="Edgeworth expansion to the third cumulant: valid for weak "
                                                  "non-Gaussianity", status="unknown")
    if name == "MultimodeLCoG":
        s = ctx.method(obj, "partial_trace")(mode)
        return _Source(_oriented(ctx, s, "wigner", "SumOfGaussians"), "nongaussian.SumOfGaussians.wigner",
                       f"mode {mode} of a multimode sum of Gaussians")
    if name == "MultimodeGaussianState":
        g = ctx.method(obj, "reduced_single")(mode)
        return _gaussian_source(ctx, g, f"mode {mode} of a multimode Gaussian state")
    if name == "GaussianMixture":
        red = ctx.method(obj, "reduced_single")(mode)
        comps = tuple(ctx.method(st, "reduced_single")(0) for st in red.states)
        ens = ctx.call("ensembles.Ensemble", np.asarray(red.weights, float), comps, "state")
        avg = ctx.method(ens, "average")
        ctx.use("states.GaussianState.wigner")

        def mixture_w(x: np.ndarray, p: np.ndarray) -> np.ndarray:
            return np.asarray(avg(lambda g: np.asarray(g.wigner(x, p), float)), float)
        return _Source(mixture_w, "ensembles.Ensemble.average",
                       f"mode {mode} of a mixture of {len(comps)} Gaussian states")
    if name == "Ensemble" and getattr(obj, "kind", None) == "state":
        # an ensemble of states: the Wigner function of their mixture, member by member; a multimode Gaussian member
        # gives its mode ``mode`` (0.11's phase-diffused coherent state)
        avg = ctx.method(obj, "average")
        ctx.use("states.GaussianState.wigner")
        n = len(obj.members)
        one = {id(g): (g if hasattr(g, "wigner") else ctx.method(g, "reduced_single")(mode)) for g in obj.members}

        def ensemble_w(x: np.ndarray, p: np.ndarray) -> np.ndarray:
            return np.asarray(avg(lambda g: np.asarray(one[id(g)].wigner(x, p), float)), float)
        return _Source(ensemble_w, "ensembles.Ensemble.average", f"an ensemble of {n} states (their mixture)")
    if name == "HarmonicState":
        return _Source(_harmonic(ctx, obj, mode), "qhhg.HarmonicState.wigner",
                       f"harmonic {obj.orders[mode] if mode < len(obj.orders) else mode}")
    if "PhaseSpaceState" in mro or name == "GaussianState":
        ps = ctx.method(obj, "gaussian")() if "PhaseSpaceState" in mro else obj
        cov = ctx.method(ps, "cov_real")("W")
        mean = _value(ctx.method(ps, "mean_real"))
        hs = ctx.call("qhhg.HarmonicState.from_gaussian", ps)
        sig = 2.0 * float(np.sqrt(np.max(np.linalg.eigvalsh(np.asarray(cov, float)[np.ix_([mode, mode + ps.n_modes],
                                                                                              [mode, mode + ps.n_modes])]))))
        m = np.asarray(mean, float)
        return _Source(_harmonic(ctx, hs, mode), "qhhg.HarmonicState.wigner",
                       f"mode {mode} of a phase-space state", (float(np.sqrt(2) * m[mode]),
                                                                float(np.sqrt(2) * m[mode + ps.n_modes])), sig / np.sqrt(2))
    if name == "NonGaussianPart":
        if getattr(obj, "kind", "") != "fock" or getattr(obj, "rho", None) is None:
            from ..adapters import NotDrawable
            raise NotDrawable("a sampled non-Gaussian part (kind='samples') holds samples of a quasi-probability, not "
                              "a Wigner function; phase_space draws the Fock kind (kind='fock')")
        rho = _value(ctx.method(obj, "rho"))
        hs = ctx.call("qhhg.HarmonicState.from_density_matrix", rho, tuple(range(1, len(obj.modes) + 1)) or (1,))
        return _Source(_harmonic(ctx, hs, mode), "qhhg.HarmonicState.wigner",
                       f"the non-Gaussian part (Fock, n ≤ {obj.n_max})",
                       model=f"Fock expansion truncated at n_max = {obj.n_max}")
    if name == "HybridState":
        rho = ctx.method(obj, "reduced_field_dm")()
        hs = ctx.call("qhhg.HarmonicState.from_density_matrix", rho, (1,))
        return _Source(_harmonic(ctx, hs, 0), "qhhg.HarmonicState.wigner", "the field of a hybrid state",
                       model=f"the reduced field state, Fock dimension {np.asarray(rho).shape[0]}")
    from ..adapters import NotDrawable
    raise NotDrawable(f"phase_space cannot draw a {name}")


def _support(fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> tuple[tuple[float, float], float]:
    """The centre and half-width of where |W| exceeds 10⁻² of its peak, found on a coarse grid of ±10 that widens to ±30
    and ±100 while the support is empty or touches the grid's edge (a state displaced far from the origin, such as a cat
    at α = 5 conditioned on a harmonic)."""
    for half, n in ((10.0, 81), (30.0, 121), (100.0, 201)):
        xs = np.linspace(-half, half, n)
        W = np.abs(np.asarray(fn(xs, xs), float))
        peak = float(np.max(W)) if W.size else 0.0
        if not np.isfinite(peak) or peak <= 0.0:
            continue
        rows, cols = np.nonzero(W >= 1e-2 * peak)
        if rows.min() > 0 and cols.min() > 0 and rows.max() < n - 1 and cols.max() < n - 1:
            break
    else:
        if not (np.isfinite(peak) and peak > 0.0):
            return (0.0, 0.0), 6.0
    c = (0.5 * float(xs[cols.min()] + xs[cols.max()]), 0.5 * float(xs[rows.min()] + xs[rows.max()]))
    h = max(0.5 * float(xs[cols.max()] - xs[cols.min()]), 0.5 * float(xs[rows.max()] - xs[rows.min()]))
    return c, max(1.1 * h + 0.4, 2.5)


def _grid(src: _Source, n: int) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float]]:
    """A square grid of n x n points: ±6σ of the widest axis around the centre for a Gaussian state; otherwise the
    support of the function (|W| above 10⁻² of its peak, :func:`_support`), padded."""
    if src.centre is not None and src.sigma is not None:
        c, h = src.centre, max(6.0 * src.sigma, 2.5)
    else:
        c, h = _support(src.fn)
    x = np.linspace(c[0] - h, c[0] + h, n)
    p = np.linspace(c[1] - h, c[1] + h, n)
    return x, p, h, c


def _joint_quadratures(ctx: Context) -> Optional[Drawn]:
    """``joint="x"`` or ``"p"``: the joint distribution of one quadrature of two modes, W's marginal over the other two
    (a Gaussian of the state's own covariance), whose tilt shows the two-mode correlation that each mode alone hides (a
    two-mode squeezed state's modes are each thermal)."""
    joint = ctx["joint"]
    if joint in (None, "", "none"):
        return None
    obj = ctx.obj
    if type(obj).__name__ != "MultimodeGaussianState":
        from ..adapters import NotDrawable
        raise NotDrawable("phase_space(joint=...) draws two modes of a MultimodeGaussianState")
    cov = np.asarray(obj.cov, float)
    n = cov.shape[0] // 2
    a, b = int(ctx["mode"]), int(ctx["mode_b"])
    if not (0 <= a < n and 0 <= b < n and a != b):
        from ..adapters import NotDrawable
        raise NotDrawable(f"phase_space(joint=...): modes {a} and {b} of a {n}-mode state")
    k = 0 if joint == "x" else 1
    two = ctx.method(obj, "reduced")([a, b])                             # the two modes, interleaved x₁ p₁ x₂ p₂
    idx = [k, 2 + k]
    C = np.asarray(two.cov, float)[np.ix_(idx, idx)]
    m = np.asarray(two.mean, float)[idx]
    # the marginal over the other quadratures is the Gaussian of this block: drawn by the library's Gaussian
    # (states.GaussianState with the block as its covariance, evaluated by its wigner on the (q₁, q₂) plane)
    marg = ctx.call("states.GaussianState", m, C)
    vacuum = ctx.call("states.GaussianState.vacuum")
    sig = float(np.sqrt(np.max(np.linalg.eigvalsh(C))))
    h = 4.0 * max(sig, 0.75)
    u = np.linspace(m[0] - h, m[0] + h, int(ctx["n_grid"]))
    v = np.linspace(m[1] - h, m[1] + h, int(ctx["n_grid"]))
    P = np.asarray(ctx.method(marg, "wigner")(u, v), float)
    vac = np.asarray(ctx.method(vacuum, "wigner")(u - m[0], v - m[1]), float)
    rho = float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]))
    q = "x" if k == 0 else "p"
    src = "gaussian_multimode.MultimodeGaussianState.reduced, states.GaussianState.wigner (the Gaussian marginal)"
    ctx.computed(f"corr({q}{a + 1}, {q}{b + 1})", rho, "gaussian_multimode.MultimodeGaussianState.reduced",
                 fmt=".4g")
    # a probability density, never negative: the sequential map (a Wigner function's diverging map is for its sign)
    panel = wigner_panel("joint", u, v, P, src, vacuum=(vac, "states.GaussianState.wigner"),
                         title=f"the joint distribution of {q}{a + 1} and {q}{b + 1}", colorbar=f"P({q}{a + 1}, {q}{b + 1})",
                         xlabel=f"{q}{a + 1}", ylabel=f"{q}{b + 1}")
    panel = dataclasses.replace(panel, series=(dataclasses.replace(panel.series[0], cmap="sequential", norm="linear"),)
                                + panel.series[1:])
    desc = (f"The joint distribution of the {q} quadratures of modes {a + 1} and {b + 1} of a {n}-mode Gaussian state "
            f"(the marginal of its Wigner function): correlation {rho:.3g}; the vacuum's 1/e contour dashed.")
    norm = float(np.trapezoid(np.trapezoid(P, u, axis=1), v))
    checks = (deviation_check(f"|∫P d{q}₁ d{q}₂ − 1|", norm, 1.0, 1e-3, "states.GaussianState.wigner"),)
    return Drawn((panel,), "exact Gaussian marginal", desc, checks=checks, title="two modes of a Gaussian state",
                 ncols=1)


def phase_space(ctx: Context) -> Drawn:
    joint = _joint_quadratures(ctx)
    if joint is not None:
        return joint
    src = _phase_space_source(ctx)
    g = float(ctx["g"]) if ctx.was_given("g") else float(np.sqrt(2.0))      # read, and printed, only when given
    if abs(g - float(np.sqrt(2.0))) > 1e-12:
        # QuTiP's scaling: its x is the library's x · √2 / g (α = g (x + ip) / 2)
        base, f = src.fn, float(np.sqrt(2.0)) / g
        src = _Source(lambda x, p: np.asarray(base(x * f, p * f), float) * f * f, src.source,
                      src.what + f" (QuTiP's axes, g = {g:.4g})",
                      None if src.centre is None else (src.centre[0] / f, src.centre[1] / f),
                      None if src.sigma is None else src.sigma / f, src.model, src.status, src.gaussian)
    x, p, h, c = _grid(src, int(ctx["n_grid"]))
    W = src.fn(x, p)
    vac = ctx.call("states.GaussianState.vacuum")
    Wv = np.asarray(ctx.method(vac, "wigner")(x, p), float)
    w0 = float(np.pi * src.fn(np.array([0.0]), np.array([0.0])).ravel()[0])
    ctx.computed("πW(0, 0)", w0, src.source, fmt=".4g")
    if src.gaussian is not None:
        ctx.computed("purity", float(_value(ctx.method(src.gaussian, "purity"))), "states.GaussianState.purity")
        ctx.computed("⟨n⟩", float(_value(ctx.method(src.gaussian, "mean_photon_number"))),
                     "states.GaussianState.mean_photon_number")
    neg = float(W.min())
    norm = float(np.trapezoid(np.trapezoid(W, x, axis=1), p))
    checks = [deviation_check("|∫W dx dp − 1|", norm, 1.0, 1e-3, src.source)]       # the drawn grid holds the state
    if src.status != "inside":
        checks.append(Check(name="model", value=src.model, regime=None, status=src.status, source=src.source))  # type: ignore[arg-type]
    panel = wigner_panel("wigner", x, p, W, src.source, vacuum=(Wv, "states.GaussianState.wigner"),
                         title="Wigner function")
    # the vacuum's contour is drawn only where the grid holds the origin
    vac_drawn = any(s.kind == "contour" for s in panel.series)
    desc = (f"The Wigner function of {src.what} on x and p from {c[0] - h:.2g} to {c[0] + h:.2g} and "
            f"{c[1] - h:.2g} to {c[1] + h:.2g}: {'negative regions in blue, ' if neg < -1e-6 else ''}"
            + ("the vacuum's 1/e contour dashed; " if vac_drawn else "the vacuum lies outside the window; ")
            + f"πW(0, 0) = {w0:.3g}.")
    return Drawn((panel,), src.model, desc, checks=tuple(checks), title=f"phase space of {src.what}", ncols=1)


register_mechanism(MechanismView(
    name="phase_space", area=0, title="the Wigner function of a state",
    applies_to=("states.GaussianState", "qed.CoherentSuperposition", "nongaussian.SumOfGaussians",
                "nongaussian.PolyGaussianState", "nongaussian.EdgeworthState", "nongaussian.MultimodeLCoG",
                "gaussian_multimode.MultimodeGaussianState", "gaussian_multimode.GaussianMixture",
                "phasespace.GaussianState", "qo_core.PhaseSpaceState", "fields.NonGaussianPart", "qhhg.HarmonicState",
                "hybrid.HybridState", "drivers.Driver", "ensembles.Ensemble", "qutip.Qobj"),
    computes_with=_PHASE_SPACE_FUNCS, builder=f"{_MOD}:phase_space",
    params=(ViewParam("state", "cat", choices=("coherent", "squeezed", "thermal", "cat", "vacuum"),
                      doc="the state drawn without an object"),
            ViewParam("alpha", 2.0, bounds=(0.5, 3.0), symbol="α", doc="coherent amplitude (coherent, cat, drivers)"),
            ViewParam("r", 0.6, bounds=(0.1, 1.2), doc="squeezing parameter"),
            ViewParam("theta", 0.0, bounds=(0.0, 3.1), symbol="θ", doc="squeezing angle"),
            ViewParam("nbar", 2.0, bounds=(0.2, 5.0), symbol="n̄", doc="thermal mean photon number"),
            ViewParam("parity", "even", choices=("even", "odd")),
            ViewParam("mode", 0, doc="the mode of a multimode state"),
            ViewParam("n_grid", 201, doc="grid points per axis"),
            ViewParam("joint", None, choices=(None, "x", "p"),
                      doc="two modes of a multimode Gaussian state: the joint distribution of their x (or p)"),
            ViewParam("mode_b", 1, doc="the second mode of joint"),
            ViewParam("g", float(np.sqrt(2.0)), doc="QuTiP's quadrature scaling (α = g(x + ip)/2; √2 is the "
                                                    "library's)")),
    validity=("model:exact Wigner function", "model:Edgeworth expansion valid for weak non-Gaussianity",
              "model:Fock expansion truncated at n_max"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_phase_space_parity_and_purity", notebooks=('0.3', '0.5', '0.7', '0.8', '0.11', '0.15', '1.1', '1.6', '2.3', '2.4', '2.12', '3.3', '3.4', '3.5', '3.8', '3.9', '5.3', '5.6', '5.8', '5.9', '7.1', '7.4', '7.5', '7.6', '7.12', '8.7', '8.8', '8.10', '9.10'),
    description="The Wigner function on a grid set by the state's own scales, every array drawn with rows = p.", cold_ms=6.9))


# ---------------------------------------------------------------------------------------------------------------------
# photon_ladder
# ---------------------------------------------------------------------------------------------------------------------

def photon_ladder(ctx: Context) -> Drawn:
    nbar = float(ctx["nbar"])
    n_max = int(ctx["n_max"]) if ctx.was_given("n_max") else int(np.ceil(max(40.0, 30.0 * nbar + 40.0)))
    obj = ctx.obj
    checks = []
    reference = None
    model = "exact photon-number law"
    if obj is not None:
        pn = np.asarray(ctx.method(obj, "photon_distribution")(nbar, n_max), float)
        raw = str(getattr(obj, "name", type(obj).__name__))
        what = f"the {raw.upper() if raw.lower() == 'bsv' else raw} driver"           # "bsv" is an acronym
        ctx.use("drivers.Driver.photon_distribution")
        src = "drivers.Driver.photon_distribution"
        if type(obj).__name__ == "BSVDriver" and getattr(obj, "statistics", "degenerate") != "twin_beam" \
                and int(getattr(obj, "n_modes", 1)) >= 2:                # its law is multimode_bsv_pn's bright limit
            model = ("the driver's law: the bright-limit negative binomial of M squeezed modes (k = M/2), not the "
                     "exact law (kind='multimode_bsv' draws it)")
            checks.append(verdict_check("law", "bright limit", src))
    else:
        kind = ctx["kind"]
        if kind == "coherent":
            pn, src, what = ctx.call("states.coherent_pn", np.sqrt(nbar), n_max), "states.coherent_pn", "a coherent state"
        elif kind == "thermal":
            pn, src, what = ctx.call("states.thermal_pn", nbar, n_max), "states.thermal_pn", "a thermal state"
        elif kind == "squeezed_vacuum":
            r = ctx.call("phasespace.squeezing_for_nbar", nbar)
            ctx.computed("r", float(r), "phasespace.squeezing_for_nbar")
            pn, src, what = ctx.call("states.squeezed_vacuum_pn", r, n_max), "states.squeezed_vacuum_pn", \
                "squeezed vacuum"
        elif kind == "multimode_chaotic":
            # M-mode chaotic light: the negative binomial of M cells, g2 = 1 + 1/M, the law
            # of SASE light that xray_qo.fel_photon_statistics computes (it refuses a cutoff that truncates it)
            m = int(ctx["n_modes"])
            out = ctx.call("xray_qo.fel_photon_statistics", "sase", nbar, m, n_max)
            pn, src = np.asarray(out["pn"], float), "xray_qo.fel_photon_statistics"
            what = f"{m}-mode chaotic light"
            ctx.computed("g2 in theory", float(out["g2_theory"]), src, fmt=".4g",
                         text=f"g2 in theory = 1 + 1/M = {float(out['g2_theory']):.4g}")
            model = f"the law of {m} equal chaotic modes (a negative binomial of M cells; g2 = 1 + 1/M)"
        else:
            m = int(ctx["n_modes"])
            vacua = "one squeezed vacuum" if m == 1 else f"{m} equal squeezed vacua"
            src, what = "states.multimode_bsv_pn", f"{m}-mode bright squeezed vacuum"
            exact = ctx.call("states.multimode_bsv_pn", nbar, m, n_max, exact=True)
            if ctx.was_given("law") and ctx["law"] == "bright_limit":
                # the bright-limit negative binomial, the law of the measured statistics of bright beams, beside the
                # exact law (dashed): its g2 = 1 + 2/M has no 1/n̄ term and it puts weight on the odd photon numbers
                # that squeezed vacuum never has
                pn = ctx.call("states.multimode_bsv_pn", nbar, m, n_max)
                reference = (np.arange(len(exact)), np.asarray(exact, float), src,
                             f"exact law ({vacua}), g2 = {float(ctx.call('states.g2_from_pn', exact)):.3g}")
                odd = float(np.sum(np.asarray(pn, float)[1::2]))
                ctx.computed("odd-n weight", odd, src, fmt=".3g", text=f"weight on odd n = {odd:.3g} (exact: 0)")
                model = (f"the bright-limit negative binomial of {m} squeezed mode{'s' if m > 1 else ''} (k = M/2): "
                         f"g2 = 1 + 2/M, no 1/n̄ term, weight on odd n; the exact law dashed")
                checks.append(verdict_check("law", "bright limit", src))
                what = f"{m}-mode BSV in the bright limit"
            else:
                pn = exact
                model = f"exact law of {vacua} (even photon numbers only; g2 = 1 + 2/M + 1/n̄)"
    pn = np.asarray(pn, float)
    n = np.arange(pn.size)
    g2 = float(ctx.call("states.g2_from_pn", pn))
    q = float(ctx.call("states.mandel_q", pn))
    ctx.computed("g2", g2, "states.g2_from_pn")
    ctx.computed("Q", q, "states.mandel_q")
    ctx.computed("Σ P(n)", float(pn.sum()), src, text=f"Σ P(n) = {pn.sum():.6f} (n ≤ {n_max})")
    checks.append(deviation_check("|Σ P(n) − 1|", float(pn.sum()), 1.0, 1e-6, src))     # the law is complete to n_max
    mean = float(np.sum(n * pn) / max(pn.sum(), 1e-300))
    bulk = int(np.searchsorted(np.cumsum(pn) / max(pn.sum(), 1e-300), 1.0 - 1e-3)) + 2
    # a photon number the caller did not give is the view's default, said in the title: a bright driver's law at
    # n̄ = 4 keeps a vacuum term (g2 = 3 + 1/n̄ for one mode) that the bright light itself does not show
    shown_at = f"n̄ = {nbar:g}" + ("" if ctx.was_given("nbar") else ", the view's default: no photon number is given")
    panel = pn_panel("pn", n, pn, src, title=f"P(n) of {what} at {shown_at}",
                     marks=(mark("vline", (mean,), f"⟨n⟩ = {mean:.3g}", src, anchor="pn", role="quiet"),),
                     log=bool(ctx["log"]), reference=reference,
                     label=None if reference is None else f"bright limit, g2 = {g2:.3g}")
    panel = Plot(panel.id, panel.series, Axis(panel.x.label, limits=(-0.7, min(bulk, n_max) + 0.7)), panel.y,
                 marks=panel.marks, title=panel.title)
    desc = f"The photon-number distribution of {what} at n̄ = {nbar:.3g}, computed to n = {n_max} and drawn to " \
           f"n = {min(bulk, n_max)} (beyond it lies less than 10⁻³ of the probability): g2 = {g2:.3g}, " \
           f"Mandel Q = {q:.3g}."
    if not ctx.was_given("nbar"):
        # the 1/n̄ term exists only in the laws of squeezed vacua (g2 = 3 + 1/n̄, 1 + 2/M + 1/n̄); a thermal or a
        # coherent law has none
        squeezed = (obj is None and ctx["kind"] in ("squeezed_vacuum", "multimode_bsv")) or \
            (obj is not None and type(obj).__name__ == "BSVDriver")
        desc += (" The photon number is the view's default; at a bright driver's own the 1/n̄ term of g2 vanishes."
                 if squeezed else " The photon number is the view's default.")
    return Drawn((panel,), model, desc, checks=tuple(checks), title=f"photon-number distribution of {what}", ncols=1)


register_mechanism(MechanismView(
    name="photon_ladder", area=0, title="the photon-number distribution",
    applies_to=("drivers.Driver",),
    computes_with=("states.coherent_pn", "states.thermal_pn", "states.squeezed_vacuum_pn", "states.multimode_bsv_pn",
                   "drivers.Driver.photon_distribution", "states.g2_from_pn", "states.mandel_q",
                   "phasespace.squeezing_for_nbar", "xray_qo.fel_photon_statistics"),
    builder=f"{_MOD}:photon_ladder",
    params=(ViewParam("kind", "thermal", choices=("coherent", "thermal", "squeezed_vacuum", "multimode_bsv",
                                                  "multimode_chaotic")),
            ViewParam("nbar", 4.0, bounds=(0.5, 12.0), symbol="n̄"),
            ViewParam("n_modes", 4, bounds=(1, 8), symbol="M"),
            ViewParam("n_max", None, symbol="n_max"),
            ViewParam("log", False, doc="a log scale for P(n)"),
            ViewParam("law", "exact", choices=("exact", "bright_limit"), symbol="law",
                      doc="multimode_bsv: the exact law, or the bright-limit negative binomial beside it")),
    validity=("model:exact photon-number law",
              "model:a degenerate BSVDriver of M >= 2 modes draws multimode_bsv_pn's bright limit"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_photon_ladder_g2", cold_ms=0.4, notebooks=('0.2', '0.15', '1.1', '1.4', '5.5', '7.5', '7.7')))


# ---------------------------------------------------------------------------------------------------------------------
# mode_shapes
# ---------------------------------------------------------------------------------------------------------------------

def _phase_reference(v: np.ndarray) -> int:
    """The sample whose phase a drawn mode is rotated by: the first of the samples whose magnitude is the largest
    within one part in 10^6.  An odd mode has two lobes of equal height, and which of them holds the largest sample is
    decided by round-off; which of them comes first is not."""
    a = np.abs(v)
    return int(np.nonzero(a >= (1.0 - 1e-6) * float(a.max()))[0][0])


def mode_shapes(ctx: Context) -> Drawn:
    k = int(ctx["n_modes"])
    obj = ctx.obj
    roles = ("quantum", "driver", "electron", "harmonic", "field2", "optic")
    if obj is not None:
        sm = ctx.method(obj, "supermodes")(k)
        vec = np.asarray(sm["vectors"], float)
        var = np.asarray(sm["weights"], float)
        idx = np.arange(vec.shape[0])
        series = tuple(Series("line", {"x": idx.astype(float), "y": vec[:, j]}, roles[j % 6],
                              "gaussian_multimode.StructuredCovariance.supermodes",
                              label=lab(f"supermode {j}: {var[j]:.3g}", "gaussian_multimode.StructuredCovariance"
                                        ".supermodes", anchor="modes"), weight="thin")
                       for j in range(min(k, vec.shape[1])))
        p1 = Plot("modes", series, Axis("quadrature index"), Axis("component"), title="supermodes (σ − ½)")
        desc = f"The {len(series)} most excited quadrature directions of a structured covariance with their " \
               f"eigenvalues."
        ortho = float(np.max(np.abs(vec.T @ vec - np.eye(vec.shape[1])))) if vec.size else 0.0
        return Drawn((p1,), "exact eigen-directions of σ − ½ (supermodes)", desc,
                     checks=(deviation_check("max |VᵀV − 1|", ortho, 0.0, 1e-9,
                                             "gaussian_multimode.StructuredCovariance.supermodes"),),
                     title="supermodes of a structured covariance", ncols=1)
    n = int(ctx["n_grid"])
    om = np.linspace(-6.0 * float(ctx["pump_sigma"]), 6.0 * float(ctx["pump_sigma"]), n)
    F = ctx.call("bsv_source.double_gaussian_jsa", om, float(ctx["pump_sigma"]), float(ctx["phasematch_sigma"]))
    res = ctx.call("modes.temporal_schmidt_modes", F(0.0), om, om, n_modes=k)
    w = np.asarray(res.weights, float)
    left = np.asarray(res.left)
    curves: list[Series] = []
    x = om / float(ctx["pump_sigma"])                                  # the detuning in units of the pump width
    for j in range(min(k, left.shape[1])):
        u = left[:, j]
        u = u * np.exp(-1j * np.angle(u[_phase_reference(u)]))
        curves.append(curve(x, u.real, "modes.temporal_schmidt_modes", role=roles[j % 6],
                            label=f"u{j}", anchor="spectral"))                  # its weight: the next panel
    sup = np.nonzero(np.max(np.abs(left[:, :k]), axis=1) > 1e-3 * float(np.max(np.abs(left[:, :k]))))[0]
    lim = (float(x[sup[0]]), float(x[sup[-1]])) if sup.size > 1 else None
    p1 = Plot("spectral", tuple(curves), Axis("detuning ω_s/σ_p", limits=lim), Axis("u_k(ω)"),
              title="Schmidt modes of a double-Gaussian JSA")
    spec = ctx.call("bsv_source.schmidt_spectrum", 0.0, float(ctx["pump_sigma"]), float(ctx["phasematch_sigma"]), k)
    ref = np.asarray(spec.get("weights", spec.get("lambda", w)), float)[:k] if isinstance(spec, dict) else w
    ctx.computed("K", float(res.K), "modes.temporal_schmidt_modes")
    p2 = schmidt_panel("weights", w[:k], "modes.temporal_schmidt_modes", K=(float(res.K), "modes.temporal_schmidt_modes"),
                       reference=(np.arange(ref.size), ref, "bsv_source.schmidt_spectrum", "geometric law"),
                       title="weights λ_k")
    # the same modes in time: the Fourier transform of each drawn u_k(ω), ũ_k(t) = (2π)^(-1/2) ∫ u_k(ω) e^(−iωt) dω,
    # by modes.temporal_profile on the modes' own normalized functions
    d_om = float(om[1] - om[0])
    kk = min(k, left.shape[1], len(res.modes))
    t_max = np.pi / d_om
    t = np.linspace(-t_max, t_max, 801)
    Ut = np.column_stack([np.asarray(ctx.call("modes.temporal_profile", res.modes[j].meta["function"], om, t), complex)
                          for j in range(kk)])         # columns: ũ_k(t), with ∫|ũ_k|² dt = ∫|u_k|² dω = 1
    supt = np.nonzero(np.max(np.abs(Ut), axis=1) > 1e-3 * float(np.max(np.abs(Ut))))[0]
    tlim = (float(t[supt[0]] * float(ctx["pump_sigma"])), float(t[supt[-1]] * float(ctx["pump_sigma"]))) \
        if supt.size > 1 else None
    tcurves = []
    for j in range(kk):
        v = Ut[:, j]
        v = v * np.exp(-1j * np.angle(v[_phase_reference(v)]))
        tcurves.append(curve(t * float(ctx["pump_sigma"]), v.real, "modes.temporal_profile",
                             role=roles[j % 6], label=f"u{j}", anchor="temporal"))
    norms = np.sum(np.abs(Ut) ** 2, axis=0) * float(t[1] - t[0])
    p3 = Plot("temporal", tuple(tcurves), Axis("time t·σ_p", limits=tlim), Axis("ũ_k(t)"),
              title="the same modes in time (Fourier transforms; colours by k as above)", span=2, legend=False)
    desc = (f"The first {k} Schmidt modes of a double-Gaussian joint spectral amplitude (σ_p = {ctx['pump_sigma']:.3g}, "
            f"σ_pm = {ctx['phasematch_sigma']:.3g}) with their weights against the geometric law, K = {res.K:.4g}, "
            f"and the same modes in time, their Fourier transforms.")
    ortho = float(np.max(np.abs(left[:, :kk].conj().T @ left[:, :kk] - np.eye(kk)))) if kk else 0.0
    return Drawn((p1, p2, p3), "exact Schmidt decomposition of the sampled JSA", desc,
                 checks=(deviation_check("max |U†U − 1| of the drawn modes", ortho, 0.0, 1e-9,
                                         "modes.temporal_schmidt_modes"),
                         deviation_check("max |∫|ũ_k(t)|² dt − 1| (Parseval)", float(np.max(np.abs(norms - 1.0))),
                                         0.0, 1e-6, "modes.temporal_profile")),
                 title="spectral and temporal modes", ncols=2)


register_mechanism(MechanismView(
    name="mode_shapes", area=0, title="spectral and temporal mode functions",
    applies_to=("gaussian_multimode.StructuredCovariance",),
    computes_with=("bsv_source.double_gaussian_jsa", "modes.temporal_schmidt_modes", "bsv_source.schmidt_spectrum",
                   "modes.temporal_profile", "gaussian_multimode.StructuredCovariance.supermodes"),
    builder=f"{_MOD}:mode_shapes",
    params=(ViewParam("pump_sigma", 1.0, bounds=(0.5, 2.0), symbol="σ_p"),
            ViewParam("phasematch_sigma", 0.25, bounds=(0.1, 0.5), symbol="σ_pm"),
            ViewParam("n_modes", 6, bounds=(2, 6), symbol="modes"),
            ViewParam("n_grid", 121, symbol="grid")),
    validity=("model:exact Schmidt decomposition of the sampled JSA",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_mode_shapes_geometric_weights", notebooks=('0.4', '1.2'), cold_ms=6.6))


# ---------------------------------------------------------------------------------------------------------------------
# field_object
# ---------------------------------------------------------------------------------------------------------------------

def field_object(ctx: Context) -> Drawn:
    obj = ctx.obj
    driven = not (obj is not None and type(obj).__name__ == "FieldObject")
    if not driven:
        name = str(getattr(obj, "label", "") or "")                    # the field's own label names it
        fo, what = obj, (f"the field “{name}”" if name else "a field object")
    else:
        drv = obj if obj is not None else ctx.call("drivers.BSVDriver", n_modes=int(ctx["n_modes"]))
        fo = ctx.call("fields.from_driver", drv, float(ctx["mean_E0"]), float(ctx["omega"]), n_t=int(ctx["n_t"]),
                      n_cycles=float(ctx["n_cycles"]))
        what = f"the field of the {getattr(drv, 'name', type(drv).__name__)} driver"
    # the axes in the field's own units
    meta = dict(getattr(fo, "meta", None) or {})
    tlab = "t (a.u.)" if driven else str(meta.get("t_label") or "t (a.u.)")     # fields' convention: an a.u. grid
    elab = "E(t) (a.u.)" if driven else (f"E(t) ({meta['units']})" if meta.get("units") else
                                          "E(t) (in units of its field per unit amplitude, eps)")
    t = np.asarray(fo.t, float)
    ctx.use("fields.FieldObject.carrier")
    mean = np.asarray(fo.carrier, float)
    var = np.asarray(ctx.method(fo, "variance")("W"), float)
    sd = np.sqrt(np.maximum(var, 0.0))
    shots = np.asarray(ctx.method(fo, "sample")(int(ctx["n_shots"]), "W", np.random.default_rng(int(ctx["seed"]))),
                       float)
    series = [Series("fill", {"x": t, "lower": mean - sd, "upper": mean + sd}, "quantum",
                     "fields.FieldObject.variance", label=lab("±1σ (Wigner variance)", "fields.FieldObject.variance",
                                                              anchor="field"))]
    for i in range(shots.shape[0]):
        series.append(curve(t, shots[i], "fields.FieldObject.sample", role="quiet", weight="fine", anchor="field",
                            label="shots" if i == 0 else None))
    series.append(curve(t, mean, "fields.FieldObject.carrier", role="driver", label="mean field", anchor="field"))
    p1 = Plot("field", tuple(series), Axis(tlab), Axis(elab), title="mean, variance and shots", span=2)
    C = np.asarray(ctx.method(fo, "covariance")("W"), float)
    step = max(1, C.shape[0] // 160)
    Cs = C[::step, ::step]
    ts = t[::step]
    p2 = Plot("cov", (Series("image", {"x": ts, "y": ts, "z": Cs}, "ink", "fields.FieldObject.covariance",
                             cmap="diverging", norm="symmetric"),),
              Axis(tlab), Axis(tlab.replace("t ", "t′ ", 1).replace("τ ", "τ′ ", 1)), aspect="equal",
              title="covariance ⟨δE(t) δE(t′)⟩",
              colorbar="covariance")
    diag = float(np.max(np.abs(np.diag(C) - var)))                    # printed once, as the check below
    nong = getattr(fo, "nongaussian", None) is not None
    model = ("the field's Gaussian part (its non-Gaussian part is not drawn)" if nong else
             "the field of a Gaussian state (mean, covariance and shots of the Wigner ensemble)")
    checks = [deviation_check("max |diag C − variance|", diag, 0.0, 1e-9 * max(float(np.max(np.abs(var))), 1e-300),
                              "fields.FieldObject.covariance")]
    if nong:
        checks.append(Check(name="non-Gaussian part", value="not drawn", regime=None, status="unknown",
                            source="fields.FieldObject.nongaussian"))
    every = "every point" if step == 1 else f"every {_ordinal(step)} point"
    desc = (f"The mean of {what} with its time-resolved standard deviation, {shots.shape[0]} sampled shots, and its "
            f"covariance as an image ({every}).")
    if driven:                     # the driver's amplitude as fields.from_driver takes it
        desc += " E0 is the rms peak amplitude, ⟨E0²⟩^½" + \
            (": the mean field of bright squeezed vacuum is zero." if type(drv).__name__ == "BSVDriver" else ".")
    title = f"field object: {what[len('the field '):].strip('“”')}" if what.startswith("the field “") else \
        f"field object: {what}"
    return Drawn((p1, p2), model, desc, checks=tuple(checks), title=title, ncols=2)


register_mechanism(MechanismView(
    name="field_object", area=0, title="a field object: mean, variance and shots",
    applies_to=("fields.FieldObject", "drivers.Driver"),
    computes_with=("fields.from_driver", "drivers.BSVDriver", "fields.FieldObject.variance",
                   "fields.FieldObject.sample", "fields.FieldObject.covariance", "fields.FieldObject.carrier"),
    builder=f"{_MOD}:field_object",
    params=(ViewParam("mean_E0", 0.05, unit="a.u.", bounds=(0.01, 0.1), symbol="E0 (rms)",
                      doc="the rms peak amplitude ⟨E0²⟩^½ (fields.from_driver's mean_E0)"),
            ViewParam("omega", 0.057, unit="a.u.", bounds=(0.03, 0.1), symbol="ω"),
            ViewParam("n_cycles", 6.0, bounds=(3.0, 10.0), symbol="cycles"),
            ViewParam("n_modes", 2, bounds=(1, 4), symbol="M", sources=("n_modes",)),
            ViewParam("n_t", 512, symbol="n_t"),
            ViewParam("n_shots", 6, symbol="shots"),
            ViewParam("seed", 1)),
    validity=("model:Gaussian part only",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_field_object_variance_is_the_diagonal", notebooks=('0.7', '3.7', '5.10'), cold_ms=7.5))


# ---------------------------------------------------------------------------------------------------------------------
# level_scheme
# ---------------------------------------------------------------------------------------------------------------------

def _scheme_from_levels(names: list[str], energies: np.ndarray, degeneracy: list[int], weights: dict[tuple[int, int],
                        float], unit: str, source: str, kind: str = "absorb", role: str = "harmonic",
                        continuum: Optional[float] = None, title: str = "levels",
                        level_source: str = "levels.energy") -> LevelScheme:
    levels = tuple(EnergyLevel(f"L{i}", float(e), lab(f"{nm}  {e:.4g} {unit}", level_source, anchor="levels",
                                                provenance="set", value=float(e), unit=unit), degeneracy=int(d))
                   for i, (nm, e, d) in enumerate(zip(names, energies, degeneracy)))
    trans = tuple(Transition(f"L{i}", f"L{j}", kind, weight=float(w), role=role,  # type: ignore[arg-type]
                             label=lab(f"{w:.3g}", source, anchor="levels") if w >= 0.05 * max(weights.values())
                             else None)
                  for (i, j), w in sorted(weights.items()))
    return LevelScheme("levels", levels, trans, Axis("energy", unit), title=title, continuum=continuum)


def _jc_ladder(ctx: Context, obj: Any) -> Drawn:
    """The dressed states of a Jaynes–Cummings source: the joint Hamiltonian ``generator().full(0)`` diagonalized in
    each manifold of n excitations (|e, n−1⟩ and |g, n⟩, which the coupling conserves), one column per manifold inside
    the Fock truncation, against the closed form ±½√(δ² + 4g²n)."""
    gen = ctx.method(obj, "generator")()
    H = np.asarray(ctx.method(gen, "full")(0.0), complex)
    n_f = int(obj.n_fock)
    g, delta = float(obj.g), float(obj.detuning)
    exc = np.add.outer(np.array([1, 0]), np.arange(n_f)).ravel()          # matter basis (e, g) ⊗ Fock n
    levels: list[EnergyLevel] = []
    trans: list[Transition] = []
    worst = 0.0
    for n in range(n_f):                                                   # the manifolds the truncation keeps whole
        idx = np.flatnonzero(exc == n)
        e = np.sort(np.linalg.eigvalsh(H[np.ix_(idx, idx)]).real)
        if n == 0:
            levels.append(EnergyLevel("n0", float(e[0]), lab(f"|g, 0⟩  {e[0] + 0.0:.3g}", "hybrid.HybridGenerator.full",
                                                       anchor="levels", value=float(e[0]), unit="a.u."), column=0))
            continue
        split = float(e[-1] - e[0])
        worst = max(worst, abs(split - float(np.sqrt(delta ** 2 + 4.0 * g ** 2 * n))))
        for sign, v in (("−", e[0]), ("+", e[-1])):
            levels.append(EnergyLevel(f"n{n}{'p' if sign == '+' else 'm'}", float(v),
                                lab(f"|{sign}, {n}⟩  {v:+.3g}", "hybrid.HybridGenerator.full", anchor="levels",
                                    value=float(v), unit="a.u."), column=n))
        trans.append(Transition(f"n{n}m", f"n{n}p", "couple", weight=split, role="quantum",
                                label=lab(f"{split:.3g}", "hybrid.HybridGenerator.full", anchor="levels")))
    columns = tuple(["n = 0"] + [f"n = {n}" for n in range(1, n_f)])
    sch = LevelScheme("levels", tuple(levels), tuple(trans), Axis("energy", "a.u."), columns=columns,
                      title="dressed states by excitation number n (rotating frame)")
    ctx.computed("2g", 2.0 * g, "hybrid.JaynesCummingsSource", fmt=".4g",
                 text=f"vacuum Rabi splitting 2g = {2.0 * g:.4g} a.u. (n = 1)")
    checks = (deviation_check("max |ΔE_n − √(δ² + 4g²n)|", worst, 0.0, 1e-9, "hybrid.HybridGenerator.full"),)
    desc = (f"The dressed states of a Jaynes–Cummings source (g = {g:g}, detuning {delta:g}, {n_f} Fock states): each "
            f"manifold of n excitations, |e, n−1⟩ and |g, n⟩, splits into a doublet ±½√(δ² + 4g²n); the vacuum Rabi "
            f"oscillation from |e, 0⟩ beats the n = 1 doublet at {2.0 * g:.3g}.")
    return Drawn((sch,), "the joint Hamiltonian in each excitation manifold (rotating wave)", desc, checks=checks,
                 title="the Jaynes–Cummings ladder", ncols=1)


def level_scheme(ctx: Context) -> Drawn:
    obj = ctx.obj
    mro = {c.__name__ for c in type(obj).__mro__} if obj is not None else set()
    if obj is None or "HeliumModel" in mro:
        hm = obj if obj is not None else ctx.call("atto_interferometry.HeliumModel.build", n_max=int(ctx["n_max"]),
                                                    l_max=int(ctx["l_max"]))
        e = np.asarray(hm.energies, float) * _HARTREE_EV
        f = ctx.method(hm, "oscillator_strengths")()
        names = list(hm.labels)
        strengths = {(0, names.index(k)): float(v) for k, v in f.items() if k in names and float(v) > 0}
        ip = float(ctx.fn("atto_interferometry.transient_absorption.HELIUM_IP_EV"))
        ctx.computed("f(1s2p)", float(f.get("1s2p", np.nan)), "atto_interferometry.HeliumModel.oscillator_strengths")
        ratios = {k: float(f[k]) / _DRAKE_F[k] for k in ("1s3p", "1s4p") if k in f and float(f[k]) > 0}
        for k, v in ratios.items():
            ctx.computed(f"f({k})/Drake", v, "atto_interferometry.HeliumModel.oscillator_strengths", fmt=".3g")
        shown = ["1s²" if nm == "1s2" else nm for nm in names]           # the ground configuration
        sch = _scheme_from_levels(shown, e, [1] * len(names), strengths, "eV",
                                  "atto_interferometry.HeliumModel.oscillator_strengths", continuum=ip,
                                  title="helium: singlet levels, absorption from 1s²",
                                  level_source="HeliumModel.energies")
        desc = (f"The {len(names)} singlet levels of helium up to n = {max(hm.n)} with the absorption from the ground "
                f"state, drawn as wide as its oscillator strength; the continuum above {ip:.4g} eV.")
        model = ("NIST energies, oscillator strengths of the single-active-electron model rescaled to Drake's "
                 "f(1s2p); the higher members keep the model's ratios"
                 + (" (" + ", ".join(f"f({k}) {100 * (1 - v):.0f} % below Drake's" for k, v in ratios.items()) + ")"
                    if ratios else ""))
        return Drawn((sch,), model, desc, status="inside", title="levels of helium", ncols=1)
    if "ChiralWavePacketModel" in mro:
        e = np.asarray(obj.energies, float) * _HARTREE_EV
        mu = np.asarray(obj.mu, float)
        w = {(0, i): float(np.sum(mu[i] ** 2)) for i in range(len(e)) if float(np.sum(mu[i] ** 2)) > 0}
        ctx.use("structured_light.ChiralWavePacketModel.mu")
        names = ["ground"] + [f"k = {i}" for i in range(len(e))]
        energies = np.concatenate([[0.0], e])
        sch = _scheme_from_levels(names, energies, [1] * len(names), {(0, i + 1): v for (_, i), v in w.items()}, "eV",
                                  "structured_light.ChiralWavePacketModel.mu", role="driver",
                                  title="pumped states: |μ_k|²", level_source="ChiralWavePacketModel.energies")
        return Drawn((sch,), "the model's state energies and pump dipoles", "The states of a chiral wave packet with "
                     "the pump absorption to each, drawn as wide as |μ_k|².", status="inside",
                     title="a chiral wave packet's levels", ncols=1)
    if "JaynesCummingsSource" in mro:
        return _jc_ladder(ctx, obj)
    gen = None
    if "TwoLevelEmitterSource" in mro:
        gen = ctx.method(obj, "generator")()
    elif "HybridGenerator" in mro:
        gen = obj
    spec = gen.matter if gen is not None else (obj if "MatterSpec" in mro else None)
    if spec is None and "MatterLevel" in mro:
        lev = obj
        sch = LevelScheme("levels", (EnergyLevel("L0", float(lev.energy), lab(f"{lev.label}  {lev.energy:.4g} a.u.",
                                                                       "MatterLevel.energy", anchor="levels",
                                                                       provenance="set"),
                                           degeneracy=int(lev.degeneracy)),), (), Axis("energy", "a.u."),
                          title="one level")
        ctx.use("hybrid.MatterLevel.energy")
        return Drawn((sch,), "the level as specified", f"One matter level, {lev.label}, at {lev.energy:.4g} a.u.",
                     status="inside", title="a matter level", ncols=1)
    if spec is None:
        from ..adapters import NotDrawable
        raise NotDrawable(f"level_scheme cannot draw a {type(obj).__name__}")
    levels = list(spec.levels)
    ctx.use("hybrid.MatterSpec.levels")
    names = [str(lv.label) for lv in levels]
    energies = np.array([float(lv.energy) for lv in levels])
    deg = [int(lv.degeneracy) for lv in levels]
    weights: dict[tuple[int, int], float] = {}
    if gen is not None:
        ctx.use("hybrid.HybridGenerator.couplings")
        for g, cm, _ in gen.couplings:
            m = np.abs(np.asarray(cm))
            for i, j in zip(*np.nonzero(m > 1e-12)):
                a, b = (int(j), int(i)) if energies[int(j)] <= energies[int(i)] else (int(i), int(j))
                if a != b:
                    weights[(a, b)] = max(weights.get((a, b), 0.0), abs(complex(g)) * float(m[i, j]))
    sch = _scheme_from_levels(names, energies, deg, weights, "a.u.", "hybrid.HybridGenerator.couplings"
                              if gen is not None else "hybrid.MatterSpec.levels", kind="couple", role="quantum",
                              title="matter levels" + (" and couplings to the field" if weights else ""),
                              level_source="MatterSpec.levels")
    what = type(obj).__name__
    desc = f"The {len(levels)} matter levels of a {what}" + (", with each coupling to the field drawn as wide as "
                                                               "its strength." if weights else ".")
    return Drawn((sch,), "the levels and couplings as specified", desc, status="inside",
                 title=f"levels of a {what}", ncols=1)


register_mechanism(MechanismView(
    name="level_scheme", area=0, title="levels and transitions",
    applies_to=("atto_interferometry.HeliumModel", "structured_light.ChiralWavePacketModel", "hybrid.MatterSpec",
                "hybrid.MatterLevel", "hybrid.HybridGenerator", "hybrid.JaynesCummingsSource",
                "hybrid.TwoLevelEmitterSource"),
    computes_with=("atto_interferometry.HeliumModel.build", "atto_interferometry.HeliumModel.oscillator_strengths",
                   "atto_interferometry.transient_absorption.HELIUM_IP_EV", "structured_light.ChiralWavePacketModel.mu",
                   "hybrid.MatterSpec.levels", "hybrid.MatterLevel.energy", "hybrid.HybridGenerator.couplings",
                   "hybrid.JaynesCummingsSource.generator", "hybrid.TwoLevelEmitterSource.generator",
                   "hybrid.HybridGenerator.full"),
    builder=f"{_MOD}:level_scheme",
    params=(ViewParam("n_max", 4, bounds=(3, 5), symbol="n_max"), ViewParam("l_max", 1, bounds=(1, 2), symbol="l_max")),
    validity=("model:the object's own levels",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_level_scheme_helium", cold_ms=71.0, notebooks=('0.11',)))

