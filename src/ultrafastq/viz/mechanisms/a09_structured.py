# SPDX-License-Identifier: MIT
"""Area 9, structured and chiral fields: the bicircular rosette and its selection rule, the orbital angular momentum
that harmonics inherit from a vortex driver, and the polarization across a vector beam."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..scene import Axis, LineStyle, Plot, Series
from .panels import curve, lab, mark
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import check, deviation_check, verdict_check

_MOD = "ultrafastq.viz.mechanisms.a09_structured"
_AU_FS = 2.4188843265857e-2


# ---------------------------------------------------------------------------------------------------------------------
# bicircular_rosette
# ---------------------------------------------------------------------------------------------------------------------

def bicircular_rosette(ctx: Context) -> Drawn:
    scenario_ratio = not (ctx.was_given("E1") or ctx.was_given("E2")) and ctx.was_given("field_ratio")
    if scenario_ratio:                                     # a scenario states the ratio; the shape needs nothing more
        E1, E2, unit = 1.0, float(ctx["field_ratio"]), None
    else:
        E1, E2, unit = float(ctx["E1"]), float(ctx["E2"]), "a.u."
    omega, phi = float(ctx["omega"]), float(ctx["phi_rel"])
    n_cycles, env, ramp = float(ctx["n_cycles"]), str(ctx["envelope"]), float(ctx["ramp_cycles"])
    hel = tuple(int(h) for h in ctx["helicity"])
    q_max = int(ctx["q_max"])
    make = ctx.fn("media.BicircularDriver")
    drv = make(E1, E2, omega, phi_rel=phi, envelope=env, ramp_cycles=ramp, helicity=hel)
    T = 2.0 * np.pi / omega
    t = 0.5 * n_cycles * T + np.linspace(-0.5 * T, 0.5 * T, int(ctx["n_t"]))          # one period about the middle
    field = ctx.method(drv, "classical_field")
    E = np.asarray(field(t, n_cycles), float)
    E3 = np.asarray(field(t + T / 3.0, n_cycles), float)
    c, s = np.cos(2.0 * np.pi / 3.0), np.sin(2.0 * np.pi / 3.0)
    rotated = E @ np.array([[c, s], [-s, c]])                                        # R(120°) E(t), row by row
    scale = float(np.max(np.hypot(E[:, 0], E[:, 1])))
    dev = float(np.max(np.hypot(*(E3 - rotated).T)) / max(scale, 1e-300))
    third = t < t[0] + T / 3.0                                     # the field's largest value in the first third
    k_tip = int(np.argmax(np.hypot(E[third, 0], E[third, 1])))
    tips = np.asarray(field(t[k_tip] + np.array([0.0, T / 3.0, 2.0 * T / 3.0]), n_cycles), float)
    rules = ctx.call("structured_light.bicircular_allowed_harmonics", q_max, r=2)
    allowed = [int(q) for q in rules["allowed"]]
    forbidden = [int(q) for q in rules["forbidden"]]
    sigma = np.array([int(rules["helicity"][q]) * hel[0] for q in allowed], float)  # the rule's helicity, ω-relative
    counter = hel[0] == -hel[1]
    ctx.computed("deviation", dev, "media.BicircularDriver.classical_field", fmt=".2g",
                 text=f"|E(t + T/3) − R(120°)E(t)| = {dev:.2g} of the peak")
    ctx.computed("allowed orders", tuple(allowed), "structured_light.bicircular_allowed_harmonics",
                 text="allowed orders = " + ", ".join(str(q) for q in allowed) + " (3n ± 1)")

    src = "media.BicircularDriver.classical_field"
    lim = 1.12 * scale
    ax_unit = unit
    names = ("t₁", "t₁ + T/3", "t₁ + 2T/3")
    rosette = Plot("rosette",
                   (curve(E[:, 0], E[:, 1], src, role="driver", label="E(t) over one period", anchor="rosette"),),
                   Axis("E_x" if ax_unit else "E_x / E₁", ax_unit, limits=(-lim, lim)),
                   Axis("E_y" if ax_unit else "E_y / E₁", ax_unit, limits=(-lim, lim)), aspect="equal",
                   marks=tuple(mark("arrow", (0.0, 0.0, float(e[0]), float(e[1])), nm, src, anchor="rosette",
                                    role="driver", style="solid") for e, nm in zip(tips, names)),
                   title="the field over one period", legend=False)
    srcr = "structured_light.bicircular_allowed_harmonics"
    series = [Series("bars", {"x": np.asarray(allowed, float), "y": sigma}, "harmonic", srcr,
                     label=lab("allowed: q = 3n ± 1", srcr, anchor="orders"))]
    if forbidden:
        series.append(Series("scatter", {"x": np.asarray(forbidden, float), "y": np.zeros(len(forbidden))}, "quiet",
                             srcr, label=lab("forbidden: q = 3n", srcr, anchor="orders")))
    orders = Plot("orders", tuple(series),
                  Axis("harmonic order q", limits=(0.3, q_max + 0.7), ticks=tuple((float(q), str(q))
                                                                                  for q in range(1, q_max + 1))),
                  Axis("helicity (+1 = the sense of ω)", limits=(-1.9, 1.9),
                       ticks=((-1.0, "−1"), (0.0, "0"), (1.0, "+1"))),
                  title="the allowed orders and their helicity")
    checks = (check("symmetry defect on the drawn period", dev, (0.0, 1e-6),
                    "function:media.BicircularDriver.classical_field"),
              verdict_check("counter-rotating components", "valid" if counter else "outside",
                            "model:the 3n ± 1 rule of counter-rotating ω and 2ω"))
    desc = (f"The bicircular field of counter-rotating ω and 2ω components (E₂/E₁ = {E2 / E1:.3g}, relative phase "
            f"{phi:.3g} rad) traced over one period in the middle of a {n_cycles:g}-cycle pulse: a three-lobed rosette "
            f"whose field at t₁, t₁ + T/3 and t₁ + 2T/3 is the same vector turned by 120° (to {dev:.1g} of its peak "
            f"over the period); its dynamical "
            f"symmetry allows the orders 3n ± 1, with the helicity of ω for 3n + 1 and of 2ω for 3n − 1, and forbids "
            f"3n.")
    return Drawn((rosette, orders), "classical counter-rotating ω and 2ω fields; the selection rule of their threefold "
                 "dynamical symmetry", desc, checks=checks, title="the bicircular rosette and its harmonics", ncols=2)


register_mechanism(MechanismView(
    name="bicircular_rosette", area=9, title="the bicircular rosette and its harmonics",
    applies_to=("media.BicircularDriver", "scenario:driver/bicircular"),
    computes_with=("media.BicircularDriver", "media.BicircularDriver.classical_field",
                   "structured_light.bicircular_allowed_harmonics"),
    builder=f"{_MOD}:bicircular_rosette",
    params=(ViewParam("E1", 0.04, unit="a.u.", bounds=(0.01, 0.08), symbol="E₁", sources=("E1",)),
            ViewParam("E2", 0.04, unit="a.u.", bounds=(0.01, 0.08), symbol="E₂", sources=("E2",)),
            ViewParam("field_ratio", 1.0, symbol="E₂/E₁", sources=("scenario:driver.params.field_ratio",)),
            ViewParam("omega", 0.057, unit="a.u.", bounds=(0.03, 0.08), symbol="ω",
                      sources=("omega", "scenario:driver.omega_au")),
            ViewParam("phi_rel", 0.0, unit="rad", symbol="relative phase",
                      sources=("phi_rel", "scenario:driver.params.relative_phase")),
            ViewParam("n_cycles", 6.0, bounds=(6.0, 10.0), symbol="cycles", sources=("scenario:driver.n_cycles",),
                      doc="6: a flat top of two cycles between the two-cycle ramps (4 cycles leave none)"),
            ViewParam("envelope", "flat", choices=("flat", "sin2"), sources=("envelope", "scenario:driver.params.envelope")),
            ViewParam("ramp_cycles", 2.0, symbol="ramp", unit="cycles",
                      sources=("ramp_cycles", "scenario:driver.params.ramp_cycles")),
            ViewParam("helicity", (1, -1), symbol="helicities", sources=("helicity",)),
            ViewParam("q_max", 13, bounds=(7, 19), symbol="orders to"),
            ViewParam("n_t", 361, symbol="samples")),
    validity=("function:media.BicircularDriver.classical_field",
              "model:the selection rule of the threefold dynamical symmetry (counter-rotating ω, 2ω)"),
    equations=(r"$\mathbf{E}(t) = E_1(\cos\omega t, \sin\omega t) + E_2(\cos(2\omega t - \varphi), -\sin(2\omega t - \varphi))$",
               r"$\mathbf{E}(t + T/3) = R(120^\circ)\,\mathbf{E}(t)$",
               r"$q = 3n \pm 1,\quad \sigma_q = \pm 1;\quad q = 3n\ \mathrm{forbidden}$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_bicircular_rosette_symmetry_and_orders", release="2.33.0",
    notebooks=('4.10', '9.2', '9.11'), cold_ms=1.0))


# ---------------------------------------------------------------------------------------------------------------------
# oam_conservation
# ---------------------------------------------------------------------------------------------------------------------

def _oam_comb(ctx: Context, state: Any, l_modes: Sequence[int], q: int) -> tuple[np.ndarray, np.ndarray]:
    """The OAM comb of harmonic ``q``: the orders L and their weights, from the normally ordered moments of the
    driver's Gaussian state (a lowest-order q-photon process; exact, no sampling)."""
    out = ctx.call("structured_light.harmonic_oam_spectrum", state, list(l_modes), q, ordering="normal")
    return np.asarray(out["L"], float), np.asarray(out["P"], float)


def oam_conservation(ctx: Context) -> Drawn:
    l_modes = tuple(int(v) for v in ctx["l_modes"])
    q = int(ctx["q"])
    orders = tuple(int(v) for v in ctx["orders"])
    vortex = ctx.fn("structured_light.coherent_vortex_state")
    if ctx.obj is not None:                                                # the driver's own state over its modes
        state = ctx.obj
        if int(state.n_modes) != len(l_modes):
            raise ValueError(f"oam_conservation: the state has {int(state.n_modes)} modes and l_modes names "
                             f"{len(l_modes)} charges")
        what, second, coh = "the driver's state", None, None
    else:
        n1, n2, second = float(ctx["n1"]), float(ctx["n2"]), str(ctx["second"])
        coh = vortex([np.sqrt(n1), np.sqrt(n2)])
        if second == "bsv":
            vac = ctx.fn("gaussian_multimode.MultimodeGaussianState.vacuum")(2)
            S = ctx.call("gaussian_multimode.squeezer_symplectic", [0.0, float(np.arcsinh(np.sqrt(n2)))])
            state = ctx.method(ctx.method(vac, "apply_symplectic")(S), "displace")([np.sqrt(n1), 0.0])
            what = f"a coherent ℓ = {l_modes[0]:+d} vortex (n̄ = {n1:g}) with BSV in ℓ = {l_modes[1]:+d} (n̄ = {n2:g})"
        else:
            state = coh
            what = f"coherent vortices ℓ = {l_modes[0]:+d}, {l_modes[1]:+d} (n̄ = {n1:g}, {n2:g})"
    nbar = np.asarray(ctx.method(state, "mean_photon_numbers")(), float)
    ctx.computed("n̄ per mode", tuple(float(v) for v in nbar), "gaussian_multimode.MultimodeGaussianState.mean_photon_numbers",
                 fmt=".3g")

    # one vortex: each harmonic carries q ℓ
    single = vortex([np.sqrt(float(nbar[0]))])
    src = "structured_light.harmonic_oam_spectrum"
    rule = ctx.fn("structured_light.vortex_hhg_oam")
    xs, ys, marks = [], [], []
    for qq in orders:
        Lq, Pq = _oam_comb(ctx, single, (l_modes[0],), qq)
        xs += list(Lq)
        ys += list(Pq)
        lq = int(rule(qq, l_modes[0]))
        marks.append(mark("text", (float(lq) - 0.42, 1.12), f"H{qq}", "structured_light.vortex_hhg_oam",
                          anchor="single"))
    # room right of the last bar for its label to start at it, as the others do
    lo, hi = min(min(xs), 0.0) - 1.0, max(xs) + 1.6
    one = Plot("single", (Series("bars", {"x": np.asarray(xs, float), "y": np.asarray(ys, float),
                                          "width": np.full(len(xs), 0.6)}, "harmonic", src,
                                 label=lab(f"one ℓ = {l_modes[0]:+d} vortex", src, anchor="single")),),
               Axis("OAM L of the harmonic photon", limits=(lo, hi)),
               Axis("P(L)", limits=(0.0, 1.3)), marks=tuple(marks),
               title="one vortex: harmonic q carries qℓ", legend=False)

    # the comb of harmonic q from the driver's modes, exactly
    L, P = _oam_comb(ctx, state, l_modes, q)
    series = []
    compare = coh is not None and second == "bsv"
    if compare:
        Lc, Pc = _oam_comb(ctx, coh, l_modes, q)
        series.append(Series("bars", {"x": Lc, "y": Pc, "width": np.full(Lc.size, 0.8)}, "quiet", src,
                             label=lab(f"coherent ℓ₂ (n̄₂ = {float(nbar[1]):.3g})", src, anchor="comb"),
                             style="dashed"))
    series.append(Series("bars", {"x": L, "y": P, "width": np.full(L.size, 0.45)}, "harmonic", src,
                         label=lab("BSV ℓ₂" if compare else f"H{q}", src, anchor="comb")))
    positive = [v for ser in series for v in np.asarray(ser.data["y"], float) if v > 0]
    floor = 0.3 * min(positive) if positive else 1e-6
    lq = int(rule(q, l_modes[0]))
    far = float(P[0])
    ctx.computed(f"P(L = {int(L[0])})", far, src, fmt=".3g")
    comb = Plot("comb", tuple(series), Axis("OAM L of the harmonic photon",
                                            limits=(float(L.min()) - 1.0, float(L.max()) + 1.0)),
                Axis("P(L)", scale="log", limits=(floor, 10.0)),
                marks=(mark("vline", (float(lq),), f"qℓ₁ = {lq}", "structured_light.vortex_hhg_oam", anchor="comb",
                            role="quiet"),),
                title=f"two modes: the comb of H{q}", legend=compare)
    ref = ", beside the comb of a coherent second mode of the same n̄₂ (grey)" if compare else ""
    desc = (f"Orbital angular momentum of harmonics from {what}: a single vortex hands each harmonic q the charge qℓ "
            f"(conservation of OAM over the q absorbed photons), and two modes give harmonic {q} a comb over the photon "
            f"partitions L = Σ n_m ℓ_m, weighed with the normally ordered moments of the driver's state{ref}.")
    return Drawn((one, comb), "lowest-order q-photon process: the harmonic field (Σ a_m u_m)^q, each photon partition "
                 "weighed with the normally ordered moment ⟨Π_m a_m†^n_m a_m^n_m⟩ of the driver's Gaussian state "
                 "(exact by Wick's theorem; a vacuum mode takes no share)", desc,
                 checks=(deviation_check(f"|Σ P(L) − 1| of H{q}", float(np.sum(P)), 1.0, 1e-9, src),),
                 title="orbital angular momentum of harmonics", ncols=2)


register_mechanism(MechanismView(
    name="oam_conservation", area=9, title="orbital angular momentum of harmonics",
    applies_to=("gaussian_multimode.MultimodeGaussianState",),
    computes_with=("structured_light.harmonic_oam_spectrum", "structured_light.vortex_hhg_oam",
                   "structured_light.coherent_vortex_state", "gaussian_multimode.squeezer_symplectic",
                   "gaussian_multimode.MultimodeGaussianState.vacuum",
                   "gaussian_multimode.MultimodeGaussianState.apply_symplectic",
                   "gaussian_multimode.MultimodeGaussianState.displace",
                   "gaussian_multimode.MultimodeGaussianState.mean_photon_numbers"),
    builder=f"{_MOD}:oam_conservation",
    params=(ViewParam("l_modes", (1, -1), symbol="ℓ of the modes"),
            ViewParam("q", 3, bounds=(2, 5), symbol="harmonic q"),
            ViewParam("n1", 36.0, bounds=(9.0, 64.0), symbol="n̄₁"),
            ViewParam("n2", 9.0, bounds=(1.0, 16.0), symbol="n̄₂"),
            ViewParam("second", "bsv", choices=("bsv", "coherent"), symbol="second mode"),
            ViewParam("orders", (3, 5, 7), symbol="single-vortex orders")),
    validity=("model:lowest-order q-photon process, normally ordered moments of the driver's Gaussian state",),
    equations=(r"$\ell_q = q\,\ell$", r"$L = \sum_m n_m \ell_m,\quad \sum_m n_m = q$",
               r"$P(L) \propto \binom{q}{n_1, n_2}^2 \langle a_1^{\dagger n_1} a_2^{\dagger n_2} a_1^{n_1} a_2^{n_2}\rangle$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_oam_conservation_single_vortex", release="2.33.0",
    notebooks=('9.5',), cold_ms=15.0))


# ---------------------------------------------------------------------------------------------------------------------
# polarization_map
# ---------------------------------------------------------------------------------------------------------------------

def _ellipses(x: np.ndarray, y: np.ndarray, psi: np.ndarray, chi: np.ndarray, a: float,
              n: int = 20) -> dict[str, np.ndarray]:
    """Closed outlines of polarization ellipses (orientation ``psi``, ellipticity angle ``chi``, semi-major ``a``)
    centred on (x, y), as segments; ``n = 1`` draws a linear polarization as its one line."""
    th = np.array([np.pi, 0.0]) if n == 1 else np.linspace(0.0, 2.0 * np.pi, n + 1)
    u = a * np.cos(th)[None, :]
    v = a * np.tan(chi)[:, None] * np.sin(th)[None, :]
    c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
    X = x[:, None] + c * u - s * v
    Y = y[:, None] + s * u + c * v
    return {"x0": X[:, :-1].ravel(), "y0": Y[:, :-1].ravel(), "x1": X[:, 1:].ravel(), "y1": Y[:, 1:].ravel()}


def polarization_map(ctx: Context) -> Drawn:
    extent, n, w0 = float(ctx["extent"]), int(ctx["n_map"]), float(ctx["w0"])
    smap = ctx.fn("structured_light.stokes_map")
    if ctx.obj is not None:                                       # a two-mode Gaussian state on (H, l+), (V, l-)
        # the charges only here: a kind= map does not use them
        l_modes = tuple(int(v) for v in ctx["l_modes"])
        m = smap(ctx.obj, l_modes, extent=extent, n=n, w0=w0)
        ref = ctx.call("structured_light.vector_beam_stokes", ctx.obj)
        total = float(ref["S0"])
        what = f"a two-mode state on (H, ℓ = {l_modes[0]:+d}) and (V, ℓ = {l_modes[1]:+d})"
        ctx.computed("∫s₁ / S₁", m["integral"]["S1"] / ref["S1"] if ref["S1"] else 0.0, "structured_light.stokes_map",
                     fmt=".4g")
    else:
        kind = str(ctx["kind"])
        m = smap(kind=kind, extent=extent, n=n, w0=w0)
        comps = ctx.call("structured_light.vector_beam_decomposition", kind)["components"]
        total = float(sum(c["weight"] for c in comps))
        ws = {round(float(c["weight"]), 12) for c in comps}
        dphi = float(comps[-1].get("phase", 0.0)) - float(comps[0].get("phase", 0.0)) if len(comps) == 2 else None
        turns = None if dphi is None else float(np.angle(np.exp(1j * dphi))) / np.pi
        rel = ("" if turns is None else ", in phase" if abs(turns) < 1e-12
               else ", relative phase π" if abs(abs(turns) - 1.0) < 1e-12 else f", relative phase {turns:.3g}π")
        art = "an" if kind[:1] in "aeiou" else "a"
        what = (f"{art} {kind} vector beam (" + " and ".join(f"σ = {c['sigma']:+d} in ℓ = {c['l']:+d}" for c in comps)
                + (", equal weights" if len(ws) == 1 else "") + rel + ")")
    s0 = np.asarray(m["s0"], float)
    held = float(m["integral"]["S0"]) / total if total > 0 else 0.0
    ctx.computed("∫s₀ / S₀", held, "structured_light.stokes_map", fmt=".4f",
                 text=f"the grid's Riemann sum holds {100 * held:.2f} % of the power")
    xs, ys = np.asarray(m["x"], float), np.asarray(m["y"], float)
    step = max(1, (n - 1) // (int(ctx["n_ellipses"]) - 1))
    idx = np.arange(0, n, step)
    X, Y = np.meshgrid(xs[idx], ys[idx])
    sub = np.ix_(idx, idx)
    keep = s0[sub] > float(ctx["threshold"]) * float(s0.max())
    psi, chi = np.asarray(m["psi"], float)[sub][keep], np.asarray(m["chi"], float)[sub][keep]
    px, py = X[keep], Y[keep]
    a = 0.42 * float(xs[idx[1]] - xs[idx[0]]) if idx.size > 1 else 0.2
    src = "structured_light.stokes_map"
    series = [Series("image", {"x": xs, "y": ys, "z": s0 / max(float(s0.max()), 1e-300)}, "ink", src,
                     cmap="sequential")]
    tol = 1e-3
    kinds = 0
    kinds_drawn: tuple[tuple[np.ndarray, str, LineStyle], ...] = (
        (np.abs(chi) <= tol, "linear", "solid"), (chi > tol, "s₃ > 0", "solid"), (chi < -tol, "s₃ < 0", "dashed"))
    for sel, label, style in kinds_drawn:
        if np.any(sel):
            kinds += 1
            series.append(Series("segments", _ellipses(px[sel], py[sel], psi[sel], chi[sel], a,
                                                       n=1 if label == "linear" else 12), "ink", src,
                                 label=lab(label, src, anchor="map"), style=style))
    all_linear = bool(np.all(np.abs(chi) <= tol))
    plot = Plot("map", tuple(series), Axis("x", "w₀", limits=(-extent, extent)), Axis("y", "w₀", limits=(-extent, extent)),
                aspect="equal", title="polarization ellipses on the intensity"
                + (": linear everywhere" if all_linear else ""), colorbar="intensity s₀ / max",
                legend=kinds > 1)
    dop = np.asarray(m["dop"], float)[sub][keep]
    lo_dop, hi_dop = float(np.nanmin(dop)), float(np.nanmax(dop))
    dop_text = (f"degree of polarization {hi_dop:.3g} wherever drawn" if abs(hi_dop - lo_dop) < 5e-4
                else f"degree of polarization {lo_dop:.3g}–{hi_dop:.3g} where drawn")
    checks = (check("power missing from the grid's sum", 1.0 - held, (0.0, 0.01),
                    "function:structured_light.stokes_map"),)
    desc = (f"The local polarization of {what}, as ellipses on the beam's intensity across ±{extent:g} w₀"
            + (", linear everywhere" if all_linear else "") + ": "
            f"orientation ½ atan2(s₂, s₁) and ellipticity ½ asin(s₃/|s|) from the local Stokes parameters "
            f"({dop_text}); the grid's Riemann sum holds {100 * held:.2f} % of the beam's S₀.")
    return Drawn((plot,), "local Stokes parameters of Laguerre–Gauss modes at the waist (paraxial, z = 0)", desc,
                 checks=checks, title="the polarization across a vector beam", ncols=1)


register_mechanism(MechanismView(
    name="polarization_map", area=9, title="the polarization across a vector beam",
    applies_to=("gaussian_multimode.MultimodeGaussianState",),
    computes_with=("structured_light.stokes_map", "structured_light.vector_beam_stokes",
                   "structured_light.vector_beam_decomposition"),
    builder=f"{_MOD}:polarization_map",
    params=(ViewParam("kind", "radial", choices=("radial", "azimuthal"), symbol="beam"),
            ViewParam("l_modes", (1, -1), symbol="ℓ of (H, V)"),
            ViewParam("extent", 2.0, unit="w₀", bounds=(1.8, 3.0), symbol="half-width"),
            ViewParam("w0", 1.0, symbol="w₀"),
            ViewParam("n_map", 81, symbol="map points per axis"), ViewParam("n_ellipses", 11, symbol="ellipses per axis"),
            ViewParam("threshold", 0.08, symbol="drawn above intensity")),
    validity=("function:structured_light.stokes_map", "model:paraxial Laguerre–Gauss modes at the waist"),
    equations=(r"$s_0 = |E_H|^2 + |E_V|^2,\quad s_1 = |E_H|^2 - |E_V|^2,\quad s_2 + i s_3 = 2E_H^{*}E_V$",
               r"$\psi = \frac{1}{2}\,\mathrm{atan2}(s_2, s_1),\quad \chi = \frac{1}{2}\arcsin(s_3/|\mathbf{s}|)$",
               r"$\int s_0\,dA = S_0,\quad \int s_1\,dA = S_1$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_polarization_map_integrates_to_the_modes", release="2.33.0",
    notebooks=("9.6",), cold_ms=3.0))
