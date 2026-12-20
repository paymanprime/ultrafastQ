# SPDX-License-Identifier: MIT
"""Area 6, strong-field quantum optics: the three-step model, short and long quantum orbits, photoelectron momenta with
and without the Coulomb tail, ground-state depletion in a pulse and electron counting at a metal tip."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..scene import Axis, Check, Label, Mark, Plot, Series
from .panels import curve, lab, mark, pn_panel, return_map_panel
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import check, verdict_check

_MOD = "ultrafastq.viz.mechanisms.a06_strong_field"
_HARTREE_EV = 27.211386245988
_AU_FS = 2.4188843265857e-2

#: the rates of semiclassical.ground_state_survival, by name (adk_rate_absolute is the hydrogen-like 1s formula)
_RATE_NAMES = {"adk": "the ADK rate of a hydrogen-like 1s state (n* = 1)",
               "adk_cycle": "the cycle-averaged ADK rate of a hydrogen-like 1s state (n* = 1)",
               "exact_static": "hydrogen's exact static rates",
               "ppt_exact": "hydrogen's exact static rates with the PPT nonadiabatic factor"}
_RATE_SHORT = {"adk": "ADK, 1s-like", "adk_cycle": "cycle-averaged ADK, 1s-like", "exact_static": "exact static",
               "ppt_exact": "exact static × PPT"}

#: the classical return map depends on nothing; a view computes it once per process (passed to the orbit search)
_RETURN_MAP: list[Any] = []


def _return_map(ctx: Context) -> Any:
    fn = ctx.fn("semiclassical.classical_return_map")
    if not _RETURN_MAP:
        _RETURN_MAP.append(fn())
    return _RETURN_MAP[0]


def _field(ctx: Context) -> float:
    return float(ctx.call("utils.intensity_wcm2_to_E0_au", float(ctx["intensity_wcm2"])))


_I_SPEC = ViewParam("intensity_wcm2", 1.5e14, unit="W/cm²", bounds=(0.8e14, 2.5e14), symbol="I",
                    sources=("scenario:driver.mean_intensity_wcm2",))
_W_SPEC = ViewParam("omega", 0.057, unit="a.u.", bounds=(0.04, 0.08), symbol="ω", sources=("scenario:driver.omega_au",))


# ---------------------------------------------------------------------------------------------------------------------
# three_step
# ---------------------------------------------------------------------------------------------------------------------

def _soft_core_bsi(Ip: float, Z: float, a: float) -> float:
    """The barrier-suppression field of the soft-core potential −Z/√(x² + a²): the field F at which the top of
    −Z/√(x² + a²) − F x (x > 0) falls to −Ip (numerically; Ip²/4Z for a = 0)."""
    from scipy.optimize import brentq

    def top(F: float) -> float:
        # the top lies where Z x/(x² + a²)^(3/2) = F, beyond the force's maximum at x = a/√2
        xb = brentq(lambda x: Z * x / (x * x + a * a) ** 1.5 - F, a / np.sqrt(2.0), 1e4)
        return float(-Z / np.sqrt(xb * xb + a * a) - F * xb)

    f_max = Z * (a / np.sqrt(2.0)) / (1.5 * a * a) ** 1.5          # the largest force: above it no barrier is left
    return float(brentq(lambda F: top(F) + Ip, 1e-6, f_max * (1.0 - 1e-9)))


def _branch_marks(phase: np.ndarray, e: np.ndarray, k_max: int) -> tuple[Mark, ...]:
    """The names of the two branches of a return map, beside them: "long" over the births before the maximum,
    "short" over those after it."""
    out = []
    for name, sel in (("long", slice(0, k_max)), ("short", slice(k_max + 1, None))):
        ph, en = np.asarray(phase[sel], float), np.asarray(e[sel], float)
        ok = np.isfinite(en) & (en > 0)
        if int(ok.sum()) < 3:
            continue
        k = int(np.flatnonzero(ok)[int(ok.sum()) // 2])
        # beside the branch, on its open side: the long branch rises steeply, so its name stands to its left
        at = (float(ph[k]) - 0.12, float(en[k]) + 0.4) if name == "long" else (float(ph[k]) + 0.05, float(en[k]) + 0.35)
        out.append(mark("text", at, name, "semiclassical.classical_trajectories", anchor="return", role="electron",
                        style="solid"))
    return tuple(out)


def three_step(ctx: Context) -> Drawn:
    omega, Ip, Z = float(ctx["omega"]), float(ctx["Ip"]), float(ctx["Z"])
    a = float(ctx["soft_core"])
    E0 = _field(ctx)
    Up = float(ctx.call("semiclassical.ponderomotive_energy", E0, omega))
    ct = ctx.call("semiclassical.classical_trajectories", E0, omega, int(ctx["n_phases"]), int(ctx["n_t"]))
    phase = np.asarray(ct["phase"], float)
    eret = np.asarray(ct["return_energy"], float)
    ecut = float(ctx.call("semiclassical.cutoff_energy", Ip, E0, omega))
    gamma = float(ctx.call("semiclassical.qadk.keldysh_parameter", E0, omega, Ip))
    f_bsi = float(ctx.call("strong_field.barrier_suppression_field", Ip, Z))
    if a > 0.0:                    # a soft-core atom (TDSEAtom1D): its own barrier
        f_bsi = _soft_core_bsi(Ip, Z, a)
        ctx.computed("F_BSI", f_bsi, "strong_field.orbits.field_bent_potential", unit="a.u.", fmt=".4g",
                     text=f"barrier suppression of the soft-core potential F_BSI = {f_bsi:.4g} a.u. "
                          f"(Coulomb: Ip²/4Z = {Ip * Ip / (4.0 * Z):.4g} a.u.)")
    x_par = float(ctx.call("strong_field.orbits.parabolic_exit", E0, Ip, Z)) if a == 0.0 else float("nan")
    emax = float(np.nanmax(eret))
    k_max = int(np.nanargmax(eret))
    n_ph, n_t = int(ctx["n_phases"]), int(ctx["n_t"])
    ctx.computed("Up", Up * _HARTREE_EV, "semiclassical.ponderomotive_energy", unit="eV")
    ctx.computed("E_cut", ecut * _HARTREE_EV, "semiclassical.cutoff_energy", unit="eV",
                 text=f"E_cut = Ip + 3.17 Up = {ecut * _HARTREE_EV:.4g} eV")
    ctx.computed("max E_ret", emax / Up, "semiclassical.classical_trajectories", unit="Up", fmt=".3f",
                 text=f"max E_ret = {emax / Up:.3f} Up ({n_ph} phases × {n_t} steps)")
    ctx.computed("γ", gamma, "semiclassical.qadk.keldysh_parameter", fmt=".3f")

    # the potential bent by the field at its peak, the bound level and the tunnel exit, on the field's axis: the field
    # points along +x, so the electron (charge −1) leaves towards −x, where the trajectories below go too. The exit is
    # where the bound level meets the drawn barrier (the outer root of V(x) = −Ip on this cut); the exit of the
    # separated problem in parabolic coordinates, which the Coulomb orbits start from, is printed beside it
    x_b = float(np.sqrt(Z / E0))
    vcut = ctx.fn("strong_field.orbits.field_bent_potential")
    x_e = float("nan")
    if E0 < f_bsi:
        from scipy.optimize import brentq
        x_e = float(brentq(lambda d: float(vcut(d, E0, Z, a)) + Ip, x_b, 10.0 * Ip / E0, xtol=1e-12))
        where = (f"parabolic coordinates {x_par:.3g}, " if a == 0.0 else "")
        ctx.computed("x_e", x_e, "strong_field.orbits.field_bent_potential", unit="a.u.", fmt=".3g",
                     text=f"tunnel exit {x_e:.3g} a.u. on this cut ({where}triangular barrier Ip/E0 {Ip / E0:.3g})")
    reach = x_e if np.isfinite(x_e) else x_par if np.isfinite(x_par) else 2.0 * x_b
    xf = np.linspace(-max(1.7 * reach, 3.0 * x_b), 2.0 * x_b, 700)
    V = np.asarray(ctx.call("strong_field.orbits.field_bent_potential", -xf, E0, Z, a), float) * _HARTREE_EV
    Vfree = np.asarray(ctx.call("strong_field.orbits.field_bent_potential", -xf, 0.0, Z, a), float) * _HARTREE_EV
    lo = -1.9 * Ip * _HARTREE_EV
    hi = 0.9 * Ip * _HARTREE_EV
    ip_ev = Ip * _HARTREE_EV
    wall = xf[(xf > 0) & (V >= -ip_ev)]
    x_wall = float(wall.min()) if wall.size else float(xf[-1])
    pot = Plot("potential",
               (curve(xf, np.clip(V, lo, hi), "strong_field.orbits.field_bent_potential", role="matter_line",
                      label="V(x) + E0·x" if a == 0.0 else f"soft core a = {a:.3g}: V(x) + E0·x", anchor="potential"),
                curve(xf, np.clip(Vfree, lo, hi), "strong_field.orbits.field_bent_potential", role="quiet",
                      label="without the field", style="dashed", anchor="potential"),
                curve([-reach, x_wall], [-ip_ev, -ip_ev], "strong_field.orbits.field_bent_potential", role="electron",
                      label=f"bound level −Ip = {-ip_ev:.2f} eV", style="dotted", anchor="potential")),
               Axis("x along the field", "a.u."), Axis("energy", "eV", limits=(lo, hi)),
               marks=((mark("point", (-x_e, -ip_ev), "tunnel exit",
                            "strong_field.orbits.field_bent_potential", anchor="potential", role="electron",
                            style="solid"),) if np.isfinite(x_e) else ()),
               title="the potential bent by the field at its peak", legend=True)

    ret = return_map_panel("return", phase, eret / Up, "semiclassical.classical_trajectories",
                           cutoff=(float((ecut - Ip) / Up), "semiclassical.cutoff_energy"),
                           title="return energy against birth phase")
    ret = Plot(ret.id, ret.series, ret.x, Axis("E_ret / U_p", limits=(0.0, 4.0)),
               # the computed maximum over the births, and the two branches it divides: births before it return
               # late (long), births after it early (short)
               marks=ret.marks + (mark("point", (phase[k_max], emax / Up), "computed maximum",
                                       "semiclassical.classical_trajectories", anchor="return", role="electron",
                                       style="solid"),) + _branch_marks(phase, eret / Up, k_max),
               title=ret.title, span=1)

    # paths of every k-th returning electron over one and a half cycles, coloured by its return energy
    T = 2.0 * np.pi / omega
    t = np.linspace(0.0, 1.55 * T, int(ctx["n_path_t"]))
    returning = np.flatnonzero(np.isfinite(eret) & (eret > 0.02 * Up))
    step = max(1, returning.size // int(ctx["n_paths"]))
    sel = returning[::step][: int(ctx["n_paths"])]
    paths = ctx.call("semiclassical.classical_paths", E0, omega, phase[sel], t)
    x0s, y0s, x1s, y1s, cs = [], [], [], [], []
    for row, i in enumerate(sel):
        k_ret = int(paths["return_index"][row])
        xs = np.asarray(paths["x"][row], float)
        stop = k_ret if k_ret > 0 else xs.size - 1
        ok = np.flatnonzero(np.isfinite(xs[: stop + 1]))
        if ok.size < 2:
            continue
        tt, xx = t[ok] / T, xs[ok]
        x0s.append(tt[:-1])
        y0s.append(xx[:-1])
        x1s.append(tt[1:])
        y1s.append(xx[1:])
        cs.append(np.full(tt.size - 1, eret[i] / Up))
    seg = Series("segments", {"x0": np.concatenate(x0s), "y0": np.concatenate(y0s), "x1": np.concatenate(x1s),
                              "y1": np.concatenate(y1s), "c": np.concatenate(cs)}, "electron",
                 "semiclassical.classical_paths", cmap="sequential")
    traj = Plot("paths", (seg,), Axis("time t / T (field maximum at t = 0)"), Axis("x along the field", "a.u."),
                marks=(mark("hline", (0.0,), "the nucleus", "semiclassical.classical_paths", anchor="paths",
                            role="quiet"),),
                title=f"{len(cs)} of the {int(ctx['n_phases'])} trajectories, coloured by their return energy",
                colorbar="E_ret / U_p", span=2, legend=False)

    checks = (check("Keldysh γ", gamma, (0.0, 1.0), "function:semiclassical.qadk.keldysh_parameter"),
              check("E0 / F_BSI", E0 / f_bsi, (0.0, 1.0), "function:strong_field.barrier_suppression_field"))
    exit_text = (f"with the tunnel exit {x_e:.3g} a.u. from the nucleus against the field, where the bound level meets "
                 f"the barrier" + (f" ({x_par:.3g} a.u. in parabolic coordinates)" if a == 0.0 else "")
                 if np.isfinite(x_e) else "above the barrier, so that no tunnel exit exists")
    if a > 0.0:
        exit_text = f"(the soft-core potential of a = {a:.3g}) " + exit_text
    desc = (f"The three-step model at {float(ctx['intensity_wcm2']):.3g} W/cm² and ω = {omega:g} a.u. on "
            f"Ip = {Ip * _HARTREE_EV:.2f} eV: the potential bent by the peak field {exit_text}, "
            f"the return energies of {n_ph} classical trajectories against their birth phase with the "
            f"maximum {emax / Up:.3f} U_p on that grid against the cutoff law Ip + 3.17 Up = {ecut * _HARTREE_EV:.2f} "
            f"eV, and {len(cs)} of the paths coloured by their return energy; Keldysh γ = {gamma:.3f}.")
    return Drawn((pot, ret, traj), "classical three-step model: E0 cos ωt, electrons born at rest at the origin, "
                 "no Coulomb force", desc, checks=checks, title="the three-step model", ncols=2)


register_mechanism(MechanismView(
    name="three_step", area=6, title="the three-step model",
    applies_to=("media.GasJet", "media.TDSEAtom1D", "media.TDSEAtom3D", "scenario:target/atom/*"),
    computes_with=("utils.intensity_wcm2_to_E0_au", "semiclassical.ponderomotive_energy",
                   "semiclassical.classical_trajectories", "semiclassical.cutoff_energy",
                   "semiclassical.qadk.keldysh_parameter", "strong_field.barrier_suppression_field",
                   "strong_field.orbits.parabolic_exit", "strong_field.orbits.field_bent_potential",
                   "semiclassical.classical_paths"),
    builder=f"{_MOD}:three_step",
    params=(_I_SPEC, _W_SPEC,
            ViewParam("Ip", 0.579, unit="eV", factor=_HARTREE_EV, bounds=(0.4, 0.9), symbol="Ip",
                      sources=("Ip", "scenario:target.Ip")),
            ViewParam("Z", 1.0, bounds=(1.0, 1.0), symbol="Z", doc="the charge the electron leaves behind",
                      sources=("Z",)),
            ViewParam("soft_core", 0.0, unit="a.u.", bounds=(0.0, 0.0), symbol="a", sources=("soft_core_a",),
                      doc="the soft-core length of the atom's potential −Z/√(x² + a²) (TDSEAtom1D's soft_core_a); "
                          "0, the Coulomb potential"),
            ViewParam("n_phases", 200, symbol="birth phases"), ViewParam("n_t", 2000, symbol="steps per trajectory"),
            ViewParam("n_paths", 16, symbol="paths drawn"), ViewParam("n_path_t", 96, symbol="path samples")),
    validity=("function:semiclassical.qadk.keldysh_parameter", "function:strong_field.barrier_suppression_field",
              "model:classical three-step model, monochromatic field, no Coulomb force"),
    equations=(r"$x(t) = \frac{E_0}{\omega^2}(\cos\omega t - \cos\omega t_0) + \frac{E_0}{\omega}\sin(\omega t_0)\,(t - t_0)$",
               r"$E_{\rm cut} = I_p + 3.17\,U_p,\quad U_p = E_0^2/4\omega^2$",
               r"$V(x) = -Z/|x| + E_0 x\ (x\ {\rm along\ the\ field}),\quad \gamma = \omega\sqrt{2I_p}/E_0$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_three_step_cutoff", release="2.33.0", notebooks=('0.1', '0.8', '0.15', '2.1', '3.1', '6.1', '6.6', '10.2'),
    cold_ms=60.0))


# ---------------------------------------------------------------------------------------------------------------------
# quantum_orbits
# ---------------------------------------------------------------------------------------------------------------------

def quantum_orbits(ctx: Context) -> Drawn:
    omega, Ip = float(ctx["omega"]), float(ctx["Ip"])
    E0 = _field(ctx)
    Up = float(ctx.call("semiclassical.ponderomotive_energy", E0, omega))
    rmap = _return_map(ctx)
    cc = ctx.call("semiclassical.complex_cutoff", E0, omega, Ip, rmap=rmap)
    q_c = float(cc["order_c"].real)
    q_cl = float((Ip + 3.17 * Up) / omega)
    q_lo = float((Ip + float(ctx["low_up"]) * Up) / omega)
    orders = np.arange(np.ceil(q_lo * 10) / 10, q_c + float(ctx["beyond"]), 0.1)
    pair = ctx.call("semiclassical.pair_orbits", E0, omega, Ip, orders, rmap=rmap)
    idx = np.asarray(pair["index"])
    s, lg = pair["short"], pair["long"]
    ok_s, ok_l = np.asarray(s["ok"])[idx], np.asarray(lg["ok"])[idx]
    plateau = orders < q_c
    conv = float(np.mean(ok_s[plateau] & ok_l[plateau])) if plateau.any() else 0.0
    ts_i, ts_r = np.asarray(s["t_ion"])[idx] * omega, np.asarray(s["t_rec"])[idx] * omega
    tl_i, tl_r = np.asarray(lg["t_ion"])[idx] * omega, np.asarray(lg["t_rec"])[idx] * omega
    gap = np.abs(ts_r - tl_r)
    k_min = int(np.nanargmin(np.where(ok_s & ok_l, gap, np.nan)))
    ctx.computed("Re q_c", q_c, "semiclassical.complex_cutoff", fmt=".4f",
                 text=f"quantum cutoff Re q_c = {q_c:.3f} (classical q_cl = {q_cl:.2f})")
    ctx.computed("Im q_c", float(cc["order_c"].imag), "semiclassical.complex_cutoff", fmt=".3f")
    ctx.computed("closest approach", float(orders[k_min]), "semiclassical.pair_orbits", fmt=".2f",
                 text=f"saddles closest at q = {orders[k_min]:.2f}")
    src = "semiclassical.pair_orbits"
    times = Plot("times",
                 # each orbit by one entry: its birth (the lower curve) and its return (the upper)
                 (curve(orders, ts_i.real, src, role="electron", label="short", anchor="times"),
                  curve(orders, ts_r.real, src, role="electron", label=None, anchor="times", weight="thin"),
                  curve(orders, tl_i.real, src, role="quiet", label="long", style="dashed", anchor="times"),
                  curve(orders, tl_r.real, src, role="quiet", label=None, style="dashed", anchor="times")),
                 Axis("harmonic order q"), Axis("Re ωt (rad)"),
                 marks=(mark("vline", (q_cl,), f"q_cl {q_cl:.1f}", "semiclassical.cutoff_energy",
                             anchor="times", role="quiet"),
                        mark("vline", (q_c,), f"Re q_c {q_c:.2f}", "semiclassical.complex_cutoff",
                             anchor="times", role="electron")),
                 title="birth and return times")
    comp = Plot("complex",
                (curve(orders, ts_i.imag, src, role="electron", label="short: Im ωt′ (tunnelling)", anchor="complex"),
                 curve(orders, tl_i.imag, src, role="quiet", label="long: Im ωt′", style="dashed", anchor="complex"),
                 curve(orders, gap, src, role="ink", label="|ω(t_ret,short − t_ret,long)|", style="dotted",
                       anchor="complex")),
                Axis("harmonic order q"), Axis("in units of 1/ω"),
                marks=(mark("point", (float(orders[k_min]), float(gap[k_min])), f"closest at q = {orders[k_min]:.2f}",
                            src, anchor="complex", role="electron", style="solid"),
                       mark("vline", (q_c,), f"Re q_c = {q_c:.2f}", "semiclassical.complex_cutoff", anchor="complex",
                            role="electron")),
                title="the saddles never meet on the real axis")
    r_up = Up / omega
    sp = (f"{r_up:.3g} ≫ 1" if r_up >= 10.0 else f"{r_up:.3g}, not ≫ 1" if r_up >= 1.0 else f"{r_up:.3g} < 1")
    checks = (check("plateau orders converged", conv, (1.0, 1.0), "function:semiclassical.pair_orbits"),
              verdict_check("U_p/ω", sp, "model:stationary phase needs U_p/ω ≫ 1 (inside from 10, edge from 1)",
                            {f"{r_up:.3g} ≫ 1": "inside", f"{r_up:.3g}, not ≫ 1": "edge",
                             f"{r_up:.3g} < 1": "outside"}))
    desc = (f"Short and long quantum orbits of Lewenstein's SFA at {float(ctx['intensity_wcm2']):.3g} W/cm², "
            f"ω = {omega:g} a.u., Ip = {Ip * _HARTREE_EV:.2f} eV: their birth and return times against the harmonic "
            f"order and their complex parts; the two saddles come closest at q = {orders[k_min]:.2f}, at the quantum "
            f"cutoff Re q_c = {q_c:.3f} of complex_cutoff, beyond the classical {q_cl:.2f}; "
            f"{100 * conv:.0f} % of the plateau orders converged.")
    return Drawn((times, comp), "saddle points of Lewenstein's SFA (stationary phase), monochromatic field; beyond "
                 "Re q_c one saddle decays and the other grows, and only the decaying one contributes", desc,
                 checks=checks, title="short and long quantum orbits", ncols=2)


register_mechanism(MechanismView(
    name="quantum_orbits", area=6, title="short and long quantum orbits",
    applies_to=("media.GasJet", "scenario:target/atom/sfa"),
    computes_with=("utils.intensity_wcm2_to_E0_au", "semiclassical.ponderomotive_energy",
                   "semiclassical.classical_return_map", "semiclassical.complex_cutoff", "semiclassical.pair_orbits",
                   "semiclassical.cutoff_energy"),
    builder=f"{_MOD}:quantum_orbits",
    params=(ViewParam("intensity_wcm2", 1.0e14, unit="W/cm²", bounds=(0.8e14, 2.0e14), symbol="I",
                      sources=("scenario:driver.mean_intensity_wcm2",)),
            _W_SPEC,
            ViewParam("Ip", 0.5, unit="eV", factor=_HARTREE_EV, bounds=(0.4, 0.9), symbol="Ip",
                      sources=("Ip", "scenario:target.Ip")),
            ViewParam("low_up", 0.6, symbol="from return energy", unit="U_p"),
            ViewParam("beyond", 5.0, symbol="orders beyond Re q_c")),
    validity=("function:semiclassical.pair_orbits", "model:stationary phase of the SFA; U_p/ω ≫ 1"),
    equations=(r"$\frac{1}{2}[p + A(t')]^2 + I_p = 0,\quad \frac{1}{2}[p + A(t)]^2 + I_p = q\omega$",
               r"$p\,(t - t') + \alpha(t) - \alpha(t') = 0$",
               r"$\det S''(q_c) = 0:\ {\rm Re}\,q_c\,\omega = I_p F(I_p/U_p) + 3.17\,U_p$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_quantum_orbits_closest_at_the_quantum_cutoff", release="2.33.0",
    notebooks=("6.3",), cold_ms=420.0))


# ---------------------------------------------------------------------------------------------------------------------
# coulomb_orbits
# ---------------------------------------------------------------------------------------------------------------------

def coulomb_orbits(ctx: Context) -> Drawn:
    omega, Ip, Z = float(ctx["omega"]), float(ctx["Ip"]), float(ctx["Z"])
    E0 = _field(ctx)
    n_traj, seed = int(ctx["n_traj"]), int(ctx["seed"])
    pulse = ctx.call("strong_field.orbits.Sin2Pulse", E0, omega, float(ctx["n_cycles"]))
    rng = np.random.default_rng
    with_c = ctx.call("strong_field.orbits.scts_ensemble", pulse, Ip, n_traj,
                      potential=ctx.call("strong_field.orbits.coulomb_potential", Z), rng=rng(seed))
    free = ctx.call("strong_field.orbits.scts_ensemble", pulse, Ip, n_traj,
                    potential=ctx.call("strong_field.orbits.coulomb_potential", 0.0), rng=rng(seed))
    gamma = float(ctx.call("semiclassical.qadk.keldysh_parameter", E0, omega, Ip))
    bound = np.asarray(with_c["bound"], bool)                          # frustrated tunnelling: not "good" either
    ok_c, ok_f = np.asarray(with_c["good"], bool), np.asarray(free["good"], bool)
    good = ok_c & ok_f & ~bound
    n_drawn, n_bound = int(good.sum()), int(bound.sum())
    n_lost = int(np.sum(~bound & ~(ok_c & ok_f)))
    ctx.computed("orbits drawn", n_drawn, "strong_field.orbits.scts_ensemble",
                 text=f"{n_drawn} of {n_traj} orbits ionize; {n_bound} end bound (frustrated tunnelling), not drawn"
                      + (f"; {n_lost} failed to integrate" if n_lost else ""))
    pc, pf = np.asarray(with_c["p"], float)[good], np.asarray(free["p"], float)[good]
    t0 = np.asarray(with_c["t0"], float)[good]
    A0 = E0 / omega
    src = "strong_field.orbits.scts_ensemble"
    tt = np.linspace(0.0, float(pulse.t_end), 600)
    drift = -np.asarray(ctx.method(pulse, "Az")(tt), float)

    def beyond(values: np.ndarray, bound_: float) -> str:
        """The orbits a panel's range leaves out, for its title (none is clipped silently)."""
        n_out = int(np.sum(np.abs(values) > bound_))
        return f" ({n_out} beyond ±{bound_:.2g} a.u.)" if n_out else ""

    b_lim = 1.6 * A0
    birth = Plot("birth",
                 (curve(tt * _AU_FS, drift, "strong_field.orbits.Sin2Pulse.Az", role="driver",
                        label="−A(t₀): the drift without the ion", style="dashed", anchor="birth"),
                  Series("scatter", {"x": t0 * _AU_FS, "y": pf[:, 1]}, "quiet", src,
                         label=lab("Z = 0", src, anchor="birth")),
                  Series("scatter", {"x": t0 * _AU_FS, "y": pc[:, 1]}, "electron", src,
                         label=lab(f"Z = {Z:g}: the Coulomb tail", src, anchor="birth"))),
                 Axis("birth time t₀", "fs"), Axis("final p along the field", "a.u.", limits=(-b_lim, b_lim)),
                 title="final momentum against birth time" + beyond(np.concatenate([pc[:, 1], pf[:, 1]]), b_lim))
    dp = pc - pf                                                       # what the ion's field adds, orbit by orbit
    big = float(np.max(np.abs(dp))) if dp.size else 1.0
    lim = min(big, 0.6 * A0) * 1.15
    transfer = Plot("transfer",
                    (Series("scatter", {"x": t0 * _AU_FS, "y": dp[:, 0]}, "quiet", src,
                            label=lab("across the field", src, anchor="transfer")),
                     Series("scatter", {"x": t0 * _AU_FS, "y": dp[:, 1]}, "electron", src,
                            label=lab("along the field", src, anchor="transfer"))),
                    Axis("birth time t₀", "fs"), Axis("p(Z) − p(Z = 0)", "a.u.", limits=(-lim, lim)),
                    marks=(mark("hline", (0.0,), "no Coulomb force", src, anchor="transfer", role="quiet"),),
                    title="the momentum the ion's field adds" + beyond(np.max(np.abs(dp), axis=1), lim))
    n_hard = int(np.sum(np.max(np.abs(dp), axis=1) > lim))
    checks = (check("Keldysh γ", gamma, (0.0, 1.0), "function:semiclassical.qadk.keldysh_parameter"),)
    desc = (f"Semiclassical two-step orbits ({n_drawn} of {n_traj} drawn, seed {seed}; {n_bound} end bound) for "
            f"Ip = {Ip * _HARTREE_EV:.2f} eV in a "
            f"{float(ctx['n_cycles']):g}-cycle sin² pulse of {float(ctx['intensity_wcm2']):.3g} W/cm² at ω = {omega:g} a.u.: "
            f"the final momentum along the field against the birth time with the Coulomb tail of charge {Z:g} and without "
            f"it, from the same births (without it the drift law p = v₀ − A(t₀) holds), and the momentum the ion's field "
            f"adds to each orbit"
            + (f", {n_hard} of them beyond the drawn range (hard recollisions)" if n_hard else "")
            + ". The dots are samples, with birth times drawn in proportion to √w, not the yield. "
            "Final states only: the library returns no paths.")
    return Drawn((birth, transfer), f"semiclassical two-step model: quasi-static ADK births at the field exit, classical "
                 f"orbits in the laser and Coulomb fields; {n_traj} orbits sampled with SCTS's importance weights (birth "
                 f"times ∝ √w, transverse velocities of twice the ADK variance), so the density of dots is not the yield; "
                 f"{n_bound} end bound (frustrated tunnelling) and are not drawn", desc, checks=checks,
                 title="final momenta with and without the Coulomb tail", ncols=2)


register_mechanism(MechanismView(
    name="coulomb_orbits", area=6, title="final momenta with and without the Coulomb tail",
    applies_to=("media.GasJet", "scenario:target/atom/*"),
    computes_with=("utils.intensity_wcm2_to_E0_au", "strong_field.orbits.Sin2Pulse", "strong_field.orbits.Sin2Pulse.t_end",
                   "strong_field.orbits.Sin2Pulse.Az",
                   "strong_field.orbits.scts_ensemble", "strong_field.orbits.coulomb_potential",
                   "semiclassical.qadk.keldysh_parameter"),
    builder=f"{_MOD}:coulomb_orbits",
    params=(ViewParam("intensity_wcm2", 1.0e14, unit="W/cm²", bounds=(0.6e14, 1.2e14), symbol="I",
                      sources=("scenario:driver.mean_intensity_wcm2",)),
            ViewParam("omega", 0.0285, unit="a.u.", bounds=(0.02, 0.04), symbol="ω",
                      sources=("scenario:driver.omega_au",),
                      doc="1600 nm: hydrogen at 10¹⁴ W/cm² is then in the tunnelling regime (γ = 0.53)"),
            ViewParam("Ip", 0.5, unit="eV", factor=_HARTREE_EV, bounds=(0.4, 0.9), symbol="Ip",
                      sources=("Ip", "scenario:target.Ip")),
            ViewParam("Z", 1.0, bounds=(1.0, 1.0), symbol="Z"),
            ViewParam("n_cycles", 4.0, bounds=(3.0, 6.0), symbol="cycles", sources=("scenario:driver.n_cycles",)),
            ViewParam("n_traj", 200, symbol="orbits"), ViewParam("seed", 1, symbol="seed")),
    validity=("function:semiclassical.qadk.keldysh_parameter",
              "model:semiclassical two-step model (Shvetsov-Shilovski et al. 2016), a sample of orbits"),
    equations=(r"$\ddot{\mathbf{r}} = -\mathbf{E}(t) - Z\,\mathbf{r}/r^3$",
               r"$Z = 0:\ \mathbf{p} = \mathbf{v}_0 - \mathbf{A}(t_0)$",
               r"$w(t_0, v_0) \propto e^{-2\kappa^3/3F}\,e^{-\kappa v_0^2/F}$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_coulomb_orbits_free_drift", release="2.33.0",
    notebooks=("6.5",), cold_ms=50.0))


# ---------------------------------------------------------------------------------------------------------------------
# depletion
# ---------------------------------------------------------------------------------------------------------------------

def depletion(ctx: Context) -> Drawn:
    omega, Ip, Z = float(ctx["omega"]), float(ctx["Ip"]), float(ctx["Z"])
    E0 = _field(ctx)
    model = str(ctx["rate_model"])
    pulse = ctx.call("strong_field.orbits.Sin2Pulse", E0, omega, float(ctx["n_cycles"]))
    t = np.linspace(0.0, float(pulse.t_end), int(ctx["n_t"]))
    E_t = np.asarray(ctx.method(pulse, "Ez")(t), float)
    surv = ctx.call("semiclassical.ground_state_survival", t, E_t, Ip, model, omega)
    hydrogen = abs(Ip - 0.5) < 1e-12 and Z == 1.0
    ref = None
    if hydrogen and model != "exact_static":
        ref = ctx.call("semiclassical.ground_state_survival", t, E_t, Ip, "exact_static", omega)
    f_bsi = float(ctx.call("strong_field.barrier_suppression_field", Ip, Z))
    frac = float(surv["ionization_fraction"])
    ctx.computed("ionized", frac, "semiclassical.ground_state_survival", fmt=".3f",
                 text=f"ionized by the pulse: {100 * frac:.1f} % ({model})")
    if ref is not None:
        ctx.computed("ionized (exact static)", float(ref["ionization_fraction"]), "semiclassical.ground_state_survival",
                     fmt=".3f", text=f"exact static rates: {100 * float(ref['ionization_fraction']):.1f} %")
    tf = t * _AU_FS
    src = "semiclassical.ground_state_survival"
    field = Plot("field", (curve(tf, E_t, "strong_field.orbits.Sin2Pulse.Ez", role="driver", label="E(t)",
                                 anchor="field", weight="thin"),),
                 Axis("time", "fs"), Axis("field", "a.u."),
                 marks=(mark("hline", (f_bsi,), f"barrier suppression {f_bsi:.3g} a.u.",
                             "strong_field.barrier_suppression_field", anchor="field", role="quiet"),
                        mark("hline", (-f_bsi,), "", "strong_field.barrier_suppression_field", anchor="field",
                             role="quiet")),
                 title=f"the {float(ctx['n_cycles']):g}-cycle sin² pulse, E0 = {E0:.3g} a.u.", legend=False, span=2)
    peak = float(np.max(surv["rate"]))
    floor = 1e-8 * peak if peak > 0 else 1e-12
    name = _RATE_NAMES.get(model, model)
    rate_curves = [curve(tf, np.maximum(np.asarray(surv["rate"], float), floor), src, role="electron",
                         label=f"Γ(t), {_RATE_SHORT.get(model, model)}", anchor="rate")]
    pop_curves = [curve(tf, np.asarray(surv["population"], float), src, role="electron",
                        label=f"|a(t)|², {_RATE_SHORT.get(model, model)}", anchor="population")]
    if ref is not None:
        rate_curves.append(curve(tf, np.maximum(np.asarray(ref["rate"], float), floor), src, role="quiet",
                                 label="exact static rates", style="dashed", anchor="rate"))
        pop_curves.append(curve(tf, np.asarray(ref["population"], float), src, role="quiet",
                                label="exact static rates", style="dashed", anchor="population"))
    top = max(peak, float(np.max(ref["rate"])) if ref is not None else peak)
    rate = Plot("rate", tuple(rate_curves), Axis("time", "fs"),
                Axis("ionization rate", "1/a.u.", scale="log", limits=(floor, 30.0 * top)),
                title="the instantaneous ionization rate")
    pop = Plot("population", tuple(pop_curves), Axis("time", "fs"), Axis("ground-state population",
                                                                         limits=(0.0, 1.08)),
               marks=(mark("hline", (1.0 - frac,), f"left: {100 * (1 - frac):.1f} %", src, anchor="population",
                           role="electron"),),
               title="depletion of the ground state")
    checks: tuple[Check, ...] = ()
    if model in ("adk", "adk_cycle"):
        checks = (check("E0 / F_BSI", E0 / f_bsi, (0.0, 1.0), "function:strong_field.barrier_suppression_field"),)
    else:
        checks = (verdict_check("exact static rates of hydrogen", "valid" if hydrogen else "outside",
                                "function:semiclassical.ground_state_survival"),)
    desc = (f"Ground-state depletion of Ip = {Ip * _HARTREE_EV:.2f} eV in a {float(ctx['n_cycles']):g}-cycle sin² pulse of "
            f"{float(ctx['intensity_wcm2']):.3g} W/cm² at ω = {omega:g} a.u.: the field with the barrier-suppression "
            f"field {f_bsi:.3g} a.u., the instantaneous rate and the population, {100 * frac:.1f} % ionized with "
            f"{name}" + (f" against {100 * float(ref['ionization_fraction']):.1f} % with hydrogen's exact static "
                         f"rates" if ref is not None else "") + ".")
    note = ("; with n* = 1 this is not the atom's own ADK rate (n* = Z/κ) when Ip ≠ Z²/2"
            if model.startswith("adk") and not hydrogen else "")
    return Drawn((field, rate, pop), f"adiabatic depletion |a|² = exp(−∫Γ dt) with {name}{note}", desc,
                 checks=checks, title="ground-state depletion in a pulse", ncols=2)


register_mechanism(MechanismView(
    name="depletion", area=6, title="ground-state depletion in a pulse",
    applies_to=("media.GasJet", "scenario:target/atom/*"),
    computes_with=("utils.intensity_wcm2_to_E0_au", "strong_field.orbits.Sin2Pulse", "strong_field.orbits.Sin2Pulse.t_end",
                   "strong_field.orbits.Sin2Pulse.Ez",
                   "semiclassical.ground_state_survival", "strong_field.barrier_suppression_field"),
    builder=f"{_MOD}:depletion",
    params=(ViewParam("intensity_wcm2", 3.0e14, unit="W/cm²", bounds=(1.0e14, 5.0e14), symbol="I",
                      sources=("scenario:driver.mean_intensity_wcm2",)),
            _W_SPEC,
            ViewParam("Ip", 0.5, unit="eV", factor=_HARTREE_EV, bounds=(0.4, 0.9), symbol="Ip",
                      sources=("Ip", "scenario:target.Ip")),
            ViewParam("Z", 1.0, bounds=(1.0, 1.0), symbol="Z"),
            ViewParam("n_cycles", 4.0, bounds=(3.0, 8.0), symbol="cycles", sources=("scenario:driver.n_cycles",)),
            ViewParam("rate_model", "adk", choices=("adk", "adk_cycle", "exact_static", "ppt_exact"), symbol="rate"),
            ViewParam("n_t", 1600, symbol="time steps")),
    validity=("function:strong_field.barrier_suppression_field", "function:semiclassical.ground_state_survival",
              "model:adiabatic rates, ADK below the barrier-suppression field"),
    equations=(r"$|a(t)|^2 = \exp\left(-\int_0^t \Gamma[E(t')]\,dt'\right)$",
               r"$\Gamma_{\rm ADK}(E) = \frac{4\kappa^5}{|E|}\,e^{-2\kappa^3/3|E|},\quad \kappa = \sqrt{2I_p}$",
               r"$F_{\rm BSI} = I_p^2/4Z$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_depletion_constant_field", release="2.33.0",
    notebooks=('2.1', '2.2', '3.1', '6.2', '6.12'), cold_ms=75.0))


# ---------------------------------------------------------------------------------------------------------------------
# electron_counting
# ---------------------------------------------------------------------------------------------------------------------

def _tip_curve(ctx: Context) -> tuple[dict[str, Any], str]:
    """The first-principles J(F) curve of the tip: the stored one where the work function, the Fermi energy, the
    bandwidth and the carrier match it, computed otherwise (about 10 s per frequency). The bandwidth is the tip's."""
    W_ev, EF_ev, w = float(ctx["work_function_ev"]), float(ctx["fermi_energy_ev"]), float(ctx["omega"])
    bw = float(ctx["rel_bandwidth"] or 0.0)
    try:
        c = ctx.call("strong_field.tip_statistics.stored_curve", "tungsten", fermi_energy_ev=EF_ev, bandwidth=bw)
        if abs(w / float(c["omega"]) - 1.0) < 1e-3 and abs(W_ev / _HARTREE_EV - float(c["W"])) < 1e-6:
            return c, str(c.get("source", "stored"))
    except ValueError:
        pass
    if bw > 0.0:
        c = dict(ctx.call("strong_field.tip_statistics.bandwidth_smoothed_curve", w, W_ev / _HARTREE_EV,
                          EF_ev / _HARTREE_EV, bw))
        return c, "computed (strong_field.tip_statistics.bandwidth_smoothed_curve)"
    c = dict(ctx.call("strong_field.tip_statistics.current_curve", w, W_ev / _HARTREE_EV, EF_ev / _HARTREE_EV))
    return c, "computed (strong_field.tip_statistics.current_curve)"


def electron_counting(ctx: Context) -> Drawn:
    mean, M = float(ctx["mean_electrons"]), float(ctx["n_modes"])
    n_max = int(ctx["n_max"])
    vnm = 1e9 / float(ctx.fn("units.AU_FIELD_V_PER_M"))       # 1 V/nm in atomic units
    metal = str(ctx["emission"]) == "metal_emission"
    src = "strong_field.tip_statistics.electron_statistics"
    if metal:
        # the tip's own model: the first-principles J(F) curve at the local field, across the multiphoton and the
        # tunnelling regime
        if ctx.from_scenario:
            from ..adapters import NotDrawable
            unset = [n_ for n_ in ("local_field_vnm", "work_function_ev", "fermi_energy_ev")
                     if ctx.provenance(n_) == "default"]
            if unset:
                raise NotDrawable(f"electron_counting on the metal's J(F) curve needs target.params.{unset[0]}, which "
                                  f"the scenario leaves unstated; set it with Scenario.with_(target=...)")
        curve_law, curve_src = _tip_curve(ctx)
        F_loc = float(ctx["local_field_vnm"]) * vnm
        st = ctx.call(src, curve_law, F_loc, mean, M, n_max=n_max, tail_thresholds=(10, 30, 65))
        order = 0                                                # no power law: the curve's own effective order
        k_loc = float(st["effective_order_at_mean"])
        # the local order is a ±2 % difference of a tabulated curve, which wobbles at channel closings; the slope of
        # ln Y against ln F² fitted over the fields of the central 80 % of the shots (the gamma law's 10 % and 90 %
        # quantiles of the intensity) says how robust it is
        law = ctx.call("ensembles.estimators.GammaIntensityLaw", 1.0, M)
        u_lo, u_hi = (float(law.ppf(0.1)), float(law.ppf(0.9))) if M < 1e6 else (1.0, 1.0)
        f_lo, f_hi = F_loc * math.sqrt(u_lo), F_loc * math.sqrt(u_hi)
        if f_hi / max(f_lo, 1e-300) > 1.05:
            Fs = np.geomspace(f_lo, f_hi, 25)
            Y = np.asarray(ctx.call("strong_field.tip_statistics.pulse_yield_curve", curve_law, Fs), float)
            ok = Y > 0
            k_fit = float(np.polyfit(np.log(Fs[ok] ** 2), np.log(Y[ok]), 1)[0]) if int(ok.sum()) >= 3 else k_loc
        else:                                                    # every shot at the mean field: nothing to fit over
            k_fit = k_loc
        span = f"{f_lo / vnm:.3g}–{f_hi / vnm:.3g} V/nm"
        ctx.computed("effective order", k_loc, "strong_field.tip_statistics.effective_order", fmt=".3g",
                     text=f"effective order k_eff = {k_loc:.3g} at the mean field (local slope), {k_fit:.3g} fitted "
                          f"over the central 80 % of the shots' fields ({span})")
        robust = abs(k_loc - k_fit) / max(abs(k_fit), 1e-12)
        # a summary number, not the statistics (which use the whole curve): a sensitive local order is a caution
        word = "robust" if robust <= 0.2 else f"local and fitted differ by {100 * robust:.0f} %"
        order_check = verdict_check("the effective order", word, "strong_field.tip_statistics.pulse_yield_curve",
                                    {"robust": "inside", word: "inside" if robust <= 0.2 else "edge"})
        ctx.computed("curve", curve_src, "strong_field.tip_statistics.stored_curve", text=f"J(F): {curve_src}")
    else:
        order = int(ctx["order"])
        F = np.geomspace(0.3, 40.0, 48) * vnm                   # the multiphoton power law J ∝ F^(2n) on the grid
        curve_law = {"F": F, "J": (F / F[0]) ** (2 * order), "omega": 0.0285, "W": 0.165, "EF": 0.33}
        # a pure power law is scale-free: the field at the mean intensity drops out of the statistics (1 V/nm keeps
        # the strongest shots, √u ≲ 8 times it, on the tabulated grid)
        st = ctx.call(src, curve_law, 1.0 * vnm, mean, M, n_max=n_max, tail_thresholds=(10, 30, 65))
    pois = np.asarray(ctx.call("states.coherent_pn", np.sqrt(mean), n_max), float)
    pmf = np.asarray(st["pmf"], float)
    n = np.arange(pmf.size)
    show = int(ctx["n_shown"])
    g2, fano = float(st["g2"]), float(st["fano"])
    ctx.computed("g2", g2, "strong_field.tip_statistics.electron_statistics", fmt=".4g",
                 text=f"electron g2 = {g2:.4g} (Poisson: 1)")
    ctx.computed("Fano", fano, "strong_field.tip_statistics.electron_statistics", fmt=".3g")
    for k, v in st["tail"].items():
        ctx.computed(f"P(N ≥ {k})", float(v), "strong_field.tip_statistics.electron_statistics", fmt=".3g")
    floor = 1e-14
    # the largest count stated, as the observable draws it (one cue: ink, dashed, stated); at the view's own defaults
    # the
    # 65 electrons of Heimerl et al. 2024, a default
    marks: tuple[Mark, ...] = ()
    drawn_hi = ctx.was_given("max_electrons") or (not metal and ctx.obj is None and not ctx.from_scenario)
    n_hi = int(ctx["max_electrons"]) if drawn_hi else 0
    if drawn_hi and show > n_hi:
        lab_ = ctx.label("max_electrons")
        text = f"{n_hi} electrons in one pulse" + (" (stated)" if ctx.provenance("max_electrons") == "stated" else
                                                    " (Heimerl et al. 2024)" if not ctx.was_given("max_electrons")
                                                    else "")
        marks = (Mark("vline", (float(n_hi),), Label(text=text, value=n_hi, unit=None, source=lab_.source,
                                                     provenance=lab_.provenance, anchor="pmf", role="param"),
                      role="ink", style="dashed"),)
    p = pn_panel("pmf", n[:show], np.maximum(pmf[:show], floor), src, title="electrons per pulse",
                 role="electron", label=f"{M:g}-mode BSV", log=True,
                 reference=(n[:show], np.maximum(pois[:show], floor), "states.coherent_pn", "coherent: Poisson"),
                 xlabel="electrons per pulse N", ylabel="P(N)", marks=marks)
    p = Plot(p.id, p.series, p.x, Axis(p.y.label, scale="log", limits=(1e-12, 2.0)), marks=p.marks, title=p.title)
    if metal:
        F_loc_vnm = float(ctx["local_field_vnm"])
        u6 = float(ctx.call("ensembles.estimators.GammaIntensityLaw", 1.0, M).ppf(1.0 - 1e-6)) if M < 1e6 else 1.0
        reach = F_loc_vnm * math.sqrt(u6) / (float(np.max(curve_law["F"])) / vnm)
        desc = (f"Electron counting at a metal tip on its first-principles J(F) curve at the local field "
                f"{F_loc_vnm:g} V/nm (effective order {k_loc:.3g} at the mean field, {k_fit:.3g} fitted over the "
                f"central 80 % of the shots' fields, {span}), at "
                f"a mean of {mean:g} electrons per pulse: the distribution of the electron number N under {M:g}-mode "
                f"bright squeezed vacuum, whose intensity law is imprinted on the electrons (g2 = {g2:.4g}, Fano factor "
                f"{fano:.3g}), against the Poisson counts of coherent light of the same mean.")
        checks: tuple[Check, ...] = (check("field of the 10⁻⁶ strongest shots / the curve's largest field", reach,
                                           (0.0, 1.0), "strong_field.tip_statistics.electron_statistics"),
                                     order_check)
        model = ("Poisson emission per shot on the first-principles J(F) curve of the metal at the local field (the "
                 "multiphoton and the tunnelling regime alike), compounded with the gamma intensity law of M-mode BSV")
    else:
        desc = (f"Electron counting at a metal tip with an order-{order} multiphoton law (J ∝ F^{2 * order}) at a mean "
                f"of {mean:g} electrons per pulse: the distribution of the electron number N under {M:g}-mode bright "
                f"squeezed vacuum, whose intensity law is imprinted on the electrons (g2 = {g2:.4g}, Fano factor "
                f"{fano:.3g}), against the Poisson counts of coherent light of the same mean. The power law is assumed "
                f"for every shot.")
        checks = (verdict_check("multiphoton power law", "assumed, not checked",
                                "model:the power law holds while the tip's Keldysh parameter stays above about 1",
                                {"assumed, not checked": "unknown"}),)   # an unchecked assumption is ?, not !
        model = ("Poisson emission per shot at a rate ∝ I^n, compounded with the gamma intensity law of M-mode BSV. "
                 "The power law J ∝ F^(2n) is assumed for every shot: it holds while the tip's Keldysh parameter stays "
                 "above about 1, which the local field decides (not given here), and the rare strong shots that make "
                 "the tail leave it first")
    return Drawn((p,), model, desc, checks=checks, title="electron counting at a metal tip", ncols=1)


register_mechanism(MechanismView(
    name="electron_counting", area=6, title="electron counting at a metal tip",
    applies_to=("applications.NanotipMedium", "scenario:target/tip/*"),
    computes_with=("units.AU_FIELD_V_PER_M", "strong_field.tip_statistics.electron_statistics",
                   "strong_field.tip_statistics.pulse_yield_curve",
                   "strong_field.tip_statistics.stored_curve", "strong_field.tip_statistics.current_curve",
                   "strong_field.tip_statistics.bandwidth_smoothed_curve",
                   "strong_field.tip_statistics.effective_order", "ensembles.estimators.GammaIntensityLaw",
                   "states.coherent_pn"),
    builder=f"{_MOD}:electron_counting",
    params=(ViewParam("emission", "multiphoton", choices=("multiphoton", "metal_emission"), symbol="emission",
                      sources=("scenario:target.model",)),
            ViewParam("order", 4, bounds=(2, 6), symbol="multiphoton order n",
                      sources=("scenario:target.params.nonlinearity_order",)),
            ViewParam("local_field_vnm", 13.0, unit="V/nm", bounds=(1.0, 30.0), symbol="F_local",
                      sources=("scenario:target.params.local_field_vnm",), optional=True),
            ViewParam("work_function_ev", 4.5, unit="eV", bounds=(3.0, 6.0), symbol="W",
                      sources=("scenario:target.params.work_function_ev",), optional=True),
            ViewParam("fermi_energy_ev", 9.0, unit="eV", bounds=(5.0, 12.0), symbol="E_F",
                      sources=("scenario:target.params.fermi_energy_ev",), optional=True),
            ViewParam("rel_bandwidth", 0.0, bounds=(0.0, 0.0), symbol="Δω/ω (FWHM)",
                      sources=("scenario:target.params.rel_bandwidth_fwhm",), optional=True,
                      doc="the pulse's relative bandwidth, over which the metal's J(F) is averaged (0: one frequency)"),
            ViewParam("omega", 0.0285, unit="a.u.", bounds=(0.02, 0.06), symbol="ω",
                      sources=("scenario:driver.omega_au",)),
            ViewParam("mean_electrons", 0.27, bounds=(0.05, 2.0), symbol="⟨N⟩",
                      sources=("scenario:conditions.mean_electrons_per_pulse",)),
            ViewParam("n_modes", 1.0, bounds=(1.0, 8.0), symbol="M", sources=("scenario:driver.params.n_modes",)),
            ViewParam("max_electrons", 65, bounds=(1, 200), symbol="N stated",
                      sources=("scenario:conditions.max_electrons_per_pulse",), optional=True),
            ViewParam("n_max", 200, symbol="N up to"), ViewParam("n_shown", 72, symbol="N drawn to")),
    validity=("model:multiphoton power law J ∝ F^(2n) for every shot (assumed), Poisson emission per shot; or the "
              "metal's first-principles J(F) curve at the local field",),
    equations=(r"$P(N) = \int du\, P_M(u)\, \frac{\lambda(u)^N e^{-\lambda(u)}}{N!},\quad \lambda \propto u^n$",
               r"$g^{(2)}_e = \frac{\Gamma(k + 2n)\,\Gamma(k)}{\Gamma(k + n)^2},\quad k = M/2$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_electron_counting_imprinted_g2", release="2.33.0",
    notebooks=('6.8', '6.9'), cold_ms=60.0))
