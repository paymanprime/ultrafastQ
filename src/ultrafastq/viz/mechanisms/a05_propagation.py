# SPDX-License-Identifier: MIT
"""Area 5, propagation and decoherence: phase matching and the buildup of a harmonic along the medium, the channels of a
Lindblad generator, the Dicke ladder and emitters on a chiral mode."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..scene import Axis, Check, EnergyLevel, LevelScheme, Mark, Plot, Series, Transition
from .panels import curve, lab, mark
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import capability_check, check, verdict_check

_MOD = "ultrafastq.viz.mechanisms.a05_propagation"


def _value(x: Any) -> Any:
    return x() if callable(x) else x


# ---------------------------------------------------------------------------------------------------------------------
# phase_matching
# ---------------------------------------------------------------------------------------------------------------------

def phase_matching(ctx: Context) -> Drawn:
    q, gas = int(ctx["q"]), str(ctx["gas"])
    p_bar, eta, L = float(ctx["pressure_bar"]), float(ctx["ionization_fraction"]), float(ctx["medium_length_mm"]) * 1e-3
    w0_um, lam_nm = float(ctx["w0_um"]), float(ctx["wavelength_nm"])
    z_jet = float(ctx["jet_position_mm"]) * 1e-3
    # the on-axis intensity gradient at the jet, which feeds the dipole phase (zero at the focus)
    prof = ctx.call("propagation.gaussian_beam_profile", np.array([z_jet]), w0_um, lam_nm,
                    peak_intensity=float(ctx["peak_intensity"]) * 1e4)
    dI_dz = float(np.asarray(prof["dI_dz"])[0])
    ev = float(ctx["photon_ev_per_order"]) if ctx.was_given("photon_ev_per_order") else None
    xuv = str(ctx["xuv_index"])
    rep = ctx.call("propagation.phase_matching_report", q, gas, p_bar, eta, L, photon_ev_per_order=ev,
                   wavelength_nm=lam_nm, w0_um=w0_um, z_position=z_jet, dI_dz=dI_dz, xuv_index=xuv)
    b = rep["budget"]
    terms = {"atoms": float(b["neutral"]) - float(b.get("xuv", 0.0)), "plasma": float(b["plasma"]),
             "Gouy": float(b["gouy"]), "dipole": float(b["dipole"])}   # "neutral" books the XUV term too
    if xuv != "none":
        terms["XUV"] = float(b.get("xuv", 0.0))
    terms["total"] = float(b["total"])
    names = [(k, k) for k in terms]
    vals = np.array(list(terms.values()))
    x = np.arange(vals.size, dtype=float)
    pos, neg = vals >= 0, vals < 0
    p1 = Plot("budget", (Series("bars", {"x": x[pos], "y": vals[pos], "width": np.full(int(pos.sum()), 0.7)}, "driver",
                                "propagation.phase_matching_report"),
                         Series("bars", {"x": x[neg], "y": vals[neg], "width": np.full(int(neg.sum()), 0.7)}, "electron",
                                "propagation.phase_matching_report")),
              Axis("", ticks=tuple((float(i), lbl) for i, (_, lbl) in enumerate(names))), Axis("Δk (1/m)"),
              marks=(mark("hline", (0.0,), "", "propagation.phase_matching_report", anchor="budget", role="quiet",
                          style="solid"),),
              title=f"the dispersion budget of H{q} in {gas} at {p_bar:.3g} bar")
    Lc, La = float(rep["L_coh"]), float(rep["L_abs"])
    matched = Lc > 1e3 * L
    absorbed = bool(np.isfinite(La))                   # a harmonic below the ionization threshold of the gas is not
    # a matched L_coh (∞) and the L_abs (∞) of a harmonic that is not absorbed are drawn at 1000 L
    lengths = np.array([L, min(Lc, 1e3 * L), La if absorbed else 1e3 * L]) * 1e6
    top = float(np.max(lengths))
    # each criterion drawn over the bar it judges, named in the legend (none without absorption)
    src = "propagation.phase_matching_report"
    criteria = (Series("line", {"x": np.array([-0.45, 0.45]), "y": np.full(2, 3e6 * La)}, "ink", src,
                       label=lab("3 L_abs: the medium's criterion", src, anchor="lengths"), style="dashed"),
                Series("line", {"x": np.array([0.55, 1.45]), "y": np.full(2, 5e6 * La)}, "ink", src,
                       label=lab("5 L_abs: the coherence length's", src, anchor="lengths"),
                       style="dotted")) if absorbed else ()
    notes: tuple[Mark, ...] = ((mark("text", (1.0, 1.6 * float(lengths[1])), "matched: L_coh = ∞, drawn at 1000 L", src,
                          anchor="lengths", role="ink"),) if matched else ())
    if not absorbed:
        notes += (mark("text", (2.0, 1.6 * float(lengths[2])), "not absorbed: L_abs = ∞, drawn at 1000 L", src,
                       anchor="lengths", role="ink"),)
    p2 = Plot("lengths", (Series("bars", {"x": np.arange(3, dtype=float), "y": lengths}, "harmonic", src),) + criteria,
              Axis("", ticks=((0.0, "medium"), (1.0, "coherence"), (2.0, "absorption"))),
              Axis("length (µm)", scale="log", limits=(min(1.0, 0.3 * float(lengths.min())), 8.0 * top)),
              marks=notes,
              title="lengths against Constant's criteria")
    w0, lam = w0_um * 1e-6, lam_nm * 1e-9
    zr = np.pi * w0 ** 2 / lam
    zz = np.linspace(-3.0 * zr, 3.0 * zr, 121)
    rr = np.linspace(-3.0 * w0, 3.0 * w0, 81)
    img = np.vstack([np.abs(np.asarray(ctx.call("propagation.gaussian_beam", rr, float(z), w0, lam))) ** 2
                     for z in zz]).T
    p3 = Plot("focus", (Series("image", {"x": zz * 1e3, "y": rr * 1e6, "z": img}, "ink", "propagation.gaussian_beam",
                               cmap="sequential"),),
              Axis("z (mm)"), Axis("r (µm)"),
              marks=(mark("vline", ((z_jet - L / 2) * 1e3,), "", "propagation.phase_matching_report", anchor="focus",
                          role="paper"),
                     mark("vline", ((z_jet + L / 2) * 1e3,), f"gas jet ({L * 1e3:g} mm)",
                          "propagation.phase_matching_report", anchor="focus", role="paper")),
              title=f"the focus (w0 = {float(ctx['w0_um']):g} µm) and the jet", colorbar="|E|²", span=2)
    ctx.computed("L_coh", Lc * 1e6, "propagation.phase_matching_report", unit="µm")
    ctx.computed("L_abs", La * 1e6, "propagation.phase_matching_report", unit="µm")
    ctx.computed("η_c", float(rep["eta_critical"]), "propagation.phase_matching_report", fmt=".3g")
    ctx.computed("photon energy", float(rep["photon_ev"]), "propagation.phase_matching_report", unit="eV")
    if ev is None:
        ctx.computed("ħω", float(rep["photon_ev"]) / q, "propagation.phase_matching_report", unit="eV", fmt=".5g")
    checks = (check("η/η_c", eta / max(float(rep["eta_critical"]), 1e-300), (0.0, 1.0),
                    "propagation.phase_matching_report"),)
    desc = (f"Phase matching of harmonic {q} in {gas} at {p_bar:g} bar with {100 * eta:g} % ionization, the jet "
            f"{z_jet * 1e3:g} mm from the focus of a {w0_um:g} µm waist: the dispersion budget (atoms against free "
            f"electrons, the Gouy phase and the dipole phase"
            + ("" if xuv != "none" else "; the atoms' index at the harmonic is taken as 1") +
            "), the medium, coherence and absorption lengths against Constant's criteria (L > 3 L_abs, "
            "L_coh > 5 L_abs), and the focus with the jet.")
    return Drawn((p1, p2, p3), "the phase-matching budget at the jet: atoms, free electrons, the Gouy phase of the "
                 "focus and the short-trajectory dipole phase"
                 + (" (n(qω) = 1: the XUV index is not included)" if xuv == "none" else
                    " with the XUV index of the Henke tables")
                 + "; η_c is the large-q limit; the cross-section is taken at the harmonic's photon energy"
                 + ("" if absorbed else " (below the ionization threshold of the gas: no absorption)") + "; n − 1 at "
                 "273 K per bar against plasma and absorption densities at 290 K per bar, as the commonly quoted η_c "
                 "(the neutral term 6 % above one temperature's)", desc, checks=checks, title="phase matching of gas HHG")


register_mechanism(MechanismView(
    name="phase_matching", area=5, title="phase matching of gas HHG",
    applies_to=(),
    computes_with=("propagation.phase_matching_report", "propagation.gaussian_beam",
                   "propagation.gaussian_beam_profile"),
    builder=f"{_MOD}:phase_matching",
    params=(ViewParam("q", 17, bounds=(11, 31), symbol="q"),
            ViewParam("gas", "Ar", choices=("He", "Ne", "Ar", "Kr", "Xe")),
            ViewParam("pressure_bar", 0.1, bounds=(0.02, 1.0), unit="bar", symbol="p"),
            ViewParam("ionization_fraction", 0.02, bounds=(0.0, 0.05), symbol="η"),
            ViewParam("medium_length_mm", 1.0, unit="mm", bounds=(0.2, 3.0), symbol="L"),
            ViewParam("photon_ev_per_order", None, unit="eV", symbol="ħω",
                      doc="the photon energy per order; by default hc/λ"),
            ViewParam("w0_um", 30.0, unit="µm", bounds=(5.0, 200.0), symbol="w0"),
            ViewParam("wavelength_nm", 800.0, unit="nm", bounds=(400.0, 4000.0), symbol="λ"),
            ViewParam("jet_position_mm", 0.0, unit="mm", bounds=(-5.0, 5.0), symbol="z_jet"),
            ViewParam("peak_intensity", 1.5e14, unit="W/cm²", bounds=(1e13, 1e15), symbol="I₀", fmt=".2g"),
            ViewParam("xuv_index", "none", choices=("none", "henke"), symbol="XUV index",
                      doc="the atoms' index at the harmonic: 1 ('none') or the Henke tables (q ħω ≥ 29.3 eV)")),
    validity=("model:η_c is the large-q limit", "function:propagation.phase_matching_report"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_phase_matching_lengths", cold_ms=3.8, notebooks=('5.1', '5.2', '5.5', '5.11')))


# ---------------------------------------------------------------------------------------------------------------------
# buildup
# ---------------------------------------------------------------------------------------------------------------------

def buildup(ctx: Context) -> Drawn:
    La, Lc = float(ctx["L_abs_um"]) * 1e-6, float(ctx["L_coh_um"]) * 1e-6
    L = float(ctx["medium_length_um"]) * 1e-6
    dz = float(ctx["dz_over_L_abs"]) * La
    z = np.linspace(0.0, L, int(np.ceil(L / dz)) + 1)
    dk = np.pi / Lc if np.isfinite(Lc) else 0.0
    slab = ctx.call("propagation.thin_slab_propagator", z, lambda zz: np.ones_like(zz),
                    lambda zz: np.full_like(zz, dk), lambda zz: np.full_like(zz, 1.0 / La))
    I = np.abs(np.asarray(slab["field_at_z"])) ** 2
    idx = np.unique(np.linspace(1, z.size - 1, min(200, z.size - 1)).round().astype(int))   # grid nodes past z = 0
    zc = z[idx]
    closed = np.array([float(ctx.call("propagation.constant_yield", float(x), La, Lc)) for x in zc])
    dev = float(np.max(np.abs(I[idx] / np.maximum(closed, 1e-300) - 1.0)))
    peak = max(float(closed.max()), 1e-300)
    closed = closed / peak
    I = I / peak
    ctx.computed("max |slab/closed − 1|", dev, "propagation.thin_slab_propagator", fmt=".2g")
    checks = (check("|slab/closed − 1|", dev, (0.0, 1e-3), "propagation.thin_slab_propagator"),)
    p = Plot("buildup", (curve(z * 1e6, I, "propagation.thin_slab_propagator", role="harmonic",
                               label="thin-slab sum", anchor="buildup"),
                         curve(zc * 1e6, closed, "propagation.constant_yield", role="quiet", style="dashed",
                               label="closed form (Constant 1999)", anchor="buildup")),
             Axis("z (µm)"), Axis("harmonic intensity / the closed form's maximum"),
             marks=(mark("vline", (La * 1e6,), f"L_abs {La * 1e6:.4g} µm", "propagation.thin_slab_propagator",
                         anchor="buildup", role="electron"),
                    mark("vline", (Lc * 1e6,), f"L_coh {Lc * 1e6:.4g} µm", "propagation.thin_slab_propagator",
                         anchor="buildup", role="driver")),
             title=f"the harmonic along the medium (dz = {float(ctx['dz_over_L_abs']):g} L_abs)", span=2)
    desc = (f"The intensity of a harmonic along a medium of {L * 1e6:.3g} µm with absorption length {La * 1e6:.3g} µm "
            f"and coherence length {Lc * 1e6:.3g} µm: the coherent thin-slab sum against the closed form of Constant "
            f"et al., both in the same units.")
    return Drawn((p,), "coherent thin-slab summation (trapezoid rule, second order in the slab thickness) against the "
                 "absorption-limited closed form", desc, checks=checks, title="the harmonic yield along the medium",
                 ncols=1)


register_mechanism(MechanismView(
    name="buildup", area=5, title="the harmonic yield along the medium",
    applies_to=(),
    computes_with=("propagation.thin_slab_propagator", "propagation.constant_yield"),
    builder=f"{_MOD}:buildup",
    params=(ViewParam("L_abs_um", 13.3, unit="µm", symbol="L_abs"), ViewParam("L_coh_um", 100.0, unit="µm",
                                                                              symbol="L_coh"),
            ViewParam("medium_length_um", 150.0, unit="µm", symbol="L"),
            ViewParam("dz_over_L_abs", 0.02, bounds=(1e-3, 0.1), symbol="dz/L_abs")),
    validity=("model:coherent thin-slab summation",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_buildup_converges_to_the_closed_form", cold_ms=2.3, notebooks=('5.1', '5.2')))


# ---------------------------------------------------------------------------------------------------------------------
# lindblad_channels
# ---------------------------------------------------------------------------------------------------------------------

def _default_generator(ctx: Context) -> Any:
    H = np.diag([0.0, 1.0, 1.8]).astype(complex)
    s10 = np.zeros((3, 3))
    s10[0, 1] = 1.0
    s21 = np.zeros((3, 3))
    s21[1, 2] = 1.0
    dn, up = ctx.call("open_systems.thermal_pair", float(ctx["gamma"]), s10, float(ctx["n_th"]))
    c_ops = (dn, up, ctx.call("open_systems.decay", float(ctx["gamma_21"]), s21),
             ctx.call("open_systems.dephasing", 4.0 * float(ctx["gamma_phi"]), np.diag([0.0, 1.0, 0.0])))
    # dephasing(rate, op) = √(rate/2) op is normalized for σ_z: with the projector |1⟩⟨1| the coherences of |1⟩ decay
    # at rate/4, so 4γ_φ makes them decay at γ_φ
    return ctx.call("open_systems.LindbladGenerator", H, c_ops=c_ops)


def lindblad_channels(ctx: Context) -> Drawn:
    gen = ctx.obj if ctx.obj is not None else _default_generator(ctx)
    tr = ctx.call("open_systems.transition_rates", gen)
    E = np.asarray(tr["energies"], float)
    W = np.asarray(tr["rates"], float)
    V = np.asarray(tr["states"], complex)
    n = E.size
    # degenerate levels drawn apart, each axis tick printing its own energy
    span = float(E.max() - E.min()) if n else 0.0
    tol = 1e-9 * max(1.0, float(np.max(np.abs(E))) if n else 1.0)
    drawn = E.copy()
    apart = False
    if n > 1:
        gap = 0.35 * (span / max(n - 1, 1) if span > tol else 1.0)
        start = 0
        while start < n:
            stop = start
            while stop + 1 < n and abs(E[stop + 1] - E[start]) <= tol:
                stop += 1
            if stop > start:
                apart = True
                for k in range(start, stop + 1):
                    drawn[k] = E[start] + (k - start - 0.5 * (stop - start)) * gap
            start = stop + 1
    levels = tuple(EnergyLevel(f"s{i}", float(drawn[i]), lab(f"|{i}⟩  {E[i]:.3g}", "open_systems.transition_rates",
                                                     anchor="channels")) for i in range(n))
    trans = []
    for i in range(n):
        for j in range(n):
            if i != j and W[j, i] > 1e-12:
                kind = "decay" if E[j] < E[i] else "pump"
                trans.append(Transition(f"s{i}", f"s{j}", kind, weight=float(W[j, i]),  # type: ignore[arg-type]
                                        role="electron" if kind == "decay" else "driver",
                                        label=lab(f"{W[j, i]:.3g}", "open_systems.transition_rates",
                                                  anchor="channels")))
    pd = np.asarray(tr.get("pure_dephasing", np.zeros((n, n))), float)
    for i in range(n):                             # a loop on a level whose coherences with every other level decay
        others = np.delete(pd[i], i)
        if others.size and np.all(others > 1e-12):
            trans.append(Transition(f"s{i}", f"s{i}", "dephase", weight=float(others.min()), role="quiet",
                                    label=lab(f"γ_φ {others.min():.3g}", "open_systems.transition_rates",
                                              anchor="channels")))
    if n > 1 and pd[0, 1] > 1e-12:
        ctx.computed("dephasing of ρ₀₁", float(pd[0, 1]), "open_systems.transition_rates", fmt=".3g")
    axis = Axis("energy (degenerate levels drawn apart)" if apart else "energy", "a.u.",
                ticks=tuple((float(drawn[i]), f"{E[i]:.3g}") for i in range(n)) if apart else ())
    sch = LevelScheme("channels", levels, tuple(trans), axis, title="eigenstates of H with each channel's rate")
    # the populations of the eigenstates drawn, from the top one
    t = np.linspace(0.0, float(ctx["t_max"]), int(ctx["n_t"]))
    top = V[:, n - 1]
    rho0 = np.outer(top, top.conj())
    proj = {f"P{i}": np.outer(V[:, i], V[:, i].conj()) for i in range(n)}
    # the exact superoperator up to 40 levels, trajectories of the top state beyond
    big = n > 40
    res = ctx.call("open_systems.evolve", gen, top if big else rho0, t, observables=proj,
                   backend="trajectories" if big else "superoperator")
    pops = np.real(np.stack([np.asarray(res.expect[f"P{i}"]) for i in range(n)], axis=1))
    rho_ss = np.asarray(ctx.method(gen, "steady_state")(), complex)
    ss = np.real(np.einsum("ji,jk,ki->i", V.conj(), rho_ss, V))
    roles = ("electron", "driver", "harmonic", "quantum", "field2", "optic")
    series = [curve(t, pops[:, i], "open_systems.evolve", role=roles[i % 6], label=f"P{i}", anchor="relax")
              for i in range(n)]
    marks = tuple(mark("hline", (float(ss[i]),), f"steady {ss[i]:.3f}", "open_systems.LindbladGenerator.steady_state",
                       anchor="relax", role=roles[i % 6]) for i in range(n) if ss[i] > 0.02)
    p2 = Plot("relax", tuple(series), Axis("t (a.u.)"), Axis("population"), marks=marks,
              title="populations of the eigenstates, from the top one to the steady state")
    mk = gen.markov
    checks: tuple[Check, ...]
    if float(getattr(mk, "bath_correlation_time", 0.0)) == 0.0:
        checks = (verdict_check("Markov condition", "assumed: no bath model", "open_systems.LindbladGenerator.markov",
                                {"assumed: no bath model": "unknown"}),)
    else:
        checks = (capability_check("open_systems.cumulants_from_lindblad", "markov_ratio", float(mk.ratio),
                                   name="Markov ratio"),)
        if not math.isfinite(float(getattr(mk, "bandwidth_flatness", float("nan")))):
            # as the report's own badge: an unsupplied flatness is an assumption, not a passed check
            word = "not supplied: a flat bath assumed"
            checks += (verdict_check("spectral flatness", word, "open_systems.MarkovReport.bandwidth_flatness",
                                     {word: "edge"}),)
    desc = (f"A Lindblad generator of {n} levels: each collapse channel between the eigenstates of H drawn as an "
            f"arrow as wide as its rate (decay down, pumping up), pure dephasing as a dotted loop on a level whose "
            f"coherences with all others decay (labelled with that rate), and the populations of the eigenstates "
            f"relaxing from the top one to the steady state."
            + (" Degenerate levels are drawn apart; each prints its energy." if apart else ""))
    return Drawn((sch, p2), "Lindblad master equation (Markov, rate-scaled collapse operators)", desc, checks=checks,
                 title="the channels of a Lindblad generator")


register_mechanism(MechanismView(
    name="lindblad_channels", area=5, title="the channels of a Lindblad generator",
    applies_to=("open_systems.LindbladGenerator",),
    computes_with=("open_systems.thermal_pair", "open_systems.decay", "open_systems.dephasing",
                   "open_systems.LindbladGenerator", "open_systems.transition_rates", "open_systems.evolve",
                   "open_systems.LindbladGenerator.steady_state"),
    builder=f"{_MOD}:lindblad_channels",
    params=(ViewParam("gamma", 0.1, bounds=(0.02, 0.3), symbol="γ"), ViewParam("n_th", 0.3, bounds=(0.0, 1.0),
                                                                                symbol="n_th"),
            ViewParam("gamma_21", 0.2, symbol="γ₂₁"),
            ViewParam("gamma_phi", 0.05, symbol="γ_φ", doc="the decay rate of the coherences of |1⟩ (pure dephasing)"),
            ViewParam("t_max", 40.0, unit="a.u.", symbol="t_max"), ViewParam("n_t", 200, symbol="n_t")),
    validity=("capability:open_systems.cumulants_from_lindblad", "model:Lindblad master equation"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_lindblad_channels_detailed_balance", notebooks=('5.7', '5.9'),
    cold_ms=4.0))                     # the superoperator once per step size (74 ms before)


# ---------------------------------------------------------------------------------------------------------------------
# dicke_ladder
# ---------------------------------------------------------------------------------------------------------------------

def dicke_ladder(ctx: Context) -> Drawn:
    N, gamma = int(ctx["n_emitters"]), float(ctx["gamma"])
    t = np.linspace(0.0, float(ctx["t_max"]) / gamma * np.log(N + 1) / N * 4, int(ctx["n_t"]))
    d = ctx.call("qhhg.collective.dicke_cascade", N, gamma, t)
    M = np.asarray(d["M"], float)
    rates = np.asarray(d["rates"], float)
    levels = tuple(EnergyLevel(f"M{k}", float(m), lab(f"M = {m:g}", "qhhg.collective.dicke_cascade", anchor="ladder"))
                   for k, m in enumerate(M))
    trans = tuple(Transition(f"M{k}", f"M{k + 1}", "emit", weight=float(rates[k]), role="quantum",
                             label=lab(f"{rates[k] / gamma:.0f}Γ", "qhhg.collective.dicke_cascade", anchor="ladder")
                             if k in (0, N // 2, N - 1) else None) for k in range(N))
    sch = LevelScheme("ladder", levels, trans, Axis("M (symmetric Dicke states)"),
                      title="the symmetric ladder: rate Γ(J+M)(J−M+1) per step")
    P = np.asarray(d["populations"], float)
    series = [Series("image", {"x": t * gamma, "y": M, "z": P.T}, "ink", "qhhg.collective.dicke_cascade",
                     cmap="sequential")]
    p2 = Plot("populations", tuple(series), Axis("Γt"), Axis("M"), title="populations P_M(t)", colorbar="P_M")
    p3 = Plot("burst", (curve(t * gamma, np.asarray(d["intensity"], float) / gamma, "qhhg.collective.dicke_cascade",
                              role="quantum", anchor="burst"),),
              Axis("Γt"), Axis("emission rate / Γ"),
              marks=(mark("point", (float(d["peak_time"]) * gamma, float(d["peak_intensity"]) / gamma),
                          f"peak {float(d['peak_intensity']) / gamma:.3g}Γ at Γt = {float(d['peak_time']) * gamma:.3g}",
                          "qhhg.collective.dicke_cascade", anchor="burst"),),
              title=f"the superradiant burst ({float(d['photons']):.4g} photons)", span=2)
    ctx.computed("photons", float(d["photons"]), "qhhg.collective.dicke_cascade")
    ctx.computed("initial rate", float(d["initial_rate"]) / gamma, "qhhg.collective.dicke_cascade",
                 text=f"initial rate = {float(d['initial_rate']) / gamma:g} Γ")
    desc = (f"The symmetric Dicke ladder of {N} emitters from full excitation: each step's rate, the populations in "
            f"time, and the superradiant burst, which peaks at {float(d['peak_intensity']) / gamma:.3g} Γ.")
    return Drawn((sch, p2, p3), "symmetric subspace (collective decay, no dephasing)", desc, status="inside",
                 title="the Dicke ladder of collective emission")


register_mechanism(MechanismView(
    name="dicke_ladder", area=5, title="the Dicke ladder of collective emission",
    applies_to=(),
    computes_with=("qhhg.collective.dicke_cascade",),
    builder=f"{_MOD}:dicke_ladder",
    params=(ViewParam("n_emitters", 10, bounds=(2, 16), symbol="N"), ViewParam("gamma", 1.0, symbol="Γ"),
            ViewParam("t_max", 3.0, symbol="t_max (burst times)"), ViewParam("n_t", 300, symbol="n_t")),
    validity=("model:symmetric subspace",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_dicke_ladder_initial_rate_and_photons", notebooks=(), cold_ms=0.9))


# ---------------------------------------------------------------------------------------------------------------------
# maxwell_bloch
# ---------------------------------------------------------------------------------------------------------------------

def maxwell_bloch(ctx: Context) -> Drawn:
    obj = ctx.obj
    g, gu = float(ctx["gamma"]), float(ctx["gamma_u"])
    tau = np.linspace(0.0, float(ctx["tau_max"]) / gu, int(ctx["n_tau"]))
    n = int(ctx["n_atoms"])
    run = ctx["few_run"] if ctx.was_given("few_run") else None        # read, and printed, only when given
    if run is not None:
        # the notebook's own run of the few emitters: its flux and standard error on its own times, against the exact
        # cascade there; the view does not run them again
        tau_f = np.asarray(run["tau"], float)
        f, fe = np.asarray(run["flux"], float), np.asarray(run["flux_err"], float)
        n_traj_f, variant = int(run["n_traj"]), str(run.get("variant", "hermitian"))
        ctx.use("propagation.maxwell_bloch.simulate")
    else:
        tau_f = tau
        few = ctx.call("propagation.maxwell_bloch.MaxwellBlochMedium", atoms=np.ones(n), gamma=g, gamma_u=gu)
        st = ctx.call("propagation.maxwell_bloch.simulate", few, tau, int(ctx["n_traj"]), variant="hermitian",
                      seed=int(ctx["seed"]))
        f, fe = np.asarray(st["flux"], float), np.asarray(st["flux_err"], float)
        n_traj_f, variant = int(ctx["n_traj"]), "hermitian"
    ex = ctx.call("propagation.maxwell_bloch.cascaded_exact", n, g, gu, tau_f)
    p1 = Plot("few", (Series("fill", {"x": tau_f * gu, "lower": (f - fe) / gu, "upper": (f + fe) / gu}, "quantum",
                             "propagation.maxwell_bloch.simulate",
                             label=lab("stochastic ± 1 s.e.", "propagation.maxwell_bloch.simulate", anchor="few")),
                      curve(tau_f * gu, f / gu, "propagation.maxwell_bloch.simulate", role="quantum", anchor="few"),
                      curve(tau_f * gu, np.asarray(ex["flux"], float) / gu, "propagation.maxwell_bloch.cascaded_exact",
                            role="ink", style="dashed", label="exact cascade", anchor="few")),
              Axis("Γ_u τ"), Axis("output flux (photons per 1/Γ_u)"),
              title=f"{n} emitter{'s' if n > 1 else ''}: stochastic against the exact cascade")
    many = obj if obj is not None else ctx.call("propagation.maxwell_bloch.MaxwellBlochMedium",
                                                atoms=float(ctx["n_many"]), gamma=g / float(ctx["n_many"]),
                                                gamma_u=gu)
    stm = ctx.call("propagation.maxwell_bloch.simulate", many, tau, int(ctx["n_traj"]), variant="hermitian",
                   seed=int(ctx["seed"]))
    lin = np.asarray(ctx.call("propagation.maxwell_bloch.linear_closure", many, tau, variant="hermitian",
                              n_z=int(ctx["closure_n_z"]), n_fine=int(ctx["closure_n_fine"])), float)
    fm, fme = np.asarray(stm["flux"], float), np.asarray(stm["flux_err"], float)
    p2 = Plot("many", (Series("fill", {"x": tau * gu, "lower": (fm - fme) / gu, "upper": (fm + fme) / gu}, "quantum",
                              "propagation.maxwell_bloch.simulate",
                              label=lab("stochastic ± 1 s.e.", "propagation.maxwell_bloch.simulate", anchor="many")),
                       curve(tau * gu, fm / gu, "propagation.maxwell_bloch.simulate", role="quantum", anchor="many"),
                       curve(tau * gu, lin / gu, "propagation.maxwell_bloch.linear_closure", role="ink", style="dashed",
                             label="linear closure", anchor="many")),
               Axis("Γ_u τ"), Axis("output flux (photons per 1/Γ_u)"),
               title="a dense medium in the linear regime: stochastic against the linear closure")
    n_ex = float(np.trapezoid(np.asarray(ex["flux"], float), tau_f))
    n_st = float(np.trapezoid(f, tau_f))
    n_lin = float(np.trapezoid(lin, tau))
    n_stm = float(np.trapezoid(fm, tau))
    ctx.computed("photons, few (stochastic/exact)", n_st / max(n_ex, 1e-300), "propagation.maxwell_bloch.simulate")
    ctx.computed("photons, dense (stochastic/closure)", n_stm / max(n_lin, 1e-300), "propagation.maxwell_bloch.simulate")
    checks = (check("|stochastic/exact − 1|", abs(n_st / max(n_ex, 1e-300) - 1.0), (0.0, 0.05),
                    "propagation.maxwell_bloch.simulate"),
              check("|stochastic/closure − 1|", abs(n_stm / max(n_lin, 1e-300) - 1.0), (0.0, 0.05),
                    "propagation.maxwell_bloch.simulate"))
    desc = (f"The output flux of emitters on a chiral mode: {n} emitter{'s' if n > 1 else ''} by the exact cascaded "
            f"master equation against the stochastic Maxwell–Bloch estimate ({n_traj_f} trajectories, "
            f"{variant} variant{', the run given' if run is not None else ''}), and a dense medium against the linear "
            f"closure ({int(ctx['n_traj'])} trajectories), each with its standard error. "
            + (f"The dense medium (N γ = {g / gu:g} Γ_u) emits {n_stm:.3g} photons with a falling flux: the linear "
               f"(amplified spontaneous emission) regime, without the delayed burst of superfluorescence."
               if int(np.argmax(fm)) <= 1 else
               f"The dense medium (N γ = {g / gu:g} Γ_u) emits {n_stm:.3g} photons in a burst at Γ_u τ = "
               f"{float(tau[int(np.argmax(fm))] * gu):.3g}."))
    return Drawn((p1, p2), "cascaded master equation (exact for few emitters); stochastic Maxwell–Bloch, Hermitian "
                 "variant (exact for one emitter, the linear regime for many; the phenomenological variant "
                 "doubles one emitter's photons)", desc, checks=checks,
                 title="emitters on a chiral mode: cascade and stochastic flux")


register_mechanism(MechanismView(
    name="maxwell_bloch", area=5, title="emitters on a chiral mode: cascade and stochastic flux",
    applies_to=("propagation.MaxwellBlochMedium",),
    computes_with=("propagation.maxwell_bloch.MaxwellBlochMedium", "propagation.maxwell_bloch.cascaded_exact",
                   "propagation.maxwell_bloch.simulate", "propagation.maxwell_bloch.linear_closure"),
    builder=f"{_MOD}:maxwell_bloch",
    params=(ViewParam("n_atoms", 1, bounds=(1, 3), symbol="N (few)"), ViewParam("n_many", 1000.0, symbol="N (dense)"),
            # the few emitters' coupling each, the dense medium's in all
            ViewParam("gamma", 1.0, symbol="γ (each of the few; N γ of the dense)"),
            ViewParam("gamma_u", 1.0, symbol="Γ_u"), ViewParam("tau_max", 6.0, symbol="Γ_u τ_max"),
            ViewParam("n_tau", 81, symbol="n_τ"), ViewParam("n_traj", 400, symbol="trajectories"),
            ViewParam("closure_n_z", 16, symbol="closure slices"),
            ViewParam("closure_n_fine", 241, symbol="closure points"), ViewParam("seed", 0),
            ViewParam("few_run", None, symbol="run (few emitters)",
                      doc="the few emitters' run of propagation.maxwell_bloch.simulate (its tau, flux, flux_err and "
                          "n_traj), drawn in place of the view's own; n_atoms and gamma must be the run's")),
    validity=("model:cascaded master equation", "model:stochastic Maxwell–Bloch, Hermitian variant"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_maxwell_bloch_one_emitter", notebooks=("5.10",),
    slow_options={"n_atoms=3": 0.16, "closure at its own defaults (n_z=48, n_fine=2001)": 0.27}, cold_ms=70.0))
