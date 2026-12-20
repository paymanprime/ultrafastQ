# SPDX-License-Identifier: MIT
"""Area 2, quantum HHG: the intensity ensemble of quantum-driven HHG, the driver's back-action, mode chains, combs as
graphs, click statistics, a resonant entangler, strong-field pair generation and the squeezing of a harmonic mode."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from ..scene import Axis, Check, Edge, EnergyLevel, Graph, LevelScheme, Mark, Node, Plot, Series, Transition
from .panels import buildup_panel, curve, jsa_panel, lab, law_points, mark, pn_panel, spectrum_panel, wigner_panel
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import capability_check, check, deviation_check, verdict_check

_MOD = "ultrafastq.viz.mechanisms.a02_quantum_hhg"
_HARTREE_EV = 27.211386245988
_ROLES = ("quantum", "driver", "electron", "harmonic", "field2", "optic")


def _value(x: Any) -> Any:
    return x() if callable(x) else x


# ---------------------------------------------------------------------------------------------------------------------
# intensity_ensemble
# ---------------------------------------------------------------------------------------------------------------------

_KIND = {"BSVDriver": "bsv", "ThermalDriver": "thermal", "CoherentDriver": "coherent",
         "HeavyTailBSVDriver": "heavy_tail_bsv", "AmplitudeSqueezedDriver": "amplitude_squeezed",
         "PhaseSqueezedDriver": "phase_squeezed"}


def intensity_ensemble(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is not None and type(obj).__name__ == "Ensemble":
        w = np.asarray(obj.weights, float)
        members = obj.members
        ctx.use("ensembles.Ensemble.weights")
        scheme = (getattr(obj, "meta", None) or {}).get("scheme")
        keys = list(members[0].keys()) if members and isinstance(members[0], Mapping) else []
        key = keys[0] if len(keys) == 1 and all(isinstance(m, Mapping) and list(m.keys()) == keys for m in members) \
            else None
        # the ensemble's own report: its weights' normalization and, for a parameter, the weighted mean of each key
        report = ctx.method(obj, "validity")()
        checks = (deviation_check("|Σwᵢ − 1|", float(w.sum()), 1.0, 1e-9, "ensembles.Ensemble.validity"),)
        if key is not None:                      # nodes of one parameter: their weights against their values
            ctx.use("ensembles.Ensemble.members")
            x = np.array([float(m[key]) for m in members])
            pos = x[x > 0]
            log = pos.size == x.size and float(pos.max()) / float(pos.min()) > 100.0
            # weights over decades (Gauss-Laguerre nodes reach the tail with 1e-10 of the weight) on a log axis,
            # their stems from a floor a decade below the smallest
            wpos = w[w > 0]
            wlog = wpos.size == w.size and float(wpos.max()) / float(wpos.min()) > 1e3
            floor = float(wpos.min()) / 10.0 if wlog else 0.0
            stems = (Series("segments", {"x0": x, "y0": np.full(x.size, floor), "x1": x, "y1": w}, "driver",
                            "ensembles.Ensemble.members", weight="thin"),
                     Series("scatter", {"x": x, "y": w}, "driver", "ensembles.Ensemble.weights"))
            marks: tuple[Mark, ...] = ()
            mean = report.get(f"{key}_mean")
            if mean is not None and np.isfinite(float(mean)):
                marks = (mark("vline", (float(mean),), f"Σwᵢ {key}ᵢ = {float(mean):.4g}", "ensembles.Ensemble.validity",
                              anchor="weights", role="quiet"),)
            p = Plot("weights", stems, Axis(key, scale="log" if log else "linear"),
                     Axis("weight", scale="log", limits=(floor, 3.0 * float(w.max()))) if wlog
                     else Axis("weight", limits=(0.0, 1.15 * float(w.max()))), marks=marks,
                     title=f"{w.size} nodes of {key!r}" + (f" ({scheme})" if scheme else ""))
            desc = (f"The {w.size} nodes of a parameter ensemble" + (f" ({scheme} scheme)" if scheme else "")
                    + f": each node's weight at its value of {key}, from {x.min():.3g} to {x.max():.3g}"
                    + (f", weights from {w.min():.2g} to {w.max():.2g} on a logarithmic axis" if wlog else "")
                    + (f"; the weighted mean of {key} is {float(mean):.4g}." if mean is not None else "."))
            title = f"the nodes of an ensemble over {key}"
        else:
            p = Plot("weights", (Series("bars", {"x": np.arange(w.size, dtype=float), "y": w}, "quantum",
                                        "ensembles.Ensemble.weights"),), Axis("member"), Axis("weight"),
                     title=f"{w.size} members, kind {obj.kind!r}")
            desc = f"The weights of an ensemble of {len(members)} members of kind {obj.kind}."
            title = "an ensemble"
        return Drawn((p,), f"an ensemble of kind {obj.kind!r}: weighted members, the weights summing to 1", desc,
                     checks=checks, title=title, ncols=1)
    if obj is not None:
        driver = obj
    elif ctx["driver_kind"] == "thermal":
        driver = ctx.call("drivers.ThermalDriver")
    elif ctx["driver_kind"] == "coherent":
        driver = ctx.call("drivers.CoherentDriver")
    else:
        driver = ctx.call("drivers.BSVDriver", n_modes=float(ctx["n_modes"]))
    E0 = float(ctx["mean_E0"])
    omega, Ip = float(ctx["omega"]), float(ctx["Ip"])
    # the scheme is read only when given
    nodes = ctx.call("experiment.ensemble_nodes", driver, E0, int(ctx["n_nodes"]),
                     scheme=ctx["scheme"] if ctx.was_given("scheme") else None)
    En, wn = np.asarray(nodes["E0"], float), np.asarray(nodes["weights"], float)
    ctx.computed("scheme", str(nodes["scheme"]), "experiment.ensemble_nodes", text=f"node scheme = {nodes['scheme']}")
    kind = _KIND.get(type(driver).__name__, "bsv")
    law_kind = kind if kind in ("bsv", "thermal", "coherent") else "bsv"
    m = float(getattr(driver, "n_modes", 1) or 1)          # a real effective mode number, not rounded
    x, P = ctx.call("states.intensity_distribution", law_kind, 1.0, m, n_points=600)
    rel = (En / E0) ** 2
    p1 = Plot("law", (curve(*law_points(x, P), "states.intensity_distribution", role="quantum", anchor="law"),),
              Axis("I/⟨I⟩", limits=(0.0, float(ctx["x_max"]))), Axis("P(I/⟨I⟩)", limits=(0.0, 1.6)),
              title="the driver's intensity law")
    # stems, not bars: the lowest nodes lie closer than a bar's width
    p_nodes_series = (Series("segments", {"x0": rel, "y0": np.zeros(rel.size), "x1": rel, "y1": wn}, "driver",
                             "experiment.ensemble_nodes", weight="thin"),
                      Series("scatter", {"x": rel, "y": wn}, "driver", "experiment.ensemble_nodes"))
    spectra = []
    orders = None
    for e in En:
        q, s = ctx.call("semiclassical.sfa.sfa_dipole_spectrum", float(e), omega, Ip, n_cycles=float(ctx["n_cycles"]),
                        pts_per_cycle=int(ctx["pts_per_cycle"]))
        orders = np.asarray(q, float)
        spectra.append(np.asarray(s, float))
    ens = ctx.call("ensembles.Ensemble", wn, tuple(spectra), "parameter")
    mean = np.asarray(ctx.method(ens, "average")(lambda s: s), float)
    assert orders is not None
    floor = float(np.max(mean)) * 1e-9
    curves = [(orders, np.maximum(s, floor), "semiclassical.sfa.sfa_dipole_spectrum", "node spectra" if i == 0 else "",
               "quiet", "solid", "fine") for i, s in enumerate(spectra)]
    curves.append((orders, np.maximum(mean, floor), "ensembles.Ensemble.average", "weighted mean", "harmonic", "solid",
                   "thin"))
    # each node's cutoff Ip + 3.17 Up: the grid's range (the points per cycle) ends the drawn spectra, and the stronger
    # nodes' cutoffs can lie beyond it
    q_end = float(orders.max())
    capped = ctx.was_given("saturation") and bool(ctx["saturation"])   # read, and printed, only when given
    nodes_marks: tuple[Mark, ...] = ()
    cap_marks: tuple[Mark, ...] = ()
    if capped:
        # the saturation cap: a shot above I_sat empties the ground state on its pulse's rising edge, before its peak,
        # so its cutoff stops at the cutoff law at I_sat, where the view's n_cycles sin² pulse leaves 90 % ionized
        # (qhhg.saturation_field, ADK rates)
        e_sat = float(ctx.call("qhhg.saturation_field", omega, Ip, n_cycles=float(ctx["n_cycles"])))
        q_cap = float(ctx.call("semiclassical.cutoff_energy", Ip, e_sat, omega)) / omega
        n_cap = int(np.sum(En > e_sat))
        ctx.computed("I_sat/⟨I⟩", (e_sat / E0) ** 2, "qhhg.saturation_field", fmt=".3g",
                     text=f"I_sat = {(e_sat / E0) ** 2:.3g} ⟨I⟩: {n_cap} of {En.size} node cutoffs capped at "
                          f"H{q_cap:.1f}")
        nodes_marks = (mark("vline", ((e_sat / E0) ** 2,), "I_sat", "qhhg.saturation_field", anchor="nodes",
                            role="quiet", style="dashed"),)
        cap_marks = (mark("vline", (q_cap,), f"saturation cap H{q_cap:.1f}", "qhhg.saturation_field",
                          anchor="spectra", role="quiet", style="dashed", value=q_cap),)
    q_cut = np.array([float(ctx.call("semiclassical.cutoff_energy", Ip, min(float(e), e_sat) if capped else float(e),
                                     omega)) / omega for e in En])
    inside = q_cut <= q_end
    top_y = float(np.max(mean)) * 30
    cut_series = Series("scatter", {"x": q_cut[inside], "y": np.full(int(inside.sum()), top_y / 3.0)}, "driver",
                        "semiclassical.cutoff_energy",
                        label=lab("node cutoffs Ip + 3.17 Up" + (", capped at I_sat" if capped else ""),
                                  "semiclassical.cutoff_energy", anchor="spectra"))
    beyond = q_cut[~inside]
    w_beyond = float(wn[~inside].sum())
    ctx.computed("cutoffs beyond the range", int(beyond.size), "semiclassical.cutoff_energy",
                 text=(f"{beyond.size} of {q_cut.size} node cutoffs beyond H{q_end:.1f} (weight {w_beyond:.2f}): "
                       + ", ".join(f"H{q:.1f}" for q in np.sort(beyond))) if beyond.size else
                 f"every node cutoff within H{q_end:.1f}")
    marks = ()
    if beyond.size:
        # ending at the axis end, a decade above the cutoff dots
        marks = (mark("text", (0.995 * q_end, top_y * 3.0),
                      f"{beyond.size} cutoff{'s' if beyond.size != 1 else ''} beyond H{q_end:.1f} →",
                      "semiclassical.cutoff_energy", anchor="spectra"),)
    # two decades above the cutoff dots for the legend
    p_nodes = Plot("nodes", p_nodes_series, Axis("I/⟨I⟩", limits=(0.0, float(ctx["x_max"]))),
                   Axis("weight", limits=(0.0, 1.25 * float(wn.max()))), marks=nodes_marks,
                   title=f"the experiment's {rel.size} nodes and weights", legend=False)
    p2 = spectrum_panel("spectra", curves, title="single-atom spectra per node (undepleted SFA) and their weighted "
                                                 "mean", xlim=(0.0, q_end), ylim=(floor * 10, top_y * 100.0), span=2,
                        marks=marks + tuple(m for m in cap_marks if m.at[0] <= q_end))
    p2 = Plot(p2.id, p2.series + (cut_series,), p2.x, p2.y, marks=p2.marks, title=p2.title, span=p2.span)
    av = ctx.call("ensembles.ordering.average_validity", law_kind if law_kind != "coherent" else "coherent")
    finite = bool(getattr(driver, "moments_finite", True))
    m1, m2 = float(np.sum(wn * rel)), float(np.sum(wn * rel ** 2))
    tail_nodes = m2 / m1 ** 2
    ctx.computed("⟨I²⟩/⟨I⟩² of the nodes", tail_nodes, "experiment.ensemble_nodes", fmt=".3g")
    ctx.computed("⟨I⟩ of the nodes / ⟨I⟩", m1, "experiment.ensemble_nodes", fmt=".3f",
                 text=f"⟨I⟩ of the nodes / the stated ⟨I⟩ = {m1:.3f}")
    law_tail = {"bsv": 1.0 + 2.0 / float(getattr(driver, "n_modes", 1) or 1), "thermal": 2.0,
                "coherent": 1.0}.get(kind)                         # the gamma laws: 1 + 1/shape
    e_bsi = float(ctx.call("strong_field.ionization_rates.barrier_suppression_field", Ip))
    top = (float(En.max()) / e_bsi) ** 2
    checks_e: list[Check] = [verdict_check("phase-space average", str(av.get("status", "unknown")).replace("-", " "),
                            "ensembles.ordering.average_validity"),
              capability_check("experiment.run_experiment", "finite_moments", 1.0 if finite else 0.0,
                               name="finite moments"),
              check("top node I/I_BSI", top, (0.0, 1.0), "strong_field.ionization_rates.barrier_suppression_field"),
              verdict_check("spectral range", "cuts node cutoffs" if beyond.size else "covers the cutoffs",
                            "semiclassical.cutoff_energy",
                            statuses={"cuts node cutoffs": "edge", "covers the cutoffs": "inside"})]
    tail_text = ""
    if law_tail is not None and law_tail > 1.0:
        ctx.computed("⟨I²⟩/⟨I⟩² of the law", law_tail, "states.intensity_distribution", fmt=".3g")
        short = tail_nodes < 0.95 * law_tail
        checks_e.append(verdict_check("intensity tail", "under-weighted" if short else "sampled", "experiment.ensemble_nodes",
                                    statuses={"under-weighted": "edge", "sampled": "inside"}))
        if short:
            tail_text = (f" The {rel.size} nodes give ⟨I²⟩/⟨I⟩² = {tail_nodes:.3g} against the law's {law_tail:.3g}: "
                         f"they under-weight the high-intensity tail, which dominates the highest orders.")
    range_text = ""
    if beyond.size:
        # the grid that reaches them, by the library's headroom rule
        need = int(ctx.call("semiclassical.sfa.headroom_pts_per_cycle", float(np.max(beyond))))
        nodes_word = "node" if beyond.size == 1 else "nodes"
        range_text = (f" The grid of {int(ctx['pts_per_cycle'])} points per cycle ends the spectra at H{q_end:.1f}, "
                      f"before the cutoffs of {beyond.size} {nodes_word} (weight {w_beyond:.2f}; pts_per_cycle = "
                      f"{need}, semiclassical.sfa.headroom_pts_per_cycle, reaches them).")
    desc = (f"The intensity law of the {getattr(driver, 'name', type(driver).__name__)} driver with the "
            f"{rel.size} nodes and weights run_experiment uses ({nodes['scheme']}), the single-atom SFA spectrum at "
            f"each node and their weighted mean with each node's cutoff; the top node is at {top:.2f} of the "
            f"barrier-suppression intensity." + tail_text + range_text)
    return Drawn((p1, p_nodes, p2), "undepleted SFA per node (below barrier suppression), averaged over the driver's "
                 "intensity law with the experiment's nodes"
                 + ("; the node cutoffs capped at the saturation intensity (the spectra above it are not)"
                    if capped else ""), desc, checks=tuple(checks_e),
                 title="the intensity ensemble of quantum-driven HHG")


register_mechanism(MechanismView(
    name="intensity_ensemble", area=2, title="the intensity ensemble of quantum-driven HHG",
    applies_to=("ensembles.Ensemble", "drivers.Driver", "scenario:driver/*"),
    computes_with=("experiment.ensemble_nodes", "drivers.BSVDriver", "drivers.ThermalDriver", "drivers.CoherentDriver",
                   "states.intensity_distribution", "strong_field.ionization_rates.barrier_suppression_field",
                   "semiclassical.sfa.sfa_dipole_spectrum", "ensembles.Ensemble", "ensembles.Ensemble.average",
                   "ensembles.Ensemble.weights", "ensembles.Ensemble.members", "ensembles.Ensemble.validity",
                   "ensembles.ordering.average_validity", "semiclassical.cutoff_energy", "qhhg.saturation_field", "semiclassical.sfa.headroom_pts_per_cycle"),
    builder=f"{_MOD}:intensity_ensemble",
    params=(ViewParam("driver_kind", "bsv", choices=("bsv", "thermal", "coherent"), symbol="driver",
                      sources=("scenario:driver.kind",)),
            ViewParam("n_modes", 1.0, bounds=(1.0, 6.0), symbol="M", sources=("scenario:driver.params.n_modes",)),
            ViewParam("mean_E0", 0.0413, unit="a.u.", bounds=(0.03, 0.07), symbol="E0",
                      sources=("scenario:driver.E0_au",),
                      doc="the field at the mean intensity (0.0413 a.u.: 6×10¹³ W/cm², the top node below argon's "
                          "barrier suppression)"),
            ViewParam("omega", 0.057, unit="a.u.", bounds=(0.04, 0.08), symbol="ω",
                      sources=("scenario:driver.omega_au",)),
            ViewParam("Ip", 0.579, unit="eV", factor=_HARTREE_EV, bounds=(0.4, 0.9), symbol="Ip",
                      sources=("scenario:target.Ip",)),
            ViewParam("n_nodes", 8, bounds=(4, 12), symbol="nodes"), ViewParam("scheme", None),
            ViewParam("n_cycles", 4.0, bounds=(2.0, 16.0), symbol="cycles", sources=("scenario:driver.n_cycles",)),
            ViewParam("pts_per_cycle", 60, symbol="points per cycle"),
            ViewParam("x_max", 6.0, symbol="drawn to I/⟨I⟩"),
            ViewParam("saturation", False, symbol="saturation cap",
                      doc="True: each node's cutoff stops at the cutoff law at I_sat (qhhg.saturation_field: the "
                          "n_cycles sin² pulse leaves 90 % ionized)")),
    validity=("capability:experiment.run_experiment", "function:ensembles.ordering.average_validity",
              "model:undepleted SFA per node", "function:strong_field.ionization_rates.barrier_suppression_field"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_intensity_ensemble_nodes_are_the_experiments",
    notebooks=('0.11', '0.12', '1.7', '2.2', '5.5', '5.6'), slow_options={"pts_per_cycle=248": 0.42}, cold_ms=180.0))


# ---------------------------------------------------------------------------------------------------------------------
# conditioning
# ---------------------------------------------------------------------------------------------------------------------

def _norm_check(name: str, W: np.ndarray, x: np.ndarray, p: np.ndarray, source: str) -> Any:
    """The drawn Wigner function integrates to one on its grid: the window holds the state."""
    integral = float(np.trapezoid(np.trapezoid(W, x, axis=1), p))
    return deviation_check(name, integral, 1.0, 1e-3, source)


def conditioning(ctx: Context) -> Drawn:
    a = complex(ctx["alpha"])
    given = ctx["delta_alpha"]
    # one shift (unconditioned and conditioned side by side) or several, one conditioned state each
    shifts = tuple(complex(v) for v in given) if isinstance(given, (tuple, list, np.ndarray)) else (complex(given),)
    several = len(shifts) > 1
    if several:
        cs = [np.sqrt(2.0) * complex(a + d) for d in shifts] + [np.sqrt(2.0) * a]
        x0, x1 = min(c.real for c in cs) - 3.0, max(c.real for c in cs) + 3.0
        ph = max(abs(c.imag) for c in cs) + 3.0
        x = np.linspace(x0, x1, int(ctx["n_grid"]))
        p = np.linspace(-ph, ph, int(ctx["n_grid"]))
    else:
        d = shifts[0]
        c = np.sqrt(2.0) * complex(a + 0.5 * d)
        h = max(3.0, 2.0 * np.sqrt(2.0) * abs(d) + 2.5)
        x = np.linspace(c.real - h, c.real + h, int(ctx["n_grid"]))
        p = np.linspace(c.imag - h, c.imag + h, int(ctx["n_grid"]))
    vac = ctx.call("qed.CoherentSuperposition", [a], [1.0])
    Wv = np.asarray(ctx.method(vac, "wigner")(x, p), float)
    src = "qed.CoherentSuperposition.wigner"
    panels, checks = [], []
    for k, d in enumerate(shifts):
        at = f" (|δα| = {abs(d):.2f})" if several else ""
        cat = ctx.call("qed.conditioned_cat", a, d)
        Wc = np.asarray(ctx.method(cat, "wigner")(x, p), float)
        nc = float(_value(ctx.method(cat, "mean_photon_number")))
        ncat = float(ctx.call("qhhg.mean_photons_cat", d))
        # the state depends on α only through a shift: in the frame of α its photon number is the closed form
        frame = ctx.call("qed.conditioned_cat", 0.0, d)
        n_frame = float(_value(ctx.method(frame, "mean_photon_number")))
        checks.append(deviation_check("|⟨n⟩ in the frame of α − closed form|" + at, n_frame, ncat, 1e-9,
                                      "qhhg.mean_photons_cat"))
        checks.append(_norm_check("|∫W − 1| of the conditioned state" + at, Wc, x, p, src))
        if not several:
            disp = ctx.call("qed.hhg_displacement", a, d)
            Wd = np.asarray(ctx.method(disp, "wigner")(x, p), float)
            nd = float(_value(ctx.method(disp, "mean_photon_number")))
            ctx.computed("⟨n⟩ displaced", nd, "qed.CoherentSuperposition.mean_photon_number")
            ctx.computed("⟨n⟩ conditioned", nc, "qed.CoherentSuperposition.mean_photon_number")
            ctx.computed("⟨n⟩ of the cat in the frame of α", ncat, "qhhg.mean_photons_cat")
            checks.append(_norm_check("|∫W − 1| of the displaced state", Wd, x, p, src))
            panels.append(wigner_panel("displaced", x, p, Wd, src, vacuum=(Wv, src), title="unconditioned: |α + δα⟩",
                                       colorbar="W", reference="input |α⟩ (1/e)"))
            panels.append(wigner_panel("conditioned", x, p, Wc, src, vacuum=(Wv, src),
                                       title="conditioned on harmonic emission", colorbar="W",
                                       reference="input |α⟩ (1/e)"))
        else:
            xi = complex(ctx.call("qed.coherent_overlap", a, a + d))
            neg = float(ctx.call("qed.conditioned_mixtures.wigner_negativity", Wc, x, p))
            ctx.computed("⟨n⟩ conditioned" + at, nc, "qed.CoherentSuperposition.mean_photon_number")
            ctx.computed("negativity volume" + at, neg, "qed.conditioned_mixtures.wigner_negativity")
            panels.append(wigner_panel(f"conditioned{k}", x, p, Wc, src, vacuum=(Wv, src),
                                       title=f"|δα| = {abs(d):.2f}, |ξ| = {abs(xi):.2f}", colorbar="W",
                                       reference="input |α⟩ (1/e)"))
    if several:
        desc = (f"The driver after HHG for α = {abs(a):.3g}, conditioned on harmonic emission, at "
                f"{len(shifts)} shifts δα = {', '.join(f'{d.real:+.3g}{d.imag:+.3g}i' for d in shifts)}: from the "
                f"kitten D(α)|1⟩ at small |δα| through a cat to a coherent state as the overlap ξ = ⟨α|α + δα⟩ "
                f"vanishes, each with the 1/e contour of the input state |α⟩ dashed.")
        title = "the driver after HHG, conditioned on harmonic emission"
    else:
        d = shifts[0]
        desc = (f"The driver after HHG for α = {abs(a):.3g}, δα = {d.real:+.3g}: the unconditioned displaced coherent "
                f"state and the cat conditioned on harmonic emission (its Wigner function negative), each with the "
                f"1/e contour of the input state |α⟩ dashed.")
        title = "the driver after HHG: displaced and conditioned"
    return Drawn(tuple(panels), "back-action limit: the driver's state conditioned on harmonic emission", desc,
                 checks=tuple(checks), title=title, ncols=min(3, len(panels)))


register_mechanism(MechanismView(
    name="conditioning", area=2, title="the driver after HHG: displaced and conditioned",
    applies_to=("drivers.CoherentDriver",),
    computes_with=("qed.hhg_displacement", "qed.conditioned_cat", "qed.CoherentSuperposition",
                   "qed.CoherentSuperposition.wigner", "qed.CoherentSuperposition.mean_photon_number",
                   "qhhg.mean_photons_cat", "qed.coherent_overlap", "qed.conditioned_mixtures.wigner_negativity"),
    builder=f"{_MOD}:conditioning",
    params=(ViewParam("alpha", 2.0, bounds=(1.0, 3.0), symbol="α"),
            ViewParam("delta_alpha", -0.8, bounds=(-1.5, -0.3), symbol="δα",
                      doc="the driver's shift, or several (one conditioned state each)"),
            ViewParam("n_grid", 161, symbol="grid")),
    validity=("model:back-action limit",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_conditioning_cat_photon_number", notebooks=("2.3", "2.4"), cold_ms=6.5))


# ---------------------------------------------------------------------------------------------------------------------
# mode_chain
# ---------------------------------------------------------------------------------------------------------------------

#: the most modes drawn as a star and a chain graph; more are drawn as plots of their couplings and chain
CHAIN_GRAPH_MODES = 8


def mode_chain(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is not None:
        om = np.asarray(ctx.method(obj, "mode_frequencies")(), float)
        cpl = np.asarray(ctx.method(obj, "mode_couplings")(), float)
        names = [f"H{q}" for q in obj.orders]
        what = "a multimode QED chain"
    else:
        orders = [int(q) for q in ctx["orders"]]
        om = np.array(orders, float) * float(ctx["omega"])
        cpl = np.asarray(ctx["couplings"], float)[:len(orders)] * 1e-3            # given in 10⁻³ a.u.
        names = [f"H{q}" for q in orders]
        what = f"harmonics {orders[0]}–{orders[-1]}"
    cm = ctx.call("qedhhg.mode_chain.chain_mapping", om, cpl)
    eps, hop = np.asarray(cm["eps"], float), np.asarray(cm["hop"], float)
    ctx.computed("|c|", float(cm["coupling"]), "qedhhg.mode_chain.chain_mapping", unit="a.u.", fmt=".3g")
    ctx.computed("residual", float(cm["residual"]), "qedhhg.mode_chain.chain_mapping", fmt=".2g")
    n = om.size
    check_ = (check("residual", float(cm["residual"]), (0.0, 1e-8), "qedhhg.mode_chain.chain_mapping"),)
    if n > CHAIN_GRAPH_MODES:
        # more modes than a graph's labels hold: the star as the couplings against the frequencies, the chain as its
        # energies and hoppings against the site, in ω_L when
        # the modes are harmonics of one driver
        src = "qedhhg.mode_chain.chain_mapping"
        unit = float(ctx["omega"]) if obj is None else float(om.min() / min(obj.orders))
        uname = "ω_L" if unit > 0 else "a.u."
        unit = unit if unit > 0 else 1.0
        stems = (Series("segments", {"x0": om / unit, "y0": np.zeros(n), "x1": om / unit, "y1": np.abs(cpl)},
                        "harmonic", src, weight="thin"),
                 Series("scatter", {"x": om / unit, "y": np.abs(cpl)}, "harmonic", src))
        p1 = Plot("star", stems, Axis(f"mode frequency ω_q / {uname}"), Axis("coupling |c_q| (a.u.)"),
                  title=f"star: the {n} modes' couplings to the electron")
        k = np.arange(n, dtype=float)
        p2 = Plot("chain", (curve(k, eps / unit, src, role="harmonic", label=f"chain energies ε_k / {uname}",
                                  anchor="chain"),
                            Series("scatter", {"x": k, "y": eps / unit}, "harmonic", src),
                            curve(k[:-1] + 0.5, hop / unit, src, role="electron", label=f"hoppings t_k / {uname}",
                                  anchor="chain"),
                            Series("scatter", {"x": k[:-1] + 0.5, "y": hop / unit}, "electron", src)),
                  Axis("chain site k"), Axis(f"units of {uname}"),
                  marks=(mark("text", (0.5, float(np.max(eps / unit))), f"|c| = {float(cm['coupling']):.3g} a.u. "
                              "to site 0", src, anchor="chain"),),
                  title="the same modes as a chain")
        desc = (f"The {n} harmonic modes of {what}: their couplings to the electron against their frequencies, and "
                f"the chain of the Lanczos mapping, its on-site energies and hoppings against the site; the electron "
                f"couples to site 0 only, with |c| = {float(cm['coupling']):.3g} a.u.")
        return Drawn((p1, p2), "exact orthogonal mapping (Lanczos with full reorthogonalization)", desc,
                     checks=check_, title="star-coupled modes and their chain", ncols=2)
    star_nodes = (Node("atom", lab("electron", "qedhhg.mode_chain.chain_mapping", anchor="star"), "emitter",
                       role="electron"),) + tuple(
        Node(f"m{i}", lab(f"{names[i]}: ω = {om[i]:.3g} a.u.", "qedhhg.mode_chain.chain_mapping", anchor="star",
                          provenance="computed"), "mode", value=float(abs(cpl[i])), role="harmonic") for i in range(n))
    star_pos = {"atom": (0.0, 0.0)}
    for i in range(n):
        ang = np.pi / 2 - 2 * np.pi * i / n
        star_pos[f"m{i}"] = (float(np.cos(ang)), float(np.sin(ang)))
    star = Graph("star", star_nodes, tuple(Edge("atom", f"m{i}", "coupling", weight=float(abs(cpl[i])), role="electron")
                                           for i in range(n)), layout="given", positions=star_pos,
                 title="star: each mode coupled to the electron (width ∝ c_q)")
    chain_nodes = (Node("atom", lab("electron", "qedhhg.mode_chain.chain_mapping", anchor="chain"), "emitter",
                        role="electron"),) + tuple(
        Node(f"c{i}", lab(f"ε{i} = {eps[i]:.3g}", "qedhhg.mode_chain.chain_mapping", anchor="chain"), "chain mode",
             value=1.0, role="harmonic") for i in range(n))
    chain_pos = {"atom": (0.0, 0.0)}
    chain_pos.update({f"c{i}": (0.0, -float(i + 1)) for i in range(n)})
    edges = [Edge("atom", "c0", "coupling", weight=float(cm["coupling"]), role="electron",
                  label=lab(f"|c| = {float(cm['coupling']):.3g}", "qedhhg.mode_chain.chain_mapping", anchor="chain"))]
    edges += [Edge(f"c{i}", f"c{i + 1}", "hopping", weight=float(abs(hop[i])), role="harmonic",
                   label=lab(f"{hop[i]:.3g}", "qedhhg.mode_chain.chain_mapping", anchor="chain"))
              for i in range(n - 1)]
    chain = Graph("chain", chain_nodes, tuple(edges), layout="given", positions=chain_pos,
                  title="the same modes as a chain (a.u.; width ∝ coupling)")
    desc = (f"The {n} harmonic modes of {what} coupled to the electron as a star, and the equivalent chain of the "
            f"Lanczos mapping: the electron couples to the first chain mode only, with |c| = {float(cm['coupling']):.3g} "
            f"a.u., far weaker than the hoppings between the chain modes (on-site energies, hoppings and couplings all "
            f"in a.u.).")
    return Drawn((star, chain), "exact orthogonal mapping (Lanczos with full reorthogonalization)", desc,
                 checks=check_, title="star-coupled modes and their chain")


register_mechanism(MechanismView(
    name="mode_chain", area=2, title="star-coupled modes and their chain",
    applies_to=("qedhhg.MultimodeQEDChain",),
    computes_with=("qedhhg.mode_chain.chain_mapping", "qedhhg.MultimodeQEDChain.mode_frequencies",
                   "qedhhg.MultimodeQEDChain.mode_couplings"),
    builder=f"{_MOD}:mode_chain",
    params=(ViewParam("orders", (3, 5, 7, 9, 11), symbol="orders"),
            ViewParam("omega", 0.057, unit="a.u.", symbol="ω"),
            ViewParam("couplings", (1.0, 0.8, 0.6, 0.45, 0.3), symbol="c_q (10⁻³ a.u.)",
                      doc="the couplings of the modes to the electron, in 10⁻³ a.u.")),
    validity=("model:exact orthogonal mapping",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_mode_chain_is_tridiagonal", notebooks=("2.7",), cold_ms=0.6))


# ---------------------------------------------------------------------------------------------------------------------
# comb_graph
# ---------------------------------------------------------------------------------------------------------------------

def _pair_graph(ctx: Context, state: Any, names: list[str], title: str, gid: str) -> Graph:
    n = len(names)
    nodes = tuple(Node(f"m{i}", lab(names[i], "gaussian_multimode.MultimodeGaussianState.log_negativity",
                                    anchor=gid), "mode", role="quantum") for i in range(n))
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            red = ctx.method(state, "reduced")([i, j])
            en = float(ctx.method(red, "log_negativity")([0]))
            if en > 1e-3:
                edges.append(Edge(f"m{i}", f"m{j}", "entanglement", weight=en, role="quantum",
                                  label=lab(f"{en:.2f}", "gaussian_multimode.MultimodeGaussianState.log_negativity",
                                            anchor=gid) if n <= 6 else None))
    return Graph(gid, nodes, tuple(edges), layout="circular", title=title)


def _path_order(A: np.ndarray) -> Optional[list[int]]:
    """The nodes of a graph in their order along it when the graph is one path (a linear cluster), else ``None``."""
    n = A.shape[0]
    deg = (A != 0).sum(axis=1)
    if n < 2 or int((A != 0).sum()) != 2 * (n - 1) or deg.max() > 2:
        return None
    ends = [i for i in range(n) if deg[i] == 1]
    if len(ends) != 2:
        return None
    order, prev = [ends[0]], -1
    while len(order) < n:
        nxt = [j for j in np.nonzero(A[order[-1]])[0] if j != prev]
        if not nxt:
            return None
        prev = order[-1]
        order.append(int(nxt[0]))
    return order


def _cluster_of_state(ctx: Context, state: Any, A: np.ndarray) -> Drawn:
    """A Gaussian state on a graph: its modes as nodes, the graph's edges as the C_Z gates, and the nullifier variances
    Var(pᵢ − Σⱼ Aᵢⱼ xⱼ) against the vacuum's ½, which a cluster state has all below it."""
    n = int(np.asarray(state.cov).shape[0] // 2)
    if A.ndim != 2 or A.shape != (n, n):
        raise ValueError(f"comb_graph: the adjacency is {'×'.join(map(str, A.shape))}, the state has {n} modes")
    src = "photonic_time_crystal.nullifier_variances"
    nv = np.asarray(ctx.call(src, state, A)["variances"], float)
    nodes = tuple(Node(f"m{i}", lab(f"mode {i}: {nv[i]:.3g}", src, anchor="cluster"), "mode",
                       value=float(0.5 / max(nv[i], 1e-12)), role="quantum") for i in range(n))
    edges = tuple(Edge(f"m{i}", f"m{j}", "CZ", weight=float(A[i, j]), role="ink")
                  for i in range(n) for j in range(i + 1, n) if A[i, j] != 0.0)
    order = _path_order(A)
    g = Graph("cluster", nodes, edges, layout="given" if order else "circular",
              positions={f"m{i}": (float(k), 0.0) for k, i in enumerate(order)} if order else None,
              title="the cluster: modes, C_Z gates and nullifier variances")
    p2 = Plot("nullifiers", (Series("bars", {"x": np.arange(n, dtype=float), "y": nv}, "quantum", src),),
              Axis("mode", ticks=tuple((float(i), str(i)) for i in range(n)) if n <= 12 else ()),
              Axis("nullifier variance", limits=(0.0, 0.6)),
              marks=(mark("hline", (0.5,), "vacuum ½", src, anchor="nullifiers", role="quiet"),),
              title="nullifier variances (below ½: squeezed)")
    checks = (check("largest nullifier variance", float(nv.max()), (0.0, 0.5), src),)
    desc = (f"A Gaussian state of {n} modes on a graph of {len(edges)} edges: the modes as nodes linked by the C_Z "
            f"gates of the graph, and the nullifier variances Var(pᵢ − Σⱼ Aᵢⱼ xⱼ), from {nv.min():.3g} to "
            f"{nv.max():.3g}, against the vacuum's ½.")
    return Drawn((g, p2), "nullifiers δᵢ = pᵢ − Σⱼ Aᵢⱼ xⱼ of a Gaussian state on the graph A; a cluster state has "
                 "them all below the vacuum's ½", desc, checks=checks, title="a cluster state as a graph", ncols=2)


def comb_graph(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is not None:
        name = type(obj).__name__
        adjacency = ctx["adjacency"]
        if name == "MultimodeGaussianState" and adjacency is not None:
            return _cluster_of_state(ctx, obj, np.asarray(adjacency, float))
        if name == "Cumulants":
            state = ctx.method(obj, "to_state")("G")
        elif name == "KernelSource":
            state = ctx.method(ctx.method(obj, "cumulants")(), "to_state")("G")
        elif name == "MultimodeGaussianState":
            state = obj
        else:
            state = ctx.method(obj, "state")()
        n = int(np.asarray(state.cov).shape[0] // 2)
        # a mode by its label where the state names its modes ("seed", a harmonic order)
        held = getattr(state, "modes", None) or ()
        tags = [m if isinstance(m, str) else getattr(m, "label", None) for m in held] if len(held) == n else [None] * n

        def tag(v: Any) -> str:                   # a whole number without its ".0"
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                return f"{int(v)}" if float(v).is_integer() else f"{float(v):g}"
            return str(v)
        names = [f"mode {i}" + (f": {tag(tags[i])}" if tags[i] not in (None, "") else "") for i in range(n)]
        # the unit of the edge values
        g = _pair_graph(ctx, state, names, "pairwise log-negativity (ebits)", "pairs")
        return Drawn((g,), "Gaussian state from second-order correlations (pairwise E_N; multipartite structure is "
                     "not pairwise)", f"The {n} modes of a {name} as a graph, edges weighted by the pairwise "
                     f"log-negativity in ebits (log₂).", status="inside", title=f"the comb of a {name}", ncols=1)
    k = int(ctx["n_modes"])
    ws = np.linspace(-4.0, 4.0, int(ctx["n_grid"]))
    F = ctx.call("bsv_source.double_gaussian_jsa", ws, 1.0, 0.25)
    st = ctx.call("gaussian_multimode.comb_covariance_from_jsa", F(0.0), float(ctx["gain"]),
                  omega0=0.0, spacing=1.0, n_modes=k)                 # supermodes: their centres are not drawn
    adj = np.eye(k, k=1) + np.eye(k, k=-1)
    cl = ctx.call("gaussian_multimode.cluster_state", st, adj)
    nv = np.asarray(cl["nullifier_variances"], float)
    names = [f"supermode {i}" for i in range(k)]
    nodes = tuple(Node(f"m{i}", lab(f"{names[i]}: {nv[i]:.2f}", "gaussian_multimode.cluster_state", anchor="cluster"),
                       "mode", value=float(0.5 / max(nv[i], 1e-12)), role="quantum") for i in range(k))
    edges = tuple(Edge(f"m{i}", f"m{i + 1}", "CZ", role="ink") for i in range(k - 1))
    # a linear cluster drawn as the line it is (on a circle it read as a broken ring)
    g = Graph("cluster", nodes, edges, layout="given", positions={f"m{i}": (0.0, -float(i)) for i in range(k)},
              title="linear cluster of the supermodes: nullifier variances")
    p2 = Plot("nullifiers", (Series("bars", {"x": np.arange(k, dtype=float), "y": nv}, "quantum",
                                    "gaussian_multimode.cluster_state"),),
              Axis("supermode k"), Axis("nullifier variance", limits=(0.0, 0.6)),
              marks=(mark("hline", (0.5,), "vacuum ½", "gaussian_multimode.cluster_state", anchor="nullifiers",
                          role="quiet"),), title="nullifier variances (below ½: squeezed)")
    desc = (f"A linear cluster state built from the {k} Schmidt supermodes of a comb (gain {float(ctx['gain']):g}, "
            f"each squeezed by r_k = gain·√λ_k) by an active C_Z network: the supermodes as nodes on a line linked "
            f"by C_Z gates, with their nullifier variances e^(−2r_k)/2 against the vacuum's ½.")
    return Drawn((g, p2), "low-gain supermode picture of the comb; the C_Z network is an active Gaussian operation "
                 "(Menicucci et al. 2006)", desc, status="inside", title="a Gaussian comb as a cluster")


register_mechanism(MechanismView(
    name="comb_graph", area=2, title="a Gaussian comb as a graph",
    applies_to=("correlations.Cumulants", "sources.KernelSource", "qhhg.PairSource",
                "gaussian_multimode.MultimodeGaussianState"),
    computes_with=("bsv_source.double_gaussian_jsa", "gaussian_multimode.comb_covariance_from_jsa",
                   "gaussian_multimode.cluster_state", "gaussian_multimode.MultimodeGaussianState.reduced",
                   "gaussian_multimode.MultimodeGaussianState.log_negativity", "correlations.Cumulants.to_state",
                   "qhhg.PairSource.state", "sources.KernelSource.cumulants",
                   "photonic_time_crystal.nullifier_variances"),
    builder=f"{_MOD}:comb_graph",
    params=(ViewParam("n_modes", 6, bounds=(3, 8), symbol="modes"), ViewParam("gain", 1.0, bounds=(0.3, 2.0),
                                                                                symbol="gain"),
            ViewParam("n_grid", 64, symbol="grid"),
            ViewParam("adjacency", None, symbol="graph",
                      doc="a graph's adjacency matrix: a Gaussian state drawn as the cluster on it, with its "
                          "nullifier variances (photonic_time_crystal.nullifier_variances)")),
    validity=("model:low-gain supermode picture",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_comb_graph_nullifiers", notebooks=('1.10', '2.8', '2.11', '2.12', '3.6'), cold_ms=2.0))


# ---------------------------------------------------------------------------------------------------------------------
# click_statistics
# ---------------------------------------------------------------------------------------------------------------------

def _click_laws(ctx: Context, laws: Mapping[str, Any], N: int, eta: float) -> Drawn:
    """The clicks of given photon-number laws, one curve each, with the detectors' dark counts when they have them (as
    the single law is drawn)."""
    dark = float(ctx["dark_count_prob"])
    if dark > 0.0:
        fn = "measure.multiplexed_clicks"
        det = ctx.call("measure.ClickDetector", efficiency=eta, dark_count_prob=dark)
    else:
        fn = "hhg_click_statistics.click_histogram"
    series, checks, qbs = [], [], []
    for i, (label, pn) in enumerate(laws.items()):
        pn = np.asarray(pn, float)
        ck = ctx.call(fn, pn, N, det) if dark > 0.0 else ctx.call(fn, pn, N, eta)
        pk = np.asarray(ck["pk"], float)
        qb = float(ck["q_binomial"])
        qb = 0.0 if abs(qb) < 1e-12 else qb                    # the round-off of an exact zero (coherent light)
        qbs.append((label, qb))
        k = np.arange(pk.size, dtype=float)
        role = _ROLES[i % 6]
        series.append(curve(k, pk, fn, role=role, label=f"{label}: Q_B = {qb:+.3f}", anchor="clicks"))
        series.append(Series("scatter", {"x": k, "y": pk}, role, fn))
        ctx.computed(f"Q_B ({label})", qb, fn, fmt=".4g")
        checks.append(deviation_check(f"|Σ P(k) − 1| ({label})", float(pk.sum()), 1.0, 1e-6, fn))
        checks.append(deviation_check(f"|Σ P(n) − 1| of the law ({label})", float(pn.sum()), 1.0, 1e-6,
                                      "click_statistics: the given law"))
    with_dark = f", dark-count probability {dark:g}" if dark > 0.0 else ""
    p = Plot("clicks", tuple(series), Axis(f"clicks out of {N} detectors"), Axis("probability"),
             title=f"clicks of {N} detectors, efficiency {eta:g}{with_dark}")
    desc = (f"The distribution of clicks of {N} multiplexed click detectors (efficiency {eta:g}{with_dark}) for "
            f"{len(laws)} photon-number laws: " + "; ".join(f"{lb}, Q_B = {q:+.3g}" for lb, q in qbs) + ".")
    model = ("multiplexed click detection (equal splitting, efficiency η" + (", dark counts" if dark > 0.0 else "")
             + "): exact for the input law")
    return Drawn((p,), model, desc, checks=tuple(checks), title=f"clicks of {N} detectors", ncols=1)


def click_statistics(ctx: Context) -> Drawn:
    N, eta = int(ctx["n_detectors"]), float(ctx["efficiency"])
    if ctx["laws"] is not None:              # given laws: the view's own n̄ is not read, nor printed
        return _click_laws(ctx, dict(ctx["laws"]), N, eta)
    nbar = float(ctx["nbar"])
    n_max = int(np.ceil(max(40.0, 30.0 * nbar + 40.0)))
    obj = ctx.obj
    if obj is not None:
        pn = np.asarray(ctx.method(obj, "photon_distribution")(nbar, n_max), float)
        what = f"the {getattr(obj, 'name', type(obj).__name__)} driver"
        src = "drivers.Driver.photon_distribution"
    else:
        kind = ctx["kind"]
        if kind == "thermal":
            pn, src = ctx.call("states.thermal_pn", nbar, n_max), "states.thermal_pn"
        elif kind == "squeezed_vacuum":
            r = ctx.call("phasespace.squeezing_for_nbar", nbar)
            pn, src = ctx.call("states.squeezed_vacuum_pn", r, n_max), "states.squeezed_vacuum_pn"
        else:
            pn, src = ctx.call("states.coherent_pn", np.sqrt(nbar), n_max), "states.coherent_pn"
        what = {"thermal": "a thermal state", "squeezed_vacuum": "squeezed vacuum"}.get(kind, "a coherent state")
    dark = float(ctx["dark_count_prob"])
    coh = np.asarray(ctx.call("states.coherent_pn", np.sqrt(nbar), n_max), float)
    if dark > 0.0:
        # dark counts: each silent detector fires with the dark-count probability, as measure.multiplexed_clicks models
        # a ClickDetector of that probability
        det = ctx.call("measure.ClickDetector", efficiency=eta, dark_count_prob=dark)
        fn = "measure.multiplexed_clicks"
        ck = ctx.call(fn, np.asarray(pn, float), N, det)
        ref = ctx.call(fn, coh, N, det)
    else:
        fn = "hhg_click_statistics.click_histogram"
        ck = ctx.call(fn, np.asarray(pn, float), N, eta)
        ref = ctx.call(fn, coh, N, eta)
    k = np.arange(np.asarray(ck["pk"]).size)
    ctx.computed("Q_B", float(ck["q_binomial"]), fn)
    ctx.computed("⟨clicks⟩", float(ck["mean_clicks"]), fn)
    p = pn_panel("clicks", k, ck["pk"], fn, title=f"clicks of {N} detectors",
                 xlabel="clicks k", ylabel="P(k)", label=what,
                 reference=(k, ref["pk"], fn, "coherent input" + (" (binomial)" if dark == 0.0 else ", same dark counts")))
    desc = (f"The distribution of clicks of {N} multiplexed click detectors (efficiency {eta:g}"
            + (f", dark-count probability {dark:g}" if dark > 0 else "") + f") for {what} of mean "
            f"{nbar:g} photons (its photon law from {src}), against coherent light of the same mean; "
            f"Q_B = {float(ck['q_binomial']):.3g}.")
    total = float(np.sum(np.asarray(ck["pk"], float)))
    model = ("multiplexed click detection (equal splitting, efficiency η" + (", dark counts" if dark > 0 else "")
             + "): exact for the input law")
    return Drawn((p,), model, desc,
                 checks=(deviation_check("|Σ P(k) − 1|", total, 1.0, 1e-6, fn),
                         deviation_check("|Σ P(n) − 1| of the input", float(np.sum(pn)), 1.0, 1e-6, src)),
                 title=f"clicks of {what}", ncols=1)


register_mechanism(MechanismView(
    name="click_statistics", area=2, title="clicks of multiplexed detectors",
    applies_to=("drivers.Driver",),
    computes_with=("hhg_click_statistics.click_histogram", "states.coherent_pn", "states.thermal_pn",
                   "states.squeezed_vacuum_pn", "phasespace.squeezing_for_nbar", "drivers.Driver.photon_distribution",
                   "measure.multiplexed_clicks", "measure.ClickDetector"),
    builder=f"{_MOD}:click_statistics",
    params=(ViewParam("kind", "thermal", choices=("coherent", "thermal", "squeezed_vacuum")),
            ViewParam("nbar", 2.0, bounds=(0.2, 6.0), symbol="n̄"),
            ViewParam("n_detectors", 8, bounds=(2, 16), symbol="N"),
            ViewParam("efficiency", 0.5, bounds=(0.1, 1.0), symbol="η"),
            ViewParam("dark_count_prob", 0.0, bounds=(0.0, 0.2), symbol="p_dark",
                      doc="each detector's dark-count probability per gate (measure.multiplexed_clicks)"),
            ViewParam("laws", None, symbol="laws",
                      doc="photon-number laws to detect, {label: P(n)}: one curve each, in place of `kind`")),
    validity=("model:multiplexed click detection",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_click_statistics_binomial", notebooks=('2.10', '7.1', '7.5'), cold_ms=3.7))


# ---------------------------------------------------------------------------------------------------------------------
# resonant_entangler
# ---------------------------------------------------------------------------------------------------------------------

def resonant_entangler(ctx: Context) -> Drawn:
    orders = [float(q) for q in ctx["orders"]]
    rabi, det = float(ctx["rabi_peak"]), float(ctx["detuning"])
    if str(ctx["scan"]) == "rabi_peak" and det == 0.0:
        # on resonance the pair channel's weight R = Ω²/(Ω² + Δ²) is 1 at every Ω_R, so the scan is flat
        raise ValueError("resonant_entangler: on resonance (detuning 0) the pair channel's weight is 1 at every Rabi "
                         "frequency, so a scan of rabi_peak is flat; scan it at a detuning (detuning=0.5)")
    e = ctx.call("resonant_hhg_entangler.entangled_harmonic_state", orders, rabi_peak=rabi, detuning=det)
    xi = np.abs(np.asarray(e["xi"]))
    n = len(orders)
    nodes = tuple(Node(f"q{i}", lab(f"H{orders[i]:g}", "resonant_hhg_entangler.entangled_harmonic_state",
                                    anchor="modes"), "harmonic", value=float(xi[i, i]) if xi[i, i] > 0 else None,
                       role="harmonic") for i in range(n))
    edges = tuple(Edge(f"q{i}", f"q{j}", "two-mode squeezing", weight=float(xi[i, j]), role="quantum",
                       label=lab(f"{xi[i, j]:.2f}", "resonant_hhg_entangler.entangled_harmonic_state", anchor="modes"))
                  for i in range(n) for j in range(i + 1, n) if xi[i, j] > 1e-9)
    g = Graph("modes", nodes, edges, layout="circular", title="harmonic modes: squeezing couplings |ξ|")
    if str(ctx["scan"]) == "detuning":
        lv = ctx.call("resonant_hhg_entangler.logneg_vs_pump", orders, scan="detuning", rabi_peak=rabi)
    else:                                       # the Rabi frequency scanned at the given detuning
        lv = ctx.call("resonant_hhg_entangler.logneg_vs_pump", orders, scan="rabi_peak", detuning=det)
    xs = np.asarray(lv["values"], float)
    if lv["scan"] == "detuning":
        xs, xlabel = xs / rabi, "detuning Δ/Ω_R"
    else:
        xlabel = f"peak Rabi frequency Ω_R (a.u.), at Δ = {det:g}"
    p2 = Plot("pump", (curve(xs, lv["log_negativity"], "resonant_hhg_entangler.logneg_vs_pump",
                             role="quantum", anchor="pump"),
                       Series("scatter", {"x": xs, "y": np.asarray(lv["log_negativity"], float)}, "quantum",
                              "resonant_hhg_entangler.logneg_vs_pump")),
              Axis(xlabel), Axis("log-negativity E_N"),
              title=f"E_N of mode {lv['partition'][0]} against the rest")
    ctx.computed("r_eff", float(e["r_eff"]), "resonant_hhg_entangler.entangled_harmonic_state")
    desc = (f"The harmonic modes {', '.join(f'{q:g}' for q in orders)} of a resonantly driven two-level emitter with "
            f"their two-mode squeezing couplings (at Ω_R = {rabi:g}, Δ = {det:g}), and the log-negativity of a "
            f"bipartition against the pump "
            f"({'the detuning in units of the peak Rabi frequency Ω_R' if lv['scan'] == 'detuning' else f'the peak Rabi frequency at Δ = {det:g}'}: "
            f"only Ω_R/Δ enters the pair channel).")
    return Drawn((g, p2), "structural model: the couplings are inputs; Ω_R and Δ in common units", desc, status="inside",
                 title="a resonantly driven entangler of harmonics")


register_mechanism(MechanismView(
    name="resonant_entangler", area=2, title="a resonantly driven entangler of harmonics",
    applies_to=(),
    computes_with=("resonant_hhg_entangler.entangled_harmonic_state", "resonant_hhg_entangler.logneg_vs_pump"),
    builder=f"{_MOD}:resonant_entangler",
    params=(ViewParam("orders", (3, 5, 7), symbol="orders"),
            ViewParam("rabi_peak", 0.5, bounds=(0.2, 1.0), symbol="Ω_R",
                      doc="the peak Rabi frequency, in the units of the detuning (only Ω_R/Δ enters)"),
            ViewParam("scan", "detuning", choices=("detuning", "rabi_peak"), doc="the pump knob scanned"),
            ViewParam("detuning", 0.0, bounds=(0.0, 1.0), symbol="Δ",
                      doc="the detuning of the drawn state, and the one a scan of rabi_peak runs at (not 0)")),
    validity=("model:structural model: the couplings are inputs",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_resonant_entangler_without_bridge", notebooks=("2.11",), cold_ms=9.6))


# ---------------------------------------------------------------------------------------------------------------------
# pair_generation
# ---------------------------------------------------------------------------------------------------------------------

def _pair_object(ctx: Context) -> Drawn:
    obj = ctx.obj
    if type(obj).__name__ == "SFPGSource":
        eta = np.linspace(0.25, float(ctx["eta_max"]), int(ctx["n_grid"]))
        r = ctx.method(obj, "joint_spectral_amplitude")(eta)
        K = float(r["schmidt_number"])
        ctx.computed("K", K, "qhhg.SFPGSource.joint_spectral_amplitude")
        p = jsa_panel("jsa", r["eta"], r["eta"], r["jsa"], "qhhg.SFPGSource.joint_spectral_amplitude",
                      title="the biphoton JSA: anti-correlation stripes η + η′ = q", xlabel="η = ω/ω0",
                      ylabel="η′ = ω′/ω0")
        return Drawn((p,), "strong-field pair generation from the driven emitter's connected correlation",
                     f"The joint spectral amplitude of an SFPG source over η = ω/ω0 up to {float(ctx['eta_max']):g}, "
                     f"with its anti-correlation stripes; Schmidt number {K:.3g}.", status="inside",
                     title="strong-field pair generation: the source's JSA", ncols=1)
    amp = np.abs(np.asarray(ctx.method(obj, "pair_amplitude")()))
    sch = ctx.method(obj, "joint_schmidt")()
    ctx.computed("K", float(sch.K), "qhhg.PairSource.joint_schmidt")
    orders = np.asarray(obj.orders, float)
    p = Plot("amplitude", (Series("image", {"x": orders, "y": orders, "z": amp}, "ink", "qhhg.PairSource.pair_amplitude",
                                  cmap="sequential"),),
             Axis("harmonic q"), Axis("harmonic q′"), aspect="equal", colorbar="|pair amplitude|",
             title="pair amplitudes between the harmonic modes")
    return Drawn((p,), "pairs from the source's connected kernel (second order)", f"The pair amplitudes of a dipole "
                 f"source between harmonics {', '.join(f'{q:g}' for q in orders)}; Schmidt number {float(sch.K):.3g}.",
                 status="inside", title="strong-field pair generation: pair amplitudes", ncols=1)


def pair_generation(ctx: Context) -> Drawn:
    if ctx.obj is not None:
        return _pair_object(ctx)
    q = int(ctx["q"])
    w0 = float(ctx["omega0"])
    om = np.linspace(0.02 * q * w0, 0.98 * q * w0, int(ctx["n_grid"]))
    given = ctx.was_given("plateau_cutoff")
    if given:
        # the plateau's end as the notebook gives it, in the JSA's frequency units (those
        # of ω0's value); the drive's three-step cutoff, which sets it otherwise, is not computed
        plateau = float(ctx["plateau_cutoff"])
        qc = plateau / w0
    else:
        cut = ctx.call("qhhg.sfpg_cutoffs", float(ctx["Ip"]), float(ctx["E0"]), float(ctx["omega_drive"]))
        qc = float(cut["q_cutoff"])                                   # ω0 is the drive's photon: ω0 ≡ ω_drive
        plateau = qc * w0
    jsa = np.asarray(ctx.call("theory.sfpg_jsa", om, om, q, w0, float(ctx["pump_sigma"]), plateau_cutoff=plateau))
    ridge = ctx.call("theory.sfpg_energy_ridge", jsa, om, om)
    sch = ctx.call("theory.sfpg_schmidt_analysis", jsa)
    ctx.computed("K", float(sch["schmidt_number"]), "theory.sfpg_schmidt_analysis")
    # energies in units of ω0, as the axes read
    ctx.computed("⟨ω_s + ω_i⟩", float(ridge["sum_mean"]) / w0, "theory.sfpg_energy_ridge",
                 text=f"⟨ω_s + ω_i⟩ = {float(ridge['sum_mean']) / w0:.4g} ± {float(ridge['sum_std']) / w0:.3g} ω0 "
                      f"(|F|²-weighted)")
    if not given:
        ctx.computed("q_c", qc, "qhhg.sfpg_cutoffs")
    s = q * w0                                    # energy conservation: the pump's q photons
    lev = (EnergyLevel("g", 0.0, lab("ground", "theory.sfpg_jsa", anchor="energy", provenance="computed")),
           EnergyLevel("v", float(q), lab(f"{q} ω0 (virtual)", "theory.sfpg_jsa", anchor="energy")),
           EnergyLevel("m", 0.5 * q, lab("ω_i above ground", "theory.sfpg_jsa", anchor="energy"), column=1))
    tr = (Transition("g", "v", "absorb", label=lab(f"{q} drive photons", "theory.sfpg_jsa", anchor="energy"),
                     role="driver"),
          Transition("v", "m", "emit", label=lab("ω_s", "theory.sfpg_jsa", anchor="energy"), role="quantum"),
          Transition("m", "g", "emit", label=lab("ω_i", "theory.sfpg_jsa", anchor="energy"), role="quantum"))
    p1 = LevelScheme("energy", lev, tr, Axis("energy", "ω0"), title="two photons from q drive photons")
    xs = np.array([max(om[0], s - om[-1]), min(om[-1], s - om[0])]) / w0
    p2 = jsa_panel("jsa", om / w0, om / w0, jsa, "theory.sfpg_jsa", ridge=(xs, q - xs, "theory.sfpg_jsa"),
                   title=f"joint spectral amplitude, q = {q}", xlabel="ω_s (ω0)", ylabel="ω_i (ω0)",
                   ridge_label=f"ω_s + ω_i = {q} ω0")
    window = (f"the given plateau cutoff {plateau:.3g} ({qc:.3g} ω0)" if given else
              f"the three-step cutoff q_c ω0 = {qc:.3g} ω0")
    # what fixes K: a plateau that cuts the ridge inside the grid, or else the ridge's length on the grid and its width
    cuts = plateau < float(om[-1])
    k_text = (f"the Schmidt number K = {float(sch['schmidt_number']):.3g} depends on that window, which cuts the "
              f"ridge inside the grid" if cuts else
              f"the window lies beyond the grid (to {float(om[-1]) / w0:.3g} ω0), so the Schmidt number "
              f"K = {float(sch['schmidt_number']):.3g} is fixed by the ridge's length on the grid and its width √q σ")
    desc = (f"Strong-field pair generation: {q} drive photons (ω0 ≡ ω_drive) make a signal and an idler photon "
            f"(energy diagram), and the joint spectral amplitude about the energy-conservation line ω_s + ω_i = "
            f"{q} ω0 (its |F|²-weighted mean {float(ridge['sum_mean']) / w0:.4g} ω0); each photon's amplitude is flat "
            f"up to {window} (a phenomenological plateau), and {k_text}.")
    # the grid resolves the ridge: its |F|²-weighted mean within the q-photon envelope's width √q σ of q ω0 (with a
    # given plateau, the drive's cutoff is not checked: the window is the notebook's)
    ridge_check = deviation_check("|⟨ω_s + ω_i⟩ − q ω0| (ω0)", float(ridge["sum_mean"]) / w0, s / w0,
                                  float(np.sqrt(q)) * float(ctx["pump_sigma"]) / w0, "theory.sfpg_energy_ridge")
    checks = ((ridge_check,) if given else
              (check("q / q_c", q / qc if qc > 0 else float("inf"), (0.0, 1.0), "qhhg.sfpg_cutoffs"), ridge_check))
    return Drawn((p1, p2), "q-photon pair generation below the cutoff, single-photon amplitudes flat to "
                 + ("the given plateau cutoff" if given else "the three-step cutoff")
                 + " (sfpg_pair_rate is a phenomenological scaling and is not drawn)", desc,
                 checks=checks, title="strong-field pair generation")


register_mechanism(MechanismView(
    name="pair_generation", area=2, title="strong-field pair generation",
    applies_to=("qhhg.SFPGSource", "qhhg.PairSource"),
    computes_with=("theory.sfpg_jsa", "theory.sfpg_energy_ridge", "theory.sfpg_schmidt_analysis",
                   "qhhg.sfpg_cutoffs", "qhhg.SFPGSource.joint_spectral_amplitude", "qhhg.PairSource.pair_amplitude",
                   "qhhg.PairSource.joint_schmidt"),
    builder=f"{_MOD}:pair_generation",
    params=(ViewParam("q", 10, bounds=(4, 16), symbol="q"),
            ViewParam("omega0", 1.0, symbol="ω0", doc="the drive's photon energy in the JSA's units (ω0 ≡ ω_drive)"),
            ViewParam("pump_sigma", 0.3, bounds=(0.1, 0.6), symbol="σ_pump"),
            ViewParam("Ip", 0.579, unit="eV", factor=_HARTREE_EV, symbol="Ip"),
            ViewParam("E0", 0.0534, unit="a.u.", symbol="E0"), ViewParam("omega_drive", 0.057, unit="a.u.",
                                                                         symbol="ω_drive"),
            ViewParam("n_grid", 96, symbol="grid"), ViewParam("eta_max", 9.5, symbol="η_max"),
            ViewParam("plateau_cutoff", None, symbol="plateau cutoff",
                      doc="the end of each photon's flat amplitude, in the JSA's frequency units (those of ω0's "
                          "value); by default the drive's three-step cutoff q_c ω0 (qhhg.sfpg_cutoffs)")),
    validity=("model:q-photon pair generation below the cutoff",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_pair_generation_ridge_and_purity", cold_ms=1.4, notebooks=('7.13', '9.9')))


# ---------------------------------------------------------------------------------------------------------------------
# squeeze_buildup
# ---------------------------------------------------------------------------------------------------------------------

def squeeze_buildup(ctx: Context) -> Drawn:
    B, C, D = complex(ctx["B"]), float(ctx["C"]), float(ctx["D"])
    kappa = float(ctx["kappa"])
    r = ctx.call("dynamics.harmonic_buildup", B, C, D, kappa=kappa, n_max=int(ctx["n_max"]),
                 t_final=float(ctx["t_final"]), n_t=int(ctx["n_t"]))
    t = abs(B) * np.asarray(r["times"], float)                         # the dimensionless time |B| t (ħ = 1)
    n = np.asarray(r["mean_n"], float)
    g2 = np.asarray(r["g2"], float)
    sq = np.asarray(r["squeezing_db"], float)
    fs = r["final_state"]
    arr = np.asarray(fs.full() if hasattr(fs, "full") else fs)
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] > 1:
        # a density matrix (photon loss mixes the state): its diagonal, the integrator's noise (~1e-10) clipped at 0
        pn = np.clip(np.real(np.diag(arr)), 0.0, None)
    else:
        pn = np.abs(arr.ravel()) ** 2
    ctx.computed("⟨n⟩ (final)", float(n[-1]), "dynamics.harmonic_buildup")
    ctx.computed("g2 (final)", float(g2[-1]), "dynamics.harmonic_buildup")
    p1 = buildup_panel("n", t, ((n, "dynamics.harmonic_buildup", "⟨n⟩", "quantum", "solid"),),
                       title="photon number ⟨n⟩", ylabel="⟨n⟩", xlabel="|B| t")
    # a squeezed vacuum only without number terms and without loss
    pure = C == 0.0 and D == 0.0 and kappa == 0.0
    g2p = buildup_panel("g2", t, ((g2, "dynamics.harmonic_buildup", "g2", "harmonic", "solid"),),
                        title="g2 = 3 + 1/⟨n⟩" if pure else "g2", ylabel="g2", xlabel="|B| t")
    g2p = Plot(g2p.id, g2p.series, g2p.x, Axis("g2", limits=(0.0, max(8.0, 1.5 * float(g2[-1])))), title=g2p.title)
    sq_marks = []
    if kappa > 0.0:
        # photon loss: below threshold (κ > 4|B|) the squeezing relaxes to the intracavity limit of a degenerate
        # parametric oscillator at x = 4|B|/κ, never more than 3 dB (channels.intracavity_squeezing)
        x = 4.0 * abs(B) / kappa
        ctx.computed("x = 4|B|/κ", x, "dynamics.harmonic_buildup", fmt=".3g")
        if x < 1.0:
            db = float(ctx.call("channels.intracavity_squeezing", x)["squeezing_db"])
            ctx.computed("steady state", db, "channels.intracavity_squeezing", unit="dB", fmt=".3g")
            sq_marks.append(mark("hline", (db,), f"steady state {db:.2f} dB at x = {x:.2f} (at most 3 dB)",
                                 "channels.intracavity_squeezing", anchor="sq", role="quiet"))
    sq_curves = [(sq, "dynamics.harmonic_buildup", "squeezing (dB)", "quantum", "solid")]
    if pure:
        # squeezed vacuum, r = 2|B| t: 20 log₁₀(e) r dB, which the propagation reaches to its Fock cutoff
        sq_curves.append((20.0 * np.log10(np.e) * 2.0 * t, "closed form: 20 log₁₀(e) r dB, r = 2|B| t",
                          "closed form", "quiet", "dashed"))
        ctx.computed("|squeezing − closed form| (end)", abs(float(sq[-1]) - 20.0 * np.log10(np.e) * 2.0 * float(t[-1])),
                     "dynamics.harmonic_buildup", unit="dB", fmt=".2g")
    p2 = buildup_panel("sq", t, tuple(sq_curves), title="squeezing", ylabel="dB", xlabel="|B| t",
                       marks=tuple(sq_marks))
    p3 = pn_panel("ladder", np.arange(pn.size), pn, "dynamics.harmonic_buildup", title="photon ladder at the end",
                  role="quantum")
    pure = pure and kappa == 0.0
    desc = (f"A harmonic mode under the squeeze-and-number generator H = B a†² + B* a² + C a†a + D a a† "
            f"(B = {B.real:g}, C = {C:g}, D = {D:g}" + (f", photon loss κ = {kappa:g}" if kappa > 0 else "")
            + f"; ħ = 1, time as |B| t): its photon number, g2 and squeezing in "
            f"time, and the photon-number distribution at the end (n ≤ {pn.size - 1})"
            + (": squeezed vacuum with r = 2|B| t, ⟨n⟩ = sinh² r and g2 = 3 + 1/⟨n⟩ at every time." if pure else "."))
    trunc = float(pn[-2:].sum())                  # the top two Fock states: a squeezer fills one parity only
    checks = (check("P(top two Fock states)", trunc, (0.0, 1e-4), "dynamics.harmonic_buildup"),)
    return Drawn((p1, g2p, p2, p3), "Fock basis truncated at n_max (QuTiP)", desc, checks=checks,
                 title="the squeezing of a harmonic mode in time", ncols=2)


register_mechanism(MechanismView(
    name="squeeze_buildup", area=2, title="the squeezing of a harmonic mode in time",
    applies_to=(),
    computes_with=("dynamics.harmonic_buildup", "channels.intracavity_squeezing"),
    builder=f"{_MOD}:squeeze_buildup",
    params=(ViewParam("B", 0.5, bounds=(0.2, 0.8), symbol="B"), ViewParam("C", 0.0, symbol="C"),
            ViewParam("D", 0.0, symbol="D"), ViewParam("n_max", 36, bounds=(20, 60), symbol="n_max"),
            ViewParam("t_final", 1.0, symbol="t_final"), ViewParam("n_t", 30, symbol="n_t"),
            ViewParam("kappa", 0.0, symbol="κ", doc="photon loss rate (collapse operator √κ a)")),
    validity=("model:Fock basis truncated at n_max",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_squeeze_buildup_photon_number", requires=("qutip",),
    cold_ms=7.4, notebooks=('5.8',)))
