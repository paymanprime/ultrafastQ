# SPDX-License-Identifier: MIT
"""Area 8, free electrons and X-rays: the PINEM energy ladder, attosecond bunching of a modulated electron after a
drift, and nuclear EIT in a thin-film X-ray cavity."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scene import Axis, EnergyLevel, Label, LevelScheme, Plot, Series, Transition
from .panels import curve, lab, mark, pn_panel
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import capability_check, check

_MOD = "ultrafastq.viz.mechanisms.a08_free_electrons"


# ---------------------------------------------------------------------------------------------------------------------
# pinem_ladder
# ---------------------------------------------------------------------------------------------------------------------

def _loss_terms(g: float, n_max: int) -> int:
    """Losses enough for the Poisson law of mean |g|² to drop under 10⁻⁹ of its weight (the tolerance of
    ``hybrid.electron_heralded_light.loss_distribution``), and at least the ladder's ``n_max``."""
    from scipy.stats import poisson
    return max(int(n_max), int(poisson.isf(1e-10, max(g * g, 1e-12))) + 2)


def pinem_ladder(ctx: Context) -> Drawn:
    obj = ctx.obj
    n_max = int(ctx["n_max"])
    photons = str(ctx["photons"])
    # β is read only where a quantum light mode needs it a source without a field amplitude starts its mode in the
    # vacuum
    vacuum = (obj is not None and photons != "none" and hasattr(obj, "field_alpha")
              and getattr(obj, "field_alpha") is None and not ctx.was_given("beta"))
    if obj is not None and ctx.was_given("g_quantum"):
        beta = 0.0 if vacuum else abs(complex(ctx["beta"]))
        gq = complex(ctx["g_quantum"])                                     # the object's quantum coupling
        g = gq * beta
        if vacuum:
            ctx.forget("photons")                       # not coherent light: the vacuum, printed below
            ctx.computed("|β|", 0.0, f"{type(obj).__name__}.field_alpha",
                         text="light mode = vacuum, |β| = 0: the source has no field amplitude")
        else:
            ctx.computed("g = g_Q β", abs(g), "dynamics.QPinemInteraction", fmt=".4g")
    else:
        g = complex(abs(float(ctx["coupling"])) * np.exp(1j * float(ctx["phase"])))
        beta = abs(complex(ctx["beta"])) if photons != "none" else 1.0
        gq = g / beta
    c = np.asarray(ctx.call("dynamics.pinem_amplitudes", g, n_max), complex)
    k = np.arange(-n_max, n_max + 1, dtype=float)
    P = np.abs(c) ** 2
    kept = float(P.sum())
    ctx.computed("Σ|c_n|²", kept, "dynamics.pinem_amplitudes", fmt=".12g")
    src = "dynamics.pinem_amplitudes"
    reference = None
    notes: tuple[str, ...] = ()
    checks = [check("|1 − Σ|c_n|²|", abs(1.0 - kept), (0.0, 1e-9), "function:dynamics.pinem_amplitudes")]
    if photons != "none":
        n_ph = int(ctx["n_photon"])
        try:
            if photons == "thermal":
                nbar = beta ** 2                                            # the same mean photon number
                need = int(np.ceil(np.log(1e-7 * (1.0 + nbar)) / np.log(nbar / (1.0 + nbar)))) + 1
                n_ph = max(n_ph, need)                                      # top population below 1e-7
                ctx.computed("Fock states", n_ph, "states.thermal_pn", text=f"{n_ph} Fock states for thermal light")
                light = ctx.call("qutip_bridge.pn_to_qobj", ctx.call("states.thermal_pn", nbar, n_ph - 1))
                what = f"thermal light, n̄ = |β|² = {nbar:g}"
            else:
                light = ctx.call("qutip_bridge.superposition_to_qobj",
                                 ctx.call("qed.CoherentSuperposition", [beta], [1.0]), n_ph)
                what = "the vacuum" if vacuum else f"coherent light, |β| = {beta:g}"
            q = ctx.call("dynamics.QPinemInteraction", gq, n_max, n_ph)
            Pq = np.asarray(ctx.method(q, "sideband_probabilities")(light), float)
            top = float(ctx.call("qutip_bridge.check_truncation", light))
            reference = (k, Pq, "dynamics.QPinemInteraction.sideband_probabilities", f"quantum: {what}")
            dev = float(np.max(np.abs(Pq - P)))
            if not vacuum:                              # no classical comb to compare with: the field is absent
                ctx.computed("max |P_quantum − P_classical|", dev, "dynamics.QPinemInteraction.sideband_probabilities",
                             fmt=".3g")
            mean_q = float(np.sum(k * Pq))                                  # −|g_Q|² for any light state (S† a S)
            ctx.computed("quantum ⟨n⟩", mean_q, "dynamics.QPinemInteraction.sideband_probabilities", fmt=".4g",
                         text=f"quantum ⟨n⟩ = {mean_q:.4g} (−|g_Q|² = {-abs(gq) ** 2:.4g}: net emission into the mode)")
            checks.append(check("top Fock population", top, (0.0, 1e-6), "function:qutip_bridge.check_truncation"))
            if vacuum:                                  # spontaneous emission only: the Poisson loss law, in closed form
                law = np.asarray(ctx.call("hybrid.electron_heralded_light.loss_distribution", gq,
                                          _loss_terms(abs(gq), n_max)), float)[:n_max + 1]
                dev_v = float(np.max(np.abs(Pq[n_max::-1][:law.size] - law)))
                ctx.computed("max |P_quantum − Poisson loss|", dev_v,
                             "hybrid.electron_heralded_light.loss_distribution", fmt=".3g")
                checks.append(check("|P_quantum − e^(−|g_Q|²)|g_Q|^(2n)/n!|", dev_v, (0.0, 1e-9),
                                    "function:hybrid.electron_heralded_light.loss_distribution"))
        except ImportError:
            notes = ("QuTiP is not installed: the quantum ladder is left out (pip install qutip)",)
    title = f"the energy ladder, |g_Q| = {abs(gq):.3g}, the vacuum" if vacuum else \
        f"the energy ladder at |g| = {abs(g):.3g}"
    ladder = pn_panel("ladder", k, P, src, title=title, role="electron",
                      label="no field: the zero-loss line" if vacuum else "classical: J_n(2|g|)²", reference=reference,
                      xlabel="energy gain n (ħω)", ylabel="P(n)")
    edge = min(float(n_max), (abs(gq) ** 2 + 4.0 * abs(gq) + 4.5) if vacuum else (2.0 * abs(g) + 4.5))
    step = 2 if edge <= 12.0 else 5                                         # n is an integer: integer ticks
    top = int(edge // step) * step
    ticks = tuple((float(v), str(v).replace("-", "−")) for v in range(-top, top + 1, step))
    ladder = Plot(ladder.id, ladder.series, Axis("energy gain n (ħω)", limits=(-edge, edge), ticks=ticks),
                  Axis("P(n)", limits=(0.0, 1.75 * float(P.max()))), title=ladder.title)   # room for the legend
    if vacuum:
        # the loss law as the coupling grows to twice the drawn one (the classical comb of no field is the line alone)
        gs = np.linspace(0.0, 2.0 * abs(gq), int(ctx["n_couplings"]))
        law_src = "hybrid.electron_heralded_light.loss_distribution"
        Z = np.zeros((k.size, gs.size))
        for j, gg in enumerate(gs):              # the law to its own tolerance, drawn on the ladder's ±n_max
            w = np.asarray(ctx.call(law_src, float(gg), _loss_terms(float(gg), n_max)), float)[:n_max + 1]
            Z[n_max - np.arange(w.size), j] = w
        top_n = min(n_max, 4.0 * abs(gq) ** 2 + 8.0 * abs(gq) + 3.0)
        grow = Plot("growth", (Series("image", {"x": gs, "y": k, "z": Z}, "ink", law_src, cmap="sequential"),),
                    Axis("quantum coupling |g_Q|"), Axis("energy gain n (ħω)", limits=(-top_n, 2.0)),
                    marks=(mark("vline", (abs(gq),), f"|g_Q| = {abs(gq):.3g}", law_src, anchor="growth",
                                role="paper"),),
                    title="the loss law e^(−|g_Q|²)|g_Q|^(2n)/n! against the coupling", colorbar="P(n)",
                    legend=False)
        desc = (f"The PINEM energy ladder of an electron after a light mode in the vacuum, quantum coupling "
                f"|g_Q| = {abs(gq):.3g}: with no field to absorb from it only loses energy, by spontaneous emission into "
                f"the mode, n quanta with the Poisson law e^(−|g_Q|²)|g_Q|^(2n)/n! (mean loss |g_Q|² = "
                f"{abs(gq) ** 2:.3g}), and that law as the coupling grows to {2 * abs(gq):.3g}.")
        return Drawn((ladder, grow), "quantum PINEM: one photon mode in the vacuum, S = exp(g_Q b†a − g_Q* b a†): the "
                     "displacement of the vacuum conditioned on the electron's energy", desc, checks=tuple(checks),
                     title="the PINEM energy ladder", ncols=2, notes=notes)
    # the classical ladder as the coupling grows to twice the drawn one: the comb widens to |n| ≈ 2|g|
    gs = np.linspace(0.0, 2.0 * abs(g), int(ctx["n_couplings"]))
    Z = np.array([np.abs(np.asarray(ctx.call("dynamics.pinem_amplitudes", float(gg), n_max), complex)) ** 2
                  for gg in gs]).T                                         # rows: n, columns: |g|
    grow = Plot("growth", (Series("image", {"x": gs, "y": k, "z": Z}, "ink", src, cmap="sequential"),),
                Axis("coupling |g|"), Axis("energy gain n (ħω)", limits=(-min(n_max, 3.0 * abs(g) + 4),
                                                                        min(n_max, 3.0 * abs(g) + 4))),
                marks=(mark("vline", (abs(g),), f"|g| = {abs(g):.3g}", src, anchor="growth", role="paper"),),
                title="|c_n|² = J_n(2|g|)² against the coupling", colorbar="P(n)", legend=False)
    desc = (f"The PINEM energy ladder of an electron after a near field of coupling |g| = {abs(g):.3g}: the "
            f"probabilities |c_n|² = J_n(2|g|)² of gaining n photon energies"
            + (f", beside the ladder after a quantum light mode of {reference[3][9:]} at the same mean coupling, "
               f"shifted by the electron's net emission into the mode, ⟨n⟩ = −|g_Q|² = {-abs(gq) ** 2:.3g}"
               if reference is not None else "")
            + f", and the classical ladder as the coupling grows to {2 * abs(g):.3g}.")
    return Drawn((ladder, grow), "classical PINEM: an undepleted near field, c_n = J_n(2|g|)e^(inφ); quantum PINEM: "
                 "one photon mode, S = exp(g_Q b†a − g_Q* b a†)", desc, checks=tuple(checks),
                 title="the PINEM energy ladder", ncols=2, notes=notes)


register_mechanism(MechanismView(
    name="pinem_ladder", area=8, title="the PINEM energy ladder",
    applies_to=("dynamics.QPinemInteraction", "hybrid.PINEMSource"),
    computes_with=("dynamics.pinem_amplitudes", "qed.CoherentSuperposition", "qutip_bridge.superposition_to_qobj",
                   "states.thermal_pn", "qutip_bridge.pn_to_qobj", "qutip_bridge.check_truncation",
                   "dynamics.QPinemInteraction", "dynamics.QPinemInteraction.sideband_probabilities",
                   "hybrid.electron_heralded_light.loss_distribution"),
    builder=f"{_MOD}:pinem_ladder",
    params=(ViewParam("coupling", 1.5, bounds=(0.3, 3.0), symbol="|g|"),
            ViewParam("phase", 0.0, unit="rad", symbol="arg g"),
            ViewParam("g_quantum", None, symbol="g_Q", sources=("g", "g_quantum"),
                      doc="the quantum coupling of a QPinemInteraction or PINEMSource; g = g_Q β"),
            ViewParam("photons", "coherent", choices=("coherent", "thermal", "none"), symbol="light mode",
                      doc="the quantum ladder after coherent light |β⟩ or thermal light of the same mean photon number "
                          "(its density matrix); it depends on the light's photon-number distribution only (S "
                          "conserves the sum of electron and photon quanta), so these two stand for every state with "
                          "a Poisson or a geometric law"),
            ViewParam("beta", 3.0, bounds=(2.0, 4.0), symbol="|β|", sources=("field_alpha",),
                      doc="the coherent amplitude; thermal light has n̄ = |β|²"),
            ViewParam("n_photon", 60, symbol="Fock states", sources=("n_fock",),
                      doc="the light mode's Fock states (a PINEMSource's n_fock)"),
            ViewParam("n_max", 20, bounds=(10, 30), symbol="sidebands", sources=("n_sidebands",),
                      doc="the electron's sidebands on each side (a PINEMSource's n_sidebands)"),
            ViewParam("n_couplings", 61, symbol="couplings drawn")),
    validity=("function:dynamics.pinem_amplitudes", "function:qutip_bridge.check_truncation",
              "model:undepleted classical near field; one quantum light mode"),
    equations=(r"$c_n = J_n(2|g|)\,e^{in\varphi},\quad \sum_n |c_n|^2 = 1,\quad \langle n^2\rangle = 2|g|^2$",
               r"$S = \exp(g_Q\,b^\dagger a - g_Q^* b\,a^\dagger),\quad \langle n\rangle = -|g_Q|^2$",
               r"$|\beta\rangle,\ |\beta| \to \infty\ {\rm at\ fixed}\ g_Q\beta:\ P_n \to J_n(2|g_Q\beta|)^2$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_pinem_ladder_bessel_weights", release="2.33.0",
    notebooks=('0.11', '8.2', '8.5', '8.6'), cold_ms=29.0))


# ---------------------------------------------------------------------------------------------------------------------
# electron_bunching
# ---------------------------------------------------------------------------------------------------------------------

def electron_bunching(ctx: Context) -> Drawn:
    g = float(ctx["coupling"])
    n_max = int(ctx["n_max"])
    c = np.asarray(ctx.call("dynamics.pinem_amplitudes", g, n_max), complex)
    rho = ctx.call("dynamics.density_matrix", c)
    W0 = ctx.call("dynamics.electron_wigner", rho, n_theta=int(ctx["n_theta"]))
    oc = ctx.call("dynamics.optimal_compression", g, n_max=n_max, n_beta=int(ctx["n_beta"]), n_theta=int(ctx["n_theta"]))
    W1 = oc["wigner"]
    beta, frac = float(oc["beta"]), float(oc["fwhm_fraction"])
    kept = float(np.sum(np.abs(c) ** 2))                                   # the comb's weight inside ±n_max
    checks = (check("|1 − Σ|c_n|²|", abs(1.0 - kept), (0.0, 1e-9), "function:dynamics.pinem_amplitudes"),)
    betas, fracs = np.asarray(oc["betas"], float), np.asarray(oc["fractions"], float)
    flat = betas[np.isclose(fracs, frac, rtol=0.0, atol=1e-12)]       # the drifts at the smallest width on the grid
    n_th = int(ctx["n_theta"])
    ctx.computed("β_opt", beta, "dynamics.optimal_compression", fmt=".3g",
                 text=f"optimal drift β = {beta:.3f}; the {betas.size} drifts scanned give the smallest width from "
                      f"{flat.min():.3f} to {flat.max():.3f} (estimate 1/2|g| = {float(oc['beta_estimate']):.3f})")
    ctx.computed("FWHM", frac, "dynamics.optimal_compression", fmt=".3g",
                 text=f"peak FWHM above the profile's minimum = {frac:.3f} ± {1.0 / n_th:.3f} of the optical period "
                      f"(a count of the {n_th} phases)")
    src0, src1 = "dynamics.electron_wigner", "dynamics.optimal_compression"
    th0 = np.asarray(W0["theta"], float) / (2.0 * np.pi)
    th1 = np.asarray(W1["theta"], float) / (2.0 * np.pi)
    m_lim = min(float(np.max(np.abs(W0["m"]))), 2.0 * g + 4.0)

    def wpanel(pid: str, W: dict[str, Any], th: np.ndarray, src: str, title: str) -> Plot:
        return Plot(pid, (Series("image", {"x": th, "y": np.asarray(W["m"], float), "z": np.asarray(W["W"], float).T},
                                 "ink", src, cmap="diverging", norm="symmetric"),),
                    Axis("phase θ / 2π"), Axis("energy m (ħω)", limits=(-m_lim, m_lim)), title=title,
                    colorbar="W(θ, m)", legend=False)

    before = wpanel("before", W0, th0, src0, "Wigner function after the near field")
    after = wpanel("after", W1, th1, src1, f"after the optimal drift, β = {beta:.3g}")
    I0, I1 = np.asarray(W0["intensity"], float), np.asarray(W1["intensity"], float)
    peak = float(np.max(I1))
    k_pk = int(np.argmax(I1))
    dens = Plot("density",
                (curve(th1, I1, src1, role="electron", label=f"after the drift: FWHM {frac:.3f} T", anchor="density"),
                 curve(th0, I0, src0, role="quiet", label="before the drift", style="dashed", anchor="density")),
                Axis("phase θ / 2π (one optical period)"), Axis("density per radian (uniform 1/2π)",
                                                                 limits=(0.0, 1.6 * peak)),     # room for the legend
                marks=(mark("span", (th1[k_pk] - frac / 2, th1[k_pk] + frac / 2), "", src1,      # its width: the legend
                            anchor="density", role="electron"),),
                title="the attosecond bunch", span=2)
    desc = (f"An electron after a PINEM near field of coupling |g| = {g:g}: its Wigner function in phase and energy, "
            f"which has no density modulation yet (uniform 1/2π), and after the drift β = {beta:.3g} that shortens the "
            f"comb the most, which concentrates it into a peak {frac:.3f} of the optical period wide above the profile's "
            f"minimum (to the {n_th}-phase grid).")
    return Drawn((before, after, dens), "a pure electron energy comb, dispersed by a drift c_n → c_n e^(iβn²/2) (the "
                 "shear θ → θ + βn); the Wigner function on the half-integer lattice; the width is measured above the "
                 "profile's minimum, on the scanned grids", desc, checks=checks,
                 title="attosecond electron bunching", ncols=2)


register_mechanism(MechanismView(
    name="electron_bunching", area=8, title="attosecond electron bunching",
    applies_to=("dynamics.QPinemInteraction", "hybrid.PINEMSource"),
    computes_with=("dynamics.pinem_amplitudes", "dynamics.density_matrix", "dynamics.electron_wigner",
                   "dynamics.optimal_compression"),
    builder=f"{_MOD}:electron_bunching",
    params=(ViewParam("coupling", 1.5, bounds=(0.5, 3.0), symbol="|g|"),
            ViewParam("n_max", 20, bounds=(14, 30), symbol="sidebands"),
            ViewParam("n_theta", 241, symbol="phases"), ViewParam("n_beta", 121, symbol="drifts scanned")),
    validity=("function:dynamics.pinem_amplitudes",
              "model:a pure electron comb; drift as a quadratic phase in the energy index"),
    equations=(r"$W(\theta, m) = \frac{1}{2\pi}\sum_{n - n' = \cdots} \rho_{nn'}\,e^{-i(n - n')\theta}$",
               r"$\int W\,d\theta = |c_n|^2,\quad \sum_m W(\theta, m) = \frac{1}{2\pi}|\sum_n c_n e^{-in\theta}|^2$",
               r"$c_n \to c_n e^{i\beta n^2/2}\ (\theta \to \theta + \beta n),\quad \beta_{\rm opt} \approx 1/2|g|$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_electron_bunching_marginals", release="2.33.0",
    notebooks=('8.2', '8.3'), cold_ms=48.0))


# ---------------------------------------------------------------------------------------------------------------------
# nuclear_lambda
# ---------------------------------------------------------------------------------------------------------------------

def nuclear_lambda(ctx: Context) -> Drawn:
    N, g, kappa, gamma = float(ctx["n_nuclei"]), float(ctx["g"]), float(ctx["kappa"]), float(ctx["gamma"])
    om, span = float(ctx["control_coupling"]), float(ctx["detuning_range"])
    det = np.linspace(-span, span, int(ctx["n_detunings"]))
    d2 = float(ctx["node_detuning"])
    r = ctx.call("xray_qo.nuclear_eit_spectrum", N, g, kappa, gamma, om, det, node_detuning=d2)
    width = float(r["superradiant_width"])                              # γ + Γ_SR, the superradiant line's width
    gsr = width - gamma
    tr, rtr = float(r["transparency"]), float(r["reflection_transparency"])
    ctx.computed("Γ_SR", gsr, "xray_qo.nuclear_eit_spectrum", unit="γ", fmt=".3g",
                 text=f"Γ_SR = 4g²N/κ = {gsr:.3g} γ (line width γ + Γ_SR = {width:.3g} γ)")
    ctx.computed("transparency", tr, "xray_qo.nuclear_eit_spectrum", fmt=".4g")
    ctx.computed("reflection removed", rtr, "xray_qo.nuclear_eit_spectrum", fmt=".4g")
    src = "xray_qo.nuclear_eit_spectrum"

    def lam(t: str, a: str) -> Label:
        return lab(t, src, anchor=a)

    levels = (EnergyLevel("g", 0.0, lam("|g⟩", "scheme"), column=0),
              EnergyLevel("e1", 1.0, lam("|e₁⟩ antinode", "scheme"), column=0),
              EnergyLevel("e2", 1.0, lam("|e₂⟩ node", "scheme"), column=1))
    trans = (Transition("g", "e1", "absorb", label=lam(f"probe g√N = {g * np.sqrt(N):.3g}", "scheme"),
                        role="harmonic"),
             Transition("e1", "e2", "couple", label=lam(f"control Ω = {om:g}", "scheme"), role="field2"),
             Transition("e1", "g", "decay", label=lam(f"γ + Γ_SR = {width:.3g}", "scheme"), role="quiet"))
    scheme = LevelScheme("scheme", levels, trans, Axis("energy (not to scale)"),
                         columns=("superradiant", "subradiant"),
                         title=f"two ⁵⁷Fe layers as a Λ scheme (rates in γ; |e₂⟩ decays at γ = {gamma:g})")
    refl = Plot("reflectivity",
                (curve(det, r["reflectivity_with_control"], src, role="harmonic", label=f"with control, Ω = {om:g} γ",
                       anchor="reflectivity"),
                 curve(det, r["reflectivity_without_control"], src, role="ink", label="without control",
                       style="dashed", anchor="reflectivity"),
                 curve(det, r["reflectivity_empty_cavity"], src, role="quiet", label="empty cavity", style="dotted",
                       anchor="reflectivity")),
                Axis("detuning Δ (γ)"), Axis("reflectivity", limits=(0.0, 1.35)),
                title="the window in the superradiant line")
    absn = Plot("absorption",
                (curve(det, r["absorption_with_control"], src, role="harmonic", label="with control",
                       anchor="absorption"),
                 curve(det, r["absorption_without_control"], src, role="ink", label="without control",
                       style="dashed", anchor="absorption")),
                Axis("detuning Δ (γ)"), Axis("nuclear absorption −Im Σ", scale="log"),
                marks=(mark("vline", (d2,), f"transparency {tr:.3f}", src, anchor="absorption", role="quiet"),),
                title="the nuclear absorption", span=2)
    ratio = kappa / (g * np.sqrt(N))
    checks = (capability_check("xray_qo.NuclearCavity", "kappa_over_g_sqrtN", ratio, name="κ/(g√N)"),)
    regime = "an EIT window" if 2.0 * om < width else "an Autler–Townes doublet"
    desc = (f"Two ⁵⁷Fe ensembles in a thin-film cavity (κ = {kappa:g} γ, g√N = {g * np.sqrt(N):.3g} γ) as a Λ scheme "
            f"with the control coupling Ω = {om:g} γ: {regime} opens in the superradiant line of width γ + Γ_SR = "
            f"{width:.3g} γ. At the two-photon resonance Δ = Δ₂ = {d2:g} γ the nuclear absorption is {1.0 - tr:.3g} of "
            f"its value without control (transparency {tr:.3f}), and the nuclear part of the reflection "
            f"{1.0 - rtr:.3g} of its value.")
    return Drawn((scheme, refl, absn), "single excitation, one probed cavity mode; Ω is an input standing for the "
                 "coupling through the cavity's other modes, not computed from a layer structure", desc,
                 checks=checks, title="nuclear EIT in a thin-film cavity", ncols=2)


register_mechanism(MechanismView(
    name="nuclear_lambda", area=8, title="nuclear EIT in a thin-film cavity",
    applies_to=("xray_qo.NuclearCavity",),
    computes_with=("xray_qo.nuclear_eit_spectrum",),
    builder=f"{_MOD}:nuclear_lambda",
    params=(ViewParam("n_nuclei", 1.0e4, bounds=(1e3, 1e5), symbol="N", sources=("N",)),
            ViewParam("g", 0.3, bounds=(0.1, 0.5), symbol="g", unit="γ", sources=("g",)),
            ViewParam("kappa", 500.0, bounds=(300.0, 2000.0), symbol="κ", unit="γ", sources=("kappa",)),
            ViewParam("gamma", 1.0, symbol="γ", sources=("gamma",)),
            ViewParam("control_coupling", 1.0, bounds=(0.2, 6.0), symbol="Ω", unit="γ"),
            ViewParam("node_detuning", 0.0, symbol="Δ₂", unit="γ"),
            ViewParam("detuning_range", 15.0, symbol="Δ up to", unit="γ"),
            ViewParam("n_detunings", 401, symbol="detunings")),
    validity=("capability:xray_qo.NuclearCavity", "model:single excitation, one probed cavity mode"),
    equations=(r"$\Sigma(\Delta) = v^T(\Delta - H_n)^{-1}v,\quad A(\Delta) = -{\rm Im}\,\Sigma(\Delta)$",
               r"$1 - A_\Omega/A_0 = 4\Omega^2/(\gamma^2 + 4\Omega^2)\ {\rm at\ resonance}$",
               r"$\Gamma_{\rm SR} = 4g^2N/\kappa$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_nuclear_lambda_transparency", release="2.33.0",
    notebooks=('8.13',), cold_ms=16.0))
