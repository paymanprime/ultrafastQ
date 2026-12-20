# SPDX-License-Identifier: MIT
"""Area 3, attosecond quantum optics: RABBITT paths and sidebands, an attosecond pulse train, quantum streaking and the
timing of trains over the shots of a fluctuating driver."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..scene import Axis, EnergyLevel, LevelScheme, Plot, Series, Transition
from .panels import curve, lab, mark, sideband_trace_panel
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import capability_check, check, deviation_check

_MOD = "ultrafastq.viz.mechanisms.a03_attosecond"
_HARTREE_EV = 27.211386245988
_AU_FS = 2.4188843265857e-2
_AU_AS = 24.188843265857


# ---------------------------------------------------------------------------------------------------------------------
# rabbitt_paths
# ---------------------------------------------------------------------------------------------------------------------

def rabbitt_paths(ctx: Context) -> Drawn:
    omega, Ip = float(ctx["omega"]), float(ctx["Ip"])
    orders = [int(q) for q in ctx["orders"]]
    lad = ctx.call("atto_interferometry.rabbitt_ladder", omega, Ip, orders)
    eh = np.asarray(lad["harmonic_energy"], float) * _HARTREE_EV
    es = np.asarray(lad["sideband_energy"], float) * _HARTREE_EV
    # each level by its order; its energy is the axis' (a label that repeated it ran into the axis' ticks)
    levels = [EnergyLevel(f"H{q}", float(e), lab(f"H{q}", "atto_interferometry.rabbitt_ladder", anchor="ladder",
                                                 value=float(e), unit="eV"), column=0)
              for q, e in zip(lad["orders"], eh)]
    levels += [EnergyLevel(f"SB{q}", float(e), lab(f"SB{q}", "atto_interferometry.rabbitt_ladder", anchor="ladder",
                                                   value=float(e), unit="eV"), column=1)
               for q, e in zip(lad["sidebands"], es)]
    trans = []
    for path in lad["paths"]:
        sb = int(path["sideband"])
        qa, qe = int(path["absorb"][0]), int(path["emit"][0])
        trans.append(Transition(f"H{qa}", f"SB{sb}", "absorb", role="driver"))
        trans.append(Transition(f"H{qe}", f"SB{sb}", "emit", role="driver"))
    ladder = LevelScheme("ladder", tuple(levels), tuple(trans), Axis("photoelectron energy", "eV"),
                         columns=("harmonics", "sidebands"), title="E = qħω − Ip: absorb or emit one IR photon")
    period = np.pi / omega
    delays = np.linspace(0.0, 2.0 * period, int(ctx["n_delays"]))
    kind = ctx["dressing"]
    nbar = float(ctx["nbar"])
    if kind == "coherent":
        mom = ctx.call("atto_interferometry.dressing_moments", "coherent", alpha=float(np.sqrt(nbar)))
    elif kind == "thermal":
        mom = ctx.call("atto_interferometry.dressing_moments", "thermal", n=nbar)
    else:                                     # the squeeze angle as the question takes it
        mom = ctx.call("atto_interferometry.dressing_moments", "squeezed_vacuum", r=float(np.arcsinh(np.sqrt(nbar))),
                       theta=float(ctx["squeeze_angle"]))
    # the two pathways: absorption M_a = e^{iφ_atomic}, emission M_e of relative size |M_e/M_a| (the question
    # rabbitt_dressing_visibility's pathway_ratio)
    sig = ctx.call("atto_interferometry.quantum_dressing_rabbitt", mom, delays, omega,
                   M_a=np.exp(1j * float(ctx["atomic_phase"])), M_e=float(ctx["pathway_ratio"]))
    vis = float(sig["visibility"])
    phi = float(sig["phase"])
    ctx.computed("visibility", vis, "atto_interferometry.quantum_dressing_rabbitt")
    ctx.computed("φ", phi, "atto_interferometry.quantum_dressing_rabbitt", unit="rad",
                 text=f"φ = arg(M_a M_e* ⟨a²⟩) = {phi:.3g} rad")
    words = {"coherent": "coherent", "thermal": "thermal", "squeezed_vacuum": "squeezed-vacuum"}[str(kind)]
    trace = sideband_trace_panel("trace", delays * _AU_FS, sig["signal"], "atto_interferometry.quantum_dressing_rabbitt",
                                 title=f"a sideband against delay: {words} dressing, n̄ = {nbar:g}",
                                 marks=(mark("text", (0.02 * delays[-1] * _AU_FS, float(np.max(sig["signal"]))),
                                             f"visibility {vis:.3f}", "atto_interferometry.quantum_dressing_rabbitt",
                                             anchor="trace"),))
    desc = (f"RABBITT with harmonics {orders[0]}–{orders[-1]} of ω = {omega:g} a.u. on Ip = {Ip * _HARTREE_EV:.2f} eV: "
            f"the harmonics and sidebands at their photoelectron energies with the absorption and emission paths, and "
            f"a sideband's oscillation against delay for a {words} dressing field, S ∝ 1 + V cos(2ωτ + φ) with "
            f"visibility V = {vis:.3f} and φ = arg(M_a M_e* ⟨a²⟩) = {phi:.3g} rad.")
    # the visibility against the closed form of the dressing state's moments, and the drawn trace's own fringe
    n_mom, a2 = float(np.real(mom["n"])), complex(mom["a2"])
    Ma, Me = abs(np.exp(1j * float(ctx["atomic_phase"]))), abs(float(ctx["pathway_ratio"]))
    closed = 2.0 * Ma * Me * abs(a2) / (Ma ** 2 * n_mom + Me ** 2 * (n_mom + 1.0))
    A = np.column_stack([np.ones_like(delays), np.cos(2.0 * omega * delays), np.sin(2.0 * omega * delays)])
    c0, c2, s2 = np.linalg.lstsq(A, np.asarray(sig["signal"], float), rcond=None)[0]
    checks = (deviation_check("|V − 2|M_a M_e ⟨a²⟩|/(|M_a|²n̄ + |M_e|²(n̄+1))|", vis, closed, 1e-9,
                              "atto_interferometry.dressing_moments"),
              deviation_check("|V of the drawn trace's fringe − V|", float(np.hypot(c2, s2) / c0), vis, 1e-6,
                              "atto_interferometry.quantum_dressing_rabbitt"))
    return Drawn((ladder, trace), "second order in the dressing field", desc, checks=checks,
                 title="RABBITT: harmonics, sidebands and their paths")


register_mechanism(MechanismView(
    name="rabbitt_paths", area=3, title="RABBITT: harmonics, sidebands and their paths",
    applies_to=("scenario:target/atom/*",),
    computes_with=("atto_interferometry.rabbitt_ladder", "atto_interferometry.dressing_moments",
                   "atto_interferometry.quantum_dressing_rabbitt"),
    builder=f"{_MOD}:rabbitt_paths",
    params=(ViewParam("omega", 0.057, unit="a.u.", symbol="ω", sources=("scenario:driver.omega_au",)),
            ViewParam("Ip", 0.579, unit="eV", factor=_HARTREE_EV, symbol="Ip", sources=("scenario:target.Ip",)),
            ViewParam("orders", (13, 15, 17, 19, 21, 23), symbol="harmonics"),
            ViewParam("dressing", "coherent", choices=("coherent", "thermal", "squeezed_vacuum")),
            ViewParam("nbar", 4.0, bounds=(0.5, 10.0), symbol="n̄"),
            ViewParam("atomic_phase", 0.3, unit="rad", symbol="atomic phase"),
            ViewParam("pathway_ratio", 1.0, bounds=(0.2, 2.0), symbol="|M_e/M_a|",
                      doc="the emission pathway's amplitude over the absorption's"),
            ViewParam("squeeze_angle", 0.0, unit="rad", symbol="θ", doc="squeezed vacuum: the squeeze angle"),
            ViewParam("n_delays", 201, symbol="delays")),
    validity=("model:second order in the dressing field",),
    equations=(r"$E_q = q\hbar\omega - I_p$", r"$S_{2n}(\tau) \propto 1 + V\cos(2\omega\tau + \varphi)$",
               r"$\varphi = \arg(M_a M_e^{*}\langle a^2\rangle)$", r"$V_{\rm coherent} = 2\bar n/(2\bar n + 1)$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_rabbitt_paths_visibility", notebooks=('3.3', '7.15'), cold_ms=1.2))


# ---------------------------------------------------------------------------------------------------------------------
# attosecond_train
# ---------------------------------------------------------------------------------------------------------------------

def attosecond_train(ctx: Context) -> Drawn:
    orders = list(range(int(ctx["q_min"]), int(ctx["q_max"]) + 1, 2))
    I, Ip, omega = float(ctx["intensity_wcm2"]), float(ctx["Ip"]), float(ctx["omega"])
    prof = ctx.call("atto_interferometry.attosecond_trains.train_profile", None, orders, I, Ip, omega)
    t = np.asarray(prof["t"], float) * _AU_AS
    inten = np.asarray(prof["intensity"], float)
    fwhm, timing = float(prof["fwhm"]) * _AU_AS, float(prof["timing"]) * _AU_AS
    ctx.computed("FWHM", fwhm, "atto_interferometry.attosecond_trains.train_profile", unit="as", fmt=".4g")
    ctx.computed("timing", timing, "atto_interferometry.attosecond_trains.train_profile", unit="as", fmt=".4g")
    p = Plot("train", (curve(t, inten / max(float(inten.max()), 1e-300),
                             "atto_interferometry.attosecond_trains.train_profile", role="harmonic", anchor="train"),),
             Axis("t from the field maximum (as)"), Axis("intensity / its peak", limits=(0.0, 1.3)),   # room for labels
             # one text for the line and the span, beside the line (the span's own text sat on the line)
             marks=(mark("span", (timing - fwhm / 2, timing + fwhm / 2), "",
                         "atto_interferometry.attosecond_trains.train_profile", anchor="train", role="harmonic"),
                    mark("vline", (timing,), f"timing {timing:.0f} as\nFWHM {fwhm:.1f} as",
                         "atto_interferometry.attosecond_trains.train_profile", anchor="train", role="quiet")),
             title=f"one burst of the train: H{orders[0]}–H{orders[-1]} at {I:.3g} W/cm²")
    desc = (f"One burst of the attosecond train of harmonics {orders[0]}–{orders[-1]} at {I:.3g} W/cm² "
            f"(Ip = {Ip * _HARTREE_EV:.2f} eV): FWHM {fwhm:.1f} as, centred {timing:.0f} as after the field maximum.")
    # the short branch's return times exist up to the cutoff: every order of the train must lie below it
    E0 = float(ctx.call("utils.intensity_wcm2_to_E0_au", I))
    q_cut = float(ctx.call("semiclassical.cutoff_energy", Ip, E0, omega)) / omega
    return Drawn((p,), "harmonic phases from the classical three-step return times of the short branch (no "
                 "quantum-orbit corrections), a flat plateau of equal amplitudes", desc,
                 # the ratio it is, as the animation's check already printed it
                 checks=(check(f"H{orders[-1]} / H{q_cut:.1f}, the cutoff (Ip + 3.17 Up)/ω", float(orders[-1]) / q_cut,
                               (0.0, 1.0), "semiclassical.cutoff_energy"),),
                 title="an attosecond pulse train", ncols=1)


register_mechanism(MechanismView(
    name="attosecond_train", area=3, title="an attosecond pulse train",
    applies_to=("scenario:target/atom/*",),
    computes_with=("atto_interferometry.attosecond_trains.train_profile", "semiclassical.cutoff_energy",
                   "utils.intensity_wcm2_to_E0_au"),
    builder=f"{_MOD}:attosecond_train",
    params=(ViewParam("intensity_wcm2", 1.5e14, unit="W/cm²", bounds=(0.8e14, 2.5e14), symbol="I",
                      sources=("scenario:driver.mean_intensity_wcm2",)),
            ViewParam("Ip", 0.579, unit="eV", factor=_HARTREE_EV, symbol="Ip", sources=("scenario:target.Ip",)),
            ViewParam("omega", 0.057, unit="a.u.", symbol="ω", sources=("scenario:driver.omega_au",)),
            ViewParam("q_min", 13, symbol="q_min"), ViewParam("q_max", 25, symbol="q_max")),
    validity=("model:classical three-step return times of the short branch",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_attosecond_train_fwhm", notebooks=("3.1", "3.13"),
    cold_ms=680.0))


# ---------------------------------------------------------------------------------------------------------------------
# streaking_map
# ---------------------------------------------------------------------------------------------------------------------

def streaking_map(ctx: Context) -> Drawn:
    omega, kappa = float(ctx["omega"]), float(ctx["coupling"])
    p0, s0 = float(ctx["p0"]), float(ctx["sigma0_sq"])
    obj = ctx.obj
    if obj is not None:
        state, what = obj, "the given state"
    elif ctx["state"] == "squeezed":
        state, what = ctx.call("states.GaussianState.squeezed_vacuum", float(ctx["r"])), \
            f"squeezed vacuum (r = {float(ctx['r']):g})"
    elif ctx["state"] == "displaced_squeezed":
        sq = ctx.call("states.GaussianState.squeezed_vacuum", float(ctx["r"]))
        state = ctx.method(sq, "displaced")(complex(ctx["alpha"]))
        what = f"a displaced squeezed state (α = {abs(complex(ctx['alpha'])):g}, r = {float(ctx['r']):g})"
    else:
        state, what = ctx.call("states.GaussianState.coherent", complex(ctx["alpha"])), \
            f"a coherent state (α = {abs(complex(ctx['alpha'])):g})"
    delays = np.linspace(0.0, 2.0 * 2 * np.pi / omega, int(ctx["n_delays"]))
    # the momentum range from the trace's own moments
    first = ctx.call("quantum_streaking.streaking_trace", state, delays, omega=omega, coupling=kappa, p0=p0,
                     sigma0_sq=s0)
    width = float(np.max(np.abs(np.asarray(first["mean_p"], float) - p0))) + \
        6.0 * float(np.sqrt(np.max(np.asarray(first["var_p"], float))))
    pg = np.linspace(p0 - width, p0 + width, int(ctx["n_p"]))
    tr = ctx.call("quantum_streaking.streaking_trace", state, delays, omega=omega, coupling=kappa, p0=p0,
                  sigma0_sq=s0, p_grid=pg)
    d_fs = delays * _AU_FS
    spec = np.asarray(tr["spectrogram"], float)
    img = Series("image", {"x": d_fs, "y": pg, "z": spec.T}, "ink", "quantum_streaking.streaking_trace",
                 cmap="sequential")
    mean = curve(d_fs, tr["mean_p"], "quantum_streaking.streaking_trace", role="paper", style="dashed",
                 label="mean p(τ)", anchor="map")
    p1 = Plot("map", (img, mean), Axis("delay τ (fs)"), Axis("final momentum p (a.u.)"),
              title="photoelectron spectrogram", colorbar="probability density", legend=False, span=2)
    p2 = Plot("var", (curve(d_fs, tr["var_p"], "quantum_streaking.streaking_trace", role="quantum", label="var p",
                            anchor="var"),
                      curve(d_fs, tr["var_p_quantum"], "quantum_streaking.streaking_trace", role="quiet",
                            style="dashed", label="its quantum part", anchor="var")),
              Axis("delay τ (fs)"), Axis("var p (a.u.)", limits=(0.0, 1.45 * float(np.max(tr["var_p"])))),
              # the shot noise a coherent field gives, σ₀² + κ²/2 (Var X = ½): the level a squeezed field dips below
              marks=(mark("hline", (s0 + 0.5 * kappa ** 2,), "shot noise σ₀² + κ²/2 (coherent light)",
                          "closed form: the shot noise of a coherent field, σ₀² + κ²/2", anchor="var", role="quiet"),),
              title="momentum variance", span=2)                              # headroom for the legend
    reg = ctx.call("quantum_streaking.certification_regime", kappa, s0, omega)
    rho = float(reg["vacuum_to_width_ratio"])
    ctx.computed("ρ = κ²/2σ₀²", rho, "quantum_streaking.certification_regime")
    # the impulsive model's own limit, as inference_chain checks it: a photoelectron of width σ₀ lasts at least τ = 1/(2
    # p₀ σ₀); the library's release-time model at that duration gives the minimum variance such an electron would see,
    # against the state's own
    tau_tl = 1.0 / (2.0 * p0 * np.sqrt(s0))
    smear = ctx.call("quantum_streaking.streaking_trace", state, delays, omega=omega, coupling=kappa, p0=p0,
                     sigma0_sq=s0, wavepacket={"tau_e": tau_tl})
    truth = float(ctx.call("observables.evaluate", "min_variance", state).value)
    v_tl = float(np.min((np.asarray(smear["var_p"], float) - s0) / kappa ** 2))
    bias = (v_tl - truth) / truth
    ctx.computed("V_min at the transform limit", v_tl, "quantum_streaking.streaking_trace", fmt=".4f",
                 text=f"V_min seen by a transform-limited photoelectron (τ_e = {tau_tl * _AU_FS * 1e3:.0f} as): "
                      f"{v_tl:.4f}, {100 * bias:+.1f} % from the state's {truth:.4f}")
    checks = (capability_check("quantum_streaking.streaking_trace", "rho", rho, name="ρ"),
              check("V_min bias at the transform limit", bias, (-0.1, 0.1),
                    "function:quantum_streaking.streaking_trace"))
    desc = (f"Quantum streaking of {what}: the photoelectron spectrogram over two IR periods with its mean momentum, "
            f"which follows p₀ − κ√2 Re(α e^(−iωτ)), and the momentum variance with its quantum part. A "
            f"photoelectron of width σ₀ lasts at least {tau_tl * _AU_FS * 1e3:.0f} as, which shifts the minimum "
            f"variance it sees by {100 * bias:+.1f} %.")
    return Drawn((p1, p2), "impulsive, single mode, CW envelope; mean p = p₀ − κ⟨X_θ⟩ (the convention of "
                 "quantum_streaking.streaking_trace)", desc, checks=checks, title="quantum streaking: the spectrogram",
                 ncols=2)


register_mechanism(MechanismView(
    name="streaking_map", area=3, title="quantum streaking: the spectrogram",
    applies_to=("states.GaussianState", "gaussian_multimode.MultimodeGaussianState"),
    computes_with=("quantum_streaking.streaking_trace", "quantum_streaking.certification_regime",
                   "states.GaussianState.coherent", "states.GaussianState.squeezed_vacuum",
                   "states.GaussianState.displaced", "observables.evaluate"),
    builder=f"{_MOD}:streaking_map",
    # the defaults inside the impulsive limit, as inference_chain's
    params=(ViewParam("state", "displaced_squeezed", choices=("coherent", "squeezed", "displaced_squeezed")),
            ViewParam("alpha", 1.0, bounds=(0.5, 2.0), symbol="α"), ViewParam("r", 0.3, bounds=(0.1, 1.0)),
            ViewParam("omega", 0.057, unit="a.u.", symbol="ω"), ViewParam("coupling", 0.08, bounds=(0.02, 0.15),
                                                                          symbol="κ"),
            ViewParam("p0", 2.0, unit="a.u.", symbol="p₀"), ViewParam("sigma0_sq", 0.01, symbol="σ₀²"),
            ViewParam("n_delays", 201, symbol="delays"), ViewParam("n_p", 256, symbol="momenta")),
    validity=("capability:quantum_streaking.streaking_trace", "function:quantum_streaking.streaking_trace",
              "model:impulsive, single mode, CW envelope"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_streaking_map_first_moment", cold_ms=3.2, notebooks=('3.9', '3.10', '7.9', '7.10')))


# ---------------------------------------------------------------------------------------------------------------------
# timing_jitter
# ---------------------------------------------------------------------------------------------------------------------

def timing_jitter(ctx: Context) -> Drawn:
    orders = list(range(int(ctx["q_min"]), int(ctx["q_max"]) + 1, 2))
    I, Ip, omega = float(ctx["mean_wcm2"]), float(ctx["Ip"]), float(ctx["omega"])
    st = ctx.call("atto_interferometry.attosecond_trains.train_statistics", None, orders, I, Ip, omega,
                  n_modes=float(ctx["n_modes"]), n_shots=int(ctx["n_shots"]), shots=True)
    sh = st["shots"]
    inten = np.asarray(sh["intensity_wcm2"], float)
    timing = np.asarray(sh["timing"], float) * _AU_AS
    fwhm = np.asarray(sh["fwhm"], float) * _AU_AS
    w = np.asarray(sh["weight"], float)
    full = ~np.asarray(sh["empty"], bool) & np.isfinite(timing)
    ctx.computed("timing", float(st["timing_mean"]) * _AU_AS, "atto_interferometry.attosecond_trains.train_statistics",
                 unit="as", text=f"timing = {float(st['timing_mean']) * _AU_AS:.0f} ± "
                                  f"{float(st['timing_std']) * _AU_AS:.0f} as (shots weighted by burst energy)")
    ctx.computed("P(empty)", float(st["probability_empty"]), "atto_interferometry.attosecond_trains.train_statistics",
                 fmt=".3g")
    # the shots above barrier suppression: their share of the weight, and the mean timing of the shots below
    f_bsi = float(ctx.call("strong_field.ionization_rates.barrier_suppression_field", Ip))
    i_bsi = float(ctx.call("utils.E0_au_to_intensity_wcm2", f_bsi))
    ok = full & (inten <= i_bsi)
    over = full & (inten > i_bsi)
    # the weights of the mean and the spread, as train_statistics takes them: quadrature weight × burst energy
    ww = np.where(full, np.asarray(sh["energy_weight"], float), 0.0)
    share = float(np.sum(ww[over]) / max(float(np.sum(ww)), 1e-300))
    ctx.computed("I_BSI", i_bsi, "strong_field.ionization_rates.barrier_suppression_field", unit="W/cm²", fmt=".3g")
    ctx.computed("weight above I_BSI", share, "strong_field.ionization_rates.barrier_suppression_field", fmt=".2f",
                 text=f"weight of the shots above I_BSI = {i_bsi:.3g} W/cm²: {100 * share:.0f} %")
    t_mean, t_std = float(st["timing_mean"]) * _AU_AS, float(st["timing_std"]) * _AU_AS
    src = "atto_interferometry.attosecond_trains.train_statistics"
    # the shots below barrier suppression in the harmonic colour, those above it in grey (outside the model): the
    # detector's weighted mean and spread over all shots as a band
    lo_x, hi_x = float(inten[full].min()) / 1.5, float(inten[full].max()) * 1.5
    band = Series("fill", {"x": np.array([lo_x, hi_x]), "lower": np.full(2, t_mean - t_std),
                           "upper": np.full(2, t_mean + t_std)}, "quiet", src,
                  label=lab(f"{t_mean:.0f} ± {t_std:.0f} as", src, anchor="timing"))
    # two or three harmonics below a shot's cutoff beat at their spacing (T/4 for two): their "duration" is a beat's,
    # not a burst's, so those shots are drawn open, in both plots
    nh = np.asarray(sh.get("n_harmonics", np.full(inten.size, len(orders))), float)
    beat = ok & (nh < 4)
    burst = ok & ~beat
    shots = [Series("scatter", {"x": inten[burst], "y": timing[burst]}, "harmonic", src,
                    label=lab("≥ 4 harmonics", src, anchor="timing"))]
    widths = [Series("scatter", {"x": inten[burst], "y": fwhm[burst]}, "harmonic", src,
                     label=lab("≥ 4 harmonics", src, anchor="fwhm"))]
    if np.any(beat):
        shots.append(Series("scatter", {"x": inten[beat], "y": timing[beat]}, "harmonic", src, style="dashed",
                            label=lab("2 or 3: a beat", src, anchor="timing")))
        widths.append(Series("scatter", {"x": inten[beat], "y": fwhm[beat]}, "harmonic", src, style="dashed",
                             label=lab("2 or 3: a beat", src, anchor="fwhm")))
        ctx.computed("P(beat)", float(np.sum(w[beat])), src, fmt=".2g",
                     text=f"P(two or three harmonics) = {float(np.sum(w[beat])):.2g}")
    if np.any(over):
        shots.append(Series("scatter", {"x": inten[over], "y": timing[over]}, "quiet", src,
                            label=lab("above I_BSI", src, anchor="timing")))
        widths.append(Series("scatter", {"x": inten[over], "y": fwhm[over]}, "quiet", src,
                             label=lab("above I_BSI", src, anchor="fwhm") if np.any(beat) else None))
    bsi = mark("vline", (i_bsi,), "I_BSI", "strong_field.ionization_rates.barrier_suppression_field",
               anchor="timing", role="quiet", style="dashed")
    p1 = Plot("timing", (band, *shots), Axis("shot intensity (W/cm²)", scale="log", limits=(lo_x, hi_x)),
              Axis("burst delay after the field crest (as)"),
              marks=(mark("vline", (I,), "⟨I⟩", src, anchor="timing", role="quiet"), bsi),
              title="the timing of each shot's burst")
    p2 = Plot("fwhm", tuple(widths), Axis("shot intensity (W/cm²)", scale="log", limits=(lo_x, hi_x)),
              Axis("burst FWHM (as)"), marks=(dataclasses.replace(bsi, label=dataclasses.replace(bsi.label,
                                                                                                   anchor="fwhm")),),
              title=f"duration; {100 * float(st['probability_empty']):.0f} % of shots make no burst",
              legend=bool(np.any(beat)))
    below = ""
    if np.any(ok) and share > 0.0:
        t_ok = float(np.sum(ww[ok] * timing[ok]) / max(float(np.sum(ww[ok])), 1e-300))
        ctx.computed("timing below I_BSI", t_ok, src, unit="as", fmt=".0f",
                     text=f"timing of the shots below I_BSI = {t_ok:.0f} as")
        below = f" Over the shots below I_BSI the mean timing is {t_ok:.0f} as."
    checks = (check("weight of shots above I_BSI", share, (0.0, 0.1),
                    "strong_field.ionization_rates.barrier_suppression_field"),)
    desc = (f"The attosecond bursts of H{orders[0]}–H{orders[-1]} over the shots of an M = {float(ctx['n_modes']):g} "
            f"BSV driver of mean {I:.3g} W/cm²: the delay of each shot's burst after the field crest (its intensity "
            f"centroid) and its duration against the shot's intensity, the shots above the barrier-suppression "
            f"intensity ({i_bsi:.3g} W/cm²) in grey; {100 * float(st['probability_empty']):.0f} % of the shots leave "
            f"fewer than two harmonics below their cutoff and make no burst, and those with two or three make a "
            f"beat of their spacing rather than a burst (open); the jumps are harmonics crossing the "
            f"cutoff. The band is the mean timing and its spread, {t_mean:.0f} ± {t_std:.0f} as, each shot weighted "
            f"by its quadrature weight times its burst energy, as a detector integrates them; {100 * share:.0f} % of "
            f"that weight comes from the shots above I_BSI, where the classical return times of an undepleted atom "
            f"give no burst.{below}")
    return Drawn((p1, p2), "classical three-step return times of the short branch per shot, over the M-mode BSV "
                 "intensity law (quadrature)", desc, checks=checks,
                 title="the timing of attosecond trains over shots")


register_mechanism(MechanismView(
    name="timing_jitter", area=3, title="the timing of attosecond trains over shots",
    applies_to=("drivers.BSVDriver", "scenario:driver/bsv"),
    computes_with=("atto_interferometry.attosecond_trains.train_statistics",
                   "strong_field.ionization_rates.barrier_suppression_field", "utils.E0_au_to_intensity_wcm2"),
    builder=f"{_MOD}:timing_jitter",
    params=(ViewParam("mean_wcm2", 1.5e14, unit="W/cm²", symbol="⟨I⟩", sources=("scenario:driver.mean_intensity_wcm2",)),
            ViewParam("Ip", 0.579, unit="eV", factor=_HARTREE_EV, symbol="Ip", sources=("scenario:target.Ip",)),
            ViewParam("omega", 0.057, unit="a.u.", symbol="ω", sources=("scenario:driver.omega_au",)),
            ViewParam("n_modes", 1.0, bounds=(1.0, 4.0), symbol="M",
                      sources=("n_modes", "scenario:driver.params.n_modes")),
            ViewParam("n_shots", 384, symbol="shots", doc="quadrature nodes of the intensity law"),
            ViewParam("q_min", 13, symbol="q_min"), ViewParam("q_max", 25, symbol="q_max")),
    validity=("model:classical three-step return times per shot",
              "function:strong_field.ionization_rates.barrier_suppression_field"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_timing_jitter_documented_spread", notebooks=('3.1',),
    cold_ms=33.0))
