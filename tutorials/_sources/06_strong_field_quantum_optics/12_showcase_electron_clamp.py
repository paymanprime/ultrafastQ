# %% [markdown]
# **The photoelectron direction of the question layer: photoelectrons with quantum light.** Under bright squeezed vacuum
# (BSV) the
# shot intensity fluctuates over orders of magnitude, so the rare strong shots should push the end of the
# photoelectron rescattering plateau far beyond the $10\,U_p$ of the mean intensity. But a strong shot also empties the
# ground state early in the pulse, and an electron needs the ground state at its birth. How far does the ensemble's
# plateau end reach? The library's answer is the **electron clamp factor** $c_e$: at a mean intensity
# $\langle I\rangle = x\,I_{\rm sat}$, the single-shot intensity (in units of $I_{\rm sat}$) whose plateau end equals the
# end of the ensemble. Without depletion $c_e$ would grow without bound with the tail of the driver; a coherent driver
# gives $c_e = x$.
#
# This notebook starts from the preset scenario of the direction, follows the orbit model that computes $c_e$, asks the
# question with a convergence certificate, and compares it with a coherent driver and with an atom that does not
# deplete.
#
# Library modules used: `ultrafastq.scenario`, `ultrafastq.questions`, `ultrafastq.strong_field.electron_clamp`,
# `ultrafastq.semiclassical.clamp_theory`, `ultrafastq.benchmarks.claims`, `ultrafastq.benchmarks.certificate_policy`,
# `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The preset scenario
#
# `Scenario.preset("argon-bsv")` is the scenario of the direction's registered predictions: argon driven by
# single-mode BSV at 800 nm, a mean of $1.5\times10^{14}$ W/cm², 8-cycle $\sin^2$ pulses, the strong-field approximation
# with ADK rates and ground-state depletion. `preset_notes` states where every field comes from: chosen, stated by a
# record, or an assumption.

# %%
from ultrafastq.scenario import DriverSpec, Scenario, preset_notes

sc = Scenario.preset("argon-bsv")
for field, note in preset_notes("argon-bsv").items():
    print(f"{field:30s} {note}")

# %% [markdown]
# The scenario as `Scenario.draw()` draws it from its plain data, without building anything: each field marked as
# its preset's notes say (here all assumed, chosen for the direction), with the notes as numbered footnotes. The
# detector is unstated, since each question states its own; the scenario's drawing carries the light, and the
# photoelectrons that this question counts are drawn by its explanation in §4.

# %%
sc.draw()

# %% [markdown]
# ## 2. The orbit model of the plateau end
#
# The question's route is the orbit model of `strong_field.electron_clamp`. In each half-cycle $j$ of the pulse, the
# backscattered orbit of largest final energy (the cutoff orbit, [6.1](01_three_step_model.ipynb)) ends the plateau at
# $E_j + 0.538\,I_p$, followed by the tail of the squared Airy function, whose width comes from the curvature of the energy at its maximum. For a
# fixed pulse shape the orbits do not depend on the intensity: `cutoff_orbits` computes them once at unit field. Each
# half-cycle is weighted by the tunnelling rate at the birth of its cutoff orbit times the ground-state population at
# that moment, $s_j = \Gamma(E(t_b))\,P(t_b)$ (`half_cycle_weights`), and the spectrum of a shot is
# $S(E) = \sum_j s_j T_j(E)$ (`orbit_electron_spectrum`). $I_{\rm sat}$ is the intensity at which the pulse depletes
# 90 % of the ground state (`clamp_theory.saturation_intensity`, with the same rate).

# %%
from ultrafastq.semiclassical.clamp_theory import saturation_intensity
from ultrafastq.strong_field.electron_clamp import cutoff_orbits, half_cycle_weights, orbit_electron_spectrum

Ip, omega, n_cycles = sc.target.ionization_potential, sc.driver.omega_au, sc.driver.n_cycles
I_sat = saturation_intensity(Ip, omega, n_cycles, rate_model="adk", depletion=0.9)
orb = cutoff_orbits(omega, n_cycles, 400)
AU_I = 3.50944758e16


def up_of(I_wcm2):
    """The ponderomotive energy (a.u.) of a peak intensity in W/cm^2."""
    return I_wcm2 / AU_I / (4 * omega**2)


print(f"argon, Ip = {Ip} a.u.; I_sat = {I_sat:.3e} W/cm^2; the preset's mean is {sc.driver.mean_intensity_wcm2 / I_sat:.2f} I_sat")
print(f"{len(orb['e'])} half-cycles with a cutoff orbit; their energies e_j (units of E0^2):", np.round(orb["e"], 0))
for f in (0.35, 1.0, 3.0, 10.0):
    s = half_cycle_weights(orb, f * I_sat, Ip, "adk")
    print(f"{f:5.2f} I_sat: half-cycle weights / max = {np.round(s / s.max(), 2)}")

# %% [markdown]
# At low intensity the half-cycles near the peak of the pulse dominate. At several $I_{\rm sat}$ the ground state is
# gone before the peak and only the leading half-cycles emit: the end of a strong shot falls in units of its own
# $U_p$.

# %%
fig, ax = plt.subplots()
for f, c in ((0.35, "C0"), (1.0, "C1"), (3.0, "C2"), (10.0, "C3")):
    up = up_of(f * I_sat)
    en = np.linspace(0.0, 18 * up, 1200)
    S = orbit_electron_spectrum(orb, f * I_sat, Ip, en, "adk")
    ax.semilogy(en / up, S / S.max(), color=c, label=f"{f:g} $I_{{sat}}$")
ax.set(ylim=(1e-6, 2), xlabel="energy / $U_p$ of the shot", ylabel="S(E) (normalized)",
       title="orbit-model spectra of single shots, argon, 800 nm")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 3. From the ensemble end to $c_e$
#
# The end of a spectrum is scale free (`end_half`): the highest energy where $S(E)$ is still above $10^{-2.5}S(E/2)$, so
# that no external energy scale enters. The ensemble spectrum is the average of the shots over the gamma law of the
# BSV intensity (`ensemble_end`, quadrature in the probability, geometric in the tail down to $10^{-9}$). Then $c_e$ is
# read off the curve of single-shot ends against intensity.

# %%
from ultrafastq.strong_field.electron_clamp import ensemble_end, single_shot_end

x = 0.35
ens = ensemble_end(orb, x * I_sat, Ip, n_modes=1.0, rate_model="adk")
grid = np.geomspace(0.05, 60.0, 300)
ends_dep = np.array([single_shot_end(orb, f * I_sat, Ip, rate_model="adk") for f in grid])
ends_free = np.array([single_shot_end(orb, f * I_sat, Ip, rate_model="adk", depletion=False) for f in grid])
rising = np.maximum.accumulate(ends_dep) <= ends_dep + 1e-12                 # the inversion uses the rising branch
c_e_here = float(np.exp(np.interp(ens["end"], ends_dep[rising], np.log(grid[rising]))))
print(f"ensemble end at <I> = {x} I_sat: {ens['end']:.2f} a.u. = {ens['end'] / up_of(x * I_sat):.1f} Up of the mean "
      f"(the coherent shot at the mean ends at {single_shot_end(orb, x * I_sat, Ip) / up_of(x * I_sat):.1f} Up)")
print(f"the single shot with the same end has {c_e_here:.3f} I_sat: c_e = {c_e_here:.3f}")
print(f"single shot at 60 I_sat: end {ends_dep[-1]:.0f} a.u. with depletion, {ends_free[-1]:.0f} a.u. without")

# %%
fig, ax = plt.subplots()
ax.loglog(grid, ends_dep, "C0-", label="single shot, with depletion")
ax.loglog(grid, ends_free, "C7--", label="single shot, no depletion")
ax.axhline(ens["end"], color="C3", lw=1, label=f"BSV ensemble end, <I> = {x} $I_{{sat}}$")
ax.axvline(c_e_here, color="C3", ls=":", lw=1)
ax.axvline(x, color="k", ls=":", lw=1)
ax.annotate("$c_e$", (c_e_here, ens["end"]), textcoords="offset points", xytext=(5, -15), color="C3")
ax.annotate("x", (x, ax.get_ylim()[0]), textcoords="offset points", xytext=(4, 5))
ax.set(xlabel="single-shot peak intensity / $I_{sat}$", ylabel="plateau end (a.u.)", title="reading off the clamp factor")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# How rare the shots that set the end are, as the `intensity_law` view draws the single-mode BSV law on a
# logarithmic axis: the ensemble's end is that of a single shot of $c_e/x$ = 13.7 times the mean intensity, which
# 0.022 % of the shots exceed. The badge reads "caution": the law is the bright-limit gamma law.

# %%
viz.mechanism(name="intensity_law", modes=(1,), threshold=c_e_here / x, log=True, x_max=16.0, y_min=1e-7,
              y_max=10.0)

# %% [markdown]
# That shot has a peak intensity of $c_e I_{\rm sat} \approx 2.34\times10^{15}$ W/cm², about nine times argon's
# barrier-suppression intensity ($2.47\times10^{14}$ W/cm², $F_{\rm BSI} = I_p^2/4$). Its crests lie far above the
# barrier, where tunnel rates such as ADK leave their regime (as for hydrogen in
# [6.2](02_sfa_harmonics_and_depletion.ipynb)): the weights with which the orbit model counts its half-cycles are
# those of the ADK model there, not argon's, and the library's other rates for argon, the p-shell `adk_p` and
# `ppt_p` and the 3D-calibrated map `ar_800nm_8c_ppt_p_3d` (800 nm, 8 cycles, valid to $4.7\times10^{14}$ W/cm²), do
# not reach $2.34\times10^{15}$ W/cm² either. The `depletion` view of that shot draws it: its first crest above the
# barrier-suppression field, 0.0839 a.u., comes after 2 cycles (5.3 fs), and the ADK rate empties the ground state
# before the peak of the pulse. The badge reads "outside validity": $E_0/F_{\rm BSI}$ = 3.08. The answer's verdict,
# marginal (section 4), already flags this route.

# %%
viz.mechanism(sc, "depletion", intensity_wcm2=c_e_here * I_sat)

# %% [markdown]
# ## 4. The certified answer
#
# `ask("electron_clamp", sc, x=0.35, certify=True)` runs the same model through the question layer. The answer carries
# its value, the route and model, the validity of the route on this scenario (with its diagnostics), the convergence
# certificate (the shot quadrature from half to twice the default number of nodes, tolerance 0.05) and the evidence of
# the validation suite behind the question, by class (CF: closed forms, MI: model intercomparisons).

# %%
from ultrafastq.questions import ask


def show(a):
    """The certified answer: value, validity diagnostics of the answer and of its route, certificates, evidence."""
    print(a.summary())
    for name, (value, threshold, ok) in a.validity.diagnostics.items():
        print(f"  validity diagnostic  {name}: {value} (wanted {threshold}) {'ok' if ok else 'FAILS'}")
    for name, (value, threshold, ok) in a.route_validity.diagnostics.items():
        v = f"{value:.3g}" if isinstance(value, float) else value
        print(f"  route diagnostic     {name}: {v} (wanted {threshold}) {'ok' if ok else 'FAILS'}")
    for c in a.certificates:
        print(f"  certificate {c.parameter} {list(c.schedule)} -> {[round(v, 4) for v in c.observable]}, "
              f"tolerance {c.tolerance:.3g}, converged: {c.converged}")
    print("  evidence by class", {k: v for k, v in a.evidence["by_class"].items() if v}, "from", a.evidence["records"])
    print("  extras", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.extra.items()})


a = ask("electron_clamp", sc, x=0.35, certify=True)
show(a)

# %% [markdown]
# The certified answer as `viz.explain` draws it, with the depletion of the ground state as its mechanism
# (`panels=(None, "depletion", None)`; explain's table would draw the intensity ensemble of harmonic generation).
# The setup is the answer's drive, its photoelectrons going to the unstated detector: single-mode BSV at the mean
# $\langle I\rangle = x\,I_{\rm sat} = 1.71\times10^{14}$ W/cm², which the answer records; the scenario's own
# $1.5\times10^{14}$ W/cm² only completes the scenario. The mechanism is the depletion of a shot at that mean (1.8 %
# ionized, inside the ADK model's range), and the observable is the answer, $c_e$ = 4.787, with its validity, "!
# marginal" as the answer states it, the failing route diagnostic marked ✕ in its list: the depleted SFA on the same
# shots 34 % below the orbit model (−0.337 against the 6 % model term).

# %%
explained = viz.explain(sc, answer=a, panels=(None, "depletion", None))
assert explained.viz_record["answer"]["value"] == float(a.value)   # the figure draws the Answer's own value
explained

# %% [markdown]
# The certificate converged: the factor moves by less than $10^{-2}$ between 200, 400 and 800 nodes. The verdict is
# *marginal*, and the route diagnostic says why: for single-mode argon the same definitions evaluated with depleted SFA
# shots (the `sfa-shots` route, computed offline) give a level of $c_e$ 34 % below the orbit model, outside the 6 %
# model term of the predictions (validation record `photoelectrons`, check `sfa_electron_clamp_against_the_orbit_model`;
# hydrogen lies within or just beyond it). The validity note adds the 3D picture:

# %%
print(a.validity.note)

# %% [markdown]
# This certified answer is the one the library stores and the paper prints: `benchmarks.claims.load_certificate` reads
# the stored certificate of the question, whose value is the certificate's finest point (twice the nodes of the value
# computed here, which is the certificate's middle point), and `certificate_policy.assess_question` judges it against
# the certification policy of the release.

# %%
from ultrafastq.benchmarks.certificate_policy import assess_question
from ultrafastq.benchmarks.claims import load_certificate

stored = load_certificate("electron_clamp")
policy = assess_question("electron_clamp")
print(f"stored certificate: c_e = {stored['value']:.6f} (scenario {stored['scenario_label']}, inputs {stored['inputs']}, "
      f"library {stored['library_version']})")
print(f"computed here:      c_e = {a.value:.6f}; same scenario fingerprint: {stored['scenario_fingerprint'] == sc.fingerprint()}")
print(f"certificate policy: {policy['verdict']}, supported decimals {policy['supported_decimals']}")

# %% [markdown]
# ## 5. What makes the point: a coherent driver, a scan of the mean, no depletion
#
# A coherent driver of the same mean intensity has no strong shots: its ensemble is the single shot at the mean, so
# $c_e = x$ exactly. Under BSV the end reaches the single shot at $c_e \approx 4.8\,I_{\rm sat}$, about fourteen times the mean
# intensity. And it grows with the mean: the clamp is partial. Without depletion the same ensemble would reach a single
# shot of more than $12\,I_{\rm sat}$: depletion removes most of the extension, because the strong shots lose their
# ground state before the peak of the pulse, but not all of it, because an electron needs the ground state only at its
# birth (unlike a harmonic photon, which also needs it at the return).

# %%
from ultrafastq.strong_field.electron_clamp import electron_clamp_factor

coh = sc.with_(driver=DriverSpec("coherent", sc.driver.mean_intensity_wcm2, omega_au=omega, n_cycles=n_cycles))
a_coh = ask("electron_clamp", coh, x=0.35)
print(f"coherent driver: c_e = {a_coh.value:.4f} (x = 0.35); validity {a_coh.validity.verdict}")

scan = {xx: ask("electron_clamp", sc, x=xx).value for xx in (0.2, 0.35, 0.5)}
print("BSV, c_e at x =", {xx: round(v, 3) for xx, v in scan.items()}, "-> c_e / x =",
      {xx: round(v / xx, 1) for xx, v in scan.items()})

no_dep = electron_clamp_factor(Ip, omega, n_cycles, "adk", xs=(0.35,), depletion=False)["c_e"][0.35]["c_e"]
print(f"the same ensemble without depletion: c_e = {no_dep:.2f}, {no_dep / a.value:.1f} times the depleted value")

fig, ax = plt.subplots()
xs = np.array(list(scan))
ax.plot(xs, [scan[v] for v in xs], "o-", color="C3", label="single-mode BSV (with depletion)")
ax.plot(xs, xs, "k--", label="coherent driver: $c_e$ = x")
ax.plot([0.35], [no_dep], "s", color="C7", label="BSV without depletion")
ax.set(xlabel="mean intensity x = <I> / $I_{sat}$", ylabel="$c_e$", yscale="log", title="the electron clamp, argon, 800 nm")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The certified answer reproduces the stored certificate of the release on the same scenario, at every node number of its schedule, to the precision the
# certificate supports (three decimals: within $5\times10^{-4}$; the quadrature is deterministic, so in practice to
# all digits), and its certificate converged; the hand-made inversion of section 3 gives the same $c_e$ within 1 %; the coherent driver gives
# $c_e = x$; $c_e$ grows with the mean; depletion lowers $c_e$ at least twofold; the route's validity is marginal for
# the documented reason.

# %%
assert sc.fingerprint() == stored["scenario_fingerprint"] and stored["inputs"] == {"x": 0.35}
assert (max(abs(x - y) for x, y in zip(a.certificates[0].observable, stored["certificates"][0]["observable"]))
        < 0.5 * 10.0 ** -policy["supported_decimals"])
assert a.value in a.certificates[0].observable and stored["value"] in stored["certificates"][0]["observable"]
assert all(c.converged for c in a.certificates) and a.validity.diagnostics["certified"][2]
assert policy["verdict"] == "meets the policy"
assert abs(c_e_here / a.value - 1) < 0.01
assert abs(a_coh.value - 0.35) < 1e-3
assert scan[0.2] < scan[0.35] < scan[0.5] and scan[0.35] > 10 * 0.35
assert no_dep / a.value > 2.0
route_ok = a.route_validity.diagnostics["orbit model against the depleted SFA on the same shots (within the 6 % model term)"]
assert a.validity.verdict == "marginal" and route_ok[2] is False and abs(route_ok[0] + 0.337) < 0.01
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - the photoelectron direction asks how far the photoelectron plateau of a BSV-driven atom reaches. For argon at 800 nm
# and
#   $\langle I\rangle = 0.35\,I_{\rm sat}$ the certified answer is $c_e = 4.79$: the ensemble ends where a single shot
#   of 4.8 $I_{\rm sat}$ ends, against 0.35 for a coherent driver and more than 12 without depletion.
# - The answer carries its certificate, its route validity (marginal: the SFA on the same shots lies 34 % lower for
#   single-mode argon) and the evidence behind it; it equals the stored certificate of the release.
# - The same clamp for harmonics: [Chapter 2](../02_quantum_hhg/README.md); the propagation of the driver and its
#   macroscopic effects: [Chapter 5](../05_propagation_and_decoherence/README.md); the evidence layer:
#   [Chapter 7](../07_detection_inference_evidence/README.md).
