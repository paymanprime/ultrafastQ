# %% [markdown]
# The attosecond-metrology direction of the question layer asks what quantum light does to attosecond metrology. Its
# central question, `attosecond_timing_jitter`, is one an experimenter with a bright-squeezed-vacuum (BSV) driver must
# face: by how
# much do the attosecond bursts move from shot to shot?
#
# The mechanism is that of [3.1](01_attosecond_trains.ipynb). A short trajectory emits harmonic $\Omega$ at
# $t_e(\Omega) = g_{\rm short}^{-1}((\Omega - I_p)/2U_p)/\omega$, which depends on the shot's intensity through $U_p$.
# BSV has no fixed intensity: single-mode BSV draws each shot's intensity from a Gamma law of shape 1/2, and $M$
# independent modes from one of shape $M/2$. The question builds each shot's burst from the short-branch phases of
# H13-H25 over one period of the train (half a cycle). It takes the burst's intensity centroid as the shot's timing
# and averages over the intensity law by quadrature in the probability, weighting each shot by the energy of its train
# (what a detector integrates: for the flat plateau, the number of harmonics below the shot's cutoff). The answer is
# the standard deviation of the timing. Its certificate doubles the number of quadrature nodes (shots) and requires
# the jitter to move by less than 2 as.
#
# **You will learn**
# - how a preset scenario records the source of every field;
# - what a certified answer of the question layer carries: value, validity diagnostics, route validity, convergence
#   certificates and evidence;
# - how the timing jitter of the bursts falls as the driver's intensity fluctuations shrink with more modes, and what
#   the question refuses to answer.
#
# Library modules used: `ultrafastq.scenario`, `ultrafastq.questions`, `ultrafastq.benchmarks.claims`,
# `ultrafastq.atto_interferometry.attosecond_trains`, `ultrafastq.viz`.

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
# `argon-bsv` is a library scenario next to that of the registered jitter (stated at $\omega = 0.057$ a.u., with a
# jet and $10^{12}$ photons per pulse): argon in the strong-field
# approximation with ADK depletion, driven by single-mode BSV of mean intensity $1.5\times10^{14}$ W/cm² at 800 nm
# in 8-cycle pulses. `preset_notes` states where each field comes from: a choice, an assumption, or a kind's default.

# %%
from ultrafastq.scenario import DriverSpec, Scenario, preset_notes

sc = Scenario.preset("argon-bsv")
for field, note in preset_notes("argon-bsv").items():
    print(f"{field:30s} {note}")
print(f"\nscenario fingerprint {sc.fingerprint()[:16]}...")

# %% [markdown]
# The scenario as `Scenario.draw()` draws it from its plain data, without building anything: each field marked as
# its preset's notes say, with the notes that say more as numbered footnotes.

# %%
sc.draw()

# %% [markdown]
# The burst of the mean shot, drawn by the `attosecond_train` view from the scenario's values (argon,
# $1.5\times10^{14}$ W/cm², 800 nm) for the question's band H13-H25: its FWHM and its timing after the field crest;
# its check compares H25 with the cutoff $(I_p + 3.17U_p)/\omega$ at this intensity and passes at their ratio,
# below 1.

# %%
viz.mechanism(sc, "attosecond_train")

# %% [markdown]
# ## 2. The question
#
# `list_questions("metrology")` shows the direction's questions with their inputs, routes and the validation records behind
# them, counted by evidence class.

# %%
from ultrafastq.questions import list_questions

for row in list_questions("metrology"):
    print(f"{row['name']}: {row['summary']}")
    print(f"    inputs {row['inputs']}; routes {row['routes']}; certifiable {row['certifiable']}; "
          f"evidence {{{', '.join(f'{k}: {v}' for k, v in row['evidence'].items() if v)}}}")

# %% [markdown]
# ## 3. The certified answer
#
# The question is asked with its default inputs (H13-H25, 384 shot nodes), the inputs of the stored certificate that
# the library's paper prints, and with `certify=True`. The answer reports four things. Its **validity** says whether
# the certificates converged. Its **route validity** reports the route's own conditions: the orders lie below the
# mean field's cutoff, and the operator-ordering error of the bright driver is negligible. Its **certificate** gives
# the jitter at 384 and 768 nodes. Its extras give the mean burst time, the mean burst width and the probability of
# a shot that leaves fewer than two harmonics of the band below its cutoff and so makes no burst.

# %%
from ultrafastq.questions import ask

answer = ask("attosecond_timing_jitter", sc, certify=True)
print(answer.summary())
print(f"\nvalidity: {answer.validity.verdict}")
for name, (value, threshold, ok) in answer.validity.diagnostics.items():
    print(f"  diagnostic {name}: {value} (threshold {threshold}) {'ok' if ok else 'FAILS'}")
print(f"route validity: {answer.route_validity.verdict}")
for name, (value, threshold, ok) in answer.route_validity.diagnostics.items():
    shown = f"{value:.3g}" if isinstance(value, float) else value
    print(f"  {name}: {shown} (threshold {threshold if not isinstance(threshold, float) else f'{threshold:.3g}'}) {'ok' if ok else 'FAILS'}")
for c in answer.certificates:
    print(f"certificate {c.parameter} {list(c.schedule)} -> {[round(x, 3) for x in c.observable]} as, tolerance {c.tolerance:g} as, "
          f"converged: {c.converged}")
print("extras:", {k: round(v, 4) for k, v in answer.extra.items()})
print("evidence by class:", {k: v for k, v in answer.evidence["by_class"].items() if v})

# %% [markdown]
# The answer explained, with `panels` setting the mechanism to the timing of the bursts over the shots (explain's
# default for this scenario is the intensity ensemble): the scenario's setup, the timing view at its 384 nodes, and
# the answer itself, given and not recomputed, 137.1 as from 384 shot nodes. The mechanism's badge reads "outside
# validity" (✕): the view checks the share of the weight that comes from shots above argon's barrier-suppression
# intensity, where the classical return times of an undepleted atom do not hold, and finds 40 % against its limit of
# 10 % (3.1, section 5). The answer's badge reads "valid": its certificate converged and its route's conditions hold,
# the bright-limit operator ordering among them. The two badges answer different questions: the route has no
# condition on barrier suppression, so a converged number of this model is valid by its certificate while the view
# says that two fifths of it rest on shots the model does not describe.

# %%
explained = viz.explain(sc, answer=answer, panels=(None, "timing_jitter", None))
assert explained.viz_record["answer"]["value"] == float(answer.value)   # the figure draws the Answer's own value
explained

# %% [markdown]
# The bursts arrive on average 1.34 fs after the field crest, with a mean duration of 221 as, and their arrival time
# scatters by 137 as from shot to shot: three fifths of a burst duration. Four in ten single-mode BSV shots have fewer
# than two harmonics of the band below their cutoff and make no burst at all. Under such a driver an attosecond pulse
# train is not a fixed clock.
#
# The library stores this certified answer in its benchmark data, and the paper prints it. The stored record keeps the
# scenario's fingerprint, the inputs and the certificate; its value is the certificate's finest point, at twice the
# shots of this notebook's answer, which is the certificate's first point:

# %%
from ultrafastq.benchmarks.claims import load_certificate

stored = load_certificate("attosecond_timing_jitter")
print(f"stored: {stored['value']:.4f} {stored['units']} (library {stored['library_version']}), scenario "
      f"{stored['scenario_label']}, inputs {stored['inputs']}, verdict {stored['verdict']}")
print(f"stored certificate: n_shots {stored['certificates'][0]['schedule']} -> {[round(x, 3) for x in stored['certificates'][0]['observable']]}")
print(f"this notebook:      {answer.value:.4f} as; same scenario fingerprint: {stored['scenario_fingerprint'] == sc.fingerprint()}")

# %% [markdown]
# ## 4. The comparison: fewer fluctuations, less jitter
#
# The jitter is a property of the driver's photon statistics. The same scenario with BSV of $M = 2, 4, 16$ modes
# (intensity laws of shape $M/2$, relative spread $\sqrt{2/M}$) and with single-mode thermal light (shape 1, the same
# law as two-mode BSV) gives the jitters below. A coherent driver has no intensity fluctuations; the question refuses
# it rather than return a meaningless zero. The `intensity_law` view after the plot draws the intensity laws themselves, which set everything.

# %%
from ultrafastq.questions import QuestionNotApplicable


def with_modes(m):
    d = sc.driver
    return sc.with_(driver=DriverSpec("bsv", d.mean_intensity_wcm2, omega_au=d.omega_au, n_cycles=d.n_cycles,
                                      params={**dict(d.params), "n_modes": m}))


modes = [1, 2, 4, 16]
jitter = {1: answer.value}
empty = {1: answer.extra["probability_empty"]}
for m in modes[1:]:
    a_m = ask("attosecond_timing_jitter", with_modes(m))
    jitter[m], empty[m] = a_m.value, a_m.extra["probability_empty"]
d = sc.driver
thermal = ask("attosecond_timing_jitter", sc.with_(driver=DriverSpec("thermal", d.mean_intensity_wcm2, omega_au=d.omega_au,
                                                                      n_cycles=d.n_cycles)))
for m in modes:
    print(f"BSV, {m:2d} mode(s): jitter {jitter[m]:6.1f} as; shots without a burst {100 * empty[m]:5.1f} %")
print(f"thermal light: jitter {thermal.value:6.1f} as (validity {thermal.validity.verdict})")
try:
    ask("attosecond_timing_jitter", sc.with_(driver=DriverSpec("coherent", d.mean_intensity_wcm2, omega_au=d.omega_au,
                                                               n_cycles=d.n_cycles)))
    refused = False
except QuestionNotApplicable as exc:
    refused = True
    print(f"coherent driver refused: {exc}")

fig, ax = plt.subplots()
ax.plot(modes, [jitter[m] for m in modes], "o-", label="certified question, BSV")
ax.plot([2], [thermal.value], "s", label="thermal light")
ax.set(xscale="log", xlabel="BSV modes M", ylabel="burst timing jitter (as)", ylim=(0, 150),
       title="Timing jitter of argon H13-H25")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The intensity laws behind these jitters, drawn by the `intensity_law` view in units of the mean: single-mode BSV
# and 2, 4 and 16 modes (thermal light's law is two-mode BSV's). Its badge reads "caution": the gamma laws are the
# bright limit of BSV's photon-number law.

# %%
viz.mechanism(name="intensity_law", modes=tuple(modes))

# %% [markdown]
# The jitter falls from 137 as for single-mode BSV to 69 as for sixteen modes, by a factor of 2.0, while the
# relative spread of the intensity, $\sqrt{2/M}$, falls by a factor of 4: the burst time is not linear in the
# intensity ([3.1](01_attosecond_trains.ipynb)). The route's assumptions are stated with it: a flat plateau with
# short trajectories only, and no macroscopic attochirp compensation. The depleted quantum-orbit trains of [3.1](01_attosecond_trains.ipynb) show what depletion
# adds for the strongest shots.
#
# ## Checks
#
# The notebook's certificate against the stored certificate, at both shot numbers, within 0.1 as (well inside the
# certificate's 2 as tolerance; the stored certificate comes from the same scenario and inputs); a converged certificate whose two
# schedules differ by less than its tolerance; a valid answer with a valid route; the same scenario fingerprint; the
# fall of the jitter with the mode number; thermal light equal to two-mode BSV; and the refusal of a coherent driver.

# %%
assert max(abs(x - y) for x, y in zip(answer.certificates[0].observable, stored["certificates"][0]["observable"])) < 0.1
assert answer.value == answer.certificates[0].observable[0] and stored["value"] in stored["certificates"][0]["observable"]
assert answer.units == stored["units"] == "as"
c = answer.certificates[0]
assert c.converged and c.parameter == "n_shots" and list(c.schedule) == [384, 768]
assert abs(c.observable[1] - c.observable[0]) <= c.tolerance
assert answer.validity.verdict == "valid" and answer.route_validity.verdict == "valid"
assert stored["scenario_fingerprint"] == sc.fingerprint() and stored["certificates"][0]["converged"]
assert jitter[1] > jitter[2] > jitter[4] > jitter[16] > 0
assert abs(thermal.value - jitter[2]) < 1e-9
assert empty[1] > empty[2] > empty[4] > empty[16]
assert refused
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - On the preset `argon-bsv`, the certified timing jitter of argon's H13-H25 bursts under single-mode BSV is
#   137 as, stable to 1.3 as when the shot quadrature doubles, and equal to the first point of the stored certificate.
# - The jitter shrinks with the driver's mode number (119, 102 and 69 as for 2, 4 and 16 modes); a coherent driver
#   is outside the question's domain, and the question says so.
# - The model is the classical short branch with a flat plateau; the depleted quantum orbits
#   ([3.1](01_attosecond_trains.ipynb)) and the macroscopic response are the next refinements.
# - Related: the question layer and scenarios, [chapter 0](../00_fundamentals/README.md); BSV-driven harmonics,
#   [chapter 2](../02_quantum_hhg/README.md).
