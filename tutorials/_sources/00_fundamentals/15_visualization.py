# %% [markdown]
# `ultrafastq.viz`, the visual layer, draws what the library computes in one visual language: one colour per beam
# role with a second cue for each, one font and type scale, fixed line weights and a library of glyphs
# ([the visual language](../../docs/visual_language.md)). It draws five kinds of figure, and every figure of the
# tutorials is one of them:
#
# - a **card**: one object of the library, its fields and the values its own calls compute (section 1);
# - a **setup**: cards composed into a beam path, a scenario drawn from its plain data, the setup of a run (section 2);
# - a **mechanism view**: the physics of an object or a process, computed with the library's own functions (section 3);
# - a **result view**: a result as its producer returned it, with the strip of the setup that made it (section 4);
# - an **explanation**: a scenario's setup, mechanism and observable in one figure (section 5).
#
# Every printed value carries its provenance, and every view and result states its validity in a badge that shows ✓
# only when something was checked. Small multiples and sliders vary a view (section 6), animations step one through a
# parameter (section 7), and themes, `ax=` and export put the figures in your own documents (section 8).
# matplotlib is an optional dependency (`pip install ultrafastq[viz]`).
#
# **You will learn**
# - `viz.notebook()`, an object's card and the provenance marks;
# - setups with arms and merges, unmodelled optics against modelled elements, a scenario, and the setup of a run;
# - mechanism views and their badges; result views, and the plotting functions;
# - `viz.explain` in its four modes, small multiples, sliders and animations;
# - themes, drawing into your own figure, export, and the named schematics.
#
# Library modules used: `ultrafastq.viz`, `ultrafastq.drivers`, `ultrafastq.media`, `ultrafastq.measure`,
# `ultrafastq.experiment`, `ultrafastq.scenario`, `ultrafastq.states`, `ultrafastq.qed`.

# %%
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import ultrafastq as uq
from ultrafastq import viz
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.measure import ClickDetector, EventBased, Spectrometer
from ultrafastq.media import GasJet
from ultrafastq.scenario import UNSTATED, Scenario
from ultrafastq.states import GaussianState
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
n_types = viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}; viz.notebook() registered display formatters for {n_types} types")

# %% [markdown]
# A setup of the visual layer: two-mode bright squeezed vacuum focused into an argon jet, an aluminium filter that
# blocks the driver, and a spectrometer. The driver, the jet and the spectrometer are library objects, drawn with the
# values of their cards; the focus and the filter are optics the library does not model, drawn in grey. Section 2
# says how a setup is read.

# %%
beamline = viz.setup(BSVDriver(n_modes=2), viz.optics.focus(f_mm=500), GasJet(Ip=0.579),
                     viz.optics.filter("Al", blocks=("driver",)), Spectrometer(resolution_sigma=0.2))
beamline

# %% [markdown]
# ## 1. Cards and provenance marks
#
# `viz.notebook()`, in the first cell, registers the display formatters: a viz figure at the end of a cell shows once,
# as a PNG that every notebook viewer shows (GitHub's included), with a record of what it draws in the output's
# metadata, and an object of a drawable class shows its card. A card draws an object's glyph, its fields and an inset
# of its defining law, and marks every value with its provenance: `set` (you gave it), `default` (the class's
# default), `computed` (by the object's own call, named on the card and printed in italics), and, for a scenario's
# values, `stated`, `derived`, `assumed` and `unstated`, as its preset's notes say (section 2). Every number on a card
# is read from the object or computed by a named call. `viz.draw(obj)` draws the card as a figure; here the two-mode
# BSV driver of the setup, whose card prints the $g^{(2)} = 1 + 2/M = 2$ of its intensity law (the bright limit).

# %%
driver = BSVDriver(n_modes=2)
card = viz.draw(driver)
marks = [(lab.text, lab.provenance) for e in card.figure.viz_scene.elements for lab in e.labels if lab.role == "param"]
g2_label = next(lab for e in card.figure.viz_scene.elements for lab in e.labels if lab.text.startswith("g⁽²⁾"))
print(marks)
print(f"{g2_label.text}: {g2_label.provenance}, by {g2_label.source}")
card

# %% [markdown]
# An object at the end of a cell shows its card without a call: the argon jet, its $I_p$ set, its rate model and
# switches at their defaults, and the ionization rate of its rate model against the field (log scale).

# %%
jet = GasJet(Ip=0.579)
jet

# %% [markdown]
# ## 2. Setups, scenarios and the setup of a run
#
# `viz.setup(*parts)` reads its parts as a beam path from left to right and propagates the beam roles (`driver`,
# `harmonic`, `electron`, `quantum`, `signal`) from what each element takes and gives; a beam that carries several
# roles is drawn as parallel lines, and a configuration that cannot exist is refused. A list after an element with
# two outputs holds its arms (`viz.arm(...)`), which rejoin at the next beam splitter; signal electronics attach
# below the detectors with dashed lines. A setup is a drawing: it runs nothing. In the opening setup the filter blocks
# the driver, so the spectrometer receives the harmonics alone:

# %%
roles = beamline.roles()
print(roles)

# %% [markdown]
# Arms and a merge: the Hong-Ou-Mandel interferometer, a pair source whose two outputs travel two arms, one delayed by
# $\tau$, are recombined at a beam splitter and counted by two click detectors, whose clicks a coincidence unit
# correlates.

# %%
hom = viz.setup(viz.sources.pdc(gain=0.3), [viz.arm(), viz.arm(viz.optics.delay_stage(label="τ"))],
                viz.optics.beam_splitter(), [viz.arm(ClickDetector()), viz.arm(ClickDetector())],
                EventBased(time_resolution=50e-12, window=1e-9))
hom

# %% [markdown]
# `viz.optics` draws what the library does not model, in grey, its name marked °. An element that the library
# models with a function rather than a class is drawn in colour with `viz.modelled(label, by=...)`: its values are
# marked `set` and its card names the function. Here BSV through a Kerr medium, which `kerr_bsv.kerr_map_ensemble`
# models at $\gamma = 0.1807$ (notebook 1.8), then focused into the argon jet.

# %%
kerr = viz.modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
                    takes=("driver",), gives=("same",), kerr_gamma=0.1807)
kerr_setup = viz.setup(BSVDriver(n_modes=1), kerr, viz.optics.focus(f_mm=300), jet)
kerr_label = kerr.labels()[0]
print(f"{kerr_label.text}: {kerr_label.provenance}, source {kerr_label.source}")
kerr_setup

# %% [markdown]
# `Scenario.draw()` draws a scenario from its plain data and never builds it (notebook 0.9): each value is marked as
# its preset's notes say, the notes that say more are numbered footnotes, and what the notes call unstated is marked
# `?`: here the macroscopic medium (a value; a single atom is drawn) and the detector, a part the scenario does not
# state, drawn as a dashed box. The figure's description (its text form, shown with it) counts the values, one
# unstated, and names the detector apart. `Scenario.unstated()` answers another question, which fields a run needs
# and the scenario lacks: none here. The preset `argon-bsv` is the one section 5 explains.

# %%
argon = Scenario.preset("argon-bsv")
scenario_ax = argon.draw()
n_footnotes = len(scenario_ax.figure.viz_scene.footnotes)
marked = [lab.text.rstrip(" =") for el in scenario_ax.figure.viz_scene.elements for lab in el.labels
          if lab.provenance == "unstated"]
print(f"{n_footnotes} footnotes; marked ? in the drawing: {marked}; fields a run still needs: {argon.unstated()}")
scenario_ax

# %% [markdown]
# `run_experiment` records its inputs as plain data (`out["inputs"]`), and `viz.setup_of(out)` draws the setup that
# made a result from them: the driver and the medium it used, with the run's intensity and wavelength on the driver.
# The run is the opening setup's driver and jet at $1.5\times10^{14}$ W/cm$^2$ and 800 nm, over 8 intensity nodes.

# %%
E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)
out = run_experiment(driver, jet, E0, omega, n_samples=8)
print({k: out["inputs"][k] for k in ("mean_E0_au", "omega_au", "n_samples", "mode")})
run_setup = viz.setup_of(out)
run_setup

# %% [markdown]
# ## 3. Mechanism views
#
# A mechanism view draws the physics of an object or a process with the library's own functions: a Wigner function, a
# photon ladder, the bands of a solid, a level scheme. `viz.list_mechanisms(obj)` names the views that apply to an
# object, `viz.mechanism(obj)` draws its default one and `viz.mechanism(obj, name, **values)` another at chosen values.
# Under its panels a view prints its validity, every value it used with its provenance (the object's attribute it read,
# or `set`, `default`, `computed`), and the functions it computed with; it computes nothing itself. The default view
# of a displaced squeezed state is its phase space, with the vacuum's $1/e$ contour for scale:

# %%
state = GaussianState.squeezed_vacuum(0.6).displaced(1.5)
print("views of a GaussianState:", [v.name for v in viz.list_mechanisms(state)])
viz.mechanism(state)

# %% [markdown]
# The badge reads ✓ when the view's checks hold, "caution" (!) at the edge of the view's regime, "outside validity"
# (✕) beyond it, and "? validity unknown" when nothing was checked. The jet's three-step model at
# $1.5\times10^{14}$ W/cm$^2$ and 800 nm (the values of section 2) shows "caution": the Keldysh parameter, 0.94, is
# within 10 % of 1, the edge of the tunnelling regime; the jet's $I_p$ is read from the object.

# %%
step = viz.mechanism_scene(jet, "three_step", intensity_wcm2=1.5e14, omega=omega)
value = {lab.text.split(" =")[0]: float(lab.value) for lab in step.parameters if isinstance(lab.value, (int, float))}
step_max, up_ev, ecut_ev = value["max E_ret"], value["Up"], value["E_cut"]
step_ratio = (0.579 * 27.211386 + step_max * up_ev) / ecut_ev
print(f"maximum return energy {step_max:.4f} Up; Ip + max E_ret = {step_ratio:.5f} of Ip + 3.17 Up = {ecut_ev:.2f} eV; "
      f"badge {step.validity.status}: {[(c.name, c.status) for c in step.validity.checks]}")
viz.mechanism(jet, "three_step", intensity_wcm2=1.5e14, omega=omega)

# %% [markdown]
# ## 4. Results
#
# `viz.draw(result)` draws a result of the library (`viz.list_result_views()` names the views): the data its producer
# returned, its parameters with their provenance, the strip of the setup that made it when the result records it
# (or the one passed as `setup=`), and the badge of the result's own validity. The run of section 2 is a BSV
# ensemble: its phase-space average holds in the bright limit ("!"), but its strongest nodes reach above argon's
# barrier-suppression intensity, beyond the strong-field approximation, so the badge reads "outside validity" (✕), as
# the explanation of the same run does below; its end rests on a few strong nodes, which the notes say.

# %%
res = viz.result_scene(out)
print(f"view {res.view!r}: badge {res.validity.status}; checks {[(c.name, c.status) for c in res.validity.checks]}")
print(f"{len(viz.list_result_views())} result views")
viz.draw(out)

# %% [markdown]
# The plotting functions draw in the layer's style: `plot_wigner` (with the
# integrated negativity), `plot_experiment`, `plot_photon_statistics`, `plot_jsa` and the others take `ax=` and return
# the `Axes`, so they compose into matplotlib figures of your own, which display as PNG. An even cat state, and the run
# of section 2:

# %%
from ultrafastq.qed.conditioning import CoherentSuperposition

cat = CoherentSuperposition([2.0, -2.0], [1.0, 1.0])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.8))
ax_w = viz.plot_wigner(cat, ax=a1, title=r"even cat, $\alpha$ = 2")
ax_exp = viz.plot_experiment(out, ax=a2, xlim=(0, 100))
fig.tight_layout()
negativity = float(ax_w.texts[0].get_text().split("=")[1])
print(f"annotated negativity {negativity}; title: {ax_exp.get_title()}")

# %% [markdown]
# ## 5. A scenario explained
#
# `viz.explain(scenario)` draws one figure in three parts: the scenario's setup, the mechanism view its kinds call
# for, computed from the values it states, and its observable, computed with the scenario's own model and settings
# (for argon driven by BSV, the SFA over eight intensity nodes, cached by the scenario's fingerprint). Each part
# states its mode: `computed`; `given`, for a result or an Answer passed in (`result=`, `answer=`: the observable is
# drawn, never recomputed, which the seven showcases use); `outline`; `needs`, for a value the
# scenario leaves unstated, naming the field and the `with_(...)` that sets it; `refused` or `not implemented`. Each
# element keeps one colour in every part. The modes for four calls, from their scenes alone:

# %%
blank = argon.with_(mean_intensity_wcm2=UNSTATED)
built = argon.build()
given_run = run_experiment(built.driver, built.medium, built.E0_au, built.omega_au, n_samples=8, n_cycles=built.n_cycles)
modes = {"computed": viz.explain_scene(argon).modes, "given": viz.explain_scene(argon, result=given_run).modes,
         "outline": viz.explain_scene(argon, observable="outline").modes, "needs": viz.explain_scene(blank).modes}
for k, m in modes.items():
    print(f"{k:9s} {m}")

# %% [markdown]
# The explanation of `argon-bsv`, computed. Its observable's badge reads "outside validity": the strongest of
# the eight nodes lies 2.1 times above argon's barrier-suppression intensity, beyond the undepleted SFA that each node
# runs; the notes under the figure say where the scenario's values come from.

# %%
explained = viz.explain_scene(argon)
print("observable badge:", explained.observable.validity.status)
viz.explain(argon)

# %% [markdown]
# ## 6. Small multiples and sliders
#
# `viz.small_multiple(view, n=..., **ranges)` draws a view at `n` values of a parameter side by side (the endpoints
# and their geometric or linear midpoints): here the photon ladder of thermal light from $\bar n = 1$ to 20, whose
# geometric law flattens as $\bar n$ grows. `viz.interact(obj, **ranges)` puts the same parameters on sliders (ipywidgets, the `notebooks` extra),
# logarithmic when the range spans a decade, and redraws on release:
#
# ```python
# viz.interact(Scenario.preset("argon-bsv"), mean_intensity_wcm2=(1e14, 3e14))
# ```
#
# A stored notebook keeps no live widgets, so this one shows the small multiple, which `interact` also returns
# where ipywidgets is not installed.

# %%
viz.small_multiple("photon_ladder", n=3, nbar=(1.0, 20.0))

# %% [markdown]
# ## 7. Animations
#
# `viz.animate(name)` steps a mechanism through a parameter: `three_step` sweeps the birth phase over one optical
# cycle (30 frames), `wigner_loss` takes a cat through a loss channel on one colour scale and `attosecond_train` adds
# the harmonics one by one. An animation plays as a self-contained HTML player (a notebook shows it inline;
# `anim.save("three_step.html")` writes it to a file, about 0.9 MB), and `.strip(n)` draws `n` of its frames in rows
# of three, which a stored notebook and a printed page keep, with the badge of its frames: here "caution" (!), the
# Keldysh parameter 0.94 within 10 % of 1, as the view three_step says:

# %%
anim = viz.animate(name="three_step")
print(anim)
anim.strip(4)

# %% [markdown]
# ## 8. Themes, your own figures, export and the named schematics
#
# The theme sets sizes, fonts and colours: `notebook` (the default), `paper` (a single-column figure of 3.4 inches, or
# a two-column one of 7 for a wide panel) and `dark`, as `theme=` on every call or `with viz.style("paper"):` around
# several. `ax=` draws into an axes of your own figure, which stays yours: its size, its other panels and its display
# (as PNG, like any matplotlib figure), and no record of it is kept. Here a photon ladder of the layer beside a plot of
# the same distribution made with matplotlib alone:

# %%
from ultrafastq.states import squeezed_vacuum_pn

with viz.style("paper") as paper:
    paper_card = viz.draw(driver)
print(f"paper theme: {paper.width_in} in wide; the card is {paper_card.figure.get_size_inches().round(2)} in")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.4))
viz.mechanism(name="photon_ladder", kind="squeezed_vacuum", nbar=4.0, ax=a1)
p_sv = squeezed_vacuum_pn(np.arcsinh(2.0), 40)
a2.bar(np.arange(p_sv.size), p_sv, color="0.4")
a2.set(yscale="log", ylim=(1e-6, 1), xlabel="photon number n", ylabel="P(n)", title="the same law, by matplotlib")
fig.tight_layout()

# %% [markdown]
# `viz.to_svg(scene)` and `viz.to_png(scene, dpi=...)` export a scene (`viz.mechanism_scene`, `viz.result_scene`,
# `viz.explain_scene`, or `figure.viz_scene` of a drawn figure) without displaying it. The 24 named
# schematics: `viz.show_schematic(name)` draws the fourteen setup types as setups of the layer and the
# ten mechanism types as their computed views, as the column "drawn as" says; `viz.coverage()` says how each class of
# the library is drawn.

# %%
scene = viz.mechanism_scene(state)
svg, png = viz.to_svg(scene), viz.to_png(scene, dpi=100)
print(f"SVG {len(svg)} characters, PNG {len(png)} bytes")
catalogue = viz.list_schematics(verbose=True)
coverage = Counter(d.decision for d in viz.coverage().values())
print(f"\ncoverage of {sum(coverage.values())} classes: {dict(coverage)}")

# %% [markdown]
# ## Checks
#
# The formatters are registered for every drawable type; the card's $g^{(2)}$ is computed and equals $1 + 2/M = 2$;
# the filter leaves the spectrometer the harmonics; the interferometer has its six elements and the modelled element
# names its function; the scenario carries its footnotes; the run's setup holds its driver and its jet; the state's
# views include its phase space; the jet's $I_p$ plus its largest return energy is the cutoff law's $I_p + 3.17\,U_p$
# within 0.1 %, at the edge of the tunnelling regime; the run's badge is outside validity, its strongest node above
# barrier suppression; the plots
# return their `Axes` and the cat its negativity; the four calls give their four modes and the explanation's
# observable is outside validity; the animation has its 30 frames; the exports are SVG and PNG; and the registry
# holds its 24 schematics.

# %%
assert n_types > 100
assert g2_label.provenance == "computed" and abs(float(g2_label.value) - 2.0) < 0.02
assert roles["spectrometer"] == ("harmonic",) and roles["gas_jet"] == ("driver",)
assert len(hom.scene().elements) == 6
assert kerr_label.provenance == "set" and kerr_label.source == "kerr_map_ensemble.kerr_gamma"
assert n_footnotes > 10
assert set(run_setup.roles()) == {"bsv_driver", "gas_jet"}
assert "phase_space" in [v.name for v in viz.list_mechanisms(state)]
assert abs(step_ratio - 1) < 1e-3 and step.validity.status == "edge"
assert res.view == "experiment" and res.validity.status == "outside"
assert "top node I/I_BSI" in {c.name for c in res.validity.checks}
assert isinstance(ax_w, Axes) and isinstance(ax_exp, Axes) and negativity > 0.1
assert modes["computed"] == {"setup": "drawn", "mechanism": "computed", "observable": "computed"}
assert modes["given"]["observable"] == "given" and modes["outline"]["observable"] == "outline"
assert modes["needs"]["mechanism"] == "needs" and explained.observable.validity.status == "outside"
assert len(anim.frames.frames) == 30
assert svg.startswith("<?xml") and png[:8] == b"\x89PNG\r\n\x1a\n"
assert len(catalogue) == 24 and sum(coverage.values()) == 207
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `viz.notebook()` displays viz figures once, as PNG; an object at the end of a cell shows its card, and every
#   value carries its provenance.
# - `viz.setup` draws a setup (a drawing: it runs nothing) with arms, merges, unmodelled optics and `viz.modelled`
#   elements; `Scenario.draw` a scenario from its plain data; `viz.setup_of` the setup of a run.
# - `viz.mechanism` draws a view computed with the library's own functions, `viz.draw(result)` a result with its
#   strip, and both state their validity in a badge; `viz.explain` draws a scenario's setup, mechanism and observable,
#   each in its mode.
# - `viz.small_multiple`, `viz.interact` and `viz.animate` vary a view; `theme=`, `viz.style`, `ax=`, `to_svg` and
#   `to_png` put the figures in documents of your own; [the visual language](../../docs/visual_language.md) is the
#   reference, and the other tutorials use these calls on their own objects.
# - This ends chapter 0. Next: [Bright squeezed vacuum](../01_bright_squeezed_vacuum/README.md), the first of the
#   physics chapters.
