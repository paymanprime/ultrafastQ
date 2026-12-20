# A guide to the visual layer

The visual layer, `ultrafastq.viz`, draws the objects of the library in one visual language: what you built (a card,
a setup), what happens in it (a mechanism view) and what it gives (a result view), each value with where it comes
from. This page shows how to draw each kind of figure; the [gallery](gallery.md) shows every figure the layer draws,
with the code that drew it, and the [visual language](visual_language.md) is the reference of the colours, the type
and the glyphs.

The layer needs matplotlib (`pip install "ultrafastq[viz]"`); importing it imports no plotting library, and a figure
is drawn only when you ask for one. Every block of this page runs, in order, in the test
`tests/test_viz_docs.py::test_the_visual_guide_runs`.

## 1. Seeing an object

`viz.draw(obj)` draws any drawable object of the library and returns the matplotlib axes it drew on. An element of a
setup draws as a card: its glyph, the table of its fields, the values computed from it (each with the library call
that computed it), notes on what it does not hold, and an inset of its defining law.

```python
import numpy as np
from ultrafastq import viz
from ultrafastq.drivers import BSVDriver
from ultrafastq.media import GasJet

ax = viz.draw(BSVDriver(n_modes=2))
print(ax.figure.description)           # the figure's one sentence: its alt text
```

A card reads the object's fields and computes what it prints with named library calls, the object's own methods
among them (`amplitude_distribution`, `reflection_spectrum`, `capability`); it never calls what runs an experiment,
which it lists as available at run time. Every number keeps its provenance, which its look shows:

| Provenance | Means | Looks | Written (a card's table, a view's parameter lines) |
| --- | --- | --- | --- |
| set | a value the object or the user set | plain | set |
| default | equal to the default of the class or of the schema (given or not) | plain, then "(default)" | default |
| computed | computed by a named library call | italic | computed, or (computed) |
| stated | a statement: a card's note, a record's value a scenario states | plain | stated |
| assumed | an assumption of a scenario | a dashed frame and the word assumed | (…, assumed) |
| derived | computed from a scenario's values (stated or assumed) | a dash-dot frame and the word derived | (…, derived) |
| unstated | a value nothing states | a grey ? | ? |

```python
ax = viz.draw(GasJet(Ip=0.579))         # Ip is set; the rate model and the depletion are the class's defaults
record = ax.figure.viz_record           # what the figure shows, and each value's provenance
print(record["kind"], record["name"], record["params"])
```

An object the layer cannot draw raises `viz.NotDrawable`, which names the drawable classes nearest to it; a class of
a plugin draws through the plugin protocols, or through the card its plugin registers (see
[the plugin API](plugin_api.md)).

```python
class Lamp:
    pass

try:
    viz.draw(Lamp())
except viz.NotDrawable as exc:
    print(exc)
```

## 2. A setup

`viz.setup(...)` composes objects into a setup, in beam order: drivers, optics, media, detectors. A setup is a
drawing: it composes the objects you hold and runs nothing. Each beam carries roles (the driver, a second field,
harmonics, electrons, quantum light, a signal), drawn in the role's colour with a second cue.

```python
from ultrafastq.measure import ClickDetector, EventBased, Spectrometer

beamline = viz.setup(BSVDriver(n_modes=2), viz.optics.focus(f_mm=500), GasJet(Ip=0.579),
                     viz.optics.filter("Al", blocks=("driver",)), Spectrometer(resolution_sigma=0.2),
                     title="A quantum-driven HHG beamline")
ax = viz.draw(beamline)
```

After an element with two outputs (a beam splitter, a pair source) a list of two arms (`viz.arm`) opens the branches;
a tuple of parts merges inputs. `viz.optics` draws what the library does not model, grey and marked °;
`viz.modelled` draws an element the library computes with a function rather than a class, in colour, the function
named on its card; its `drawn=` sets drawing parameters of the glyph (a second field's pulse is
`glyph="laser_pulse", drawn={"role": "field2"}`), and a molecule given `alignment="parallel"` is drawn with its axis
along the field, across the beam.

```python
from ultrafastq.drivers import CoherentDriver
from ultrafastq.media import PlasmaSRSqueezer

hom = viz.setup(viz.sources.pdc(gain=0.3),
                [viz.arm(), viz.arm(viz.optics.delay_stage(label="τ"))],      # an arm without elements
                viz.optics.beam_splitter(), [viz.arm(ClickDetector()), viz.arm(ClickDetector())],
                EventBased(time_resolution=50e-12, window=1e-9), title="Hong–Ou–Mandel with a pair source")
merged = viz.setup((CoherentDriver(name="carrier"), PlasmaSRSqueezer()), viz.optics.beam_splitter(),
                   [viz.arm(viz.optics.delay_stage(label="φ")), viz.arm(name="reference arm")])
kerr = viz.modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
                    takes=("driver",), gives=("same",), kerr_gamma=0.1807)
ax = viz.draw(viz.setup(BSVDriver(n_modes=2), kerr, viz.optics.photodiode()))
```

The values a function or a run-time method takes, which the objects do not hold, go in `run=`: they print on the
first driver, marked set.

```python
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)
ax = viz.draw(viz.setup(BSVDriver(n_modes=2), GasJet(Ip=0.579), Spectrometer(),
                        run=dict(mean_E0=E0, omega=omega, n_cycles=8)))
```

A scenario draws itself from its plain data, every value marked from its records (stated, assumed, derived,
unstated); `viz.setup_of(result)` gives the setup a result records.

```python
from ultrafastq.experiment import run_experiment
from ultrafastq.scenario import Scenario

ax = Scenario.preset("spasibko2017").draw()
run = run_experiment(BSVDriver(1), GasJet(0.579), E0, omega, n_samples=8)
ax = viz.draw(viz.setup_of(run))
```

## 3. A mechanism

`viz.mechanism(obj)` draws what happens in an object: its default view, or the view you name. A view is computed by
the library function the physics already uses, and states its model and validity as a badge: ✓ valid, ! caution,
✕ outside validity, ? unknown. The badge reads a statement (a capability, a function, a model statement), never ✓
without a check.

```python
from ultrafastq.states import GaussianState

sv = GaussianState.squeezed_vacuum(0.6)
print([v.name for v in viz.list_mechanisms(sv)])     # the views that draw it
ax = viz.mechanism(sv)                                # its default view
ax = viz.mechanism(name="three_step", intensity_wcm2=1.5e14, Ip=0.579)   # a view of parameters alone
scene = ax.figure.viz_scene
print(scene.validity.status, scene.validity.model)
```

A parameter you pass is marked set, one the view takes from the object is marked as the object holds it, and the
rest are the view's defaults. `scene.validity.status` is the badge's state: `inside` (✓), `edge` (!), `outside` (✕)
or `unknown` (?). `viz.list_mechanisms()` lists the views registered: 54 once the library is imported, and
`hierarchy_graph`, which `ultrafastq.hierarchy` registers when it is imported (55 in all); the
[gallery's mechanism pages](gallery.md) draw each at its defaults.

## 4. A result

`viz.draw(result)` draws a result, a report or a function's dict with its result view: the panels of what it holds,
a badge read from the producer's own statement and, where the result records what made it, a strip of that setup
above it. The plotting functions (``viz.plot_*``) draw in the same language.

```python
ax = viz.draw(run)                   # the experiment view: the setup's strip, the spectra, the run's badge
ax = viz.plot_experiment(run)        # the restyled plot of the same run
ax = viz.plot_wigner(sv, title="squeezed vacuum")
print([v.name for v in viz.list_result_views()][:5])
```

## 5. The three together

`viz.explain(scenario)` draws what a scenario builds, what happens in it and what it gives, as one figure: the
scenario's drawing, the mechanism view of its (target, driver) kinds and the observable, computed with the scenario's
own model and cached by its fingerprint. Each element keeps one colour in the three panels.

```python
fig = viz.explain(Scenario.preset("argon-bsv"))
print(fig.viz_record["modes"])       # {'setup': 'drawn', 'mechanism': 'computed', 'observable': 'computed'}
```

The scenario's panel is drawn (`'setup': 'drawn'`, from its plain data). The mechanism and the observable are each in
one of four modes: computed (the layer ran the model), given (a result or an answer you pass: `result=`, `answer=`),
outline (the observable's axis with its closed forms and the call that computes it: `observable="outline"`), or needs
(a card that names the values the scenario leaves unstated and how to set them).
`panels=` replaces a panel's view.

```python
from ultrafastq.scenario import UNSTATED

fig = viz.explain(Scenario.preset("argon-bsv"), observable="outline")
fig = viz.explain(Scenario.preset("heimerl2024").with_(driver_params={"n_modes": UNSTATED}))
print(fig.viz_record["modes"])       # the mechanism and the observable need the mode number
fig = viz.explain(Scenario.preset("argon-bsv"), panels=(None, "three_step", None), observable="outline")
```

`questions.explain(name, scenario)` draws a question's answer as the observable (`answer=`).

## 6. Varying and moving

`viz.small_multiple` draws one figure at a few values side by side; `viz.interact` puts the values on sliders in a
live kernel (with ipywidgets; without it, it returns the small multiple). `viz.animate` animates the three views where
motion is the point, and its strip is the animation for print.

```python
fig = viz.small_multiple("photon_ladder", n=3, nbar=(1.0, 20.0))
print(fig.description)
anim = viz.animate(name="three_step")
fig = anim.strip(n=5)
html = anim.to_html()                # matplotlib's player, its frames embedded; anim.save("three_step.html")
```

## 7. Style and export

Three themes: `notebook` (the default), `paper` (serif, at the sizes of a journal page) and `dark`. A figure keeps its theme;
`viz.style(theme)` applies one to your own matplotlib code. `ax=` draws into your own axes, and the figure is left to
you.

```python
import matplotlib.pyplot as plt

ax = viz.draw(BSVDriver(n_modes=2), theme="paper")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
viz.mechanism(name="photon_ladder", ax=axes[0])
viz.mechanism(sv, ax=axes[1])
plt.close(fig)

with viz.style("paper"):
    fig2, ax2 = plt.subplots(figsize=(3.4, 2.4))
    ax2.plot(np.arange(10), np.arange(10) ** 2)
plt.close(fig2)
```

`viz.to_svg(scene)` gives compact SVG text (text kept as text, the same bytes for the same scene) and
`viz.to_png(scene, dpi=...)` PNG bytes; a figure's description is its alt text.

```python
scene = viz.draw(GasJet(Ip=0.579)).figure.viz_scene
svg = viz.to_svg(scene)
png = viz.to_png(scene, dpi=200)
alt = scene.description
print(len(svg), len(png), alt[:60])
```

## 8. A figure for a paper

`viz.paper_figure` composes a figure of a paper, a column (3.4 in) or a page (7.0 in) wide: panel (a) the setup that
made the result, laid out for print by `viz.print_scene` (its glyphs, the names of its elements and the few values the
result depends on, every other value left to the caption), then plots of mechanism views (`fig.view`) or result views
(`fig.result`) drawn without their cards, plots of values you read (`fig.plot`, built with `viz.figure.line`,
`points`, `bars`, `band`, `errorbars` and the marks `hline`, `vline`, `note`, each naming its source) and axes of your
own (`fig.draw`). A view computed with `obj=` the object the setup draws is the setup's own result; a value the setup
prints that a view beside it computes with another value is a problem of the figure. The panels are lettered, every
text is set as print sets it (`I_sat` with its subscript, the minus sign), the layout is measured so that each panel is
drawn at its printed size, and `fig.save` refuses a figure whose texts overlap, leave it or have a nominal size under
6 pt (the font size of a text; its subscripts and superscripts are set smaller), or whose view has a badge that is not ✓
and that the caption (`fig.caption`) does not state where it describes that panel. `fig.diagnostics()` lists what
those tests of text against text do not see, and refuses nothing: a text or a legend that lies on the drawn data of
its axes (a curve, a marker, a bar), and a setup's leader that runs through a label or starts on another element.

```python
from ultrafastq.scenario import Scenario
from ultrafastq.viz import figure as F

sc = Scenario.preset("argon-bsv").with_(mean_intensity_wcm2=6e13, driver_params={"n_modes": 4})
fig = viz.paper_figure(ratios=(1.4, 1, 1))
fig.setup(0, sc, show={"driver.mean_intensity_wcm2": "⟨I⟩ = {value:.2g} W/cm²",
                       "driver.params.n_modes": "M = {value}"}, names={"target": "argon atom"}, title="BSV on argon")
fig.view(1, "intensity_ensemble", obj=sc, plot="law", title="the driver's intensities")
x = np.linspace(0.5, 2.5, 9)
fig.plot(2, F.plot([F.line(x, 40 + 10 * x, label="ensemble", role="harmonic", source="my_scan.json")],
                   x="intensity (10¹⁴ W/cm²)", y="end (order)"), title="a scan of your own")
fig.caption("(a) Four-mode BSV on argon. (b) Its intensity law, the gamma law of the bright limit of the phase-space "
            "average (caution). (c) A scan read from a file.")
print(fig.problems(), [p["letter"] for p in fig.record["panels"]])
plt.close(fig.figure)
```

A gas jet gives its photoelectrons at a second output, so a list of two arms after it draws the harmonics and the
electrons to their detectors: `viz.setup(BSVDriver(), GasJet(Ip=0.579), [viz.arm(Spectrometer()),
viz.arm(ElectronSpectrometer())])`. 

## 9. In a notebook

`viz.notebook()` registers display formatters with IPython: an object of a drawable class at the end of a cell
shows its card, and a figure of the layer shows once, with its record in the output's metadata (its kind, name,
object, each value's provenance, its badge, its time and its description). Outside IPython it registers nothing.

```python
n = viz.notebook()                   # figures stored as PNG
n = viz.notebook(format="svg")       # or as SVG
print(n)                             # 0 outside IPython
```

A notebook stores each figure as a PNG of 144 dpi, twice the resolution of matplotlib's inline figures, with a palette
of at most 256 colours that moves 99 % of its pixels by at most 8 of 255 levels: every notebook viewer shows it,
GitHub's included. `format="svg"` stores compact SVG instead, which keeps the text as text and stays sharp at any
zoom, but which GitHub's notebook view does not show. One figure per cell keeps each with its record. The 148
tutorials draw their experiments, mechanisms and results this way, and the records are how the [gallery](gallery.md)
knows which notebooks draw each entry.

## 10. Where to look next

- The [gallery](gallery.md): every glyph, card, setup, preset, mechanism view, result view, plot, explanation and
  animation, each with the code that drew it.
- The [visual language](visual_language.md): the colours and their second cues, the themes, the glyphs, the layout
  rules and the coverage map of every class.
- [Drawing in a plugin](plugin_api.md): a plugin's card, glyph and views.
- The [named schematics](gallery/schematics.md): what each of the 24 names of `viz.show_schematic` draws now.
