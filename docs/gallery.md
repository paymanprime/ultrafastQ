# Gallery of the visual layer

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

Every figure the visual layer (`ultrafastq.viz`) draws: 299 entries on 27 pages. Each entry shows the figure, its description, the code that drew it (the builder runs that code and draws what it draws), and the tutorial notebooks that draw the same entry. `viz.list_setups()`, `viz.list_mechanisms()`, `viz.list_result_views()` and `viz.list_animations()` list the same entries once the packages that provide views are imported (`import ultrafastq.hierarchy, ultrafastq.expdata, ultrafastq.benchmarks`: the visual layer imports none of them, and `viz.list_mechanisms()` lists 54 views without them).

## How to read a figure

Every number a figure prints is read from its object or computed by a named library call, and keeps its provenance. Setups, scenario drawings and the values labelled on a figure show it by their look; a card's table writes it as a word in its third column, and the parameter lines under a view or a result write it after the value, in parentheses, with the field it comes from ("ω = 0.057 a.u. (driver.omega_au, assumed)"):

| Provenance | Means | Looks | Written |
| --- | --- | --- | --- |
| set | a value the object or the user set | plain | set |
| default | equal to the default of the class or of the schema (given or not) | plain, then "(default)" | default |
| computed | computed by a named library call | italic | computed, or (computed) |
| stated | a statement: a card's note, a record's value a scenario states | plain | stated |
| assumed | an assumption of a scenario | a dashed frame and the word assumed | (…, assumed) |
| derived | computed from a scenario's values (stated or assumed) | a dash-dot frame and the word derived | (…, derived) |
| unstated | a value nothing states | a grey ? | ? |

A mechanism view, a result view or an explanation states its validity as a badge, read from the statement it names (a capability, a function, a model statement), never ✓ without a check. The badge prints its icon and the statement's own word ("! bright limit", "✓ certified at 95 %"); the line under the figure lists the checks:

| Icon | Means |
| --- | --- |
| ✓ valid | every check of the statement passes |
| ! caution | a check is near the model's limit, or the figure rests on an approximation it names |
| ✕ outside validity | a check fails: the figure is outside the model's validity |
| ? validity unknown | no check: the statement is an assumption nothing checks, or there is no statement |

A scenario's driver that the library does not implement yet is drawn with the badge "described". A value with a note carries the note's number, raised ("assumed¹"; in parentheses where it would follow a digit); the notes are under the drawing.

A beam's colour carries its role, and a second cue carries it too, so that no meaning rests on colour alone (a setup's key draws the cue on its swatch):

| Beam | Colour | Second cue |
| --- | --- | --- |
| `driver` | `#D55E00` | thick solid beam |
| `field2` | `#E69F00` | dash-dot beam |
| `harmonic` | `#CC79A7` | thin beam with comb ticks |
| `electron` | `#0072B2` | dotted trajectory, filled dots |
| `quantum` | `#009E73` | ellipses and hatching |
| `signal` | `#5F5F5F` | thin dashed line |

An explanation keys its elements by colour, one colour for each element across its three panels, and names each element's beam cue in its key.

The [visual language](visual_language.md) is the reference of the colours, the type and the glyphs; the [visual guide](visual_guide.md) shows how to draw each kind of figure.

## The pages

| Page | Entries |
| --- | --- |
| [Glyphs](gallery/glyphs.md) | 5 |
| [Drivers and pulses](gallery/elements_drivers.md) | 19 |
| [Sources and states](gallery/elements_sources.md) | 23 |
| [Media, targets and engines](gallery/elements_media.md) | 44 |
| [Detectors](gallery/elements_detectors.md) | 26 |
| [Optics, channels and modelled elements](gallery/elements_optics.md) | 40 |
| [Named setups and presets](gallery/setups.md) | 24 |
| [Mechanisms, area 0: fundamentals](gallery/mechanisms_0.md) | 6 |
| [Mechanisms, area 1: bright squeezed vacuum](gallery/mechanisms_1.md) | 5 |
| [Mechanisms, area 2: quantum HHG](gallery/mechanisms_2.md) | 8 |
| [Mechanisms, area 3: attosecond quantum optics](gallery/mechanisms_3.md) | 4 |
| [Mechanisms, area 4: solids and quantum materials](gallery/mechanisms_4.md) | 7 |
| [Mechanisms, area 5: propagation and decoherence](gallery/mechanisms_5.md) | 5 |
| [Mechanisms, area 6: strong-field quantum optics](gallery/mechanisms_6.md) | 5 |
| [Mechanisms, area 7: detection, inference and evidence](gallery/mechanisms_7.md) | 3 |
| [Mechanisms, area 8: free electrons and X-rays](gallery/mechanisms_8.md) | 3 |
| [Mechanisms, area 9: structured and chiral fields](gallery/mechanisms_9.md) | 3 |
| [Mechanisms, area 10: atoms and molecules](gallery/mechanisms_10.md) | 6 |
| [Result views](gallery/results.md) | 34 |
| [Restyled plots](gallery/plots.md) | 14 |
| [Explanations](gallery/explain.md) | 10 |
| [Motion](gallery/motion.md) | 4 |
| [Animation: three_step](gallery/motion_three_step.md) | 1 animation |
| [Animation: wigner_loss](gallery/motion_wigner_loss.md) | 1 animation |
| [Animation: attosecond_train](gallery/motion_attosecond_train.md) | 1 animation |
| [Figures for print](gallery/figures.md) | 1 |
| [Named schematics](gallery/schematics.md) | 24 names |

## Quality

Release 3.3.2 drew the 299 figures and 3 animations in the baseline environment (matplotlib 3.11.2, FreeType 2.14.3) and measured each (`docs/data/visual_quality.json`):

- the largest SVG 121.9 kB (gate: 150 kB), the largest PNG at 100 dpi 342.7 kB (gate: 250 kB, an explanation 400 kB);
- the smallest type 6.0 pt (gate: 7 pt, the notebook theme's smallest size);
- 0 overlapping labels and 0 labels outside a figure (gate: none);
- 0 figures without a description (gate: none).

Gates passed: all. The report's timings are not gates (machines differ); `ultrafastq perf` tracks three kernels instead.

```{toctree}
:hidden:
:maxdepth: 1

gallery/glyphs
gallery/elements_drivers
gallery/elements_sources
gallery/elements_media
gallery/elements_detectors
gallery/elements_optics
gallery/setups
gallery/mechanisms_0
gallery/mechanisms_1
gallery/mechanisms_2
gallery/mechanisms_3
gallery/mechanisms_4
gallery/mechanisms_5
gallery/mechanisms_6
gallery/mechanisms_7
gallery/mechanisms_8
gallery/mechanisms_9
gallery/mechanisms_10
gallery/results
gallery/plots
gallery/explain
gallery/motion
gallery/motion_three_step
gallery/motion_wigner_loss
gallery/motion_attosecond_train
gallery/figures
gallery/schematics
```
