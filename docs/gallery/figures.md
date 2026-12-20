# Figures for print

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

`viz.paper_figure`: a figure of a paper, a column or a page wide, its panel (a) the setup laid out for print and its other panels the plots of views and of values you read, each lettered; the figure is measured so that every panel is drawn at its printed size, and checked before it is saved. The paper theme's smallest type is 6 pt.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Figures for print

(gallery-paper_figure_argon)=
### a setup and two views, 7.0 in wide

*figure for print*

```{image} ../_generated/gallery/paper_figure_argon.svg
:alt: A figure for print of 3 panels: (a) BSV on argon; (b) the driver's intensities; (c) the ensemble's nodes.
```

A figure for print of 3 panels: (a) BSV on argon; (b) the driver's intensities; (c) the ensemble's nodes.

```python
from ultrafastq.scenario import Scenario

sc = Scenario.preset("argon-bsv").with_(mean_intensity_wcm2=6e13, driver_params={"n_modes": 4})
fig = viz.paper_figure(ratios=(1.4, 1, 1))
fig.setup(0, sc, show={"driver.mean_intensity_wcm2": "⟨I⟩ = {value:.2g} W/cm²",
                       "driver.params.n_modes": "M = {value}"}, names={"target": "argon atom"}, title="BSV on argon")
fig.view(1, "intensity_ensemble", obj=sc, plot="law", title="the driver's intensities")
fig.view(2, "intensity_ensemble", obj=sc, plot="nodes", title="the ensemble's nodes")
fig.caption("(a) Four-mode BSV on argon. (b) Its intensity law and (c) the nodes of its ensemble, in the bright "
            "limit of the phase-space average (caution).")
fig.render()
```

- **What it is:** the composer of the papers' figures: panel (a) the setup laid out for print (`viz.print_scene`), the plots of views computed from the objects it draws and drawn without their cards, every panel lettered and the whole checked (overlapping or undersized type, a badge the caption must state, a printed value a view computes with another)
- **API:** {py:func}`ultrafastq.viz.paper_figure`, {py:class}`ultrafastq.viz.PaperFigure`, {py:func}`ultrafastq.viz.print_scene`, {py:func}`ultrafastq.viz.draw_panel`
- **Drawn in:** no tutorial notebook
