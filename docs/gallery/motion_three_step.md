# Animation: three_step

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

`viz.animate(name="three_step")`, played: 30 frames of the view as `t / T` varies, computed with `semiclassical.classical_paths`, `semiclassical.classical_trajectories`, `semiclassical.ponderomotive_energy`, `semiclassical.qadk.keldysh_parameter`, `strong_field.barrier_suppression_field`. The player is matplotlib's, its frames embedded in the page; the PDF shows the strip instead.

```python
viz.animate(name="three_step").to_html()
```

````{only} html
```{raw} html
:file: ../_generated/gallery/anim_three_step.html
```
````

````{only} latex
```{image} ../_generated/gallery/anim_three_step.svg
:alt: 5 frames of the animation three_step (the three-step model over one optical cycle), from t = 0.03 T to t = 1.00 T: At t = 1.00 T: 12 electrons born, 12 back at the nucleus (I = 1.5e+14 W/cm², ω = 0.057 a.u.; Ip = 15.76 eV for the Keldysh parameter). Badge: ! caution (Keldysh γ = 0.938).
```
````

The strip of the same animation is in the {doc}`motion page <motion>`.
