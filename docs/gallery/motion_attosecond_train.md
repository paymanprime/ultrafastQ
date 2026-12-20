# Animation: attosecond_train

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

`viz.animate(name="attosecond_train")`, played: 7 frames of the view as `q_max` varies, computed with `atto_interferometry.attosecond_trains.train_profile`, `atto_interferometry.attosecond_trains.emission_time`, `semiclassical.cutoff_energy`. The player is matplotlib's, its frames embedded in the page; the PDF shows the strip instead.

```python
viz.animate(name="attosecond_train").to_html()
```

````{only} html
```{raw} html
:file: ../_generated/gallery/anim_attosecond_train.html
```
````

````{only} latex
```{image} ../_generated/gallery/anim_attosecond_train.svg
:alt: 7 frames of the animation attosecond_train (an attosecond pulse train, order by order), from up to H13 to up to H25: The odd harmonics H13–H25 over one optical cycle: two bursts, FWHM 185 as.
```
````

The strip of the same animation is in the {doc}`motion page <motion>`.
