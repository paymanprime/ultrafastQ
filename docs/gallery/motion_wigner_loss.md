# Animation: wigner_loss

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

`viz.animate(name="wigner_loss")`, played: 30 frames of the view as `eta` varies, computed with `nongaussian.SumOfGaussians.coherent_superposition`, `nongaussian.SumOfGaussians.loss`, `nongaussian.SumOfGaussians.wigner`. The player is matplotlib's, its frames embedded in the page; the PDF shows the strip instead.

```python
viz.animate(name="wigner_loss").to_html()
```

````{only} html
```{raw} html
:file: ../_generated/gallery/anim_wigner_loss.html
```
````

````{only} latex
```{image} ../_generated/gallery/anim_wigner_loss.svg
:alt: 5 frames of the animation wigner_loss (a cat state through a loss channel), from η = 1.00 to η = 0.50: The Wigner function of the odd cat, β = 2, after a loss channel of transmission 0.500: πW(0, 0) = 0.0000.
```
````

The strip of the same animation is in the {doc}`motion page <motion>`.
