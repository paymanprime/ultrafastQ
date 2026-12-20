# Motion

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The three views where motion is the point, as strips for print (each animation plays on its own page), and a small multiple: one view at a few values side by side.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Animations, as strips for print

(gallery-anim_three_step)=
### three_step

*animation strip*

```{image} ../_generated/gallery/anim_three_step.svg
:alt: 5 frames of the animation three_step (the three-step model over one optical cycle), from t = 0.03 T to t = 1.00 T: At t = 1.00 T: 12 electrons born, 12 back at the nucleus (I = 1.5e+14 W/cm², ω = 0.057 a.u.; Ip = 15.76 eV for the Keldysh parameter). Badge: ! caution (Keldysh γ = 0.938).
```

5 frames of the animation three\_step (the three-step model over one optical cycle), from t = 0.03 T to t = 1.00 T: At t = 1.00 T: 12 electrons born, 12 back at the nucleus (I = 1.5e+14 W/cm², ω = 0.057 a.u.; Ip = 15.76 eV for the Keldysh parameter). Badge: ! caution (Keldysh γ = 0.938).

```python
viz.animate(name="three_step").strip(n=5)
```

- **Varies:** `t / T`, 30 frames
- **Computes with:** `semiclassical.classical_paths`, `semiclassical.classical_trajectories`, `semiclassical.ponderomotive_energy`, `semiclassical.qadk.keldysh_parameter`, `strong_field.barrier_suppression_field`
- **Played:** {doc}`motion_three_step` (`viz.animate(name="three_step").to_html()`)
- **API:** {py:func}`ultrafastq.viz.animate`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [6.1](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/01_three_step_model.ipynb)

(gallery-anim_wigner_loss)=
### wigner_loss

*animation strip*

```{image} ../_generated/gallery/anim_wigner_loss.svg
:alt: 5 frames of the animation wigner_loss (a cat state through a loss channel), from η = 1.00 to η = 0.50: The Wigner function of the odd cat, β = 2, after a loss channel of transmission 0.500: πW(0, 0) = 0.0000.
```

5 frames of the animation wigner\_loss (a cat state through a loss channel), from η = 1.00 to η = 0.50: The Wigner function of the odd cat, β = 2, after a loss channel of transmission 0.500: πW(0, 0) = 0.0000.

```python
viz.animate(name="wigner_loss").strip(n=5)
```

- **Varies:** `eta`, 30 frames
- **Computes with:** `nongaussian.SumOfGaussians.coherent_superposition`, `nongaussian.SumOfGaussians.loss`, `nongaussian.SumOfGaussians.wigner`
- **Played:** {doc}`motion_wigner_loss` (`viz.animate(name="wigner_loss").to_html()`)
- **API:** {py:func}`ultrafastq.viz.animate`
- **Drawn in:** [5.8](../_generated/notebooks/tutorials/05_propagation_and_decoherence/08_qutip_decoherence.ipynb)

(gallery-anim_attosecond_train)=
### attosecond_train

*animation strip*

```{image} ../_generated/gallery/anim_attosecond_train.svg
:alt: 7 frames of the animation attosecond_train (an attosecond pulse train, order by order), from up to H13 to up to H25: The odd harmonics H13–H25 over one optical cycle: two bursts, FWHM 185 as.
```

7 frames of the animation attosecond\_train (an attosecond pulse train, order by order), from up to H13 to up to H25: The odd harmonics H13–H25 over one optical cycle: two bursts, FWHM 185 as.

```python
viz.animate(name="attosecond_train").strip(n=7)
```

- **Varies:** `q_max`, 7 frames
- **Computes with:** `atto_interferometry.attosecond_trains.train_profile`, `atto_interferometry.attosecond_trains.emission_time`, `semiclassical.cutoff_energy`
- **Played:** {doc}`motion_attosecond_train` (`viz.animate(name="attosecond_train").to_html()`)
- **API:** {py:func}`ultrafastq.viz.animate`
- **Drawn in:** [3.1](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/01_attosecond_trains.ipynb)

## A small multiple

(gallery-small_multiple_photon_ladder)=
### photon_ladder at three values

*small multiple*

```{image} ../_generated/gallery/small_multiple_photon_ladder.svg
:alt: The photon_ladder at 3 values of n̄ (1, 4.47, 20), side by side; varied: n̄ (geometric midpoints).
```

The photon\_ladder at 3 values of n̄ (1, 4.47, 20), side by side; varied: n̄ (geometric midpoints).

```python
viz.small_multiple("photon_ladder", n=3, nbar=(1.0, 20.0))
```

- **What it is:** the figure `viz.interact` returns without ipywidgets: the view at the endpoints and the midpoint of the first range
- **API:** {py:func}`ultrafastq.viz.small_multiple`, {py:func}`ultrafastq.viz.interact`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb)
