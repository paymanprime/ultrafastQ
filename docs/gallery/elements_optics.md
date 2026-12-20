# Optics, channels and modelled elements

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

What the library does not model, drawn grey and marked ° (`viz.optics`); the channels; and elements the library computes with a function rather than a class, drawn in colour with the function named (`viz.modelled`), each as a tutorial writes it.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Channels

(gallery-card_mode)=
### Mode

*channels*

```{image} ../_generated/gallery/card_Mode.svg
:alt: The Mode card: carrier = frequency; label = signal; centre (a.u.) = 0.057; width = 0.005; basis = none.
```

The Mode card: carrier = frequency; label = signal; centre (a.u.) = 0.057; width = 0.005; basis = none.

```python
from ultrafastq.modes import Mode

viz.draw(Mode(carrier='frequency', label='signal', center=0.057, width=0.005))
```

- **Class:** `ultrafastq.modes.spec.Mode`
- **In a setup:** a card only (it stands in no beam path)
- **Glyph:** `wave_packet`
- **Drawn in:** [9.7](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/07_spatiotemporal_modes.ipynb)

(gallery-card_gaussianchannel)=
### GaussianChannel

*channels*

```{image} ../_generated/gallery/card_GaussianChannel.svg
:alt: The GaussianChannel card: name = loss; modes = all; η = 0.8; class = attenuator; physical = True; entanglement breaking = False; added noise = 0.2; physicality margin = 0 (to rounding); modes acted on = 1. Inset: an image of GaussianChannel.X, GaussianChannel.Y, row against columns of X | of Y.
```

The GaussianChannel card: name = loss; modes = all; η = 0.8; class = attenuator; physical = True; entanglement breaking = False; added noise = 0.2; physicality margin = 0 (to rounding); modes acted on = 1. Inset: an image of GaussianChannel.X, GaussianChannel.Y, row against columns of X \| of Y.

```python
from ultrafastq.channels import GaussianChannel

viz.draw(GaussianChannel.loss([0.8]))
```

- **Class:** `ultrafastq.channels.gaussian.GaussianChannel`
- **In a setup:** takes any; gives same
- **Glyph:** `box` (a frame of the layout, not on the glyph sheets: a labelled box: an element without a glyph of its own (a channel, an electronics unit))
- **Drawn in:** [0.5](../_generated/notebooks/tutorials/00_fundamentals/05_channels.ipynb), [5.3](../_generated/notebooks/tutorials/05_propagation_and_decoherence/03_covariance_propagator.ipynb), [5.9](../_generated/notebooks/tutorials/05_propagation_and_decoherence/09_leaky_cavities_nla.ipynb), [7.8](../_generated/notebooks/tutorials/07_detection_inference_evidence/08_bayesian_inference.ipynb)

(gallery-card_krauschannel)=
### KrausChannel

*channels*

```{image} ../_generated/gallery/card_KrausChannel.svg
:alt: The KrausChannel card: name = amplitude damping; Kraus operators = 2; modes = all; trace preserving = True.
```

The KrausChannel card: name = amplitude damping; Kraus operators = 2; modes = all; trace preserving = True.

```python
from ultrafastq.channels import KrausChannel

viz.draw(KrausChannel((np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]]), np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]])),
                      name="amplitude damping"))
```

- **Class:** `ultrafastq.channels.other.KrausChannel`
- **In a setup:** takes any; gives same
- **Glyph:** `box` (a frame of the layout, not on the glyph sheets: a labelled box: an element without a glyph of its own (a channel, an electronics unit))
- **Drawn in:** no tutorial notebook

(gallery-card_componentchannel)=
### ComponentChannel

*channels*

```{image} ../_generated/gallery/card_ComponentChannel.svg
:alt: The ComponentChannel card: name = loss on each component; modes = all; per component = on.
```

The ComponentChannel card: name = loss on each component; modes = all; per component = on.

```python
from ultrafastq.channels import ComponentChannel, GaussianChannel

viz.draw(ComponentChannel(GaussianChannel.loss([0.8]).on, name="loss on each component"))
```

- **Class:** `ultrafastq.channels.other.ComponentChannel`
- **In a setup:** takes any; gives same
- **Glyph:** `box` (a frame of the layout, not on the glyph sheets: a labelled box: an element without a glyph of its own (a channel, an electronics unit))
- **Drawn in:** no tutorial notebook

(gallery-card_stochasticchannel)=
### StochasticChannel

*channels*

```{image} ../_generated/gallery/card_StochasticChannel.svg
:alt: The StochasticChannel card: name = stochastic; weights = (0.3, 0.7); modes = all; members = 2. Nested: StochasticChannel.members[0]: EfficiencyChannel, StochasticChannel.members[1]: EfficiencyChannel.
```

The StochasticChannel card: name = stochastic; weights = (0.3, 0.7); modes = all; members = 2. Nested: StochasticChannel.members\[0\]: EfficiencyChannel, StochasticChannel.members\[1\]: EfficiencyChannel.

```python
from ultrafastq.channels import StochasticChannel
from ultrafastq.povm import EfficiencyChannel

viz.draw(StochasticChannel([EfficiencyChannel(0.5), EfficiencyChannel(0.9)], [0.3, 0.7]))
```

- **Class:** `ultrafastq.channels.other.StochasticChannel`
- **In a setup:** takes any; gives same
- **Glyph:** none (the card draws its values and its inset alone)
- **Drawn in:** [5.12](../_generated/notebooks/tutorials/05_propagation_and_decoherence/12_design_squeezing_survival.ipynb)

(gallery-card_probabilisticmap)=
### ProbabilisticMap

*channels*

```{image} ../_generated/gallery/card_ProbabilisticMap.svg
:alt: The ProbabilisticMap card: name = noiseless_amplifier; success_probability = 0.08779; modes = all; apply = apply.
```

The ProbabilisticMap card: name = noiseless\_amplifier; success\_probability = 0.08779; modes = all; apply = apply.

```python
from ultrafastq.channels import noiseless_amplifier

viz.draw(noiseless_amplifier(1.5, cutoff=3))
```

- **Class:** `ultrafastq.channels.other.ProbabilisticMap`
- **In a setup:** takes any; gives same
- **Glyph:** `box` (a frame of the layout, not on the glyph sheets: a labelled box: an element without a glyph of its own (a channel, an electronics unit))
- **Drawn in:** no tutorial notebook

(gallery-card_efficiencychannel)=
### EfficiencyChannel

*channels*

```{image} ../_generated/gallery/card_EfficiencyChannel.svg
:alt: The EfficiencyChannel card: η = 0.7; name = efficiency; modes = all.
```

The EfficiencyChannel card: η = 0.7; name = efficiency; modes = all.

```python
from ultrafastq.povm import EfficiencyChannel

viz.draw(EfficiencyChannel(0.7))
```

- **Class:** `ultrafastq.povm.distributions.EfficiencyChannel`
- **In a setup:** takes driver, field2, harmonic, quantum; gives same
- **Glyph:** `box` (a frame of the layout, not on the glyph sheets: a labelled box: an element without a glyph of its own (a channel, an electronics unit))
- **Drawn in:** no tutorial notebook

(gallery-card_jitterchannel)=
### JitterChannel

*channels*

```{image} ../_generated/gallery/card_JitterChannel.svg
:alt: The JitterChannel card: name = jitter; modes = all; mixing = (3 × 3). Inset: an image of JitterChannel.mixing, from bin against to bin.
```

The JitterChannel card: name = jitter; modes = all; mixing = (3 × 3). Inset: an image of JitterChannel.mixing, from bin against to bin.

```python
from ultrafastq.povm import JitterChannel

viz.draw(JitterChannel(np.array([[0.8, 0.2, 0.0], [0.1, 0.8, 0.1], [0.0, 0.2, 0.8]])))
```

- **Class:** `ultrafastq.povm.distributions.JitterChannel`
- **In a setup:** takes driver, field2, harmonic, quantum; gives same
- **Glyph:** `box` (a frame of the layout, not on the glyph sheets: a labelled box: an element without a glyph of its own (a channel, an electronics unit))
- **Drawn in:** no tutorial notebook

## Optics the library does not model

(gallery-optics_focus)=
### viz.optics.focus

*optics*

```{image} ../_generated/gallery/optics_focus.svg
:alt: The not-modelled element focus (focus), drawn grey: f = 500 mm.
```

The not-modelled element focus (focus), drawn grey: f = 500 mm.

```python
viz.draw(viz.optics.focus(f_mm=500))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `lens`
- **Drawn in:** [0.1](../_generated/notebooks/tutorials/00_fundamentals/01_getting_started.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [5.4](../_generated/notebooks/tutorials/05_propagation_and_decoherence/04_uppe_thick_crystals.ipynb)

(gallery-optics_lens)=
### viz.optics.lens

*optics*

```{image} ../_generated/gallery/optics_lens.svg
:alt: The not-modelled element lens (lens), drawn grey: f = 100 mm.
```

The not-modelled element lens (lens), drawn grey: f = 100 mm.

```python
viz.draw(viz.optics.lens(f_mm=100))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `lens`
- **Drawn in:** no tutorial notebook

(gallery-optics_flat_mirror)=
### viz.optics.flat_mirror

*optics*

```{image} ../_generated/gallery/optics_flat_mirror.svg
:alt: The not-modelled element mirror (flat_mirror), drawn grey: no parameters.
```

The not-modelled element mirror (flat\_mirror), drawn grey: no parameters.

```python
viz.draw(viz.optics.flat_mirror())
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `flat_mirror`
- **Drawn in:** no tutorial notebook

(gallery-optics_curved_mirror)=
### viz.optics.curved_mirror

*optics*

```{image} ../_generated/gallery/optics_curved_mirror.svg
:alt: The not-modelled element curved mirror (curved_mirror), drawn grey: f = 250 mm.
```

The not-modelled element curved mirror (curved\_mirror), drawn grey: f = 250 mm.

```python
viz.draw(viz.optics.curved_mirror(f_mm=250))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `curved_mirror`
- **Drawn in:** no tutorial notebook

(gallery-optics_beam_splitter)=
### viz.optics.beam_splitter

*optics*

```{image} ../_generated/gallery/optics_beam_splitter.svg
:alt: The not-modelled element beam splitter (beam_splitter), drawn grey: R = 0.3.
```

The not-modelled element beam splitter (beam\_splitter), drawn grey: R = 0.3.

```python
viz.draw(viz.optics.beam_splitter(ratio=0.3))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same; two outputs
- **Glyph:** `beam_splitter`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [3.2](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/02_quantized_rabbitt.ipynb), [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [3.8](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/08_quantum_timing.ipynb), [7.12](../_generated/notebooks/tutorials/07_detection_inference_evidence/12_metrology_and_sensing.ipynb)

(gallery-optics_dichroic_mirror)=
### viz.optics.dichroic_mirror

*optics*

```{image} ../_generated/gallery/optics_dichroic_mirror.svg
:alt: The not-modelled element dichroic (dichroic_mirror), drawn grey: reflects = harmonic.
```

The not-modelled element dichroic (dichroic\_mirror), drawn grey: reflects = harmonic.

```python
viz.draw(viz.optics.dichroic_mirror(reflects=("harmonic",)))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same; two outputs
- **Glyph:** `dichroic_mirror`
- **Drawn in:** [2.3](../_generated/notebooks/tutorials/02_quantum_hhg/03_displacement_and_conditioning.ipynb), [8.5](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/05_qpinem_photon_statistics.ipynb), [8.6](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/06_electron_heralded_photons.ipynb)

(gallery-optics_filter)=
### viz.optics.filter

*optics*

```{image} ../_generated/gallery/optics_filter.svg
:alt: The not-modelled element Al filter (filter), drawn grey: blocks = driver.
```

The not-modelled element Al filter (filter), drawn grey: blocks = driver.

```python
viz.draw(viz.optics.filter("Al", blocks=("driver",)))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `filter`
- **Drawn in:** [0.1](../_generated/notebooks/tutorials/00_fundamentals/01_getting_started.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [3.2](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/02_quantized_rabbitt.ipynb), [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [3.5](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/05_two_colour_interferometers.ipynb), [5.1](../_generated/notebooks/tutorials/05_propagation_and_decoherence/01_phase_matching.ipynb), [5.2](../_generated/notebooks/tutorials/05_propagation_and_decoherence/02_harmonic_buildup.ipynb), [5.5](../_generated/notebooks/tutorials/05_propagation_and_decoherence/05_collective_emission.ipynb)

(gallery-optics_delay_stage)=
### viz.optics.delay_stage

*optics*

```{image} ../_generated/gallery/optics_delay_stage.svg
:alt: The not-modelled element delay τ (delay_stage), drawn grey: no parameters.
```

The not-modelled element delay τ (delay\_stage), drawn grey: no parameters.

```python
viz.draw(viz.optics.delay_stage(label="τ"))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `delay_stage`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [3.2](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/02_quantized_rabbitt.ipynb), [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [3.8](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/08_quantum_timing.ipynb), [7.12](../_generated/notebooks/tutorials/07_detection_inference_evidence/12_metrology_and_sensing.ipynb)

(gallery-optics_iris)=
### viz.optics.iris

*optics*

```{image} ../_generated/gallery/optics_iris.svg
:alt: The not-modelled element iris (iris), drawn grey: no parameters.
```

The not-modelled element iris (iris), drawn grey: no parameters.

```python
viz.draw(viz.optics.iris())
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `iris`
- **Drawn in:** no tutorial notebook

(gallery-optics_half_wave_plate)=
### viz.optics.half_wave_plate

*optics*

```{image} ../_generated/gallery/optics_half_wave_plate.svg
:alt: The not-modelled element λ/2 plate (half_wave_plate), drawn grey: θ = 22.5 deg.
```

The not-modelled element λ/2 plate (half\_wave\_plate), drawn grey: θ = 22.5 deg.

```python
viz.draw(viz.optics.half_wave_plate(angle=22.5))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `half_wave_plate`
- **Drawn in:** [9.6](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/06_vector_beams.ipynb)

(gallery-optics_quarter_wave_plate)=
### viz.optics.quarter_wave_plate

*optics*

```{image} ../_generated/gallery/optics_quarter_wave_plate.svg
:alt: The not-modelled element λ/4 plate (quarter_wave_plate), drawn grey: θ = 45 deg.
```

The not-modelled element λ/4 plate (quarter\_wave\_plate), drawn grey: θ = 45 deg.

```python
viz.draw(viz.optics.quarter_wave_plate(angle=45))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `quarter_wave_plate`
- **Drawn in:** [3.7](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/07_electro_optic_sampling.ipynb), [4.10](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/10_forbidden_harmonics.ipynb)

(gallery-optics_polarizer)=
### viz.optics.polarizer

*optics*

```{image} ../_generated/gallery/optics_polarizer.svg
:alt: The not-modelled element polarizer (polarizer), drawn grey: θ = 0 deg.
```

The not-modelled element polarizer (polarizer), drawn grey: θ = 0 deg.

```python
viz.draw(viz.optics.polarizer(angle=0.0))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `polarizer`
- **Drawn in:** [4.10](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/10_forbidden_harmonics.ipynb), [9.6](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/06_vector_beams.ipynb)

(gallery-optics_grating)=
### viz.optics.grating

*optics*

```{image} ../_generated/gallery/optics_grating.svg
:alt: The not-modelled element grating (grating), drawn grey: no parameters.
```

The not-modelled element grating (grating), drawn grey: no parameters.

```python
viz.draw(viz.optics.grating())
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `grating`
- **Drawn in:** no tutorial notebook

(gallery-optics_prism)=
### viz.optics.prism

*optics*

```{image} ../_generated/gallery/optics_prism.svg
:alt: The not-modelled element prism (prism), drawn grey: no parameters.
```

The not-modelled element prism (prism), drawn grey: no parameters.

```python
viz.draw(viz.optics.prism())
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `prism`
- **Drawn in:** no tutorial notebook

(gallery-optics_fibre)=
### viz.optics.fibre

*optics*

```{image} ../_generated/gallery/optics_fibre.svg
:alt: The not-modelled element fibre (fibre), drawn grey: no parameters.
```

The not-modelled element fibre (fibre), drawn grey: no parameters.

```python
viz.draw(viz.optics.fibre())
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `fibre`
- **Drawn in:** no tutorial notebook

(gallery-optics_cavity)=
### viz.optics.cavity

*optics*

```{image} ../_generated/gallery/optics_cavity.svg
:alt: The not-modelled element enhancement cavity (cavity), drawn grey: no parameters; it holds emitter.
```

The not-modelled element enhancement cavity (cavity), drawn grey: no parameters; it holds emitter.

```python
emitter = viz.optics.element("emitter", glyph="atom", takes=("driver",), gives=("harmonic",))
viz.draw(viz.optics.cavity(emitter, label="enhancement cavity"))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `cavity`
- **Drawn in:** [5.9](../_generated/notebooks/tutorials/05_propagation_and_decoherence/09_leaky_cavities_nla.ipynb)

(gallery-optics_slm)=
### viz.optics.slm

*optics*

```{image} ../_generated/gallery/optics_slm.svg
:alt: The not-modelled element object T(x) (slm), drawn grey: no parameters.
```

The not-modelled element object T(x) (slm), drawn grey: no parameters.

```python
viz.draw(viz.optics.slm(label="object T(x)"))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives same
- **Glyph:** `slm`
- **Drawn in:** no tutorial notebook

(gallery-optics_photodiode)=
### viz.optics.photodiode

*optics*

```{image} ../_generated/gallery/optics_photodiode.svg
:alt: The not-modelled element bucket detector (photodiode), drawn grey: no parameters.
```

The not-modelled element bucket detector (photodiode), drawn grey: no parameters.

```python
viz.draw(viz.optics.photodiode(label="bucket detector"))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `photodiode`
- **Drawn in:** [1.4](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/04_g2_conventions.ipynb), [7.12](../_generated/notebooks/tutorials/07_detection_inference_evidence/12_metrology_and_sensing.ipynb), [8.9](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/09_fel_photon_statistics.ipynb), [8.12](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/12_nuclear_cavity_qed.ipynb), [8.13](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/13_nuclear_quantum_control.ipynb)

(gallery-optics_beam_dump)=
### viz.optics.beam_dump

*optics*

```{image} ../_generated/gallery/optics_beam_dump.svg
:alt: The not-modelled element beam dump (beam_dump), drawn grey: no parameters.
```

The not-modelled element beam dump (beam\_dump), drawn grey: no parameters.

```python
viz.draw(viz.optics.beam_dump())
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes any; gives nothing
- **Glyph:** `beam_dump`
- **Drawn in:** [1.4](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/04_g2_conventions.ipynb)

(gallery-optics_element)=
### viz.optics.element

*optics*

```{image} ../_generated/gallery/optics_element.svg
:alt: The not-modelled element pair medium (element), drawn grey: no parameters.
```

The not-modelled element pair medium (element), drawn grey: no parameters.

```python
viz.draw(viz.optics.element("pair medium", glyph="gas_jet", takes=("driver",), gives=("quantum",),
                             outputs=2))
```

- **Not modelled:** drawn grey and marked °; no computation of the library uses it
- **In a setup:** takes driver; gives quantum; two outputs
- **Glyph:** `gas_jet`
- **Drawn in:** [3.7](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/07_electro_optic_sampling.ipynb), [8.12](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/12_nuclear_cavity_qed.ipynb), [8.13](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/13_nuclear_quantum_control.ipynb), [9.5](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/05_vortex_beams_oam.ipynb), [9.6](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/06_vector_beams.ipynb), [9.8](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/08_oam_pairs_chsh.ipynb), [10.13](../_generated/notebooks/tutorials/10_atoms_and_molecules/13_molecules_pyscf.ipynb)

## Elements modelled by a library function

(gallery-modelled_kerr_medium)=
### Kerr medium

*modelled element*

```{image} ../_generated/gallery/modelled_kerr_medium.svg
:alt: Kerr medium, modelled by kerr_bsv.kerr_map_ensemble: kerr_gamma = 0.1807.
```

Kerr medium, modelled by kerr\_bsv.kerr\_map\_ensemble: kerr\_gamma = 0.1807.

```python
kerr = viz.modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
                    takes=("driver",), gives=("same",), kerr_gamma=0.1807)
viz.draw(kerr)
```

- **Modelled by:** `ultrafastq.kerr_bsv.kerr_map_ensemble` (named on the card; the drawing calls nothing)
- **In a setup:** takes driver; gives same
- **Glyph:** `kerr_crystal`
- **As written in:** notebook 0.15
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [1.8](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/08_kerr_nongaussianity.ipynb)

(gallery-modelled_chi2_crystal)=
### χ(2) crystal

*modelled element*

```{image} ../_generated/gallery/modelled_chi2_crystal.svg
:alt: χ(2) crystal, modelled by bsv_source.gain_dependent_modes: gvm = 3; pump_width = 1; n_z = 30.
```

χ(2) crystal, modelled by bsv\_source.gain\_dependent\_modes: gvm = 3; pump\_width = 1; n\_z = 30.

```python
crystal = viz.modelled("χ(2) crystal", by="ultrafastq.bsv_source.gain_dependent_modes", glyph="thick_crystal",
                       takes=("driver",), gives=("quantum",), gvm=3.0, pump_width=1.0, n_z=30)
viz.draw(crystal)
```

- **Modelled by:** `ultrafastq.bsv_source.gain_dependent_modes` (named on the card; the drawing calls nothing)
- **In a setup:** takes driver; gives quantum
- **Glyph:** `thick_crystal`
- **As written in:** notebook 1.3
- **Drawn in:** [1.3](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/03_gain_dependent_modes_and_time_ordering.ipynb)

(gallery-modelled_click_detectors)=
### 8 click detectors

*modelled element*

```{image} ../_generated/gallery/modelled_click_detectors.svg
:alt: 8 click detectors, modelled by hhg_click_statistics.click_histogram: n_detectors = 8; efficiency = 1.
```

8 click detectors, modelled by hhg\_click\_statistics.click\_histogram: n\_detectors = 8; efficiency = 1.

```python
clicks = viz.modelled("8 click detectors", by="ultrafastq.hhg_click_statistics.click_histogram", glyph="spad_array",
                      takes=("quantum",), gives=("signal",), n_detectors=8, efficiency=1.0)
viz.draw(clicks)
```

- **Modelled by:** `ultrafastq.hhg_click_statistics.click_histogram` (named on the card; the drawing calls nothing)
- **In a setup:** takes quantum; gives signal
- **Glyph:** `spad_array`
- **As written in:** notebook 2.10
- **Drawn in:** [2.10](../_generated/notebooks/tutorials/02_quantum_hhg/10_click_statistics.ipynb)

(gallery-modelled_eo_crystal)=
### EO crystal

*modelled element*

```{image} ../_generated/gallery/modelled_eo_crystal.svg
:alt: EO crystal, modelled by atto_interferometry.eos_sampling_variance: length = 7 µm; waist = 3 µm.
```

EO crystal, modelled by atto\_interferometry.eos\_sampling\_variance: length = 7 µm; waist = 3 µm.

```python
eo = viz.modelled("EO crystal", by="ultrafastq.atto_interferometry.eos_sampling_variance", glyph="eo_crystal",
                  takes=("driver", "quantum"), gives=("driver",), length="7 µm", waist="3 µm")
viz.draw(eo)
```

- **Modelled by:** `ultrafastq.atto_interferometry.eos_sampling_variance` (named on the card; the drawing calls nothing)
- **In a setup:** takes driver, quantum; gives driver
- **Glyph:** `eo_crystal`
- **As written in:** notebook 3.7
- **Drawn in:** [3.7](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/07_electro_optic_sampling.ipynb)

(gallery-modelled_seeded_fel)=
### seeded FEL

*modelled element*

```{image} ../_generated/gallery/modelled_seeded_fel.svg
:alt: seeded FEL, modelled by atto_interferometry.dressed_ion_entanglement.fermi_entanglement: intensity = 1.25e13 W/cm²; duration = 50 fs.
```

seeded FEL, modelled by atto\_interferometry.dressed\_ion\_entanglement.fermi\_entanglement: intensity = 1.25e13 W/cm²; duration = 50 fs.

```python
fel = viz.modelled("seeded FEL", by="ultrafastq.atto_interferometry.dressed_ion_entanglement.fermi_entanglement",
                   glyph="fel_undulator", gives=("harmonic",), intensity="1.25e13 W/cm²", duration="50 fs")
viz.draw(fel)
```

- **Modelled by:** `ultrafastq.atto_interferometry.dressed_ion_entanglement.fermi_entanglement` (named on the card; the drawing calls nothing)
- **In a setup:** takes nothing; gives harmonic
- **Glyph:** `fel_undulator`
- **As written in:** notebook 3.12
- **Drawn in:** [3.12](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/12_photoelectron_ion_entanglement.ipynb)

(gallery-modelled_rice_mele_chain)=
### Rice-Mele chain

*modelled element*

```{image} ../_generated/gallery/modelled_rice_mele_chain.svg
:alt: Rice-Mele chain, modelled by solids.sbe_velocity_gauge: n_k = 96; gap = 1.96-4.65 eV.
```

Rice-Mele chain, modelled by solids.sbe\_velocity\_gauge: n\_k = 96; gap = 1.96-4.65 eV.

```python
chain = viz.modelled("Rice-Mele chain", by="ultrafastq.solids.sbe_velocity_gauge", glyph="lattice_chain",
                     takes=("driver",), gives=("same", "harmonic"), n_k=96, gap="1.96-4.65 eV")
viz.draw(chain)
```

- **Modelled by:** `ultrafastq.solids.sbe_velocity_gauge` (named on the card; the drawing calls nothing)
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `lattice_chain`
- **As written in:** notebook 4.2
- **Drawn in:** [4.2](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/02_sbe_two_gauges.ipynb)

(gallery-modelled_argon_jet)=
### argon jet

*modelled element*

```{image} ../_generated/gallery/modelled_argon_jet.svg
:alt: argon jet, modelled by propagation.harmonic_rz.macroscopic_hhg: length = 0.5 mm; pressure = 50 mbar; position = −z_R to +z_R.
```

argon jet, modelled by propagation.harmonic\_rz.macroscopic\_hhg: length = 0.5 mm; pressure = 50 mbar; position = −z\_R to +z\_R.

```python
jet = viz.modelled("argon jet", by="ultrafastq.propagation.harmonic_rz.macroscopic_hhg", glyph="gas_jet",
                   takes=("driver",), gives=("same", "harmonic"), length="0.5 mm", pressure="50 mbar",
                   position="−z_R to +z_R")
viz.draw(jet)
```

- **Modelled by:** `ultrafastq.propagation.harmonic_rz.macroscopic_hhg` (named on the card; the drawing calls nothing)
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `gas_jet`
- **As written in:** notebook 5.2
- **Drawn in:** [5.2](../_generated/notebooks/tutorials/05_propagation_and_decoherence/02_harmonic_buildup.ipynb)

(gallery-modelled_noiseless_amplifier)=
### heralded noiseless amplifier

*modelled element*

```{image} ../_generated/gallery/modelled_noiseless_amplifier.svg
:alt: heralded noiseless amplifier, modelled by channels.recovery: gain = 1 to 3.3; operation = g^n̂, on success only; success = g^(−2N) at the photon cutoff N.
```

heralded noiseless amplifier, modelled by channels.recovery: gain = 1 to 3.3; operation = g^n̂, on success only; success = g^(−2N) at the photon cutoff N.

```python
amplifier = viz.modelled("heralded noiseless amplifier", by="ultrafastq.channels.recovery", glyph="su11_amplifier",
                         takes=("quantum",), gives=("same",), gain="1 to 3.3", operation="g^n̂, on success only",
                         success="g^(−2N) at the photon cutoff N")
viz.draw(amplifier)
```

- **Modelled by:** `ultrafastq.channels.recovery` (named on the card; the drawing calls nothing)
- **In a setup:** takes quantum; gives same
- **Glyph:** `su11_amplifier`
- **As written in:** notebook 5.9
- **Drawn in:** [5.9](../_generated/notebooks/tutorials/05_propagation_and_decoherence/09_leaky_cavities_nla.ipynb)

(gallery-modelled_near_field)=
### near field

*modelled element*

```{image} ../_generated/gallery/modelled_near_field.svg
:alt: near field, modelled by dynamics.pinem_amplitudes: g = 2; n_max = 30.
```

near field, modelled by dynamics.pinem\_amplitudes: g = 2; n\_max = 30.

```python
near = viz.modelled("near field", by="ultrafastq.dynamics.pinem_amplitudes", glyph="near_field_structure",
                    takes=("electron", "driver"), gives=("electron",), g=2.0, n_max=30)
viz.draw(near)
```

- **Modelled by:** `ultrafastq.dynamics.pinem_amplitudes` (named on the card; the drawing calls nothing)
- **In a setup:** takes electron, driver; gives electron
- **Glyph:** `near_field_structure`
- **As written in:** notebook 8.1
- **Drawn in:** [8.1](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/01_pinem_photon_exchange.ipynb), [8.3](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/03_electron_wigner_attosecond_trains.ipynb), [8.4](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/04_electron_state_tomography.ipynb)

(gallery-modelled_nuclear_cavity_eit)=
### thin-film cavity, two ensembles

*modelled element*

```{image} ../_generated/gallery/modelled_nuclear_cavity_eit.svg
:alt: thin-film cavity, two ensembles, modelled by xray_qo.nuclear_eit_spectrum: n_nuclei = 1e+04; g = 0.3; kappa = 500; control_coupling = 0.5 to 6.
```

thin-film cavity, two ensembles, modelled by xray\_qo.nuclear\_eit\_spectrum: n\_nuclei = 1e+04; g = 0.3; kappa = 500; control\_coupling = 0.5 to 6.

```python
film = viz.modelled("thin-film cavity, two ensembles", by="ultrafastq.xray_qo.nuclear_eit_spectrum",
                    glyph="nuclear_film", takes=("harmonic",), gives=("harmonic",), n_nuclei=1e4, g=0.3,
                    kappa=500.0, control_coupling="0.5 to 6")
viz.draw(film)
```

- **Modelled by:** `ultrafastq.xray_qo.nuclear_eit_spectrum` (named on the card; the drawing calls nothing)
- **In a setup:** takes harmonic; gives harmonic
- **Glyph:** `nuclear_film`
- **As written in:** notebook 8.13
- **Drawn in:** [8.13](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/13_nuclear_quantum_control.ipynb)

(gallery-modelled_chiral_gas)=
### one enantiomer

*modelled element*

```{image} ../_generated/gallery/modelled_chiral_gas.svg
:alt: one enantiomer, modelled by structured_light.chiral_hhg_symmetry.forbidden_amplitude: enantiomeric_excess = 1.
```

one enantiomer, modelled by structured\_light.chiral\_hhg\_symmetry.forbidden\_amplitude: enantiomeric\_excess = 1.

```python
gas = viz.modelled("one enantiomer", by="ultrafastq.structured_light.chiral_hhg_symmetry.forbidden_amplitude",
                   glyph="chiral_medium", takes=("driver", "field2"), gives=("harmonic",), enantiomeric_excess=1.0)
viz.draw(gas)
```

- **Modelled by:** `ultrafastq.structured_light.chiral_hhg_symmetry.forbidden_amplitude` (named on the card; the drawing calls nothing)
- **In a setup:** takes driver, field2; gives harmonic
- **Glyph:** `chiral_medium`
- **As written in:** notebook 9.4
- **Drawn in:** [9.4](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/04_chiral_media.ipynb)

(gallery-modelled_tsurff_sphere)=
### tSURFF sphere, R = 32 a.u.

*modelled element*

```{image} ../_generated/gallery/modelled_tsurff_sphere.svg
:alt: tSURFF sphere, R = 32 a.u., modelled by tdse3d.tsurff_spectrum: post_time = 150 a.u.; n_theta = 16.
```

tSURFF sphere, R = 32 a.u., modelled by tdse3d.tsurff\_spectrum: post\_time = 150 a.u.; n\_theta = 16.

```python
sphere = viz.modelled("tSURFF sphere, R = 32 a.u.", by="ultrafastq.tdse3d.tsurff_spectrum", glyph="vmi",
                      takes=("electron",), gives=("signal",), post_time="150 a.u.", n_theta=16)
viz.draw(sphere)
```

- **Modelled by:** `ultrafastq.tdse3d.tsurff_spectrum` (named on the card; the drawing calls nothing)
- **In a setup:** takes electron; gives signal
- **Glyph:** `vmi`
- **As written in:** notebook 10.3
- **Drawn in:** [10.3](../_generated/notebooks/tutorials/10_atoms_and_molecules/03_photoelectrons_in_3d.ipynb)
