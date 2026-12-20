# Sources and states

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The cards of the sources and interactions, of the states (a state is drawn as the source of a setup's quantum light where it has no card of its own) and of the sources the visual layer draws from a function's arguments (`viz.sources`).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Sources and interactions

(gallery-card_qpineminteraction)=
### QPinemInteraction

*sources*

```{image} ../_generated/gallery/card_QPinemInteraction.svg
:alt: The QPinemInteraction card: g = 0.9 ∠ 0 rad; n_electron = 20; n_photon = 40. Inset: P(k), the mode in its vacuum against sideband k (photons emitted: −k).
```

The QPinemInteraction card: g = 0.9 ∠ 0 rad; n\_electron = 20; n\_photon = 40. Inset: P(k), the mode in its vacuum against sideband k (photons emitted: −k).

```python
from ultrafastq.dynamics import QPinemInteraction

viz.draw(QPinemInteraction(g=0.9))
```

- **Class:** `ultrafastq.dynamics.engines.QPinemInteraction`
- **In a setup:** takes electron, driver; gives electron, quantum
- **Glyph:** `near_field_structure`
- **Drawn in:** [8.5](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/05_qpinem_photon_statistics.ipynb)

(gallery-card_freeelectroncatgenerator)=
### FreeElectronCatGenerator

*sources*

```{image} ../_generated/gallery/card_FreeElectronCatGenerator.svg
:alt: The FreeElectronCatGenerator card: g = 1 ∠ 0 rad; n_electron = 16; n_photon = 50. Inset: P(k), the mode in its vacuum against sideband k (photons emitted: −k).
```

The FreeElectronCatGenerator card: g = 1 ∠ 0 rad; n\_electron = 16; n\_photon = 50. Inset: P(k), the mode in its vacuum against sideband k (photons emitted: −k).

```python
from ultrafastq.dynamics import FreeElectronCatGenerator

viz.draw(FreeElectronCatGenerator(g=1.0))
```

- **Class:** `ultrafastq.dynamics.advanced.FreeElectronCatGenerator`
- **In a setup:** takes electron; gives electron, quantum; two outputs
- **Glyphs:** `near_field_structure`, `cavity`
- **Drawn in:** [8.7](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/07_electron_heralded_cats.ipynb)

(gallery-card_nuclearcavity)=
### NuclearCavity

*sources*

```{image} ../_generated/gallery/card_NuclearCavity.svg
:alt: The NuclearCavity card: n_nuclei = 1; g = 0.5; kappa = 50; delta_c = 0; gamma = 1; collective Lamb shift = 0; superradiant rate = 0.02; total linewidth = 1.02; κ/(g√N) = 100. Inset: line shape (peak 1) against detuning (units of γ).
```

The NuclearCavity card: n\_nuclei = 1; g = 0.5; kappa = 50; delta\_c = 0; gamma = 1; collective Lamb shift = 0; superradiant rate = 0.02; total linewidth = 1.02; κ/(g√N) = 100. Inset: line shape (peak 1) against detuning (units of γ).

```python
from ultrafastq.xray_qo import NuclearCavity

viz.draw(NuclearCavity())
```

- **Class:** `ultrafastq.xray_qo.nuclear.NuclearCavity`
- **In a setup:** takes harmonic; gives harmonic
- **Glyph:** `nuclear_film`
- **Drawn in:** [8.12](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/12_nuclear_cavity_qed.ipynb)

(gallery-card_chaoticsource)=
### ChaoticSource

*sources*

```{image} ../_generated/gallery/card_ChaoticSource.svg
:alt: The ChaoticSource card: n_modes = 4; mean_photons = 10; g⁽²⁾ = 1.25. Inset: P(n) against photon number n.
```

The ChaoticSource card: n\_modes = 4; mean\_photons = 10; g⁽²⁾ = 1.25. Inset: P(n) against photon number n.

```python
from ultrafastq.xray_qo import ChaoticSource

viz.draw(ChaoticSource(n_modes=4, mean_photons=10.0))
```

- **Class:** `ultrafastq.xray_qo.chaotic.ChaoticSource`
- **In a setup:** takes nothing; gives harmonic
- **Glyph:** `fel_undulator`
- **Drawn in:** no tutorial notebook

(gallery-card_fieldobject)=
### FieldObject

*sources*

```{image} ../_generated/gallery/card_FieldObject.svg
:alt: The FieldObject card: label = BSV, 2 modes; λ = 799.4 nm; cep = 0; modes = 2; time points = 1024; patterns = mode envelopes. Inset: mode envelope against t (a.u.).
```

The FieldObject card: label = BSV, 2 modes; λ = 799.4 nm; cep = 0; modes = 2; time points = 1024; patterns = mode envelopes. Inset: mode envelope against t (a.u.).

```python
from ultrafastq.drivers import BSVDriver
from ultrafastq.fields import from_driver

viz.draw(from_driver(BSVDriver(n_modes=2), 0.05, 0.057, n_t=1024))
```

- **Class:** `ultrafastq.fields.core.FieldObject`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `wave_packet`
- **Drawn in:** [0.7](../_generated/notebooks/tutorials/00_fundamentals/07_field_object.ipynb)

(gallery-card_kernelsource)=
### KernelSource

*sources*

```{image} ../_generated/gallery/card_KernelSource.svg
:alt: The KernelSource card: name = two_level; coupling = 0.0025; |d_mean| max = 0.988; order = 3; mode = 0. Inset: an image of |KernelSource.kernel|, t (a.u.) against t′ (a.u.).
```

The KernelSource card: name = two\_level; coupling = 0.0025; \|d\_mean\| max = 0.988; order = 3; mode = 0. Inset: an image of \|KernelSource.kernel\|, t (a.u.) against t′ (a.u.).

```python
from ultrafastq.sources import two_level_source

viz.draw(two_level_source())
```

- **Class:** `ultrafastq.sources.KernelSource`
- **In a setup:** takes nothing; gives harmonic
- **Glyphs:** `atom`, `harmonic_comb`
- **Drawn in:** [2.8](../_generated/notebooks/tutorials/02_quantum_hhg/08_gaussian_comb.ipynb), [2.9](../_generated/notebooks/tutorials/02_quantum_hhg/09_sources_and_cumulants.ipynb), [5.3](../_generated/notebooks/tutorials/05_propagation_and_decoherence/03_covariance_propagator.ipynb)

(gallery-card_pairsource)=
### PairSource

*sources*

```{image} ../_generated/gallery/card_PairSource.svg
:alt: The PairSource card: λ = 45.56 nm; orders = (1, 2, 3); coupling = 0.0025; shapes = d_mean (721,), kernel (721, 721), t (721,); pairs per shot = 3.03e-09 (q ≠ q′), 5.41e-07 (degenerate, q = q′). Inset: an image of |PairSource.pair_amplitude()|, order q against order q′.
```

The PairSource card: λ = 45.56 nm; orders = (1, 2, 3); coupling = 0.0025; shapes = d\_mean (721,), kernel (721, 721), t (721,); pairs per shot = 3.03e-09 (q ≠ q′), 5.41e-07 (degenerate, q = q′). Inset: an image of \|PairSource.pair\_amplitude()\|, order q against order q′.

```python
from ultrafastq.qhhg import PairSource
from ultrafastq.sources import two_level_source

ks = two_level_source()
viz.draw(PairSource(ks.d_mean, ks.kernel, ks.t, 1.0, [1, 2, 3], ks.coupling))
```

- **Class:** `ultrafastq.qhhg.pair_generation.PairSource`
- **In a setup:** takes nothing; gives quantum; two outputs
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_sfpgsource)=
### SFPGSource

*sources*

```{image} ../_generated/gallery/card_SFPGSource.svg
:alt: The SFPGSource card: omega0 = 1; gap = 8; amplitude = 4; cycles = 6; steps_per_cycle = 240; envelope = ramped; ramp_cycles = 2; window = True; second_harmonic = 0; second_harmonic_phase = 0; d_mean = from the model. Inset: field (a.u.) against t (a.u.).
```

The SFPGSource card: omega0 = 1; gap = 8; amplitude = 4; cycles = 6; steps\_per\_cycle = 240; envelope = ramped; ramp\_cycles = 2; window = True; second\_harmonic = 0; second\_harmonic\_phase = 0; d\_mean = from the model. Inset: field (a.u.) against t (a.u.).

```python
from ultrafastq.qhhg import SFPGSource

viz.draw(SFPGSource())
```

- **Class:** `ultrafastq.qhhg.strong_field_pairs.SFPGSource`
- **In a setup:** takes nothing; gives quantum; two outputs
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_twolevelemittersource)=
### TwoLevelEmitterSource

*sources*

```{image} ../_generated/gallery/card_TwoLevelEmitterSource.svg
:alt: The TwoLevelEmitterSource card: g = 0.0025; omega_c = 1; delta = 1.2; rabi = 0.5; n_cycles = 6; pts_per_cycle = 120; n_fock = 24; engine = hybrid.TwoLevelEmitterSource; regime = n_fock ∈ [4, 64]; n_emitted ∈ [0, 0.1].
```

The TwoLevelEmitterSource card: g = 0.0025; omega\_c = 1; delta = 1.2; rabi = 0.5; n\_cycles = 6; pts\_per\_cycle = 120; n\_fock = 24; engine = hybrid.TwoLevelEmitterSource; regime = n\_fock ∈ \[4, 64\]; n\_emitted ∈ \[0, 0.1\].

```python
from ultrafastq.hybrid import TwoLevelEmitterSource

viz.draw(TwoLevelEmitterSource())
```

- **Class:** `ultrafastq.hybrid.sources.TwoLevelEmitterSource`
- **In a setup:** takes nothing; gives quantum
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_jaynescummingssource)=
### JaynesCummingsSource

*sources*

```{image} ../_generated/gallery/card_JaynesCummingsSource.svg
:alt: The JaynesCummingsSource card: g = 0.3; detuning = 0; n_fock = 4. Inset: excited population against g t / π.
```

The JaynesCummingsSource card: g = 0.3; detuning = 0; n\_fock = 4. Inset: excited population against g t / π.

```python
from ultrafastq.hybrid import JaynesCummingsSource

viz.draw(JaynesCummingsSource())
```

- **Class:** `ultrafastq.hybrid.sources.JaynesCummingsSource`
- **In a setup:** takes nothing; gives quantum
- **Glyph:** `atom`
- **Drawn in:** [0.11](../_generated/notebooks/tutorials/00_fundamentals/11_ensembles_hybrid.ipynb)

(gallery-card_pinemsource)=
### PINEMSource

*sources*

```{image} ../_generated/gallery/card_PINEMSource.svg
:alt: The PINEMSource card: g_quantum = 0.1 ∠ 0 rad; n_sidebands = 10; n_fock = 160; field_alpha = 10; engine = hybrid.PINEMSource. Inset: probability against sideband k.
```

The PINEMSource card: g\_quantum = 0.1 ∠ 0 rad; n\_sidebands = 10; n\_fock = 160; field\_alpha = 10; engine = hybrid.PINEMSource. Inset: probability against sideband k.

```python
from ultrafastq.hybrid import PINEMSource

viz.draw(PINEMSource(field_alpha=10.0, n_fock=160))
```

- **Class:** `ultrafastq.hybrid.sources.PINEMSource`
- **In a setup:** takes electron; gives electron, quantum
- **Glyph:** `near_field_structure`
- **Drawn in:** [8.6](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/06_electron_heralded_photons.ipynb)

(gallery-card_ionizationbackactionsource)=
### IonizationBackActionSource

*sources*

```{image} ../_generated/gallery/card_IonizationBackActionSource.svg
:alt: The IonizationBackActionSource card: g_ion = 0.05; kappa = 0.3; alpha = 0; n_fock = 30; t_end = 1; n_steps = 200; engine = hybrid.IonizationBackActionSource.
```

The IonizationBackActionSource card: g\_ion = 0.05; kappa = 0.3; alpha = 0; n\_fock = 30; t\_end = 1; n\_steps = 200; engine = hybrid.IonizationBackActionSource.

```python
from ultrafastq.hybrid import IonizationBackActionSource

viz.draw(IonizationBackActionSource())
```

- **Class:** `ultrafastq.hybrid.sources.IonizationBackActionSource`
- **In a setup:** takes driver; gives driver
- **Glyph:** `laser_pulse+atom`
- **Drawn in:** no tutorial notebook

(gallery-card_fourwavemixingsource)=
### FourWaveMixingSource

*sources*

```{image} ../_generated/gallery/card_FourWaveMixingSource.svg
:alt: The FourWaveMixingSource card: rabi = 1; detuning = 1; optical_depth = 10; λ = 799.4 nm; gain r = 0.9624; difference squeezing at 90 % detection (dB) = -10.
```

The FourWaveMixingSource card: rabi = 1; detuning = 1; optical\_depth = 10; λ = 799.4 nm; gain r = 0.9624; difference squeezing at 90 % detection (dB) = -10.

```python
from ultrafastq.atom_optics import FourWaveMixingSource

viz.draw(FourWaveMixingSource())
```

- **Class:** `ultrafastq.atom_optics.FourWaveMixingSource`
- **In a setup:** takes driver; gives quantum; two outputs
- **Glyph:** `gas_cell`
- **Drawn in:** [1.11](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/11_twin_beams_and_matter_waves.ipynb)

(gallery-card_matterwavetwinbeams)=
### MatterWaveTwinBeams

*sources*

```{image} ../_generated/gallery/card_MatterWaveTwinBeams.svg
:alt: The MatterWaveTwinBeams card: collision_coupling = 0.1; density = 1; time = 1; momentum = 0.5; gain r = 0.1.
```

The MatterWaveTwinBeams card: collision\_coupling = 0.1; density = 1; time = 1; momentum = 0.5; gain r = 0.1.

```python
from ultrafastq.atom_optics import MatterWaveTwinBeams

viz.draw(MatterWaveTwinBeams())
```

- **Class:** `ultrafastq.atom_optics.MatterWaveTwinBeams`
- **In a setup:** takes nothing; gives quantum; two outputs
- **Glyph:** `atom`
- **Drawn in:** [1.11](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/11_twin_beams_and_matter_waves.ipynb)

(gallery-card_collectivesource)=
### CollectiveSource

*sources*

```{image} ../_generated/gallery/card_CollectiveSource.svg
:alt: The CollectiveSource card: n_emitters = 8; correlation = 0.3; engine = sources.two_level:collective(N=8,c=0.3). Nested: CollectiveSource.single: KernelSource.
```

The CollectiveSource card: n\_emitters = 8; correlation = 0.3; engine = sources.two\_level:collective(N=8,c=0.3). Nested: CollectiveSource.single: KernelSource.

```python
from ultrafastq.sources import CollectiveSource, two_level_source

viz.draw(CollectiveSource(two_level_source(), 8, 0.3))
```

- **Class:** `ultrafastq.sources.collective.CollectiveSource`
- **In a setup:** takes nothing; gives quantum
- **Glyph:** `emitter_ensemble`
- **Drawn in:** no tutorial notebook

## States

(gallery-card_gaussianstate)=
### GaussianState

*states*

```{image} ../_generated/gallery/card_GaussianState.svg
:alt: The GaussianState card: mean (⟨x⟩, ⟨p⟩) = (0, 0); ⟨n⟩ = 0.2715; purity = 1; λ₋, λ₊ = 0.1839, 1.359; squeezing = 4.34 dB; antisqueezing = 4.34 dB. Inset: p against x.
```

The GaussianState card: mean (⟨x⟩, ⟨p⟩) = (0, 0); ⟨n⟩ = 0.2715; purity = 1; λ₋, λ₊ = 0.1839, 1.359; squeezing = 4.34 dB; antisqueezing = 4.34 dB. Inset: p against x.

```python
from ultrafastq.states import GaussianState

viz.draw(GaussianState.squeezed_vacuum(0.5))
```

- **Class:** `ultrafastq.states.core.GaussianState`
- **In a setup:** the source of a beam path: a state given to `viz.setup` (or `viz.sources.state`) starts one; takes nothing; gives quantum (two outputs for a two-mode state)
- **Glyph:** `phase_space_ellipse`
- **Drawn in:** [2.10](../_generated/notebooks/tutorials/02_quantum_hhg/10_click_statistics.ipynb)

(gallery-card_moments)=
### Moments

*sources*

```{image} ../_generated/gallery/card_Moments.svg
:alt: The state (its moments) as a source of quantum light: n̄ = 0.2715; squeezing = 4.34 dB (best supermode); purity = 1 (of the Gaussian state of these moments); modes = 1.
```

The state (its moments) as a source of quantum light: n̄ = 0.2715; squeezing = 4.34 dB (best supermode); purity = 1 (of the Gaussian state of these moments); modes = 1.

```python
from ultrafastq.states import GaussianState

viz.draw(GaussianState.squeezed_vacuum(0.5).moments())
```

- **Class:** `ultrafastq.states.protocol.Moments`
- **In a setup:** the source of a beam path: a state given to `viz.setup` (or `viz.sources.state`) starts one; takes nothing; gives quantum (two outputs for a two-mode state)
- **Glyph:** `phase_space_ellipse`
- **Drawn in:** no tutorial notebook

(gallery-card_harmonicmixture)=
### HarmonicMixture

*sources*

```{image} ../_generated/gallery/card_HarmonicMixture.svg
:alt: The mixture of Gaussians as a source of quantum light: n̄ = 0.105; squeezing = none (the smallest variance 0.492 dB above the vacuum's (mode 1)); modes = 1.
```

The mixture of Gaussians as a source of quantum light: n̄ = 0.105; squeezing = none (the smallest variance 0.492 dB above the vacuum's (mode 1)); modes = 1.

```python
from ultrafastq.theory.harmonic_state import HarmonicMixture

viz.draw(HarmonicMixture((9,), np.array([0.5, 0.5]), np.array([[0.4, 0.0], [-0.4, 0.0]]),
                         np.array([0.5 * np.eye(2), np.diag([0.3, 0.8])])))
```

- **Class:** `ultrafastq.theory.harmonic_state.HarmonicMixture`
- **In a setup:** the source of a beam path: a state given to `viz.setup` (or `viz.sources.state`) starts one; takes nothing; gives quantum (two outputs for a two-mode state)
- **Glyph:** `phase_space_ellipse`
- **Drawn in:** no tutorial notebook

(gallery-card_coherentsuperposition)=
### CoherentSuperposition

*sources*

```{image} ../_generated/gallery/card_CoherentSuperposition.svg
:alt: The coherent superposition as a source of quantum light: n̄ = 0.7616; squeezing = 2.81 dB (its best quadrature); Wigner negativity = 0.208 (∫|W| − 1); modes = 1. Inset: an image of CoherentSuperposition.wigner(x, p), p against x.
```

The coherent superposition as a source of quantum light: n̄ = 0.7616; squeezing = 2.81 dB (its best quadrature); Wigner negativity = 0.208 (∫\|W\| − 1); modes = 1. Inset: an image of CoherentSuperposition.wigner(x, p), p against x.

```python
from ultrafastq.qed import CoherentSuperposition

viz.draw(CoherentSuperposition([1.0, -1.0], [1.0, 1.0]))
```

- **Class:** `ultrafastq.qed.conditioning.CoherentSuperposition`
- **In a setup:** the source of a beam path: a state given to `viz.setup` (or `viz.sources.state`) starts one; takes nothing; gives quantum (two outputs for a two-mode state)
- **Glyph:** `phase_space_ellipse`
- **Drawn in:** no tutorial notebook

## The visual layer's sources

(gallery-source_pdc)=
### viz.sources.pdc

*source*

```{image} ../_generated/gallery/source_pdc.svg
:alt: The PDC pairs source drawn from schmidt_spectrum: gain = 1.2; pump_sigma = 1; phasematch_sigma = 0.25; n_modes = 40; Schmidt K (40 modes) = 2.125; m_eff = 1.822.
```

The PDC pairs source drawn from schmidt\_spectrum: gain = 1.2; pump\_sigma = 1; phasematch\_sigma = 0.25; n\_modes = 40; Schmidt K (40 modes) = 2.125; m\_eff = 1.822.

```python
viz.draw(viz.sources.pdc(gain=1.2))
```

- **Computed by:** `bsv_source.schmidt_spectrum`, with the arguments given and the function's defaults
- **Glyph:** `bsv_source`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [1.1](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/01_squeezed_vacuum_statistics.ipynb), [1.2](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/02_schmidt_modes_and_gain_narrowing.ipynb), [1.4](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/04_g2_conventions.ipynb), [1.11](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/11_twin_beams_and_matter_waves.ipynb), [1.12](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/12_source_engineering.ipynb), [1.13](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/13_inverse_design.ipynb), [5.9](../_generated/notebooks/tutorials/05_propagation_and_decoherence/09_leaky_cavities_nla.ipynb)

(gallery-source_xray_pairs)=
### viz.sources.xray_pairs

*source*

```{image} ../_generated/gallery/source_xray_pairs.svg
:alt: The X-ray pairs source drawn from xray_pair_source: gain = 0.1; phase_mismatch = 0; length = 1; efficiency = 1; effective gain = 0.1; pairs per shot = 0.01; herald probability = 0.00993; heralded ⟨n⟩ = 1.01; heralded Fano factor = 0.01; sub-Poissonian = True; W(0) of the heralded state = -0.312.
```

The X-ray pairs source drawn from xray\_pair\_source: gain = 0.1; phase\_mismatch = 0; length = 1; efficiency = 1; effective gain = 0.1; pairs per shot = 0.01; herald probability = 0.00993; heralded ⟨n⟩ = 1.01; heralded Fano factor = 0.01; sub-Poissonian = True; W(0) of the heralded state = -0.312.

```python
viz.draw(viz.sources.xray_pairs(gain=0.1))
```

- **Computed by:** `xray_qo.xray_pair_source`, with the arguments given and the function's defaults
- **Glyph:** `xray_pair_crystal`
- **Drawn in:** [8.10](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/10_xray_parametric_down_conversion.ipynb)

(gallery-source_fel)=
### viz.sources.fel

*source*

```{image} ../_generated/gallery/source_fel.svg
:alt: The FEL source drawn from fel_photon_statistics: mode = sase; mean_photons = 50; n_longitudinal_modes = 4; n_max = 400; g⁽²⁾ = 1.25; g⁽²⁾ in theory = 1.25.
```

The FEL source drawn from fel\_photon\_statistics: mode = sase; mean\_photons = 50; n\_longitudinal\_modes = 4; n\_max = 400; g⁽²⁾ = 1.25; g⁽²⁾ in theory = 1.25.

```python
viz.draw(viz.sources.fel("sase", mean_photons=50, n_longitudinal_modes=4))
```

- **Computed by:** `xray_qo.fel_photon_statistics`, with the arguments given and the function's defaults
- **Glyph:** `fel_undulator`
- **Drawn in:** [8.9](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/09_fel_photon_statistics.ipynb)

(gallery-source_state)=
### viz.sources.state

*source*

```{image} ../_generated/gallery/source_state.svg
:alt: The Gaussian state as a source of quantum light: n̄ = 0.7887; squeezing = 6.95 dB; purity = 1; modes = 1. Inset: an image of GaussianState.wigner(x, p), p against x.
```

The Gaussian state as a source of quantum light: n̄ = 0.7887; squeezing = 6.95 dB; purity = 1; modes = 1. Inset: an image of GaussianState.wigner(x, p), p against x.

```python
from ultrafastq.states import GaussianState

viz.draw(viz.sources.state(GaussianState.squeezed_vacuum(0.8)))
```

- **Draws:** a state of the kinds of `viz.sources.STATE_KINDS`, a covariance matrix or a photon-number law, as the source of a setup's quantum light
- **Glyph:** `phase_space_ellipse`
- **Drawn in:** [0.4](../_generated/notebooks/tutorials/00_fundamentals/04_modes.ipynb), [0.5](../_generated/notebooks/tutorials/00_fundamentals/05_channels.ipynb), [0.6](../_generated/notebooks/tutorials/00_fundamentals/06_measurements_observables.ipynb), [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [3.4](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/04_xuv_homodyne.ipynb), [3.7](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/07_electro_optic_sampling.ipynb), [3.8](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/08_quantum_timing.ipynb), [3.9](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/09_quantum_streaking.ipynb), [5.12](../_generated/notebooks/tutorials/05_propagation_and_decoherence/12_design_squeezing_survival.ipynb), [7.4](../_generated/notebooks/tutorials/07_detection_inference_evidence/04_heralding_and_conditional_states.ipynb), [7.6](../_generated/notebooks/tutorials/07_detection_inference_evidence/06_homodyne_tomography.ipynb), [7.8](../_generated/notebooks/tutorials/07_detection_inference_evidence/08_bayesian_inference.ipynb), [7.12](../_generated/notebooks/tutorials/07_detection_inference_evidence/12_metrology_and_sensing.ipynb), [8.5](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/05_qpinem_photon_statistics.ipynb), [9.10](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/10_squeezed_forbidden_geometry.ipynb), [9.12](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/12_noise_and_inversion_symmetry.ipynb)
