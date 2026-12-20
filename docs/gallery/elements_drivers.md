# Drivers and pulses

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The cards of the drivers of the library and of the layer-0 pulses: every value is read from the object or computed by the named library call, and marked with its provenance.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Drivers and pulses of the library

(gallery-card_coherentdriver)=
### CoherentDriver

*drivers*

```{image} ../_generated/gallery/card_CoherentDriver.svg
:alt: The CoherentDriver card: name = coherent; g⁽²⁾ = 1.000. Inset: P(I / ⟨I⟩) against I / ⟨I⟩.
```

The CoherentDriver card: name = coherent; g⁽²⁾ = 1.000. Inset: P(I / ⟨I⟩) against I / ⟨I⟩.

```python
from ultrafastq.drivers import CoherentDriver

viz.draw(CoherentDriver())
```

- **Class:** `ultrafastq.drivers.sources.CoherentDriver`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse`
- **Drawn in:** [0.1](../_generated/notebooks/tutorials/00_fundamentals/01_getting_started.ipynb), [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [0.14](../_generated/notebooks/tutorials/00_fundamentals/14_plugins.ipynb), [1.1](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/01_squeezed_vacuum_statistics.ipynb), [1.3](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/03_gain_dependent_modes_and_time_ordering.ipynb), [2.3](../_generated/notebooks/tutorials/02_quantum_hhg/03_displacement_and_conditioning.ipynb), [3.2](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/02_quantized_rabbitt.ipynb), [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [3.5](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/05_two_colour_interferometers.ipynb), [4.2](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/02_sbe_two_gauges.ipynb), [4.4](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/04_published_materials.ipynb), [4.8](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/08_topological_chains.ipynb), [5.1](../_generated/notebooks/tutorials/05_propagation_and_decoherence/01_phase_matching.ipynb), [5.2](../_generated/notebooks/tutorials/05_propagation_and_decoherence/02_harmonic_buildup.ipynb), [5.4](../_generated/notebooks/tutorials/05_propagation_and_decoherence/04_uppe_thick_crystals.ipynb), [5.9](../_generated/notebooks/tutorials/05_propagation_and_decoherence/09_leaky_cavities_nla.ipynb), [6.2](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/02_sfa_harmonics_and_depletion.ipynb), [6.3](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/03_quantum_orbits_and_caustics.ipynb), [6.6](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/06_tdse1d_atom.ipynb), [6.11](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/11_electron_light_entanglement.ipynb), [7.6](../_generated/notebooks/tutorials/07_detection_inference_evidence/06_homodyne_tomography.ipynb), [8.1](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/01_pinem_photon_exchange.ipynb), [10.2](../_generated/notebooks/tutorials/10_atoms_and_molecules/02_hhg_in_3d.ipynb), [10.4](../_generated/notebooks/tutorials/10_atoms_and_molecules/04_noble_gases_sae.ipynb)

(gallery-card_bsvdriver)=
### BSVDriver

*drivers*

```{image} ../_generated/gallery/card_BSVDriver.svg
:alt: The BSVDriver card: M = 2; statistics = degenerate; g⁽²⁾ = 2.000. Inset: P(I / ⟨I⟩) against I / ⟨I⟩.
```

The BSVDriver card: M = 2; statistics = degenerate; g⁽²⁾ = 2.000. Inset: P(I / ⟨I⟩) against I / ⟨I⟩.

```python
from ultrafastq.drivers import BSVDriver

viz.draw(BSVDriver(n_modes=2))
```

- **Class:** `ultrafastq.drivers.sources.BSVDriver`
- **In a setup:** takes nothing; gives driver
- **Glyphs:** `bsv_source`, `laser_pulse`
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [0.12](../_generated/notebooks/tutorials/00_fundamentals/12_numerics_uncertainty.ipynb), [0.13](../_generated/notebooks/tutorials/00_fundamentals/13_results_provenance.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [1.6](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/06_bsv_driver_phase_space.ipynb), [1.8](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/08_kerr_nongaussianity.ipynb), [2.1](../_generated/notebooks/tutorials/02_quantum_hhg/01_quantum_driven_spectra.ipynb), [2.2](../_generated/notebooks/tutorials/02_quantum_hhg/02_bsv_cutoff_and_force.ipynb), [3.1](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/01_attosecond_trains.ipynb), [3.5](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/05_two_colour_interferometers.ipynb), [4.7](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/07_quantum_light_drives_a_solid.ipynb), [4.11](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/11_correlated_electrons.ipynb), [5.5](../_generated/notebooks/tutorials/05_propagation_and_decoherence/05_collective_emission.ipynb), [5.6](../_generated/notebooks/tutorials/05_propagation_and_decoherence/06_quantized_propagation.ipynb), [6.8](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/08_metal_tips_and_quantum_light.ipynb), [6.10](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/10_relativistic_plasma_mirrors.ipynb)

(gallery-card_thermaldriver)=
### ThermalDriver

*drivers*

```{image} ../_generated/gallery/card_ThermalDriver.svg
:alt: The ThermalDriver card: name = thermal; g⁽²⁾ = 2.000. Inset: P(I / ⟨I⟩) against I / ⟨I⟩.
```

The ThermalDriver card: name = thermal; g⁽²⁾ = 2.000. Inset: P(I / ⟨I⟩) against I / ⟨I⟩.

```python
from ultrafastq.drivers import ThermalDriver

viz.draw(ThermalDriver())
```

- **Class:** `ultrafastq.drivers.sources.ThermalDriver`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse`
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb)

(gallery-card_heavytaildriver)=
### HeavyTailDriver

*drivers*

```{image} ../_generated/gallery/card_HeavyTailDriver.svg
:alt: The HeavyTailDriver card: exponent = 1.31; dynamic_range = 1e+06; moments finite = False. Inset: P(E) against E / E_median.
```

The HeavyTailDriver card: exponent = 1.31; dynamic\_range = 1e+06; moments finite = False. Inset: P(E) against E / E\_median.

```python
from ultrafastq.drivers import HeavyTailDriver

viz.draw(HeavyTailDriver())
```

- **Class:** `ultrafastq.drivers.sources.HeavyTailDriver`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse`
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [1.7](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/07_intensity_ensemble.ipynb)

(gallery-card_amplitudesqueezeddriver)=
### AmplitudeSqueezedDriver

*drivers*

```{image} ../_generated/gallery/card_AmplitudeSqueezedDriver.svg
:alt: The AmplitudeSqueezedDriver card: r = 0.5; nbar = 1e+04; squeezing = 4.34 dB; antisqueezing = 4.34 dB. Inset: δp against δx.
```

The AmplitudeSqueezedDriver card: r = 0.5; nbar = 1e+04; squeezing = 4.34 dB; antisqueezing = 4.34 dB. Inset: δp against δx.

```python
from ultrafastq.drivers import AmplitudeSqueezedDriver

viz.draw(AmplitudeSqueezedDriver())
```

- **Class:** `ultrafastq.drivers.sources.AmplitudeSqueezedDriver`
- **In a setup:** takes nothing; gives driver
- **Glyphs:** `laser_pulse`, `phase_space_ellipse`
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [2.13](../_generated/notebooks/tutorials/02_quantum_hhg/13_fluctuation_operator.ipynb)

(gallery-card_phasesqueezeddriver)=
### PhaseSqueezedDriver

*drivers*

```{image} ../_generated/gallery/card_PhaseSqueezedDriver.svg
:alt: The PhaseSqueezedDriver card: r = 0.5; nbar = 1e+04; squeezing = 4.34 dB; antisqueezing = 4.34 dB. Inset: δp against δx.
```

The PhaseSqueezedDriver card: r = 0.5; nbar = 1e+04; squeezing = 4.34 dB; antisqueezing = 4.34 dB. Inset: δp against δx.

```python
from ultrafastq.drivers import PhaseSqueezedDriver

viz.draw(PhaseSqueezedDriver())
```

- **Class:** `ultrafastq.drivers.sources.PhaseSqueezedDriver`
- **In a setup:** takes nothing; gives driver
- **Glyphs:** `laser_pulse`, `phase_space_ellipse`
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb)

(gallery-card_pumpprobedriver)=
### PumpProbeDriver

*drivers*

```{image} ../_generated/gallery/card_PumpProbeDriver.svg
:alt: The PumpProbeDriver card: ratio = 0.3; harmonic_of_pump = 2; delay_cycles = 0; rel_phase = 0; name = pump-probe. Inset: E / E_pump against t / T (pump periods). Its base driver: PumpProbeDriver.base: CoherentDriver.
```

The PumpProbeDriver card: ratio = 0.3; harmonic\_of\_pump = 2; delay\_cycles = 0; rel\_phase = 0; name = pump-probe. Inset: E / E\_pump against t / T (pump periods). Its base driver: PumpProbeDriver.base: CoherentDriver.

```python
from ultrafastq.drivers import PumpProbeDriver

viz.draw(PumpProbeDriver(ratio=0.3))
```

- **Class:** `ultrafastq.drivers.sources.PumpProbeDriver`
- **In a setup:** takes nothing; gives driver, field2
- **Glyph:** none (the card draws its values and its inset alone)
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb)

(gallery-card_bicirculardriver)=
### BicircularDriver

*drivers*

```{image} ../_generated/gallery/card_BicircularDriver.svg
:alt: The BicircularDriver card: ω intensity = 1.75e+14 W/cm²; 2ω intensity = 8.6e+13 W/cm²; λ = 799.4 nm; phi_rel = 0; helicity = (1, -1); quantum_frequency = not set; quantum_polarization = linear_x; state = squeezed_vacuum; sigma_max = 0; sigma_min = 0; theta = 0; envelope = flat; ramp_cycles = 2. Inset: E_y (a.u.) against E_x (a.u.).
```

The BicircularDriver card: ω intensity = 1.75e+14 W/cm²; 2ω intensity = 8.6e+13 W/cm²; λ = 799.4 nm; phi\_rel = 0; helicity = (1, -1); quantum\_frequency = not set; quantum\_polarization = linear\_x; state = squeezed\_vacuum; sigma\_max = 0; sigma\_min = 0; theta = 0; envelope = flat; ramp\_cycles = 2. Inset: E\_y (a.u.) against E\_x (a.u.).

```python
from ultrafastq.media import BicircularDriver

viz.draw(BicircularDriver(E1=0.05, E2=0.035, omega=0.057))
```

- **Class:** `ultrafastq.media.quantum_material.BicircularDriver`
- **In a setup:** takes nothing; gives driver, field2
- **Glyphs:** `two_colour_pulse`, `polarization_ellipse`
- **Drawn in:** [4.10](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/10_forbidden_harmonics.ipynb), [9.2](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/02_bicircular_fields.ipynb), [9.11](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/11_bicircular_quantum_leakage.ipynb)

(gallery-card_sin2pulse)=
### Sin2Pulse

*drivers*

```{image} ../_generated/gallery/card_Sin2Pulse.svg
:alt: The Sin2Pulse card: peak intensity = 8.77e+13 W/cm²; λ = 799.4 nm; n_cycles = 4; cep = 0; ellipticity = 0; definition = field; Up = 5.23 eV; t_end = 10.7 fs. Inset: E_z (a.u.) against t (fs).
```

The Sin2Pulse card: peak intensity = 8.77e+13 W/cm²; λ = 799.4 nm; n\_cycles = 4; cep = 0; ellipticity = 0; definition = field; Up = 5.23 eV; t\_end = 10.7 fs. Inset: E\_z (a.u.) against t (fs).

```python
from ultrafastq.strong_field import Sin2Pulse

viz.draw(Sin2Pulse(E0=0.05, omega=0.057))
```

- **Class:** `ultrafastq.strong_field.orbits.Sin2Pulse`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse`
- **Drawn in:** [6.4](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/04_sfa_photoelectrons.ipynb), [6.5](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/05_coulomb_orbits.ipynb)

(gallery-card_planewavepulse)=
### PlaneWavePulse

*drivers*

```{image} ../_generated/gallery/card_PlaneWavePulse.svg
:alt: The PlaneWavePulse card: λ = 799.4 nm; support = (0, 440.9) a.u.; t_ref = 0 a.u.; label = sin2 field n=4 eps=0.0; components = 6; peak intensity = 1e+14 W/cm² (peak field 0.0534 a.u.). Inset: E_x (a.u.) against η = t − z/c (a.u.).
```

The PlaneWavePulse card: λ = 799.4 nm; support = (0, 440.9) a.u.; t\_ref = 0 a.u.; label = sin2 field n=4 eps=0.0; components = 6; peak intensity = 1e+14 W/cm² (peak field 0.0534 a.u.). Inset: E\_x (a.u.) against η = t − z/c (a.u.).

```python
from ultrafastq.strong_field import PlaneWavePulse

viz.draw(PlaneWavePulse.sin2(0.0534, 0.057, 4, defined_by="field"))
```

- **Class:** `ultrafastq.strong_field.nondipole.PlaneWavePulse`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse`
- **Drawn in:** no tutorial notebook

(gallery-card_depleteddriver)=
### DepletedDriver

*drivers*

```{image} ../_generated/gallery/card_DepletedDriver.svg
:alt: The DepletedDriver card: α = 3; g = 0.02; delta = 1.2; omega_c = 1; n_cycles = 4; pts_per_cycle = 80; n_fock = 48; engine = strong_field.DepletedDriver.
```

The DepletedDriver card: α = 3; g = 0.02; delta = 1.2; omega\_c = 1; n\_cycles = 4; pts\_per\_cycle = 80; n\_fock = 48; engine = strong\_field.DepletedDriver.

```python
from ultrafastq.strong_field import DepletedDriver

viz.draw(DepletedDriver())
```

- **Class:** `ultrafastq.strong_field.DepletedDriver`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse+atom`
- **Drawn in:** [6.9](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/09_photon_and_electron_counting.ipynb)

(gallery-card_correlationsetup)=
### CorrelationSetup

*drivers*

```{image} ../_generated/gallery/card_CorrelationSetup.svg
:alt: The CorrelationSetup card: intensity (W/cm²) = 1e+14; BSV intensity (W/cm²) = 1e+09; wavelength_nm = 800; Ip = 14 eV; signal_ev = 0.9; idler_ev = from ω − ω_s; n_spectral = 1; bandwidth_ev = 0; q_range = (12.5, 24.5); max_order = 4; branch = short; terms = full; E0 = 0.05338 a.u.; ω = 0.05695 a.u.; idler = 0.6498 eV; weak modes = 2.
```

The CorrelationSetup card: intensity (W/cm²) = 1e+14; BSV intensity (W/cm²) = 1e+09; wavelength\_nm = 800; Ip = 14 eV; signal\_ev = 0.9; idler\_ev = from ω − ω\_s; n\_spectral = 1; bandwidth\_ev = 0; q\_range = (12.5, 24.5); max\_order = 4; branch = short; terms = full; E0 = 0.05338 a.u.; ω = 0.05695 a.u.; idler = 0.6498 eV; weak modes = 2.

```python
from ultrafastq.atto_interferometry import CorrelationSetup

viz.draw(CorrelationSetup())
```

- **Class:** `ultrafastq.atto_interferometry.correlation_interferometry.CorrelationSetup`
- **In a setup:** takes nothing; gives harmonic
- **Glyphs:** `laser_pulse`, `atom`, `xuv_spectrometer`, `bsv_source`
- **Drawn in:** [3.6](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/06_correlation_interferometry.ipynb)

(gallery-card_librarypulse)=
### LibraryPulse

*drivers*

```{image} ../_generated/gallery/card_LibraryPulse.svg
:alt: The LibraryPulse card: peak intensity = 1e+14 W/cm²; λ = 799.4 nm; n_cycles = 4; cep = 0; definition = field; duration = 10.7 fs. Inset: E(t) (a.u.) against t (fs).
```

The LibraryPulse card: peak intensity = 1e+14 W/cm²; λ = 799.4 nm; n\_cycles = 4; cep = 0; definition = field; duration = 10.7 fs. Inset: E(t) (a.u.) against t (fs).

```python
from ultrafastq.tdse3d import LibraryPulse

viz.draw(LibraryPulse(0.0534, 0.057, 4.0))
```

- **Class:** `ultrafastq.tdse3d.pulses.LibraryPulse`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse`
- **Drawn in:** [10.10](../_generated/notebooks/tutorials/10_atoms_and_molecules/10_ionic_coherence_krypton.ipynb)

(gallery-card_twocolourpulse)=
### TwoColourPulse

*drivers*

```{image} ../_generated/gallery/card_TwoColourPulse.svg
:alt: The TwoColourPulse card: ω intensity = 1e+14 W/cm²; λ = 799.4 nm; n_cycles = 4; ε (2ω field / ω field) = 0.2; φ (rad) = 0; ramp_cycles = 2; definition = two-colour flat top; duration = 10.7 fs. Inset: E(t) (a.u.) against t (fs).
```

The TwoColourPulse card: ω intensity = 1e+14 W/cm²; λ = 799.4 nm; n\_cycles = 4; ε (2ω field / ω field) = 0.2; φ (rad) = 0; ramp\_cycles = 2; definition = two-colour flat top; duration = 10.7 fs. Inset: E(t) (a.u.) against t (fs).

```python
from ultrafastq.tdse3d.pulses import TwoColourPulse

viz.draw(TwoColourPulse(0.0534, 0.057, 4.0, eps=0.2))
```

- **Class:** `ultrafastq.tdse3d.pulses.TwoColourPulse`
- **In a setup:** set by the object (its roles depend on its values)
- **Glyph:** `two_colour_pulse`
- **Drawn in:** [9.12](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/12_noise_and_inversion_symmetry.ipynb)

(gallery-card_flattoppulse)=
### FlatTopPulse

*drivers*

```{image} ../_generated/gallery/card_FlatTopPulse.svg
:alt: The FlatTopPulse card: peak intensity = 1e+14 W/cm²; λ = 799.4 nm; ramp (a.u.) = 110; duration (a.u.) = 440; ramp_down = False; definition = flat top; duration = 10.6 fs. Inset: E(t) (a.u.) against t (fs).
```

The FlatTopPulse card: peak intensity = 1e+14 W/cm²; λ = 799.4 nm; ramp (a.u.) = 110; duration (a.u.) = 440; ramp\_down = False; definition = flat top; duration = 10.6 fs. Inset: E(t) (a.u.) against t (fs).

```python
from ultrafastq.tdse3d import FlatTopPulse

viz.draw(FlatTopPulse(0.0534, 0.057, 110.0, 440.0))
```

- **Class:** `ultrafastq.tdse3d.pulses.FlatTopPulse`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse`
- **Drawn in:** [10.3](../_generated/notebooks/tutorials/10_atoms_and_molecules/03_photoelectrons_in_3d.ipynb)

(gallery-card_polarizedpulse)=
### PolarizedPulse

*drivers*

```{image} ../_generated/gallery/card_PolarizedPulse.svg
:alt: The PolarizedPulse card: peak intensity = 1e+14 W/cm²; λ = 799.4 nm; n_cycles = 4; ellipticity = 1; helicity = 1; cep = 0; axis = x; flat = 0; duration = 10.7 fs. Inset: E (a.u.) against t (fs).
```

The PolarizedPulse card: peak intensity = 1e+14 W/cm²; λ = 799.4 nm; n\_cycles = 4; ellipticity = 1; helicity = 1; cep = 0; axis = x; flat = 0; duration = 10.7 fs. Inset: E (a.u.) against t (fs).

```python
from ultrafastq.tdse3d.polarized import PolarizedPulse

viz.draw(PolarizedPulse(0.0534, 0.057, 4.0, eps=1.0))
```

- **Class:** `ultrafastq.tdse3d.polarized.PolarizedPulse`
- **In a setup:** takes nothing; gives driver
- **Glyphs:** `laser_pulse`, `polarization_ellipse`
- **Drawn in:** [10.6](../_generated/notebooks/tutorials/10_atoms_and_molecules/06_nondipole_photon_momentum.ipynb), [10.9](../_generated/notebooks/tutorials/10_atoms_and_molecules/09_circular_fields_bell_test.ipynb)

(gallery-card_bicircularpulse)=
### BicircularPulse

*drivers*

```{image} ../_generated/gallery/card_BicircularPulse.svg
:alt: The BicircularPulse card: ω intensity = 2e+14 W/cm²; λ = 799.4 nm; n_cycles = 4; 2ω field / ω field = 1; helicity = 1; flat = 2; duration = 10.7 fs. Inset: E (a.u.) against t (fs).
```

The BicircularPulse card: ω intensity = 2e+14 W/cm²; λ = 799.4 nm; n\_cycles = 4; 2ω field / ω field = 1; helicity = 1; flat = 2; duration = 10.7 fs. Inset: E (a.u.) against t (fs).

```python
from ultrafastq.tdse3d.polarized import BicircularPulse

viz.draw(BicircularPulse(0.0534, 0.057, 4.0))
```

- **Class:** `ultrafastq.tdse3d.polarized.BicircularPulse`
- **In a setup:** takes nothing; gives driver, field2
- **Glyphs:** `two_colour_pulse`, `polarization_ellipse`
- **Drawn in:** no tutorial notebook

(gallery-card_twocolourvectorpulse)=
### TwoColourVectorPulse

*drivers*

```{image} ../_generated/gallery/card_TwoColourVectorPulse.svg
:alt: The TwoColourVectorPulse card: ω intensity = 1e+14 W/cm²; λ = 799.4 nm; n_cycles = 4; second colour / first = 0.5; phase (rad) = 0; angle between the colours (rad) = 1.571; frequency ratio = 2; cep = 0; flat = 2; axis = x; duration = 10.7 fs. Inset: E (a.u.) against t (fs).
```

The TwoColourVectorPulse card: ω intensity = 1e+14 W/cm²; λ = 799.4 nm; n\_cycles = 4; second colour / first = 0.5; phase (rad) = 0; angle between the colours (rad) = 1.571; frequency ratio = 2; cep = 0; flat = 2; axis = x; duration = 10.7 fs. Inset: E (a.u.) against t (fs).

```python
from ultrafastq.tdse3d.polarized import TwoColourVectorPulse

viz.draw(TwoColourVectorPulse(0.0534, 0.057, 4.0))
```

- **Class:** `ultrafastq.tdse3d.polarized.TwoColourVectorPulse`
- **In a setup:** takes nothing; gives driver, field2
- **Glyph:** `two_colour_pulse`
- **Drawn in:** [9.3](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/03_two_colour_vector_tdse.ipynb)

(gallery-card_midinfraredpulse)=
### MidInfraredPulse

*drivers*

```{image} ../_generated/gallery/card_MidInfraredPulse.svg
:alt: The MidInfraredPulse card: peak field (V/Å) = 0.5; λ (µm) = 3.25; FWHM (cycles) = 9; span (FWHM) = 1.8; duration = 351 fs; amplitude = 0.009723 a.u. Inset: E(t) (a.u.) against t (fs).
```

The MidInfraredPulse card: peak field (V/Å) = 0.5; λ (µm) = 3.25; FWHM (cycles) = 9; span (FWHM) = 1.8; duration = 351 fs; amplitude = 0.009723 a.u. Inset: E(t) (a.u.) against t (fs).

```python
from ultrafastq.theory.bloch_quantum_optics import MidInfraredPulse

viz.draw(MidInfraredPulse())
```

- **Class:** `ultrafastq.theory.bloch_quantum_optics.MidInfraredPulse`
- **In a setup:** takes nothing; gives driver
- **Glyph:** `laser_pulse`
- **Drawn in:** [4.3](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/03_intraband_interband_zno.ipynb)
