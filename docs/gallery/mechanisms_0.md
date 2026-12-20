# Mechanisms, area 0: fundamentals

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 0 (fundamentals), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 0: fundamentals

(gallery-mech_phase_space)=
### phase_space

*the Wigner function of a state · area 0*

```{image} ../_generated/gallery/mech_phase_space.svg
:alt: The Wigner function of an even cat (α = 2) on x and p from -5.6 to 5.6 and -5.6 to 5.6: negative regions in blue, the vacuum's 1/e contour dashed; πW(0, 0) = 1.
```

The Wigner function of an even cat (α = 2) on x and p from -5.6 to 5.6 and -5.6 to 5.6: negative regions in blue, the vacuum's 1/e contour dashed; πW(0, 0) = 1.

```python
viz.mechanism(name="phase_space")
```

- **Can compute with (any option):** `states.GaussianState.wigner`, `states.GaussianState.coherent`, `states.GaussianState.squeezed_vacuum`, `states.GaussianState.vacuum`, `states.GaussianState.purity`, `states.GaussianState.mean_photon_number`, `states.cat_state_wigner`, `qed.CoherentSuperposition.wigner`, `qed.CoherentSuperposition.mean_photon_number`, `nongaussian.SumOfGaussians.wigner`, `nongaussian.PolyGaussianState.wigner`, `nongaussian.EdgeworthState.wigner`, `nongaussian.MultimodeLCoG.partial_trace`, `qhhg.HarmonicState.wigner`, `qhhg.HarmonicState.from_gaussian`, `qhhg.HarmonicState.from_density_matrix`, `qhhg.HarmonicState.from_mixture`, `phasespace.thermal`, `phasespace.GaussianState.cov_real`, `phasespace.GaussianState.mean_real`, `ensembles.Ensemble`, `ensembles.Ensemble.average`, `gaussian_multimode.MultimodeGaussianState.reduced_single`, `gaussian_multimode.GaussianMixture.reduced_single`, `qo_core.PhaseSpaceState.gaussian`, `hybrid.HybridState.reduced_field_dm`, `drivers.Driver.gaussian_state`, `fields.NonGaussianPart.rho`, `gaussian_multimode.MultimodeGaussianState.reduced`, `states.GaussianState`
- **Validity:** `model:exact Wigner function`; `model:Edgeworth expansion valid for weak non-Gaussianity`; `model:Fock expansion truncated at n_max`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_phase_space_parity_and_purity`
- **Parameters (defaults):** state = cat, α = 2, r = 0.6, θ = 0, n̄ = 2, parity = even, mode = 0, n_grid = 201, joint = none, mode_b = 1, g = 1.414
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.3](../_generated/notebooks/tutorials/00_fundamentals/03_phase_space.ipynb), [0.5](../_generated/notebooks/tutorials/00_fundamentals/05_channels.ipynb), [0.7](../_generated/notebooks/tutorials/00_fundamentals/07_field_object.ipynb), [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [0.11](../_generated/notebooks/tutorials/00_fundamentals/11_ensembles_hybrid.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [1.1](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/01_squeezed_vacuum_statistics.ipynb), [1.6](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/06_bsv_driver_phase_space.ipynb), [2.3](../_generated/notebooks/tutorials/02_quantum_hhg/03_displacement_and_conditioning.ipynb), [2.4](../_generated/notebooks/tutorials/02_quantum_hhg/04_cats_kittens_negativity.ipynb), [2.12](../_generated/notebooks/tutorials/02_quantum_hhg/12_sideband_entanglement.ipynb), [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [3.4](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/04_xuv_homodyne.ipynb), [3.5](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/05_two_colour_interferometers.ipynb), [3.8](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/08_quantum_timing.ipynb), [3.9](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/09_quantum_streaking.ipynb), [5.3](../_generated/notebooks/tutorials/05_propagation_and_decoherence/03_covariance_propagator.ipynb), [5.6](../_generated/notebooks/tutorials/05_propagation_and_decoherence/06_quantized_propagation.ipynb), [5.8](../_generated/notebooks/tutorials/05_propagation_and_decoherence/08_qutip_decoherence.ipynb), [5.9](../_generated/notebooks/tutorials/05_propagation_and_decoherence/09_leaky_cavities_nla.ipynb), [7.1](../_generated/notebooks/tutorials/07_detection_inference_evidence/01_detectors_as_povms.ipynb), [7.4](../_generated/notebooks/tutorials/07_detection_inference_evidence/04_heralding_and_conditional_states.ipynb), [7.5](../_generated/notebooks/tutorials/07_detection_inference_evidence/05_nonclassicality_witnesses.ipynb), [7.6](../_generated/notebooks/tutorials/07_detection_inference_evidence/06_homodyne_tomography.ipynb), [7.12](../_generated/notebooks/tutorials/07_detection_inference_evidence/12_metrology_and_sensing.ipynb), [8.7](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/07_electron_heralded_cats.ipynb), [8.8](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/08_relativistic_electron_emitters.ipynb), [8.10](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/10_xray_parametric_down_conversion.ipynb), [9.10](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/10_squeezed_forbidden_geometry.ipynb)

(gallery-mech_photon_ladder)=
### photon_ladder

*the photon-number distribution · area 0*

```{image} ../_generated/gallery/mech_photon_ladder.svg
:alt: The photon-number distribution of a thermal state at n̄ = 4, computed to n = 160 and drawn to n = 32 (beyond it lies less than 10⁻³ of the probability): g2 = 2, Mandel Q = 4. The photon number is the view's default.
```

The photon-number distribution of a thermal state at n̄ = 4, computed to n = 160 and drawn to n = 32 (beyond it lies less than 10⁻³ of the probability): g2 = 2, Mandel Q = 4. The photon number is the view's default.

```python
viz.mechanism(name="photon_ladder")
```

- **Can compute with (any option):** `states.coherent_pn`, `states.thermal_pn`, `states.squeezed_vacuum_pn`, `states.multimode_bsv_pn`, `drivers.Driver.photon_distribution`, `states.g2_from_pn`, `states.mandel_q`, `phasespace.squeezing_for_nbar`, `xray_qo.fel_photon_statistics`
- **Validity:** `model:exact photon-number law`; `model:a degenerate BSVDriver of M >= 2 modes draws multimode_bsv_pn's bright limit`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_photon_ladder_g2`
- **Parameters (defaults):** kind = thermal, n̄ = 4, M = 4, n_max = none, log = False, law = exact
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.2](../_generated/notebooks/tutorials/00_fundamentals/02_photon_statistics.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [1.1](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/01_squeezed_vacuum_statistics.ipynb), [1.4](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/04_g2_conventions.ipynb), [5.5](../_generated/notebooks/tutorials/05_propagation_and_decoherence/05_collective_emission.ipynb), [7.5](../_generated/notebooks/tutorials/07_detection_inference_evidence/05_nonclassicality_witnesses.ipynb), [7.7](../_generated/notebooks/tutorials/07_detection_inference_evidence/07_bootstrap_photon_statistics.ipynb)

(gallery-mech_mode_shapes)=
### mode_shapes

*spectral and temporal mode functions · area 0*

```{image} ../_generated/gallery/mech_mode_shapes.svg
:alt: The first 6 Schmidt modes of a double-Gaussian joint spectral amplitude (σ_p = 1, σ_pm = 0.25) with their weights against the geometric law, K = 2.125, and the same modes in time, their Fourier transforms.
```

The first 6 Schmidt modes of a double-Gaussian joint spectral amplitude (σ\_p = 1, σ\_pm = 0.25) with their weights against the geometric law, K = 2.125, and the same modes in time, their Fourier transforms.

```python
viz.mechanism(name="mode_shapes")
```

- **Can compute with (any option):** `bsv_source.double_gaussian_jsa`, `modes.temporal_schmidt_modes`, `bsv_source.schmidt_spectrum`, `modes.temporal_profile`, `gaussian_multimode.StructuredCovariance.supermodes`
- **Validity:** `model:exact Schmidt decomposition of the sampled JSA`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_mode_shapes_geometric_weights`
- **Parameters (defaults):** σ_p = 1, σ_pm = 0.25, modes = 6, grid = 121
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.4](../_generated/notebooks/tutorials/00_fundamentals/04_modes.ipynb), [1.2](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/02_schmidt_modes_and_gain_narrowing.ipynb)

(gallery-mech_field_object)=
### field_object

*a field object: mean, variance and shots · area 0*

```{image} ../_generated/gallery/mech_field_object.svg
:alt: The mean of the field of the bsv driver with its time-resolved standard deviation, 6 sampled shots, and its covariance as an image (every 3rd point). E0 is the rms peak amplitude, ⟨E0²⟩^½: the mean field of bright squeezed vacuum is zero.
```

The mean of the field of the bsv driver with its time-resolved standard deviation, 6 sampled shots, and its covariance as an image (every 3rd point). E0 is the rms peak amplitude, ⟨E0²⟩^½: the mean field of bright squeezed vacuum is zero.

```python
viz.mechanism(name="field_object")
```

- **Can compute with (any option):** `fields.from_driver`, `drivers.BSVDriver`, `fields.FieldObject.variance`, `fields.FieldObject.sample`, `fields.FieldObject.covariance`, `fields.FieldObject.carrier`
- **Validity:** `model:Gaussian part only`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_field_object_variance_is_the_diagonal`
- **Parameters (defaults):** E0 (rms) = 0.05 a.u., ω = 0.057 a.u., cycles = 6, M = 2, n_t = 512, shots = 6, seed = 1
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.7](../_generated/notebooks/tutorials/00_fundamentals/07_field_object.ipynb), [3.7](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/07_electro_optic_sampling.ipynb), [5.10](../_generated/notebooks/tutorials/05_propagation_and_decoherence/10_maxwell_bloch.ipynb)

(gallery-mech_level_scheme)=
### level_scheme

*levels and transitions · area 0*

```{image} ../_generated/gallery/mech_level_scheme.svg
:alt: The 7 singlet levels of helium up to n = 4 with the absorption from the ground state, drawn as wide as its oscillator strength; the continuum above 24.59 eV. Badge: ? validity unknown.
```

The 7 singlet levels of helium up to n = 4 with the absorption from the ground state, drawn as wide as its oscillator strength; the continuum above 24.59 eV. Badge: ? validity unknown.

```python
viz.mechanism(name="level_scheme")
```

- **Can compute with (any option):** `atto_interferometry.HeliumModel.build`, `atto_interferometry.HeliumModel.oscillator_strengths`, `atto_interferometry.transient_absorption.HELIUM_IP_EV`, `structured_light.ChiralWavePacketModel.mu`, `hybrid.MatterSpec.levels`, `hybrid.MatterLevel.energy`, `hybrid.HybridGenerator.couplings`, `hybrid.JaynesCummingsSource.generator`, `hybrid.TwoLevelEmitterSource.generator`, `hybrid.HybridGenerator.full`
- **Validity:** `model:the object's own levels`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_level_scheme_helium`
- **Parameters (defaults):** n_max = 4, l_max = 1
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.11](../_generated/notebooks/tutorials/00_fundamentals/11_ensembles_hybrid.ipynb)

(gallery-mech_hierarchy_graph)=
### hierarchy_graph

*the model hierarchy · area 0*

```{image} ../_generated/gallery/mech_hierarchy_graph.svg
:alt: The 52 levels of the model hierarchy as a layered graph of their 42 parent links, and the 96 consistency cells between levels by their stored status, each placed at the positions of its two levels in list_levels() (not their rank): 58 consistent, 17 documented, 20 inconsistent, 1 pending. Badge: ? validity unknown.
```

The 52 levels of the model hierarchy as a layered graph of their 42 parent links, and the 96 consistency cells between levels by their stored status, each placed at the positions of its two levels in list\_levels() (not their rank): 58 consistent, 17 documented, 20 inconsistent, 1 pending. Badge: ? validity unknown.

```python
import ultrafastq.hierarchy  # registers the view hierarchy_graph

viz.mechanism(name="hierarchy_graph")
```

- **Can compute with (any option):** `hierarchy.list_levels`, `hierarchy.get_level`, `hierarchy.consistency_matrix`
- **Validity:** `model:the stored hierarchy and consistency cells`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_hierarchy_graph_covers_every_level`
- **Provided by:** `ultrafastq.hierarchy` (registered when it is imported)
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.10](../_generated/notebooks/tutorials/00_fundamentals/10_hierarchy_router_capability.ipynb)
