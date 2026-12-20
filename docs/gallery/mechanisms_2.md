# Mechanisms, area 2: quantum HHG

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 2 (quantum HHG), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 2: quantum HHG

(gallery-mech_intensity_ensemble)=
### intensity_ensemble

*the intensity ensemble of quantum-driven HHG · area 2*

```{image} ../_generated/gallery/mech_intensity_ensemble.svg
:alt: The intensity law of the bsv driver with the 8 nodes and weights run_experiment uses (stratified), the single-atom SFA spectrum at each node and their weighted mean with each node's cutoff; the top node is at 0.84 of the barrier-suppression intensity. The 8 nodes give ⟨I²⟩/⟨I⟩² = 2.43 against the law's 3: they under-weight the high-intensity tail, which dominates the highest orders. The grid of 60 points per cycle ends the spectra at H29.9, before the cutoffs of 1 node (weight 0.12; pts_per_cycle = 200, semiclassical.sfa.headroom_pts_per_cycle, reaches them). Badge: ! caution (phase-space average: bright limit).
```

The intensity law of the bsv driver with the 8 nodes and weights run\_experiment uses (stratified), the single-atom SFA spectrum at each node and their weighted mean with each node's cutoff; the top node is at 0.84 of the barrier-suppression intensity. The 8 nodes give ⟨I²⟩/⟨I⟩² = 2.43 against the law's 3: they under-weight the high-intensity tail, which dominates the highest orders. The grid of 60 points per cycle ends the spectra at H29.9, before the cutoffs of 1 node (weight 0.12; pts\_per\_cycle = 200, semiclassical.sfa.headroom\_pts\_per\_cycle, reaches them). Badge: ! caution (phase-space average: bright limit).

```python
viz.mechanism(name="intensity_ensemble")
```

- **Can compute with (any option):** `experiment.ensemble_nodes`, `drivers.BSVDriver`, `drivers.ThermalDriver`, `drivers.CoherentDriver`, `states.intensity_distribution`, `strong_field.ionization_rates.barrier_suppression_field`, `semiclassical.sfa.sfa_dipole_spectrum`, `ensembles.Ensemble`, `ensembles.Ensemble.average`, `ensembles.Ensemble.weights`, `ensembles.Ensemble.members`, `ensembles.Ensemble.validity`, `ensembles.ordering.average_validity`, `semiclassical.cutoff_energy`, `qhhg.saturation_field`, `semiclassical.sfa.headroom_pts_per_cycle`
- **Validity:** `capability:experiment.run_experiment`; `function:ensembles.ordering.average_validity`; `model:undepleted SFA per node`; `function:strong_field.ionization_rates.barrier_suppression_field`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_intensity_ensemble_nodes_are_the_experiments`
- **Parameters (defaults):** driver = bsv, M = 1, E0 = 0.0413 a.u., ω = 0.057 a.u., Ip = 15.76 eV, nodes = 8, scheme = none, cycles = 4, points per cycle = 60, drawn to I/⟨I⟩ = 6, saturation cap = False
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.11](../_generated/notebooks/tutorials/00_fundamentals/11_ensembles_hybrid.ipynb), [0.12](../_generated/notebooks/tutorials/00_fundamentals/12_numerics_uncertainty.ipynb), [1.7](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/07_intensity_ensemble.ipynb), [2.2](../_generated/notebooks/tutorials/02_quantum_hhg/02_bsv_cutoff_and_force.ipynb), [5.5](../_generated/notebooks/tutorials/05_propagation_and_decoherence/05_collective_emission.ipynb), [5.6](../_generated/notebooks/tutorials/05_propagation_and_decoherence/06_quantized_propagation.ipynb)

(gallery-mech_conditioning)=
### conditioning

*the driver after HHG: displaced and conditioned · area 2*

```{image} ../_generated/gallery/mech_conditioning.svg
:alt: The driver after HHG for α = 2, δα = -0.8: the unconditioned displaced coherent state and the cat conditioned on harmonic emission (its Wigner function negative), each with the 1/e contour of the input state |α⟩ dashed.
```

The driver after HHG for α = 2, δα = -0.8: the unconditioned displaced coherent state and the cat conditioned on harmonic emission (its Wigner function negative), each with the 1/e contour of the input state \|α⟩ dashed.

```python
viz.mechanism(name="conditioning")
```

- **Can compute with (any option):** `qed.hhg_displacement`, `qed.conditioned_cat`, `qed.CoherentSuperposition`, `qed.CoherentSuperposition.wigner`, `qed.CoherentSuperposition.mean_photon_number`, `qhhg.mean_photons_cat`, `qed.coherent_overlap`, `qed.conditioned_mixtures.wigner_negativity`
- **Validity:** `model:back-action limit`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_conditioning_cat_photon_number`
- **Parameters (defaults):** α = 2, δα = −0.8, grid = 161
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [2.3](../_generated/notebooks/tutorials/02_quantum_hhg/03_displacement_and_conditioning.ipynb), [2.4](../_generated/notebooks/tutorials/02_quantum_hhg/04_cats_kittens_negativity.ipynb)

(gallery-mech_mode_chain)=
### mode_chain

*star-coupled modes and their chain · area 2*

```{image} ../_generated/gallery/mech_mode_chain.svg
:alt: The 5 harmonic modes of harmonics 3–11 coupled to the electron as a star, and the equivalent chain of the Lanczos mapping: the electron couples to the first chain mode only, with |c| = 0.00151 a.u., far weaker than the hoppings between the chain modes (on-site energies, hoppings and couplings all in a.u.).
```

The 5 harmonic modes of harmonics 3–11 coupled to the electron as a star, and the equivalent chain of the Lanczos mapping: the electron couples to the first chain mode only, with \|c\| = 0.00151 a.u., far weaker than the hoppings between the chain modes (on-site energies, hoppings and couplings all in a.u.).

```python
viz.mechanism(name="mode_chain")
```

- **Can compute with (any option):** `qedhhg.mode_chain.chain_mapping`, `qedhhg.MultimodeQEDChain.mode_frequencies`, `qedhhg.MultimodeQEDChain.mode_couplings`
- **Validity:** `model:exact orthogonal mapping`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_mode_chain_is_tridiagonal`
- **Parameters (defaults):** orders = 3, 5, 7, 9, 11, ω = 0.057 a.u., c_q (10⁻³ a.u.) = 1, 0.8, 0.6, 0.45, 0.3
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [2.7](../_generated/notebooks/tutorials/02_quantum_hhg/07_mode_chain_mps.ipynb)

(gallery-mech_comb_graph)=
### comb_graph

*a Gaussian comb as a graph · area 2*

```{image} ../_generated/gallery/mech_comb_graph.svg
:alt: A linear cluster state built from the 6 Schmidt supermodes of a comb (gain 1, each squeezed by r_k = gain·√λ_k) by an active C_Z network: the supermodes as nodes on a line linked by C_Z gates, with their nullifier variances e^(−2r_k)/2 against the vacuum's ½. Badge: ? validity unknown.
```

A linear cluster state built from the 6 Schmidt supermodes of a comb (gain 1, each squeezed by r\_k = gain·√λ\_k) by an active C\_Z network: the supermodes as nodes on a line linked by C\_Z gates, with their nullifier variances e^(−2r\_k)/2 against the vacuum's ½. Badge: ? validity unknown.

```python
viz.mechanism(name="comb_graph")
```

- **Can compute with (any option):** `bsv_source.double_gaussian_jsa`, `gaussian_multimode.comb_covariance_from_jsa`, `gaussian_multimode.cluster_state`, `gaussian_multimode.MultimodeGaussianState.reduced`, `gaussian_multimode.MultimodeGaussianState.log_negativity`, `correlations.Cumulants.to_state`, `qhhg.PairSource.state`, `sources.KernelSource.cumulants`, `photonic_time_crystal.nullifier_variances`
- **Validity:** `model:low-gain supermode picture`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_comb_graph_nullifiers`
- **Parameters (defaults):** modes = 6, gain = 1, grid = 64, graph = none
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [1.10](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/10_photonic_time_crystals.ipynb), [2.8](../_generated/notebooks/tutorials/02_quantum_hhg/08_gaussian_comb.ipynb), [2.11](../_generated/notebooks/tutorials/02_quantum_hhg/11_resonant_entangler.ipynb), [2.12](../_generated/notebooks/tutorials/02_quantum_hhg/12_sideband_entanglement.ipynb), [3.6](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/06_correlation_interferometry.ipynb)

(gallery-mech_click_statistics)=
### click_statistics

*clicks of multiplexed detectors · area 2*

```{image} ../_generated/gallery/mech_click_statistics.svg
:alt: The distribution of clicks of 8 multiplexed click detectors (efficiency 0.5) for a thermal state of mean 2 photons (its photon law from states.thermal_pn), against coherent light of the same mean; Q_B = 0.7.
```

The distribution of clicks of 8 multiplexed click detectors (efficiency 0.5) for a thermal state of mean 2 photons (its photon law from states.thermal\_pn), against coherent light of the same mean; Q\_B = 0.7.

```python
viz.mechanism(name="click_statistics")
```

- **Can compute with (any option):** `hhg_click_statistics.click_histogram`, `states.coherent_pn`, `states.thermal_pn`, `states.squeezed_vacuum_pn`, `phasespace.squeezing_for_nbar`, `drivers.Driver.photon_distribution`, `measure.multiplexed_clicks`, `measure.ClickDetector`
- **Validity:** `model:multiplexed click detection`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_click_statistics_binomial`
- **Parameters (defaults):** kind = thermal, n̄ = 2, N = 8, η = 0.5, p_dark = 0, laws = none
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [2.10](../_generated/notebooks/tutorials/02_quantum_hhg/10_click_statistics.ipynb), [7.1](../_generated/notebooks/tutorials/07_detection_inference_evidence/01_detectors_as_povms.ipynb), [7.5](../_generated/notebooks/tutorials/07_detection_inference_evidence/05_nonclassicality_witnesses.ipynb)

(gallery-mech_resonant_entangler)=
### resonant_entangler

*a resonantly driven entangler of harmonics · area 2*

```{image} ../_generated/gallery/mech_resonant_entangler.svg
:alt: The harmonic modes 3, 5, 7 of a resonantly driven two-level emitter with their two-mode squeezing couplings (at Ω_R = 0.5, Δ = 0), and the log-negativity of a bipartition against the pump (the detuning in units of the peak Rabi frequency Ω_R: only Ω_R/Δ enters the pair channel). Badge: ? validity unknown.
```

The harmonic modes 3, 5, 7 of a resonantly driven two-level emitter with their two-mode squeezing couplings (at Ω\_R = 0.5, Δ = 0), and the log-negativity of a bipartition against the pump (the detuning in units of the peak Rabi frequency Ω\_R: only Ω\_R/Δ enters the pair channel). Badge: ? validity unknown.

```python
viz.mechanism(name="resonant_entangler")
```

- **Can compute with (any option):** `resonant_hhg_entangler.entangled_harmonic_state`, `resonant_hhg_entangler.logneg_vs_pump`
- **Validity:** `model:structural model: the couplings are inputs`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_resonant_entangler_without_bridge`
- **Parameters (defaults):** orders = 3, 5, 7, Ω_R = 0.5, scan = detuning, Δ = 0
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [2.11](../_generated/notebooks/tutorials/02_quantum_hhg/11_resonant_entangler.ipynb)

(gallery-mech_pair_generation)=
### pair_generation

*strong-field pair generation · area 2*

```{image} ../_generated/gallery/mech_pair_generation.svg
:alt: Strong-field pair generation: 10 drive photons (ω0 ≡ ω_drive) make a signal and an idler photon (energy diagram), and the joint spectral amplitude about the energy-conservation line ω_s + ω_i = 10 ω0 (its |F|²-weighted mean 10 ω0); each photon's amplitude is flat up to the three-step cutoff q_c ω0 = 22.4 ω0 (a phenomenological plateau), and the window lies beyond the grid (to 9.8 ω0), so the Schmidt number K = 3 is fixed by the ridge's length on the grid and its width √q σ.
```

Strong-field pair generation: 10 drive photons (ω0 ≡ ω\_drive) make a signal and an idler photon (energy diagram), and the joint spectral amplitude about the energy-conservation line ω\_s + ω\_i = 10 ω0 (its \|F\|²-weighted mean 10 ω0); each photon's amplitude is flat up to the three-step cutoff q\_c ω0 = 22.4 ω0 (a phenomenological plateau), and the window lies beyond the grid (to 9.8 ω0), so the Schmidt number K = 3 is fixed by the ridge's length on the grid and its width √q σ.

```python
viz.mechanism(name="pair_generation")
```

- **Can compute with (any option):** `theory.sfpg_jsa`, `theory.sfpg_energy_ridge`, `theory.sfpg_schmidt_analysis`, `qhhg.sfpg_cutoffs`, `qhhg.SFPGSource.joint_spectral_amplitude`, `qhhg.PairSource.pair_amplitude`, `qhhg.PairSource.joint_schmidt`
- **Validity:** `model:q-photon pair generation below the cutoff`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_pair_generation_ridge_and_purity`
- **Parameters (defaults):** q = 10, ω0 = 1, σ_pump = 0.3, Ip = 15.76 eV, E0 = 0.0534 a.u., ω_drive = 0.057 a.u., grid = 96, η_max = 9.5, plateau cutoff = none
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [7.13](../_generated/notebooks/tutorials/07_detection_inference_evidence/13_imaging_spectroscopy_communication.ipynb), [9.9](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/09_hyperentanglement.ipynb)

(gallery-mech_squeeze_buildup)=
### squeeze_buildup

*the squeezing of a harmonic mode in time · area 2*

```{image} ../_generated/gallery/mech_squeeze_buildup.svg
:alt: A harmonic mode under the squeeze-and-number generator H = B a†² + B* a² + C a†a + D a a† (B = 0.5, C = 0, D = 0; ħ = 1, time as |B| t): its photon number, g2 and squeezing in time, and the photon-number distribution at the end (n ≤ 35): squeezed vacuum with r = 2|B| t, ⟨n⟩ = sinh² r and g2 = 3 + 1/⟨n⟩ at every time.
```

A harmonic mode under the squeeze-and-number generator H = B a†² + B\* a² + C a†a + D a a† (B = 0.5, C = 0, D = 0; ħ = 1, time as \|B\| t): its photon number, g2 and squeezing in time, and the photon-number distribution at the end (n ≤ 35): squeezed vacuum with r = 2\|B\| t, ⟨n⟩ = sinh² r and g2 = 3 + 1/⟨n⟩ at every time.

```python
viz.mechanism(name="squeeze_buildup")
```

- **Can compute with (any option):** `dynamics.harmonic_buildup`, `channels.intracavity_squeezing`
- **Validity:** `model:Fock basis truncated at n_max`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_squeeze_buildup_photon_number`
- **Parameters (defaults):** B = 0.5, C = 0, D = 0, n_max = 36, t_final = 1, n_t = 30, κ = 0
- **Requires:** qutip
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [5.8](../_generated/notebooks/tutorials/05_propagation_and_decoherence/08_qutip_decoherence.ipynb)
