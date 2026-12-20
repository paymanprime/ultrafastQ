# Mechanisms, area 3: attosecond quantum optics

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 3 (attosecond quantum optics), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 3: attosecond quantum optics

(gallery-mech_rabbitt_paths)=
### rabbitt_paths

*RABBITT: harmonics, sidebands and their paths · area 3*

```{image} ../_generated/gallery/mech_rabbitt_paths.svg
:alt: RABBITT with harmonics 13–23 of ω = 0.057 a.u. on Ip = 15.76 eV: the harmonics and sidebands at their photoelectron energies with the absorption and emission paths, and a sideband's oscillation against delay for a coherent dressing field, S ∝ 1 + V cos(2ωτ + φ) with visibility V = 0.889 and φ = arg(M_a M_e* ⟨a²⟩) = 0.3 rad.
```

RABBITT with harmonics 13–23 of ω = 0.057 a.u. on Ip = 15.76 eV: the harmonics and sidebands at their photoelectron energies with the absorption and emission paths, and a sideband's oscillation against delay for a coherent dressing field, S ∝ 1 + V cos(2ωτ + φ) with visibility V = 0.889 and φ = arg(M\_a M\_e\* ⟨a²⟩) = 0.3 rad.

```python
viz.mechanism(name="rabbitt_paths")
```

- **Can compute with (any option):** `atto_interferometry.rabbitt_ladder`, `atto_interferometry.dressing_moments`, `atto_interferometry.quantum_dressing_rabbitt`
- **Validity:** `model:second order in the dressing field`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_rabbitt_paths_visibility`
- **Parameters (defaults):** ω = 0.057 a.u., Ip = 15.76 eV, harmonics = 13, 15, 17, 19, 21, 23, dressing = coherent, n̄ = 4, atomic phase = 0.3 rad, |M_e/M_a| = 1, θ = 0 rad, delays = 201
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [7.15](../_generated/notebooks/tutorials/07_detection_inference_evidence/15_evidence_gates_and_reproduction.ipynb)

(gallery-mech_attosecond_train)=
### attosecond_train

*an attosecond pulse train · area 3*

```{image} ../_generated/gallery/mech_attosecond_train.svg
:alt: One burst of the attosecond train of harmonics 13–25 at 1.5e+14 W/cm² (Ip = 15.76 eV): FWHM 184.5 as, centred 1422 as after the field maximum.
```

One burst of the attosecond train of harmonics 13–25 at 1.5e+14 W/cm² (Ip = 15.76 eV): FWHM 184.5 as, centred 1422 as after the field maximum.

```python
viz.mechanism(name="attosecond_train")
```

- **Can compute with (any option):** `atto_interferometry.attosecond_trains.train_profile`, `semiclassical.cutoff_energy`, `utils.intensity_wcm2_to_E0_au`
- **Validity:** `model:classical three-step return times of the short branch`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_attosecond_train_fwhm`
- **Parameters (defaults):** I = 1.5e+14 W/cm², Ip = 15.76 eV, ω = 0.057 a.u., q_min = 13, q_max = 25
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [3.1](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/01_attosecond_trains.ipynb), [3.13](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/13_showcase_attosecond_metrology.ipynb)

(gallery-mech_streaking_map)=
### streaking_map

*quantum streaking: the spectrogram · area 3*

```{image} ../_generated/gallery/mech_streaking_map.svg
:alt: Quantum streaking of a displaced squeezed state (α = 1, r = 0.3): the photoelectron spectrogram over two IR periods with its mean momentum, which follows p₀ − κ√2 Re(α e^(−iωτ)), and the momentum variance with its quantum part. A photoelectron of width σ₀ lasts at least 60 as, which shifts the minimum variance it sees by +4.8 %.
```

Quantum streaking of a displaced squeezed state (α = 1, r = 0.3): the photoelectron spectrogram over two IR periods with its mean momentum, which follows p₀ − κ√2 Re(α e^(−iωτ)), and the momentum variance with its quantum part. A photoelectron of width σ₀ lasts at least 60 as, which shifts the minimum variance it sees by +4.8 %.

```python
viz.mechanism(name="streaking_map")
```

- **Can compute with (any option):** `quantum_streaking.streaking_trace`, `quantum_streaking.certification_regime`, `states.GaussianState.coherent`, `states.GaussianState.squeezed_vacuum`, `states.GaussianState.displaced`, `observables.evaluate`
- **Validity:** `capability:quantum_streaking.streaking_trace`; `function:quantum_streaking.streaking_trace`; `model:impulsive, single mode, CW envelope`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_streaking_map_first_moment`
- **Parameters (defaults):** state = displaced_squeezed, α = 1, r = 0.3, ω = 0.057 a.u., κ = 0.08, p₀ = 2 a.u., σ₀² = 0.01, delays = 201, momenta = 256
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [3.9](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/09_quantum_streaking.ipynb), [3.10](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/10_streaking_certification.ipynb), [7.9](../_generated/notebooks/tutorials/07_detection_inference_evidence/09_lab_data_to_certified_claim.ipynb), [7.10](../_generated/notebooks/tutorials/07_detection_inference_evidence/10_experiment_design.ipynb)

(gallery-mech_timing_jitter)=
### timing_jitter

*the timing of attosecond trains over shots · area 3*

```{image} ../_generated/gallery/mech_timing_jitter.svg
:alt: The attosecond bursts of H13–H25 over the shots of an M = 1 BSV driver of mean 1.5e+14 W/cm²: the delay of each shot's burst after the field crest (its intensity centroid) and its duration against the shot's intensity, the shots above the barrier-suppression intensity (2.47e+14 W/cm²) in grey; 39 % of the shots leave fewer than two harmonics below their cutoff and make no burst, and those with two or three make a beat of their spacing rather than a burst (open); the jumps are harmonics crossing the cutoff. The band is the mean timing and its spread, 1340 ± 137 as, each shot weighted by its quadrature weight times its burst energy, as a detector integrates them; 40 % of that weight comes from the shots above I_BSI, where the classical return times of an undepleted atom give no burst. Over the shots below I_BSI the mean timing is 1435 as. Badge: ✕ outside validity (weight of shots above I_BSI = 0.398).
```

The attosecond bursts of H13–H25 over the shots of an M = 1 BSV driver of mean 1.5e+14 W/cm²: the delay of each shot's burst after the field crest (its intensity centroid) and its duration against the shot's intensity, the shots above the barrier-suppression intensity (2.47e+14 W/cm²) in grey; 39 % of the shots leave fewer than two harmonics below their cutoff and make no burst, and those with two or three make a beat of their spacing rather than a burst (open); the jumps are harmonics crossing the cutoff. The band is the mean timing and its spread, 1340 ± 137 as, each shot weighted by its quadrature weight times its burst energy, as a detector integrates them; 40 % of that weight comes from the shots above I\_BSI, where the classical return times of an undepleted atom give no burst. Over the shots below I\_BSI the mean timing is 1435 as. Badge: ✕ outside validity (weight of shots above I\_BSI = 0.398).

```python
viz.mechanism(name="timing_jitter")
```

- **Can compute with (any option):** `atto_interferometry.attosecond_trains.train_statistics`, `strong_field.ionization_rates.barrier_suppression_field`, `utils.E0_au_to_intensity_wcm2`
- **Validity:** `model:classical three-step return times per shot`; `function:strong_field.ionization_rates.barrier_suppression_field`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_timing_jitter_documented_spread`
- **Parameters (defaults):** ⟨I⟩ = 1.5e+14 W/cm², Ip = 15.76 eV, ω = 0.057 a.u., M = 1, shots = 384, q_min = 13, q_max = 25
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [3.1](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/01_attosecond_trains.ipynb)
