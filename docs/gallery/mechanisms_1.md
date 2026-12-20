# Mechanisms, area 1: bright squeezed vacuum

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 1 (bright squeezed vacuum), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 1: bright squeezed vacuum

(gallery-mech_schmidt_modes)=
### schmidt_modes

*Schmidt weights and modes against gain · area 1*

```{image} ../_generated/gallery/mech_schmidt_modes.svg
:alt: Schmidt weights of a double-Gaussian source at low gain (K = 2.12) and at gain G = 3 (K = 1.22; G is the leading mode's squeeze parameter r₀, and r_k = G√(λ_k/λ₀) at low gain): the photons gather in the first modes (n_k = sinh² r_k), so the photon spectrum narrows to 0.76 of its low-gain width. The joint amplitude does not depend on z, so the mode shapes are the same at every gain (overlap 1.0000).
```

Schmidt weights of a double-Gaussian source at low gain (K = 2.12) and at gain G = 3 (K = 1.22; G is the leading mode's squeeze parameter r₀, and r\_k = G√(λ\_k/λ₀) at low gain): the photons gather in the first modes (n\_k = sinh² r\_k), so the photon spectrum narrows to 0.76 of its low-gain width. The joint amplitude does not depend on z, so the mode shapes are the same at every gain (overlap 1.0000).

```python
viz.mechanism(name="schmidt_modes")
```

- **Can compute with (any option):** `bsv_source.double_gaussian_jsa`, `bsv_source.gain_dependent_modes`, `modes.temporal_schmidt_modes`, `modes.SchmidtResult.weights`, `modes.SchmidtResult.K`, `modes.SchmidtResult.left`, `hybrid.LowRankHybridState.s`
- **Validity:** `model:gain-dependent Schmidt modes from the frequency-domain Bogoliubov transfer`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_schmidt_modes_low_gain_K`
- **Parameters (defaults):** G = 3, σ_p = 1, σ_pm = 0.25, modes = 6, grid = 65, ω_max = 4, n_z = 20, photon spectrum = True, grid of the first index = none, its axis = first index
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.4](../_generated/notebooks/tutorials/00_fundamentals/04_modes.ipynb), [1.2](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/02_schmidt_modes_and_gain_narrowing.ipynb), [1.3](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/03_gain_dependent_modes_and_time_ordering.ipynb), [1.13](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/13_inverse_design.ipynb), [9.7](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/07_spatiotemporal_modes.ipynb), [9.9](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/09_hyperentanglement.ipynb)

(gallery-mech_intensity_law)=
### intensity_law

*the intensity law of a driver · area 1*

```{image} ../_generated/gallery/mech_intensity_law.svg
:alt: The intensity law of M-mode bright squeezed vacuum in units of its mean; coherent light is the line at ⟨I⟩. The gamma laws are the bright limit: the photon-number law of BSV keeps a vacuum term (g² = 1 + 2/M + 1/n̄). Badge: ! caution (law: bright limit).
```

The intensity law of M-mode bright squeezed vacuum in units of its mean; coherent light is the line at ⟨I⟩. The gamma laws are the bright limit: the photon-number law of BSV keeps a vacuum term (g² = 1 + 2/M + 1/n̄). Badge: ! caution (law: bright limit).

```python
viz.mechanism(name="intensity_law")
```

- **Can compute with (any option):** `states.intensity_distribution`, `drivers.HeavyTailDriver.amplitude_distribution`, `xray_qo.ChaoticSource`, `xray_qo.ChaoticSource.intensity_distribution`
- **Validity:** `model:bright-limit intensity law of BSV; exact for thermal and coherent light, for a heavy-tail driver's power law as the driver defines it, and for M-mode chaotic light's gamma law`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_intensity_law_second_moment`
- **Parameters (defaults):** M (the curves) = 1, 2, 4, 10, driver = bsv, M = 1, points = 600, I_max/⟨I⟩ = 12, drawn to I/⟨I⟩ = 4, drawn to P = 1.6, log = False, drawn from P = none, thermal light = False, I_th/⟨I⟩ = none
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.2](../_generated/notebooks/tutorials/00_fundamentals/02_photon_statistics.ipynb), [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [1.1](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/01_squeezed_vacuum_statistics.ipynb), [1.4](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/04_g2_conventions.ipynb), [1.6](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/06_bsv_driver_phase_space.ipynb), [1.7](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/07_intensity_ensemble.ipynb), [2.1](../_generated/notebooks/tutorials/02_quantum_hhg/01_quantum_driven_spectra.ipynb), [3.5](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/05_two_colour_interferometers.ipynb), [3.13](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/13_showcase_attosecond_metrology.ipynb), [4.7](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/07_quantum_light_drives_a_solid.ipynb), [6.3](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/03_quantum_orbits_and_caustics.ipynb), [6.7](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/07_ionization_by_quantum_light.ipynb), [6.10](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/10_relativistic_plasma_mirrors.ipynb), [6.12](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/12_showcase_electron_clamp.ipynb), [8.9](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/09_fel_photon_statistics.ipynb)

(gallery-mech_single_shots)=
### single_shots

*single-shot pulses of bright squeezed vacuum · area 1*

```{image} ../_generated/gallery/mech_single_shots.svg
:alt: 8 single shots of degenerate (single-beam) bright squeezed vacuum from the kern2026 preset (m_eff = 1.08; durations 19.9 to 39.3 fs, each 2√(2 ln 2) times the shot's rms width σ_t, not the width of its main peak), and 8 sampled waveforms of the BSV driver (M = 4 equal modes) with the same amplitude law: the energy law of its weights on the library's polynomial stand-in modes under one envelope, not Kern et al.'s temporal modes. Badge: ? validity unknown.
```

8 single shots of degenerate (single-beam) bright squeezed vacuum from the kern2026 preset (m\_eff = 1.08; durations 19.9 to 39.3 fs, each 2√(2 ln 2) times the shot's rms width σ\_t, not the width of its main peak), and 8 sampled waveforms of the BSV driver (M = 4 equal modes) with the same amplitude law: the energy law of its weights on the library's polynomial stand-in modes under one envelope, not Kern et al.'s temporal modes. Badge: ? validity unknown.

```python
viz.mechanism(name="single_shots")
```

- **Can compute with (any option):** `bsv_source.kern2026_preset`, `bsv_source.single_shot_pulse`, `drivers.BSVDriver`, `drivers.BSVDriver.sample_waveforms`, `drivers.Driver.sample_waveforms`, `drivers.ensemble_sampling.temporal_modes`
- **Validity:** `model:stochastic shots of a Gaussian source`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_single_shots_effective_mode_number`
- **Parameters (defaults):** shots = 8, seed = 7, amplitudes = degenerate, M = 4, E0 = 0.05 a.u., ω = 0.057 a.u., T = 600 a.u.
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [1.5](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/05_single_shot_pulses.ipynb)

(gallery-mech_kerr_husimi)=
### kerr_husimi

*the Husimi function before and after a Kerr medium · area 1*

```{image} ../_generated/gallery/mech_kerr_husimi.svg
:alt: Husimi histograms of single-mode BSV (r = 1.5) in the complex amplitude α, before and after the mean-field Kerr map α → α exp(iγ|α|²) at γ⟨I⟩ = 0.03; the cubic fit of the conditional mean, Im α ≈ c₁ Re α + c₃ (Re α)³, gives c₃/γ = 1.01 and R² = 0.998 (in the quadrature x = √2 Re α, c₃ halves). Badge: ! caution (brightness of the light (mean-field map): dim, n̄ = 4.5 below 20).
```

Husimi histograms of single-mode BSV (r = 1.5) in the complex amplitude α, before and after the mean-field Kerr map α → α exp(iγ\|α\|²) at γ⟨I⟩ = 0.03; the cubic fit of the conditional mean, Im α ≈ c₁ Re α + c₃ (Re α)³, gives c₃/γ = 1.01 and R² = 0.998 (in the quadrature x = √2 Re α, c₃ halves). Badge: ! caution (brightness of the light (mean-field map): dim, n̄ = 4.5 below 20).

```python
viz.mechanism(name="kerr_husimi")
```

- **Can compute with (any option):** `kerr_bsv.sample_bsv_husimi`, `kerr_bsv.kerr_map_ensemble`, `kerr_bsv.husimi_s_shape`
- **Validity:** `model:mean-field Kerr map (bright light)`; `function:kerr_bsv.husimi_s_shape`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_kerr_husimi_cubic_coefficient`
- **Parameters (defaults):** r = 1.5, γ⟨I⟩ = 0.03, samples = 1e+05, seed = 3
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [1.8](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/08_kerr_nongaussianity.ipynb)

(gallery-mech_floquet_tongue)=
### floquet_tongue

*the instability tongue of a photonic time crystal · area 1*

```{image} ../_generated/gallery/mech_floquet_tongue.svg
:alt: The first instability tongue of a photonic time crystal whose index is modulated as n(t) = n₀(1 + 2δ cos Ωt), Ω = 2: the amplitude growth rate over frequency and depth, centred at ω = Ω/2, and at δ = 0.05 the first-order rate (κ = δΩ/2 at the centre) against the exact numeric Floquet rate at 5 frequencies.
```

The first instability tongue of a photonic time crystal whose index is modulated as n(t) = n₀(1 + 2δ cos Ωt), Ω = 2: the amplitude growth rate over frequency and depth, centred at ω = Ω/2, and at δ = 0.05 the first-order rate (κ = δΩ/2 at the centre) against the exact numeric Floquet rate at 5 frequencies.

```python
viz.mechanism(name="floquet_tongue")
```

- **Can compute with (any option):** `photonic_time_crystal.floquet_band_structure`, `photonic_time_crystal.ptc_bands_general`
- **Validity:** `model:first-order tongue`; `function:photonic_time_crystal.ptc_bands_general`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_floquet_tongue_centre_rate`
- **Parameters (defaults):** δ = 0.05, Ω = 2, exact points = 5
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [1.10](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/10_photonic_time_crystals.ipynb)
