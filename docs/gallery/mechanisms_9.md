# Mechanisms, area 9: structured and chiral fields

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 9 (structured and chiral fields), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 9: structured and chiral fields

(gallery-mech_bicircular_rosette)=
### bicircular_rosette

*the bicircular rosette and its harmonics · area 9*

```{image} ../_generated/gallery/mech_bicircular_rosette.svg
:alt: The bicircular field of counter-rotating ω and 2ω components (E₂/E₁ = 1, relative phase 0 rad) traced over one period in the middle of a 6-cycle pulse: a three-lobed rosette whose field at t₁, t₁ + T/3 and t₁ + 2T/3 is the same vector turned by 120° (to 4e-15 of its peak over the period); its dynamical symmetry allows the orders 3n ± 1, with the helicity of ω for 3n + 1 and of 2ω for 3n − 1, and forbids 3n.
```

The bicircular field of counter-rotating ω and 2ω components (E₂/E₁ = 1, relative phase 0 rad) traced over one period in the middle of a 6-cycle pulse: a three-lobed rosette whose field at t₁, t₁ + T/3 and t₁ + 2T/3 is the same vector turned by 120° (to 4e-15 of its peak over the period); its dynamical symmetry allows the orders 3n ± 1, with the helicity of ω for 3n + 1 and of 2ω for 3n − 1, and forbids 3n.

```python
viz.mechanism(name="bicircular_rosette")
```

- **Can compute with (any option):** `media.BicircularDriver`, `media.BicircularDriver.classical_field`, `structured_light.bicircular_allowed_harmonics`
- **Validity:** `function:media.BicircularDriver.classical_field`; `model:the selection rule of the threefold dynamical symmetry (counter-rotating ω, 2ω)`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_bicircular_rosette_symmetry_and_orders`
- **Parameters (defaults):** E₁ = 0.04 a.u., E₂ = 0.04 a.u., E₂/E₁ = 1, ω = 0.057 a.u., relative phase = 0 rad, cycles = 6, envelope = flat, ramp = 2 cycles, helicities = 1, −1, orders to = 13, samples = 361
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [4.10](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/10_forbidden_harmonics.ipynb), [9.2](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/02_bicircular_fields.ipynb), [9.11](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/11_bicircular_quantum_leakage.ipynb)

(gallery-mech_oam_conservation)=
### oam_conservation

*orbital angular momentum of harmonics · area 9*

```{image} ../_generated/gallery/mech_oam_conservation.svg
:alt: Orbital angular momentum of harmonics from a coherent ℓ = +1 vortex (n̄ = 36) with BSV in ℓ = -1 (n̄ = 9): a single vortex hands each harmonic q the charge qℓ (conservation of OAM over the q absorbed photons), and two modes give harmonic 3 a comb over the photon partitions L = Σ n_m ℓ_m, weighed with the normally ordered moments of the driver's state, beside the comb of a coherent second mode of the same n̄₂ (grey).
```

Orbital angular momentum of harmonics from a coherent ℓ = +1 vortex (n̄ = 36) with BSV in ℓ = -1 (n̄ = 9): a single vortex hands each harmonic q the charge qℓ (conservation of OAM over the q absorbed photons), and two modes give harmonic 3 a comb over the photon partitions L = Σ n\_m ℓ\_m, weighed with the normally ordered moments of the driver's state, beside the comb of a coherent second mode of the same n̄₂ (grey).

```python
viz.mechanism(name="oam_conservation")
```

- **Can compute with (any option):** `structured_light.harmonic_oam_spectrum`, `structured_light.vortex_hhg_oam`, `structured_light.coherent_vortex_state`, `gaussian_multimode.squeezer_symplectic`, `gaussian_multimode.MultimodeGaussianState.vacuum`, `gaussian_multimode.MultimodeGaussianState.apply_symplectic`, `gaussian_multimode.MultimodeGaussianState.displace`, `gaussian_multimode.MultimodeGaussianState.mean_photon_numbers`
- **Validity:** `model:lowest-order q-photon process, normally ordered moments of the driver's Gaussian state`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_oam_conservation_single_vortex`
- **Parameters (defaults):** ℓ of the modes = 1, −1, harmonic q = 3, n̄₁ = 36, n̄₂ = 9, second mode = bsv, single-vortex orders = 3, 5, 7
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [9.5](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/05_vortex_beams_oam.ipynb)

(gallery-mech_polarization_map)=
### polarization_map

*the polarization across a vector beam · area 9*

```{image} ../_generated/gallery/mech_polarization_map.svg
:alt: The local polarization of a radial vector beam (σ = +1 in ℓ = -1 and σ = -1 in ℓ = +1, equal weights, in phase), as ellipses on the beam's intensity across ±2 w₀, linear everywhere: orientation ½ atan2(s₂, s₁) and ellipticity ½ asin(s₃/|s|) from the local Stokes parameters (degree of polarization 1 wherever drawn); the grid's Riemann sum holds 99.90 % of the beam's S₀.
```

The local polarization of a radial vector beam (σ = +1 in ℓ = -1 and σ = -1 in ℓ = +1, equal weights, in phase), as ellipses on the beam's intensity across ±2 w₀, linear everywhere: orientation ½ atan2(s₂, s₁) and ellipticity ½ asin(s₃/\|s\|) from the local Stokes parameters (degree of polarization 1 wherever drawn); the grid's Riemann sum holds 99.90 % of the beam's S₀.

```python
viz.mechanism(name="polarization_map")
```

- **Can compute with (any option):** `structured_light.stokes_map`, `structured_light.vector_beam_stokes`, `structured_light.vector_beam_decomposition`
- **Validity:** `function:structured_light.stokes_map`; `model:paraxial Laguerre–Gauss modes at the waist`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_polarization_map_integrates_to_the_modes`
- **Parameters (defaults):** beam = radial, ℓ of (H, V) = 1, −1, half-width = 2 w₀, w₀ = 1, map points per axis = 81, ellipses per axis = 11, drawn above intensity = 0.08
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [9.6](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/06_vector_beams.ipynb)
