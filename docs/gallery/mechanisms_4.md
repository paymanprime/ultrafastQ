# Mechanisms, area 4: solids and quantum materials

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 4 (solids and quantum materials), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 4: solids and quantum materials

(gallery-mech_band_transitions)=
### band_transitions

*bands along the driven path · area 4*

```{image} ../_generated/gallery/mech_band_transitions.svg
:alt: The bands of hBN along its high-symmetry path, the zone with the path of an electron driven from a band edge by a 4-cycle pulse (E0 = 0.005 a.u., ω = 0.014 a.u.), and the transition energy along that path. Badge: ? validity unknown.
```

The bands of hBN along its high-symmetry path, the zone with the path of an electron driven from a band edge by a 4-cycle pulse (E0 = 0.005 a.u., ω = 0.014 a.u.), and the transition energy along that path. Badge: ? validity unknown.

```python
viz.mechanism(name="band_transitions")
```

- **Can compute with (any option):** `solids.material`, `solids.high_symmetry_path`, `solids.brillouin_zone`, `solids.driven_path`, `solids.TightBinding.bands`, `solids.BandModel.at`, `solids.ParabolicTwoBand.bands`, `solids.Supercell.H0`, `solids.BandShifted.bands`, `media.BlochSolid.current`, `strong_field.photoelectron_spectra.sin2_field`
- **Validity:** `model:tight-binding bands, field-free drift`; `function:solids.driven_path`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_band_transitions_hbn_gap`
- **Parameters (defaults):** material = hBN, E0 = 0.005 a.u., ω = 0.014 a.u., cycles = 4, n_t = 400, path points = 200, k_max = 0.5
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [4.1](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/01_tight_binding_bands.ipynb), [4.2](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/02_sbe_two_gauges.ipynb), [4.3](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/03_intraband_interband_zno.ipynb), [4.4](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/04_published_materials.ipynb), [4.5](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/05_dephasing.ipynb), [4.7](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/07_quantum_light_drives_a_solid.ipynb), [4.12](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/12_showcase_solid_clamp.ipynb)

(gallery-mech_brillouin_zone)=
### brillouin_zone

*the Brillouin zone and its path · area 4*

```{image} ../_generated/gallery/mech_brillouin_zone.svg
:alt: The Brillouin zone of hBN (hexagonal lattice) with its high-symmetry points and path, and the band gap over a Monkhorst–Pack grid folded into it: smallest 3.97 eV.
```

The Brillouin zone of hBN (hexagonal lattice) with its high-symmetry points and path, and the band gap over a Monkhorst–Pack grid folded into it: smallest 3.97 eV.

```python
viz.mechanism(name="brillouin_zone")
```

- **Can compute with (any option):** `solids.material`, `solids.brillouin_zone`, `solids.high_symmetry_path`, `solids.monkhorst_pack`, `solids.TightBinding.bands`, `solids.WannierGrid.k`, `solids.WannierGrid.vectors`
- **Validity:** `model:Wigner–Seitz cell of the reciprocal lattice`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_brillouin_zone_gap_minimum`
- **Parameters (defaults):** material = hBN, grid = 24
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [4.4](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/04_published_materials.ipynb), [4.9](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/09_chern_insulators.ipynb)

(gallery-mech_lattice)=
### lattice

*a lattice: sites, bonds and topology · area 4*

```{image} ../_generated/gallery/mech_lattice.svg
:alt: An SSH chain of 20 sites with intracell hopping 0.06 and intercell 0.1 a.u.: topological, winding 1, with 2 in-gap edge states in the open chain's spectrum.
```

An SSH chain of 20 sites with intracell hopping 0.06 and intercell 0.1 a.u.: topological, winding 1, with 2 in-gap edge states in the open chain's spectrum.

```python
viz.mechanism(name="lattice")
```

- **Can compute with (any option):** `media.SSHChain`, `media.SSHChain.positions`, `media.SSHChain.bonds`, `media.SSHChain.edge_states`, `solids.TightBinding.hoppings`, `solids.chern_number`, `solids.zak_phase`, `solids.haldane`, `solids.qi_wu_zhang`, `solids.kane_mele`, `solids.rice_mele`
- **Validity:** `model:tight binding`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_lattice_ssh_and_chern`
- **Parameters (defaults):** model = ssh
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [4.1](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/01_tight_binding_bands.ipynb), [4.5](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/05_dephasing.ipynb), [4.8](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/08_topological_chains.ipynb), [4.9](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/09_chern_insulators.ipynb)

(gallery-mech_hubbard_doublon)=
### hubbard_doublon

*a Hubbard ring and its doublons · area 4*

```{image} ../_generated/gallery/mech_hubbard_doublon.svg
:alt: A half-filled Hubbard ring of 4 sites with periodic boundaries (t₀ = 0.71 eV, U = 7.07 eV) and the doublon density of its exact ground state, ⟨D⟩ = 0.093; an uncorrelated state has ¼ per site. At U = 0 a ring of 4 sites is an open shell (a degenerate ground state), so ⟨D⟩ does not tend to L/4 = 1 as U → 0. Badge: ? validity unknown.
```

A half-filled Hubbard ring of 4 sites with periodic boundaries (t₀ = 0.71 eV, U = 7.07 eV) and the doublon density of its exact ground state, ⟨D⟩ = 0.093; an uncorrelated state has ¼ per site. At U = 0 a ring of 4 sites is an open shell (a degenerate ground state), so ⟨D⟩ does not tend to L/4 = 1 as U → 0. Badge: ? validity unknown.

```python
viz.mechanism(name="hubbard_doublon")
```

- **Can compute with (any option):** `theory.hubbard_hhg.HubbardHHG`, `theory.hubbard_hhg.HubbardHHG.ground_state`, `theory.hubbard_hhg.doublon_density`
- **Validity:** `model:exact diagonalization of the periodic ring`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_hubbard_doublon_closed_shell`
- **Parameters (defaults):** L = 4, U = 7.075 eV
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [4.11](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/11_correlated_electrons.ipynb)

(gallery-mech_exciton_levels)=
### exciton_levels

*exciton levels below the gap · area 4*

```{image} ../_generated/gallery/mech_exciton_levels.svg
:alt: The 5 lowest exciton levels of a two-dimensional two-band semiconductor below its gap (2.72 eV), bright ones absorbed from the ground state, and the electron–hole attraction −V(r); 1s binding 0.838 eV from the gap (2-D hydrogen: 4Ry* = 0.85 eV). The grid's own continuum starts 68 meV above the gap (the kinetic energy of its points nearest k = 0). The dotted lines are the 1s and 2s of 2-D hydrogen; the box puts its 1s 1.5 % and its 2s 54 % from them (a larger state needs a finer momentum spacing). Badge: ! caution (the 2s level: box-limited, 54 % from 2-D hydrogen).
```

The 5 lowest exciton levels of a two-dimensional two-band semiconductor below its gap (2.72 eV), bright ones absorbed from the ground state, and the electron–hole attraction −V(r); 1s binding 0.838 eV from the gap (2-D hydrogen: 4Ry\* = 0.85 eV). The grid's own continuum starts 68 meV above the gap (the kinetic energy of its points nearest k = 0). The dotted lines are the 1s and 2s of 2-D hydrogen; the box puts its 1s 1.5 % and its 2s 54 % from them (a larger state needs a finer momentum spacing). Badge: ! caution (the 2s level: box-limited, 54 % from 2-D hydrogen).

```python
viz.mechanism(name="exciton_levels")
```

- **Can compute with (any option):** `solids.coulomb_2d`, `solids.ParabolicTwoBand`, `solids.BoxKernel`, `solids.wannier_equation`, `solids.Interaction.potential`, `solids.LatticeKernel.values`
- **Validity:** `model:box-limited Wannier equation`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_exciton_levels_2d_hydrogen`
- **Parameters (defaults):** gap = 2.721 eV, m_e = 0.5, m_h = 0.5, ε = 4, grid = 48, k_max = 1.2 1/bohr, states = 6
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [4.6](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/06_excitons.ipynb)

(gallery-mech_selection_rules)=
### selection_rules

*harmonic selection rules of a dynamical symmetry · area 4*

```{image} ../_generated/gallery/mech_selection_rules.svg
:alt: The harmonic orders 1–16 of 1ω (+) + 2ω (−): allowed 1, 2, 4, 5, 7, 8, 10, 11, 13, 14… with their helicity, forbidden 3, 6, 9, 12, 15 struck through.
```

The harmonic orders 1–16 of 1ω (+) + 2ω (−): allowed 1, 2, 4, 5, 7, 8, 10, 11, 13, 14… with their helicity, forbidden 3, 6, 9, 12, 15 struck through.

```python
viz.mechanism(name="selection_rules")
```

- **Can compute with (any option):** `symmetry.FieldComponent`, `symmetry.symmetry_from_field`, `symmetry.selection_rules`
- **Validity:** `model:exact selection rules of the dynamical symmetry`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_selection_rules_circular_in_cn`
- **Parameters (defaults):** colours (harmonic, helicity) = ((1, 1), (2, -1)), crystal order = none, q_max = 16
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [4.4](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/04_published_materials.ipynb), [4.10](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/10_forbidden_harmonics.ipynb), [9.1](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/01_dynamical_symmetry.ipynb), [9.2](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/02_bicircular_fields.ipynb), [9.4](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/04_chiral_media.ipynb), [9.10](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/10_squeezed_forbidden_geometry.ipynb), [9.12](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/12_noise_and_inversion_symmetry.ipynb), [9.13](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/13_designing_with_selection_rules.ipynb)

(gallery-mech_dielectric)=
### dielectric

*a dielectric function · area 4*

```{image} ../_generated/gallery/mech_dielectric.svg
:alt: The refractive index of LiNbO3 (congruent), ordinary ray from its Sellmeier fit over 0.4–5 µm. Badge: ? validity unknown.
```

The refractive index of LiNbO3 (congruent), ordinary ray from its Sellmeier fit over 0.4–5 µm. Badge: ? validity unknown.

```python
viz.mechanism(name="dielectric")
```

- **Can compute with (any option):** `solids.material`, `solids.Material.meta`, `solids.Sellmeier.index`, `solids.LorentzPoles.epsilon`, `solids.TaucLorentz.epsilon1`, `solids.TaucLorentz.epsilon2`
- **Validity:** `model:the dielectric model as fitted`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_dielectric_static_limit`
- **Parameters (defaults):** material = LiNbO3:o-Sellmeier
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [5.4](../_generated/notebooks/tutorials/05_propagation_and_decoherence/04_uppe_thick_crystals.ipynb)
