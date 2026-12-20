# Mechanisms, area 10: atoms and molecules

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 10 (atoms and molecules), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 10: atoms and molecules

(gallery-mech_orbitals)=
### orbitals

*radial orbitals and partial waves · area 10*

```{image} ../_generated/gallery/mech_orbitals.svg
:alt: Hydrogen (Coulomb, Z = 1) on the graded FE-DVR grid (485 points to 80 bohr): its bound radial orbitals up to n = 3 with their energies (the active 1s at -13.61 eV), the energy-normalized continuum partial waves at 13.6 eV on the same points, and the Coulomb phases σ_l with the short-range phase shifts δ_l against energy.
```

Hydrogen (Coulomb, Z = 1) on the graded FE-DVR grid (485 points to 80 bohr): its bound radial orbitals up to n = 3 with their energies (the active 1s at -13.61 eV), the energy-normalized continuum partial waves at 13.6 eV on the same points, and the Coulomb phases σ\_l with the short-range phase shifts δ\_l against energy.

```python
viz.mechanism(name="orbitals")
```

- **Can compute with (any option):** `tdse3d.Coulomb`, `tdse3d.TongLin`, `tdse3d.FEDVRGrid`, `tdse3d.graded_elements`, `tdse3d.fedvr_bound_states`, `tdse3d.scattering_state`, `tdse3d.continuum.ScatteringState.u`, `tdse3d.continuum.asymptotic_charge`, `tdse3d.coulomb_phase`, `tdse3d.phase_shifts`, `tdse3d.molecular.molecular_bound_states`, `tdse3d.molecular.H2PLUS_R2`
- **Validity:** `model:FE-DVR grid (graded elements); uniform-grid levels of heavy atoms are not converged`; `function:tdse3d.scattering_state`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_orbitals_hydrogen_levels_and_coulomb_phase`
- **Parameters (defaults):** potential = none, atom = H, R = 2 bohr, molecular partial waves up to = 20, molecular radial step = 0.025 bohr, r_max = 80 bohr, n up to = 3, l up to = 2, drawn to = 30 bohr, E = 13.61 eV, continuum l up to = 1, waves drawn to = 30 bohr, phases from = 2.721 eV, phases to = 54.42 eV, phase energies = 10
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [10.1](../_generated/notebooks/tutorials/10_atoms_and_molecules/01_hydrogen_ground_state.ipynb), [10.3](../_generated/notebooks/tutorials/10_atoms_and_molecules/03_photoelectrons_in_3d.ipynb), [10.4](../_generated/notebooks/tutorials/10_atoms_and_molecules/04_noble_gases_sae.ipynb)

(gallery-mech_tdcis_channels)=
### tdcis_channels

*holes and ionization channels · area 10*

```{image} ../_generated/gallery/mech_tdcis_channels.svg
:alt: TDCIS of Ar on its Hartree–Fock ground state: the active holes 3p⁻¹, 3s⁻¹ at their Koopmans energies (the thresholds of the channels; measured values beside them), and the particle partial waves kept in each of the 3 channels up to l = 3, those one photon reaches (l_hole ± 1) marked.
```

TDCIS of Ar on its Hartree–Fock ground state: the active holes 3p⁻¹, 3s⁻¹ at their Koopmans energies (the thresholds of the channels; measured values beside them), and the particle partial waves kept in each of the 3 channels up to l = 3, those one photon reaches (l\_hole ± 1) marked.

```python
viz.mechanism(name="tdcis_channels")
```

- **Can compute with (any option):** `manybody.hartree_fock`, `manybody.TDCIS`
- **Validity:** `function:manybody.hartree_fock`; `model:TDCIS with Koopmans holes`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_tdcis_channels_argon_holes`
- **Parameters (defaults):** atom = Ar, holes = none, l_max = 3, r_max = 25 bohr, FE-DVR order = 8
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [10.8](../_generated/notebooks/tutorials/10_atoms_and_molecules/08_tdcis_giant_resonance.ipynb), [10.9](../_generated/notebooks/tutorials/10_atoms_and_molecules/09_circular_fields_bell_test.ipynb), [10.10](../_generated/notebooks/tutorials/10_atoms_and_molecules/10_ionic_coherence_krypton.ipynb)

(gallery-mech_two_centre)=
### two_centre

*two-centre interference · area 10*

```{image} ../_generated/gallery/mech_two_centre.svg
:alt: Two-centre interference in an LCAO diatomic (Ip = 30.00 eV, R = 2 bohr, σ_g, its axis along the polarization): the recombination dipole over the one-centre dipole against the momentum of the returning electron, and both against the harmonic order at ω = 0.0285 a.u., with the predicted spectral minimum as a bracket, from H43.3 if the electron returns with Ω = k²/2 to H82.0 if with Ω = Ip + k²/2, and the cutoff H136.2 at 1e+14 W/cm².
```

Two-centre interference in an LCAO diatomic (Ip = 30.00 eV, R = 2 bohr, σ\_g, its axis along the polarization): the recombination dipole over the one-centre dipole against the momentum of the returning electron, and both against the harmonic order at ω = 0.0285 a.u., with the predicted spectral minimum as a bracket, from H43.3 if the electron returns with Ω = k²/2 to H82.0 if with Ω = Ip + k²/2, and the cutoff H136.2 at 1e+14 W/cm².

```python
viz.mechanism(name="two_centre")
```

- **Can compute with (any option):** `tdse3d.molecular.H2PLUS_R2`, `tdse3d.molecular.molecular_bound_states`, `utils.intensity_wcm2_to_E0_au`, `semiclassical.LCAODiatomic`, `semiclassical.GaussianBound`, `semiclassical.Hydrogenic1s`, `semiclassical.cutoff_energy`, `semiclassical.LCAODiatomic.dipole`, `semiclassical.GaussianBound.dipole`, `semiclassical.Hydrogenic1s.dipole`, `semiclassical.LCAODiatomic.interference_minimum_energy`, `semiclassical.saddle_point_spectrum`
- **Validity:** `function:semiclassical.cutoff_energy`; `model:two-centre LCAO recombination with plane waves`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_two_centre_factor_and_minimum`
- **Parameters (defaults):** Ip = none, R = 2 bohr, σ_g = True, bound state = gaussian, ω = 0.0285 a.u., I = 1e+14 W/cm², momenta = 400, stationary-phase spectrum = False
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [10.12](../_generated/notebooks/tutorials/10_atoms_and_molecules/12_h2plus_partial_waves.ipynb), [10.13](../_generated/notebooks/tutorials/10_atoms_and_molecules/13_molecules_pyscf.ipynb), [10.15](../_generated/notebooks/tutorials/10_atoms_and_molecules/15_showcase_two_centre_minimum.ipynb)

(gallery-mech_vibronic_surfaces)=
### vibronic_surfaces

*vibronic surfaces and their intersection · area 10*

```{image} ../_generated/gallery/mech_vibronic_surfaces.svg
:alt: A vibronic-coupling model of 2 states and 2 modes: the gap between the adiabatic surfaces 1 and 2 over modes 1 (tuning) and 2 (coupling), which closes at the conical intersection q = (1.243, 0.000), located off the grid from the model, and a cut through it, where no coupling acts and the surfaces follow the diabatic potentials.
```

A vibronic-coupling model of 2 states and 2 modes: the gap between the adiabatic surfaces 1 and 2 over modes 1 (tuning) and 2 (coupling), which closes at the conical intersection q = (1.243, 0.000), located off the grid from the model, and a cut through it, where no coupling acts and the surfaces follow the diabatic potentials.

```python
viz.mechanism(name="vibronic_surfaces")
```

- **Can compute with (any option):** `manybody.VibronicModel`, `manybody.VibronicModel.adiabatic`, `manybody.VibronicModel.potential`
- **Validity:** `model:quadratic vibronic-coupling model (Köppel, Domcke and Cederbaum 1984)`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_vibronic_surfaces_two_state_closed_form`
- **Parameters (defaults):** E_I = 0, 0.5007 eV, ω_k = 0.1007, 0.08163 eV, κ (tuning) = 0.2014, −0.2014 eV, λ (coupling) = 0.1088 eV, modes drawn (0-based) = 0, 1, surfaces (0-based) = 0, 1, q up to = 4.5, grid points per mode = 41
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [10.14](../_generated/notebooks/tutorials/10_atoms_and_molecules/14_vibronic_silane.ipynb)

(gallery-mech_nondipole_momentum)=
### nondipole_momentum

*nondipole photoelectron momentum · area 10*

```{image} ../_generated/gallery/mech_nondipole_momentum.svg
:alt: The photoelectron's longitudinal momentum beyond the dipole approximation for Ip = 13.61 eV in a circular sin² pulse (ω = 0.0228 a.u., |A| = 2.408 a.u., γ = 0.43): the maximum of the nondipole SFA distribution at 9 transverse momenta, the radial peak |A| among them, against the light-front ridge p⊥²/2c + Ip/3c, which it follows near the radial peak; its offset there comes mostly from the prefactor (about −2F/κ³ Ip/3c), and beyond |A| it falls as −(p⊥ − |A|)²/Ip.
```

The photoelectron's longitudinal momentum beyond the dipole approximation for Ip = 13.61 eV in a circular sin² pulse (ω = 0.0228 a.u., \|A\| = 2.408 a.u., γ = 0.43): the maximum of the nondipole SFA distribution at 9 transverse momenta, the radial peak \|A\| among them, against the light-front ridge p⊥²/2c + Ip/3c, which it follows near the radial peak; its offset there comes mostly from the prefactor (about −2F/κ³ Ip/3c), and beyond \|A\| it falls as −(p⊥ − \|A\|)²/Ip.

```python
viz.mechanism(name="nondipole_momentum")
```

- **Can compute with (any option):** `strong_field.nondipole.C_LIGHT`, `utils.intensity_wcm2_to_E0_au`, `strong_field.nondipole.PlaneWavePulse.sin2`, `strong_field.nondipole.PlaneWavePulse`, `strong_field.nondipole.PlaneWavePulse.peak_vector_potential`, `strong_field.nondipole.PlaneWavePulse.peak_field`, `semiclassical.qadk.keldysh_parameter`, `strong_field.nondipole.longitudinal_peak`, `strong_field.nondipole.light_front_ridge`, `strong_field.nondipole.momentum_distribution`, `strong_field.nondipole.linear_offset_exponent`, `strong_field.nondipole.prefactor_shift`, `strong_field.nondipole.PlaneWavePulse.window`, `strong_field.nondipole.PlaneWavePulse.vector_potential`
- **Validity:** `function:semiclassical.qadk.keldysh_parameter`; `model:nondipole SFA to first order in 1/c; the ridge holds near the radial peak`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_nondipole_momentum_peak_near_the_ridge`
- **Parameters (defaults):** Ip = 13.61 eV, ω = 0.0228 a.u., I = 2e+14 W/cm², cycles = 6, ε = 1, transverse momenta = 8, p⊥ from (× |A|) = 0.6, p⊥ to (× |A|) = 1.4, p_E to (× A0) = 1, distribution map = False
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [10.6](../_generated/notebooks/tutorials/10_atoms_and_molecules/06_nondipole_photon_momentum.ipynb)

(gallery-mech_hf_orbitals)=
### hf_orbitals

*Hartree–Fock orbitals · area 10*

```{image} ../_generated/gallery/mech_hf_orbitals.svg
:alt: The closed-shell Hartree–Fock ground state of He on its FE-DVR grid (251 points): its radial orbital P_1s(r) with its energy and occupation; total energy -2.86168000 Ha, virial ratio 2.0000000 (Saito's reference energy is given to 10⁻⁹ Ha).
```

The closed-shell Hartree–Fock ground state of He on its FE-DVR grid (251 points): its radial orbital P\_1s(r) with its energy and occupation; total energy -2.86168000 Ha, virial ratio 2.0000000 (Saito's reference energy is given to 10⁻⁹ Ha).

```python
viz.mechanism(name="hf_orbitals")
```

- **Can compute with (any option):** `manybody.hartree_fock`, `manybody.HFAtom.summary`, `manybody.HFAtom.radial_function`
- **Validity:** `function:manybody.HFAtom.summary`; `function:manybody.hartree_fock`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_hf_orbitals_saito_and_virial`
- **Parameters (defaults):** atom = He, r_max = 25 bohr, FE-DVR order = 8, drawn from = 0.01 bohr, drawn to = 12 bohr
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [10.4](../_generated/notebooks/tutorials/10_atoms_and_molecules/04_noble_gases_sae.ipynb), [10.7](../_generated/notebooks/tutorials/10_atoms_and_molecules/07_atomic_hartree_fock.ipynb), [10.11](../_generated/notebooks/tutorials/10_atoms_and_molecules/11_tdcasscf.ipynb)
