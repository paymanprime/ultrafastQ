# Mechanisms, area 6: strong-field quantum optics

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 6 (strong-field quantum optics), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 6: strong-field quantum optics

(gallery-mech_three_step)=
### three_step

*the three-step model · area 6*

```{image} ../_generated/gallery/mech_three_step.svg
:alt: The three-step model at 1.5e+14 W/cm² and ω = 0.057 a.u. on Ip = 15.76 eV: the potential bent by the peak field with the tunnel exit 6.5 a.u. from the nucleus against the field, where the bound level meets the barrier (7.94 a.u. in parabolic coordinates), the return energies of 200 classical trajectories against their birth phase with the maximum 3.174 U_p on that grid against the cutoff law Ip + 3.17 Up = 44.12 eV, and 16 of the paths coloured by their return energy; Keldysh γ = 0.938. Badge: ! caution (Keldysh γ = 0.938).
```

The three-step model at 1.5e+14 W/cm² and ω = 0.057 a.u. on Ip = 15.76 eV: the potential bent by the peak field with the tunnel exit 6.5 a.u. from the nucleus against the field, where the bound level meets the barrier (7.94 a.u. in parabolic coordinates), the return energies of 200 classical trajectories against their birth phase with the maximum 3.174 U\_p on that grid against the cutoff law Ip + 3.17 Up = 44.12 eV, and 16 of the paths coloured by their return energy; Keldysh γ = 0.938. Badge: ! caution (Keldysh γ = 0.938).

```python
viz.mechanism(name="three_step")
```

- **Can compute with (any option):** `utils.intensity_wcm2_to_E0_au`, `semiclassical.ponderomotive_energy`, `semiclassical.classical_trajectories`, `semiclassical.cutoff_energy`, `semiclassical.qadk.keldysh_parameter`, `strong_field.barrier_suppression_field`, `strong_field.orbits.parabolic_exit`, `strong_field.orbits.field_bent_potential`, `semiclassical.classical_paths`
- **Validity:** `function:semiclassical.qadk.keldysh_parameter`; `function:strong_field.barrier_suppression_field`; `model:classical three-step model, monochromatic field, no Coulomb force`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_three_step_cutoff`
- **Parameters (defaults):** I = 1.5e+14 W/cm², ω = 0.057 a.u., Ip = 15.76 eV, Z = 1, a = 0 a.u., birth phases = 200, steps per trajectory = 2000, paths drawn = 16, path samples = 96
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.1](../_generated/notebooks/tutorials/00_fundamentals/01_getting_started.ipynb), [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [2.1](../_generated/notebooks/tutorials/02_quantum_hhg/01_quantum_driven_spectra.ipynb), [3.1](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/01_attosecond_trains.ipynb), [6.1](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/01_three_step_model.ipynb), [6.6](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/06_tdse1d_atom.ipynb), [10.2](../_generated/notebooks/tutorials/10_atoms_and_molecules/02_hhg_in_3d.ipynb)

(gallery-mech_quantum_orbits)=
### quantum_orbits

*short and long quantum orbits · area 6*

```{image} ../_generated/gallery/mech_quantum_orbits.svg
:alt: Short and long quantum orbits of Lewenstein's SFA at 1e+14 W/cm², ω = 0.057 a.u., Ip = 13.61 eV: their birth and return times against the harmonic order and their complex parts; the two saddles come closest at q = 23.30, at the quantum cutoff Re q_c = 23.292 of complex_cutoff, beyond the classical 20.97; 100 % of the plateau orders converged. Badge: ! caution (U_p/ω: 3.85, not ≫ 1).
```

Short and long quantum orbits of Lewenstein's SFA at 1e+14 W/cm², ω = 0.057 a.u., Ip = 13.61 eV: their birth and return times against the harmonic order and their complex parts; the two saddles come closest at q = 23.30, at the quantum cutoff Re q\_c = 23.292 of complex\_cutoff, beyond the classical 20.97; 100 % of the plateau orders converged. Badge: ! caution (U\_p/ω: 3.85, not ≫ 1).

```python
viz.mechanism(name="quantum_orbits")
```

- **Can compute with (any option):** `utils.intensity_wcm2_to_E0_au`, `semiclassical.ponderomotive_energy`, `semiclassical.classical_return_map`, `semiclassical.complex_cutoff`, `semiclassical.pair_orbits`, `semiclassical.cutoff_energy`
- **Validity:** `function:semiclassical.pair_orbits`; `model:stationary phase of the SFA; U_p/ω ≫ 1`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_quantum_orbits_closest_at_the_quantum_cutoff`
- **Parameters (defaults):** I = 1e+14 W/cm², ω = 0.057 a.u., Ip = 13.61 eV, from return energy = 0.6 U_p, orders beyond Re q_c = 5
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [6.3](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/03_quantum_orbits_and_caustics.ipynb)

(gallery-mech_coulomb_orbits)=
### coulomb_orbits

*final momenta with and without the Coulomb tail · area 6*

```{image} ../_generated/gallery/mech_coulomb_orbits.svg
:alt: Semiclassical two-step orbits (187 of 200 drawn, seed 1; 13 end bound) for Ip = 13.61 eV in a 4-cycle sin² pulse of 1e+14 W/cm² at ω = 0.0285 a.u.: the final momentum along the field against the birth time with the Coulomb tail of charge 1 and without it, from the same births (without it the drift law p = v₀ − A(t₀) holds), and the momentum the ion's field adds to each orbit, 3 of them beyond the drawn range (hard recollisions). The dots are samples, with birth times drawn in proportion to √w, not the yield. Final states only: the library returns no paths.
```

Semiclassical two-step orbits (187 of 200 drawn, seed 1; 13 end bound) for Ip = 13.61 eV in a 4-cycle sin² pulse of 1e+14 W/cm² at ω = 0.0285 a.u.: the final momentum along the field against the birth time with the Coulomb tail of charge 1 and without it, from the same births (without it the drift law p = v₀ − A(t₀) holds), and the momentum the ion's field adds to each orbit, 3 of them beyond the drawn range (hard recollisions). The dots are samples, with birth times drawn in proportion to √w, not the yield. Final states only: the library returns no paths.

```python
viz.mechanism(name="coulomb_orbits")
```

- **Can compute with (any option):** `utils.intensity_wcm2_to_E0_au`, `strong_field.orbits.Sin2Pulse`, `strong_field.orbits.Sin2Pulse.t_end`, `strong_field.orbits.Sin2Pulse.Az`, `strong_field.orbits.scts_ensemble`, `strong_field.orbits.coulomb_potential`, `semiclassical.qadk.keldysh_parameter`
- **Validity:** `function:semiclassical.qadk.keldysh_parameter`; `model:semiclassical two-step model (Shvetsov-Shilovski et al. 2016), a sample of orbits`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_coulomb_orbits_free_drift`
- **Parameters (defaults):** I = 1e+14 W/cm², ω = 0.0285 a.u., Ip = 13.61 eV, Z = 1, cycles = 4, orbits = 200, seed = 1
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [6.5](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/05_coulomb_orbits.ipynb)

(gallery-mech_depletion)=
### depletion

*ground-state depletion in a pulse · area 6*

```{image} ../_generated/gallery/mech_depletion.svg
:alt: Ground-state depletion of Ip = 13.61 eV in a 4-cycle sin² pulse of 3e+14 W/cm² at ω = 0.057 a.u.: the field with the barrier-suppression field 0.0625 a.u., the instantaneous rate and the population, 56.9 % ionized with the ADK rate of a hydrogen-like 1s state (n* = 1) against 26.5 % with hydrogen's exact static rates. Badge: ✕ outside validity (E0 / F_BSI = 1.48).
```

Ground-state depletion of Ip = 13.61 eV in a 4-cycle sin² pulse of 3e+14 W/cm² at ω = 0.057 a.u.: the field with the barrier-suppression field 0.0625 a.u., the instantaneous rate and the population, 56.9 % ionized with the ADK rate of a hydrogen-like 1s state (n\* = 1) against 26.5 % with hydrogen's exact static rates. Badge: ✕ outside validity (E0 / F\_BSI = 1.48).

```python
viz.mechanism(name="depletion")
```

- **Can compute with (any option):** `utils.intensity_wcm2_to_E0_au`, `strong_field.orbits.Sin2Pulse`, `strong_field.orbits.Sin2Pulse.t_end`, `strong_field.orbits.Sin2Pulse.Ez`, `semiclassical.ground_state_survival`, `strong_field.barrier_suppression_field`
- **Validity:** `function:strong_field.barrier_suppression_field`; `function:semiclassical.ground_state_survival`; `model:adiabatic rates, ADK below the barrier-suppression field`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_depletion_constant_field`
- **Parameters (defaults):** I = 3e+14 W/cm², ω = 0.057 a.u., Ip = 13.61 eV, Z = 1, cycles = 4, rate = adk, time steps = 1600
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [2.1](../_generated/notebooks/tutorials/02_quantum_hhg/01_quantum_driven_spectra.ipynb), [2.2](../_generated/notebooks/tutorials/02_quantum_hhg/02_bsv_cutoff_and_force.ipynb), [3.1](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/01_attosecond_trains.ipynb), [6.2](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/02_sfa_harmonics_and_depletion.ipynb), [6.12](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/12_showcase_electron_clamp.ipynb)

(gallery-mech_electron_counting)=
### electron_counting

*electron counting at a metal tip · area 6*

```{image} ../_generated/gallery/mech_electron_counting.svg
:alt: Electron counting at a metal tip with an order-4 multiphoton law (J ∝ F^8) at a mean of 0.27 electrons per pulse: the distribution of the electron number N under 1-mode bright squeezed vacuum, whose intensity law is imprinted on the electrons (g2 = 183.9, Fano factor 50.4), against the Poisson counts of coherent light of the same mean. The power law is assumed for every shot. Badge: ? validity unknown (multiphoton power law: assumed, not checked).
```

Electron counting at a metal tip with an order-4 multiphoton law (J ∝ F^8) at a mean of 0.27 electrons per pulse: the distribution of the electron number N under 1-mode bright squeezed vacuum, whose intensity law is imprinted on the electrons (g2 = 183.9, Fano factor 50.4), against the Poisson counts of coherent light of the same mean. The power law is assumed for every shot. Badge: ? validity unknown (multiphoton power law: assumed, not checked).

```python
viz.mechanism(name="electron_counting")
```

- **Can compute with (any option):** `units.AU_FIELD_V_PER_M`, `strong_field.tip_statistics.electron_statistics`, `strong_field.tip_statistics.pulse_yield_curve`, `strong_field.tip_statistics.stored_curve`, `strong_field.tip_statistics.current_curve`, `strong_field.tip_statistics.bandwidth_smoothed_curve`, `strong_field.tip_statistics.effective_order`, `ensembles.estimators.GammaIntensityLaw`, `states.coherent_pn`
- **Validity:** `model:multiphoton power law J ∝ F^(2n) for every shot (assumed), Poisson emission per shot; or the metal's first-principles J(F) curve at the local field`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_electron_counting_imprinted_g2`
- **Parameters (defaults):** emission = multiphoton, multiphoton order n = 4, F_local = 13 V/nm, W = 4.5 eV, E_F = 9 eV, Δω/ω (FWHM) = 0, ω = 0.0285 a.u., ⟨N⟩ = 0.27, M = 1, N stated = 65, N up to = 200, N drawn to = 72
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [6.8](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/08_metal_tips_and_quantum_light.ipynb), [6.9](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/09_photon_and_electron_counting.ipynb)
