# Mechanisms, area 5: propagation and decoherence

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 5 (propagation and decoherence), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 5: propagation and decoherence

(gallery-mech_phase_matching)=
### phase_matching

*phase matching of gas HHG · area 5*

```{image} ../_generated/gallery/mech_phase_matching.svg
:alt: Phase matching of harmonic 17 in Ar at 0.1 bar with 2 % ionization, the jet 0 mm from the focus of a 30 µm waist: the dispersion budget (atoms against free electrons, the Gouy phase and the dipole phase; the atoms' index at the harmonic is taken as 1), the medium, coherence and absorption lengths against Constant's criteria (L > 3 L_abs, L_coh > 5 L_abs), and the focus with the jet.
```

Phase matching of harmonic 17 in Ar at 0.1 bar with 2 % ionization, the jet 0 mm from the focus of a 30 µm waist: the dispersion budget (atoms against free electrons, the Gouy phase and the dipole phase; the atoms' index at the harmonic is taken as 1), the medium, coherence and absorption lengths against Constant's criteria (L \> 3 L\_abs, L\_coh \> 5 L\_abs), and the focus with the jet.

```python
viz.mechanism(name="phase_matching")
```

- **Can compute with (any option):** `propagation.phase_matching_report`, `propagation.gaussian_beam`, `propagation.gaussian_beam_profile`
- **Validity:** `model:η_c is the large-q limit`; `function:propagation.phase_matching_report`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_phase_matching_lengths`
- **Parameters (defaults):** q = 17, gas = Ar, p = 0.1 bar, η = 0.02, L = 1 mm, ħω = none, w0 = 30 µm, λ = 800 nm, z_jet = 0 mm, I₀ = 1.5e+14 W/cm², XUV index = none
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [5.1](../_generated/notebooks/tutorials/05_propagation_and_decoherence/01_phase_matching.ipynb), [5.2](../_generated/notebooks/tutorials/05_propagation_and_decoherence/02_harmonic_buildup.ipynb), [5.5](../_generated/notebooks/tutorials/05_propagation_and_decoherence/05_collective_emission.ipynb), [5.11](../_generated/notebooks/tutorials/05_propagation_and_decoherence/11_showcase_macroscopic_g2.ipynb)

(gallery-mech_buildup)=
### buildup

*the harmonic yield along the medium · area 5*

```{image} ../_generated/gallery/mech_buildup.svg
:alt: The intensity of a harmonic along a medium of 150 µm with absorption length 13.3 µm and coherence length 100 µm: the coherent thin-slab sum against the closed form of Constant et al., both in the same units.
```

The intensity of a harmonic along a medium of 150 µm with absorption length 13.3 µm and coherence length 100 µm: the coherent thin-slab sum against the closed form of Constant et al., both in the same units.

```python
viz.mechanism(name="buildup")
```

- **Can compute with (any option):** `propagation.thin_slab_propagator`, `propagation.constant_yield`
- **Validity:** `model:coherent thin-slab summation`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_buildup_converges_to_the_closed_form`
- **Parameters (defaults):** L_abs = 13.3 µm, L_coh = 100 µm, L = 150 µm, dz/L_abs = 0.02
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [5.1](../_generated/notebooks/tutorials/05_propagation_and_decoherence/01_phase_matching.ipynb), [5.2](../_generated/notebooks/tutorials/05_propagation_and_decoherence/02_harmonic_buildup.ipynb)

(gallery-mech_lindblad_channels)=
### lindblad_channels

*the channels of a Lindblad generator · area 5*

```{image} ../_generated/gallery/mech_lindblad_channels.svg
:alt: A Lindblad generator of 3 levels: each collapse channel between the eigenstates of H drawn as an arrow as wide as its rate (decay down, pumping up), pure dephasing as a dotted loop on a level whose coherences with all others decay (labelled with that rate), and the populations of the eigenstates relaxing from the top one to the steady state. Badge: ? validity unknown (Markov condition: assumed: no bath model).
```

A Lindblad generator of 3 levels: each collapse channel between the eigenstates of H drawn as an arrow as wide as its rate (decay down, pumping up), pure dephasing as a dotted loop on a level whose coherences with all others decay (labelled with that rate), and the populations of the eigenstates relaxing from the top one to the steady state. Badge: ? validity unknown (Markov condition: assumed: no bath model).

```python
viz.mechanism(name="lindblad_channels")
```

- **Can compute with (any option):** `open_systems.thermal_pair`, `open_systems.decay`, `open_systems.dephasing`, `open_systems.LindbladGenerator`, `open_systems.transition_rates`, `open_systems.evolve`, `open_systems.LindbladGenerator.steady_state`
- **Validity:** `capability:open_systems.cumulants_from_lindblad`; `model:Lindblad master equation`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_lindblad_channels_detailed_balance`
- **Parameters (defaults):** γ = 0.1, n_th = 0.3, γ₂₁ = 0.2, γ_φ = 0.05, t_max = 40 a.u., n_t = 200
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [5.7](../_generated/notebooks/tutorials/05_propagation_and_decoherence/07_open_systems.ipynb), [5.9](../_generated/notebooks/tutorials/05_propagation_and_decoherence/09_leaky_cavities_nla.ipynb)

(gallery-mech_dicke_ladder)=
### dicke_ladder

*the Dicke ladder of collective emission · area 5*

```{image} ../_generated/gallery/mech_dicke_ladder.svg
:alt: The symmetric Dicke ladder of 10 emitters from full excitation: each step's rate, the populations in time, and the superradiant burst, which peaks at 22.8 Γ. Badge: ? validity unknown.
```

The symmetric Dicke ladder of 10 emitters from full excitation: each step's rate, the populations in time, and the superradiant burst, which peaks at 22.8 Γ. Badge: ? validity unknown.

```python
viz.mechanism(name="dicke_ladder")
```

- **Can compute with (any option):** `qhhg.collective.dicke_cascade`
- **Validity:** `model:symmetric subspace`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_dicke_ladder_initial_rate_and_photons`
- **Parameters (defaults):** N = 10, Γ = 1, t_max (burst times) = 3, n_t = 300
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** no tutorial notebook

(gallery-mech_maxwell_bloch)=
### maxwell_bloch

*emitters on a chiral mode: cascade and stochastic flux · area 5*

```{image} ../_generated/gallery/mech_maxwell_bloch.svg
:alt: The output flux of emitters on a chiral mode: 1 emitter by the exact cascaded master equation against the stochastic Maxwell–Bloch estimate (400 trajectories, hermitian variant), and a dense medium against the linear closure (400 trajectories), each with its standard error. The dense medium (N γ = 1 Γ_u) emits 1.1 photons with a falling flux: the linear (amplified spontaneous emission) regime, without the delayed burst of superfluorescence.
```

The output flux of emitters on a chiral mode: 1 emitter by the exact cascaded master equation against the stochastic Maxwell–Bloch estimate (400 trajectories, hermitian variant), and a dense medium against the linear closure (400 trajectories), each with its standard error. The dense medium (N γ = 1 Γ\_u) emits 1.1 photons with a falling flux: the linear (amplified spontaneous emission) regime, without the delayed burst of superfluorescence.

```python
viz.mechanism(name="maxwell_bloch")
```

- **Can compute with (any option):** `propagation.maxwell_bloch.MaxwellBlochMedium`, `propagation.maxwell_bloch.cascaded_exact`, `propagation.maxwell_bloch.simulate`, `propagation.maxwell_bloch.linear_closure`
- **Validity:** `model:cascaded master equation`; `model:stochastic Maxwell–Bloch, Hermitian variant`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_maxwell_bloch_one_emitter`
- **Parameters (defaults):** N (few) = 1, N (dense) = 1000, γ (each of the few; N γ of the dense) = 1, Γ_u = 1, Γ_u τ_max = 6, n_τ = 81, trajectories = 400, closure slices = 16, closure points = 241, seed = 0, run (few emitters) = none
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [5.10](../_generated/notebooks/tutorials/05_propagation_and_decoherence/10_maxwell_bloch.ipynb)
