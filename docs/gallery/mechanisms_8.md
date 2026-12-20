# Mechanisms, area 8: free electrons and X-rays

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 8 (free electrons and X-rays), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 8: free electrons and X-rays

(gallery-mech_pinem_ladder)=
### pinem_ladder

*the PINEM energy ladder · area 8*

```{image} ../_generated/gallery/mech_pinem_ladder.svg
:alt: The PINEM energy ladder of an electron after a near field of coupling |g| = 1.5: the probabilities |c_n|² = J_n(2|g|)² of gaining n photon energies, beside the ladder after a quantum light mode of coherent light, |β| = 3 at the same mean coupling, shifted by the electron's net emission into the mode, ⟨n⟩ = −|g_Q|² = -0.25, and the classical ladder as the coupling grows to 3.
```

The PINEM energy ladder of an electron after a near field of coupling \|g\| = 1.5: the probabilities \|c\_n\|² = J\_n(2\|g\|)² of gaining n photon energies, beside the ladder after a quantum light mode of coherent light, \|β\| = 3 at the same mean coupling, shifted by the electron's net emission into the mode, ⟨n⟩ = −\|g\_Q\|² = -0.25, and the classical ladder as the coupling grows to 3.

```python
viz.mechanism(name="pinem_ladder")
```

- **Can compute with (any option):** `dynamics.pinem_amplitudes`, `qed.CoherentSuperposition`, `qutip_bridge.superposition_to_qobj`, `states.thermal_pn`, `qutip_bridge.pn_to_qobj`, `qutip_bridge.check_truncation`, `dynamics.QPinemInteraction`, `dynamics.QPinemInteraction.sideband_probabilities`, `hybrid.electron_heralded_light.loss_distribution`
- **Validity:** `function:dynamics.pinem_amplitudes`; `function:qutip_bridge.check_truncation`; `model:undepleted classical near field; one quantum light mode`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_pinem_ladder_bessel_weights`
- **Parameters (defaults):** |g| = 1.5, arg g = 0 rad, g_Q = none, light mode = coherent, |β| = 3, Fock states = 60, sidebands = 20, couplings drawn = 61
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.11](../_generated/notebooks/tutorials/00_fundamentals/11_ensembles_hybrid.ipynb), [8.2](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/02_free_electron_ramsey.ipynb), [8.5](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/05_qpinem_photon_statistics.ipynb), [8.6](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/06_electron_heralded_photons.ipynb)

(gallery-mech_electron_bunching)=
### electron_bunching

*attosecond electron bunching · area 8*

```{image} ../_generated/gallery/mech_electron_bunching.svg
:alt: An electron after a PINEM near field of coupling |g| = 1.5: its Wigner function in phase and energy, which has no density modulation yet (uniform 1/2π), and after the drift β = 0.372 that shortens the comb the most, which concentrates it into a peak 0.095 of the optical period wide above the profile's minimum (to the 241-phase grid).
```

An electron after a PINEM near field of coupling \|g\| = 1.5: its Wigner function in phase and energy, which has no density modulation yet (uniform 1/2π), and after the drift β = 0.372 that shortens the comb the most, which concentrates it into a peak 0.095 of the optical period wide above the profile's minimum (to the 241-phase grid).

```python
viz.mechanism(name="electron_bunching")
```

- **Can compute with (any option):** `dynamics.pinem_amplitudes`, `dynamics.density_matrix`, `dynamics.electron_wigner`, `dynamics.optimal_compression`
- **Validity:** `function:dynamics.pinem_amplitudes`; `model:a pure electron comb; drift as a quadratic phase in the energy index`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_electron_bunching_marginals`
- **Parameters (defaults):** |g| = 1.5, sidebands = 20, phases = 241, drifts scanned = 121
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [8.2](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/02_free_electron_ramsey.ipynb), [8.3](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/03_electron_wigner_attosecond_trains.ipynb)

(gallery-mech_nuclear_lambda)=
### nuclear_lambda

*nuclear EIT in a thin-film cavity · area 8*

```{image} ../_generated/gallery/mech_nuclear_lambda.svg
:alt: Two ⁵⁷Fe ensembles in a thin-film cavity (κ = 500 γ, g√N = 30 γ) as a Λ scheme with the control coupling Ω = 1 γ: an EIT window opens in the superradiant line of width γ + Γ_SR = 8.2 γ. At the two-photon resonance Δ = Δ₂ = 0 γ the nuclear absorption is 0.2 of its value without control (transparency 0.800), and the nuclear part of the reflection 0.452 of its value.
```

Two ⁵⁷Fe ensembles in a thin-film cavity (κ = 500 γ, g√N = 30 γ) as a Λ scheme with the control coupling Ω = 1 γ: an EIT window opens in the superradiant line of width γ + Γ\_SR = 8.2 γ. At the two-photon resonance Δ = Δ₂ = 0 γ the nuclear absorption is 0.2 of its value without control (transparency 0.800), and the nuclear part of the reflection 0.452 of its value.

```python
viz.mechanism(name="nuclear_lambda")
```

- **Can compute with (any option):** `xray_qo.nuclear_eit_spectrum`
- **Validity:** `capability:xray_qo.NuclearCavity`; `model:single excitation, one probed cavity mode`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_nuclear_lambda_transparency`
- **Parameters (defaults):** N = 1e+04, g = 0.3 γ, κ = 500 γ, γ = 1, Ω = 1 γ, Δ₂ = 0 γ, Δ up to = 15 γ, detunings = 401
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [8.13](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/13_nuclear_quantum_control.ipynb)
