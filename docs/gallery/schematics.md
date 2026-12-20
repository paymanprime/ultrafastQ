# Named schematics

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The twenty-four names of `viz.show_schematic`, each with the figure it draws: fourteen setups, drawn as compositions, and ten computed mechanism views. None of the names draws invented data.

| Name | What it shows | Drawn as | In the gallery |
| --- | --- | --- | --- |
| `three_step` | Three-step model: tunneling, excursion, recollision (`semiclassical`) | the view `three_step` | {ref}`three_step <gallery-mech_three_step>` |
| `hhg_beamline` | Generic HHG beamline: driver -\> focus -\> medium -\> XUV detection (`experiment/drivers/media`) | a setup | {ref}`hhg_beamline <gallery-named_hhg_beamline>` |
| `quantum_ensemble` | Quantum-driver theory: P(I)-weighted classical ensemble (`qhhg`) | the view `intensity_ensemble` | {ref}`intensity_ensemble <gallery-mech_intensity_ensemble>` |
| `squeezed_drivers` | Driver zoo in phase space: coherent, squeezed, BSV (`drivers/states`) | the view `phase_space` of four drivers (coherent, amplitude- and phase-squeezed, BSV) side by side, drawn by `viz.show_schematic("squeezed_drivers")` | the view alone, at its defaults: {ref}`phase_space <gallery-mech_phase_space>` |
| `qed_conditioning` | Displacement branches and conditioned optical cat (`qed`) | the view `conditioning` | {ref}`conditioning <gallery-mech_conditioning>` |
| `homodyne` | Balanced homodyne quadrature detection (`measure`) | a setup | {ref}`homodyne <gallery-named_homodyne>` |
| `hom` | Hong-Ou-Mandel interferometer (`measure`) | a setup | {ref}`hom <gallery-named_hom>` |
| `kraken` | KRAKEN photoelectron density-matrix beamline (`measure.tomography`) | a setup | {ref}`kraken <gallery-named_kraken>` |
| `rabbitt` | RABBITT sideband two-path energy ladder (`expdesign`) | the view `rabbitt_paths` | {ref}`rabbitt_paths <gallery-mech_rabbitt_paths>` |
| `plasma_mirror` | Relativistic plasma mirror (ROM/CWE) (`media.plasma`) | a setup | {ref}`plasma_mirror <gallery-named_plasma_mirror>` |
| `plasma_fwm` | Plasma four-wave mixing entangled pairs (`media.plasma`) | a setup | {ref}`plasma_fwm <gallery-named_plasma_fwm>` |
| `pinem` | PINEM electron-photon interaction and energy comb (`dynamics`) | a setup | {ref}`pinem <gallery-named_pinem>` |
| `electron_herald_cat` | Free-electron heralded cat generation (`dynamics`) | a setup | {ref}`electron_herald_cat <gallery-named_electron_herald_cat>` |
| `cavity_hhg` | Cavity-QED-embedded HHG (`dynamics`) | a setup | {ref}`cavity_hhg <gallery-named_cavity_hhg>` |
| `nuclear_cavity` | Heeg-Evers thin-film Moessbauer cavity (`xray_qo`) | a setup | {ref}`nuclear_cavity <gallery-named_nuclear_cavity>` |
| `fel_spdc` | FEL undulator + X-ray parametric down-conversion (`xray_qo`) | a setup | {ref}`fel_spdc <gallery-named_fel_spdc>` |
| `sbe_bands` | Two-band solid HHG: inter/intraband channels (`theory.sbe_quantum`) | the view `band_transitions` | {ref}`band_transitions <gallery-mech_band_transitions>` |
| `hubbard_chain` | Driven Fermi-Hubbard chain with doublon (`theory.hubbard_hhg`) | the view `hubbard_doublon` | {ref}`hubbard_doublon <gallery-mech_hubbard_doublon>` |
| `sfpg` | Strong-field pair generation energy diagram (`theory.sfpg`) | the view `pair_generation` | {ref}`pair_generation <gallery-mech_pair_generation>` |
| `energy_ladder` | Fock-ladder squeeze+number buildup processes (`dynamics`) | the view `squeeze_buildup` | {ref}`squeeze_buildup <gallery-mech_squeeze_buildup>` |
| `ghost_imaging` | Ghost imaging with correlated photon pairs (`applications.imaging`) | a setup | {ref}`ghost_imaging <gallery-named_ghost_imaging>` |
| `squeezed_interferometer` | Sub-shot-noise phase sensing layout (`applications.sensing`) | a setup | {ref}`squeezed_interferometer <gallery-named_squeezed_interferometer>` |
| `phase_matching` | Macroscopic buildup: coherence zones + absorption (`propagation`) | the view `phase_matching` and the view `buildup` | {ref}`phase_matching <gallery-mech_phase_matching>`, {ref}`buildup <gallery-mech_buildup>` |
| `oam_pairs` | Vortex-pumped OAM-entangled harmonic pairs (`structured_light`) | a setup | {ref}`oam_pairs <gallery-named_oam_pairs>` |

```python
viz.show_schematic("kraken")        # draws the schematic
viz.list_schematics()                # the table of the names, as above
```
