# Glyphs

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The glyphs every figure is drawn with, by family: each fitted to its cell, its name under it. A glyph draws one thing at every size, from the theme's tokens only (the [visual language](../visual_language.md) gives their rules).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## The five families

(gallery-glyphs_sources)=
### sources

*16 glyphs*

```{image} ../_generated/gallery/glyphs_sources.svg
:alt: The 16 glyphs of the sources family, each with its name, in the notebook theme: laser_pulse, two_colour_pulse, cw_laser, attosecond_pulse, frequency_comb, bsv_source, pdc_crystal, fel_undulator, electron_gun, xray_source, vortex_beam, vector_beam, emitter_ensemble, xray_pair_crystal, thick_crystal, opo_cavity.
```

The 16 glyphs of the sources family, each with its name, in the notebook theme: laser\_pulse, two\_colour\_pulse, cw\_laser, attosecond\_pulse, frequency\_comb, bsv\_source, pdc\_crystal, fel\_undulator, electron\_gun, xray\_source, vortex\_beam, vector\_beam, emitter\_ensemble, xray\_pair\_crystal, thick\_crystal, opo\_cavity.

```python
viz.glyph_sheet(family="sources")
```

- **Glyphs:** `laser_pulse`, `two_colour_pulse`, `cw_laser`, `attosecond_pulse`, `frequency_comb`, `bsv_source`, `pdc_crystal`, `fel_undulator`, `electron_gun`, `xray_source`, `vortex_beam`, `vector_beam`, `emitter_ensemble`, `xray_pair_crystal`, `thick_crystal`, `opo_cavity`
- **API:** {py:func}`ultrafastq.viz.glyph_sheet`, {py:func}`ultrafastq.viz.register_glyph`, {py:func}`ultrafastq.viz.list_glyphs`
- **Drawn in:** no tutorial notebook

(gallery-glyphs_optics)=
### optics

*19 glyphs*

```{image} ../_generated/gallery/glyphs_optics.svg
:alt: The 19 glyphs of the optics family, each with its name, in the notebook theme: lens, flat_mirror, curved_mirror, beam_splitter, dichroic_mirror, filter, half_wave_plate, quarter_wave_plate, polarizer, grating, prism, delay_stage, iris, fibre, cavity, slm, su11_amplifier, eo_crystal, wollaston_prism.
```

The 19 glyphs of the optics family, each with its name, in the notebook theme: lens, flat\_mirror, curved\_mirror, beam\_splitter, dichroic\_mirror, filter, half\_wave\_plate, quarter\_wave\_plate, polarizer, grating, prism, delay\_stage, iris, fibre, cavity, slm, su11\_amplifier, eo\_crystal, wollaston\_prism.

```python
viz.glyph_sheet(family="optics")
```

- **Glyphs:** `lens`, `flat_mirror`, `curved_mirror`, `beam_splitter`, `dichroic_mirror`, `filter`, `half_wave_plate`, `quarter_wave_plate`, `polarizer`, `grating`, `prism`, `delay_stage`, `iris`, `fibre`, `cavity`, `slm`, `su11_amplifier`, `eo_crystal`, `wollaston_prism`
- **API:** {py:func}`ultrafastq.viz.glyph_sheet`, {py:func}`ultrafastq.viz.register_glyph`, {py:func}`ultrafastq.viz.list_glyphs`
- **Drawn in:** no tutorial notebook

(gallery-glyphs_targets)=
### targets

*15 glyphs*

```{image} ../_generated/gallery/glyphs_targets.svg
:alt: The 15 glyphs of the targets family, each with its name, in the notebook theme: gas_jet, gas_cell, capillary, thin_film, bulk_crystal, nanotip, atom, molecule, lattice_chain, plasma_slab, nuclear_film, near_field_structure, chiral_medium, kerr_crystal, time_crystal.
```

The 15 glyphs of the targets family, each with its name, in the notebook theme: gas\_jet, gas\_cell, capillary, thin\_film, bulk\_crystal, nanotip, atom, molecule, lattice\_chain, plasma\_slab, nuclear\_film, near\_field\_structure, chiral\_medium, kerr\_crystal, time\_crystal.

```python
viz.glyph_sheet(family="targets")
```

- **Glyphs:** `gas_jet`, `gas_cell`, `capillary`, `thin_film`, `bulk_crystal`, `nanotip`, `atom`, `molecule`, `lattice_chain`, `plasma_slab`, `nuclear_film`, `near_field_structure`, `chiral_medium`, `kerr_crystal`, `time_crystal`
- **API:** {py:func}`ultrafastq.viz.glyph_sheet`, {py:func}`ultrafastq.viz.register_glyph`, {py:func}`ultrafastq.viz.list_glyphs`
- **Drawn in:** no tutorial notebook

(gallery-glyphs_detectors)=
### detectors

*13 glyphs*

```{image} ../_generated/gallery/glyphs_detectors.svg
:alt: The 13 glyphs of the detectors family, each with its name, in the notebook theme: spectrometer, photodiode, balanced_homodyne, balanced_diodes, pnr_detector, click_detector, spad_array, emccd_camera, xuv_spectrometer, electron_tof, vmi, mcp_phosphor, beam_dump.
```

The 13 glyphs of the detectors family, each with its name, in the notebook theme: spectrometer, photodiode, balanced\_homodyne, balanced\_diodes, pnr\_detector, click\_detector, spad\_array, emccd\_camera, xuv\_spectrometer, electron\_tof, vmi, mcp\_phosphor, beam\_dump.

```python
viz.glyph_sheet(family="detectors")
```

- **Glyphs:** `spectrometer`, `photodiode`, `balanced_homodyne`, `balanced_diodes`, `pnr_detector`, `click_detector`, `spad_array`, `emccd_camera`, `xuv_spectrometer`, `electron_tof`, `vmi`, `mcp_phosphor`, `beam_dump`
- **API:** {py:func}`ultrafastq.viz.glyph_sheet`, {py:func}`ultrafastq.viz.register_glyph`, {py:func}`ultrafastq.viz.list_glyphs`
- **Drawn in:** no tutorial notebook

(gallery-glyphs_particles)=
### particles

*10 glyphs*

```{image} ../_generated/gallery/glyphs_particles.svg
:alt: The 10 glyphs of the particles family, each with its name, in the notebook theme: wave_packet, electron, ion, photon, harmonic_comb, field_arrow, polarization_ellipse, helical_wavefront, phase_space_ellipse, energy_level.
```

The 10 glyphs of the particles family, each with its name, in the notebook theme: wave\_packet, electron, ion, photon, harmonic\_comb, field\_arrow, polarization\_ellipse, helical\_wavefront, phase\_space\_ellipse, energy\_level.

```python
viz.glyph_sheet(family="particles")
```

- **Glyphs:** `wave_packet`, `electron`, `ion`, `photon`, `harmonic_comb`, `field_arrow`, `polarization_ellipse`, `helical_wavefront`, `phase_space_ellipse`, `energy_level`
- **API:** {py:func}`ultrafastq.viz.glyph_sheet`, {py:func}`ultrafastq.viz.register_glyph`, {py:func}`ultrafastq.viz.list_glyphs`
- **Drawn in:** no tutorial notebook
