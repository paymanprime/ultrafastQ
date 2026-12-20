# Named setups and presets

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The fourteen setup schematics of `viz.show_schematic`, redrawn as compositions of library objects and optics (a setup is a drawing: it runs nothing), and the ten scenario presets, drawn from their plain data with every value marked from the scenario's records.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## The fourteen named schematics

(gallery-named_hhg_beamline)=
### hhg_beamline

*HHG beamline (driver × medium × detection)*

```{image} ../_generated/gallery/named_hhg_beamline.svg
:alt: A setup (a drawing; it runs nothing): coherent driver → focus → gas jet → Al filter → spectrometer; beams carry driver, harmonic.
```

A setup (a drawing; it runs nothing): coherent driver → focus → gas jet → Al filter → spectrometer; beams carry driver, harmonic.

```python
from ultrafastq.drivers import CoherentDriver
from ultrafastq.measure import Spectrometer
from ultrafastq.media import GasJet

viz.setup(CoherentDriver(), viz.optics.focus(), GasJet(Ip=0.579), viz.optics.filter("Al", blocks=("driver",)),
          Spectrometer(),
          title="HHG beamline (driver × medium × detection)",
          caption="computed by run_experiment; Spectrometer.apply: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("hhg_beamline")`
- **Computed by:** run_experiment; Spectrometer.apply
- **Drawn in:** no tutorial notebook

(gallery-named_homodyne)=
### homodyne

*Balanced homodyne detection*

```{image} ../_generated/gallery/named_homodyne.svg
:alt: A setup (a drawing; it runs nothing): (signal: harmonic mode + local oscillator (coherent driver)) → homodyne, θ = 0 rad; beams carry driver, harmonic.
```

A setup (a drawing; it runs nothing): (signal: harmonic mode + local oscillator (coherent driver)) → homodyne, θ = 0 rad; beams carry driver, harmonic.

```python
from ultrafastq import povm
from ultrafastq.drivers import CoherentDriver

signal = viz.optics.element("signal: harmonic mode", glyph="harmonic_comb", gives=("harmonic",))
viz.setup((signal, CoherentDriver(name="local oscillator")), povm.from_homodyne(theta=0.0),
          title="Balanced homodyne detection",
          caption="computed by measure.homodyne_distribution; the POVM's probability: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("homodyne")`
- **Computed by:** measure.homodyne_distribution; the POVM's probability
- **Drawn in:** no tutorial notebook

(gallery-named_hom)=
### hom

*Hong–Ou–Mandel interference*

```{image} ../_generated/gallery/named_hom.svg
:alt: A setup (a drawing; it runs nothing): (photon a + (photon b → delay τ)) → beam splitter → [click detector | click detector] → coincidences: dip at τ = 0; beams carry quantum, signal.
```

A setup (a drawing; it runs nothing): (photon a + (photon b → delay τ)) → beam splitter → \[click detector \| click detector\] → coincidences: dip at τ = 0; beams carry quantum, signal.

```python
from ultrafastq.measure import ClickDetector

a = viz.optics.element("photon a", glyph="photon", gives=("quantum",))
b = viz.arm(viz.optics.element("photon b", glyph="photon", gives=("quantum",)), viz.optics.delay_stage(label="τ"))
viz.setup((a, b), viz.optics.beam_splitter(), [viz.arm(ClickDetector()), viz.arm(ClickDetector())],
          viz.optics.element("coincidences: dip at τ = 0", takes=("signal",)),
          title="Hong–Ou–Mandel interference",
          caption="computed by measure.hom_coincidence: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("hom")`
- **Computed by:** measure.hom_coincidence
- **Drawn in:** no tutorial notebook

(gallery-named_kraken)=
### kraken

*KRAKEN: photoelectron density-matrix tomography*

```{image} ../_generated/gallery/named_kraken.svg
:alt: A setup (a drawing; it runs nothing): (attosecond XUV pulse + bichromatic IR ω ± δω/2, delay τ) → atomic target → electron spectrometer (MBES); beams carry driver, field2, harmonic, electron.
```

A setup (a drawing; it runs nothing): (attosecond XUV pulse + bichromatic IR ω ± δω/2, delay τ) → atomic target → electron spectrometer (MBES); beams carry driver, field2, harmonic, electron.

```python
xuv = viz.optics.element("attosecond XUV pulse", glyph="attosecond_pulse", gives=("harmonic",))
ir = viz.optics.element("bichromatic IR ω ± δω/2, delay τ", glyph="two_colour_pulse", gives=("driver", "field2"))
target = viz.optics.element("atomic target", glyph="atom", takes=("photons",), gives=("electron",))
mbes = viz.optics.element("electron spectrometer (MBES)", glyph="electron_tof", takes=("electron",),
                          gives=("signal",))
viz.setup((xuv, ir), target, mbes,
          title="KRAKEN: photoelectron density-matrix tomography",
          caption="computed by measure.kraken_signal, measure.kraken_reconstruct (from a density matrix, not from these elements): the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("kraken")`
- **Computed by:** measure.kraken_signal, measure.kraken_reconstruct (from a density matrix, not from these elements)
- **Drawn in:** no tutorial notebook

(gallery-named_plasma_mirror)=
### plasma_mirror

*Relativistic plasma mirror (ROM / CWE)*

```{image} ../_generated/gallery/named_plasma_mirror.svg
:alt: A setup (a drawing; it runs nothing): coherent driver → plasma mirror → reflected attosecond train; beams carry driver, harmonic.
```

A setup (a drawing; it runs nothing): coherent driver → plasma mirror → reflected attosecond train; beams carry driver, harmonic.

```python
from ultrafastq.drivers import CoherentDriver
from ultrafastq.media import PlasmaMirror

viz.setup(CoherentDriver(), PlasmaMirror(), viz.arm(name="reflected attosecond train"),
          title="Relativistic plasma mirror (ROM / CWE)",
          caption="computed by PlasmaMirror.spectrum: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("plasma_mirror")`
- **Computed by:** PlasmaMirror.spectrum
- **Drawn in:** no tutorial notebook

(gallery-named_plasma_fwm)=
### plasma_fwm

*Plasma FWM: entangled photon pairs (Qu–Fisch)*

```{image} ../_generated/gallery/named_plasma_fwm.svg
:alt: A setup (a drawing; it runs nothing): (pump ω₁ + pump ω₂) → plasma four-wave mixing → [signal | idler]; beams carry driver, field2, quantum.
```

A setup (a drawing; it runs nothing): (pump ω₁ + pump ω₂) → plasma four-wave mixing → \[signal \| idler\]; beams carry driver, field2, quantum.

```python
from ultrafastq.media import PlasmaFWM

p1 = viz.optics.element("pump ω₁", glyph="laser_pulse", gives=("driver",))
p2 = viz.optics.element("pump ω₂", glyph="laser_pulse", gives=("field2",))
viz.setup((p1, p2), PlasmaFWM(), [viz.arm(name="signal"), viz.arm(name="idler")],
          title="Plasma FWM: entangled photon pairs (Qu–Fisch)",
          caption="computed by PlasmaFWM.growth_rate, squeeze_parameter, pair_number: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("plasma_fwm")`
- **Computed by:** PlasmaFWM.growth_rate, squeeze_parameter, pair_number
- **Drawn in:** no tutorial notebook

(gallery-named_pinem)=
### pinem

*PINEM: free-electron–photon interaction*

```{image} ../_generated/gallery/named_pinem.svg
:alt: A setup (a drawing; it runs nothing): (electron beam + drive |β⟩ (coherent driver)) → quantum PINEM → dichroic → [electron spectrometer | photon mode]; beams carry driver, electron, quantum.
```

A setup (a drawing; it runs nothing): (electron beam + drive \|β⟩ (coherent driver)) → quantum PINEM → dichroic → \[electron spectrometer \| photon mode\]; beams carry driver, electron, quantum.

```python
from ultrafastq.drivers import CoherentDriver
from ultrafastq.dynamics import QPinemInteraction

beam = viz.optics.element("electron beam", glyph="electron_gun", gives=("electron",))
spectrometer = viz.optics.element("electron spectrometer", glyph="electron_tof", takes=("electron",),
                                  gives=("signal",))
viz.setup((beam, CoherentDriver(name="drive |β⟩")), QPinemInteraction(g=0.9),
          viz.optics.dichroic_mirror(reflects=("quantum",)), [viz.arm(spectrometer), viz.arm(name="photon mode")],
          title="PINEM: free-electron–photon interaction",
          caption="computed by QPinemInteraction; dynamics.pinem_amplitudes: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("pinem")`
- **Computed by:** QPinemInteraction; dynamics.pinem_amplitudes
- **Drawn in:** no tutorial notebook

(gallery-named_electron_herald_cat)=
### electron_herald_cat

*Electron-heralded photonic cat states*

```{image} ../_generated/gallery/named_electron_herald_cat.svg
:alt: A setup (a drawing; it runs nothing): shaped electron comb |−1⟩ + |+1⟩ → free-electron cat generator → [electron spectrometer: herald sideband k | photonic cat]; beams carry electron, quantum.
```

A setup (a drawing; it runs nothing): shaped electron comb \|−1⟩ + \|+1⟩ → free-electron cat generator → \[electron spectrometer: herald sideband k \| photonic cat\]; beams carry electron, quantum.

```python
from ultrafastq.dynamics import FreeElectronCatGenerator

comb = viz.optics.element("shaped electron comb |−1⟩ + |+1⟩", glyph="electron_gun", gives=("electron",))
herald = viz.optics.element("electron spectrometer: herald sideband k", glyph="electron_tof", takes=("electron",),
                            gives=("signal",))
cat = viz.optics.element("photonic cat", glyph="photon", takes=("quantum",))
viz.setup(comb, FreeElectronCatGenerator(g=1.0), [viz.arm(herald), viz.arm(cat)],
          title="Electron-heralded photonic cat states",
          caption="computed by FreeElectronCatGenerator.heralded_state: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("electron_herald_cat")`
- **Computed by:** FreeElectronCatGenerator.heralded_state
- **Drawn in:** no tutorial notebook

(gallery-named_cavity_hhg)=
### cavity_hhg

*Cavity-embedded HHG (Pauli–Fierz)*

```{image} ../_generated/gallery/named_cavity_hhg.svg
:alt: A setup (a drawing; it runs nothing): drive E(t) (coherent driver) → cavity mirror → emitter → cavity mirror → loss κ; beams carry driver, harmonic.
```

A setup (a drawing; it runs nothing): drive E(t) (coherent driver) → cavity mirror → emitter → cavity mirror → loss κ; beams carry driver, harmonic.

```python
from ultrafastq.drivers import CoherentDriver

emitter = viz.optics.element("emitter", glyph="atom", takes=("driver",), gives=("harmonic",))
viz.setup(CoherentDriver(name="drive E(t)"), viz.optics.cavity(emitter, label="cavity mode ω_c, coupling g"),
          viz.arm(name="loss κ"),
          title="Cavity-embedded HHG (Pauli–Fierz)",
          caption="computed by dynamics.cavity_hhg_spectrum: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("cavity_hhg")`
- **Computed by:** dynamics.cavity_hhg_spectrum
- **Drawn in:** no tutorial notebook

(gallery-named_nuclear_cavity)=
### nuclear_cavity

*Nuclear cavity QED (thin-film, grazing incidence)*

```{image} ../_generated/gallery/named_nuclear_cavity.svg
:alt: A setup (a drawing; it runs nothing): X-ray in → nuclear cavity → reflected X-rays; beams carry X-ray photons.
```

A setup (a drawing; it runs nothing): X-ray in → nuclear cavity → reflected X-rays; beams carry X-ray photons.

```python
from ultrafastq.xray_qo import NuclearCavity

xin = viz.optics.element("X-ray in", glyph="xray_source", gives=("harmonic",))
viz.setup(xin, NuclearCavity(), viz.arm(name="reflected X-rays"),
          title="Nuclear cavity QED (thin-film, grazing incidence)",
          caption="computed by xray_qo.NuclearCavity: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("nuclear_cavity")`
- **Computed by:** xray_qo.NuclearCavity
- **Drawn in:** no tutorial notebook

(gallery-named_fel_spdc)=
### fel_spdc

*X-ray quantum optics: FEL source + SPDC*

```{image} ../_generated/gallery/named_fel_spdc.svg
:alt: A setup (a drawing; it runs nothing): electron beam → FEL → X-ray pairs → [signal ω_s | idler ω_i]; beams carry X-ray photons, electron, quantum.
```

A setup (a drawing; it runs nothing): electron beam → FEL → X-ray pairs → \[signal ω\_s \| idler ω\_i\]; beams carry X-ray photons, electron, quantum.

```python
beam = viz.optics.element("electron beam", glyph="electron_gun", gives=("electron",))
viz.setup(beam, viz.sources.fel("sase", mean_photons=50, n_longitudinal_modes=4), viz.sources.xray_pairs(gain=0.1),
          [viz.arm(name="signal ω_s"), viz.arm(name="idler ω_i")],
          title="X-ray quantum optics: FEL source + SPDC",
          caption="computed by xray_qo.fel_photon_statistics (its photon-number law is explicit, so a small mean of 50 photons stands in for an XFEL pulse's 10¹¹; g⁽²⁾ = 1 + 1/M does not depend on it), xray_qo.xray_pair_source: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("fel_spdc")`
- **Computed by:** xray_qo.fel_photon_statistics (its photon-number law is explicit, so a small mean of 50 photons stands in for an XFEL pulse's 10¹¹; g⁽²⁾ = 1 + 1/M does not depend on it), xray_qo.xray_pair_source
- **Drawn in:** no tutorial notebook

(gallery-named_ghost_imaging)=
### ghost_imaging

*Ghost imaging with correlated pairs*

```{image} ../_generated/gallery/named_ghost_imaging.svg
:alt: A setup (a drawing; it runs nothing): pair source (SPDC / SFPG / plasma FWM) → [object T(x) → bucket detector | EMCCD model] → G(x) = ⟨b 1ₓ⟩ − ⟨b⟩⟨1ₓ⟩; beams carry quantum, signal.
```

A setup (a drawing; it runs nothing): pair source (SPDC / SFPG / plasma FWM) → \[object T(x) → bucket detector \| EMCCD model\] → G(x) = ⟨b 1ₓ⟩ − ⟨b⟩⟨1ₓ⟩; beams carry quantum, signal.

```python
from ultrafastq.measure import EMCCDModel, PixelGrid

pairs = viz.optics.element("pair source (SPDC / SFPG / plasma FWM)", glyph="pdc_crystal", gives=("quantum",),
                           outputs=2)
bucket = viz.arm(viz.optics.slm(label="object T(x)"), viz.optics.photodiode(label="bucket detector"))
camera = viz.arm(EMCCDModel(grid=PixelGrid(shape=(64,))))
viz.setup(pairs, [bucket, camera], viz.optics.element("G(x) = ⟨b 1ₓ⟩ − ⟨b⟩⟨1ₓ⟩", takes=("signal",)),
          title="Ghost imaging with correlated pairs",
          caption="computed by applications.ghost_imaging (a 1-D object): the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("ghost_imaging")`
- **Computed by:** applications.ghost_imaging (a 1-D object)
- **Drawn in:** no tutorial notebook

(gallery-named_squeezed_interferometer)=
### squeezed_interferometer

*Squeezed-light phase sensing*

```{image} ../_generated/gallery/named_squeezed_interferometer.svg
:alt: A setup (a drawing; it runs nothing): (carrier |α⟩ (coherent driver) + squeezed vacuum (harmonic / plasma)) → beam splitter → [delay φ | direct] → beam splitter → [photodiode | photodiode] → intensity difference: Δφ = e^(−r)/|α|; beams carry driver, quantum, signal.
```

A setup (a drawing; it runs nothing): (carrier \|α⟩ (coherent driver) + squeezed vacuum (harmonic / plasma)) → beam splitter → \[delay φ \| direct\] → beam splitter → \[photodiode \| photodiode\] → intensity difference: Δφ = e^(−r)/\|α\|; beams carry driver, quantum, signal.

```python
from ultrafastq.drivers import CoherentDriver

squeezed = viz.optics.element("squeezed vacuum (harmonic / plasma)", glyph="phase_space_ellipse",
                              gives=("quantum",))
viz.setup((CoherentDriver(name="carrier |α⟩"), squeezed), viz.optics.beam_splitter(),
          [viz.arm(viz.optics.delay_stage(label="φ")), viz.arm()],
          viz.optics.beam_splitter(), [viz.arm(viz.optics.photodiode()), viz.arm(viz.optics.photodiode())],
          viz.optics.element("intensity difference: Δφ = e^(−r)/|α|", takes=("signal",)),
          title="Squeezed-light phase sensing",
          caption="computed by applications.interferometer_phase_sensitivity: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("squeezed_interferometer")`
- **Computed by:** applications.interferometer_phase_sensitivity
- **Drawn in:** no tutorial notebook

(gallery-named_oam_pairs)=
### oam_pairs

*OAM-entangled pairs: ℓ\_s + ℓ\_i = q ℓ\_p*

```{image} ../_generated/gallery/named_oam_pairs.svg
:alt: A setup (a drawing; it runs nothing): vortex pump, ℓ_p per photon → pair medium → [mode sorter | mode sorter]; beams carry driver, quantum.
```

A setup (a drawing; it runs nothing): vortex pump, ℓ\_p per photon → pair medium → \[mode sorter \| mode sorter\]; beams carry driver, quantum.

```python
from ultrafastq import povm
from ultrafastq.modes import Mode

pump = viz.optics.element("vortex pump, ℓ_p per photon", glyph="helical_wavefront", gives=("driver",))
medium = viz.optics.element("pair medium", glyph="gas_jet", takes=("driver",), gives=("quantum",), outputs=2)
ports = tuple(Mode("oam", ell) for ell in range(-3, 4))
viz.setup(pump, medium, [viz.arm(povm.from_mode_sorter(ports)), viz.arm(povm.from_mode_sorter(ports))],
          title="OAM-entangled pairs: ℓ_s + ℓ_i = q ℓ_p",
          caption="computed by structured_light.oam_pair_state: the drawing runs nothing")
```

- **Replaces:** `viz.show_schematic("oam_pairs")`
- **Computed by:** structured_light.oam_pair_state
- **Drawn in:** no tutorial notebook

## The ten scenario presets

(gallery-preset_heimerl2024)=
### heimerl2024

*scenario preset*

```{image} ../_generated/gallery/preset_heimerl2024.svg
:alt: The scenario Heimerl et al. 2024: multiphoton emission from a tungsten nanotip with BSV: BSV driver → tip → an unstated detector; 9 values stated, 3 assumed, 0 derived, 4 unstated.
```

The scenario Heimerl et al. 2024: multiphoton emission from a tungsten nanotip with BSV: BSV driver → tip → an unstated detector; 9 values stated, 3 assumed, 0 derived, 4 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("heimerl2024").draw()
```

- **Explained in:** {ref}`explain: heimerl2024 <gallery-explain_heimerl2024>`
- **Drawn in:** [0.9](../_generated/notebooks/tutorials/00_fundamentals/09_scenarios_questions.ipynb)

(gallery-preset_heimerl2025)=
### heimerl2025

*scenario preset*

```{image} ../_generated/gallery/preset_heimerl2025.svg
:alt: The scenario Heimerl et al. 2025: strong-field photoemission from a tungsten tip with BSV: BSV driver → tip → an unstated detector; 13 values stated, 6 assumed, 3 derived, 0 unstated.
```

The scenario Heimerl et al. 2025: strong-field photoemission from a tungsten tip with BSV: BSV driver → tip → an unstated detector; 13 values stated, 6 assumed, 3 derived, 0 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("heimerl2025").draw()
```

- **Explained in:** {ref}`explain: heimerl2025 <gallery-explain_heimerl2025>`
- **Drawn in:** no tutorial notebook

(gallery-preset_kern2026)=
### kern2026

*scenario preset*

```{image} ../_generated/gallery/preset_kern2026.svg
:alt: The scenario Kern et al. 2026: femtosecond BSV from high-gain PDC: BSV (Schmidt modes) → the free field → an unstated detector; 6 values stated, 2 assumed, 1 derived, 3 unstated.
```

The scenario Kern et al. 2026: femtosecond BSV from high-gain PDC: BSV (Schmidt modes) → the free field → an unstated detector; 6 values stated, 2 assumed, 1 derived, 3 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("kern2026").draw()
```

- **Explained in:** {ref}`explain: kern2026 <gallery-explain_kern2026>`
- **Drawn in:** [1.5](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/05_single_shot_pulses.ipynb)

(gallery-preset_lemieux2025)=
### lemieux2025

*scenario preset*

```{image} ../_generated/gallery/preset_lemieux2025.svg
:alt: The scenario Lemieux et al. 2025: photon bunching of ZnO harmonic sidebands with a BSV seed: coherent pump + BSV seed → material → an unstated detector; 2 values stated, 2 assumed, 0 derived, 9 unstated.
```

The scenario Lemieux et al. 2025: photon bunching of ZnO harmonic sidebands with a BSV seed: coherent pump + BSV seed → material → an unstated detector; 2 values stated, 2 assumed, 0 derived, 9 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("lemieux2025").draw()
```

- **Explained in:** {ref}`explain: lemieux2025 <gallery-explain_lemieux2025>`
- **Drawn in:** [2.12](../_generated/notebooks/tutorials/02_quantum_hhg/12_sideband_entanglement.ipynb), [4.12](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/12_showcase_solid_clamp.ipynb)

(gallery-preset_argon_bsv)=
### argon-bsv

*scenario preset*

```{image} ../_generated/gallery/preset_argon_bsv.svg
:alt: The scenario argon-bsv: BSV driver → atom → an unstated detector; 0 values stated, 11 assumed, 0 derived, 1 unstated.
```

The scenario argon-bsv: BSV driver → atom → an unstated detector; 0 values stated, 11 assumed, 0 derived, 1 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("argon-bsv").draw()
```

- **Explained in:** {ref}`explain: argon-bsv <gallery-explain_argon-bsv>`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [2.14](../_generated/notebooks/tutorials/02_quantum_hhg/14_showcase_harmonic_statistics.ipynb), [2.15](../_generated/notebooks/tutorials/02_quantum_hhg/15_showcase_conditional_driver.ipynb), [3.13](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/13_showcase_attosecond_metrology.ipynb), [5.11](../_generated/notebooks/tutorials/05_propagation_and_decoherence/11_showcase_macroscopic_g2.ipynb), [6.12](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/12_showcase_electron_clamp.ipynb), [7.15](../_generated/notebooks/tutorials/07_detection_inference_evidence/15_evidence_gates_and_reproduction.ipynb)

(gallery-preset_h2plus_bsv)=
### h2plus-bsv

*scenario preset*

```{image} ../_generated/gallery/preset_h2plus_bsv.svg
:alt: The scenario h2plus-bsv: BSV driver → molecule → an unstated detector; 0 values stated, 12 assumed, 0 derived, 1 unstated.
```

The scenario h2plus-bsv: BSV driver → molecule → an unstated detector; 0 values stated, 12 assumed, 0 derived, 1 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("h2plus-bsv").draw()
```

- **Explained in:** {ref}`explain: h2plus-bsv <gallery-explain_h2plus-bsv>`
- **Drawn in:** [10.15](../_generated/notebooks/tutorials/10_atoms_and_molecules/15_showcase_two_centre_minimum.ipynb)

(gallery-preset_rasputnyi2024_ln)=
### rasputnyi2024-LN

*scenario preset*

```{image} ../_generated/gallery/preset_rasputnyi2024_LN.svg
:alt: The scenario Rasputnyi et al. 2024: single-mode BSV HHG in 6 um x-cut Mg:LN: BSV driver → material → an unstated detector; 17 values stated, 2 assumed, 3 derived, 0 unstated.
```

The scenario Rasputnyi et al. 2024: single-mode BSV HHG in 6 um x-cut Mg:LN: BSV driver → material → an unstated detector; 17 values stated, 2 assumed, 3 derived, 0 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("rasputnyi2024-LN").draw()
```

- **Explained in:** {ref}`explain: rasputnyi2024-LN <gallery-explain_rasputnyi2024-ln>`
- **Drawn in:** [0.9](../_generated/notebooks/tutorials/00_fundamentals/09_scenarios_questions.ipynb), [4.7](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/07_quantum_light_drives_a_solid.ipynb)

(gallery-preset_rasputnyi2024_asi)=
### rasputnyi2024-aSi

*scenario preset*

```{image} ../_generated/gallery/preset_rasputnyi2024_aSi.svg
:alt: The scenario Rasputnyi et al. 2024: single-mode BSV HHG in 1 um amorphous silicon: BSV driver → material → an unstated detector; 10 values stated, 2 assumed, 2 derived, 2 unstated.
```

The scenario Rasputnyi et al. 2024: single-mode BSV HHG in 1 um amorphous silicon: BSV driver → material → an unstated detector; 10 values stated, 2 assumed, 2 derived, 2 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("rasputnyi2024-aSi").draw()
```

- **Explained in:** {ref}`explain: rasputnyi2024-aSi <gallery-explain_rasputnyi2024-asi>`
- **Drawn in:** no tutorial notebook

(gallery-preset_spasibko2017)=
### spasibko2017

*scenario preset*

```{image} ../_generated/gallery/preset_spasibko2017.svg
:alt: The scenario Spasibko et al. 2017: SHG, THG and FHG in LiNbO3 from BSV: BSV driver → material → an unstated detector; 14 values stated, 2 assumed, 0 derived, 4 unstated.
```

The scenario Spasibko et al. 2017: SHG, THG and FHG in LiNbO3 from BSV: BSV driver → material → an unstated detector; 14 values stated, 2 assumed, 0 derived, 4 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("spasibko2017").draw()
```

- **Explained in:** {ref}`explain: spasibko2017 <gallery-explain_spasibko2017>`
- **Drawn in:** [1.4](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/04_g2_conventions.ipynb)

(gallery-preset_theidel2024)=
### theidel2024

*scenario preset*

```{image} ../_generated/gallery/preset_theidel2024.svg
:alt: The scenario Theidel et al. 2024: quantum-optical signatures of semiconductor HHG: coherent driver → material → an unstated detector; 3 values stated, 2 assumed, 0 derived, 6 unstated.
```

The scenario Theidel et al. 2024: quantum-optical signatures of semiconductor HHG: coherent driver → material → an unstated detector; 3 values stated, 2 assumed, 0 derived, 6 unstated.

```python
from ultrafastq.scenario import Scenario

Scenario.preset("theidel2024").draw()
```

- **Explained in:** {ref}`explain: theidel2024 <gallery-explain_theidel2024>`
- **Drawn in:** no tutorial notebook
