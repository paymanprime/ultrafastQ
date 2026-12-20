# Explanations

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

`viz.explain(scenario)`: what a scenario builds, what happens in it and what it gives, as one figure. The observable is computed with the scenario's own model and cached by its fingerprint; a panel whose values the scenario leaves unstated is a card that names them.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## The ten presets explained

(gallery-explain_heimerl2024)=
### heimerl2024

*explanation of a preset*

```{image} ../_generated/gallery/explain_heimerl2024.svg
:alt: Explaining heimerl2024: the setup (BSV driver on a metal tip (multiphoton emission)); the mechanism, electron counting at a metal tip (computed, ? validity unknown); and the observable, electron number per pulse (computed, ? validity unknown).
```

Explaining heimerl2024: the setup (BSV driver on a metal tip (multiphoton emission)); the mechanism, electron counting at a metal tip (computed, ? validity unknown); and the observable, electron number per pulse (computed, ? validity unknown).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("heimerl2024"))
```

- **The preset drawn alone:** {ref}`heimerl2024 <gallery-preset_heimerl2024>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** no tutorial notebook

(gallery-explain_heimerl2025)=
### heimerl2025

*explanation of a preset*

```{image} ../_generated/gallery/explain_heimerl2025.svg
:alt: Explaining heimerl2025: the setup (BSV driver on a metal tip (emission)); the mechanism, electron counting at a metal tip (computed, ✓ valid); and the observable, post-selected electron spectra (plateau and cut-off) (outlined by its closed forms).
```

Explaining heimerl2025: the setup (BSV driver on a metal tip (emission)); the mechanism, electron counting at a metal tip (computed, ✓ valid); and the observable, post-selected electron spectra (plateau and cut-off) (outlined by its closed forms).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("heimerl2025"))
```

- **The preset drawn alone:** {ref}`heimerl2025 <gallery-preset_heimerl2025>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** no tutorial notebook

(gallery-explain_kern2026)=
### kern2026

*explanation of a preset*

```{image} ../_generated/gallery/explain_kern2026.svg
:alt: Explaining kern2026: the setup (BSV (Schmidt modes) on the free field); the mechanism, single shots of bright squeezed vacuum (computed, ? validity unknown); and the observable, pulse durations (computed, ? validity unknown).
```

Explaining kern2026: the setup (BSV (Schmidt modes) on the free field); the mechanism, single shots of bright squeezed vacuum (computed, ? validity unknown); and the observable, pulse durations (computed, ? validity unknown).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("kern2026"))
```

- **The preset drawn alone:** {ref}`kern2026 <gallery-preset_kern2026>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** no tutorial notebook

(gallery-explain_lemieux2025)=
### lemieux2025

*explanation of a preset*

```{image} ../_generated/gallery/explain_lemieux2025.svg
:alt: Explaining lemieux2025: the setup (coherent pump + BSV seed on a material (phenomenological response)); the mechanism, no mechanism: the coherent pump + BSV seed (not implemented); and the observable, g2 of the high-harmonic sidebands (not implemented).
```

Explaining lemieux2025: the setup (coherent pump + BSV seed on a material (phenomenological response)); the mechanism, no mechanism: the coherent pump + BSV seed (not implemented); and the observable, g2 of the high-harmonic sidebands (not implemented).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("lemieux2025"))
```

- **The preset drawn alone:** {ref}`lemieux2025 <gallery-preset_lemieux2025>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** no tutorial notebook

(gallery-explain_argon-bsv)=
### argon-bsv

*explanation of a preset*

```{image} ../_generated/gallery/explain_argon-bsv.svg
:alt: Explaining argon-bsv: the setup (BSV driver on an atom (strong-field approximation)); the mechanism, the intensity ensemble of quantum-driven HHG (computed, ✕ outside validity: top node I/I_BSI = 2.11); and the observable, a run's harmonic spectra (computed, ✕ outside validity: top node I/I_BSI = 2.11).
```

Explaining argon-bsv: the setup (BSV driver on an atom (strong-field approximation)); the mechanism, the intensity ensemble of quantum-driven HHG (computed, ✕ outside validity: top node I/I\_BSI = 2.11); and the observable, a run's harmonic spectra (computed, ✕ outside validity: top node I/I\_BSI = 2.11).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("argon-bsv"))
```

- **The preset drawn alone:** {ref}`argon-bsv <gallery-preset_argon_bsv>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [2.14](../_generated/notebooks/tutorials/02_quantum_hhg/14_showcase_harmonic_statistics.ipynb), [2.15](../_generated/notebooks/tutorials/02_quantum_hhg/15_showcase_conditional_driver.ipynb), [3.13](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/13_showcase_attosecond_metrology.ipynb), [5.11](../_generated/notebooks/tutorials/05_propagation_and_decoherence/11_showcase_macroscopic_g2.ipynb), [6.12](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/12_showcase_electron_clamp.ipynb)

(gallery-explain_h2plus-bsv)=
### h2plus-bsv

*explanation of a preset*

```{image} ../_generated/gallery/explain_h2plus-bsv.svg
:alt: Explaining h2plus-bsv: the setup (BSV driver on a molecule (3-D TDSE)); the mechanism, two-centre interference (computed, ! caution: q_min / q_cutoff = 0.963); and the observable, burst spectra and the two-centre minimum (computed, ! caution: the driver's law, a coherent single-trajectory proxy at ⟨I⟩).
```

Explaining h2plus-bsv: the setup (BSV driver on a molecule (3-D TDSE)); the mechanism, two-centre interference (computed, ! caution: q\_min / q\_cutoff = 0.963); and the observable, burst spectra and the two-centre minimum (computed, ! caution: the driver's law, a coherent single-trajectory proxy at ⟨I⟩).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("h2plus-bsv"))
```

- **The preset drawn alone:** {ref}`h2plus-bsv <gallery-preset_h2plus_bsv>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** [10.15](../_generated/notebooks/tutorials/10_atoms_and_molecules/15_showcase_two_centre_minimum.ipynb)

(gallery-explain_rasputnyi2024-ln)=
### rasputnyi2024-LN

*explanation of a preset*

```{image} ../_generated/gallery/explain_rasputnyi2024-LN.svg
:alt: Explaining rasputnyi2024-LN: the setup (BSV driver on a material (phenomenological response)); the mechanism, intensity law of the scenario's BSV driver, M = 1 (computed, ! caution: law, bright limit); and the observable, yield against mean intensity (computed, ✕ outside validity: largest |log₁₀(model/measured)| of the enhancement = 1.54).
```

Explaining rasputnyi2024-LN: the setup (BSV driver on a material (phenomenological response)); the mechanism, intensity law of the scenario's BSV driver, M = 1 (computed, ! caution: law, bright limit); and the observable, yield against mean intensity (computed, ✕ outside validity: largest \|log₁₀(model/measured)\| of the enhancement = 1.54).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("rasputnyi2024-LN"))
```

- **The preset drawn alone:** {ref}`rasputnyi2024-LN <gallery-preset_rasputnyi2024_ln>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** no tutorial notebook

(gallery-explain_rasputnyi2024-asi)=
### rasputnyi2024-aSi

*explanation of a preset*

```{image} ../_generated/gallery/explain_rasputnyi2024-aSi.svg
:alt: Explaining rasputnyi2024-aSi: the setup (BSV driver on a material (phenomenological response)); the mechanism, intensity law of the scenario's BSV driver, M = 1 (computed, ! caution: law, bright limit); and the observable, yield against mean intensity (computed, ✕ outside validity: largest |model − measured| exponent of the shot-resolved BSV yields = 1.9).
```

Explaining rasputnyi2024-aSi: the setup (BSV driver on a material (phenomenological response)); the mechanism, intensity law of the scenario's BSV driver, M = 1 (computed, ! caution: law, bright limit); and the observable, yield against mean intensity (computed, ✕ outside validity: largest \|model − measured\| exponent of the shot-resolved BSV yields = 1.9).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("rasputnyi2024-aSi"))
```

- **The preset drawn alone:** {ref}`rasputnyi2024-aSi <gallery-preset_rasputnyi2024_asi>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** no tutorial notebook

(gallery-explain_spasibko2017)=
### spasibko2017

*explanation of a preset*

```{image} ../_generated/gallery/explain_spasibko2017.svg
:alt: Explaining spasibko2017: the setup (BSV driver on a material (perturbative response)); the mechanism, photon-number distribution of the BSV driver (computed, ✓ valid); and the observable, g(n) enhancement (computed, ✕ outside validity: g(4) of the driver's law against the measured enhancement, in standard errors = 4.08).
```

Explaining spasibko2017: the setup (BSV driver on a material (perturbative response)); the mechanism, photon-number distribution of the BSV driver (computed, ✓ valid); and the observable, g(n) enhancement (computed, ✕ outside validity: g(4) of the driver's law against the measured enhancement, in standard errors = 4.08).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("spasibko2017"))
```

- **The preset drawn alone:** {ref}`spasibko2017 <gallery-preset_spasibko2017>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** no tutorial notebook

(gallery-explain_theidel2024)=
### theidel2024

*explanation of a preset*

```{image} ../_generated/gallery/explain_theidel2024.svg
:alt: Explaining theidel2024: the setup (coherent driver on a material (phenomenological response)); the mechanism, intensity law of the scenario's coherent driver (computed, ? validity unknown); and the observable, harmonic photon statistics (cross-correlations, two-mode squeezing) (not implemented).
```

Explaining theidel2024: the setup (coherent driver on a material (phenomenological response)); the mechanism, intensity law of the scenario's coherent driver (computed, ? validity unknown); and the observable, harmonic photon statistics (cross-correlations, two-mode squeezing) (not implemented).

```python
from ultrafastq.scenario import Scenario

viz.explain(Scenario.preset("theidel2024"))
```

- **The preset drawn alone:** {ref}`theidel2024 <gallery-preset_theidel2024>`
- **API:** {py:func}`ultrafastq.viz.explain`, {py:func}`ultrafastq.viz.explain_scene`
- **Drawn in:** no tutorial notebook

## The table of defaults: 27 kinds

An explanation draws the view and the observable that the table of defaults gives the scenario's (target, driver) kinds; a kind with no implementation draws a card that says so.

| Kind | Mechanism | Observable | Route |
| --- | --- | --- | --- |
| `driver/coherent` | three\_step (on atom/sfa) | harmonic spectrum | experiment.run\_experiment (the SFA at the sampling rule) |
| `driver/bsv` | intensity\_ensemble (on atom/sfa) | harmonic spectrum | experiment.run\_experiment (the SFA at the sampling rule) |
| `driver/thermal` | intensity\_ensemble (on atom/sfa) | harmonic spectrum | experiment.run\_experiment (the SFA at the sampling rule) |
| `driver/bsv_schmidt` | single\_shots (on atom/sfa) | harmonic spectrum | experiment.run\_experiment (the SFA at the sampling rule) |
| `driver/amplitude_squeezed` | phase\_space (on atom/sfa) | harmonic spectrum | experiment.run\_experiment (the SFA at the sampling rule) |
| `driver/phase_squeezed` | phase\_space (on atom/sfa) | harmonic spectrum | experiment.run\_experiment (the SFA at the sampling rule) |
| `driver/two_colour` | field\_object (on atom/sfa) | harmonic spectrum | experiment.run\_experiment (the SFA at the sampling rule) |
| `driver/bicircular` | bicircular\_rosette (on atom/sfa) | allowed orders and helicities | structured\_light.bicircular\_allowed\_harmonics (outline: run\_experiment refuses a rotating field) |
| `driver/heavy_tail` | intensity\_law (on atom/sfa) | refused | run\_experiment refuses a law whose mean and variance diverge |
| `driver/pump_plus_bsv_seed` | not-implemented card (on atom/sfa) | not implemented | build() raises NotImplementedError |
| `target/atom/sfa` | by the driver | harmonic spectrum | experiment.run\_experiment (the SFA at the sampling rule) |
| `target/atom/tdse1d` | three\_step | harmonic spectrum | experiment.run\_experiment (the 1D TDSE, seconds per shot) |
| `target/atom/tdse3d` | orbitals | harmonic spectrum | experiment.run\_experiment (the 3D TDSE, a minute or more per shot) |
| `target/molecule/tdse3d` | two\_centre | burst spectra and the two-centre minimum | tdse3d.molecular\_spectra.single\_trajectory\_spectra (about 45 s) |
| `target/material/sbe` | band\_transitions | harmonic spectrum | solids.SolidResponse.response |
| `target/material/phenomenological` | intensity\_law | yield against mean intensity | qhhg.bsv\_solid\_hhg.harmonic\_yield |
| `target/material/perturbative` | photon\_ladder | g(n) enhancement | qhhg.superbunching |
| `target/tip/multiphoton` | electron\_counting | electron number P(N) | theory.bsv\_photoemission\_statistics |
| `target/tip/metal_emission` | electron\_counting | electron number P(N) | strong\_field.tip\_statistics.electron\_statistics |
| `target/free_field/none` | by the driver | pulse durations | bsv\_source.single\_shot\_ensemble |
| `medium/gas_jet` | the target's | the observable is the single atom's; the jet's macroscopic g2 is questions.explain('macroscopic\_harmonic\_g2', scenario) | — |
| `medium/film` | the target's | the geometry only | — |
| `detector/spectrometer` | — | the spectrum as the spectrometer records it (its record, drawn dotted) | — |
| `detector/pnr` | — | the harmonic photon statistics a PNR detector records: questions.explain('harmonic\_statistics', scenario, order=..., coupling=...) | — |
| `detector/click` | — | the harmonic click statistics: questions.explain('harmonic\_statistics', scenario, order=..., coupling=...) | — |
| `detector/homodyne` | — | the quadrature statistics: no route of the library computes them for a scenario yet | — |
| `detector/electron_counter` | — | P(N) through the counter (drawn dotted) | — |
