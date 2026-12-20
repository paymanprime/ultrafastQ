# Restyled plots

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The fourteen `viz.plot_*` functions, restyled in the visual language under their old names and signatures.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## The restyled plots

(gallery-plot_wigner)=
### plot_wigner

*restyled plot*

```{image} ../_generated/gallery/plot_wigner.svg
:alt: A Wigner function W(x, p), on the diverging map about zero. An even cat: p against x; negativity = 0.587.
```

A Wigner function W(x, p), on the diverging map about zero. An even cat: p against x; negativity = 0.587.

```python
from ultrafastq.qed import CoherentSuperposition

viz.plot_wigner(CoherentSuperposition([2.0 + 0j, -2.0 + 0j], [1.0, 1.0]), title="an even cat")
```

- **API:** {py:func}`ultrafastq.viz.plot_wigner`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb)

(gallery-plot_photon_statistics)=
### plot_photon_statistics

*restyled plot*

```{image} ../_generated/gallery/plot_photon_statistics.svg
:alt: Photon-number distributions P(n). P(n) against photon number n; legend: coherent (g²=1.00, Q=0.00), thermal (g²=2.00, Q=4.00).
```

Photon-number distributions P(n). P(n) against photon number n; legend: coherent (g²=1.00, Q=0.00), thermal (g²=2.00, Q=4.00).

```python
from ultrafastq.states import coherent_pn, thermal_pn

viz.plot_photon_statistics({"coherent": coherent_pn(2.0, 40), "thermal": thermal_pn(4.0, 300)})
```

- **API:** {py:func}`ultrafastq.viz.plot_photon_statistics`
- **Drawn in:** no tutorial notebook

(gallery-plot_intensity_distribution)=
### plot_intensity_distribution

*restyled plot*

```{image} ../_generated/gallery/plot_intensity_distribution.svg
:alt: Intensity distributions of the drivers, P(I / ⟨I⟩). P(I) · ⟨I⟩ against I / ⟨I⟩; legend: thermal, bsv; coherent: δ(I/⟨I⟩ − 1).
```

Intensity distributions of the drivers, P(I / ⟨I⟩). P(I) · ⟨I⟩ against I / ⟨I⟩; legend: thermal, bsv; coherent: δ(I/⟨I⟩ − 1).

```python
from ultrafastq.drivers import BSVDriver, CoherentDriver, ThermalDriver

viz.plot_intensity_distribution([CoherentDriver(), ThermalDriver(), BSVDriver(1)])
```

- **API:** {py:func}`ultrafastq.viz.plot_intensity_distribution`
- **Drawn in:** no tutorial notebook

(gallery-plot_spectra)=
### plot_spectra

*restyled plot*

```{image} ../_generated/gallery/plot_spectra.svg
:alt: Harmonic spectra. Intensity (norm.) against harmonic order; legend: BSV, mean field; BSV: H77.2.
```

Harmonic spectra. Intensity (norm.) against harmonic order; legend: BSV, mean field; BSV: H77.2.

```python
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm
run = run_experiment(BSVDriver(1), GasJet(0.579), E0, omega, n_samples=8)
viz.plot_spectra({"BSV": (run["harmonics"], run["spectrum"]),
                  "mean field": (run["harmonics"], run["classical_spectrum"])},
                 cutoffs={"BSV": run["cutoff_knee"]}, reference="mean field")
```

- **API:** {py:func}`ultrafastq.viz.plot_spectra`
- **Drawn in:** no tutorial notebook

(gallery-plot_experiment)=
### plot_experiment

*restyled plot*

```{image} ../_generated/gallery/plot_experiment.svg
:alt: The harmonic spectra of a run of run_experiment, with its validity badge. BSV × gas jet | knee H31 → H77; the ensemble's knee rests on its strongest of 8 nodes, not converged; the nodes' mean intensity 0.924 ⟨I⟩: intensity (joint normalization) against harmonic order; legend: ensemble average (BSV), coherent drive, same ⟨I⟩; H77.2 knee, ensemble; H31.0 knee, coherent; ✕ outside validity top node I/I_BSI = 2.11.
```

The harmonic spectra of a run of run\_experiment, with its validity badge. BSV × gas jet \| knee H31 → H77; the ensemble's knee rests on its strongest of 8 nodes, not converged; the nodes' mean intensity 0.924 ⟨I⟩: intensity (joint normalization) against harmonic order; legend: ensemble average (BSV), coherent drive, same ⟨I⟩; H77.2 knee, ensemble; H31.0 knee, coherent; ✕ outside validity top node I/I\_BSI = 2.11.

```python
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm
run = run_experiment(BSVDriver(1), GasJet(0.579), E0, omega, n_samples=8)
viz.plot_experiment(run)
```

- **API:** {py:func}`ultrafastq.viz.plot_experiment`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb)

(gallery-plot_trajectories)=
### plot_trajectories

*restyled plot*

```{image} ../_generated/gallery/plot_trajectories.svg
:alt: Classical trajectories of the three-step model. Return energy (Up) against ionization phase (rad); 3.17 Up (closed form).
```

Classical trajectories of the three-step model. Return energy (Up) against ionization phase (rad); 3.17 Up (closed form).

```python
from ultrafastq.semiclassical import classical_trajectories, ponderomotive_energy
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm
viz.plot_trajectories(classical_trajectories(E0, omega), up=ponderomotive_energy(E0, omega))
```

- **API:** {py:func}`ultrafastq.viz.plot_trajectories`
- **Drawn in:** no tutorial notebook

(gallery-plot_density_matrix)=
### plot_density_matrix

*restyled plot*

```{image} ../_generated/gallery/plot_density_matrix.svg
:alt: A photoelectron density matrix |ρ(E, E′)|. Purity = 0.509: ε against ε′.
```

A photoelectron density matrix \|ρ(E, E′)\|. Purity = 0.509: ε against ε′.

```python
from ultrafastq.measure import spin_orbit_channels

E = np.linspace(0, 10, 201)
viz.plot_density_matrix(spin_orbit_channels(E, 5.0, 0.5, splitting=2.0), E)
```

- **API:** {py:func}`ultrafastq.viz.plot_density_matrix`
- **Drawn in:** no tutorial notebook

(gallery-plot_kraken_traces)=
### plot_kraken_traces

*restyled plot*

```{image} ../_generated/gallery/plot_kraken_traces.svg
:alt: KRAKEN traces S(E, τ). Energy ε against pump–probe delay.
```

KRAKEN traces S(E, τ). Energy ε against pump–probe delay.

```python
from ultrafastq.measure import gaussian_wavepacket, kraken_signal, photoelectron_density_matrix

E = np.linspace(0, 10, 201)
rho = photoelectron_density_matrix(E, [gaussian_wavepacket(E, 5.0, 0.6)])
delays = np.linspace(0, 40, 80)
viz.plot_kraken_traces(kraken_signal(rho, E, 8 * (E[1] - E[0]), delays), E, delays)
```

- **API:** {py:func}`ultrafastq.viz.plot_kraken_traces`
- **Drawn in:** no tutorial notebook

(gallery-plot_homodyne_tomogram)=
### plot_homodyne_tomogram

*restyled plot*

```{image} ../_generated/gallery/plot_homodyne_tomogram.svg
:alt: A homodyne tomogram P(x_θ). x_θ against LO phase θ (rad).
```

A homodyne tomogram P(x\_θ). x\_θ against LO phase θ (rad).

```python
from ultrafastq.states import GaussianState

viz.plot_homodyne_tomogram(GaussianState.squeezed_vacuum(0.9), phases=np.linspace(0, np.pi, 61),
                           x_grid=np.linspace(-5, 5, 201))
```

- **API:** {py:func}`ultrafastq.viz.plot_homodyne_tomogram`
- **Drawn in:** no tutorial notebook

(gallery-plot_schmidt_weights)=
### plot_schmidt_weights

*restyled plot*

```{image} ../_generated/gallery/plot_schmidt_weights.svg
:alt: Schmidt weights λ_k. Schmidt number K = 5.00: weight λ against Schmidt mode index.
```

Schmidt weights λ\_k. Schmidt number K = 5.00: weight λ against Schmidt mode index.

```python
from ultrafastq.theory import sfpg_jsa, sfpg_schmidt_analysis

g = np.linspace(0.05, 1.4, 120)
viz.plot_schmidt_weights(sfpg_schmidt_analysis(sfpg_jsa(g, g, q=3, omega0=0.4, pump_sigma=0.01)))
```

- **API:** {py:func}`ultrafastq.viz.plot_schmidt_weights`
- **Drawn in:** no tutorial notebook

(gallery-plot_buildup)=
### plot_buildup

*restyled plot*

```{image} ../_generated/gallery/plot_buildup.svg
:alt: The buildup of the harmonic field: ⟨n⟩, g² and the squeezing in dB. ⟨n⟩ against time. g²(0) against time; legend: g²(0), squeezed vacuum: 3 + 1/⟨n⟩, its bright limit: 3. Squeezing (dB; > 0: below the vacuum) against time.
```

The buildup of the harmonic field: ⟨n⟩, g² and the squeezing in dB. ⟨n⟩ against time. g²(0) against time; legend: g²(0), squeezed vacuum: 3 + 1/⟨n⟩, its bright limit: 3. Squeezing (dB; \> 0: below the vacuum) against time.

```python
from ultrafastq.dynamics import harmonic_buildup

viz.plot_buildup(harmonic_buildup(B=0.1, C=0.0, D=0.0, n_max=30, t_final=0.5, n_t=20))
```

- **API:** {py:func}`ultrafastq.viz.plot_buildup`
- **Requires:** qutip
- **Drawn in:** no tutorial notebook

(gallery-plot_sideband_comb)=
### plot_sideband_comb

*restyled plot*

```{image} ../_generated/gallery/plot_sideband_comb.svg
:alt: PINEM sideband probabilities. P(k) against electron sideband k (ħω gained).
```

PINEM sideband probabilities. P(k) against electron sideband k (ħω gained).

```python
from ultrafastq.dynamics import pinem_amplitudes

viz.plot_sideband_comb(pinem_amplitudes(0.8, n_max=8))
```

- **API:** {py:func}`ultrafastq.viz.plot_sideband_comb`
- **Drawn in:** no tutorial notebook

(gallery-plot_jsa)=
### plot_jsa

*restyled plot*

```{image} ../_generated/gallery/plot_jsa.svg
:alt: The joint spectral intensity |f(ω_s, ω_i)|² of a joint spectral amplitude. ω_i against ω_s; ⟨ω_s + ω_i⟩ = 0.9983 ± 0.02 (|JSA|²-weighted).
```

The joint spectral intensity \|f(ω\_s, ω\_i)\|² of a joint spectral amplitude. ω\_i against ω\_s; ⟨ω\_s + ω\_i⟩ = 0.9983 ± 0.02 (\|JSA\|²-weighted).

```python
from ultrafastq.theory import sfpg_jsa

ws = np.linspace(0.05, 1.4, 100)
viz.plot_jsa(sfpg_jsa(ws, ws, q=1, omega0=1.0, pump_sigma=0.02), ws, ws)
```

- **API:** {py:func}`ultrafastq.viz.plot_jsa`
- **Drawn in:** no tutorial notebook

(gallery-plot_rabbitt)=
### plot_rabbitt

*restyled plot*

```{image} ../_generated/gallery/plot_rabbitt.svg
:alt: RABBITT sidebands against the delay. Visibility = 1.000 (coherent ref: 1.000): sideband yield against XUV–IR delay (a.u.).
```

RABBITT sidebands against the delay. Visibility = 1.000 (coherent ref: 1.000): sideband yield against XUV–IR delay (a.u.).

```python
from ultrafastq.expdesign import rabbitt_sidebands

delays = np.linspace(0, 300, 400)
viz.plot_rabbitt(rabbitt_sidebands(delays, 0.057, atomic_phase=0.4), delays)
```

- **API:** {py:func}`ultrafastq.viz.plot_rabbitt`
- **Drawn in:** no tutorial notebook
