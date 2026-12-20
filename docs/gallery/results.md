# Result views

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

`viz.draw(result)` for the results, reports and function dicts of the library: each example makes a result with the producer's own call, then draws it. A badge is read from the producer's own statement, never ✓ without a check; where the result records what made it, a strip of that setup sits above it.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Schema views

(gallery-res_spectrum)=
### spectrum

*harmonic spectra: the ensemble and the mean field, joint normalization · result view*

```{image} ../_generated/gallery/res_spectrum.svg
:alt: Harmonic spectra of a run (BSV driver, gas jet), drawn from its typed results.Spectrum: the ensemble average and the coherent drive at the mean intensity, jointly normalized; knees H77.2 and H31.0, ends of the fall-off (−25 dB) H82.7 and H37.4. Badge: ✕ outside validity (top node I/I_BSI = 2.11).
```

Harmonic spectra of a run (BSV driver, gas jet), drawn from its typed results.Spectrum: the ensemble average and the coherent drive at the mean intensity, jointly normalized; knees H77.2 and H31.0, ends of the fall-off (−25 dB) H82.7 and H37.4. Badge: ✕ outside validity (top node I/I\_BSI = 2.11).

```python
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm

spectrum = run_experiment(BSVDriver(1), GasJet(0.579), E0, omega, n_samples=8, typed=True)
viz.draw(spectrum)
```

- **Draws:** `results.Spectrum`
- **Made by:** `experiment.run_experiment`, `results.Spectrum.from_run`
- **Badge from:** `extra` · **strip from:** `inputs`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[spectrum]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [0.13](../_generated/notebooks/tutorials/00_fundamentals/13_results_provenance.ipynb), [10.2](../_generated/notebooks/tutorials/10_atoms_and_molecules/02_hhg_in_3d.ipynb), [10.4](../_generated/notebooks/tutorials/10_atoms_and_molecules/04_noble_gases_sae.ipynb)

(gallery-res_gaussian_result)=
### gaussian_result

*the covariance ellipse of each harmonic mode, with its squeezing · result view*

```{image} ../_generated/gallery/res_gaussian_result.svg
:alt: The Gaussian state of 3 harmonic modes: each mode's minimum and maximum variance against the vacuum in dB, and its covariance ellipse (the 1/e contour of its Wigner function), 3 drawn, the vacuum dashed. Badge: ? validity unknown.
```

The Gaussian state of 3 harmonic modes: each mode's minimum and maximum variance against the vacuum in dB, and its covariance ellipse (the 1/e contour of its Wigner function), 3 drawn, the vacuum dashed. Badge: ? validity unknown.

```python
from ultrafastq.drivers import ThermalDriver
from ultrafastq.experiment import harmonic_quantum_state
from ultrafastq.media import GasJet
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm

# in the displacement picture (component="coherent", exact for this P-representable driver) each node's harmonics
# are coherent, and the thermal law's mixture carries their spread as excess noise
state = harmonic_quantum_state(ThermalDriver(), GasJet(0.579), E0, omega, orders=(9, 11, 13), n_samples=6,
                               coupling=500.0, component="coherent", typed=True)
viz.draw(state)
```

- **Draws:** `results.GaussianResult`
- **Made by:** `experiment.harmonic_quantum_state`, `results.GaussianResult.from_harmonic_state`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[gaussian_result]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** no tutorial notebook

(gallery-res_certification)=
### certification

*a certification test: its statistic and p-value, certified or not · result view*

```{image} ../_generated/gallery/res_certification.svg
:alt: A certification test (certify_eos): p ≤ 2.44e-4 against 0.05, certified at 95 %.
```

A certification test (certify\_eos): p ≤ 2.44e-4 against 0.05, certified at 95 %.

```python
from ultrafastq.atto_interferometry.eos_detection import certify_eos, sample_eos_run
from ultrafastq.atto_interferometry.field_fluctuations import eos_sampling_variance
from ultrafastq.results import Certification

ev = eos_sampling_variance(1e8, squeeze_M=2.0, tau=np.linspace(0, 1 / 40e12, 64, endpoint=False))
run = sample_eos_run(ev["ratio"], 0.02, 1e8, 10 ** 6, np.random.default_rng(4))
test = certify_eos(run, ev["tau"], ev["modulation_frequency"], n_null=4096)
viz.draw(Certification.from_test(test, test="certify_eos"))
```

- **Draws:** `results.Certification`
- **Made by:** `expdata.certify_squeezing_calibrated`, `expdata.certify_against_calibration`, `results.Certification.from_test`
- **Badge from:** `statement` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[certification]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [3.7](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/07_electro_optic_sampling.ipynb), [3.10](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/10_streaking_certification.ipynb), [7.9](../_generated/notebooks/tutorials/07_detection_inference_evidence/09_lab_data_to_certified_claim.ipynb)

(gallery-res_design_estimate)=
### design_estimate

*a design number with its band and method · result view*

```{image} ../_generated/gallery/res_design_estimate.svg
:alt: A design estimate: shots to certify a sub-shot-noise cutoff variance = 174 repetitions, band 174 to 696 (chi-square law of a variance estimate, self-calibrated reference). Badge: ? validity unknown.
```

A design estimate: shots to certify a sub-shot-noise cutoff variance = 174 repetitions, band 174 to 696 (chi-square law of a variance estimate, self-calibrated reference). Badge: ? validity unknown.

```python
from ultrafastq.qhhg import shots_to_certify_sub_sql

viz.draw(shots_to_certify_sub_sql(0.8))
```

- **Draws:** `results.DesignEstimate`
- **Made by:** `hhg_click_statistics.shots_to_certify_antibunching`, `qhhg.shots_to_certify_sub_sql`, `applications.fluctuation_sensitivity`, `results.DesignEstimate.from_band`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[design_estimate]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [0.13](../_generated/notebooks/tutorials/00_fundamentals/13_results_provenance.ipynb), [2.2](../_generated/notebooks/tutorials/02_quantum_hhg/02_bsv_cutoff_and_force.ipynb)

(gallery-res_helicity_spectrum)=
### helicity_spectrum

*helicity-resolved yields, the forbidden orders marked · result view*

```{image} ../_generated/gallery/res_helicity_spectrum.svg
:alt: Helicity-resolved harmonic yields for orders 1 to 6, photon counting against mean field, forbidden orders 3, 6, the helicity contrast and the mixture's g² per order. Badge: ? validity unknown.
```

Helicity-resolved harmonic yields for orders 1 to 6, photon counting against mean field, forbidden orders 3, 6, the helicity contrast and the mixture's g² per order. Badge: ? validity unknown.

```python
from ultrafastq.applications import forbidden_harmonic_spectrum
from ultrafastq.media import BicircularDriver, SBEMedium, gapped_graphene

medium = SBEMedium(gapped_graphene(m=0.03), n_k=8, T2=100.0, dt_max=0.25, grid="lattice")
# a linearly polarized squeezed-vacuum mode at ω breaks the dynamical symmetry shot by shot, so photon counting and
# the mean field differ at the forbidden orders; 8 cycles and 16 shots (about 80 s)
driver = BicircularDriver(0.012, 0.012, 0.057, quantum_frequency=1, quantum_polarization="linear_x",
                          sigma_max=0.004, sigma_min=0.0005)
spectrum = forbidden_harmonic_spectrum(driver, medium, orders=range(1, 7), n_samples=16, n_cycles=8,
                                       pts_per_cycle=32, typed=True)
viz.draw(spectrum)
```

- **Draws:** `results.HelicitySpectrum`
- **Made by:** `applications.forbidden_harmonic_spectrum`, `results.HelicitySpectrum.from_dict`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[helicity_spectrum]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [4.10](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/10_forbidden_harmonics.ipynb)

(gallery-res_chain_response)=
### chain_response

*a chain's harmonic spectrum and the squeezing of its emission · result view*

```{image} ../_generated/gallery/res_chain_response.svg
:alt: A 8-cell chain (winding number 1, 2 edge states): its harmonic spectrum and the reduction of the minimum quadrature variance of its emission below the vacuum's ½ per squared coupling (second order in g), at most 2.11e-6 at g = 0.001. Badge: ? validity unknown.
```

A 8-cell chain (winding number 1, 2 edge states): its harmonic spectrum and the reduction of the minimum quadrature variance of its emission below the vacuum's ½ per squared coupling (second order in g), at most 2.11e-6 at g = 0.001. Badge: ? validity unknown.

```python
from ultrafastq.media import SSHChain
from ultrafastq.qed.current_correlation import squeezing_spectrum
from ultrafastq.results import ChainResponse

chain = SSHChain(n_cells=8, v=0.06, w=0.10)
sq = squeezing_spectrum(chain, 0.003, 0.0285, np.linspace(0.02, 0.2, 40), n_cycles=4, pts_per_cycle=60)
viz.draw(ChainResponse.from_squeezing(chain, sq))
```

- **Draws:** `results.ChainResponse`
- **Made by:** `results.ChainResponse.from_squeezing`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[chain_response]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [4.8](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/08_topological_chains.ipynb)

(gallery-res_propagation_record)=
### propagation_record

*coherence, purity and minimum variance along the medium · result view*

```{image} ../_generated/gallery/res_propagation_record.svg
:alt: A driver's node mixture along the medium (5 slices to z = 10.58 µm): its loss of coherence, its Gaussian purity and the minimum variance of the node mixture. Badge: ? validity unknown.
```

A driver's node mixture along the medium (5 slices to z = 10.58 µm): its loss of coherence, its Gaussian purity and the minimum variance of the node mixture. Badge: ? validity unknown.

```python
from ultrafastq.drivers import BSVDriver
from ultrafastq.media import GasJet
from ultrafastq.propagation import propagate_driver_state
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm

record = propagate_driver_state(BSVDriver(1), GasJet(0.579), E0, omega, 1e-6, 2e5, n_slices=5, n_samples=4,
                                typed=True, n_photons=2e12, n_cycles=4, pts_per_cycle=100)
viz.draw(record)
```

- **Draws:** `results.PropagationRecord`
- **Made by:** `propagation.propagate_driver_state`, `results.PropagationRecord.from_propagation`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[propagation_record]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [5.6](../_generated/notebooks/tutorials/05_propagation_and_decoherence/06_quantized_propagation.ipynb)

(gallery-res_mode_spectrum)=
### mode_spectrum

*the mode number and the marginal width along the crystal · result view*

```{image} ../_generated/gallery/res_mode_spectrum.svg
:alt: The Schmidt-mode structure of a squeezed-vacuum source at gain 3: the mode number along the crystal against its low-gain value 2.12, and the marginal width.
```

The Schmidt-mode structure of a squeezed-vacuum source at gain 3: the mode number along the crystal against its low-gain value 2.12, and the marginal width.

```python
from ultrafastq.bsv_source import double_gaussian_jsa, gain_dependent_modes

om = np.linspace(-4, 4, 48)
viz.draw(gain_dependent_modes(double_gaussian_jsa(om, 1.0, 0.25), 3.0, omega=om, typed=True))
```

- **Draws:** `results.ModeSpectrum`
- **Made by:** `bsv_source.gain_dependent_modes`, `results.ModeSpectrum.from_gain_dependent`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[mode_spectrum]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [1.3](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/03_gain_dependent_modes_and_time_ordering.ipynb)

## Report views

(gallery-res_drive_samples)=
### drive_samples

*a driver's weighted draws and their intensity histogram · result view*

```{image} ../_generated/gallery/res_drive_samples.svg
:alt: 256 weighted draws of a driver (BSVDriver) in the Wigner representation by quadrature: the amplitudes in phase space and the intensity density, weighted mean 2.5 (n̄ + ½). Badge: ? validity unknown.
```

256 weighted draws of a driver (BSVDriver) in the Wigner representation by quadrature: the amplitudes in phase space and the intensity density, weighted mean 2.5 (n̄ + ½). Badge: ? validity unknown.

```python
from ultrafastq.drivers import BSVDriver, sample_drive

samples = sample_drive(BSVDriver(1), "wigner", 16, method="quadrature", nbar=2.0)
viz.draw(samples)
```

- **Draws:** `drivers.DriveSamples`
- **Made by:** `drivers.sample_drive`
- **Badge from:** `none` · **strip from:** `meta`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[drive_samples]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [1.6](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/06_bsv_driver_phase_space.ipynb), [1.7](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/07_intensity_ensemble.ipynb)

(gallery-res_drive_estimate)=
### drive_estimate

*an estimate with its standard error and effective sample size · result view*

```{image} ../_generated/gallery/res_drive_estimate.svg
:alt: An estimate over a driver's draws: ⟨a†a⟩ = 2 (none), effective sample size 20.86. Badge: ? validity unknown.
```

An estimate over a driver's draws: ⟨a†a⟩ = 2 (none), effective sample size 20.86. Badge: ? validity unknown.

```python
from ultrafastq.drivers import BSVDriver, normal_order_moment, sample_drive

samples = sample_drive(BSVDriver(1), "wigner", 16, method="quadrature", nbar=2.0)
viz.draw(normal_order_moment(samples, 1, 1), reference=2.0, reference_label="n̄ =")
```

- **Draws:** `drivers.DriveEstimate`
- **Made by:** `drivers.normal_order_moment`, `drivers.estimate`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[drive_estimate]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [1.6](../_generated/notebooks/tutorials/01_bright_squeezed_vacuum/06_bsv_driver_phase_space.ipynb)

(gallery-res_unfolding)=
### unfolding

*the measured and the unfolded distributions, with the unfolding's diagnostics · result view*

```{image} ../_generated/gallery/res_unfolding.svg
:alt: A tikhonov unfolding of a 7-outcome distribution: the measured and the unfolded probabilities against the truth (Poisson(1.5), cut at 6), condition number 28.04, residual 1.60e-7. Badge: ? validity unknown.
```

A tikhonov unfolding of a 7-outcome distribution: the measured and the unfolded probabilities against the truth (Poisson(1.5), cut at 6), condition number 28.04, residual 1.60e-7. Badge: ? validity unknown.

```python
from ultrafastq.measure.response import efficiency_confusion

cm = efficiency_confusion(0.7, 6)
p = np.exp(-1.5) * 1.5 ** np.arange(7) / np.array([1, 1, 2, 6, 24, 120, 720])
viz.draw(cm.invert(cm.apply(p / p.sum()))[1], truth=p / p.sum(), truth_label="Poisson(1.5), cut at 6")
```

- **Draws:** `measure.UnfoldingReport`
- **Made by:** `measure.response.ConfusionMatrix.invert`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[unfolding]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [6.9](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/09_photon_and_electron_counting.ipynb), [7.2](../_generated/notebooks/tutorials/07_detection_inference_evidence/02_detector_realism.ipynb)

(gallery-res_mixture_moments)=
### mixture_moments

*the covariance ellipse of a Gaussian mixture, its internal and mean parts · result view*

```{image} ../_generated/gallery/res_mixture_moments.svg
:alt: The first and second moments of a Gaussian mixture (mode 0 of 1): the covariance a measurement sees, minimum variance 0.6344, against a member's average covariance at the members' rms distance 2. Badge: ? validity unknown.
```

The first and second moments of a Gaussian mixture (mode 0 of 1): the covariance a measurement sees, minimum variance 0.6344, against a member's average covariance at the members' rms distance 2. Badge: ? validity unknown.

```python
from ultrafastq.channels import MixtureMoments, fibre
from ultrafastq.gaussian_multimode import MultimodeGaussianState

state = MultimodeGaussianState(np.array([2.0, 0.0]), 0.5 * np.eye(2))
viz.draw(MixtureMoments.from_state(state).through(fibre(1.0, gawbs_phase_variance_per_length=0.3)))
```

- **Draws:** `channels.MixtureMoments`
- **Made by:** `channels.MixtureMoments.through`, `propagation.quantum_open.propagate_open`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[mixture_moments]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [0.5](../_generated/notebooks/tutorials/00_fundamentals/05_channels.ipynb), [5.12](../_generated/notebooks/tutorials/05_propagation_and_decoherence/12_design_squeezing_survival.ipynb)

(gallery-res_propagation_result)=
### propagation_result

*the state after a channel chain, the chain as the strip · result view*

```{image} ../_generated/gallery/res_propagation_result.svg
:alt: A state after a chain of 0 sources and 2 channels: mode 0's covariance ellipse, minimum variance 0.2472. Badge: ? validity unknown.
```

A state after a chain of 0 sources and 2 channels: mode 0's covariance ellipse, minimum variance 0.2472. Badge: ? validity unknown.

```python
from ultrafastq.channels import GaussianChannel, propagate
from ultrafastq.gaussian_multimode import MultimodeGaussianState

state = MultimodeGaussianState(np.zeros(2), np.diag([0.5 * np.exp(-1.0), 0.5 * np.exp(1.0)]))   # squeezed, r = 0.5
layout = [GaussianChannel.rotation([0.3]), GaussianChannel.loss([0.8])]
viz.draw(propagate(state, layout, record=True))
```

- **Draws:** `channels.PropagationResult`
- **Made by:** `channels.propagate`
- **Badge from:** `none` · **strip from:** `record`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[propagation_result]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [0.5](../_generated/notebooks/tutorials/00_fundamentals/05_channels.ipynb), [5.3](../_generated/notebooks/tutorials/05_propagation_and_decoherence/03_covariance_propagator.ipynb), [5.5](../_generated/notebooks/tutorials/05_propagation_and_decoherence/05_collective_emission.ipynb)

(gallery-res_response_batch)=
### response_batch

*per-sample spectra on the batch's harmonics · result view*

```{image} ../_generated/gallery/res_response_batch.svg
:alt: A response batch of 6 field samples: harmonic intensities and harmonic amplitudes on 20 harmonics, one line per sample and their unweighted mean. Badge: ? validity unknown.
```

A response batch of 6 field samples: harmonic intensities and harmonic amplitudes on 20 harmonics, one line per sample and their unweighted mean. Badge: ? validity unknown.

```python
from ultrafastq.drivers import BSVDriver, sample_drive
from ultrafastq.media import GasJet
from ultrafastq.qo_core.adapters import MediumResponse
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm

draws = sample_drive(BSVDriver(1), "husimi", 6, method="plain", mean_E0=E0, omega=omega, n_cycles=4)
response = MediumResponse(GasJet(0.579), omega, n_cycles=4, pts_per_cycle=100, orders=tuple(range(1, 40, 2)))
viz.draw(response.response(draws.field_fns(), ("harmonic_intensities", "harmonic_amplitudes")))
```

- **Draws:** `qo_core.ResponseBatch`
- **Made by:** `qo_core.adapters.MediumResponse.response`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[response_batch]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [4.3](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/03_intraband_interband_zno.ipynb)

(gallery-res_validity_report)=
### validity_report

*a validity report: its verdict and diagnostics · result view*

```{image} ../_generated/gallery/res_validity_report.svg
:alt: A validity report: verdict valid, 1 diagnostic.
```

A validity report: verdict valid, 1 diagnostic.

```python
from ultrafastq.phasespace import squeezed_vacuum, squeezing_for_nbar
from ultrafastq.qhhg.routes import run_route
from ultrafastq.qo_core.types import FieldMap, ResponseBatch
from ultrafastq.theory.expansion import DerivativeSpec


class _FourthPower:
    """A response model whose observable is the peak field to the fourth power."""

    name = "fourth-power"
    capabilities = frozenset()

    def response(self, fields, observables):
        return ResponseBatch({"harmonic_intensities": np.array([[np.abs(f.amplitudes[0]) ** 4] for f in fields])})


fm = FieldMap(0.057, 100.0, (lambda t: np.ones_like(np.asarray(t, float)),), (0.01,))
sv = squeezed_vacuum(squeezing_for_nbar(2.0), field_map=fm)
route = run_route("husimi+moyal", _FourthPower(), sv, order=2, method="quadrature", n_per_dim=12,
                  spec=DerivativeSpec(rel_step=0.3, levels=3))
viz.draw(route.validity)
```

- **Draws:** `qo_core.ValidityReport`
- **Made by:** `qhhg.routes.run_route`, `questions.route_validity`
- **Badge from:** `statement` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[validity_report]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [10.15](../_generated/notebooks/tutorials/10_atoms_and_molecules/15_showcase_two_centre_minimum.ipynb)

(gallery-res_route_result)=
### route_result

*a route's value with its budget and corrections · result view*

```{image} ../_generated/gallery/res_route_result.svg
:alt: The value of the route husimi+moyal (normal order): 14, with 4 correction terms.
```

The value of the route husimi+moyal (normal order): 14, with 4 correction terms.

```python
from ultrafastq.phasespace import squeezed_vacuum, squeezing_for_nbar
from ultrafastq.qhhg.routes import run_route
from ultrafastq.qo_core.types import FieldMap, ResponseBatch
from ultrafastq.theory.expansion import DerivativeSpec


class _FourthPower:
    """A response model whose observable is the peak field to the fourth power."""

    name = "fourth-power"
    capabilities = frozenset()

    def response(self, fields, observables):
        return ResponseBatch({"harmonic_intensities": np.array([[np.abs(f.amplitudes[0]) ** 4] for f in fields])})


fm = FieldMap(0.057, 100.0, (lambda t: np.ones_like(np.asarray(t, float)),), (0.01,))
sv = squeezed_vacuum(squeezing_for_nbar(2.0), field_map=fm)
route = run_route("husimi+moyal", _FourthPower(), sv, order=2, method="quadrature", n_per_dim=12,
                  spec=DerivativeSpec(rel_step=0.3, levels=3))
viz.draw(route, reference=14.0, reference_label="⟨a†²a²⟩ = 3n̄² + n̄ =")
```

- **Draws:** `qo_core.RouteResult`
- **Made by:** `qhhg.routes.run_route`
- **Badge from:** `field:validity` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[route_result]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** no tutorial notebook

(gallery-res_observable_result)=
### observable_result

*an observable's value with its representation · result view*

```{image} ../_generated/gallery/res_observable_result.svg
:alt: The observable min_variance in the Gaussian representation: 0.18393972. Badge: ? validity unknown.
```

The observable min\_variance in the Gaussian representation: 0.18393972. Badge: ? validity unknown.

```python
from ultrafastq.observables import evaluate
from ultrafastq.states import GaussianState

viz.draw(evaluate("min_variance", GaussianState.squeezed_vacuum(0.5)), reference=float(np.exp(-1.0) / 2),
         reference_label="e⁻²ʳ/2 =")
```

- **Draws:** `observables.ObservableResult`
- **Made by:** `observables.evaluate`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[observable_result]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [0.6](../_generated/notebooks/tutorials/00_fundamentals/06_measurements_observables.ipynb), [7.5](../_generated/notebooks/tutorials/07_detection_inference_evidence/05_nonclassicality_witnesses.ipynb)

(gallery-res_markov_report)=
### markov_report

*the bath correlation time against the system's timescale · result view*

```{image} ../_generated/gallery/res_markov_report.svg
:alt: A Markov report: τ_bath/τ_system = 0.02 against the threshold 0.1, the flatness not supplied; valid under the assumed flat bath. Badge: ! caution (spectral flatness: not supplied: a flat bath assumed).
```

A Markov report: τ\_bath/τ\_system = 0.02 against the threshold 0.1, the flatness not supplied; valid under the assumed flat bath. Badge: ! caution (spectral flatness: not supplied: a flat bath assumed).

```python
from ultrafastq.open_systems.generators import MarkovReport

viz.draw(MarkovReport.from_bath(0.02, 1.0))
```

- **Draws:** `open_systems.MarkovReport`
- **Made by:** `open_systems.MarkovReport.from_bath`, `open_systems.few_mode_generator`
- **Badge from:** `statement` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[markov_report]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [5.7](../_generated/notebooks/tutorials/05_propagation_and_decoherence/07_open_systems.ipynb)

(gallery-res_open_result)=
### open_result

*expectation values in time, with their sampling bands · result view*

```{image} ../_generated/gallery/res_open_result.svg
:alt: An open system in time (trajectories, 200 trajectories): P_e on 61 times, with their sampling errors. Badge: ? validity unknown.
```

An open system in time (trajectories, 200 trajectories): P\_e on 61 times, with their sampling errors. Badge: ? validity unknown.

```python
from ultrafastq.open_systems import LindbladGenerator, decay, evolve

# |e> = index 0 decays into |g> = index 1 (σ₋ = |g><e|); the atom starts in |g>, driven at Ω = 0.8 (H = Ω σ_x / 2) and
# damped at Γ = 0.5: P_e rises towards Ω²/(2Ω² + Γ²) = 0.418
sx = np.array([[0, 1], [1, 0]], complex)
sm = np.array([[0, 0], [1, 0]], complex)
pe = np.diag([1.0, 0.0]).astype(complex)
gen = LindbladGenerator(0.4 * sx, (decay(0.5, sm),))
t = np.linspace(0.0, 12.0, 61)
result = evolve(gen, np.array([0.0, 1.0]), t, backend="trajectories", n_trajectories=200, observables={"P_e": pe})
viz.draw(result, time_unit="a.u.; 1/Γ = 2", ylabel="P_e (excited population)")
```

- **Draws:** `open_systems.OpenResult`
- **Made by:** `open_systems.evolve`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[open_result]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [5.7](../_generated/notebooks/tutorials/05_propagation_and_decoherence/07_open_systems.ipynb)

(gallery-res_few_mode_fit)=
### few_mode_fit

*the fitted Lorentzian sum and its poles · result view*

```{image} ../_generated/gallery/res_few_mode_fit.svg
:alt: A fit of 2 Lorentzian poles to a response, residual 0.0159, poles at -2, 2.99. Badge: ? validity unknown.
```

A fit of 2 Lorentzian poles to a response, residual 0.0159, poles at -2, 2.99. Badge: ? validity unknown.

```python
from ultrafastq.open_systems.io_modes import few_mode_fit

x = np.linspace(-10, 10, 201)
y = 1.0 / ((x + 2) ** 2 + 0.25) + 0.5 / ((x - 3) ** 2 + 1.0) + 0.02 * np.random.default_rng(3).standard_normal(201)
viz.draw(few_mode_fit(x, y, 2), x=x, y=y)
```

- **Draws:** `open_systems.FewModeReport`
- **Made by:** `open_systems.io_modes.few_mode_fit`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[few_mode_fit]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** no tutorial notebook

(gallery-res_mqed_report)=
### mqed_report

*a macroscopic-QED channel: transmissivity, added noise, conditions · result view*

```{image} ../_generated/gallery/res_mqed_report.svg
:alt: A macroscopic-QED loss channel: loss 1 − η = 0.00166, added noise 8.31e-4; the added noise's deviation 0.00175 and the loss's dispersion 0.00351 against the tolerance 0.01, valid.
```

A macroscopic-QED loss channel: loss 1 − η = 0.00166, added noise 8.31e-4; the added noise's deviation 0.00175 and the loss's dispersion 0.00351 against the tolerance 0.01, valid.

```python
from ultrafastq.open_systems import channel_from_green_function

w = np.linspace(0.0569, 0.0571, 51)
viz.draw(channel_from_green_function(np.full(w.shape, 1.0 + 2e-4j), w, 1e4, omega0=0.057)[1])
```

- **Draws:** `open_systems.MQEDReport`
- **Made by:** `open_systems.macroscopic.channel_from_green_function`
- **Badge from:** `statement` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[mqed_report]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [5.9](../_generated/notebooks/tutorials/05_propagation_and_decoherence/09_leaky_cavities_nla.ipynb)

(gallery-res_hybrid_diagnostics)=
### hybrid_diagnostics

*the truncation evidence of a matter-field state · result view*

```{image} ../_generated/gallery/res_hybrid_diagnostics.svg
:alt: The truncation evidence of a matter-field state (dense): top Fock population 1.95e-7 against 1e-6, Schmidt rank 2, with the Schmidt weights.
```

The truncation evidence of a matter-field state (dense): top Fock population 1.95e-7 against 1e-6, Schmidt rank 2, with the Schmidt weights.

```python
from ultrafastq.hybrid import HybridState, JaynesCummingsSource
from ultrafastq.hybrid.dynamics import propagate_converged
from ultrafastq.hybrid.sources import coherent_vector

# an excited atom and a coherent field |α|² = 2 in 15 Fock levels (2.5e-8 left in the top level), the time step refined
# by propagate_converged
gen = JaynesCummingsSource(g=0.3, n_fock=15).generator()
psi0 = HybridState.product(np.array([1.0, 0.0]), coherent_vector(np.sqrt(2.0), 15), gen.matter, gen.field)
state = propagate_converged(psi0, gen, 4.0, (40, 80, 160), lambda s: float(np.sum(np.abs(s.tensor()[0]) ** 2)),
                            tol=1e-5)[0]
viz.draw(state.diagnostics, state=state)
```

- **Draws:** `hybrid.HybridDiagnostics`
- **Made by:** `hybrid.HybridState`, `hybrid.propagate`, `hybrid.propagate_converged`
- **Badge from:** `statement` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[hybrid_diagnostics]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [0.11](../_generated/notebooks/tutorials/00_fundamentals/11_ensembles_hybrid.ipynb), [8.5](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/05_qpinem_photon_statistics.ipynb), [8.6](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/06_electron_heralded_photons.ipynb)

(gallery-res_compatibility)=
### compatibility

*two mode specs and their mismatches · result view*

```{image} ../_generated/gallery/res_compatibility.svg
:alt: A mode-spec compatibility report: incompatible; mode 1: label 5 != 7. Badge: ✕ outside validity (mode specs: mode 1: label 5 != 7).
```

A mode-spec compatibility report: incompatible; mode 1: label 5 != 7. Badge: ✕ outside validity (mode specs: mode 1: label 5 != 7).

```python
from ultrafastq.modes import Mode, compatible

a = (Mode("frequency", 3), Mode("frequency", 5))
b = (Mode("frequency", 3), Mode("frequency", 7))
viz.draw(compatible(a, b), specs=(a, b))
```

- **Draws:** `modes.CompatibilityReport`
- **Made by:** `modes.compatible`
- **Badge from:** `statement` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[compatibility]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [0.4](../_generated/notebooks/tutorials/00_fundamentals/04_modes.ipynb)

(gallery-res_amortized_gaussian)=
### amortized_gaussian

*a fitted amortized posterior: its mean and 2σ band · result view*

```{image} ../_generated/gallery/res_amortized_gaussian.svg
:alt: An amortized Gaussian posterior over 4 parameters, trained on 300 simulations: its mean ± 2σ for the data given, each parameter on its own axis. Badge: ? validity unknown.
```

An amortized Gaussian posterior over 4 parameters, trained on 300 simulations: its mean ± 2σ for the data given, each parameter on its own axis. Badge: ? validity unknown.

```python
from ultrafastq.analysis import AmortizedGaussian
from ultrafastq.analysis.retrieval import rabbitt_sidebands_model

# RABBITT sidebands: t_q = t₀ + (dt/dq)(q − q̄), S_q = a (1 + c cos 2ω(τ − t_q))
tau, orders, w0 = np.linspace(-60, 60, 21), [14, 16, 18], 0.057
names = ("t₀ (a.u.)", "dt/dq (a.u. per order)", "a", "c")
rng = np.random.default_rng(2)


def simulate(theta):
    return rabbitt_sidebands_model(theta, tau, orders, w0) + 0.05 * rng.standard_normal((3, tau.size))


def summary(d):
    F = d @ np.exp(-2j * w0 * tau)
    return np.concatenate([np.real(F), np.imag(F), d.mean(axis=1)])


thetas = np.column_stack([rng.uniform(-5, 5, 300), rng.uniform(-1, 1, 300), rng.uniform(0.8, 1.2, 300),
                          rng.uniform(0.4, 0.8, 300)])
amortized = AmortizedGaussian(summary, quadratic=True).fit(thetas, [simulate(t) for t in thetas])
truth = np.array([1.0, 0.3, 1.0, 0.6])
viz.draw(amortized, data=simulate(truth), truth=truth, names=names)
```

- **Draws:** `analysis.AmortizedGaussian`
- **Made by:** `analysis.AmortizedGaussian.fit`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[amortized_gaussian]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** no tutorial notebook

(gallery-res_inverse_problem)=
### inverse_problem

*the data against the forward model at the posterior mode · result view*

```{image} ../_generated/gallery/res_inverse_problem.svg
:alt: An inverse problem of 4 parameters on 63 data points at its posterior mode: the data against the forward model there, χ² = 45.26 for 59 degrees of freedom, each parameter ± 2σ on its own axis. Badge: ? validity unknown.
```

An inverse problem of 4 parameters on 63 data points at its posterior mode: the data against the forward model there, χ² = 45.26 for 59 degrees of freedom, each parameter ± 2σ on its own axis. Badge: ? validity unknown.

```python
from ultrafastq.analysis import InverseProblem
from ultrafastq.analysis.retrieval import rabbitt_sidebands_model

# RABBITT sidebands: t_q = t₀ + (dt/dq)(q − q̄), S_q = a (1 + c cos 2ω(τ − t_q))
tau, orders, w0 = np.linspace(-60, 60, 21), [14, 16, 18], 0.057
names = ("t₀ (a.u.)", "dt/dq (a.u. per order)", "a", "c")
rng = np.random.default_rng(11)
truth = np.array([3.0, 1.2, 1.0, 0.6])
data = rabbitt_sidebands_model(truth, tau, orders, w0) + 0.03 * rng.standard_normal((len(orders), tau.size))
problem = InverseProblem(lambda th: rabbitt_sidebands_model(th, tau, orders, w0), data, 0.03,
                         np.array([0.0, 0.0, 1.0, 0.5]), np.array([50.0, 10.0, 1.0, 1.0]), names=names)
viz.draw(problem, fit=problem.map([0.0, 0.0, 0.9, 0.5]))
```

- **Draws:** `analysis.InverseProblem`
- **Made by:** `analysis.InverseProblem.map`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[inverse_problem]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [7.8](../_generated/notebooks/tutorials/07_detection_inference_evidence/08_bayesian_inference.ipynb)

(gallery-res_detector_model)=
### detector_model

*a detector's probes and the outcome probabilities its POVM predicts for them · result view*

```{image} ../_generated/gallery/res_detector_model.svg
:alt: A detector model to be reconstructed (clicks[1]): 12 coherent probes up to |α|² = 5.76, with the outcome probabilities its POVM predicts. Badge: ? validity unknown.
```

A detector model to be reconstructed (clicks\[1\]): 12 coherent probes up to \|α\|² = 5.76, with the outcome probabilities its POVM predicts. Badge: ? validity unknown.

```python
from ultrafastq.measure import ClickDetector
from ultrafastq.povm import from_click_detector

povm = from_click_detector(ClickDetector(efficiency=0.8), 1)
viz.draw(povm.adjoint(np.linspace(0.2, 2.4, 12), 20), povm=povm)     # n ≤ 20: the tail below 1e-6 at |α|² = 5.8
```

- **Draws:** `povm.DetectorModel`
- **Made by:** `povm.POVM.adjoint`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[detector_model]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [7.3](../_generated/notebooks/tutorials/07_detection_inference_evidence/03_spectrometers_and_calibration.ipynb)

(gallery-res_detector_reconstruction)=
### detector_reconstruction

*a detector reconstructed from its probes: the POVM elements and their fidelity · result view*

```{image} ../_generated/gallery/res_detector_reconstruction.svg
:alt: A detector reconstructed from 40 coherent probes: residual 0.00132, condition number 1.3e+08, rank 13, fidelity 0.9976 to the model.
```

A detector reconstructed from 40 coherent probes: residual 0.00132, condition number 1.3e+08, rank 13, fidelity 0.9976 to the model.

```python
from ultrafastq.expdata import reconstruct_detector
from ultrafastq.expdata.detector_tomography import click_povm_model, probe_matrix
from ultrafastq.measure import ClickDetector
from ultrafastq.povm import from_click_detector

# a click detector of efficiency 0.6 reconstructed from 40 coherent probes (|α|² from 0.05 to 6); the frequencies of
# the true detector are computed to n = 60, so that the reconstruction on n ≤ 12 meets its own truncation
povm = from_click_detector(ClickDetector(efficiency=0.6))
alphas = np.sqrt(np.linspace(0.05, 6.0, 40))
F = probe_matrix(alphas, 60) @ click_povm_model(0.6, 60).T
model = click_povm_model(0.6, 12)
T, report = reconstruct_detector(povm.adjoint(alphas, 12), F, model=model)
viz.draw(report, theta=T, alphas=alphas, frequencies=F, model=model)
```

- **Draws:** `expdata.detector_tomography.TomographyReport`
- **Made by:** `expdata.reconstruct_detector`, `expdata.reconstruct_povm`
- **Badge from:** `statement` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_expdata_provides_its_views`
- **Provided by:** `ultrafastq.expdata` (registered when it is imported)
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [7.3](../_generated/notebooks/tutorials/07_detection_inference_evidence/03_spectrometers_and_calibration.ipynb)

## Function views

(gallery-res_experiment)=
### experiment

*harmonic spectra of a run: the ensemble and the mean field, joint normalization · result view*

```{image} ../_generated/gallery/res_experiment.svg
:alt: Harmonic spectra of a run (BSV driver, gas jet), drawn from the dict experiment.run_experiment returns: the ensemble average and the coherent drive at the mean intensity, jointly normalized; knees H77.2 and H31.0, ends of the fall-off (−25 dB) H82.7 and H37.4. Badge: ✕ outside validity (top node I/I_BSI = 2.11).
```

Harmonic spectra of a run (BSV driver, gas jet), drawn from the dict experiment.run\_experiment returns: the ensemble average and the coherent drive at the mean intensity, jointly normalized; knees H77.2 and H31.0, ends of the fall-off (−25 dB) H82.7 and H37.4. Badge: ✕ outside validity (top node I/I\_BSI = 2.11).

```python
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm

run = run_experiment(BSVDriver(1), GasJet(0.579), E0, omega, n_samples=8)
viz.draw(run)
```

- **Draws:** the dict of `experiment.run_experiment`
- **Made by:** `experiment.run_experiment`
- **Badge from:** `extra` · **strip from:** `inputs`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[experiment]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [0.9](../_generated/notebooks/tutorials/00_fundamentals/09_scenarios_questions.ipynb), [0.12](../_generated/notebooks/tutorials/00_fundamentals/12_numerics_uncertainty.ipynb), [0.14](../_generated/notebooks/tutorials/00_fundamentals/14_plugins.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [2.1](../_generated/notebooks/tutorials/02_quantum_hhg/01_quantum_driven_spectra.ipynb), [4.7](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/07_quantum_light_drives_a_solid.ipynb), [4.11](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/11_correlated_electrons.ipynb), [6.10](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/10_relativistic_plasma_mirrors.ipynb)

(gallery-res_trajectories)=
### trajectories

*return energy against birth phase · result view*

```{image} ../_generated/gallery/res_trajectories.svg
:alt: Classical return energies of 2000 birth phases (1000 returning) against the birth phase and the travel time, the long orbits (born before the most energetic return) and the short ones told apart, maximum 3.176 U_p. Badge: ? validity unknown.
```

Classical return energies of 2000 birth phases (1000 returning) against the birth phase and the travel time, the long orbits (born before the most energetic return) and the short ones told apart, maximum 3.176 U\_p. Badge: ? validity unknown.

```python
from ultrafastq.semiclassical import classical_trajectories
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm

viz.draw(classical_trajectories(E0, omega), E0=E0, omega=omega)
```

- **Draws:** the dict of `semiclassical.classical_trajectories`
- **Made by:** `semiclassical.classical_trajectories`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[trajectories]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [2.2](../_generated/notebooks/tutorials/02_quantum_hhg/02_bsv_cutoff_and_force.ipynb), [6.1](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/01_three_step_model.ipynb)

(gallery-res_force_panels)=
### force_panels

*the excursions for E0 and E0 ± δE · result view*

```{image} ../_generated/gallery/res_force_panels.svg
:alt: An electron's excursion in the fields E₀ and E₀ ± δE: the field's photon statistics spread its return energy by 1.27 U_p. Badge: ? validity unknown.
```

An electron's excursion in the fields E₀ and E₀ ± δE: the field's photon statistics spread its return energy by 1.27 U\_p. Badge: ? validity unknown.

```python
from ultrafastq.qhhg import photon_statistics_force
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm

viz.draw(photon_statistics_force(E0, omega, 0.1 * E0), delta_E_over_E0=0.1, birth_phase=0.3)
```

- **Draws:** the dict of `qhhg.photon_statistics_force`
- **Made by:** `qhhg.photon_statistics_force`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[force_panels]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [2.2](../_generated/notebooks/tutorials/02_quantum_hhg/02_bsv_cutoff_and_force.ipynb)

(gallery-res_buildup_result)=
### buildup_result

*⟨n⟩, g² and squeezing of a harmonic in time · result view*

```{image} ../_generated/gallery/res_buildup_result.svg
:alt: A harmonic mode building up over 60 times: ⟨n⟩ to 0.405, its g²(0) and its squeezing. Badge: ? validity unknown.
```

A harmonic mode building up over 60 times: ⟨n⟩ to 0.405, its g²(0) and its squeezing. Badge: ? validity unknown.

```python
from ultrafastq.dynamics import harmonic_buildup

viz.draw(harmonic_buildup(0.3 + 0.0j, 0.0, 0.0, n_max=30, t_final=1.0, n_t=60))
```

- **Draws:** the dict of `dynamics.harmonic_buildup`
- **Made by:** `dynamics.harmonic_buildup`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[buildup_result]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [5.8](../_generated/notebooks/tutorials/05_propagation_and_decoherence/08_qutip_decoherence.ipynb)

(gallery-res_rabbitt_trace)=
### rabbitt_trace

*a sideband's yield against delay, with its visibility · result view*

```{image} ../_generated/gallery/res_rabbitt_trace.svg
:alt: A RABBITT sideband over 81 delays: visibility 0.616 against the coherent reference's 1. Badge: ? validity unknown.
```

A RABBITT sideband over 81 delays: visibility 0.616 against the coherent reference's 1. Badge: ? validity unknown.

```python
from ultrafastq.expdesign import rabbitt_sidebands
from ultrafastq.utils import wavelength_nm_to_omega_au

omega = wavelength_nm_to_omega_au(800.0)
delays = np.linspace(0.0, 2 * np.pi / omega, 81)
trace = rabbitt_sidebands(delays, omega, atomic_phase=0.6, ir_phase_noise_std=0.5, rng=np.random.default_rng(0))
viz.draw(trace, delays=delays, input_phase=0.6)
```

- **Draws:** the dict of `expdesign.rabbitt_sidebands`
- **Made by:** `expdesign.rabbitt_sidebands`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[rabbitt_trace]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [3.2](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/02_quantized_rabbitt.ipynb)

(gallery-res_schmidt_weights)=
### schmidt_weights

*Schmidt weights and the Schmidt number · result view*

```{image} ../_generated/gallery/res_schmidt_weights.svg
:alt: Schmidt weights of 161 modes, 12 drawn, Schmidt number K = 5.086. Badge: ? validity unknown.
```

Schmidt weights of 161 modes, 12 drawn, Schmidt number K = 5.086. Badge: ? validity unknown.

```python
from ultrafastq.theory import sfpg_schmidt_analysis
from ultrafastq.theory.sfpg import sfpg_jsa

# a window that holds the JSA: the plateau ends at 0.6 q ω₀, so the pairs span 0.8 to 1.2 with exponential edges, and
# the Schmidt number K changes by 1 % from ±0.3 to ±0.4
w = np.linspace(0.6, 1.4, 161)
viz.draw(sfpg_schmidt_analysis(sfpg_jsa(w, w, 2, 1.0, 0.02)), window=(0.6, 1.4))
```

- **Draws:** the dict of `theory.sfpg_schmidt_analysis`, the dict of `expdesign.schmidt_mode_decomposition`
- **Made by:** `theory.sfpg_schmidt_analysis`, `expdesign.schmidt_mode_decomposition`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_view_checks[schmidt_weights]`
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** [3.4](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/04_xuv_homodyne.ipynb), [3.6](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/06_correlation_interferometry.ipynb), [9.9](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/09_hyperentanglement.ipynb)

(gallery-res_inference_result)=
### inference_result

*an inference's posterior against its data · result view*

```{image} ../_generated/gallery/res_inference_result.svg
:alt: The posterior of V_min from 1500 samples (effective sample size 156): median 0.2477, 95 % interval [0.1988, 0.2984], the MLE 0.2442, the truth 0.2744. Badge: ? validity unknown.
```

The posterior of V\_min from 1500 samples (effective sample size 156): median 0.2477, 95 % interval \[0.1988, 0.2984\], the MLE 0.2442, the truth 0.2744. Badge: ? validity unknown.

```python
from ultrafastq import quantum_streaking as Q
from ultrafastq.expdata import mle_fit, posterior_sample, sample_streaking_counts
from ultrafastq.states import GaussianState

# a displaced squeezed state (r = 0.3, α = 0.5) streaked with σ₀² = 0.01: 300 electrons at each of 96 delays drawn
# from the exact spectrogram, the posterior of V_min, the maximum-likelihood fit and the true e⁻²ʳ/2
state = GaussianState.squeezed_vacuum(0.3).displaced(0.5)
delays = np.linspace(0, 4 * 2 * np.pi / 0.057, 96)
trace = Q.streaking_trace(state, delays, omega=0.057, coupling=0.08, sigma0_sq=0.01)
data = sample_streaking_counts(trace, 300, np.random.default_rng(1))
posterior = posterior_sample(data, n_samples=1500, burn=400, rng=np.random.default_rng(2))
viz.draw(posterior, fit=mle_fit(data), truth=float(np.exp(-0.6) / 2.0), data=data)
```

- **Draws:** the dict of `expdata.posterior_sample`
- **Made by:** `expdata.posterior_sample`
- **Badge from:** `none` · **strip from:** `none`
- **Anchor:** `tests/test_viz_result_views.py::test_expdata_provides_its_views`
- **Provided by:** `ultrafastq.expdata` (registered when it is imported)
- **API:** {py:func}`ultrafastq.viz.draw`, {py:func}`ultrafastq.viz.result_scene`
- **Drawn in:** no tutorial notebook
