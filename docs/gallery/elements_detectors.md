# Detectors

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The cards of the detectors, their responses, the POVMs and the signal electronics.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Detectors, responses and signal electronics

(gallery-card_spectrometer)=
### Spectrometer

*detectors*

```{image} ../_generated/gallery/card_Spectrometer.svg
:alt: The Spectrometer card: resolution_sigma = 0.2; filter_center = no filter; filter_width = no filter. Inset: response to unit lines against frequency.
```

The Spectrometer card: resolution\_sigma = 0.2; filter\_center = no filter; filter\_width = no filter. Inset: response to unit lines against frequency.

```python
from ultrafastq.measure import Spectrometer

viz.draw(Spectrometer(resolution_sigma=0.2))
```

- **Class:** `ultrafastq.measure.detectors.Spectrometer`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `spectrometer`
- **Drawn in:** [0.1](../_generated/notebooks/tutorials/00_fundamentals/01_getting_started.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [3.5](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/05_two_colour_interferometers.ipynb), [4.3](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/03_intraband_interband_zno.ipynb), [4.7](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/07_quantum_light_drives_a_solid.ipynb), [4.10](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/10_forbidden_harmonics.ipynb), [4.11](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/11_correlated_electrons.ipynb), [5.1](../_generated/notebooks/tutorials/05_propagation_and_decoherence/01_phase_matching.ipynb), [5.2](../_generated/notebooks/tutorials/05_propagation_and_decoherence/02_harmonic_buildup.ipynb), [5.4](../_generated/notebooks/tutorials/05_propagation_and_decoherence/04_uppe_thick_crystals.ipynb)

(gallery-card_clickdetector)=
### ClickDetector

*detectors*

```{image} ../_generated/gallery/card_ClickDetector.svg
:alt: The ClickDetector card: efficiency = 0.5; dark_count_prob = 0; afterpulse_prob = 0; dead_gates = 0; jitter_sigma = 0. Inset: P(click) against mean photon number.
```

The ClickDetector card: efficiency = 0.5; dark\_count\_prob = 0; afterpulse\_prob = 0; dead\_gates = 0; jitter\_sigma = 0. Inset: P(click) against mean photon number.

```python
from ultrafastq.measure import ClickDetector

viz.draw(ClickDetector())
```

- **Class:** `ultrafastq.measure.detectors.ClickDetector`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `click_detector`
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [2.3](../_generated/notebooks/tutorials/02_quantum_hhg/03_displacement_and_conditioning.ipynb), [3.8](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/08_quantum_timing.ipynb), [7.13](../_generated/notebooks/tutorials/07_detection_inference_evidence/13_imaging_spectroscopy_communication.ipynb), [8.6](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/06_electron_heralded_photons.ipynb), [8.10](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/10_xray_parametric_down_conversion.ipynb)

(gallery-card_pnrdetector)=
### PNRDetector

*detectors*

```{image} ../_generated/gallery/card_PNRDetector.svg
:alt: The PNRDetector card: efficiency = 0.9; resolution_sigma = 0.3; misassignment (n ≤ 10) = 0.08689. Inset: an image of PNRDetector.measured_distribution of n = 0 … 10 incident photons (the efficiency's loss, then assignment_matrix), incident n against reported m.
```

The PNRDetector card: efficiency = 0.9; resolution\_sigma = 0.3; misassignment (n ≤ 10) = 0.08689. Inset: an image of PNRDetector.measured\_distribution of n = 0 … 10 incident photons (the efficiency's loss, then assignment\_matrix), incident n against reported m.

```python
from ultrafastq.measure import PNRDetector

viz.draw(PNRDetector())
```

- **Class:** `ultrafastq.measure.detectors.PNRDetector`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `pnr_detector`
- **Drawn in:** [5.5](../_generated/notebooks/tutorials/05_propagation_and_decoherence/05_collective_emission.ipynb), [5.10](../_generated/notebooks/tutorials/05_propagation_and_decoherence/10_maxwell_bloch.ipynb), [6.9](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/09_photon_and_electron_counting.ipynb), [7.4](../_generated/notebooks/tutorials/07_detection_inference_evidence/04_heralding_and_conditional_states.ipynb)

(gallery-card_emccdcamera)=
### EMCCDCamera

*detectors*

```{image} ../_generated/gallery/card_EMCCDCamera.svg
:alt: The EMCCDCamera card: gain = 100; read_noise_e = 3; quantum_efficiency = 0.9. Inset: density against output (ADU).
```

The EMCCDCamera card: gain = 100; read\_noise\_e = 3; quantum\_efficiency = 0.9. Inset: density against output (ADU).

```python
from ultrafastq.measure import EMCCDCamera

viz.draw(EMCCDCamera())
```

- **Class:** `ultrafastq.measure.detectors.EMCCDCamera`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `emccd_camera`
- **Drawn in:** [7.1](../_generated/notebooks/tutorials/07_detection_inference_evidence/01_detectors_as_povms.ipynb)

(gallery-card_xuvdetector)=
### XUVDetector

*detectors*

```{image} ../_generated/gallery/card_XUVDetector.svg
:alt: The XUVDetector card: kind = MCP; gain = 1e+04; gain_noise_rel = 0.5. Inset: quantum efficiency against photon energy (eV).
```

The XUVDetector card: kind = MCP; gain = 1e+04; gain\_noise\_rel = 0.5. Inset: quantum efficiency against photon energy (eV).

```python
from ultrafastq.measure import XUVDetector

viz.draw(XUVDetector())
```

- **Class:** `ultrafastq.measure.detectors.XUVDetector`
- **In a setup:** takes harmonic; gives signal
- **Glyph:** `mcp_phosphor`
- **Drawn in:** no tutorial notebook

(gallery-card_spadresponse)=
### SPADResponse

*detectors*

```{image} ../_generated/gallery/card_SPADResponse.svg
:alt: The SPADResponse card: efficiency = 0.6; dark_rate = 100 Hz; gate_window = 1 ns; afterpulse_probability = 0.02.
```

The SPADResponse card: efficiency = 0.6; dark\_rate = 100 Hz; gate\_window = 1 ns; afterpulse\_probability = 0.02.

```python
from ultrafastq.measure import SPADResponse

viz.draw(SPADResponse())
```

- **Class:** `ultrafastq.measure.response.SPADResponse`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `click_detector`
- **Drawn in:** [7.2](../_generated/notebooks/tutorials/07_detection_inference_evidence/02_detector_realism.ipynb)

(gallery-card_snspdresponse)=
### SNSPDResponse

*detectors*

```{image} ../_generated/gallery/card_SNSPDResponse.svg
:alt: The SNSPDResponse card: efficiency = 0.98; jitter = 10 ps; dark_rate = 1 Hz; recovery_time = 30 ns.
```

The SNSPDResponse card: efficiency = 0.98; jitter = 10 ps; dark\_rate = 1 Hz; recovery\_time = 30 ns.

```python
from ultrafastq.measure import SNSPDResponse

viz.draw(SNSPDResponse())
```

- **Class:** `ultrafastq.measure.response.SNSPDResponse`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `click_detector`
- **Drawn in:** [7.2](../_generated/notebooks/tutorials/07_detection_inference_evidence/02_detector_realism.ipynb)

(gallery-card_tesresponse)=
### TESResponse

*detectors*

```{image} ../_generated/gallery/card_TESResponse.svg
:alt: The TESResponse card: efficiency = 0.95; energy_resolution = 0.08; saturation_n = none; compression = 0.5. Inset: an image of povm.distributions.thin(efficiency) then TESResponse.confusion(10).matrix, incident n against reported m.
```

The TESResponse card: efficiency = 0.95; energy\_resolution = 0.08; saturation\_n = none; compression = 0.5. Inset: an image of povm.distributions.thin(efficiency) then TESResponse.confusion(10).matrix, incident n against reported m.

```python
from ultrafastq.measure import TESResponse

viz.draw(TESResponse())
```

- **Class:** `ultrafastq.measure.response.TESResponse`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `pnr_detector`
- **Drawn in:** [7.2](../_generated/notebooks/tutorials/07_detection_inference_evidence/02_detector_realism.ipynb)

(gallery-card_pixelgrid)=
### PixelGrid

*detectors*

```{image} ../_generated/gallery/card_PixelGrid.svg
:alt: The PixelGrid card: shape = (8, 8); pitch = 16 µm; modes = none; pixels = 64.
```

The PixelGrid card: shape = (8, 8); pitch = 16 µm; modes = none; pixels = 64.

```python
from ultrafastq.measure import PixelGrid

viz.draw(PixelGrid(shape=(8, 8)))
```

- **Class:** `ultrafastq.measure.arrays.PixelGrid`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `spad_array`
- **Drawn in:** [7.13](../_generated/notebooks/tutorials/07_detection_inference_evidence/13_imaging_spectroscopy_communication.ipynb), [8.11](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/11_xray_pair_imaging.ipynb)

(gallery-card_emccdmodel)=
### EMCCDModel

*detectors*

```{image} ../_generated/gallery/card_EMCCDModel.svg
:alt: The EMCCDModel card: gain = 500; excess_noise_factor = 2; threshold = none; grid = 8 × 8 pixels, pitch 16 µm; read noise = σ 3, CIC 0, 0 hot pixels.
```

The EMCCDModel card: gain = 500; excess\_noise\_factor = 2; threshold = none; grid = 8 × 8 pixels, pitch 16 µm; read noise = σ 3, CIC 0, 0 hot pixels.

```python
from ultrafastq.measure import EMCCDModel, PixelGrid

viz.draw(EMCCDModel(grid=PixelGrid(shape=(8, 8))))
```

- **Class:** `ultrafastq.measure.arrays.EMCCDModel`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyphs:** `emccd_camera`, `spad_array`
- **Drawn in:** no tutorial notebook

(gallery-card_qcmosmodel)=
### QCMOSModel

*detectors*

```{image} ../_generated/gallery/card_QCMOSModel.svg
:alt: The QCMOSModel card: read_noise_e = 0.27; efficiency = 0.9; grid = 8 × 8 pixels, pitch 16 µm. Inset: an image of povm.distributions.thin(efficiency) then QCMOSModel.confusion(10).matrix, incident n against reported m.
```

The QCMOSModel card: read\_noise\_e = 0.27; efficiency = 0.9; grid = 8 × 8 pixels, pitch 16 µm. Inset: an image of povm.distributions.thin(efficiency) then QCMOSModel.confusion(10).matrix, incident n against reported m.

```python
from ultrafastq.measure import PixelGrid, QCMOSModel

viz.draw(QCMOSModel(grid=PixelGrid(shape=(8, 8))))
```

- **Class:** `ultrafastq.measure.arrays.QCMOSModel`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyphs:** `emccd_camera`, `spad_array`
- **Drawn in:** no tutorial notebook

(gallery-card_spadarraymodel)=
### SPADArrayModel

*detectors*

```{image} ../_generated/gallery/card_SPADArrayModel.svg
:alt: The SPADArrayModel card: dark_probability = 0.0001; efficiency = 0.4; grid = 4 × 4 pixels, pitch 16 µm; crosstalk = up to 0.01 a pair, 0.15 pixels triggered per detection. Inset: an image of SPADArrayModel.crosstalk, triggered pixel i against firing pixel j.
```

The SPADArrayModel card: dark\_probability = 0.0001; efficiency = 0.4; grid = 4 × 4 pixels, pitch 16 µm; crosstalk = up to 0.01 a pair, 0.15 pixels triggered per detection. Inset: an image of SPADArrayModel.crosstalk, triggered pixel i against firing pixel j.

```python
from ultrafastq.measure import PixelGrid, SPADArrayModel

viz.draw(SPADArrayModel(grid=PixelGrid(shape=(4, 4)), crosstalk=0.01 * (np.ones((16, 16)) - np.eye(16))))
```

- **Class:** `ultrafastq.measure.arrays.SPADArrayModel`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `spad_array`
- **Drawn in:** no tutorial notebook

(gallery-card_eventsensormodel)=
### EventSensorModel

*detectors*

```{image} ../_generated/gallery/card_EventSensorModel.svg
:alt: The EventSensorModel card: efficiency = 0.4; jitter = 1 ns; dark_rate = 100 Hz; dead_time = 0 ns; grid = 4 × 4 pixels, pitch 16 µm.
```

The EventSensorModel card: efficiency = 0.4; jitter = 1 ns; dark\_rate = 100 Hz; dead\_time = 0 ns; grid = 4 × 4 pixels, pitch 16 µm.

```python
from ultrafastq.measure import EventSensorModel, PixelGrid

viz.draw(EventSensorModel(grid=PixelGrid(shape=(4, 4))))
```

- **Class:** `ultrafastq.measure.arrays.EventSensorModel`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `spad_array`
- **Drawn in:** no tutorial notebook

(gallery-card_eventbased)=
### EventBased

*detectors*

```{image} ../_generated/gallery/card_EventBased.svg
:alt: The EventBased card: time resolution (s) = 1e-10; window (s) = 1e-09. Inset: timing jitter against τ (ns).
```

The EventBased card: time resolution (s) = 1e-10; window (s) = 1e-09. Inset: timing jitter against τ (ns).

```python
from ultrafastq.measure import EventBased

viz.draw(EventBased(time_resolution=1e-10, window=1e-9))
```

- **Class:** `ultrafastq.measure.coincidence.EventBased`
- **In a setup:** takes signal; gives nothing
- **Glyph:** `unit` (a frame of the layout, not on the glyph sheets: a signal unit: coincidence electronics, a timing model; signal lines enter at the top)
- **Drawn in:** [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb)

(gallery-card_framebased)=
### FrameBased

*detectors*

```{image} ../_generated/gallery/card_FrameBased.svg
:alt: The FrameBased card: frame time (s) = 0.001. Inset: frame against t (ms).
```

The FrameBased card: frame time (s) = 0.001. Inset: frame against t (ms).

```python
from ultrafastq.measure import FrameBased

viz.draw(FrameBased(frame_time=1e-3))
```

- **Class:** `ultrafastq.measure.coincidence.FrameBased`
- **In a setup:** takes signal; gives nothing
- **Glyph:** `unit` (a frame of the layout, not on the glyph sheets: a signal unit: coincidence electronics, a timing model; signal lines enter at the top)
- **Drawn in:** no tutorial notebook

(gallery-card_confusionmatrix)=
### ConfusionMatrix

*detectors*

```{image} ../_generated/gallery/card_ConfusionMatrix.svg
:alt: The ConfusionMatrix card: model = generic; n_max = 3. Inset: an image of ConfusionMatrix.matrix, incident n against reported m.
```

The ConfusionMatrix card: model = generic; n\_max = 3. Inset: an image of ConfusionMatrix.matrix, incident n against reported m.

```python
from ultrafastq.measure import ConfusionMatrix

viz.draw(ConfusionMatrix(matrix=np.eye(4)))
```

- **Class:** `ultrafastq.measure.response.ConfusionMatrix`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `pnr_detector`
- **Drawn in:** no tutorial notebook

(gallery-card_povm)=
### POVM

*detectors*

```{image} ../_generated/gallery/card_POVM.svg
:alt: The POVM card: modes = all; outcomes = discrete, 3; detector = ClickDetector(efficiency=0.5); n_detectors = 2. Applied first: POVM.pre: EfficiencyChannel.
```

The POVM card: modes = all; outcomes = discrete, 3; detector = ClickDetector(efficiency=0.5); n\_detectors = 2. Applied first: POVM.pre: EfficiencyChannel.

```python
from ultrafastq.measure import ClickDetector
from ultrafastq.povm import from_click_detector

viz.draw(from_click_detector(ClickDetector(), 2))
```

- **Class:** `ultrafastq.povm.base.POVM`
- **In a setup:** set by the object (its roles depend on its values)
- **Glyph:** none (the card draws its values and its inset alone)
- **Drawn in:** [0.4](../_generated/notebooks/tutorials/00_fundamentals/04_modes.ipynb), [0.6](../_generated/notebooks/tutorials/00_fundamentals/06_measurements_observables.ipynb), [3.4](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/04_xuv_homodyne.ipynb), [7.1](../_generated/notebooks/tutorials/07_detection_inference_evidence/01_detectors_as_povms.ipynb), [7.2](../_generated/notebooks/tutorials/07_detection_inference_evidence/02_detector_realism.ipynb), [7.8](../_generated/notebooks/tutorials/07_detection_inference_evidence/08_bayesian_inference.ipynb), [7.10](../_generated/notebooks/tutorials/07_detection_inference_evidence/10_experiment_design.ipynb), [7.11](../_generated/notebooks/tutorials/07_detection_inference_evidence/11_uncertainty_and_emulators.ipynb), [8.4](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/04_electron_state_tomography.ipynb)

(gallery-card_spectrometerdetector)=
### SpectrometerDetector

*detectors*

```{image} ../_generated/gallery/card_SpectrometerDetector.svg
:alt: The SpectrometerDetector card: photon energy per order (eV) = 1.55; resolution (orders) = 0; dynamic range (dB) = 30; saturation = none; q_min = 11; response = unity.
```

The SpectrometerDetector card: photon energy per order (eV) = 1.55; resolution (orders) = 0; dynamic range (dB) = 30; saturation = none; q\_min = 11; response = unity.

```python
from ultrafastq.povm import SpectrometerDetector

viz.draw(SpectrometerDetector())
```

- **Class:** `ultrafastq.povm.spectrometer.SpectrometerDetector`
- **In a setup:** takes harmonic; gives signal
- **Glyph:** `xuv_spectrometer`
- **Drawn in:** [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [7.3](../_generated/notebooks/tutorials/07_detection_inference_evidence/03_spectrometers_and_calibration.ipynb)

(gallery-card_spectrometerresponse)=
### SpectrometerResponse

*detectors*

```{image} ../_generated/gallery/card_SpectrometerResponse.svg
:alt: The SpectrometerResponse card: filters (material, nm) = (Al 200); grating = grating_efficiency; detector = ccd_quantum_efficiency. Inset: response against photon energy (eV).
```

The SpectrometerResponse card: filters (material, nm) = (Al 200); grating = grating\_efficiency; detector = ccd\_quantum\_efficiency. Inset: response against photon energy (eV).

```python
from ultrafastq.povm import SpectrometerResponse

viz.draw(SpectrometerResponse())
```

- **Class:** `ultrafastq.povm.spectrometer.SpectrometerResponse`
- **In a setup:** a card only (it stands in no beam path)
- **Glyph:** `xuv_spectrometer`
- **Drawn in:** no tutorial notebook

(gallery-card_quantumpulsegate)=
### QuantumPulseGate

*detectors*

```{image} ../_generated/gallery/card_QuantumPulseGate.svg
:alt: The QuantumPulseGate card: gate_mode = gate; conversion = 0.4; weights = none; engine = modes.QuantumPulseGate; regime = conversion ∈ [0, 0.5]. Nested: QuantumPulseGate.gate_mode: Mode.
```

The QuantumPulseGate card: gate\_mode = gate; conversion = 0.4; weights = none; engine = modes.QuantumPulseGate; regime = conversion ∈ \[0, 0.5\]. Nested: QuantumPulseGate.gate\_mode: Mode.

```python
from ultrafastq.modes import Mode, QuantumPulseGate

viz.draw(QuantumPulseGate(gate_mode=Mode(carrier='frequency', label='gate', center=0.057, width=0.005),
                          conversion=0.4))
```

- **Class:** `ultrafastq.modes.temporal.QuantumPulseGate`
- **In a setup:** takes quantum; gives quantum
- **Glyph:** `bulk_crystal`
- **Drawn in:** [0.4](../_generated/notebooks/tutorials/00_fundamentals/04_modes.ipynb)

(gallery-card_deadtimemodel)=
### DeadTimeModel

*detectors*

```{image} ../_generated/gallery/card_DeadTimeModel.svg
:alt: The DeadTimeModel card: tau_dead = 50; paralyzable = False. Inset: measured rate × τ_dead against true rate × τ_dead.
```

The DeadTimeModel card: tau\_dead = 50; paralyzable = False. Inset: measured rate × τ\_dead against true rate × τ\_dead.

```python
from ultrafastq.open_systems import DeadTimeModel

viz.draw(DeadTimeModel(tau_dead=50.0))
```

- **Class:** `ultrafastq.open_systems.detectors.DeadTimeModel`
- **In a setup:** takes signal; gives signal
- **Glyph:** `unit` (a frame of the layout, not on the glyph sheets: a signal unit: coincidence electronics, a timing model; signal lines enter at the top)
- **Drawn in:** no tutorial notebook

(gallery-card_afterpulsemodel)=
### AfterpulseModel

*detectors*

```{image} ../_generated/gallery/card_AfterpulseModel.svg
:alt: The AfterpulseModel card: probability = 0.01; decay_time = 100. Inset: afterpulse kernel against τ / decay_time.
```

The AfterpulseModel card: probability = 0.01; decay\_time = 100. Inset: afterpulse kernel against τ / decay\_time.

```python
from ultrafastq.open_systems import AfterpulseModel

viz.draw(AfterpulseModel(probability=0.01, decay_time=100.0))
```

- **Class:** `ultrafastq.open_systems.detectors.AfterpulseModel`
- **In a setup:** takes signal; gives signal
- **Glyph:** `unit` (a frame of the layout, not on the glyph sheets: a signal unit: coincidence electronics, a timing model; signal lines enter at the top)
- **Drawn in:** no tutorial notebook

(gallery-card_recoverymodel)=
### RecoveryModel

*detectors*

```{image} ../_generated/gallery/card_RecoveryModel.svg
:alt: The RecoveryModel card: recovery_time = 20. Inset: relative efficiency against τ / recovery_time.
```

The RecoveryModel card: recovery\_time = 20. Inset: relative efficiency against τ / recovery\_time.

```python
from ultrafastq.open_systems import RecoveryModel

viz.draw(RecoveryModel(recovery_time=20.0))
```

- **Class:** `ultrafastq.open_systems.detectors.RecoveryModel`
- **In a setup:** takes signal; gives signal
- **Glyph:** `unit` (a frame of the layout, not on the glyph sheets: a signal unit: coincidence electronics, a timing model; signal lines enter at the top)
- **Drawn in:** no tutorial notebook

(gallery-card_detectordynamicschannel)=
### DetectorDynamicsChannel

*detectors*

```{image} ../_generated/gallery/card_DetectorDynamicsChannel.svg
:alt: The DetectorDynamicsChannel card: gate = 1; name = detector_dynamics; modes = all; dead_time = DeadTimeModel; afterpulse = AfterpulseModel. Nested: DetectorDynamicsChannel.dead_time: DeadTimeModel, DetectorDynamicsChannel.afterpulse: AfterpulseModel.
```

The DetectorDynamicsChannel card: gate = 1; name = detector\_dynamics; modes = all; dead\_time = DeadTimeModel; afterpulse = AfterpulseModel. Nested: DetectorDynamicsChannel.dead\_time: DeadTimeModel, DetectorDynamicsChannel.afterpulse: AfterpulseModel.

```python
from ultrafastq.open_systems import AfterpulseModel, DeadTimeModel, DetectorDynamicsChannel

viz.draw(DetectorDynamicsChannel(dead_time=DeadTimeModel(tau_dead=50.0),
                                 afterpulse=AfterpulseModel(probability=0.01, decay_time=100.0)))
```

- **Class:** `ultrafastq.open_systems.detectors.DetectorDynamicsChannel`
- **In a setup:** takes signal; gives signal
- **Glyph:** `unit` (a frame of the layout, not on the glyph sheets: a signal unit: coincidence electronics, a timing model; signal lines enter at the top)
- **Drawn in:** no tutorial notebook

(gallery-card_electronspectrometer)=
### ElectronSpectrometer

*detectors*

```{image} ../_generated/gallery/card_ElectronSpectrometer.svg
:alt: The ElectronSpectrometer card: efficiency = 0.8; resolution = 0.3; relative_resolution = 0; background_per_delay = 0; window = none; ideal = False. Inset: rms resolution σ(p) (a.u.) against momentum p (a.u.).
```

The ElectronSpectrometer card: efficiency = 0.8; resolution = 0.3; relative\_resolution = 0; background\_per\_delay = 0; window = none; ideal = False. Inset: rms resolution σ(p) (a.u.) against momentum p (a.u.).

```python
from ultrafastq.povm import ElectronSpectrometer

viz.draw(ElectronSpectrometer(efficiency=0.8, resolution=0.3))
```

- **Class:** `ultrafastq.povm.electron_spectrometer.ElectronSpectrometer`
- **In a setup:** takes electron; gives signal
- **Glyph:** `electron_tof`
- **Drawn in:** [3.2](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/02_quantized_rabbitt.ipynb), [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [3.9](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/09_quantum_streaking.ipynb), [3.10](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/10_streaking_certification.ipynb), [3.11](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/11_kraken_tomography.ipynb), [3.12](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/12_photoelectron_ion_entanglement.ipynb), [6.4](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/04_sfa_photoelectrons.ipynb), [6.5](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/05_coulomb_orbits.ipynb), [6.6](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/06_tdse1d_atom.ipynb), [6.8](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/08_metal_tips_and_quantum_light.ipynb), [6.11](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/11_electron_light_entanglement.ipynb), [7.3](../_generated/notebooks/tutorials/07_detection_inference_evidence/03_spectrometers_and_calibration.ipynb), [8.1](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/01_pinem_photon_exchange.ipynb), [8.2](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/02_free_electron_ramsey.ipynb), [8.5](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/05_qpinem_photon_statistics.ipynb), [8.6](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/06_electron_heralded_photons.ipynb), [8.7](../_generated/notebooks/tutorials/08_free_electron_and_xray_optics/07_electron_heralded_cats.ipynb)

(gallery-card_balanceddetector)=
### BalancedDetector

*detectors*

```{image} ../_generated/gallery/card_BalancedDetector.svg
:alt: The BalancedDetector card: efficiency = 0.8; electronic_noise = 0.05; common_mode_rejection = 0; laser_rin = 0; shot_noise_calibration = 0; ideal = False.
```

The BalancedDetector card: efficiency = 0.8; electronic\_noise = 0.05; common\_mode\_rejection = 0; laser\_rin = 0; shot\_noise\_calibration = 0; ideal = False.

```python
from ultrafastq.atto_interferometry import BalancedDetector

viz.draw(BalancedDetector(efficiency=0.8, electronic_noise=0.05))
```

- **Class:** `ultrafastq.atto_interferometry.eos_detection.BalancedDetector`
- **In a setup:** takes driver, field2, harmonic, quantum; gives signal
- **Glyph:** `balanced_diodes`
- **Drawn in:** [3.7](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/07_electro_optic_sampling.ipynb)
