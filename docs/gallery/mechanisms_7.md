# Mechanisms, area 7: detection, inference and evidence

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The mechanism views of area 7 (detection, inference and evidence), in the catalogue's order (each entry names the notebooks that draw it). A view is computed by the library function the physics already uses, states its model, and reads its badge from that statement: ✓ valid, ! caution, ✕ outside validity, ? unknown (no check decides).

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Area 7: detection, inference and evidence

(gallery-mech_povm_elements)=
### povm_elements

*the elements of a detector's POVM · area 7*

```{image} ../_generated/gallery/mech_povm_elements.svg
:alt: The POVM of 1 click detector, 'clicks[1]': its Fock-diagonal elements Π_k(n), the probability of outcome k for n incident photons, for n up to 12, as a matrix and as curves of the first outcomes, whose sum over the 2 outcomes is one for every n (largest deviation 2e-16).
```

The POVM of 1 click detector, 'clicks\[1\]': its Fock-diagonal elements Π\_k(n), the probability of outcome k for n incident photons, for n up to 12, as a matrix and as curves of the first outcomes, whose sum over the 2 outcomes is one for every n (largest deviation 2e-16).

```python
viz.mechanism(name="povm_elements")
```

- **Can compute with (any option):** `povm.POVM`, `povm.POVM.elements`, `povm.POVM.probability`, `measure.ClickDetector`, `measure.PNRDetector`, `povm.from_click_detector`, `povm.from_pnr`, `povm.from_electron_counter`, `povm.from_homodyne`, `states.GaussianState.vacuum`, `states.GaussianState.squeezed_vacuum`, `states.coherent_pn`
- **Validity:** `function:povm.POVM.elements`; `model:phase-insensitive POVM, diagonal in the Fock basis`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_povm_elements_closed_forms`
- **Parameters (defaults):** detector = click, η = 0.6, p_dark = 0.01, detectors = 1, σ_res = 0.3, n up to = 12, θ = 0 rad, r = 0.5
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [0.6](../_generated/notebooks/tutorials/00_fundamentals/06_measurements_observables.ipynb), [2.10](../_generated/notebooks/tutorials/02_quantum_hhg/10_click_statistics.ipynb), [3.4](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/04_xuv_homodyne.ipynb), [6.9](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/09_photon_and_electron_counting.ipynb), [7.1](../_generated/notebooks/tutorials/07_detection_inference_evidence/01_detectors_as_povms.ipynb), [7.2](../_generated/notebooks/tutorials/07_detection_inference_evidence/02_detector_realism.ipynb)

(gallery-mech_inference_chain)=
### inference_chain

*from data to a certificate · area 7*

```{image} ../_generated/gallery/mech_inference_chain.svg
:alt: A squeezing certificate from quantum streaking of a displaced squeezed state (r = 0.3, α = 0.5): 300 electrons drawn at each of 96 delays from the exact spectrogram, the exact-likelihood fit V_min = 0.2442 ± 0.0270 against the true 0.2744, its posterior with the 95 % interval [0.1988, 0.2984], and the z test's certificate from its own moment fit, 3.08 dB below shot noise with a nominal 95 % lower bound of 2.35 dB. A transform-limited photoelectron of this width (τ_e = 60 as) would see V_min = 0.2872. Badge: ! caution (z test: anticonservative at small counts).
```

A squeezing certificate from quantum streaking of a displaced squeezed state (r = 0.3, α = 0.5): 300 electrons drawn at each of 96 delays from the exact spectrogram, the exact-likelihood fit V\_min = 0.2442 ± 0.0270 against the true 0.2744, its posterior with the 95 % interval \[0.1988, 0.2984\], and the z test's certificate from its own moment fit, 3.08 dB below shot noise with a nominal 95 % lower bound of 2.35 dB. A transform-limited photoelectron of this width (τ\_e = 60 as) would see V\_min = 0.2872. Badge: ! caution (z test: anticonservative at small counts).

```python
import ultrafastq.expdata  # registers the view inference_chain

viz.mechanism(name="inference_chain")
```

- **Can compute with (any option):** `states.GaussianState.squeezed_vacuum`, `states.GaussianState.displaced`, `observables.evaluate`, `quantum_streaking.streaking_trace`, `expdata.sample_streaking_counts`, `expdata.mle_fit`, `expdata.posterior_sample`, `expdata.certify_squeezing_with_confidence`, `quantum_streaking.certification_regime`
- **Validity:** `capability:quantum_streaking.streaking_trace`; `function:quantum_streaking.streaking_trace`; `function:expdata.certify_squeezing_with_confidence`; `model:impulsive single-mode streaking, Gaussian momenta, exact likelihood`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_inference_chain_recovers_the_squeezing`
- **Parameters (defaults):** r = 0.3, α = 0.5, ω = 0.057 a.u., κ = 0.08, σ₀² = 0.01, delays = 96, IR periods = 4, electrons per delay = 300, seed = 1, posterior samples = 1500, burn-in = 400, confidence = 0.95, bins = 30
- **Provided by:** `ultrafastq.expdata` (registered when it is imported)
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [3.10](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/10_streaking_certification.ipynb), [7.8](../_generated/notebooks/tutorials/07_detection_inference_evidence/08_bayesian_inference.ipynb), [7.9](../_generated/notebooks/tutorials/07_detection_inference_evidence/09_lab_data_to_certified_claim.ipynb)

(gallery-mech_evidence_graph)=
### evidence_graph

*the evidence graph of the validation suite · area 7*

```{image} ../_generated/gallery/mech_evidence_graph.svg
:alt: The evidence behind the claim c4_share (share of ZnO's above-gap interband yield beyond the critical-density field at 0.2 of its intensity), as the evidence graph of the stored validation suite of release 3.3.2 holds it: 16 checks grouped by record and status, 1 certificate and 0 predictions, and the records, codes and datasets the checks test against (a failed check that is not one of the claim's own checks is not in its verdict); and the 1782 nodes of that suite's graph by kind.
```

The evidence behind the claim c4\_share (share of ZnO's above-gap interband yield beyond the critical-density field at 0.2 of its intensity), as the evidence graph of the stored validation suite of release 3.3.2 holds it: 16 checks grouped by record and status, 1 certificate and 0 predictions, and the records, codes and datasets the checks test against (a failed check that is not one of the claim's own checks is not in its verdict); and the 1782 nodes of that suite's graph by kind.

```python
import ultrafastq.benchmarks  # registers the view evidence_graph

viz.mechanism(name="evidence_graph")
```

- **Can compute with (any option):** `benchmarks.evidence.graph_from_stored`, `benchmarks.evidence.evidence_for`, `benchmarks.evidence.EvidenceGraph.of_kind`, `benchmarks.evidence.EvidenceGraph.out`, `benchmarks.claims.CLAIMS`, `benchmarks.claims.certified_format`
- **Validity:** `function:benchmarks.evidence.graph_from_stored`; `model:the stored validation suite`
- **Anchor:** `tests/test_viz_mechanisms_anchors.py::test_evidence_graph_counts_the_stored_checks`
- **Parameters (defaults):** claim = claim:c4_share, stored suite = none
- **Provided by:** `ultrafastq.benchmarks` (registered when it is imported)
- **API:** {py:func}`ultrafastq.viz.mechanism`
- **Drawn in:** [7.14](../_generated/notebooks/tutorials/07_detection_inference_evidence/14_validation_suite_and_claims.ipynb), [7.15](../_generated/notebooks/tutorials/07_detection_inference_evidence/15_evidence_gates_and_reproduction.ipynb)
