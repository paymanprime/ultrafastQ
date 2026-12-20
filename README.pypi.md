# ultrafastQ

**The quantum optics of strong-field and attosecond physics, in one Python library.**

![version](https://img.shields.io/badge/version-3.3.2-blue) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![tests](https://img.shields.io/badge/tests-4947%20collected-brightgreen) ![license](https://img.shields.io/badge/license-MIT-green) ![qutip](https://img.shields.io/badge/QuTiP-optional%20%E2%89%A55.0-purple) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25430084.svg)](https://doi.org/10.5281/zenodo.25430084)

ultrafastQ computes what happens when quantum light meets strong fields: bright squeezed vacuum and other quantum light
driving atoms, molecules, solids and free electrons; the quantum states of the harmonics, photoelectrons and X-rays they
produce; and the detection, inference and evidence that certify a claim about them. Its 81 namespaces share one set of
conventions and three state cores (Gaussian, exact linear combinations of Gaussians, and Fock). Every number it reports
carries its evidence, and every element, setup, mechanism and result can be drawn by the library itself.

[![Explaining argon-bsv: the setup (BSV driver on an atom (strong-field approximation)); the mechanism, the intensity ensemble of quantum-driven HHG (computed, ✕ outside validity: top node I/I_BSI = 2.11); and the observable, a run's harmonic spectra (computed, ✕ outside validity: top node I/I_BSI = 2.11).](https://github.com/paymanprime/ultrafastQ/raw/v3.3.2/docs/img/readme_explain.png)](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/img/readme_explain.png)

`viz.explain(Scenario.preset("argon-bsv"))`: what the scenario builds, what happens in it and what it gives, every value marked with where it comes from (assumed by the preset, a default, or computed by a named call); the observable is computed with the scenario's own model. Both panels carry ✕ because the top node of the driver's intensity ensemble lies at 2.1 times argon's barrier-suppression intensity, beyond the strong-field approximation's validity. Click the figure for its full size.

---

## Contents

- [What it covers](#what-it-covers)
- [Design](#design)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Drawing what you compute](#drawing-what-you-compute)
- [The evidence behind every number](#the-evidence-behind-every-number)
- [Documentation](#documentation)
- [Testing](#testing)
- [Development and releases](#development-and-releases)
- [Scope of the ensemble picture](#scope-of-the-ensemble-picture)
- [References](#references)
- [Citation](#citation)
- [License](#license)

---

## What it covers

Eleven areas of physics, each taught by a chapter of the tutorials (148 notebooks in all), and the platform that ties
them together.

| Area | What you can compute | Main modules | Tutorials |
|---|---|---|---|
| 0 Fundamentals | Photon statistics, phase space and the conversion between representations; modes, channels and measurements; the field object; drivers, media and `run_experiment`; the generalized ensemble and the hybrid CV×DV core; numerics and uncertainty | `states`, `phasespace`, `gaussian_multimode`, `nongaussian`, `modes`, `channels`, `povm`, `ensembles`, `hybrid`, `drivers`, `media`, `experiment` | [00](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/00_fundamentals/README.md) |
| 1 Bright squeezed vacuum | From squeezed to bright squeezed vacuum; Schmidt modes, gain narrowing and time ordering; single-shot pulses and their heavy tails; BSV as a driver; Kerr non-Gaussianity; SU(1,1) interferometry; photonic time crystals; twin beams and matter waves; source engineering and inverse design | `bsv_source`, `kerr_bsv`, `su11_interferometer`, `photonic_time_crystal`, `atom_optics` | [01](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/01_bright_squeezed_vacuum/README.md) |
| 2 Quantum high-harmonic generation | Spectra under classical and quantum drivers; the cutoff extension and the photon-statistics force; the quantum state of the harmonics (displacement, conditioning, cats and kittens); the exact electron–photon wavefunction; many quantized modes as a matrix-product state; the harmonic comb as a multimode Gaussian state; click statistics; resonant and sideband entanglement | `qhhg`, `qed`, `qedhhg`, `correlations`, `hhg_click_statistics`, `resonant_hhg_entangler`, `qshhg_sidebands` | [02](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/02_quantum_hhg/README.md) |
| 3 Attosecond quantum optics | Attosecond trains from quantum drivers; quantized and quantum-dressed RABBITT; XUV homodyne; correlation interferometry; electro-optic sampling; quantum timing; quantum streaking and its certification; KRAKEN tomography; photoelectron–ion entanglement | `atto_interferometry`, `quantum_streaking` | [03](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/03_attosecond_quantum_optics/README.md) |
| 4 Solids and quantum materials | Tight-binding bands and Berry phases; the semiconductor Bloch equations in three formulations; harmonics of ZnO and of published materials; dephasing and excitons; quantum light driving a solid; SSH chains and Chern insulators; forbidden harmonics; Mott insulators and the Hubbard chain | `solids`, `media` | [04](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/04_solids_and_quantum_materials/README.md) |
| 5 Propagation and decoherence | Phase matching and harmonic build-up; the covariance propagator; the UPPE and thick crystals; collective emission; quantized propagation; Lindblad dynamics and the regression theorem; leaky cavities and noiseless amplification; stochastic Maxwell–Bloch | `propagation`, `open_systems`, `qutip_bridge` | [05](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/05_propagation_and_decoherence/README.md) |
| 6 Strong-field quantum optics | The three-step model; the Lewenstein SFA with ground-state depletion; quantum orbits and caustics; photoelectrons and Coulomb orbits; the 1D TDSE; ionization by quantum light; metal tips; photon and electron counting; relativistic plasma mirrors; electron–light entanglement | `semiclassical`, `strong_field` | [06](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/06_strong_field_quantum_optics/README.md) |
| 7 Detection, inference and evidence | Detectors as POVMs and their realism; calibration; heralding; nonclassicality witnesses; homodyne tomography; the bootstrap; Bayesian inference; certified claims from laboratory data; experiment design; uncertainty budgets and emulators; metrology, imaging, spectroscopy and CV-QKD | `measure`, `povm`, `expdata`, `expdesign`, `analysis`, `applications`, `optimize`, `uq`, `benchmarks` | [07](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/07_detection_inference_evidence/README.md) |
| 8 Free electrons and X-rays | PINEM and free-electron Ramsey interferometry; the electron's Wigner function and its tomography; Q-PINEM; electron-heralded photons and cats; relativistic emitters; FEL photon statistics; X-ray down-conversion and pair imaging; nuclear cavity QED and quantum control | `dynamics`, `xray_qo` | [08](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/08_free_electron_and_xray_optics/README.md) |
| 9 Structured and chiral fields | Dynamical symmetries and selection rules; bicircular fields; the two-colour vector TDSE; chiral media; vortex and vector beams; spatiotemporal vortices; OAM-entangled pairs and hyperentanglement; quantum fluctuations in forbidden geometries | `symmetry`, `structured_light`, `chiral_qhhg` | [09](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/09_structured_and_chiral_fields/README.md) |
| 10 Atoms and molecules | The native 3D TDSE (partial waves, gauges, absorbers, batches, tSURFF); HHG and photoelectrons in 3D; noble gases; nondipole effects; Hartree–Fock, TDCIS and TD-CASSCF; H2+ and molecules through PySCF; vibronic dynamics | `tdse3d`, `manybody`, `tensornet` | [10](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/10_atoms_and_molecules/README.md) |
| The platform | Scenarios, presets and registered questions with certified answers; the model hierarchy, the capability registry and the router; the evidence graph, certificates and registered predictions; the visual layer; levels of reproduction; plugins and interoperability | `scenario`, `questions`, `hierarchy`, `router`, `capability`, `benchmarks`, `viz`, `reproduce`, `plugins`, `interop` | [00](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/00_fundamentals/README.md), [07](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/07_detection_inference_evidence/README.md) |

Every namespace, with its layer, its owners and its size, is in [`docs/package_map.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/package_map.md) and
[`docs/architecture.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/architecture.md); the second draws the import graph that the tests hold the code to.

## Design

1. **Analytic anchors everywhere.** Every module is tested against closed-form limits or published numbers: the
   coherent driver reproduces the classical spectrum exactly, PINEM reproduces P_k = |J_k(2|gβ|)|², squeezing meters
   read ∓8.686 r dB, and the 1/N coherence law holds to machine precision.
2. **Composability over configuration.** Drivers, media and measurements are orthogonal axes joined by small
   interfaces, so new physics plugs in without touching the engines.
3. **Physical Hilbert spaces.** Bright fields stay in the Gaussian representation; Fock truncation is kept for
   small photon numbers and guarded by `check_truncation`.
4. **Honest provenance.** Docstrings cite their source papers, models taken from preprints are flagged, and what
   fails is recorded rather than hidden.

## Installation

ultrafastQ needs Python 3.10 or later; its only required dependencies are NumPy and SciPy.

```bash
pip install ultrafastq            # NumPy and SciPy only
ultrafastq version                # the library, Python and the optional packages found
```

Optional extras, each behind an import guard (the core runs without any of them):

```bash
pip install "ultrafastq[viz]"         # matplotlib: the renderers of the visual layer
pip install "ultrafastq[qutip]"       # QuTiP >= 5.0: the Fock-space engines and oracles
pip install "ultrafastq[perf]"        # Numba, joblib: the batched kernels
pip install "ultrafastq[chemistry]"   # PySCF: the structure data of molecules
pip install "ultrafastq[gpu]"         # CuPy: tdse3d.run_batch_xp on a GPU
```

The package holds the library and the data it reads. The tutorials, the tests and the stored long runs are in the
repository; for them, and to develop, install from a checkout, where an extra is written `-e ".[viz]"`:

```bash
git clone https://github.com/paymanprime/ultrafastQ.git
cd ultrafastQ
pip install -e ".[notebooks]"     # matplotlib and Jupyter: what most tutorials need
pip install -e ".[notebooks,qutip,chemistry,io,perf]"   # every package the tutorials import, and Numba
pip install -e ".[test]"          # pytest and Hypothesis
pip install -e ".[test,qutip,viz]"
```

The tutorials run with `notebooks`, except those that import an optional package: QuTiP (extra `qutip`: notebooks
0.3, 3.3, 5.7, 5.8, 7.4, 7.6, 7.15, 8.5, 8.6 and 8.7), PySCF (extra `chemistry`: 10.12 and 10.13) and h5py (extra `io`: 0.13). Numba
(extra `perf`) is optional, but the 3D TDSE notebooks of chapter 10 keep their stated times only with it: without it
the solver runs on its NumPy kernels.

The other extras are `validation`, `dev`, `jax`, `torch`, `dask`, `nested`, `lab`, `interop`, `workflows` and `docs` (`pyproject.toml`). `requirements/` holds locked environments with every package pinned by its hash
(`pip install --require-hashes --no-deps -r requirements/validation.txt`, then `pip install --no-deps -e .`
reproduces the environment of the full test tier), and `docker/` and `apptainer/` hold the CPU, TeX, CUDA and Qprop
images ([`docker/README.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docker/README.md)).

## Quickstart

`ufq` is the short import name of the package: `import ufq` is `import ultrafastq`, and `ufq.<module>` is the module
`ultrafastq.<module>` itself, not a copy.

```python
from ufq.drivers import BSVDriver
from ufq.experiment import run_experiment
from ufq.media import GasJet
from ufq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

# 800 nm, 1.5e14 W/cm2 on a hydrogen-like gas, driven by single-mode bright squeezed vacuum
omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
out = run_experiment(BSVDriver(n_modes=1), GasJet(Ip=0.5), E0, omega, n_samples=10)
print(f"cutoff: H{out['classical_cutoff']:.0f} -> H{out['cutoff']:.0f}")   # the extension BSV gives
```

An optical cat conditioned on high-harmonic generation, and its Wigner function:

```python
from ufq.qed import conditioned_cat
from ufq.viz import plot_wigner

cat = conditioned_cat(alpha=5.0 + 0j, delta_alpha=1.5 + 0.8j)
plot_wigner(cat)                                   # the negativity is annotated
```

Free-electron quantum optics on QuTiP (the `qutip` extra):

```python
import qutip as qt
from ufq.dynamics import QPinemInteraction

pin = QPinemInteraction(g=0.08, n_electron=20, n_photon=70)
P_k = pin.sideband_probabilities(qt.coherent(70, 5.0))                     # |J_k(2|g beta|)|^2 in the classical limit
photon = pin.heralded_photon_state(qt.basis(70, 0), electron_sideband=-1)  # exactly |1>
```

A research question on a scenario, answered by a route the library chooses and certified with its uncertainty
budget, is one call, `ufq.questions.ask("harmonic_statistics", scenario, order=19, coupling=1e-6, certify=True)`:
the showcase of notebook 2.14 asks it of the argon scenario and gets the certified g2 of H19, and
[`docs/question_catalogue.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/question_catalogue.md) lists every question.

## Drawing what you compute

The visual layer, `ufq.viz` ([the visual guide](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/visual_guide.md), [the gallery](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/gallery.md),
[the visual language](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/visual_language.md)), draws what you hold, every value marked with where it comes from:

```python
from ufq import viz
from ufq.drivers import BSVDriver
from ufq.measure import Spectrometer
from ufq.media import GasJet
from ufq.scenario import Scenario
from ufq.states import GaussianState

viz.draw(BSVDriver(n_modes=2))                     # its card: every number read from the object or computed
viz.setup(BSVDriver(n_modes=2), viz.optics.focus(f_mm=500), GasJet(Ip=0.579),
          viz.optics.filter("Al", blocks=("driver",)), Spectrometer()).draw()   # a setup: a drawing, it runs nothing
viz.mechanism(GaussianState.squeezed_vacuum(0.6))  # a mechanism view: its Wigner function, with its validity
viz.mechanism(name="rabbitt_paths", nbar=4)        # one of 55 views, computed with the library's own functions
viz.show_schematic("kraken")                       # one of 24 named schematics
viz.explain(Scenario.preset("argon-bsv"))  # setup, mechanism and observable, with the scenario's own model
viz.animate(name="three_step")                     # a self-contained HTML player
```

It draws cards of 116 classes (`viz.coverage()` says how each of 207 classes is drawn), 55 mechanism views in eleven
areas, 34 result views (`viz.draw(result)`, each with the badge of its own validity), 14 plotting functions, 24 named
schematics, 10 preset scenarios and three animations. The gallery holds all 298 figures with the code that drew each,
and 178 baselines hold them to their images.

## The evidence behind every number

- **The validation suite:** 265 records with 1,378 checks, each labelled by its evidence class (a closed form, a model
  with illustrative or published parameters, an independent code, reproduced measured data, or stored outputs of an
  independent code): all 1,378 pass. Beside the checks the suite reports 68 limits of validity, comparisons outside the documented domain of the model they test; each is listed with its
  reason in [`docs/capabilities.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/capabilities.md), what the library does not claim.
- **Certified answers:** seven showcases, one per research direction, take a research question from a preset scenario to a certified
  number with its uncertainty budget; the stored certificates are audited in
  [`docs/certificate_audit.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/certificate_audit.md).
- **Registered predictions:** 35 predictions, each registered with a hash of its text, value and uncertainty budget; 26 are in force (not superseded) and 11 of them are open. The 15 scored ones are scored against the library's own computations, none against an experiment: 3 after their registration, and 12 were registered after the result that scores them was stored.
- **The evidence graph** (`ufq.benchmarks.evidence`) connects the checks, records, independent codes, certificates,
  predictions and claims; [`docs/validation_report.html`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/validation_report.html) and
  [`docs/evidence_changelog.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/evidence_changelog.md) are generated from it at each release.
- **Reproduction:** `ultrafastq reproduce paper --level 0` checks an installation with the default test run, and
  `ultrafastq suite run` recomputes the validation suite record by record.
- **Citing:** `ufq.cite` lists the references for the work of a session, among them the papers of the records and
  data it used ([`docs/citing.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/citing.md)).

## Documentation

- [`GUIDE.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/GUIDE.md): the researcher's orientation, with the field map, the on-ramps for theory, design and data
  analysis, and the convention traps; its Python blocks run in the tests.
- [`tutorials/README.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/tutorials/README.md): the eleven chapters, 148 notebooks stored with the outputs of the
  release, each ending with checks of its results.
- The site, `docs/` (Sphinx): [getting started](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/getting_started.md), the
  [package map](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/package_map.md), the [architecture](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/architecture.md), the
  [question catalogue](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/question_catalogue.md), the [plugin API](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/plugin_api.md) and the
  [plugins](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/plugins.md), [performance](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/performance.md), and the user guide and reference tables,
  [`docs/COMPANION.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/COMPANION.md).
- [`Use Guides/`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/Use%20Guides/README.md): the two user guides as PDFs, the user guide and reference tables, and the
  methods, validation and results of each area.

## Testing

```bash
python -m pytest                                          # default run: fast tier (4835) + property tier (62); 4947 with the slow tiers
python -m pytest -o addopts="" -m "convergence or crosscheck"   # convergence and cross-check tiers
ULTRAFASTQ_SUITE_JOBS=4 python -m pytest -m validators          # every record recomputed and compared with the stored suite
```

Tests of an optional package skip when it is absent (QuTiP, matplotlib, Numba, JAX, h5py, pint, The Walrus,
Strawberry Fields, Snakemake): the recorded run, on a machine without JAX, Strawberry Fields and
Snakemake, skipped 14 tests of the default run. The property tier runs a seeded sweep everywhere and a Hypothesis search
where Hypothesis is installed, so the collected count (4947) does not depend on the environment.

## Development and releases

Issues and pull requests are welcome. [`CONTRIBUTING.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/CONTRIBUTING.md) describes the setup, the test tiers and what a
change needs: an analytic-limit or published-benchmark test, a benchmark record with its evidence class, the public-API
snapshot, the layering, and the generated documents. The project has a [code of conduct](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/CODE_OF_CONDUCT.md),
[governance](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/GOVERNANCE.md) with area owners, and a [security policy](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/SECURITY.md).

Releases follow semantic versioning on the public API ([`DEPRECATION_POLICY.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/DEPRECATION_POLICY.md)) and the
checklist of [`RELEASE.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/RELEASE.md): `ultrafastq release bump X.Y.Z` writes the version into every file that carries
it, `ultrafastq release check` verifies them with the changelog and the metadata, and `ultrafastq release dist-check
--install` builds the sdist and the wheel, checks them and installs the wheel into a clean environment. Plugins add a
medium, a driver, a model, a question, a dataset or a check from outside the library through plugin API 1.0
(`ultrafastq plugin new NAME`; `packages/` holds two). The release history is [`CHANGELOG.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/CHANGELOG.md).

## Scope of the ensemble picture

`run_experiment` computes photon-counting observables of the emission as an average of classical single-shot responses over the driver's phase-space distribution (Gorlach et al. 2023). Three levels are available, each exact only under stated conditions:

| mode | average | exact when |
|---|---|---|
| `"intensity"` (default for single-color drivers) | `S_q(Ω) = ∫ dI P(I) S_cl(Ω; I)` — one cycle-averaged intensity per shot, fixed envelope | the driver is a single temporal mode (or its energy statistics suffice), the medium responds to the field amplitude only (single color, long pulse), and the observable is incoherent over the ensemble (photon-counting spectra; exact for P-representable drivers, bright-limit form for squeezed vacuum) |
| `"amplitude"` (default for two-color drivers) | `∫ d²α P(α) S_cl(Ω; α)` — complex slowly varying amplitude, so phase statistics reach the medium; only the quantum component of a pump–probe waveform fluctuates | as above, plus phase-sensitive waveforms; also returns the coherent mean-field spectrum `|⟨D(ω)⟩|²` (what a mean-field/homodyne measurement sees), which vanishes for sign-random BSV and phase-diffused light while `⟨|D|²⟩` does not |
| `"trajectory"` | stochastic waveforms `E(t) = Re Σ_k c_k u_k(t) e^{iωt}` on envelope-weighted temporal modes | multimode sources with intra-pulse structure; `M = 1` reproduces the intensity ensemble exactly, and for `M > 1` the difference from it *is* the error of the single-temporal-mode approximation |

Not included in any mode: back-action of the medium on the driver and propagation (see `qed` and `propagation`). Ground-state depletion is included by the gas target (`GasJet(depletion=True)`, default); solids clip heavy-tailed drivers at `damage_threshold_wcm2`. Every result dictionary reports the per-node ionization fractions and the probability mass above the damage threshold, and two cutoff definitions: the plateau *knee* (two-segment fit of the harmonic-peak envelope; consistent with `I_p + 3.17 U_p` to ~10 %) and the −25 dB point (end of the fall-off region). `ensemble_convergence` tabulates plateau yield and both cutoffs against node count and time grid; spectra are dt-normalized so that they converge to a grid-independent limit.

## References

The library implements models and protocols from the following works; `ufq.cite()` gives the ones a session used.

**Foundations — quantum-optical HHG and conditioning**
- M. Lewenstein *et al.*, "Generation of optical Schrödinger cat states in intense laser–matter interactions," *Nat. Phys.* **17**, 1104 (2021).
- P. Stammer *et al.*, "Quantum electrodynamics of intense laser–matter interactions: a tool for quantum state engineering," *PRX Quantum* **4**, 010201 (2023).
- P. Stammer, "Absence of quantum optical coherence in high harmonic generation," *Phys. Rev. Research* **6**, L032033 (2024).
- J. Rivera-Dean *et al.*, "Squeezed states of light after high-harmonic generation in excited atomic systems," *Phys. Rev. A* **110**, 063118 (2024).
- P. Stammer *et al.*, "Entanglement and squeezing of the optical field modes in high harmonic generation," *Phys. Rev. Lett.* **132**, 143603 (2024).

**Quantum drivers — BSV-driven strong-field physics**
- A. Gorlach *et al.*, "High-harmonic generation driven by quantum light," *Nat. Phys.* **19**, 1689 (2023).
- M. Even Tzur *et al.*, "Photon-statistics force in ultrafast electron dynamics," *Nat. Photon.* **17**, 501 (2023).
- M. Even Tzur *et al.*, "Generation of squeezed high-order harmonics," *Phys. Rev. Research* **6**, 033079 (2024).
- A. Rasputnyi *et al.*, "High-harmonic generation by a bright squeezed vacuum," *Nat. Phys.* **20**, 1960 (2024).
- J. Heimerl *et al.*, "Multiphoton electron emission with non-classical light," *Nat. Phys.* **20**, 945 (2024).
- S. Lemieux *et al.*, "Photon bunching in high-harmonic emission controlled by quantum light," *Nat. Photon.* **19**, 767 (2025).

**Experimental quantum optics of HHG**
- G. Theidel *et al.*, "Evidence of the quantum optical nature of high-harmonic generation," *PRX Quantum* **5**, 040319 (2024); extended analysis *Phys. Rev. Research* **7**, 033223 (2025).
- T. Sloan *et al.*, "Entangling extreme ultraviolet photons through strong-field pair generation," *Nat. Photon.* **19**, 751 (2025).

**Quantized-field SFA and solids**
- E. Lange and L. B. Madsen, "Quantum-optical high-harmonic generation" formulation, *Phys. Rev. A* **111**, 013113 (2025).
- V. Gothelf, E. Lange, and L. B. Madsen, "Semiconductor Bloch equations with quantized fields," *Phys. Rev. A* **111**, 063105 (2025).
- E. Lange, S. V. B. Hansen, and L. B. Madsen, Fermi–Hubbard HHG, *Phys. Rev. A* **109**, 033110 (2024); *Phys. Rev. Lett.* **135**, 043603 (2025).
- M. Yi *et al.*, "Massively entangled bright states of light," *Phys. Rev. X* **15**, 011023 (2025).

**Attosecond quantum-state tomography and interferometry**
- H. Laurell *et al.*, "Measuring the quantum state of photoelectrons," *Nat. Photon.* **19**, 352 (2025); theory: *Phys. Rev. Research* **4**, 033220 (2022).
- D. Busto *et al.*, "Probing electronic decoherence with high-resolution attosecond photoelectron interferometry," *Eur. Phys. J. D* **76**, 112 (2022).

**Plasma quantum optics**
- K. Qu and N. J. Fisch, relativistic four-wave mixing photon pairs, *Phys. Rev. E* **110**, 065211 (2024).
- A. Di Piazza and K. Qu, squeezed-vacuum control of nonlinear Compton emission, *Phys. Rev. Lett.* **136**, 085001 (2026).
- U. Teubner and P. Gibbon, "High-order harmonics from laser-irradiated plasma surfaces," *Rev. Mod. Phys.* **81**, 445 (2009) (ROM/CWE/CSE background).

**Free-electron quantum optics**
- O. Kfir, "Entanglements of electrons and cavity photons in the strong-coupling regime," *Phys. Rev. Lett.* **123**, 103602 (2019).
- A. Ben Hayun *et al.*, "Shaping quantum photonic states using free electrons," *Sci. Adv.* **7**, eabe4270 (2021).
- J.-W. Henke *et al.*, electron–photon pair generation and entanglement, *Phys. Rev. A* **111**, 012610 (2025) and successors.
- R. Dahan *et al.*, "Creation of optical cat and GKP states using shaped free electrons," *Phys. Rev. X* **13**, 031001 (2023).
- A. Feist *et al.*, "Cavity-mediated electron-photon pairs," *Science* **377**, 777 (2022).

**X-ray and nuclear quantum optics**
- K. P. Heeg and J. Evers, "X-ray quantum optics with Mössbauer nuclei embedded in thin-film cavities," *Phys. Rev. A* **88**, 043828 (2013).
- D. Lentrodt *et al.*, ab initio few-mode theory for nuclear cavities, *Phys. Rev. Research* **2**, 023396 (2020).
- R. Röhlsberger *et al.*, "Collective Lamb shift in single-photon superradiance," *Science* **328**, 1248 (2010).

> **Preprint caveat.** Some implemented models derive from arXiv preprints not yet peer-reviewed at the time of writing (SRS plasma squeezing, arXiv:2507.12288; two-photon synchrotron, arXiv:2604.20672; parts of the attosecond quantum-noise and coherence-theory layers). They are flagged in the corresponding docstrings; treat their rates as design estimates.

## Citation

If this library contributes to your research, please cite the software release:

```bibtex
@software{ultrafastq,
  title   = {{ultrafastQ}: an open-source Python library for strong-field and attosecond quantum optics},
  author  = {Kazemikhah, Payman and Zhang, Ruolun and Kim, Byunghoon and Luo, Xiangyu and Ducorsky, Zachary and Zhu, Yu-Peng and Hossain, Md. Shafayat and Hasan, M. Zahid},
  version = {3.3.2},
  year    = {2026},
  doi     = {10.5281/zenodo.25430084},
  url     = {https://github.com/paymanprime/ultrafastQ}
}
```

Every release is archived on Zenodo: [doi:10.5281/zenodo.25430084](https://doi.org/10.5281/zenodo.25430084) cites all of them and resolves to the latest, and
each release has its own DOI on that page (release 3.3.2: [doi:10.5281/zenodo.25430085](https://doi.org/10.5281/zenodo.25430085)).

Please also cite the papers behind the models, records and data you use: `ufq.cite()` lists them for the work of a session, and [`docs/citing.md`](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/docs/citing.md) explains it.

## License

Released under the **MIT License** — see [LICENSE](https://github.com/paymanprime/ultrafastQ/blob/v3.3.2/LICENSE).
