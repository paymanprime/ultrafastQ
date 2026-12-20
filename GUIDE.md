# ultrafastQ — Getting Started for Researchers

A field guide for people entering **extreme / ultrafast quantum optics** who
want to use this library for theory, experiment design, or data analysis.
Everything below is runnable; every claim traces to a test or a curated
benchmark record.

---

## 1. What this library is

ultrafastQ computes the quantum optics of strong-field and attosecond science
in one set of conventions: quantum drivers such as bright squeezed vacuum
(BSV), the atoms, molecules, solids and free electrons they drive, the quantum
state of the harmonics, photoelectrons and X-rays that leave, and the
detection, inference and evidence that connect all of it to measured data. Its
state cores are Gaussian first (Gaussian states, exact linear combinations of
Gaussians, and Fock space where photon numbers are small); around them stand
quantum-optical high-harmonic generation (QHHG), entangled harmonic combs,
SU(1,1) metrology, quantum-optical attosecond streaking and photon-click
certification, and beneath them the ab initio engines listed below. The
README's table "What it covers" names the modules and tutorials of each area.

Three design decisions define it:

1. **One shared multimode Gaussian machinery.** Sources, interferometers,
   entanglement engines, and certification protocols are all built on the same
   symplectic covariance formalism (`gaussian_multimode`). The payoff is
   cross-module identities the test suite enforces at machine precision:
   photonic-time-crystal vacuum amplification *is* the BSV Bogoliubov map;
   the Kerr mixture decomposition *equals* the propagation module's
   absorption r_eff; the streaking engine matches the independently built
   parametrized model to 1e-16.
2. **Every number is anchored.** Each feature ships with analytic-limit tests
   or published-benchmark validators (`ultrafastq.benchmarks`:
   `run_validation_suite()` runs one validator per curated record and classifies every check (analytic, reference, reproduction, inference, calibrated, signature, quantitative; see `KINDS`) — Manceau, Kern, Yi, Lemieux, Rivera-Dean, Theidel, Rasputnyi, …).
   Preprint-derived physics is explicitly flagged in docstrings and records.
3. **The loop is closed.** `expdata` turns retrievals into calibrated
   inference (error bars with verified coverage, certification with a
   controlled false-positive rate); `optimize` inverts the stack (target
   figure of merit → source parameters, with Fisher information available as
   an objective).

Beside the Gaussian machinery the library holds ab initio engines: the
time-dependent Schrödinger equation in one and three dimensions (`media`,
`tdse3d`), TDCIS and TD-CASSCF for many-electron atoms (`manybody`), the
semiconductor Bloch equations (`solids`), exact electron–photon and Fock-space
dynamics (`qedhhg`, `hybrid`, `qutip_bridge`), and propagation by the
unidirectional pulse equation, Maxwell's equations in thick crystals and the
stochastic Maxwell–Bloch equations (`propagation`, `solids`).

What it is **not**: a general electronic-structure code (molecules beyond one
electron come through PySCF, and correlated dynamics stops at an active
electron pair), nor a substitute for a cluster: the long three-dimensional
runs behind the papers are stored results (`docs/long_runs`), and
[`docs/capabilities.md`](docs/capabilities.md) lists what is not available and
the documented limits of each model.

## 2. Ten-minute orientation

```bash
pip install -e ".[test,qutip,viz,notebooks]"
python -m pytest tests/          # fast tier; -o addopts="" -m "convergence or crosscheck" for the slow tiers
```

```python
from ultrafastq.benchmarks import list_benchmarks, run_validation_suite

print(len(list_benchmarks()), "curated records, for example", list_benchmarks()[:4])
out = run_validation_suite(["peng2006", "gorlach2023"])     # the validators of two records: seconds
print(out["n_passed"], "/", out["n_total"], "checks pass;", out["by_kind"])
```

`run_validation_suite()` without arguments runs the validator of every record. That takes the better part of an hour
on one core and is not part of a ten-minute tour: the suite of the release is stored
(`paper/data/validation_suite.json`) and reported check by check in
[`docs/validation_report.html`](docs/validation_report.html), and `ultrafastq suite run` recomputes it record by
record.

To see what a scenario builds, what happens in it and what it gives, draw it (the visual layer, `ultrafastq.viz`;
[`docs/visual_guide.md`](docs/visual_guide.md) is its guide and [`docs/gallery.md`](docs/gallery.md) shows every figure
it draws, with the code that drew it):

```python
from ultrafastq import viz
from ultrafastq.scenario import Scenario
viz.explain(Scenario.preset("argon-bsv"))     # what the scenario builds, does and gives
```

Then open `tutorials/README.md`: eleven chapters of notebooks, from the
fundamentals (units, states, modes, channels, measurements, scenarios and
questions) through bright squeezed vacuum, quantum HHG, attosecond quantum
optics, solids, propagation and decoherence, strong-field quantum optics,
detection and inference, free-electron and X-ray optics, structured and
chiral fields, to atoms and molecules. Every notebook runs on its own and
ends with checks of its results; seven of them are the showcases of the
research directions, from a preset scenario to a certified answer.

## 3. The field map

| Layer | Subpackages | One-liner |
|---|---|---|
| States & math | `states`, `gaussian_multimode`, `theory` | Gaussian states, symplectics, log-negativity, exact statistics laws |
| Sources | `bsv_source`, `photonic_time_crystal`, `kerr_bsv` | JSA→Schmidt→Bogoliubov BSV; momentum-gap vacuum amplification; deterministic Kerr non-Gaussianity |
| HHG engines | `semiclassical`, `qhhg`, `qshhg_sidebands`, `resonant_hhg_entangler`, `chiral_qhhg`, `structured_light` | classical baseline; quantum-driver ensembles; seeded sidebands; dressed-state entangled combs; forbidden-geometry activation |
| Certification | `hhg_click_statistics`, `quantum_streaking`, `measure`, `analysis`, `expdesign` | clicks/QNG, streaking moments, homodyne/KRAKEN, tomography, witnesses |
| Metrology | `su11_interferometer` (+ Fisher layer) | Yurke limit = QCRB, loss-tolerant design, QFI/CFI per readout |
| Lab interface | `expdata`, `benchmarks`, `optimize` | CSV/npz loaders, calibrated inference, curated anchors, inverse design |
| Support | `propagation`, `qed`, `dynamics`, `qutip_bridge`, `atto_interferometry`, `xray_qo`, `applications`, `drivers`, `media`, `experiment`, `expdesign`, `viz` | loss channels, conditioning, PINEM, interferometric protocols; the visual layer: cards, setups, mechanism and result views |

The table names the namespaces that this guide's on-ramps use. Every namespace, with its layer, its owners and its
size, is in [`docs/package_map.md`](docs/package_map.md): the engines for atoms and molecules (`tdse3d`, `manybody`),
solids (`solids`), strong-field ionization (`strong_field`), scenarios and questions (`scenario`, `questions`) and the
others are taught by the tutorial chapters that the README lists.

### The dependency tree

The module-level import graph of the namespaces is acyclic, and `tests/test_architecture.py` keeps it so. The
namespaces are grouped into the five conceptual layers of the paper's Fig. 1, and a namespace imports from its own
layer or from lower ones. [`docs/architecture.md`](docs/architecture.md), generated from `ultrafastq.api_stability`
at every release, lists the namespaces of each layer, counts the namespaces and the edges of the graph, and gives
every import that runs from a lower layer to a higher one with its level (module or function body) and its reason;
each is registered in `api_stability.UPWARD_EDGES`, and the test suite rejects unregistered ones. The graph itself,
one line per namespace with the namespaces it imports from ("<-" reads "imports from"), is printed by the library:

```python
from ultrafastq import api_stability

print(api_stability.import_graph_text())      # the layers, every namespace with its imports, and the counts
```

The visual layer sits higher than its line in that listing says. `viz <- qed, states` is its module-level graph only,
and those two edges are type annotations of the restyled plots: its modules import no other namespace when they load,
so that importing it costs nothing. At run time it reads the objects of layers 0 to 3, each adapter importing what it calls
when it draws, and the packages of layer 4 register their views into it when they are imported (`hierarchy`,
`expdata` and `benchmarks` provide three mechanism views and two result views); it never imports `scenario` or
`questions`, which draw through methods of their own (`Scenario.draw()`, `questions.explain`).

Two structural facts worth internalizing: the module-level graph is **acyclic** and nothing in layers 0-2 imports a
sink (`optimize`, `benchmarks`, `expdata`), so extending a sink can never break physics; and the Gaussian engines
share `gaussian_multimode`, the convention-bearing hub, which is why cross-module identities are enforceable at
machine precision. Chapter 0 of the tutorials (`tutorials/00_fundamentals`) climbs this tree bottom-up, from the
conventions to the scenarios and questions; the design notebooks (1.13, 5.12 and 9.13) sit on `optimize` and reach
down into every layer.

## 4. On-ramp A — theory projects

**A1. Three entangled-light factories, one language.** Compare the resonant
dressed-state comb, QSHHG sidebands, and PTC pairs on identical metrics
(the three factories have a tutorial each: 2.11, resonant media and massively entangled harmonics; 2.12, sideband entanglement; 1.10, photonic time crystals. The design workflows on `ultrafastq.optimize` are 1.13, the inverse design of a BSV source; 5.12, how long squeezing survives a medium; and 9.13, designing with selection rules):

```python
import numpy as np
from ultrafastq.resonant_hhg_entangler import entangled_harmonic_state
from ultrafastq.qshhg_sidebands import sideband_modes
from ultrafastq.photonic_time_crystal import ptc_output_state

res = entangled_harmonic_state([11, 13, 15, 17, 19], rabi_peak=0.5)["state"]
qs = sideband_modes(0.45, orders=[11, 13, 15], kinds=["lower"] * 3)["state"]
ptc = ptc_output_state(np.array([1.2, 0.7, 0.3]))
for name, st in (("resonant", res), ("qshhg", qs), ("ptc", ptc)):
    print(name, "E_N(half) =",
          round(st.log_negativity(list(range(st.n_modes // 2))), 3),
          " purity =", round(st.purity, 6))
```

**A2. Where genuine Cauchy–Schwarz violation lives.** The rank-one comb sits
*at* the boundary; the Mollow-pair structure crosses it strictly:

```python
from ultrafastq.gaussian_multimode import cross_g2
from ultrafastq.resonant_hhg_entangler import mollow_pair_state

mol = mollow_pair_state([11, 13, 15, 17, 19], rabi_peak=0.5, detuning=0.0)
c = cross_g2(mol["state"], mol["upper_modes"][0], mol["lower_modes"][1])
print("cross-comb CS ratio:", round(c["cs_ratio"], 2),
      "violated:", c["cs_violated"])   # ~6.7, True
```

**A3. Entanglement survival under propagation.** Chain any engine through
loss and track witnesses (`ultrafastq.propagation`,
`hhg_click_statistics.duan_simon_criterion`) versus medium parameters.

## 5. On-ramp B — experiment design

**B1. SU(1,1) instrument design at *your* detection efficiency.** The
Manceau question, answered in Fisher language (note: under loss the optimal
working point shifts off the dark fringe, and single-arm homodyne is
dark-fringe-blind — both library results):

```python
from ultrafastq.su11_interferometer import (quantum_fisher_information,
                                            fisher_summary)

for k in (1.0, 2.0, 3.0):
    q = quantum_fisher_information(0.7, unbalance=k, eta_detection=0.2,
                                   stage="at_detector", scan_phi=True)
    print(f"k={k}: QFI={q['qfi']:.2f} at phi_opt={q['phi_opt']:.2f}")
print(fisher_summary(0.7)["readout_efficiency"])   # direct & PNR saturate
```

**B2. Beamtime budgets for streaking certification.** A deterministic,
defensible number for a proposal:

```python
import numpy as np
from ultrafastq.expdata import required_electrons

tau = np.linspace(0, 6 * 2 * np.pi / 0.057, 300)
req = required_electrons(r_true=0.2, delays=tau, confidence=0.95, power=0.9)
print(req["electrons_per_delay"], "electrons/delay,",
      f"{req['total_electrons']:.1e} total")
```

**B3. Inverse source design.** Target a figure of merit, get parameters —
with trade-off curves and robustness:

```python
from ultrafastq.optimize import optimize_design, sensitivity_scan

res = optimize_design("bsv_mode_target", fixed={"target_m": 2.0}, seed=0)
print(res["best_params"], "->", round(res["best_value"], 4))
sens = sensitivity_scan("entangler_logneg", {"detuning": 0.0},
                        fixed={"rabi_peak": 0.4, "flat_fraction": 0.5})
print("curvature at resonance:",
      round(sens["scans"]["detuning"]["curvature"], 2))
```

## 6. On-ramp C — data analysis (the lab-facing path)

**C1. Delay-resolved photoelectron spectra → certified squeezing.** A CSV of
raw electrons (`delay,p`, one row per electron) or per-delay summaries
(`delay,mean,var,n`) is enough:

```python
import numpy as np
from ultrafastq.expdata import (sample_streaking_counts,
                                fit_moments_with_uncertainty,
                                certify_squeezing_with_confidence)
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState

# stand-in for load_streaking_csv("run.csv"): a simulated 300-electron run
tau = np.linspace(0, 6 * 2 * np.pi / 0.057, 300)
truth = GaussianState.squeezed_vacuum(0.5, phi=0.786).displaced(2.0)
data = sample_streaking_counts(streaking_trace(truth, tau), 300,
                               rng=np.random.default_rng(1))

fit = fit_moments_with_uncertainty(data)
print(f"r = {fit['r']:.3f} +- {fit['se_r']:.3f}")
cert = certify_squeezing_with_confidence(data, confidence=0.95)
print("certified:", cert["certified"],
      f"dB = {cert['db_below_shot_noise']:.2f}"
      f" [lower bound {cert['db_lower_bound']:.2f}]")
```

The error bars are *calibrated*: the test suite enforces ~68% one-sigma
coverage and a ~5% false-certification rate under the coherent null. Two
choices of the estimator hold them there: the variance fit is weighted by
the model's variance, not by the per-delay estimates, which are correlated
with the noise, and the 2ω amplitude is corrected for its Rayleigh bias.

**C2. Click records → confidence-graded non-classicality.**
`expdata.load_click_records_csv` + `click_witness_with_uncertainty` gives
Q_B with a multinomial-bootstrap CI; certification requires the *upper*
bound below zero. Interorder heralding and QNG depth
(`hhg_click_statistics`) extend this to quantum non-Gaussianity budgets.

**C3. Source audits.** Measured g²(0) → mode number via
`bsv_source.g2_and_modenumber` **with the correct convention** (see §7);
single-shot duration ensembles against the Kern anchors as a mode-number
diagnostic; f-2f records → `kerr_bsv.retrieve_kerr_constant`; homodyne
samples → `analysis.mlqst_homodyne` with bootstrap g².

## 7. Conventions and traps

Each of these is guarded by a regression test.

* **Vacuum variance is 1/2** everywhere (`Var(x) = Var(p) = 1/2`), xpxp
  ordering. Husimi *samples* live in α units (vacuum: 1/2 per axis).
* **The g² factor-of-two trap.** Degenerate single-beam BSV:
  `g² = 1 + 2/M + 1/n̄` (single mode → 3, `M = 2/(g²−1)` bright). Twin-beam
  single arm: `g² = 1 + 1/M` *exactly* (single mode → 2, `M = 1/(g²−1)`).
  Same occupations, different beam structure, factor of two in M —
  `g2_and_modenumber(..., convention=...)` forces the choice.
* **Two Schmidt conventions.** `bsv_source.schmidt_spectrum` is the JSA
  *amplitude* convention (λ = s²/Σs²); `expdesign.schmidt_mode_decomposition`
  is the *intensity-covariance* convention. They answer different questions.
* **Preprint flags matter.** Records and docstrings mark preprint-derived
  anchors ("promote once peer-reviewed"); check
  `get_benchmark(key).reference` before quoting a number.
* **Boundary vs violation.** Rank-one pair combs sit exactly *at* the
  Cauchy–Schwarz boundary; only multi-pathway (rank ≥ 2) structure violates
  it strictly. Don't over-claim from `cs_violated` at ratio 1.0.

## 8. Validity edges (honest gaps)

* The streaking retrieval assumes the Gaussian momentum model (no CEP/delay
  jitter or non-Gaussian dressing noise yet).
* PNR Fisher information covers the lossless chain only.
* `bsv_source` uses the fixed-shape Schmidt approximation: mode-*number*
  narrowing is exact, per-mode spectral broadening at extreme gain is not
  (PRR 2, 013371 model scoped, not built).
* Forbidden-geometry yields in `chiral_qhhg` are scalings and contrasts;
  Δε is a semiclassical input, not derived.
* Wigner negativity of lossy BSV is (correctly) *not* claimed — the honest
  observables are the Husimi S-shape and cumulant witnesses, with negativity
  carried by the pure mixture components.
* The multi-frequency PTC modulation → cluster-graph recipe is left as the
  general CZ-network construction.

## 9. Suggested first month

Week 1: tutorial chapters 0 and 1 (the fundamentals, bright squeezed vacuum)
+ run the validation suite. Week 2: chapter 7 (detection, inference and
evidence, the certification stack) + reproduce one benchmark record end to
end. Week 3: pick an on-ramp above and swap the
simulated inputs for your own data or parameters. Week 4: use `optimize` to
turn your question into a design, and `expdata.required_electrons` to cost
it. If you extend the library, follow the house rule: **no feature without
an analytic-limit or published-benchmark test.**
