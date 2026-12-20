# Long runs

Some results of the library rest on computations too long for a workstation: 3D TDSE ensembles of hydrogen, argon and
xenon, many-electron dynamics, and independent codes at production settings. They ran on a computing cluster (Princeton
Della, SLURM, Apptainer containers built from `apptainer/`) as sets of runs. Each set has a folder
`docs/long_runs/<date>_<set>/`, named by the date its outputs came back and by what it computed:

* `specification.md`: the tasks, their parameters and the checks stated before the runs, as issued;
* `extract.py`: reads the returned archive (or fetches its deposit) into compact extracts;
* `analysis.py`: computes the measures and the checks from the extracts, and writes `data/derived.json` and its packaged
  copy `ultrafastq/benchmarks/data/long_runs/<date>_<set>.json`;
* `data/`: the returned summaries and extracts, under the names they came back with (`data/raw/` holds the raw
  outputs that the analysis reads).

Some sets also hold local controls (`local.py`, run on a workstation) and the job bundle that ran (`bundle/`).

The returned files are kept as they came back, except for what identifies the computing account, which is no part of a
result: its directories read `/scratch/user` and `/home/user`, the account the scheduler charged reads `ACCOUNT`, a
login host reads `the login node`, and the compute nodes read `node-1`, `node-2`, ... in the order in which a file
names them (a node keeps its number within a file; the numbers of two files are unrelated). `tools/scrub_identifiers.py`
makes these replacements and, run without `--apply`, checks that none is left; `tests/test_identifiers.py` runs the
check on every text file of the checkout. The digests recorded for the returned files
(`benchmarks/data/external/references.json`, the sources named in the derived files) are those of the files as stored
here.
`docs/long_runs/qprop/` is the adapter that drives Qprop 3.2 with the library's pulses.

## What the sets computed

| Returned | Set | What it computed | Code |
|---|---|---|---|
| | `qprop/`, `docs/data/tdse3d/` | the 3D TDSE of hydrogen with Qprop: convergence, spectra and the 3D clamp at four intensities, the ATI spectrum | Qprop |
| 2026-09-26 | `hydrogen_ensembles_3d` | long pulses (100 to 1000 cycles) of the clamp scan, the 3D TDSE ensemble at 24 nodes, the 1D node study | Qprop and ultrafastq |
| 2026-09-26 | `trajectory_level` | the trajectory-level clamp scans, the 3D node convergence (16 to 48 nodes), the 1000-cycle point with exact rates | ultrafastq |
| 2026-09-27 | `experiment_facing_clamp` | the experiment-facing clamp at the trajectory level with the source's Schmidt modes, CEP ensembles at 1600 nm | ultrafastq |
| 2026-10-03 | `qprop_noble_gases` | Qprop 3.2 ensembles of 3D hydrogen and the Tong-Lin argon atom in 3D | Qprop 3.2 through ultrafastq 2.4.44 |
| 2026-10-04 | `normal_order_corrections` | the normal-order correction to the BSV clamp at production statistics | ultrafastq |
| 2026-10-09 | `native_tdse3d` | the native 3D TDSE of hydrogen, argon and xenon, calibrated rates, unbiased clamp factors, the windowed kernel, the propagated driver and the (r, z, t) level | ultrafastq 2.8.2 |
| 2026-10-10 | `bunching_photoelectrons` | the photon statistics of argon's harmonics in 3D, argon's 3D photoelectrons, ZnO's zone average, tilted and two-colour H2+ | ultrafastq 2.12.9 |
| 2026-10-14 | `qrs_scid_gpu` | the quantitative rescattering theory against 3D harmonics, argon's plateau with the Coulomb tail, SCID-TDSE, the engine harness on a GPU | ultrafastq 2.20.0 |
| 2026-10-15 | `headroom_replicas` | the 3D runs with the output sampled by the headroom, replicas of the 3D ensembles, argon at 1600 nm, the reproduction on the cluster | ultrafastq 2.15.1 |
| 2026-10-15 | `bunching_400_samples` | argon's harmonic statistics in 3D at 400 output samples per cycle, the plateau to 0.8 I_sat, tilted H2+ in full pulses, even harmonics | ultrafastq 2.16.0 |
| 2026-10-22 | `converged_plateau` | argon's plateau on converged grids, xenon's second replica, the 1D clamp factor, 784 driver photons, eight hydrogen replicas | ultrafastq 2.22.0 |
| 2026-10-22 | `tdcis_uppe_orbits` | TDCIS and RMT, the 3D kernel, the UPPE against Luna.jl, Coulomb orbits, the attoclock, 3D response tables, hBN excitons, tilted H2+ | ultrafastq 2.22.0 |
| 2026-10-31 | `xenon_rmt_absorbers` | xenon's strong-field TDCIS against RMT, the absorbers and the surface, xenon's replicas 3 and 4, the strong nodes, the exact (r, z, t) reading | ultrafastq 2.24.0 |
| 2026-11-03 | `independent_codes` | tRecX, Octopus and SALMON, the photon-momentum share, TD-CASSCF, the emulators, the matrix-product source, Maxwell-Bloch gain, silane's excited states | ultrafastq 2.25.0 |
| 2026-11-29 | `convergence_partners` | the convergence partners of the 3D TDSE, the many-electron methods and the expansion routes, independent codes at tighter settings, level 2 of the reproduction on the cluster | ultrafastq 3.1.3 |
| 2026-12-13 | `ladder_and_tddft_ground_states` | the TD-CASSCF ladder of helium to CAS(2,9) with the step on the resolved modes, the ground states of neon and argon with Octopus and SALMON at four grid spacings | ultrafastq 3.2.0 |

## How the suite reads them

`ultrafastq.benchmarks.long_runs` reads the packaged analyses and registers 31 topic records, from
`tdse3d_saturation` and `tdse3d_against_qprop` to `maxwell_bloch_gain` and `silane_vibronic_coherence`. A topic
collects the checks of every set that measured it (`TOPIC_SETS`); a check measured in two sets keeps both, told apart
by what differs between them (the sampling, the grid, the replicas). The record's dataset names the sets, their dates
and the code that ran them, and every check's parameter source names its set:

```python
from ultrafastq.benchmarks.long_runs import SETS, TOPIC_SETS, set_checks

SETS["native_tdse3d"]                    # (date, code that ran it, what it computed)
TOPIC_SETS["tdse3d_against_qprop"]       # the sets whose checks the topic holds
set_checks("native_tdse3d")              # every check computed from one set's packaged analysis
```

## Reproducing

`ultrafastq reproduce paper --level 2` reruns the extractions and the analyses (the rules `<set>_analysis` and the
local controls); `--level 3` lists the runs themselves (the rules `<set>_runs`, with the cluster's specification and
cost). The returned archives are staged as deposits named `long-runs-<date>-<set>` (`python -m ultrafastq.data list`),
which `python -m ultrafastq.data fetch <name>` downloads and verifies against their SHA-256 digests; an `extract.py`
run without arguments fetches its set's deposit.

## Requested runs

No check of the suite waits for a run. The two comparisons that failed in 3.2.0, each of two runs of which one was not
sound, were repeated by the ladder and ground-state runs
(`docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/specification.md`), and two runs follow from what those
found (`docs/long_runs/requested/specification.md`, `docs/capabilities.md`):

* **F2-17, the next rung of the TD-CASSCF ladder.** With the step that keeps the eigenmodes it resolves
  (`ultrafastq.manybody.tdcasscf`, **Stability**) the runs of CAS(2,5) and CAS(2,9) are accepted and converged in the
  time step, and their harmonics H3-H13 differ by 2.0 dB rms (1 dB stated): by 4.7 dB at H9, the weakest line, and by
  0.66 dB over the other five. CAS(2,14) says whether the ladder has converged.
* **F5-3, SALMON with the Coulomb tail of the pseudopotential.** SALMON 2.2.2 takes the local potential of a psp8
  pseudopotential as zero beyond the file's table when the system is isolated; its outer levels of neon and argon then
  lie 1.0e-2 and 4.3e-2 hartree above Octopus's, which lie at the pseudopotentials' own. The runner now writes a table
  that carries the Coulomb tail to the corner of the box (`ultrafastq.benchmarks.independent.runners.extend_psp8`);
  SALMON's ground states with it, and then the two codes' kicks, are to be run.

## Runs that would extend the results

Limits of validity of the kind *a value without a convergence certificate* (`docs/capabilities.md`) would each be
decided by one more partner, at settings beyond those of the convergence-partner runs
(`docs/long_runs/2026-11-29_convergence_partners/specification.md`); the specification of the requested runs lists them
with their families (F1-7, F2-12 to F2-16, F4-2):

* SiH4's degenerate modes at bond dimension 96 (the coherence moves by 0.024 between 48 and 64; 0.02 stated);
* SiH4's Rydberg state C with doubly augmented basis sets (the vertical B-C beat moves by 0.15 and 0.17 fs along
  aug-cc-pVDZ, aug-cc-pVTZ and aug-cc-pVQZ);
* krypton's ionic coherence at l_max 22 (0.015 between 14 and 18; 0.01 stated);
* argon's Bell test at l_max 16 (the ionized fraction moves by 13 % between 12 and 14; the CHSH value is converged);
* xenon's TDCIS at an energy cutoff of 35 hartree (its length-form bins over 30-150 eV move by 1.4 dB between 25 and
  30 hartree; 1 dB stated);
* the exact single-mode model in a box of 960 a.u. (its amplitudes move by up to 10 % between 240 and 480 a.u.);
* hydrogen's photoelectron spectrum at 1.4 and 2.8 I_sat with larger angular cutoffs at the recording surface of
  90 a.u. and with surfaces beyond it, on a momentum grid to 40 Up (the finite-element solver reports the population
  of its highest partial waves, `partial_wave_tail`, from 3.2.0 on).

Two further sets of inputs would extend results whose stated range they widen:

* **Su-Schrieffer-Heeger chains beyond 150 cells.** The harmonic contrast between the topological and trivial open
  chains falls from 3.3 decades at 10 cells to 0.8 at 40, changes sign near 80 cells and is -0.31 and -0.37 decades at
  100 and 150 cells; a ring with the same spacing gives zero contrast, so the residual is carried by the ends.
  `docs/data/ssh_scan.py` (resumable; a time budget in seconds, then job labels `open:<cells>:<top|triv>:0.5`) appends
  each chain to `docs/data/ssh_scan.json`; chains of 200, 300 and 400 cells take about 40 min, 1.7 h and 3.2 h per pair
  on one core, below 1 GB of memory, and are independent.
* **Published datasets for further quantitative reproductions.** The records `rasputnyi2024`, `heimerl2024`,
  `theidel2024`/`theidel2025`, `lemieux2025`, `nandi2024` and `tse2019` compare with published values; their Source
  Data (CSV with columns `x, y, sigma` and a README stating units and the figure panel, in `docs/data/<record>/`)
  would make each a reproduction with residuals in `benchmarks.reproduction_table`.
