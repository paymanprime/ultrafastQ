# Changelog

All notable changes to ultrafastQ are documented here. The project follows
semantic versioning; entries reference the analytic anchors or benchmark
records that changed.

## [Unreleased]

- **Archive:** release 3.3.2 is archived on Zenodo as doi:10.5281/zenodo.25430085, and the concept DOI
  doi:10.5281/zenodo.25430084 cites every release. `CITATION.cff` records both, and the README and `docs/citing.md`
  give them. Nothing that computes changes.
- **Guides:** the two guides of the release, the user guide and reference tables and the methods, validation and
  results by area, are in `Use Guides/` as PDFs; the first is also `docs/COMPANION.md`. Release 3.3.2 computes every
  number, table and figure of them; nothing that computes changes.
- **Citation:** `CITATION.cff`, the README and `docs/citing.md` cite the software release.

## [3.3.2] — 2026-12-19

The installation instructions and the package's description are written for a public package. Nothing that computes
changes, and no result.

- **Installation:** the README and `docs/getting_started.md` install the package from the package index
  (`pip install ultrafastq`, an extra as `pip install "ultrafastq[viz]"`) and name the repository for what the package
  does not hold: the tutorials, the tests and the stored long runs. They described a private repository
  and a clone as the only installation; `docs/citing.md` now states the Zenodo archive of a release without a
  condition.
- **Description on a package index:** a package index shows the README away from the repository, where its figure and
  its 50 relative links lead nowhere. `README.pypi.md`, which `pyproject.toml` now names as the package's readme, is
  the README with every relative target made an address in the repository at the tag of the version (a file by
  `/blob/`, an image by `/raw/`); `tools/gen_pypi_readme.py` writes it and `tests/test_pypi_readme.py` keeps it
  current. `ultrafastq release dist-check` refuses a wheel whose description has a relative link.
- **Release procedure:** `RELEASE.md` writes the description after the bump, says that a version's files on PyPI are
  final, and gives the upload by hand for a repository where the release workflow does not run.

## [3.3.1] — 2026-12-18

The files that the computing cluster returned no longer name the account that ran them. No result is touched: the
directories, the account and the host names stood in paths, command lines and logs.

- **Identifiers of the computing account:** in 44 text files (the returned summaries, extracts, reports and logs of
  the long runs under `docs/long_runs`, two files of `docs/data` and two packaged long-run files) the directories of the
  account read `/scratch/user` and `/home/user`, the account the scheduler charged reads `ACCOUNT`, the login host
  reads `the login node`, and the compute nodes read `node-1`, `node-2`, ... in the order in which a file names them
  (patterns of nodes read `node-*`): 867 directories, 39 mentions of the account, 2 login hosts and 181 node names,
  lists and patterns. No binary file and no archive of the repository held one. The cluster's name stays: it is
  where the runs ran.
- **The tool and the check:** `tools/scrub_identifiers.py` makes these replacements by the shape of a directory or of
  a scheduler option, by the prefix of the cluster's host names and by names given on the command line; without
  `--apply` it is the check. `tests/test_identifiers.py` tests its rules and runs the check on every text file of the
  checkout, together with the rule that the only e-mail addresses are those of the authors. The release procedure
  runs the tool on returned files before they are committed and on a deposit's files before they are uploaded
  (`RELEASE.md`, steps 10 and 11); `docs/long_runs.md` states what the returned files leave out.
- **Digests and derived files:** the digests recorded for the returned files are those of the files as stored: six
  entries of `benchmarks/data/external/references.json`, the source digest of the calibration map
  `ar_1600nm_13c_ppt_p_3d`, and the sources named in the derived files of the headroom-and-replica and
  converged-plateau runs, which their analyses wrote again together with that of the xenon, RMT and absorber runs
  (its four node entries). The 24 records of the validation suite that read these files were computed again: every one
  of the 1,378 stored check results and of the 68 limits of validity is the same as in 3.3.0. The staged deposits of
  `ultrafastq/data/deposits.json` are listed as the cluster returned them; their files pass through the tool before
  the upload, and the manifest says so.
- **Other files:** the tables' own notice of the Henke scattering factors (`propagation/data/henke/read.me`) points to
  the tables' page where it gave a contact address, and the stored record `docs/data/determinism_repeat.json` names its
  reference file under `/home/user`.
- **A figure that followed the processor:** the view `mode_shapes` rotated each drawn Schmidt mode by the phase of its
  largest sample. An odd mode has two lobes of equal height, so round-off chose between them, and on another processor
  the odd modes were drawn mirrored (1.5 % of the pixels of the baseline; the comparison of every baseline that the
  release procedure runs showed it). The phase is now that of the first of the largest samples, with a test; the
  baseline is redrawn, and the tutorials 0.4 and 1.2, which draw the view, are built again.

## [3.3.0] — 2026-12-17

The two long runs that the failed checks of 3.2.0 awaited have returned. No check of the validation suite fails: the
comparisons of the repeated runs are four checks that pass and two limits of validity, each stated with its value and
its cause.

- **Ladder and ground-state runs:** `docs/long_runs/2026-12-13_ladder_and_tddft_ground_states` holds the
  specification, the returned values, a radial control and their analysis (20 tasks, 525 core-hours on Princeton Della
  with ultrafastq 3.2.0); `benchmarks.long_runs.ladder_and_tddft_ground_states` computes six comparisons from them for
  the records `tdcasscf_ladder` and `tddft_lines`.
- **The TD-CASSCF ladder:** with the step that keeps the eigenmodes it resolves, helium's CAS(2,5) and CAS(2,9) run
  through the 400-nm pulse at dt = 0.05 and 0.025 a.u. and are accepted (the largest orthonormality defect of a step
  4.8e-4; 1e-3 stops a run), and each is converged in the step (9.9e-6 and 2.7e-4 in the dipole; 1e-3 stated): two
  checks that pass. Their harmonics H3-H13 differ by 2.0 dB rms (1 dB stated), by 4.7 dB at H9, the weakest line, and
  by 0.66 dB over the other five: the ladder is not converged at CAS(2,9), a limit of validity of the kind *a value
  without a convergence certificate* (`tdcasscf_ladder/cas_2_5_against_cas_2_9_within_1db`).
- **Octopus against SALMON:** the two codes' outer p levels of neon and argon differ by 1.0e-2 and 4.3e-2 hartree at
  every grid spacing from 0.3 to 0.15 bohr (5e-3 stated), so by the rule stated before the runs their kicks were not
  run: a limit of validity of the kind *agreement*
  (`tddft_lines/octopus_and_salmon_p_levels_within_5_millihartree`). The cause is in SALMON 2.2.2, which takes the
  local potential of a psp8 pseudopotential as zero beyond the file's table (3.99 bohr in the PseudoDojo files) when
  the system is isolated. Two checks, stated after the runs, hold this: Octopus's levels lie within 2.4e-4 hartree of
  the all-electron levels the pseudopotentials were fitted to, and a radial solution of the two pseudo-atoms
  (`local.py` of the set) gives Octopus's levels with the Coulomb tail and SALMON's with the potential cut at the
  table's end. SALMON's runs at 0.15 bohr gave no result (its restart writer stops for an odd number of grid points),
  and its argon has a split p shell that the cut does not explain.
- **TDDFT runners:** `runners.prepare` gives SALMON a copy of the psp8 file whose table carries the local potential's
  Coulomb tail to the corner of the box (`runners.extend_psp8`, `runners.read_psp8`; `coulomb_tail=False` keeps the
  file), `runners.salmon_box` gives an even number of grid points per edge, the ground state may take 1,000
  iterations, and `runners.acceptance` reads whether the self-consistency converged
  (`tddft_outputs.scf_convergence`). No SALMON run with the continued table has been made: it is the requested run
  F5-3. Each change has a test.
- **Requested runs** (`docs/long_runs/requested/specification.md`): no check waits for a run. F2-17, the next rung of
  the ladder (CAS(2,14)), and F5-3, SALMON with the Coulomb tail and then the two codes' kicks, would decide the two
  new limits.
- **Tables:** `benchmarks.failure_classes.FAILURE_CLASSES` and `validation.RECORD_KNOWN_FAILURES` are empty; the two
  comparisons that failed in 3.2.0 are listed as repeated (`benchmarks.limits.REPEATED`) with the comparisons that take
  their place; three comparison protocols are added (`benchmarks/data/external/protocols.json`).
- **A check that depended on the machine:** `lange2024correlation/closed_shell_condition` scored the connected
  current correlation of the ground state that a sparse eigensolver returns on the open shell L = 4 at U = 0, where six
  ground states are degenerate: 0.064 on one processor and 0.37 on another. The check now scores the manifold itself
  (`HubbardHHG.ground_manifold`: six states among which the current takes the values 0 and ±4 t0 a), which does not
  depend on the machine.
- **Tests and figures on another machine:** the default test run of 3.2.0 failed seven tests on a machine other
  than the one that released it (the same versions of Python and of the numerical packages, another processor and
  another build of the PNG encoder); each is corrected. Two tests compared recomputed records with
  the stored suite bit for bit: they now ask for a record computed twice on the machine to be identical, and for the
  stored suite to be met within the reproduction's tolerances with no verdict changed (the release still compares
  every record bit for bit on its own machine, `pytest -m validators`). Two assertions sat at the round-off of the
  first processor: the equality of the supercell and k-space semiconductor Bloch equations is asserted to 1e-10 of
  the current instead of 1e-12 (1.5e-12 on the second), and hydrogen's levels on the default grid of the orbital view
  to 2e-12 instead of 2e-13 (3.6e-13). The glyph sheets of the visual language are compared pixel for pixel, since
  the bytes of a PNG depend on the compression library. The view `hf_orbitals` printed the digits of two residuals
  that the self-consistent iteration leaves at the round-off level (xenon's energy against Saito's: -6.5e-10 hartree
  on one processor, -2.2e-9 on the other), so its image differed; it now states them by their bounds ("0 within 1e-8
  Ha"), and its two baselines are redrawn. Two records of the visual layer followed the first machine as well. The PNG
  of a figure (`viz.render.figure_png`) now names its deflate strategy, zlib's default (`PNG_STRATEGY`): an encoder
  that is not told takes the filtered strategy for a full-colour image, and on the second machine that stored the
  same pixels in about 1.4 times the bytes (472 against 335 kB for an explanation), so that six figures of the gallery
  exceeded the PNG budgets of the quality report; the sizes of the 3.2.0 report are those of the default strategy
  within 0.3 %, and no figure exceeds a budget now. The recorded first-call time of the view `floquet_tongue` (70 ms)
  lay a factor 3.1 above the 22 ms of the second machine; the record is 40 ms, within the test's factor of 3 of both.
- **Documentation:** the tutorials 0.13, 7.14 and 7.15, the capability page and the long-runs page state the suite of this release; a registered prediction that did not hold is described as a limit of validity (tutorial
  7.15 called it a failing check).
- **Numbers:** the counts of checks and limits of this release are in the README and `docs/capabilities.md`. The
  suite of this release was computed on another processor than that of 3.2.0, with the same packages: 302 of the 1,374
  check values the two suites share differ, 8 of them beyond the reproduction's tolerances (relative 1e-4, absolute
  1e-9), each a residual whose size is set by round-off; no verdict differs.

## [3.2.0] — 2026-12-01

The long runs that the failed checks of 3.1.4 awaited have returned. Each comparison they decide is now a check that
passes or a limit of validity, except two whose run was not sound: those are checks that fail and wait for the run to
be repeated. The release also corrects what the returned runs and a review of the library showed to be faults of the
library itself.

- **Convergence-partner runs:** `docs/long_runs/2026-11-29_convergence_partners` holds the specification, the returned
  values and their analysis (362 tasks, 1,805 core-hours on Princeton Della with ultrafastq 3.1.3);
  `benchmarks.long_runs.convergence_partners` computes 32 comparisons from them. Thirteen meet the criterion stated
  before the runs and are checks: the energy-cutoff partners of xenon's TDCIS (0.41 dB) and its runs below saturation
  at 2.2 um, helium's channels between l_max 20 and 24, the norm and the time step of TD-CASSCF, the chain of modes
  against the star at the Fock cutoff 6, the squeezed driver's time step and its plateau, the envelope cell against
  Luna.jl at relative tolerances of 1e-11 and 1e-12, krypton's coherence in the energy cutoff, the six TDDFT lines, the
  GPU batch and the velocity kernel. Seventeen do not and are limits of validity, each stated with its value.
- **TD-CASSCF, stability (a correction):** the fourth-order exponential step on every eigenmode of the graded grid is
  unstable for an active space with a weakly occupied natural orbital, at any step: the run of CAS(2,9) on the cluster
  lost 6 % of its norm and its orbitals' orthonormality (3.5e-2 per step) without an error. A step now keeps the
  eigenmodes of the one-body Hamiltonian that it resolves (`TDCASSCF(theta_max=3)`, all three schemes;
  `theta_max=None` is the earlier scheme); `propagate` starts from the state's projection on them, stops a run whose
  step leaves orthonormality by more than `max_defect` (1e-3) and names the step that the weakest natural orbital
  allows (`TDCASSCF.step_bound`). With the rule the field-free CAS(2,9) keeps its energy to 6e-6 hartree over 40 a.u.
  at the step that failed. The cutoff converges with the step and costs accuracy at a given one where the earlier
  scheme was stable (CAS(2,5) in a two-cycle 400-nm pulse: 2e-5 instead of 5e-6 in the dipole at dt = 0.05).
  `tdhf_pair` takes the same rule. The module docstring has the measurements (**Stability**).
- **TD-CASSCF, ground state (a correction):** with a nearly empty active orbital the iteration diverged and returned
  numbers that were not finite. It is now repeated with a quarter of its step (`retries`), and a state that does not
  converge raises a `ValueError` instead of being returned; `info` reports `converged`, `attempts` and the step used.
- **Two checks wait for a run** (`benchmarks.failure_classes`, `docs/long_runs/requested/specification.md`): the
  TD-CASSCF ladder to CAS(2,9), whose returned run is the unstable one above, and Octopus against SALMON, whose SALMON
  runs fail the acceptance of a run. `benchmarks.independent.runners.acceptance` reads what each code writes about its
  run (the ground state's outer p shell degenerate; after a kick the energy conserved within 1 % of what the kick
  gave), and `compare_kicks` compares two codes' kicks only when both pass and their p levels agree. On the cluster
  neon's p level in SALMON lies 1.0e-2 hartree above Octopus's and its energy drifts by 12 % of the kick's; argon's p
  shell is split by 6e-3 hartree and its energy drifts by 17 times the kick's.
- **The squeezed driver of de la Pena et al. (a correction of the record):** the reference's results are reproduced
  with its squeezing read as in its Eq. (9), the variance of the phase quadrature (the engine's squeezing with the
  opposite sign): at its settings the plateau falls to 0.042 of the coherent state's at s = 5 with the fundamental
  unchanged, and rises 1.9-fold at s = 0.2. The record `delapena2025qed` and the comparison at the reference's
  settings state the reading, that it was chosen after the comparison, and what the reading of the reference's text
  gives (1.93: not reproduced).
- **Limits of validity:** a sixth kind, `agreement`, holds independent codes that differ by more than the stated
  agreement: the native 3D TDSE against Qprop at 1600 nm (1.11 dB; 1 dB stated; each code converged in its own grid
  within 0.16 dB) and RMT against TDCIS for xenon (5.3 dB after the mean; 3 dB). SiH4's vertical B-C beat (1.31, 1.46,
  1.63 fs along the singly augmented basis sets) is a value without a convergence certificate: the Rydberg state C
  falls by 0.2-0.3 eV from basis to basis. Hydrogen's node at 2.5e15 W/cm^2 has no end to certify (the measure reads the
  edge of the grid's energy range). The comparisons at the earlier settings are listed as repeated
  (`benchmarks.limits.REPEATED`) with the comparison that takes their place.
- **TDDFT runners:** the Octopus inputs name the pseudopotential set `pseudodojo_lda` (the default set of Octopus 15
  holds neither neon nor argon); the SALMON runner links `restart` to `data_for_restart` before the TDDFT stage
  (`runners.salmon_restart_directory`) and divides the case's step so that SALMON's fourth-order propagator runs at
  no more than half its stability bound on the grid (`runners.salmon_time_step`: the returned runs, at 0.025 a.u. and
  0.3 bohr, were at 0.96 of the bound and gained energy); `tddft_outputs.read_octopus_table` reads the units row of Octopus 15, which
  leaves one unit unbracketed; `tddft_outputs` reads both codes' eigenvalues and SALMON's energy. Each has a test.
- **Diagnostics:** the finite-element 3D solver reports the population of its highest partial waves and their share at
  the recording surface (`partial_wave_tail`), the convergence diagnostic of the angular cutoff.
- **TDCIS response from the eigendecomposition (a correction):** `TDCIS.polarizability` and
  `partial_cross_sections` with `method="eig"` on a non-Hermitian H (an absorber or complex scaling) normalized the
  eigenvectors by v^T v = 1, which assumes that eigenvectors of one degenerate eigenvalue are c-orthogonal; `eig` does
  not return them so. They, and `MolecularChannels.polarizability` with an absorber (the channels m and -m are
  degenerate), now use V^-1 d (`tdcis._spectral_weights`) and equal the LU solves to round-off: for a
  matrix with exact degeneracies the earlier formula was off by 5 %, for argon's spin-orbit TDCIS by 1e-4 and by a
  different amount with another number of threads. The stored cross-sections that used it are recomputed.
- **Characters of degenerate states (a correction):** `manybody.nuclear_motion.pyscf_mode_scan` named a state by its
  single largest orbital pair, which in a tetrahedral molecule depends on how the degenerate orbitals and the
  components of a T2 state are rotated (it changed between machines). The character is now the pair of degenerate
  orbital shells of largest weight (`excitation_character`, `orbital_shells`), the same for the three components.
- **Smaller corrections:** `expdata.cr_confidence.fidelity` takes the roots of the two states through their
  eigenvalues and sums singular values (a pure state no longer goes through the square root of a singular matrix); the
  search for the decaying saddles of the quantum-orbit model no longer emits floating-point warnings for candidates it
  discards.
- **Reproduction:** level 2 on the cluster with 3.1.3 reproduced 74 of 104 rules. The 26 that differed (and the stored
  suite) were run again on the release machine: 13 give the cluster's values there, so their stored outputs were older
  than the code that writes them, and this release stores the regenerated outputs (the clamp ensembles and their
  universality, the ensemble levels, the node scan, the observability tables, the Fock convergence with the spacing
  0.0125, the quantum orbits, the SFA electron clamp, among others); 4 depended on the machine through the two faults
  above; 4 differ in texts and package versions; in 5 the round-off of the machine moves quantities that amplify it or
  ends at thresholds (`docs/long_runs/2026-11-29_convergence_partners/data/level2_release_machine.json`, analysis
  `f6_1`). The manifest ignores the version of PySCF that a rule records, the timings of the kernels' rule, the JAX
  device of the CPU harness and the step errors of the mode chain (which multiply the round-off of the photon
  numbers); the mode chain's dense run at the Fock cutoff 4 is kept as a separate run. The analyses of the native 3D
  TDSE and headroom runs write the texts their stored outputs hold; `claim_verdict` names a limit of validity where a
  claim quotes one.
- **Numbers:** the counts of checks and limits of this release are in the README and `docs/capabilities.md`.

## [3.1.4] — 2026-11-20

The validation suite separates its checks from the limits of validity of the models. A check is a comparison inside the
documented domain of what it tests; the checks that fail await a requested long run; the comparisons outside that domain
are reported beside the checks.

- **Limits of validity:** `benchmarks.limits` names the comparisons that the records compute outside the documented
  domain of what they test: an approximate model beyond its documented accuracy, a model against a measurement or a
  published result that it does not reproduce, a registered prediction that did not hold, a hypothesis that the data
  reject, and a value without a convergence certificate. A comparison at settings that a check repeats at converged
  settings, and a comparison with an independent code that needs data its authors hold, are computed by their records
  and are no part of the suite.
- **Failed checks:** every failed check of the suite awaits a requested long run.
  `docs/long_runs/requested/specification.md` specifies the twenty families of runs, each with the criterion stated
  before the runs and the checks it decides.
- **Authors' decisions:** a mean's standard error certifies an ensemble level, the norm tolerance of a long propagation
  follows its number of steps, and a response table is validated on the nodes that meet its depletion criterion. The
  reading stated before the runs stays an option of `benchmarks.decisions`.
- **Checks:** `solids/breakdown_precedes_the_band_ceiling` tests that the interband end stays below the maximum-gap
  order up to the critical-density field and reports the margin; `lyu2026/bloch_nonlinearity_saturates_in_the_plateau`
  tests that the nonlinearity lies below the order in the plateau at every strength and reports the low-order ratios.
- **Numbers:** the suite holds 1,391 checks, of which 1,360 pass and 31 await requested runs, and 48 limits of
  validity.

## [3.1.3] — 2026-11-20

The certified answers are computed with this release and store the value at the finest setting of their schedules.

- **Bright squeezed vacuum and the Gaussian core:** `photonic_time_crystal.vacuum_amplification` returns the photon
  spectrum of a detuned parametric amplifier inside, at and outside the gap, and `lasing_threshold` the root of the net
  growth rate; `bsv_source.aperture_mode_number` models a phase-matched source and does not depend on the frequency
  window; `gaussian_multimode.bloch_messiah` reconstructs passive and partly idle transformations and verifies its
  factors; `bsv_source.stokes_moments` returns Var S₂ = Var S₃ = S₀[1 + η(2n/M + 1)] for twin beams; every
  `wigner(x, p)` takes `indexing`, with the defaults stated in `docs/conventions.rst`; `units` refuses negative and
  conflicting inputs; the record `kern2026` uses the real amplitudes of single-beam BSV.
- **Quantum HHG and the non-Gaussian core:** `antibunching_witness` thins the factorial moments; `click_histogram`
  uses the occupancy recurrence for any number of detectors; the Fock polynomials of `PolyGaussianState` are limited to
  n ≤ 16 and the photon-number laws use the characteristic function; `negativity_volume` names its definition and
  converges its window; the phase-QFI functions hold the whole photon-number law, and `cat_phase_qfi` returns the
  advantage of the colinear cat over the coherent state; `hhg_spectrum_fluctuation` is complete to first order in the
  covariance and reports an estimate of the neglected order; `first_order_coherence` computes |g⁽¹⁾(τ)| from the
  two-time dipole correlation; the resonant comb takes its gain profile as `gain_center` and `gain_width`.
- **Strong-field quantum optics:** `semiclassical.orbit_amplitude` takes the principal roots of the eigenvalues of
  iS″, continuous in the harmonic order up to the cutoff; `strong_field.ppt_rate` has `channel_sum` (`"closing"`, the
  default, is the sum taken from the next integer threshold; `"ppt"` the published sum with the fractional offset);
  `RateTable` continues as a power law outside its grid; the electron-clamp orbit model applies the squared Airy tail
  to its probability weights; `NanotipMedium.spectrum` counts the emission of a shot once; `classical_cutoffs` has
  `interpolate`.
- **Attosecond quantum optics and the questions:** `train_statistics` weights by the train's energy;
  `quantum_rabbitt_sidebands` returns the two-path visibility with the harmonics' intensities;
  `certification_limits` takes the squeezing angle; `streaking_trace` with a wavepacket is the mixture over the
  release times, and the sampler draws from it; `capability.plan` raises `BudgetExceeded`, lists what a request leaves
  unchecked and refuses it with `strict=True`; `router.solve` merges the source's regime parameters. The registry
  holds the jitter as `57b84dc9` (138.6 as) and the range of the RABBITT visibility as `63d2c763`, the electron
  clamp factors as `0ab3efdf` and `37b400f9`, and the share of ZnO as `dfa48480`, each superseding its predecessor.
- **Solids and the engineering of the core:** the zone-averaged carrier density samples the transverse zone
  periodically and is converged in its lines; `theory.sbe_spectrum` takes the intraband current from the group
  velocities of both bands; `media.SBEMedium` samples a two-dimensional crystal on its reciprocal-lattice cell by
  default; `solids.chern_number` is the Cartesian curvature integral for either order of the lattice vectors;
  `theory.noninteger_offsets` uses the driven state in its half-filled sector; `Result.save` and `load_result`, the
  keys of `parallel.cached` and the checkpoints of `distributed_map` keep types and distinguish calls; responses carry
  `convention`.
- **Propagation and open systems:** `propagation.xuv_cross_section` is zero below the first ionization threshold of
  the gas; `quantum_medium.harmonic_nonclassicality_vs_length` counts the plasma phase of the driver once;
  `n_emitter_scaling` returns the g⁽²⁾ of its own mode and states the coherence law with its assumptions;
  `covariance_spatial_propagator` keeps the fourth order for a mismatch that depends on z;
  `open_systems.emission_spectrum(connected=True)` subtracts the product of the mean fields at the two times;
  `GaussianChannel.loss` and `.amplifier` refuse unphysical parameters; `channels.resonant_channel` carries the sign
  of the reflection amplitude; the Dicke cascade propagates every step over its own interval.
- **Structured and chiral fields, the visual layer:** `chiral_qhhg.circular_quantum_lines` takes the opened lines
  from the symmetry engine (6n + 3 on a hexagonal crystal); `structured_light.self_torque` weighs the two vortices by
  their field amplitudes; the labels of `media.BicircularDriver` name one helicity at both frequencies;
  `harmonic_oam_spectrum` is the OAM spectrum of the harmonic field for any set of distinct charges;
  `applications.chiral_sensing` uses the library's dissymmetry factor; `PaperFigure.diagnostics()` reports text and
  legends on data and leaders through labels; Fig. 10 and three figures of Sec. S10 are redrawn.
- **Atoms and molecules, the first hour:** `benchmarks.external.HYDROGEN_STATIC_RATES` holds the widths of hydrogen's
  Stark resonance to five digits with their sources, and a test recomputes them by complex scaling; `tdse3d.TDSE3D`
  refuses a model atom whose valence level its grid does not resolve, and reports velocity-gauge populations in the
  length gauge when the vector potential does not return to zero; `tensornet.mps.krylov_expm` warns when it has not
  converged; `tools/gen_documented_counts.py` writes the counts of `README.md` and `docs/getting_started.md` from the
  generated macros; `GUIDE.md` describes the released library.
- **Detection, inference and the evidence:** the CV-QKD rates (trusted detector noise, direct reconciliation, the
  four-state protocol) agree with explicit covariance-matrix computations; `twin_beam_absorption` returns the
  noise-reduction factor 1 − η; the default anytime-valid test is one-sided; `multiplexed_clicks` uses a stable
  recursion; sixteen checks have computed verdicts in place of fixed ones, four of them recorded failures; a check
  carries the name of the record that computes it; the checks against measured data are counted as predictions, fits
  and summaries.

## [3.1.2] — 2026-11-17

- **Corrections in the library:** the quadratic term of the harmonic spectrum around the mean field
  (`qhhg.fluctuation_operator`) is ¼ α_ij α_kl* (C_ik C_jl + C_il C_jk), the Wick contraction of a Gaussian pair; the
  Fano factor of M-mode bright squeezed vacuum (`qhhg.cutoff_fluctuations`) is 2 + 2n̄/M, its g⁽²⁾ 1 + 2/M + 1/n̄; the
  closed-form depletion-time estimate of the clamp (`casestudies.depletion_time_clamp_estimate`, `theory.laws`) uses the
  rising-edge slope of the sin² envelope, (2π/τ)(F_p/F_d − 1)^{1/2}, and gives I_d/I_sat = 1.16–1.19 at F_p/F_d = 1.2.
  The record `gorlach2020` states which traced numbers its route reproduces (the photon number and the Mandel factor to
  O(1/n̄)) and that the driver–harmonic mutual information stays too small.
- **Reproduction:** `reproduce.check_manifest` checks the reads of the producers that are in the checkout; the steps of
  a removed producer stay in the stored trace until level 1 traces the documents again. The trace is held to the
  final-language test, and the identities of the accuracy targets run in a fresh interpreter.
- **The capability map:** the area of atoms and molecules is drawn in the style of the map's other areas: an atom
  with its shells and a hole on the grid of the 3D TDSE, driven by a pulse, sending out an electron and a harmonic
  burst; a diatomic molecule with its bonding orbital and the waves of its two centres; vibronic surfaces with a
  wavepacket and a tetrahedral molecule; the channels of a many-electron atom; and a spectrum with the two-centre
  minimum.
- **Visual layer:** the view `evidence_graph` sets a long claim (over 90 characters with its value and verdict) in
  lines of 40 characters, so that it does not crowd the groups of checks below it.

## [3.1.1] — 2026-11-17

- **Numbers quoted from figures:** a figure script records what it reads (the stored files, with their SHA-256 at
  reading, and the records of the validation suite whose checks it reads) and the badges its printed caption must
  state, in `figs/<name>.json` beside the values it computes. `benchmarks.bindings` binds each value of
  `figure_values.tex` to its own figure, those files and those records: a file changed since the figure was drawn makes
  the value stale, and a record with an undocumented failure makes it unsupported.
- **Printed captions:** `PaperFigure.badge_words` gives the word for each badge (`caution`, `outside`, `validity`).
- **Electron-state tomography:** the record `oberender2026` states what PINEM spectrograms determine:
  `four_bases_of_two_phases_fix_at_most_4d_parameters` (four couplings of two phases determine 4d of the d² parameters
  of a d-level state) and `distinct_phases_make_the_map_complete_but_ill_conditioned` (2d − 1 couplings of distinct
  phases determine all of them, with a condition number that grows steeply with d).
- **Forbidden harmonics of a bicircular field:** `docs/bicircular_fluctuations.py` computes the ensembles of a
  squeezed-vacuum mode on a bicircular driver and gapped graphene on k grids of 24 and 32 points a side, and the
  classical field on grids of 8 to 32 and at half the time step (reproduction rule `bicircular_fluctuations`, level 2);
  the ensembles ship as `benchmarks/data/engines/bicircular_fluctuations.json`, and the record `prabhu2026` checks them:
  `squeezed_fluctuations_open_the_forbidden_orders` (photon counting lies above the classical floor and above the mean
  field of the same shots at H3 and H6, and settles between the two grids) and
  `the_classical_forbidden_orders_are_a_numerical_floor` (the classical field's forbidden orders fall as the grid is
  refined).

## [3.1.0] — 2026-11-16

The visual layer draws the figures of a paper: a setup laid out for print and the plots of its results, panel by
panel, each figure checked before it is saved.

- **Figures for print:** `viz.paper_figure` (`viz.PaperFigure`, module `viz.figure`) composes a figure one column
  (3.4 in) or the full page (7.0 in) wide from rows of panels, lettered (a), (b), ... with their titles:
  `PaperFigure.setup` draws a setup laid out for print (`viz.print_scene`: its glyphs, the short names of its elements
  and the few values the result depends on, every other value left to the caption), at the spacing that draws its
  glyphs largest with no two texts overlapping unless `spacing` is given; `view` and `result` draw one plot of a
  mechanism or result view without its card (`viz.draw_panel`), `view(..., xlim=, ylim=)` showing part of it; `plot`
  draws the values a figure reads, built with `viz.figure.line`, `points`, `bars`, `band`, `errorbars`, `hline`,
  `vline` and `note`, each series naming its source; `draw` hands a panel's styled axes to a function; `empty` leaves a
  panel blank. The layout is settled in passes, so that every panel is drawn at its printed size with its tick labels,
  colour bar and title inside its share of the row. Every text, the named ticks of an axis included, is set as print
  sets it (`viz.figure.print_text`: `I_sat` and `Γ_SR` with their subscripts, `1.6e-12` as 1.6×10⁻¹², the minus
  sign).
- **The checks of a figure:** `PaperFigure.problems` lists two texts that overlap, a text outside the figure, type
  under 6 pt, a view whose badge is not ✓ and that the caption (`PaperFigure.caption`) does not state where it
  describes that panel (`caution` for !, `outside` for ✕, `validity` for ?, between the panel's letter, `(c)`,
  `(b, c)` or `(b)–(d)`, and the next: `viz.figure.caption_states`), and a value the setup prints that a view beside it
  computes with another value. `save` refuses such a figure (`check=False` keeps it) and writes the same bytes for the
  same figure; `record` and `reads` say what each panel draws and which stored files it reads.
- **Setups for print:** an element drawn but not modelled keeps its mark `°` when a figure gives it another name; the
  cards of `ContinuumBSV`, `TwoLevelEmitterSource`, `SFPGSource` and `HubbardHHG` show their couplings, gap and
  interaction, and those of `PNRDetector` and `ClickDetector` their efficiency (and the PNR detector its resolution),
  even at their defaults (`viz.adapters.layer0.ALWAYS_SHOWN`), so that a setup can print them. A dense lattice chain
  draws its sites half as wide as their nearest spacing, so that every bond, strong or weak, shows.
- **A gas jet in a setup:** the gas jet's adapter has two outputs: the driver and the harmonics leave on the beam path,
  the photoelectrons at the second output, which the second of two arms after the jet takes
  (`[viz.arm(Spectrometer()), viz.arm(ElectronSpectrometer())]`); a single path after the jet carries the driver and
  the harmonics. `Roles.split` may name `"same"`, the roles an element passes on.
- **Plots of the views:** a distribution drawn as bars takes the law it is compared with as open points at the same
  integers (`pn_panel`, `ladder_panel`, `schmidt_panel`; a dashed line joined them), as does the mean-field yield of a
  `HelicitySpectrum`; the PINEM ladder has integer ticks and room for its legend. A reference line (`hline`, `vline`)
  stands behind the data it marks; an unlabelled curve that follows a labelled curve of the same role and source takes
  its dashes, so that one legend entry stands for its group of curves; a log axis with named ticks shows those ticks
  alone. A layered graph runs left to right or down the page (`Graph.flow`, `"right"` or `"down"`, each node's label
  beside it, for a narrow panel).
- **Mechanism views:** `timing_jitter` draws the delay of each shot's burst after the field crest against the shot's
  intensity, the shots above the barrier-suppression intensity in grey and the detector's weighted mean and spread as
  a band, and draws open the shots with two or three harmonics below their cutoff, whose duration is that of a beat
  of their spacing rather than of a burst, in its timing and its width alike (`P(beat)` among its computed values;
  `atto_interferometry.attosecond_trains.train_statistics(..., shots=True)` returns each shot's `n_harmonics`);
  `three_step` names the tunnel exit, the computed maximum of the return energy and the short and long branches, and
  `quantum_orbits` gives one legend entry to each branch; `kerr_husimi` checks the brightness of the state, since its
  map is the mean-field one (valid from n̄ = 20, its edge below), takes squeezing up to r = 3.5 and writes its cubic
  fit as `cubic fit: c₃ = …, R² = …`; `electron_bunching` shades the bunch's width and states it once, in its legend;
  `attosecond_train` prints the burst's timing and FWHM in one text beside its line; `rabbitt_paths` names each level
  by its order, its energy on the axis; `squeeze_buildup` draws, for squeezed vacuum, the closed form
  20 log₁₀(e)·2|B|t dB beside the propagated squeezing and computes their difference at the end; `comb_graph` draws a
  linear cluster as a line; `nondipole_momentum` marks the shift of the maximum below the ridge near the radial peak,
  −2F/κ³; `schmidt_modes` checks the Bogoliubov residual relative to cosh² r₀, the transfer's own scale;
  `field_object` names its band the ±1σ of the
  Wigner variance; `evidence_graph` states the claim by its text, with no more digits than its certificates support
  (`benchmarks.claims.certified_format`), counts each group of checks by evidence class, names a certificate's verdict
  when it is not valid (the certificate nodes of `benchmarks.evidence` hold their `verdict`), marks a failed check that
  is not one of the claim's own as not in the verdict, wraps the texts of its claim and of its groups of checks, and
  runs down the page. The graph of the hierarchy of models runs from the level a level is calibrated or validated
  against to the level itself (edges of kind `validates`).
- **The squeezing of a state:** `qutip_bridge.squeezing_db_qobj(state)` gives the exact minimum over the quadrature
  angle, ⟨aa† + a†a⟩/2 − |α|² − |⟨a²⟩ − α²| in the state's truncated space, where it took the minimum over a grid of
  90 angles, which lies above the exact one by up to 1 − cos(π/90) of |⟨a²⟩ − α²|; `n_theta=` samples the grid.
  `dynamics.harmonic_buildup` (which sampled 45 angles) and `dynamics.advanced` use the exact minimum.
- **Editable figures:** `tools/render_svg_figure.py ... --width-in 7.0` renders an editable SVG figure to a PDF of
  the printed width (the capability map of Fig. 1), its aspect kept.
- **Documentation:** the visual guide's section "A figure for a paper" and the gallery's page "Figures for print";
  the baselines of the views whose drawing changed are drawn again (`tests/data/viz/CHANGES.md`).

## [3.0.0] — 2026-11-16

The repository describes the library as it is. Its records, checks, consistency cells, research directions, presets,
reproduction rules, scripts, data files and data keys are named by what they hold, and its documentation, docstrings,
comments, data texts, tutorials and tools name neither the stages in which the library was built nor the order of the
cluster campaigns nor what earlier versions did. The names change incompatibly, hence the major version; stored suites,
reproduction reports and records written by 2.x are read through the table of earlier names.

- **The table of earlier names:** `ultrafastq.data.renamed()` maps every earlier name of a rule (104), record (41),
  check (468), preset (2), deposit (9) and stored file (254) to its current name. `benchmarks.validation` compares a
  stored suite of 2.x under the current names (a record that another version computed keeps the texts it was stored
  with), `reproduce.current_rule_name` and `current_rule_names` give a reproduction report's rule names their
  current form, and the evidence change log and the report's comparison with the previous release name the checks
  of the stored snapshots as the library names them now (`benchmarks.report.stored_snapshots`): the step to 3.0.0
  counts 459 checks renamed and adds and removes none.
- **Registered texts:** the three reproduction protocols record an amendment of 3.0.0, their texts naming the
  library's parts as 3.0.0 names them (no criterion, threshold or rule changed); the SHA-256 that the external
  references and the rate calibrations hold of the library's own scripts and data are those of the files as worded
  now, their code and numbers unchanged; the detector description of the dataset `heimerl2024` is reworded, so its
  content hash changes and its data do not. Fourteen baselines of the visual layer are drawn again with the final
  names and texts (`tests/data/viz/CHANGES.md`). The scores of the registered predictions keep their texts; the
  record `predictions` names the file of a score's measurement as 3.0.0 names it.
- **Records and checks:** a record holds one topic and is named by it (`molecules_c5` is `molecules`, `tdse3d_round4`
  `tdse3d_clamp_factor` and `tdse3d_saturation`); the records of each set of cluster runs are distributed over the topic
  records they test (`tdse3d_clamp_factor`, `quantum_driver_bunching`, `photoelectron_plateau_3d`, `uppe_against_luna`,
  ...). Their validators are the modules of `benchmarks.long_runs`, one per set of runs, with `set_checks(name)`.
- **Directions, cells and presets:** the research directions of the questions are `clamp`, `harmonic_state`,
  `driver_back_action`, `photoelectrons`, `solids`, `molecules`, `collective` and `metrology`
  (`questions.DIRECTIONS`); the consistency cells are named by their comparison (for example
  `tdcis-single-orbital`, `uppe-envelope-limit`); the presets `pillarC-argon-bsv` and `pillarC-h2plus` are
  `argon-bsv` and `h2plus-bsv`; the identity of the ensemble nodes is `ensemble_nodes_vs_experiment_intensity_nodes`.
- **The long runs:** each set of cluster runs is the directory `docs/long_runs/<date>_<name>/` with its
  specification, its returned data and its extracts and analysis (`docs/long_runs.md` lists them); the analyses were
  run again with this version. The keys that the analyses compute are named by their content (`qrs_scid_gpu`,
  `photoelectron_runs_ratio_3d_over_qrs`, `within_the_manifest`, ...); the keys copied from the operators' merges keep
  the merges' names. The level-2 analyses read the reports' rule and check names in their current form.
- **Data keys:** `docs/data/clamp_theory.json` holds `unbiased_retest` and `uniform_rescore`; the results from the
  finite-difference ground state of the two-mode engine are `finite_difference` in `dipole_fluctuations.json` and
  `qed_mode_chain.json`; `multimode_wigner_jet.json` holds `multimode_wigner`; the certificate audit's item of the 3D
  replicas is `importance_replicas_3d`. The scripts' parts follow (`docs/clamp_theory.py unbiased`,
  `docs/atom_fluctuation_share.py --finite-difference-ground-state`, `docs/multimode_wigner_jet.py multimode_wigner`).
- **API, renamed:** `casestudies.clamp_factor(headroom="factor")` (was `"legacy"`; `"margin"` unchanged);
  `qo_core.register_route(..., wrapper=)` and `RouteSpec.wrapper` (was `legacy`);
  `measure.ClickDetector.time_binned_clicks(..., jitter_on_clicks=)` (was `legacy_mixing`) and
  `povm.time_binned_click_povm(..., jitter_on_clicks=)` (was `legacy_order`); `workflows.clamp.node`, `coherent` and
  `collect` take `staged` (was `stage1`); `benchmarks.report.library_metrics` (was `plan_metrics`);
  `benchmarks.predictions.DEFAULT_SCORING` (was `LEGACY_SCORING`), the rule of a registration without a scoring
  block; `viz.schematic_setups` (was `viz.legacy`) with `schematic_setup`, `schematic_mechanism_scene`,
  `draw_schematic_setup`, `draw_schematic_mechanism` and `combine_scenes`; `viz.testing.view_class_example`,
  `result_figure` and `tutorial_png` (were `stage3_example`, `stage4_figure` and `stage5_png`).
- **API, removed:** `release.dist_check` installs and runs the records under their current names.
- **Removed from the repository:** the records of the review of the visual layer (`docs/data/visual_review.json`, its
  test and `tools/viz_schematics_compare.py`).

## [2.38.0] — 2026-11-16

The tutorials' figures show on GitHub. `viz.notebook()` stores each figure of the visual layer as a PNG, which every
notebook viewer shows, GitHub's included. GitHub's notebook view does not show SVG outputs, so the figures of the 148
tutorials, stored as SVG, appeared there as empty cells.

- **`viz.notebook(theme="notebook", format="png")`:** the new keyword chooses the format a figure is stored in: `"png"`,
  the default, or `"svg"`, compact SVG on one line that keeps its text as text. A figure is stored in one format only;
  calling `viz.notebook` again switches the format. `notebook_png(fig)` of `ultrafastq.viz.render` is the PNG a notebook
  stores: 144 dpi (`NOTEBOOK_DPI`, twice matplotlib's inline 72 dpi), opaque on the theme's background, with a palette
  of at most 256 colours. The palette is exact for a figure of at most 256 colours; otherwise it is used when it moves
  99 % of the pixels by at most 8 of 255 levels (`PALETTE_TOLERANCE`), and a figure it would change more keeps its full
  colours. The palette stores a figure in about 40 % of the bytes of its full colours.
- **The tutorials:** all 148 were executed again; their 455 figures of the visual layer are PNG, each with its record in
  the output's metadata (`metadata["image/png"]["ultrafastq"]["viz"]`). `tools/build_tutorials.py --check` reads a
  record from either format and refuses a figure of the layer stored as SVG. The notebooks take 47.8 MB, against 32.0 MB
  with their figures as SVG and 23.0 MB before they drew with the visual layer; their size allowance over that baseline
  rises from +40 % to +150 % (`tools/build_tutorials.py`), and each notebook stays under 2 MB (the largest 1.2 MB) and
  10 s of drawing (the most 8.4 s).
- **Documentation:** the visual guide, the visual language page and the tutorials' first cells say that figures display
  as PNG and that `format="svg"` keeps SVG.
- **Records:** the one record that reads the version (`engines_response_table`) was recomputed, every value identical;
  every visual baseline is the same image.

## [2.37.0] — 2026-11-15

The visual layer (`ultrafastq.viz`) enters the core tier of the API: its public names and their signatures are kept
within a major version (`DEPRECATION_POLICY.md`). Six names that were vague or collided with other objects now have one
name each, the name of their definition; the earlier names are removed, which the experimental tier allowed until this
release.

- **The core tier:** `viz` moves from `api_stability.EXPERIMENTAL` and `PROMOTION_CANDIDATES` to `CORE`, so
  `stability("viz.draw")` is `"core"` and `tests/test_api_snapshot.py` refuses a removal from the layer without a major
  version. `DEPRECATION_POLICY.md` lists `viz` with the core namespaces and says what the guarantee covers for a visual
  layer: its public names and signatures and the fields of its scene model. The look of a figure may change in a minor
  version; every visual baseline that changes is rewritten with its reason and listed here.
- **One name each.** The definitions carry the names exported since 2.36.0, and the earlier names are no longer
  exported, from `ultrafastq.viz` or from its modules (`viz.glyphs`, `viz.mechanisms`, `viz.adapters`, `viz.cards`,
  `viz.scene`). The objects are the same; code that used an earlier name uses the new one:
  - `glyph` → `register_glyph`: the decorator that registers a glyph, named like the other registrars
    (`register_adapter`, `register_spec`, `register_mechanism`, `register_result_view`);
  - `View` → `MechanismView`: a view of the mechanism catalogue, beside `ResultView` and `MechanismScene`;
  - `ParamSpec` → `ViewParam`: a parameter of a mechanism view (`typing.ParamSpec` is another object);
  - `Spec` → `AdapterSpec`: a card declared as data;
  - `card` → `card_scene`: the function that returns a card's scene, like `result_scene` and `mechanism_scene`
    (`viz.Card` is a panel that states instead of drawing);
  - `Level` → `EnergyLevel`: a level of a level scheme (`hierarchy.Level` is a level of the model hierarchy).

  Every use in the package, its tests and its tools was changed. `tests/test_viz_core_tier.py` checks the tier, that
  each of the six is the name of its definition, that no earlier name is exported, and that no module, template, test,
  tool or tutorial uses one.
- **Documentation:** the docstring of `ultrafastq.viz` describes the layer as it is: the four kinds of figure (cards,
  setups, mechanism views, result views) and what composes them, the scene model, the visual language and the
  renderers. `list_schematics()` prints what each name is drawn as (a setup, or the views that draw it), without the
  release that introduced the drawing.
- **Records and notebooks:** the two records that depend on what changed were recomputed, every value identical:
  `consistency_matrix`, whose computation registers the view of `hierarchy` (and so reads the definition of
  `MechanismView`), and `engines_response_table`, which reads the version. The 148 tutorials were executed again with
  this release; the gallery's 298 figures were drawn again under their quality gates, and every visual baseline is the
  same image.

## [2.36.1] — 2026-11-15

A short import name, a rewritten landing page, and the repository's real address in every file that names it. The
public API is unchanged (`tests/api_snapshot.json`), so this is a patch release; 2.37.0 stays reserved for the
promotion of the visual layer.

- **`ufq`, the short import name** (`src/ufq`): `import ufq` gives the package `ultrafastq` itself, and `ufq.<module>`
  the module `ultrafastq.<module>`: `from ufq.viz import explain` and `from ultrafastq.viz import explain` import the
  same function. The modules are not copies: a finder that stands first on `sys.meta_path` loads `ufq.<name>` as the
  module `ultrafastq.<name>`, so a module imported under either name, in either order, exists once, with one set of
  registries, classes and caches, and keeps its own name (pickles, plugin entry points and worker processes use it);
  `python -m ufq` runs the command line. `uq`, the name first asked for, is taken on PyPI by an unrelated package and
  is already the library's uncertainty subpackage (`ultrafastq.uq`). `tests/test_ufq.py` holds the identity of the
  modules, in a fresh interpreter too; `DEPRECATION_POLICY.md` states that `ufq` carries exactly the API of
  `ultrafastq`. Static type checkers and editors read the name `ultrafastq`.
- **The landing page** (`README.md`) is rewritten for the library as it is: the eleven areas of the tutorials and the
  platform, each with what it computes, its main modules and its chapter; the design rules; installation from the
  repository, with the extras; a quickstart in the short name; the visual layer; the evidence behind every number (the
  validation suite, the certified answers, the registered predictions, the levels of reproduction); the documentation,
  the tests and the release process. Its code runs as written. Sections that described earlier releases (the
  infrastructure of 1.48, the cross-checks and stability notes, the long account of the core contracts) are gone: the
  package map, the architecture document and the changelog hold them.
- **The repository's address:** the package metadata (`pyproject.toml`), `CITATION.cff`, the README's clone command and
  BibTeX entry, `ultrafastq.citation.REPOSITORY` (what `cite()` prints), the data-deposit metadata, the issue forms,
  the container labels, the plugin template and `CONTRIBUTING.md` named `github.com/ultrafastq/ultrafastq`, a planned
  public home that does not exist; they now name the repository, `github.com/paymanprime/ultrafastQ`. The documentation
  link of the package metadata points to its `docs/` until a site is published. `docs/getting_started.md` installed the
  package from PyPI, where it is not yet published; it now installs it from the repository and says so.
- **Notebooks:** the 148 tutorials were executed again with this release (each stores the version that ran it); 0.01
  and 0.13 print the repository's new address.
- **A timing test made robust:** the check that each mechanism view's first call matches its recorded cost measured
  one fresh process, and beside a validation run on the other core a 3.2 ms view took 64.6 ms; it now measures two
  fresh processes and keeps the faster call.

## [2.36.0] — 2026-11-14

The visual layer, stage 6 of six: its documentation and its release engineering. The visual baselines join the full
tier in a locked environment, and a baseline changes only through the reviewed command, which records why.
`ultrafastq.viz` is a candidate for the core tier in 2.37.0; the names it keeps were reviewed before that promotion.
An independent review of all 298 gallery entries (five reviewers, 308 verdicts) found 76 entries that needed a change
and 85 general findings; each was fixed in the library or kept with its reason. A second, independent pass checked the
resolutions on the figures drawn again: it accepted 67 of the 76 (39 with notes) and 69 of the 85 (34 with notes); the
25 it sent back and every note were resolved in turn, each recorded with its resolution in
`docs/data/visual_review.json`.

- **The gallery** (`docs/gallery.md` and 26 pages; `tools/build_gallery.py`): 298 entries (the glyph sheets, the cards
  of every element with an adapter, the visual layer's sources and optics, the elements modelled by a function, the 14
  redrawn schematics and the 10 presets, the 55 mechanism views, the 34 result views, the 14 plots, the 10
  explanations, the three animations and a small multiple), each with its code (run as written by the tests and the
  build), its description (its alt text), the kind of entry and its release, its class, roles, glyph and the
  notebooks that draw it (`viz/drawn_in.py`, from the stored notebooks' figure records). The text is committed; the
  images are drawn when the site is built (`--images`), under quality gates recorded in
  `docs/data/visual_quality.json`: an SVG of at most 150 kB and a PNG of at most 250 kB (400 kB for an explanation),
  no type under 7 pt, no overlapping label, no text outside the figure, a description for every figure. The index
  gives the legend of the marks, the provenance words, the badges and the beams.
- **The visual guide** (`docs/visual_guide.md`): what each of the seven calls draws, how to pass values, how
  provenance and badges read, and the visual language in brief; its code is run by a test.
- **Drawing in plugins:** `docs/plugin_api.md` gains a section on drawing; the plugin template's medium registers its
  own card (`viz.register_spec(viz.AdapterSpec(...))` from its `register()`), and its test draws it; the plugin
  catalogue says which plugins draw and how (`viz.adapters.drawing_of`).
- **The README** leads with `viz.explain(Scenario.preset("pillarC-argon-bsv"))` (a PNG at 200 dpi, its alt text the
  figure's description, linked to its full size), and its visualization bullet is rewritten for the visual layer.
- **Release engineering:** matplotlib joins the test and validation locks (the `viz` extra), so the full tier compares
  every visual baseline in a recorded environment; the tests import matplotlib only behind a guard, so the suite
  collects without the extra; `tools/viz_baselines.py --update --reason` is the only way a baseline changes, writing a
  review sheet, the reason and the changed fraction (`tests/data/viz/CHANGES.md`, `BASELINES.json`; `--force` records
  a change below the 0.1 % rule); the site's PDF build converts SVG (`sphinx.ext.imgconverter`); `RELEASE.md` gains
  the visual steps; three drawing kernels join the performance harness.
- **Library additions (A20–A23):** `viz.list_setups()` and `SetupEntry` (every drawable setup part with its example
  and the notebooks that draw it); `viz.glyph_sheet()`; an `example` on every adapter spec, result view and view (run
  by the gallery and the tests); the module that registered each adapter (`registered_by`).
- **Names before the promotion:** `register_glyph` (for `glyph`), `MechanismView` (`View`), `ViewParam`
  (`ParamSpec`), `AdapterSpec` (`Spec`), `card_scene` (`card`) and `EnergyLevel` (`Level`), the earlier names kept as
  aliases until 2.37.0; `FieldSpec`, `UnitSpec`, `Computed`, `InsetSpec`, `GlyphSpec` and `Theme`, which public
  signatures use, are exported.
- **Fixed in the review of the gallery:**
  - *One badge per run:* the result views and `plot_experiment` badged a run "! bright limit" from the average's
    statement while `viz.explain` of the same run, which checked its nodes, badged it ✕; every figure of a run (and of
    its typed result) now carries the strongest node's intensity against barrier suppression and the fall-off's
    cutoffs (`result_views.validity.run_limits`): the README's quickstart run is ✕ (its top node at 4.2 I_BSI).
  - *Cards:* ten engine cards marked values passed or defaulted "stated" (now set or default against the
    constructor's signature; a test holds every card to set, default or computed); detector insets drew the
    read-out without the efficiency (PNR P(10|10) = 0.351, TES 0.59); a cat state's card said "squeezing: none"
    (2.81 dB) and computed its negativity itself (now `states.core.wigner_negativity`); state ellipses were drawn
    horizontal whatever the covariance; PINEM insets drew the classical comb at a single-photon coupling (now the
    stated photon state's ladder, and `PINEMSource` the comb of its own exact joint state, in a Fock space that holds
    its field, with the classical limit as the reference); image insets forced equal aspect, drew magnitudes on a
    signed map and matrices upside down with fractional ticks (now by the quantity, a sequential map, row 0 at the
    top, integer ticks, and the image's range above it); laws were
    drawn past their validity unmarked (a gas jet's and a rate table's barrier suppression, a plasma mirror's model
    switch at a₀ = 1); the not-modelled mark read as degrees ("R = 0.3°", "delay τ°"; now before the name, as the
    legend writes it: "° mirror"); the curved mirror was convex toward the beam (and a setup's cavity mirrors face
    their cavity); `Gas()` defaults mixed 0.1 and 1 atm (now 1 atm); Maxwell–Bloch's Γ₂ read as the decay
    rate (it is the linewidth); a plasma's pair card printed the identical-polarization rate beside the orthogonal
    pumps' entanglement; engines that run two-colour pulses took the first colour only; examples that drew
    unphysical objects (a transpose as a channel, indices 10⁶ too small, a pulse 80 times too weak) are now the
    library's own (an amplitude-damping channel, the noiseless amplifier, the tests' nuclear cavity, a 10¹⁴ W/cm²
    pulse); a closed-shell reference prints its occupations (He 1s²); a polarization circle stays inside its glyph;
    units, values and examples that the review found missing are printed.
  - *Setups:* a plasma mirror and a nuclear cavity were drawn in transmission (now in reflection); the squeezed
    interferometer was no interferometer (now a Mach–Zehnder read by its intensity difference); PINEM's photon mode
    ran into the electron spectrometer; FEL pairs were drawn with an X-ray tube, and the pair crystals' second
    output started in mid-air above their cone (now at the cone); signal lines ran through other elements (now
    routed around them); an arm without elements reads "direct" in a description; a label could sit under the next
    element or across a
    cavity's frame (labels now stack at their element, a row lower past a neighbour's long label, and keep out of
    other groups' frames); scenario keys printed their units in their names (now words with units), and notes their
    powers as carets.
  - *Views:* `streaking_map` was ✓ outside the impulsive limit its sibling checks (now checked, its defaults inside
    it); `timing_jitter` rested 54 % on shots above barrier suppression unmarked (now ✕ with the share);
    `exciton_levels` was ✓ beside a 2s level 54 % from 2-D hydrogen (now ! with a 2s check); `intensity_ensemble`
    printed a literal; a Markov report whose bath's flatness is not supplied read ✓ (now "! flat bath assumed",
    in the Lindblad view too); a mechanism, result or strip figure whose badge is not ✓ now names it, with its reason,
    in its description; the panels of a row line up (one top margin, and a to-scale panel keeps the box the layout
    gives it, its shorter range widened); `evidence_graph` in the gallery draws the repository's stored suite (only
    its baseline a frozen copy).
  - *Typography:* every tick label prints the minus sign U+2212 (matplotlib's formatters and the mechanism panels'
    own); powers and µm are typeset in notes and footnotes.
- **Fixed in the library** (found by the review): `atom_optics.MatterWaveTwinBeams.gain_parameter` is the Bogoliubov
  gain g n t (the pairs are created at the condensate's mean-field energy g n; it was g √n t, which no Hamiltonian
  gives and which is not dimensionless; the defaults, at density 1, are unchanged, and notebook 1.11 uses r = g ρ t =
  1); `measure.XUVDetector`'s MCP efficiency has the width that gives the values its model states (0.10 at 10 eV and
  0.5 at 60 eV; it gave 0.041 at 10 eV).
- **Fixed in the cross-check tier** (`pytest -m crosscheck`, which the default run leaves out; run for this release):
  its saddle-point test asked for a check that the `lewenstein1994` record no longer has (the record's known failure
  was resolved by the comparison with the periodic SFA), and the stored 8-cycle point of the universality run
  (`docs/data/r1_universality/H_800_8c_M1_adk.json`) still held the ensemble's ionization fractions from before the
  BSV amplitude law of 2.30.0 (its ends, clamp level and saturation intensity are unchanged). The test now holds the
  record's five checks (`test_saddle_point_vs_periodic_sfa`, so named in `CROSSCHECKS`), the point holds the
  fractions the current run gives (0.069 to 0.318 from 0.2 to 0.7 I_sat), and the tier passes (its one comparison
  that needs the optional jax is skipped without it).
- **Baselines:** 118 of the 178 baselines were rewritten by this release (69 after the review, then 103 after its second pass, the minus signs of the ticks included), each with its reason (`tests/data/viz/CHANGES.md`).
- **Release documents:** The stored suite is current: the 30 records whose code the release changed were recomputed,
  each identical in every value: the 3D TDSE, ECS and TD-CIS engines keep the bound states and cutoffs their cards
  print, `Gas` has its new default density, `MatterWaveTwinBeams` its gain, the views their `example`, and one record
  reads the version. Notebooks 7.14 and 7.15 were executed again and draw the evidence graph of this release's stored
  suite (✓; the suite stored by 2.35.0 read "! of an older release"), as the gallery's entry does.

## [2.35.0] — 2026-11-14

The visual layer, stage 5 of six: the tutorials draw their experiments, mechanisms and results with the visual layer.
All 148 notebooks of the eleven chapters were revised against the stage-5 plan's Appendix A: each opens with a
faithful figure of what it computes (a setup, a card, a view or a scenario, drawn from the notebook's own objects and
values), places the mechanism views where its text explains them, replaces with a view each figure that a view draws
from the same object, and names in a caption every badge that is not ✓. The library work the notebooks needed came
first: the gaps G1–G7 of the plan (layer-0 cards, photoelectrons as a beam, states as sources, elements modelled by
functions, the classes outside the coverage map, corrections to the composer, and the views extended), A19, and the
defects that drawing the notebooks' own values brought to light, fixed in the library rather than hidden.

- **The tutorials** (`tutorials/`, 148 notebooks; each chapter's `chapter.toml` lists its figures, which the build
  checks against the stored notebook): the figures are compact SVG, displayed once (`viz.notebook()`); the size ledger
  (`tools/build_tutorials.py --ledger`) holds the chapters within the plan's +40 % allowance; `--contact-sheet N`
  writes a chapter's figures with their captions, badges and provenance for review. The registry's `View.notebooks`
  follows the manifests, and a test holds them equal.
- **Library gaps closed (G1–G7, A19):** cards for the layer-0 classes the notebooks construct (pulses with their
  field inset, engines and atom models with an engine badge and their grid and absorber, potentials printed on their
  engine); engines that compute photoelectrons give `electron` to an electron spectrometer, and a tSURFF sphere is
  marked on the engine's card (`surface=`); quantum states as sources (`viz.sources.state`: a state object, a
  covariance matrix or a photon-number law), XFEL, X-ray pair and PDC sources; `viz.modelled(label, by=...)` draws an
  element that a library function (or a class's method) models, in colour, with its values `set` and the function on
  its card, and two outputs of different roles (`split=`); `viz.setup(..., run={...})` prints the values a function
  takes at run time on the first driver (or a driver among parallel sources); the classes outside the coverage map
  exported with their cards; the views extended for the notebooks' values (below); answers that record their drive
  are explained at that drive (A19).
- **Fixed while drawing** (each was printed or drawn wrong, or refused, at a notebook's own values): the bicircular
  cards printed half of each circular colour's intensity (`BicircularDriver`, `BicircularPulse`: 3.2e13 W/cm² for
  0.03 a.u., which is 6.3e13); `oam_schmidt` labelled its k-th Schmidt mode with the k-th value of its grid (the
  dominant ℓ = 0 mode read "−20") and returned the SVD's mixtures for equal weights; `schmidt_modes` drew the columns
  that an SVD happened to return for degenerate weights as if unique (now their joint profile); `pair_generation`
  drew its energies in the JSA's units under an axis of ω0; `pinem_ladder` drew a source in the vacuum as if driven
  by coherent light of |β| = 3; `intensity_law` drew M-mode chaotic light as one mode; `certification` drew a
  p-value below double precision at 10⁻³⁰⁰ and printed a bootstrap's p-value floor as a measured value
  (`certify_squeezing_calibrated` now reports `p_value_floor`); `povm_elements` drew an electron counter's 401
  outcomes under "photons n"; `selection_rules` refused a linear colour and printed "order None" for one circular
  colour; `three_step` drew a soft-core atom with the Coulomb potential; `lindblad_channels` drew the generator's
  basis populations under the dressed states' levels; `band_transitions` drew a band model without its driven
  electron; `exciton_levels` drew its default model under a given model's name; `brillouin_zone` drew half the
  Monkhorst–Pack points outside the zone; `run_experiment` returned the classical spectrum of a plasma mirror on its
  own grid beside `harmonics`; `resonant_entangler` scanned at zero detuning on an axis in units of Δ = 0;
  `Ensemble.validity()` raised for a parameter ensemble of plain numbers; the C1 P route passed "8 against 16"; a
  scenario changed from its preset was drawn under the preset's name; and others listed in `docs/stage5_notes.md`.
- **Smaller figures, same pictures:** the SVG renderer joins segments into polylines, leaves out empty bars, stores
  rasters with a palette, rounds marker positions and groups their styles; large pixel arrays are drawn as squares;
  `open_systems.evolve_superoperator` exponentiates a time-independent generator once per distinct step (72 s → 3.5 s
  for 25 Fock levels on 200 times, the same propagators).
- **Documentation:** `angular_kernel` and `spiral_bandwidth` state that `phase_matching_width` weighs the OAM sum,
  which the conservation fixes, so it leaves the kernel unchanged; `NuclearCavity.adiabatic_ratio` (κ/(g√N)) is
  printed with the capability's ≥ 10.
- **Fixed in the review of the figures** (four independent reviews of the eleven chapters' contact sheets): an
  `intensity_law` of a driver kind was titled "the scenario's" without a scenario and "against other mode numbers"
  without them; `mode_shapes` drew a sin² driver's modes under a JSA's Schmidt modes (now their Fourier transforms,
  by `modes.temporal_profile`, new: the unitary Fourier transform of a mode given on a frequency grid, which keeps
  its norm); positive-P draws were summed and labelled as |α|² (now Re βα, the normally ordered estimator); a
  divergent gamma law was drawn down to zero at I = 0; `attosecond_train` printed the top order as the cutoff; the
  gamma laws' g⁽²⁾ came from the tabulated law (1.999 for thermal light); `selection_rules` printed numbers on an
  axis of no quantity;
  `tdcis_channels` marked |m| > l_hole waves as reached by one photon; `vibronic_surfaces` drew the two lowest surfaces
  of a six-state model beside the diabatics of the pair chosen (now the pair's 2 × 2 block); `hf_orbitals` drew no
  measured ionization energy (now beside Koopmans' −ε); `nondipole_momentum` described the full exponent as its
  leading term; a mapping field printed "grid = dict"; the spectrum of a single run was labelled "ensemble average
  (quantum)", an ensemble's knee was marked where its fall-off runs to the end of the range, and a recorded
  three-step value can now be marked; footnotes were cut at 160 characters; note markers after a value read as
  powers (now ⁽ⁿ⁾); a mark's label could sit on the curve it marks (hline and point labels now take a free side);
  setups showed three set fields (now five), no POVM efficiency and no squeezing of a state source, and named a
  homodyne POVM "homodyne[theta=0.000]"; the balanced EOS detector was drawn with a homodyne's splitter (glyph
  `balanced_diodes`, the 73rd); a field object's axes were in atomic units whatever its units; an explained answer
  was named "harmonic spectrum" after its target, printed none of its inputs, was badged by its worst diagnostic
  rather than its verdict (a marginal answer read ✕), listed a shared diagnostic twice, drew photoelectron answers
  with the harmonic light into the detector (`Question.observes`, `Answer.observes`), kept the footnotes of a
  driver the answer replaced, and drew a constant-amplitude sine as a sin² pulse; `pinem_ladder` printed "light
  mode = coherent (default)" for a mode in the vacuum; a p-value below double precision and a zero on a log
  diagnostic axis are drawn off the axis with an arrow; a legend that would cover the data wherever it went (a
  RABBITT trace's coherent reference fills its axes) raises the top of an autoscaled y axis by its own height, up
  to half the axes, and sits above the data; the `(default)` mark is documented as what it is, a value equal
  to the default, whether passed or not; a figure's record keys a value given in closed form or in words by its
  label's name (a driver card's g⁽²⁾ was keyed by its whole closed form, or by what followed the decimal
  point of M/2 = 1.5).
- **Fixed in the second pass** (two independent verifications of the rebuilt figures): `hf_orbitals` drew the measured
  ionization energies as filled dots over Koopmans' −ε, hiding it where they agree (a set of reference points, drawn
  dashed, now has open markers); the POVM sum's legend entry covered its line at 1 (short now); a setup printed a value
  its element's name already gave ("coherent light, n̄ = 2" then "n̄ = 2"); `phase_space` printed "α = 2 (default)"
  for squeezed vacuum and `polarization_map` the unused charges of a `kind=` map; `selection_rules` titled ω–2ω and ω–3ω
  fields alike "symmetry bicircular" (now with C3, C4); the beams of an XFEL or an X-ray tube were keyed "harmonic" (now
  "X-ray photons" where X-ray sources start them); a two-colour vector pulse's ratio and angle were hidden at their
  defaults; the vibronic view's 0-based indices sat beside 1-based axes (said 0-based); `pair_generation` printed its
  ridge check in a.u. beside axes in ω0; a driver's field object was labelled "in units of its field per unit
  amplitude" (`fields.from_driver` now states atomic units, and a field object's time axis reads a.u., the module's
  convention); `phase_space` described a vacuum contour it had not drawn; the convergence note spoke of a knee where
  none was marked; a mode tagged 11 read "11.0"; a driver kind's law read "bsv"; an ensemble knee past its own −25 dB end
  was marked as the plateau's end (4.11: H30.7 beyond H29.0; now not drawn, and a note says why); a validity clause
  said twice in two wordings is printed once (4.12); a kernel source of one mode printed "modes = 0"; and the
  closed-form g⁽²⁾ of the gamma laws names the driver's attribute it reads.
- **Review:** each chapter's contact sheet was reviewed for physics by an independent agent (stage 3's decision 6):
  of the 148 notebooks, 52 accepted as they were, 59 with notes and 37 needing a change. The resolutions were checked
  by a second, independent pass on the rebuilt figures (101 notebooks: 42 accepted, 57 with notes, 2 needing a
  change). Both passes are recorded in `docs/data/visual_review.json` with the ledger's numbers, and every "needs
  change" was resolved before the baselines; the notes left are cosmetic or a stated choice, each named in the
  record (`docs/stage5_notes.md` summarizes them).
- **Release documents:** the README's test counts are the checkout's (4583 collected: 4471 fast, 62 property, 9
  convergence and 41 cross-check tests). The stored suite is current: the 17 records whose code the release changed
  were recomputed, each identical in every value (`docs/evidence_changelog.md`), and 11 more were recomputed to
  renew their dependency traces: the classes this release exports (`CollectiveSource`, `GammaIntensityLaw`,
  `ElectronSpectrometer`, `BalancedDetector`, `CylindricalAtom`) now load with their packages, so 8 records no longer
  trace the class bodies they once imported (`pizzi2023` traced `CollectiveSource`), which the full tier's comparison
  of recomputed and stored records found; their values are identical too. 104 of the 177 visual baselines were
  written, each with its reason (`tests/data/viz/BASELINES.json`): 77 rewritten and stage 5's 27 new. The 148
  tutorials were executed again, within the plan's +40 % size allowance (+38.2 %, `tools/build_tutorials.py
  --ledger`), and `docs/stage5_notes.md` is on the documentation site. The release's own tests found
  `plot_experiment`'s title quoting an ensemble knee that its panel leaves out ("knee H29 → H16" where the ensemble's
  fall-off ran to the end of the range): the title now quotes the knees by the view's rule ("coherent knee H29; the
  ensemble's fall-off runs past H55", or "the ensemble's spectrum has no plateau"). They also found the showcases'
  explanations unchecked against their Answers (each showcase now asserts that its figure draws the Answer's own
  value, `fig.viz_record["answer"]`), 6.6's setup drawn in §2 after the atom of §1 (it now follows the atom), the
  registry's `photon_ladder` without 0.15's small multiple, and the tutorials' indexes behind 0.15's new title;
  7.4 and 10.14 open in §2, where the state and the model they draw are made (`LATE_OPENINGS`).

## [2.34.0] — 2026-11-13

The visual layer, stage 4 of six: results drawn as figures with the badge of their own validity, the explanation of a
scenario (its setup, its mechanism and its observable side by side), sliders and small multiples, and three
animations; the 14 result plots restyled in the visual language. A badge reads the library's validity statements, so
seven of them that passed what they had not checked were fixed first (F4–F10), with nine other defects found while
drawing (F11–F19) and four additions (A15–A18).

- **Result views** (`viz.draw` of a result, `viz.result_scene`, `list_result_views`, `register_result_view`,
  `badge_of`, `ResultView`, `ResultScene`, `Card`; experimental): 34 views draw the library's results, each from the
  data its producer returned, with its parameters and their provenance and, when the result records them, the strip
  of the inputs that made it (a `run_experiment` result's setup drawn from its inputs record). The 8 typed schemas of
  `ultrafastq.results` (`Spectrum`, `GaussianResult`, `Certification`, `DesignEstimate`, `HelicitySpectrum`,
  `ChainResponse`, `PropagationRecord`, `ModeSpectrum`), 19 report classes (`DriveSamples`, `DriveEstimate`,
  `UnfoldingReport`, `MixtureMoments`, `PropagationResult`, `ResponseBatch`, `ValidityReport`, `RouteResult`,
  `ObservableResult`, `MarkovReport`, `OpenResult`, `FewModeReport`, `MQEDReport`, `HybridDiagnostics`,
  `CompatibilityReport`, `AmortizedGaussian`, `InverseProblem`, `DetectorModel` and `expdata`'s `TomographyReport`)
  and 7 functions' dicts (`run_experiment`, `classical_trajectories`, `photon_statistics_force`, `harmonic_buildup`,
  `rabbitt_sidebands`, the two Schmidt analyses and `expdata.posterior_sample`), dispatched by class or, for a dict,
  by the keys its producer returns (an ambiguous dict is refused with the candidates). `expdata` provides two of them
  (`detector_reconstruction`, `inference_result`), registered when it is imported. **The badge** (`badge_of`) never
  shows ✓ without a check: a producer that states no validity gives "?", a bright-limit or marginal statement "!",
  an invalid one ✗, an assumed Markov form or a compatibility allowed without specs "assumed" or "unchecked" (F8,
  F10), and a validity report passes only with a passing verdict and passing diagnostics (F5).
- **The 14 result plots restyled** (`viz.plot_wigner` … `viz.plot_rabbitt`, signatures of 2.29.0 kept, keyword-only
  additions): drawn through the views' shared panels, so a plot, a mechanism view and a result view of the same data
  look the same; inside `viz.style`, changing no rcParam and pinning the figure's dpi; image meshes rasterized (F17:
  `plot_wigner`'s SVG fell from 10.8 MB to tens of kB); each under 150 kB of SVG and 300 ms. They take the library's
  objects as well as arrays (drivers for the intensity laws, every state the `phase_space` view draws, a typed
  `Spectrum`, a `SchmidtResult`, a `QPinemInteraction`'s probabilities). Fixed: `plot_wigner` orients each source's
  array (rows = x in `nongaussian` and `qhhg`) and takes `indexing=` for arrays (F14), and its default grid follows
  the state (the README's cat conditioned at α = 5 lay outside the fixed ±6 grid, and its negativity read 0.000; it
  reads 0.123 against QuTiP's ∫|W| − 1 = 0.124 for the same kitten); `plot_buildup` lays out its own figure (F15);
  `plot_jsa` draws the energy-conservation ridge it promised (F16); `plot_experiment` normalizes its two spectra
  jointly, so that their ratio shows, and carries the run's badge; `plot_sideband_comb`'s log axis tops out at twice
  the largest probability.
- **`viz.explain`** (`viz.explain_scene`, `ExplainScene`, `ElementKey`; experimental): one figure in three parts.
  The setup is the scenario's drawing at its natural size, its notes numbered and listed under the figure; the
  mechanism is the stage-3 view a table chooses for the scenario's (target, driver) kinds, computed from the values
  the scenario states; the observable is computed with the scenario's own model and settings by its target's route
  (`run_experiment` for atoms, the SFA at the sampling rule of `semiclassical.sfa.headroom_pts_per_cycle`, 248 points
  per cycle for argon's BSV ensemble, and the 1D and 3D TDSE on their kind's grids; the single-trajectory burst
  spectra of a molecule; the band model's response of a crystal; the yield law of a phenomenological solid; the g(n)
  of a perturbative one; the electron statistics of a tip, from the stored first-principles curve of its metal; the
  single-shot durations of a free field), whatever it costs (the review's choice over a 0.5 s cutoff): under 2 s for
  most kinds, about 7 s for the 1D TDSE, about 45 s for a molecule's burst spectra and two minutes for a 3D TDSE
  atom, cached by the scenario's fingerprint (32 entries; a second draw computes nothing). Each panel states its
  mode: computed, given (a result or an Answer passed in), outline (`observable="outline"`: the closed forms and the
  call that computes it), needs (the values the scenario leaves unstated, with the `Scenario.with_` call that sets
  them; `build()` is called only once a panel's values are stated), refused (with the library's reason: a heavy-tail
  driver's diverging moments) or not implemented (the `pump_plus_bsv_seed` driver, and a stated observable that no
  route computes, named with the record's closed form where there is one). Every one of the 27 driver, target, medium
  and detector kinds has a row; the ten presets draw in their modes (heimerl2024 computed in both parts;
  heimerl2025's mechanism needs its mean electron number per pulse, and its post-selected spectra are outlined by the
  cut-off 10 Up at the stated local field; theidel2024's photon statistics and lemieux2025's sideband g2 no route
  computes, and lemieux2025's driver is not a library driver). Each
  element keeps one colour in every panel (the driver's beam, field, law and nodes; the emitted light in the harmonic
  colour). `questions.explain(name, scenario, **inputs)` (A16) answers a question and draws its Answer as the
  observable, with the route's validity. A result that records its inputs (a `run_experiment` dict), a setup or a
  (driver, medium) pair is explained too.
- **`viz.interact` and `viz.small_multiple`** (`Range`): sliders over a scenario's fields and its driver's and
  target's parameters, an element's described parameters or a view's parameters (ipywidgets, in the `notebooks`
  extra; logarithmic from a decade, continuous updates off), each move redrawing the setup's labels and the mechanism
  but not the observable; without ipywidgets, a small multiple of 3 (up to 5) frames instead.
- **Animations** (`viz.animate`, `list_animations`, `Animation`, `AnimationSpec`, `FrameSet`): `three_step` (30
  frames over one optical cycle: the classical paths of `semiclassical.classical_paths`, their return energies against
  birth phase), `wigner_loss` (30 frames of an odd cat through a loss channel, on one colour scale; W(0, 0) against
  its closed form) and `attosecond_train` (7 frames adding H13 to H25, the train of `train_profile` with its
  emission-time chirp): self-contained HTML players of JPEG frames (PNG for the train) at 100 dpi, 855, 782 and 266 kB,
  and `.strip(n)` for paper.
- **Validity statements** (F4–F10, F19; `tests/test_validity_statements.py`, each test failing before its fix):
  - F4: the legacy ensemble routes of `qhhg.routes.run_route` returned the default report, verdict "valid", for a
    bright-limit run; they carry the run's own statement (exact, bright limit as "marginal", outside as "invalid"),
    and the routes that check nothing say "unassessed".
  - F5: `qo_core.ValidityReport.passed` read the diagnostics only, so that a report with the verdict "invalid" or
    "unassessed" and no diagnostics passed; it needs a passing verdict (`PASSING_VERDICTS`). A `RouteResult`'s default
    report is "unassessed".
  - F6: `run_experiment` decided validity by the driver's class name: one arm of a twin beam,
    `BSVDriver(1, statistics="twin_beam")`, thermal light with g2 = 2, was "bright-limit" like degenerate BSV. It
    decides from the statistics the driver reports, and so does the question layer.
  - F7: `questions.route_validity` said "valid" for a route that does not apply (`heimerl2024` with
    `gamma-mixed-poisson`); it says "not applicable" with the reasons for a scenario with unstated values or a driver
    the route does not run on. A question's validity reaches a figure only as an Answer.
  - F8: `open_systems.MarkovReport` gains `checked`, False for the Markov form a generator assumes without a bath
    model; `valid` keeps its value.
  - F9: `open_systems.channel_from_green_function` was valid whatever the deviation of its added noise (0.27 against
    a tolerance of 0.01 for a weakly absorbing slab), measured the dispersion relative to η rather than to the loss
    1 − η, and held numpy booleans that `json.dumps` refuses; it checks the added noise against the tolerance and
    stores plain booleans. The identity check of the validation suite now uses a narrow band, since the loss of a
    constant index grows with ω.
  - F10: `modes.compatible(None, spec)` gains `checked=False` (compatible by allowance); truthiness unchanged.
  - F19: `results.Result.validity` (the producer's statement, `extra["validity"]`, or None), and the module's
    docstring names its eight schemas.
- **Other fixes** (`tests/test_stage4_library.py`): `open_systems.io_modes.few_mode_fit` ignored `max_modes` (F11);
  `povm.POVM.adjoint` failed on complex probe amplitudes, which it now takes by their modulus for a phase-insensitive
  POVM and refuses with the reason otherwise (F12); `run_experiment` crashed with an AttributeError on
  `media.BicircularDriver` and refuses it with the reason and what to drive instead (F13); `temporal_schmidt_modes`
  read `theory.sfpg_jsa`'s rows = ω_i as signal (a square grid silently swapped signal and idler) and takes
  `indexing=` with a shape check (F18); `channels.GaussianChannel.on` failed with an AttributeError on a non-Gaussian
  state and names the route that applies a loss to it; `viz.mechanism_scene` with its two arguments swapped failed with
  a TypeError inside its name suggestions and says that it takes the object first.
- **Library additions:** A15, the setup panel's `Scenario.scene()` (in the library since release 2.31.0); A16,
  `questions.explain`; A17, `measure.response.UnfoldingReport` holds the measured and unfolded distributions it
  reports on and sets its note; A18, `strong_field.tip_statistics.stored_curve(metal)`, the stored J(F) curves the
  question `tip_electron_statistics` reads; and, for explain, `tdse3d.single_trajectory_spectra` and
  `minimum_of_spectra` (the burst spectra behind `single_trajectory_minimum`), `fields.from_driver` of a two-colour
  `PumpProbeDriver`, and the `intensity_law` view of a heavy-tail driver (its power law in units of the median).
  `semiclassical.classical_trajectories` states that its return energies carry the time grid's resolution (3.1760 Up
  at the defaults against the exact 3.17314). `bsv_source.single_shot_ensemble` computes its shots at once on the
  modes evaluated once: the same draws in the same order and the same durations (to 4 × 10⁻¹⁶), 1000 shots in 25 ms
  instead of 3.9 s.
- **The physics review of stage 4** (`docs/data/visual_review.json`, `tests/test_viz_visual_review.py`): three
  independent reviews, in sessions without the build context, of the 61 figures (the 34 result views at their
  examples, the 14 plots against their 2.33.0 figures, the ten explained presets, the three animations), each with
  its own numerical checks: 17 needed changes, 37 carried notes and 7 were accepted as they were. Each was resolved in
  the figure or the library, and a second independent pass on the re-rendered figures verified the resolutions (35
  accepted, 19 with notes, 7 needing a change); each of its 26 notes was resolved in turn before the baselines. The
  changes beyond the figures:
  - `theory.bsv_photoemission_statistics` cut P(N) at 200 electrons and renormalized it, which for one-mode BSV at
    order 4 and 0.27 electrons gave g2 = 107.4; it takes g2 from the closed-form moments (183.9, the
    `electron_counting` view's), returns P(N) unrenormalized with `p_beyond`, and integrates over the intensity law in
    its probability (each bin's exact mass and share of ⟨Iⁿ⟩), so that the normalization and the mean are exact and
    the tails agree with an adaptive quadrature to 10⁻⁵ (on the intensity grid they were 0.1 % high: P(N ≥ 65) =
    3.967 × 10⁻⁴ for 3.963 × 10⁻⁴, the counting view's). The `heimerl2024` record's g2 and extreme-event probability
    change with it.
  - `propagation.propagate_driver_state` added the vacuum's ½ (photon units) to node means in units of the mean field;
    it keeps both in mean-field units through the driver's photon number (`n_photons=`; without it the nodes' noise
    is dropped and the purity is nan), gives the purity in photon units (`PropagationRecord.n_photons`) and records
    the entrance state (`PropagationRecord.entrance`, drawn at z = 0: the first slice raises the minimum variance by
    eight decades from the vacuum's). The `riveradean2026` record states n̄ = 2 × 10¹²; the values it stores (the
    coherence, the phase spread, the coherent driver's purity) are unchanged.
  - `atto_interferometry.attosecond_trains` took a burst's FWHM from the samples above half maximum, short by up to
    two steps of the window's grid; it interpolates the two crossings (`shot_train`, `train_profile`,
    `train_statistics`): two orders give T/4 exactly, argon H13-H25 at 1.5 × 10¹⁴ W/cm² 184.5 as (183.6 before).
  - `expdesign.rabbitt_sidebands` returns its zero-noise trace (`signal_coherent`), which the view draws as the
    coherent reference (it stretched the noisy trace by 1/V); `harmonic_quantum_state`'s scope names the pair term of
    `component="joint"` a phenomenological ansatz and holds the exactness for `component="coherent"`.
  - `qhhg.photon_statistics_force` takes the return by root-finding the velocity's zero (the spread was 0.15 % high);
    `qed.squeezing_spectrum` returns its drive (`ChainResponse.drive`); `MarkovReport.from_bath` keeps an unsupplied
    flatness as nan and says a flat bath is assumed; `MQEDReport` holds the caller's statements as `assumptions`, out
    of its conditions, with `dispersion` and `tolerance`; the certification of `atto_interferometry.certify_eos`
    records the null's p-value floor; `DesignEstimate`'s quantile is named `z_two_sided` (conservative for a one-sided
    claim); `drivers.normal_order_moment` records the moment it estimates and `estimate` the draws' representation;
    `povm.from_click_detector` labels its outcomes ("no click", "click"), which `reconstruct_detector`'s report keeps
    (`TomographyReport.outcome_labels`); the `bsv_schmidt` driver of a scenario carries the preset's weights for the
    stated statistics and their participation number.
  - The presets state what the papers state, as the library records it: `heimerl2024` the filtered single-mode BSV at
    1600 nm and the tungsten tip (`expdata.nanotip_bsv_emission.HEIMERL`, whose wavelength read 1560 nm, corrected),
    up to 65 electrons; `heimerl2025` the 3.9 × 10¹² W/cm² the electrons experience at the apex, field enhancement
    included (arXiv:2503.22464; the preset counted the enhancement of 3.4 twice, a local field of 18.4 V/nm for 5.42),
    the incident mean intensity derived from it, an 8 µm focus and 0.22 electrons detected per pulse, on the
    first-principles tungsten tip; `rasputnyi2024-LN` the coherent exponents fitted to the paper's Source Data, the
    BSV enhancement of Supplementary Fig. S2c and the exponents of the shot-resolved BSV yields below 2 TW/cm² (3.83,
    5.98, 2.89, 3.16; `qhhg.bsv_solid_hhg.RASPUTNYI`, refitted by the tests), `rasputnyi2024-aSi` the record's
    coherent exponents and its shots' (4.70, 3.28); `spasibko2017` the measured enhancements, the light's own g(n)
    under each harmonic's conditions and the pseudo-coherent comparison's (Table I); `theidel2024` and `heimerl2025`
    their observables; a coherent driver's unstated CEP is an assumption, a BSV driver's a convention; `kern2026`'s
    note gives its weights' participation number (1.08; the paper infers 1.62).
  - Observables check what the records hold: the Rasputnyi enhancement (the coherent power law averaged over the
    single-mode law overstates it by 1.5 decades) and the shot-resolved BSV exponents against the coherent ones the
    model gives each shot (LN: off by up to 1.6; a-Si: 1.9; both ✕, the scans ending at the damage intensity and where
    the shots end); the Spasibko enhancements over the comparison's g(n) (the FHG misses the ideal law by 4.1 σ; all
    three agree with the light's own g(n), the FHG's g4 = 69, within 1.32 σ); an argon run's badge carries its nodes' limits (the top node
    at 2.1 times barrier suppression, the ends unconverged at 8 nodes); a metal tip counts its electrons on its
    first-principles J(F) curve at the local field (`electron_counting` with `emission="metal_emission"`, checked
    against the curve's reach), and heimerl2025's outline maps the BSV law onto each shot's 10 Up (median 4.2 eV,
    1 in 100 above 62 eV, at 9.3 eV for the mean field); a scenario's stated observable that no route computes is
    named as such (Lemieux's sideband g2, Theidel's photon statistics, Heimerl 2025's post-selected spectra), with
    the record's closed form where there is one. The `single_shots` view draws the waveforms with the source's
    duration (its window set by the dominant stand-in mode) and the std's sampling error with the law's kurtosis.
  - In the figures: the badge's rule is one (no check: "?", an unchecked assumption included); a closed form or a
    reference prints upright, a library call's value italic (`scene.looks_computed`); a tick label reads its tick's
    value (more digits until each does); spectra are drawn at their own sampling (up to 4000 points); a log axis
    draws a diagnostic as a point; an axis takes one tick notation; the decimation keeps each bin's extremes; the
    legend looks inside the axes when every corner covers data, keeps clear of the badge and counts each marker it
    would hide as a value (it covered the strongest node's cut-off dot); a label shifts aside in its
    stack before it jumps; a note's mark is spaced from a value or a unit ("W/cm²²" read as a power); a graph's left
    column takes its labels on the left; a card's text keeps clear of its marks and its title wraps to its column; the
    key describes each target as its glyph draws it, and every target glyph draws its body in the matter colour (the
    crystal block was drawn in the optic colour, the atom's nucleus in ink); a molecule aligned with the field is
    drawn along it; the 14 plots are tested without overlaps in the three themes.
- **Rendering:** a linear axis whose ticks would read the same at four significant digits gets as many more as it
  takes (a variance within 10⁻⁵ of the vacuum's 1/2 labelled every tick "0.5"); the run's cutoff marks are the knees
  of its fall-off (`cutoff_knee`, `classical_cutoff_knee`), each in its spectrum's line style, beside the three-step
  law's Ip + 3.17 Up, and its −25 dB ends are printed as such; coincident ensemble and mean-field cutoffs (a coherent
  run) are one mark; the `phase_space` view's grid search widens to ±30 and ±100 for a state far from the origin; a
  check of a value against its reference is named by the deviation it prints ("|Σ P(n) − 1| = 1.9 × 10⁻⁹", which
  read "Σ P(n) = 1.93e-09").
- **Documentation:** `docs/visual_language.md` gains "Drawing a result" and "Explaining a scenario" (the explain
  table, sliders and small multiples, the animations); `docs/capabilities.md` the outlined and refused observables,
  the stated observables no route computes, the BSV average of a crystal's coherent response (which overstates
  Rasputnyi et al.'s enhancements by up to 34 times), the `pump_plus_bsv_seed` driver and `route_validity`'s scope; the package map stage 4; the API snapshot the new
  names.
- **Release documents:** the README's test counts are the checkout's (4161 collected: 4049 fast, 62 property, 9
  convergence and 41 cross-check tests). The stored suite is current: 37 records were recomputed, 34 of them identical
  in every field, `independent_codes` with the same values (its wall times differ), `riveradean2026` at the last bit,
  and `heimerl2024` with its corrected g2 and extreme-event probability (`docs/evidence_changelog.md`). 114 of the 150
  visual baselines were rewritten, each with its reason (`tests/data/viz/BASELINES.json`), stage 4's 61 new. The 148
  tutorials were executed again; `00_fundamentals/09` and `15` take the presets' new statements (heimerl2024 states
  its wavelength and its mode number, rasputnyi2024-LN carries 25 footnotes), and `03_attosecond_quantum_optics/01`
  the interpolated burst width (185 as). `provenance.PREPRINTS` registers arXiv:2503.22464 (Heimerl et al. 2025, Nat.
  Phys. 21, 1899), which the heimerl2025 preset now cites, and the acquisition offers of heimerl2025, lemieux2025 and
  theidel2024 are regenerated from their presets.

## [2.33.0] — 2026-11-12

The visual layer, stage 3 of six, second half: the mechanism views of areas 6–10, which complete the catalogue's 55,
the library work they need, and the last legacy schematic drawn as a computed view. Writing them fixed the quantum-orbit
search (F1) and confirmed the four findings left for these areas; two independent physics reviews of the 20 views
changed 11 of them before their baselines.

- **Mechanism views of areas 6–10** (20 of the catalogue's 55; `viz.mechanism`, experimental): as in release 2.32.0
  each builder calls only the functions it declares, prints every input with its provenance, states its validity with
  a badge, meets one anchor of the plan's tables and builds in under 100 ms warm at its defaults.
  - **Strong-field quantum optics (5):** `three_step` (the potential bent by the peak field with the tunnel exit where
    the bound level meets the drawn barrier, 6.50 a.u. for argon, the exit of the parabolic separation, 7.94 a.u.,
    printed beside it; the return energies of 200 classical trajectories against birth phase, their maximum 3.174 Up on
    that grid against the law's 3.17; 16 of the paths coloured by their return energy; the Keldysh parameter and the
    barrier-suppression field as checks: argon at 1.5 × 10¹⁴ W/cm² and 800 nm is γ = 0.938, at the edge of the
    tunnelling regime), `quantum_orbits` (the short and long saddles of Lewenstein's SFA against the harmonic order,
    through the cutoff: they come closest at the quantum cutoff Re q_c of `complex_cutoff`, 23.29 for hydrogen at
    10¹⁴ W/cm² and 800 nm, not at the classical 20.97, and never meet on the real axis), `coulomb_orbits` (SCTS
    orbits from the same births with and without the ion: the final momentum against the birth time on the drift law
    −A(t₀), and the momentum the ion's field adds; 187 of 200 orbits ionize, the 13 that end bound (frustrated
    tunnelling) are counted and so are those beyond each panel's range, and the dots are importance samples, not the
    yield),
    `depletion` (the field, the instantaneous rate and the ground-state population: hydrogen in a 4-cycle pulse at
    3 × 10¹⁴ W/cm² loses 56.9 % with the ADK rate of a hydrogen-like 1s state, marked outside validity above the
    barrier-suppression field, and 26.5 % with the exact static rates) and `electron_counting` (the electrons N per
    pulse from a metal tip under M-mode BSV against coherent light, g2 = 183.9 for the multiphoton order n = 4 at 0.27
    electrons, Heimerl et al.'s 65-electron event marked; the power law is badged as assumed, not checked).
  - **Detection, inference and evidence (3):** `povm_elements` (the Fock-diagonal elements Π_k(n) of a click, PNR or
    counting detector as a matrix and as curves over the integers n with their sum, the click Π₀ = (1 − p_d)(1 − η)ⁿ
    and multiplexed clicks against inclusion–exclusion to 2 × 10⁻¹⁵; homodyne detection as its outcome densities, which
    are not Fock-diagonal), `inference_chain` (provided by `ultrafastq.expdata`: a displaced squeezed state, r = 0.3
    and α = 0.5, streaked with a photoelectron of σ₀² = 0.01 (ρ = 0.32); 300 electrons at each of 96 delays drawn from
    the exact spectrogram, the exact-likelihood fit V_min = 0.2442 ± 0.0270 against the true e^{−2r}/2 = 0.2744, the
    posterior's 95 % interval [0.1988, 0.2984] (effective sample size 156 of 1500 draws), and the z test's
    certificate from its own moment fit, 3.08 dB below shot noise with a nominal 95 % lower bound of 2.35 dB,
    cautioned by the test's own note that it is anticonservative at small counts; the impulsive limit is checked at
    the photoelectron's transform limit, 60 as, whose trace gives V_min = 0.2872, 4.7 % from the truth) and
    `evidence_graph` (provided by `ultrafastq.benchmarks`: one claim with its value and its checks grouped by record
    and status, a record's failing checks outside the claim's verdict drawn as context, its certificates and
    predictions and what the checks test against, from the stored suite in 0.5 s, badged by whether that suite is of
    this release, an older or a newer one; and the whole graph's 1825 nodes by kind).
  - **Free electrons and X-rays (3):** `pinem_ladder` (the classical ladder J_n(2|g|)² beside the quantum ladder after
    coherent or thermal light of the same mean photon number, and the ladder against the coupling; the quantum ladder
    approaches the classical one as |β| grows, 0.033 at |β| = 3 and 0.0032 at 10, shifted by the electron's net
    emission into the mode, ⟨n⟩ = −|g_Q|² exactly, and thermal light washes the Bessel comb out),
    `electron_bunching` (the electron's Wigner function before and after the drift c_n → c_n e^{iβn²/2} that
    compresses it most, β = 0.372 against the estimate 1/2|g| = 0.333 (the scanned drifts reach the grid's smallest
    width from 0.372 to 0.405), and its density over the period: a peak 0.095 ± 0.004 of the period wide above the
    profile's minimum, from the uniform 1/2π) and `nuclear_lambda` (two ⁵⁷Fe ensembles in a thin-film cavity as a Λ
    scheme: the window in the superradiant line of width γ + Γ_SR = 8.2 γ, transparency 4Ω²/(γ² + 4Ω²) = 0.800 at
    Ω = γ to 10⁻¹²).
  - **Structured and chiral fields (3):** `bicircular_rosette` (the three-lobed field of counter-rotating ω and 2ω,
    the same vector turned by 120° every third of a period to 4 × 10⁻¹⁵, and the allowed orders 3n ± 1 with their
    helicities), `oam_conservation` (a vortex hands harmonic q the charge qℓ; two modes give a comb over the photon
    partitions, weighed exactly with the normally ordered moments of the driver's Gaussian state: (1, 7, 9, 4)/21 for
    H3 of a coherent ℓ = +1 vortex with BSV in ℓ = −1, beside the multinomial comb of a coherent second mode) and
    `polarization_map` (the local polarization ellipses of a vector beam from `stokes_map`, linear everywhere for the
    radial beam; the grid's Riemann sum holds 99.90 % of its S₀ on ±2 w₀).
  - **Atoms and molecules (6):** `orbitals` (bound radial orbitals, positive near the nucleus, energy-normalized
    partial waves and the Coulomb phases on the graded FE-DVR grid; hydrogen's 1s at −13.606 eV), `tdcis_channels`
    (argon's 3p⁻¹ and 3s⁻¹ holes at their Koopmans energies beside the measured thresholds, 16.08 against 15.76 eV and
    34.76 against 29.24 eV, and each channel's partial waves, those one photon reaches marked), `two_centre` (the
    recombination dipole over the one-centre dipole of an LCAO diatomic along the field, in the velocity form, and its
    predicted minimum for σ_g at R = 2, H81.98 if the electron returns with Ω = Ip + p²/2 and H43.29 with Ω = p²/2,
    against the harmonic order), `vibronic_surfaces` (the gap of a two-state, two-mode vibronic model closing at its
    conical intersection, located off the grid at q = (1.243, 0) with a gap of 4 × 10⁻¹⁵ eV, and a cut through it on
    the diabatic potentials), `nondipole_momentum` (the nondipole SFA's longitudinal momentum against the light-front
    ridge p⊥²/2c + Ip/3c, followed near the radial peak, where the prefactor puts the maximum about 2F/κ³ Ip/3c below
    it) and `hf_orbitals` (helium's Hartree–Fock orbitals, E = −2.861680 Ha, 3.9 × 10⁻¹⁰ Ha from Saito's, virial ratio
    2 to 1.4 × 10⁻⁹).
  - **Default views:** `GasJet` and `TDSEAtom1D` draw `three_step`, `TDSEAtom3D` `orbitals`, `NanotipMedium`
    `electron_counting`, `QPinemInteraction` and `PINEMSource` `pinem_ladder`, `NuclearCavity` `nuclear_lambda`,
    `POVM`, `ClickDetector` and `PNRDetector` `povm_elements`, and `BicircularDriver` `bicircular_rosette`.
- **Library additions** (A9–A14): `semiclassical.classical_paths` (the paths of the electrons
  `classical_trajectories` propagates, whose return energies they reproduce bit for bit),
  `strong_field.orbits.field_bent_potential`, `rmap=` on `semiclassical.pair_orbits` and `complex_cutoff` (a
  precomputed return map: 82 ms instead of 421), `povm.POVM.elements` (the Fock-diagonal elements of a
  phase-insensitive POVM; phase-sensitive ones refused), `structured_light.stokes_map` (the local Stokes parameters
  across a vector beam, integrating to `vector_beam_stokes`' S₀ and S₁, and to S₂ and S₃ times the modes' overlap)
  and `benchmarks.evidence.graph_from_stored` (the evidence graph of the stored suite in 6 s, where the live suite
  takes minutes); and, from the physics review, `ordering="normal"` on `structured_light.harmonic_oam_spectrum`, which
  weighs each photon partition with the normally ordered moment of the driver's Gaussian state, exactly by Wick's
  theorem (`tests/test_oam_normal_order.py` against closed forms; the default stays the Wigner ensemble, which gives
  an empty mode half a vacuum photon's share).
- **Physics review** (the plan's decision 6): two independent agent reviews, one of areas 6–8 and one of areas 9–10,
  each in a session without the build context, checked every view numerically against textbook references: 2
  accepted, 7 accepted with notes and 11 needing changes. Every change and note was resolved before the baselines,
  among them the tunnel exit of `three_step` on the drawn barrier, the counts and the sampling of `coulomb_orbits`,
  the notation and the assumed power law of `electron_counting`, the impulsive limit of `inference_chain` (its
  defaults now σ₀² = 0.01 and α = 0.5, the limit checked at the transform limit), the drift convention of
  `electron_bunching`, Γ_SR and Δ₂ in `nuclear_lambda`, the normally ordered comb of `oam_conservation`, the
  alignment, form and dispersion of `two_centre`, the located intersection of `vibronic_surfaces` and the prefactor's
  offset in `nondipole_momentum`. `docs/data/visual_review.json` holds every verdict with its resolution (gated by
  `tests/test_viz_visual_review.py`); the user's sign-off follows the review bundle `viz_stage3b_review.zip`.
- **F1, the quantum orbits** (`semiclassical.quantum_orbits`, `saddle_point_spectrum`): the search started every
  orbit's birth time at Im ωt′ = 0.2, which missed the short orbit on most of the plateau where the Keldysh parameter
  is near one (E0 = 0.0534, ω = 0.057, Ip = 0.5: orders 9–14 and 16; 6 of 12 parameter sets tried) and reported some
  roots behind their birth time or on the other branch as converged. It now tries that seed first (every orbit it
  found correctly stays bit for bit the same), then the quasi-static tunnelling time asinh(γ/|cos ωt′|), then, near
  the cutoff, phases moved away from the other orbit; it accepts a root only on the physical branch, with a positive
  travel time, nearer its own classical guess than the other orbit's; above the cutoff it keeps the decaying saddle.
  Every plateau order of the twelve parameter sets converges (γ from 0.25 to 2.85). `saddle_point_spectrum` gains a
  `converged` mask and warns about the orders whose orbits fail, which it used to leave out silently.
- **Findings confirmed** (from the plan's survey):
  - C3: `expdata.nanotip_bsv_emission.electron_distribution` returns P(N ≥ n_max) in its last bin, so the moments of
    its result are those of a counter saturating at n_max (g2 125.5 at the defaults against 183.9); now stated, with
    the n_max that moments need; a documented limit.
  - C4: `strong_field.nondipole.sfa_photon_momentum_share` was not converged at its default grid beyond about
    10¹⁴ W/cm² at 800 nm (0.157 at 2 × 10¹⁴ against 0.220 at n = 81); it now computes the share again on a coarser
    grid and warns when the two differ by more than `tol`.
  - C17: `xray_qo.nuclear_eit_spectrum` accepted `taus` and ignored it; it now refuses it.
  - C18: `tdse3d.bound_states` on the uniform radial grid is far from converged for argon at common spacings
    (−0.6965 at dr = 0.1 against −0.5797 on FE-DVR); stated; a documented limit.
- **Found while drawing:**
  - `structured_light.vector_beam_stokes`' docstring gave S₃ the sign opposite to what it computes (2 Im a_H†a_V,
    Korolkova et al.'s convention); the docstring is corrected.
  - `semiclassical.LCAODiatomic.interference_minimum_energy` gave the σ_g minimum (p = π/R) for σ_u orbitals too; the
    antisymmetric combination has its minimum at p = 2π/R (H211.8 for R = 2 at 1600 nm, beyond the cutoff). No stored
    record used it.
  - `dynamics.QPinemInteraction` refused mixed light: `sideband_probabilities(qutip.thermal_dm(...))` raised "partial
    trace is not defined on non-square maps". A density matrix is now scattered as S(ρ_e ⊗ ρ_ph)S†: thermal light gives
    the mixture of its Fock states' ladders to 10⁻¹³, and `heralded_photon_state` takes it too;
    `electron_photon_entanglement` refuses it, since the entropy of the electron's reduced state measures entanglement
    only for a pure joint state.
  - `xray_qo.NuclearCavity` stated two conditions for eliminating the cavity, κ ≫ gN and κ ≫ g√N. The single excitation
    couples with g√N, and Γ_SR = 4Ng²/κ ≪ κ needs κ ≫ g√N; the class now says so, and the capability registry's key is
    `kappa_over_g_sqrtN` (≥ 10; it was named `kappa_over_gN`). The defaults (N = 10⁴, g = 0.3, κ = 500) give 16.7.
  - C19: the streaking functions' default photoelectron width, σ₀² = 2 × 10⁻⁴ with κ = 0.08 (`streaking_trace`,
    `classical_noise_trace`, `expdata.required_electrons`, `empirical_trace`, `load_streaking_csv`,
    `casestudies.streaking_certification_budget`, `applications.streaking_field_sensitivity`), is ρ = 16, outside the
    regime the capability registry states (ρ ≤ 10): a transform-limited photoelectron that narrow lasts at least
    1/(2p₀σ₀) = 428 as, about 1/ω, where the impulsive model overstates the 2ω modulation (a wavepacket of that
    duration keeps B⁴ = 0.13 of it). Stated in `streaking_trace` and among the documented limits; the views draw at
    σ₀² = 0.004 and 0.01, inside the regime. The defaults stay because the records `stammer2026_streaking` and
    `detector_metrology` and three notebooks use them; changing them is left for a later release.
  - `analysis.bayesian_inference` is now tested against the analytic linear-Gaussian posterior (the grid posterior
    equals it to 1.7 × 10⁻¹⁶; `uq.converge` certifies its mean), the generic anchor the plan gave `inference_chain`.
    The view does not draw that generic chain: its data would be made up by the view.
- **Rendering and its tests:** a plot with named y ticks widens its left margin to hold them (they reached into the
  panel on the left), and named x ticks turn to 35° when any two neighbours would touch, not only when all of them
  together are wider than the axes. `viz.testing.text_outside` read only an axes' own text artists, so a tick label,
  a title or a panel's legend could leave the figure unseen, and `smallest_font` measured only those texts; both now
  read the axes' titles, axis labels, tick labels and legend, and with `deep=True` every panel's, as `label_overlaps`
  does. The 55 views pass all three in the three themes. With `show_equations=True` a line of mathtext (fractions,
  sums, exponents) took the height of a line of text and overlapped its neighbours in 12 views; each line now takes
  the height it is drawn with, and the scenes test checks the 55 views with their equations. Equations are written for
  matplotlib's mathtext (`\mathbf{E}`, not `\mathbf E`, which it cannot parse). A value set in the printed unit of a
  parameter kept in atomic units (Ip = 24.49, meaning eV) is refused with the value to pass (0.9), where it failed
  later in the drawing, and a file path set as a parameter prints by its file name (`evidence_graph`'s stored suite),
  so that no figure names a directory of the machine that drew it. `docs/visual_language.md` takes the areas' names
  from the registry (its headings of areas 6–10 named the areas of an earlier draft of the plan).
- **The baseline of `evidence_graph`** draws a frozen copy of the record behind its default claim
  (`tests/data/viz/evidence_suite.json`, 19 kB), so that the image does not change whenever the repository's suite is
  recomputed.
- **The legacy `three_step`** draws its computed view; none of the 24 schematic names draws invented data any more.
- **Release documents:** `tools/dead_code_report.py` counts the builders of the views that `ultrafastq.expdata` and
  `ultrafastq.benchmarks` register as used, as it did `hierarchy_graph`'s; the README's test counts are the checkout's
  (3798 collected: 3687 fast, 62 property, 8 convergence and 41 cross-check tests), where it quoted an older release's
  3028.
- **`intensity_ensemble` marks each node's cutoff** (the stage-4 plan's correction of this view): at its 60 points per
  cycle the spectra end at H29.9, while the top node's cutoff (Ip + 3.17 Up, weight 0.12) lies at H35.5. The view now
  draws the node cutoffs within the range, counts those beyond it, and badges the range end ("spectral range: cuts node
  cutoffs", caution); `pts_per_cycle=248` (0.42 s, a slow option) reaches them all.

## [2.32.0] — 2026-11-07

The visual layer, stage 3 of six, first half: mechanism views of areas 0–5, which draw the physics of states, models
and processes from the library's own functions and state their validity. Writing and reviewing them confirmed 13 of
the library findings listed by the plan and found further defects; all are fixed or documented here.

- **Mechanism views** (`viz.mechanism`, `viz.mechanism_scene`, `viz.list_mechanisms`, `viz.register_mechanism`,
  `viz.View`, `viz.ParamSpec`; experimental): 35 views of the catalogue's 55, in six areas. Each view's builder calls
  only the functions it declares (`computes_with`; a test traces every call into the library and fails on an
  undeclared one) and returns a `MechanismScene`: its panels, every input with its provenance (set, the object's
  value, default, a scenario's stated, assumed or derived value, or computed by a named call), its validity and the
  functions it computed with. A scenario that leaves a needed value unstated is refused with the field and the call
  that sets it. Each view meets one anchor of the plan's tables (`tests/test_viz_mechanisms_anchors.py`), builds in
  under 100 ms warm at its defaults (`View.cold_ms` records the first call; `View.slow_options` the costlier settings,
  never the defaults), and draws without overlapping or escaping text in the three themes.
  - **Fundamentals (6):** `phase_space` (the Wigner function of any of the library's state representations, oriented
    per source, with the vacuum's dashed 1/e contour), `photon_ladder`, `mode_shapes`, `field_object`, `level_scheme`
    (helium's singlet levels with NIST energies and oscillator strengths; matter specs and chiral wave packets) and
    `hierarchy_graph` (the 52 levels and 96 consistency cells, registered by `ultrafastq.hierarchy`, which the visual
    layer may not import).
  - **Bright squeezed vacuum (5):** `schmidt_modes` (low gain against gain 3; K equals `schmidt_spectrum`'s m_eff to
    10⁻¹²; the photons gather in the first modes and the photon spectrum narrows to 0.76 of its width, while a
    z-independent joint amplitude keeps its mode shapes), `intensity_law` (the bright-limit gamma laws, badged as
    such), `single_shots` (degenerate single-beam BSV, as Kern et al. measured, with durations stated as 2.355 σ_t),
    `kerr_husimi` (the S of the mean-field Kerr map in Re α and Im α, c₃/γ = 1.009) and `floquet_tongue` (n(t) = n₀(1
    + 2δ cos Ωt): first-order amplitude growth κ = δΩ/2 at ω = Ω/2 against exact Floquet points: 1.2 × 10⁻³ at δ =
    0.05).
  - **Quantum HHG (8):** `intensity_ensemble` (the nodes and weights `run_experiment` averages over at 6 × 10¹³ W/cm²,
    the top node below argon's barrier suppression, the single-atom spectra with their weighted mean, and the nodes'
    under-weighted intensity tail flagged: ⟨I²⟩/⟨I⟩² = 2.43 against 3), `conditioning`, `mode_chain` (couplings and
    hoppings in a.u.), `comb_graph` (a cluster of Schmidt supermodes made by an active C_Z network),
    `click_statistics`, `resonant_entangler`, `pair_generation` (the joint spectral amplitude about the
    energy-conservation line q ω₀, single photons flat to the three-step cutoff: K = 3.00) and `squeeze_buildup`
    (needs QuTiP).
  - **Attosecond (4):** `rabbitt_paths` (harmonics, sidebands at 2nħω − Ip and their two paths; visibility 2n̄/(2n̄ +
    1) of coherent dressing), `attosecond_train` (argon H13–H25: FWHM 183.6 as), `streaking_map` and `timing_jitter`.
  - **Solids (7):** `band_transitions`, `brillouin_zone`, `lattice` (SSH chains and 2-D tight binding with their Chern
    numbers), `hubbard_doublon` (the model's periodic ring), `exciton_levels` (binding from the gap: the 1s at 0.985
    of 2-D hydrogen's 4Ry*, drawn against its 1s and 2s), `selection_rules` and `dielectric`.
  - **Propagation and open systems (5):** `phase_matching` (the budget at the jet, Gouy and dipole phases included),
    `buildup` (the thin-slab sum against Constant's closed form, now to 5 × 10⁻⁶), `lindblad_channels`, `dicke_ladder`
    and `maxwell_bloch` (emitters on a chiral mode: one against the exact cascade, a dense medium in the linear regime
    against the linear closure).
  - **Default views:** the 37 classes of stage 3 and the two classes exported by this release draw their default view
    with `viz.draw`, and 16 classes with cards (drivers, states, media, sources) have one for `viz.mechanism(obj)`.
    The coverage map counts 164 classes: 87 adapters, 39 views, 3 fallbacks, 18 for stage 4, 7 printed, 10 not drawn.
  - **The validity badge:** each check compares a value with its model's regime (outside beyond a bound, edge within
    10 % of a finite non-zero bound, inside, unknown without a regime), from the capability registry, the functions'
    own verdicts and the views' model statements; the badge shows the worst: ✓ valid, ! caution, ✕ outside validity, ?
    validity unknown.
- **Scene and rendering:** `viz.Series`, `Mark`, `Axis`, `Plot`, `Level`, `Transition`, `LevelScheme`, `Node`, `Edge`,
  `Graph`, `Check`, `Validity` and `MechanismScene` (layout `mechanism`, JSON round trip). Panels sit in rows (two
  columns unless a view asks for more) as wide as their content needs; the paper theme stacks them in one column and
  draws a panel wider than a column at the two-column width (7 in). Titles wrap, legends wrap to their axes and sit on
  a translucent ground where they cover the least data, mark and transition labels move clear of each other and of
  other arrows, level schemes keep their lines and labels at their sizes and put a first column's labels outside, log
  axes label decades and, where there is room, the 2× and 5× ticks. Three colour maps built from the tokens:
  `sequential` (cividis), `diverging` (electron and driver at equal lightness about the paper) and `cyclic`
  (twilight). `viz.testing.label_overlaps(ax, deep=True)` checks the texts of every panel, tick labels and legends
  included.
- **The schematics:** nine of the ten mechanism-type names of `show_schematic` draw computed views
  (`quantum_ensemble`, `squeezed_drivers`, `qed_conditioning`, `rabbitt`, `sbe_bands`, `hubbard_chain`, `sfpg`,
  `energy_ladder`, and `phase_matching` by the budget and the buildup together); `three_step` keeps its drawing until
  release 2.33.0. `viz.plot_wigner` draws the non-Gaussian states and `HarmonicState` (it raised `TypeError`),
  oriented as `phase_space` orients them.
- **Library additions:** `experiment.ensemble_nodes` (the intensity-ensemble nodes, intensities and weights that
  `run_experiment` averages over); `atto_interferometry.rabbitt_ladder` (photoelectron lines and the paths of each
  sideband); `attosecond_trains.train_profile` (the burst of one shot; `shot_train` shares its step, outputs unchanged
  bit for bit) and `train_statistics(shots=True)` (per-shot intensities, timings, FWHMs, peaks, weights);
  `solids.driven_path` (k(t) = k₀ + A(t), A = −∫E dt, as `sbe_velocity_gauge` integrates it; `BlochSolid.current` =
  −v(k(t)) to 5 × 10⁻¹⁵), `solids.brillouin_zone` and `solids.high_symmetry_path` (chain, square, rectangular,
  hexagonal, sc, bcc, fcc); `open_systems.transition_rates`; `theory.hubbard_hhg.doublon_density`; and exports of
  `propagation.MaxwellBlochMedium`, `cascaded_exact` and `simulate`, `qedhhg.MultimodeQEDChain` and `chain_mapping`,
  `qhhg.dicke_cascade` (which also returns the populations' M axis and the rates) and the attosecond-train and
  quantum-dressing RABBITT functions.
- **Found by the plan and confirmed** (fixed unless stated):
  - `atto_interferometry.quantum_noise.comb_timing_jitter` projected with Σ u_k a_k instead of Σ u_k* a_k (e^{+r}
    instead of e^{−r} at arg α = π/4) and doubled the spectral phases of its time-resolved intensity (F2).
  - `xray_qo.fel_photon_statistics` (F3, release 2.31.0) is confirmed to refuse a truncating cutoff.
  - `measure.sfa_streaking_spectrogram` now follows the streaking convention of `quantum_streaking` (A = κX̂_ωt, mean
    momentum p₀ − κB⟨X̂_ωτ⟩; it had the opposite sign) and builds its delay-independent integrand once per sample
    (19 s → 1.3 s at 16 delays × 200 momenta × 100 samples) (C1).
  - `propagation.maxwell_bloch.simulate` and `linear_closure` default to the Hermitian noise model, exact for one
    emitter (0.9915 ± 0.0051 of the cascaded master equation), where the previous phenomenological default gives
    twice the photons of one radiatively broadened emitter (C2). The module docstring derives why.
  - `qhhg.quantum_hhg_spectrum` gains `node_scheme="gauss"` (exact intensity moments) and `node_spectra=True`, and
    documents that its default strata give ⟨I²⟩ 14 % low for single-mode BSV and a spectrum about 0.2 dex from
    converged at 24 nodes (C5, a documented limit).
  - `StructuredCovariance.symplectic_eigenvalues(k)` is exact for low-rank-plus-isotropic covariances and uses a
    non-symmetric solver otherwise; it applied `eigsh` to the non-symmetric −(Ωσ)² (0.826 against 0.821) (C6).
  - `HybridState.to("L")` reports what the Edgeworth state leaves out (relative Hilbert–Schmidt distance, in `meta`),
    warns above 0.05 and refuses with `tolerance=`; a single photon was returned as a positive Gaussian without
    notice (C7). `convert(state, "L"/"F")` accepts a one-mode `phasespace.GaussianState` (it raised
    `AttributeError`) (C8).
  - `bsv_source`'s single-shot functions gain `statistics="degenerate"` (real Schmidt amplitudes of single-beam BSV,
    global phase 0 or π, as Kern et al. measured) and `kern2026_preset("degenerate")` (27.20 / 5.47 fs); the
    twin-beam defaults are kept for record `kern2026` and documented as giving 27.75 / 6.02 fs (C9, a documented
    limit).
  - `states.multimode_bsv_pn` gains `exact=True`, the law of M equal squeezed vacua (even n only, g2 = 1 + 2/M +
    1/n̄); the default stays the documented bright-limit negative binomial, used by record `rasputnyi2024` (C10, a
    documented limit; `photon_ladder` draws the exact law and badges a degenerate `BSVDriver`'s bright limit).
  - `drivers.sample_amplitudes(stratified=True)` stratifies the energy of BSV drivers with M ≥ 2 modes by their gamma
    law (⟨|α|²⟩ within 10⁻³ at 400 shots, M = 4, where it converged like plain Monte Carlo: 0.974) (C11).
  - `SchmidtResult.truncated` computes K from the weights it returns (1.935, not the untruncated 2.125) and keeps the
    kernel's K in `meta["K_untruncated"]` (C12).
  - `propagation.phase_matching_report` takes the cross-section and the critical ionization at the driver's
    `wavelength_nm` (both used 800 nm whatever the driver) and returns the harmonic's `photon_ev`, and
    `apply_macroscopic_response` takes its cross-sections at the same photon energy, hc/λ per order (C13).
  - `propagation.thin_slab_propagator` integrates by trapezoids (second order); its rectangle sum made |E(z)|² 21 %
    high at z = 10Δz on any grid (C14).
  - `media.BlochSolid`'s docstring states its code's acceleration theorem, k(t) = k₀ + A(t) with A = −∫E dt (C15).
  - The Wigner arrays of `states` and `qed` have rows of p and those of `nongaussian` and `qhhg` rows of x;
    `phase_space` and `plot_wigner` orient each (C16).
- **Found while drawing** (fixed): the phase-matching budget left out the Gouy phase of the focus it drew; the
  squeezing view's truncation check looked at the top Fock state, which a squeezer leaves empty (now the top two; its
  default basis grows to 36 states, 2 × 10⁻⁵ in the top two); `theory.sfpg_energy_ridge`'s docstring claimed q ω₀ ± √q
  σ for a ridge the default plateau cuts (9.61 ± 0.87 ω₀ at q = 10); a view that reads a parameter from the object it
  draws failed on an import; contours ignored their dashed style; and legends and labels were placed before a panel's
  equal aspect and autoscaled limits applied, so that some covered the data they were placed to avoid (legends now
  prefer a clean corner).
- **Found by the physics review** (a documented limit): `propagation.phasematching` takes n − 1 at 1 bar and 273 K
  (`GAS_DELTA_N_800`) per bar of pressure, but the free electrons and the absorption at 2.5 × 10²⁵ m⁻³ per bar (290
  K), so its neutral term is 6 % above that of one temperature: η_c(Ar, 800 nm) is 3.76 % where one temperature gives
  3.55 %. The commonly quoted 3.8 % carries the same mixture, and the stored records use it; the module
  docstring and `docs/capabilities.md` state it and the scale factor 0.943 for one temperature.
- **Records**: twelve records were recomputed, every stored value unchanged bit for bit: `attosecond_c7` (the shared
  train step), `collective_c6` (`dicke_cascade` returns more keys), `kern2026` and `rasputnyi2024` (documented limits,
  defaults kept), `maxwell_bloch_cascade_domain` (it passes the Hermitian variant), `engines_response_table` (it reads
  the version), `consistency_matrix` (importing `ultrafastq.hierarchy` now registers its view, a new dependency),
  `qed_mode_chain_b7` and `vibronic_sih4` (the package now imports the tensor-network classes they used before their
  trace starts, so their recorded dependencies are fewer), and, to confirm that only these changed,
  `lange2025hierarchy`, `riveradean2025mtef` and `engines_sources_protocol`; every record computed afresh has the
  stored values and dependencies. The 148 tutorials were executed again; the visualization tutorial (notebook 0.15)
  gains a section on mechanism views, and notebooks 0.11, 1.5, 5.1 and 5.2 describe the changed conversion,
  statistics, cross-section and quadrature (5.1 also the reference densities of its critical ionization).
- **Baselines and tools**: 35 new baselines (`mech_<view>`, recorded under `stage3` in
  `tests/data/viz/BASELINES.json`; 69 in all); `tools/viz_baselines.py --stage 3`; `docs/visual_language.md` gains the
  mechanism views, the badge, the colour maps, the catalogue and "Drawing a mechanism". Six new test files of the
  visual layer and twenty of the library additions and findings; the stage-3 modules are typed strictly.
- **Physics review**: an independent agent reviewed the physics of the 35 views against textbook references, each with
  a numerical check of its own (`docs/data/visual_review.json`, gated by `tests/test_viz_visual_review.py`): 8
  accepted, 17 accepted with notes and 10 needing changes (`schmidt_modes`, `single_shots`, `kerr_husimi`,
  `floquet_tongue`, `mode_chain`, `comb_graph`, `pair_generation`, `rabbitt_paths`, whose displayed equation now has
  the library's phase convention, `hubbard_doublon` and `exciton_levels`). Every change and every note was resolved in
  the views before the baselines were recorded; the record holds each resolution, and the sign-off is pending.
- **Deviations from the plan**: the coverage counts 164 classes and 39 views, not 162 and 37 (the two exported
  classes); `floquet_tongue`'s exact points come from `ptc_bands_general`; `maxwell_bloch` compares one emitter with
  the exact cascade and a dense medium with the linear closure; `resonant_entangler` scans the detuning (its
  log-negativity does not depend on the Rabi peak); the Markov condition of `lindblad_channels` is "unknown" without a
  bath model; areas 6–10, the legacy `three_step` and A9–A14 come with stage 4 in release 2.33.0.

## [2.31.0] — 2026-11-07

The visual layer, stage 2 of six: every setup element of layers 1–3 has a card, setups compose them, scenarios and
results draw their setups, and the fourteen setup-type schematics are redrawn in the language of stage 1. Writing
the cards found five defects, fixed here.

- **Cards of the setup elements** (`ultrafastq.viz`, experimental): 83 new adapters, 87 with stage 1's four pilots of
  layers 1–3, each built from its example, validated and drawn without overlapping or escaping text, and rebuilt from
  100 perturbed parameter sets (5 for the two slow objects) in a property test.
  - **Drivers and pulses (12):** the thermal, heavy-tailed (no g2 while its moments are not finite), amplitude- and
    phase-squeezed (the 1σ ellipse of the quadratures about the mean, against the vacuum circle) and pump–probe
    drivers, the bicircular driver (its rosette, at equal aspect), `Sin2Pulse`, `PlaneWavePulse`, `DepletedDriver`
    and `CorrelationSetup`. A driver that holds no wavelength, intensity or duration prints none and says they are
    set at run time.
  - **Media and targets (29):** the TDSE atoms (the 1D atom's own computed Ip), SBE, Bloch, semiconductor, Mott,
    SSH (drawn from its own positions and bonds, with its edge states), plasma, response-table, nanotip, gas and
    capillary, crystal, thin-film (composite, Lorentz-pole, layered: drawn to scale), QED-HHG (with the atom they
    hold) and BSV-driven media, and the rate table (a card only).
  - **Detectors (24):** click, PNR, EMCCD, XUV and the response models (with their calibration requirements), the
    pixel grids and camera models (with their grids beside them), event- and frame-based coincidence (the window
    drawn to scale), confusion matrices, the POVMs by name (`clicks[n]` as one glyph and a badge), the spectrometer
    detector and response, the quantum pulse gate and the detector dynamics.
  - **Modes and channels (8)** and **sources and interactions (14)**: Gaussian channels (their class, physicality
    margin and X|Y), Kraus, component, stochastic and heralded channels, efficiency and jitter channels, PINEM and
    free-electron cats, nuclear cavities, chaotic sources, field objects, kernel sources (their capability and
    regime), pair sources (two outputs), the hybrid sources, four-wave mixing and matter-wave twin beams.
  - **Specs** (`viz.Spec`, `viz.register_spec`): most cards are declared, not written, naming the class by dotted
    path, the fields printed, the values computed with the object's own calls (a small grammar, refused at
    registration otherwise), the inset (at most 400 points, images block-averaged to 64 × 64 cells), the roles in a
    setup and an example. A parameter outside the regime the object's `capability()` states gets a caution. Objects
    that satisfy the source protocol (`plugins.SourceProtocol`) draw as a generic source card.
  - **Function-backed sources** (`viz.sources.pdc`, `xray_pairs`, `fel`): the three sources the library models with
    functions (`bsv_source.schmidt_spectrum`, `xray_qo.xray_pair_source`, `xray_qo.fel_photon_statistics`), called
    once when the element is made, with the defaults read from the function's signature.
  - **The coverage map** (`viz.coverage()`): a decision for each of the 162 classes exported by layers 1–3: 87 drawn
    by their cards, 3 through a plugin protocol, 37 by stage 3 (states and models), 18 by stage 4 (results), 7
    printed on the card of the class that holds them, 10 not drawn, each with its reason. A class exported later
    without a decision fails `tests/test_viz_coverage.py`, and drawing a class of a later stage raises `NotDrawable`
    naming the stage and the view.
- **Setups** (`viz.setup`, `viz.arm`, `viz.Setup`, `viz.SetupError`): beam paths of library objects, function-backed
  sources and optics, with arms after two-output elements, rejoining at the next splitter, merges, signal lines from
  detectors to coincidence electronics, a U-turn for paths longer than eight elements, and beam roles (`driver`,
  `field2`, `harmonic`, `electron`, `quantum`, `signal`) propagated from what each element takes and gives and drawn
  as parallel lines. `validate()` names the elements and roles of a configuration that cannot exist (a detector that
  receives nothing it detects, a card-only object in a path, an arm list after one output, more than two arms, a
  tuple of inputs at the end, a signal element after no detector). A setup is a drawing: it runs nothing. 500 seeded
  random setups validate with no overlapping label.
- **What the library does not model** (`viz.optics`): twenty constructors (focus, lenses, mirrors, splitters,
  dichroics, filters, delay stages, waveplates, polarizers, gratings, prisms, fibres, cavities, SLMs, photodiodes,
  beam dumps and any other element), drawn grey, every parameter marked °, the legend saying so.
- **Scenarios** (`Scenario.draw()`, `Scenario.scene()`, `viz.scenario_scene`, `Scenario.preset`, `Kind.implemented`,
  `scenario.kind_table`): a scenario drawn from its plain data, never built: driver, target in its medium, detector
  (a dashed placeholder where none is stated), conditions table, and the marks of its preset's notes (stated,
  assumed, derived, unstated) with the notes as numbered footnotes (146 over the ten presets). A preset remembers its
  name (`scenario.preset`, no part of `to_dict`, the fingerprint or equality); a value changed after a preset loses
  its note.
- **Setups from results**: `run_experiment` adds `result["inputs"]`, after `validity`, to its result dict and to the
  `extra` of typed results: the driver and the medium as plain descriptions, the mean field, frequency, number of
  samples, mode, damage policy, estimator and the medium's keyword arguments. `serialization.describe_element`, `element_from_description` and `plain`
  describe and rebuild elements; the rebuild takes only the library's classes with a card and the helper classes
  printed on their cards (and, as nested values, classes of the physics namespaces), checks the path before
  importing anything, and refuses opaque parameters, naming them. `viz.setup_of(result)` draws the run's setup with
  its intensity and wavelength on the driver; an element it cannot rebuild is a placeholder naming its class and
  its opaque parameters; a result made before 2.31.0 says it has no inputs record.
- **The schematics**: the fourteen setup-type names of `show_schematic` (`viz.legacy`) are redrawn as setups,
  faithful to the old drawings, with library objects where the library models the element and captions naming the
  functions that compute the technique; `list_schematics()` marks them; the ten mechanism-type drawings wait for
  stage 3. `tools/viz_legacy_review.py` writes the old–new review sheet.
- **Rendering and layout**: the title and the lines under a drawing widen its figure instead of being cut; the axes
  title names the figure; footnotes in two columns; looks for elements not modelled and placeholders; groups (a
  cavity's dashed frame); in a setup, an element reached by a beam going up or down sits beside it, the beam turning
  once into its input. `viz.plots` imports `qed` and `states` on use, so that `import ultrafastq.viz` imports no
  other namespace of the library.
- **`utils.omega_au_to_wavelength_nm`**, the inverse of `wavelength_nm_to_omega_au`. The scenario's own helpers keep
  their constant (decision 8 of the plan: their values feed scenario fingerprints); the two agree to 3 × 10⁻¹⁰.
- **Baselines and tools**: 23 new baselines (eight contact sheets of the cards, the ten preset drawings, two sheets
  of the redrawn schematics and the three setups of the plan; 34 in all), recorded under `stage2` in
  `tests/data/viz/BASELINES.json`, with the eleven of stage 1 unchanged; `tools/viz_baselines.py --stage 2`;
  `docs/visual_language.md` gains the beam roles, the optics, "Drawing a setup" and the coverage map. Seven new test
  files (112 tests, 50 s). The stage-2 modules are typed strictly.
- **Found by the cards** (fixed):
  - `media.TDSEAtom1D` built a NaN at the first grid point of its absorbing mask for 72 of 200 random choices of
    `x_max` and `mask_fraction` (rounding put the cosine a hair below zero before its eighth root), and the NaN
    spread through the wavefunction; the mask is clipped at zero (the defaults were not affected). It also keeps
    `soft_core_a`, `x_max`, `n_x` and `mask_fraction` as given.
  - `xray_qo.fel_photon_statistics` returned a photon-number law truncated by `n_max` without saying so (its g2 then
    differed from the theory's); it refuses a cutoff that keeps less than 1 − 10⁻⁶ of the law and names the cutoff
    needed.
  - `atom_optics.FourWaveMixingSource.intensity_difference_squeezing_db` divided by zero for a noise-reduction factor
    of zero; it returns −∞ dB.
  - `EMCCDModel`'s card printed its default readout noise as set; `ReadoutNoise()` is marked default.
- **Records**: six records were recomputed, every stored value unchanged bit for bit: `tdse3d_hydrogen` (it runs
  `run_experiment`), `engines_numerics`, `engines_source`, `engines_response_table` and `engines_sources_protocol` (they
  build `TDSEAtom1D`) and `mccormick2007` (the four-wave mixing source). The 148 tutorials were executed again with
  this release; the visualization tutorial (notebook 0.15) gains a section on the visual layer (a card, a setup, the
  setup of a run, a scenario drawing).
- **Deviations from the plan**: the scenario's wavelength helpers keep their constant (above); merges at an element
  other than a splitter enter from the left and from below at right angles; booleans print as True and False; the
  sheets of cards are tiled images (stage 1's size budgets apply to single figures); a nested value of a description
  may also be a helper class of a physics namespace (a 3D atom's potential).

## [2.30.0] — 2026-11-06

The visual layer, stage 1 of six: the foundation every later figure is made of. Its BSV card found a defect in the
intensity laws of the thermal and BSV drivers, fixed here: nine records recomputed and seven checks moved, none of
them across its verdict.

- **Visual layer, stage 1** (`ultrafastq.viz`, experimental): a visual language (`viz.style`, three themes), a scene
  model (`viz.Scene`), 60 glyphs (`viz.list_glyphs`), one entry point (`viz.draw`) with an adapter registry, protocol
  fallbacks and a plugin hook, renderers to matplotlib, SVG and PNG, and notebook display (`viz.notebook`). Five
  objects draw as cards: `CoherentDriver`, `BSVDriver`, `GasJet`, `Spectrometer`, `GaussianState`. Every number a card
  prints is read from its object or computed by a named library call. `viz.plots` and `viz.schematics` import
  matplotlib lazily. 26 public names join `viz` in the experimental tier; the new modules are typed strictly.
  - **Style** (`viz.style`): colour tokens with roles on the Okabe-Ito palette, each role with a second cue (a line
    style, marks, a hatch, an icon and a word); the notebook, paper and dark themes with their type scale (8, 9, 10.5
    pt; paper 7, 7.5, 8.5) and line weights; `viz.style()` applies a theme from matplotlib's defaults, so that a
    notebook's global rcParams never reach a viz figure, and restores everything on exit. The six field and particle
    colours differ by ΔE76 >= 25, and >= 15 under simulated protanopia, deuteranopia and tritanopia (Machado et al.
    2009, matrices checked against the authors' table), in both the light and the dark tokens; the dark tokens of the
    plan failed this (electron and optic 15.3 apart, 10.5 under tritanopia) and were moved in lightness only.
  - **Scenes** (`viz.Scene`, `Element`, `Beam`, `Label`, `Inset`, `Port`): frozen data with an exact JSON round trip,
    arrays included; every label keeps its value, unit, source and provenance (set, default, computed, stated,
    assumed, derived, unstated), and `validate()` enforces the plan's seven rules.
  - **Layout** (`viz.layout_beamline`, `viz.layout_grid`, `viz.place_labels`): beamlines in beam order with branches
    at ±90° and merges at the longer path, orthogonal beam routes, panel grids, and label placement measured with the
    renderer that draws it (eight positions, stacking, then a spiral with leaders that cross no label). The elements
    fix a figure's scale and a label that sticks out widens the figure, so placement runs once: 500 seeded random
    beamlines have no overlapping label, nothing outside the figure and no type under 8 pt (7 pt in paper).
  - **Glyphs** (`viz.glyph`, `viz.list_glyphs`, `viz.glyph_info`): 60 in five families (10 sources, 16 optics, 12
    targets, 12 detectors, 10 fields and particles), drawn from theme tokens only by one transform, with ports on the
    box and drawn extents within 5 % of the declared box. A drawn angle is named `tilt`, `direction` or
    `orientation`, since `angle` rotates the whole glyph.
  - **Dispatch** (`viz.draw`, `viz.register_adapter`, `viz.adapter_for`, `viz.NotDrawable`): adapters found along the
    class hierarchy and registered by class or dotted path, so that registering a card imports nothing and the new
    modules import no other library namespace, and no matplotlib, when they load; generic cards for objects that
    satisfy the driver, medium and detector protocols of
    `ultrafastq.plugins`; a plugin registers adapters in the `register` function its entry point already names.
  - **Cards** (`viz.card`): the glyph, the table of fields (marked set or default against the class signature,
    never calling an attribute), computed values each with its call, notes of what the object does not hold, and an
    inset of the object's defining law, 6.4 in wide in the notebook theme; when three columns do not fit (the paper
    theme's 3.4 in) the inset moves under the table. The GasJet card shows its own rate model's rate (refusing, in a
    note, a hydrogen-only model with another Ip, as the medium itself does), the Spectrometer card its own `apply`.
  - **Rendering** (`viz.render`, `viz.to_svg`, `viz.to_png`, `viz.notebook`): figures built outside pyplot (a
    `VizFigure` that keeps its scene, theme and record), the same bytes for the same scene, SVG text kept as text
    with a sans-serif fallback after DejaVu Sans, compact SVG by default (path data rounded to two decimals of a
    point: 13-30 % smaller on the baselines, and in Chromium at most 0.05 % of pixels move by more than 32 grey
    levels), element tags (`element:<id>`), and notebook formatters
    that show an object's card or a viz figure once as SVG, with its record in the output's metadata (checked in a
    Jupyter kernel). Parts planned for later stages that the foundation needs were built in now: the theme's isolation
    from global rcParams, `VizFigure` and its formatters, compact SVG and the font fallback (stage 5), element tags
    (stage 4), the dotted-path registry with `registered_by` and examples, and the `derived` mark (stages 2 and 6).
  - **Baselines and tools:** eleven baseline images in `tests/data/viz` (two glyph sheets, five cards, four layouts),
    recorded with their SHA-256 and environment in `BASELINES.json`; `tools/viz_baselines.py` checks them and
    rewrites them only with `--update --reason`, logging each change in `tests/data/viz/CHANGES.md`;
    `tools/gen_visual_language.py` writes `docs/visual_language.md` (linked under the guide) and the glyph sheets,
    and `--check` holds them to the code.
- **Found by the BSV card** (fixed): `drivers.ThermalDriver` and `drivers.BSVDriver` tabulate their intensity law on E
  = √I and dropped the point E = 0 before normalizing, so that the mass below the first grid point (0.6 % for an
  exponential law: thermal light, two-mode BSV and one arm of a twin beam; 0.2 % for one-mode BSV) was spread over
  every other intensity. `amplitude_distribution(E0)` had a mean intensity 0.6 % above E0² and a g2 0.6 % low, which
  the card printed (1.987 for M = 2), and the CDF-stratified ensemble nodes leaned toward the bright shots. The point
  stays now, with P_E(0) = 0, or 2/√(πθ) for one mode, so that ⟨I⟩ = E0² within 1e-5 for these laws (1e-4 for four
  modes) and g2 lies within 0.05 % of 1 + 2/M (the law is cut at 12⟨I⟩); the card prints 1.999. The existing tests
  allowed 6 % on the mean intensity; a new one allows 2e-4. Of the nine records that read the two drivers, seven
  checks moved: the thermal driver's linearity ratio of the cutoff transduction 1.065 -> 0.999
  (`cutoff_fluctuations2026`, now at its ideal value), the needle tip's shot-averaged cutoff exponent 0.70 -> 0.73
  (`heimerl2025`, against the measured 0.65 ± 0.2; its node sweep, 0.82, 0.73 and 0.77 at 64, 128 and 256 nodes, is
  now computed by the record rather than quoted), the post-selected cutoffs 22.2, 47.5, 77.5 -> 21.9, 47.3, 77.2 eV
  and the edge sharpness ratio 4.29 -> 4.32 (`heimerl2025`), and three by less than 1e-3 (`jiang2026`,
  `riveradean2026`). Stored results of the cluster and the expensive rules keep the library version that produced
  them, as before.
- **Fixed:** `tests/test_viz.py` failed to collect without matplotlib (pytest exit 2); it is skipped there.
- **Found by the release's test tier** (fixed): the extras name what the layer imports (`viz` adds Pillow, which
  reads the baselines' PNGs, and `notebooks` IPython), and the test of optional imports counts an import under
  `if TYPE_CHECKING:` as guarded, since it never runs; `viz.testing`'s path to the baselines of a checkout is
  registered in `release.REPOSITORY_PATHS`; the visual-language page links its glyph sheets as SVG files (the `.*` of
  Sphinx did not render on GitHub and failed the link check).
- **Tests:** six new test files for the visual layer (126 tests; `tests/test_viz.py` is unchanged and its 23 tests
  pass): the colour roles under simulated colour-blindness, the scene model's round trip and rules, label placement
  on seeded random beamlines (25 by default; 500 were run for this release), the 60 glyphs' boxes and ports,
  dispatch, the five cards against their objects, rendering, and the 11 baselines. The modules of the layer import no
  other library namespace and no matplotlib when they load (a test reads their imports); a card imports what it reads
  inside its function (six function-level edges, all downward; the plan had expected none). The notebook formatters
  were checked in a Jupyter kernel. The full tier on this release: 2965 passed and 14 skipped (JAX 7, Snakemake 6,
  Strawberry Fields 1: packages this machine lacks), and every record recomputed bit for bit.

## [2.29.0] — 2026-11-06

The tutorials rebuilt from scratch: eleven chapters of executed notebooks that teach the library by worked examples,
with the seven direction showcases among them. Writing them was a test of every module they touch: each defect found
was fixed, or, where it could not be, the function now refuses or flags the case and `docs/capabilities.md` states the
limit, so that no notebook presents a feature beyond what works.

- **Tutorials** (`tutorials/`, new): 148 notebooks in eleven chapters, 5-15 each: 0 fundamentals and basics, 1 bright
  squeezed vacuum, 2 quantum high-harmonic generation, 3 attosecond quantum optics, 4 solids and quantum materials, 5
  propagation and decoherence, 6 strong-field quantum optics, 7 detection, inference and evidence, 8 free-electron and
  X-ray optics, 9 structured and chiral fields, 10 atoms and molecules. Each is written as a percent-format source
  (`tutorials/_sources/<chapter>/`, ordered by the chapter's `chapter.toml`) and built by `tools/build_tutorials.py`
  (new): executed with the release in a scratch directory, with a header (title, chapter, version) and links to the
  neighbours, and its metadata (chapter, showcase, runtime). Every notebook ends with a cell of checks against closed
  forms, records or stored certificates ("All checks passed"), runs within its time budget, uses only the public API
  and is seeded. The direction showcases C1-C7 (2.14, 2.15, 6.12, 4.12, 10.15, 5.11, 3.13) run their question from a
  preset to the certified answer and reproduce the stored certificate. `tests/test_tutorials.py` (new) holds the
  chapters, the notebooks, the indexes and the showcases to their sources; `benchmarks.evidence_gates.showcase_notebooks`
  reads the flagship notebook of a direction from the tutorials' metadata. The notebooks of `examples/` and the
  earlier `tutorials/*.ipynb` are removed with their builders (`docs/build_flagship_notebooks.py`,
  `tools/build_new_notebooks_*.py`, `tools/append_sections.py`, `tools/nbbuild.py`) and tests; the reproduction rule
  `flagship_notebooks` runs `tools/build_tutorials.py --showcases`.
- **Attosecond pulse trains** (fixed): `atto_interferometry.attosecond_trains.shot_train` cut every burst with a fixed
  window, [-0.1, 1.1] pi/omega, while the short-trajectory bursts of argon H13-H25 at 1.5e14 W/cm^2 are emitted
  1193-1628 as after the crest: the timing (633 as), the width (1467 as, the window itself) and the certified jitter
  (119.1 as) were set by the window's end. The window is now one period of the train centred on the burst's
  intensity-weighted emission time (new key `window`): timing 1422 as, FWHM 184 as (Fourier limit 170 as); the C7
  jitter is 131.8 as for one mode (100.2 and 68.7 as for 4 and 16), converged from about 100 shots, and stronger shots
  give earlier bursts. The C7 certificate is recomputed (131.77 as at 384 shots, 133.03 at 768), the flat-plateau block of
  `c7_depleted_trains.json` recomputed (131.8 as, FWHM 200 as), and prediction 550a5151 is superseded by
  295646af (133.2 as at 768 shots) with that reason. `comb_timing_jitter` divided the phase spread by |beta|
  instead of sqrt 2 |beta|; `displaced_parity_reconstruction` took the parity as (pi/2) W instead of pi W;
  `stochastic_ata`'s train period took a sidelobe of the autocorrelation; `four_family_interferometer`'s phase curve was
  constant; `harmonic_quantum_state` defaults to a weak action coupling (0.05), where its anchors hold;
  `attosecond_hom` is linear in the delay; `classical_noise_trace` has the sign theta = omega tau - phi; `kraken_invert`
  reports its purity bias; `heralded_xuv_photon` describes the heralded state.
- **Solids** (fixed): `solids.SolidResponse` computed the harmonic amplitudes with a boundary term, a static final
  polarization that radiated at every order, so the intraband spectrum of ZnO never ended. The amplitudes are now
  `int j e^{-i Omega t} dt / (i Omega)` with a field-free decay after the pulse (`free_decay`, ln(1e6) T2), matching a
  four-cycle free reference to 6e-7. ZnO's single-shot spectrum ends at H19-H32 (H29.1 at 0.6 V/A, near the maximum-gap
  order H31; before: no end within 61 orders); record `solids_c4`'s comparison with Ghimire et al. 2011 still fails, by
  0.1 order of its H21-H29 criterion. The C4 certificate moves from 0.7561 to 0.7564 (`share_total` 0.31 -> 0.72); the
  stored c4_saturation data are recomputed; cluster round 8's zone-averaged comparison, computed with the old
  amplitudes, is superseded (class `superseded`), and its midfield spectra stay a stored result (`reproduce.toml`).
  `applications.fluctuation_response_linear` expands to fourth order along each quadrature with a validity flag and
  honours `theta` (the sigma^2 term alone left the variance and g2 off by up to 20 %); `supercell_jitter_ensemble`'s
  correlated jitter uses `solids.supercell.periodic_gaussian_correlation` (positive semi-definite; the folded kernel
  was not); `TightBinding` checks t(-R) = t(R)^dagger exactly; `wannier_equation`'s sparse solver restarts LOBPCG until
  every residual is below 1e-7.
- **Quantum HHG** (fixed): the quantum non-Gaussianity boundary of `hhg_click_statistics` was the hull of a coarse
  grid, up to 1.5e-3 below the true boundary, so pure Gaussian states were certified QNG at 8.6-18.5 dB; it is now the
  closed form of displaced squeezed states, and the depth of the ideal photon is open-ended (`theidel2026/qng_witnessed`
  5.176 -> 4.941 dB). `qhhg.cutoff_slope` is a least-squares fit over +-20 % with its standard error (argon 18.34 +-
  0.11 against the bound 18.335; hydrogen 10.49 +- 1.16); `cutoff_variance` takes the slope over the driver's own range
  and reports a driver narrower than one knee step as unresolved; the check `linear_transduction_flag` is renamed
  `linear_transduction_holds_above_one_knee_step`. `joint_harmonic_state` and `harmonic_mode_squeezing` refuse pair
  amplitudes above one (a silent cap at r = 3 is gone); `run_experiment` flags an end at the top of the computed range
  (`cutoff_at_range_end`) and a knee at a boundary of the fitted orders (`cutoff_knee_at_boundary`).
- **Bright squeezed vacuum** (fixed): fractional mode numbers (`temporal_mode_layout`); the twin-beam arm of
  `gaussian_state` is thermal; `gain_normalization="dominant"` (records sharapova2020, thekkadath2024, horoshko2019
  move); `beamlike_enhancement` is one for matched acceptance; `beamlike_jsa` used numpy's normalized sinc, a crystal pi
  times longer than elsewhere in `bsv_source`; `husimi_s_shape` judges the S by R^2 (the Kerr S of the mean-field model
  lies at gamma<I> 0.02-0.1); `fixed_shape_error`; `sample_verdict` tells power laws from stretched exponentials.
- **Strong-field quantum optics** (fixed): the 1D TDSE's photoelectron spectra by the mask method (Volkov amplitudes
  of the absorbed pieces, coherent; the rescattering plateau now ends within 3 % of 10.007 U_p + 0.538 I_p);
  `harmonic_phase_derivative` unwrapped against the action's slope; `harmonic_phase_coherence` counts shots beyond the
  cutoff and integrates the phase without aliasing; `PlasmaFWM.log_negativity` is the negativity of its own pair state
  (Eq. 25 of the paper is not); QADK is evaluated inside its stated domain (record jiang2026), and the theory and the
  measurement are attributed to Fang, Sun, He & Liu (PRL 130, 253201) and Jiang, Pan, ..., Wu (Nature 654, 356);
  `compound_electron_distribution` gives exact moments with a completeness flag; the nanotip cutoff exponent is read at
  Heimerl's 5 % cut-off of the shot-averaged spectra (record heimerl2025: 0.70 against the measured 0.65 +- 0.2);
  `coulomb_quantum_orbits(seed_check=True)` flags momenta whose orbits change on a finer seed grid.
- **Propagation and decoherence** (fixed): the random-phase channels (`channels.fibre`, `ionization_gated_channel`)
  take `numerics.gaussian_phase_nodes` (new: Gauss-Hermite, or the wrapped-normal Gauss rule for broad phases), exact
  for the phase averages at any node count (the CDF midpoints understated the variance by 7.6 % at 16 nodes; record
  shelby1986 0.4827 -> 0.4939, the closed form); `ensembles.fluctuating_channel` takes `ensembles.gauss_nodes` (new)
  by default; `thin_slab_propagator` gains `field_at_z`; the UPPE's self-phase-modulation deficit in argon is explained
  (third-harmonic feedback, self-steepening, dispersion).
- **Detection, inference and evidence** (fixed): `POVM.fisher` includes the cell area of 2D outcomes (heterodyne 4.5,
  not 450); `certify_against_calibration` certifies falsely at 0.048 of nominal 0.05 (0.088 before);
  `measure.g2_inequality`, `photon_statistics` and `electron_photon_correlation` no longer let round-off decide
  "nonclassical" or "antibunched"; `shots_to_certify_antibunching` uses the variance of the g2 estimator, which grows as
  1/mu^2 at low flux (g2 = 0.5: 1387 shots instead of 307 at mu = 0.1, 4 instead of 31 at mu = 1); `reconstruct_povm`
  refuses a probe set that cannot identify the detector; the co-kriging search for rho finds the maximum of the profile
  likelihood (a grid swept both ways, coordinate descent and Brent, the discrepancy's variance profiled and its fit
  started eight times; the search of 2.28.0 stopped at rho = 41.8 on K9's data, the maximum is 32.0), and at that
  maximum record emulators_k9's co-kriged average lies 3.3 standard deviations from the direct average (1.4 at 41.8):
  six TDSE points do not resolve the discrepancy, so the stated error, which takes rho and the kernel as known, is too
  small (60 % coverage over 40 other six-point designs, 90 % at twelve); the check is a recorded failure (a finding) and
  `uq.emulators` documents the limit; `uq.Budget` keeps contributions of kind "detector"; `register_prediction` handles
  a question outside the registry; BCa bootstrap intervals, with the coverage of the percentile ones stated;
  `phase_qfi_lossy` optimizes the squeezing orientation; `discrete_modulation_rate` refuses outside its regime.
  `certify_eos` takes its critical value from the distribution of the vacuum field's statistic (false certification
  0.048-0.052 at nominal 0.05, where the normal approximation gave 0.056-0.081; record detector_metrology 0.0573 ->
  0.0497), `eos_certification_budget` uses that test and the dilution by classical noise, and `sample_eos_run` returns
  its dark and reference pulses.
- **Free electrons and X-rays** (fixed): one electron crossing an empty mode leaves exact Poisson light (record
  arend2025, check renamed `unheralded_light_is_poissonian`); `nuclear_eit_spectrum` is a Lambda scheme with a control
  coupling, and its checks move to the new record rohlsberger2012 (Röhlsberger, Wille, Schlage & Sahoo, Nature 482, 199
  (2012)); record heeg2021 is removed, since nothing in the library models that experiment (`MOVED_CHECKS` keeps the
  stored suites of earlier releases loadable); PINEM tomography by FISTA with a simplex PSD projection;
  `seeded_vs_sase` (check renamed `seeded_contrast_is_below_sase`); the X-ray pair source's Fano factor with the idler
  efficiency; `reconstruct_density_matrix` converges (it cycled between two branches and ignored the truncated
  ladder), stops at its tolerance and warns when the data do not determine the state (record jeng2025 0.99838 ->
  0.99999994, check renamed `phase_resolved_spectra_single_out_the_pure_comb`); `PINEMSource.exact_joint` is one
  matrix exponential (73-266 times faster); the truncation guard of the heralded-light statistics bounds the moments.
- **Structured and chiral fields** (fixed): `symmetry.symmetry_from_field` is an exact lattice engine (co-rotating
  colours, linear omega + 2 omega, common factors, crystals); `dynamical_symmetry_group` builds its candidates once
  (3.5 s -> 48 ms); the synthetic chiral field is Ayuso et al.'s non-planar model, with a complex pseudoscalar and a
  true mirror pair (record ayuso2019 moves; check renamed
  `the_field_pseudoscalar_needs_an_elliptical_two_colour_field`);
  `rotational_average["monte_carlo"]` is chi/6; `certified_dimension` uses the two-basis fidelity bound;
  `bicircular_quantum_lines` places the leak lines one fluctuation photon from the classical rules.
- **Atoms and molecules** (fixed): `TDCASSCF.propagate` refuses an unstable step by name; the costs of TD-CASSCF and of
  the length-gauge tSURFF are stated; `spectrum_cutoff(method="knee")` states its domain.
- **Fundamentals** (fixed): the Gaussian-to-Fock conversion judges truncation by the tail weight; `StateProtocol` is
  implemented by the Gaussian and hybrid states; `ensemble_convergence` reads the end against a fixed band, with a
  tolerance; typed results carry their validity; channel capacity bounds per mode; the router plans over the engine
  that computes; `ask` keeps None defaults; a plugin's test evidence is located and run (a missing test is not PASS);
  YAML 1.2 floats in recipes.
- **Found by the release's test tier** (fixed): `tools/typing_gate.py` checks against the Python floor of the installed
  NumPy and SciPy where it lies above 3.10 (NumPy 2.5's stubs use the type statement of Python 3.12, which mypy refuses
  for 3.10, so the gate stopped before the library's code); the four errors it then found are fixed (`uq.emulators`: two
  optional values narrowed and a list's type argument; `manybody.tdcis`: an index that NumPy 2.5's stub of `ufunc.at`
  does not describe), and the seven records that run this code give their stored values bit for bit. The blocks of final
  momenta of `sfa_photoelectron_amplitudes` (`chunk`) give the unblocked amplitudes to rounding, not to the last bit, on
  a CPU with AVX-512 (up to 7e-15 of the largest amplitude here), as the docstring and its test now say.
  `docs/independent_codes.md` names the installed PySCF (2.15.0).
- **Documented limits** (`docs/capabilities.md`, new table): the `ensemble_cutoff` question's shot quadrature at its
  default, the experiment layer's default node scheme for heavy tails, `CylindricalHarmonicQED`,
  `StochasticChannel.mean_channel`, the time step of `evolve_trajectories`, the control coupling of nuclear EIT, the
  cost of TD-CASSCF, slow electrons in the Coulomb orbits, the knee's domain, the knee of few-node ensembles, the
  perturbative route of the forbidden harmonics beyond its expansion range and `two_centre_minimum` away from its preset.
- **Citations:** the authors of PRL 130, 253201 and of Nature 654, 356 are corrected in the README, the bibliography and
  the provenance registry; arXiv:2511.18362 is registered.
- **Files** are read through handles that are closed (no ResourceWarning).
- **The validation suite** was stored again: 244 records, 125 computed with this release; of the 1447 checks 1385 equal
  their stored values bit for bit and 27 within the tolerances, and 35 changed with the fixes above (records
  cutoff_fluctuations2026, perez2015, theidel2026, rasputnyi2026, sharapova2020, thekkadath2024, jiang2026, heimerl2025,
  rohlsberger2012, detector_metrology, solids_c4, attosecond_c7, gorobtsov2018, shelby1986, ayuso2019, jeng2025,
  arend2025, fang2026cvtomography, oberender2026 and emulators_k9; independent_codes and engines_manybody at
  round-off); one verdict changed, the co-kriging average of emulators_k9. 1347 checks pass; the 100 others are the
  recorded failures, each with its class (`docs/capabilities.md`: one finding of cluster round 8 is now superseded, and
  the co-kriging check is a new finding).
- **Evidence snapshot** `docs/evidence/snapshot_2.29.0.json` against 2.28.0: 7 checks added and 7 removed (the renamed
  checks, and heeg2021's two moved to rohlsberger2012); prediction 295646af added and 550a5151 superseded; one check
  status changed (`emulators_k9/cokriging_average_within_two_sigma`, passed -> failed); 30 values changed beyond the
  rounding level; 4 claims changed (`claim:c4_share` 0.7561 -> 0.7564, `claim:c7_jitter` 119.1 -> 131.8,
  `claim:c7_jitter_prediction` 119.9 -> 133.2, `claim:n_known_failures` 99 -> 100).
- **Tests:** `tests/test_tutorials.py` (new) and regression tests for the fixes above. The full tier on this release:
  2838 passed and 14 skipped, each for an optional package this machine lacks (Snakemake 6, JAX 7, Strawberry Fields
  1; the six workflow tests pass with Snakemake 9.27.1 installed), and every record recomputed bit for bit.

## [2.28.0] — 2026-11-04

The code items of the pillar plans and of Phases A-C that needed no cluster, implemented; every recorded failure and
unconverged check classified (`benchmarks.failure_classes`, `docs/capabilities.md`), the fixable ones fixed, and the
capabilities that do not work taken off the feature lists. What still needs the cluster goes to its final round.

- **The QED propagators started from a ground state that was not stationary** (fixed): `qedhhg.harmonic_modes`,
  `single_mode`, `cylindrical`, `sources.atomic.grid_atom` and `open_systems.qed_adapter` propagated with the Fourier
  kinetic energy and the self-energy of every mode but started from the finite-difference ground state with one mode's
  self-energy, so the electron radiated without a drive: at 1e8 W/cm^2 H5 held 3.2e-10 photons, 4 % of its driven value
  at 1e14. `qedhhg.atoms.ModelAtom.ground_state(kinetic="spectral", self_energy_modes=N)` is the propagators' own ground
  state: 7.9e-17 photons without a drive. With it the Cauchy-Schwarz violation between harmonics of de la Peña et al.
  (2026) is not reproduced: R stays below one at every intensity and converged cutoff (record
  `delapena2026entanglement`, a recorded finding; its checks renamed to what they measure).
- **B7, many quantized modes as a matrix product state** (`qedhhg.mode_chain.MultimodeQEDChain`): the star of harmonic
  modes mapped to a chain (Lanczos, exact to 6.7e-16 for 32 modes), the electron's states and the chain's modes as one
  MPS, two-site TDVP (`tensornet`), per-mode Fock cutoffs, the photon state given the electron's ground state and traced
  over it, two-photon correlations (`tensornet.correlation_matrix`, `apply_local_sum`). Checks (record
  `qed_mode_chain_b7`): the MPS without truncation is the dense chain (1.8e-7 at Fock cutoffs 2-4), TDVP is of second
  order in the step (the successive changes shrink 3.8-4.0-fold), the chain's photon numbers approach the star's as the
  cutoff grows (6.4e-4, 2.3e-4, 1.3e-4 at cutoffs 2-4, against the stated 1e-4: cutoffs 5 and 6 in the final round,
  F2-9), two modes reproduce `harmonic_modes` (G within 0.25 %), weak coupling gives the
  classical current (the deviation falls as s^2: 0.89, 0.22, 0.054 % at s = 0.2, 0.1, 0.05), sixteen modes (H3-H33)
  converge in the bond dimension (2.5e-3 between 16 and 32) and act back on the electron at the model's coupling (+62 %
  in H3's coherent photons).
- **The 3D TDSE** (B1.4, B1.6, B1.7; record `tdse3d_extras_b1`): the velocity-gauge kernel shares the even sub-steps'
  rotations and Cholesky factor, bit for bit the kernel before it and 1.11 times faster single-threaded at l_max 60
  (17.3 against 19.1 ms per step; the length-gauge interaction takes 3.8 ms: the plan's aim, the velocity gauge at that
  cost, is not reached). `tdse3d.xp_batch.run_batch_xp`: the batch in array operations of any array namespace, its
  Crank-Nicolson systems by precomputed cyclic reduction (`PCRSolver`), equal to the numba batch within 1e-13 with
  numpy; the CuPy run is a task of the final cluster round. `tdse3d.polarized.TwoColourVectorPulse`: two colours of any
  frequency ratio and relative polarization; orthogonal omega-2omega fields obey the dynamical-symmetry selection rules
  (the leakage falls with the flat top), and a weak parallel second colour gives even harmonics of first order in its
  field (the odd response quadruples in power when it doubles: 3.995-3.998). BSV photoelectrons
  (`strong_field.photoelectron_spectra.photoelectron_quadrature`, `ati_peak_yields`, `electron_number_statistics`):
  the 3D TDSE on Gauss-gamma nodes of the BSV intensity; the two-photon peak is 2.988 times its coherent value (3 =
  <I^2>/<I>^2), the electron count bunched as (4K-1)!!/((2K-1)!!)^2 (11.585 against 35/3), converged to 1e-6 in the nodes.
  **Krypton has no SAE potential**: no parameters of the Tong-Lin form are published for it (Tong and Lin 2005 give H,
  He, Ne, Ar, Rb, Ne+ and Ar+); the scenario layer refuses a 3D run and the polarizable-core route no longer lists it.
  The Xe parameters of `tdse3d.TongLin` have that form but are not from that paper (their source is not traced): the
  attribution is corrected and Xe is checked by its level alone (1.5 mHa).
- **B5, the trajectory estimators** (`ensembles.estimators.sample_waveform_coefficients`): stratified importance and
  quasi-Monte Carlo importance draws, twin-beam statistics and unequal Schmidt weights (exact weights of the exponential
  tilt), the moments from the cumulants of weighted chi-square sums; unbiased (|z| < 2.9 over 24 estimates), the spread
  4-8 % of the reference method's; the equal-weight degenerate draws are those of release 2.27.0 bit for bit (record
  `trajectory_estimators_b5`). R7-4's target on round 7's cases with these draws: the final cluster round (F1-4).
- **A1.2, A2.2 with depletion, A3.1** (records `heralding_a12`, `positive_p_depletion_a22`, `detectors_a31`):
  `nongaussian.heralding` conditions the harmonic mixture on a count (any efficiency and counter response), a click or a
  quadrature of another harmonic or of the driver, against closed forms and against QuTiP (2.6e-7; 3.0e-13 through a
  realistic counter); the cycle-averaged ADK rate in the envelope intensity (1.3 % from the instantaneous ionization)
  continued to the positive-P fields, where squeezed vacuum has no average (the essential singularity at zero
  intensity), and the split-P route with depletion (converged to 3e-5); `povm` with crosstalk, saturation, resolution,
  homodyne mode mismatch and electronic noise against their closed forms.
- **C0.5, TDCIS in a field of any polarization** (`manybody.tdcis_vector.VectorTDCIS`): all (l, m) partial waves, the
  ion's dipole coupling and its monopole, the ion-photoelectron spin density matrix, its negativity and the largest
  CHSH value of its two-hole reductions (`ion_spin_entanglement`). A field along z is the m-conserving TDCIS (8.6e-15),
  the helicities are mirror images, and a circular field gives the 3D TDSE in all (l, m) (order 2.00 in the step;
  record `tdcis_vector_c05`). Argon in Ruberti et al.'s pulse at l_max 6 and 8 (angle- and energy-integrated, without
  the particle-hole coupling): the largest CHSH value 2.732 at both, the ionization 2.8e-7 and 3.0e-7, the negativity
  0.495, within the record's convergence rule; l_max 10-14 are a task of the final cluster round (F2-4), and RMT's
  relativistic inner region stays unavailable.
- **The ionic coherence probed by transient absorption** (`atto_interferometry.ionic_coherence`; record
  `ionic_coherence_ata`): the line strengths of a probe from the core shell into the ion's holes, their beats, and the
  degree of coherence from the two lines that share a core state (exact, 2e-16). TDCIS of krypton at 750 nm and
  1.5e14 W/cm^2 with the Coulomb coupling gives g = 0.633 (l_max 6) and 0.637 (l_max 10) against the measured 0.63
  (Goulielmakis et al. 2010; without the coupling 0.722); the populations' ratio is not converged (0.38 to 0.32): its
  converged value and the focal average go to the final cluster round.
- **Emulators** (PC-5, K9): `uq.GaussianProcess(transform="log")` emulates a positive output in its logarithm, with
  leave-one-out calibration (`loo_z`, `loo_scale`) and the lognormal quadrature in closed form; on the round's 3D TDSE
  designs it meets the direct quadrature within 1.10 standard deviations for all three designs and both observables
  (`pc5_log_gp_within_2sigma_all`), where the linear Gaussian process misses the H15-H25 yield by 2.2 % at 2.14 (its
  bias, not its variance).
- **SiH4, a vibronic-coupling model** (`manybody.vibronic`): the quadratic vibronic-coupling Hamiltonian (Jahn-Teller
  and non-adiabatic couplings) as an MPO (`tensornet.SumOfProductsMPO`), propagated by TDVP or densely, its harmonic
  limit the layer of `nuclear_motion` (9e-13), tetrahedral T2 states (`tetrahedral_t2_model`). Fitted to cluster task
  PC-9's EOM-CCSD scans, the Jahn-Teller constants of B and C are those of their common 2t2 hole (within 5 %, one
  sign), so the degenerate modes keep their coherence; the a1 stretch factorizes out exactly and alone decoheres B and
  C, at 40 fs (the measured: within 15 fs); the coherence peaks again at 51 fs (measured revival 40-55 fs). The measured
  decoherence needs the states the B-C model leaves out (B's population moves to the dark state A within 7 fs); PC-9's
  harmonic model decohered at 21.3 fs because two of its surfaces had come out with a negative curvature and moved
  freely (record `vibronic_sih4`). The eight degenerate modes together: the final cluster round.
- **Fixed failures:** the table sources meet the time-resolved ones within 0.66 % at every order with 32 phases (16
  phases: 4.6 and 5.5 % at H11 and H13; the error was the interpolation in the phase; `harmonic_sources_from_tables`
  passes). The stochastic Maxwell-Bloch equations at 64 times C12's coupling converge in the step:
  `simulate(..., brownian_steps=)` follows one noise path at every step count, and the photons change by 0.15 % from
  232 to 464 steps per interval (`strong_coupling_converges_in_the_step`). The Hermitian noise's excess for cascades
  of emitters is a property of the equations, not of the step (`maxwell_bloch_cascade_domain`). TD-CASSCF's norm
  balance (2.27.0) is rerun on the round's case in the final round.
- **What the stationary start changed in the stored results:** The sources protocol on the atom (Phase B's K4,
  recomputed): the connected kernel carries 10.5 and 18.7 % of the photons (98 and 99.7 % before, the spurious
  emission being all connected), still above the 1 % the ensemble route allows, so the chooser still excludes it; the
  check `ensemble_route_is_outside_its_domain_for_the_atoms_photons` now tests that rule, not the earlier "most of the
  photons" (above one half). De la Peña et al.'s squeezed driver (`delapena2025qed`): at the record's two-cycle
  settings phase squeezing raises the coherent yields (H7 2.90 times at s = 5, 0.68 before; Ehrenfest trajectories
  2.43), so its two checks of the reference's plateau drop fail there and wait for the reference's own nine-cycle
  settings in the final cluster round (F2-10). The per-step absorber of the QED models moves the semiclassical
  amplitudes by 2.6 % when the step is halved (12 % before; 0.4 % with the absorber of fixed strength per unit time).
  S5's comparison at fixed field (`expansion_routes_fixed_field`) and its partners still start from the earlier ground
  state: the reproduction manifest keeps them as a record of releases 2.24.0-2.26.0, and the final cluster round
  recomputes them (F4-1). The rows that the development tree computed carry the version 2.28.0 (they had 2.27.0's
  version string).
- **The final cluster round** (`docs/cluster_final.md`): twenty families (F1-1 to F6-1, with F2-10 for de la Peña et
  al.'s settings) with their checks stated before the runs; every action of the class "pending the final cluster round" names its family; the bundle
  `cluster_bundle_final` (workers, task lists, merge, environment check, operator prompt).
- **Failure classes** (`benchmarks.failure_classes`): every recorded failure and unconverged check has its class
  (pending the final cluster round, outside a model's documented domain, superseded, blocked by data their authors
  hold, the authors' decision) and its action; `docs/capabilities.md` (generated, `tools/gen_capabilities.py`) lists
  them with the inputs the library does not have; `tests/test_failure_classes.py` holds both to the suite.
- **Stored suites of earlier releases load with renamed checks** (fixed): `delapena2026entanglement`'s two checks
  renamed in this release made `ultrafastq suite status` and the comparison with release 2.27.0's suite raise a
  KeyError (a stored check without a class). `benchmarks.validation.RENAMED_CHECKS` maps the old names to the new: an
  old name takes its successor's metadata, and `reproduce.compare_suites` compares it under its current name (listed
  under `renamed`).
- **The consistency matrix:** cell `rzt-table-sources-thin-target` (item C0.4) reads the 32-phase table, as its record
  does, and is consistent (0.66 % at every order; 16 phases missed 5 % at H11 and H13): 96 cells over 52 levels, 56
  consistent, 17 documented, 19 inconsistent and 4 pending. The records `ionic_coherence_ata` and `vibronic_sih4`
  compare with measurements and are records of their papers (with their DOIs), not library records.
- **Independent codes:** comparison protocols for the two new QuTiP checks.
- **The validation suite** was stored again: 244 records, 244 computed with this release; 1362 of 1387 checks equal their stored values bit for bit, 25 changed (18 by the QED engines' stationary ground state: the de la Peña records, the atomic sources of C7 and of the sources protocol, the cylindrical electron and the open-QED check against QuTiP; one by the table sources' 32 phases; six at round-off: molecules_c5's four residuals, harmonic_state and theory_core), with five verdicts (R7-6's grid certificate superseded, de la Peña's Cauchy-Schwarz violation and squeezed plateau not reproduced at the records' settings, the table sources passing) and two checks renamed, 60 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.28.0.json` against 2.27.0: 62 checks added; 2 removed; check statuses changed (passed to failed 4, failed to passed 1); 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_heralding_mixture.py` (A1.2, A3.1), `tests/test_positive_p_depletion.py` (A2.2),
  `tests/test_completion_b.py` (B1, B5, B7, C0.5, PC-5, PC-7, the stationary ground states), `tests/test_vibronic.py`
  and `tests/test_failure_classes.py` (new).

## [2.27.0] — 2026-11-03

Phase C on the cluster (`docs/cluster_phase_c.md`; Princeton Della, library 2.25.0, returned 2026-11-03) integrated,
with the items of the pillar plans and of Phase C that waited for it: 573 task lines of the nine families PC-1 to PC-9
(572 complete), the builds of tRecX, Octopus 15.1 and SALMON 2.2.2 and their six TDDFT lines; 414 core-h. Every family
is re-analysed (`docs/phase_c_analysis.py`); the re-analysis reproduces the bundle's merge (every verdict, the values
within 7 × 10⁻⁷). Gate G3 stays open: neither tRecX's haCC (C16) nor the TDDFT codes (C17) returned a run.

- **C16 and C17** (PC-1, PC-2): tRecX was built but its haCC needs COLUMBUS data that are not public for He, N2 and CO;
  Octopus 15.1 and SALMON 2.2.2 rejected all six inputs of the library's runners. Both cells stay pending, carried by
  the round's checks. The library's side ran: N2 and CO converge in l_max (16 to 20: 0.47 % and 1.26 % in the yield),
  helium at l_max 4-8 does not (42 %); TDCIS and the 3D SAE differ by 1.2 dB (neon) and 6.9 dB (argon) at 27-82 eV.
- **tRecX's field** (`benchmarks.independent.external_outputs.trecx_laser_field`): tRecX writes the field to `Laser`
  as +dA/dt, the opposite sign of the library's E = -dA/dt (the operator's pulse check); the new reader recovers the
  library's pulse from tRecX's own file within 3.8 × 10⁻⁷, an XR check with its comparison protocol.
- **The TDDFT runners** (`benchmarks.independent.runners`): Octopus's inputs no longer write the obsolete `Units`
  (Octopus 14 and later stop on it); SALMON's box is a whole number of grid steps (`salmon_box`: 134 × 0.3 bohr for a
  sphere of 20) and its `nelec` the pseudopotential's valence (`pseudo_valence` reads `zion` from a psp8 file; 8 for the
  round's neon and argon), recorded in `run_meta.json`.
- **The nondipole share** (PC-3, C0.2): the four checks stated before the runs hold (the momentum balance within
  0.65 % at l_max 80; l_max 60 to 80 within 0.001 and 0.013; |m| <= 2 within 0.0003). The share is 0.032 at 800 nm and
  10¹⁴ W/cm² against the nondipole SFA's 0.224, rising with the intensity (-0.05 to 0.12 over 0.5-2 × 10¹⁴), 0.15 at
  1600 nm: `nondipole-3d-longitudinal` documented, converged.
- **TD-CASSCF** (PC-4): energies variational along the ladder (CAS(2,5) 6.1 mhartree above the exact); at ten ETD4 steps
  per 0.5 a.u. the norm rises above 1 by up to 7.3 × 10⁻⁵ with the absorber (recorded), the dipole converged in the
  step (5.3 × 10⁻⁵); CAS(2,9) did not finish within six days (the ladder not scored). `manybody.tdcasscf.TDCASSCF.propagate` closes the norm balance after every step (`norm_balance`, the default: C scaled to the norm before the step minus the norm the absorber removed, a Runge-Kutta quadrature of the absorption rate), so the norm never rises and 1 - norm is the absorbed norm (records `absorbed` and `norm_drift`); the cause was the ETD4 step's local error in the orbitals' overlap, which the Löwdin step turned into norm. `norm_balance=False` reproduces release 2.25.0. The orthonormality defect compares orbitals of the same m only (it reported about 1 for CAS with m = ±1), and a run can resume from checkpoints to the last bit (`checkpoint`, `checkpoint_every`, `restart`).
- **Emulators, time-bin chains** (PC-5, PC-6): on the 3D TDSE the polynomial chaos of 64 nodes meets the direct
  quadrature within 0.5 standard deviations; the Gaussian process misses the H15-H25 yield by 2.2 % at an error estimate
  of 1.0 % (recorded). TDVP on 64 bins converged between bond dimensions 32 and 64 within 3.8 × 10⁻⁹.
- **Stochastic Maxwell-Bloch** (PC-7): against the exact cascade of 4-7 emitters the Hermitian noise overestimates the
  photons by 5.2-7.5 % (the phenomenological by 60-71 %; recorded); at 64 times C12's coupling the integrator of
  release 2.25.0 gave NaN from its first step (recorded). `propagation.maxwell_bloch.simulate` now takes at least the steps of the explicit step's stability bound (the emitters' Rabi rotation in their own field, gamma (n + 10 sqrt n), and the decays: at most 2 radians per step; `substeps` is a minimum, the count used in the diagnostics): runs that met the bound are unchanged bit for bit, and × 64 runs with 29 steps per interval (finite, not converged). In the pumped inner-shell laser the spectrum
  widens with the gain (2.1 to 2.9 core-hole widths from gain 10 to 40) as the output shortens: no gain narrowing
  (recorded), saturation broadening and an output shorter than the pump, as predicted.
- **SiH4** (PC-9): EOM-CCSD's B-C beat at the equilibrium is 1.310 fs (aug-cc-pVDZ) and 1.458 fs (aug-cc-pVTZ), outside
  the measured 1.31-1.39 fs in both and bracketing it (recorded); the multimode harmonic model decoheres in 21.3 fs and
  does not revive within 80 fs (both predictions recorded as failed). `manybody.nuclear_motion.xy4_modes` and
  `degenerate_mode_groups` name an XY4 molecule's normal modes by symmetry: the round's Hessian puts the a1 stretch at
  index 8, where the bundle's task list took index 5.
- **PC-8**: not run (RMT's relativistic inner region needs R-matrix I, which needs its authors' password).
- **Data:** `docs/data/phase_c_cluster` (`docs/phase_c_extract.py`: the merge, the report, the measured task costs,
  the jobs, the commands and the raw extracts of every family, 3.7 MB); the deposit `cluster-phase-c-results` (the
  returned archive, 13.5 MB, staged).
- **Records:** `cluster_phase_c` (`benchmarks.records_phase_c_cluster`, 37 checks; 14 recorded failures); the reasons
  of C16's and C17's earlier checks name the round's outcome.
- **The model hierarchy:** 96 cells (55 consistent, 17 documented, 20 inconsistent, 4 pending);
  `nondipole-3d-longitudinal`, `molecular-channels-trecx` and `tddft-tdcis` carried by the round's checks.
- **Reproduction:** the rules `phase_c_analysis` (level 2) and `cluster_phase_c` (level 3); 113 rules.
- **Documents:** `docs/cluster_phase_c.md` (the results and what remains), the pillar status pages, the roadmap of
  Phase C, the package map.
- **The validation suite** was stored again: 234 records, 234 computed with this release; 1346 of 1350 checks equal their stored values bit for bit, 4 changed (the four of `molecules_c5`: PySCF's Dyson orbitals, a bound-free dipole, the orientation average and the rotatory strengths, at round-off up to 7.4 × 10⁻¹⁴, back to the values of releases 2.23.0 to 2.25.0; release 2.26.0 gives them on this machine's CPU as well), 37 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.27.0.json` against 2.26.0: 37 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_phase_c_cluster_integration.py` (new); `tests/test_external_outputs.py` (tRecX's laser file),
  `tests/test_runners.py` (the three corrected inputs, with the cluster's rejected ones), `tests/test_phase_c_p12.py`
  (the XY4 modes), `tests/test_pillarD_independent_codes.py` (the XR check), `tests/test_maxwell_bloch.py` (the stability bound) and `tests/test_tdcasscf.py` (the norm balance, checkpoint and restart).

## [2.26.0] — 2026-11-01

Cluster round 11 (`docs/cluster_round11.md`; Princeton Della, library 2.24.0, returned 2026-10-31; item C0.1b of
`docs/engine_roadmap_phase_c.md`) integrated, with the items of the pillar plans and of Phase C that waited for it:
903 array tasks (none failed), R11-1's seven TDCIS runs, RMT's diagnosis and strong-field run, nine Luna.jl runs, a
Qprop run and the commands of R11-9; 1,523 core-h. Every family is re-analysed (`docs/round11_analysis.py`); the
re-analysis reproduces the merges where they scored and makes the comparison the round's merge held (R11-2).

- **Xenon's strong-field TDCIS and RMT** (R11-1, R11-2): with the Hartree-Fock core of release 2.23.0 the six runs
  complete and end with the ground state at 0.42-0.46, below the run check's 0.5 (Pabst and Santra's pulse saturates
  xenon); interchannel coupling raises the 90-110 eV yield 2.78-fold and the largest 5 eV bin 4.37-fold at 97.5 eV,
  within half a decade of the published order, but the e_cut partner moves the window yield by +2.56 dB (1 dB stated):
  `tdcis-xenon-hhg-enhancement` documented. RMT's diagnosis found no start-up fault (0.040 s per step on 128 ranks); its
  1.69 µm run (230 core-h) depletes xenon as TDCIS does (0.43975 against 0.43971) while the harmonic yields over
  30-150 eV differ by 6.0 dB rms after a mean of -8.9 dB: `tdcis-xenon-hhg-rmt` inconsistent. PB-2's l_max partner moves
  argon's plateau by -0.12 %: `tdcis-argon-channels` documented.
- **Luna.jl in its tolerance** (R11-3): the library's UPPE lies 7.2, 3.1 and 1.4 × 10⁻⁴ from Luna.jl at rtol 10⁻⁸,
  10⁻⁹ and 10⁻¹⁰ on C10's cases (2 × 10⁻⁴ stated), and the 10⁻¹⁰ run moves the 10⁻⁹ difference by 2.7 × 10⁻⁴, more
  than the quarter of the tolerance the rule allows: `uppe-luna` pending; Luna.jl's envelope limit (0.511 per halving)
  consistent.
- **S1's surface question** (R11-4): with the absorber four quiver amplitudes beyond both surfaces R = 30 still lies 0.64
  decades above R = 20 and has no end: the absorber is not the cause; S2's rule of 2.5 quiver amplitudes suffices
  (7 × 10⁻⁸ decade). The midpoint end of the decision `depleted_shot_end` gives the two surfaces' ends within 1.3 %.
- **Xenon's 3D level certified** (R11-5): replicas 3 and 4 of 96 shots per mean at H39.625 and H39.875 (spread 0.25),
  c = 1.478 and 1.492; the four replicas' shot-weighted mean H39.53 with a standard error of 0.27: the certificate
  `3d_noble_gas_clamp` meets the policy under both readings of `ensemble_level`, which it now follows.
- **R9-1's pairs, argon at 1600 nm, the (r, z, t) level** (R11-6 to R11-8): with twice the output range the pair at
  1.16 × 10¹⁵ W/cm² is certified (all at H150.875) and the pair at 2.5 × 10¹⁵ is not (l_max × 1.5: -26 orders); with
  the absorber 200 a.u. wide native and Qprop still differ by 1.10 dB (not the absorber); with the exact source reading
  the BSV end of R9-3 is H55 against the peak-intensity model's H43 (round 9: H51), and two coherent configurations at
  2 I_sat in the focus lie 12 orders below the model: `peak-model-rzt-bsv` and `peak-model-rzt-coherent` inconsistent.
  Six tasks with the old reading reproduce round 9's yields exactly.
- **The expansion routes in a larger box** (R11-10): twice S5's box moves the exact electron-photon amplitudes by
  3-9 % at H3-H5 and 13-387 % at H7-H9 (2 % stated): S5's box shapes them; in the doubled box the routes miss H3-H5 by
  up to 24 %; converged in the step. `fewmode-ensemble` pending; the positive-P route of A1.4 waits for a box that
  converges.
- **Level 2, the container and the workflows on the cluster** (R11-9): 71 of 82 rules reproduced with 2.24.0 (9 differ,
  2 skipped without JAX); `reproduce.toml` orders the three rules that read other rules' outputs without the order and
  sets the tolerances and ignore lists that take 61 of the 71 reported differences (`m4e_focusing`,
  `focused_end_measures` and `r1_universality` keep ends at thresholds the round-off crosses). A rule with
  `compare = "suite"` now ignores named checks' values while comparing their verdicts
  (`reproduce.compare_suites(..., ignore=...)`). The container's smoke records ran with no undocumented failure. The
  trajectory scan's rerun is ingested as the workflow's reference (`docs/round11_ingest.py` through `workflows.ingest`;
  `docs/data/round3_cluster`, the report `docs/data/round11/ingest_trajectory_r11.md`): round 3's reference, with
  library 2.4.37, predated release 2.15.0's end measure.
- **Data:** `docs/data/round11` (`docs/round11_extract.py`: the merges, the report, the measured task costs, the
  commands' outputs and the raw extracts, 5.1 MB); the deposit `cluster-round11-results` (the returned archive, 22.0 MB,
  staged).
- **Records:** `cluster_round11` (`benchmarks.records_round11`, 32 checks); fourteen recorded failures added, and the
  reasons of the earlier checks that round 11 reran name its result. Five of its checks are XR checks with comparison
  protocols (RMT against TDCIS, Luna.jl against the UPPE, Qprop against the native 3D TDSE:
  `benchmarks/data/external/protocols.json`): 42 IC and 26 XR checks. Two checks follow the authors' decisions
  (`r11_4_end_converged_in_the_surface`, `r11_5_xenon_level_certified`; `docs/decisions.md`).
- **The model hierarchy:** 96 cells (55 consistent, 17 documented, 20 inconsistent, 4 pending), eight re-scored by round
  11 (the two PB-1 cells, PB-2's channels, C10 against Luna.jl and its envelope limit, the (r, z, t) level against the
  peak-intensity model for BSV and coherent drivers, the few-mode ensemble); `3d-qprop-harmonics` notes R11-7.
- **Reproduction:** the rules `round11_analysis` (level 2) and `cluster_round11` (level 3); 111 rules.
- **Documents:** `docs/cluster_round11.md` (the results and what remains), the pillar status pages, the roadmaps of
  Phases B and C, the package map, `docs/decisions.md`, the certificate audit, the workflows' notes and the README.
- **The validation suite** was stored again: 233 records, 233 computed with this release; 1314 of 1318 checks equal their stored values bit for bit, 4 changed (the four of `molecules_c5`: PySCF's Dyson orbitals, a bound-free dipole, the orientation average and the rotatory strengths, at round-off up to 7.4 × 10⁻¹⁴, values release 2.25.0 gives on this machine's CPU as well), 32 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.26.0.json` against 2.25.0: 32 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_round11_integration.py` (new); `tests/test_pillarB_hierarchy.py`,
  `tests/test_pillarD_certificates.py` and `tests/test_cluster_phases_ab_integration.py` (the verdicts and the tolerance
  round 11 changed); `tests/test_pillarD_independent_codes.py` (the five XR checks of round 11).

## [2.25.0] — 2026-10-24

Phase C of the engine roadmap, its engines (`docs/engine_roadmap_phase_c.md`): the kernels K8, K9 and K12, the
non-Gaussian supermodes P10, stochastic Maxwell-Bloch propagation P11, the upper many-electron rungs P12 and the rest
of what Phase B carried over (C0.2, C0.3, C0.5); the releases 2.25.0-2.29.0 of the plan land in one. Gate G3 is scored
where the library alone can score it, and the Phase C cluster round (`docs/cluster_phase_c.md`) takes the rest.

- **The field object** (K8; `fields`, new): a classical carrier, its Gaussian fluctuations (the K-mode Gaussian state of
  `phasespace` over temporal patterns) and an optional non-Gaussian part (weighted samples or the Fock density matrix of
  a few modes) on one time grid with its frequency grid and units. Coherent, thermal and three-mode BSV drivers pass
  through it and back within 4 × 10⁻¹⁶; the tangent map of a quadratic spectral phase and of the UPPE in argon equals the
  exact linear map within 3 × 10⁻¹². `fields` is one of the cores (`.github/CODEOWNERS`, `GOVERNANCE.md`).
- **Emulators** (K9; `uq.emulators`, new): polynomial chaos, Gaussian processes, multi-fidelity co-kriging and Sobol
  indices, with averages returned as certified uncertain values. A degree-14 expansion gives the Ishigami indices within
  8 × 10⁻⁷; the CEP and intensity average of a two-cycle ADK yield lies 1.9 and 0.8 standard deviations from a dense
  quadrature; co-kriging of the 1D TDSE's ionization on the ADK trend (24 + 6 points) lies 1.4 standard deviations from
  the direct average, where the six TDSE points alone lie 7.4 off.
- **Retrieval** (K12; `analysis.retrieval`, new): maximum a posteriori inversion with JAX, adjoint or finite-difference
  Jacobians and the Laplace posterior, and amortized posteriors; synthetic RABBITT, streaking and transient-absorption
  data are recovered within 2.3 posterior widths, the amortized posterior covers 93 % of 200 held-out truths within two,
  and P13's Tikhonov solution is the linear-Gaussian posterior mean (10⁻¹⁴).
- **Non-Gaussian supermodes** (P10; `qhhg.supermodes`, new, and `tensornet`, the plugin's matrix-product states
  promoted with nearest-neighbour MPOs and the two-site TDVP): the Gaussian interaction frame of Yanagimoto et al.
  (Optica 9, 379 (2022)). Cell C8 (`supermodes-gaussian-limit`: the Gaussian limit equals `gaussian_multimode`,
  7 × 10⁻¹³) and C9 (`supermodes-fock-core`: two supermodes of the degenerate OPA against the exact Fock evolution,
  5 × 10⁻⁸; one supermode 8.6 %) are consistent. At short times positive P lies 0.9 standard errors from the exact
  signal and truncated Wigner 7 % above it; at pump amplitude 100 the frame needs 121 Fock states where the laboratory
  frame needs 1.6 × 10⁵.
- **Stochastic Maxwell-Bloch** (P11; `propagation.maxwell_bloch`, new): amplified spontaneous emission of inverted
  two-level emitters in one dimension with field and atomic noise (Chuchurka et al., Phys. Rev. A 109, 033725 (2024)),
  stochastic Heun over batched trajectories; the Hermitian noise behind a flag. Cell C12
  (`maxwell-bloch-linear-closure`) is consistent: 16000 trajectories meet the two-point closure within 2.0 standard
  errors at every delay, the mean within 0.9 %, and g2 = 2 within 0.3 standard errors. The Hermitian variant meets one
  emitter of the exact cascade (the phenomenological one overshoots by a factor 2.0) and three emitters' photons within
  3.7 %.
- **TD-CASSCF** (P12; `manybody.tdcasscf`, new): an electron pair in a complete active space with time-dependent orbitals
  over a frozen core, on the grid of Hartree-Fock and TDCIS (Sato and Ishikawa). C15 as stated in the plan ("one
  determinant equals TDCIS") does not hold: one freely evolving determinant is TDHF, and TDCIS is the frozen determinant
  with its singles. Both identities hold (cell `tdcasscf-singles-tdcis`, consistent: the singles matrix within
  5 × 10⁻¹⁹ of its norm, the dynamics within 10⁻⁸; one orbital against TDHF 2 × 10⁻⁸ in the dipole, falling with the
  step). The CAS(2,n) ladder of helium is variational, and its polarizability ends within 0.07 % of the exact one.
- **Molecular channels** (P12; `manybody.molecular_channels`, new): the ionic channels of a linear molecule (Koopmans
  holes of a single-centre Hartree-Fock determinant, PySCF frozen cores) times a single-centre FE-DVR electron, in the
  structure of haCC. For an atom it is TDCIS (cell `molecular-channels-atom-identity`, 4 × 10⁻⁹ in the polarizability);
  N₂'s single-centre energy lies 0.90 and 0.54 hartree above PySCF's at l_max 8 and 12. Cell C16
  (`molecular-channels-trecx`, He, N₂ and CO against tRecX's haCC) is pending: PC-1 of the cluster round.
- **Nuclear motion** (P12; `manybody.nuclear_motion`, new): a decoherence layer on electronic density matrices from
  nuclear overlaps on harmonic surfaces. The target is neutral SiH₄ (Matselyukh et al., Nat. Phys. 18, 1206 (2022); the
  roadmap had said SiH₄⁺): along the totally symmetric stretch the B state beats with the highest computed manifold at
  1.50 fs (measured 1.31-1.39 fs: the C state lies above the computed states) and no pair decoheres within the measured
  15 fs. PC-9 computes EOM-CCSD surfaces along four normal modes.
- **TDDFT through adapters** (P12; `benchmarks.independent.tddft_outputs` and `benchmarks.independent.runners`, new):
  readers of Octopus's and SALMON's dipole files (synthetic files round-trip within 5 × 10⁻¹³), the kick's
  cross-section (3 × 10⁻⁷ of the closed form), and runners that write the inputs of Octopus, SALMON and tRecX's haCC
  mode, run them where they are installed and read their outputs. Octopus and SALMON join the register of independent
  codes. Cell C17 (`tddft-tdcis`) is pending: PC-2 of the cluster round.
- **The nondipole terms of the 3D TDSE** (C0.2; `tdse3d.nondipole3d`, new): the first-order magnetic and quadrupole
  terms of A(t − x/c) on the channels |m| ≤ 1. At 400 nm the photon-momentum identity holds (the magnetic half within
  0.3 %, both terms within 0.6 % at l_max 20) and the m = ±1 populations follow 1/c² (3.9984). At 800 nm and
  10¹⁴ W/cm² the photoelectron's share of I_p/c beyond its kinetic share, from the atom's momentum (the ion's plus the
  bound part's, projected on every negative-energy state of the box; it does not see the absorber), is 0.044 and 0.032
  at l_max 40 and 60 (extrapolated in 1/t), against 0.223 from the nondipole SFA. The momentum balance it rests on
  misses at the end of the pulse by −46 % and −2.5 % at l_max 30 and 40 on a box of 600 a.u. that keeps every
  photoelectron (by −9.4 % and −7.4 % at l_max 40 and 60 on a box of 220 a.u., whose absorber takes the fastest
  electrons before the pulse ends). Every estimate at l_max ≥ 40 lies between 0.025 and 0.063, below the SFA's, but
  none has converged in l_max (cell `nondipole-3d-longitudinal`, documented; PC-3 runs l_max 40-100).
  `strong_field.nondipole.sfa_photon_momentum_share` gives the SFA's share.
- **SCTS-QI and quantum-light orbit weights** (C0.3; `strong_field.scts_qi`, new): Coulomb orbits started from the 3D
  TDSE's flux through a sphere with the TDSE's phase (Shvetsov-Shilovski and Lein, Phys. Rev. A 100, 053411 (2019)).
  For hydrogen 29,918 orbits carry the outgoing flux to 10⁻¹⁶ (23 % into Rydberg orbits); the incoherent spectrum lies
  0.24 decades rms from the TDSE's tSURFF spectrum, the coherent sum 1.2. `quantum_light_orbit_map` averages orbit
  observables over the driver's amplitude distribution (Gorlach et al.).
- **Smaller items** (C0.5): TDCIS in the velocity gauge and with irECS (`TDCIS(gauge="velocity", ecs={...})`), with
  Arnoldi exponentials for the non-normal scaled basis (`numerics.propagators.FieldHamiltonian(krylov="arnoldi")`):
  hydrogen's cross-sections within 4 × 10⁻⁹ of Stobbe's, neon's within 5 × 10⁻⁴ (length) and 3 × 10⁻³ (velocity) of
  the CAP's. The XUV index of the Henke tables and hollow capillaries in the UPPE (`propagation.xuv_optics`, new;
  `UPPE(waveguide=Capillary(a))`; `critical_ionization(q=...)` with the XUV term, which at argon's H21 raises the
  critical ionization from 3.8 to 5.8 %). The semiconductor Bloch equations of a real-space supercell with per-site
  phonon jitter (`solids.supercell`, new: the k-space SBE within 10⁻¹²), the SBE's Hartree term
  (`solids.excitonic.hartree_matrix`) and non-negative, sparse inversion by ADMM with the discrepancy principle
  (`expdata.stochastic_spectroscopy.admm_nonnegative`, `discrepancy_lambda`). Record `argon_kraken` (Laurell et al.,
  Nat. Photon. 19, 352 (2025)): spin-orbit TDCIS gives the statistical branching (1.964-1.965), and a two-channel model
  of the measured purity needs XUV spectral amplitudes of 169 meV FWHM (RRPAE's purity: 146 meV). Record `ruberti2024`
  carries the published CHSH values and names what their computation needs (TDCIS in a circular field, or RMT: PC-8).
- **Fixes.** The projections on a box's bound states kept LAPACK's full n × n eigenvector arrays through the views that
  subset eigensolvers return (1.8 GB at l_max 30 on a 600 a.u. box, which stopped the first run of
  `nondipole_3d_box`); they, the stored subset eigenvectors of `SAEEigenbasis` and those that `virtual_spectrum`
  returns are copies now. Three references corrected in the new records and modules (SCTS-QI's paper, the Gaussian
  interaction frame's, the authors of Klaiber et al.). The four lock files that install the `perf` extra pin
  `threadpoolctl` (3.7.0, with its hashes), which the extra gained in this release, and the comparison protocols of the
  release's three IC checks (N₂ against PySCF, C16 against tRecX's haCC, C17 against Octopus and SALMON) are registered
  (63 protocols), as the audit of the IC program requires.
- **The Phase C cluster round** (`docs/cluster_phase_c.md`; the bundle `cluster_bundle_phase_c` with its operator
  prompt): PC-1 the molecular channels against tRecX's haCC (C16), PC-2 Octopus and SALMON against TDCIS (C17), PC-3 the
  nondipole share at l_max 40-100, PC-4 TD-CASSCF of helium in a strong field, PC-5 emulators on the 3D TDSE, PC-6 long
  time-bin chains by TDVP, PC-7 Maxwell-Bloch at scale, PC-8 Ruberti et al.'s Bell test by RMT where feasible, PC-9
  SiH₄'s EOM-CCSD surfaces; 573 array tasks, about 434 core-h, plus the independent codes' runs.
- **Records:** fourteen (`records_phase_c_engines`, 51 checks): `field_object_k8`, `emulators_k9`, `retrieval_k12`,
  `supermodes_p10`, `maxwell_bloch_p11`, `tdcasscf_c15`, `molecular_channels_c16`, `nuclear_motion_sih4`,
  `tddft_adapters_c17`, `nondipole_3d`, `scts_qi_hydrogen`, `quantum_light_orbit_weights`, `phase_c_smaller_items`,
  `argon_kraken`; two recorded failures added (C16 and C17, pending until the cluster round).
- **The model hierarchy:** 52 levels (ten new: `fewmode/gaussian-multimode`, `fewmode/fock-exact`, `fewmode/supermodes`,
  `macro/maxwell-bloch-closure`, `macro/maxwell-bloch`, `atoms/tdcasscf`, `molecules/channels`, `atoms/3d-nondipole`,
  `external/trecx`, `external/tddft`) and 96 cells (55 consistent, 16 documented, 20 inconsistent, 5 pending). Gate G3:
  C8, C9, C12 and C15 consistent; C16 and C17 pending.
- **Reproduction:** fourteen rules for `docs/phase_c_engines.py` (`phase_c_k8_field_object` to `phase_c_kraken_argon`,
  with the nondipole share on two boxes; 109 rules).
- **Documents:** `docs/cluster_phase_c.md` (new); the Phase C roadmap (C15 corrected, the SiH₄ target, the status after
  this release), the pillar status pages, the package map and the README.
- **The validation suite** was stored again: 232 records, 232 computed with this release; 1266 of 1267 checks equal their stored values bit for bit, 1 changed (`engines_manybody/c2_one_electron_tdcis_meets_the_grid_tdse_and_the_continuum_states`, from 5.8785668270 to 5.8785668274 × 10⁻⁵: `SAEEigenbasis` stores its eigenvectors as copies now, not as views of LAPACK's array, which changes the order of a matrix product's sums; a change at round-off), 51 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.25.0.json` against 2.24.0: 51 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_fields.py`, `tests/test_emulators_retrieval.py`, `tests/test_supermodes.py`,
  `tests/test_maxwell_bloch.py`, `tests/test_tdcasscf.py`, `tests/test_phase_c_p12.py`, `tests/test_phase_c_smaller.py`,
  `tests/test_xuv_capillary.py`, `tests/test_runners.py` (new); `tests/test_manybody_tdcis.py` (the velocity gauge and
  irECS), `tests/test_pillarB_hierarchy.py` (the Phase C engine cells), `tests/test_architecture.py` (the new namespaces).

## [2.24.0] — 2026-10-23

The items of the pillar plans and of the Phase C plan that waited for the cluster results of release 2.23.0, done
where no cluster is needed, and cluster round 11 for the rest (`docs/cluster_round11.md`, item C0.1b of
`docs/engine_roadmap_phase_c.md`). The authors' four decisions are opt-in options with the defaults unchanged.

- **C2 and C3 against RMT** (`docs/phase_b_analysis.py`; cells `tdcis-xenon-giant-resonance-rmt` and
  `tdcis-xenon-4d-rmt`, pending until now): the operator's cross-sections of RMT's base runs (outer box 403.2 a.u.) put
  xenon's giant resonance at 107.97 and 43.71 eV (peak and FWHM; three ionic targets) and 105.34 and 40.63 eV (4d⁻¹
  alone), within 5 and 10 eV of TDCIS's 108.63 and 44.23 and 105.56 and 41.13; the 806.4 a.u. partner moves them by at
  most 0.21 eV: both consistent. Release 2.23.0 had quoted the 201.6 a.u. partner as the operator's cross-section.
- **The authors' decisions** (`benchmarks.decisions`, new; `docs/decisions.md`, generated with both readings): the end
  of a fully depleted shot (`depleted_shot_end`: `drop`, the default, or `midpoint`), whether a mean's standard error
  may certify an ensemble level (`ensemble_level`: `spread` or `standard_error`), PB-6's norm tolerance
  (`norm_tolerance`: `fixed` or `steps`, 10 N eps) and PB-7's depletion criterion (`table_depletion`: `stated`,
  `trimmed` or `below_isat`). `decisions.use(...)` or `ULTRAFASTQ_DECISIONS` selects an alternative; the records that
  follow it are recomputed and nothing is cached, and `runner.write_stored` refuses while one is in force. With the
  alternatives hydrogen's 2.8 I_sat end is 10.98 Up (l_max 200-400 within 0.6 %), the eight replicas' 3D level is
  certified (standard error 0.65 orders), PB-6 passes and PB-7's table is consistent; the defaults keep all four
  recorded failures.
- **Photoelectrons against eTraj.jl, computed in the run** (record `photoelectron_orbits_etraj`): eTraj.jl's ADK start
  in the library's orbits (`strong_field.orbits.scts_ensemble(exit="etraj")`: the exit (I_p + v²/2)/F and the rate
  without prefactor), binned as eTraj.jl bins (`external_outputs.orbits_on_etraj_grid`); 10⁵ orbits in eight seeded
  chunks give the asymmetry and ⟨cos²θ⟩ of the direct electrons within 0.10 standard errors of eTraj.jl's stored map
  (0.3602 and 0.6726 against 0.3595 and 0.6725). The 60th comparison protocol, an IC check of the orbits; it runs
  `strong_field.orbits`, not C3's ensemble engine, so C3's evidence gate is unchanged. eTraj.jl's stored maps are
  `docs/data/phase_b_cluster/raw/etraj_maps.npz`.
- **Coulomb orbits at caustics** (Phase C, C0.3; record `coulomb_orbits_caustics`):
  `strong_field.orbits.uniform_caustic_sum` and `coulomb_quantum_orbits(caustics="uniform")` add each fold pair (two
  orbits of one target and family with Jacobians of opposite sign) by the uniform Airy sum, 2π Ai(−ζ) to 10⁻¹⁰;
  `semiclassical.saddles._pair_formula` took -0.0 for the imaginary part of a real −ζ, and numpy's power then lost the
  scale's phase for two real saddles at ζ ≳ 3 (fixed). Hydrogen's full-tail 3D TDSE recomputed here
  (`docs/phase_c_engines.py full_tail_tdse`, l_max 60) reproduces the cluster's run to 10⁻¹³; against it no orbit pair
  folds at the shipped cut and C6 stays at 0.230 against 0.2, the cuts 0.5 and 0.25 a.u. give 0.208 and 0.201 with 3
  and 16 fold pairs, the uniform sum moving them by at most 8 × 10⁻⁵: the gap lies in the energetic electrons and on
  the axis, not at caustics.
- **Harmonic sources from response tables** (Phase C, C0.4; record `harmonic_sources_from_tables`):
  `propagation.rzt.macroscopic_hhg_rzt(sources="table", table=..., table_error=...)` reads every source from a
  `ResponseTable` of the jet's own driver (`gaussian_table_response`) at the local peak intensity and carrier phase.
  For a thin argon jet a table of 65 intensities and 16 phases meets the time-resolved sources within 1.4 % at H15-H41
  and 4.6 and 5.5 % at H11 and H13 against the 5 % stated (cell `rzt-table-sources-thin-target`, inconsistent); Phase
  B's 3D table of hydrogen in a thin target lies 4.2, 4.1 and 3.7 dB rms from the SFA table of the same nodes
  (`response-table-3d-thin-target`, documented).
- **The (r, z, t) level's source reading.** `macroscopic_hhg_rzt` interpolated the SFA's FFT samples at the orders
  (releases 2.12-2.23); the samples are referred to the window's start while the emission lies near its middle, so
  their phase turns by about π from one to the next, and the interpolated amplitude lay between 0.04 and 1.06 times
  the coefficient (a thin jet's yields at 0.008-0.87 of the exact reading's). The windowed coefficient at q ω₀ is the
  default (`source_read="exact"`; `"interp"` keeps the old reading). Cluster rounds 7 and 9 (R7-12, R9-3) ran the old
  reading; round 11 reruns R9-3 (R11-8); `docs/phase_c_engines.py r9_3_reading` is a one-point diagnostic of how far
  the reading can move R9-3's ends.
- **The expansion routes at fixed field** (Pillar A, A1.4; record `expansion_routes_fixed_field`): the P route (F at
  the coherent amplitude, the Glauber-Sudarshan average of a coherent driver) and the Wigner and Husimi averages of the
  semiclassical response at all orders (Gauss-Hermite quadrature of `qed_phase_space`, 12 and 16 nodes per direction)
  against S5's exact amplitudes: within 4.7 % at H3-H5 at 196, 400 and 784 photons; the best of them 7.0, 4.2 and 11.2 %
  off H7 and 16, 46 and 139 % off H9 (10 % stated: recorded).
- **The absorber of the single-mode QED model** (`qedhhg.ModelAtom.absorber_step`, new, opt-in): `SingleModeQED`
  applies its absorbing mask once per time step, so half the step doubled the absorption (the exact H9 at 784 photons
  moved by 16 %, the P route's H9 by 7-22 %); with the mask scaled to a fixed strength per unit time, equal to the
  per-step mask at that step, half the step moves the P route by at most 0.20 % and the exact amplitudes by at most
  0.30 %: S5's comparison at dt 0.05, where the two absorbers coincide, is converged in the step (and in the photon
  points: twice them move the amplitudes by 10⁻⁸). The default keeps the per-step mask.
- **Cluster round 11** (`docs/cluster_round11.md`; the bundle `cluster_bundle_round11` with its operator prompt): R11-1
  PB-1's six strong-field TDCIS runs of xenon and PB-2's partner with the fixed Hartree-Fock core; R11-2 a diagnosis
  of RMT's strong-field start; R11-3 Luna.jl at rtol 10⁻⁸-10⁻¹⁰ on C10's cases; R11-4 hydrogen at 1.4 I_sat with the
  absorber four quiver amplitudes beyond both surfaces; R11-5 two xenon replicas of 96 shots; R11-6 R9-1's capped pairs
  with twice the output range; R11-7 argon at 1600 nm with an absorber 200 a.u. wide in both codes; R11-8 R9-3 with the
  exact source reading; R11-9 level 2, the container and the trajectory scan with this release; R11-10 S5's comparison
  in a box and an absorber twice as large. About 634 core-h in the arrays (903 tasks) plus R11-1's 2,340.
- **Records:** `photoelectron_orbits_etraj` (2 checks), `coulomb_orbits_caustics` (3), `harmonic_sources_from_tables`
  (3), `expansion_routes_fixed_field` (4); three recorded failures added (the table sources near the threshold, C6
  with the uniform sum, the routes at H7-H9) and one removed (`cluster_phase_b/pb1_rmt_cells_scored`, which now scores
  the RMT cells); `cluster_round10_supp` and `cluster_phase_b` report the alternatives of the decisions in their details.
- **The model hierarchy:** 88 cells (50 consistent, 15 documented, 20 inconsistent, 3 pending):
  `tdcis-xenon-giant-resonance-rmt` and `tdcis-xenon-4d-rmt` consistent (they were pending); `rzt-table-sources-thin-target`
  (inconsistent) and `response-table-3d-thin-target` (documented) new; `coulomb-orbits-3d-hydrogen-full-tail` states
  the caustics result, and the (r, z, t) level's cells against the peak-intensity model name the old source reading.
  The three pending cells (PB-1's and PB-2's strong-field TDCIS) wait for round 11.
- **Certificates:** xenon's 3D level (`3d_noble_gas_clamp`) needs two replicas of 96 shots: under the policy's spread
  rule a third replica of 64 shots cannot certify replicas 1 and 2, which lie 1.06 orders apart.
- **Reproduction:** six rules for `docs/phase_c_engines.py` (`phase_c_full_tail_tdse`, `phase_c_caustics`,
  `phase_c_s5_routes`, `phase_c_s5_exact_partners`, `phase_c_rzt_table`, `phase_c_r9_3_reading`; 95 rules); the
  full-tail reference and the exact partners ingest the same runs from a directory (`--ingest`).
- **The validation suite** was stored again: 218 records, 218 computed with this release; 1251 of 1255 checks equal their stored values bit for bit, 4 changed (two of the (r, z, t) level, which now reads its sources exactly: `consistency_matrix/thin_target_propagation` from 0.0052 to 0.0050 and `propagation_b3/rzt_source_phase_follows_q_times_the_gouy_phase` from 0.011 to 0.015, both within their bounds; `cluster_phase_b/pb1_rmt_cells_scored`, which scores C2 and C3 against RMT's base runs, its largest peak difference from 1.42 to 0.66 eV and now passing; `cluster_phase_b/pb6_norm_at_most_one`, which reports the computed excess, 1.366 × 10⁻¹², in place of the rounded 1.37 × 10⁻¹²), 12 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.24.0.json` against 2.23.0: 12 checks added; 0 removed; checks reclassified (MP to XR 1); check statuses changed (failed to passed 1); 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_phase_c_items.py` (new: the uniform pair formula on the real axis, the uniform caustic sum of
  a fold only, the exact and the old source reading, sources from a response table, the absorber of fixed strength per
  unit time, the records of this release), `tests/test_decisions.py` (new: the options, their effect on the records
  and the certificate, the stored suite refused under an alternative, `docs/decisions.md` current),
  `tests/test_pillarB_hierarchy.py` (the RMT cells consistent; the Phase C cells).

## [2.23.0] — 2026-10-23

- **The Hartree-Fock core at high multipoles.** `manybody.hartree_fock.RadialPoisson` formed the boundary term with
  R^(2k+1) as a float, an `OverflowError` for k >= 58 on the 250 bohr box of xenon's strong-field TDCIS (the exchange of
  l_max 120 needs k up to 122): PB-1's six strong-field runs and PB-2's l_max partner stopped at set-up. The term is now
  formed from (r/R)^k where R^(2k+1) leaves the double range: bit for bit as before below it, within 1e-12 of the
  extended-precision term above it.
- **RMT's mid-step field.** `external_outputs.rmt_absorption_cross_section` accepts field times that are the dipole's
  shifted by one constant offset of at most one output interval (RMT writes the field at t + dt/2) and reports the
  offset; `manybody.tdcis.absorption_cross_section(t_field=...)` takes each Fourier transform on its own samples
  (without it, the transforms of 2.22.0 bit for bit). RMT's own test run from the operator's build is a test fixture
  (`tests/data/rmt_mid_step`).
- **The container and numba (S6).** `tdse3d.molecular` defines `_aniso_numba = None` without numba, and
  `molecular_tilted` takes the numpy kernel then (the image's smoke records stopped at the import);
  `apptainer/ultrafastq-local.def` installs the wheel with the perf extra.
- **Records:** `cluster_phase_a` (9 checks), `cluster_round10_supp` (21) and `cluster_phase_b` (22, two of them live
  checks of the fixes above), 26 recorded failures with their reasons; five comparison protocols for the XR checks
  against Qprop, SCID-TDSE, Luna.jl and eTraj.jl; SCID-TDSE joins the independent codes (`patchkovskii2016`).
- **The model hierarchy:** 42 levels (`external/scid-tdse`, `external/rmt`, `external/luna`, `external/etraj`) and 86
  cells (48 consistent, 14 documented, 19 inconsistent, 5 pending). New: Phase A's `qrs-3d-harmonics` (3.42-4.57 dB
  against 3), `3d-qprop-harmonics` (argon at 1600 nm, 1.13 dB), `qrs-3d-photoelectron-plateau-coulomb` (8.6, 7.0, 5.5)
  and `scid-3d-live` (0.02-0.07 dB, consistent); `sfa-3d-photoelectron-plateau-end`; Phase B's 18 with the merge's
  verdicts (a comparison whose runs did not complete is pending, carried by the recorded failure that names what is
  missing). Re-scored: the photoelectron plateau cells with S2's converged 3D heights, `fewmode-ensemble` with S5,
  `coulomb-orbits-argon-plateau` at cluster scale (the local cell's values kept).
- **Certificates:** the audit items `3d_clamp_replicas` (eight replicas: the level spreads by 5.6 orders, c = 1.21-1.32)
  and `3d_noble_gas_clamp` (xenon's two replicas, 1.06 orders apart).
- **Data:** the raw extracts in `docs/data/phase_a`, `docs/data/round10_supp` and `docs/data/phase_b_cluster`
  (`docs/phase_a_extract.py`, `docs/round10_supp_extract.py`, `docs/phase_b_extract.py`, which run none of the
  archives' code); the deposits `cluster-phase-a-results`, `cluster-round10-supp-results` and `cluster-phase-b-results`.
- **Pillar A:** A1.4 at fixed field (S5: H3-H5 converge with the photon number, H7-H9 do not); A5.2 (S4: the 1D TDSE's
  unbiased c 1.209, the 1000-cycle dense-median c 1.199 and 1.611). **Pillar B:** B1 (S1: the fully depleted 3D shot
  has a floor; the 1.4 I_sat end not converged in the surface; S2: argon's converged plateau end 3.4-7.9 % below the law;
  S3), B5 (B3, B4). **Pillar D:** the replicas above; the independent codes of the cluster. **Pillar E:** S6 above; the
  GPU timings of PA-1 (`docs/performance.md`: a whole A100 runs the Krylov step 74.1 and the batched 3D TDSE 12.5 times
  faster than its node's CPU).
- **Documents:** the roadmap pages of Phases A, B and C (C0.1 done, C0.1b the next cluster round, the releases after it
  moved by one), the pillar status pages with what was done and what remains, `workflows/README.md` (the trajectory
  scan's reference predates 2.15.0).
- **The validation suite** was stored again: 214 records, 214 computed with this release; 1199 of 1203 checks equal their stored values bit for bit, 4 changed (the four of `molecules_c5`: PySCF's Dyson orbitals, a bound-free dipole, the orientation average and the rotatory strengths, at round-off up to 2.6 × 10⁻¹⁴, values release 2.22.0 gives on this machine's CPU as well), 52 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.23.0.json` against 2.22.0: 52 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_cluster_phases_ab_integration.py` (new: the Poisson kernel at the multipoles of xenon, RMT's mid-step field and RMT's own test run as a fixture, the cross section on its own field samples, the tilted molecule without numba, the manifest's orders and tolerances, the records of the three campaigns); `tests/test_pillarB_hierarchy.py` (the cluster cells of 2.23.0; a pending cell is carried by a recorded failure) and `tests/test_pillarD_independent_codes.py` (the five XR comparisons of the cluster phases).

## [2.22.0] — 2026-10-17

Cluster rounds 9 and 10 integrated, and the items of Pillars A-E that waited for them. Round 9 (1,198 runs, 2,136
core-h, library 2.15.1) and round 10's stage A (119 runs, 647 core-h, library 2.16.0; its stage B still running) are
re-analysed with the end measure of this release (`docs/round9_analysis.py`, `docs/round10_analysis.py`; records
`cluster_round9` and `cluster_round10`); what they left undecided by their own settings is in
`docs/cluster_round10_supp.md` with its bundle.

- **The end measure at the edges of the range.** `numerics.spectra.moving_average` shortens the window at the ends;
  `semiclassical.sfa.spectrum_cutoff(edges="shortened")` uses it, and `measured_end` always does. The zero-padded
  average (`edges="zero"`, still the default of `spectrum_cutoff`, the measure of every stored table) pulls the first
  and last samples toward 0 dB: a floor at the top of the range read as plateau, and the workers of round 9 flagged
  R9-1's 2e14 velocity row (Qprop's H40.61; now H40.625) and 107 of R8-7's 512 shots as capped.
- **Capped or floor.** `measured_end(n_c_max=, headroom=(1.3, 30))`: with the strongest member's cutoff an end at the
  top is `capped` where the range lacks the headroom 1.3 (N_c + 30) and `floor` where it has it (the spectrum does not
  fall 25 dB below its plateau: fully depleted shots, which have no end); a member whose plateau the range cuts caps the
  end only where its images fold back onto it. `EndMeasurement`'s statuses are documented. Round 7's analysis passes the
  strongest member's cutoff (a member that carries under 1 % of the ensemble spectrum near the end does not count): its
  numbers are unchanged but for three xenon single shots, now measured (H58.75-87.4).
- **The saturation of the TDSE media in the clamp scans.** `casestudies.clamp_factor` and `cutoff_clamp_scan` read
  I_sat from `ground_state_depletion` (the medium's `ionization_fraction` before: for the 1D TDSE the norm lost plus the
  population beyond |x| = 20, 90 % at 2.70e14 instead of 2.18e14 W/cm^2).
- **The reproduction (cluster round 9, R8-11).** A key that only the recomputation writes is listed (`added`), not
  counted as a difference; the rules declare what they read (`validation_suite` after the cluster analyses,
  `m5e_detection_uncertainty`, `m3e_cep`, `m3_observability_certified` and `audit_observability` after
  `round7_argon_grids`, `flagship_notebooks` after the rules whose packaged data its notebooks read); the control of
  `round7_argon_grids` keeps its three stored points in `argon_grids_2149.npz` (no read of `m4e_focusing`'s output) and
  compares them above 1e-12 of each spectrum's maximum (down to the floor at 1e-8 it failed on another CPU at 4.66);
  the stale stored output of `c6_quantum_phase_matching` is computed again.
- **The workflows on Slurm (R8-12).** `profiles/della` and `profiles/generic-slurm` submit every node job on its own
  (the executor plugin sent a group as one job with the summed resources, which Slurm rejected); the clamp workflow's
  ensemble rows carry their weight sum, as the stored points; `workflows/README.md` puts the target before `--config`.
- **Containers (R8-10).** `apptainer/ultrafastq-local.def` builds the library's image from the release's wheel (the
  registry image is published only with the first public release).
- **`parallel.map`** starts no more workers than items (`perf run` started 192 processes for 24 shots, R8-13).
- **Pillar A:** A1.4 (the expansion routes) with 196 driver photons, H3-H5 within 7 %; A5.2 with R8-8's node
  certificates of the SFA clamp scans and R9-4's unbiased c (the 1D TDSE's 1.21).
- **Pillar B:** B1 (R9-1: the native 3D ensembles and velocity rows within 0.1 and 0.015 order of Qprop's), B3 (R9-3:
  the (r, z, t) BSV end 8 orders above the peak-intensity model's), B5 (R9-4: the long pulses' unbiased c; R8-7: four
  replicas of the 3D level, c = 1.21-1.32), B6 (R9-6: 3D argon at 1600 nm, I_sat 3.05e14 W/cm^2, the 800 nm map
  transfers within 1.1 %, `docs/b6_experiment_facing_3d.py`: the experiment-facing clamp on the rate anchored to it;
  R9-8: c = 1.387 at the trajectory level with the corrected rates), B7 (R9-5).
- **Pillar C:** round 10's R10-1 (the flagship's answer in 3D at the headroom: g2 at most 6.0 at H9-H25, the 1D TDSE
  within the stated tolerance, the SFA outside it at H3), R10-2, R10-3b, R10-5 and R10-6; prediction 877f0f4a scored
  (`docs/round10_score_predictions.py`: it fails, 4.55 times the registered value).
- **Pillar D:** the certificates of the 3D clamp (R8-7: the level not certified, its c is) and of the SFA scans (R8-8);
  the Qprop references reproduce from their recorded commands (R8-9).
- **Pillar E:** the fixes of R8-10 to R8-13 above.
- **The model hierarchy:** 64 cells (45 consistent, 9 inconsistent, 10 documented): R10-1 replaces round 8's g2 cells,
  R9-3 round 7's BSV pairing, R9-5 the expansion route; new: `3d-qprop-velocity-rows`, `3d-qprop-node-ensembles`,
  `rates-ar-1600-transfer`.
- **Records:** `cluster_round9` (23 checks, 9 recorded failures), `cluster_round10` (14 checks, 6 recorded failures);
  the 1600 nm calibration map of 3D argon (`ar_1600nm_13c_ppt_p_3d`); the deposits `cluster-round9-results` and
  `cluster-round10-results` (the returned archives by SHA-256). Round 9's three comparisons with Qprop are XR (stored
  outputs, no library computation, as round 7's) with their comparison protocols.
- **The validation dashboard** prints a value that a record could not determine (NaN) as a dash in its LaTeX form.
- **The validation suite** was stored again: 211 records, 211 computed with this release; 1165 of 1165 checks equal their stored values bit for bit, 38 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.22.0.json` against 2.21.0: 38 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_rounds_9_10_integration.py` (new: the end measure at the edges of the range and its statuses, the saturation by ground-state depletion, the reproduction's added keys, `parallel.map`'s workers, the records of rounds 9 and 10 and their known failures); `tests/test_pillarD_reporting.py` (the records of the 3D level), `tests/test_pillarD_certificates.py` (round 9's xenon replica unconverged, the audit's item of R8-7's replicas), `tests/test_pillarD_independent_codes.py` (round 9's comparisons with Qprop, XR), `tests/test_pillarC_questions.py` (with the corrected end measure a 30 dB spectrometer reads the −25 dB end; 20 dB is detector-limited), `tests/test_pillarC_predictions.py` (877f0f4a scored) and `tests/test_pillarE_workflows.py` (the Della profile without job groups).

## [2.21.0] — 2026-10-17

Phase B of the engine roadmap (`docs/engine_roadmap_phase_b.md`): what Phase A left (B0.1-B0.3, B0.6), the coupling kernels K4, K5, K7 and K11, the many-electron core P6, the Coulomb orbits P5, propagation and solids P8 and P9, nondipole photoelectrons P7 and stochastic spectroscopy P13, the four releases the plan foresaw in one. Fifteen levels join the model hierarchy, each with the consistency cells that attest it. Gate G2 is scored where the library alone can score it: C3 (xenon's giant resonance appears only with interchannel coupling), C6 (Coulomb orbits against the SFA and the 3D TDSE; hydrogen's map is a recorded failure), C10 (the UPPE against the envelope driver of (r, z, t)) and C2 (TDCIS against the 3D SAE); the comparisons with independent codes (RMT or tRecX, eTraj.jl, Luna.jl) wait for cluster runs, whose outputs the new readers take in.

- **Three coalescing saddles (B0.1)** (`semiclassical.pearcey`, `semiclassical.two_colour`, new): the Pearcey integral and its derivatives by a rotated contour, its series and Picard-Lefschetz thimbles; the exact thimble decomposition of polynomial-phase integrals with intersection numbers from the ascent paths (Ai through its Stokes line within 2e-15); the uniform three-saddle (Pearcey) approximation with contour-integral amplitudes, exact for a quartic phase, its error falling as 1/lambda (1/lambda^2 with the next term) through a cusp, where the plain saddle sum does not converge; the omega + 2 omega Lewenstein model with its classical cusp, complex saddles and grid lines. Cell C4b consistent: through the cusp at U_p/omega = 120 the uniform cluster deviates from the grid lines by 0.13 rms (tolerance 0.15), the plain sum by 0.7.
- **Molecular quantitative rescattering (B0.2)** (`semiclassical.qrs_molecular`, new): channels with Dyson orbitals (analytic LCAO of Gaussian or Slater s/p primitives, or PySCF), plane-wave recombination dipoles in the length and velocity forms, the factor C for any exact dipole, MO-ADK, the hole phase -(I_p^c - I_p^0) tau of the short orbit, coherent alignment averages and minima. Cells qrs-molecular-sfa-identity (C5 for molecules, 1e-16) and qrs-molecular-atomic-limit (7e-14) consistent; qrs-molecular-3d-h2plus-minimum documented: the plane-wave zero with the SFA's momentum lies 1.05 a.u. above the 3D minimum of aligned H2+. The sigma_g zero lies at k R cos(theta) = pi only in the velocity form.
- **The irECS step on the shared Krylov exponential (B0.3)** (`numerics.propagators.arnoldi_expm`, new): Arnoldi with the defect estimate and halved steps for general operators; `tdse3d.irecs` takes its coupling step on it and its private copy is retired. The results are those of 2.20.0 bit for bit, so no stored value moves.
- **The 3D atom as an emission source (B0.6)** (`sources.atomic3d`, new; `SOURCES["tdse3d_atomic"]`): the solver's own split step for a stack of states, one member bit for bit the solver's run; the connected dipole kernel (positive semidefinite with the absorber, the field-free kernel the sum over states of the same discretized Hamiltonian within 5e-13 of its sum rule); the accumulator route (one accumulator per mode, 1 + n_modes single runs, equal to the kernel route to round-off); the aliasing floor of the contraction, which requires source times 0.5 a.u. apart or finer. Cell atomic-kernel-3d consistent.
- **The sources protocol (K4)** (`sources.protocol`, new): the exports of every emission source, `check_source` (all six registered sources pass; sources built to break the protocol are refused), the route chooser read from a source's capability, and the agreement of the harmonic-state routes on the 1D atom (the kernel route's coherent part is the classical emission to round-off; kernel and exact two-mode QED within 0.2 %) and on the two-level emitter.
- **One sampler for the driver (K5)** (`drivers.sampling`, new): P, Husimi, Wigner, positive-P and temporal-mode draws behind one call (plain draws are the library's samplers bit for bit), strata of equal probability or uniform in the logarithm of the shot intensity, the exponential tilt, Gauss-Hermite nodes; estimates with analytic or Rao-Wu bootstrap errors and control variates; normally ordered moments from any representation. Log-strata cut the variance of <I^p> of single-mode BSV 1e3-2e4 times at 400 draws. Cell drive-gamma-law consistent.
- **Response tables (K7)** (`media.response_table`, new; `propagation.harmonic_rz.macroscopic_hhg(table=...)`): the complex harmonic amplitude of one emitter on an intensity-CEP-wavelength grid at the exact frequency q omega, interpolated in log-amplitude and unwrapped phase with a leave-one-out error, focal averages with their bound. Cells response-table-thin-target and response-table-sfa-direct consistent; level atoms/response-table.
- **Many-electron atoms (P6)** (`manybody`, new namespace: `hartree_fock`, `tdcis`, `core_polarization`): closed-shell Hartree-Fock on the FE-DVR grid (He-Xe within 5e-9 hartree of the Hartree-Fock limit); TDCIS in the singlet and spin-orbital forms with the particle-hole coupling off, restricted to the active hole or between all holes, spin-orbit-split holes, a complex absorbing potential, the ion density matrix, channel-resolved tSURFF and linear-response cross-sections; the single active electron with a polarizable core. Cells sae-polarization-zero (bit for bit) and tdcis-single-orbital (3e-15) consistent; tdcis-xenon-giant-resonance documented: with interchannel coupling xenon's 4d resonance peaks at 109 eV, 44 eV wide (measured near 100 eV, about 40 eV), restricted to the active hole at 85 eV, 8 eV wide.
- **Coulomb orbits (P5)** (`strong_field.orbits`, new): the semiclassical two-step model (quasi-static and SFA-saddle starts, the Kepler asymptote with its phase) and Coulomb quantum orbits (Newton boundary solve, orbit types 1-4, stability prefactor with the signed Maslov index, sub-barrier Coulomb correction), and the saddle-point SFA of the hydrogenic state. Cells coulomb-orbits-sfa-identity, saddle-sfa-numerical-sfa and coulomb-orbits-argon-plateau consistent (the Coulomb tail raises argon's plateau 2.6-2.7 times, part of the gap quantitative rescattering left); coulomb-orbits-3d-hydrogen inconsistent, a recorded failure (envelope and asymmetry within their criteria, the Hellinger distance 0.26 against 0.2; the SFA 0.49).
- **Carrier-resolved driver (P8)** (`propagation.uppe`, new): the unidirectional pulse propagation equation for the real field of an axisymmetric pulse in a gas (exact linear step of every Hankel-Fourier mode, Kerr, Drude plasma, ionization losses, adaptive Dormand-Prince steps, the energy theorem), the Sellmeier index of Borzsonyi et al. Cell uppe-envelope-limit (C10 against (r, z, t)) consistent: the envelope driver approaches the UPPE as 1/(omega0 T) at fixed nonlinear phases, the energies differing by the electrons' drift energy it omits.
- **Thick crystals (P8)** (`solids.maxwell_thick`, `solids.sellmeier`, new): Maxwell's equations through crystals of any thickness on the Yee grid of `maxwell_film` with Lorentz poles, instantaneous chi2 and chi3, convolutional perfectly matched layers and batched SBE cells; Sellmeier sets mapped exactly onto poles (LiNbO3 with d33 of Shoji et al., GaSe), Tauc-Lorentz, pole fits; the materials registry lists four dielectric entries. Cell maxwell-thick-film-limit (C11) consistent.
- **Dephasing and excitons (P9)** (`solids.dephasing`, `solids.excitonic`, new): relaxation reduced inside near-degenerate subspaces (a tolerance or Thuemmler et al.'s Gaussian weights), distance-dependent dephasing, frozen-phonon ensembles; the excitonic SBE with the screened exchange self-energy, the Wannier equation, 1D and 2D interactions. Cells sbe-dephasing-houston (C13) and excitonic-sbe-identity (C14) consistent; at a 2.7 meV avoided crossing the plain operator's high-order floor lies 53 times above the smooth one.
- **Nondipole photoelectrons and the attoclock (P7)** (`strong_field.nondipole`, `tdse3d.attoclock`, new): the saddle-point SFA to first order in 1/c for pulses of any ellipticity, and backpropagation of trajectories to the tunnel exit. Cell nondipole-dipole-limit consistent; the maximum of the circular distribution lies I_p/(3c) above the coherent law of `strong_field.radiation_pressure`, whose docstrings now say that the law is the value on the ring |p_perp| = |A| and where I_p/(3c) and Chelkowski et al.'s 0.3 I_p/c come from.
- **Stochastic-inversion spectroscopy (P13)** (`expdata.stochastic_spectroscopy`, new): Tikhonov regularization with the L-curve, ghost and response-matrix inversions with partial covariance, a bootstrap and the resolution matrix, synthetic SASE shots, and ghost transient absorption of helium. Cells ata-ghost-local consistent and ata-ghost-dressed documented.
- **Readers of independent codes (K11)** (`benchmarks.independent.external_outputs`, new; four entries of `independent_codes.CODES`): readers of RMT, tRecX, eTraj.jl and Luna.jl outputs from the codes' sources and documentation, converters to the library's conventions, and `register_external_run`, which turns a run directory into a reference that `verify_reference` accepts. eTraj.jl stores its momentum axis up to one bin below the bins it fills; the readers use the bin centres.
- **Fixes:** `PumpProbeDriver.sample_waveforms` draws its base's statistics (the inherited sampler treated every pump-probe driver as degenerate BSV); `GaussianState.positive_p_quadrature` accepts a factor without columns (it raised); `propagation.MixtureMoments`, named in `propagation.__all__` since it was added, is exported (`import *` failed); the label of `phasematching.RHO_ATM` (2.5e25 m^-3 is an ideal gas at 1 atm and 293.6 K, not 1 bar and 273 K; the value is unchanged). The suite's runner recorded the directories of a record's temporary tree as files of the checkout: `shutil.rmtree` opens them by name relative to a directory descriptor, and the audit hook resolved those names against the working directory, so `engines_adapters` was never current; such names are no dependencies now. The PySCF parts of `molecules_c5` run on one OpenMP thread: with two, the order of PySCF's integral and CI reductions changed four of its round-off residuals (the sum rule of the Dyson pole strengths, the grid quadrature of the bound-free dipole, the orientation-averaged dichroism, the limits of the rotatory strengths) from run to run, and the test that computes every record again found them.
- **The model hierarchy:** 38 levels (`atoms/tdcis`, `atoms/tdcis-intrachannel`, `atoms/sae-polarization`, `atoms/coulomb-orbits`, `atoms/nondipole`, `atoms/response-table`, `molecules/qrs`, `molecules/3d-sae`, `source/atomic-kernel-3d`, `propagation/uppe`, `solids/maxwell-thick`, `solids/sbe-bands`, `solids/dephasing`, `solids/excitonic`, `atto/ata-ghost` added; `Scenario.system` takes `"molecule"`) and 61 cells (42 consistent, 9 inconsistent, 10 documented).
- **Records:** `engines_pearcey`, `engines_qrs_molecular`, `engines_krylov`, `engines_source3d`, `engines_manybody`, `engines_orbits` (one recorded failure), `engines_nondipole` (`benchmarks.records_phase_b_atoms`); `engines_sampling`, `engines_response_table`, `engines_sources_protocol`, `engines_uppe`, `engines_thick_crystals`, `engines_dephasing`, `engines_excitonic`, `engines_stochastic`, `engines_adapters` (`benchmarks.records_phase_b_media`); `docs/phase_b_engines.py` with one part per work package (`benchmarks/data/phase_b/<part>.json`; reproduction rules `phase_b_*`).
- **Docs:** The namespace `manybody` is layered (layer 0) and typed strictly.
- **The validation suite** was stored again: 209 records, 209 computed with this release; 1050 of 1050 checks equal their stored values bit for bit, 115 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.21.0.json` against 2.20.0: 115 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_pearcey.py`, `tests/test_two_colour.py`, `tests/test_qrs_molecular.py`, `tests/test_arnoldi_expm.py`, `tests/test_atomic3d.py`, `tests/test_sources_protocol.py`, `tests/test_driver_sampling.py`, `tests/test_response_table.py`, `tests/test_manybody_hf.py`, `tests/test_manybody_tdcis.py`, `tests/test_coulomb_orbits.py`, `tests/test_uppe.py`, `tests/test_maxwell_thick.py`, `tests/test_solids_dephasing_excitonic.py`, `tests/test_nondipole_attoclock.py`, `tests/test_stochastic_spectroscopy.py`, `tests/test_external_outputs.py` (new); `tests/test_pillarB_hierarchy.py` (the Phase B rungs and the verdicts of their cells), `tests/test_pillarE_suite_runner.py` (a temporary tree is no dependency).

## [2.20.0] — 2026-10-12

Phase A of the engine roadmap (the field survey of 12 October 2026, `docs/engine_roadmap_phase_a.md`): the shared kernels K1 (saddles), K2 (propagators), K3 (flux), K6 (continuum states) and K10 (an engine harness), the physics modules P1 (uniform orbits), P2 (atomic emission sources), P3 (quantitative rescattering) and P4 (resonances in transient absorption), each entering the model hierarchy with its consistency cell, and the routing fix the survey found. Gate G1 is scored: the orbit and Coulomb cells re-scored, C4, C5 and C7 consistent, and the 3D level has independent-code cells against Qprop 3.2.

- **Routing fix** (`hierarchy.registry`): the levels `macro/rzt` and `macro/harmonic-rz` applied only when `Scenario.system == "macroscopic"`, a value no scenario sets, so `hierarchy_report` never offered them; they now apply to jets with a stated pressure and length (`"macroscopic"` is read as `"jet"`). `SAEAtom3D` in `tdse3d.batch` and `docs/pillarB1_status.md` is `TDSEAtom3D`.
- **Saddles and uniform orbits (K1, P1)** (`semiclassical.saddles`, `semiclassical.uniform`, new): secant continuation of complex roots with step control; continuous branches of powers, signs and Hessian roots; the uniform (Airy) pair of two coalescing saddles, exact for the Airy integral through the coalescence (1.6e-14); Berry's Stokes multiplier (Ai on |z| = 6 within 0.75 %). The short and long orbits of a monochromatic driver followed through the cutoff, their complex cutoff (F(I_p/U_p) = 1.327 at 0.01, 1.237 at 4) and the uniform spectrum: cell C4 within 0.06-0.13 rms of the grid lines of the same periodic model from 1.8 U_p through the cutoff to 30 dB below the plateau (five configurations), where the saddle-point pair fails by 11-95 times the amplitude.
- **The orbit model with uniform tails** (`semiclassical.clamp_theory`, `tail="uniform"`; `uniform_tail_table`; the default unchanged bit for bit): without a matrix element the uniform tail is the model's Airy tail as U_p/omega grows. The orbit cells re-scored (`docs/a4_clamp_theory.py uniform`): c moves by -0.6 % on average (-4.2 to +1.8 %), the 8-cycle rms 0.153 (Airy 0.155), 16-32 cycles 0.045; the cutoff shape does not explain the 8-cycle deficit and the cells keep their verdicts.
- **Continuum states (K6)** (`tdse3d.continuum`, new; strictly typed): energy-normalized scattering states of any central potential on the FE-DVR grid (the radial equation with its outer end free, matched by least squares to Coulomb functions from their asymptotic series), phase shifts, quantum defects, dipoles in the length and acceleration forms, cross-sections, the recombination dipole of an electron returning along the field, elastic amplitudes. Hydrogen: Stobbe's cross-section within 4e-9, the forms within 1e-12; argon: Seaton's theorem within 2e-6, the Cooper zero of the d wave at 38.2 eV.
- **Quantitative rescattering (P3)** (`semiclassical.qrs`, new): the recombination factor C = d_exact / d_SFA for harmonics and the exact over first-Born backscattering for the photoelectron plateau. Cell C5: the plane-wave identity and hydrogen's Coulomb-corrected SFA within 3e-9 (`sfa-coulomb-3d-peaks` re-scored, unchanged). The argon plateau of round 8 re-scored: factors 0.70-1.24, 3D over the corrected SFA 5.8-15 against the factor 3 of the cell, a recorded failure.
- **Propagators (K2)** (`numerics.propagators`, new): Lanczos exponentials with the defect-based bound (Hermitian, and complex-symmetric for irECS), a fixed-size Krylov step that compiles under `jax.jit`, Chebyshev, the commutator-free Magnus integrator CFM4 and its triple jump (orders 4.01 and 6.03 measured), step doubling; `TDSEAtom1D.propagate_magnus`, against which the split operator's dipole error is 3e-4, 8e-5 and 2e-5 at steps of 0.1, 0.05 and 0.025 a.u.
- **Flux on the irECS grid (K3)** (`tdse3d.flux`, new; strictly typed): the surface record, iSURF (tSURFF over the pulse plus the resolvent remainder), partial-wave channels and window operators; hydrogen in a weak 27 eV pulse within 1.3e-5 of tSURFF after 200 a.u. of free propagation and 7e-5 of first-order theory. `TruncatedPotential` takes the scaled coordinates of irECS without a warning.
- **Atomic emission sources (P2)** (`sources.atomic`, new; `SOURCES["tdse_atomic"]`): the mean dipole and connected two-time kernel of the driven 1D atom (or the QED references' model atoms) by batched forward propagation with Yoshida steps. Cell C7: the photon numbers of two harmonic modes within 0.06 % of the exact electron-plus-two-modes wavefunction at cavity length 1e10 a.u.; at 1e6 the second order fails (2.60 and 1.63).
- **Resonances in transient absorption (P4)** (`atto_interferometry.fano`, new): continuum pseudo-states near threshold coupled to the bound singlets by the IR, the direct-ionization background, autoionizing states with Fano phases (Domke et al. 1996: sp2+ and sp3+) and dark states. Without them the 2.19.0 kernel bit for bit; the Fano line with fitted q = -2.769; the single-active-electron oscillator strengths sum to 0.998; the sp2+-sp3+ beat 1.179 fs (h / 3.51 eV = 1.178 fs).
- **Engine harness (K10)** (`benchmarks.performance.engine_harness`): time per step and peak memory against size for the new engines, with two on JAX's default device (the fixed-size Krylov step under `jax.jit` and the batched 3D TDSE of `tdse3d.batch.run_batch_jax`); CPU baseline `docs/data/engine_harness_cpu.json`; the same call on the cluster's CUDA image gives the GPU timings (a cluster task).
- **The model hierarchy:** 23 levels (`atoms/uniform-orbits`, `atoms/qrs`, `source/atomic-kernel`, `external/qprop-3d`, `atto/ata-bound`, `atto/ata-fano` added) and 39 cells (24 consistent, 8 inconsistent, 7 documented): C4, C5 (two), the re-scored photoelectron plateau, C7, the transient-absorption identity, and four independent-code cells of the 3D level against Qprop 3.2 from the stored comparisons of round 7.
- **Records:** `engines_uniform` (6 checks), `engines_continuum` (8, one recorded failure), `engines_numerics` (6), `engines_source` (4), `engines_fano` (5); `docs/phase_a_engines.py` (`docs/data/phase_a_engines.json`, shipped as `benchmarks/data/phase_a_cells.json`; reproduction rule `phase_a_engines`).
- **The validation suite** was stored again: 193 records, 19 computed with this release; 1021 of 1021 checks equal their stored values bit for bit, 29 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.20.0.json` against 2.19.0: 29 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_uniform_asymptotics.py`, `tests/test_continuum_qrs.py`, `tests/test_propagators_flux.py`, `tests/test_atomic_sources.py`, `tests/test_fano.py` (new); `tests/test_pillarB_hierarchy.py` (the routing fix, the Phase A rungs and cells).

## [2.19.0] — 2026-10-12

Two preprints integrated: the attosecond correlation interferometry of Shonfeld et al. (arXiv:2609.37838), in which two-mode bright squeezed vacuum perturbs high-harmonic generation, and the shot-resolved transient absorption of BSV-driven harmonics in dressed helium of Mor et al. (Research Square rs-9463610). Neither formalism was in the library, which had a free-parameter four-family model and a deterministic transient-absorption toy. Only the abstract of the first preprint and the equations of the second were readable, so the parameters are representative and the new checks are identities and signatures, not reproductions of the measurements.

- **Weak fields perturbing high-harmonic generation** (`semiclassical.perturbed_hhg`, new): the periodic Lewenstein dipole of a driver E0 cos(omega t) is expanded in the complex amplitudes of weak fields of any frequencies on its (t, tau) grid, as truncated power series in the first- and second-order changes of the action, the weak field in the ionizing field and the momentum shifts in the matrix elements; every multi-index has a periodic coefficient function whose Fourier coefficients are the line amplitudes at n omega + sum_j (a_j - b_j) omega_j (n + |mu| odd by inversion symmetry). Against the direct periodic SFA with the weak fields in the driver (Kr, 800 nm, 1e14 W/cm^2, weak fields at 0.6 and 0.4 of the driver, |eps| = 1e-4 a.u.) the third-order expansion reproduces the first-order lines within 2e-4 and the second-order one within 0.3-1.5 %, the error growing fourfold when the field doubles; the action alone (the perturbative quantum-orbit approximation of Dudovich et al.) misses the first-order lines by 7-24 %, most of it the momentum shifts in the matrix elements. The quantum-orbit picture (the action change along the complex orbits, exponentiated, for pulsed trains and delays) agrees with the action-only grid to 5 % (odd harmonics) and 13-20 % (sidebands) at 1600 nm and fails for the sidebands at 800 nm. A spectrometer model lets lines of one bin interfere by the overlap of their line shapes.
- **The orbit partition** (`semiclassical.sfa.orbit_partition`): selecting the short orbits with a window in the excursion time adds an edge term, suppressed only by the Fourier transform of the window's derivative at the rate dS/dtau >= I_p and not by tunnelling. The legacy tanh partition is clean at 1600 nm, but at 1200 nm its edge outweighs the orbits and the grid's group delays of H26-H38 miss the short orbits' recombination times by 543-875 as. Given `Ip` and `E0`, `orbit_partition` now returns an error-function partition whose width keeps the edge a factor 1e3 below the tunnelling factor; it follows the orbits within 19 as. The default is unchanged, so the stored records are unchanged.
- **Correlation interferometry with two-mode BSV** (`atto_interferometry.correlation_interferometry`, new): TMBSV shots are Wigner samples of the Gaussian layer's two-mode squeezed vacuum with the pump phase on <alpha_s alpha_i>, in independent coherence cells, compared with independent thermal arms. The module gives the signal and idler families 2N +- omega_{s,i}/omega and the even harmonics' two pathways, the closed g2 laws of the families (1 + 1/M; (M + 5)/M for the even lines of TMBSV; for independent arms 1 + [3 + 8 rho^2/(1 + rho^2)^2]/M, with rho the ratio of the two pathways), the delay oscillation of the even harmonics, the Pearson matrix, the time-domain fluctuations of each train and of the joint field, and a convergence report for the expansion order. Defaults are Kr, 800 nm, 1e14 W/cm^2, a 0.9 eV signal and 1e9 W/cm^2 per arm. The even harmonics oscillate with the BSV delay with visibility 0.81-1.00 for TMBSV and 0.04 for independent arms. The signal and idler families correlate at 0.997 (TMBSV) and -0.016 (independent arms), and the odd harmonics anticorrelate with them. The joint field's fluctuations relative to the two trains', R = F_joint/(F_s + F_i), swing between 0.21 and 1.79 from one half cycle to the next for TMBSV, the joint field nearly silent where each train alone fluctuates; they stay at 1 for independent arms.
- **Transient absorption of quantum-fluctuating XUV light** (`atto_interferometry.transient_absorption`, new): helium has the NIST singlet levels to n = 7 with dipoles of the single-active-electron Tong-Lin potential, the ground-state dipoles rescaled to Drake's 1s2-1s2p oscillator strength. The XUV acts at first order and the dressing IR to all orders (Strang splitting, the IR step exact in the dipole eigenbasis, the free decay after the IR in closed form), batched over the teeth of the comb and the delays. The XUV comb is BSV-perturbed HHG in xenon from the expansion above. Each shot gives its spectrum, and the preprint's analysis chain is checked against the true fields: the mean decomposition, the quadrature covariance, the ratio relation C r^2 - r + C = 0, the Hilbert-transform delay analysis, the retrieval of the generated field and of its shot amplitudes, the time-domain reconstruction and the collapse of the normalized histograms. For the half-integer H14.5 the covariance carries 99.5 % of the oscillation, the generated field is alpha E_in within 3e-3 of its power, and the histograms agree at all delays. The retrieval 1/2[DC - sqrt(DC^2 - A^2)] returns |alpha_+2 + alpha_-2*|^2, not the total generated power, when both mixing directions feed the harmonic, and fails where they cancel (H13.5). The deterministic toy `quantum_noise.stochastic_ata` is its analytic limit; it now retrieves from the fitted amplitudes (it used the analytic ones, which made its identity hold by construction).
- **Records:** `shonfeld2026` (9 checks: the expansion against the direct SFA, the action alone, the partition, the
  quantum-orbit train, the TMBSV samples, the g2 laws, and three signatures against independent arms) and `mor2026` (9
  checks: the helium model, the kernel against linear response, the mean decomposition, the quadrature covariance, the
  deterministic alpha and the ratio relation, the histogram collapse, the retrieval, the shot amplitudes and the time
  domain, the toy limit), both preprint-derived; arXiv:2609.37838 registered in `provenance`.
- **Docs:** S9; the package map, the README's capabilities and the status of Pillar C.
- **The validation suite** was stored again: 188 records, 11 computed with this release; 1003 of 1003 checks equal their stored values bit for bit, 18 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.19.0.json` against 2.18.0: 18 checks added; 0 removed; 1 claim changed (n_checks).
- **Tests:** `tests/test_perturbed_hhg.py`, `tests/test_correlation_interferometry.py` and `tests/test_transient_absorption.py` (new); `tests/test_provenance.py` (the two preprint-derived records).

## [2.18.0] — 2026-10-12

The remaining audit items: the partial and failed items of the re-audit at 2.16.0 that do not wait for the cluster, and the items of the audit at 2.14.9 that were not done. Two outcomes stay open by their result: the Coulomb-corrected SFA brings the plateau peaks of 3D hydrogen from 6.0-7.9 dB to 3.03-3.30 dB rms, short of the plan's 3 dB (a recorded failure), and B7 keeps tensor-network compression and multi-electron interfaces for later. GPU timings and the LiNbO3 and a-Si models wait for hardware and for data.

- **Pillar A, the theory core.**
  - **Exact derivatives (A1.1):** `theory.autodiff` wraps a functional written in `jax.numpy` (`JaxFunctional`) and gives its mode Laplacian and the Laplacian's powers exactly by forward-over-reverse differentiation; `normal_order_average(..., spec=DerivativeSpec(autodiff=True))` uses them, so the derivative error of the Moyal series is zero. `sfa_intensity_functional_jax` is the windowed SFA harmonic intensity in JAX: it equals the library's kernel to 6e-12 on real fields, and its exact Laplacian lies 8e-9 from the Richardson differences, inside their own error estimate (2e-6). JAX is optional (extra `jax`); `docs/a11_autodiff_reference.py` stores the quantities for environments without it.
  - **The multimode truncated Wigner (A2.1):** `dynamics.multimode_wigner` builds the Weyl symbol of M bosonic modes with linear couplings, parametric gain, self- and cross-Kerr terms and losses (sympy, in the `validation` extra) and integrates the truncated Wigner equations (Heun, Ito noise of the losses). It is exact for quadratic Hamiltonians (40,000 trajectories within 1.8 standard errors of the exact covariance, the third-order term identically zero) and equals the single-mode predecessor trajectory for trajectory. Its diagnostic is the first neglected Moyal term: the integrated ratio I3 of the third-order to the first-order rate of probe moments (up to fourth order, with the pair moments that carry cross-Kerr phases) stays at 0.004 where a Kerr-evolved coherent state's mean amplitude is right (alpha = 3, chi t = 0.04, error 0.0013) and reaches 0.20 where it fails (alpha = 1.5, chi t = 0.8, error 0.066), flagged invalid.
  - **The positive-P route with the minimal gauge (A2.2; the failure of cluster task R6-4):** among the factorizations of the normally ordered covariance, the Takagi factor (the minimal gauge) has the least spread, the covariance's nuclear norm, and an average exists in it wherever the functional grows more slowly than the Gaussian decays. For the bilinear functional of squeezed vacuum the minimal-gauge quadrature gives the exact (1 - c^2)^(-1/2) at c = 0.8, where the canonical gauge diverges, and neither converges at c = 1.2, where no average exists. A split-P route takes the anti-squeezed quadrature as real fields and the squeezed one through its continued Gaussian moments, with the same domain. On R6-4's strong-field functional the two agree within 5e-9 at nbar >= 256; at nbar = 16 the average does not exist, which is what R6-4 met, and the full kernel's multi-cycle returns (about 50 oscillations per unit of the noise) defeat any quadrature, while the one-cycle excursion window converges (9e-3 against 2e-10 between the finest spacings). `docs/a22_positive_p.py`; record `positive_p_gauge` (6 checks).
  - **The jet and the second-order closure (A2.3):** `correlations.jet` supplies the collective decomposition with the dipoles and intrinsic variances of a real jet: the emitters per coherence cell N_c = 3 rho L lambda^2/(8 pi), the phase-matched build-up of each element (`propagation.macroscopic_bsv.phase_matching_amplitude`), the transmission of the intrinsic light, the driver's shots and the focal shells; the intrinsic share is s/[s + (1 - s) G] with G = N_c F_eff/tau. For H19 of argon under single-mode BSV at 0.1 bar and 1 mm, G = 6.1e4 and a single-emitter share of 0.31-0.86 leaves 7e-6 to 1e-4 of the jet's emission to dipole fluctuations (1.1 % at most over 1 mbar-1 bar and 0.1-10 mm); with the dipoles and variances of the few-mode QED engine (neon, H15 and H17) below 1e-6. Against the exact propagation of 1-6 two-level emitters under BSV the second-order closure overstates g2 by 15 % (H3) and 3.3 % (H5) for one emitter and by 1.8 and 1.7 % for six, the third-order cumulants carrying most of the difference; a global closure over the driver gives g2 = 2.0 against 5.8, and its third cumulants vanish by the driver's parity, so they cannot flag it. `docs/a2_multimode_jet.py`.
  - The record `theory_core` gains 7 checks (A1.1, A2.1, A2.3).
- **Pillar B, the model hierarchy.**
  - **The 3D solver (B1.4-B1.7):** batched shots (`tdse3d.batch.run_batch`: one state phi[s, l, j], the arithmetic of the single run, used by `SAEAtom3D.response_batch`) and a JAX back-end (`run_batch_jax`, within 3e-14 of numba on the CPU; no GPU timing is claimed); fields of any polarization (`tdse3d.polarized`: all (l, m) channels, the dipole step rotated by Wigner matrices; a field along x is the rotated z run to 6e-14, the helicities of an elliptical field are mirror images, a circular driver keeps only the fundamental (H3/H1 9e-9 against 2e-4 for linear), and the counter-rotating bicircular driver forbids 3k and gives 3k + 1 and 3k + 2 the helicities of omega and 2 omega); infinite-range exterior complex scaling in the velocity gauge (`tdse3d.irecs`: the inner dipole of a 400-bohr box within 9e-8 with 131-141 radial points instead of 1161, 41 s against 367 s); adjoint gradients of the propagation with respect to the field (`tdse3d.adjoint`, equal to central differences within 3e-7). `docs/b1_methods.py`; record `tdse3d_methods_b1` (9 checks).
  - **Solids (B2):** symmetry reduction of the k-grid with a dynamical test of each operation (`solids.sbe_tools`), step-size control by step doubling, and k x shot batching, each reproducing the full computation; a thin film propagated by Maxwell's equations on a Yee grid with the SBE as its current (`solids.maxwell_film`: a Lorentz slab transmits as the closed form within 2e-5, an SBE film radiates its current as a sheet); published band models of Si, hBN, graphene and MoS2 at their high-symmetry points; and the first independent SBE code: the velocity-gauge SBE agree with CUED (Wilhelm et al. 2021) on its Dirac tests to 2.3e-5 of the largest current (`benchmarks.independent.cued_sbe`, the stored references `benchmarks/data/external/cued_dirac_velocity.json` with their hashes; `docs/b2_cued_reference.py`). Record `solids_b2` (6 checks); `independent_codes` gains the CUED comparison.
  - **The PDC source (B4):** pump depletion shot by shot (`bsv_source.depletion_spatial.depleted_pdc_shots`: the Schmidt modes share one pump, the photon budget exact in every shot; three modes, g2 2.56, 2.34 and 2.02 for pumps of 1e5, 1e3 and 300 photons) and the transverse modes of collinear PDC in orbital-angular-momentum sectors (`spatial_schmidt`: K = 1.81 for the exact sinc kernel, against 2.86 in the double-Gaussian approximation of Law and Eberly). Record `pdc_depletion_b4` (5 checks).
  - **Quantum orbits for pulses (B6; R6-6):** `semiclassical.quantum_orbit_sfa` takes the birth integral of the depleted Lewenstein dipole of a sin^2 pulse at its complex saddles, at a cost linear in the pulse length; against the grid SFA with the same bound state (hydrogen, 800 and 1600 nm, 8-100 cycles) the plateau peaks agree within 0.16 decades rms about an offset of at most 0.17, the peak-envelope -25 dB ends within 0.20 order, and c within 5 % (1.68 against 1.63 at 8 cycles). Its branches are defined at every length: c = 1.58 (short) and 1.91 (long) at 8 cycles, 1.88 and 2.18 at 100, where R6-6's excursion-time partition failed from 16 cycles. `docs/b6_quantum_orbits.py`; record `quantum_orbits_b6` (9 checks).
  - **The Coulomb-corrected SFA (B6):** `semiclassical.coulomb_sfa` multiplies the SFA's amplitude by the square root of the exact 1s photo-recombination cross-section over the plane-wave one (Stobbe; quantitative rescattering) and its birth term by the PPT Coulomb factor. Against Qprop's 3D spectra of hydrogen (1-2.5e14 W/cm^2, H9 to the cutoff, mean offset removed) the peaks move from 6.0-7.9 dB to 3.03-3.30 dB rms, short of the plan's 3 dB at every intensity: the recorded failure `quantum_orbits_b6/coulomb_corrected_sfa_within_3_db_of_3d` and the inconsistent cell `sfa-coulomb-3d-peaks`. An eikonal Coulomb phase along the saddle trajectories worsened the agreement (4-9 dB) and is not used. `docs/b6_coulomb_sfa.py`.
  - **The cylindrical electron (B7):** `qedhhg.cylindrical` solves hydrogen in a linearly polarized field exactly in three dimensions for m = 0, on a (rho, z) grid with the core parameter fitted to the exact I_p, alone or coupled to two quantized harmonic modes (`CylindricalHarmonicQED`). Against Qprop's 3D runs at 1-2.5e14 W/cm^2 it ionizes within 3.6 % and its plateau peaks agree within 0.5-1.0 dB rms, where the 1D soft-core atom ionizes 2.3-12 times too much and misses the peaks by 4.9-6.2 dB; at first order its harmonic amplitude is the classical dipole's (1.3e-4 at H3), and 79 % (H3) and 55 % (H5) of its photons come from dipole fluctuations at 1e14 W/cm^2. It is the hierarchy's level `atoms/cylindrical`, with two consistent cells. `docs/b7_cylindrical.py`; record `cylindrical_qed_b7` (4 checks).
  - **The consistency matrix:** 29 cells (26 at 2.17.0): 15 consistent, 7 documented and 7 inconsistent; 17 levels.
- **Pillar C, the questions.**
  - **Back-action slab by slab (C2):** `qhhg.backaction_slabs` propagates a shot through a jet cut into slabs with exact photon bookkeeping (one slab is the joint mixture; with 1e12 atoms one slab would pay more photons than the driver has, the slabs do not), maps the fixed driver's validity over density and length (the length where depletion reaches 1 % falls fourfold for a fourfold density), and gives the fidelity of the conditioned driver to the ideal kitten (equal to the Wigner overlap; a bright fluctuating driver keeps 0.02 in the fixed frame and 0.9997 in the shot-locked one). `backaction_c2` gains 5 checks.
  - **Witnesses of electron-light entanglement and their budgets (C3.6):** `strong_field.entanglement_witness`: the coupled Gaussian state and its PPT test, the proof that momentum-resolved statistics witness nothing (the dephased separable state reproduces them), the EPR-Reid witness with its closed-form product, and event budgets: about 2e16 events for one electron, 143 shots of single-mode BSV against 246 of a coherent driver with 1e9 atoms. `entanglement_c36` gains 5 checks.
  - **Molecules (C5):** `tdse3d.molecular_dyson` (PySCF, optional): Dyson orbitals from Koopmans or full CI (H2: ionization energy 0.5979 hartree against Koopmans' 0.5922, pole strength 0.956, the sum rule exact), plane-wave transforms and bound-free dipoles, orientation averages on Lebedev rules, and the circular dichroism of the photoelectrons, which vanishes after orientation averaging in the plane-wave approximation (3e-10 over 5,600 orientations, against 0.60 at one orientation of H2O2); rotatory strengths with their origin and mirror limits. `molecules_c5` gains 4 checks; `docs/c5_dyson_reference.py` stores the PySCF quantities.
  - **Attosecond trains with depletion (C7.1):** `atto_interferometry.depleted_trains` builds each shot's train from the short quantum orbits over its whole depleted pulse. Under single-mode BSV (argon, 1.5e14 W/cm^2) the timing jitter within the half-cycle is 66 as (43 as without depletion; the flat-plateau model of prediction 550a5151 gives 119 as), depletion moves the trains of strong shots to the leading edge (the train's centroid jitters by 1.12 fs, 68 as without depletion), and the shots beyond saturation (7.1 %) carry 20 % of the XUV energy. `docs/c7_depleted_trains.py`; `attosecond_c7` gains 3 checks.
- **Pillar D, validation.**
  - **Nuisances (D2):** the pulse duration (lognormal) and the mode number (the measured g2 as a truncated prior) join the intensity calibration as nuisances of the apparatus (`expdata.apparatus`), marginalized jointly on a tensor rule; Spasibko's g3 and g4 marginalized over the participation (chi2 0.85 for 2 degrees of freedom). `apparatus_d4` gains 2 checks, `spasibko2017` 1.
- **Pillar E, software.**
  - **Data deposits (E1):** `ultrafastq.data` (`fetch`, `verify`, `stage`; `python -m ultrafastq.data`) fetches the large run stores (the compact returns of cluster rounds 7 and 8) from the cache, mirrors or their DOI, each file verified by its size and SHA-256 and streamed to a temporary file that is renamed only when it verifies; offline mode; `deposits.json` names each deposit, its files, licence and the data the repository derives from it. `docs/round7_extract.py` and `docs/round8_extract.py` read through it.
  - **Workflows (E2):** `workflows/ensemble` (the ensemble of the native 3D solver or of the undepleted SFA as jobs, each point accepted against `docs/data/ensembles/`) and `workflows/external_references` (every comparison with an independent code in its own job, every stored reference verified; the acceptance run: 17 comparisons passed, 6 references verified).
  - **Code quality (E6):** strict typing extends to `gaussian_multimode`, `tdse3d` and six modules of `benchmarks` (claims, bindings, evidence, evidence gates, protocols, independent codes), 14 namespaces and modules, 8,259 lines (47 files; 1,811 at 2.14.9); the coverage of the fast tier is 80.8 % of the lines (the cores 93.8-100.0 %, the lowest `uq`; each floor one point below its measurement rounded down to a whole percent).
  - **README and Fig. S2:** S9). Fig.
  - The reproduction manifest names the stored results of this release (nine rules, three stored entries); the clamp-scan workflow gains the long-pulse points of rounds 2 and 3 (100, 300 and 1000 cycles).
- **Fixed, found by the tests that raise the coverage of the cores (E6):** `units`: the torr is 101325/760 Pa exactly (it was 133.322368, 3e-9 relative), the conversions read the built-in table first, so a unit it holds converts the same with or without pint, and pint's registry is built once; `results`: every tuple field of a stored result is read back as a tuple (only `band` and `orders` were); `states`: the exponential intensity law of two-mode BSV is finite at I = 0; `citation`: a dataset whose reader (h5py) is not installed no longer stops the citation list; `serialization`: a file saved without the `.npz` suffix that NumPy appends is found when loaded; `hybrid`: the reduced field's Gaussianity is tested by its relative entropy of non-Gaussianity (the third cumulant missed Fock states and cats); `expdata.uqdata`: a dataset is noted for citation once it has loaded, not before. Found by the release's own tests: a validator that this release extends (`benchmarks.records_methods`) keeps the identity of the one it extends, so every stored record names its validator; the four papers behind the band models of Si, hBN and MoS2 are registered in `provenance` with their journal references.
- **The validation suite** was stored again: 186 records, 163 computed with this release; 936 of 936 checks equal their stored values bit for bit, 67 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.18.0.json` against 2.17.0: 67 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_pillarA_autodiff.py`, `tests/test_pillarA_multimode_wigner.py`, `tests/test_pillarA_positivep_gauge.py`, `tests/test_pillarA_jet.py`, `tests/test_pillarB1_batch.py`, `tests/test_pillarB1_polarized.py`, `tests/test_pillarB1_irecs.py`, `tests/test_pillarB1_adjoint.py`, `tests/test_pillarB_sbe_tools.py`, `tests/test_pillarB_materials_film.py`, `tests/test_pillarB_pdc_depletion_spatial.py`, `tests/test_pillarB_quantum_orbits.py`, `tests/test_pillarB_coulomb_sfa.py`, `tests/test_pillarB_cylindrical.py`, `tests/test_pillarC_backaction_slabs.py`, `tests/test_pillarC_entanglement_witness.py`, `tests/test_pillarC_molecular_dyson.py`, `tests/test_pillarC_depleted_trains.py`, `tests/test_pillarD_bindings.py`, `tests/test_pillarD_nuisances.py`, `tests/test_pillarE_data_fetch.py`, `tests/test_pillarE_workflows_e2.py` and `tests/test_core_coverage_{citation,results,states,units}.py` (new); `tests/test_architecture.py` (the function-level upward edges), `tests/test_pillarD_independent_codes.py` (the CUED comparison), `tests/test_pillarE_quality.py` (the strict namespaces), `tests/test_pillarD_apparatus.py` (the two nuisance checks of `apparatus_d4`).

## [2.17.0] — 2026-10-11

The audit closure: the items of the re-audit at 2.16.0 that no longer wait for the cluster. Four items that waited for cluster results (the orbit model against round 7's unbiased c, the 3D numbers credited to both codes, the round-8 notes of the C3 and C4 questions, the second C4 prediction), twenty partial items and five failures are completed, fixed or settled; rounds 9 and 10 run meanwhile. Two corrections come with them: the thin-target model's focal average was 6 % low, so the C6 prediction is superseded, and the Pillar C questions read every driver that was not BSV as single-mode BSV.

- **Pillar A, the theory core.**
  - **Routes** (`qhhg.routes`): `wigner` (the truncated Wigner average, its validity from the first Moyal term), `qed-fock` (the exact two-mode QED engine) and `lindblad-trajectories` (the open electron-field dynamics with an ionization sink) are registered, and every route returns a budget, the five legacy ones from what their native outputs hold (the bootstrap over shots or the node quadrature of the ensemble levels, the Fock truncation, the expansion's last term, the Husimi sampling).
  - **Driver states:** a multimode BSV driver takes unequal Schmidt weights (`mode_weights`; its intensity law then has the participation number of modes), and `drivers.phase_space.multimode_phase_space` turns any multimode Gaussian state of the library's convention (the Schmidt modes of `bsv_source`, with their correlations) into a driver state; `phasespace.from_quadratures` converts a state of the quadrature convention (interleaved x, p) to the phase-space engine's complex amplitudes.
  - **Derivatives:** Hutchinson's estimator of the trace of the Hessian (`theory.expansion.hutchinson_laplacian`, `DerivativeSpec(hutchinson_probes=K)`): 2K responses per Richardson level instead of 4M, exact for a Hessian diagonal in the quadratures.
  - **The cost of the first correction** (plan item A1.3; `docs/a13_correction_cost.py`, `docs/data/a13_correction_cost.json`). The stencils reuse the classical average's responses at the samples (`f0`; `normal_order_average` passes them), and `DerivativeSpec(richardson_fraction=f)` takes the finer Richardson levels on a fraction f of the samples only, where they measure the error of the first level. Against the classical (Wigner) average of 64 samples of single-mode BSV: with two Richardson levels at every sample (8 responses per sample) the first correction costs 8.0 times the classical average with the SFA and 8.1 with the 1D TDSE; with one level (4) 4.2 and 4.3; with the second level on 1/8 of the samples (4.5) 4.6 and 5.0, within the plan's bounds of 5 and 10; four modes cost 18.4 with the stencil and 8.1 with four Hutchinson probes. The ratio is a tracked kernel (`moyal_first_correction`).
  - **Independent codes for the detectors and the open dynamics** (A3.1, A3.2; `benchmarks.independent.detectors_qed`, in the record `independent_codes`): the photon-number-resolving POVM with loss against The Walrus (24 cases, 3e-16 against 1e-12), the homodyne POVM, also on a twin beam heralded by a click, against QuTiP (7e-9 and 2e-11), and the open few-mode QED engine against QuTiP's master equation and its no-jump evolution (at most 27 % of each tolerance; the library's Trotter error measured by halving the step). They replace the three Strawberry Fields comparisons of the plan, which version 0.23.0 cannot run with SciPy >= 1.14. The jump adapter conditions the emitted light on the whole jump record (`TrajectoryResult.condition`).
  - **The orbit model of c re-tested** (A4.1; `docs/a4_clamp_theory.py`, section `round7_unbiased`) against round 7's
    unbiased c, 12 points up to 32 cycles, each read with the SFA ensemble's end measure and round 7's I_sat: with the
    peak-envelope end it meets the plan's 5 % at 16 and 32 cycles (4.7 % rms, mean ratio 1.00) and is 15 % low at 8
    cycles; the dense-spectrum median on synthesized comb spectra gives the 8-cycle points within 6.4 % but its comb
    is too coherent for longer pulses.
  - **New records:** `scaling_laws` (8 checks: each law of `theory.laws` inside its domain against a model of the library computed in the run) and `theory_core` (12 checks: the closed forms and exact limits of `tests/test_pillarA_*.py` with evidence labels).
- **Pillar B, the model hierarchy.**
  - **Levels and records:** every one of the 16 levels names the records that test it (`Level.records`; 11 named none).
  - **The consistency matrix as records:** 26 cells (18 at 2.16.0; the plan asks for 25), 13 consistent, 7 documented and 6 inconsistent, each the check of a record: the new record `consistency_matrix` (10 checks) computes the cells that no other record carries (the 1D and SFA levels against the stored 3D TDSE, the thin jet in the (r, z) and (r, z, t) models, the PDC source against the Gamma law, the orbit model against round 7's unbiased c), and the other cells name the checks of `cluster_round7`, `cluster_round8`, `tdse3d_hydrogen` and `photoelectrons`. Inconsistent cells are recorded failures.
  - **The propagation level as a record:** `propagation_b3` (6 checks: the propagated driver and the (r, z, t) level against closed forms and exact limits).
  - **The SAE ionization potentials (B1.5):** the converged FE-DVR levels of the Tong-Lin atoms lie -0.20 (He), -0.82 (Ne), -0.49 (Ar) and +0.99 mHa (Xe) from the measured ionization potentials, converged to 1e-11 a.u.: the plan's 1e-4 a.u. is a limit of the potentials' parameters, which the check `tdse3d_round4/tong_lin_levels_against_the_measured_ionization_potentials` (MP, at most 1.5e-3 a.u.) states; it moves the cutoff by at most 0.02 order at 800 nm.
- **Pillar C, the questions.**
  - **Routes and their validity** (`questions.core`): `QuestionRoute` registers each route of a question with the drivers it takes, how it averages over the driver, its observable and photon order, its conditions (marginal or invalid) and its assumptions; `route_validity` judges a scenario against them and the operator ordering (`ensembles.ordering.average_validity`, the ordering-error law of `theory.laws`, marginal above 1 %); every answer carries it (`Answer.route_validity`, also in registered predictions), its verdict is the worse of the question's and the route's, `ask(route_report=True)` adds the engine's own report, and a driver outside a route is refused before running. All 18 questions have registered routes (19 routes).
  - **Fixed: the questions misread the driver's statistics.** The Pillar C questions read every driver that was not BSV as single-mode BSV, a coherent one included, and an arm of a twin beam as degenerate BSV. `questions.intensity_law_modes` gives each statistics its law (degenerate BSV M, twin-beam arm 2M, thermal 2 in the convention k = modes/2; coherent: none), and C2, C3, C6 and C7 take it. The same error in the library's core: an M-mode twin-beam arm is M thermal modes (k = M), but `experiment._gamma_shape` and `BSVDriver`'s amplitude and photon distributions took the degenerate k = M/2. No record of the suite drives an ensemble with a twin-beam arm, so no stored value changes.
  - **Two drivers:** scenario kinds `two_colour` (a second field by ratio, frequency, phase and delay on a coherent, BSV or thermal base) and `bicircular` (counter-rotating circular components, either one quantum).
  - **Five catalogue questions** (`questions.catalogue`): `photoelectron_spectrum` (C3: the end of the ensemble photoelectron spectrum along the axis in U_p, from the comb-averaged falling envelope on an energy grid that extends itself until the ensemble's end lies inside it), `electron_number_statistics` (C3: g2 and the detected Fano factor of a tip through the counter's channels), `solid_harmonic_yield` (C4: the ensemble-to-coherent yield and the interband end), `harmonic_modes` (C6: the Schmidt number) and `certification_budget` (C7: the events a certification of squeezing needs with the detector's dark-count kurtosis; Monte Carlo certificate). 16 of the plan's 18 questions exist; edge and bulk emission and chiral dichroism remain.
  - **C3 and C4 notes from round 8:** `electron_clamp` gains the route `sfa-shots` (the SFA's rising single shots, keyed by the target's rate model) and its orbit-model notes read the refined round-8 levels; `solid_clamp_share` names the zone average tested along Gamma-M and Gamma-A.
  - **Registered: the second C4 prediction** (`docs/c4_register_ceiling.py`): the interband end of single shots of ZnO along Gamma-A, H18.3 with the window H17.4-H19.2 over 0.15-0.45 V/A as its model range (R8-4), under `solid_harmonic_yield`; claim `claim:c4_ceiling_prediction`.
  - **C6: g2 against the jet's length and position** (`propagation.quantum_phase_matching.focused_jet_statistics`, `docs/c6_geometry.py`, `docs/data/c6_geometry.json` packaged as `benchmarks/data/c6_geometry.json`): the focused model of `propagation.macroscopic_bsv` for every shot of a table, against the thin target at the jet's centre. For H19 of argon at 0.1 bar in a 30-um focus: 3.50 for the 1-mm jet at the focus (thin target 3.98), 3.50-4.32 for 0.25-4 mm, rising off focus to 6.82 one Rayleigh length before and 9.45 after; the radial lines and slices doubled move them by at most 1e-3. `harmonic_rz` is not used for it: at its defaults it is unconverged in the slices (16.7 against 5.1 at 4 mm) and radially for the strongest shots. Three checks of `collective_c6` (the exact focal integral against the node sum; a short dilute jet radiates the focal integral; g2 rises off focus).
  - **Fixed: the thin-target model's focal average was 6 % low.** It summed 48 nodes uniform in the log of the local intensity, and the step of the integrand at the bottom of the single-atom grid left the sum converging as 1/n (3.74, 3.85, 3.92, 3.95, 3.97 at 48-800 nodes); `macroscopic_shot_yields(focal="exact")`, now the default, integrates it in closed form on the grid's interpolation. The prediction 7b5a6007 (3.747) is superseded by 6dc02cba (3.983, with the focused jet's 3.50 as a model range; `docs/c6_register_predictions.py`); the claim on it names the live entry (`live:macroscopic_harmonic_g2`).
  - **The photoelectron ensemble** returns its bootstrap replicas (`spectrum_replicas`), and `qo_core.adapters.PhotoelectronResponse` passes the SFA's rate model and core.
- **Pillar D, validation.**
  - **The reproduction validators read the uqdata datasets** (D1): `heimerl2024` through `expdata.uqdata.heimerl_rows` (the dataset gained the coherent tails P(N >= 30) and the estimated recorded pulses), `spasibko2017` through `spasibko_tables` (the Methods' g(n) of the BSV pump and the pseudo-coherent beam), the Rasputnyi Fig. 3 loader through `rasputnyi2024`; value for value as before (`docs/convert_uqdata.py`, converted 2026-10-11).
  - **The ensemble cutoff's seed certificate** (D5): `ensemble_cutoff` certifies the Monte Carlo over shots that the policy asks of it (4 seeds at n and 2n shots; `certify_seeds`), beside the time sampling; the stored certificate: the mean end over 4 seeds moves from 96.72 to 96.94 from 128 to 256 shots, but the seeds' ends spread with a standard error of 1.24 orders at 256 shots (the policy's tolerance: one order): not converged, so the answer at the default 128 shots is marked marginal and its end is uncertain by a few orders (the stored answer, H99.7, is one seed).
  - **Claims name live predictions:** `benchmarks.claims.prediction_ref` resolves an id prefix or `live:<question>` (the one entry of a question that no entry supersedes), so a claim follows a correction; the generator writes each prediction claim's 8-character id as `\<macro>Id`.
- **Pillar E, software.**
  - **The locks installed and tested again** (`docs/lock_tests.py`, `docs/data/lock_tests.json`): the 7 CPU locks (core, dev, docs, paper, test, validation, workflows) install with `--require-hashes` into new Python 3.12 environments, the wheel on top without dependencies, every namespace imports and the smoke validators pass (the data-reading records where the lock holds the validation extras, the two uqdata validators elsewhere); the CUDA lock is checked against the index without its CUDA wheels: its 50 pins exist, its 726 hashes are digests of their releases' files, and each pin has a file for CPython 3.12 on x86-64 Linux. At 2.14.2 only the validation lock had been installed.
  - **The ensemble layer's overhead** (E3): the coherent reference at the mean field now rides in the batch of the nodes (`media.GasJet.independent_batch`), the SFA batch runs its shots one after the other on one thread (one thread of the compiled batch was slower than the loop), and the overhead is measured against the responses the ensemble needs, the reference included: 3.3 % on 2 cores (the median of 9 alternating timings of the ensemble and of its responses batched), against the plan's 5 % (9.0 % at 2.14.6, most of it the reference shot run alone after the batch); the first Moyal correction is tracked as `moyal_first_correction` (4.13 times its classical average).
  - **The heavy tier** holds the records above 5 min on one core (`tdse3d_native`, `delapena2026entanglement`); the seed certificate of the ensemble cutoff is computed with the certificates at release.
  - **The focusing tables' end measures** (`docs/focused_end_measures.py`, `docs/data/focused_end_measures.json`; the
    audit's failure "focused ends unconverged"): the end of the falling envelope (its plateau level read from the
    envelope, which fills the valleys between the harmonics) converges 67 of 96 ends at 800 nm and 18 of 34 at 1600
    nm, against 80 and 14 for the crossing; the mean crossing over 20-30 dB converges 80 at 800 nm (largest change 1.4
    orders against 7.6) but 8 at 1600 nm.
- **The validation suite** was stored again: 180 records, 144 computed with this release; 891 of 893 checks equal their stored values bit for bit, 2 changed, 43 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.17.0.json` against 2.16.0: 43 checks, 1 claims, 2 predictions added; 0 removed; changed: certificate:ensemble_cutoff (converged True to False); 4 claims changed (c6_g2_jet, c6_g2_prediction, n_checks, n_known_failures).
- **Tests:** `tests/test_pillarC_routes_catalogue.py` (new: the routes and their validity, the driver statistics, two-colour and bicircular drivers, the five questions, the exact focal integral), `tests/test_pillarA_core.py` (the first correction reuses the classical values; the Richardson subset), `tests/test_pillarC_questions.py` (the seed certificate), `tests/test_pillarB_hierarchy.py` (levels and cells carried by records).

## [2.16.0] — 2026-10-10

Cluster round 8 integrated: the 3D part of the C1 flagship, argon photoelectrons in 3D, the electron clamp, the zone-averaged solid clamp of ZnO, tilted and two-colour H2+. Its merge used measures or designs that did not answer its questions; every family is re-analysed. The round exposed an aliasing time step in the SFA's photoelectron spectra, now fixed; the SFA gains the 3D TDSE's potential and a zero-range core for its rescattering, and with them computes the electron clamp at the registered configurations, which scores the C3 predictions; the FE-DVR solver is checkpointed. Round 10, the final cluster round, is bundled.

- **New: the record `cluster_round8`** (20 checks; `docs/round8_analysis.py` re-analyses the returned runs into `docs/data/round8/round8_derived.json`, packaged as `benchmarks/data/cluster_round8.json`; `docs/round8_local.py` computes what it compares them with: the SFA of R8-2's pulses and the ZnO spectra at the midpoints of R8-4's field grid; `docs/round8_extract.py` extracts the operator's compact results).
  - **Passed:** the 1D TDSE's g2 within the model spread of the 3D TDSE at every order H3-H25 (R8-1; the tolerance, 0.62 decades, set after the results returned: the plan stated none), no order squeezed in any model, depletion clamping the 3D bunching (g2 at most 6.3 at H9-H25 against at least 22.7 undepleted); argon's length-gauge yields at most one, and the velocity gauge needing half the step (round 4's artefact also sets the photoelectrons; R8-2); the design limits that left c_e undetermined (R8-3); the breakdown field, the zone-averaged interband share beyond breakdown (0.748 over H9-H20, against 0.756 on one line; the merge's 0.322 used the total spectra), its convergence in the quadrature (0.0016 from 102 to 774 nodes) and the interband end against the band ceiling (R8-4); the aligned minimum of H2+ (1.291 a.u.) and the norm of the two-colour runs, whose even harmonics are the 2 omega response (R8-5, R8-6).
  - **Recorded failures** (`validation.RECORD_KNOWN_FAILURES`): the SFA's g2 at H3 outside the model spread (-0.73 decades; R8-1); argon's 3D plateau end at 0.7 x 4.25e14 W/cm^2 20 % below the cutoff law (the energy grid ended at 12 Up), and its plateau 100-300 times the first-Born SFA's with a Yukawa core and 4-11 times with its own Tong-Lin potential (R8-2); the zone-averaged spectrum of ZnO against Ghimire et al. 2011 (no end within H40 at 0.589 V/A, as for one line); tilted H2+: the minimum does not follow k R cos(theta) = pi inside the plateau (smoothed over the fringes of the gated burst it lies at 1.32-1.33 a.u. at 0-60 degrees), and its convergence in m at 80 degrees (R8-5); the even-harmonic floor of the reference run of R8-6 (1.3e-2 of the odd ones at H30, not 100 times below), so the round's scores of prediction 877f0f4a are not used.
- **Fixed: the SFA's time step aliased photoelectron spectra.** `semiclassical.sfa_photoelectron_amplitudes` chose its step from the phase curvature alone. Above the energy where the integrand's largest local frequency, (sqrt(2 E) + A_max)^2 / 2 + Ip, reaches 2 pi / dt, the spectrum carries images of the plateau at about n 2 pi / dt, up to the plateau's own level; they move with dt and vanish when it is refined (round 8's R8-3a: every hydrogen single shot and 10 of 16 argon ones reached past that energy). The function reports the onset (`alias_onset_energy`), warns beyond the alias-free energy with a 10 % margin (`SFAAliasWarning`, `alias["ok"]`), and gives the number of time points free of images up to a stated energy (`alias_free_points`).
- **New: the rescattering core of the SFA** (`core=`): the Tong-Lin potential of the 3D TDSE (`tong_lin_form_factor`, its Coulomb tail screened), or `"zero_range"`, the Yukawa core's short-range limit (the contact potential of the backscattered plateau of Becker, Lohr and Kleber), for which the inner integral does not depend on the final momentum, so the rescattered amplitude costs as much as the direct one. `chunk=` computes the final momenta in blocks of bounded memory; the results do not depend on it, and the Yukawa and Tong-Lin amplitudes equal those of 2.15.1 bit for bit.
- **Changed: the SFA electron clamp** (`strong_field.electron_clamp`). `sfa_rescattered_envelope` reads both directions along the polarization axis (`axis="both"`, the default; `"forward"` is the definition of 2.9.3), rescatters on the zero-range core by default and takes an alias-free step; `comb_average` no longer averages the ends of a grid with zeros of the log. New: `sfa_clamp_factors` (both means from one set of single shots on one energy grid, alias-free to its top; `sfa_clamp_factor` wraps it), `orbit_c_e_on` (the orbit model on the same nodes and single shots, the like-for-like reference), `falling_envelope` (each SFA spectrum's end is taken on it, which leaves the orbit model's spectra unchanged), `rising_ends` and `c_e_from_ends` (the inversion: the lowest single-shot intensity that reaches the ensemble end). Results (`docs/c3_sfa_clamp.py`, the single shots refined where c_e lies): the level of c_e is 2.02 for four-mode BSV of hydrogen with ADK, 6.5 % above the orbit model on the same nodes and single shots; under single-mode BSV 4.96 for hydrogen (-6.1 %) and 4.29 for argon (-28.2 %): argon far outside the model term of 6 %, the others just beyond it (documented failure `photoelectrons/sfa_electron_clamp_against_the_orbit_model`). Beyond a few I_sat the SFA's single-shot ends jump between a main plateau and its shoulders (argon: 26.3, 21.2 and 22.9 a.u. at 4.7, 5.1 and 5.6 I_sat), so its c_e depends on the single-shot grid (argon: 3.36 and 5.22 at x = 0.35 and 0.5 on the 13 registered shots, 3.60 and 4.98 with 15 more).
- **Scored: the C3 predictions** (`docs/c3_score_predictions.py`). The SFA's levels at the registered configurations score both predictions as consistent within the systematic ranges: hydrogen 4.96 +- 0.19 against 5.47 (pull -2.7), argon 4.29 +- 0.19 against 5.89 (pull -8.5); both lie inside the definition range of the end (2.1 lower with the fixed reference energy). The uncertainty combines the ensemble's nodes (the orbit model on the same nodes against its converged level) and the single-shot grid. Evidence class MI: a second model of the library tests the model term, not the predictions; the record `predictions` has 14 checks.
- **Registered: the C4 prediction `solid_clamp_share`** (`docs/c4_register_predictions.py`): ZnO along Gamma-M at 3.25 um, single-mode BSV at 0.2 of the breakdown intensity, the share of the above-gap interband yield (H9-H20) emitted beyond breakdown, 0.758 from round 8's zone average on the field grid refined near breakdown; its budget: the definition range of the breakdown criterion (down to 0.105 at 10 n_c, 0.431 at 3 n_c) and the field grid (0.010); certified in the quadrature's nodes (102-774). Solids now pass the evidence gates.
- **Fixed: the suite runner missed files added to a directory.** A record's dependencies were the files it opened, so a record that lists a registry (the record `predictions` reads every entry and score of the prediction registry) stayed current when entries or scores were added: the release build of 2.16.0 kept the record of 2.14.5, without the scores of the C3 predictions. `benchmarks.runner` now records the directories a record lists (`os.listdir`, `os.scandir`: `glob` and `pathlib` too) as the dependency kind `listing`, hashed by the names they hold; the listings of the import system (packages, `sys.path`, bytecode caches) are left out, and so is the installation's metadata (an editable install's `src/*.egg-info`: it depends on the environment, and the test of a quick record, run by level 0 in the environment of the workflows, now compares the dependencies of the checkout only). Every record of the stored suite is computed again with the new dependencies, which the test tier compares with the stored ones: the results are unchanged bit for bit, and the record `predictions` gains the scores of the C3 predictions.
- **Fixed: the scores of the prediction registry were missing from the wheel.** `pyproject.toml` packaged the registry's entries (`benchmarks/data/predictions/*.json`) but not the scores stored apart from them since release 2.13.4 (`predictions/outcomes/*.json`; the first such files came with 2.16.0): an installed wheel would have reported the C3 predictions as open. Found by `ultrafastq release dist-check`, which compares the wheel with the package's data files.
- **Fixed: the multiplicity control counted the scores of range-only predictions as statistical tests.**
  `benchmarks.statistical_protocols.suite_tests` took every prediction score with a finite pull, so the SFA's scores
  of the C3 predictions (pulls -2.7 and -8.5 against the SFA's numerical uncertainty, the differences inside the
  definition range) became Benjamini-Hochberg discoveries.
- **Release tooling:** the round-8 record reads the checkout's re-analysis and falls back to the package's copy (registered in `release.REPOSITORY_PATHS`); the smoke test of an installed wheel runs it (`release.SMOKE_RECORDS`).
- **New: checkpointed segments of the FE-DVR solver.** `TDSE3DFEDVR.run(stop_after=, resume=)` stops after a number of output samples and resumes from the returned state, through the pulse and the field-free continuation of the surface record, bit for bit equal to an uninterrupted run; `tdse3d.checkpoint.save_checkpoint` / `load_checkpoint` write and read the state atomically. Round 8's strong R8-3b shots needed one to several days on one core and were lost to the wall-time limit with nothing kept.
- **Not a library defect: the tSURFF record.** The operator attributed R8-3b's capped ends to a Nyquist energy of the output samples (6.27 a.u.); the surface record is taken at every propagation step and tSURFF strides it so that the fastest phase advances at most 0.2 rad per used step. The ends were capped by the energy grids (14 Up of the mean).
- **Round 10, the final cluster round:** `cluster_bundle_round10.zip` with the operator prompt `CLAUDE_CODE_CLUSTER_PROMPT_ROUND10.md`: the 3D part of the C1 flagship with the output sampled by the headroom and the tolerance stated before the runs (R10-1), argon photoelectrons in 3D to 16 Up with partners in l_max and the surface radius (R10-2), the growth of the depleted single-shot end in 3D against the orbit model and the SFA (R10-3b), tilted H2+ in full 8-cycle pulses (R10-5), aligned H2+ with a weak 2 omega field, scoring prediction 877f0f4a with a measure stated before the runs (R10-6), and stage B for what round 9 leaves open; 119 tasks and about 1,500 scaled core-h in stage A. The SFA part of the electron clamp, planned for the round, ran locally.
- **The validation suite** was stored again: 176 records, 176 computed with this release; 868 of 870 checks equal their stored values bit for bit, 2 changed, 23 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.16.0.json` against 2.15.1: 23 checks, 1 predictions added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** `tests/test_round8_integration.py` (new: the alias images, the Tong-Lin and zero-range cores and the blocks, the comb average and the falling envelope, the inversion through ends that do not rise, the SFA clamp against the orbit model, the FE-DVR checkpoints, the record), `tests/test_pillarC_photoelectrons.py` (the BSV ensemble at an alias-free step; the alias warning), `tests/test_pillarC_predictions.py` (the C3 predictions scored, the C4 prediction registered), `tests/test_pillarE_suite_runner.py` (a listed directory is a dependency), `tests/test_pillarD_statistics.py` (range-only predictions are no statistical tests).

## [2.15.1] — 2026-10-10

Round 8 as it runs, and the round-8 task it cannot run. The library's code is unchanged; the round-9 bundle gains R8-3b.

- **Round 8 runs from the bundle of library 2.12.9** (`ultrafastq_v2_141.zip`), started with that bundle's operator prompt, not from the re-bundle around 2.13.3 (`ultrafastq_v2_145.zip`) that the documents of 2.15.0 named. With 2.12.9 its FE-DVR tasks (R8-1, R8-2) run only under NumPy below 2.5, which its environment check verifies through its R8-2 smoke run. `docs/cluster_round8.md`, `docs/cluster_round9.md`, the round-9 prompt and `docs/pillarC_status.md` say so.
- **Moved to round 9: R8-3b, the 3D part of R8-3** (the electron clamp with angle-resolved backscattering). Every task of the finalized round-8 list was compared with the bundle that runs. R8-1 to R8-6 are in it, R8-7 to R8-13 were already in round 9, and R8-3's 3D part cannot be built: `make_tasks_round8.py --stage C` reads the `ShotSet` that `ensembles.estimators.sample_intensities` returns as a dict, and `np.asarray(ShotSet, float)` raises a `TypeError` (reproduced with the round-8 bundle and library 2.13.3; the return type is that of 2.6.0 onward). Round 8's environment check runs the R8-3b worker but not that builder, so the defect shows only at stage C.
  - **In the round-9 bundle:** round 8's worker with library 2.15.1 (hydrogen on the uniform grid, argon with FE-DVR and the Tong–Lin core in both channels of the closed p shell; length gauge; the surface at 60 a.u., recorded at every time step, and 600 a.u. of field-free propagation; the tSURFF spectrum on energies to 14 Up and 24 angles); round 8's construction of the shots (24 importance-sampled shots at x = 0.35, κ = 3, `default_rng(800)`; six single shots at 0.2–8 I_sat) with the 3D I_sat of round 7's curves (argon 4.12 × 10¹⁴ W/cm², not the merge's linear 4.25 × 10¹⁴); the merge of round 8 (both views, both end measures, the inversion through the single shots, c_e against the orbit model's predictions 5.47 and 5.89); smoke runs in the environment check. 90 tasks, about 75 scaled core-h, priority 3: submitted when round 8's R8-2 has been merged and its length-gauge runs have total yields of at most 1, since R8-3b uses their setup.
  - **Round 9's size:** 1,672 array tasks and about 1,630 scaled core-h (priority 1 about 655, priority 2 about 900, priority 3 about 75). Its bundle's lint follows the library's rule set.
- **Found while checking the bundle that runs:** `merge_round8.py` groups R8-3a's SFA shots by target only, so its R8-3a ensemble is the equal mixture of x = 0.35 and 0.5. The per-shot outputs are returned, and the ensembles are separated when round 8's results are integrated. Round 7's merged summary passes round 8's gate for stage B: hydrogen's I_sat 4.787 × 10¹⁴ W/cm² (141 points), argon's closed-shell depletion 0.0043 at 9.5 × 10¹³ W/cm² (18 points).
- **The validation suite** was stored again: 175 records, 0 computed with this release; 870 of 870 checks equal their stored values bit for bit.
- **Evidence snapshot** `docs/evidence/snapshot_2.15.1.json` against 2.15.0: no node added; 0 removed; 0 claims changed.
- **Tests:** none added; the library's code is unchanged, and the full tier ran on the release.

## [2.15.0] — 2026-10-10

Cluster round 7 integrated: the native 3D TDSE of hydrogen, argon and xenon against Qprop and the SFA, calibrated rates at other pulses and for the rare gases, unbiased clamp factors, the windowed kernel certified, the QED grid certificate, the propagated driver and the (r, z, t) level, the expansion routes with many photons, the CEP at 1600 nm. The fixes for what the round exposed, the argon tables recomputed with the corrected p-shell rates, and round 9 for what needs running again.

- **New: the record `cluster_round7`** (23 checks; `docs/round7_analysis.py` re-merges the returned runs with the end flags of Pillar B0 into `docs/data/round7/round7_derived.json`, packaged as `benchmarks/data/cluster_round7.json`).
  - **Passed:** the native 3D hydrogen against Qprop (I_sat within 0.03 %, the comparison rows, five node ensembles within 0.11 order, tSURFF within 1.5 %); argon's 3D I_sat confirming round 4's provisional value within 0.4 %; the six calibration maps; the 8-cycle map predicting four other pulses within its targets; the p-shell correction within ±0.1 in c; the windowed kernel; the grid certificate of the seven-quanta ratio; the propagated driver; the coherent (r, z, t) ends; the expansion routes at H3–H5 with 109 photons; the CEP at 1600 nm. Five of these are XR comparisons with Qprop, with their protocols.
  - **Recorded failures** (`validation.RECORD_KNOWN_FAILURES`): the unbiased c of the ten-mode intensity-level point lies 0.13 above its midpoint-node value, outside the stated ±0.1; the trajectory-level estimators miss the plan's target of half an order at a quarter of the cost; the (r, z, t) BSV end lies 14 orders above the peak-intensity model.
  - **Unconverged:** xenon's 3D clamp factor (c = 1.59 [1.48, 1.67]) rests on one replica.
- **Fixed: the output sampling of the 3D TDSE.** Round 7's workers stored the dipole acceleration at 220 samples per cycle (Nyquist order H110), below the cutoff of every bright shot, and the merge read their ends as H110 (its argon and xenon c = 3.53 and 0.137 are artefacts). `media.TDSEAtom3D(pts_per_cycle="auto")` is the default: max(400, 2.6 (N_c + 30)), the Pillar B0 headroom of the run's own cutoff, at the same cost. `output_samples` reports the setting, and an explicit value below the headroom warns (`OutputSamplingWarning`).
- **Fixed: sub-threshold shots at the (r, z, t) level.** `propagation.rzt.macroscopic_hhg_rzt` returns zero yields with `below_threshold` for a shot that never reaches `I_min_wcm2` in the jet; round 7's worker raised, and the merge dropped six shots carrying 17.4 % of the weight. The sources are sampled by the headroom of the peak intensity (`pts_per_cycle="auto"`, 160-640).
- **Fixed: TDSE points in `clamp_factor`.** `casestudies.medium_for_point` gives a stored point of the 1D or 3D TDSE its medium; `clamp_factor` with the label of such a point (R7-7 failed so) now says so; `SFA_RATE_MODELS`.
- **New: `strong_field.calibration.saturation_from_curve`.** It interpolates ln(−ln(1 − D)) monotonically in ln I and equals the root of the pulse-integrated rate to 10⁻⁴ on the SFA grids. The linear interpolation of D, used by the round-7 merge and by `clamp_factor`, lies 0.8-3 % above it on grids 15-26 % apart, so the stored c are as much low, inside their ±0.1. `list_rate_calibrations`.
- **New: six calibration maps** against the native 3D TDSE, with provenance: `hydrogen_800nm_{4,16,32}c_ppt_exact`, `hydrogen_1600nm_8c_ppt_exact`, `ar_800nm_8c_ppt_p_3d`, `xe_800nm_8c_ppt_p_3d`. The 3D argon and xenon atoms saturate 1.31 and 1.21 times above the PPT p-shell rate.
- **New: `GasJet(excursion_max=W)`**, the windowed SFA kernel in every response of the medium (and so in `clamp_factor` and the ensembles). R7-5 certifies the peak-envelope end within 0.1 order from W = 1.5 at 100 and 300 cycles; the dense-median end needs W = 6 and 20 (`docs/round7_windows.py`).
- **New: `harmonic_rz.macroscopic_hhg(dipole_phase_intensity="emission")`** and `emission_intensity`: the dipole phase at the intensity where a depleted atom radiates. Tested against R7-12: it does not move the BSV end, nor do the aliasing of the sources, the envelope of the single-atom grid or the CEP (`docs/round7_rzt_pairing.py`).
- **Changed: the argon grids recomputed with the corrected p-shell rates** (`docs/round7_argon_grids.py`; the stored
  grids predated release 2.6.0, and the grids of 2.14.9 are kept, over the compared bands, in
  `docs/data/round7/argon_grids_2149.npz`, so the rule reruns from stored inputs). The 800 nm closed-shell and
  per-orbital grids and the 1600 nm grid of the experiment-facing case are recomputed; the last equals R7-14's CEP-0
  grid to 2 × 10⁻⁶. `docs/data/m3e_cep1600_ensembles.json` comes from R7-14 on the 47-point grid, with the single-shot
  ends at four CEPs; `docs/m3e_cep.py check1600` takes its six intensities on the 47-point grid (its indices were
  those of the 24-point grid).
- **Changed: the model hierarchy.** `atoms/3d-sae` is the native solver, with the domain of the stored 3D runs of rounds 2-7. The consistency matrix gains the transfer of the hydrogen map, argon and xenon against PPT (uncalibrated and calibrated), the expansion routes with many photons (R7-13), and the (r, z, t) level against the peak-intensity model (coherent: consistent; BSV: inconsistent). The ensemble-cutoff question cites the new record. The certificate audit lists the 3D clamp of the rare gases.
- **Provenance of the recomputed outputs.** They were computed with the sources of this release before its version bump. The packaged ones (the record, the calibration maps, `round7_derived.json`) were computed again after it and are equal value by value; the version field of the documentation outputs (the argon grids' summary, the windowed kernel, the (r, z, t) pairing, the certified observability and its audit) says 2.15.0.
- **Changed: the clamp figure** The experiment-facing points of `docs/data/r1_universality.json` stay those of release
  2.4.51 (the manifest says so); the documents read them from `docs/data/m1e_experiment_facing.json`.
- **Fixed: the reproduction manifest.** The calibration map of release 2.6.0 (`hydrogen_800nm_8c_ppt_exact`), which the record `cluster_round7` reads, has a stored entry (no producer).
- **Round 9:** `cluster_bundle_round9.zip` with the operator prompt `CLAUDE_CODE_CLUSTER_PROMPT_ROUND9.md`: the capped 3D runs again with sampled output (R9-1, R9-2), the (r, z, t) ensemble and its decomposition (R9-3), the long-pulse and 1D TDSE clamp factors (R9-4), the expansion routes at 196 and 400 photons (R9-5), argon in 3D at 1600 nm (R9-6), the output sampling of R8-1 (R9-7), the experiment-facing trajectory level with the corrected rates (R9-8), and R8-7 to R8-13; 1,582 array tasks, about 1,560 core-h.
- **The validation suite** was stored again: 175 records, 10 computed with this release; 847 of 847 checks equal their stored values bit for bit, 23 added.
- **Evidence snapshot** `docs/evidence/snapshot_2.15.0.json` against 2.14.9: 23 checks added; 0 removed; 2 claims changed (n_checks, n_known_failures).
- **Tests:** new `tests/test_round7_integration.py`; the hierarchy and independent-code tests extended; the certificate, audit and dashboard tests follow the release (xenon's 3D clamp unconverged on one replica, the audit item of the rare gases, the native solver's records under `atoms/3d-sae`, the thin model converging from 96 shells on the corrected grid).

## [2.14.9] — 2026-10-09

Code quality and architecture (Pillar E, part E-10): strict typing of the cores, the layering as import contracts, the architecture with its ownership table, coverage floors, licence headers, dependencies behind extras, a dead-code report, and the hooks of a commit.

- **New: strict typing of the cores.** `conventions`, `units`, `results`, `uq`, `citation` and `qo_core` (the protocols, routes and response adapters of the quantum-optical core; 13 files, 1811 lines) pass mypy 2.4.0 in strict mode (`python tools/typing_gate.py`; `[tool.ultrafastq.typing]`, the strict settings in `[tool.mypy]`); the changes are annotations only, with three comments where a field function carries attributes and an import of `qo_core.adapters` moved to the top of its module. The rest of the package is typed gradually; the Gaussian core, `benchmarks` and `tdse3d` follow.
- **New: the layering as import contracts.** `api_stability.importlinter_config` writes `.importlinter` from the registry of layers: 5 contracts (no layer imports a higher one but through its 24 registered upward imports; nothing in layers 0-2 imports a sink), kept by import-linter over 437 files and 1419 imports (`lint-imports`).
- **New: the architecture page.** `docs/architecture.md` (`tools/gen_architecture.py`, kept current by a test): the layers and their rules, the registered upward edges with their reasons, and the module-ownership table, every namespace with its layer, tier, owners (`CODEOWNERS`), modules, lines, public symbols, coverage and typing.
- **New: coverage floors.** The fast tier covers 81.6 % of the lines; the cores: conventions 100 %, units 87 %, results 87 %, uq 94 %, citation 87 %, qo_core 93 %, states 87 %, gaussian_multimode 95 %, nongaussian 97 %. `[tool.ultrafastq.coverage]` sets a floor a point below each measured value (overall 80 %), which the locked-environment job of the CI checks (`tools/coverage_report.py coverage.xml --check`); citation, results, states, units are below the plan's target of 90 %.
- **New: hygiene.** Every source of the package starts with `# SPDX-License-Identifier: MIT` (`tools/license_headers.py`, 437 files); tomli is a dependency on Python 3.10 (the readers of TOML need it there), and the optional packages without an extra got one (`torch`, `dask`, `nested`); a test requires every optional import to be behind an extra and an import guard. `docs/dead_code.md` (vulture, `tools/dead_code_report.py`): 231 candidates at 60 % confidence, 143 public (removed only through the deprecation policy) and 88 internal, for review.
- **New: the hooks of a commit** (`.pre-commit-config.yaml`): ruff, the size of added files, whitespace, YAML, the licence headers, the volatile metadata of the notebooks (their outputs stay: the site shows them), the import contracts and the strict typing; the CI job `quality.yml` runs the typing and the contracts.
- **Changed:** the records whose code the annotations touched were computed again and equal their stored results check by check, bit for bit (847 of 847 checks; 6 records); the dev extra (import-linter, vulture, packaging) and its lock.
- **Evidence snapshot** `docs/evidence/snapshot_2.14.9.json` against 2.14.8: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_quality.py`.

## [2.14.8] — 2026-10-09

Documentation and community (Pillar E, part E-9): the documentation site built with warnings as errors, its pages generated from the evidence, the notebooks executed, quality gates on the docstrings, a link check, `ultrafastq.cite()`, and the community's channels.

- **New: the site.** `docs/conf.py` (Sphinx with MyST, nbsphinx and numpydoc) builds with warnings as errors: 230
  pages in 142 s, no warning. New pages: getting started, validation, how to cite; the guide, the changelog and the
  governance files are pages of the site. The sphinx-gallery of the reproduction scripts, which recomputed the records
  at every build, is replaced by the generated gallery. Read the Docs builds the site of every release and of `main`
  (`.readthedocs.yaml`); the CI job `docs.yml` builds it on every change.
- **New: the notebooks executed.** The release executes the tutorials and examples with `nbmake` under a cap of five minutes a cell and writes their outputs back, without the timestamps of the cells, so that the site shows the outputs of the release; the CI executes them on every change. Here 63 of 63 ran (1298 s in all, the longest 217 s).
- **Fixed, found by executing the notebooks:** `tutorials/15_benchmarks.ipynb` and `examples/experiment_analysis_pipeline.ipynb` ran the whole validation suite in one cell (174 records, about an hour on two cores) and counted 16 checks: they read the suite stored with the release and recompute one or two records, compared with the stored ones check by check, and the tutorial summarises the records and their quantities. `examples/metrology_design.ipynb` stopped on the guard of `MultimodeGaussianState.apply_symplectic`, whose absolute limit (1e-9 on SΩSᵀ − Ω) refused the exact matrix of a two-mode squeezer at r ≈ 9, where the round-off of SΩSᵀ is larger (it grows with the square of the matrix's entries): the limit is 1e-9 times the largest squared row norm of S, and the state computed is unchanged.
- **New: quality gates.** The public docstrings of `conventions`, `units` and `citation` (18 symbols) pass the numpydoc validation (GL08, SS01, PR01), and 39 examples in their docstrings run as doctests in the fast tier; the other namespaces follow, one at a time. `tools/check_links.py` checks the 50 relative links of the documents, and weekly (`links.yml`) the web links and the DOIs of the 159 records with one.
- **New: `ultrafastq.cite()`** (`ultrafastq cite`).
- **New: the community.** Forms for the three categories of GitHub Discussions; the labels of the repository with `good first record` (`.github/labels.yml`, synced by a workflow); `CONTRIBUTORS.md` by the all-contributors specification; support, recognition and outreach in `GOVERNANCE.md` (a quarterly office hour, a tutorial session a year); a first contribution in `CONTRIBUTING.md`.
- **Changed:** the `docs` extra (MyST, nbmake, pytest, PyYAML; sphinx-gallery no longer) and its lock, which also holds the optional engines that the notebooks and the records they run use (the extras `validation`, `perf`, `io`, `chemistry`), so that the CI executes the notebooks in it. Building the site with warnings as errors found five docstrings and a notebook that reStructuredText could not read (formulas split inside inline literals, lists without a blank line before them, a conjugate written with an asterisk, bars in Markdown): fixed; the site shows the bars, kets and subscripts of the other docstrings as written. The records whose code changed (the loading of a dataset now notes it; the guard of `apply_symplectic`) were computed again and equal their stored results check by check, bit for bit (847 of 847 checks; 29 records).
- **Evidence snapshot** `docs/evidence/snapshot_2.14.8.json` against 2.14.7: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_docs.py`; the symplectic guard on both sides in `tests/test_gaussian_multimode.py`.

## [2.14.7] — 2026-10-09

Plugin API 1.0 (Pillar E, part E-8): the protocols of Pillars A-D, manifests with evidence, the contract harness, the template, and the two extension packages converted to the API.

- **New: plugin API 1.0** (`ultrafastq.plugins.PLUGIN_API`, versioned separately from the library; `docs/plugin_api.md`). 15 kinds: the eight of the first interface and seven new ones, the response model and the route (Pillar A), the scaling law (A4), the question (Pillar C), the measured dataset and the reproduction protocol (D1) and the independent code (D3); the library's own objects satisfy them (tested). `check_plugin` requires the same members on every supported Python (the data members of a protocol were not checked before Python 3.12).
- **New: manifests.** A plugin declares `[tool.ultrafastq.plugin]` in its `pyproject.toml` (or `PLUGIN_MANIFEST` in its module): name, API, kind, level in the model hierarchy, approximations, capabilities, and evidence (`records/`, `identities/`, `tests/`). `read_manifest` reads it, `PluginManifest.problems()` judges it (another major version of the API, or a newer minor one, is refused). An entry point may name a `register` function that registers what the plugin provides itself.
- **New: the contract harness** `contract_check` (`ultrafastq plugin check MODULE:OBJECT --manifest pyproject.toml`): the manifest, the protocol's members, the behaviour the kind promises (a medium: the response keys on one axis, a finite non-negative spectrum, an ionization fraction in [0, 1], two calls equal, a batch equal to its single responses; a driver: a normalized amplitude distribution, seeded samples reproducible; a response model: one finite row per field; a representation: second moments of consistent shapes; a dataset: the uqdata schema; a reproduction protocol: its criteria; ...), and the evidence run, a plugin's own validation records with the evidence classes of their checks. A refusal the plugin declares is not a failure.
- **New: the catalogue.** `plugin_catalogue` lists the registered plugins with their manifests and evidence classes, `builtin_catalogue` the library's own implementations of each kind (7 media, 6 drivers, 8 routes, 9 laws, 13 questions, 174 validation records, ...). `docs/gen_plugin_catalogue.py` loads the plugins of the checkout from their sources, checks them, and writes `docs/plugins.md` and `docs/data/plugin_catalogue.json` (a level-2 rule of the manifest); the validation report has a section of plugins and the question catalogue lists them beside the built-in models.
- **New: the template.** `ultrafastq plugin new NAME` (`new_plugin`) writes a plugin: a medium (a plateau of odd harmonics up to the three-step cutoff), its validation record, a test that runs the contract harness with the project's manifest, the manifest, a CI workflow against the latest release and the development version of the library, and the packaging. `ultrafastq plugin list [--builtin]` lists the kinds and the plugins.
- **Changed: the extension packages** `ultrafastq-positivep` and `ultrafastq-tensornet` (0.2.0) implement plugin API 1.0: their manifests, the representation protocol (the positive-P samples give their moments in the library's convention; a matrix-product state of matter refuses field moments), a validation record each (closed-form moments; exact diagonalization), and a test of the contract. With the template's plugin they are the reference examples: 3 of 3 pass their contracts, with 9 closed-form checks in their records and 1 identity of the library. A CI job installs them and a plugin from the template and runs their tests and contracts.
- **Changed:** the import graph of the architecture counts packages only (the template is data, not a namespace).
- **Evidence snapshot** `docs/evidence/snapshot_2.14.7.json` against 2.14.6: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_plugins.py`; the report's sections name the plugins.

## [2.14.6] — 2026-10-09

Performance (Pillar E, part E-7): the nodes of an ensemble run as one batch, the library has one parallel map, and the main kernels are tracked against baselines.

- **New: batched responses.** `semiclassical.sfa.sfa_dipole_response_batch` and `GasJet.response_batch` run the O(n_t²) SFA kernels of all the shots of an ensemble in one call of a batched numba kernel whose threads take the shots in parallel (`NUMBA_NUM_THREADS`); `TDSEAtom1D.response_batch` propagates the shots as the rows of one array, one FFT per step. Each shot equals its single response bit for bit (the batched kernel calls the single one; the transforms and sums run row by row; tested), so the stored results do not move. The ensemble layer uses a medium's batch whenever its nodes share the pulse; a serial batch (the 1D TDSE) gives way to a process pool (`n_jobs > 1`). `sfa_dipole_response` is split into its set-up, kernel and finish, the code moved unchanged.
- **New: `ultrafastq.parallel.map`**, the library's one parallel map: back-ends `serial`, `threads`, `processes` (workers forked from a server process, or new interpreters), `joblib` and `dask`, the results in the order of the items, and with `seed` a random stream per item, so that results do not depend on the back-end or the number of jobs. `parallel_map` and `parallel_distributed.distributed_map` run on it.
- **New: performance tracking.** `benchmarks.performance.measure_kernels` times the tracked kernels best of 3, `ultrafastq perf update` stores them as the baselines (`docs/data/performance_baselines.json`) with the measured section of `docs/performance.md`, and `ultrafastq perf run --compare` flags a kernel more than 20 % slower than its baseline on the same machine; a nightly job on the machine of the baselines opens an issue for a regression (`.github/workflows/performance.yml`).
- **Measured** on 2 cores (2 numba threads): 24 SFA shots of 8 cycles in 1.45 s one after the other, 1.88 s batched on one thread (0.77×) and 1.02 s on 2 (1.42×); the ensemble layer adds 9.0 % to its responses (the plan's target: under 5 %); the batched 1D TDSE ensemble 2.20× faster than its shots one by one; `parallel.map` on 2 processes took 2.08 s for 4 short SFA shots that take 0.17 s serially: starting the workers costs more than such items, so processes pay for items of seconds or more, and the threads of the batched kernels serve the short ones. The 12 records that depend on the changed code were computed again and equal their stored results check by check, bit for bit (847 of 847 checks). The batch on the 32 cores of a cluster node is task R8-13 of round 8; GPU kernels wait for a GPU.
- **Fixed:** the scaling test timed each ensemble size once, so that a busy machine could make it fail (it did in the tier of 2.14.2); it takes the best of three.
- **Evidence snapshot** `docs/evidence/snapshot_2.14.6.json` against 2.14.5: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_performance.py`.

## [2.14.5] — 2026-10-09

The runtime of the validation suite (Pillar E, part E-6): the suite is computed record by record, each record in its own process with what it depends on, and a record is reused until one of its dependencies changes.

- **New: `ultrafastq.benchmarks.runner`** with `ultrafastq suite run|status|tiers|impact`:
  - a record (the checks of one validator) is computed in a new process that has imported only the library (a fork of a server process, or a new interpreter). Its dependencies: the top-level definitions of the library whose code it ran (`sys.monitoring` events from Python 3.12, `sys.setprofile` before) or whose names that code uses, followed through imports, with the statements of each module it touched that bind no name; the dataset entries it read through `get_benchmark`; the files of the package or the checkout it opened (an audit hook); the packages whose code it ran, by version; the Python version and the machine. Definitions hash by their syntax trees without docstrings (comments, docstrings and line numbers do not count), entries by value in a process that has only imported the library, files by content. A record has a median of 16 dependencies (at most 196); the suite depends on 1804 in 264 modules.
  - `run_suite` reuses the records of the stored suite and of a cache directory whose dependencies hash as they did, computes the others in `jobs` processes, the longest first, and returns what `run_validation_suite` returns with `runtime`; `stale_records` says which records are not current and why; `impact` which records a change of a module, a definition, a file or a package would make stale.
  - tiers: `quick` (94 records of closed forms, arithmetic and illustrative models, at most 2 s each; 20 s on one core), `full` (every record but the heavy ones; 29 min on one core, about 4 min on eight cores), `heavy` (the records above 5 min each: none on this machine, where the longest takes 4 min).
- **Changed: the stored suite** It is current when every record is (it was current when `benchmarks/validation.py` was
  unchanged, whatever else changed). `ultrafastq reproduce suite` recomputes only the records that are not current
  (`--all`: every record; `--keys`: these too); `--from` and `--computed-with` are gone.
- **Changed: the tests** take the suite from the runner: the stored suite's current records are reused and the session
  caches the records it computes in `.pytest_cache/suite_records` (`ULTRAFASTQ_SUITE_JOBS` processes). The registry
  test reads that suite; the test that recomputes every record (marker `validators`) now runs the records in parallel
  and requires every check to equal the stored one, bit for bit.
- **New: the workflow `validation_suite`**: one job per record (the heavy tier by default), then the stored suite with the run's records; `ultrafastq workflow ingest validation_suite` compares it with the stored one check by check.
- **Changed: CI** runs the quick tier and the status of the stored suite on every push, the full tier every night and the heavy tier every week (both compared with the stored records), and at release every record, with the stored suite required current.
- **Measured** on two cores: the whole suite in 15 min (29 min of records; the longest, `tdse3d_native`, 4 min); all 847 checks equal those of 2.14.4 bit for bit. Checking the stored suite takes 4 s; a run with nothing changed 6 s; after a change to the validator of `pizzi2023`, that record alone was recomputed (7 s in all). A change to `ultrafastq.experiment` would make 6 records stale, to `ultrafastq.semiclassical.sfa` 21.
- **Evidence snapshot** `docs/evidence/snapshot_2.14.5.json` against 2.14.4: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_suite_runner.py` (a synthetic library whose changes must make exactly the records that used them stale; the stored suite current record by record; hashes equal in two processes).

## [2.14.4] — 2026-10-09

Workflows for long runs (Pillar E, part E-5): the campaigns that ran on the cluster as hand-built bundles become Snakemake workflows in the repository, whose rules call workers of the library.

- **New: `ultrafastq.workflows`** with `ultrafastq workflow list|command|run|ingest`:
  - `workflows.store`: the single-shot responses of a medium, keyed by content (the medium, the field, the frequency, the options and the library version; the run store of the 3D solver generalized), and `StoredMedium`, which answers `run_experiment` from them: an ensemble computed node by node in separate jobs equals, bit for bit, the one computed in one process (tested). `ensemble_requests` finds the nodes a run will ask for without computing them.
  - `docs/data/r1_universality_scan.py` now runs the same code (`run_point`).
  - `workflows.trajectory`: the trajectory-level scan of round 3, its worker and collector in the library (the scripts of its bundle, `docs/cluster/round3_trajectory`, stay as the record of that round).
  - `provenance`: every job writes `<output>.prov.json` (library version, container image, input hashes, command, SLURM resources, run time); `ingest` compares a finished run's results with the stored ones and, with `--apply`, writes them into the checkout, with a report for the pull request.
- **New: `workflows/`**: `clamp_scan`, `trajectory_scan` and `reproduce` (level 2 of the reproduction, one job per rule of `reproduce.toml`, in dependency order, then the documents); **`profiles/`**: `local`, `della` (the limits of round 2: 900 jobs at a time, short jobs grouped 60 to a SLURM job, retries), `gpu`, `generic-slurm`.
- **Measured:** the clamp scan of the 8-cycle hydrogen point ran as 131 jobs in 3 min on 2 cores with the local profile and reproduced every one of the 123 values of the point stored in release 2.4.20 exactly (128 responses in the store; `n_samples`, which the scan writes since, is new). The workflows on Della are task R8-12 of round 8.
- **New: the extra `workflows`** (Snakemake 9 and its SLURM executor), locked in `requirements/workflows.txt` (60 packages).
- **Changed: CI** plans every workflow and checks the clamp scan in jobs against the scan in one process.
- **Evidence snapshot** `docs/evidence/snapshot_2.14.4.json` against 2.14.3: no node added; 0 removed; 0 claims changed.

## [2.14.3] — 2026-10-09

- **New: `ultrafastq.reproduce`** (`ultrafastq reproduce paper --level 0|1|2|3`, `reproduce check`, `reproduce suite`). L0, the installation: the version sites and metadata, the determinism rules and the default test run on the stored suite, without the test that recomputes every validator (now marked `validators`). L1, the documents from the stored results: the build with its figures, every regenerated file equal to the committed one, every figure the same image, the claims judged, every file read traced and covered. L2, the workstation-scale results recomputed: the level-2 rules rerun in a copy of the checkout with their outputs removed and their steps traced, each output compared with the stored one (JSON and NPZ within 1e-6 relative, times and versions excepted), the validation suite compared check by check, the papers rebuilt on the recomputed results. L3 lists the cluster campaigns, which the workflows of E-5 run. Every step is timed; `--record` keeps the run in `docs/data/reproduce_runs.json`; an interrupted run resumes.
- **New: the manifest `reproduce.toml`**: 30 rules of level 2 (the validation suite, the certificates, the scans, audits and models behind the tables and figures; estimates sum to about 8 h on one core), 6 of level 3 (cluster rounds 1–6), and 22 stored entries for what no rule recomputes (25 measured, 3 digitized, 1 external, 1 cluster, 26 registered, 4 record, 4 source, 38 no-producer files). 38 files were computed for releases 2.4.x by scripts that are not in the repository; the manifest names their release. `ultrafastq reproduce check` checks it against the checkout and the trace: every file is named by one entry and every file the papers and the validators read is covered.
- **Measured** on 2 cores: level 1 in 23 min; level 2 with 13 of its rules in 64 min (the rules 56 min of computation, two at a time; the documents rebuilt on their results 21 min): every rule reproduces its stored outputs, and the rebuilt documents equal the committed ones (34 figures the same image, the 16 claims supported). The full level 2 is task R8-11 of round 8; level 0 is measured with the release's test tier (`docs/reproduction.md`).
- **Refreshed** (stored results that a trial of level 2 did not reproduce): `docs/data/a4_clamp_theory.json`: its two per-orbital points (argon and xenon, p-shell PPT) predate the correction of the p-shell rate in 2.6.0; rerun, the summaries quoted in the papers move: the relative spread under the peak-envelope measure 4.8 % → 4.9 %, the 8-cycle rms under the SFA measure 6.6 % → 6.7 %. `docs/data/pillarA_numbers.json` follows, with the number of Pillar A tests (67 → 69). The single-shot ends of `c3_electron_clamp/sfa_M4_x0.35.json`, undefined in the run of 2.9.3, are finite with the end measure as it is now; its spectra, ensemble end and c_e are unchanged.
- **Fixed, found by level 1:** Three producers wrote only the documents' copy of results whose package copy a record
  reads (`c3_sfa_clamp.py`, `c4_single_shot_scan.py`, `c4_ribbon_split.py`); they write both.
- **Fixed, found by level 2:** PySCF's H2+ reference (`docs/c5_pyscf_h2plus.py`), pinned by its SHA-256 in
  `benchmarks/data/external/references.json`, did not come back the same bit for bit: the threads of a run move the
  last digits of its energies (5e-15 relative), and the audit of the independent codes refused the recomputed file.
  The script runs single-threaded and rounds the energies to 1e-11 hartree (the SCF converges to 1e-9); the stored
  file and its hashes are regenerated, and a test keeps them so.
- **Changed:** `docs/data/ssh_scan.py` writes `docs/data/ssh_scan.json`, not a path of the development machine, and runs the stored chains by default; `python -m ultrafastq` is guarded, so that worker processes can import it; the paper workflow runs level 1, and every night the validation suite of level 2; the release builds its paper with level 1.
- **Evidence snapshot** `docs/evidence/snapshot_2.14.3.json` against 2.14.2: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_reproduce.py`.

## [2.14.2] — 2026-10-09

Environments, containers and determinism (Pillar E, part E-3): the environments in which the results are computed are locked, the images that carry them are defined, and the rules that make a computation repeatable are enforced and measured.

- **New: locked environments** `ultrafastq release locks` (`release.lock_report`) checks that each pins every
  requirement of its extras within the requirement's specifier.
- **New: `dist_check(lock=..., venv_python=...)`** (`ultrafastq release dist-check --lock requirements/validation.txt --venv-python python3.12`): the locked environment installed with `--require-hashes` and the wheel without dependencies into a clean environment of the lock's Python. In Python 3.12 the validation lock installs from its hashes alone and the smoke test passes. A `PYTHONPATH` of the caller no longer leaks a checkout into the clean environment (it made pip skip the wheel).
- **New: containers** (`docker/`, `apptainer/`, `.dockerignore`): the CPU image (the locked validation environment and the package, built from the checkout in a first stage), the TeX image that builds the documents of a mounted checkout, the CUDA image, Qprop 3.2 with the library's drivers built from its checksummed tarball (not redistributed), and Apptainer definitions of the release image and of Qprop for clusters without Docker; every image pins the thread counts. The registries cannot be reached from the development environment, so the images are built by the release workflow (CPU and TeX, pushed to GHCR with their digests attached to the release) and by hand (`containers.yml`, CUDA); round 8 builds the Apptainer and Qprop images on the cluster (task R8-10).
- **New: `ultrafastq.determinism`** (`ultrafastq determinism scan|repeat`): the source never touches global random state and never compiles a numba kernel with fastmath, and the 15 samplers that draw from a fresh, unseeded generator when their caller passes none are registered (`UNSEEDED_DEFAULTS`); `pin_threads`; `repeat_check` reruns validation records in a fresh process with pinned threads and compares every computed value with a stored run, bit for bit. Run in a fresh process with one thread, 168 of the 174 records reproduce the stored suite (computed with 2.13.8) bit for bit. The other 6 (delapena2025qed, delapena2026entanglement, harmonic_state, molecules_c5, photoelectrons, tdse3d_native) differ in 32 of 847 values at round-off (4 residuals below 8e-14, the others within 2.9e-09 relative, no verdict changed) and differ again between two runs of the same code: their eigensolvers (ARPACK through SciPy's eigsh and eigs) start from a random vector. A fixed hash seed and a fixed address layout leave the difference; a fixed start vector removes it. Every ARPACK call of the library (6) now has one, the scan requires it, and two runs of these records agree bit for bit (their values move from the stored suite by at most 2.1e-09 relative).
- **Fixed: ARPACK start vectors.** The repeat check found six records whose values did not repeat between two runs of the same code: SciPy's ARPACK eigensolvers (`eigsh`, `eigs`) start from a random vector when they are given none, so their eigenpairs repeat only to round-off. Every ARPACK call of the library now passes a fixed start vector (`qedhhg.atoms.ModelAtom.ground_state`, `tdse3d.states`, `tdse3d.fedvr.fedvr_bound_states`, `tdse3d.molecular`, and two in `gaussian_multimode.structured`), and `ultrafastq determinism scan` requires one (`determinism.ARPACK`).
- **Changed: CI** runs a job in the locked environment (`--require-hashes`) with the lock and determinism checks; Dependabot also watches the base images.
- **Evidence snapshot** `docs/evidence/snapshot_2.14.2.json` against 2.14.1: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_environments.py`.

## [2.14.1] — 2026-10-09

- **Found by the move:** The copies are gone (`docs/` loses the sources of the documents, generated files and four stale
  figures), and the scripts read `docs/data`.
- **Changed:** The repository has a `.gitignore`.
- **Evidence snapshot** `docs/evidence/snapshot_2.14.1.json` against 2.14.0: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_paper.py`.

## [2.14.0] — 2026-10-09

Release engineering (Pillar E, part E-1), the first part of the plan for software engineering, performance and reproducibility (`docs/pillarE_status.md`): the library writes and checks its own version metadata, its distributions are built, checked and installed in a clean environment, and the repository has the governance files and the release workflow that a public release needs. Making the repository public, the PyPI project and the Zenodo DOI remain the authors' steps at publication.

- **New: `ultrafastq.release` and the `ultrafastq` command** (also `python -m ultrafastq`).
  - `VERSION_SITES` (7 files and patterns), `check_versions` and `bump_version`: `ultrafastq release bump X.Y.Z` writes the version into every site and the release date into `CITATION.cff`, and can insert the changelog entry (this release was bumped with it); `ultrafastq release check [--tag vX.Y.Z]` verifies the sites with the changelog entry and the release date.
  - `check_metadata`: the repository URL, the licence, the title and the supported Python versions that several files repeat. It found the README's clone command and BibTeX entry pointing to a placeholder organisation (fixed).
  - `release_notes` (`ultrafastq release notes`): the changelog entry of a version, for the release page.
  - `package_data_report`, `REPOSITORY_PATHS` and `repository_path_sites`: every data file of the package is covered by the package-data globs, and every place where the library reaches outside the package into a checkout (10) is registered with its role (a document of the checkout, a fallback to the package's copy, or release tooling).
  - `dist_check` (`ultrafastq release dist-check [--install]`): builds the sdist and the wheel, requires a build without warnings, checks their metadata and contents, and installs the wheel into a clean environment, where every namespace must import and validators that read the package's data must pass.
  - `environment` (`ultrafastq version`): the versions of Python, the dependencies and the optional packages, from the distributions' metadata.
- **Fixed by the first build of the distributions:** the licence is an SPDX expression (`license = "MIT"` with `license-files`; the table form is deprecated and fails builds after February 2027); the package ships `py.typed`, which its typing classifier promised; the stored H2+ runs moved from the repository's `benchmarks/data/c5_molecules` into the package, where an installed wheel finds them (the `molecules_c5` record and `qhhg.h2plus_even_harmonic_response` read them). Run record by record from an installed wheel of 2.13.10, the whole validation suite reproduced its reference outcomes except the 11 checks of that record, which could not read the runs.
- **New: governance and release files.** `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` (the Contributor Covenant 2.1), `GOVERNANCE.md` (roles, decisions, and what the authors set at publication), `SECURITY.md`, `RELEASE.md` (the checklist); `.github/CODEOWNERS` by area, issue forms (bug, model request, dataset, prediction registration, plugin), a pull-request template, and Dependabot for the Python dependencies and the actions.
- **New: the release workflow** (`.github/workflows/release.yml`) on a tag `vX.Y.Z`: the tag must name the version; the tests, the slow tiers and the validation suite run; the distributions are built and checked, signed with Sigstore, described by a CycloneDX SBOM, published to PyPI through trusted publishing and attached to the GitHub release with the validation report and the evidence change log; the Zenodo integration archives the release and mints its version DOI.
- **Changed: CI.** Every action is pinned to a commit, with its version in a comment; Python 3.13, which the recorded test runs use, joins the matrix and the classifiers; a job builds and installs the distributions; the version and metadata check runs on every push. The dev extra adds `build`, `twine` and, for Python 3.10, `tomli`.
- **Changed: the import graph** (`api_stability.import_graph`) skips `__main__` like `__init__`; `release` and `cli` are infrastructure namespaces.
- **Evidence snapshot** `docs/evidence/snapshot_2.14.0.json` against 2.13.10: no node added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarE_release.py`.

## [2.13.10] — 2026-10-09

Acquisition and collaboration (Pillar D, D-10), the last part of the plan: the acquisition registry, the collaboration offers (generated, not sent), the deposit template and the contributor guide. Groups cannot be asked for data now; this part prepares the requests for later.

- **New: `benchmarks.acquisition`.**
  - `TARGETS`: 13 acquisition targets (the plan's table, section 4.3, and the datasets the watch-list awaits), each with the uqdata key the data would take, the experiment, the directions, the status (1 in the library, 3 figures only, 2 wanted from experiments not yet done), the route, the priority, and the records, presets, questions and watch-list items it serves.
  - `acquisition_report` and `docs/acquisition.md`: what the library holds for each target (the dataset, the open and scored predictions of its questions, the fields its preset does not know).
  - `offer_package`, `offer_markdown`, `write_offers`: the offer of the plan (section 4.4) for the 9 targets with a request or an announcement: the scenario preset with the fields the publication does not state, the predictions registered before the data with their budgets and scenarios, the protocol template and detector model, the deposit template, and the terms (co-ownership, the group's licence, predictions scored as registered). `docs/offers/<key>.md`, generated and never sent.
  - `deposit_template`: the skeleton of a uqdata 1.0 deposit with every field to fill marked.
- **New: `docs/contributing_data.md`**, the contributor guide: the data standard, the licences, digitized figures, the protocol registered before the comparison, and what a group receives.
- **Changed: the validation report** has an acquisition section, and its metric of RD datasets names the registry; long identifiers in its text wrap on a phone instead of widening the page.
- **Changed: the evidence graph** has the acquisition targets as nodes, linked to the records they serve, their datasets and the watch-list items they would promote; its snapshots record their status.
- **Evidence snapshot** `docs/evidence/snapshot_2.13.10.json` against 2.13.9: 13 targets added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarD_acquisition.py` (the registry consistent with the shipped datasets, the watch-list, the records, presets and questions; every offer generated and none sent; the documents current).

## [2.13.9] — 2026-10-07

The observability tables, which the certificate audit had flagged, are recomputed at certified discretization.

- **New: `benchmarks.report`.**
  - `validation_report(suite)` writes one self-contained HTML page (inline style and script, no external assets): the metrics of the plan beside their targets; the evidence by class, by direction against its gates, and by question; the claims with their budgets, classes and certificates; the datasets with their protocol outcomes and amendments; the independent codes, references and comparisons with their tolerances and engines; the certificates and the audit; the predictions with their calibration; the statistical protocols; the gaps; the watch-list; the change since the previous release; and the check dashboard with filters. It is `docs/validation_report.html`, kept current by a test.
  - `check_dashboard` and `filter_checks`: every check with its class, status, reproduction protocol and verdict, IC/XR code and tolerance, and the directions and hierarchy levels its record serves.
  - `claim_table` (value, budget, classes, certificates, verdict per claim), `capability_table` (per question), `plan_metrics` (the plan's section 12).
  - `evidence_changelog` writes `docs/evidence_changelog.md` from the stored snapshots: per step, the nodes added and removed, class and status changes, verdict changes, values beyond the rounding level, and every changed claim with the evidence registered for it that changed with it. Releases without a snapshot are folded into the next step. Every release now stores its snapshot (a test).
- **Changed: the watch-list names its data and questions** (`WatchItem.datasets`, `WatchItem.questions`; `promotion_state`, `watchlist_report`). An item is due when an awaited dataset has arrived, and a test fails until it is promoted. 3 provisional items wait for data (attosecond_entangled_xuv, x_ray_parametric_down_conversion_entanglement, bsv_hhg_multimode_continuum). The items are nodes of the evidence graph and of its snapshots.
- **Changed: every IC comparison names the library engines it tests** (`ComparisonProtocol.engines`; the audit requires it, and `docs/independent_codes.md` lists them). They cover 7 of the 50 engines of the cross-check registry.
- **Recomputed: the thin-target observability tables** (`docs/m3_observability_certified.py`, `docs/data/m3_observability_certified.json`). They now use 192 focal shells and importance-sampled shots: 4 independent replicas, quadrupled from 256 up to 16384 shots until their 25 dB ends agree within 0.5 order, for the three rate models of argon. In 51 of the 54 configurations the replicas agree within 0.50 orders; 3 still spread by more than the policy's one order and are marked (closed: 0.5|1 mbar, 1 mm, peak plasma; adk: 0.35|single atom; adk: 0.7|single atom). The midpoint nodes had missed the single-atom and focal-average ends by up to 2.0 orders, in either direction; the phase-matched ends do not depend on the shots (within 0.12). Against the earlier table (24 shells, 24 nodes) the ends move by up to 2.0 orders. The certificate audit now judges the table as reported.
- **Changed: `macroscopic_spectrum`** sums large ensembles in batches of shots (memory no longer grows with shots times shells), and `shot_table` tabulates the one-shot response so that the cost no longer grows with the number of shots. Results of the earlier sizes are unchanged to the bit.
- **Fixed:** the evidence graph marked no check as a known failure (it compared "record/check" strings with the (record, check) pairs of `KNOWN_FAILURES`); a count claim scanned the whole repository, and its test collection, for a count of the suite.
- **Evidence snapshot** `docs/evidence/snapshot_2.13.9.json` against 2.13.8: 23 watch-list items added; 0 removed; 0 claims changed.
- **Tests:** new `tests/test_pillarD_reporting.py`.

## [2.13.8] — 2026-10-07

Statistical protocols (Pillar D, D-8): multiplicity control across the suite's statistical tests, coverage tests of the library's uncertainties against synthetic experiments with an exact truth, and the amendment log. The coverage tests found that the bootstrap interval over shots fails for stratified shot designs, so the library now refuses it there.

- **New: `benchmarks.statistical_protocols`.**
  - `suite_tests` collects the statistical tests of a suite, each p-value with its assumption class (rule G16): the pulls of the reproductions of measured data, the chi-squared criteria of their protocols, and the scored predictions.
  - `benjamini_hochberg` controls the false-discovery rate of a family; `holm` controls the family-wise error rate.
  - `multiplicity_report` applies Benjamini-Hochberg within each record and across the suite, and Holm to the headline family: the goodness-of-fit and out-of-sample criteria and the scored predictions. On this suite, the 18 tests give no discovery at q = 0.05 and no rejection at alpha = 0.05.
  - `amendment_log` lists the amendments of every reproduction protocol.
  - `statistics_markdown` writes `docs/statistical_protocols.md`.
- **New: the library record `statistical_protocols`, four coverage checks** (synthetic experiments with an exact truth; 68.3 and 95.4 % within three binomial standard errors; about 50 s):
  - the scoring rule of predictions, with asymmetric budgets: largest deviation 0.008;
  - the bootstrap interval of an ensemble spectrum against the exact moments E[I^p] of the single-mode BSV law. Importance shots at the variance-optimal scale cover at 0.65-0.69 (nominal 0.68). Plain shots under-cover the tail (0.06 for I^10). Importance shots at the scale 3 under-cover it too (0.55). Stratified shots over-cover a smooth moment (1.00 for I^2) and fail in the tail (0.07 for I^10);
  - the node certificate of driver ensembles, on clamped synthetic spectra whose exact end is computed by quadrature. Where the policy is first met (a change of at most one order from n to 1.5n nodes), the remaining error is at most 0.8 order. The change bounds the error of the finer sum in only 62 % of the refinements, so the certificate is not an error bound;
  - the standard error of quantum-jump trajectories against the exact master equation: coverage 0.70 and 0.99.
- **Changed: the bootstrap over shots refuses designs without independent shots** (`ensembles.estimators.estimate_spectrum(design=...)`, `IID_DESIGNS`). For one shot per stratum (stratified) or a scrambled sequence (qmc), it raises. The callers return the estimate without an interval:
  - `estimate_ensemble`;
  - `run_experiment` with such an estimator (`estimate["replicas"]` is None, with the reason);
  - `macroscopic_spectrum`;
  - `photoelectron_ensemble`, whose default estimator is now importance (it was stratified).

  `run_control_variate` needs a plain or importance base, and `macroscopic_hhg_ensemble` passes its design.
- **Changed: the chi-squared criteria of the reproduction protocols carry their degrees of freedom** (`Criterion.dof`). They were recorded by amendments of the Heimerl and Spasibko protocols, and no threshold changed. The content hash leaves an unset field out, so the Rasputnyi protocol keeps its registered hash.
- **Evidence snapshot** `docs/evidence/snapshot_2.13.8.json` against 2.13.7: 4 checks added; 0 removed; changed: protocol:heimerl2024 (amendments 1 to 2); protocol:spasibko2017 (amendments 0 to 1); 1 claim changed (n_checks).
- **Tests:** new `tests/test_pillarD_statistics.py`; the photoelectron and ensemble tests use designs with an interval.

## [2.13.7] — 2026-10-07

The independent-code program (Pillar D, D-7): every comparison with an independent code is explicit and audited, 13 comparisons with QuTiP 5 and The Walrus run live, and what they found is fixed.

- **New: `benchmarks.independent_codes`.** The codes (`CODES`: QuTiP 5, its PIQS module, The Walrus, PySCF, Qprop 3.2), the stored outputs of external programs with their input decks, commands and the SHA-256 of every file (`ExternalReference`, `benchmarks/data/external/references.json`: 5 references, 73 files; `verify_reference`), and one comparison protocol per IC or XR check: the code, the observables, the criterion as coded and its justification, the parameters, the convergence evidence of each side and the references read (`ComparisonProtocol`, `protocols.json`: 37 protocols, 30 IC and 7 XR). `ic_audit` checks a suite against the program's rules (a protocol for every IC and XR check, an independent code, a library computation in every IC check, verified references); `ic_markdown` writes `docs/independent_codes.md`.
- **New: the library record `independent_codes`, 13 comparisons run live** (`benchmarks.independent`, about 100 s): the open-system engines against QuTiP 5 (the Lindblad steady state, the resonance-fluorescence g2, the Mollow spectrum, quantum-jump trajectories against `mesolve`); Fock-space and QED engines against QuTiP 5 (photon-subtracted and photon-added squeezed vacuum, click heralding, the Floquet gap and the driven propagation of the Jaynes-Cummings atom, hybrid matter-field states); multimode Gaussian statistics against The Walrus (twin-beam heralding by hafnians, click patterns by the loop Torontonian, photon-number moments, Fock conditioning by loop hafnians). Each tolerance follows from the error estimates of both sides, which the result reports.
- **Fixed: `open_systems.emission_spectrum` mirrored the spectrum in frequency.** The kernel was e^(+i w tau) with
  <a+(t + tau) a(t)>, so a transition at +w0 appeared at -w0; it is now e^(-i w tau). A symmetric spectrum, such as
  the resonant Mollow triplet of the tests, was unaffected; a detuned, dephased triplet was off by 0.4 of its peak.
  Found by the comparison with QuTiP.
- **Fixed: QSHHG Fock heralding was returned where it is wrong** (`qshhg_sidebands.projective_state_engineering(..., "fock_herald")`). The TMSV ladder holds when the seed and the heralded sideband form a two-mode squeezed vacuum. In the default network of three lower sidebands, the other two amplify the heralded seed further, and its mean photon number was off by up to 2.5 (5.67 against 3.2 at h = 4). The route now compares the reduced pair with the TMSV of its coupling and refuses other networks with a `ValueError` that points to `qed.harmonic_conditioning.condition_on_harmonic` for n <= 1. Found by the comparison with The Walrus.
- **Fixed: `resonant_hhg_entangler.multipath_harmonic_state` ignored `coupling_coherent`.** It now displaces the comb by the diagonal channel of the base model, so one slice without chirp reproduces `entangled_harmonic_state` exactly, mean and covariance. The default (0) is unchanged.
- **Fixed: the docstring of `gaussian_multimode.two_mode_squeezer_symplectic`** gave the generator with the opposite sign. It is exp[r(a_i+ a_j+ - a_i a_j)]. The matrix is unchanged.
- **A skipped check is not a pass.** `certificate_policy.check_status` reports a check whose code is not installed (expected "skipped") as skipped, and `suite_status` counts these apart. A claim bound to a skipped check is unsupported, and the evidence gates do not count it. Three QuTiP checks (`attosecond_c7`, `backaction_c2`, `collective_c6`) now report themselves skipped when QuTiP is missing; before, they were absent.
- **Reclassified.**
  - Two internal routes compare two routes of the library, so they are closed form (CF), not IC: `harmonic_state/fock_route_equals_the_wigner_harmonic_state` (the exact Fock solution of the same model) and `solids_c4/band_basis_against_the_velocity_gauge` (the same model in another gauge and basis).
  - A new evidence class, **XR**: the stored outputs of an independent code, read without a library computation. Seven Qprop checks: `tdse3d_hydrogen/the_1d_atom_overionizes`, `the_3d_level_is_node_stable` and `ati_peaks_are_spaced_by_the_photon_energy`; `tdse3d_round4/importance_stratified_c_lies_in_the_node_band`, `importance_replicas_agree_at_035`, `the_3d_extension_is_largest_at_the_lowest_mean` and `argon_ends_at_the_finest_step_lie_beyond_the_cutoff`.
  - IC checks: 25 before, 30 now.
- **Checks that now compute in the run.**
  - `tdse3d_round4/argon_ppt_p_saturates_below_the_3d_atom` computes the library's saturation intensity, 3.14e14 W/cm^2. It used to read the value stored with round 4, 3.23e14, so a regression of the library could not fail it.
  - `molecules_c5/h2plus_energy_against_pyscf` computes PySCF's energies live when PySCF is installed. The stored file moved into the package (`benchmarks/data/external`); it was outside it, so an installed wheel lacked it.
  - `tdse3d_native/energies_match_qprop_discretization` reads Qprop's 1s energies from the stored reference `qprop_1s_energies`; they were literals in the check.
  - `qutip5` holds the state comparisons to 1e-10. They were held to the master equation's 1e-6.
- **The replicas of cluster round 4 are certificates** (`certificate_policy.replica_certificate`). For independent replicas, the change judged is their spread; replicas with identical ends cannot certify (`invalid`). The ensembles at 0.50 and 0.70 I_sat spread by 7.1 and 8.6 orders between replicas. The two replicas at 0.35 I_sat have identical ends, so they were not independent samples. Three checks are therefore unconverged (four in all), and the audit gains the item `round4_replicas`. Round 8, task R8-7, reruns them with distinct seeds.
- **The evidence graph** takes its code nodes from the registry and adds reference nodes (with verified hashes), linked to the checks that read them. For C1, the evidence gates count the three comparisons with The Walrus that run `qhhg.HarmonicState` (`evidence_gates.DIRECTION_CHECKS`); C1's only IC check had been an internal route.
- **Round 8:** R8-9 reruns the Qprop references with their commands and input decks stored; R8-7 now requires independent replicas.
- **Evidence snapshot** `docs/evidence/snapshot_2.13.7.json` (the last one stored was 2.13.4): 14 nodes added (the record `independent_codes` and its 13 checks), nine checks reclassified (IC to CF 2, IC to XR 6, MI to XR 1), and one claim changed, the count of checks.
- **Tests:** new `tests/test_pillarD_independent_codes.py`; the frequency sign of the emission spectrum, the refused QSHHG networks, the multipath coherent channel and the skipped status are tested where they live. `tests/test_pillarD_certificates.py` now expects the four unconverged checks and the replica item of the audit (the tier of this release found it still expecting one).

## [2.13.6] — 2026-10-07

The corrections the D-6 certificate audit forced (Pillar D): the focused macroscopic model and its tables.

- **Fixed: the focused model aliased the Gouy phase** (`propagation.macroscopic_bsv.focused_spectrum`). The harmonic field of a line was summed over slices with the phase taken at each slice's centre, so a slice spanning more than about a radian of the mismatch aliased. At the 4 um focus of the 1600 nm geometry a slice of the default 24 spanned 31 rad of the Gouy phase at H391, and mismatched harmonics built up as if phase-matched. Each slice now adds its field with the phase integrated exactly across it, e^(i phi) dz sinc(dk dz / 2), exact for a constant mismatch within the slice (`slice_sum`, public). `max_phase_step` reports the largest phase a slice spans. `focused_spectrum` and `slice_sum` join `__all__`.
- **The focusing tables are recomputed, every end with its certificate** (`docs/m4e_focusing.py`, `docs/m5e_detection.py`, `docs/m5e_detection_uncertainty.py`). The tables now use 24 shells and 32 slices at 800 nm and 48 shells and 96 slices at 1600 nm, the levels the audit refined. Each end stores the change of its -25 dB value from half the shells and slices:
  - at 800 nm, 56 of 72 ends converge (a doubling moves them by at most 0.5 order). The closed-shell BSV ends at 10 mbar are H50-56, against H48-59 before;
  - at 1600 nm, 13 of 34 converge. The BSV ends are H189-301, against H345-391 before, and the coherent ends H110-195. The earlier ends were artefacts of the aliasing.

  The ends that do not converge cross shelves of the spectrum at -25 dB, where the end jumps by orders. The tables mark them.
- **The audit judges the tables as reported.** `certificate_policy.audit` reads the certificates of `m4e_focusing.json` (`_focusing_tables_item`), and `docs/certificate_audit.md` is regenerated. The adaptive refinements of `docs/gen_audit_data.py` were rerun with the fixed model: at 800 nm 22 of 24 configurations converge, at 1600 nm 6 of 12.
- The Pillar A detection numbers are regenerated (`pillarA_numbers.json`, detection): the BSV end behind Zr at 1600 nm is H236, not H290.
- **Tests** (2 new: the exact in-slice integration against the analytic integral, and the reported phase step).

## [2.13.5] — 2026-10-07

Pillar D, part D-6: the convergence-certificate policy and its enforcement (D5 of the plan).

- **The policy** (`benchmarks.certificate_policy.POLICY`): for each solver or method, the parameters a certificate varies, the tolerance on its observable and the schedule (the plan's section 8.1). Examples: driver ensembles from n to 1.5n nodes until the -25 dB end moves by less than one order; the SFA's samples per cycle until 0.1 order; the Fock engines' cutoff + 1 and spacing halved until R moves by 1 %; the macroscopic model's shells and slices doubled until 0.5 order; Monte Carlo with four seeds at n and 2n.
  - `assess` judges a certificate against its method's row. The policy judges the change a certificate reached between its two finest settings, not the tolerance it was run with; a looser run tolerance is recorded as a note.
  - `QUESTION_POLICY` lists the rows each certifiable question must meet, and `assess_question` judges its stored certificates against all of them. 7 of the 8 meet the policy. The ensemble cutoff (whose certificate is stored now; `docs/gen_certificates.py`) meets the SFA row, its end moving 0.011 orders from 372 to 558 samples per cycle. It is below the Monte Carlo row: its sampling error is a bootstrap, without seeds or a 2n run.
- **The precision rule.** A printed number carries no decimal place finer than half the last change of its
  certificates (`supported_decimals`, `question_decimals`).
- **Enforcement.**
  - A validation result may carry the certificate of the expensive result it reports (`ValidationResult.certificate`). A check whose certificate is missing or below the policy is `unconverged`, apart from passed and failed (`check_status`, `suite_status`, the count `nChecksUnconverged`, the evidence graph's check status; a snapshot diff compares only the fields both snapshots track).
  - One check is unconverged: `tdse3d_hydrogen/the_3d_level_is_node_stable`. Its level moves 2.8 orders between 32 and 48 nodes, against the one order the policy allows.
  - A claim bound to an unconverged check is not converged.
  - A prediction of a certifiable question needs converged certificates, or `uncertified_reason`, which the registration keeps.
  - The 3D run store keeps the certificates of its runs (`RunStore.put(..., certificates=)`, `attach_certificate`, `certificates`), and a reused run returns them.

  The macroscopic tables are quoted with these changes until they are recomputed at certified settings.
- **Tests** (14 new).

## [2.13.4] — 2026-10-06

Pillar D, part D-5: the prediction registry (D4 of the plan).

- **The scoring rule is fixed at registration.** `register_prediction(..., scoring=...)` stores it in the registration block, which the entry's id hashes (`validate_scoring`):
  - `{"rule": "pull", "k": k}` (the default, k = 2);
  - `{"rule": "interval", "level": 0.68 or 0.95}`;
  - `{"rule": "log_score"}`.

  `score_prediction` applies the registered rule and refuses a different k. Entries registered before 2.13.4 carry no rule: they are scored under the library's earlier default (pull, k = 2), and each score records where its rule came from (`scoring_rule_source`). Every score also records its Gaussian log score and whether the measurement lies within the 68 % and 95 % intervals.
- **Outcomes are stored apart from the registration.** A score is its own file (`outcomes/<id>__<n>.json`) with the registration hash it scored; scoring never changes the entry file. Scores stored inside entries before 2.13.4 stay there; `get` and `entries` return both. Scoring still verifies the registration first.
- **Withdrawal.** `withdraw_prediction` records an open prediction's withdrawal with its reason (`withdrawn/<id>.json`); the entry stays. A scored prediction cannot be withdrawn, and a withdrawn one cannot be scored. The statuses are open, scored, superseded and withdrawn (`prediction_status`); the counts gain `nPredictionsWithdrawn`, and the evidence graph and the evidence gates use the status (a withdrawn prediction is no evidence for its direction's gate).
- **Calibration** (`prediction_calibration`), over the latest scores, overall and per group:
  - probabilistic scores (a combined one-sigma uncertainty) give the fraction within the 68 % and 95 % intervals and the mean log score;
  - range-only scores (a budget of systematic or definition ranges against an exact value) have no interval and are counted apart.

  On the project registry: the 12 scored predictions, all retroactive and scored against the library's own simulations, are all range-only, so none can test the calibration of the budgets' statistical parts. 10 lie within their ranges; 2 lie outside (the two ADK saturation intensities, documented failures). A first draft of the function counted range-only scores as outside both intervals (coverage 0); it was corrected before release.
- **Fixed: a detector contribution** (kind `detector`, part D-4) now combines in quadrature with the statistical and numerical parts when a prediction is scored; it had been treated as a systematic range. No registered prediction carries one.
- **Tests** (8 new).

## [2.13.3] — 2026-10-06

Pillar D, part D-4: detector and apparatus models.

- **The four rules of the part:**
  1. Every reproduction declares its detector (the data standard and the protocols enforce it; a test checks both).
  2. A calibration's uncertainty enters the budget as its own contribution: `uq.core.KINDS` gains `"detector"`.
  3. The intensity calibration is a nuisance parameter with a prior.
  4. Indistinguishable detector and emission effects are named, with their fits and the measurement that would separate them.
- **`expdata.apparatus`:**
  - `IntensityCalibration`: a mean-one lognormal factor marginalized with Gauss–Hermite nodes; its spread is booked as a detector contribution. For an I⁸ yield, a 20 % calibration multiplies the expected yield by E[κ⁸] = 3.0.
  - `focal_volume` and `focal_average`: a 3D Gaussian focus (the volume above a fraction of the peak, (4/3)β + (2/9)β³ − (4/3) arctan β) or a thin jet.
  - `spectrometer_response`: efficiency and Gaussian resolution.
  - `NamedAlternative` and `alternatives_report`.
- **Record `apparatus_d4`** (library record):
  - electron-counter thinning, F' = 1 + η(F − 1), to 4e-16;
  - lognormal calibration moments, to 3e-16;
  - focal averages of a constant against the focal volume, to 6e-11;
  - the spectrometer's area and resolution, to 3e-8;
  - the three calibration routes on a synthetic source, with a biased route flagged;
  - the named alternatives of Heimerl et al. 2024, computed on the uqdata dataset. Yield compression in the emission (χ² 5.8278, p = 0.212, M = 8.65, scale 143.3 electrons) and multi-hit loss in the detector (χ² 5.8281, p = 0.212, M = 8.56, N_d = 143.5) fit the six Fano factors equally; without either, χ² is 15.87 (p = 0.007). The measurement that would separate them is a change of the collection efficiency.
- **Fixed: the FE-DVR grid failed to build with NumPy 2.5.** NumPy 2.5 returns the eigenvalues of every real non-symmetric matrix, hence every root found by `numpy.polynomial`, as complex even when their imaginary parts vanish. `tdse3d.fedvr` took its Gauss–Lobatto points from `legroots` as real, and the in-place sum of the weights raised a casting error, so every FE-DVR calculation failed: the argon and xenon solvers, and the records that use them.
  - The points are now taken as real after checking that the imaginary parts vanish; a genuinely complex root is refused.
  - The values are unchanged: against SciPy's Gauss–Jacobi points (α = β = 1) they agree to 3e-15 for orders 3–21.
  - Found when the validation suite was rerun on a machine with NumPy 2.5.3. The library's other non-symmetric eigenvalue calls already handle complex results.
  - Libraries 2.8.2 (cluster round 7) and 2.12.9 (round 8) have the old code. On NumPy ≥ 2.5 their FE-DVR tasks fail; the round-8 environment check stops at its R8-2 smoke run.
- **Fixed: on a multiphoton resonance, the dressed transition energy of the Jaynes–Cummings model could follow the wrong branch.** `qedhhg.JaynesCummingsHHG.stark_shifted_gap` unfolds the Floquet gap from its field-free value: at each field it takes the candidate kω_L ± g nearest to a linear extrapolation.
  - When the field-free gap is an exact multiple of ω_L (the record `suman2026jc` uses ω_eg = 5ω_L), the two branches are equidistant at the first field, and last-bit rounding chose one. On the previous machine it chose the upward shift, which agrees with second-order theory to 5.4e-6; on this one it chose the mirror branch (5.2e-3), and the check failed. It had been passing by luck.
  - Ties are now broken by the dressed-state labels: `floquet_gap_signed` labels each Floquet state by its overlap with the field-free excited state, which keeps the sign of the shift.
  - Results are unchanged wherever the choice was unambiguous: the record's other seven checks are identical, and the dressed-state check returns the earlier value, 5.381777643864716e-06, to the last digit.
- **The evidence change log ignores rounding noise.** `benchmarks.evidence.diff` gains an absolute floor (`atol`, 1e-12): a number changes when it moves by more than both tolerances. The first comparison across machines (2.13.2 computed on the previous machine, 2.13.3 on this one) reported 16 check values as changed, all residuals at the rounding level: norm errors, Chern-number deviations and identities near 1e-15. With the floor, the change log shows the six new checks and the check count going from 824 to 830; a verdict change always counts.
- **Tests** (17 new: 7 for the apparatus layer, 7 in `tests/test_fedvr_roots.py` 2 in `tests/test_jc_dressed_branch.py` for the fixes, and 1 for the change log).

## [2.13.2] — 2026-10-06

Pillar D, part D-3: reproduction protocols.

- **`benchmarks.protocols`:** a reproduction of measured data (evidence class RD) follows a `ReproductionProtocol`. The protocol records:
  - the domain (the data points the model is claimed for, and why);
  - the model (route, level, fixed and fitted parameters);
  - the detector (adapter, nuisance parameters, named alternatives);
  - the statistic and its assumption class;
  - the acceptance criteria, the out-of-sample quantities, the extensions to test if acceptance fails, and the model-comparison rule;
  - the registration date, whether the data had been seen, and the amendments with their reasons.
- **The validators read their criteria from the protocols** through `judge`, so the criterion in the code is the one recorded.
  - The Heimerl, Spasibko and Rasputnyi checks were refactored this way, with identical quantities and verdicts.
  - A test asserts that every governed validator judges through its protocol.
- **Every RD check is governed by exactly one protocol** (a test). A reproduction without one is refused.
- **A protocol changes only by amendment.** Its content hash and amendment count are registered (`benchmarks/data/protocols/registry.json`); a change without a new amendment fails the tests.
- **The three protocols codify the criteria in use** and are registered retroactively (`registered_before_data = False`): the data had been seen. The Heimerl history is kept as an amendment made after the data were seen: χ²/dof < 4 replaced by p > 0.05, under which the one-mode-number model is rejected (p = 0.007) and a compression model fits (p = 0.21).
- **Fixed while verifying the refactor:** a criterion lookup returned the first match, so a pattern (`bsv_fano_*`) could judge a check that has its own exact criterion (`bsv_fano_chi2`). An exact id now wins, and among patterns the most specific; a test pins this. The comparison of all 45 checks of the three records before and after the refactor (verdicts and computed values) is identical.
- **Corrected before release:** the generated protocols table showed the first encoding governing 11 and 9 checks against the records' 10 and 8 RD checks. The patterns `bsv_fano_*` and `enhancement_n*` also captured a reference check (`bsv_fano_chi2_one_mode_number`) and the fourth harmonic, which lies outside the domain at reduced intensity.
  - The governed checks are now listed explicitly.
  - A test asserts that a protocol governs only reproductions.
  - The n = 4 enhancement keeps its own 3σ rule as a reference comparison; its verdict is unchanged.
- **Protocol outcomes:** `protocol_outcome` gives reproduced, partly reproduced (the out-of-sample quantities pass, a fit fails) or not reproduced. All three are reproduced.
- **Templates:** `protocol_template` for counting moments, correlation functions and yield curves.
- **The evidence graph gains protocol nodes:** governed checks are judged by them, and a protocol reproduces its dataset.

## [2.13.1] — 2026-10-06

Pillar D, part D-2: the data standard, uqdata 1.0.

- **`expdata.uqdata`:** measured data enter the library in one schema, stored as a directory or an HDF5 file.
  - The parts:
    - `experiment.json`: the reference, group, date, apparatus, driver with uncertainties and calibrations, conditions;
    - `detector.json`: a `povm` adapter, or "ideal" with the reason, with the calibration;
    - `data/`: observables with axes, units and separate counting, systematic and digitization uncertainties;
    - `licence.json`, `provenance.json`: the source files with their SHA-256, the script and the date;
    - `MANIFEST.json`: the file hashes and the dataset's content hash.
  - `validate` returns every schema error at once.
  - The licence is enforced: "moments only" admits only moments or derived values, "on request" and "none" admit no measured data, and anything short of "full" says how to obtain the raw data.
  - `read_dataset` refuses files changed since their manifest.
  - `digitization_uncertainty` (repeated digitizations) and `axis_calibration_uncertainty` (the tick-fit residuals propagated with the fit's covariance, linear or logarithmic axes) give a digitized curve its uncertainty. `from_digitized_csv` refuses a curve without one.
  - Converters take the DOI as an argument, never from memory: `from_heimerl_moments`, `from_spasibko_table`, `from_rasputnyi_source_data`, `from_digitized_csv`.
- **Shipped datasets** (`benchmarks/data/uqdata/`, written by `docs/convert_uqdata.py` with the DOIs of the library's records):
  - Heimerl et al. 2024: 5 observables, moments only, electron counter;
  - Spasibko et al. 2017: the enhancement table, derived values only, an ideal detector, since the enhancement is a ratio in which the efficiency cancels;
  - Rasputnyi et al. 2024: 8 yield curves, CC BY 4.0, spectrometer.
- **The evidence graph gains dataset nodes.** A record links to its dataset. A check judged against measured data (evidence class RD) links to the dataset it tests; the Rasputnyi reproduction in `solids_c4` is linked explicitly.
- **Evidence snapshots record datasets** (content hash, redistribution), so the change log sees a dataset added or replaced. The snapshot of 2.13.1 against 2.13.0 shows three datasets added and no claim changed.
- **Tests** (6 new).

## [2.13.0] — 2026-10-06

(Plan: `pillarD_validation_data_plan.md`; breakdown and status: `docs/pillarD_status.md`.)

- **`benchmarks.evidence`:** one graph of the library's evidence.
  - Nodes: the validation checks (passed, evidence class, kind, value), the records, the independent codes named by IC checks, the questions (capabilities), the stored certificates, the registered predictions (open, scored, superseded) and the claims.
  - Edges: a check tests a record or a code; a capability is backed by its records' checks; a certificate certifies a capability; a prediction predicts a capability and may supersede another; a claim is supported by checks, certificates and predictions.
  - Queries: `evidence_for` (the evidence behind a node, with its verdict), `gaps` (claims, capabilities or directions below their gate), `snapshot` and `diff` (what changed between two releases), and `save_snapshot`.
  - At this release: 1065 nodes and 1231 edges. The first snapshot is `docs/evidence/snapshot_2.13.0.json`.
- **`benchmarks.claims`:** Its value is read from its source, never typed: a stored certificate, the computed value of
  a check (with an optional transform), a registered prediction, or a count of the suite.
  - Its verdict is mechanical. It is supported when every bound check exists and passes, the passing evidence carries the required classes, and every required certificate converged. It is not converged when only a certificate fails, and unsupported otherwise, with the reasons.
  - 16 claims at this release, all supported: the seven certified flagship answers, five check values, two registered predictions and two counts.
- **Stored certificates.** `docs/gen_certificates.py` runs the seven flagship questions with their notebooks' inputs and stores the certified answers in `benchmarks/data/certificates/` (package data). All seven converged.
- **Documents.**
  - It also writes the claims table and the flagship table from the stored certificates, and the graph's size.
- **Finding, for part D-7.** The graph's code nodes show that some checks classed IC name an engine of the library as their independent code (`qhhg.fock_sfa`, "3D TDSE", "the Wannier velocity-gauge solver"). They will be audited.
- **Tests** (6 new).

## [2.12.9] — 2026-10-05

- **The full fast tier, run in full for the first time in this stage, found two failing tests** in `tests/test_benchmarks.py`. Both are older than this stage's closing step: the release runs had covered only the files each change affected.
  - `test_registry_integrity` required a DOI of every record. Twelve library records cannot have one: the Pillar C records, `predictions`, `tdse3d_native` and `tdse3d_round4`.
    - New field `BenchmarkDataset.library_record` marks a record that validates the library itself (closed forms, independent code, its own runs), with no source paper.
    - The test now requires a DOI of every other record and forbids one on a library record.
  - `test_full_suite_passes` required no known failures, although the inconsistently scored predictions (since 2.9) and the documented record failures are recorded outcomes. It now follows the documented known-failure policy.
- **Three further failures from the same run:**
  - `test_pillarC_presets` pinned the preset list to the eight published experiments. The two library presets added in 2.12.4 broke it (introduced in this stage). They are now declared as library scenarios and held to the same field rules. Writing their notes in full found five unnoted fields (the kinds' defaults), now noted.
  - `test_quantitative_reproduction` counted summary checks in two data sets only. Since the C4 record's Rasputnyi reproduction, the documented number counts a third. The test now counts the whole suite.
  - `test_provenance`: three cited preprints were never registered.
    - 1705.03608 (exact H2+ energies; registered after verifying the paper);
    - 1006.1824 (van der Zwan and Lein; registered from its bibliography entry);
    - 1909.09185 (the ZnO effective mass): its authors could not be verified.
- **A sixth defect, hidden behind the first:** once the DOI rule passed, `test_registry_integrity` reached its next rule. Every quantity must be a dictionary with a confidence and a note, and `molecules_c5` (2.11.3) stored the H2+ reference energies as a string. They are now two quantities, E0 and ΔE of Olivares-Pilón and Turbiner, Table I.
- **A seventh, hidden by a filter:** `test_meta_registry_matches_validators` reruns every validator, so the release runs of this stage excluded it (`-k "not meta_registry"`). It requires every check to be classified in the central table `_CHECK_META`, except in four records whose checks classify themselves at run time. 40 checks in 11 Pillar C records, from this stage and the earlier ones, set their class inline instead. This is also why `evidence_of` missed them before 2.12.4.
  - The 40 are now declared centrally with exactly the kinds and sources they carry; no class changes.
  - `_apply_meta` now rejects a class set inline that disagrees with the table. Before, the inline value won silently, so the two could drift apart.
- **The ZnO effective-mass check is re-sourced.** It now compares with 0.24 m_e (Makino et al., arXiv:cond-mat/0507009, Table I, citing Landolt–Börnstein; paper verified and registered) instead of the range 0.23–0.28 m_e taken from 1909.09185. The tolerance (10 %) is unchanged, and the model's 0.219 m_e passes at −8.8 %.
- **Published number for C4** (`solids_c4`, `cutoff_against_ghimire_2011`): Ghimire et al., Nat. Phys. 7, 138 (2011) observe a cutoff around H25 in ZnO at 3.25 µm and ~0.6 V/Å, scaling linearly with the field.
  - Criterion, stated before the model values were read: the end of the full single-shot spectrum at 0.6 V/Å within H21–H29.
  - It **fails**: the model's full spectrum (one line through the zone) does not end within the 61 computed orders at any field from 0.1 to 0.8 V/Å.
  - Reported as context, not as a substitute test: the interband end is H28.6 at 0.6 V/Å, and it is not linear in the field.
  - Kept in `RECORD_KNOWN_FAILURES`; cluster task R8-4 gives the zone average.

## [2.12.8] — 2026-10-05

A quadrature split at a threshold, for shares that switch there; the solid clamp and cluster round 8 use it.

- **`ensembles.estimators.threshold_split_nodes`:** nodes, weights and the beyond-threshold mask of an intensity law, split at a threshold.
  - The cells follow one coordinate: uniform in the probability below the median, logarithmic in the tail probability above it.
  - The threshold is a cell edge, and inside each cell a Gauss–Legendre rule acts in the matching variable; the weights are the exact cell masses.
  - Against the exact share of an I^p signal beyond a threshold (regularized upper incomplete gamma), the relative error is 1e-4 to 1e-6 at 54 nodes. The cases cover a threshold in the bulk, deep in the tail and below the mean, for 1 and 4 modes. The earlier grid scattered by ±3 % at 24 nodes, because nodes cross the threshold as it is refined.
  - `GammaIntensityLaw` gains `cdf` and `sf`.
- **`solids.clamp.bsv_ensemble`** places its shots with the split quadrature by default; `quadrature="grid"` keeps the earlier grid.
  - The stored ensembles (`c4_saturation/zno_solid_clamp.json`) are regenerated. Single-mode BSV at 0.2 I_bd: 2.5 % of the shots lie beyond breakdown and carry 75, 83 and 93 % of H11, H21 and H31 (old grid: 76, 84, 87 %); four modes give 8 % (10 %). Every claim of `solids_c4` holds.
  - `docs/c4_solid_clamp.py` now writes both copies, the figures' and the record's. The record had been reading a copy updated by hand.
- **The C4 question and notebook:** the certificate's tolerance is 0.01 (it was 0.05, which matched the old grid's scatter); the notebook certifies 0.7561 against 0.7549.
- **Cluster round 8:**
  - The R8-4 merge places its shots with the split quadrature (102 nodes) and certifies each share against 54 nodes (`quadrature_change` in the summary), so C4's predictions start converged.
  - The bundle ships this library; the environment check requires 2.12.8 or later. The workers are unchanged.
- **Tests** (1 new).

## [2.12.7] — 2026-10-05

- **Withdrawn: the C3 published-number check of 2.12.6** (`photoelectrons`, `rescattering_cutoff_against_the_published_law`). It repeated the comparison of the existing check `rescattering_plateau_end_follows_the_cutoff_law`: the same law, 10.007 Up + 0.538 Ip, for hydrogen and 8 cycles, within 3.9 %. One comparison was counted twice, once as CF and once as MP. Removed; C3 keeps one MP check.

## [2.12.6] — 2026-10-05

- **Published-number check for C3** (`photoelectrons`, `rescattering_cutoff_against_the_published_law`). Argon at 2e14 W/cm² and 800 nm (γ = 0.81), flat-top pulse: the end of the SFA rescattering plateau along the polarization (`plateau_end`) is 125.4 eV = 10.51 Up. The published law T = 10.007 Up + 0.538 Ip (Krüger et al., arXiv:1209.5195, Suppl. Eq. 2) gives 127.9 eV: a deviation of −2.0 %, within the 10 % criterion stated before the comparison. The classical trajectories end at 9.98 Up; the binding energy adds the stated quantum correction.

## [2.12.5] — 2026-10-05

- **`strong_field.tip_statistics.bandwidth_smoothed_curve`:** the Fermi-sea current averaged over a Gaussian spectrum (probabilists' Gauss–Hermite nodes; an incoherent average of single-frequency currents). Part 2 removes the module's "experimental" label.
- **Stored curves** for tungsten at 1600 nm (W = 4.5 eV; E_F = 9 eV as an assumption, 11 eV as its bracket; single frequency and 9 % FWHM): `benchmarks/data/c3_tip/tungsten_1600nm.json`, generated by `docs/c3_tip_curves.py`.
- **Findings:**
  - J(F) rises by 20 decades with channel-closing dips; the bandwidth makes them fewer and shallower (4 to 2, the deepest from −0.69 to −0.27 in ln J).
  - The operating point stays ambiguous: the effective order equals 4 at 13 local fields with and without the bandwidth (15 and 11 at 1560 nm).
- **Record `tip_emission`:**
  - CF: the multiphoton limit is the gamma-mixed Poisson law (g2 183.87 against 183.86, the distribution to 1.4e-4).
  - MI: the operating point stays ambiguous with bandwidth.
  - MP: the Heimerl 2024 tail of the strongest BSV row (2.42 electrons, 7.5e-3 ± 0.9e-3) at every operating point, against a 3σ criterion stated before the comparison. It **fails**: the first-principles tip under nominal single-mode BSV, nothing fitted, gives 1.1–2.0e-2. This is kept as a recorded outcome in a new documented category, `validation.RECORD_KNOWN_FAILURES` (each failed record check with its reason); the suite's test admits known failures only from scored predictions or that list.
- **Correction:** part 1 (2.9.5) reported the Heimerl tail as reproduced at every operating point, but it compared the model at 0.27 electrons with a tail measured at 2.42 electrons.
- **Predictions** (scenario target `tip/metal_emission`, the first-principles tip), for a tungsten tip under single-mode BSV at 1600 nm. The quantity is the electron-number g2, which any binomial detection efficiency leaves unchanged:
  - 0ec6a5c4: 78.7 at a local mean field of 4 V/nm (E_F 11 eV: 92.3; single frequency: 72.4);
  - 92c55406: 29.4 at 8 V/nm.
- **Tests** (3 new).

## [2.12.4] — 2026-10-05

Pillar C closing step 1 completed: the flagship notebooks. Two unconverged defaults corrected, one more prediction superseded.

- **Flagship notebooks** (`examples/flagship_c1_*` … `flagship_c7_*`): one per direction, each executed from a preset to a certified answer by `docs/build_flagship_notebooks.py`. Each shows the preset's field notes, the certificates, the validity diagnostics, the evidence and one comparison that makes the direction's point (e.g. BSV against coherent g2; the coherent driver's selection p/q with p = −2.4 for H19 of argon, a plateau harmonic; thermal against squeezed 2ω noise; RABBITT visibility against the dressing state). A test checks that every stored notebook was executed without error to a certified answer.
- **Presets** `pillarC-argon-bsv` and `pillarC-h2plus`: the scenarios of the Pillar C predictions, with every field's source noted.
- **Certificates reuse the answer at its own setting** (one run fewer; a whole 3D run for C5).
- `conditional_driver` reports the local yield exponent.
- **Corrected defaults** (found by the notebooks' certificates):
  - `qhhg.backaction_mixture.joint_driver_harmonic_mixture` from 400 to 1600 nodes. E[u|click] for H19 of argon is 1.774, 1.762, 1.760, 1.7605, 1.7603 at 400–6400 nodes; prediction 4f00edc0 (1.773, −0.12/+0.30) stands within its budget.
  - `atto_interferometry.attosecond_trains.train_statistics` from 48 to 384 shots. The jitter is 110.6, 120.7, 120.2, 119.1, 119.9, 119.4 as at 48–1536 shots.
  - The certificate tolerances follow the answers' needs: 0.005 for E[u|click], 2 as for the jitter.
- **Correction: prediction 63b5ae36 is superseded.** Its 110.6 as was a 48-shot quadrature artefact, outside its registered range (−40.5/+0 as). New entry 550a5151: 119.9 as, budget harmonic amplitudes −47 as (model) and quadrature ±1 as (numerical).
- **Fixed: `questions.evidence_of` under-counted the evidence.** It read only the static check metadata, which misses the checks that classify themselves at run time (for the C7 question: 3 CF and no MP, against 3 CF, 1 IC, 2 MP and 1 MI). It now reads a generated classification of every check of the suite (`benchmarks/data/check_classes.json`), kept current by a test.
- **Tests** (8 new).

## [2.12.3] — 2026-10-05

The C6 independent-code check and the merged duplicate paths of Pillar C.

- **C6 independent-code check** (`collective_c6`, `dicke_cascade_against_qutip_piqs`). QuTiP's permutation-invariant solver integrates the full collective Lindblad master equation of N emitters from full excitation. Its intensity γ⟨J+J−⟩ matches the ladder rate equations of `qhhg.collective.dicke_cascade` to 5e-12 (N = 6) and 1e-10 (N = 20) of the peak.
- **Merged: the collective g2 laws.** `theory.correlated_emitters.pairwise_intensity_statistics` (the lowest layer, re-exported by `sources.collective`) computes the normally ordered intensity cumulants of N emitters with pairwise correlation c, the one cumulant path. `theory.correlated_emitters.correlated_emitter_g2` and `hhg_click_statistics.antibunching.diluted_g2` (c = 0) delegate to it, bit for bit (regression test). `propagation.quantum.n_emitter_scaling` stays apart: it scales the quadrature variance of coherently added fields.
- **Recorded: the photoelectron spectra** of the SFA, the 1D and the 3D TDSE are behind one interface, `qo_core.adapters.PhotoelectronResponse`; this was done in C3.2.
- **Fixed:** the photoelectron yield of a 3D medium through that interface summed the angles instead of integrating over the solid angle. No record or cluster task used it: round 8 integrates `tsurff_spectrum` directly.
- **Tests** (2 new).

## [2.12.2] — 2026-10-05

Independent-code checks for C2 and C7, and a correction of the coherent driver's back-action.

- **C7 independent-code check** (`attosecond_c7`, `rabbitt_dressing_against_qutip`). QuTiP 5 computes the RABBITT sideband signal ⟨B†B⟩, with B = M_a e^{iωτ} a + M_e e^{−iωτ} a†, in a truncated Fock space, for coherent, thermal and squeezed-vacuum states it builds itself. It matches the closed forms of `quantum_dressing_rabbitt` to 2e-9 of the signal, for two pathway ratios.
- **C2 independent-code check** (`backaction_c2`, `conditioned_driver_against_qutip`): exact QuTiP dynamics of q = 3 photon conversion, conditioned on a click. For a coherent driver the Poisson-count assumption holds to 1 % and the library's net shift agrees within 6 % of the paid photons (orders in Y/n at n = 25). A Fock driver's bookkeeping is exact to 2e-14; its counts are not Poissonian (a stated limitation of `photon_statistics="fixed"`).
- **Correction: the coherent driver's conditional shift.**
  - Before this version a coherent driver was one classical component: a click lowered it by the paid photons, q (E[k|click] − Y). That holds only for a driver of fixed photon number (a Fock state).
  - A coherent state's Poissonian photon-number noise lets a click select brighter components. At leading order the selection is +p Y η e^{−ηY}/(1 − e^{−ηY}) for a local yield law I^p, against the paid −q times the same factor. It offsets a fraction p/q of the paid photons and cancels them only for perturbative conversion (p = q).
  - QuTiP (q = 3, |α = 5⟩): net −0.16 against −2.62 paid, reproduced to 0.1 % by a Poisson mixture of Fock drivers.
  - `joint_driver_harmonic_mixture(photon_statistics=)`: `"poisson"` is the default for `coherent=True`, with the selection computed analytically because a quadrature over a relative spread of 1/√N loses it to rounding; `"fixed"` keeps the old behaviour.
  - The check `coherent_driver_conditional_shift` is now `fixed_number_driver_conditional_shift`, and a new check, `coherent_driver_selection_offsets_p_over_q`, asserts the ratio exactly.
  - The BSV results and prediction 4f00edc0 are unchanged: there the selection exceeds the paid photons by orders of magnitude.
- **Fixed:** the coherent selection guards a zero yield (no emission: nothing to condition on) instead of returning NaN.
- **Tests** (2 new assertions).

## [2.12.1] — 2026-10-05

Pillar C closing step 1, first part (questions, catalogue, evidence gates), and a correction of a registered prediction.

- **`questions.pillar_c`:** eight registered questions for directions C2–C7, each wrapping a validated engine. Certifiers refine nodes, shots or partial waves and report convergence.
  - `conditional_driver` (C2);
  - `electron_clamp` (C3);
  - `solid_clamp_share` (C4: scenario target `material/sbe`, an optional known breakdown field, at least 200 points per cycle because the Bloch equations diverge for strong shots below that, and a refusal of diverged results);
  - `two_centre_minimum` (C5: with diagnostics that the minimum lies inside the k R = π bracket and that the grid holds the classical excursion);
  - `noise_induced_even_harmonics` (C5);
  - `macroscopic_harmonic_g2` (C6);
  - `attosecond_timing_jitter` (C7);
  - `rabbitt_dressing_visibility` (C7).
- **C1's `harmonic_statistics`** gains a certifier: g2 at half the Wigner samples, within 5 %.
- **`tdse3d.molecular_spectra`:** the single-trajectory analysis of C5.1 (`gated_burst`, `single_trajectory_minimum`) as a library function.
- **`benchmarks.evidence_gates`:** the gates of the scope plan (Section 7.3) applied to the suite, the prediction registry, the question registry and `examples/`. It generates `docs/evidence_gates.md` and `docs/question_catalogue.md`, both kept current by tests. Every direction is experimental today: no flagship notebook; C2, C3, C6, C7 lack an IC or RD check; C4 lacks a prediction.
- **Correction: prediction 9cadea5c is superseded.**
  - The certificate of `macroscopic_harmonic_g2` found the shot quadrature of `propagation.quantum_phase_matching.macroscopic_statistics` unconverged at its default of 40 nodes. g2 of H19 under single-mode BSV is 2.91, 3.54, 3.72, 3.74, 3.74 at 40, 80, 160, 320, 640 nodes, and insensitive to the tail cut-off. The registered 2.92 was a quadrature artefact, outside its stated budget (−0.10).
  - The default is now 400 nodes.
  - `register_prediction(supersedes={"id", "reason"})` registers a correction as a new entry; the superseded entry is never edited. The counts report superseded entries apart (`nPredictionsSuperseded`) and exclude them from the open ones.
  - New entry 7b5a6007: 3.747, budget plasma at emission −0.34 (model) and quadrature ±0.01 (numerical).
  - The `collective_c6` claims hold at converged quadrature: single atom 5.52; macroscopic 4.43, 3.83, 3.75 at 0.01, 0.03, 0.1 bar.
- **Tests** (4 new).

## [2.12.0] — 2026-10-05

The code that cluster round 8's molecular tasks need. The validation suite has 816 checks (1 added, CF).

- **`tdse3d.molecular_tilted.tilted_molecule_run`** (task R8-5).
  - Linear molecules with the field at angle θ to the axis. The molecule stays along z, with m-diagonal multipoles applied per m block, and the field's x part couples m to m ± 1, in channels (l, m) with |m| ≤ m_max ≤ l ≤ l_max.
  - The angular matrices come from an exact spherical-harmonic quadrature. The dipole D = cos θ Z + sin θ X is diagonalized once, so the dipole step is exact and costs two matrix products per step.
  - It records the dipole along the field and perpendicular to it, and has a field-free mode and checkpointed segments.
- **`molecular_tdse_run(stop_after=, resume=)`** (task R8-6): checkpointed segments that carry the merged anisotropic half step. A segmented run is identical to the uninterrupted one (6e-16).
- **`tdse3d.pulses.TwoColourPulse`**: a flat top with sin² ramps, E0 env(t) [cos ωt + ε cos(2ωt + φ)].
- **Checks.**
  - Hydrogen with every m gives the same dipole along the field at θ = 0 and 0.9, to 1e-13, with no perpendicular dipole: rotational invariance, now a CF check in `molecules_c5`.
  - H2+ at θ = 0 agrees with the aligned propagator to 3e-8, the difference of their dipole splittings.
  - The tilted checkpoint reproduces the uninterrupted run to 2e-15.
- **A suite-composition test, rewritten.** It asserted that signature checks exceed a third of the suite, a frozen share that the closed-form checks of waves 2–3 dilute (272 of 816). It now asserts the referee's requirement directly: the evidence-class counts the documents quote, generated into `docs/numbers.tex`, equal those computed from the suite, all five classes present. Signature checks remain above a quarter.
- **Tests** (1 new).

## [2.11.6] — 2026-10-05

Pillar C, step C5.3: chiral-only harmonic channels under a fluctuating field component. With this step direction C5 is complete here, and so is wave 3; tilted molecules and long-pulse 3D checks go to the cluster. The validation suite has 815 checks (4 added: 3 CF, 1 MI).

- **`symmetry.noisy_chirality`.**
  - `perturbation_eigenphase`.
  - `first_order_channel_dimension`: the first-order selection rule of a fluctuating mode. An operation of the mean field constrains the emission linear in the mode only when it maps the mode onto itself, R eps_f = λ e^{i m_f ω τ} eps_f. The β and β* terms then obey the eigen-relations with λ and λ*, and the channel is the span of both eigenspaces.
  - `noisy_chiral_channels`: the chiral-only channels of the mean field (`symmetry.improper`), classified as protected or opened.
- **Findings, exact.**
  - Amplitude and phase noise of an existing component keeps every selection rule of the mean field at all orders, whatever its quantum state.
  - A field of odd harmonics only, in any polarizations, keeps inversion with a half-period shift. That operation forbids even harmonics to achiral media, while chiral media still emit them.
  - So the chiral-only even harmonics of ω + 3ω synthetic chiral light are immune, at all orders, to any quantum noise at odd harmonics: squeezed vacuum or BSV at ω or 3ω, in any polarization. Noise at even harmonics (a 2ω leak) opens them at first order, as a background to the chiral signal.
- **Record `chirality_c53`:**
  - (CF) amplitude and phase noise protects every channel (three fields, every component, orders 1–10);
  - (CF) odd-harmonic noise cannot open the even chiral channels (random polarizations at ω, 3ω, 5ω, with the inversion-and-half-period operation found in each directly computed group);
  - (CF) the first-order channels never exceed the full field's, computed directly with the mode at a fixed coherent amplitude;
  - (MI) even-harmonic noise opens the chiral channels.
- **Performance.** The record's symmetry searches use operations of order up to 6 and shifts in twelfths, which cover these fields. The first version took 203 s; this one takes 9 s, with the same verdicts.
- **Documentation** (no code change).
  - Its check listing is regenerated from the suite (756 to 815 rows: it had been stale since the solids records), and
    its package map and worked examples cover waves 2 and 3.
  - `docs/refs.bib`: the two entries under `riveradean2022` are split. The ATI light–electron entanglement paper keeps the key; the coherent-state-superposition paper is now `riveradean2022css`. With the duplicate, its citations had printed the wrong paper.
  - `docs/cluster_round8.md`: R8-5 (alignment scan of tilted H2+, which needs m coupling) and R8-6 (long-pulse two-colour H2+ scoring prediction 877f0f4a, which needs checkpointed segments in `molecular_tdse_run`).
- **Tests** (2 new).

## [2.11.5] — 2026-10-05

Pillar C, steps C5.2 and C5.4: structure data through PySCF, and symmetry breaking by quantum noise. The validation suite has 811 checks (4 added: 2 CF, 1 IC, 1 MI). One prediction is registered (22 in the registry, 10 open).

- **`tdse3d.molecular_structure.linear_molecule_from_pyscf`** (PySCF is an optional dependency).
  - It returns the geometry, nuclear charges, orbital energies, the Koopmans Ip and the total energy, and refuses non-collinear geometries.
  - It does not build an SAE potential for many-electron molecules. Bare point charges cannot represent the screened potential, and the lowest state of such a model is not the HOMO of N2.
  - `docs/c5_pyscf_h2plus.py` stores PySCF's H2+ energies, so the suite does not require PySCF.
- **Target kind `molecule/tdse3d`** (one-electron molecules, parallel alignment). N2 and the like are refused.
- **`qhhg.noise_symmetry_breaking`.**
  - A forbidden channel opened at first order by a weak mode: A = χ₊e + χ₋e*, with χ± = (B_cos ∓ i B_sin)/2 from two quadrature runs.
  - The photons, <A†A> = |χ₊|² n + |χ₋|² (n + 1) + 2 Re(χ₊* χ₋ <a†²>).
  - The Wigner-sampler route, with the ordering correction −(|χ₊|² − |χ₋|²)/2. This is −[A, A†]/2 of the harmonic, not the mode's own normal order, and it is exact for linear response.
  - The semiclassical route, and the H2+ response from stored runs.
- **Production runs** (`docs/c5_h2plus_hhg.py`): a five-cycle two-colour run, and single half-cycle runs with the 2ω field at 1 % in each quadrature.
- **Findings.**
  - PySCF converges from above (+1.2e-5 hartree at aug-cc-pV5Z), and the partial-wave solver agrees with it within 1.0e-5.
  - The vacuum-seeded channel |χ₋|² is real: an even-harmonic photon emitted with a photon of the mode, which parity allows. The semiclassical average misses it, and for squeezed vacuum it can be negative (−0.151 against the true +0.189).
  - Aligned H2+ at 780 nm and 2e14 W/cm²: a thermal 2ω mode of relative intensity ρ opens even harmonics at 14–56 ρ of their odd neighbours (24.9 ρ at H30). Squeezed vacuum steers them by its angle, from 0.4 % to about 200 % of that; the lower end is not robust.
- **Corrected while analysing.**
  - The five-cycle two-colour spectra do not resolve the harmonics. The envelope breaks the half-cycle antisymmetry and fills the even orders, and the reference atom, from a different propagator, has no contrast either. The C5.4 response is therefore taken from single half-cycles: in a long drive the even harmonics carry the burst's linear response to the mode, and the odd ones the burst.
  - A first mapping of the quadrature responses to χ± swapped the quadratures. The thermal and squeezed-range values are symmetric under the swap; the vacuum term and the cross phase are not, and are now right.
  - The PySCF comparison is classified as an independent-code check.
- **Record `molecules_c5`** (4 added):
  - (IC) H2+ against PySCF;
  - (CF) the Wigner route is exact for linear response;
  - (CF) the vacuum-seeded channel and the failure of the semiclassical average;
  - (MI) the squeezing angle steers the even harmonics of H2+.

  Direction C5 now has 5 CF (target 4), 1 IC, 2 MP (target 2) and 1 prediction (target 1).
- **Prediction** (`docs/c5_register_predictions.py`): H30 of aligned H2+ under a thermal 2ω mode at 1e-4 of the driver: an even-to-odd ratio of 2.49e-3, with a range up to 3.21e-3 for the other single-trajectory gate.
- **Tests** (3 new).

## [2.11.4] — 2026-10-05

Pillar C, step C5.1 (part 2): propagation of linear molecules and their harmonics. The validation suite has 807 checks (3 added: 1 CF, 1 MP, 1 MI).

- **`tdse3d.molecular.molecular_tdse_run`.**
  - The anisotropic multipoles act as a per-r unitary in l, diagonalized once and applied by a numba kernel.
  - The step is Strang-split around the atomic Crank–Nicolson and the length-gauge dipole step. The half steps of consecutive steps are merged, which is exact for the dipole and the norm because both commute with V_aniso.
  - A field-free mode checks stationarity.
- **Production runs** (`docs/c5_h2plus_hhg.py`, run in separate foreground parts because background jobs do not survive a session): aligned H2+ at R = 2 and a same-Ip hydrogenic reference, at 780 nm and 2e14 W/cm² (five-cycle sin²), the molecule at 2.6e14, and both under a constant-amplitude sine over 1.25 cycles. Data in `benchmarks/data/c5_molecules/`.
- **Findings.**
  - The split propagator converges at second order in dt, reached late because the multipoles' cusps make the commutator with the kinetic energy large. The phase error is 0.013 rad over 20 a.u. at dt = 0.0125.
  - With all trajectories (five-cycle pulses), the deepest dip of the aligned H2+ spectrum moves with the intensity: H19 at 2e14, H25 at 2.6e14. Short–long interference scatters it.
  - A single short trajectory isolates the structural minimum. The field is a constant-amplitude sine, and the dipole is gated at 0.95T after the adiabatic polarization is fitted and removed (fitted polarizabilities 5.19 and 0.95 a.u.). The ratio to the reference then has a 40–130-fold minimum at 1.29–1.35 a.u. This lies inside the bracket of kR = π (1.234 a.u. with k = √(2ω), 2.34 a.u. with k = √(2(ω − Ip))), near its Ip-corrected end, as van der Zwan and Lein (arXiv:1006.1824) find for single trajectories at low harmonics. Their calculations are 2D.
- **Corrected while analysing.**
  - A first single-trajectory spectrum was dominated by artifacts. The sine's nonzero slope at t = 0 puts a kink in the polarization dipole, which makes ω⁴|D|² flat. The polarization is now removed before gating.
  - A first dip detector binned the spectrum in half orders and caught the valleys between odd harmonics. Peaks are now read at the odd harmonics only.
  - A phase test, for a π jump across the minimum, was inconclusive in the multi-trajectory spectra and is not used.
- **Record `molecules_c5`** (3 added):
  - (CF) the convergence of the split propagator;
  - (MP) the single-trajectory two-centre minimum against van der Zwan and Lein 2010;
  - (MI) the scatter of the minimum with intensity when all trajectories contribute.

  Direction C5 now has 3 CF checks (target 4) and 2 MP checks (target 2).
- **Tests** (1 new).

## [2.11.3] — 2026-10-04

Pillar C, step C5.1 (part 1): the structure of linear molecules in the single-active-electron solver. The validation suite has 804 checks (3 added: 2 CF, 1 MP).

- **`tdse3d.molecular`.**
  - `axial_multipoles`: the exact Laplace expansion of collinear point charges.
  - `legendre_matrix`: the angular elements <l m|P_lam|l' m>, by Gauss–Legendre quadrature of normalized associated Legendre functions.
  - `molecular_bound_states`: the coupled-l bound states on the Numerov grid, by shift-invert with (A − σM)x = Mb solved by sparse LU.
  - `H2PLUS_R2`: the exact H2+ energies at R = 2 bohr, derived from E0 and ΔE of arXiv:1705.03608, Table I.
- **Findings.**
  - H2+ at R = 2 bohr converges to the exact 1sσg and 2pσu energies (−1.1026342 and −0.6675344 hartree) within 3e-6 at l_max = 40, dr = 0.00625.
  - Two errors of opposite sign meet. The truncation in l is variational. The Numerov grid is not, and it overbinds at the nuclear cusps (r = R/2), which a higher l_max resolves ever more sharply.
  - Raising l_max alone at dr = 0.05 drove the energy 1e-3 below the exact value, which first looked like divergence; refined together with dr, it converges (−2.3e-5 at (30, 0.0125), +1.4e-6 at (60, 0.003125)).
- **Record `molecules_c5`:**
  - (CF) the multipole series against the direct two-centre Coulomb potential, 4e-16;
  - (CF) the angular elements, including ⟨l|P_1|l+1⟩ against the propagator's dipole coefficients;
  - (MP) both H2+ energies against the exact solution.
- **Tests** (2 new).

## [2.11.2] — 2026-10-04

Pillar C, step C3.6: electron–light entanglement under a quantum driver. The validation suite has 801 checks (4 added: 3 CF, 1 MI).

- **`strong_field.quantum_driver_entanglement`.**
  - The per-electron entropy of the light, with both shifts of Rivera-Dean et al. (PRA 106, 063705 (2022)): photon absorption −n(p)/2|α| and the electron's current iκp.
  - Its small-shift form λ(1 − ln λ), with λ = Var(δ).
  - The many-electron entropy g(N_e λ) per shot, and its average over the driver's intensity law against a coherent driver.
- **Findings.**
  - For any physical driver the current term sets the entanglement. At κ = 1e-4 the current gives λ = 1.0e-8, against 3.8e-11 from absorption at |α| = 1e6, and the absorption part scales exactly as 1/|α|². The per-electron entanglement is therefore the same in every shot of a BSV driver.
  - A quantum driver changes the number of electrons per shot. Single-mode BSV at 1.5e14 W/cm² with 1e9 atoms and a 1 µm mode gives 0.51 nats per shot against 0.19 for a coherent driver: 15 times more electrons, because ionization is convex in the intensity. This stays below the Jensen bound of 1.13, because the entropy is concave in the number of electrons.
  - With 1e11 atoms the order reverses (1.95 against 2.62 nats), but there the driver is depleted beyond the fixed-driver approximation (`backaction_c2`), so this is reported only with that caveat.
- **Record `entanglement_c36`:**
  - (CF) the small-shift form against the exact Gram entropy;
  - (CF) the 1/|α|² scaling of the absorption part;
  - (CF) consistency with the two-direction estimate;
  - (MI) more entanglement under BSV in the valid regime.
- **Tests** (2 new).

## [2.11.1] — 2026-10-04

Pillar C, step C2.3: conditioning the driver into kittens, and their washout. The validation suite has 797 checks (3 added: 2 CF, 1 MI).

- **`qed.conditioned_mixtures`.**
  - `conditioned_driver_wigner`: the conditioned driver as a mixture of the shots' kittens (`qed.conditioning.conditioned_cat`, Lewenstein et al. 2021), with weights w_k P(click|k), in a fixed or a shot-locked frame.
  - `wigner_negativity`, the negativity volume.
  - `washout_curve`, the negativity against the amplitude spread, with the p-marginal.
- **Findings.**
  - Shots displaced along the kittens' separation convolve the Wigner function with the amplitude distribution and leave the p-marginal unchanged (to 4e-16). The Wigner function therefore tends to the broad amplitude profile times that marginal, which is a probability density.
  - The negativity of a d = 1 kitten falls to 7.5 % of its value at a spread σ = |d| and to 0.4 % at 2|d|. A bright driver, with a spread of about 1e6 vacuum units, leaves none in a fixed frame.
  - Referred to each shot's own amplitude, with d growing as √u over single-mode BSV, 69 % survives (83 % for d = 2). The conditioning acts on every shot, but only a shot-locked measurement sees it.
  - The shots are treated as a classical mixture of coherent states, which is an approximation for BSV.
- **Record `backaction_c2`** (3 added):
  - (CF) the kitten limit (normalization, negativity);
  - (CF) the p-marginal invariance;
  - (MI) the washout in a fixed frame and the survival in a shot-locked one.

  Direction C2 now has 5 CF checks (target 4); its IC and MP checks are open.
- **Tests** (1 new).

## [2.11.0] — 2026-10-04

Pillar C, wave 3 begins. Steps C2.1, C2.2 and C2.4: the driver kept quantum, back-action with exact bookkeeping, and the fixed-driver diagnostic. The validation suite has 794 checks (5 added: 3 CF, 2 MI). One prediction is registered (21 in the registry).

- **`qhhg.backaction_mixture`.**
  - Per-realization photon bookkeeping of the driver: n_out = n_in − q k_h − (Ip + 2Up)/ω k_ion, with Poisson counts given the shot. The ionization energy follows the convention of `dynamics.backaction`.
  - `joint_driver_harmonic_mixture`: the depletion, and the driver conditioned on a harmonic click, in closed form for Poisson counts (P(click) = 1 − e^{−η_d Y}).
  - The conditional shift is assembled from its parts, the selection of strong shots and the photons paid, each a difference of small quantities. Subtracting two means of about 2e12 photons would lose it to rounding (a first version was 2e-4 photons off).
  - `fixed_driver_validity`.
- **`qhhg.routes.route_report(depletion_fraction=)`** judges the fixed driver that every route assumes, and recommends no route when it is invalid.
- **Findings.**
  - For a coherent driver a click lowers the driver by q(E[k|click] − Y) photons. The harmonic photons were paid for: the picture of Tsatrafyllis et al. (Nat. Commun. 8, 15170 (2017)).
  - Under BSV the click selects strong shots and raises the driver by N(E[u|click] − 1): +0.77 N for one mode and +0.17 N for four, against −1.4 photons paid. The sign of the conditional shift reverses, and the depletion signature is hidden by the driver's own statistics.
  - With 1e11 atoms in the focus, a single-mode BSV pulse of 2e12 photons at 1.5e14 W/cm² is depleted by 36 % on average, because strong shots ionize heavily at Ip + 2Up each. The fixed driver fails there; with 1e9 atoms the depletion is 0.36 %.
- **Record `backaction_c2`:**
  - (CF) the per-realization balance;
  - (CF) the fixed-driver limit;
  - (CF) the coherent driver's conditional shift in closed form;
  - (MI) the selection reversal under BSV;
  - (MI) the diagnostic's verdicts.
- **Prediction** (`docs/c2_register_predictions.py`): E[u|click] = 1.77 for single-mode BSV with 100 detected H19 photons per shot at the mean (range 1.66–2.07 for ten times fewer or more).
- **Tests** (3 new).

## [2.10.5] — 2026-10-04

Published-number (MP) checks for wave 2, each sourced from the literature and cited in the check. The validation suite has 789 checks (5 added, MP).

- **`attosecond_c7`, Lopez-Martens et al., PRL 94, 033001 (2005)**: argon, 800 nm, an estimated 1.4e14 W/cm², the plateau H17–H27, an intrinsic second-order spectral phase of 2.1e-32 s².
  - The classical short-branch attochirp over H17–H27 is 26.4 as/eV against the measured 31.9 as/eV, 17 % low. The 40 % tolerance was stated before the comparison and allows for the classical model and the estimated intensity; the attochirp scales as 1/I.
  - The classical cutoff at the paper's intensity falls at H27.2, where the paper places the onset of the cutoff region.
- **`collective_c6`, Constant et al., PRL 82, 1668 (1999)**, as restated by Major and Varju, J. Phys. B 54, 224002 (2021), Eqs. (5)–(8) and (B.3).
  - The library's `constant_yield` is Eq. (B.3), and it tends to S_max/(1 + R0²) for long media.
  - The rule of thumb (L_coh > 2π L_abs, L_med > 3 L_abs) gives at least half of S_max: the smallest yield is 0.518 of S_max for R0 ≤ 0.95, and 0.509 at the boundary. Exactly at R0 = 1 the limit is 1/2 and the yield oscillates about it, so the rule is strict.
  - A first recollection of the rule (L_coh > 5 L_abs) was wrong; the source was read before encoding.
- **`solids_c4`, the measured electron effective mass of ZnO**: 0.23–0.28 m_e (0.34 in some reports), as summarized in arXiv:1909.09185, Sec. 3.4, citing the measurements. The band model, which is not fitted to it, gives 0.219 m_e along Γ–M, 4.9 % below the lower end.
- **Not used:** a chirp rate of about 9 as/eV quoted without its conditions (arXiv:0704.3478), because a chirp rate scales as 1/I and cannot be compared without the intensity.

## [2.10.4] — 2026-10-04

Pillar C, wave 2, steps C7.1–C7.2: attosecond pulse trains per shot, and RABBITT with a quantum dressing field. Wave 2 is complete. The validation suite has 784 checks (4 added: 3 CF, 1 MI). Two predictions are registered (20 in the registry, 8 open).

- **`atto_interferometry.attosecond_trains`.**
  - Classical short-branch emission times, t_e(Ω) = g_short⁻¹((Ω − Ip)/2Up)/ω, and the attochirp, which scales exactly as 1/I.
  - Per shot: harmonic phases from the emission times, the burst over a half-cycle, and its timing, FWHM and peak.
  - `train_statistics` over the M-mode BSV law.
  - The amplitudes are a flat plateau by default. A single-atom SFA spectrum keeps the short–long interference, so one or two harmonics dominate and the burst loses its attosecond structure; it remains an option.
- **`atto_interferometry.quantum_dressing`.** The sideband of RABBITT with a quantized dressing mode: S(τ) = |M_a|² n + |M_e|² (n + 1) + 2Re[M_a M_e* <a²> e^{2iωτ}], with its visibility and phase. `dressing_moments` covers coherent, thermal, squeezed-vacuum and displaced-squeezed states.
- **Findings.**
  - An uncompensated train of plateau harmonics is a chirped burst of about a femtosecond. For argon H13–H25 at 1.5e14 W/cm² it lasts 1.4–1.5 fs against a Fourier limit of 170 as: the short branch spans emission times from about 100° to 220°.
  - Single-mode BSV jitters the burst timing by 111 as (four modes: 71 as) and its FWHM by 317 as, and 39 % of its shots do not reach H13.
  - RABBITT measures the dressing field's anomalous moment <a²>, not its intensity. The visibility is 2|α|²/(2|α|² + 1) for coherent dressing (the vacuum stimulates emission), 0 for thermal dressing of any intensity, and tanh 2r for squeezed vacuum, with the phase locked to the squeezing angle.
- **Record `attosecond_c7`:**
  - (CF) the classical cutoff of the short branch (3.17 Up, return at 252°);
  - (CF) the 1/I scaling of the attochirp;
  - (CF) the quantum-dressing closed forms;
  - (MI) BSV jitter of the attosecond bursts.

  C7's published-number checks remain open: the library holds no sourced attochirp or RABBITT phases.
- **Predictions** (`docs/c7_register_predictions.py`):
  - the timing jitter under single-mode BSV, 111 as, with a model range down to 70 as for SFA amplitudes;
  - the sideband visibility with a squeezed-vacuum dressing of one mean photon, 2√2/3 = 0.943, with a range for unequal pathways.

  The second entry's scenario carries the dressing state in its conditions; its driver field stands for the harmonics' generating field.
- **Tests** (3 new).

## [2.10.3] — 2026-10-04

Pillar C, wave 2, steps C6.2–C6.4: Schmidt modes, collective states and superradiance, many-body sources. The validation suite has 780 checks (7 added: 4 CF, 3 MI).

- **`propagation.schmidt_modes`.**
  - The field of a shot on a radial or temporal grid, E(x; I) = sqrt(S_q(Iu)) exp(−iα_q Iu), with the dipole phase.
  - The mutual coherence over the BSV law, its eigen-decomposition in the grid metric, and the Schmidt number.
- **`qhhg.collective`.**
  - `collective_harmonic_state`: N emitters under a common driver from the single emitter's mixture. Means scale by N, the driver-induced excess by N², independent atomic noise by N.
  - The state is refused when the total covariance leaves the perturbative regime (0.5 + N²D ≤ 0): depletion and back-action (C2) are then needed. The test is on the total state, because the components of a W decomposition with the local correction may lie below the vacuum individually.
  - `normally_ordered_quadrature_variance`; `dicke_cascade`, the exact symmetric Dicke ladder.
- **`sources.collective.CollectiveSource`.** An EmissionSource adapter for N emitters with pairwise correlation c: order 1 scales by N, order 2 by N[1 + (N−1)c], order 3 by N.
- **Findings.**
  - A shape-preserving response gives one Schmidt mode exactly. The dipole phase spreads H19 of argon over K = 2.83 (short trajectories) and 7.60 (long) spatial modes, and 2.08 and 4.93 temporal modes.
  - Under a common driver g2 is independent of N, and the normally ordered quadrature variance scales as N²D (plus NQ with atomic noise). Collective emission therefore cannot squeeze what the single emitter does not (the strong-field single-atom harmonics of C1 have D > 0), and it keeps and grows squeezing that the single emitter has.
  - A perturbative response c â³ to BSV squeezes the third harmonic: the higher-order squeezing of squeezed light, which the W decomposition with the local correction carries. One emitter gives −0.012 dB (c = 1e-4) and ten give −1.26 dB with atomic noise 1e-3, valid while 0.5 + N²D > 0.
  - The Dicke peak grows with exponent 1.97, at 0.79 of the mean-field N²Γ/4, after 1.0–1.06 ln N/(NΓ).
- **Record `collective_c6`** (7 added):
  - (CF) one Schmidt mode for a shape-preserving response;
  - (MI) the dipole phase spreads the emission;
  - (CF) a common driver keeps the statistics (g2, N²D, N²D + NQ);
  - (MI) collective squeezing follows the single emitter;
  - (CF) the exact properties of the Dicke cascade;
  - (MI) the superradiant N² peak;
  - (CF) the collective source's cumulant scaling.
- **Corrected while writing.** A first version claimed that the squeezing in dB is independent of N; it is not, because the vacuum does not scale. Its check had passed vacuously: a nan deviation had been dropped by Python's max. The check now tests g2, N²D and N²D + NQ, with nan-safe comparisons.
- **Tests** (3 new).

## [2.10.2] — 2026-10-04

Pillar C, wave 2, step C6.1: quantum phase matching. The validation suite has 773 checks (2 added: CF, MI). One prediction is registered (18 in the registry).

- **`propagation.quantum_phase_matching`.**
  - `focal_nodes`: the relative intensities of a thin target at focus with area weights du/u.
  - `macroscopic_shot_yields`: Y_q(I) = Σ_u w_u S_q(Iu) F_q(η(Iu)). The single-atom yield of `macroscopic_bsv.single_atom_grid` is summed over the focal profile, with the phase-matching factor at each element's local ionization (neutral and plasma dispersion, absorption).
  - `macroscopic_statistics`: the mean and g2 = <Y²>/<Y>² over the M-mode BSV law, with nodes geometric in the tail. The references: the focal-averaged single atom (F = 1) and the plasma-free case (F at η = 0).
- **Findings** (argon, 800 nm, 8 cycles, ADK, a thin 1-mm jet at focus).
  - Without plasma the macroscopic g2 equals the single atom's to 4e-16. The driver's fluctuation is common to all emitters (c = 1 in `theory.correlated_emitters`) and is not diluted by their number; only independent single-atom noise dilutes, by the coherence law.
  - Plasma phase matching lowers g2, because strong shots are phase-mismatched by their own free electrons. For H19 at 1.5e14 W/cm² under single-mode BSV: 5.03 for the single atom, 3.97 at 0.01 bar, 3.15 at 0.03 bar, and 2.92 from 0.1 bar on. H11–H27 fall by up to half at 0.1 bar.
- **Record `collective_c6`:** (CF) the plasma-free identity; (MI) the plasma filter, falling with pressure.
- **Prediction** (`docs/c6_register_predictions.py`): g2 of H19 from a 1-mm argon jet at 100 mbar, 2.92, with the plasma bracket (pulse peak against pulse end) down to 2.81. The rate model is not yet budgeted.
- **Tests** (2 new).

## [2.10.1] — 2026-10-04

Pillar C, wave 2, steps C4.6–C4.7: thin films, and the Rasputnyi data with a model-based single-shot response. The validation suite has 771 checks (3 added: 2 CF, 1 RD).

- **`solids.thin_film`.**
  - The transmitted harmonic of a film with absorption and phase mismatch in closed form: |E_q(L)|² = |S|² |exp((i dk + α/2)L) − 1|² / |i dk + α/2|² exp(−αL).
  - The backward-emitted harmonic, the coherence length and Fresnel factors. The optical constants are stated inputs.
  - Limits: the Maker fringes without absorption; saturation at 4|S|²/α² with absorption. An above-gap harmonic of a film is a surface emission whatever the thickness.
- **`expdata.rasputnyi`.** The Source Data of Fig. 3 (6 µm Mg:LN, 1600 nm, H4–H7) ship as package data (CC BY 4.0).
  - The coherent curves are the single-shot response, fitted with saturating power laws.
  - Their average over single-mode BSV uses generalized Gauss–Laguerre quadrature with α = −1/2, so power-law moments are exact (⟨u³⟩ = 15; an ordinary Gauss–Laguerre rule with the singular weight folded in was 4 % off, which the free offsets had absorbed).
  - One offset per harmonic (arbitrary units) and a factor κ on the saturation intensity of the BSV shots, shared by all harmonics.
- **Result.**
  - κ = 7.5 reproduces the BSV curves of H4–H6 to 0.085, 0.167 and 0.144 decades, 3.9, 2.5 and 1.9 times better than without κ. Each harmonic alone prefers 8.7, 11.6 and 4.8; the duration ratio (70 fs / 25 fs) would give 2.8.
  - H7 is not reproduced at any κ. Its coherent response is an unsaturated power law of order 2.0, which BSV averaging keeps, while its BSV curve is steeper.
  - The BSV axis reaches 13.6 TW/cm², above the 3 TW/cm² damage threshold. Divided by κ it would end near 1.8, which favours a calibration mismatch between the two intensity axes over a physical saturation shift alone.
- **Record `solids_c4`** (3 added):
  - (CF) the Maker fringes;
  - (CF) the absorption limit;
  - (RD, a summary over the curves) the BSV curves from the coherent single-shot response. A first version also required a twofold improvement for each harmonic; H6 improves 1.9-fold, so that requirement was dropped and the factors are stated in the detail.
- **Tests** (2 new).

## [2.10.0] — 2026-10-04

Pillar C, wave 2, step C4.5: topology with a periodic bulk and explicit edges. The validation suite has 768 checks (5 added: 4 CF, 1 MI).

- **`solids.topological_models`.**
  - Haldane's model on the honeycomb lattice, in the orbital-phase convention, reproducing Haldane's Bloch Hamiltonian term by term.
  - Kane–Mele without Rashba coupling: two Haldane copies with t2 e^{iφ} = ±iλ_SO. `spin_chern_number`.
  - `ribbon`: any 2D model, periodic along one lattice vector and finite across, with row indices in `meta` for the projectors.
  - `edge_crossings`: crossings of an in-gap energy by edge states. At mid-gap the modes of the two edges hybridize through the finite width (a gap of 0.006 t1 for 40 rows), so the count is made away from it.
- **`solids.sbe_velocity_gauge`.**
  - `current_vector`: every Cartesian current component, for models without Wannier position elements.
  - `projectors`: currents of regions with the symmetrized projector, which add up to the total for a partition.
  - **Performance:** the three-operand einsums of the propagation and the band transforms were O(b^4) per k point; they are now batched matrix products. A 48-orbital ribbon runs 20× faster, with unchanged results (the Pillar B solids tests pass).
- **`solids.SolidResponse`.** Two-dimensional models run on the full k grid in the velocity gauge, with the Hall observable `perpendicular_intensities`; quantum drivers reach them through the ensemble layer.
- **Findings.**
  - The SBE reproduces the TKNN Hall response C A_cell / 2π to 0.09 % (36 × 36 k points, a weak field at ω = 0.02 against a gap of 0.44).
  - The time step must resolve the bandwidth: 2.3 % off at bandwidth × dt = 1.9, and a 24 × 24 grid is 10 % off once the step is converged. Its apparent agreement at a coarse step was a cancellation of the two errors.
  - On 24-row Haldane ribbons the edges (4 rows on each side) carry 0.31–1.16 of the H1–H9 intensity in the topological phase and 0.01–0.05 in the trivial one.
- **Record `solids_c4`** (5 added):
  - (CF) the Haldane Chern phase diagram, exact;
  - (CF) the Kane–Mele spin Chern number, exact;
  - (CF) bulk–boundary correspondence: one mode per edge for Haldane, none in the trivial phase, two for Kane–Mele;
  - (CF) the Hall response is TKNN;
  - (MI) the edges carry the topological harmonic response.

  The ribbon data ship as package data (`benchmarks/data/c4_topology`).
- **Tests** (4 new; the TKNN test is in the `convergence` tier).

## [2.9.9] — 2026-10-04

Pillar C, wave 2, steps C4.3–C4.4: single-shot saturation of a crystal with validity, and the solid clamp. The validation suite has 763 checks (3 added: MI).

- **`solids.saturation`.**
  - `effective_mass`: from the band model's curvature (ZnO: 0.219 m_e; measured 0.24–0.28).
  - `critical_fraction`: the excited fraction at the critical plasma density n_c = 1.115e21 (m*/m_e)/λ² cm⁻³, with the density of valence states from the material's cell data. ZnO: 47.62 Å³ (a = 3.250 Å, c = 5.207 Å), two electrons per cell; 5.5e-4 at 3.25 µm.
  - `kp_transverse_lines` (the zone average of a k·p material), `population_estimate` (zone-averaged, without dephasing).
  - `single_shot_validity`: valid below 0.1 n_c, marginal up to n_c, breakdown beyond it or beyond a stated damage threshold.
  - `solid_harmonic_end`: the highest order within 2.5 decades of the largest intensity above the gap.
  - `single_shot_scan`.
- **`solids.clamp`:** `breakdown_field`, by bisection; `bsv_ensemble`, over the Gamma law with nodes geometric in the tail, returning the ensemble spectra, ends and per-order shares from beyond-breakdown shots.
- **Findings** (ZnO along Γ–M, 3.25 µm, 8-cycle sin² pulses).
  - The excitation that decides breakdown must be the zone average without phenomenological dephasing. The k_perp = 0 cut overstates it about tenfold, and a 1-fs T2 a further 6–1e4-fold, by turning virtual into real population.
  - Breakdown, at a local field of 0.291 V/Å, precedes the band ceiling: the interband end grows from H18.6 at 0.1 V/Å and reaches the maximum-gap order H31 only beyond breakdown. The intraband spectrum has no end within H61.
  - Under single-mode BSV at 0.2 of the breakdown intensity, the 2.9 % of shots beyond breakdown carry 76–87 % of the above-gap interband yield. At 0.05 it is 1–9 %; four modes at 0.2 give 7–25 %.
  - The solid's extension is bounded by the band structure, not by depletion, and in the valid regime it comes from shots outside the model.
- **Record `solids_c4`** (3 added, MI): zone averaging and dephasing set the carrier density; breakdown precedes the band ceiling; beyond-breakdown shots carry the BSV extension. The scan and ensembles ship as package data (`benchmarks/data/c4_saturation`).
- **Cluster round 8:** task R8-4, the solid clamp with zone-averaged spectra and the breakdown definition range. The C4 predictions are registered after it.
- **Tests** (2 new).

## [2.9.8] — 2026-10-04

Pillar C, wave 2, steps C4.1–C4.2: band models with dipoles, the band-basis SBE and crystals as response models. The validation suite has 760 checks (4 added: 2 CF, 1 IC, 1 MP).

- **`solids.band_models.BandModel`.**
  - One line in k-space along the field: band energies, velocities and Hermitian dipoles, tabulated over one period and interpolated periodically; the velocity matrix δ_nm v_n + i(ε_n − ε_m)D_nm.
  - `from_kp_two_band`: the cosine-series bands with the k·p dipole (ZnO, Table I).
  - `from_tight_binding`: diagonalization along the line, a parallel-transport gauge with each band's Zak phase spread evenly over the zone, D_nm = i⟨u_n|∂_k u_m⟩ by central differences. The orbital-phase convention makes these dipoles include the intracell positions. Models with Wannier position elements are refused.
- **`solids.sbe_bands.sbe_band_basis`.**
  - Moving frame, any number of bands, RK4, T2 dephasing and optional T1 relaxation.
  - Returns the intraband current Σρ_nn v_n, the interband current in velocity form, the polarization P and dP/dt (the convention of `solve_bloch`), the exact total and the conduction population.
  - An optional analytic vector potential.
- **`solids.response.SolidResponse`.** Crystals as `ResponseModel`s of the theory core, so that the Gaussian and phase-space routes and the BSV ensemble estimators apply to them.
  - Harmonic amplitudes from the physical polarization, the definition used for atoms.
  - Intraband and interband intensities, the spectrum, and the excited fraction as `ionization`.
  - Tight-binding materials go through the band basis; models with Wannier positions through the velocity gauge (total current only).
- **`solids.materials`.** A registry: ZnO along Γ–M, Γ–K and Γ–A from Rivera-Dean et al., PRB 109, 035203 (2024), Table I, with T2 = 1 fs and no damage threshold stated; the Rice–Mele chain as a model system. `Material` gains an optional `band_model`.
- **Findings.**
  - With the reference's vector potential the band-basis SBE reproduces `theory.bloch_quantum_optics.solve_bloch` to 1e-7. With A integrated from zero the intraband current differs by 3 %: the reference subtracts the residual area of its truncated Gaussian, so a pulse's residual area matters at that level.
  - The literature split, intraband plus dP/dt, misses the exact total current by 10 % of its peak (the k-dependence of the dipole and the dephasing term). The velocity form is exact.
  - The interband share above the gap depends strongly on the pulse: 55–514 for the reference's 9-cycle Gaussian at 0.5 V/Å, 0.1–3.6 for sin² pulses of 8–16 cycles at the same field, and the intraband current dominates every order at 0.3 V/Å.
- **Record `solids_c4`:**
  - (CF) the reference two-band solver, 2.5e-7;
  - (IC) the band basis against the Wannier velocity gauge (Rice–Mele, a separate solver in another gauge and basis), 7.3e-5 of the peak current;
  - (CF) the perturbative limit: H1 0.990, H3 2.992;
  - (MP) interband dominance above the gap with the published ZnO parameters and the reference pulse (55–514 above, below 0.23 under the gap, H9 the transition).
- **The status file's evidence table** is filled in from the records.
- **Tests** (3 new).

## [2.9.7] — 2026-10-04

The validation suite is unchanged (756 checks).

- **`benchmarks.repository_counts`** also returns the registered predictions of the project registry: `nPredictions`,
  `nPredictionsScored`, `nPredictionsOpen` and `nPredictionsInconsistent` (by the latest score).
- **Corrections found while writing.**
  - The flagship's depleted range of g2 is 2.3–9.0 (not 2.3–5.9), the undepleted 17–45, and the 1D TDSE 4.8–6.5, from the stored data.
  - The level of c_e (the mean at x = 0.35 and 0.5, as for c) is 3.6–5.9 for one mode and 1.6–1.9 for four. A mean over four mean intensities (6.70, 2.24) had been reported in the 2.9.3 session text. The registered predictions use the right definition and are unaffected.

## [2.9.6] — 2026-10-04

Pillar C, step C7.4: electro-optic sampling of field fluctuations through a balanced detector. This completes wave 1 (C3.4's part-2 items are deferred by request). The validation suite has 756 checks (4 added: 2 CF, 2 MI).

- **`atto_interferometry.eos_detection`.**
  - `BalancedDetector`: efficiency, electronic noise, common-mode rejection times laser RIN, and the shot-noise calibration error.
  - `detected_variance`: per gate pulse, in units of the detected shot noise, V = 1 + ρηR(τ) + v_el + (εRIN)²ηN. ρ is the stated vacuum-to-shot-noise ratio; the field part scales as (ηN)², the shot noise as ηN.
  - `sample_eos_run`: one campaign, with the shot-noise calibration, a dark run, a vacuum reference and the squeezed run; per-delay variances drawn as chi-square.
  - `certify_eos` and `eos_certification_budget`: the uq budget includes the calibration systematic.
  - `eos_sensing_budget_detected`.
- **The certification fits the 2Ω_c modulation.** The fitted minimum, c0 − |(c2, s2)| with the Rayleigh bias removed, has a delta-method error plus the reference and dark-run terms common to all delays. The minimum of the per-delay estimates must not be used: over 64 delays it certified a vacuum field in half of the campaigns (a look-elsewhere bias).
- **Findings.**
  - Classical noise never fakes a dip. It adds the same variance at every delay and to the reference.
  - An over-estimated shot-noise level deepens a real dip, (ρR − δ)/(ρ − δ): 0.202 measured against 0.200 predicted for δ = 0.4 % at ρ = 2 %. It is a model term of the budget.
  - With the vacuum excess at 2 % of the shot noise, a squeezed gate improves a sensing budget by only 1.3 %, against 2.78 without shot noise.
  - R̂ is a ratio, so the delta method needs the vacuum excess to 10 %. At 28 % (1e5 pulses) the spread is 3.8 times the prediction, and the run is flagged reference-limited and not certified.
- **Record `detector_metrology`** (4 added):
  - (CF) the ideal detector reproduces `eos_sampling_variance` exactly and, as the field noise dominates, `eos_sensing_budget`;
  - (CF) the budget against 800 Monte Carlo campaigns: the spread is within 5 % and the mean unbiased;
  - (MI) classical detector noise does not certify a vacuum field: 5.7 % of campaigns at a nominal 5 %, slightly above because the debiased amplitude's null distribution is not Gaussian;
  - (MI) shot noise dilutes the squeezing advantage.
- **Tests** (4 new).

## [2.9.5] — 2026-10-04

Pillar C, steps C3.5 and C7.3: the streaking certification through an electron spectrometer; step C3.4 part 2 (experimental). The validation suite has 752 checks (3 added: 2 CF, 1 MI).

- **`povm.electron_spectrometer.ElectronSpectrometer`.**
  - The analyser: efficiency, absolute momentum resolution and relative energy resolution (dE/E is (dE/E)/2 in momentum), the acceptance window, and Poisson background uniform in the window.
  - `detect` passes one delay's electrons through it. An ideal analyser draws no random numbers.
  - `moments` gives the closed-form detected mean, variance and fourth moment; `moments_given_background` the same for exactly k background counts; `response_matrix` the POVM on a momentum grid.
- **The R3 certification with a detector.**
  - `expdata.sample_streaking_counts(spectrometer=)`. Empirical traces store each delay's fourth central moment (`mu4_p`). A non-ideal analyser flags the trace for fourth-moment errors of the variances, which the reweighted fit uses through the per-delay kurtosis.
  - `expdata.calibration.certification_budget`: the expected Delta_min and its error as a uq budget (sampling of the squeezed and calibration runs with an ideal analyser, and the analyser's added noise), the expected z, and the electrons per delay needed.
- **Finding: background counts are rare and large.** One count about 1 a.u. from the streaked peak lifts a delay's variance by tens of per cent.
  - The kurtosis-weighted analysis effectively drops contaminated delays, so the budget averages the information over the Poisson number of counts. With the expected fourth moment instead, the error would be overstated about eightfold at 0.5 counts per delay.
  - Beyond about one count per delay most delays are contaminated and the analysis understates its error (3.5-fold at 3 counts). `certify_against_calibration` and the budget then flag the run as background-limited, and it is not certified.
- **Record `detector_metrology`:**
  - (CF) an ideal analyser reproduces the certification bit for bit;
  - (CF) the budget against 120 Monte Carlo runs at 0.5 counts per delay: the spread is within 5 % of the prediction, and the analysis's reported error within 4 % of the spread;
  - (MI) background-limited runs are refused.
- **C3.4 part 2 (experimental, untested): `strong_field.tip_statistics`.**
  - Electron statistics of a tip from the YGR yield: the tabulated Fermi-sea current, pulse yields by envelope integration, the effective order, all operating fields of a stated order (`operating_fields`), and BSV statistics.
  - Finding: for tungsten at 1560 nm (threshold order 6) the effective order oscillates with channel closings and equals 4 at 15 local fields (1.1–14.2 V/nm). At 0.27 electrons per pulse the Fano factor spans 4.5–346, while P(N ≥ 30) stays between 2.6e-5 and 3e-3.
  - Deferred: bandwidth smoothing, its checks and the Fano predictions.
- **Tests:** 4 new (detector streaking); the 18 streaking-confounder tests are unchanged.

## [2.9.4] — 2026-10-04

Pillar C, step C3.4 (part 1): photoemission from a metal surface. The validation suite has 749 checks (3 added: 2 CF, 1 MP).

- **`strong_field.metal_emission`**, after Yalunin, Gulde & Ropers, Phys. Rev. B 84, 195426 (2011) (YGR).
  - Free electrons with Fermi energy E_F and work function W, and a local field normal to the surface (length gauge; no image potential, as in YGR).
  - `channel_probabilities`: the n-photon probabilities of the modified SFA with surface reflection (Eqs. 10, 13–15, 22–24). The integrals use the trapezoid rule over a period, which is spectrally accurate for these smooth periodic integrands.
  - The prefactor of Eq. 22 was checked against YGR's own saddle-point Eq. 38: the saddle-point I_n with the sum over n turned into an integral (Eq. 39) gives it exactly.
  - `transmission_probability`, `emission_current` (the Fermi-sea current, Eqs. 30–31; zero or finite temperature), `tunneling_limit_probability` (Eq. 42), `static_wkb_probability` (Eq. 43), `keldysh_gamma`.
- **Record `tip_emission`**, for W = 5.5 eV, E_F = 4.5 eV and 800 nm (YGR's parameters):
  - (CF) the multiphoton limit: the intensity exponent is 3.999, 3.997 and 3.991 at 0.5–2 V/nm, the threshold order N = 4;
  - (CF) the strong-field limit: 1.11–1.21 of Eq. 42 at γ = 0.47–0.21. Eq. 42 rests on a saddle point and on Eq. 40's Im S, exact to F⁻³; the plain cycle average of Eq. 43 is twice Eq. 42;
  - (MP) YGR's finding that surface reflection raises the effective nonlinearity: 4.02 at 0.5 V/nm and 4.51 at 4 V/nm, while without reflection it stays 4.
- **Tests** (3 new).

## [2.9.3] — 2026-10-04

Pillar C, step C3.3: the electron clamp. The validation suite has 746 checks (4 added: 2 CF, 2 MI). Two predictions are registered.

- **`strong_field.electron_clamp`, the orbit model with depletion weights.**
  - Per half-cycle: the backscattering cutoff orbit of the pulse shape. Its energy (A(t0) − 2A(t1))²/2 is maximized over the half-cycle's births and returns; the orbit is computed once and scaled with E0².
  - Weight Γ(t_b)P(t_b). An electron needs the ground state at birth alone, so there is no factor at the return.
  - The cutoff-law shift 0.538 Ip, and an Airy tail from the curvature of E_b(t0).
  - BSV ensembles by quadrature of the Gamma law in the probability, geometric in the tail down to 1e-9.
  - The end: `end_half`, a scale-free end. Scanning up in energy, it takes the plateau entry, then the first drop of 2.5 decades against the spectrum at half the energy. The end at a fixed reference energy is its definition range.
  - c_e by inversion through depleted single shots: `electron_clamp_factor`.
- **The SFA at the same definitions:** `sfa_rescattered_envelope` and `sfa_clamp_factor`.
- **Result: a partial clamp.** Depletion lowers c_e 2–4-fold, but c_e grows with <I>/I_sat. For single-mode hydrogen with ADK rates, c_e is 4.53 and 7.18 at x = 0.35 and 0.5 (fixed-reference end: 2.95 and 4.18; undepleted: 12.1 and 22.8). The harmonic c of R1 (1.2–1.7) is lower under either measure. Electrons born while the population drains on the rising edge are all emitted, at the cutoffs of that intensity.
- **What did not work:**
  - The break point moves with depleted strong shots.
  - A fixed reference energy falls in the SFA's soft-rescattering hump above about 0.5 I_sat.
  - A top-down scale-free scan reaches the numerical floor.
  - A single-angle SFA ensemble has no measurable backscattering end, because the direct and soft-rescattered electrons of strong shots overlap it. That ensemble goes to cluster round 8 (R8-3) with angle-resolved backscattering.
- **Record `photoelectrons`** (4 added):
  - (CF) the coherent limit, c_e = x;
  - (CF) quadrature convergence, 400 against 1600 nodes;
  - (MI) the orbit model against stored SFA single shots: the growth of the depleted end from 0.35 to 2.8 I_sat is 5.05 against 5.34; the 14–26 % offset cancels in c_e;
  - (MI) the partial clamp.

  The stored SFA single shots ship as package data (`benchmarks/data/c3_electron_clamp`).
- **Predictions** (`docs/c3_register_predictions.py`): the c_e level for hydrogen (exact rates + PPT), 5.47, and argon (p-shell PPT), 5.89, at 800 nm with single-mode BSV. Each has the fixed-reference end as a definition range (down to 3.32 and 3.75) and a 6 % model contribution.
- **Cluster round 8:** task R8-3.
- **Tests** (3 new; the registry test covers the C3 entries).

## [2.9.2] — 2026-10-04

Pillar C, step C3.3 (groundwork): depletion and a local-frequency integrator for the SFA photoelectron amplitudes. The validation suite is unchanged (742 checks, values refreshed).

- **`semiclassical.sfa_photoelectron_amplitudes(rate_model=)`.** Depletion of the ground state: the ionization at the birth time (t for direct, t' for rescattered electrons) is weighted by the survival amplitude a = exp(−1/2 ∫Γ) of `ground_state_survival`, which is returned as `survival_amplitude`.
- **Local-frequency Filon rules in both time integrals.**
  - On each step the phase is linearized with its instantaneous rate: (p + A)²/2 + Ip for the final state, which includes the oscillating p·A term, and (k_s + A(t'))²/2 + Ip for the excursion. The excursion rate is the derivative in t' at the saddle and does not depend on the final momentum.
  - The error is set by the phase curvature times dt², not by the rate times dt: the plateau at 1e14 W/cm² converges at 150 points per cycle, half the earlier grid.
  - A guard refuses grids too coarse for the requested energies and fields and states the points needed.
- **Findings.**
  - The fixed-frequency rule had aliased strong shots: a depleted end at 8e14 W/cm² of 5.4 a.u. was an artefact; converged spectra put it near 12 a.u.
  - A depleted strong shot has no sharp plateau end. Births across the depleting rising edge superpose, and the spectrum beyond 7 Up(I_sat) oscillates with a period of about 2 Up(I_sat).
  - No level-based end measure was robust: the break point moves by 7 %, and thresholds relative to the rescattered density fail on its low-energy hump from soft rescattering.
  - The electron clamp (C3.3) will therefore be defined through an orbit model with depletion weights and validated against the SFA on single shots.
- **The C3.1 checks are unchanged** with the new integrator: comb phase 0.0123 ω, cutoff law within 3.9 %, ensemble z = −1.13, +0.27, +0.54.
- **Tests** (1 new): depletion; convergence at 150 points per cycle; the step guard.

## [2.9.1] — 2026-10-04

Pillar C, step C3.2: tSURFF in the length gauge. The validation suite has 742 checks (2 added, CF).

- **`tdse3d.tsurff_spectrum` follows the record's gauge.** With the length-gauge Volkov waves, chi_k = (2π)^(-3/2) exp(i q(t)·r) exp(−i ∫ |q|²/2), where q(t) = k + A(t) ẑ is the kinetic momentum.
  - E·r commutes with the step at the surface, so the flux has no A term. Only the state's own partial waves enter, through j_l(|q| R), j_l'(|q| R) and Y_lm(θ_q(t)).
  - These are tabulated in |q| and cos θ_q (spacing π/(40 R)), and the record is strided to at most 0.2 rad of phase per step.
  - Converting the record to the velocity gauge instead would need partial waves up to about A R beyond the state's.
  - `angles=` evaluates the amplitudes at given angles, in either gauge.
- **The solvers record surfaces in the length gauge.** `TDSE3D.run(surface=)` now records in both gauges (the length gauge continues field-free after the pulse). `TDSE3DFEDVR.run(surface=, post_time=)` records with the Lagrange weights of the element that contains R (`surface_weights`; an element boundary is refused, where the derivative jumps).
- **`media.TDSEAtom3D`.** `response(surface=, post_time=)` returns the surface records per m, and `photoelectrons(resp, energies, angles)` gives dP/dE dΩ (a closed p shell adds 2 × m = 0 + 4 × m = ±1). `qo_core.PhotoelectronResponse` uses it for 3D media (`surface_radius`, `post_time`).
- **Findings.**
  - On a uniform grid with dr = 0.1 the argon 3p level is at −0.696 (dr = 0.05: −0.601; 0.025: −0.583); FE-DVR gives −0.5797.
  - The length gauge needs more partial waves than the velocity gauge in multiphoton ionization: at l_max = 6 the two gauges differ by 2.4 %, at 8 by 0.24 %.
  - A shorter pulse pulls argon's one-photon peak because its cross section is steep above threshold.
- **Record `photoelectrons`** (2 added):
  - gauge invariance of tSURFF in multiphoton ATI of hydrogen (ω 0.2, E0 0.02): 0.24 % at l_max 8;
  - argon on FE-DVR in the length gauge: Ip within 0.1 %, the one-photon peak at 0.2200 against 0.2203, yield balance 0.9977.
- **Cluster round 8:** task R8-2, strong-field argon photoelectrons in 3D, which gives C3's IC checks and tests the velocity-gauge artefact on photoelectrons.
- **Tests:** 3 new; the B1.6 test no longer expects a length-gauge surface to raise.

## [2.9.0] — 2026-10-04

Pillar C, step C3.1: photoelectron observables. Direction C3 begins. The validation suite has 740 checks (3 added, CF).

- **`semiclassical.sfa_photoelectrons`.**
  - `sfa_photoelectron_amplitudes`: direct and rescattered amplitudes of the strong-field approximation on an (energy, angle) grid, for linear polarization in the length gauge with a hydrogen-like s state. Rescattering is first-order Born in a Yukawa core, with the intermediate momentum at its saddle; the excursion action is written in closed form from running integrals of A and A².
  - **Filon quadrature.** The fast final-state phase (p²/2 + Ip) t is integrated by Filon weights; a node sum aliases at high energies. The slow phase p·∫A still needs at least 200 points per cycle near 10 Up.
  - `classical_cutoffs`: the simple-man direct and backscattered ends of the given pulse.
  - `ati_comb_phase`: the phase of the ATI comb relative to n ω − offset. It is linear in the offset by construction, so a ponderomotive test compares intensities.
  - `plateau_end`: the break point of a two-segment fit to the comb-averaged log spectrum.
- **`qo_core.PhotoelectronResponse`.** The observables `photoelectron_amplitudes`, `photoelectron_spectrum` (dP/dE dΩ) and `photoelectron_yield`, from the SFA or from a 1D TDSE medium along the polarization axis.
- **`strong_field.photoelectron_ensemble`.**
  - The intensity level uses the B5 unbiased estimators on the exact Gamma intensity law.
  - The amplitude level uses the driver's own fields, so the field's sign, which decides forward and backward emission, is kept.
  - It returns the spectrum, yield, intervals and bootstrap standard deviation, and the coherent reference.
- **Record `photoelectrons`** (3 CF):
  - the ATI comb sits at n ω − Ip − Up in flat-top pulses: 0.012 ω at 5e13 and 8e13 W/cm², whose Up differ by 1.15 ω;
  - the rescattering plateau ends at the quantum-orbit cutoff law 10.007 Up + 0.538 Ip (Busuladžić, Gazibegović-Busuladžić & Milošević, Laser Phys. 16, 289 (2006)), within 3.9 % at 1e14, 1.5e14 and 2e14 W/cm²;
  - the stratified, plain and importance estimators reproduce the exact BSV ensemble yield (z = −1.12, +0.27, +0.54).

  The direct 2 Up end is not a sharp feature of the quantum spectrum and is not checked.
- **Tests** (4 new).

## [2.8.9] — 2026-10-04

Pillar C, step C1.5 completed: predictions and the flagship. Direction C1 is complete. The validation suite is unchanged (737 checks); registered predictions are scored when the experiments report.

- **Three predictions registered** in the project registry with `ask` (`docs/c1_register_predictions.py`, idempotent): the g2 of H5 of BSV-driven argon against the BSV mode number.
  - Setup: SFA with p-shell PPT rates and ground-state depletion; 800 nm, 8 cycles; 0.5 I_sat; 1e12 photons.
  - M = 1: 4.97 (−0.74/+1.1); M = 2: 5.08 (−0.89/+0.84); M = 4: 6.93 (−1.6/+1.2).
  - The scope plan's squeezing prediction moves to C6, because a single atom's harmonics are not squeezed (below).
- **The C1 flagship** (`docs/c1_flagship.py`, `docs/c1_flagship_summary.py`, `docs/data/c1_flagship`): photon statistics and squeezing coefficients of BSV-driven argon harmonics.
  - Strong-field model, H3–H25: without depletion g2 = 17–44; with depletion 2.3–5.9, falling with the mean intensity (H11 4.85, 3.73, 2.96 at 0.35, 0.5, 0.7 I_sat).
  - 1D TDSE at 0.5 of its own I_sat: 5.0–6.4.
  - Depletion clamps the bunching the harmonics inherit, as it clamps the cutoff.
  - The squeezing coefficient lambda_min(K) (quadrature covariance 1/2 I + g² K) is positive in every order and configuration: excess noise, no squeezing.
- **Argon saturation intensities** (90 % ground-state depletion, 800 nm, 8 cycles): 3.145e14 W/cm² with p-shell PPT rates (ADK: 4.90e14); 3.779e14 for the 1D soft-core atom, a = 1.189276, which gives Ip = 0.579155.
- **Cluster round 8:** task R8-1, the 3D part of the flagship and two IC checks of C1 (about 40 core-h, after R7-10 and R7-11).
- **Tests:** the registry test covers the three unscored C1 entries.

## [2.8.8] — 2026-10-04

Pillar C, step C1.5 (questions and evidence): the C1 questions. The validation suite has 737 checks (5 added: 1 IC, 2 CF, 2 MP).

- **`ultrafastq.questions.c1`**, four questions on the harmonic state of a scenario. The single-emitter atom (SFA or 1D TDSE) is driven by the driver's phase-space state with the condition `photons_per_pulse`; the electron–harmonic `coupling` is an input.
  - `harmonic_statistics`: g2 of an order, with the Mandel Q, cross g2, Cauchy–Schwarz ratio and g2 with the driver.
  - `harmonic_squeezing`: the squeezing as a homodyne records it, with the efficiency, mode overlap and excess noise taken from the scenario's detector.
  - `harmonic_entanglement`: the covariance PPT with the Gaussian-reference log-negativity.
  - `conditioned_harmonic_state`: conditioning on a click, vacuum or homodyne outcome of another order.
- **Routes:** `harmonic-state-P` (coherent and thermal drivers: exact at first order in the coupling) and `harmonic-state-W` (squeezed drivers: Wigner samples with the local normal-ordering correction).
- **Budgets:** a bootstrap over components, and the change when the Jacobian step is doubled. Click conditioning adds the signed-mixture cancellation (relative precision 1e-15/P_click) and a herald-probability diagnostic.
- **Validity.** The total state must be physical (V + iΩ/2 ≥ 0) and the photon numbers positive; a failed linearization gives an invalid answer instead of raising. Locally corrected components need not be physical one by one, so they are no longer the criterion.
- **`HarmonicState.entanglement`** (mixture) takes the PPT symplectic eigenvalue from the eigenvalues of iΩ times the partially transposed covariance. The square root of a near-zero discriminant in the closed form amplified round-off to 5e-9 nats for product states.
- **Scenario detectors:** `homodyne` gains `mode_overlap` and `excess_noise`, and `pnr` gains `crosstalk` and `saturation`; the builders pass them to `povm`.
- **`theory.harmonic_mixture(n_per_dim)`.** The number of Gauss–Hermite points per coordinate is now an argument (default 8, unchanged), passed through `HarmonicState.from_response`. Eight points integrate polynomials only up to degree 15: the fourth-harmonic g2 (degree 16) needs 12.
- **Record `harmonic_state`** (5 added):
  - (IC) the exact conditional-displacement solution of the quantized driver (`qhhg.fock_sfa`) equals the harmonic state on Wigner samples without the normal-ordering correction: the same ordering, independent implementations, 1.8e-7 for H3 and H5 at n = 25–400;
  - (CF) its excess over the normally ordered state is the driver's vacuum noise: n Q → (g|a0|)² (Re d1/a0)², 1.2 % at n = 400;
  - (CF) the local correction's remainder falls as 1/n², with log slopes 2.03 and 2.00;
  - (MP) Spasibko et al.'s ideal-BSV fourth-harmonic bunching, 184 (183.86); the measured 110 ± 20 needs the fundamental's unreported g8;
  - (MP) their BSV-to-thermal enhancement ratios 1.5, 2.5, 4.4.
- **Tests** (3 new).

## [2.8.7] — 2026-10-04

Pillar C, steps C1.3 (detection) and C1.4 (conditioning) of the harmonic state. The validation suite has 732 checks (8 added, CF).

- **`povm.from_homodyne`** gains `mode_overlap` and `excess_noise`. The local oscillator selects the signal's part in its mode, and the mismatched part adds vacuum, so the pre-channel is loss with the effective efficiency η ξ². The excess noise is an added variance in vacuum units. The defaults are unchanged.
- **`povm.from_pnr`** gains `crosstalk` and `saturation`, applied in the physical order: efficiency, then crosstalk (each detected photon adds a false count with probability p), then saturation, then the resolution matrix. Counts beyond `n_max` raise unless saturated. New `povm.crosstalk_channel` and `povm.saturate`.
- **`HarmonicState` detection:**
  - `apply_loss` (a Gaussian channel per component, or Kraus operators);
  - `parity` (exp(−mᵀV⁻¹m/2)/(2√det V) per component);
  - `vacuum_probability`;
  - `photon_distribution` (via `qhhg.gaussian_to_fock`: D(α)S(ξ)ρ_th on an enlarged basis, with the truncated weight reported);
  - `quadrature_distribution`;
  - `detect(povm, mode)`: counting POVMs on the photon distribution, whose cutoff is taken from the state; homodyne per component through the POVM's own pre-channels, or in Fock with the same loss and the excess noise as a convolution.
- **`HarmonicState` conditioning:**
  - `condition_on_quadrature`;
  - `condition_on_vacuum` and `condition_on_click`, with the herald's efficiency; a click gives a signed mixture;
  - `project_out_vacuum`: the projector 1 − |0⟩⟨0| on the same mode, which gives the HHG cat;
  - `to_fock` for single-mode mixtures;
  - `fidelity`.

  In the linearized model the driver mode is undepleted, so conditioning it on a harmonic reweights a classical mixture; the quantum cat needs the back-action (C2).
- **Record `harmonic_state`** (8 added):
  - loss on Gaussian states: squeezing 10 log10(η e^{−2r} + 1 − η), ⟨n⟩ η sinh²r, g2 unchanged; Gaussian and Fock;
  - mismatch as loss plus vacuum: homodyne variance η ξ² V + (1 − η ξ²)/2 + ε/2;
  - the parity of Gaussian states: 1, 1/(2n + 1), e^{−2|α|²};
  - crosstalk moments: E K = (1 + p) E N, Var K = (1 + p)² Var N + p(1 − p) E N;
  - click heralding of a two-mode squeezed vacuum, against `nongaussian.heralding` and its closed form (cosh² r, tanh² r, W(0));
  - homodyne conditioning: variance 1/(2 cosh 2r);
  - the HHG cat: fidelity 1 to `qhhg.hhg_cat`, ⟨n⟩ |δ|²/(1 − e^{−|δ|²}), the |1⟩ limit;
  - the negativity of a lossy single photon: none for η ≤ 1/2, the closed-form volume above.
- **Tests** (2 new).

## [2.8.6] — 2026-10-04

Pillar C, step C1.2: the linearized paths as views of the harmonic state. The validation suite has 724 checks (1 added, CF).

- **`HarmonicState.from_linearized(deriv, C)`.** The linearized amplitudes α_q = ᾱ_q + Σ d1[i,q] δ_i with Gaussian driver fluctuations δ have a Gaussian P function: mean ᾱ, N = conj(L) C Lᵀ and M = L C Lᵀ. The driver's relative amplitude 1 + δ₀ is the first mode, for the harmonic–driver correlations.
- **`qhhg.harmonic_correlations`** is now an exact view of it (`method="exact"`, the default).
  - The Monte Carlo estimate is kept as `method="sampled"`, unchanged. The `liu2026` check, which tests the sampling path, is pinned to it and its value is unchanged.
  - `fluctuation_hhg`'s Gaussian-expansion route is therefore deterministic.
- **`ultrafastq.qhhg`** exports `HarmonicState` and the Fock states of standard light.
- **Not merged.** The `wigner+moyal` route converts the classical average to normal order with the full first Moyal term, which contains the curvature term Re(G* ∂_α∂_α* G) that a local linearization drops. It stays an independent route.
- **Record `harmonic_state`:** `linearized_view_reproduces_the_isserlis_closed_form` (CF; 1.3e-10 relative on H3–H11).
- **Tests** (1 new): the exact view against the closed form (1e-8); the sampled path within its noise (g2 − 1 to 3 %); the expansion route; the Pillar A mixture's observables equal the state's.

## [2.8.5] — 2026-10-04

Pillar C, step C1.1: the quantum state of the harmonics. The validation suite has 723 checks (7 added: 6 CF, 1 AR).

- **`qhhg.harmonic_state.HarmonicState`** in two representations:
  - `"mixture"`: the Gaussian mixture of the local linearization (`theory.harmonic_state`);
  - `"fock"`: a density matrix for few modes.
- **Moments.** Normally ordered moments are exact in both. In a mixture, Wick's theorem is applied per Gaussian component from its quadrature covariance, and the moments are averaged linearly.
- **Observables:**
  - g2 within and between orders, the Mandel parameter and the Cauchy–Schwarz ratio;
  - the squeezing spectrum;
  - entanglement: the covariance PPT criterion with its Gaussian-reference log-negativity, or the exact log-negativity from the partial transpose in Fock;
  - the Wigner function, from the Laguerre expansion, and its negative volume (exactly 0 for a mixture of physical Gaussians with non-negative weights).
- **Builders:**
  - `from_mixture`, `from_gaussian` (a `phasespace.GaussianState`);
  - `from_response`: P when the driver's P function is positive, else W with the local correction; `include_driver=True` keeps the driver mode for harmonic–driver correlations;
  - `from_driver`, and `from_scenario`, which takes the driver's photon number from the condition `photons_per_pulse`;
  - `from_photon_state`, `from_density_matrix`, and `from_harmonic_mode_qed` (the few-mode engine of de-la-Peña et al., conditioned or traced over the electron);
  - Fock states of standard light: number, coherent, thermal, squeezed vacuum, two-mode squeezed vacuum.
- **Record `harmonic_state`** (7 checks):
  - a coherent driver gives coherent harmonics: g2, Mandel Q and squeezing of H11–H15 exact to 1e-9;
  - G_q = c α^q under a thermal driver gives g2 = (2q)!/(q!)² and the cross values (q+q′)!/(q! q′!), exact by P quadrature;
  - under bright squeezed vacuum, (4q−1)!!/((2q−1)!!)² within 3e-5 at n = 10⁴;
  - the driver–harmonic g2 is q + 1;
  - squeezed vacuum 3 + 1/n, and the two-mode squeezed vacuum's cross g2 2 + 1/n and log-negativity 2r, in both representations;
  - the negative volume of |1⟩ is 2/√e − 1;
  - (AR) the operator moments equal the few-mode engine's own g2 and Cauchy–Schwarz ratio.
- **Tests** (6 new).

## [2.8.4] — 2026-10-04

Pillar C, step C0.4: presets of published experiments. Wave 0 (the question layer) is complete. The validation suite is unchanged (716 checks).

- **`Scenario.preset(name)`** for eight experiments: `rasputnyi2024-LN`, `rasputnyi2024-aSi`, `heimerl2024`, `heimerl2025`, `spasibko2017`, `theidel2024`, `lemieux2025`, `kern2026`.
  - They are built from the library's records: benchmark records, the reference's module constants (`qhhg.bsv_solid_hhg.RASPUTNYI`), and the Source Data README.
  - `preset_notes(name)` gives the source of every field: `stated: <where>`, `derived: <how>`, `assumption: <what>` or `unstated`.
- **Unstated values.** `scenario.UNSTATED` marks a value the experiment does not state (the driver's intensity, carrier or duration, or a parameter declared statable); it is stored as `None`.
  - `Scenario.unstated()` lists them. Derived quantities raise and name the missing value.
  - `ask` refuses a template until `Scenario.with_` sets the values.
  - A forgotten carrier is still an error (only an explicit `UNSTATED` leaves it open).
- **New kinds:**
  - targets `material/phenomenological` and `material/perturbative` (no single-emitter medium until step C4.1); `tip/multiphoton` (builds `applications.nanotip` when the work function and the enhancement are stated); `free_field/none`;
  - drivers `bsv_schmidt` (the Kern et al. Schmidt weights, carried as `mode_weights`; M_eff 1.524) and `pump_plus_bsv_seed` (described; building it raises until a two-colour driver exists).
- **`ultrafastq.scenario` is now a package** (`scenario.presets`); its public names are unchanged.
- **Tests** (4 new).

## [2.8.3] — 2026-10-04

Pillar C, step C0.3: the prediction registry. The validation suite has 716 checks (12 added; 2 recorded failures).

- **`ultrafastq.benchmarks.predictions`.**
  - `Measurement`: value, one-sigma errors, definition or systematic range, kind (experiment or simulation), independent code, source and definition. Its evidence class is RD for an experiment, IC for an independent code, MI for this library.
  - `stated_tolerance`.
  - `score`. The pull uses the facing sides: a measurement above the prediction meets the prediction's upper and its own lower error. Model and definition ranges are compared linearly. The outcome is consistent (|pull| ≤ k), consistent within the systematic ranges, or inconsistent.
  - `PredictionRegistry`: one JSON file per entry, a content-addressed id (SHA-256 of the registration block), `verify`, no overwrite; scores are appended beside the unchanged registration.
  - `register_prediction`, from an `Answer` of `ask` or a stated value, with a `retroactive` block for predictions registered after the fact. `score_prediction`.
- **The project registry** ships as package data (`benchmarks/data/predictions`). The record `predictions` turns each score into a check of its class. Inconsistent scores are recorded outcomes: their checks fail and are listed as known failures.
- **`ultrafastq.questions`.** `register_prediction(answer, scenario, ...)`, `score_prediction`, `Measurement`; the catalogue counts the predictions per question.
- **Retroactive registration** of the long-pulse predictions made before the round-2 results (`cluster_round3.md`, M6; `docs/register_retroactive_predictions.py`, reproducible and idempotent). There are twelve: I_sat and c at 100, 300 and 1000 cycles, with ADK and exact + PPT. They are scored against the stored round-2 and round-3 simulations (MI).
  - c: 6 of 6 within the simulations' definition ranges (−11.5 % to +10.4 %; no tolerance was stated).
  - I_sat: 4 of 6 within the stated 1 %. With ADK, 100 and 300 cycles are off by +1.60 % and +1.69 %, recorded as failures. The later summary said "within 2 %"; the registry keeps the tolerance stated before.
- **Tests** (4 new).

## [2.8.2] — 2026-10-04

Cluster round 6: fixes and findings (`docs/data/round6`). The validation suite is unchanged (704 checks); Pillar C continues after the round-7 bundle.

- **`qhhg.routes` positive-P route.** A diverged average (overflowing samples or a non-finite standard error) is now reported, not raised: verdict `invalid`, diagnostics `finite_samples` and `standard_error_finite`, no statistical contribution. Round 6's R6-4 tasks at n̄ = 1, 2 and 4 all failed on this `ValueError`.
- **`qedhhg.SingleModeQED.initial_state()` and `photon_number(psi)`.** The driver mode's mean photon number in a grid state, (⟨p_y²⟩/ω + ω⟨y²⟩)/2 − 1/2, with ⟨p_y²⟩ by FFT. It equals α₀² + sinh²ξ for the initial state to 10⁻⁷. `propagate` builds its initial state through `initial_state()`, unchanged.
- **Findings** (`docs/pillarA_status.md`, `docs/pillarB_status.md`):
  - R6-1: the Moyal correction scales as 1/n̄ and is negligible at the photon numbers of bright drivers.
  - R6-2: at 1–16 driver photons the expansion routes miss the driver's back-action; the follow-up is R7-13.
  - R6-3: no harmonic entanglement at these couplings.
  - R6-4: the positive-P average of the SFA response diverges.
  - R6-5: the open-system sink agrees with the closed engine.
  - R6-6: the excursion-time partition fails at ≥ 16 cycles (a broadband floor).
  - R6-7: the end measure moves c by up to −22 %.
- **Round-7 bundle.**
  - R7-13: the R6-2 follow-up at α₀ = 6, 8 and 10.46 with the driver's photon loss.
  - R7-14: round 5's CEP ensembles at 1600 nm, which used the 24-point grid, redone on the 47-point grid with the current rates, at four CEPs (this also gives the Kern-weight argon point).
  - R7-7 with both end measures.
- **Tests** (2 new).

## [2.8.1] — 2026-10-04

Pillar C, step C0.2: the question layer. The validation suite is unchanged (704 checks).

- **`ultrafastq.questions`** (new namespace; layer 4, experimental).
  - `Question`: a registered capability with its direction, typed inputs (`scenario.Param`), scenario requirements, allowed models and routes, a route chooser, an optional certifier, and the validation records that back it.
  - `ask(name, scenario, route="auto", certify=False, **inputs)`:
    1. validate the inputs;
    2. check the requirements and the model;
    3. choose the route;
    4. run;
    5. certify, when asked.
  - `Answer`: the value with units, a `uq.Budget` (statistical and numerical contributions combined, definition and model ones kept as ranges), a `ValidityReport`, the route and model, provenance with the scenario fingerprint, the evidence by class, certificates and extras; JSON-serializable.
  - `list_questions`, `evidence_of` (classes from the check metadata, without a suite run) and `catalogue_markdown`.
- **First question, `ensemble_cutoff` (R1).** The ensemble −25 dB end of a quantum-driven emitter, as recorded.
  - **Budget:**
    - the bootstrap interval of the B5 estimators (statistical);
    - the readable −20 and −30 dB ends as a definition range;
    - with `certify=True`, a time-sampling certificate run with common random numbers (numerical).
  - **Diagnostics:** effective sample size; an unbiased estimator (the legacy midpoint nodes are flagged); the B0 end status; sampling headroom; the operator-ordering validity of the average.
  - **Adaptive sampling** from the B0 headroom, raised while the computed spectrum's end is capped.
  - **Spectrometers** act on the spectrum and on every replica. When the detector's floor hides the −25 dB level, the end is the spectrometer's own and flagged `detector-limited`; threshold ends behind the floor are excluded from the definition range.
  - **Route:** the trajectory level for multimode BSV, the intensity level otherwise.
- **Tests** (5 new).

## [2.8.0] — 2026-10-04

Pillar C begins: the plan (`docs/pillarC_implementation_plan.md`), the status record (`docs/pillarC_status.md`), the round-8 cluster list (`docs/cluster_round8.md`), and step C0.1, the scenario layer. The validation suite is unchanged (704 checks).

- **`ultrafastq.scenario`** (new namespace; layer 4, experimental).
  - `DriverSpec`, `TargetSpec`, `MediumSpec`, `DetectorSpec` and `Scenario`. Kinds are registered with parameter schemas (`Param`, `Kind`, `register_kind`), and specs are normalized on construction: defaults are filled (including species-dependent ones such as the rate model), types are cast (NumPy scalars included), and unknown or out-of-range parameters raise.
  - Validity rules:
    - hydrogen-only rate models;
    - p-shell rates on p shells only;
    - the velocity gauge of a Tong–Lin atom needs `velocity_checked=True` (the round-4 lesson);
    - the FE-DVR solver has the length gauge only.
  - Builders give the library objects: the driver; `GasJet`, `TDSEAtom1D` or `TDSEAtom3D`; the POVM of the detector (PNR, click, homodyne, electron counter, spectrometer); and the jet geometry in SI units with the Rayleigh length of the focus.
  - Units:
    - ω stored in a.u., converted exactly from a wavelength (the library's standard ω = 0.057 a.u. is 799.357 nm);
    - E0 and U_p of the mean field;
    - the period;
    - the sin² intensity FWHM, 0.3640567 of the total duration, with `DriverSpec.from_fwhm`.
  - The SHA-256 fingerprint of the normalized scenario (the label excluded), the JSON round trip, `Scenario.with_`, and the preset registry (`register_preset`, `Scenario.preset`, `list_presets`).
- **Tests** (7 new).

## [2.7.9] — 2026-10-04

Cluster round 4 (Qprop): importance-stratified 3D hydrogen ensembles and argon in 3D, with a native diagnostic of the velocity-gauge artefact that limits the argon data. The validation suite has 704 checks (8 added).

- **`docs/data/tdse3d/round4`.** The round-4 results (also packaged as `benchmarks/data/tdse3d_round4.json`) and the report.
- **The record `tdse3d_round4`** (6 IC, 2 MI checks).
  - Hydrogen:
    - importance-stratified c = 1.272 inside the midpoint-node band 1.256–1.327;
    - the replicas agree at 0.35 I_sat;
    - the extension falls from 52.7 orders at 0.35 I_sat.
  - Argon (independent code):
    - the Tong–Lin energy agrees with the native FE-DVR (5 × 10⁻⁵ a.u.);
    - PPT saturates below the 3D atom (ratio 0.786, provisional);
    - the ends at Δt 0.01 lie 4–12 orders beyond the cutoff.
  - The native diagnostic:
    - the velocity gauge at Qprop's grid and step inflates the argon depletion 65-fold, with a floor at −10 dB against −124 dB in the length gauge;
    - the error falls elevenfold for half the step.
- **Finding.** Velocity-gauge propagation of model atoms with deep cores needs far smaller time steps than hydrogen. The round-4 argon depletion below 6 × 10¹⁴ W/cm² and its I_sat (4.10 × 10¹⁴ W/cm²) are provisional and are not used for rate calibration. R7-11 uses the length gauge.
- **`docs/cluster_round7.md` and the bundle.**
  - The round-4 lessons.
  - R7-10's merge lists Qprop's importance ends.
  - R7-11's merge compares the native argon curve with Qprop's at Δt 0.01.
  - An argon stop-check in the operator prompt.
- **Tests** (1 new).

## [2.7.8] — 2026-10-04

Pillar B2: off-diagonal position matrix elements (Wannier90 `_r.dat`) and topology tools. The validation suite is unchanged (696 checks).

- **`solids.TightBinding(position_elements=...)`.** Takes Wannier90's r_mn(R) (bohr).
  - `connection(k)` returns the intracell connection A_ab(k) = Σ_R e^{ik·(R+τ_b−τ_a)}[r_ab(R) − δ_R0 δ_ab τ_a].
  - The Wannier centres default to the diagonal of r(0), and Hermiticity is checked.
- **`solids.sbe_velocity_gauge`.** A model with a connection is propagated in the mixed gauge H(k + A) + E·A_conn(k + A), with the velocity ∇H + i[H, A_conn].
- **`solids.read_wannier90_r`, `write_wannier90_r`; `read_wannier90_hr(r_path=...)`.** The degeneracy weights come from `_hr.dat`, as in Wannier90's interpolation.
- **`solids.topology`.**
  - `zak_phase` (Wilson loop) and `chern_number` (Fukui–Hatsugai–Suzuki), both closing the zone with the orbital-phase relation V(k+G) = W(G)†V(k).
  - `qi_wu_zhang`.
  - `open_chain` and `edge_states`.
  - `chain_hhg`: length-gauge harmonics of an open chain, with the current split into edge and bulk regions.
- **Checks** (tests, 4 new):
  - Off-diagonal positions:
    - the same crystal in three forms carries the same current, converging at second order in the step;
    - the `_r.dat` round trip is exact.
  - Topology:
    - SSH Zak phases 0 and π;
    - one charge per Thouless cycle;
    - Qi–Wu–Zhang Chern numbers 0, −1, +1, 0;
    - edge zero modes only in the topological SSH chain;
    - the bulk current of an open chain matches the periodic SBE (0.9 % rms at 120 cells).

## [2.7.7] — 2026-10-04

Pillar B after B1: the (r, z, t) level of macroscopic HHG, calibrated maps in the cycle-averaged rate, the Pillar A
adapter for the 3D medium, and a parallel complex-field kernel.

- **`propagation.rzt.macroscopic_hhg_rzt`** (exported from `ultrafastq.propagation`). Time-resolved harmonic sources at every point (r, z) of the jet.
  - The coefficient of e^{−iqω₀t} of the SFA dipole (with depletion), computed on the local waveform Re[A(r, z, τ)e^{−iω₀τ}] of the propagated driver (moving frame; Kerr, plasma and losses), or of an analytic Gaussian focus.
  - The harmonics then propagate with `harmonic_rz.propagate_harmonic`, with their plasma term and absorption; far-field yields.
  - Checks: in a thin jet the far-field yield equals the incoherent focal integral of the sources (0.999–1.002, H11–H57). The on-axis source phase near the focus follows q times the driver's Gouy phase (slope 0.989q and 0.993q for H13 and H17), which fixes the sign convention.
- **`hierarchy`.** The level `macro/rzt` (the top of the macroscopic chain). The cell `thin-target-propagation` is now consistent (Parseval in the thin limit); the thick-jet comparison is R7-12.
- **`propagation.driver_rzt.propagate_driver(record_fields="full")`.** Keeps the envelope A(r, t) at every recorded z.
- **`propagation.driver_rzt.cycle_averaged_rate("calibrated:<name>")`.** K(E) times the cycle average of the map's base rate (K depends on the envelope only). Unknown model names now raise `ValueError`.
- **`semiclassical.sfa_complex`.** The compiled complex-field kernel is parallel over recombination times (equal to the numpy loop to 4 × 10⁻¹⁴).
- **Design principle 1 for B1.** Pillar A's `qo_core.adapters.MediumResponse` runs `TDSEAtom3D` on batches of waveforms (test).
- **Tests** (4 new, 2 updated).

## [2.7.6] — 2026-10-04

Pillar B1.7, first part: the finite-element discrete-variable representation (FE-DVR) of the radial coordinate. The
heavy atoms become routine, and there is a first native 3D argon point.

- **`tdse3d.fedvr`.**
  - `FEDVRGrid`: elements with Gauss–Lobatto points and bridge functions (Rescigno and McCurdy 2000), orthonormal, with diagonal potentials and an exact banded kinetic matrix.
  - `graded_elements`: small elements near the nucleus.
  - `fedvr_bound_states`.
  - `TDSE3DFEDVR`: the length-gauge solver, Crank–Nicolson with the banded LU computed once per l (numba), with the observables of `TDSE3D`.
- **`media.TDSEAtom3D(radial="fedvr", fedvr={...})`.** The FE-DVR solver behind the medium, including the m channels and closed shells; length gauge.
- **Accuracy.**
  - Hydrogen n ≤ 5, l ≤ 4 to 2 × 10⁻¹³ with 899 points. The plan's 10⁻⁶ target is met; the Numerov grid gives 2.4 × 10⁻⁵ with 2,000.
  - The argon and xenon valence levels converge with 395 points to 60 a.u.: −0.579689 and −0.444813 a.u.
- **Hydrogen at 10¹⁴ W/cm²** (8 cycles, length gauge). FE-DVR, Numerov and Qprop agree: depletion 0.016159, 0.016154 and 0.016169; end 27.38, 27.38 and 27.37; FE-DVR and Numerov spectra within 0.0008 decades.
- **First native 3D argon point** (closed 3p shell, 10¹⁴ W/cm², 8 cycles; 8 min on one core). Depletion 0.00591, against 0.00755 from the SFA's ppt_p and 0.00172 from adk_p. The m = 1 to m = 0 ratio is 0.0238.
- **Fixed before release.** The propagator's band assembly added the kinetic diagonal twice. Norm conservation could not see it; the strong-field comparison did (depletion 0.59). A stationarity test now guards it.
- **Tests** (4 new):
  - FE-DVR hydrogen energies and argon valence;
  - stationarity, norm and agreement with Numerov;
  - the medium option.
- **Cluster.** `cluster_round7.md` R7-11 moves to FE-DVR (about 60–120 core-h instead of 350–550).

## [2.7.5] — 2026-10-04

Pillar B1.6: photoelectron spectra of the native 3D TDSE by the time-dependent surface flux method (tSURFF). The
validation suite has 696 checks (3 added).

- **`tdse3d.tsurff_spectrum`.** The surface flux of Tao and Scrinzi in the velocity gauge, from φ_l(R), ∂_rφ_l(R) and A at every step.
  - Volkov phases with the A·k term.
  - The partial-wave sum with the cos θ coupling of the interaction term.
  - Gauss–Legendre angles; dP/dE dΩ, dP/dE and the total yield.
  - Time integrals in chunks.
- **`TDSE3D.run(surface=R, post_time=...)`.** Records the surface (velocity gauge only, before the absorber; kept across checkpointed segments) and continues field-free after the pulse.
- **`tdse3d.TruncatedPotential`.** Switches a potential off smoothly before the surface, exactly zero beyond it.
- **`tdse3d.FlatTopPulse(ramp_down=True)`.** Symmetric ramps, with A(t) tabulated.
- **Validation, one-photon ionization of H(1s) at ω = 0.8.** Peak at 0.3000 = ω − I_p, yield 0.99998 of 1 − P_bound, β = 2.0000. These are three new CF checks in `tdse3d_native`, now 16 checks; the suite cache was rebuilt by key.
- **ATI at 10¹⁴ W/cm², 4 cycles.**
  - Yield 0.991 of 1 − P_bound.
  - Dominant spacing 0.059–0.060 a.u. against ω = 0.057, within the resolution.
  - Below 10⁻³ of the maximum at 4.0 U_p (stored 8-cycle Qprop: 4.7 U_p).
  - The 8-cycle comparison is in `cluster_round7.md` R7-10.
- **Tests** (3 new): the truncated potential and the ramped flat top; tSURFF peak, yield and β; segmented surface records.

## [2.7.4] — 2026-10-04

The native 3D medium in the library's workflows (definition of done of plan B1, item 5).

- **`propagation.macroscopic_bsv.single_atom_grid(..., medium=...)`.** Spectra and depletions from a medium's responses (e.g. `TDSEAtom3D`): the depletion at the end of the pulse, and at its middle from the time-resolved ground population. Such a grid carries no SFA rate model, so `harmonic_rz.macroscopic_hhg` asks for `rate_model=` explicitly when the driver is propagated.
- **`tdse3d.depletion_curve(medium, intensities, ...)`.** The native depletion curve (closed shells included, through `response_batch` and the run store), the parent of `strong_field.calibration.calibrate_rates` (plan Section 5.7).
- **`media.TDSEAtom3D.response(record_ground=True)`.** Returns the ground population over time (P₀²P₁⁴ for the closed shell).
- **`casestudies.clamp_factor(medium=TDSEAtom3D(...))`.** Runs without special cases: saturation curve, ensembles through `response_batch`, level and c.
- **Tests** (2 new; one in the crosscheck tier): toy-grid runs of `single_atom_grid`, `depletion_curve`, `clamp_factor` and `calibrate_rates` with the 3D medium.
- **Cluster.** `cluster_round7.md` R7-11 now uses these calls.

## [2.7.3] — 2026-10-04

Pillar B1.4 and B1.5: batched responses, and the noble gases in 3D with the Tong–Lin potentials.

- **`tdse3d.TongLin`, `TONG_LIN_PARAMETERS`.**
  - He, Ne, Ar and Xe with the Tong–Lin model potentials (J. Phys. B 38, 2593 (2005)).
  - The charge at the origin Z_c + a₁ + a₅ equals the nuclear charge (checked).
  - The converged valence levels reproduce the published ionization potentials: He −0.9038, Ne −0.7934, Ar −0.5797, Xe −0.4459 to −0.4450 a.u.
  - The heavy atoms need fine radial steps near the nucleus (argon Δr 0.0125, xenon 0.00625). Kr is not included.
- **`TDSE3D` for model atoms.**
  - The initial state is the eigenstate of the valence l nearest −I_p; the core states of the model lie far below. The bound-state analysis is anchored there too.
  - `m=1` runs the |m| = 1 channel.
  - The l = 0 corner correction applies only while Z Δr < 0.6, since it diverges as Z Δr → 1.2 (`RadialGrid.corner_corrected`).
- **`media.TDSEAtom3D(shell="closed")`.** The closed p shell from the m = 0 and m = 1 channels, with two electrons per orbital (the convention of `p_state_static_rate`): depletion 1 − P₀²P₁⁴ and acceleration 2a₀ + 4a₁. The channel populations are returned.
- **`media.TDSEAtom3D.response_batch`.** The nodes of an ensemble level grouped into the intensity bands of the grid rules, each band on the grid of its strongest member, through the run store. **`experiment.run_experiment`** calls it once per level when the medium has it and the nodes use the medium's pulse.
- **Argon in a static field** (F = 0.06 a.u.):
  - the 3D rates are 0.62 (m = 0) and 0.63 (m = 1) of ADK at the same I_p;
  - the closed shell is 0.62 of `p_state_static_rate`;
  - the m = 1 to m = 0 ratio, 0.0243 against 0.0238 from ADK with f(1, ±1) = 3, independently confirms the p-shell correction of 2.6.0 (the former 3/2 would give 0.0119).

  Stored in `docs/data/tdse3d_native_rows.json`.
- **Tests** (`tests/test_pillarB1_tdse3d.py`, now 32):
  - the Tong–Lin charges and the valence levels (He, Ar);
  - argon's valence start in both m channels and the corner guard;
  - the closed-shell combination;
  - `response_batch`.
- **Cluster.** `cluster_round7.md` R7-11: argon and xenon in 3D (saturation curves, calibration, the argon clamp), about 350–550 core-h.

## [2.7.2] — 2026-10-04

Pillar B1.3 continued: the validation record of the native 3D TDSE, closed-form ionization checks, and the run store.
The validation suite has 693 checks (13 added).

- **New validation record `tdse3d_native`** (13 checks, 9 CF and 4 IC, computed live in about 4 min; all pass):
  - Qprop's 1s energies (3.7 × 10⁻⁷ a.u.) and the convergence orders;
  - norm conservation in both gauges (10⁻¹⁴);
  - −dA/dt = E (10⁻¹⁶);
  - one-photon ionization of H(1s) against Stobbe's cross-section (ratio 0.9998);
  - static-field ionization against the exact static rates (0.9998 and 1.003);
  - gauge invariance (depletion 5 × 10⁻⁴, acceleration 4 × 10⁻⁶ rms);
  - the Qprop row at 10¹⁴ W/cm² (depletion −0.09 %, end +0.009 order, plateau +0.06 dB).
- **`tdse3d.FlatTopPulse`.** A ramped, then constant, field (static when ω = 0) for the closed-form checks.
- **`TDSE3D.run(record_ground=True)`.** The ground-state population at every sample.
- **`tdse3d.RunStore`, `run_key`; `media.TDSEAtom3D(store=...)`.**
  - Content-keyed runs: the SHA-256 of the full specification, including the library version and the back-end.
  - Time series in NPZ, the specification, observables and provenance in JSON, written atomically.
  - The medium looks up a run before computing it.
- **`docs/numbers.tex`** regenerated (693 checks). The suite cache was rebuilt by the key stored in each entry, since the new record shifts the validator indices.
- **Tests** (`tests/test_pillarB1_tdse3d.py`, now 23): the run store (hits, identity, keys), and the one-photon rate against Stobbe.

## [2.7.1] — 2026-10-04

Pillar B1.3: the velocity gauge of the native 3D TDSE, with gauge invariance verified on the production grid;
checkpointed segments; a correction for one-cycle pulses.

- **`tdse3d.propagate.VelocityPairs`** (the velocity gauge, H_int = −iA ∂_z on the pairs (l, l+1)).
  - The angular part A c_l (l+1)/r is exponentiated exactly, by rotations.
  - Around it, a Crank–Nicolson step of the derivative part on the whole pair, with the skew-symmetric fourth-order D4 and its adjoint, solved as (I + β²PPᵀ)x₂ = b₂ − βPb₁. It is exactly unitary.
  - The ghost value at r = −Δr follows the cusp of φ_l (Kato), φ(−Δr)/φ(Δr) = (−1)^(l+1)(1 + ZΔr/(l+1))/(1 − ZΔr/(l+1)).
  - A numba kernel (banded Cholesky, parallel over pairs) with a numpy/scipy reference.
  - Selected by `TDSE3D(gauge="velocity")` and `media.TDSEAtom3D(gauge="velocity")`.
- **`tdse3d.auto_grid(..., gauge=...)`.** The velocity gauge gets half the rule's Δt. At Qprop's Δt = 0.05 this velocity step leaves a broadband floor in the acceleration that hides the cutoff; at 0.025 it is clean. Qprop is clean at 0.05 with a near-origin treatment not available here (`docs/pillarB1_status.md` records the four versions tried and what each showed).
- **Gauge invariance on Qprop's grid at 10¹⁴ W/cm²** (velocity at Δt 0.025, length at 0.05):
  - depletion 0.016159 against 0.016154 (Qprop 0.016169);
  - −25 dB end 27.38 in both (Qprop 27.37);
  - plateau −16.14 against −16.18 dB (Qprop −16.23);
  - spectra within 0.003 decades over H3–H21.

  Stored in `docs/data/tdse3d_native_rows.json`.
- **`TDSE3D.run(stop_after=..., resume=...)`.** Checkpointed segments; a segmented run equals the uninterrupted one bit for bit.
- **Fix: `tdse3d.LibraryPulse` at N_c = 1.** ω − 2π/τ = 0 made the closed-form A(t) 0/0 (NaN). The limit t cos φ is now taken, giving A(τ) = E₀τ cos φ/4. The 2.7.0 statement that A(τ) = 0 for every CEP holds for N_c ≥ 2; corrected in the status document.
- **Field-function waveforms in the velocity gauge.** `TDSEAtom3D` tabulates A(t) = −∫E dt for `field_fn` waveforms.
- **Tests** (`tests/test_pillarB1_tdse3d.py`, now 21):
  - the one-cycle vector potential;
  - the pair operator (band algebra, cusp accuracy);
  - unitarity and back-end agreement of the velocity step;
  - segmented runs in both gauges;
  - gauge invariance on a small problem (crosscheck tier);
  - the velocity time-step rule.
- **Cluster.** `cluster_round7.md` R7-10 adds the velocity-gauge rows and the gauge-invariance pairs (now about 100–230 core-h).

## [2.7.0] — 2026-10-03

Pillar B1, the native 3D TDSE (plan `docs/pillarB1_native_3d_tdse_plan.md`, milestones B1.0–B1.2; status in
`docs/pillarB1_status.md`). Released as the 2.7.x series: the plan numbers its releases from library 2.4.37.

- **`tdse3d`** (new, layer 0, experimental).
  - `RadialGrid`: the uniform Numerov grid of Qprop with the l = 0 corner correction.
  - `Coulomb` and `CustomPotential`.
  - `bound_states`: shift-invert Lanczos on the symmetric H_eff = M⁻¹H with tridiagonal solves.
  - `LibraryPulse` and `VectorPotentialPulse`: the closed-form A(t) for any CEP; −dA/dt = E to 2 × 10⁻¹⁶.
  - `TDSE3D`: the length-gauge Strang propagator, with Crank–Nicolson per l (factorization precomputed; unitary in Qprop's inner product), exact 2×2 angular blocks, Qprop's r¹⁶ absorber, observables, and numba kernels with a numpy reference.
  - `auto_grid`: the converged rules of the Qprop campaigns.
- **`media.tdse3d.TDSEAtom3D`.** The medium interface of `TDSEAtom1D`, in the length gauge; the velocity gauge is B1.3.
- **`numerics.spectra`** (re-exported as `analysis.spectra`). The shared spectral measure: `spectrum_from_acceleration`, the plateau definition of the 3D comparison rows `plateau_level_db` (recovered from the round-1 post-processing), and `cutoff_order`. `TDSEAtom1D.response` uses it, and its spectra are unchanged bit for bit.
- **Parity with the stored Qprop rows** (length gauge against Qprop's velocity gauge, on Qprop's grids), at 1.0, 1.5 and 2.0 × 10¹⁴ W/cm²:
  - ground-state depletion within 0.1 %;
  - −25 dB ends within 0.01 order;
  - plateaus within 0.07 dB;
  - 127 s per 8-cycle run on one core, against about 20 min for Qprop (`docs/data/tdse3d_native_rows.json`).
- **Deviations from the plan** (`docs/pillarB1_status.md`):
  - Qprop's corner correction gives a fourth-order 1s error (Qprop's −0.5000094 at Δr = 0.1, reproduced), not an exact ground state, and p states converge at third order. The energy check is exact parity with Qprop plus the convergence orders.
  - A(τ) is exactly zero for every CEP at an integer number of cycles.
- **Tests** (`tests/test_pillarB1_tdse3d.py`, 15; the Qprop row at 10¹⁴ in the crosscheck tier):
  - the pulses;
  - parity of the energies and their convergence orders;
  - norm conservation and back-end agreement;
  - stationarity;
  - the shared measure and the plateau definition;
  - the grid rules and the medium interface.
- **Cluster.** `cluster_round7.md` R7-10: the native 3D campaign (the 2.5 × 10¹⁴ row, the saturation curve, the 16- and 24-node ensembles, convergence pairs).

## [2.6.8] — 2026-10-03

Pillar B3: the propagated driver as the input of the macroscopic harmonics, and BSV ensembles through the propagation.

- **`propagation.driver_rzt.propagate_driver(record_fields=True)`.** Records, at every z, the field at the pulse centre (its phase carries the Gouy, plasma and Kerr phases), the peak intensity over t and the electron density at the centre. The density is now integrated with the trapezoidal rule; the previous running sum including the current point was first order and put the density at the centre 9 % high.
- **`propagation.driver_rzt.cycle_averaged_rate`.**
  - It uses the rate models of the SFA: `"adk"` is the SFA's absolute ADK rate, `"adk_s"` the s-state ADK of `strong_field.ionization_rates.adk_rate`, and `"adk_p"`, `"ppt_p"`, `"ppt_exact"` and the others go through `instantaneous_rate`.
  - For the PPT models the nonadiabatic factor is evaluated at each row's amplitude, the envelope over one cycle. The first version passed concatenated half-cycles of the table to `instantaneous_rate`, which takes the envelope from the analytic signal of a pulse, and gave rates 27 % low at 2 × 10¹⁴ W/cm². It now equals the SFA rate averaged over a flat-top pulse to 10⁻⁵.
  - Calibrated maps raise `NotImplementedError` (they need the envelope).
- **`propagation.macroscopic_bsv.single_atom_grid`.** Records its `rate_model`.
- **`propagation.harmonic_rz.macroscopic_hhg`.**
  - `driver="propagated"`: the driver is propagated through the jet from the vacuum Gaussian field at the entrance, with Kerr and dispersion proportional to the pressure, the grid's rate model, and a Gaussian pulse of the grid's duration (odd time grid). Its peak intensity, phase and density make the driver map, and its plasma phase is not added again.
  - `ionization="propagation"` gives the analytic focus the propagated driver's ionization, so that the two differ only by the reshaping.
  - Returns the driver map (`I_loc`, `phi1`).
- **`propagation.harmonic_rz.macroscopic_hhg_ensemble`.** BSV shots (from `ensembles.estimators`) through `macroscopic_hhg`, each with its own driver, with weighted yields and bootstrap replicas.
- **Finding: driver reshaping.** Against the analytic focus with the same ionization, the plateau yields change by up to 30 % at 10 mbar (plasma lens) and by factors of 2–5 at 100 mbar, where ionization losses lower the local peak intensity by about 9 % over 1 mm. A 48-shot BSV ensemble at 10 mbar gives H41/H21 0.0107 [0.0086, 0.0128] against 0.0083 [0.0069, 0.0099]. The production runs are `cluster_round7.md` R7-9.
- **Tests** (3 new, 1 updated):
  - the cycle-averaged PPT against the flat-top average;
  - the vanishing-density identity and the matched ionization;
  - the BSV ensemble (crosscheck tier);
  - the ADK closed-form test now names `"adk_s"`.

## [2.6.7] — 2026-10-03

Pillar B3: the driver pulse in a gas, and macroscopic HHG with diffraction from the single-atom grid. One finding
about the default focal discretization.

- **`propagation.driver_rzt`.** The envelope equation of intense pulses in gases (Couairon and Mysyrowicz 2007) in (r, t, z), in SI with I = |A|².
  - Terms: diffraction (Hankel; no space-time focusing), dispersion k″, Kerr n₂, plasma defocusing from ρ(r, t) = ρ_nt(1 − e^{−∫W dt}) with the cycle-averaged ADK or PPT rate, and ionization losses (U_p per electron).
  - Integration: a Strang splitting with the exact nonlinear step in (r, t).
  - Helpers: `cycle_averaged_rate`, `radial_weights` (the transform's radial quadrature) and `pulse_energy`.
- **`propagation.hankel.QDHT`.** `forward` and `inverse` broadcast along the first axis (fields of shape (r, t)).
- **`propagation.harmonic_rz.macroscopic_hhg`.** Harmonic yields of a gas jet in the focus of a Gaussian driver with diffraction.
  - The sources come from the single-atom grid (band yields per order, log interpolation in intensity), with the driver's Gouy phase, the neutral mismatch of `phasematching.delta_k_budget`, the dipole phase and the driver's plasma phase.
  - The harmonic carries its own plasma term and absorption by the neutral atoms.
  - `thin_limit` is the incoherent focal integral, which a thin jet reproduces.
- **`hierarchy`.** The consistency cell `thin-jet-rz` (`macro/thin-target` against `macro/harmonic-rz`): rms 2.6 % with a 60-intensity grid, consistent.
- **Finding: the default focal discretization.** The thin-target model's default 24 focal nodes underweight the cutoff region of coherent light: H39–H45 are 1.6–4.4 times too low relative to the plateau at 2 × 10¹⁴ W/cm². The coherent −25 dB end of the observability record moves from H35.2 to H36.0 at 96 nodes, while the BSV ends are unchanged. The macroscopic tables are to be re-evaluated (`cluster_round7.md` R7-7).
- **Corrected before release.** The first version of `macroscopic_hhg` multiplied the source by the neutral fraction, counting the depletion twice (the single-atom spectrum contains it). The cross-model cell showed it.
- **Tests** (9 new):
  - the asymptote of the cycle-averaged ADK and the 2D broadcasting;
  - dispersive broadening and self-phase modulation;
  - energy conservation and ionization bookkeeping;
  - the thin-jet identity;
  - the comparison with the thin-target model, including the 24-node property (crosscheck tier).

## [2.6.6] — 2026-10-03

Pillar B3: harmonic fields in a cylindrically symmetric target with diffraction, dispersion, absorption and sources.

- **`propagation.harmonic_rz`.**
  - `propagate_harmonic`: the paraxial harmonic envelope dE_q/dz = (i/2k_q)∇⊥²E_q + (iδk_q − α_q/2)E_q + S_q, integrated with a Strang splitting on the points of `propagation.hankel.QDHT`. Each step is half a diffraction step in Hankel space, then the exact exponential step of the local terms with the source at the middle of the step, then half a diffraction step.
  - `far_field`: the angular amplitude, at angle λν.
  - `gaussian_driver`: the focused driver with its Gouy phase and curvature.
  - `bjorklund_integral`: the amplitude of a perturbative harmonic of a focused Gaussian driver in its Gaussian mode, by quadrature.
- **`hierarchy`.** The level `macro/harmonic-rz` (parent: the planned `macro/rzt`); `macro/thin-target` now names it as its parent. `ultrafastq.propagation` exports the Hankel and harmonic functions (also those of 2.6.5).
- **Tests** (`tests/test_pillarB_harmonic_rz.py`, 6 cases; all closed forms):
  - the plane-wave build-up (e^{iΔkL} − 1)/(iΔk), to 4 × 10⁻⁶;
  - the absorption-limited yield, equal to `phasematching.constant_yield` to 10⁻⁸ at 0.5, 2 and 8 absorption lengths;
  - focused 3rd, 5th and 7th harmonics at different mismatches and focus positions, against the Bjorklund integral to 2 × 10⁻⁸–4 × 10⁻⁶ (the source E₁^q is a Gaussian beam of waist w₀/√q with the driver's confocal parameter);
  - the Gaussian far field (divergence λ/πw).

## [2.6.5] — 2026-10-03

Pillar B5 (control variates across levels), the linear core of B3 (Hankel transform and paraxial propagation), and the
B4 calibration route.

- **`experiment.run_control_variate`.** The ensemble spectrum of an expensive medium with a cheap medium as control variate, at the intensity level (Appendix B of the plan).
  - Paired shots, the same intensities from the same seed and checked, with many independent control shots for E[g].
  - β = Cov/Var per order, with ρ and the variance reduction returned.
  - A bootstrap with the paired and control shots resampled independently, and the paired-only estimate for comparison.
  - `run_experiment` returns per-shot spectra, weights and amplitudes when the estimator dict has `keep_shots=True`.
- **`propagation.hankel`.** `QDHT`, the zeroth-order quasi-discrete Hankel transform (Guizar-Sicairos and Gutiérrez-Vega, JOSA A 21, 53 (2004)), whose symmetric matrix is orthogonal so the energy is conserved. `propagate_paraxial`, the paraxial propagation of cylindrically symmetric beams. `gaussian_beam`, the closed form.
- **`bsv_source.calibrate_to_duration_statistics`.** The double-Gaussian source fitted to measured single-shot duration statistics, using common random numbers and a scan for every branch, with a finite-shot interval of the phase-matching width.
- **Finding: the Kern durations do not identify the source.** The relative fluctuation peaks near a participation number of 2, so the measured mean 27.2 fs and spread 5.5 fs are reproduced by two sources. At gain 1.6 these are a few-mode branch (width 0.362, participation number 1.30) and a many-mode branch (0.109, 3.43). The hand preset (1.52) lies in between and overshoots the relative fluctuation by 9 %. A measured mode number, g⁽²⁾ or spectrum is needed to choose.
- **Tests** (6 new):
  - the control variate: unbiased against a brute-force reference, its spread below 0.3 of the paired-only estimate, ρ above 0.98;
  - the Hankel transform: orthogonality and the Gaussian pair;
  - Gaussian-beam propagation at 0.5, 1 and 2 z_R: field, energy and second-moment width;
  - the calibration branches.

## [2.6.4] — 2026-10-03

Pillar B6 (compiled complex-field kernel), B7 (adaptive Fock truncation; an absorber fix) and B4 (photon statistics
through the source model). The validation suite has 680 checks (one added).

- **`semiclassical.sfa_complex`.** `backend="numba"`: a compiled kernel for the positive-P route, agreeing with the numpy loop to 10⁻¹³ (tabulated spreading factor per lag). It is no faster on one core, because the numpy loop is vectorized and the cost is in the complex exponentials and powers, so `backend="numpy"` stays the default.
- **`qedhhg.adaptive_fock_cutoff`, `fock_tail_weights`.** The cutoff of the two-mode engine rises until the weight of the top Fock level of both modes is at most `tail_weight` and, with `observable_tolerance`, until the observable is stable to that relative amount `confirm` times in a row; the result is a `uq.Certificate`.
  - R is recorded as undefined below two quanta per mode; the tiny-number guard of `photon_observables` would otherwise return about 10²⁹⁰.
  - On a reduced reference problem the tail fell below 10⁻⁸ at three quanta, while R moved by up to 5 % per quantum up to seven.
- **Fix: `qedhhg.ModelAtom.mask`.** A box that is not a multiple of the spacing reaches slightly beyond L/2, where the unclipped cosine of the mask turned negative and its 1/8 power NaN, making the whole propagation NaN. The argument is now clipped (such points are fully absorbed). Grids within ±L/2, which include every stored result, are unchanged.
- **`bsv_source.bright_intensity_correlations` and `fit_source_to_g2`** (B4). The exact bright-limit g⁽ⁿ⁾ of a beam of independent squeezed vacua (cumulants n_k^m 2^(m−1)(m−1)!), and the double-Gaussian source fitted to a measured g².
- **New validation check `spasibko2017/bsv_gn_through_source_model`** (RD). Fitted to g² = 2.97, the source predicts g³ = 14.73 and g⁴ = 102.3 against 14.8 ± 0.6 and 108 ± 9 (χ² = 0.41, 2 dof). The prediction is the same for gains 5–15, although the Schmidt number needed differs (1.7–5.7).
- **`docs/numbers.tex`** regenerated (680 checks).
- **Tests** (6 new): the compiled kernel against numpy; finite masks; tail weights; the adaptive truncation (crosscheck tier); the closed forms and Monte Carlo check of the correlations; the Spasibko prediction.

## [2.6.3] — 2026-10-03

Pillar B5 at the trajectory level, the observability record on an estimator, the Wannier90 interface (B2), and the
source level (B4).

- **`ensembles.estimators.sample_waveform_coefficients`.** Degenerate M-mode BSV waveform coefficients with their weights, from the exact factorization c = √X g/|g|: X ~ Gamma(M/2, 2/M) is the relative pulse energy, independent of the uniform direction.
  - Methods: `plain`, `energy-stratified` (a random point in each energy stratum), `importance` (a tilted energy law with exact weights) and `qmc` (scrambled Sobol; any mode weights).
  - At M = 3 the spread of the E[X⁴] estimate falls from 0.27 (plain) to 0.11 (energy-stratified) and 0.04 (importance).
- **`run_experiment(mode="trajectory", estimator=...)`** builds the waveforms from these coefficients and returns the estimate with replicas (degenerate BSV drivers). `_accepts_field_fn` also inspects the `response` method of media that have no `spectrum` (the hierarchy's standard interface).
- **`propagation.macroscopic_bsv.macroscopic_spectrum(estimator=..., rng=...)`.** Importance-sampled (or other) shot averages with bootstrap replicas and the weighted fraction of shots beyond the single-atom grid.
- **Observability record (`constant1999`, argon jet).** It now uses 512 importance-sampled shots and compares 68 % intervals: single atoms H71.2 [66.5, 72.0], 10 mbar H48.1 [48.1, 48.1], 1 mbar H62.6 [62.6, 62.7], coherent H35. The single-atom end is bimodal (a shelf near −25 dB between H66 and H71), which made the old 16-node, gap-of-20 criterion fragile; the claim is now made between intervals (more than 15 orders).
- **`solids.read_wannier90_hr` and `write_wannier90_hr`.** `_hr.dat` with degeneracy weights (eV → hartree, Å → bohr), the lattice and Wannier centres given; checks on R components beyond the kept dimensions.
- **`hierarchy`.** Level `source/pdc`, the existing high-gain parametric down-conversion with mean-field pump depletion.
- **Tests** (8 new):
  - the samplers' BSV law, and trajectory estimators through `run_experiment`;
  - the Wannier90 round trip with degeneracies, the units and the padding;
  - photon-number conservation under pump depletion;
  - the source level.

## [2.6.2] — 2026-10-03

Pillar B2, the core of the multi-band solid-state solver.

- **`solids`** (new, layer 2).
  - `TightBinding`: the Bloch Hamiltonian with orbital phases, so k → k + A is exact including intracell positions, and its gradient.
  - `monkhorst_pack` grids; `rice_mele` and `single_band_chain` models.
  - `sbe_velocity_gauge`: the multi-band density matrix in the orbital (Wannier) basis. Each step is the exact unitary step with H(k + A(t_mid)) diagonalized for all k, followed by relaxation in the instantaneous band basis (T2 for coherences, T1 for populations towards the equilibrium filling). The current is j = −Σ_k w_k Tr[ρ ∇H(k + A)], with the conduction population and the trace returned.
  - `sbe_length_gauge_1d`: the length-gauge reference, i dρ/dt = [H(k), ρ] + i E dρ/dk, with a spectral k-derivative and RK4. It requires orbitals at the cell origin, where H(k) is periodic, and refuses displaced orbitals.
  - `harmonic_spectrum`: the emitted spectrum |ω j(ω)|².
  - `Material` and `CrystalMedium` (the `response` interface): conduction population as `ionization_fraction`, and `validity = "beyond damage threshold"` above the material's threshold. Ensembles can clip or exclude such shots through `max_field_amplitude`.
- **`hierarchy`.** The level `solids/sbe-multiband`.
- **Tests** (`tests/test_pillarB_solids.py`, 5).
  - CF: the Rice–Mele gap, the single band and the analytic gradient.
  - Velocity against length gauge: 3 × 10⁻⁴ at 400 and 8 × 10⁻⁵ at 800 samples per cycle, second order in dt and independent of the k-grid.
  - The Bloch frequency F a of a single band in a static field.
  - Trace conservation and zero current without a field.
  - The crystal in a BSV ensemble, with the damage flag.
- **Cluster.** `cluster_round7.md` R7-8: grid certificates and published reproductions for solids.

## [2.6.1] — 2026-10-03

Pillar B5: estimators in the experiment layer, and a finding about the default ensemble quadrature.

- **`experiment.run_experiment(..., estimator=...)`.** At the intensity level, for drivers with a Gamma intensity law, `"plain"`, `"importance"`, `"stratified"` or `"qmc"` (or a dict with `kappa`, `self_normalized` and `n_boot`) draws the shots and weights from `ensembles.estimators`. The damage fraction comes from the Gamma tail. The result carries `"estimate"`: the method, the effective sample size, the tilt and bootstrap replicas of the ensemble spectrum. An estimator with any other level is refused.
- **`casestudies.clamp_factor(..., estimator=..., tolerance=..., n_max=...)`.**
  - **Importance tilt:** a pilot κ = 1 + p/a, with p the log-slope of the coherent spectra (already computed) at the single-atom end between I_sat and 3 I_sat, clipped to [2, 10].
  - **Refinement:** the shots double from `n_samples` until the half-width of the 68 % bootstrap interval of each end meets `tolerance`, recorded as a `uq.Certificate` per mean.
  - **Interval for c:** `c_interval` maps the level's interval through the single-atom curve.
  - **Computed range:** it covers shots up to max(6 ⟨I⟩, 2 I_sat), since with depletion a shot's spectrum ends near N_c of its depletion-time intensity; larger spectra come back as capped (B0 flag).
- **Finding: the default nodes are biased low in the tail.** `NODE_SCHEME = "stratified"` uses deterministic CDF midpoints, which underestimate E[I^p] for convex, tail-dominated orders.
  - Closed form: −62 % at p = 6.3 with 200 nodes; the estimators are unbiased.
  - SFA (H, 800 nm, 8 cycles, ADK, single-mode BSV at 0.5 I_sat): the 24-node end is H68.8. Plain Monte Carlo (384 shots), importance sampling with κ = 4 and κ = 7, and random stratification (256 shots each) give H72.6–73.2, with intervals of ±0.5–1.5.
  - The importance-sampled c for that point is 1.379 [1.341, 1.417] against the stored 1.332: within the stated node-quadrature uncertainty of c (±0.1), but about 3 orders on the ends.
  - Re-estimating every stored ensemble result is `cluster_round7.md` R7-7.
- **Tests** (`tests/test_pillarB_ensemble_integration.py`, 7; 1 in the crosscheck tier): unbiasedness through `run_experiment`; the bias of the default nodes as a documented property; replicas and the mode check; the importance-sampled clamp factor.

## [2.6.0] — 2026-10-03

Pillar B begins: the model hierarchy (B0), ensemble estimators (B5 core), rates for any shell, calibrated rates and a
windowed SFA kernel (B6), and a grid-certificate hook for the few-mode QED engine (B7). It also contains one physics
correction.

- **Correction: the m = ±1 components of the p-shell rate.** `strong_field.p_state_static_rate`, and with it the `adk_p`, `ppt_p`, `adk_p1` and `ppt_p1` rate models, used the angular factor f(1, ±1) = 3/2. The ADK factor f(l, m) = (2l+1)(l+|m|)!/[2^|m| |m|!(l−|m|)!] gives 3, as the library's own `adk_rate(l = 1, m = ±1)` does. The m = ±1 components were therefore underestimated by a factor of two, and the closed-shell argon rate by about 4 % near saturation.
  - Argon's saturation intensity (8-cycle sin² pulse, 800 nm, 90 % depletion) falls by 0.8–0.9 %: `ppt_p` 3.163 → 3.138 × 10¹⁴ W/cm², `adk_p` 3.411 → 3.384, `adk_p1` 4.038 → 4.001.
  - The stored argon and xenon results computed with these models are to be recomputed (`cluster_round7.md` R7-3).
  - The `ppt1966` validation record now computes the saturation intensities it quotes. The observability record (`constant1999`) sets its mean from its own rate model (0.5 I_sat) instead of a hard-coded 3.20 × 10¹⁴.
- **`hierarchy`** (new, layer 4). `registry`: `Scenario`, `Level` (models as lazily resolved paths), 12 registered levels, `hierarchy_report`, `plasma_phase` (the thin-target domain). `consistency`: `consistency_matrix` with 10 cells from stored data and on-request computations; SFA (`ppt_exact`) against 3D ends +0.11 to +0.37 orders, within the 0.4 tolerance.
- **`semiclassical.sfa`** (B0, B6).
  - `measured_end` (status `ok` / `capped` / `undefined`) and `headroom_pts_per_cycle`.
  - `excursion_max` / `excursion_taper`: a numba windowed kernel, cost O(n_t n_win), identical to the full kernel when the window exceeds the pulse; `window_truncation`.
- **`casestudies.clamp_factor`.** `headroom="legacy" | "b0"`, the status of every end in `end_flags`, and `exclude_capped`. The defaults are unchanged: c = 1.332 at H, 8 cycles, ADK.
- **`ensembles.estimators`** (B5): `GammaIntensityLaw`; `sample_intensities` (plain, importance with exact tilted-Gamma weights, stratified, QMC); `optimal_kappa` = 1 + p/a; `estimate_spectrum` (shot bootstrap); `end_with_uncertainty`; `estimate_ensemble`; `control_variate`; `multilevel`. On a synthetic ensemble with a known truth, the plain Monte Carlo end is biased low by about one order and its 68 % interval covers the truth a third of the time; importance sampling removes the bias and restores the coverage.
- **`strong_field.shells`** (B6): static, cycle-averaged ADK and per-m PPT rates for any l with occupations, and the effective or exact hydrogenic coefficient.
- **`strong_field.calibration`** (B6). `calibrate_rates` (log K a smooth spline in log F_env, fitted to a parent depletion curve, with two-fold cross-validation), `RateCalibration` (JSON with domain and provenance), `pulse_depletion`, and `rate_model="calibrated:<name>"`.
  - Two maps against the stored 3D hydrogen curve. On the `ppt_exact` base: depletion within 4.1 % over 0.5–2 I_sat, also cross-validated, and I_sat −0.07 %. On the ADK base: I_sat −0.99 %.
  - The maps ship as package data.
- **`qedhhg.grid_certificate`** (B7): a certificate of the Cauchy–Schwarz ratio over grid spacings on the paper's reference problem.
- **Tests** (`tests/test_pillarB_*.py`, 35; 2 in the crosscheck tier).

## [2.5.11] — 2026-09-27

  The ordering correction of the BSV ensemble is not computed here: the second-order Moyal stencil costs hundreds of SFA runs per sample, so it is cluster task R6-1.
- **`docs/a4_clamp_theory.py peak-envelope`** computes only the peak-envelope section and merges it into the stored record. The orbit model under that measure, at the 14 stored points up to 100 cycles: mean ratio 0.80, relative spread 0.048.
- **The documents** (v2.80):
    LaTeX comments mark where the round-6 results go.

## [2.5.10] — 2026-09-27

The last two Pillar A items that do not wait for the cluster: the dense-spectrum orbit model in the library, and
detection uncertainty for the recorded ends.

- **`semiclassical.clamp_theory`.**
  - `orbit_spectrum_dense`: the action-phase model on a dense order grid with the comb phase (−1)^j exp(i q ω t_j) of each half-cycle, so that odd-harmonic peaks and the valleys between them emerge.
  - `clamp_factor_orbit(..., measure="sfa")`: these spectra at the SFA's spectral spacing (1/n_cycles in order), with the SFA's own `spectrum_cutoff`, the measure of the stored c.
  - `half_cycle_emission` also returns the field-extremum times (`t_peak`).
  - The 2.5.9 finding is now reproducible from the library (`docs/a4_clamp_theory.py`, key `sfa_measure` in `docs/data/a4_clamp_theory.json`): the 8-cycle points agree with the stored c at 0.066 rms (mean ratio 0.97, 0.88–1.05), while 16–32 cycles overshoot (mean ratio 1.62).
- **`povm.spectrometer.recorded_end_uncertain`** (A3.1/A5). The recorded end through `from_spectrometer`, as an `uq.UncertainValue`: the value at the nominal 30 dB and ideal resolution, with two ranges kept apart, the dynamic range from 20 to 40 dB (definition) and a resolution of 0–1 order FWHM (model).
- **`docs/m5e_detection_uncertainty.py`** writes `docs/data/m5e_detection_uncertainty.json` and a generated table (`.md`, `uq.tables`): 48 recorded ends (800 and 1600 nm, BSV and coherent, ideal, Al, Zr and C spectrometers) on the spectra of `docs/m5e_detection.py`. Their 30 dB values equal the stored ones. Examples:

  | Case | Recorded end |
  |---|---|
  | 800 nm BSV, Al | H48, −2/+0 (the filter edge caps it) |
  | 800 nm BSV, ideal | H52, −8/+12 |
  | 1600 nm BSV, Zr | H290 ± 55 (and +11 from the resolution) |
  | 800 nm coherent, ideal | H35, −2/+1 |
- **Tests** (5).
  - CF: the dense comb, with peaks only at odd orders and n² at the peak.
  - The extremum times in the half-cycle table.
  - The stored SFA-measure validation.
  - The uncertain end at the nominal setting equals `recorded_end`, and its range brackets the 20 and 40 dB ends.

## [2.5.9] — 2026-09-27

Pillar A, A4.1: what limits the orbit-level clamp theory, and an end measure that does not depend on the valleys
between harmonics.

- **`semiclassical.sfa.peak_envelope_cutoff`** (new). The −25 dB end measured on the odd-harmonic peak envelope: the plateau level is the median of the peaks (in dB) in the band, and the crossing is interpolated between peaks. The default `spectrum_cutoff` takes the median of the dense, smoothed log spectrum, which includes the valleys between harmonics, so its end moves with the valley depth (a synthetic-comb test shows both behaviours).
- **`casestudies.clamp_factor(..., end_measure="median" | "peak-envelope")`.** The default is unchanged: c = 1.332 at H, 800 nm, 8 cycles, ADK, as stored. The peak-envelope measure gives 1.299 there (−2.5 %).
- **`semiclassical.clamp_theory`.** `clamp_factor_orbit(..., measure="mean" | "peak-envelope")`. The default "mean" is the measure of the 2.5.3 validation.
- **Findings** (`docs/pillarA_status.md`).
  - **Staircase artefact.** The 2.5.3 validation took the end as the last integer order on a 90-point grid, so the model's c was quantized by about ±5 %. With continuous ends on a 240-point grid, the action-phase model's relative spread is 4.4 % (14 points up to 100 cycles; it was 7.2 %), and its mean ratio is 0.80.
  - **Most of the offset is the end measure.** With the SFA's own measure, applied to synthesized dense spectra (half-cycle comb phases at the SFA's spectral spacing), the 8-cycle points agree with the stored c to about 5 % on average (ratios 0.88–1.05). For 16–32 cycles the model's comb is too coherent: its valleys are too deep, and c comes out 1.9–3.2.
  - **A second (long) orbit per half-cycle does not help.** It removes the long-pulse overshoot under the dense measure (ratios 0.94–1.03) but lowers the 8-cycle points (0.82–0.88). It gives the opposite sign to the SFA for the effect of the long orbit at H, 800 nm, 8 cycles, ADK. Under the peak-envelope measure it is worse throughout (relative spread 0.41). It is not added to the library.
  - **Measure robustness of c.** At the point computed, c changes by −2.5 % between the two measures.
- **Round-6 bundle.** R6-7 is added: c with the peak-envelope measure at the 22 stored points up to 300 cycles (single-mode, and the 8-cycle multimode points); 22 tasks, about 70 core-h. The bundle now has 938 tasks and ships this library.
- **Tests.** The peak-envelope end on a synthetic comb (H46, independent of the valley depth, which moves the median measure); the orbit-model measures; the `clamp_factor` option (crosscheck tier: default 1.332, peak envelope 1.299).

## [2.5.8] — 2026-09-27

A correction to 2.5.5, two findings on the orbit-level clamp theory, and R6-6 in the round-6 bundle.

- **Correction (retraction of a 2.5.5 statement).** The paper's collective law s₁/[s₁ + NF(1 − s₁)] (`theory.laws.collective_share`, `qhhg.bsv_continuum.collective_fluctuation_share`) is **exact**, with F the normalized coherent gain |Σⱼ e^{iθⱼ}|²/N².
  - `correlations.collective` uses the pair phase correlation instead, |Σⱼ e^{iθⱼ}|² = N + N(N − 1)F. The two are related by N F_gain = 1 + (N − 1) F_pair.
  - The 2.5.5 entry called the paper's form the NF ≫ 1 limit and compared 0.079 with 0.072 at N = 10, F = 0.5. That comparison mixed the two definitions of F. **The paper's law needs no correction.**
  - The second law is renamed `collective_share_pair`. `correlations.collective.collective_share_pair` is added, with `collective_share_exact` kept as an alias, and `gain_from_pair` converts between the two definitions.
  - Tests: both laws agree under the conversion, and random phases keep the single-emitter share.
- **Clamp theory (A4.1), two diagnostics of the offset of the orbit model** (recorded in `docs/pillarA_status.md`).
  - Weighting the orbit spectra by the hydrogenic recombination element and the acceleration factor, q⁴|d(p_q)|², does not close it: mean ratio 0.80, relative spread 0.12, against 0.81 and 0.072 for the flat plateau.
  - Restricting the library's SFA to short orbits (smooth excursion-time partition) lowers c at H, 800 nm, 8 cycles, ADK from 1.332 to 1.273. That is about 30 % of the way to the orbit model's 1.13, so the long orbit carries part of the offset.
- **Round-6 bundle.** R6-6 is added: c from short orbits only and from long orbits only at the 14 stored single-mode points up to 100 cycles, 28 tasks, about 15 core-h, with a smoke run. The bundle now has 916 tasks and ships this library.

## [2.5.7] — 2026-09-27

The round-6 cluster bundle (all five Pillar A long runs).

- **`open_systems.qed_adapter`.** `TrajectoryResult.conditioned` now also holds `no_sink_rdm` (the photon density matrix conditioned on no ionization) and `n_no_sink`.
- **`cluster_bundle_round6.zip`** (outside the library):
  - `round6_workers.py`: subcommands `r6_1` to `r6_5`, with smoke settings;
  - `make_tasks_round6.py`: 888 array tasks;
  - `slurm_round6_array.sh`, `merge_round6.py`, an environment check, the Claude Code prompt and a report template.
  - All five workers and the merge ran in smoke mode locally.

## [2.5.6] — 2026-09-27

Pillar A, A3.2: open joint electron–field dynamics of the few-mode QED engine.

- **`open_systems.qed_adapter`** (new).
  - `OpenHarmonicQED(qed, kappa).trajectories(n)`: quantum-jump trajectories of `qedhhg.HarmonicModeQED` with two kinds of channel.
    - An ionization sink: the absorbing mask is the no-jump evolution of jumps L_x = √(2W(x)) |sink⟩⟨x|. A sink jump draws the absorption point with weight |ψ(x)|²(1 − mask²) and carries its photon state to the end of the pulse under the photon-only master equation.
    - Harmonic photon loss L_q = √κ_q a_q.
  - Waiting-time unravelling (Dalibard, Castin and Mølmer 1992); the closed engine's symmetric fourth-order step is unchanged.
  - The result holds the averaged two-mode photon density matrix (trace one, including the light that left with the ionized electron), the sink fraction, the photon-loss jump counts and the jump records for conditioning.
  - `photon_master_equation`: the exact photon-only Liouvillian (mode energies and loss).
- **Fix: a fixed phase convention for the model atom's ground state** (`qedhhg.ModelAtom.ground_state`). The largest component is now real and positive. The eigensolver's random start left the sign arbitrary, so two propagations of the same problem differed by a global sign (a raw-state difference of 1.36 in the check case). No observable depends on it: the existing `qedhhg` tests pass unchanged, and no validation record uses the raw state.
- **Finding for A2.2 (positive-P with depletion), in `docs/pillarA_status.md`.** The instantaneous tunnelling rate cannot be continued to positive-P fields. The rate has an essential singularity, exp(−2κ³/(3F)), at F = 0, and where Re E crosses zero the continued field approaches it along the imaginary direction, where the exponential has modulus one. Each zero crossing then adds about 4κ⁵/(E₀ω) to the rate integral, whatever the size of the imaginary part. A cycle-averaged rate, a function of the envelope intensity continued from |α|² to αβ, can be continued for single-mode drivers; it is a different depletion model from the sub-cycle one.
- **Tests** (`tests/test_pillarA_open.py`, 4; one in the crosscheck tier).
  - The phase convention and reproducibility.
  - IC: at κ = 0 the trajectories without a sink jump equal the closed engine's state, and the photon density matrix equals its normalized one (both to 10⁻¹²; 5×10⁻¹⁵ observed).
  - CF: the photon-only master equation thins Fock states binomially (6×10⁻¹⁷).
  - The sink fraction matches the closed engine's absorbed norm within binomial error, and the trace stays one with photon loss.
- **Cluster.** `cluster_round6.md` R6-5 (about 200 core-h): unconditioned against conditioned harmonic statistics, and the effect of collection loss.

## [2.5.5] — 2026-09-27

Pillar A, A2.3: collective emission with a shared quantum driver.

- **`correlations.collective`** (new; exported from `correlations`).
  - `shared_driver_intensity(m, v, weights, n_emitters, F)`: the exact mean intensity of N emitters that share one driver sample, ⟨I⟩ = N E[v] + [N + N(N − 1)F] E|m|². It splits into a coherent part [N + N(N−1)F]|E m|², a shared-driver part [N + N(N−1)F] Var(m) and an intrinsic part N E[v], and gives the fluctuation share.
  - `collective_share_exact`: for a non-fluctuating driver, s₁/[s₁ + (1 + (N − 1)F)(1 − s₁)].
  - `intrinsic_from_share`, `shells_intensity` (regions of a focal volume added in intensity, sharing the driver), and `monte_carlo_emitters` (the explicit N-emitter reference).
- **`theory.laws`.** `collective_share_exact` is registered. The paper's s₁/[s₁ + NF(1 − s₁)] is noted as its NF ≫ 1 form; it gives 0.079 against the exact 0.072 at N = 10, F = 0.5.
- **Tests** (`tests/test_pillarA_collective.py`, 6).
  - IC: the formula against an explicit N-emitter Monte Carlo for N = 2, 5, 8, with a fluctuating driver and random phases (all pulls below 4σ; below 1.7σ observed).
  - CF: the non-fluctuating limits, against the exact law to 10⁻¹² and against the paper's law at NF = 10⁶.
  - The shared part scales as the phase-matching gain (×4 when N doubles at F = 1) and the intrinsic part as N.
  - Shells add in intensity.

## [2.5.4] — 2026-09-27

Pillar A, A2.2: the positive-P route, exact in expectation for normally ordered averages, with the SFA continued to
complex fields.

- **`semiclassical.sfa_complex`** (new): the Lewenstein dipole continued analytically to complex fields.
  - Every factor of X[E] (the hydrogenic element p/(p² + 2I_p)³, A, ∫A, ∫A², the action and the prefactor) is analytic in E. The conjugate on the recombination element of the reference kernel is the identity on the real section and is dropped.
  - The physical dipole continues to d_c[E] = X[E] + conj(X[E*]), with the partner field of the conjugated amplitudes (α, β) → (β*, α*).
  - `continued_spectrum` gives D(Ω)D(−Ω), which equals |D(Ω)|² for real fields.
  - Depletion is not continued (the rate depends on |E|).
- **`qo_core.adapters.sfa_positive_p_functional`.** F(α, β): the continued harmonic intensities at chosen orders, with capability `complex_field`.
- **`phasespace.diagnostics`** (new): `hill_tail_index`, `effective_sample_size`, `half_sample_drift` and `sample_verdict`. The verdicts are "exact", "exact (heavy-tailed; tail index, n_eff)" for 1 ≤ a < 2, and "unreliable" for a < 1 or a half-sample drift above 3σ.
- **Route `positive-p`** (`qhhg.routes`). The canonical positive-P average of a continued functional, in normal order, with the sampling budget and the diagnostics as its validity report. It refuses functionals that do not declare `complex_field`.
- **Tests** (`tests/test_pillarA_positivep.py`, 6).
  - CF: on the real section the continued functional equals the real SFA to 10⁻¹⁰ (10⁻¹² observed), with imaginary part below 10⁻¹².
  - CF: holomorphy in α and in β within 10⁻⁵ (10⁻⁷ observed).
  - CF: the route is exact in expectation for ⟨(βα)²⟩ of squeezed vacuum (3.942 ± 0.039 against 4) and flags its heavy tail.
  - The route refuses non-continued functionals; Hill's estimator recovers Pareto indices; the verdicts behave as stated; an SFA smoke run completes.
- **Cluster.** `cluster_round6.md` R6-4 (about 100 core-h): positive-P against Wigner + Moyal for squeezed-vacuum drivers of the SFA without depletion.

## [2.5.3] — 2026-09-27

Pillar A, A4: the scaling-law registry and an orbit-level theory of the clamp.

- **`theory.laws`** (new). `ScalingLaw` has a formula, documented parameters, a domain it refuses to leave, where it was derived, and the checks that test it; calling it returns an `UncertainValue`, with the law's stated range as a model contribution. Registered laws:
  - `three_step_cutoff` (Keldysh γ < 1) and `quantum_cutoff` (1.32 I_p + 3.17 U_p);
  - `saturation_rate` (w = ln 10 √(πs)/τ), and `depletion_time_clamp` (the closed form, identical to `casestudies.depletion_time_clamp_estimate`);
  - `ordering_error` (k²g⁽ᵏ⁻¹⁾/(g⁽ᵏ⁾n̄), identical to `ensembles.ordering`);
  - `collective_share`, and `certification_ratio` (identical to `casestudies.certification_criterion`);
  - `clamp_level` (domain 0.35–0.7 I_sat, c range 1.2–1.7).
- **`semiclassical.clamp_theory`** (new): an orbit-level model of the clamp.
  - **Each half-cycle:** the classical cutoff orbit (`return_curve`: E_max/U_p = 3.1731, birth 18°, return 252°, curvature c₁ = 4.29, all computed); cutoff order (1.32 I_p + 3.173 U_p)/ω; weight Γ(t_b)P(t_b)P(t_r) under the model's own rate; and an Airy tail of width (κ/2)^{1/3}/ω with κ = c₁U_pω².
  - **Coherence models:** incoherent, coherent, and action-phase (short-orbit dipole phase −β U_p/ω, β rising to 3.2 at the cutoff).
  - **The measure:** BSV shots, the −25 dB end, the level and c as in `casestudies.clamp_factor`.
  - Functions: `half_cycle_emission`, `orbit_spectrum`, `saturation_intensity` (reproduces the stored I_sat within about 1 %), and `clamp_factor_orbit`, which returns c with its model contributions.
- **Validation against the 18 stored single-mode strong-field points** (`docs/a4_clamp_theory.py`, `docs/data/a4_clamp_theory.json`).

  | Model | rms | Mean ratio | Spread | Relative spread after the offset |
  |---|---|---|---|---|
  | incoherent | 0.168 | 0.99 | 0.167 | — |
  | coherent | 0.175 | 0.85 | 0.094 | — |
  | action-phase | 0.196 | 0.81 | 0.058 | 0.072 |

  - The action-phase model reproduces the point-to-point variation of c, including the fall beyond 32 cycles; the closed-form depletion-time argument does not reproduce this variation within a rate family.
  - Its absolute c is systematically low. The plan's target, 5 % rms without calibration, is **not met**; the offset and the spread are reported as model contributions.
- **Tests** (`tests/test_pillarA_theory.py`, 9; the orbit clamp factor is in the crosscheck tier): law limits and agreement with the library functions; domains; the classical return curve; the half-cycle table; the stored validation.

## [2.5.2] — 2026-09-27

Pillar A, A5.2–A5.3: propagation, certification hook, generated tables and the guard of the number generator.

- **`uq.propagate`.**
  - `jacobian`: central differences with one Richardson level.
  - `propagate_linear`: first order, √(J C Jᵀ) as one contribution.
  - `propagate_sampling`: empirical mean and central interval of the given coverage, asymmetric for skewed outputs.
- **`uq.certify(run, observable, parameter, schedule, tolerance)`.** Runs any computation along a schedule of a numerical parameter until its scalar observable converges, and returns the finest result and the certificate. It is the hook for node numbers, samples per cycle, grids and time steps, without changing their signatures.
- **`uq.tables`.**
  - `budget_rows` and `budget_table` (Markdown or LaTeX rows): the value, the combined statistical and numerical interval, the dominant contribution, and every model or definition contribution as its own range (never combined).
  - `require_certified`: refuses an uncertified value (`UncertifiedValueError`) or relabels it "(unconverged)".
- **Tests** (`tests/test_pillarA_uq.py`, 5).
  - Linear propagation is exact.
  - The first-order propagation of a quadratic misses exactly 2σ⁴.
  - Sampled intervals have their coverage.
  - Certification converges or flags an exhausted schedule.
  - Tables keep model ranges apart, and the guard refuses a 16-node value whose 24-node partner differs.

## [2.5.1] — 2026-09-27

Pillar A, A3.1: detector POVMs attached to observables.

- **`povm.counting`** (new; re-exported from `povm` and `povm.adapters`).
  - `from_electron_counter(n_max, efficiency, multi_hit, dark_mean)`: a counting POVM on arriving-number distributions. It applies binomial efficiency (pre-channel); pile-up, with each of N particles counted with probability 1/(1 + (N − 1)/N_d), as the multi-hit model of `expdata.electron_statistics` (the form of a non-paralyzable dead time, N_d = T/τ); and Poisson dark counts.
  - `multi_hit_matrix`, `count_moments` (mean, variance, Fano, excess kurtosis), and `excess_kurtosis_of(povm, input)`.
- **`povm.spectrometer`.** `SpectrometerDetector` / `from_spectrometer`: response, Gaussian resolution (FWHM in orders), saturation, dynamic-range floor, and the recorded end.
- **Detector paths.**
  - `expdata.electron_statistics.fano_factor_model(..., detector=POVM)`: the counting POVM replaces the inline pile-up model, with the same numbers for the same N_d (relative 1.1×10⁻⁷ at the fitted Heimerl parameters). An arriving-number tail beyond the detector's range is lumped into its top bin, where pile-up detection is saturated, and the function refuses when that tail exceeds 10⁻⁶.
  - `casestudies.certification_criterion(..., noise_povm=..., noise_input=...)` takes the noise kurtosis from a stated detector, reported as `noise_kurtosis_source`.
- **Correction: no truncation in the multi-hit model.** The inline model summed the arriving-number distribution only to N = 400. The full mixture is now accumulated over each Poisson component's ±12√λ window (`_mixed_poisson_pmf`), which is exact to 10⁻³⁰ and fast for long tails.
  - At the measured Heimerl means the change is at most 0.026 in a Fano factor.
  - The multi-hit fit moves from χ² = 5.87 (p = 0.209, N_d = 145.4, M = 8.58) to χ² = 5.83 (p = 0.212, N_d = 143.5, M = 8.56).
- **Tests.** `tests/test_pillarA_detectors.py` (7):
  - CF/IC: efficiency thinning equals the Gaussian loss channel for squeezed and displaced squeezed states, against The Walrus, to 10⁻¹².
  - CF: the pile-up kernel gives the binomial moments.
  - CF: dark counts have excess kurtosis 1/λ, and the certification budget through the detector equals the scalar one.
  - RD (crosscheck tier): the Heimerl multi-hit χ² is identical through the detector path.
  - The range check, and the spectrometer detector (conservation under resolution, recorded end, saturation).

## [2.5.0] — 2026-09-27

Pillar A, stage 2: the A0 foundations and the A1 core of the theory core are complete (the 2.5.0 milestone of the
plan).

- **Variance-reduced sampling** (`phasespace.GaussianState`).
  - `stratified_sample`: Latin hypercube in whitened coordinates. It is unbiased and never worse than plain Monte Carlo by more than n/(n−1) (Owen 1997); the spread for the BSV intensity falls about sevenfold.
  - `importance_sample`: a widened Gaussian with self-normalized weights and the effective sample size; the spread of a tail-dominated moment falls about 2.6-fold.
  - `theory.expansion.normal_order_average` takes `method="stratified"` or `"importance"`, with a delta-method error estimate (conservative for Latin hypercube). The truncation subset is drawn by weight.
- **`theory.harmonic_state`** (A1.2): `harmonic_mixture` and `HarmonicMixture`. To first order in the coupling, ρ_h = ∫ P(α) |G(α)⟩⟨G(α)|.
  - `"P"` decomposition: coherent components.
  - `"W"` and `"Q"` decompositions: each sample's linearization subtracts the mapped vacuum cell, 1/2 I − 2 A Σ_vac Aᵀ, which is the local Moyal conversion to normal order. `local_correction=False` gives the plain truncated-Wigner mixture.
  - Outputs: total covariance, photon numbers, squeezing in dB, two-mode entanglement (the covariance PPT criterion, valid for any state, and the log-negativity of the Gaussian reference, by Simon's closed form), and export to `nongaussian.MultimodeLCoG`. Unphysical components are counted.
- **Exact reference for quantum drivers** (A0). In `qo_core.adapters`:
  - `QEDSemiclassicalResponse`: the electron of a `qedhhg.SingleModeQED` problem driven by the classical field of an amplitude, with 2ε α₀ = √(2ω)λα₀ exactly;
  - `qed_phase_space`: the driver as a displaced squeezed state;
  - `qed_exact_amplitudes`: harmonic amplitudes of the exact grid dipole.
- **Step rule for noisy derivatives** (A1.3). `theory.expansion.noise_level` estimates the noise from a finite-difference table (Hamming); `balanced_step` gives h = (48 ε/|f⁽⁴⁾|)^{1/4}.
- **Fields.** `FieldMap.field_fn` carries the shot's `peak_amplitude`, so `MediumResponse` passes the same amplitude as legacy calls.
- **Tests** (10 new, 36 in `tests/test_pillarA_core.py`).
  - Variance-reduced samplers are unbiased; Latin hypercube cuts the BSV-intensity spread below 0.4 of Monte Carlo.
  - CF: the beam-splitter closed form |c|²Σ_driver + (1 − |c|²)/2 holds to 10⁻¹² for coherent, squeezed and thermal drivers from W, Q and P samples; plain truncated Wigner is off by |c|²/2 exactly.
  - CF: the entanglement of split squeezed vacuum agrees with `qhhg.entangled_xuv`.
  - IC: one component at the mean of a bright displaced squeezed driver reproduces the linear term of `qhhg.fluctuation_operator` within 10⁻⁴, the limit of the legacy stencil.
  - Step rule: the noise level is recovered within a factor 2.5, and the balanced step cuts the derivative error more than tenfold.
  - The QED adapter maps amplitudes onto the reference field exactly.

## [2.4.52] — 2026-09-27

Pillar A, stage 1: the theory core's foundations (A0), the phase-space expansion engine (A1 core) and the uncertainty
types (A5.1–A5.2). Behaviour-preserving for every existing entry point.

- **`uq`** (new; infrastructure).
  - `Contribution` (kinds: statistical, numerical, model, definition; asymmetric intervals) and `Budget`. Statistical and numerical contributions combine in quadrature or linearly; model and definition contributions are kept as ranges.
  - `Certificate`, `UncertainValue`, and `converge(f, parameter, schedule, tolerance)`.
  - `results.Result` gains keyword-only `uncertainty` and `certificates`, so the positional order of the subclasses is unchanged.
- **`qo_core`** (new; layer 1).
  - The `ResponseModel` and `PhaseSpaceState` protocols.
  - `FieldMap`: amplitudes in photon units → field E = 2 Re Σ α_k ε_k u_k(t) e^{−i(ωt+φ)}, with the complex positive-P field for (α, β).
  - `ResponseBatch`, `ValidityReport`, `RouteResult`, and the route registry.
  - Adapters: `MediumResponse` (`GasJet`, `TDSEAtom1D`, any medium with `response(..., field_fn=...)`), `SFAResponse` (calls the layer-0 SFA directly, identical to `GasJet`), and `amplitude_functional`.
- **`phasespace`** (new; layer 1). Multimode `GaussianState` from the normally ordered moments (μ, N, M), with:
  - P, W and Q covariances (+1/4 and +1/2 per real component), and positivity tests;
  - samplers for P (when positive), W, Q and the canonical positive-P (γ ~ Q, δ ~ CN(0, 1), α = γ + δ, β = (γ − δ)*);
  - Gauss–Hermite quadrature, and exact Wick moments ⟨a†^m a^n⟩;
  - constructors: coherent, squeezed vacuum, displaced squeezed, thermal, product.
- **`theory.expansion`** (new). The Moyal engine: ⟨:F:⟩ = Σ_m (c^m/m!) ⟨Δ^m F⟩_rep with c = −1/2 (W) or −1 (Q).
  - Batched central differences with Richardson extrapolation (h, h/2, h/4) and error estimates, the mode Laplacian and its powers.
  - `normal_order_average`: Monte Carlo or quadrature, with the next term as the truncation estimate, and statistical, finite-difference and truncation contributions.
  - `local_jacobians` (J = ∂G/∂α, L = ∂G/∂α*), and `central_2d` (the legacy stencil).
- **Drivers.** `Driver.phase_space(mean_E0, omega, n_cycles, nbar, cep)`:
  - coherent;
  - BSV with M modes: squeezed vacuum per mode on the trajectory level's temporal modes, or thermal per mode for a twin-beam arm;
  - thermal, and amplitude- or phase-squeezed.
- **Routes** (`qhhg.routes`).
  - The legacy routes are registered unchanged: `ensemble-intensity`, `ensemble-trajectory`, `fluctuation-operator`, `ensemble-fixed-amplitude`, `fock-sfa`.
  - New: `wigner+moyal` and `husimi+moyal` (normal order, with budget and validity report), `run_route`, and `route_report`, which recommends from computed truncation ratios.
- **Refactors** (behaviour-preserving, verified against recorded baselines).
  - `qhhg.fluctuation_operator.response_derivatives` delegates to `theory.expansion.central_2d` (bit-identical).
  - `qhhg.hierarchy.hierarchy_report` runs through the registry (identical outputs).
- **`plugins`.** `ResponseModelProtocol` and `RouteProtocol`.
- **Architecture.** `phasespace` and `qo_core` are in layer 1 and `uq` is infrastructure; no new upward edges.
- **Tests: `tests/test_pillarA_core.py`** (26).
  - CF: the Husimi series of k-photon observables of BSV terminates and is exact (10⁻¹², 10⁻¹¹, 10⁻⁹ for k = 1, 2, 3: the rounding floor of nested differences).
  - CF: the first Husimi correction equals k²⟨|α|^{2(k−1)}⟩_Q.
  - CF: Wigner + Moyal is exact for polynomials of thermal light, and within twice its truncation estimate of the P average for a smooth threshold observable.
  - CF: coherent corrections converge to F(α₀).
  - Positive-P moments of squeezed vacuum and displaced squeezed states lie within 4.5σ of the Wick values.
  - Gauss–Hermite quadrature is exact; local Jacobians are exact for analytic functionals.
  - Driver states, the registry and the protocol.
- **First result (preview, 8 shots).** For bright single-mode BSV (n̄ = 10¹²) driving the SFA with ADK depletion at 0.5 I_sat, the first normal-order correction to the harmonic intensities H11–H71 is 2–7×10⁻¹⁰ of the classical (Wigner) average, with truncation ratio ~10⁻¹⁸. Production statistics are in `cluster_round6.md`.

## [2.4.51] — 2026-09-27

Round-5 cluster results (C0–C3) and the pulse length of the trajectory and amplitude levels.

- **Pulse length (fix).** `run_experiment` took a default of 10 cycles for the waveforms it builds at the trajectory and amplitude levels, while `GasJet` integrates over the SFA's 8. Without `n_cycles`, a 10-cycle envelope was therefore cut at 8 cycles.
  - It now takes the medium's own default (`_medium_default_cycles`; `GasJet.default_n_cycles = 8.0`; the solids keep 10).
  - The intensity level and every validation record are unchanged (they run at the intensity level).
  - Regression test: one mode at the trajectory level equals the intensity level without `n_cycles`.
- **C0: the round-3 multimode scan with the medium's pulse** (`docs/data/round5_cluster/`).

  | Rates | c for M = 2 / 4 / 10 | R |
  |---|---|---|
  | ADK | 1.33 / 1.29 / 1.05 | 0.32–0.87 |
  | exact + PPT | 1.39 / 1.36 / 1.10 | 0.69–1.28 |

  - The trajectory band is c = 1.0–1.4.
  - The intensity level understates the ends at 0.35 I_sat by up to 13 (ADK) and 20 (PPT) orders.
  - The level comparison (`docs/m3_ensemble_levels.py`) is recomputed: one mode gives H77.4 at both levels.
- **C2: Schmidt weights of a double-Gaussian source.** K = 2, 4, 10 at low gain, and K = 4 at gain 2.76 (K_eff 2).
  They give c within 0.04 of equal weights at the same K_eff; the K = 4 source at high gain matches two equal modes.
- **1600 nm single-atom grid.** Extended to 47 points up to 2.6×10¹⁵ W/cm², dense across the depleted tail; the 24-point grid is kept as `m4_grid_ar1600_24pt.npz`.
  - The 24-point grid gave strong shots the 6×10¹⁴ spectrum. This explains acceptance A2 of round 5 (H401.0 against H386.1 with 96 exact shots); on the 47-point grid the same shots give H390.8.
  - New reproducible script `docs/m1e_experiment_facing.py`.
  - Experiment-facing values: one mode H373–405, c = 1.38, R = 0.35; 1.52 modes (equal or Kern weights) H365–392, c = 1.32, R = 0.30.
  - Source statistics at 1600 nm: c = 1.20–1.38; equal and geometric weights agree at the same K_eff.
  - Focusing: emitted BSV ends H345–391. Detection: carbon caps them at H310–370.
- **C1: Kern weights at the trajectory level (1600 nm).** Envelope modes H376–409, c = 1.39, R = 0.35; Hermite–Gaussian modes c = 1.33 with their own I_sat of 2.72×10¹⁴. About 10 orders above the intensity level.
- **C3: CEP ensembles at 1600 nm** (24-point grid). c = 1.35–1.52 (one mode) and 1.29–1.37 (1.52 modes) over fixed
  phases; uniform CEP 1.41 and 1.34, R 0.28–0.29.
- **Documents.**
  - Abstract: H370–390, c = 1.2–1.4 at 1600 nm.
  - Sec. III A (multimode, Schmidt weights, experiment-facing, source statistics) and Table III.
  - Fig. 2(c): trajectory rows and 1600 nm stars.

## [2.4.50] — 2026-09-26

Detection model for the recorded end (fifth review, M5).

- **`povm.spectrometer`** (new; exported from `povm`):
  - representative filters `filter_transmission` (Al 17–72.7 eV, Zr about 60–180 eV, C about 110–284 eV; sharp absorption edges, about −35 dB beyond them for the standard thicknesses);
  - `grating_efficiency` (flat-field, log-normal around a peak energy) and `ccd_quantum_efficiency`;
  - `SpectrometerResponse` (their product; any callables accepted, for measured curves);
  - `recorded_end` (highest order within a dynamic range of the brightest recorded order, from H11).

  Tests in `tests/test_spectrometer_response.py`.
- **`docs/m5e_detection.py`** → `docs/data/m5e_detection.json`: emitted and recorded ends for the focused geometries.
- **800 nm.**
  - Aluminium caps the BSV end at H46–48 (72.7 eV edge) and passes the coherent end (H25–45).
  - Zirconium records the BSV end (H56–79), but not the coherent ends below 60 eV.
  - The extension is recorded with both filters.
- **1600 nm.**
  - The coherent ends (H116–205) lie in the Zr window.
  - The BSV ends (H345–401) reach the carbon K edge (284 eV, H366), which caps them at H338–369; Zr cuts them near 180 eV.
  - No single filter passes both.
- **Documents.**
  - The abstract ("remain in the emitted spectrum ... recording them takes two filter windows").
  - Sec. V: the emitted versus recorded ends; the experiment-facing sentence with the filter windows.
  - Table III: emitted end, H46–48 behind Al, filter windows.

## [2.4.49] — 2026-09-26

Focusing geometry and spatial modes (fifth review, M4).

- **`propagation.macroscopic_bsv.focused_spectrum`** (new). A medium of length L centred at z_c in a Gaussian focus. Each harmonic builds up coherently along lines of fixed radius with:
  - the local intensity I(r, z);
  - neutral and plasma dispersion at the local ionization;
  - the Gouy phase (q − 1)/z_R;
  - the short-trajectory dipole phase −α_q dI/dz (scaled as λ³ from 800 nm);
  - absorption.

  Lines and shots add in intensity. `spatial_modes` K_s gives the speckled focus at a fixed photon number. Tests: the thin-target limit and the Gouy mismatch of a long medium.
- **`docs/m4e_focusing.py`** (new 800 nm grids for the s-state ADK and per-orbital rates; `docs/data/m4e_focusing.json`).
- **800 nm observability** (30 µm waist, z_R = 3.5 mm, 1 mm jet). The recorded end with closed-shell rates is H54–59 at the focus and H49–57 at z_R/2 after it (10 mbar), against H27–43 coherent: 16–26 orders observable (thin-target limit 8–33), and 16–65 across the three rate models. Dynamic range 20–40 dB: −4/+17.
- **Experiment-facing geometry** (4 µm waist, z_R = 31 µm). A 60 µm medium at 170 mbar records H345–401 against H114–205 coherent. At a fixed photon number, 3 spatial modes give H179–314 and 10 give H85–117. The thin-target 1 mm values (H192–198) describe a medium 30 Rayleigh ranges long.
- **Documents.**
  - The abstract (1 mm jet at the focus, with the Gouy and dipole phases; generated ranges 16–26 and 16–65) and Sec. V, rewritten for the focused model.
  - The experiment-facing sentence, Table III (recorded end H49–59, −4/+17), and Fig. 4 (focused jets) and its caption.

## [2.4.48] — 2026-09-26

Carrier-envelope phase (fifth review, M3).

- **CEP parameter.** `semiclassical.sfa.sfa_dipole_response` and `sfa_dipole_spectrum` take `cep` (the carrier phase at the envelope peak; default 0, results unchanged). A test checks that CEP + π leaves an atom's spectrum unchanged, so for inversion-symmetric atoms the BSV sign flip of the amplitude level adds nothing to a fixed CEP.
- **`docs/m3e_cep.py`.** Model-case grids at CEP π/4, π/2, 3π/4 (hydrogen, 800 nm, 8 cycles, ADK and exact + PPT; CEP 0 from the M2 grids), a 1600 nm single-shot check, and the analysis (`docs/data/m3e_cep.json`, `m3e_check_ar1600_cep.json`).
- **Results.**

  | Rates | c at fixed CEP 0 / π/4 / π/2 / 3π/4 | c, uniform CEP | R, fixed CEPs | R, uniform |
  |---|---|---|---|---|
  | ADK | 1.38 / 1.31 / 1.44 / 1.41 | 1.37 | 0.18–0.76 | 0.36 |
  | exact + PPT | 1.53 / 1.49 / 1.53 / 1.48 | 1.48 | 0.12–0.95 | 0.71 |

  - Ends change by up to 5 (ADK) and 10 (PPT) orders between phases.
  - 1600 nm, 13 cycles: single-shot ends at CEP 0 and π/2 agree within 0.8 order up to 1.3 I_sat and differ by 26 orders at 1.9 I_sat (depleted on the rising edge).
- **Documents.**
- **Pending.** The ensemble over a full CEP grid at 1600 nm is `cluster_round5.md` C3.

## [2.4.47] — 2026-09-26

Source statistics (fifth review, M2).

- **`bsv_source.statistics`** (new; exported from `bsv_source`):
  - `geometric_weights(k_eff)` and `effective_mode_number`;
  - `intensity_samples(mean, k_eff, weights="equal"|"geometric"|vector, g2=None)`, with a generalized chi-square law for unequal Schmidt weights;
  - `saturate` and `saturation_scale_for_g2`: mean-field pump-depletion saturation I_s tanh(I/I_s) at fixed mean, for a target g2;
  - `g2_of`, and `grid_weights` for ensembles on a single-atom intensity grid.

  Tests in `tests/test_bsv_source_statistics.py`.
- **`docs/m2e_source_statistics.py`.** Ends, level, c and R under seven laws at fixed mean: one mode; saturated to g2 = 2.5 and 2.0; K_eff = 1.5 and 3 with equal and geometric weights. Cases: the model case (hydrogen, 800 nm, 8 cycles, ADK and exact + PPT, new 30-point grids `docs/data/m2e_grid_h800_*.npz`) and the experiment-facing case (argon, 1600 nm). Results in `docs/data/m2e_source_statistics.json`.
- **Results.**

  | Case | c across the laws | R across the laws |
  |---|---|---|
  | Model case, ADK | 1.16–1.38 | 0.26–0.87 |
  | Model case, exact + PPT | 1.23–1.53 | 0.30–1.70 |
  | Experiment-facing | 1.23–1.52 | 0.11–0.97 |

  - Saturation to g2 = 2, or three modes, lowers c by 0.15–0.30 and changes R by up to 0.9.
  - Mild saturation (g2 = 2.5) changes c by at most 0.13.
  - At 1.5 modes, geometric weights (first mode 80 %) stay within 0.06 of single-mode BSV.
- **Documents.**
  - Abstract: experiment-facing c = 1.2–1.5 depending on the source statistics.
  - Sec. III A: a sentence on the source statistics.
  - Table III: a source-statistics contribution (c to −0.3, R to +0.9).

## [2.4.46] — 2026-09-26

Minor points of the fifth review (BSV and HHG).

- **Abstract.** It separates what experiments show (BSV drives HHG and photoemission) from what theory predicts (squeezed, entangled or cat-state harmonics and drivers).
- **Source conditions.** Stated for the headline numbers: the Fig. 2 caption (single-mode BSV, g2 = 3, fixed carrier-envelope phase unless stated), the 800 nm model case in Sec. III A, and the experiment-facing case.
- **Modes and definitions.**
  - The trajectory-level multimode values are stated to use envelope-weighted temporal modes.
  - "Single-mode BSV" is defined in Sec.
- **Importance-stratified strong-field ensembles.** 16 strata, two replicas (`docs/data/m7_importance_sfa.json`): c changes by at most 0.02 (ADK 1.31 against 1.33, exact + PPT 1.49 against 1.47), R by up to 0.24 (quadrature uncertainty ±0.25). The flatness sentence says "below 0.3" for the steep rates, and Table III lists the quadrature contribution.
- **The Heimerl source** is named as multimode (M ≈ 9–10) in Sec.
- **Environment.** The repository URL and archived DOI remain with the authors.

## [2.4.45] — 2026-09-26

Experiment-facing results anchored in sources of demonstrated brightness.

- **Model case.** 800 nm, 8 cycles, single-mode BSV at fixed CEP. It needs 5×10¹³–1.5×10¹⁴ photons per pulse at a 30 µm waist (53–72 % of shots above 2×10¹³), beyond demonstrated sources. It is labelled as such in the abstract and Sec. III A.
- **Experiment-facing case.** Argon, 1600 nm, 13 cycles (25.3 fs), closed-shell p rates with PPT. Means of 0.35–0.7 I_sat need 2.7–9.7×10¹² photons at 3–4 µm waists (0.7–15 % of shots above 2×10¹³). At the intensity level (60,000 quantiles, `docs/data/m1e_experiment_facing.json`):
  - single-mode BSV (g2 = 3): ends H394/401/404, c = 1.52, R = 0.11;
  - 1.52 effective modes (Kern et al.): H357/396/403, c = 1.36, R = 0.50.

  The capped weakest grid point (1×10¹³ W/cm², end at the top of the range) is left out of the single-atom curve.
- **Documents.**
  - Abstract: c = 1.2–1.7 "for single-mode BSV", plus a sentence on sources of demonstrated brightness (c = 1.36–1.52), and the jet statement tied to an idealized 800 nm source.
  - Fig. 2(c): a star-marked experiment-facing row.
  - Table III: c = 1.52 and 1.36 for the experiment-facing case.
- **Pending.** The trajectory-level experiment-facing values with the source's Schmidt modes are in `cluster_round5.md`.

## [2.4.44] — 2026-09-26

The observability claim with its rate-model range.

- **Argon with the s-state ADK form.** Observability recomputed (1 mm, peak plasma): extension 6–23 orders at 10 mbar and 29–39 at 1 mbar (`docs/data/m5_observability_adk_s.json`). The per-orbital p-shell results are stored as `m5_observability_pptp_per_orbital.json` (8–19, 25–39); closed shell 8–19, 22–33.
- **Range across the three argon rate models:** 6 to 39 orders. All three give flat 8-cycle clamps (R = 0.03, −0.01, 0.00). None is anchored in 3D for argon, while hydrogen's 3D-closest rates are not flat (R = 0.95).
- **Documents.**
  - Abstract: "8 to 33 orders … with the rates of the closed p shell, and 6 to 39 across three argon rate models not yet anchored in three dimensions".
  - Sec. V: the range across models, their flatness and the missing 3D reference.
  - Table III: value and model-form entries.
- **Pending.** The argon 3D anchor is `cluster_round4.md` B2.

## [2.4.43] — 2026-09-26

Consistency.

- **Driver statistics.** "c is set by the atom and the pulse, not by the driver's statistics" now reads "set mainly by the atom and the pulse, and weakly by the driver's statistics (1.1–1.4 for two to ten modes against 1.33 and 1.47 for one)".
- **Multimode ceiling.** "Multimode BSV meets the same ceiling" now reads "reaches levels near the single-mode ones, with a less flat end (R = 0.38–0.84 with ADK, 0.67–1.09 with PPT)".

## [2.4.42] — 2026-09-26

A response without depletion, stated as what it is.

- **R2(i).** Leaving depletion out is an error of the response model, not of the averaging over the quantum driver. The BSV average of such a response has no converged ensemble end: it lies 49, 69, 102, 128 and 146 orders beyond the depleted end at 12–192 nodes, growing until the top of the computed range. No magnitude is quoted for it.
- **Where it changed.** The abstract (the averaging list no longer contains depletion; "a response without depletion
  has no converged ensemble end"); Sec.

## [2.4.41] — 2026-09-26

One definition of the clamp level for all models.

- **Level definition.** The level is the mean of the ensemble −25 dB ends at 0.35 and 0.5 I_sat, means every model and 3D hydrogen reach. 3D and 1D ends are interpolated from their computed means. For xenon with closed-shell rates, where the plateau band at 0.35 I_sat is degenerate, the end at 0.5 I_sat is used.
  - `casestudies.clamp_factor(level_means=(0.35, 0.5))` returns `level_definition` and `flatness`.
  - The former level (0.35–0.7 I_sat) is kept as `c_035_070` / `c90_035_070`.
- **New values.**

  | Case | c |
  |---|---|
  | Single-mode models | 1.18–1.67 (band 1.2–1.7, formerly 1.2–1.8) |
  | 3D hydrogen | 1.26 (1.26–1.30 for 24–48 nodes, 1.33 with 16; level H91–93) |
  | 1D atom | 1.41 |
  | H, ADK, 8 cycles | 1.33 |
  | H, exact + PPT, 8 cycles | 1.47 |
  | Ar, Xe with ADK | 1.30, 1.28 |
  | ADK at 16 / 32 / 100 / 300 / 1000 cycles | 1.50, 1.50, 1.46, 1.31, 1.18 |
  | ADK at 1600 nm | 1.47 |
  | Exact rates + PPT (Ar, Xe, 16 / 32 / 100 / 300 / 1000 cycles, 1600 nm) | 1.34, 1.25, 1.59, 1.67, 1.63, 1.57, 1.37, 1.48 |
  | Trajectory level, M = 2 / 4 / 10 | 1.31, 1.27, 1.13 (ADK); 1.37, 1.34, 1.20 (PPT) |

  - The shift from the former definition is up to −0.14 where the end rises and ≤ 0.03 where it is flat.
  - c50 is now 1.5–2.5.
  - The depletion-time argument agrees within 12 % rms (at most 23 %, hydrogen with PPT at 8 cycles, whose end is not flat).
  - The registered long-pulse predictions are scored under the definition in use when they were made (check unchanged); under the common definition they agree within 18 %.
- **Data.** `docs/data/m2_common_level.json`; `r1_universality.json`, `m1c_clamp_factor.json`, `tdse3d_hydrogen.json` (levels and c per node number), `clamp_long_pulses.json` (`c_common`), `m4_experiment_set.json` (c = 1.56 under both definitions).
- **Documents.** The level definition in Sec. III A; every c value; the band; Table III (the level over 0.35–0.7
  I_sat: up to +0.14); the Fig. 2 caption.

## [2.4.40] — 2026-09-26

What "clamp" means, and whether hydrogen and 3D show it.

- **`casestudies.clamp_flatness(ensemble, x1=0.35, x2=0.7)`.** Flatness R, the rise of the ensemble −25 dB end over the rise of the coherent end, with classes: clamped (R < 0.3), partial (0.3–0.7), not clamped (> 0.7). It replaces the flag "spread/level ≤ 12 %", which passed rising ensembles with high levels. R is stored for every point in `docs/data/r1_universality.json` and `docs/data/m1d_flatness.json`.
- **Results.**
  - At 8 cycles: R ≤ 0.07 for H, Ar and Xe with ADK and for Ar and Xe with p-shell rates + PPT; R = 0.95 for hydrogen with exact rates + PPT.
  - Hydrogen with exact rates + PPT: 0.53–1.04 up to 300 cycles, 0.34 at 1 ps. ADK beyond 8 cycles: 0.14–0.43.
  - 3D hydrogen: 0.66, 0.90, 1.14 with 24, 32, 48 nodes (single ends not converged, but no node number gives a flat end).
  - Multimode at the trajectory level: 0.38–0.84 (ADK), 0.67–1.09 (PPT).
  - At 8 cycles, flatness goes with the ground state left at the peak of shots of 2 I_sat: 10⁻⁶–2×10⁻⁴ for the flat cases against 4.4×10⁻³ for hydrogen with PPT.
  - Two single-atom predictors fail across all points: the slope of the single-atom end above saturation (correlation 0.37) and the surviving population (0.2).
- **Documents.**
  - Abstract: depletion *bounds* the extension; the level scales as N₋₂₅(c I_sat); the end is flat for steep rates and rises for the shallow rates of hydrogen and in 3D; two reproduced datasets named.
  - Sec. III A: a flatness paragraph, and the "established" sentence restated.
  - Fig. 2(c): open symbols mark R ≥ 0.3.
- **Checks.** The 3D node-stability check reports R per node number.
- **Pending.** The converged 3D slope (importance sampling, a mean at 0.7 I_sat) is `cluster_round4.md` B1, about 540 core-h.

## [2.4.39] — 2026-09-26

Minor points of the fourth review.

- **Seven-quanta grid study.** R = 1.110, 1.182, 1.206, 1.223 at grid spacings 0.15, 0.10, 0.075, 0.05. The approach is second order, the extrapolated limit is 1.237, and the value at 0.05 is within 1 % (`docs/data/m7_qed_grid.json`).
- **Undefined ends.** `casestudies.clamp_factor` returns an undefined end (NaN, `defined: False`) when N_c of the mean is below 13, where the plateau band H11–N_c is degenerate, and leaves it out of the clamp level. Stored points are flagged the same way: xenon and the 300- and 1000-cycle points at 0.2 I_sat.
- **Data labels.** The per-orbital p-shell files (`*_pptp1.json`) carry their own label and a note that the closed-shell point supersedes them.
- **Figures.** Fig. 2(c) shows nine cases at 6 pt, with the legend clear of the data. The 3D bars are labelled as node
  spread in the legend.
- **Text.**

## [2.4.38] — 2026-09-26

Round-3 cluster results (Della, 2026-09-25/26; `docs/data/round3_cluster/cluster_results_round3.md`) and the final round-2 check.

- **Time step at the strongest 3D node (round 2, B0).** Δt 0.0025 at 1.336×10¹⁵ W/cm² leaves the end unchanged (H167.07) and moves the depletion by 1.4×10⁻⁷ relative, confirming Δt 0.005 above 1.2×10¹⁵. The round-2 report is final (`docs/data/round2_cluster`).
- **Trajectory-level multimode BSV (B1; SFA, 8 cycles, 384 waveforms × 4 seeds).**
  - Acceptance reproduces the stored four-mode values exactly.
  - c for M = 2, 4, 10: 1.348, 1.307, 1.203 (ADK) and 1.435, 1.398, 1.293 (exact + PPT), against 1.33, 1.18, 0.96 and 1.35, 1.22, 1.05 at the intensity level.
  - At 0.35 I_sat the trajectory level lies 1–14 (ADK) and 5–23 (PPT) orders above the intensity level; at 0.7 I_sat the two agree within 5–6.
  - Fig. 2(c) now shows the trajectory level for M > 1.
- **1000 cycles with exact rates + PPT (B2).**
  - I_sat 1.0564×10¹⁴ (predicted 1.05, within 0.6 %).
  - c = 1.406 [1.283, 1.688] (depletion-time prediction 1.48, within 5 %); level H40.4, flat within 2.0 orders.
  - With PPT, c falls 1.77 → 1.66 → 1.41 from 100 to 1000 cycles, as with ADK.
- **3D hydrogen with 32 and 48 nodes (B3).**
  - Ends at 1.5 / 2.0 / 2.5×10¹⁴: 89.5 / 86.2 / 101.7 (32 nodes) and 80.1 / 95.6 / 95.6 (48 nodes).
  - Across 16–48 nodes each end spreads by 13.0, 10.1 and 6.9 orders without converging.
  - The level (H94.9, 90.7, 92.5, 90.4) and c (1.33, 1.26, 1.29, 1.26) are stable for 24–48 nodes.
  - The rise over 0.31–0.52 I_sat (9.0, 12.2, 15.5 against 13.6 coherent) is not resolved.
  - The convergence pair at 1.64×10¹⁵ passes (depletion; the end is at the top of the computed range).
- **Library.**
  - `tdse3d_hydrogen.json`: 32- and 48-node ensembles, node table, levels and c per node number.
  - Check `the_clamp_holds_for_3d_hydrogen` replaced by `the_3d_level_is_node_stable`: extension > 40, level within 3 orders and c within 1.2–1.35 for 24–48 nodes, with the unresolved slope stated.
  - `the_depletion_time_argument_gives_c` adds 1000 cycles with PPT (1.48 against 1.41; largest deviation 12 %).
  - `clamp_long_pulses.json` gains the PPT 1 ps point.
  - The trajectory worker gains `--mean-wcm2` and `--ppc`.
- **Documents.** Sec.

## [2.4.37] — 2026-09-25

Round-2 cluster results (Della, 2026-09-25; `docs/data/round2_cluster/cluster_results_round2.md`).

- **Long pulses (B1; hydrogen, 800 nm).** c with ADK:

  | Cycles | 8 | 16 | 32 | 100 | 300 | 1000 (1 ps) |
  |---|---|---|---|---|---|---|
  | c | 1.343 | 1.495 | 1.548 | 1.544 | 1.387 | 1.239 |
  | I_sat (10¹⁴ W/cm²) | | | | 1.786 | 1.435 | 1.146 |
  | Level | | | | H48.1 | H43.8 | H39.7 |

  - The clamp is flat within 2.0–3.4 orders.
  - Exact rates + PPT: 1.767 (100 cycles), 1.658 (300 cycles), spreads 8.4 and 6.1.
  - Two-mode BSV at 100 cycles: 1.246. 24 against 16 nodes at 100 cycles: ends within 0.1, c +0.009.
  - The band for c becomes 1.2–1.8. c peaks at 32–100 cycles and falls for longer pulses.
- **Depletion-time argument, predicted before these runs:** 1.46 / 1.43 / 1.39 (ADK) and 1.60 / 1.54 (PPT) at 100 / 300 / 1000 cycles, within 12% of the measured values; I_sat from the survival alone within 2%.
- **3D hydrogen with 24 nodes (B2).**
  - Ends H85.8 / 91.3 / 94.8 at 0.31 / 0.42 / 0.52 I_sat, against 93.1 / 96.3 / 95.2 with 16 nodes, which were not converged inside the clamp regime.
  - The ends rise 9.0 orders against 13.6 for coherent light.
  - Level H90.7 (was 94.9); c = 1.26 (1.18–1.33; was 1.33).
  - The strongest node (1.34e15 W/cm²) uses l_max 200 and dt 0.005 (0.125-order change from dt 0.01). A dt 0.0025 check is still running.
- **Undepleted average (B3; 8 cycles, 2e14 W/cm²).**
  - Differences 49 / 69 / 102 / 128 / 146 orders at 12 / 24 / 48 / 96 / 192 nodes. From 192 nodes the undepleted end is capped by the computed range (H220), so the error is at least 146 orders.
  - The depleted end converges to H73.7 (within 4 orders from 24 nodes on).
- **Library.**
  - `tdse3d_hydrogen.json` holds the 24-node ensembles, the 16-node values and the convergence note.
  - New package data `clamp_long_pulses.json`.
  - `the_clamp_holds_for_3d_hydrogen` now tests the 24-node ensembles: extension > 40 orders, rising slower than coherent, c in 1.2–1.8.
  - `the_depletion_time_argument_gives_c` tests the long-pulse predictions (within 15%, and c falls beyond 100 cycles in both).
- **Documents.** The abstract (c = 1.26 for 3D, 1.2–1.8, 8 cycles to 1 ps), Sec.

## [2.4.36] — 2026-09-25

Minor points of the third review.

- Evidence class IC, a model compared with an independent code: the 3D TDSE
  (Qprop), The Walrus and QuTiP. `EVIDENCE_CLASSES` gains "IC", and
  `evidence_class` returns it for parameter sources starting with
  "independent code". Counts: CF 327, MP 61, IC 9, MI 263, RD 17.
- Provenance: `peng2006` (J. Chem. Phys. 125, 154311) and `goodrich2023` (Optica 13, 135 (2026)) have journal versions
  and are peer-reviewed. There are now 28 preprint-derived records carrying 173 checks.
- Averaging test on the Rasputnyi yields: a saturating single-shot response fitted to the coherent yields (rms
  0.01–0.04 decades) and averaged over single-mode BSV predicts BSV slopes of 0.3–0.4 (a power law 2.0–4.4) against
  1.2–1.8. The BSV means reach 6–11 times the top of the coherent range, so the data do not test Eq. (3).

## [2.4.35] — 2026-09-25

The Heimerl reproduction, reported as it is and tested against extended models.

- `expdata.electron_statistics`:
  - `fano_factor_model`: the gamma-mixed Poisson Fano factor at the measured
    mean, with optional background, laser-energy noise, yield saturation
    (λ = c uᵏ/(1 + c uᵏ/λ_s)) or multi-hit loss (count probability
    1/[1 + (N − 1)/N_d]);
  - `fit_fano_extension`: M and one extension parameter, with χ², dof and p;
  - `tail_probability_model`.
- Six BSV Fano factors (k = 4.04):

  | Model | M | Extra parameter | χ² / dof | p |
  |---|---|---|---|---|
  | one mode number | 10.4 | — | 15.9 / 5 | 0.007 (rejected at 1%) |
  | + background | 10.4 | b → 0 | 15.9 / 4 | 0.003 |
  | + laser noise | 10.5 | σ_E = 1.6% (from the coherent Fano factors) | 15.9 / 5 | 0.007 |
  | + yield saturation | 8.6 | λ_s = 143 | 5.8 / 4 | 0.21 |
  | + multi-hit loss | 8.6 | N_d = 145 | 5.9 / 4 | 0.21 |

  Measured (F − 1)/μ falls from 7.4–8.0 to 5.2–5.4 with pulse energy; the
  one-parameter model keeps it constant.
- `heimerl2024` validator:
  - the one-mode-number χ² is reported as a reference entry
    (`bsv_fano_chi2_one_mode_number`), not passed by a threshold;
  - the Fano checks use the compression model (|pull| < 2, the largest 1.61);
  - `bsv_fano_chi2` requires p > 0.05;
  - the tail P(N ≥ 30) at 18.2 nJ is predicted (8.2×10⁻³ against
    (7.5 ± 0.9)×10⁻³).
- The number of recorded pulses is determined (every probability is a multiple
  of 1/N: 10⁴ for BSV).

## [2.4.34] — 2026-09-25

Rates of argon and xenon.

- `p_state_static_rate(..., electrons_per_orbital=2)`: the closed p shell ionizes at
  2 Σ_m w_1m (independent electrons); `electrons_per_orbital=1` gives the rate
  per orbital. Rate models `adk_p` and `ppt_p` use the closed shell; `adk_p1` and
  `ppt_p1` use one electron per orbital.
- Saturation intensity (8 cycles, 800 nm, 90% depletion;
  `docs/data/m4_isat_decomposition.json`):

  | Rates | Ar (10¹⁴ W/cm²) | Xe (10¹⁴ W/cm²) |
  |---|---|---|
  | s state | 4.93 | 2.43 |
  | p orbitals | 4.09 (−17%) | 1.63 (−33%) |
  | closed shell | 3.42 (−31%) | 1.39 (−43%) |
  | closed shell + PPT | 3.20 (−35%) | 1.20 (−51%) |

  With the closed shell + PPT, c = 1.35 (Ar) and 1.25 (Xe), against 1.32 and
  1.30 with s states; the argon clamp level is H69.9 (was H99.9).
- Argon observability (closed shell + PPT, I_sat 3.20×10¹⁴):
  - single atoms H71, focal average H65–69;
  - 1 mm at 10 mbar H48–50, against coherent light H30–42 (8–19 orders);
  - 1 mbar H63–65 (22–33 orders).
- Experiment-matched set (argon, 1600 nm, 25 fs): I_sat 2.63×10¹⁴, the ensemble
  clamps at H400–404 (c = 1.56), recorded end H192–198 against H116–187;
  4.9×10¹² photons in a 4 µm focus.
- The `ppt1966` p-shell check now also tests the closed-shell factor 2. The
  `constant1999` observability check uses the closed shell.

## [2.4.33] — 2026-09-25

The ensemble level for multimode BSV.

- `casestudies.clamp_factor(..., ensemble_level, rng_seed, ppc_headroom)`: the
  clamp scan at the intensity level (default) or at the trajectory level (Monte
  Carlo waveforms of M temporal modes), with a seed and headroom in samples per
  cycle for the local peaks of multimode waveforms.
- Level comparison at 2×10¹⁴ W/cm² (SFA-ADK, 8 cycles;
  `docs/data/m3_ensemble_levels.json`):
  - one mode: intensity H77.4, trajectory H72.1 (24 nodes, placed differently);
  - four modes: intensity H66.7, amplitude H58.1, trajectory H65.1–76.6 over 24–192
    waveforms and two seeds (mean 70.5, SD 4.9), with 15–20% more ionization.

  The amplitude level samples one mode's phase statistics and does not describe
  a multimode source. The M-dependence of the clamp holds within the Monte Carlo
  scatter of the trajectory level.
- `docs/cluster/round3_trajectory/traj_worker.py` and `traj_collect.py`: the
  converged trajectory-level scan of M = 2, 4, 10 (ADK and exact + PPT, four
  means, 384 waveforms, four seeds), for a cluster.

## [2.4.32] — 2026-09-25

Absolute numbers on rate models that 3D hydrogen supports.

- `strong_field.p_state_static_rate`: the ADK static rate of a p shell summed over
  m = 0, ±1, with n* = 1/κ and l* = n* − 1. For argon it is 1.96–2.10 times the
  hydrogen-like s-state rate at 0.08–0.12 a.u. New instantaneous rate models
  `adk_p` and `ppt_p`, the latter with the PPT factor of a level of the same binding.
- Rescanned with exact rates + PPT for hydrogen, and with p-shell rates + PPT for
  Ar and Xe (`docs/data/r1_universality/*_ppt*.json`):
  - hydrogen 16 and 32 cycles: c = 1.67, 1.76 (I_sat 3.51, 2.68×10¹⁴; levels H85.6,
    H69.9);
  - hydrogen at 1600 nm: c = 1.50 (H570.9);
  - two-, four- and ten-mode BSV: 1.35, 1.22, 1.05 (the last two still rising);
  - Ar: c = 1.35, I_sat 3.82×10¹⁴ (s-state: 4.98), level H80.9 (was H99.9);
  - Xe: c = 1.29, I_sat 1.45×10¹⁴ (s-state: 2.46).

  The band for c becomes 1.3–1.8, growing slowly with pulse length. Absolute
  levels are 15–35 orders above ADK.
- Argon observability model with p-shell rates + PPT (I_sat 3.81×10¹⁴):
  - single atoms H81–82, focal average H77–80;
  - 1 mm at 10 mbar H52–54, against coherent light H33–47 (8–19 orders
    observable);
  - 1 mbar H71–73 (25–39 orders).
- Experiment-matched set (argon, 1600 nm, 25 fs, p-shell + PPT): I_sat 3.02×10¹⁴,
  single-atom ensemble H411–483, c = 1.52, 10 mbar recorded end H198–221 against
  H128–205 coherent; 5.6×10¹² photons in a 4 µm focus for 0.35 I_sat.
- The depletion-time argument over both rate families: 1.48–1.80 against
  c = 1.29–1.76, 11% rms, correlation 0.6.
- Checks:
  - new `ppt1966` / `p_shell_rate_of_argon_is_twice_the_s_state_form` (CF);
  - `constant1999` observability check now uses p-shell rates.

## [2.4.31] — 2026-09-25

What the clamp factor means, and why it is about 1.5.

- `casestudies.clamp_factor_at_threshold`: c at another saturation threshold,
  c_X = c I_90 / I_X, together with I_90/I_50 and the effective field exponent
  of the rate, s = 2 ln(ln 10 / ln 2) / ln(I_90 / I_50).
  - Single-mode clamped points: c₉₀ = 1.30–1.55, c₅₀ = 1.84–2.36 (2.50 with
    exact rates + PPT).
  - I₉₀/I₅₀ = 1.34–1.66; s = 6.8–8.3 (ADK), 5.1 (exact rates + PPT), 4.8–4.9
    (1D and 3D TDSE).
- Neither the ground state left at the end of the pulse at c I_sat (10⁻⁴ to
  2×10⁻²) nor the depletion at the pulse peak (0.94–0.998) is invariant.
- Depletion-time argument:
  - `depletion_time_clamp` (numerical): the envelope intensity at which a shot of
    k I_sat keeps a survival q, with the model's own rate.
  - `depletion_time_clamp_estimate` (closed form):
    I_d/I_sat = [2 sqrt(pi s) (F_p/F_d)^(1/2) / ln 10]^(2/s); the pulse length
    cancels at fixed s.
  - Shots of 2 I_sat with survival 0.1 give 1.49–1.51 for every ADK point (8–32
    cycles, 800/1600 nm, H/Ar/Xe) and 1.80 with exact rates + PPT, within 10% rms
    of the measured c. The closed form gives 1.46–1.73 for the models' slopes.
    The point-to-point variation of c (1.30–1.55) is of the size of the
    node-quadrature uncertainty and is not reproduced.
- New check `tdse3d_hydrogen` / `the_depletion_time_argument_gives_c` (MI).
  Data are in `docs/data/m1c_clamp_factor.json`.

## [2.4.30] — 2026-09-25

Round-1 cluster results: three-dimensional hydrogen, measured datasets, longer SSH
chains, seven quanta, preprint status.

- New record `tdse3d_hydrogen`: a 3D TDSE of hydrogen with Qprop 3.2, velocity
  gauge, converged grids, the library's pulse and measure. Reference values are in
  `benchmarks/data/tdse3d_hydrogen.json`; full results, spectra, the convergence
  table, ATI and the Qprop driver are in `docs/data/tdse3d` and `docs/cluster/qprop`.
  Eight checks, run live against the library:
  - the −25 dB ends of the SFA (ADK and exact rates + PPT) are within 0.4 orders
    at 1.0–2.5×10¹⁴ W/cm²;
  - ionization with exact rates + PPT is within 9%, and ADK within a factor 1.9;
  - the 1D atom over-ionizes 2.3–12 times;
  - the BSV clamp holds for 3D hydrogen: H93–96 at 0.31–0.52 I_sat,
    I_sat = 4.79×10¹⁴ W/cm², c = 1.33 (1.30–1.35);
  - the saturation intensity with exact rates + PPT is within 5%;
  - the ATI peaks are spaced by ω.
- Heimerl et al. (Nat. Phys. 20, 945 (2024)): reproduction of the measured
  electron-number statistics from the moments of the Source Data
  (`benchmarks/data/heimerl2024_moments.json`; the histograms themselves are not
  redistributable). The new module `expdata.electron_statistics` gives the
  gamma-mixed Poisson law, the Fano excess V(M, k), and the fits of the
  nonlinearity and the mode number.
  - Nonlinearity orders 4.30 and 4.04 against the published 4.4 ± 0.3 and
    4.0 ± 0.3.
  - Six BSV Fano factors with one mode number, M = 10.4 (pulls ≤ 2.5,
    χ² = 15.9 for 5 dof).
  - P(N ≥ 30) at 18.2 nJ: 8.1×10⁻³ against (7.5 ± 0.9)×10⁻³.
- Rasputnyi et al. Source Data (CC BY 4.0) are in `docs/data/rasputnyi2024`, with
  the power-law order comparison in `rasputnyi2024_orders.py`. The BSV and coherent
  orders differ by up to 1.6, so the per-shot power law does not reproduce the data;
  the record states what is missing.
- Jiang et al.: wavelength 1,580 nm and coherent focal intensity 1e13 W/cm²
  (Methods). New check: Keldysh parameter 1.05, with the effective order 5 below the
  7-photon threshold.
- SSH chains of 200–400 cells:
  - the H3 contrast is −0.44, −0.29 and −0.24 decades (not monotonic, not vanishing);
  - the H5 contrast (0.07, 0.06, 0.03 decades) and the squeezing ratio (1.08, 1.06,
    1.03) fall steadily.
- Two-mode QED with seven quanta: the ratio R is converged in the cutoff (0.15%),
  but the grid moves it by 6.5% (1.110 at spacing 0.15, 1.182 at 0.10).
- Preprint registry:
  - QuTiP 5 (arXiv:2412.04705) is published in Phys. Rep. 1153, 1 (2026);
  - journal references completed for arXiv:2512.12412 (PRL 137, 113201) and
    arXiv:2509.19022 (J. Phys. B 59, 145301).
- `benchmarks.accuracy_targets`: achieved values for the 3D comparison and the
  datasets.
- Package data now includes JSON files.

## [2.4.29] — 2026-09-24

Uncertainty of the headline numbers; figures, table and wording.

- Node quadrature of the clamp scan with 12, 24 and 48 nodes (SFA with ADK and
  with exact rates + PPT; `docs/data/m8_nodes.json`, script
  `docs/data/m8_nodes_scan.py`):
  - clamped regime: ±2–4 orders (ADK), ±0.1 in c;
  - exact rates, not fully clamped: ±5–8;
  - 1D TDSE: ±1.8 (16/24 nodes);
  - without depletion: the end grows with the node number (H118, H146, H174 at
    2×10¹⁴ W/cm² for 12, 24, 48 nodes; `m8_nodep.json`), so the error of the
    undepleted average is a lower bound (41, 69, 102 orders).

## [2.4.28] — 2026-09-24

Positioning of the three results; a shorter platform description.

- The "extending the platform" subsection folds into Sec. The validation subsection of Sec. II defers identities and
  provenance to Sec. VI.
- No change to the library's code.

## [2.4.27] — 2026-09-24

Consistency and validation, each with its target.

- `benchmarks.accuracy_targets(suite, identities)`: rows of the accuracy-target
  table in two groups.
  - Consistency:
    - closed forms, 326 of 326 within their stated tolerances;
    - cross-module identities, 130 of 130, with the 75 exact relations to 5×10⁻¹²;
    - convergence of the 1D TDSE;
    - the quantum-orbit route against the periodic SFA.
  - Validation against independent physics:
    - The Walrus;
    - QuTiP;
    - the Crank–Nicolson TDSE;
    - exact static rates of hydrogen;
    - measured BSV correlations, max |pull| 1.38;
    - a 3D TDSE comparison and further measured datasets, with targets set here
      (ionization within a factor 2, plateau within 0.3 decades, c within 0.2;
      |pull| ≤ 2, χ²/dof ≤ 2) and results from the cluster runs.

## [2.4.26] — 2026-09-24

Confidence regions with the region weight computed, not approximated.

- `expdata.cr_confidence.exact_qubit_region(counts, povms=None, ...)`: the
  highest-density region of the estimate density ∏ₖ(aₖ + bₖ·v)^{nₖ} on the Bloch
  ball, integrated on a two-stage grid (coarse location of the log-likelihood-40
  box, then 121³). Its complement carries at most η = ε/(2c) (1.08×10⁻¹¹ left out
  against η = 1.08×10⁻¹¹ at n = 1000). Also reports the tail left out by the
  Laplace ellipsoid of the same nominal weight: 2.6–3.1 × η for a mixed qubit and
  33–74 × η for a near-pure one (medians; up to 270). That ellipsoid is therefore not
  a valid region for the guarantee.
- `coverage_simulation(base="cr")` uses the exact region.
  `coverage_exact_qubit(rho, povms=None, ...)` reports enlarged and unenlarged
  coverage.
- `coverage_mle_bound(rho, povms, ...)`: a distribution-free lower bound on the
  coverage in any dimension. The highest-density region always contains the
  maximum-likelihood state, so the δ-ball around it lies inside every enlarged
  region.
- `pauli_six_povm`, `pauli_product_povm(n_qubits)`.
- Coverage at a claimed 95% is 100% in every case:
  - qubits (exact region; 600 and 2000 shots, 120 trials): pure, near-pure and
    mixed states;
  - two-qubit Bell states (pure; 2% and 50% noise; 9000 shots): δ = 0.248, largest
    distance to the maximum-likelihood state 0.12.
- The documents quote Corollary 1 of Christandl & Renner (Eq. (5) of
  arXiv:1108.5329) with c = C(2n + d² − 1, d² − 1). Faist & Renner use
  (n + 1)^{d² − 1}; the library keeps the larger of the two.
- New checks (`christandl2012`): exact qubit weight, the Laplace ellipsoid's
  shortfall, and the two-qubit coverage bound.

## [2.4.25] — 2026-09-24

The regime of each number, and one parameter set matched to a BSV experiment.

- `bsv_source.peak_intensity_from_photons` / `photons_for_peak_intensity`: the mean
  peak intensity at a Gaussian focus for a mean photon number, wavelength, intensity
  FWHM and waist. The sin² field envelope uses T_eff = 3τ/8, τ = FWHM/0.364; a
  Gaussian option is included.
- Experiment-matched set: the BSV of Rasputnyi et al. (Nat. Phys. 20, 1960 (2024);
  one spatiotemporal mode, up to 2×10¹³ photons) with 25-fs pulses at 1600 nm (cf.
  Kern et al., Optica 13, 395 (2026), 27.2 ± 5.5 fs) on an argon jet.
  - I_sat = 3.63×10¹⁴ W/cm²; the single-atom ensemble clamps at H530 over
    0.35–0.7 I_sat, c = 1.41.
  - The recorded end for a 1 mm, 10 mbar jet is H229–244, against H148–225 for
    coherent light.
  - 0.35 I_sat needs 6.7×10¹² photons in a 4 µm focus.

  Data in `docs/data/m4_experiment_set.json` and `m4_grid_ar1600.npz`.

## [2.4.24] — 2026-09-24

What a spectrometer records from a BSV-driven gas target.

- `propagation.macroscopic_bsv`: `single_atom_grid` (SFA spectra with
  ground-state depletion on an intensity grid, with the depletion at the pulse
  peak and at its end); `phase_matching_factor` (Constant et al. build-up with
  neutral and plasma dispersion at the local ionization and XUV absorption,
  normalized to L²); `macroscopic_spectrum` (BSV shots × thin-target focal shells ×
  phase matching, adding in intensity); `plateau_ends` (the end at several dynamic
  ranges).
- Argon at 800 nm, single-mode BSV at 0.35–0.7 I_sat:
  - single-atom ensemble H101–103;
  - focal average H93–101;
  - 1 mm, 10 mbar jet H60–64 (H56–60 with the end-of-pulse plasma; H54–58 for 3 mm);
  - 1 mbar H81–83;
  - coherent light H37–54.

  At 10 mbar the strong shots ionize beyond the critical 3.8%, and only 10–23
  orders of the extension survive (26–44 at 1 mbar). Between 20 and 40 dB of
  dynamic range the recorded end moves by up to 20 orders
  (`docs/data/m3_observability.json`, `docs/data/m3_grid_ar.npz`).
- New check `constant1999` / `plasma_dispersion_limits_the_bsv_extension` (MI).

## [2.4.23] — 2026-09-24

The certification budget for any event statistics.

- `casestudies.certification_criterion(..., signal_kurtosis, noise_kurtosis)`:
  the sample variance of N events fluctuates by (μ₄ − σ⁴)/N, and the fourth
  cumulants of independent signal and noise add. So
  N = (k + z)²{2[(V₀ + σ²)² + (V + σ²)²] + κ_s(V₀² + V²) + 2κ_nσ⁴}/Δ², and for small
  signals N/N∞ → [(1 + 1/ρ)² + (κ_s + κ_n/ρ²)/2]/(1 + κ_s/2). This is (1 + 1/ρ)²
  for Gaussian statistics. Heavy-tailed noise multiplies the noise-dominated
  budget by 1 + κ_n/2: 4 for exponential (thermal) noise, 7 for χ²₁ (BSV intensity)
  noise. The scope is variance-based certification with additive,
  state-independent noise.
- `casestudies.excess_kurtosis`: Gaussian 0, uniform −1.2, Laplace 3,
  exponential 6, χ²₁ 12, Poisson 1/μ, Bernoulli clicks (1 − 6p + 6p²)/[p(1 − p)].
- `casestudies.certification_monte_carlo`: simulated certification with named
  signal and noise laws. The test statistic takes its standard error from the
  samples' own fourth moments, and N comes from bisection on the power. Over five
  noise laws, three noise ratios and two non-Gaussian signals the general form holds
  within 9%; the Gaussian form errs by up to 4.8 times
  (`docs/data/m2_certification_mc.json`).
- New cross-check identity `certification_formula_vs_monte_carlo`.

## [2.4.22] — 2026-09-24

One definition per quantity, and "exact" only with its model.

- `media.TDSEAtom1D.response` reports `ground_state_depletion` (1 − |⟨ψ₀|ψ(τ)⟩|²)
  next to `ionization_fraction` (norm lost plus population beyond |x| = 20 a.u.).
  `run_experiment` averages it over the ensemble as `ground_state_depletion`; for
  media without it, it equals `ionization_fraction` (the SFA's depletion).
- Ensemble ground-state depletion of the 1D TDSE under single-mode BSV: 11.5% at
  0.5×10¹⁴ and 45.4% at 2.5×10¹⁴ W/cm². The norm-loss definition gives 10.0% and
  42.4%. The SFA with ADK depletion gives 4% and 34%.

## [2.4.21] — 2026-09-24

Dipole fluctuations of harmonic emitters: the model, its parameters and the number
of emitters.

- `qhhg.bsv_continuum.ContinuumBSV(n_emitters=N)`: N identical emitters driven in
  phase, propagated exactly in the symmetric subspace of total spin N/2 (N = 1 is
  the two-level emitter). `collective_fluctuation_share(s1, N, coherence=F)` gives
  s(N) = s1/[s1 + NF(1 − s1)]. `crossover_emitters(s1, target)` gives the NF above
  which the share falls below the target.
- Exact collective runs follow the law to 7×10⁻⁵ (64 branches) and to 10⁻⁴
  (192 branches; N = 2, 4, 8: 0.181/0.757, 0.0995/0.609, 0.0524/0.4375 for H3/H5).
  For a 10% share NF > 4.0 (H3) and 56 (H5) for the two-level emitter.
- The single-emitter share is a property of the emitter and the pulse: from 5% to
  99% over gaps of 6–12ω, Rabi frequencies of 1–3ω, 2–8 cycles and a sin²
  envelope (`docs/data/c2_fluctuations.json`).
- `qedhhg.HarmonicModeQED.propagate` returns `photon_rdm`, the two-mode photon
  state traced over the electron. `qedhhg.fluctuation_share_from_rdm` gives the
  coherent and fluctuation parts per mode. The 1D atom with a continuum gives
  26%/67% (H3/H5) at 1e14 and 63%/66% at 2e14 W/cm² under a coherent driver, and
  67%/59% under single-mode BSV of mean 5e13 W/cm² (16 branches). Its crossovers
  are NF ≈ 18 and 13.
- New checks: `delapena2026` collective law (CF) and emitter dependence (MI);
  `delapena2026entanglement` share of one atom (MI).

## [2.4.20] — 2026-09-24

The clamp of the BSV cutoff extension as a scaling law.

- `casestudies.clamp_factor`: saturation by 90% ground-state depletion (the
  quantity the SFA's survival amplitude describes, and well defined in any TDSE),
  the single-atom −25 dB end N₋₂₅(I) on the saturation grid, ensemble ends at
  fixed fractions of I_sat, and the factor c of N₋₂₅^ens ≃ N₋₂₅(c I_sat), with one
  measure on both sides. `docs/data/r1_universality_scan.py` runs the scan
  checkpointed per run; data in `docs/data/r1_universality.json`.
- Results: c = 1.43 (exact 1D TDSE), 1.34 (SFA with ADK), 1.55 (SFA with exact
  hydrogen rates and the PPT factor), 1.32 (Ar) and 1.30 (Xe) in the s-state ADK
  form, 1.50 and 1.55 for 16- and 32-cycle pulses, 1.49 at 1600 nm; the level
  itself ranges from H54 to H424. Two-mode BSV clamps like single-mode light;
  four- and ten-mode BSV reach the ceiling only near I_sat. With the three-step
  cutoff in place of N₋₂₅ the same ends need c = 1.46–1.73.
- Saturation definition: the 1D TDSE saturates at 2.2e14 W/cm² by ground-state
  depletion (c = 1.43) and at 2.8e14 by the norm leaving |x| < 20 a.u. (c = 1.10);
  the first is used for every model.
- Robustness of the measure (SFA with ADK, 2e14 W/cm²): window (Hann or Tukey)
  0.3 orders, plateau band 0.1, threshold −20/−30 dB −4/+2, node count ±3.

## [2.4.19] — 2026-09-24

Quantum-orbit amplitudes against a well-defined reference; exact spectral
acceleration; the cutoff clamp across three models.

- `semiclassical.saddlepoint.orbit_amplitude`: the Gaussian integral over the
  ionization and recombination times is 2π/√det(−iS''), with the square root the
  product of the principal roots of the eigenvalues of −iS''. The principal root
  of the determinant, used before, gave the short orbit the wrong sign across the
  middle plateau: per-orbit magnitudes were unaffected, but the coherent
  short-plus-long spectrum had its interference swapped (7.9 dB rms off at
  1600 nm, 0.7 dB now).
- `semiclassical.sfa`: `periodic_sfa_amplitudes` (the periodic steady state of
  the monochromatic field, exact Fourier coefficients) and `orbit_partition`
  (smooth short/long split of the excursion time); `sfa_dipole_response` takes
  `excursion_weight`. A hard excursion window adds end-point contributions that
  interfere with each orbit (±4–9 dB order to order).
- `lewenstein1994`: the stationary-phase amplitude check is replaced by four
  checks at 1600 nm and 1e14 W/cm² — coherent spectrum 0.66 dB over H67–H103,
  per-orbit amplitudes 1.16 dB over H67–H83, short–long relative phase 0.08 rad
  rms, and departure of up to 16.7 dB within ten orders of the cutoff, where the
  saddles coalesce.
- Exact spectral acceleration −Ω² d(Ω) in `sfa_dipole_response`, the cavity-QED
  spectrum of `dynamics.advanced` and the SBE spectrum of `theory.sbe_quantum`.
  The double finite-difference gradient multiplied the spectrum by (sin Ωdt/Ωdt)⁴
  (−9.5 dB at H60 with 220 samples per cycle).
- `spectrum_cutoff(..., plateau_band=(q_lo, q_hi))`: plateau level over a band
  fixed in harmonic order. The default (median over the lower half of the
  computed range) depends on the time step.
- Depletion rates for hydrogen: `strong_field.ionization_rates.instantaneous_rate`
  with `model="exact_static"` (exact complex-scaling rates) or `"ppt_exact"`
  (with the PPT nonadiabatic factor at the local envelope); `GasJet(rate_model=...)`.
- `casestudies.cutoff_clamp_scan`: fixed-band measure, exact acceleration,
  440 samples per cycle, `rate_model`, any medium. The depleted BSV plateau end
  clamps at H50–59 (exact 1D TDSE, I_sat 2.9e14 W/cm²), H71–77 (SFA with ADK,
  3.3e14) and H98–109 (SFA with exact hydrogen rates and the PPT factor, 4.6e14):
  at the single-atom cutoff of c·I_sat with c ≈ 1–1.5. The earlier common value
  H61–64 came from the finite-difference acceleration and the range-dependent
  plateau level.
- `cutoff_fluctuations2026`: cutoff-slope factors 0.55 (3e13) and 0.46 (1e14)
  with the exact acceleration.

## [2.4.18] — 2026-09-24

Minor fixes.

- The stationary-phase amplitude check of `lewenstein1994` tests a validity edge:
  it passes when plain saddle-point amplitudes show their known amplitude error (5.6 dB at most)
  against the grid SFA, which is why saddle points enter phases and trajectories
  only. No check is registered as failing.
- New check kind `arithmetic` (evidence class AR) for arithmetic identities — the
  cube law behind the LIGO detection rate and the inversion of the 99% contrast —
  reported apart from the four evidence classes.
- The simulated local model with memory in `elkouss2016` is no longer a check: its
  per-round win probability cannot exceed the bound by construction.

## [2.4.17] — 2026-09-24

Convergence of the exact and continuum engines.

- Quantized BSV continuum: converged in the number of modes (two to four, changes
  below 3×10⁻⁵), the Fock cutoff (two to three quanta) and, from 160 quadrature
  branches on, the branch sum: 31% of third-harmonic and 86% of fifth-harmonic
  photons from dipole fluctuations (earlier quotes with fewer branches: 43%/89% at
  8, 27–34%/83–88% at 32–96). `delapena2026` uses 192 branches; the coherent part
  reproduces the branch ensemble to 2% of g2.
- Two-mode electron–photon engine: photon numbers converged to 1% in grid, time
  step, propagator order, Fock cutoff, box and absorber; the Cauchy–Schwarz ratio
  of H3 and H5 needs five quanta per mode (2.18 with two, 1.22 with three, 1.12
  with five, 1.11 with six; 1.19 on the finer grid). The earlier R = 2.44 used two
  quanta. `delapena2026entanglement` checks R at five quanta and the cutoff series.
- Jaynes–Cummings engine converged in cutoff (5–9) and time step; 1D TDSE
  converged in time step, grid, box, mask and sampling.

## [2.4.16] — 2026-09-24

Validation against independent codes and published numerical results.

- `benchmarks.external`: comparisons with The Walrus (symplectic eigenvalues, mean
  photon numbers, logarithmic negativity, loss channel, photon-number
  probabilities: all within 3×10⁻¹⁴ after converting xpxp/vacuum-½ to xxpp/ħ = 2),
  with QuTiP (displaced squeezed photon-number distribution 3×10⁻¹⁴, cat-state
  Wigner function 2×10⁻¹⁶, cat state after 30% loss against the Lindblad master
  equation 2×10⁻⁷), with an independent Crank–Nicolson solver of the 1D TDSE
  (ionization 0.1027 against 0.1024 at 10¹⁴ W/cm², plateau spectra within 0.02
  decades rms, ground-state energy −0.50013 against −0.5), and with published
  exact static-field rates of hydrogen (complex scaling), which ADK — and PPT in
  its static limit — overestimates 1.47, 1.93, 2.65 and 3.51 times at
  F = 0.04, 0.06, 0.08 and 0.1 a.u.
- New records `gupt2019` (The Walrus), `qutip5` (QuTiP) and `peng2006` (exact
  static rates), and the cross-check `tdse_split_operator_vs_crank_nicolson`.
- `MultimodeGaussianState.log_negativity` takes `base` (default 2, ebits); the
  two-mode functions in `channels` and `qhhg` return nats, as The Walrus does.
- Sensitivity: with the exact static rates the 90% saturation intensity of a
  30 fs, 800 nm pulse on hydrogen is 3.0×10¹⁴ instead of 2.3×10¹⁴ W/cm², which
  raises the cutoff clamp of the gas-phase result by about eight orders; its
  independence of the mean intensity is unchanged.
- Optional dependency group `validation` (thewalrus, qutip).

## [2.4.15] — 2026-09-24

Guaranteed confidence regions with the published constants.

- `expdata.cr_confidence`: the construction of Christandl and Renner as published —
  a region of weight 1 − ε/(2c) under the estimate density μ(ρ) ∝ tr(ρ^{⊗n}B_n),
  enlarged in purified distance by δ with δ² = (2/n)[ln(2/ε) + 2 ln c].
  `polynomial_factor` takes the larger of the two published forms of c,
  (n + 1)^{d²−1} and C(2n + d² − 1, d² − 1); `region_weight` gives 1 − ε/(2c);
  `enlargement` and its inverse `confidence_level` use the published δ. For
  55 677 two-qubit measurements at 95% δ = 0.109, the value of about 0.1 quoted
  for superconducting qubits by Faist and Renner.
- The earlier enlargement δ² = 2[ln(1/ε) + (d² − 1) ln(n + 1)]/n is 1.38–1.41
  times smaller and carries no guarantee; it is kept as `enlargement_heuristic`.
  Shots for δ = 0.05 at 95%: 55 880 for a qubit (26 874 before) and 306 112 for
  d = 4 (145 011 before).
- `coverage_simulation(base="cr")`, now the default, builds the published region
  (the ellipsoid of weight 1 − ε/(2c) under the Laplace approximation of μ around
  the maximum-likelihood state) before enlarging it; the δ-ball around the
  maximum-likelihood state alone (`base="mle"`) is not covered by the theorem.
- `christandl2012`: checks for the published constants against the quoted
  enlargement (MP) and for the heuristic variant being smaller (CF).

## [2.4.14] — 2026-09-24

Chiral spectroscopy on a common metric, with channels derived from symmetry.

- `symmetry.improper`: dynamical symmetries (R, τ) of three-dimensional driving
  fields including improper operations, and the harmonic channels an achiral
  medium (all operations) and a chiral medium (proper operations only) may emit.
  A counter-rotating ω–2ω field has six symmetries, three improper: orders 3n are
  forbidden for achiral media and emitted by chiral ones along the propagation
  axis. For orthogonal linear ω and 2ω the odd orders gain an out-of-plane
  polarization only in chiral media; a single linear colour has no chiral channel.
- `structured_light.chiral_hhg_symmetry`: `excess_fisher_per_photon`,
  `dichroism_fisher_per_photon`, `photons_for_excess_precision` and `excess_floor`
  compare the forbidden-harmonic channel with circular dichroism through the Fisher
  information about the enantiomeric excess per detected photon. The earlier
  comparison of a signal level with a dissymmetry factor is removed. The reported
  99% chiral–achiral contrast is stated as what it is by definition, a 7% residual
  background, which sets the excess below which the channel is background-limited.
- `neufeld2019`: checks for the symmetry-derived channels (CF), the excess floor
  (CF) and the per-photon comparison (MI).

## [2.4.13] — 2026-09-24

Operator ordering and the validity of averages over a quantum driver.

- `ensembles.ordering`: photon-number distributions of coherent, thermal and
  squeezed-vacuum light, normally and anti-normally ordered moments
  (⟨a^k a†^k⟩ = Σ_j C(k,j)² j! ⟨a†^{k−j} a^{k−j}⟩), and `ordering_error`, the
  relative error of a Husimi average for a normally ordered k-photon observable,
  k² g^(k−1)/(g^(k) n̄): k²/n̄ (coherent), k/n̄ (thermal), k²/[(2k−1)n̄] (squeezed
  vacuum; 2.8% at k = 5, n̄ = 100). `average_validity` classifies an average as
  exact (positive P, normally ordered incoherent observable), bright-limit
  (Husimi average of squeezed light) or outside (squeezing, antibunching,
  conditioned observables), and notes a response without depletion.
- `run_experiment` returns `"validity"` with every result; the ionization
  diagnostics of `strong_field.ionization_rates.probability_enhancement` return
  `"ordering"`.
- New checks: `habibovic2025` Husimi-average error of k-photon yields (CF);
  `gorlach2020` exact Fock-space route against the ensemble — traced photon number
  1 + 4.4/n̄, ensemble Mandel factor 17% low and driver–harmonic mutual information
  2.7 times too small at every n̄ from 100 to 900 (MI).

## [2.4.12] — 2026-09-24

Entanglement at physical couplings.

- `strong_field.ati_light_entanglement`: `mode_coupling` gives the physical current
  coupling κ = √(2π/(ω³V)) of an electron to one mode of volume V (from the
  single-photon vector potential and the electron's drift momentum),
  `driver_amplitude` the coherent amplitude of a pulse of given energy, and
  `physical_entanglement` the light–electron entanglement for two emission
  directions. At 800 nm an electron of momentum 1 a.u. leaves 1.4×10⁻¹⁰ nats in a
  (10 µm)³ focus, 0.03 nats in a (10 nm)³ mode and reaches the ln 2 bound only in a
  (1.7 nm)³ mode; 10⁹ electrons in the free-space focus leave 0.03 nats in the
  light. The photon-absorption shift is the same for both directions.
- `atto_interferometry.dressed_ion_entanglement`: `hydrogenic_dipole_1s2p`,
  `rabi_physical` and `fermi_entanglement` put the dressed-ion model in physical
  units. For He⁺ 1s–2p at the effective FERMI intensity 1.25×10¹³ W/cm² the
  Autler–Townes splitting is 0.19 eV and the Rabi period 21.6 fs, about the one
  Rabi cycle (≈20 fs) after which the reference finds full entanglement; 30–70 fs
  pulses give an entanglement within 0.3% of ln 2.
- New checks: `riveradean2022` physical coupling (MI), `nandi2024` FERMI parameters
  against the reported Rabi cycle (MP).

## [2.4.11] — 2026-09-24

Three results in depth.

- `casestudies.cutoff_clamp_scan`: depletion clamps the cutoff extension under
  single-mode BSV. For a hydrogen-like atom at 800 nm (saturation intensity
  3.3×10¹⁴ W/cm² with absolute ADK depletion) the −25 dB end of the ensemble plateau
  stays at H61–64 for mean intensities 0.75–2.5×10¹⁴ W/cm², the single-atom cutoff
  at 1.3 I_sat, while without depletion it climbs from H64 to H88. An exact
  one-dimensional TDSE ensemble clamps the same way (H44, 54, 56, 60, 61 at
  0.5–2×10¹⁴ W/cm²). The extension over coherent light falls from 35 to 17 orders
  as the mean approaches saturation.
- `casestudies.certification_criterion`: one criterion for certifying a variance
  reduction with intrinsic noise per event, N = 2(k+z)²[(V₀+σ²)²+(V+σ²)²]/Δ², which
  is N_∞(1+1/ρ)² for small signals with ρ = V₀/σ²; confirmed by Monte Carlo to
  within 13% for ρ = 0.1–10.
- `delapena2026`: the quantized-continuum checks use 64 Gauss–Hermite branches.
  Eight branches overstate the share of third-harmonic photons from dipole
  fluctuations (43%); 32–96 branches give 27–34% (third) and 83–88% (fifth), the
  same over a factor 20 in coupling and unchanged by a larger Fock cutoff. The
  coherent part reproduces the branch ensemble to 0.014 in g2.
- Harmonic combs from pair matrices of rank S = 1, 2, 3 keep every bipartition
  entangled; the number of squeezed supermodes equals the rank, and the
  single-squeezer formula holds only for S = 1.

## [2.4.10] — 2026-09-24

Evidence classes for every check, and the reproductions of published data listed
as such.

- `benchmarks.evidence_class`: every check belongs to one of four classes — CF (a
  closed form reproduced by the library), MP (a model with published parameters or
  a reported number), MI (a model with illustrative parameters) and RD (published
  data reproduced with residuals and pulls). Analytic checks are CF; reference,
  calibrated, inference and round-trip checks are MP, or MI when their parameters
  are chosen; signature and synthetic checks are MI; quantitative checks and their
  chi-squared summaries are RD. `evidence_counts` and `suite_counts` report the
  numbers (320 CF, 58 MP, 252 MI, 7 RD at this release);
  `reproduction_table` lists the RD checks with measured values, library values,
  residuals and pulls.
- The only RD dataset is the photon-number correlation measurement of Spasibko et al. (g2, g3, g4 with pulls +0.50,
  +0.33, −0.33; enhancements with pulls +1.38).

## [2.4.9] — 2026-09-24

The Su–Schrieffer–Heeger contrasts are termination effects.

- Both the harmonic contrast and the squeezing contrast between the topological and
  trivial open chains (uniform spacing a/2, dipole operator Σ x_j n_j) fall with the
  chain length: the third-harmonic contrast from 3.3 decades at 10 cells to 0.8 at
  40, changing sign near 80 cells; the squeezing ratio from 114 at 6 cells towards
  one. On a ring with the same spacing the two hopping patterns are one Hamiltonian
  relabelled and every yield coincides to 1e-13; unequal intra- and intercell
  distances leave a small geometric contrast (0.06 decades in H3 at an offset 0.4a),
  which is not topological.
- `lange2026ssh`: the size-dependence check now tests the fall of both contrasts
  with length and the ring control; the dataset note no longer states that the
  spectrum discriminates the phases in general.
- `benchmarks.topology_flags`: new entries `open_chain_harmonic_contrast`
  (edge-specific) and `bulk_dipole_geometry_contrast` (not topological);
  `neufeld2023topology` checks both.
- Length-scan data (`docs/data/ssh_scan.json`) and the script that produces them.

## [2.4.8] — 2026-09-24

Strong-field ionization under quantum light on rates valid across the Keldysh
parameter, with saturation and the barrier-suppression limit.

- `strong_field.ionization_rates`: cycle-averaged Perelomov–Popov–Terent'ev rates
  (explicit form with the rounded photon threshold) that reduce to cycle-averaged
  ADK for γ → 0 (to 1e-3 at γ = 0.005) and follow the perturbative power law for
  γ ≫ 1 (I^8.8 for hydrogen at 800 nm); pulse-integrated probabilities
  1 − exp(−∫w dt); the barrier-suppression field I_p²/4Z with shots above it counted
  as fully ionized; driver ensembles (thermal, M-mode BSV) with the Keldysh
  parameter, the fraction of above-barrier shots and the share of ionization they
  carry; enhancements as ratios of probabilities; the ionization-weighted intensity;
  a validity map. New record `ppt1966` (5 checks) and identity
  `ppt_tunnelling_limit_vs_adk`.
- `strong_field.quantum_light_ionization.tunneling_enhancement` now returns the
  probability enhancement from PPT rates with saturation (optionally with the
  validity diagnostics). The quasi-static `tunneling_rate` is kept and documented as
  valid only for γ ≪ 1 below barrier suppression. The earlier quasi-static averages
  (×134 thermal, ×390 BSV for hydrogen at 0.002 a.u.) lay in the multiphoton regime
  at the mean and above barrier suppression in the tail and are withdrawn. For
  helium at 800 nm and 30 fs, BSV raises the ionization probability 2×10⁷ times at
  5×10¹³ W/cm² with no above-barrier ionization; the gain turns into a loss once the
  coherent pulse saturates, above about 10¹⁵ W/cm².
- `strong_field.double_ionization_quantum` uses PPT probabilities with saturation
  for the atom and the ion and is documented as an illustrative model of the knee;
  quantitative claims about it are removed.
- Checks updated: `milosevic2026thermal` (gain largest far from saturation; rare
  strong shots carry the ionization), `habibovic2025` (BSV against thermal light
  inside the validity window), `liu2025double` (illustrative knee).
- Sensitivity of the gas-phase case study: PPT lowers the 90% saturation intensity
  of hydrogen at 800 nm, 30 fs by 9% relative to ADK, moving the closed-form knee
  estimate by about two harmonics; its conclusions are unchanged.

## [2.4.7] — 2026-09-24

Remaining-papers report item B2, the last item of the scoped programme (B3–B10 and
Tier C skipped at the maintainers' request).

- `applications.ultrafast_uncertainty` (Sennary, Rivera-Dean, ElKabbash, Pervak,
  Lewenstein & Hassan, Light Sci. Appl. 14, 350 (2025)): the 0.33–0.73 PHz band
  (1.15 octaves around 566 nm, supporting a 1.10 fs transform-limited pulse); the
  four-wave-mixing Kerr shear, whose minimum variance 1 + 2Φ² − 2Φ√(1+Φ²) reaches
  7.66 dB at Φ = 1 while the amplitude quadrature alone stays at vacuum, so a
  rotation of the ellipse is what gives amplitude squeezing; a quarter turn
  switching amplitude (0.172) and phase squeezing (amplitude 5.83); the amplitude
  variance following the instantaneous intensity across the waveform; and a
  quadrature encoding read with error 3×10⁻⁴ in the right quadrature against 0.28
  in the wrong one. New record `sennary2025` (6 checks).

## [2.4.6] — 2026-09-24

Remaining-papers report item B1 (entanglement in attosecond photoionization).

- `atto_interferometry.dressed_ion_entanglement` (Nandi et al., Sci. Adv. 10,
  eado0668 (2024); Stenquist & Dahlström, Phys. Rev. Research 7, 013270 (2025)):
  a photoelectron released while the same XUV pulse keeps dressing the ion it
  leaves. The Grobe–Eberly doublet is unresolved for weak dressing and splits in
  proportion to the Rabi coupling; the electron–ion entanglement rises from 0.17 to
  ln 2 as it resolves, leaving a maximally mixed ion; for a Gaussian envelope the
  electron spectra recorded in coincidence with the field-free ion differ by only
  0.055 in total variation, while an antisymmetric envelope of zero area raises
  that to 0.52 — the time parity of the pulse makes the entanglement visible to
  coincidences. New records `nandi2024` (4 checks) and `stenquist2025` (3).

## [2.4.5] — 2026-09-24

Remaining-papers report items A9 and A10, completing Tier A.

- `benchmarks.topology_flags` (Neufeld, Tancogne-Dejean, Hübener, De Giovannini
  & Rubio, PRX 13, 031011 (2023)): a registry stating which harmonic signatures
  are topology-specific. The reference's four — helicity, anomalous ellipticity,
  elliptical dichroism, emission delays — are flagged as unreliable, as is the
  library's own near-gap squeezing, which appears in both SSH phases; the
  edge-weighted squeezing contrast is kept as an edge effect. Swapping the SSH
  hoppings leaves the bulk bands identical while the winding flips, so no bulk
  observable can discriminate. `lange2026ssh` and `topology_statistics2026` now
  carry the caveat. New record `neufeld2023topology` (4 checks).
- `qhhg.cat_geometry` (Gaharwar et al., arXiv:2608.20119): the geometric phase of
  the conditioned HHG cat |δ⟩ − ⟨0|δ⟩|0⟩ under a full rotation of the driver's
  phase, −2π⟨n̂⟩ with ⟨n̂⟩ = |δ|²/(1 − e^{−|δ|²}), against −2π|δ|² for a coherent
  state; the discrete Pancharatnam phase confirms both, the difference is largest
  for small shifts, and the Fubini–Study metric equals the photon-number variance.
  New record `gaharwar2026` (4 checks; preprint, preprint-derived count 177 → 181).

## [2.4.4] — 2026-09-23

Remaining-papers report item A1, which also closes plan item S5.4 (chiral HHG).

- `structured_light.chiral_hhg_symmetry` (Neufeld, Ayuso, Decleva, Ivanov, Smirnova
  & Cohen, PRX 9, 031002 (2019)): chiral spectroscopy by dynamical symmetry
  breaking in HHG, built on the molecular pseudoscalar that
  `structured_light.local_chirality` computes. Symmetry-forbidden harmonics vanish
  for achiral and racemic media; one spectrum returns the enantiomeric excess —
  magnitude from the forbidden-to-allowed ratio, sign from the helicity; the allowed
  harmonics are chirality-independent; the reported 99% chiral–achiral signal
  corresponds to a residual symmetry-breaking background of 7% of the chiral
  amplitude; and the effect is 126 times the contrast of magnetic-dipole
  dichroism. New record `neufeld2019` (6 checks).

## [2.4.3] — 2026-09-23

Third batch of the remaining-papers report (items A2 and A4).

- `strong_field.ati_light_entanglement` (Rivera-Dean et al., PRA 106, 063705
  (2022)): the photoelectron momentum entangled with the driving mode's coherent
  displacement, from photon absorption (energy conservation) and the electron's
  direction-dependent current. The entanglement vanishes for a strong undepleted
  driver (1.2×10⁻² at |α| = 10², 2.8×10⁻⁶ at 10⁴), grows with the current term
  (0.02, 0.25, 0.97), and for electrons emitted in opposite directions reduces to
  an effective qubit reaching ln 2. New record `riveradean2022` (5 checks) and the
  identity `ati_two_direction_entropy_vs_gram_matrix`.
- `strong_field.double_ionization_quantum` (Liu, Zhang, Wang & Yuan, PRL 134,
  123202 (2025)): the double-ionization knee averaged over the driver's intensity
  law. The coherent knee opens at the recollision threshold (2.9×10¹⁴ W/cm² for a
  helium-like atom at 800 nm); thermal and BSV drivers open double ionization at a
  mean intensity nearly a decade lower, raise the ratio ~2×10³ times at 0.002 a.u.
  and smear the knee (steepest log-log slope 6.4 → 0.13). New record
  `liu2025double` (4 checks).

## [2.4.2] — 2026-09-23

Second batch of the remaining-papers report (items A3 and A7).

- `strong_field.quantum_light_ionization` (Milošević & Becker, Ann. Phys. (Berlin)
  538, e00620 (2026); Habibović & Milošević, Phys. Rev. A 112, L051103 (2025) and
  113, 043124 (2026)): strong-field ionization by thermal, BSV and squeezed
  coherent light as a Husimi–Kano average over the driver. K! and (2K−1)!!
  multiphoton enhancements; tunnelling enhancements that grow as the mean
  intensity falls (×134 thermal, ×390 BSV at 0.002 a.u., over 10³ at 0.001); the
  plateau broadened to 4.6 and 6.7 times the mean cutoff at the 99th percentile;
  channel-closing enhancements shared by 24% of BSV components; and squeezed
  coherent light falling from the BSV value towards coherent light as the
  displacement grows. New records `milosevic2026thermal` (4 checks),
  `habibovic2025` (4) and `habibovic2026` (3). The survey's Wang–Lai HATI cutoff
  paper was not verified and is deferred.
- `structured_light.pecd_metrology` (Beaulieu et al., Science 358, 1288 (2017);
  Kastner et al., ChemPhysChem 17, 1119 (2016)): the 24 as forward–backward delay
  as a 0.113 rad sideband-phase difference at 800 nm, its sign change with the
  enantiomer, PECD linear in enantiomeric excess, the 4.4×10⁷ electrons a 1% excess
  uncertainty needs at a 3% PECD, and a 1 as delay resolution from 10⁶ counts at
  30% contrast. New record `beaulieu2017` (5 checks).

## [2.4.1] — 2026-09-23

First batch of the remaining-papers report (`remaining_report_v2.16.md`, items A5, A6, A8).

- `applications.gw_squeezing` (Tse et al., PRL 123, 231107 (2019)): squeezing in
  Advanced LIGO read through the library's loss model — 7.2 dB generated and 2.7
  and 2.0 dB detected imply overall efficiencies of 0.572 and 0.456; the range
  gains of 14% and 12% give detection-rate gains of 48% and 40% through the cube
  law (reported 50% and 40%); the source is 0.955 pure; and the range gains less
  than the 36% shot-noise improvement because the anti-squeezing raises the
  radiation-pressure noise 1.93 times. New record `tse2019` (4 checks).
- `expdata.bell_pvalues` (Elkouss & Wehner, npj Quantum Inf. 2, 16026 (2016)):
  memory-robust p-values for Bell tests as the binomial tail at the local winning
  probability. A local model with memory stays under the bound; the i.i.d.
  Gaussian p-value overstates significance by five orders of magnitude at 1000
  CHSH rounds; a p-value of 1e-6 takes 358 rounds at the quantum optimum and 4567
  at a 0.78 win rate; the p-value falls at the Chernoff rate. New record
  `elkouss2016` (5 checks).
- `channels.nla_recovery` (Ulanov et al., Nat. Photon. 9, 764 (2015)): noiseless
  linear amplification after loss as an equivalent squeezed state through a
  better channel, λ′ = λ√(1+(g²−1)η), η′ = g²η/(1+(g²−1)η), confirmed by an
  explicit Fock-space construction; after 90% loss the logarithmic negativity
  rises from 0.16 to 0.30 and 0.45 at gains 1.5 and 2. New record `ulanov2015`
  (4 checks) and identity `nla_equivalent_channel_vs_fock_construction`.

## [2.4.0] — 2026-09-23

The frontier watch-list programme: machinery for every parked survey item, with
eight items promoted, three keeping their machinery while the measurement their
rule asks for is still unpublished, and one (quantum illumination) skipped at
the maintainers' request.

- `qhhg.app_validity` (Gothelf, Madsen & Lange, Phys. Rev. A 113, 063107 (2026)):
  the no-go for the approximative phase-space description as a theorem on
  ensembles — a classical mixture of coherent states can neither squeeze nor
  antibunch, for the driver or for its emission — its failure on a library
  emitter whose connected dipole correlation does squeeze, the error criterion a
  claimed squeezing must beat, and its growth with pulse duration and emitter
  number. New record `gothelf2026app` (6 checks); the source entry, previously a
  preprint identifier taken from another paper's reference list, now records the
  journal version.
- `expdata.cr_confidence` (Christandl & Renner, PRL 109, 120403 (2012)): the
  enlargement δ = √(2[ln(1/ε) + (d²−1)ln(n+1)]/n) that turns a likelihood region
  into a confidence region for every state, its inverse and shot cost, and a
  coverage simulation (100% against the claimed 95%, including near-pure states).
  New record `christandl2012` (6 checks).
- `dynamics.cv_electron_tomography` (Fang et al., arXiv:2606.25397; Oberender,
  arXiv:2603.15058): the closed-form four-phase inversion of continuous-variable
  free-electron tomography, which the first reference does not supply, and the
  PINEM diagonal-in-several-bases problem with its growing condition number and
  the regularizing positivity constraint the second reference analyses. New
  records `fang2026cvtomography` (4 checks) and `oberender2026` (5 checks).
- `qhhg.sfpg_phase_matching`: the medium for strong-field parametric pair
  generation — the pair mismatch, the critical ionization, the pair absorption
  length, the absorption-limited optimum and the emission angle. Six checks on
  `sloan2023`.
- `qhhg.entangled_xuv`: conditioned harmonic–harmonic covariances, the Duan,
  partial-transpose and log-negativity witnesses, and the shot budget with its
  sampled counterpart. Six checks on `sloan2025`.
- `qhhg.bsv_continuum`: the quantized harmonic continuum under BSV driving, whose
  coherent part reproduces the branch ensemble while the emitter's dipole
  fluctuations keep a coupling-independent share of the emission. Four checks on
  `delapena2026`; the watch-list rule, which assumed convergence to the ensemble,
  is amended.
- `xray_qo.pair_covariance`: the EPR product of X-ray pairs as 1/(2K), the pixel
  and accidental corrections through the camera estimators, and the coincidence
  time at the reported rate. Five checks on `goodrich2023`.
- `structured_light.local_chirality` (Ayuso et al., Nat. Photon. 13, 866 (2019)):
  the molecular pseudoscalar computed from three transition dipoles instead of
  imported, the χ/6 orientation average against sampling, and the contrast with
  magnetic-dipole circular dichroism. Five checks on `ayuso2019`.
- `dynamics.free_electron_ramsey` (Echternkamp et al., Nat. Phys. 12, 1000
  (2016)): additive composition of sequential PINEM interactions, Ramsey fringes
  and their Bessel law, phase-jitter decoherence, Talbot revivals under free
  propagation and the leakage of a two-level ladder qubit. New record
  `echternkamp2016` (6 checks).
- Two identities: the qubit fidelity in closed form against matrix square roots,
  and the BSV multiphoton boost from the Gauss–gamma ensemble against its closed
  form. The solid-state squeezed-driver item is promoted on the strength of the
  Rasputnyi implementation of v2.3.0.

## [2.3.0] — 2026-09-23

Three experiments that were cited but not modelled are now engines, at the
maintainers' request (survey Section 7).

- `hybrid.electron_heralded_light` (Arend, Huang, Feist, Yang, Henke, Qiu, Jeng,
  Raja, Haindl, Wang, Kippenberg & Ropers, Nat. Phys. 21, 1855 (2025);
  arXiv:2409.11300): spontaneous parametric electron–photon scattering in a
  waveguide, where each quantum an electron loses appears as one photon. The
  number-correlated joint state, the geometric loss spectrum against the driven
  PINEM ladder, the heralded Fock states and their g⁽²⁾ = 1 − 1/n, the thermal
  unheralded light, the effect of loss and background on a measured g⁽²⁾, the
  Klyshko efficiency, the electron–photon cross correlation 2 + 1/⟨n⟩ and a
  sampled Hanbury Brown–Twiss experiment. New record `arend2025` (8 checks).
- `expdata.nanotip_bsv_emission` (Heimerl, Mikhaylov, Meier, Höllerer, Kaminer,
  Chekhova & Hommelhoff, Nat. Phys. 20, 945 (2024); arXiv:2307.14153): order-n
  photoemission compounded with the driver's intensity law. The reference's
  extreme event is reproduced in closed form — 65 electrons at a mean of 0.27 has
  a Poissonian likelihood of 10⁻¹²⁸ — the imprinted electron bunching matches
  Γ(k+2n)Γ(k)/Γ(k+n)² to 2 per cent, and raising the driver from 1 to 16 modes
  drops P(N ≥ 30) from 1.3×10⁻³ to 6.2×10⁻⁷ against 2.5×10⁻⁵⁰ for coherent light.
  Record `heimerl2024` grows from 3 checks to 7.
- `qhhg.bsv_solid_hhg` (Rasputnyi, Chen, Birk, Cohen, Kaminer, Krüger, Seletskiy,
  Chekhova & Tani, Nat. Phys. 20, 1960 (2024); arXiv:2403.15337): BSV-driven
  harmonics in thin solids. The superbunching g⁽ⁿ⁾ = (2n−1)!!, the reference's own
  Husimi-average recipe (its Eqs. 6–7) shown to equal the moment enhancement to
  10⁻⁶, the fact that the averaging multiplies the yield without moving the
  power-law exponent, the measured 5–15× enhancement against the statistical
  ceiling, the single-shot span that reveals the whole power dependence where a
  coherent beam covers 7×10⁻⁷, and the damage statistics behind the reference's
  "gentle" driving. Record `rasputnyi2024` grows from 3 checks to 9.
- Three identities: compound electron bunching against its closed form, the
  Husimi quadrature against the moment enhancement, and the heralded g⁽²⁾ formula
  against a sampled HBT experiment.
- Name collisions with existing exports (a joint distribution and a Husimi
  average) were caught by the tests and resolved by renaming the new functions
  `electron_photon_joint` and `bsv_husimi_average`.

## [2.2.1] — 2026-09-22

- `qedhhg.jaynes_cummings` (Suman, Yi, Chekhova & Ivanov, arXiv:2609.06480): the
  third paper of survey item #3. A two-level atom in a cavity tuned to the third
  and fifth harmonics of a strong classical driver, propagated exactly in the
  truncated Fock space with the counter-rotating terms kept. The module provides
  the joint propagation, the semiclassical two-level reference and the coherent
  amplitude α_N = F_N∫dt d(t)e^{iNω_Lt} of the reference's Eq. (1), the dressed
  (Floquet) transition energy tracked through its anticrossings with its
  second-order Stark-shift estimate, the multi-photon resonance finder, and the
  photon observables: number, g², Mandel Q, the coherent and incoherent parts of
  the emission, quadrature squeezing, the Cauchy–Schwarz parameter R and the
  atom–light and inter-harmonic entropies. Reproduced: odd harmonics only (183:1);
  the Eq. (1) mean field to 0.3%; photon number ∝ F² to 0.3%; a photon number 7.9
  times the coherent baseline at any coupling, so the emission is not a displaced
  vacuum; the five-photon resonance of a detuned atom at the same drive strength
  from three routes (0.203, 0.203, 0.200); harmonics bunched (g² ≈ 9×10³) and
  squeezed below vacuum near it; and R = 12.3 between the third and fifth
  harmonics. Record `suman2026jc` (8 checks), one identity against the
  semiclassical route (0.006%).
- The provenance test's pinned preprint-derived count rises to 147 checks.

## [2.2.0] — 2026-09-22

A new engine family: second-quantized high-harmonic generation, where the
electron–photon wavefunction is propagated without semiclassical sampling or
perturbation theory (survey item #3).

- `qedhhg.atoms`, `qedhhg.envelopes`: the shared 1D model atoms (soft-Coulomb
  neon, short-range Gaussian neon, screened helium), the cavity coupling
  λ = √(8π/L_C) with its dipole self-energy, the optional absorber at the quiver
  length, and both references' pulse envelopes. Checked against the references:
  binding energies 0.7938 and 0.9059 against 0.7925 and 0.9037; a cavity of
  λ = 0.015 is 5.91 µm long against "~6 µm"; the letter's envelope integrates to
  4.88 cycles against "≈5" and gives an effective coupling of 0.0323 against
  0.032.
- `qedhhg.single_mode` (de-la-Peña, Neufeld, Even Tzur, Cohen, Appel & Rubio,
  J. Chem. Theory Comput. 21, 283 (2025); arXiv:2409.13614): the joint
  electron–photon wavefunction Ψ(x, y) of one active electron and one quantized
  driving mode, propagated by a split-operator step, with squeezed-coherent
  initial states, the harmonic yields, the electron–photon entanglement entropy,
  and the multi-trajectory Ehrenfest approximation the reference tests. The exact
  dipole converges to the classical-field one as the photon number grows (3.9%,
  1.5%, 0.24% at α₀ = 2, 4, 8 with the field held fixed) and the entanglement
  entropy falls with it; phase squeezing suppresses the plateau (y₇ = 0.68) while
  leaving the fundamental unchanged, and the trajectory method gives 0.855 for
  the same ratio. Record `delapena2025qed` (7 checks).
- `qedhhg.harmonic_modes` (de-la-Peña, Appel, Rubio & Neufeld, arXiv:2512.03987):
  one electron and two quantized harmonic modes starting in vacuum under a
  classical driver, with the photon state conditioned on the electron returning
  to its ground state, the correlation measures g² and R, and the focal average
  over the beam profile. Reproduced: harmonics strongly bunched (g² ≈ 4×10⁴)
  with the bunching falling with intensity; R > 1, violating the Cauchy–Schwarz
  inequality between the third and fifth harmonics (2.44, the same order as the
  reference's 1.7); photon number scaling as λ² to 2.7%; and the focal average as
  a log-uniform mixture whose R is not the mean of the individual values.
  Record `delapena2026entanglement` (7 checks).
- Two identities: the Fourier split-operator propagation against a Krylov
  exponential of the sparse finite-difference Hamiltonian (0.8%), and the Fock
  construction of a squeezed coherent state against its closed-form mean photon
  number.
- Three points recorded that the references do not state. The first reference's
  Eq. (9) as printed is not normalizable and assigns the squeezing to the wrong
  quadrature; the library uses the standard convention, which reproduces its own
  spectra. The photon coordinate grid needs a resolution rule, since the mode
  swings through its full amplitude during the pulse; without it the
  large-photon-number limit aliases silently. And the R parameter of the second
  reference converges far more slowly than photon numbers: refining the electron
  grid moves the photon number by 0.9% and R by 68%, so R needs a fine grid and
  the fourth-order propagator now provided.
- `api_stability.LAYERS` gains the `qedhhg` package; the provenance test's pinned
  preprint-derived count rises to 139 checks.

## [2.1.2] — 2026-09-22

The two open plan items.

- `expdata.stimulated_emission_tomography` (plan item S2.11; Liscidini & Sipe,
  Phys. Rev. Lett. 111, 193602 (2013)): a seeded scan of a photon-pair source —
  the stimulated spectrum of one arm as the seed crosses the other — on a
  synthetic double-Gaussian joint amplitude, with Poisson counting optional. The
  scan recovers the modulus exactly, and its Schmidt number matches the closed
  form (2.125) for a phase-free source; a chirped pump raises the true Schmidt
  number to 2.349 while the scan still reports 2.125, which is what the technique
  cannot see. Either arm may be seeded, and the error in the Schmidt number falls
  more than threefold per decade of seed photons. Record `liscidini2013`
  (6 checks), one identity.
- `theory.mott_source` (plan item S3.11, on the record of Lange, Hansen & Madsen's
  excitonic work, Phys. Rev. Lett. 135, 043603 (2025)): the exactly solved Hubbard
  chain as an order-2 emission source, tagged with U/4t₀ and the gap estimate.
  Its free limit reproduces the Bloch-band source: at U = 0 the exact many-body
  current equals the sum over the occupied Bloch orbitals to 3×10⁻¹⁴ and the
  connected kernel vanishes (10⁻¹³), while the interaction raises it by twelve
  orders of magnitude. Four checks added to `lange2025exciton` (8 in all).
- `api_stability.UPWARD_EDGES` gains the function-level edge theory → sources.

## [2.1.1] — 2026-09-22

Three detector and source presets (survey items #15, #18, #19).

- `measure.camera_entanglement` (Guitter, Courme, Vernière, Svihra, Nomerotski &
  Defienne, Opt. Lett. 50, 7532 (2025); arXiv:2506.09704): Tpx3Cam (256×256,
  6 ns) and 64×32 SPAD-array presets on `measure.EventSensorModel`, and the
  effect of accidental coincidences on EPR-Reid certification — widths read after
  subtraction, from Gaussian fits with and without offset, or as formal variances
  (which carry the accidental background's L²/6). A Gaussian fit barely sees a
  flat background, while formal variances lose certification above about one per
  cent of accidentals; with the accidental time constant calibrated to the
  reported Gaussian-fit thresholds (600 ns, 150 ns), formal variances fail even at
  the shortest windows, as the reference finds. Record `guitter2025` (6 checks),
  two identities.
- `xray_qo.xray_spdc_imaging` (Goodrich et al., arXiv:2310.13078; journal version
  Optica 13, 135 (2026) — Brookhaven NSLS-II and Stony Brook, not the Shwartz
  group as the survey had it): the 15 keV diamond (111) SPDC setup imaged on a
  Timepix3 detector; the energy–angle relation (degenerate angle 0.9965° against
  0.995°), the Eisenberger–McCall spectrum x(1 − x), the detector and beamstop
  acceptance (geometric pair acceptance 0.36 against the reported ~0.30 with ToT
  filtering; detector cut-offs 6.35/4.03 keV against ~6/~4 keV), accidental pump
  coincidences, and the ghost-imaging time at 4,145 pairs/hour through
  `applications.imaging.xray_ghost_imaging_budget`. The reported beamstop
  cut-offs are not reproduced by a centred beamstop. Record `goodrich2023`
  (7 checks, preprint numbers), two identities.
- `applications.pulsed_squeezed_microscopy` (Terrasson, Madsen, Grim & Bowen,
  arXiv:2601.15565): bright picosecond pulsed squeezing (−3.2 dB bright, −3.6 dB
  vacuum, −15.4 dB generated) on `applications.quantum_imaging.sensing_advantage`:
  the overall efficiency the levels imply (0.58), the reported asymmetric
  +2.7/−8.7 dB band as the image of a symmetric ±1.5% efficiency uncertainty, the
  microscopy SNR gain (2.09) or dose saving (52%), and the efficiency needed for
  −6 dB (0.77). Record `terrasson2026` (6 checks), one identity.
- The provenance test's pinned preprint-derived count rises from 119 to 132 checks
  with the two preprint records.

## [2.1.0] — 2026-09-22

- `propagation.time_varying_drude` (Horsley & Baker, Phys. Rev. A 111, 053511
  (2025); arXiv:2409.11873): a Drude medium whose carrier density changes in
  time, as in the plasma formed by strong-field ionization. The adiabatic
  permittivity ε_∞ − ω_p²(t)/ω(ω + iγ), Stepanov's causal model with its memory
  term (by quadrature, in closed form for a step, and by direct integration of
  the polarization), and the permittivities of the two macroscopic-QED
  Lagrangians — modulated coupling, which jumps at a step by
  −ω_p0(ω_p1 − ω_p0)/ω(ω + iγ), and modulated reservoir, which stays continuous
  and tends to Stepanov's model as the damping vanishes. The vacuum noise-current
  correlations: the fluctuation–dissipation theorem without modulation, and for a
  step an exact decomposition of the modulated-reservoir correlation into a direct
  part and a temporally reflected part centred on t = −t′, with the noise settling
  Δ²/2 above the new equilibrium; the modulated-coupling theory has no reflected
  part. Record `horsley2025` (8 checks), two identities.
- Survey item #2 (Gan et al., arXiv:2607.21248, cat states from H₂⁺) is not
  implemented: the preprint was withdrawn by its authors on 3 September 2026.

## [2.0.9] — 2026-09-22

- `qhhg.bec_harmonics` (Stammer, J. Phys. B 59 (2026), doi:10.1088/1361-6455/ae8630;
  arXiv:2509.19022): harmonics from an ideal Bose gas in an isotropic harmonic
  trap, above and below condensation. The trap gas (fugacity, shell occupations,
  condensate fraction against 1 − (T/T_c)³ with its finite-size correction); the
  harmonic amplitude of each atom configuration modelled as a single-atom
  amplitude times the diagonal Franck–Condon factors e^{−η²/2}L_n(η²) of the net
  momentum transfer; the purity of the resulting mixture of coherent states from
  the characteristic functions of the geometric occupations, checked against
  explicit enumeration; and the quadrature variance of mixtures of squeezed
  states. Checked: the reference's mixture above T_c and near-pure state below it
  for a condensate of definite number. Recorded as model findings: forward
  (phase-matched) emission transfers no net momentum and cannot tell
  configurations apart; the mixing is largest near T_c and noticeable only when
  the single-atom amplitude times the number fluctuation approaches the vacuum
  noise; grand-canonical condensate fluctuations would mix the state; and a
  mixture loses its squeezing only when it spreads the displacement by more than
  (1 − e^{−2r})/4. Record `stammer2026bec` (8 checks), two identities.

## [2.0.8] — 2026-09-21

- `theory.intraband_quantum_drive` (Gothelf, Lange & Madsen, Phys. Rev. A 111,
  063105 (2025); arXiv:2502.11803): intraband high-harmonic generation in ZnO
  driven by coherent, Fock, thermal and bright-squeezed-vacuum light, as the
  P-weighted average of semiclassical spectra in the Floquet limit. The ZnO band
  coefficients and filling of the reference; odd-harmonic strengths
  [Σ_l C_l J_n(l g̃₀|α|)]² averaged over the radial distribution of each driver;
  the reach-of-the-distribution cutoff l_max g̃₀(μ_P + 3σ_P) — 25.8 for coherent
  and Fock light, 58.7 for thermal light and 67.2 for BSV at ⟨N⟩ = 7.35×10¹¹; the
  perturbative law S(n) ∝ g⁽ⁿ⁾(0)⟨N⟩ⁿ (thermal n!, BSV (2n−1)!!); the photon
  number at which each driver leaves it; and the mean and variance of the
  generated field. A time-domain Fourier route checks the Bessel expansion. One
  correction recorded: Husimi moments are antinormally ordered, so ∫Q_Fock|α|² =
  n + 1 (the reference's Eq. A2 gives n) and the approximate representation's
  Mandel parameter is 1 rather than 3 + 2/n. Record `gothelf2025crystal`
  (8 checks), two identities; the existing `theory.sbe_quantum` engine, which
  follows the same picture, is now linked to the source.

## [2.0.7] — 2026-09-21

- `strong_field.squeezed_ati` (Rivera-Dean, Stammer, Figueira de Morisson Faria
  & Lewenstein, Phys. Rev. A 112, 063101 (2025); arXiv:2508.01621):
  above-threshold ionization driven by squeezed light, with the mutual back-action
  of electron and driving mode. The squeezed-frame coupling f(ξ, t), which
  oscillates between g e^{−r} and g e^{r}, and its vector potential F(ξ, t) with
  the strong-squeezing limits of phase and amplitude squeezing; the purity of the
  field right after ionization in closed form, √α[(α+s)² + 2s²]/(α+2s)^{5/2}
  with s = |F(ξ, t₁)|² and the Gaussian-model tunnelling amplitude, checked
  against a double quadrature; and the continuum displacement of Eq. 27 beside
  the mean-field form of Eq. 28. Checked: the exponential enhancement of the
  coupling; a pure field without squeezing; purity oscillations at twice the laser
  frequency, phase and amplitude squeezing a quarter cycle apart, widening with the
  squeezing; the amplitude-squeezed displacement even in the ionization time and
  zero at the field peak while the phase-squeezed and mean-field ones grow for
  earlier ionization; and a mean-field displacement that is not the zero-squeezing
  limit of Eq. 27. The saddle-point ionization times, negative volumes and linear
  entropies of the reference's Figs. 4–6 are recorded as not reproduced, as is
  its statement on the momentum dependence of the phase-squeezed displacement.
  Record `riveradean2025ati` (7 checks), two identities.

## [2.0.6] — 2026-09-21

- `semiclassical.squeezed_path_control` (Wang, Yang, Cui, He, Ou, Jin, Liao,
  Lan & Lu, Phys. Rev. A 112, 043119 (2025); arXiv:2509.20876 — the survey
  listed the authors from Cui onwards): quantum-path selection in HHG driven by
  squeezed light. The marginal of the positive-P representation of a squeezed
  coherent state (reference Eq. 18) in closed form, checked against a quadrature
  over β of the reference's starting expression; quantum-orbit path amplitudes
  from the universal return curves of the three-step model; the intensity
  sensitivity of each path's phase (at H71, 1600 nm, the long path's is nine
  times the short path's); and the coherence each path keeps under amplitude or
  carrier-phase noise. Reproduced: amplitude noise — the fluctuation of
  phase-squeezed light — washes out the long path and keeps the short one (a 1 %
  intensity spread leaves 0.98 of the short path and 0.21 of the long). Not
  obtained, and recorded as such: the reference's selection of the long path by
  amplitude-squeezed light, since a carrier-phase spread multiplies both paths by
  the same factor and its second-order amplitude rise changes the balance by
  about one per cent. The record also notes that the literal coherent average
  over the reference's marginal would suppress H71 of a coherent state by about
  e⁻¹⁹. Record `wang2025` (7 checks), two identities.

## [2.0.5] — 2026-09-21

- `structured_light.nonhelical_pecd` (Bouskila, Fleischer & Neufeld, Phys. Rev.
  Lett. (2026), doi:10.1103/jxjx-c8r1; arXiv:2512.12412): photoelectron chiral
  dichroism driven by light without helicity, together with plan item S5.4
  (chiral strong-field observables on imported channels). The reference's train
  of phase-coherent one-cycle pulses whose linear polarization turns from pulse to
  pulse; its instantaneous optical chirality (identically zero) and the handedness
  it carries across the delay; the reference's PECD definition; and an
  orientation-averaged pump–probe model — a wave packet launched by the first
  pulse and ionized by a rotated one, with the molecular response as input —
  averaged with an Euler-angle quadrature that is exact for the polynomial degree
  involved. Checked: the dichroism vanishes for one polarization, follows
  sin 2θ exactly in the angle between the pulses (zero at 90° and 180°), changes
  sign with the enantiomer and with the sense of rotation, equals half the
  reference's PECD of the forward yields, and oscillates with the delay at the
  wave packet's Bohr frequencies. The reference's CBrClFH spectra (2–8 %) and the
  sin θ terms of carrier-envelope-sensitive one-cycle pulses stay outside the
  model. Record `bouskila2026` (8 checks), two identities (optical chirality in
  the time domain against the complex-amplitude formula of
  `structured_light.chirality`; the exact orientation quadrature against Haar
  sampling).

## [2.0.4] — 2026-09-21

- `qhhg.emitter_ensemble_statistics` (Bojer, Cidrim, Abrantes, Bachelard & von
  Zanthier, Phys. Rev. A 112, L061701 (2025); arXiv:2411.17377): the photon
  statistics of light scattered by independent, coherently driven two-level
  emitters. The closed-form g⁽²⁾ of the reference in terms of the saturation
  parameter and the structure factors S(k), S(2k); the same correlation for any
  single-emitter state by expanding σ⁻ about its mean; the explicit many-body
  density matrix; the forward direction through the set-partition moments of
  `qhhg.optical_coherence`; the generalized structure factor of order m from
  integer partitions; and direction scans of disordered clouds. Checked: the
  three routes agree to 1e-10; a single emitter is perfectly antibunched; a chain
  superbunches to 4/(sN) + 2 − 2/N at destructive interference and antibunches as
  8sN; strong driving restores 2 − 2/N; exact destructive interference in a
  disordered configuration superbunches more than eight thousand times beyond the
  chain; intensity and bunching are anticorrelated with a Pearson coefficient of
  −0.33 averaged over 20 clouds (reported: −0.31). Record `bojer2025` (9 checks),
  two identities.

## [2.0.3] — 2026-09-21

- `strong_field.radiation_pressure` (Mao, He & He, arXiv:2608.15859): the
  nondipole momentum transfer along the propagation direction when a circularly
  polarized bright squeezed vacuum ionizes an atom. A coherent driver gives the
  linear law ⟨p_z⟩ = I/(4ω²c) + I_p/(3c); for bright squeezed vacuum the
  photoelectrons sample the Gaussian field-amplitude distribution weighted by the
  tunneling probability, whose two maxima sit at equal and opposite amplitudes
  ±A_s with A_s³ = 2κ³A_rms²/(3ω), so the field-dependent part scales as I^{2/3}
  with a prefactor set by I_p. `radiation_pressure_bsv` evaluates the average
  exactly and at the saddle: the local exponent falls from 0.72 at 10¹⁴ W/cm² to
  0.673 at 10¹¹ W/cm² as the saddle sharpens. The photon-number-resolved
  interference of the two branches (`parity_interference`,
  `parity_comb_energies`) makes neighbouring photon numbers enhance complementary
  combs spaced by 2ω. Record `mao2026` (7 checks), one identity tying the
  amplitude quadrature to the gamma-intensity ensemble of `bsv_ionization`.
  The reference's closed form for A_s is larger by 2^{1/3} than the maximum of
  its own Eq. 1 weight with the adiabatic exponent; both are reported, and the
  exponent 2/3 is unaffected.

## [2.0.2] — 2026-09-21

- `atto_interferometry.entangled_photoemission` (Berkane, Taïeb, Granveau,
  Salières, Bourassin-Bouchet, Lévêque & Caillat, Phys. Rev. A 111, L041101
  (2025); arXiv:2407.14139): complete retrieval of attosecond photoemission
  dynamics from the photoelectron's reduced density matrix when the photoelectron
  is entangled with an unresolved ion. `photoelectron_rdm`, `purity`,
  `schmidt_modes` (purification: the Schmidt modes are valid channel amplitudes
  for an unknown orthonormal basis of the ion), and `time_resolved_rdm`, the
  energy–time analysis of the reference — temporal amplitudes, build-up
  amplitudes, the time-dependent density matrix, purity, Schmidt weights and
  ionization rate — which is invariant under the unitary freedom of the
  purification, so the build-up retrieved from the measured density matrix alone
  equals the one from the true channels (`compare_retrieval`, exact to 1e-13).
  The demonstration source is the reference's scheme: an H₂-like molecule ionized
  by two identical 54.29 eV, 1.60 fs pulses, here a Franck–Condon model with Morse
  vibrational states (`franck_condon_amplitudes`, `vibronic_amplitudes`) that
  reproduces the 271 meV vibrational spacing and gives purities 0.942 and 0.471
  against the reported 0.95 and 0.48, Schmidt weights 97.0 % and 49.3 %/47.7 %
  against 97.6 % and 49.4 %/47.9 %, and a maximal decoherence rate of 1.08 fs⁻¹
  at 7.38 fs against 1.07 fs⁻¹ at 7.40 fs. Record `berkane2025` (11 checks),
  two identities. The comparisons with the reference's numbers are labelled
  `reference`: they test a model against published simulation values, and the
  `quantitative` kind stays reserved for measured data with uncertainties.

## [2.0.1] — 2026-09-21

- `theory.bloch_quantum_optics` (Rivera-Dean, Stammer, Maxwell, Lamprou, Ordóñez, Pisanty, Tzallas, Lewenstein &
  Ciappina, Phys. Rev. B 109, 035203 (2024); arXiv:2309.14435): nonclassical light after HHG in semiconductors in a
  Bloch-based description. Reproduced: short dephasing resolves the harmonic comb; interband emission dominates
  between the extreme band gaps; intraband motion dominates the fundamental's displacement and grows as T₂ shortens;
  the fundamental is more entangled without dephasing, reaching 0.456 against the reported 0.44 with one coupling
  calibrated at another field and observable; the reported fidelity pairs are self-consistent. Not reproduced, and
  recorded as such: the growth of the displacement up to 0.6 V/Å — the one-dimensional model turns over near 0.3–0.4
  V/Å where the populations along the minimum-gap path saturate. Record `riveradean2024bloch` (10 checks), two
  identities. The survey listed this paper under arXiv:2211.00033, which is the same authors' Wannier–Bloch treatment;
  both are registered.
- **Fix:** `theory.frameworks.conditioned_harmonic_entanglement` computed the
  entropy of the wrong state. It weighted the two branches equally instead of
  with one and −ξ, and represented the harmonic side by an overlap √s_B instead
  of s_B, so it returned the entanglement of an unconditioned sum (0.0036 bits
  where the conditioned state has 0.849 bits, confirmed by an explicit Fock-space
  calculation). Both errors are corrected; the test that encoded the old values
  now checks the conditioned state's limits against Fock-space numbers, and an
  identity ties the routine to the new closed form.
- The Bloch-based model returns its conditioned fundamental as a sum of Gaussians,
  a function-level import from `theory` into `nongaussian`; the edge is
  registered in the layering table with its reason (eleven function-level
  upward edges).

## [2.0.0] — 2026-09-21

Major release. It consolidates the survey-implementation programme recorded in detail under 1.81.0 below; the
public API is a strict superset of 1.81.0 (the API snapshot only grows), so existing code runs unchanged.

- **Quantum-optical HHG beyond the mean dipole.** `qhhg.strong_field_pairs` (strong-field pair generation:
  pair map from the connected two-time dipole correlation, even-q selection rule, primary and secondary cutoffs,
  Cherenkov-type matching, biphoton state), `qhhg.optical_coherence` (Glauber first- and second-order coherence
  of harmonic light: coherent/incoherent split, N² against N scaling, single-emitter antibunching, many-emitter
  g⁽²⁾ by set-partition expansion), `qhhg.parametric_factorization` (coherent, squeezed and Wigner-negative
  emission from the order of the dipole response), `qhhg.pair_driven_spectroscopy` (harmonic bunching as a probe
  of the emission mechanism), `qhhg.bsv_driven_tls` (the squeezed-picture BSV-driven emitter with driver Wigner
  negativity) and `qhhg.temporal_mode_drive` (when quantum-light driving reduces to a Husimi average).
- **BSV as a strong-field driver.** `strong_field.bsv_ionization` (effective-intensity boost of any rate law,
  driver-statistics inference, heavy-tail validity, phase-symmetric asymmetry, order-dependent Autler–Townes
  splitting, above-threshold ionization as photon subtraction) and `theory.bsv_matter` (unconditional classical
  mixtures and quadrature-heralded Dicke and cat states of matter).
- **Inference, measurement and channels.** `expdata.confidence_regions` (likelihood-ratio confidence regions
  with χ² and guaranteed-coverage thresholds), `dynamics.electron_tomography` (free-electron quantum tomography on
  the PINEM ladder) and `channels.leaky_cavity` (wanted and unwanted cavity losses with their own noise).
- **Structured light and the frontier** (phase S5): OAM certification and CGLMP values, self-torque, synthetic
  chiral fields, the spatiotemporal carrier, the OAM mode sorter, quantum illumination, engineered dissipation,
  the frontier watch-list and the positive-P plugin.
- **Registry.** 114 benchmark records, 92 cross-module identities (81 independent, 10 delegations, 1 shared
  helper), 362 validation checks, 1140 tests; every preprint source in the provenance registry carries verified
  metadata.
- **Fixes carried into this release**: `LindbladGenerator.steady_state` fixes the eigenvector phase before taking
  the Hermitian part; `ensembles.gauss_gamma_nodes` is built by Golub–Welsch and stable at every shape; Gauss–Hermite
  rules above two hundred nodes use SciPy's generator; several record attributions were corrected (see 1.81.0).

## [1.81.0] — 2026-09-18

Phases 0–6 of the core-architecture programme, closed against the design: the contracts and services
(Phase 0, no new physics), the first cores built on them (Phase 1: mode
algebra, the cumulant ladder, the generalized ensemble), the hybrid
matter–field core with the route planner (Phase 2), and the open-system core
(Phase 3: Lindblad dynamics with Markov evidence, quantum regression feeding
the cumulant ladder, few-mode input–output, detector dynamics, the
macroscopic-QED validity layer, dissipative propagation), and the completed
measurement core (Phase 4: detector response, arrays and cameras,
coincidence extraction, detector tomography and calibration, anytime-valid
inference, measurement plans), and the first domain engines assembled on the cores (Phase 5: pair
generation, chaotic X-ray sources, atom optics, the dynamical-symmetry
engine and field chirality, integrity checks), with a generated coverage
matrix and core escape log, and the scale-out (Phase 6: refusal telemetry,
opt-in backends, structured Gaussian algebra, distributed execution, the
performance harness with a capacity matrix, low-rank tomography, and a
tensor-network representation shipped as an external plugin).  Every existing public signature is unchanged; old names delegate to
the new services.

### Added
- `conventions` (level 0): the one definition of the quadrature ordering, the
  symplectic form (`conventions.omega`), the vacuum covariance, the emission
  sign, the loss map, the time-ordering of the pair moment and the dB signs,
  with `describe()` for result provenance.
- `modes` (level 0): `Mode` (carrier, label, centre, width, basis) and mode
  specs, builders (`harmonic_spec`, `schmidt_spec`, `oam_spec`,
  `polarization_spec`, `merge`) and `compatible` / `require_compatible`.
  `MultimodeGaussianState` carries an optional spec that `loss` and `reduced`
  propagate; the rank-one and connected-kernel harmonic routes attach a
  frequency spec; the identity registry checks specs before comparing states
  (`assert_modes_compatible`, used by the legacy-reduction identity).
- `numerics` (level 0): `quadrature.weights` / `integrate` / `double` (the one
  trapezoid rule every correlation integral now uses: the kernel, Hubbard and
  cavity routes call it), `grids.size_for` / `nyquist_report` /
  `resolution_report`, `convergence.refine` / `richardson`, and the truncation
  guards `fock_guard` (top-level population, not the norm), `component_guard`,
  `rank_guard`.
- `capability` (infrastructure): the error taxonomy (`UltrafastQError`,
  `UnsupportedCapability`, `BudgetExceeded`, `RegimeViolation`,
  `ConvergenceFailure`, `ConventionMismatch`), `Budget`, `CostModel`,
  `Capability`, the registry and `query`, seeded for the shipped engines with
  their documented regime bounds.
- `states.protocol` (`StateProtocol`, `Moments` with the time-ordered pair
  moment and `squeezing_coefficient`) and `states.convert`: a conversion
  lattice with registered edges (`G->L`, `G->F`) that refuse with a diagnostic
  (`BudgetExceeded` on the Fock top-level population) instead of approximating.
- `channels` (level 1): `GaussianChannel` (X, Y, d; `loss`, `amplifier`,
  `rotation`, `squeezer`, `identity`; `compose`, `on`, `physicality_margin`,
  `classify`, Holevo's entanglement-breaking criterion, `bounds` with the
  Caves added-noise floor, the entanglement-breaking thermal threshold and the
  repeaterless ceiling), `KrausChannel`, `ComponentChannel`,
  `StochasticChannel`, `ProbabilisticMap`, `compose`.
  `MultimodeGaussianState.loss` delegates to `GaussianChannel.loss`.
- `povm` (level 1): `POVM` with ordered `pre` channels, `OutcomeSpec`,
  `probability` / `sample` / `fisher`; the distribution channels
  `EfficiencyChannel` and `JitterChannel`; adapters `from_click_detector`,
  `time_binned_click_povm`, `from_pnr`, `from_homodyne`.
- `observables` (level 1): `Observable` with declared `Requirements`, the
  registry (`min_variance`, `mean_photons`, `g2`, `log_negativity`,
  `squeezing_coefficient`) and `evaluate`, refusing on representations that
  cannot supply what an observable needs.
- `benchmarks.anchors`: the reference map (60 verified references over 25
  entries) rendered to `docs/anchor_map.md` and asserted by the suite.
- `modes.algebra` (Phase 1): `overlap_matrix`, `unitary_to_symplectic`,
  `basis_change` (passive symplectic plus spec relabelling), `schmidt` on any
  carrier with the two conventions (`"amplitude"`: squared singular values of
  a joint amplitude; `"intensity"`: singular values of a normalized covariance,
  the supermode count), `supermodes`, `mode_filter` (local-oscillator mismatch
  as a loss channel) and `mode_selective_povm` (a quantum-pulse-gate-type
  measurement). One routine reproduces `bsv_source.schmidt_spectrum` (the
  geometric law, to 1e-15) and `expdesign.schmidt_mode_decomposition` (to
  1e-14).
- `correlations` (Phase 1, level 2): `Cumulants` — connected correlation
  functions of a source as *contractions* (never tensors): `moments()` (the
  order-2 rung, equal to the connected-kernel route to 4e-17), `third()` (the
  order-3 rung: the third connected cumulant of the emitted mode from the
  time-ordered three-point function, contracted in O(n²) through the
  separability of the ordered product), `deficit()` (|κ₃|/|κ₂|^{3/2}),
  `classify()` (coherent / gaussian / non-gaussian by the first non-zero
  cumulant) and `to_state("G")`. `cumulants_from_kernel`,
  `two_level_three_point`, `cumulants_from_two_level_oracle`. Against the
  exact joint simulation the third cumulant agrees to 1e-3 at g = 0.0025 and
  2.9e-2 at g = 0.01, growing linearly with the emitted photon number;
  the two-level emitter's Gaussianity deficit is 2.0. The oracle returns
  `kappa3`, its propagators and trajectory.
- `ensembles` (Phase 1, level 2): `Ensemble` of states, channels or
  parameters with `average`, `mean_member` (the Gaussian mixture's mean and
  covariance), `bias_report` (ensemble average against the averaged member),
  `convergence`, `validity`, `sample`; `stratified_nodes` (equal to the legacy
  intensity-node sampler bitwise), `gauss_gamma_nodes` (exact for the gamma
  moments), `focal_volume` (thin target closed form and Gaussian beam),
  `fluctuating_channel`.
- `hybrid` (Phase 2, level 2): `MatterSpec` (few-level, ladder with shift
  structure, channels with quarantined `MatterImport`), `FieldSpec` with a
  `Frame`, `HybridState` (pure or mixed, dense, with `HybridDiagnostics`:
  Schmidt rank across the matter|field cut, top-Fock population, in-frame
  residual), `FrameTransform` (the displaced frame for bright modes with
  lab-frame read-out), operations (`reduce_matter`, `reduce_field` with a
  Gaussianity check, `condition`, `entanglement` by entropy / log-negativity /
  Schmidt rank, `chsh`, `joint_distribution`, `coherence`), closed-system
  `propagate` (dense exponentials or sparse Krylov, midpoint scheme, with
  `propagate_converged` recording the step convergence; dissipators raise with
  a pointer to the open-system core), and sources: `TwoLevelEmitterSource`
  (the oracle's joint problem, reproduced to 2e-4 in α, 8e-4 in M, 5e-3 in
  the squeezing coefficient and 1e-3 in κ₃, independent of the coupling),
  `JaynesCummingsSource` (vacuum Rabi cos²(gt) to 1e-14) and `PINEMSource`
  (energy comb on the ladder; the classical Bessel law J_n(2|g|)² is
  approached as the field's photon number grows: 1.1e-2 at n̄ = 9, 5.5e-3 at
  n̄ = 36; edge population reported).
- The planner: `capability.Request`, `Route`, `plan()` (cheapest engine that
  provides the target, meets its requirements, contains the request in its
  regime and fits the budget; every rejection recorded with its reason) and
  `explain()`; joint matter–field targets are served only by the hybrid core.
- `open_systems` (Phase 3, level 2): `LindbladGenerator` with a `MarkovReport`
  (bath/system timescale ratio, spectral flatness; routes outside the declared
  regime raise `RegimeViolation`), dissipator builders (`decay`, `dephasing`,
  `thermal_pair`, `collective_decay`), two backends (`evolve_superoperator`,
  the dense reference; `evolve_trajectories`, Monte-Carlo wave functions built
  on the Phase-1 `Ensemble` with per-trajectory seeding and a sampling error),
  `two_time` / `g2_tau` / the incoherent `emission_spectrum` by the quantum
  regression theorem, and `cumulants_from_lindblad` — a dissipative emitter
  as a light source through the cumulant ladder (step propagators
  precomputed; equal to the closed-system kernel route to 1e-17 with no
  dissipators; emitter decay degrades the squeezing).
  Anchors: exponential decay and coherence to 2e-16, Bose steady state with
  detailed balance, resonance-fluorescence g2(0) = 0, the Mollow triplet at
  0 and ±Ω with 1:3:1 heights.
- `open_systems.frames`: `rotating_frame`, `UnitScaling` (times in 1/Γ₀,
  energies in Γ₀), `stiffness` and `require_tractable` (a 14.4 keV / 4.7 neV
  problem is refused in the lab frame and named its remedy).
- `open_systems.io_modes`: `LayeredStructure` and a Parratt transfer-matrix
  `reflectivity` with absorptive nuclear Lorentzian layers, `few_mode_fit`
  (greedy Lorentzian poles with monotone residuals and `n_modes_for(tol)`;
  the reduction reports its own error) and `few_mode_generator`.
  `xray_qo.nuclear_cavity_generator` / `collective_lamb_shift` /
  `single_excitation_eigenvalue`: the collective Lamb shift and superradiant
  width from the effective non-Hermitian Hamiltonian, reproducing the
  adiabatic-elimination formulas of `NuclearCavity` in their limit
  (kappa/(g sqrt N) = 100: 3.001 vs 3.000) and flagging strong coupling
  where they fail (20 % at kappa/(g sqrt N) = 4). `delta_c` follows
  `NuclearCavity`'s convention (nuclear minus mode), stated.
- `open_systems.detectors`: `DeadTimeModel` (non-paralyzable and paralyzable,
  with corrections that refuse beyond saturation), `AfterpulseModel`,
  `RecoveryModel`, `DetectorDynamicsChannel` (a POVM pre-stage on click
  probabilities), `g2_bias`, `simulate_counts` (the Monte-Carlo reference:
  the renewal law holds over four decades of rate).
- `open_systems.macroscopic`: `channel_from_green_function` — the loss channel
  of an absorbing slab from its complex index with fluctuation–dissipation
  noise, equal to `GaussianChannel.loss` exactly in the stated limit
  (homogeneous, weak dispersion, far field, T = 0) and reporting which
  condition fails otherwise (`MQEDReport`).
- `propagation.quantum_open`: `ionization_gated_channel` (loss plus phase
  diffusion as a stochastic mixture of rotations), `MixtureMoments` and
  `propagate_open` (first and second moments of a Gaussian mixture carried
  exactly in O(1) memory through any layout), `mixture_moments`,
  `nonclassicality_length`.
- `measure.response` (Phase 4): `ConfusionMatrix` (row-stochastic; `apply`,
  regularized `invert` with an `UnfoldingReport` that refuses a singular
  saturated matrix, `bias`), `efficiency_confusion` (equal to binomial
  thinning to 1e-17), `TESResponse` (energy-resolution blur ∝ √n and
  saturation compression), `SPADResponse`, `SNSPDResponse`, each with
  `calibration_requirements()`.
- `measure.arrays`: `PixelGrid`, `ReadoutNoise` (σ, spatial covariance,
  clock-induced charge, hot pixels), `EMCCDModel` (gamma-distributed
  multiplication with the excess-noise factor, correlated read noise,
  thresholding), `SPADArrayModel` (crosstalk), `QCMOSModel`, and
  `correlation_bias` — the closed-form subtraction of the sensor's own
  variance contributions, which recovers the Poisson variance with no
  manufactured correlation on the null and keeps a real illumination
  correlation (checked against simulated frames).
- `measure.coincidence`: `FrameBased` and `EventBased` extractors,
  `accidentals`, `car`, `simulate_pair_source`, `frames_from_events`; with
  matched windows the two extractors agree within their errors.
- `expdata.detector_tomography`: `reconstruct_povm` (phase-insensitive POVM
  from coherent probes as bounded linear least squares with completeness and
  smoothness; refuses under-informative or over-bright probe sets and reports
  residual, condition number and fidelity to a model), `probe_matrix`,
  `click_povm_model`.
- `expdata.absolute_calibration`: `klyshko_efficiency`, `nrf_efficiency`,
  `squeezing_efficiency` returning a `CalibrationResult` with its assumption
  list, and `cross_check_calibration`, which names the assumptions the routes
  do not share.
- `expdata.pvalues` / `expdata.anytime`: `PValue` with a mandatory assumption
  class (iid_asymptotic, parametric_bootstrap, size_calibrated,
  anytime_valid), the Gaussian-mixture `e_process`, `anytime_test` (valid at
  any stopping time by Ville's inequality), `fixed_sample_test`,
  `optional_stopping_report` (under 'stop when significant' the fixed-n test's
  size is 0.23 at α = 0.05 while the e-process holds 0.04) and
  `sequential_budget` (the price of anytime validity, quantified).
- `povm.plans`: `MeasurementPlan` (Fisher information, Fisher matrix,
  Cramér–Rao standard error, shot `budget`, simulated `Certification` with an
  assumption-tagged p-value).
- `hybrid.IonizationBackActionSource`: the back-action of an ionization event
  on a bright driver in the displaced frame (ionization amplitude linearized
  in the field quadrature); conditioning on ionization displaces the driver
  and leaves a non-Gaussian conditional state; κ = 0 gives no back-action.
- `qhhg.pair_generation` (Phase 5): `PairSource` — the pair moment of a
  dipole source on a joint harmonic grid as its two-photon amplitude, with
  `pair_rate`, `joint_schmidt` (the carrier-polymorphic routine of the mode
  algebra), `pair_entanglement` and `single_mode_limit` (equal to the
  connected-kernel route to 1e-18 on one mode).
- `xray_qo.chaotic`: `ChaoticSource` (negative-binomial photon statistics,
  gamma pulse-energy law, the source's intensity ensemble on the Gauss-gamma
  nodes, degeneracy), `hbt_contrast` with the finite-resolution correction,
  `mode_number_from_contrast` (states the resolution bias it removes),
  `seeded_vs_sase`.
- `atom_optics` (new, level 2): `FourWaveMixingSource` (gain law, cascading),
  `MatterWaveTwinBeams` on the `atom` carrier, `number_difference_variance`
  (the matter-wave observable, named as distinct from two-quadrature
  squeezing), `noise_reduction_factor` (1 − η for ideal twin beams),
  `light_atom_dictionary`.
- `symmetry` (new, level 1): `FieldComponent`, `FieldSymmetry`,
  `symmetry_from_field` (the dynamical symmetry C_{r+1} of counter-rotating
  colours, the half-cycle symmetry of a linear drive, the continuous symmetry
  of one circular colour, a crystal's C_N), `selection_rules`,
  `breaking_witness`. The hard-coded bicircular table is reproduced with zero
  mismatches for r = 2..6 and becomes a test of the engine.
- `structured_light.chirality`: `optical_chirality_density`,
  `degree_of_chirality`, `maximally_chiral`, `polarization_ensemble_from_husimi`
  and `chirality_distribution` — the distribution of a drive's chirality
  under its quantum fluctuations, on the generalized ensemble.
- `applications.integrity`: `plob_ceiling`, `key_rate_with_ceiling` (a key
  rate above the repeaterless ceiling is refused; every TMSV rate the library
  computes lies below it) and `etpa_detectability` (flux–time requirement at a
  stated significance, with flags against published upper bounds).
- `benchmarks.coverage`: `coverage_matrix()` generated from the engines'
  declared core dependencies, `core_fingerprint()` and `escape_log()`; against
  the Phase-4 core the domain engines required zero core changes (the only
  changed core file is `capability.py`, the registration mechanism, listed
  separately).
- Phase S4 of the survey-implementation plan — detection, inference and
  applications (no core change): `measure.multiplexed_click_moments` (g(n)
  from time-multiplexed click statistics through the exact inclusion–
  exclusion click distribution; the estimator saturates at higher flux),
  `measure.EventSensorModel` (per-pixel time stamps with jitter, dark rate
  and dead time, feeding `EventBased`), `observables.moment_matrix` /
  `moment_matrix_witness` (Vogel; Shchukin–Vogel, second order),
  `measure.rainbow_kraken_signal` / `rainbow_kraken_reconstruct` (the
  single-scan KRAKEN variant, exactly equal to the multi-scan
  reconstruction) with `fidelity` and `physical_projection`,
  `atto_interferometry.attosecond_hom`, `expdata.covariance_map` /
  `partial_covariance_map`, `expdata.permutation_reference` (the
  size-calibrated non-i.i.d. reference for correlation witnesses),
  `expdata.self_guided_tomography` (SPSA on the fidelity),
  `applications.ghost_imaging_with_sensor` (with its thermal-light mimic),
  `undetected_photon_visibility`, `quantum_oct_resolution`, `rayleigh_curse`
  (direct imaging against mode sorting), `sensing_advantage`. The existing
  finite-size CV-QKD module (`applications.qkd_finite_size`) covers S4.10; a
  duplicate written for it was removed. Twelve records (Avenhaus 2010,
  Ndagano 2020, Lyons 2018, Frasinski 1989, rainbow KRAKEN 2025, Vogel /
  Shchukin–Vogel, Ferrie 2014, Pittman 1995 / Bennink 2002, Lemos 2014,
  Tsang 2016, Abouraddy 2002 / Nasr 2003, Pooser 2020 / Dowran 2018) with
  twenty checks; five identities (`rainbow_vs_multiscan_kraken`,
  `moment_matrix_order2_vs_gaussian_nonclassicality`,
  `event_sensor_vs_frame_sensor_on_one_illumination`,
  `self_guided_vs_compressed_sensing_on_one_state`,
  `multiplexed_clicks_vs_photon_number_moments`), 64 registered.
- Phase S5 of the survey-implementation plan — structured light, certification
  and the frontier: `structured_light.cglmp_value` (the Collins–Gisin–Linden–
  Massar–Popescu Bell value of a two-photon OAM amplitude, reproducing 2√2,
  2.8729, 2.8962 and 2.9324 for d = 2, 3, 4, 8), `certified_dimension` (a
  conservative Schmidt-number witness from a coincidence matrix),
  `self_torque` (time-dependent harmonic OAM from two delayed vortex drivers;
  one driver reduces to the selection rule), `synthetic_chiral_field` and
  `enantiosensitive_signal` (locally chiral ω–2ω fields whose handedness flips
  under the mirror; the molecular response stays an import),
  `angular_fisher_information` (4 l² per photon); the `spatiotemporal` mode
  carrier (`modes.stov_mode`, `separable_mode`, `spatiotemporal_overlap`,
  `stov_schmidt`; an STOV of charge 1 is a two-term space|time Schmidt state)
  under the `separable_product` overlap rule; `povm.from_mode_sorter`
  (efficiency and crosstalk); `applications.quantum_illumination` (the 6.02 dB
  error-exponent advantage, receiver-independent); `open_systems.
  dissipative_preparation` (engineered dissipation with the target as unique
  fixed point); `benchmarks.watchlist` (twelve frontier items, each with a host
  engine and a promotion rule, enforced by a test); the external plugin
  `packages/ultrafastq-positivep` (positive-P samples for thermal states and the
  exact doubled-phase-space Gaussian of a two-mode squeezed vacuum, moments with
  error bars; its capability is flagged `no_squeezing_claims`, which the planner
  already bars from squeezing targets). Seven records (Dada 2011, Rego 2019,
  Ayuso 2019, Chong 2020, Tan 2008, Poyatos 1996, Berkhout 2010; 15 checks) and
  five identities (69 in total; external packages are opaque to the static
  call-path analyzer).
- `qhhg.temporal_mode_drive` (González-Monge, Reibnitz Willemann & Feist,
  arXiv:2512.06602): when is HHG driven by a quantum state of light just an
  average of semiclassical calculations? In the positive-P representation of any
  input state, P(α, β*) = e^{−|α−β|²/4} Q((α+β)/2)/(4π); keeping the diagonal
  α = β averages semiclassical responses over the Husimi function, and the
  off-diagonal part is where a genuine quantum effect of the driving statistics
  would have to live (`positive_p_weight`, `diagonal_marginal` — the difference
  variable integrates out exactly, leaving Q). The paper bounds the correction
  below 10⁻⁴ for its atomic model because free-space HHG needs ~10¹¹ photons.
  The module makes the mechanism exact on the one strongly driven model where
  every side has a closed form — a two-level emitter resonantly driven by a
  quantized mode: the exact Poisson Fock sum (checked against explicit Fock-space
  propagation), the Husimi-averaged Rabi result, and a single classical field.
  At a fixed classical field and a fixed pulse of three Rabi cycles, the
  deviation of the diagonal approximation falls as 1/n̄ (fitted −0.91); with few
  photons the exact dynamics revives within the pulse and the Husimi average
  cannot; and past the collapse the approximation fails at any photon number,
  because the Husimi function carries one unit of vacuum noise (its ⟨|α|²⟩ is
  exactly n̄ + 1, an identity). `photon_number_for_intensity` reproduces the
  ~10¹¹ free-space estimate (1.2 × 10¹¹ at 10¹⁴ W/cm², 1 µm², 30 fs) and
  `photons_for_field` shows the photon number needed for a strong field scales
  with the mode volume. Record `gonzalezmonge2025` (8 checks: four analytic,
  three signature, one reference), two identities (the Husimi one declared a delegation: the grid average
  calls the Husimi function it integrates), one watch-list item.
- Corrected attribution: the survey gap report listed arXiv:2602.04370
  ("Limitations of an approximative phase-space description in strong-field
  quantum optics") under Stammer and Lewenstein; its authors are R. V. Gothelf,
  L. B. Madsen and C. S. Lange. It is registered with that attribution and sits
  on the watch-list beside the implemented exactly solvable counterpart.
- `qhhg.optical_coherence` (Stammer, Rivera-Dean & Lewenstein, arXiv:2504.13287):
  Glauber optical coherence of harmonic radiation. In the Heisenberg picture a
  harmonic mode that starts in the vacuum is pure source field, so every field
  correlation becomes a dipole correlation. `dipole_correlations` gives the
  non-time-ordered ⟨d(t₁)d(t₂)⟩ the spectrum needs (its time-ordered connected
  form is exactly the pair-generation module's C_xx, checked as an identity);
  `spectrum_decomposition` splits the spectrum into the coherent part
  |⟨d(ω_q)⟩|² — exactly the semiclassical HHG spectrum, odd harmonics only — and
  the incoherent part from dipole fluctuations, with the two-level sum rule
  ⟨d⟩² + ⟨Δd²⟩ = 1 exact at every instant; `coherent_fraction` carries the N² and
  N scalings that make many-emitter spectra coherent, the reason semiclassical
  theory has worked for decades; `first_order_coherence` confirms |g⁽¹⁾| = 1.
  Second order: the harmonic source term is an operator on the emitter, so
  `g2_zero` gives ⟨S†S†SS⟩/⟨S†S⟩² exactly, and `normally_ordered_moments` extends
  it to N uncorrelated emitters by a set-partition expansion (checked against the
  explicit tensor product). A single emitter in its nonclassical regime — weak
  resonant driving, the resonance-fluorescence case the paper starts from —
  radiates mostly incoherently and is antibunched, g⁽²⁾(0) ≈ 0.12, and many
  emitters return g⁽²⁾(0) to one. Record `stammer2025` (8 checks: four analytic,
  four signature), two identities. Stated plainly in the module: the paper's
  single-atom numbers (incoherent dominance at high orders, g⁽²⁾(0) ≈ 5 × 10⁻³ at
  the 11th harmonic) come from an SFA continuum sum that a two-level emitter
  cannot reproduce; the model-independent results are the ones checked exactly.
- `channels.leaky_cavity` (Semenov, Vasylyev, Vogel, Khanbekyan & Welsch, Phys. Rev. A 74, 033803 (2006)): a cavity
  mode with a wanted loss port (the coupling mirror) and an unwanted one (absorption and scattering), each with its
  own Langevin noise — the bookkeeping the modified Langevin-noise formalism of macroscopic QED formalizes for
  material absorption and radiative leakage. Three results are exact: the steady-state occupation is the rate-weighted
  average of the two baths (`rate_weighted_occupation`, cross-checked against a Lindblad null vector with one jump
  pair per bath); on resonance the two-port cavity is a beam splitter, |r|² + |t|² = 1 at every detuning, with the
  unwanted port as the extra input of the paper's replacement scheme and critical coupling absorbing everything
  (`resonant_scattering`, `resonant_channel` as a library Gaussian loss channel); and the output squeezing of a
  degenerate parametric oscillator is capped at 1 − η by the escape efficiency η = κ_out/κ (`opo_output_spectrum`,
  Collett–Gardiner spectra), so unwanted losses of the order of the wanted ones — typical of high-Q optical cavities —
  hold the output to 3 dB even though the ideal output could approach perfect squeezing while the intracavity field
  never exceeds 3 dB. A warm absorber turns a squeezed input into excess noise.
- `dynamics.electron_tomography` (Jeng & Ropers, arXiv:2508.17594): quantum tomography of free electrons on the PINEM
  energy ladder. A photon-induced near-field interaction turns a monochromatic electron into the Bessel comb c_n =
  J_n(2|g|)e^{inφ}, whose conjugate variable is the optical phase, and the Wigner function on that cylinder has the
  energy spectrum and the temporal profile as its two marginals. Three consequences are carried and checked: straight
  after the interaction the electron carries *pure phase* — by Jacobi–Anger ψ(θ) = exp[2i|g|sin(φ−θ)], so the temporal
  profile is flat and `pulse_fwhm_fraction` reports no width rather than a number read off numerical noise; the Wigner
  ridge follows the instantaneous energy 2|g|cos(φ−θ), the sinusoidal acceleration and deceleration of the electron by
  the field; and free-space dispersion is a *shear* of the cylinder, so `optimal_compression` finds the attosecond
  train near β ≈ 1/(2|g|). Tomography itself reuses the library's electron homodyne: `measured_spectra` builds the
  phase-resolved POVM and `reconstruct_density_matrix` inverts it by the RρR iteration — fidelity 0.998 from six probe
  phases against 0.115 from one, which is the paper's tomographic-completeness claim made concrete. Record `jeng2025`
  (8 checks), two identities, two watch-list items: the continuous-variable scheme of Fang et al. (arXiv:2606.25397),
  left unimplemented because the preprint supplies no explicit inversion map to check against, and the well-posedness
  analysis of Oberender (arXiv:2603.15058), which would separate recovered coherence from prior.
- `qhhg.parametric_factorization` (Gonoskov, Hünecke & Gräfe, arXiv:2512.23156):
  where the nonclassicality of high-harmonic light comes from. The parametric
  factorization leaves the light mode carrying the electron's action as a
  coordinate-dependent phase, ψ(q) ∝ e^{−q²/2} exp[−iS(q)] with d(q) = ∂S/∂q, and
  the whole quantum-optical character follows from how the dipole depends on the
  mode coordinate: a constant dipole is a displacement (the light stays
  coherent), a dipole linear in q is a symplectic shear (pure squeezing, det V
  held at 1/4), and any higher-order nonlinearity is a phase no symplectic map
  can absorb, so the Wigner function turns negative. `phase_state`,
  `state_moments`, `wigner_from_wavefunction`, `classify_response` and
  `shear_symplectic` make that ladder computable and checkable; `emitter_scaling`
  carries the multi-emitter route (N emitters in one mode multiply every action
  coefficient by N, so squeezing, negativity and photon number all grow), and
  `independent_emitter_bunching` gives the control case — an incoherent ensemble
  adds cumulants rather than amplitudes, so the normalized bunching falls as 1/N
  and looks classical. Record `gonoskov2025` (8 checks), two identities (the two
  conventions for Wigner negativity, ∫|W| − 1 = 2V₋, and the shear squeezing
  against its closed form).
- `qhhg.pair_driven_spectroscopy` (Lyu, Sun, Yi, Li, Liu, He, Gong, Ivanov & Liu,
  arXiv:2604.06707): high harmonics in a solid driven by entangled photon pairs,
  and the bunching of those harmonics read as a probe of the emission mechanism.
  A harmonic of local nonlinearity n responds to the driver's intensity as
  S ∝ Iⁿ, and a driver with gamma-distributed intensity of shape M gives
  g⁽²⁾ = Γ(M+2n)Γ(M)/Γ(M+n)² — the central binomial coefficient C(2n,n) for
  thermal light, (4n−1)!!/((2n−1)!!)² for squeezed vacuum (so g⁽²⁾ = 3 at n = 1),
  and one for a coherent driver, which transfers no bunching at all.
  `harmonic_g2`, `effective_nonlinearity_from_g2` (the inverse, which is unique
  because g⁽²⁾ is strictly increasing in n), `cross_correlation_map` for the
  non-degenerate configuration — bunched everywhere when the two modes share the
  driver's fluctuation, identically one for independent drivers, so the
  correlation is quantum-induced rather than a detection artefact — and
  `sbe_nonlinearity_scan`, which reads n_q off the library's own
  semiconductor-Bloch engine with its fit uncertainty. Because g⁽²⁾ rises
  monotonically with n, a turnover against harmonic *order* can only be a change
  of mechanism: the scan shows n_q tracking the order at low orders and falling
  below it in the plateau at every driving strength tested, and the resulting
  g⁽²⁾ curve loses monotonicity where the perturbative reference n_q = q keeps
  climbing. Record `lyu2026` (9 checks), two identities.
- Corrected description: the survey gap report described this work as entangled-
  pair streaking, with a joint spectral amplitude weighting two-photon XUV
  ionization amplitudes. The paper is about driving solid-state high-harmonic
  generation with entangled pairs and using the harmonic photon statistics as
  the probe; the implementation follows the paper.
- `expdata.confidence_regions` (Blume-Kohout, arXiv:1202.5270): likelihood-ratio
  confidence regions for tomography, the region estimator the inference layer
  was missing. A point estimate has probability zero of being right, so a
  tomographic claim only means something as a region: R̂_α = {ρ : λ(ρ) < λ_α}
  with λ(ρ) = −2 log[L(ρ)/max L]. `mle_state` (RρR), `loglikelihood_ratio`,
  `multinomial_deviance`, and `probability_ratio_statistic`, which shows the
  optimality argument — the minimum-average-volume region is the
  probability-ratio region for any volume measure, and the least-favourable
  ansatz Pr(D) ∝ max_ρ Pr(D|ρ) turns that ratio into the likelihood ratio.
  Both thresholds are carried: `chi2_threshold` from the Gaussian ansatz, which
  is correct only on average because tomographic data are multinomial, and
  `robust_threshold`, solving the paper's bound (Eq. 14) for a threshold that
  guarantees coverage. `coverage_simulation` measures the difference — the χ²
  region lands at 0.900 against a nominal 0.9 while the robust region reaches
  0.997, at about twice the volume — and `ellipsoid_leakage` shows the failure
  mode being replaced: a Gaussian error ellipsoid with the same coverage around
  a state at Bloch radius 0.9 puts 37 % of its mass outside the state space,
  while likelihood-ratio regions contain only physical states by construction.
  Record `blumekohout2012` (9 checks), two identities (the log-likelihood ratio
  against the saturated-model deviance, and the RρR estimator against linear
  inversion for interior data), one watch-list item.
- Corrected attribution: the survey gap report listed this work as
  "Christandl–Renner, arXiv:1202.5270". That identifier is Blume-Kohout's
  likelihood-ratio paper; Christandl and Renner's construction is
  arXiv:1108.5329 / Phys. Rev. Lett. 109, 120403, and is a genuinely different
  scheme — proved rather than asymptotic, but with much larger regions. The
  provenance registry records the correction and the watch-list carries the
  Christandl–Renner alternative with what it would need.
- `theory.bsv_matter` (Imai, New J. Phys. (2026), arXiv:2605.30224): heralded
  macroscopic quantum states of matter driven by bright squeezed vacuum, in the
  external-field approximation with the Janszky representation of squeezed
  vacuum as a one-dimensional Gaussian superposition of coherent states. Driving
  alone leaves the matter in a **classical mixture** — the quantum Fisher
  information density never exceeds one and relaxes to (N−1)/[2(N+1)] — because
  tracing out the entangled light only damps the collective coherences,
  ρ_{mm'} = ρ⁰_{mm'} exp[−τ²(m−m')²/2] with τ = F_c t. A single-shot quadrature
  measurement of the outgoing light projects the same superposition instead of
  dephasing it, and for the Tavis–Cummings model the branch integral collapses
  to a closed-form Gaussian filter on the collective polarization,
  exp{−(F_c t)²[J^x − q̃/(√2 t)]²}: the zero-eigenvalue Dicke state is prepared at
  a rate set by F_c = g e^r ≈ 2g√⟨n⟩, so brighter squeezed vacuum prepares it
  proportionally faster, and every measurement outcome converges to the same
  state. `tc_qfi` (exact and large-N, saturating at the Dicke density N/2 + 1),
  `tc_success_probability` (∝ N^{-1/2}), `tc_weighted_qfi_scaling` (the
  probability-weighted Fisher information scales as N^{3/2} — beyond the standard
  quantum limit, short of the Heisenberg scaling cat-state light keeps),
  `resolution_crossover_time`, and `stroboscopic_cat_state`, which adds the
  counter-rotating filter on J^y at the strobe times and reproduces the
  z-polarized GHZ-like cat at F_c/ω = N^{-1/2}. The generic entry points
  `unconditional_matter_state` and `heralded_matter_state` take any callable
  F ↦ U_F, so a Bloch, Hubbard or two-level engine elsewhere in the library can
  be driven by BSV and heralded the same way. Record `imai2026` (10 checks), two
  identities, one watch-list item promoted.
- Fixed: the record `sloan2025` carried the reference Nat. Photon. 19, 751
  (2025) for the strong-field pair-generation work. That reference is Uddin
  et al., "Noise-immune quantum correlations of intense light"
  (10.1038/s41566-025-01677-2), a different paper by an overlapping group; the
  pair-generation work has no journal version as of the check date. The record
  now points at arXiv:2309.16466 and states the correction, and notes that it
  covers the design-level joint-spectral model while `sloan2023` carries the
  ab-initio pair map of the same paper.
- `strong_field.bsv_ionization` — strong-field ionization driven by bright
  squeezed vacuum, anchored on Jiang et al., Nature 654, 356 (2026)
  (arXiv:2604.05783): 300 nJ of BSV ionizes sodium like 7.1 μJ of coherent light,
  a more than twenty-fold boost at equal average energy. A strongly nonlinear
  rate samples the whole intensity distribution, so the yield is ⟨Γ(I)⟩ rather
  than Γ(⟨I⟩): `intensity_moment_ratio` and `quantum_boost` give the closed form
  Γ(M+n)/(Γ(M)Mⁿ) for gamma statistics of M modes (n! at M = 1, one as
  M → ∞), `effective_intensity` solves Γ(I_eff) = ⟨Γ(I)⟩ for any rate law over
  the library's Gauss-gamma ensemble, `local_nonlinearity` gives the effective
  order n_eff = dlnΓ/dlnI that sets the boost, and `infer_mode_number` inverts
  the measurement — run on the published ratio it returns a mode number well
  below one, so thermal statistics cannot explain the boost, consistent with the
  heavy-tailed BSV photon statistics already recorded. `heavy_tail_boost_validity`
  surfaces the matching caveat: at the measured tail exponent 1.31 every moment
  of order ≥ 1 diverges, so a boost read off that fit is set by the truncation.
  The phase side uses the conserved-quadrature picture of a BSV driver:
  `asymmetry_under_bsv` — an odd observable averages to exactly zero under BSV
  alone, and in the bichromatic geometry of Singh et al. (arXiv:2604.12646) the
  asymmetry is compared against a classical second colour of the same
  root-mean-square amplitude, the gain growing with the nonlinearity;
  `autler_townes_bsv`, conditioned on the ATI order: the order-n absorption
  weight tilts the branch distribution, giving mean √2 Ω_R Γ(n+1)/Γ(n+½) and
  root-mean-square Ω_R √(2n+1), so the splitting *grows with the order* (against
  an order-independent coherent splitting) and is half-normal with its maximum
  at zero at order zero — the anomaly of Zhang et al. (arXiv:2606.07324); and
  `ati_photon_erasure`, above-threshold ionization acting on the driver as
  photon subtraction and heralding a cat whose amplitude grows with the number
  of erased photons (Rivera-Dean et al., arXiv:2605.31160). Four records —
  `liu2026_ionization`, `singh2026`, `zhang2026`, `riveradean2026_erasure` (14
  checks) — beside the library's existing `jiang2026` record, whose own
  validator (driver statistics, effective nonlinearity, tail ordering) is
  untouched; three identities, four watch-list items promoted, five sources
  registered in the provenance registry with verified author lists.
- Fixed: `ensembles.gauss_gamma_nodes` normalized its weights by exp(gammaln(k)),
  which overflows above shape ≈ 170, so a many-mode intensity ensemble came back
  as NaN (and any boost computed from it as inf) instead of a narrow
  distribution. The rule is now built by Golub–Welsch on the recurrence of the
  normalized gamma weight, which is stable at every shape; exact to 1e-13 on the
  fifth moment from shape 0.3 to 2000, and covered by a test and by the
  `bsv_boost_closed_form_vs_gamma_quadrature` identity.
- `qhhg.strong_field_pairs` (Sloan, Gorlach, Even Tzur, Rivera, Cohen, Kaminer &
  Soljačić, arXiv:2309.16466): strong-field pair generation, the two-photon
  analogue of HHG, in which many drive photons make an entangled pair with
  ω + ω′ = qω₀. Where HHG is first order in the emitted field and comes from the
  mean dipole, SFPG is second order and comes from the connected time-ordered
  correlation C_xx(t, t′) that the library already carries as the second-order
  object of an emission source. `SFPGSource` gives the pair map dP/dωdω′, the
  even-q selection rule of a dynamically symmetric emitter (against the odd
  harmonics of the same emitter, and lifted by an ω₀–2ω₀ drive), the biphoton
  joint spectral amplitude with its stripe census, Schmidt number and
  entanglement entropy, the heralded photon (a comb spaced 2ω₀, so a half-cycle
  attosecond pulse train, ω₀ and a full cycle when the symmetry is broken) and
  the HOM coincidence; `sfpg_cutoffs` and `classify_pair_region` (primary
  ω + ω′ ≈ q_c ω₀ from one recollision, secondary ω, ω′ ≲ q_c ω₀ from photons
  emitted in different half cycles); `pair_emission_angle` and `cherenkov_angle`
  (the degenerate pair angle is the Cherenkov-type matching angle, so SFPG is
  matched where HHG is not); `pair_to_single_ratio` (dP_SFPG equals
  |C|²/(2|x|²|x′|²) times the product of the two single-photon probabilities —
  the exact form of the paper's order-of-magnitude statement), with
  `pair_yield_estimate` and `sfpg_yield_scaling` (P², L²);
  `driven_two_level_dipole` and `correlation_by_regression` (two independent
  routes to C_xx), and `sfpg_from_pair_source` so any library emitter feeds the
  pair machinery. Record `sloan2023` (10 checks), two identities, watch-list
  item for the phase-matched macroscopic yield.
- `qhhg.bsv_driven_tls` (de-la-Peña, Appel, Ciappina, Neufeld & Rubio, arXiv:2609.20559,
  2026): a two-level emitter driven by bright squeezed vacuum in the squeezed
  picture's infinite-photon limit. The driving Hamiltonian reduces to
  √2 Ω_R sin(ω_L t − φ/2) σ_x p̂_{φ/2}, so the rotated quadrature is conserved and
  the exact dynamics is the Gaussian ensemble over its eigenvalue: `BSVDrivenTLS`
  gives the emitter population (exactly the semiclassical ensemble, the paper's
  Appendix E), an independent truncated squeezed-Fock propagation, the driver's
  reduced density matrix in the quadrature representation, its Wigner function
  and negativity volume (zero at t = 0, emerging from back-action and
  accumulating with the interaction time), the symplectic map back to the
  laboratory frame (negativity volume invariant), and the emission and
  second-/third-order harmonic correlation spectra as the λ → 0 branch ensemble
  (with the coherent driver of the same Ω_R for comparison);
  `bsv_rabi_frequency` (2κ|α|, 2κ√n, 2κ sinh|ξ| → κe^{|ξ|}), `field_variance_rabi`,
  `perturbative_bsv_g2` ((4q−1)!!/((2q−1)!!)²), `wigner_from_fock_density`,
  `wigner_in_lab_frame`, `squeezing_frame_map`. Record `delapena2026` (6 checks),
  two identities (the two exact routes for the population and for the driver's
  Wigner negativity), watch-list item for the converged multimode continuum.
- Fixed: `open_systems.LindbladGenerator.steady_state` symmetrized the null
  eigenvector before removing its arbitrary complex phase, so a generator whose
  null vector came out with a phase near ±i returned a trace-one matrix that was
  not a state (fidelities above one). The phase is now fixed by the trace first;
  a traceless null vector raises. Covered by the
  `steady_state_vs_target_fidelity` identity and a regression test.
- Phase S3 of the survey-implementation plan — hybrid, open-system and
  non-Gaussian physics. Two core-change proposals accepted and delivered:
  (1) `correlations`: the mixed third cumulant κ₂₁ = ⟨δa†δaδa⟩ as an O(n)
  contraction of the emitter's mixed three-point function (order −3 on the
  ladder), `Cumulants.third_mixed` and `third_quadrature_cumulants`, so the
  Edgeworth rung is built from a source (`EdgeworthState.from_cumulants` no
  longer needs the hybrid route; κ₂₁ agrees with the exact joint state to
  1.1e-3 at g = 0.0025); (2) `hybrid.backends.lowrank`: the Schmidt-truncated
  backend (`LowRankHybridState`, `propagate_lowrank`, `rank_convergence`) that
  applies H through its Kronecker structure and reports the discarded weight
  of every truncation — exact at rank 4 on 32-channel matter, 1000× faster
  than dense expm, the hybrid capacity row widened from 64 to 1024 with its
  identity. Assembly: `hybrid.from_channel_amplitudes` / `purity_vs_parameter`
  (ion–photoelectron states from imported amplitudes), `strong_field`
  (`DepletedDriver`, the IR photon-counting spectrometer with lab-frame energy
  conservation to 1e-5, `compound_electron_distribution` with its truncated
  mass reported, `extreme_event_probability`, `intensity_ensemble_rate`,
  `adk_rate`), `IonizationBackActionSource.kappa_from_adk`, the validity-flag
  layer (`representations.q_function_route` / `positive_p_route` in the
  registry; the planner refuses barred targets with the reference and still
  routes mean photon numbers to positive P), `hybrid.heralded_photon_statistics`
  (heralded g2, CAR), `xray_qo.nuclear_rabi_oscillations` / `nuclear_eit_spectrum`
  (the cavity's response from the resolvent of the effective Hamiltonian) /
  `nuclear_memory`, `xray_qo.xray_pair_source` (heralded sub-Poissonian X-rays),
  `correlations.validity_scan` (the exact-joint-vs-kernel scan for any source),
  `povm.from_electron_homodyne`. Nine records (Vrakking 2021, Koll 2022,
  Ruberti 2024, Haber 2017, Heeg 2021, Bocklage 2024, Shwartz 2012, Sofer
  2019, Gothelf–Madsen–Lange/Mao–He) with fourteen checks; six identities
  (59 registered, 51 independent). Corrections the checks forced: the
  depleted driver became a static closed system (the first draft broke
  energy conservation at 1e-1); the EIT observable is the cavity's response,
  not the emission spectrum of the probed ensemble (which shows dark-state
  narrowing instead); the low-rank field reduction needed the conjugation the
  dense reduction had needed in Phase 2.
- Phase S2 of the survey-implementation plan — sources, modes and Gaussian
  assembly (no core change; the escape log stays at zero):
  `modes.temporal` (Hermite–Gauss temporal/spectral bases with sampled
  functions, `temporal_schmidt_modes` of a JSA, `QuantumPulseGate` with
  overlap-squared efficiencies, selectivity and a POVM through the mode
  filter, `multi_output_qpg`, `selectivity_vs_gate_width`);
  `gaussian_multimode.comb` (p-squeezed SPOPO supermodes, the C_Z network
  `cz_shear_symplectic`, `cluster_state` with nullifier variances exactly
  e^(-2r)/2, `comb_covariance_from_jsa`); `measure.squeezing_measurement`
  gains `lo_overlap` and `efficiency` (equal to a loss channel) and
  `measure.mode_resolved_squeezing`; `structured_light.spiral`
  (`angular_kernel`, `spiral_bandwidth`, `oam_schmidt` on the `oam` carrier,
  `high_gain_angular_schmidt`, `stokes_covariance`);
  `atom_optics.FourWaveMixingSource.preset` / `dual_seeded` /
  `intensity_difference_squeezing_db`; `correlations.n_emitter_scaling`
  (every cumulant × N, deficit × 1/√N) and `anti_bunching_condition`;
  `channels.fibre` (loss + GAWBS phase noise), `filter_cavity` (the squeeze
  angle arctan(2Δ/γ): 90 degrees across the detuning) and
  `noiseless_amplifier` (a probabilistic map with success g^(-2N));
  `nongaussian.herald_click` (a click-heralded Gaussian pair as a signed sum
  of two Gaussians, equal to the closed-form heralded TMSV to 1e-15) and
  `PairSource.heralded_single_photon`; `sources.intraband` (a Bloch
  wavepacket as an order-2 source; a cold packet is a coherent displacement);
  `casestudies.focal_average_bias` and `fluctuating_link`;
  `numerics.cdf_midpoint_nodes` (the node scheme moved to level 0 so channels
  do not reach upward). Six records (Ansari 2017, Roslund 2014, McCuller
  2020, Shelby 1986, Korolkova 2002, Sloan 2025) with thirteen checks; six
  identities (`qpg_matched_gate_is_projective`,
  `cluster_nullifiers_vs_closed_form`,
  `spiral_bandwidth_vs_schmidt_on_oam_carrier`,
  `lo_mismatch_equals_loss_channel`, `n_scaling_vs_direct_n_emitter_kernel`,
  `heralded_click_vs_thermal_mixture_closed_form`), 53 registered, 46
  independent. Validation suite 201 → 214 checks (213 pass).
  Two first-draft laws were corrected by their checks: the filter-cavity
  rotation is the squeeze angle (a rotation by π leaves an ellipse unchanged),
  and bright equal-seeded twin beams tend to the quadrature level e^(-2r),
  not to zero.
- Phase S1 of the survey-implementation plan — anchors and records:
  `benchmarks.anchors` grows from 25 entries / 60 references to 55 entries /
  143 references (the citation backfill of survey reports 1–10: Christ,
  Quesada–Sipe, Sharapova, McCormick, Jaskula, Bondani/Brida/Kumar, Huttner–
  Barnett, Gruner–Welsch, Dung–Knöll–Welsch, Scheel–Buhmann, Semenov–Vogel,
  Maxwell, Lundeen, Klyshko, Polyakov–Migdall, Vahlbruch, Lita, Gerrits,
  Reddy, Defienne, Lantz, Ndagano, Davies, Self–Liang, Klein–Roodman, Ville,
  Ramdas et al., Gross, Ferrie, Bourassin-Bouchet, Laurell, Gonoskov,
  Tsatrafyllis, Mao–He, Gothelf–Madsen–Lange, García de Abajo, Feist, Dahan,
  Kfir, Lentrodt, Heeg–Evers, Röhlsberger, Saldin, Gorobtsov, Neufeld,
  Fleischer, Hernández-García, Gariepy, Rego, Torres, Yao, Mair, Tang–Cohen,
  Ayuso, Braunstein–Caves, Escher, Demkowicz-Dobrzański, Grosshans–Grangier,
  Leverrier, Pirandola, Parzuchowski, Landes, Hickam, Casacio, Taylor,
  Pooser, Dowran, Pittman, Bennink, Lemos, Tsang); `docs/anchor_map.md`
  regenerated. `benchmarks.records_survey`: nineteen new benchmark records
  (Bondani 2007, Brida 2010, Jaskula 2010, McCormick 2007, Lundeen 2009,
  Lita 2008, Reddy 2020, Defienne 2018, Lantz 2008, Gorobtsov 2018,
  Röhlsberger 2010, Feist 2022, Dahan 2020, Fleischer 2014, Mair 2001,
  Casacio 2021, Taylor 2013, Maxwell 2022, the ETPA bounds) with forty
  classified checks (15 analytic, 6 reference, 4 synthetic, 2 calibrated,
  13 signature) whose validators call public functions only; every quantity
  transcribed from an abstract carries `confidence: "approximate"` and is used
  only in signature/reference/analytic checks, and every record states its
  `missing_for_quantitative`. Validation suite 161 → 201 checks (200 pass,
  the one registered failure unchanged); records 47 → 66.
- Core closure (audit of the architecture design and the implementation plan):
  `correlations.EmissionSource` (the runtime-checkable source protocol) and
  the `sources` namespace (level 3) with `KernelSource`, `two_level_source`
  (order 3, exact-joint dispatch to the hybrid core), `hubbard_source`,
  `lindblad_source`, `register_source`, `source_from_medium` — every medium
  as a source, every field route consuming sources (E1); `channels.propagate`
  (the one propagator over a layout of sources and channels, returning a
  `PropagationResult` with the record and the composed bounds), `slab_layout`,
  `absorption`, and `MixtureMoments` moved into the channel algebra;
  `router.solve` (the routed entry point: plan, run, stamp the route and the
  conventions, M6); `numerics.restoration.minimal_noise` (uncertainty-
  principle repair with the amount reported and a budget refusal);
  `POVM.adjoint() -> DetectorModel` with `expdata.reconstruct_detector`;
  `modes.register_carrier` / `carrier_rule` (A9); plugin kinds `source`,
  `representation`, `observable`; conversion edges H→G, H→L, K→G, K→L; and
  `nongaussian.EdgeworthState` — the third-cumulant rung of the ladder (a
  Gaussian times the cubic Hermite correction) built from a hybrid state's
  exact cumulants or a source's cumulants, refusing when the mixed cumulants
  are absent or the correction is not perturbative. Against the exact
  reduced-field Wigner function of the two-level oracle the Edgeworth state
  reduces the error 6× at g = 0.01 (26× at g = 0.0025) and shows the
  negativity onset at g = 0.02. `TwoLevelEmitterSource.emitter_correlations`
  supplies the emitter data the source adapter needs from the hybrid core.
  Three identities: `sources_reproduce_engine_states`,
  `propagate_layout_vs_manual_composition` (delegation by construction),
  `edgeworth_wigner_vs_exact` (47 registered, 42 independent). The
  enforcement checklist of the design (convention constants defined once,
  every representation with a lattice edge and an identity, finite regimes,
  plugin kinds) is asserted by `tests/test_core_closure.py`.
- `capability` (Phase 6): `RefusalEvent`, `enable_telemetry` (off by default;
  local; sizes and knobs only), `record_refusal`, `refusal_log`,
  `clear_refusals`, `refusal_report` (ceilings ranked by count and by the
  requested/ceiling ratio) and the seeded backlog from the programme's own
  refusals.
- `numerics.backends`: `backend_report`, `set_backend` (NumPy is always the
  reference; JAX and torch are opt-in and refused when absent),
  `current_backend`, `xp`, `certification_allowed` (nondeterministic backends
  are barred from certification), `batched`, `contract_order2`.
- `gaussian_multimode.structured`: `StructuredCovariance` (block,
  low-rank-plus-diagonal, dense) with `matvec`, partial `symplectic_eigenvalues`
  (Lanczos), `log_negativity`, top-k `supermodes` and a dense budget refusal;
  `detect_structure` (independent mode groups; a few supermodes on the
  vacuum). A 1000-mode block state's top symplectic eigenvalues in 0.02 s.
- `expdata.tomography_scalable`: `compressed_sensing_reconstruct`
  (projected gradient onto rank-r, PSD, trace-one matrices, with a
  `LowRankReport`), `sample_complexity` (r d log d against d² − 1),
  `random_pauli_observables`.
- `parallel_distributed` (new, infrastructure): `distributed_map` with
  per-item seeding (worker- and chunk-invariant, bitwise), checkpoint/resume,
  provenance (executor, workers, chunking, timings), a clear refusal of
  unpicklable functions; `item_seed`, `resume`.
- `benchmarks.harness`: `scaling_measurement` (measured exponents with machine
  and date), `performance_dashboard` (exponent drift, prefactor growth),
  `capacity_matrix` (every moved ceiling with its identity and a regime
  statement: widened / unchanged / unknown — a held ceiling stays held).
- `packages/ultrafastq-tensornet` (a separate distribution, entry point
  `ultrafastq.plugins`): `MatrixProductState` (SVD compression with the
  discarded weight reported, local expectation values, connected two-point
  correlators, cut entropies, a dense budget refusal), `mps_from_dense`,
  `register()`. Against exact diagonalization of a six-site Heisenberg chain:
  fidelity 1 − 1e-12 and matching correlators and entropy at bond dimension 8.
  Building it from outside exposed a missing extension hook —
  `states.convert.register_representation` — now in the library; the plugin
  records the defect it found.
- `docs/performance.md`: the backend policy.
- Four identities: `structured_vs_dense_gaussian`,
  `accelerated_vs_reference_backends`, `distributed_map_is_worker_invariant`
  (a delegation by construction; it pins the invariance),
  `compressed_sensing_vs_full_state` (44 registered, 39 independent).
- Five identities: `atom_carrier_vs_photon_carrier`,
  `symmetry_engine_vs_hardcoded_rules`, `sfpg_single_mode_limit_vs_kernel_route`,
  `chaotic_negative_binomial_vs_gamma_ensemble`, `plob_ceiling_never_exceeded`
  (40 registered, 36 independent).
- Seven identities: `confusion_apply_vs_binomial_loss`,
  `camera_correlation_bias_vs_monte_carlo`, `event_vs_frame_coincidence`,
  `klyshko_vs_nrf_efficiency`, `detector_tomography_recovers_known_povm`,
  `anytime_vs_fixed_sample_size`, `plan_fisher_vs_closed_form` (35 registered,
  31 independent).
- Six identities: `open_trajectories_vs_superoperator`,
  `regression_cumulants_vs_closed_kernel`, `dead_time_renewal_vs_monte_carlo`,
  `macroscopic_qed_vs_phenomenological_loss`, `few_mode_vs_transfer_matrix`,
  `nuclear_cavity_adiabatic_vs_effective_hamiltonian` (28 registered,
  24 independent).
- Phase-0/1/2 closure: mode specs on `resonant_hhg_entangler`,
  `bsv_source.bogoliubov_evolve`, `photonic_time_crystal.ptc_output_state`
  and `qshhg_sidebands.sideband_modes` (`apply_symplectic` and `displace`
  propagate them), `povm.from_heterodyne` (the Husimi Q on a grid), hybrid
  observables (`entanglement`, `matter_purity`, `third_cumulant`) in the
  observable registry, and `docs/extending.md` with the archetype skeletons.
- Four hybrid identities: `hybrid_dynamics_vs_fock_oracle`,
  `hybrid_zero_coupling_is_product`, `hybrid_ladder_vs_bessel`,
  `hybrid_dense_vs_lowrank` (22 registered, 18 independent).
- Four identities: `schmidt_carrier_polymorphism`,
  `cumulants_order2_vs_kernel_route`, `cumulant_order3_vs_fock_oracle`,
  `ensemble_core_vs_legacy_intensity_nodes` (18 registered, 14 independent);
  the identity counts are documented numbers (`\nIdentities`,
  `\nIndependent`) asserted like every other count.

### Fixed
- Timing jitter in the click model moved *photons* between bins only after
  the click threshold (the thresholded click probabilities were mixed), which
  understates the click rate of bright bins by up to a factor of two.
  `JitterChannel` redistributes photons before the threshold, exact for
  independent-bin arrivals and verified against a Monte-Carlo simulation;
  `ClickDetector.time_binned_clicks` uses it (`legacy_mixing=True` keeps the
  former behaviour) and `time_binned_click_povm(..., legacy_order=True)`
  exposes the difference.
- `test_architecture` derives the namespace count from the layer registries;
  two conversion-lattice edges (`states -> nongaussian`, `states -> qutip_bridge`,
  function level) are registered with their reasons.

## [1.80.0] — 2026-09-13

### Fixed
- `media.quantum_material`: the flat-top envelope evaluated `sin(pi t / 2r)`
  at zero ramp inside `np.where`, emitting divide-by-zero warnings; a
  rectangular pulse returns early and the ramps are clipped.
- Test ergonomics: `addopts` no longer carries `-q`, so a `-q` on the command
  line does not silence the summary; the session `validation_suite` fixture
  caches its result under `.pytest_cache`, keyed by the library version and
  the hash of the validation module, so running the suite-dependent files
  separately costs one suite run instead of four (231 s to 2 s for the second
  file). `--no-suite-cache` forces a fresh run.
- Second-order emission routes (`gaussian_multimode.joint_harmonic_state_from_kernel`,
  `theory.hubbard_quantum_state`, `theory.cavity_ull_state`): the double
  integrals use trapezoid weights, like the displacement integral. A connected
  correlation does not vanish at the ends of the pulse, so the rectangular sum
  left an O(dt) bias that did not scale with the coupling and put a ~1 % floor
  under the emitter-mode comparison. With it removed every deviation of the
  route scales linearly with the emitted photon number. Consequence for the
  Hubbard ring: V_min 0.4988 (V = 0), 0.4835 at 33.75 omega (V = 0.05) and
  0.4828 at 27 omega (V = 0.10), converged as before.
- `benchmarks.two_level_emission_fock_oracle` returns the squeezing
  coefficient `|M| - N = 1/2 - V_min` and the minimum variance, and a real
  truncation diagnostic (the top-Fock population; the former value was
  computed from states `sesolve` does not store and was always 0). The
  identity `kernel_route_two_level_oracle` compares the squeezing coefficient
  and takes its tolerance from it -- it is a small difference of two agreeing
  moments, so a relative error of M enters magnified by |M|/(|M| - N) -- at a
  coupling that emits 7e-4 photons: alpha 8e-4, N 3e-4, M 1.2e-3 and the
  squeezing coefficient 0.9 %.
- `benchmarks.cavity_ull_state` reports `kernel_memory`, `kernel_points` and
  `kernel_resolved`: the cavity memory 2/kappa must be resolved by the
  retained correlation grid, which the frequency guard does not ensure.
  `cavity_purcell_scan` reads its trends on the resolved couplings and
  reports `all_resolved`; the validator and its test moved to a grid that
  resolves the memory (12 to 95 samples per memory), where the stored
  population falls by 2.6 and the emitted flux rises.
- `benchmarks.identities.identities_table(fmt="latex")` escapes `^`, `~` and
  `#`, which the notes carry as plain-text algebra.
- `states.intensity_correlation_orders(..., nbar=)` returned the bright-limit
  gamma-law moments times `(1 + 1/nbar)^(n(n-1)/2)`, which is not the
  squeezed-vacuum result (it gave `g2 = 3 + 3/nbar` and `g4 = 186` instead of
  `3 + 1/nbar` and 114 at `nbar = 10`). The exact normally ordered moments are
  now expanded from the generating function
  `<:exp(xi n):> = [1 - 2 xi nbar/M - xi^2 nbar/M]^(-M/2)` of M equally
  populated squeezed modes: `3 + 1/nbar`, `15 + 9/nbar`,
  `105 + 90/nbar + 9/nbar^2` at M = 1, `1 + 2/M + 1/nbar` at second order for
  any M, and no correction for the P-representable drivers (thermal light,
  one arm of a twin beam), whose normally ordered moments are the gamma-law
  ones exactly. Checked against the factorial moments of the photon-number
  distribution itself (M = 1, 2, 3; orders 2-5; 1e-10). The bright limit, and
  with it the Spasibko validation checks, is unchanged.
  `experiment.ensemble_node_statistics_error` takes its exact quantum
  reference from the same public law, so the mixture-picture budget reports a
  model error only where one exists.
- `drivers.HeavyTailDriver.field_fn` referenced an undefined helper and raised
  `NameError` on every `run_experiment` path (the classical reference response
  calls it in all modes); the driver is single-color like the other ones. The
  finite-moment guard now applies in every ensemble mode (the trajectory path
  bypassed it and would have sampled the degenerate-BSV law), and for a
  heavy-tailed driver with finite moments the amplitude and trajectory
  samplers draw from its own power law (median-normalized, random sign).
- `benchmarks.crosschecks`: three engine keys (`bsv_source.polarization`,
  `.heralded`, `.geometries`) were listed twice in the registry literal, so
  their first entries were silently dropped; entries merged and key
  uniqueness asserted by a test.
- The code base passes `ruff check src tests` under the repository's own rule
  set (the blocking lint step of the CI workflow): unused and duplicated
  imports removed, semicolon-joined statements split (AST-identical),
  lambda assignments turned into functions, unused locals and a dead
  `J_mean` assignment removed, a doubled guard in `joint_harmonic_state`
  removed; `tests/test_infrastructure.py` asserts the gate when ruff is
  installed.
- Second-order emission routes (`gaussian_multimode.joint_harmonic_state_from_kernel`,
  `theory.hubbard_quantum_state`, `theory.cavity_ull_state`, the Slater route
  `qed.gaussian_state_from_correlations` / `media.SSHChain.response`): the pair
  moment of an emitted mode is the double integral of the **time-ordered**
  connected correlator with the factor (−i)² of δa = −i g ∫ δd e^{iωt},
  `M = −g² ∬ K_T(t,t') e^{iω(t+t')}`; the former routes used the unordered
  correlator with the opposite sign (an O(1) error of |M| and a 90° rotation
  of the squeezing ellipse; V_min values change). Established against the
  exact emitter–mode oracle `benchmarks.two_level_emission_fock_oracle`
  (identity `kernel_route_two_level_oracle`, independent; deviations 3 % at
  g = 0.01, scaling with the emitted photon number). The chain propagation
  accumulates `pair_sum_ordered`; the unordered fallback is marked
  `pair_moment="unordered"`.
- `gaussian_multimode.cross_g2` and `expdesign.cauchy_schwarz_witness` return
  the signed margin g₁₂ − √(g₁₁g₂₂); a violation must exceed a round-off
  tolerance (1e-9 relative) or, with standard errors, 3σ. Modes sharing one
  squeezed supermode sit exactly at the boundary and are no longer reported
  as violating.

### Added
- `MultimodeGaussianState.from_moments(alpha, N, M)`: the one covariance
  convention shared by every second-order emission route (with minimal-noise
  physicality restoration); `qed.gaussian_state_from_moments` is its
  single-mode face and calls it, so no route carries its own covariance
  algebra (identical output, restoration included, over 400 random moment
  sets).
- `expdesign.cauchy_schwarz_witness(..., cov=)`: the three correlation
  functions are estimated from the same shots, so their covariance is
  propagated through the same gradient when it is given; without it they are
  treated as independent and the result carries `errors_correlated=False`.
  The docstring points at `analysis.cross_g2_estimate`, whose joint shot-pair
  bootstrap is the route for measured data.
- `joint_harmonic_state_from_kernel` (connected two-time dipole kernel →
  displacement, normal and pair moments); `joint_harmonic_state` documented
  and labelled as the rank-one pair ansatz (`model="rank_one_ansatz"`).
- `states.intensity_correlation_orders` (gamma-law g^(n) of the driver
  models, public route for the Spasibko comparison).
- `benchmarks.kernel_route_validity_scan`: the coupling range over which the
  second-order emission route is quantitative, from the exact emitter-mode
  oracle (deviations of displacement, normal and pair moment and of the
  squeezing coefficient against the emitted photon number).
- `casestudies.propagate_harmonic_gaussian` returns `first_order_law`
  (r sin(ΔkL)/(ΔkL), first order in r) and `first_order_residual`.
- `tests/test_validation_kinds.py` asserts `docs/numbers.tex` against the live suite and checkout (kinds, known
  failures, checks with a recorded measured value, preprint-derived checks, test counts per tier, public symbols,
  records, validators, arXiv identifiers, per-namespace sizes), so the documents cannot drift from the code; the tests
  carry no hard-coded counts.

### Changed
- Validation accounting: `spasibko2017/enhancement_n4` divides the paper's
  reduced g4 by its measured pseudo-coherent value, so both sides are
  transcribed measurements and no library model enters; it is classified
  `reference`, the enhancement chi2 aggregates the two points the library
  predicts (3.8 for 2 dof), and the `quantitative` kind counts five measured
  points of one experiment. `theidel2024/low_schmidt_number` is `analytic`:
  the rank-one joint state has one squeezed supermode by construction, so
  K = 1 identically and the check verifies the supermode counting against the
  record's bound. `theidel2024/cauchy_schwarz_violation_multipath` states in
  its detail that it runs on the rank-two Mollow-pair comb of the
  resonant-medium engine and is not a model of the gas-HHG source of that
  record. The `reference` kind covers a relation evaluated between values
  transcribed from a paper.
- Validation kinds `summary` (χ² aggregates over quantitative points) and
  `synthetic` (parameter recovery from generated data); the Spasibko
  comparison is driven through `states.intensity_correlation_orders`
  (6 quantitative points of one experiment, 2 summary, 1 synthetic);
  `run_validation_suite` reports `n_quantitative_points` and
  `n_quantitative_datasets`. Theidel validator: the rank-one joint state is
  checked to sit at the Cauchy–Schwarz boundary (analytic) and the violation
  is checked on the Mollow-pair comb (`cauchy_schwarz_violation_multipath`,
  ratio 6.75, margin 11.5). SSH validator re-based on the squeezing
  coefficient with time-ordered pair moments (coefficient ratio topological/
  trivial 114 at 6 cells, 1.7 at 30 cells). Exciton validator: squeezing
  switches on with the nearest-neighbour interaction (0.498 → 0.483), at the
  exciton line for V = 0.05 and between exciton and upper Hubbard band for
  V = 0.10.

## [1.79.0] — 2026-09-12

### Fixed
- `theory.hubbard_quantum_state`, `theory.cavity_ull_state`: the Fourier
  sums over the connected current correlation use only the *retained*
  correlation times, so frequencies above the Nyquist frequency π/dt of that
  grid alias with period 2π/dt. With the former default grid (`pts_per_cycle
  = 12`, `stride = 2`: 18 samples over three cycles) the Nyquist frequency
  was 2.9167 drive frequencies while the emitted-mode spectra were evaluated
  up to 120; every reported minimum of the extended-Hubbard photonic state
  (0.574/0.473/0.429 at 85/63/8 ω) was an alias. Both routines now reject
  frequencies above `margin = 0.8` × Nyquist with a `ValueError`
  (`allow_aliased=True` returns them marked in `admissible` for
  diagnostics), and the result carries `nyquist_omega`, `nyquist_harmonic`,
  `dt_retained`, `admissible` and `frequency_resolution`.
- `theory.hubbard_current_correlation(..., omega_max=)` sizes the grid to
  resolve the highest frequency to be evaluated (stride 1, samples per cycle
  ≥ 2 ω_max/(margin ω) + 1); matter propagation and correlation quadrature
  are refined together, and for Hilbert dimensions ≤ 512 the one-step
  propagators are exact dense exponentials (same numbers, much faster).
- On resolved grids the extended-Hubbard ring (L = 4, t₀ = 0.026, U = 0.26)
  is within 0.2 % of the vacuum variance at every frequency without the
  nearest-neighbour interaction, and squeezed at the exciton once it is
  bound: 0.475 at 34.0 ω (exciton 34.1 ω) for V = 0.05 and 0.447 at 18.25 ω
  (exciton 18.9 ω) for V = 0.10, stable to 1 % under grid refinement. The
  earlier assertion that the fluctuation photon number at 2ω grows
  monotonically with U does not hold on a resolved grid (0.072 at U = 0.13
  versus 0.063 at U = 0.26) and is replaced by the switch-on condition.

- The activated-part g⁽²⁾ is computed, not assigned: `gaussian_yield_moments` gives the exact Isserlis mean and
  variance of the quadratic yield Y = Y₀ + b·z + zᵀMz, interference of the response with the classical floor included
  (`g2_activated_exact` = 3.03 and `g2_total_predicted` = 1.20 at the figure's widths; the χ²₁ value 3 is reported as
  the one-quadrature limit with a validity flag), plus a Monte-Carlo check of the same model, the finite-difference
  `linearity_residual` and the eigenvalue ratio of Σ^{1/2}MΣ^{1/2}.

### Added
- `applications.gaussian_yield_moments` and the validator check
  `prabhu2026/chi_square_limit_of_activated_g2` (rank-one response without
  floor gives exactly 3; with a coherent floor the interference term is
  nonzero and Monte Carlo agrees with the variance to 3 %).
- `theory.nyquist_omega`, `theory.admissible_frequencies`,
  `theory.hubbard_convergence` (refines the grid by a factor 1.5 until the
  minimum variance changes by less than `tol` and its frequency by less than
  the pulse resolution ω/n_cycles; returns a `convergence` report).
- Validation: `lange2025exciton/interaction_deepens_squeezing_at_the_exciton`
  (resolved grid; the minimum must sit at the exciton within three
  resolution units) and the analytic check
  `lange2025exciton/nyquist_alias_identity_and_guard`; the
  `lange2024correlation` and `topology_statistics2026` validators use
  resolved grids. Tests: alias identity, guard, grid sizing, convergence
  driver, exciton test on a 0.25 ω frequency grid.

## [1.78.1] — 2026-09-11

### Fixed
- `qed.current_correlation.gaussian_state_from_moments`: when the
  second-order covariance built from the connected moments is indefinite
  (`|m| > n + 1/2`, i.e. the linearized emission has left its range of
  validity) the routine returned negative minimum variances. The minimal
  isotropic noise that restores the uncertainty principle is now the exact
  root of `(λ₁+ε)(λ₂+ε) = 1/4`, `ε = [√((λ₂−λ₁)²+1) − (λ₁+λ₂)]/2`, applied
  and flagged (`added_noise`, `physical_without_noise`); the new
  `second_order_small` flag (`n + |m| < 0.25`) marks the perturbative regime
  in which `V_min = 1/2 − g²(|m| − n)` holds. Affects `squeezing_spectrum`
  and every state built through the shared builder (SSH chains, Hubbard
  rings); their anchors at small coupling are unchanged.

## [1.78.0] — 2026-09-10

### Added
- `api_stability.import_graph`, `layer_report`, `import_graph_text` and the registries `LAYERS`, `INFRASTRUCTURE`,
  `SINKS`, `UPWARD_EDGES`: the inter-namespace import graph from the AST at module level (top-of-file imports) and at
  all levels (including function bodies), the five conceptual layers, and every edge that runs from a lower layer to a
  higher one with its level and reason (ten: four module-level, six function-level). `tests/test_architecture.py`
  asserts that the module-level graph is acyclic (44 namespaces, 49 edges), that the detected upward edges equal the
  registry, that no module of layers 0–2 imports a sink, and that every function-level cycle closes through a
  function-level edge.
- `BenchmarkDataset.provenance`: structured stance (`peer-reviewed` /
  `preprint`), set explicitly or derived once at construction from the DOI
  registrant code (`10.48550/arXiv.`) and the reference; the validation
  dashboard reads this field.
- `tests/conftest.py`: session-scoped `validation_suite` fixture; the four
  tests that ran the full 158-check suite now share one run.

### Changed
- `provenance.PREPRINTS`: every entry rebuilt from the arXiv listing of
  2026-09-10 (title, authors, year), with `status`, `journal`, `doi`,
  `verified` date and `source`. Eight identifiers have journal versions
  (1806.03974 PRA 98, 033414; 2311.01371 QST 9, 045047; 2404.06594 PRL 134,
  166301; 2411.02311 PRR 7, 033223; 2511.01097 Rep. Prog. Phys. 2026;
  2512.14174 PRA 113, 053115; 2512.17797 Optica 13, 1232; 2604.20672 PRR
  2026). 2411.02311 is the multimode displaced-squeezed-state observation of
  Theidel et al. (used by the `theidel2024` record), not a tunneling paper.
  `tests/test_provenance.py` rejects placeholders and unverified entries and
  requires journal and DOI for published ones.
- `gaussian_multimode.apply_symplectic` rejects matrices with
  `max|SΩSᵀ−Ω| > 1e-9` (was `1e-6`) and reports the residual.
- `benchmarks.identities` `ptc_monodromy`: tolerance `1e-3` absolute (was
  6 % of the reference log-negativity), forty times the observed
  micromotion offset.
- `states.intensity_distribution` (BSV gamma law): log-space evaluation with
  a capped exponent; no overflow warning on grid points at `I ≈ 0`.
- `gaussian_multimode.bloch_messiah`: dead branch removed.
- Test files named after development rounds are named after their topic:
  `test_r3_mixture_error → test_mixture_error`, `test_r4_qkd_protocols →
  test_qkd_protocols`, `test_r5_quantitative_reproduction →
  test_quantitative_reproduction`, `test_r10_r13 →
  test_bayes_transfer_modelband`, `test_r14_r16 → test_timing_residuals_etpa`,
  `test_roadmap_b → test_backaction_conditioning_twa`, `test_roadmap_c →
  test_polygaussian_multimode_lcog`, `test_roadmap_d →
  test_detectors_confounders_sfa_streaking`, `test_roadmap_e →
  test_likelihood_inference`, `test_roadmap_extension →
  test_qutip_dynamics_theory`, `test_roadmap_f → test_high_gain_ptc_spatial`,
  `test_roadmap_g → test_su11_metrology_qkd_chiral`, `test_roadmap_h →
  test_infrastructure`, `test_round3 → test_typed_schemas_propagation_scan`,
  `test_phase3 → test_expdesign_xray_dynamics`, `test_final_phase →
  test_quantized_field_solvers`; round references in docstrings and source
  comments removed. Earlier changelog entries refer to the former names.

### Release cadence
- Version numbers follow the semantic rule (breaking API / new engines and
  case studies / fixes). The changelog records every development increment;
  archived releases (Zenodo) are cut at milestones, so a citation resolves
  to one frozen, tested state of the code.

## [1.77.0] — 2026-09-10

### Added
- `quantum_streaking.coupling_from_mode_volume`, `mode_volume_from_coupling`
  and `certification_regime`: the streaking coupling is the vector-potential
  kick of one photon, `κ = √(4π/(ωV))` for a mode of quantization volume
  `V` (checked against the SI single-photon field to 1e-9), and a
  certification depends on its magnitude only through the vacuum-to-width
  ratio `ρ = κ²/2σ₀²`. The case-study `κ = 0.08` a.u. is a confined mode of
  5.1 nm³ (side 1.7 nm) at `ρ = 0.32`; a free-space (10 µm)³ focus at 800 nm
  has `κ = 1.8e-7` a.u. and `ρ = 1.6e-12`. The transform limit
  `σ₀² ≥ 1/(4p₀²τ_e²)` bounds the ratio a wavepacket of duration `τ_e` can
  reach (`ρ_max = 2p₀²τ_e²κ²`).
- `casestudies.certification_budget_vs_ratio`: design electrons per delay
  against `ρ` at fixed `σ₀²` and `r`; the budget follows `(1 + 1/ρ)²` within
  15 % from `ρ = 0.32` to `1.6e-12` (75 → 2.0e24 electrons per delay at
  `r = 0.3`). `streaking_certification_budget` returns the regime.
- `tests/test_streaking_regime.py` (6 tests).

### Changed
- `expdata.required_electrons`: the exact-trace fit that supplies the delta-method margin and standard error is
  evaluated at a reference electron number pushed into the asymptotic regime (`n_ref → 100·max(n_ref, n_req)` until
  stable to 0.5 %), because the Rayleigh debiasing of the 2ω amplitude depends on that number. A fixed reference of
  1000 inflated the estimate whenever the requirement exceeded it (2666 → 1872 electrons per delay at `ρ = 0.32`, `r =
  0.05`; 545/149/76 → 502/145/75 for `r = 0.1/0.2/0.3`) and reported states at `ρ ≲ 0.02` as unsqueezed. The result
  carries `n_reference` and `vacuum_to_width_ratio`.

### Changed (tests)
- `tests/test_properties.py`: the seeded 25-case sweep is collected in every
  environment and the Hypothesis search is skipped, not dropped, when the
  package is absent, so the number of collected tests (923: 855 fast, 36 property,
  5 convergence, 27 cross-check) no longer depends on whether `hypothesis` is installed (it was 907
  without and 883 with the package at 1.76.0).

### Documentation
- README badges and test counts follow the release (923 tests collected in
  every environment, 855 in the fast tier); the notebook statements say what
  is true (36 tutorials and 20 examples, the twelve most recent with
  executed outputs) and `tests/test_notebooks_valid.py` now checks that
  every `from ultrafastq... import` in every notebook resolves against the
  current API. The provenance entry of arXiv:2605.28236 names its authors
  and the code that uses it (`chiral_qhhg.circular_quantum_lines`, record
  `stammer2026_symmetry`).

### Notes
- Sub-vacuum certification of a free-space streaking field is out of reach
  by 22 orders of magnitude in electron number, not by a factor: the
  regime of the case studies is that of a confined dressing mode, and
  measuring `κ` by a coherent calibration removes it from the estimator,
  not from the budget.

## [1.76.1] — 2026-09-10

### Fixed
- `gaussian_multimode.intensity_covariance`: the
  displacement–correlation cross term of the photon-number covariance is
  `2 Re[ᾱ_i ᾱ_j* m_ij]` with `m_ij = ⟨δa_i†δa_j⟩`, not `2 Re[ᾱ_i* ᾱ_j m_ij]`.
  The two orderings coincide on the diagonal, for real `m_ij`, and for
  collinear displacement phases — which is every configuration the previous
  anchors sampled (the Theidel validator's dipole has all harmonics in
  phase) — and differ by `−4 Im(ᾱ_i*ᾱ_j) Im(m_ij)` otherwise. Affected
  off the diagonal: `intensity_covariance`, `cross_g2`, the Cauchy–Schwarz
  witness and the excess-covariance Schmidt analysis of displaced states with
  non-collinear phases (the resonant comb with the bridge on changes at the
  10 % level in its off-diagonal entries). Unaffected: every single-mode
  statistic, the log-negativity, the Mollow comb (zero displacements), the
  SU(1,1) sensitivity (vacuum-seeded) and all published figure numbers.

### Added
- `benchmarks.number_covariance_fock_oracle`: operator-level QuTiP route
  to `Cov(n_i, n_j)` on displaced two-mode Gaussian states with
  non-collinear displacement phases and complex `⟨δa_i†δa_j⟩`; registered
  as the independent identity `number_covariance_oracle` (thirteen
  identities, nine independent). Two analytic anchors in
  `tests/test_gaussian_multimode.py`: the P-representable displaced thermal
  beam-splitter state, whose off-diagonal covariance is the classical
  Isserlis covariance `2 tr(A₁ΣA₂Σ) + b₁ᵀΣb₂` of two quadratic forms, and
  the Fock oracle, plus the quadrature-Isserlis route `mixture._gaussian_nn`
  (fourth moments of x, p; agrees to 1e-16); all assert that the
  interchanged ordering fails.

### Notes
- Closed-form anchors constrain only the phase structure they sample;
  covariance-level identities of the Gaussian core are therefore checked
  against the Fock oracle on states with generic phases.

## [1.76.0] — 2026-09-10

### Added
- `chiral_qhhg.circular_quantum_lines` and `CIRCULAR_SELECTION_ORDER`:
  single-colour circularly polarized quantum light on a crystal of
  rotational order N. The classical rule allows q = nN +- 1 with
  alternating helicity; quantum fluctuations open the helicity-zero
  channel at q = nN, with an activated intensity linear in the variance and
  exactly dark in the classical limit.
- Benchmark record `stammer2026_symmetry` (arXiv:2605.28236,
  preprint-flagged) with three analytic checks and one signature; 1 fast
  test.

### Notes
- This is a **distinct** work from `prabhu2026`, which cites it: that record
  treats bicircular light on graphene as a fluctuation sensor, while this
  one treats single-colour circular light on two materials of different
  rotational order. An earlier note on `prabhu2026` that folded the two
  together is corrected and now points at the sibling record.
- The two materials of the paper differ exactly in N: the hexagonal one
  allows 1, 5, 7, 11, 13 and the three-fold one allows 3n +- 1, so the
  hexagonal allowed set is a strict subset of the three-fold one.

## [1.75.0] — 2026-09-10

### Added
- `theory.correlated_emitters`: emitter-emitter correlation as the source of
  non-classical light. `correlated_emitter_g2` gives the exact interpolation
  g2(N) - 1 = [g2(1) - 1](1 + (N-1)c)/N between the coherence law at c = 0
  and the undiluted single-emitter statistics at c = 1;
  `interruption_scan` builds the correlation over time and interrupts it;
  `emitter_number_scan` compares against the independent-emitter reference.
- `theory.floquet_quasienergies`, `noninteger_offsets` and
  `noninteger_peaks`: the Floquet ladder of the driven chain from the
  ordered one-period propagator, the sidebands its quasi-energy differences
  predict, and a classifier that splits a spectrum into integer and
  noninteger lines.
- `measure.electronic`: electronic sensing of vacuum fluctuations —
  `junction_shot_noise`, `environment_spectral_density` (zero-point half
  quantum retained), `vacuum_third_cumulant` and
  `added_noise_cancellation`. This is a detection domain the library did not
  previously cover: no photons are counted.
- Benchmark records `pizzi2023` (Nat. Phys. 19, 551),
  `lange2024noninteger` (PRA 109, 063103) and `farley2025` (PRL 134, 166301)
  with eleven checks; cross-check tier: the correlated-emitter interpolation
  against `propagation.n_emitter_scaling`; 5 fast tests.

### Notes
- The measurement in `farley2025` rests on an exact statistical fact the
  module carries directly: an independent, symmetric added noise cancels
  from a third cumulant while inflating the variance. On 4e5 samples the
  third cumulant shifts by 2.9 % while the variance grows tenfold.
- `measure.electronic` works in laboratory units (V, K, Hz, ohm) rather
  than atomic units, which is stated in every docstring.

## [1.74.0] — 2026-09-10

### Added
- `hhg_click_statistics.topology`: field-counting readout of the Gaussian
  harmonic states — `gaussian_counting_statistics` (mean, variance, Mandel
  factor and g2 of a single-mode Gaussian state),
  `topological_photon_statistics` (counting statistics carried together with
  the chain's winding number and Zak phase) and `topology_counting_scan`
  (both readouts against chain length, as a flagged diagnostic).
- `theory.cavity_ull`: one-sided cavity mode fed by a time-domain connected
  current correlation. The cavity enters as the memory kernel
  exp(-kappa (T - t)/2) inside the same integrals as the free-space route,
  so kappa = 0 returns that route exactly. `cavity_ull_state`,
  `cavity_purcell_scan`, `cavity_kernel`.
- Benchmark record `topology_statistics2026` (arXiv:2604.20388,
  preprint-flagged) with four analytic checks and two signatures;
  cross-check tier: the closed cavity against the free-space route at three
  frequencies; 5 fast tests.

### Notes
- **No check asserts that photon counting discriminates the topological
  phases more robustly than squeezing.** g2 = 1 + (Var N - <N>)/<N>^2
  diverges as a mode darkens, and the near-gap modes of these chains carry
  of order 1e-7 photons, for which a squeezed mode would give g2 = 1.6e6;
  a contrast built from them reports the window convention rather than the
  topology. The couplings at which the registered squeezing contrast of
  `lange2026ssh` is non-zero also push the linearized transfer past
  positivity. The scan therefore ships as a diagnostic that reports numbers
  and flags, and the comparison is left open.
- Over a finite pulse the cavity gives no 1/kappa Purcell law: the stored
  population falls as the mirror is opened (by 4.7 between kappa = 0.002 and
  0.25) and saturates once the cavity memory drops below the memory of the
  current correlation, while the emitted flux rises.
- arXiv:2605.28236 (Stammer *et al.*, symmetry breaking by quantum light) is
  a **distinct** work that arXiv:2604.20388 cites, not the preprint of
  `prabhu2026`; the note on that record is corrected and its own record is
  still owed.

## [1.73.0] — 2026-09-10

### Added
- `qed.gaussian_state_from_moments`: the single-mode Gaussian builder that
  both photonic routes now share, so the Wick route of the finite chains and
  the exact many-body route of the Hubbard ring cannot drift apart in their
  covariance conventions.
- `theory.hubbard_current_correlation`: exact connected two-time current
  correlation of the driven chain, without Wick factorization.
- `theory.hubbard_quantum_state` and `theory.hubbard_squeezing_peak`: the
  Gaussian photonic state per emitted mode from that correlation. The Hubbard
  engine now yields a quantum state, not only a spectrum.
- `HubbardHHG(V=...)`: nearest-neighbour interaction (extended Hubbard),
  defaulting to zero; `theory.exciton_energy` for the brightest optical
  excitation and `theory.closed_shell` for the shell condition.
- Benchmark records `lange2024correlation` (PRA 109, 033110),
  `lange2025exciton` (PRL 135, 043603) and `bicircular_leakage2026`
  (arXiv:2603.24377v2, preprint-flagged) with nine checks; cross-check tier:
  the free limit against the shared moment builder; 5 fast tests.

### Notes
- The uncorrelated limit is exactly coherent only on a **closed shell**: at
  U = 0 the Peierls Hamiltonian conserves the momentum occupations, so an
  occupation eigenstate has no current fluctuation, but an open shell (L = 4)
  has a degenerate ground manifold that is not an occupation eigenstate and
  gives max|C| = 6.4e-2. `closed_shell(L)` reports the condition.
- Registering arXiv:2605.28236 as its own record was declined: its provenance
  entry names the same engines as `prabhu2026`, so it is treated as the
  preprint of that record and noted there, rather than counted twice.

## [1.72.0] — 2026-09-10

### Added
- `qhhg.cutoff_fluctuations`: the shot-to-shot width of the plateau cutoff as
  a self-calibrating witness. `cutoff_slope` measures dE_cut/dI and compares
  it with the ponderomotive bound; `driver_fano` and `fano_reference` give
  the Fano factor of each driver in closed form; `cutoff_variance` returns
  the variance the Fano factor implies together with the variance the
  classical ensemble samples, and flags whether the cutoff responds linearly
  over the range the driver explores; `sub_sql_witness` reports the ratio to
  the coherent reference; `shots_to_certify_sub_sql` returns the budget as a
  typed `DesignEstimate`.
- Benchmark record `cutoff_fluctuations2026` (arXiv:2605.21925,
  preprint-flagged) with two analytic checks and two signatures;
  cross-check tier: the sampled variance converges to the linear
  transduction as the driver's intensity distribution narrows; 4 fast tests.

### Notes
- The variance is taken from the driver's Fano factor rather than from the
  classical ensemble plus a vacuum floor: the classical ensembles carry only
  super-Poissonian excess, so an additive floor would put every driver at or
  above the standard quantum limit and no sub-shot-noise result could ever
  be certified. The ratio then equals the Fano factor exactly — 1 for a
  coherent driver, exp(-2r) for an amplitude-squeezed one.
- The measured cutoff slope stays below the ponderomotive law 3.17 U_p, by a
  factor 0.15 at 3e13 and 0.26 at 1e14 W/cm^2, because depletion caps the
  intensity the medium actually experiences.
- The linear transduction the witness assumes fails for broad intensity
  distributions, where the bright nodes saturate the cutoff; the flag fires
  for thermal and few-mode bright squeezed vacuum.

## [1.71.0] — 2026-09-10

### Added
- `qhhg.hierarchy`: which route to the harmonic quantum state applies to a
  given problem, and what the alternatives cost. `route_recommendation`
  encodes the capability table and the parameter tests (zero mean field,
  expansion ratio above 0.3, Fock truncation, correlated medium),
  `decision_table` reports one recommendation per observable,
  `hierarchy_report` runs every applicable route on one problem and refers
  the results to the exact one, and `markov_state_photonic` / `markov_scan`
  give the closed-form Markov photonic state and its deviation.
- Benchmark records `lange2025hierarchy` (PRA 111, 013113) and
  `riveradean2025mtef` (JCTC 21, 283) with two analytic checks and two
  signatures; cross-check tier: the three routes that apply to a bright
  coherent driver agree at two mean photon numbers; 4 fast tests.

### Notes
- The Markov photonic state keeps the area of the emitter's current
  correlation and discards its width, so it exceeds the non-Markovian
  photon number by 1 + (omega tau)^2 exactly and is flagged once the memory
  time reaches the inverse emitted frequency.
- At a mean photon number of 100 the exact, expansion and ensemble routes
  agree on the traced photon number to 5 %.

## [1.70.0] — 2026-09-10

### Added
- `hhg_click_statistics.antibunching`: `antibunching_witness` (from a photon
  distribution or its first four moments, with the delta-method standard
  error and the classical-bound claim at a stated confidence),
  `fock_reference`, `diluted_g2`, `emitter_number_crossover` and
  `shots_to_certify_antibunching` (typed `DesignEstimate`).
- Benchmark record `stammer2026_antibunching` (arXiv:2606.17620,
  preprint-flagged) with three analytic checks and one signature; cross-check
  tier: the distribution and moment routes against each other and against the
  Gaussian route; 4 fast tests.

### Notes
- `g2` is invariant under detection loss while the Mandel factor scales as
  `-eta`, so a witness quoted in `g2` survives an inefficient detector and one
  quoted in `Q` does not.
- Anti-bunching does not require a non-Gaussian state: an amplitude-squeezed
  beam is already sub-Poissonian (g2 = 0.83 at r = 0.4 displaced by 1.5).
  What `g2 < 1` rules out is any ensemble of classical fields.
- The coherence law dilutes the depth as 1/N while shot noise falls as
  1/sqrt(M), so the shots needed grow as N squared and the certifiable
  emitter number grows only as the square root of the shots.

## [1.69.0] — 2026-09-10

### Added
- `qhhg.fock_sfa`: exact Fock-space route to the harmonic quantum state.
  Expanded in the driver's amplitude quadrature the harmonic amplitude is a
  polynomial in one Hermitian operator, so the evolution is an exact
  conditional displacement, diagonal in that quadrature's eigenbasis:
  `driver_fock_vector` (coherent, Fock, thermal, squeezed-coherent),
  `fock_sfa_state` (traced observables, Mandel Q, quadrature variance,
  weighted truncation residual), `joint_photon_electron_distribution`,
  `ensemble_joint_distribution` and `husimi_validity_report`.
- `fluctuation_hhg(route="fock_exact")` alongside the expansion and
  ensemble routes.
- Benchmark records `gorlach2020` (Nat. Commun. 11, 4598) and `gorlach2023`
  (Nat. Phys. 19, 1689) with five checks: the classical limit and its
  1/nbar scaling, the product-state identity for a field-independent
  response, the driver-harmonic correlation, the validity edge of the
  ensemble picture, and the dependence of the harmonic yield on the
  driver's quadrature variance; cross-check tier: the three routes against
  one another; 4 fast tests.

### Notes
- The ensemble picture reproduces the traced harmonic observables to the
  documented O(1/nbar) (2.5 % at nbar = 25) and does not reproduce the
  joint driver-harmonic distribution (total-variation distance 0.21,
  mutual information larger by 2.3 times in the exact route). The library's
  validity flag is now demonstrated rather than asserted.
- Scope: one driving and one harmonic mode, second-order expansion in the
  amplitude quadrature, no driver depletion, so the energy budget is not
  closed and mean photon numbers are limited by the Fock truncation.

## [1.68.0] — 2026-09-09

### Added
- `bsv_source.polarization`: Stokes moments and the macroscopic
  polarization-entanglement witness of bright twin beams
  (`stokes_entanglement_witness`, NRF = 1 − η in closed form),
  `polarization_log_negativity` (2r/ln 2 lossless) and `brightness_scan`.
- `bsv_source.heralded`: conditional Fano factor of a heralded bright beam
  (`heralded_fano`, `heralding_scan`, `nrf_to_fano`), with the limits
  F(η=1) = 0, F(η=0) = 1 and the loss bound F ≥ 1 − η.
- `bsv_source.geometries`: beamlike / group-velocity-matched twin beams
  (`beamlike_jsa`, `beamlike_enhancement`), aperture-limited single-mode
  emission (`aperture_mode_number`), Raman-free gas-filled fibre four-wave
  mixing (`gas_filled_pcf_jsa`, `pcf_bandwidth`) and dispersion engineering
  in a two-crystal interferometer (`gvd_engineered_spectrum`, `gvd_scan`).
- Benchmark records `iskhakov2012` (PRL 109, 150502), `iskhakov2016`
  (Opt. Lett. 41, 2149) and `perez2015` (Nat. Commun. 6, 7707), covering
  also Pérez 2014, Finger 2015 and Lemieux 2016: eleven checks (six
  analytic, one inference, four signatures); cross-check tier: the Stokes
  witness against the Gaussian core's covariance; 4 fast tests.

### Notes
- The measured Fano factor 0.63 ± 0.01 implies an effective heralding
  efficiency of 0.68, below the 0.83 implied by the 7.8 dB noise-reduction
  factor; the gap is mode mismatch between herald and signal.
- The beamlike geometry's angular narrowing is outside the
  one-dimensional frequency model and is not claimed; only the brightness
  gain is anchored.

## [1.68.0] — 2026-09-09

### Added
- `bsv_source.polarization`: Stokes moments of bright twin beams
  (NRF = 1 - eta closed form), `stokes_entanglement_witness`,
  `polarization_log_negativity` and `brightness_scan` with the <N>^2 law
  of macroscopic polarization entanglement.
- `bsv_source.heralded`: conditional Fano factor of a heralded twin beam
  (F = 1 - eta_h), `nrf_to_fano` and `heralding_scan`.
- `bsv_source.geometries`: walk-off-compensated `beamlike_jsa` and
  `beamlike_enhancement`, `aperture_mode_number`, `gas_filled_pcf_jsa`
  and `pcf_bandwidth` (Raman-free platform flag), `gvd_engineered_spectrum`
  and `gvd_scan`.
- Benchmark records `iskhakov2012`, `iskhakov2016`, `perez2015`,
  `finger2015` and `lemieux2016` with ten checks (five analytic, one
  inference, four signatures); cross-check tier: the geometries against
  the gain-dependent mode solver and the coupled-mode engine; 4 fast tests.

### Notes
- The beamlike geometry is modelled in one spectral dimension: walk-off
  compensation raises the flux through better phase matching, while the
  reported angular narrowing to fewer than two modes per beam is a
  transverse effect the model does not resolve. The single-spatial-mode
  route that is captured is aperturing.

## [1.67.0] — 2026-09-09

### Added
- `gaussian_multimode.bloch_messiah_degeneracy`: multiplicity structure of
  the Bloch–Messiah squeezing spectrum, with `basis_unique` and
  `pairwise_degenerate`. For a non-degenerate (two-arm) process every
  squeezing eigenvalue has multiplicity at least two, so the supermodes
  inside each subspace are fixed only up to a rotation and any per-mode
  quantity read off a bare decomposition is basis dependent.
- `gaussian_multimode.resolve_twin_beam_basis`: removes that ambiguity by
  diagonalizing the signal-arm projector inside each degenerate subspace,
  returning arm-localized supermodes (weights 1 and 0 to 1e-16).
- `bsv_source.twin_beam_degeneracy_report`: the degeneracy of a physical
  source together with the correspondence between its Schmidt spectrum
  (one value per mode) and its symplectic spectrum (each value twice).
- Benchmark record `horoshko2019` (PRA 100, 013837, peer-reviewed): three
  analytic checks and one signature; cross-check tier: the frequency-domain
  Schmidt spectrum against the symplectic spectrum of the same source;
  4 fast tests.

## [1.66.0] — 2026-09-09

### Added
- `bsv_source.heavy_tail`: power-law photon statistics of amplified quantum
  noise — `pareto_photon_distribution` (truncated law with closed-form
  moments and the existence flags of the untruncated law),
  `moment_existence`, `sample_pareto_photons`,
  `empirical_mean_instability`, `fit_tail_exponent` (Hill estimator with a
  95 % interval).
- `drivers.HeavyTailDriver`, normalized to its **median** intensity because
  the mean is undefined for beta <= 2.
- Quadrature guard: `experiment._stratified_nodes` and
  `ensemble_node_statistics_error` refuse a driver whose intensity law has
  no finite mean or variance, and say what to do instead.
- Benchmark record `manceau2019` (PRL 123, 123606, peer-reviewed): two
  analytic checks, one **quantitative** check (Hill estimator recovers
  beta = 1.31 +- 0.05 from synthetic samples) and one signature (the sample
  mean grows by two decades between 1e3 and 1e5 samples at beta = 1.31 and
  is stable at beta = 4); cross-check tier: sampler against the closed-form
  law; 4 fast tests.

### Notes
- Convention: the reported exponent is that of P(N) ~ N^-beta, so a moment
  of order m exists only for beta > m + 1 (tail index beta - 1 > m). At the
  measured beta = 1.31 neither the mean nor the variance exists, and a
  finite sample mean is an artefact of the truncation.

## [1.65.0] — 2026-09-09

### Added
- Time ordering in high-gain PDC: `high_gain_pdc(time_ordering=)` and
  `gain_dependent_modes(time_ordering=)` — the ordered product of step
  exponentials (default) against the time-ordering-neglected single
  exponential exp(Ω₁) of the z-averaged generator.
- `bsv_source.magnus_correction`: the second Magnus term
  Ω₂ = ½∫dz₁∫₀^{z₁}dz₂ [A(z₁), A(z₂)] with `magnus_ratio` = ‖Ω₂‖/‖Ω₁‖ and
  the `ordering_negligible` criterion (10 %).
- `bsv_source.time_ordering_report`: transfer-matrix distances of exp(Ω₁)
  and exp(Ω₁+Ω₂) from the ordered solution, with the photon numbers and
  mode numbers of both routes.
- `bsv_source.gain_induced_group_delay`: group delay of the leading Schmidt
  modes referred to the low-gain modes of the same crystal.
- Benchmark record `thekkadath2024` (PRL 133, 203601, peer-reviewed): three
  analytic checks (commuting limit, ratio linear in gain, second order
  improves on first) and one signature (delay grows with gain, vanishes
  without ordering); cross-check tier: the Magnus series against the
  ordered product; 4 fast tests.

### Notes
- Neglecting time ordering underestimates the photon number: for a
  phase-mismatched source the unordered/ordered ratio falls from 0.999 at
  gain 0.25 to 0.55 at gain 4. The Magnus series ceases to help beyond
  `magnus_ratio` ≈ 1, where only the ordered solution is meaningful.

## [1.64.0] — 2026-09-09

### Added
- `bsv_source.gain_dependent`: Schmidt modes with gain-dependent shapes —
  `gain_dependent_modes` (frequency-domain Bogoliubov transfer
  dT/dz = Γ[[0,F],[F†,0]]T, singular-value decomposition of V at every
  step, mode number K(z), marginal width, mode-shape overlap against the
  low-gain basis of the same crystal, Bogoliubov residual),
  `fixed_shape_error` with the `fixed_shape_valid` criterion,
  `mode_number_vs_gain_dynamic`, `double_gaussian_jsa` (the closed-form
  anchor source) and `driver_from_source`.
- `results.ModeSpectrum`; benchmark record `sharapova2020` (PRResearch 2,
  013371, peer-reviewed) with four analytic checks and one signature;
  cross-check tier: frequency-domain transfer against the quadrature-space
  `high_gain_pdc` (mode number and r_k agree to 1e-4); 4 fast tests.
- `BSVDriver` built by `driver_from_source` carries a gain-dependent
  effective mode number, so its g² is a function of gain
  (2.563 → 2.988 between gain 1e-3 and 6 for a phase-mismatched source).

### Notes
- `photons` counts one arm (as `photons_per_pulse`); `photons_both_arms`
  counts signal and idler (as `high_gain_pdc`).
- The low-gain reference is the z-integrated joint amplitude, not F(0), so
  the phase-mismatch structure of the crystal is not attributed to gain.

## [1.63.0] — 2026-09-04

### Added
- Tutorials 29–35 (quantum materials and forbidden harmonics; topological
  chains; fluctuation-operator HHG; quantized propagation and back-action;
  quantum-ADK ionization and nanotip photoemission; typed results, units,
  recipes and the stability layer; Bayes factors, CV-QKD protocols and the
  errors of the ensemble picture) and four design examples (forbidden-
  harmonic sensor, topological phase discrimination, decoherence length,
  ionization boost). "Additions" sections in tutorials 02, 10, 11, 15 and
  26 for typed results and node schemes, protocols, per-node propagation,
  dashboard tolerances and the cross-check registry, Bayes factors.
- `tools/nbbuild.py`: notebook builder that executes every cell and stores
  the output (no Jupyter dependency).

## [1.62.0] — 2026-09-04

### Added
- `semiclassical.qadk`: photon-statistics-averaged tunnelling (`qadk_rate`,
  effective-intensity boost, `boost_vs_g2`, `infer_intensity_from_boost`),
  multiphoton boosts as normalized intensity moments with the gamma-law
  closed form Γ(k+n)/(Γ(k)kⁿ) (`multiphoton_boost`,
  `infer_nonlinearity_from_boost`), `keldysh_parameter`, and
  `ionization_conditioned_state` (posterior amplitude law, conditioned
  intensity, mutual information between ionization and the field).
- `applications.nanotip`: `NanotipMedium` (work function, field
  enhancement, SFA direct electrons plus a classical rescattering plateau),
  `postselected_spectra` (shot-averaged vs photon-number-post-selected
  spectra), `spectrum_cutoff_energy`, `edge_sharpness`,
  `cutoff_energy_scaling`.
- Benchmark records `jiang2026` (Nature 654, 356; closed-form moments,
  inferred five-photon nonlinearity of the measured 23.7-fold boost,
  tunnelling-boost tail ordering) and `heimerl2025` (Nat. Phys. 21, 1899;
  post-selected cutoffs growing with photon number, sharp edge only under
  post-selection, cutoff-exponent reference that becomes quantitative once
  the Source-Data curve is attached as benchmarks/data/heimerl2025_cutoff.csv);
  3 fast tests.

## [1.61.0] — 2026-09-04

### Added
- `propagation.quantum_medium`: node-resolved quantized propagation of a
  bright driver — `propagate_driver_state` (per-node ionization loss and
  plasma phase as Gaussian channels per slice; node-mixture coherence
  factor, purity and minimum variance versus length; typed
  `results.PropagationRecord`), `harmonic_nonclassicality_vs_length`
  (harmonic Gaussian mixture accumulated over slices with plasma phase,
  Constant phase mismatch and Henke absorption; driver fluctuations
  transferred with the per-node linear map in vacuum units and minimal
  noise; minimum variance, Mandel Q, coherence and yield versus length;
  maximum squeezing length), `channel_composition_check`.
- Benchmark record `riveradean2026` (Nat. Commun. 2026, peer-reviewed):
  channel-composition closed form, coherent-driver identity (analytic);
  BSV decoherence with length, narrower distributions decohere less,
  harmonic squeezing bounded by loss (signatures); cross-check tier: node
  route vs mean-field back-action for a coherent driver (loss and plasma
  phase within 20 %); 3 fast tests.

## [1.60.0] — 2026-09-04

### Added
- `qhhg.fluctuation_operator`: HHG from the dipole-correlation operator with
  a mean-plus-fluctuation driver — `response_derivatives` (first and second
  derivatives of the harmonic amplitudes in the driver's relative amplitude
  and phase), `driver_covariance`, `hhg_spectrum_fluctuation` (Wick
  expansion: mean-field part with its vacuum-induced shift, linear and
  quadratic fluctuation parts, validity ratio), `harmonic_correlations`
  (intra-/inter-harmonic and harmonic–driver g²), `inheritance_closed_form`
  (Isserlis), `ordering_comparison` (normal vs Husimi ordering closed
  forms), `fluctuation_hhg` (expansion and ensemble routes with common keys).
- Benchmark record `liu2026` (PRResearch 8, 023326, peer-reviewed): coherent
  limit, linear-response inheritance, moment ordering (analytic) and the
  validity edge for large relative fluctuations (signature); cross-check
  tier: expansion vs Husimi sampling within 6 % for bright coherent and
  amplitude-squeezed drivers; 4 fast tests.

## [1.59.0] — 2026-09-04

### Added
- `media.finite_chain.SSHChain`: real-space SSH/Rice–Mele chains (open or
  periodic), closed forms (winding number, Zak phase, gap, edge states and
  localization length), Crank–Nicolson response in the length or velocity
  (Peierls) gauge, per-cell current, optional propagator and frequency-domain
  current operators for connected correlations.
- `qed.current_correlation`: Gaussian harmonic state from ⟨Ĵ(Ω)⟩ and the
  connected current correlation (Wick), `squeezing_spectrum`,
  `phase_discrimination`; typed `results.ChainResponse`.
- Benchmark record `lange2026ssh` (arXiv:2602.16454, preprint-flagged): two
  analytic checks (winding/edge states; edge-splitting closed form
  w(1−(v/w)²)(v/w)^N) and two signatures (squeezing near the gap in both
  phases; size-dependent discrimination by squeezing, not by the spectrum);
  cross-check tier: periodic chain vs k-space Rice–Mele SBE within 15 %;
  provenance entry for arXiv:2602.16454; 4 fast tests.

## [1.58.0] — 2026-09-04

### Added
- `media.quantum_material`: `BicircularDriver` (counter-rotating ω/2ω classical
  components plus a quantum mode with its own polarization profile and Husimi
  fluctuations), `vector_response`, `helicity_spectrum` (σ± yields at ±qω).
- `SBEMedium(grid="lattice")`: Γ-centred reciprocal-lattice k grid for 2D
  models (exactly C3/inversion symmetric); `propagate_vector` for vector
  fields with the dipole along the instantaneous field direction.
- `applications.forbidden_harmonics`: `forbidden_harmonic_spectrum`
  (photon-counting vs mean-field yields, forbidden ratios, helicity contrast,
  mixture g²), `forbidden_harmonic_g2`, `helicity_switching_map`,
  `fluctuation_sensitivity` (DesignEstimate), `fluctuation_response_linear`
  (perturbative route; activated part obeys g² = 3).
- `results.HelicitySpectrum`; benchmark record `prabhu2026` (PRB 2026,
  doi:10.1103/v886-ypf7) with two analytic and one signature check
  (selection rule, helicity alternation, activation of H6 by a linear
  admixture ×5.5); provenance entry for arXiv:2605.28236; cross-check and
  convergence tier tests; 7 fast tests.

### Changed
- SBE propagators parallel-transport the band basis in time along the path
  k(t), so the coherences keep a consistent gauge (the scalar path previously
  re-diagonalized at every sub-step); all existing anchors pass.

## [1.57.0] — 2026-09-04

### Added / Changed
- `casestudies.bsv_hhg_design_scan(propagation_mode=)`: per-node propagation
  (each intensity node propagated at its own ionization fraction, weighted
  sum) alongside the mean-ionization route; new row keys
  `*_per_node`, `per_node_over_mean_yield`. For the single-mode driver at
  1e14 W/cm² the per-node macroscopic knee is H29 (mean route H67) and the
  yield ratio 4.3 (7.6) at 0.01 bar; the routes agree for M = 4.
- `results.Spectrum.from_run` reads `amplitude_nodes`/`weights`;
  `Certification.from_test(..., trace=)`; `certify_squeezing_calibrated` and
  `certify_against_calibration` record `n_per_delay` and accept `typed=True`.
- Stability tiers: `results`, `units`, `serialization`, `recipes` moved to the
  experimental tier with earliest promotion in 1.58.0
  (`api_stability.PROMOTION_CANDIDATES`); promotion rule in
  `DEPRECATION_POLICY.md`.
- `multiplexed_clicks` docstring names the gate-2 afterpulse approximation;
  reproduction-gallery scripts attach shipped benchmark data through
  `load_digitized_csv`.
- 3 tests (`tests/test_round3.py`); API snapshot refreshed (668 symbols).

## [1.56.0] — 2026-09-04

### Added
- `results`: typed result schemas (`Spectrum`, `GaussianResult`, `Certification`,
  `DesignEstimate`) with units, scope, provenance, version, dictionary-style
  read access, NeXus save/`load_result`; `run_experiment(typed=True)`,
  `harmonic_quantum_state(typed=True)`.
- `api_stability`: core/experimental tiers, `deprecated` decorator, public-API
  snapshot (`tests/api_snapshot.json`, 667 symbols) with an enforcing test;
  `DEPRECATION_POLICY.md`.
- `units`: typed lab units (pint backend or built-in table), `lab_to_au`.
- `benchmarks.crosschecks`: cross-check registry for the 25 engine modules and
  the `crosscheck` pytest tier (10 two-engine comparisons); `lab` extra.
- Optional-dependency CI job (numba, jax, h5py, pint, thewalrus; strawberryfields
  attempted) and `tests/test_optional_dependencies.py`.
- `su11_interferometer.su11_covariance_jax`.

### Fixed
- JAX autodiff path of `qfi_autodiff` (NumPy state builders were not traceable
  and the path fell back silently; now a traceable covariance in float64 agrees
  with finite differences to 3e-9).
- HDF5 writer: NumPy unicode arrays are stored as variable-length strings.

## [1.55.0] — 2026-09-04

### Added / Changed
- `benchmarks.residual_dashboard`: per-kind fractional-residual tolerances
  (analytic 1e-2 for rounded published closed forms, quantitative/inference/
  calibrated 10 %, reproduction 25 %, reference factor 2) with |pull| < 3
  where an uncertainty exists; `within_tolerance`, `criterion`,
  `outside_tolerance` and residual-based regression flags.
- ETPA: one implementation — `spectroscopy.etpa_rates` gained
  `entanglement_area`; `spectroscopy_imaging.etpa_rates_from_jsa` is a thin
  wrapper.
- 3 tests (`tests/test_r14_r16.py`).

## [1.54.0] — 2026-09-04

Second-round referee items R10–R13.

### Added / Changed
- R10 `expdata.log_marginal_likelihoods` (local-grid quadrature under
  explicit uniform priors), `bayes_factor_laplace`, `bayes_factor_nested`
  (dynesty, optional), `bayes_factor_report` (quadrature/Laplace/BIC side by
  side; agree to 0.02 and 0.3 in log10 on the example data).
- R11 `harmonic_quantum_state(mode="linear_response")`: transfer map with
  the orientation-preserving Fourier convention (det L > 0) and the
  minimal added noise ½|1 − det L| 𝟙 (`noise_model="minimal"`, default;
  `"copy"` kept for comparison). H3 headline unchanged (V_min 0.454,
  Q −0.09); coherent drivers stay coherent to 0.4 %.
- R12 2D honeycomb SBE anchor converged (H2/H3 0.67 → 0.22 → 0.025 at
  30², 40², 56² k points); convergence-tier test added; run times stated.
- R13 `casestudies.bsv_extension_model_band`: SFA vs 1D-TDSE extension of
  the same ensemble, knee estimator, node-independent 99 %-quantile
  extension, Nyquist grid flags. The design-scan extension is node
  dependent (+30 at 8 nodes, +35 at 12); quantile-99: +55 (SFA) / +59 (TDSE).
- 3 fast tests (`tests/test_r10_r13.py`) + 1 convergence-tier test.

## [1.53.0] — 2026-09-04

Second-round referee items R6–R9.

### Added / Changed
- R6 `dynamics.temporal_mode_backaction` (ionization-gated plasma phase
  within the pulse, effective shear on the dominant temporal mode, mode
  matching), `linearization_check` (valid for coherent-like drivers,
  invalid for BSV), `plasma_defocusing_length`; `self_consistent_driver`
  labels its result as an upper bound (peak shear). At 1.5e14 W/cm²,
  2e19 cm⁻³, 0.1 mm: 5.6 dB (temporal-mode) vs 8.4 dB (bound).
- R7 `photonic_time_crystal.ptc_lossy_output` integrates the Lyapunov
  equation continuously (exact at the Gaussian level); the former lumped
  recursion is `ptc_lossy_output_lumped` (2–5 % low in photon number).
- R8 `measure.filtered_mode_number_svd`: mode number from the SVD of the
  filtered JSA; the transmission-weighted `filtered_mode_number` is its
  low-filtering limit (overestimates by 16 % at one mode-width).
- R9 `measure.multiplexed_clicks(afterpulse_mode=)`: afterpulses in the
  next gate (gate-1 witness untouched, gate-2 histogram returned) or as an
  effective dark-count rate; histograms always of length N + 1.
- GasJet.response now returns `survival_amplitude` and
  `cycle_emission_weights`.
- Tests updated in `test_roadmap_b/d/f`; Figs. 4, 11 and 9 regenerated.

## [1.52.0] — 2026-09-04

Second-round referee item R5: a genuine quantitative reproduction.

### Added
- Eight validation checks of kind `quantitative` (χ² and pulls): BSV pump
  g^(2,3,4) = (2n−1)!! vs 2.97±0.06, 14.8±0.6, 108±9 (χ² = 0.47/3 dof);
  harmonic-yield enhancement g_BSV/g_ps vs 2.86±0.08, 13.6±0.8, 71±6
  (χ² = 5.7/3 dof); plus a reference check of the harmonic bunching.
  Suite: 61 checks, 60 pass, 1 registered known failure; kinds now include
  8 quantitative (previously 0).
- `pyproject`: benchmark data files declared as package data.
- 2 tests (`tests/test_r5_quantitative_reproduction.py`).

### Notes
- The Source-Data ZIP files of Rasputnyi et al. (2024) (CC BY 4.0) could
  not be retrieved in the development environment; the same attachment
  path applies once downloaded.

## [1.51.0] — 2026-09-03

Second-round referee item R4: explicit, consistent CV-QKD protocols.

### Added
- `applications.protocol_terms` / `PROTOCOLS` / `protocol_comparison`: one
  set of mutual-information and Holevo formulas (Laudenbach et al. 2018)
  for `squeezed_homodyne`, `coherent_homodyne`, `coherent_heterodyne`, using
  both correlation invariants (c_x, c_p).
- `protocol=` argument on `gaussian_key_rate`, `key_rate_from_state`,
  `tmsv_channel_key_rate`, `comb_multiplexed_key_rate`,
  `finite_size_key_rate`, `trusted_noise_rate`, `comb_demultiplexing_rate`,
  `comb_resource_comparison`, `supermode_extraction_key_rate`; every result
  carries a `protocol` label. Defaults preserve all published numbers
  (asymptotic/comb: squeezed_homodyne; finite-size module: coherent_homodyne).
- `qkd_finite_size._holevo_and_mi` now routes untrusted detection through
  `protocol_terms`: the asymptotic and finite-size modules agree exactly for
  all three protocols (previously 0.677 vs 0.311 bit/use under one label).
- 3 tests (`tests/test_r4_qkd_protocols.py`), including a Table S13
  regression for asymmetric correlations.

## [1.50.0] — 2026-09-03

Second-round referee item R3: the mixture picture and its error.

### Added
- `experiment.ensemble_node_statistics_error`: node-quadrature error of the
  intensity moments (stratified vs Gauss–Laguerre nodes vs n_samples) and
  the O(1/n̄) model error of the classical-field picture for BSV/thermal
  drivers (exact quantum g² = 1 + 2/M + 1/n̄).
- `experiment.set_node_scheme("gauss")`: Gauss–generalized-Laguerre
  intensity nodes for gamma-law drivers (thermal, M-mode BSV), exact for
  polynomial moments (g² to 1e-13); default remains "stratified".

## [1.49.0] — 2026-09-03

Second-round referee item R1: quantum-orbit amplitudes.

### Changed
- `semiclassical.saddlepoint.orbit_amplitude`: single-branch stationary-phase
  evaluation on the physical root (Im t' > 0) — phase Ωt − S and tunnelling
  factor from the same exponent; analytic Hessian of the constrained action
  (`action_hessian`, verified against finite differences); Gaussian bound
  state as the default matrix element (hydrogenic has a pole at the
  ionization saddle and is supported for geometry/phases only). Removes the
  20× monotonic magnitude bias of v1.41–v1.48.
- `sfa_dipole_response`: `matrix_element="gaussian"` and
  `excursion_window=(τ_min, τ_max)` (trajectory-resolved grid SFA).
- New benchmark record `lewenstein1994` with checks `cutoff_law_3p17`
  (passes) and `spa_amplitudes_vs_grid_sfa` (kind analytic; measured
  per-orbit shape residual 5.6 dB against the 3 dB criterion) registered in
  `KNOWN_FAILURES`; `run_validation_suite` reports `known_failures` and
  `all_passed_except_known`. Suite: 52 checks, 51 pass, 1 known failure.
- Coherence factors of `harmonic_phase_coherence` recomputed with the
  consistent amplitudes (H21: short/long 0.53/0.31 at M=1, 0.90/0.06 at
  M=100); the trajectory-filter conclusion is unchanged.

## [1.48.0] — 2026-09-03

Roadmap H: infrastructure (H.1–H.5).

### Added
- H.1 CI matrix (3 OS × 3 Python) with ruff/mypy/numpydoc, coverage,
  convergence-tier, oracle and docs jobs; `.pre-commit-config.yaml`;
  `CITATION.cff`; `.zenodo.json`; pyproject extras (`dev`, `perf`, `jax`,
  `io`, `interop`, `docs`), markers, tool configuration, entry-point group.
- H.2 Sphinx site (`docs/`: conventions page, API reference, tutorial gallery)
  and `benchmarks.reproduction_gallery` (one sphinx-gallery script per
  benchmark record; digitized CSV overlay hook).
- H.3 `tests/convergence` tier (`-m convergence`), `tests/test_properties.py`
  (Hypothesis or seeded), `benchmarks.residual_dashboard` (history JSON,
  regression flags).
- H.4 SFA kernel backends (`set_sfa_kernel_backend`: loop/blocked/numba;
  blocked bit-identical, numba optional), `parallel.parallel_map` and
  `run_experiment(n_jobs)`, `parallel.cached`/`configure_cache`,
  `su11_interferometer.qfi_autodiff` (JAX optional).
- H.5 `plugins` (runtime-checkable protocols, registry, entry points),
  `recipes` (YAML/JSON recipes, canonical hash, provenance, `run_recipe`),
  `serialization` (NeXus-style HDF5/npz for states and results).
- 7 + 38 tests (`tests/test_roadmap_h.py`, properties, convergence tier).

## [1.47.0] — 2026-09-03

Roadmap G: metrology and applications (G.1–G.5).

### Added
- G.1 `su11_interferometer.advanced`: `seeded_su11_state`,
  `truncated_su11_state`/`truncated_su11_cfi`, `hybrid_su11_su2_state`,
  `qfi_matrix` (polarization identity), `multiparameter_bound` (phase +
  loss), `adaptive_bayesian_phase` (adaptive vs two-reference baseline:
  rms 0.0175 vs 0.0238), `su11_spectroscopy` (dispersive sample, fringe
  calibration).
- G.2/G.4 `applications.spectroscopy_imaging`: `transient_absorption_snr`,
  `dose_limited_microscopy`, `etpa_rates_from_jsa` (with caveat), `ghost_image_snr`
  (pairs vs thermal with the D.1 click model).
- G.3 `applications.qkd_finite_size`: `finite_size_key_rate` (composable,
  worst-case parameter estimation), `trusted_noise_rate`,
  `discrete_modulation_rate` (four-state Z4), `comb_demultiplexing_rate`.
- G.5 `applications.chiral_ensemble`: `chiral_hhg_dissymmetry_ensemble`,
  `pecd_asymmetry_ensemble`, `instantaneous_chirality` (proxy models over
  the two-polarization Wigner ensemble; helicity pinned for circular light).
- 9 tests (`tests/test_roadmap_g.py`).

## [1.46.0] — 2026-09-03

Roadmap F: sources and CV toolkit (F.1, F.2, F.3, F.5).

### Added
- F.1 `bsv_source.high_gain`: `high_gain_pdc` (coupled-mode Bogoliubov
  solver with z-dependent JSA, pump depletion, thermal admixture),
  `gaussian_jsa`, `fiber_fwm_jsa`, `mode_number_vs_gain`. Separable JSA →
  single squeezer r = gain exactly; Schmidt-mode number equals the SVD value
  at low gain and decreases with gain (1.98 → 1.38; 1.49 → 1.23 with GVM).
- F.2 `photonic_time_crystal.general_floquet`: arbitrary periodic
  modulation (ODE monodromy), `ptc_bands_general` with dispersion and loss,
  `ptc_lossy_output` (damped monodromy + loss noise), `lasing_threshold`,
  `sellmeier_like`, `cluster_from_squeezers` (finite-squeezing linear/square
  clusters, 10 dB GKP threshold fraction).
- F.3 `structured_light.spatial_gaussian`: `lg_mode`, `harmonic_oam_spectrum`
  (Wigner-sampled multinomial OAM spectra; weights ∝ C(q,k)² for balanced
  superpositions), `coherent_vortex_state`, `vector_beam_stokes`,
  `spin_orbit_entanglement`.
- F.5 `interop`: conventions (ħ, ordering) for Strawberry Fields, The
  Walrus, MrMustard, QuantumOptics.jl; exact conversions, npz/json export
  and import, optional oracles (skipped when packages are absent).
- 9 tests (`tests/test_roadmap_f.py`, one skipped without The Walrus).

## [1.45.0] — 2026-09-03

Roadmap E: statistics and inference (Layer 4).

### Added
- E.1 `expdata.likelihood`: `mle_fit` (exact-likelihood MLE, observed Fisher
  information, Wald CI for V_min), `profile_likelihood_interval`,
  `coverage_check` (empirical coverage of both intervals).
- E.2 `posterior_sample` (adaptive Metropolis, flat prior on the physical
  region), `bayes_factor_squeezed` (nested-model BIC/Schwarz factor;
  coherent data median 0.18 — the region-odds factor is anticonservative
  and is documented, not used), `prior_probability_squeezed`,
  `sequential_test` (Wald SPRT on electron batches), `blind_trace`/`unblind`.
- E.3 `expdata.tomography_mle`: `gaussian_homodyne_mle` (N-mode covariance
  from quadrature settings), `fock_homodyne_mle` (RρR MLE with rank
  truncation = compressed sensing), `cross_validated_rank`,
  `simulate_homodyne_histograms`, `homodyne_settings`, `sample_homodyne`.
- E.4 `SystematicBudget` (correlated Monte-Carlo propagation, per-source
  breakdown, cross term) and `streaking_certification_budget`.
- 6 tests (`tests/test_roadmap_e.py`).

## [1.44.0] — 2026-09-03

Roadmap D: detection, measurement and noise models.

### Added
- D.1 `measure.detectors`: `ClickDetector` (efficiency, dark counts,
  afterpulsing, dead time, jitter), `multiplexed_clicks`, `PNRDetector`
  (finite resolution), `EMCCDCamera` (Gamma gain register, F² = 2,
  effective QE, thresholded clicks), `XUVDetector` (MCP/photodiode),
  `Spectrometer` (resolution, filter), `filtered_mode_number` (effective
  Schmidt-mode number after spectral filtering).
- D.2 `rabbitt_classical_contrast`, `rabbitt_contrast_discrimination`,
  `propagate_systematics` (κ, σ₀² offsets into the retrieved V_min).
- D.3 `sfa_streaking_spectrogram` / `retrieve_from_spectrogram`: SFA
  streaking amplitude with Wigner-sampled quantum vector potential; the
  A² phase gives a 2ω variance modulation even for a coherent driver
  (4–8 % at 24–48 as); blur factor B reproduced.
- D.4 `xuv_homodyne_distribution` (mode matching, efficiency, LO noise),
  `displaced_parity_reconstruction` (shots, efficiency), `heralded_xuv_photon`.
- D.5 `kraken_measurement` (resolution, Poisson shot noise), `kraken_invert`
  (Tikhonov + PSD projection, projected-gradient MLE, bootstrap),
  `ion_electron_state` (ion reduced state, entanglement entropy).
- 9 tests (`tests/test_roadmap_d.py`).

## [1.43.0] — 2026-09-03

Roadmap C: non-Gaussian core (C.1 completion, C.2, C.3).

### Added
- C.2 `nongaussian.PolyGaussianState` / `gaussian_expectation`: general-
  degree polynomial×Gaussian components (Fock-n, lossy Fock mixtures,
  squeezed Fock states, photon-number mean/variance, phase QFI 4 Var n) via
  polynomial substitution and whitened Gaussian moments; exact against
  QuTiP (1e-15).
- C.2 `nongaussian.MultimodeLCoG`, `entangled_coherent_state`: N-mode LCoG
  with exact partial traces, purities, per-mode loss, moments, covariance
  witness; reduced linear entropy of ECS matches the Gram closed form
  (1e-10); the covariance witness is blind where the ECS is maximally
  entangled.
- `nongaussian.gkp_state`: finite GKP as a squeezed coherent superposition
  (QuTiP oracle 1e-5).
- C.1 completion: log-domain Wigner evaluation (fixes NaN for distant
  components), `merge_duplicates`, `reduce(tol)` with error bound,
  `cancellation_monitor`.
- C.3 `gaussian_reference`, `hs_non_gaussianity`, `gaussian_unitary_distance`,
  `negativity_under_loss`.
- 14 tests (`tests/test_roadmap_c.py`).

## [1.42.0] — 2026-09-03

Roadmap B.3–B.5 (B.1/B.2 were completed in v1.28/v1.36).

### Added
- B.3 `dynamics.self_consistent_driver` / `fundamental_response`: driver
  propagation through the medium in the decoupled-mode picture — energy
  loss to ionization (Ip + 2Up per electron), plasma and atomic nonlinear
  phase, and the Kerr-type shear 2I ∂φ/∂I of the driver's Gaussian
  fluctuations. At 1.5e14 W/cm², 2e19 cm⁻³, 0.1 mm: phase −0.27 rad, loss
  2.5 %, driver squeezed to V_min/V_vac = 0.15 (anti-squeezed 7.2), purity
  0.97; vanishes below the ionization threshold.
- B.4 `qed.condition_on_harmonic` / `joint_driver_harmonic_state`: exact
  Fock-0/1 projection of a two-mode Gaussian state into one LCoG component
  (TMSV anchors to 1e-16; squeezed-driver heralding vs QuTiP oracle to
  1e-9). The joint state is a passive coupling (the "copy" picture of
  v1.36 is not a valid state; the constructor checks the uncertainty
  principle).
- B.5 `dynamics.truncated_wigner` / `lossy_gaussian_covariance`: Heun-
  integrated truncated-Wigner SDE with Kerr, parametric gain and loss;
  exact-law anchors for loss and parametric gain, Kerr mean-field phase;
  reproduces the S-shaped Kerr-BSV phase-space distribution with loss.
- 6 tests (`tests/test_roadmap_b.py`).

## [1.41.0] — 2026-09-03

Roadmap A: strong-field engines (Layers 0 and 2).

### Added
- A.1: `sfa_dipole_response` returns `cycle_emission_weights` (ionization-
  gated emission per optical cycle).
- A.2: `semiclassical.saddlepoint` — quantum-orbit SFA: complex saddle
  points of the short/long/cutoff orbits from the classical three-step map,
  stationary-phase amplitudes and phases, bound states (Hydrogenic1s,
  GaussianBound, noble_gas, LCAODiatomic with two-centre interference),
  optional PPT Coulomb factor, `harmonic_phase_derivative` (α_short 0–5,
  α_long 19–24 ×1e-14 cm²/W at 800 nm — literature values),
  `harmonic_phase_coherence` under quantum drivers (trajectory filter: long
  orbit coherence 0.04 at M = 100, short 0.9).
- A.3: `media.TDSEAtom1D` — 1D soft-core split-operator TDSE (ground state
  −0.50000 a.u.), Medium interface (usable in run_experiment), dipole/
  acceleration spectra, `photoelectron_spectrum` (10U_p rescattering
  plateau); `media.ati_direct_amplitude` (direct-electron SFA).
- A.4: `experiment.ati_spectrum_quantum_driver` — ATI momentum spectra
  averaged over the driver ensemble (direct SFA or TDSE per node); BSV M=1
  extends the direct plateau from √(4⟨U_p⟩) to the brightest node's 2U_p.
- A.5: `media.SBEMedium` — multiband SBE in the length gauge (moving frame,
  gauge-fixed numerical dipoles and Berry connections, T2 dephasing, RK4
  with sub-stepping) for 1D/2D tight-binding Hamiltonians; `rice_mele_chain`,
  `gapped_graphene`, `harmonic_yields`; `media.ExternalMedium` for tabulated
  TDDFT currents (npz). Anchors: linear response to 0.5 %, inversion symmetry
  (H2/H3 0.03 vs 10).
- 12 tests (`tests/test_strongfield_engines.py`).

### Scope
- The saddle-point engine is monochromatic (envelopes enter through the
  ensemble nodes); CQSFA trajectories and 3D TDSE are not implemented.

## [1.40.0] — 2026-09-02

Four further case studies in `ultrafastq.casestudies`.

### Added
- `kerr_bsv_negativity_budget`: Kerr-induced Wigner negativity of the
  squeezed-coherent components of BSV on the (n̄, Φ = γn̄) grid, i.e. the
  non-Gaussianity parameter Λ = γn̄^{3/2}; every component keeps negativity
  down to the universal Wigner-positivity bound at 50 % loss, the depth at
  fixed loss grows with Λ (n̄ = 16: −0.02 → −0.06 at 20 % loss for Λ = 1.2 →
  12). The published regime (Λ ~ 1e6 Φ) is stated as beyond the oracle.
- `propagate_harmonic_gaussian`, `constant_yield_factor`,
  `harmonic_state_propagation_scan`: slab-by-slab 1-D build-up of the
  harmonic Gaussian state with phase slip, source and absorption. Anchors:
  Constant phase-matching factor for a coherent source (1e-2 at 300 slabs),
  additive squeezing when phase matched; the net squeezing parameter is
  r·sinc(ΔkL/π), so the squeezing coherence length is half the yield's;
  absorption leaves the state mixed.
- `statistics_inheritance_scan`: order-by-order test of the I^p inheritance
  picture with effective exponents fitted over the sampled intensities and
  the power-law prediction on the same nodes; depletion of the bright tail
  keeps the mixture g² (2.4–6.5) 3–10× below the power-law prediction
  (8–41); the local derivative is unusable in the plateau.
- `click_certification_budget`: shots for certifying Q_B < 0 with a
  percentile-bootstrap test (anticonservative at few shots) and a
  null-referred test (size 0.01–0.09); 91/780/2600 shots for 90 % power at
  η = 0.5/0.2/0.1.
- `nongaussian.bsv_mixture.kerr_component_negativity`: the loss channel is
  applied by Fock-space Kraus operators (identical result, no dense
  two-mode exponential).

## [1.39.0] — 2026-09-02

Three quantitative case studies (referee recommendation 1), composed from
public functions in the new top-level module `ultrafastq.casestudies`.

### Added
- `bsv_hhg_design_scan`: BSV-driven gas HHG with depletion and macroscopic
  propagation versus mode number, mean intensity and pressure (argon, 1-mm
  medium). Single-atom −25 dB extension +40/+29/+19 orders for M = 1/2/4 at
  1e14 W/cm² with 7–11× the coherent plateau yield; capped by depletion at
  2.5e14 W/cm² (24–26 % ionization, +22–26 orders, yield 0.5–0.65×); the
  macroscopic extension survives only while the ensemble ionization keeps
  the coherence length above the medium length (full at 1e14/0.01 bar,
  reduced at 0.1 bar, removed at 2.5e14 with yield 0.1–0.5×).
- `streaking_certification_budget`: design estimate, optimal calibration
  share from the analytic fit covariances (n_cal/n_meas = √(b/a) ≈ 1,
  share 50–52 %), Monte-Carlo electrons for 90 % power with a measured
  reference (1.7–2.8× the design estimate), LR discrimination power
  (0.81–1.00) and size (0–0.06), and the wavepacket limit.
- `comb_resource_comparison` and `supermode_extraction_key_rate`: the four
  comb sources normalized to the same strongest supermode squeezing under
  a common per-mode transmission; direct pairs of the rank-one/two
  resonant combs carry no key at any T (sibling noise), seeded-sideband
  pairs to T = 0.8, PTC pairs to T = 0.7 (0.63 bit/use lossless);
  supermode extraction equalizes the twin-beam sources but leaves the
  rank-one comb at 0.03 bit/use; cluster nodes 1/2/2/6.

## [1.38.0] — 2026-09-02

### Added
- `benchmarks.scaling_report(quick, fmt, include_fock)`: wall-clock timings
  of the main kernels versus problem size with global and asymptotic
  power-law exponents and named bottlenecks — SFA dipole O(n_t²) (23 ms at
  n_t = 360, 0.66 s at 2880; asymptotic exponent 1.8), Gaussian-core
  symplectic eigenvalues and Bloch–Messiah O(N³) (9 ms / 31 ms at N = 128),
  LCoG Wigner evaluation O(K) in the number of cross terms (12 s at 1.6e4
  on a 121² grid), ensemble nodes O(n_nodes), Fock oracle O(N⁶) (36 ms at
  N = 16 per mode; the steepest kernel, hence validation-only).
- `tests/test_performance.py` (2 tests).

## [1.37.0] — 2026-09-02

Preprint provenance (response to referee point 4.10).

### Added
- `ultrafastq.provenance`: machine-readable registry of every arXiv
  identifier used in the source (19) with authors, title, status
  (preprint/published), journal reference where published, the date of the
  last status check and the using modules; `stamp()` returns
  `provisional`/`provenance` fields for outputs whose criteria rest on
  preprints; `provenance_report()` (rows/text/LaTeX);
  `arxiv_ids_in_source()`. Tests assert that no identifier is used without
  a registry entry (`tests/test_provenance.py`, 6 tests).
- `gaussian_breakdown_report` and `response_linearity` stamp their outputs
  `provisional=True` (criterion from arXiv:2606.22714, Rivera-Dean,
  Even-Tzur, Ciappina, Granados, Cohen & Stammer 2026, unrefereed).
- `ValidationResult.provenance` (from the record's reference), suite
  summary `n_preprint_derived` / `preprint_records`, and "(P)" markers in
  the dashboard for preprint-derived records (6 of 50 checks, from
  `theidel2026` and `stammer2026_streaking`).

### Changed
- `rasputnyi2026` promoted to peer-reviewed: Rasputnyi, Karuseichyk,
  Leuchs, Tani, Seletskiy & Chekhova, "Kerr-induced non-Gaussianity of a
  bright ultrafast quantum state", Optica 13, 1232 (2026); the `kerr_bsv`
  and `nongaussian.bsv_mixture` provenance strings updated accordingly.
- Bibliography: the `responselinearity` entry now has its authors and
  title; `theidel2026` carries the full author list (v3).

## [1.36.0] — 2026-09-02

Quantum driver → quantum harmonic state (response to referee point 4.9).

### Added
- `experiment.harmonic_quantum_state(driver, medium, E0, omega, orders, ...)`:
  the harmonic state under a quantum driver as the classical mixture of
  the Gaussian harmonic states of the driver ensemble (complex-amplitude,
  stochastic-waveform or intensity samples; `component="joint"` weak-emission
  joint state, `component="coherent"` displacement picture). Exact for
  P-representable drivers within the displacement picture; bright-limit
  sampling for squeezed vacuum. Anchors: coherent driver collapses to the
  classical state; coherent components give g² = Σw n_k²/(Σw n_k)² exactly;
  thermal/BSV drivers: every component squeezed (0.43) but the mixture not
  (0.59); BSV odd-harmonic displacements average out (sign-random).
- `gaussian_multimode.GaussianMixture` (mixture mean/covariance, per-mode
  photon statistics with the variance split into component and spread
  parts, cross moments, squeezing report, covariance-based entanglement
  witness) and `gaussian_mode_moments`.
- `mode="linear_response"` (flagged approximation): linearized input–output
  transfer of a bright Gaussian driver's fluctuations to each harmonic mode,
  gains ℓ_a = p_q|α_q|/√n̄, ℓ_p = q|α_q|/√n̄, reduced covariance
  ½𝟙 + L(Σ_d − ½𝟙)Lᵀ with per-mode uncertainty checks. Amplitude-squeezed
  driver (r = 1, n̄ = 1e4) → amplitude-squeezed, sub-Poissonian H3
  (V_min = 0.456, Q = −0.09 at ℓ = 0.32); phase-squeezed → phase-squeezed
  H3; coherent → coherent. The joint multimode covariance of this mode is
  not a unitary map and is not claimed (`joint_physical`).
- `GasJet.response` returns the dipole time series and field.
- S8.

### Scope statement
- Not included: driver–harmonic correlations (the joint state), a unitary
  multimode transfer, back-action and propagation.

## [1.35.0] — 2026-09-02

LCoG numerical scope in the bright regime (response to referee point 4.8).

### Changed
- `nongaussian.SumOfGaussians` stores every component mean and polynomial
  prefactor RELATIVE to a real `origin` (the centroid). `wigner` evaluates
  at z − origin; `displace` adds to the origin exactly; `loss` scales it by
  √η; `apply_symplectic` maps it. New: `wigner_relative`, `recentered`,
  `absolute_frame`, `prune` (peak-envelope criterion; cat cross terms are
  never pruned), `numerical_report` (exponent scale, phase-rounding error
  estimate ε|origin||Im μ|√2, weight dynamic range, norm deviation,
  `usable`), and closed-form `moments()` (Isserlis moments of each
  polynomial×Gaussian); `mean_photon_number` is now exact (no grid).
- Cross-term weights: the factor exp(μ·μ − 2α_iα_j*) — identically 1 but
  evaluated as a difference of |α|²-sized numbers (5e-4 error at
  |α| = 1e6) — is removed; the overlap ⟨α_j|α_i⟩ is formed from the
  separation and a centroid-relative phase (`_stable_overlap`). The cat
  constructor forms ζ = ⟨α|α+δα⟩ the same way.
- `photon_number_distribution` (Laguerre–Wigner overlaps) raises for
  |origin| > 30 and points to the closed-form moments.

### Added
- `nongaussian.css_photon_moments` (⟨n⟩, Var n, Mandel Q of a coherent-
  state superposition from centroid-relative operators, exact at any |α|)
  and `photon_number_moments` (from the LCoG moments).
- Demonstration and tests at |α| = 1e3, 1e6, 1e9 (`tests/test_lcog_bright.py`, 15 tests): Wigner function, negativity
  volume, loss transfer and kitten agree with the α = 0 reference in the displaced frame to 3e-13 / 3e-10 / 3e-7 (the
  predicted law ε|α||δα|√2); ⟨n⟩ to 1e-12; Q → 0.6058 in the bright limit. Usable range |α| ≲ 1e10 for |δα| = O(1)
  (relative error 1e-6). S7.

## [1.34.0] — 2026-09-02

Size-controlled certification tests (response to referee point 4.7).

### Added
- `expdata.certify_squeezing_calibrated(trace, method=...)` with methods
  `z` (legacy delta-method), `z_bootstrap` (default: the same statistic
  referred to its parametric-bootstrap null distribution), and an
  exact-likelihood LR statistic (`(n−1)s²/V ~ χ²_{n−1}` per delay) with
  `lr_asymptotic` (½χ²₀+½χ²₁), `lr_bartlett` (Λ/c, c = E_H0[Λ]/½ by
  bootstrap) and `lr_bootstrap` references; `lr_statistic`;
  `size_calibration_curve` and `power_curve` (Monte-Carlo size vs nominal
  and power).
- The bootstrap samples under the LEAST-FAVOURABLE null (coherent, no
  modulation): within the null family (V_min ≥ vacuum, any non-negative
  classical modulation) the coherent member has the largest false-positive
  rate because the Rayleigh bias of the debiased 2ω amplitude is maximal
  there; a bootstrap under the fitted null stays anticonservative (0.078).
- Empirical size at nominal 0.05: delta-method z 0.097/0.073 at
  n = 100/300; asymptotic LR 0.21/0.22 (fails: the modulation phase is
  unidentified under H0, a Davies-type problem); bootstrap-referred z
  0.063 ± 0.014 / 0.053 ± 0.013; bootstrap-referred LR 0.038 ± 0.021.
  Under a modulated classical null the calibrated test is conservative
  (0.027). Power unchanged for r ≥ 0.04 at n = 100.
- 7 tests (`tests/test_inference_calibration.py`); the library's null-rate
  test now pins the calibrated test to 0.05 + 2.5σ instead of tolerating
  0.12.

### Changed
- `certify_squeezing_with_confidence` returns `method` and a
  `calibration_note`; `required_electrons` is labelled a design estimate.

## [1.33.0] — 2026-09-02

Quantum streaking: identifiability, classical confounders, finite
wavepacket / few-cycle dressing (response to referee point 4.6).

### Added
- `quantum_streaking.streaking_trace(..., wavepacket={"tau_e", "chirp"},
  mode_frequencies=, couplings=)`: release-time averaging over a Gaussian
  photoelectron wavepacket by Gauss–Hermite quadrature (quantum variance and
  classical blur reported separately), linear chirp, and distinct carrier
  frequencies for few-cycle multimode dressing. Anchors: quantum minimum
  `V_X + (V_P − V_X)(1 − B⁴)/2` and blur `2|α|²(1 − B²)²/2` with
  `B = exp(−ω²τ_e²/2)` to 1e-6; coherent + wavepacket equals the
  closed-form classical mixture with τ_e to 1e-16.
- `quantum_streaking.classical_noise_trace`: closed-form moments of a
  classical mixture of coherent states with amplitude, phase (CEP),
  delay-jitter noise and release-time spread; the field-variance minimum is
  ≥ ½ for every classical mixture (tested on a grid of noise parameters).
- `quantum_streaking.certification_limits`: longest certifiable wavepacket
  with/without calibration, and the optimal squeezing
  `r_opt = ¼ ln[(1+B⁴)/(1−B⁴)]`, `V_min,eff = ½√(1−B⁸)`. At 800 nm: 334,
  264, 157 as rms for r = 0.3, 0.5, 1.0 (calibrated); 91–97 as without
  calibration at |α|² = 100.
- `expdata.calibration_reference`: shot-noise reference from a coherent
  calibration run with the vacuum level identified from the run's own
  first-moment amplitude and 2ω blur term (`B² = 1 − 2a₂/A₁²`,
  `κ²/2 = c₀ − a₂/B²`) and a delta-method SE.
- `expdata.certify_against_calibration`: test on the excess of the squeezed
  run over the calibration; κ, σ₀² and the blur cancel; the calibration's
  uncertainty is propagated; reports `v_min_over_vacuum` ± SE.
- `expdata.classical_alternative_test`: likelihood-ratio test against the
  best classical mixture (non-negative excess minimum), parametric
  bootstrap resampling both runs.
- `expdata.false_certification_rate`: Monte-Carlo rate under any classical
  null including the calibration's sampling noise (0.025 ± 0.008 at nominal
  0.05 for 8 % amplitude noise, 100-as wavepacket, 300 electrons/delay).
- 18 tests (`tests/test_streaking_confounders.py`).

### Changed
- `g2_blind_spot_demo` and the module docstring describe the two-balanced-
  mode BSV example as a constructed case (g² = 1 + 2/M + 1/n̄ ≈ 2 is the
  expected M = 2 value), not a general failure of intensity correlations.

## [1.32.0] — 2026-09-02

Structural scope of the entangled-comb engines and quantified multipartite
structure (response to referee point 4.5).

### Added
- `resonant_hhg_entangler.microscopic_coupling_estimate` /
  `dipole_coupling_au` / `illustrative_gas_jet_couplings`: the dimensional
  bridge from dipole, emitter number, mode volume, harmonic frequency,
  interaction time and intermediate detuning to the structural couplings
  (`kappa_c = sqrt(N) g T |<sigma>|`, `kappa_p^2 = N g^2 T / Delta_eff`,
  `g = d sqrt(2 pi omega / V)` in a.u.), returning its assumptions and the
  missing steps (dressed-state master equation, dipole envelope, phase
  matching, saturation). Worked gas-jet example: kappa_p = 0.31,
  kappa_c = 0.55 — the order of the engine defaults.
- `STRUCTURAL_SCOPE` and `model_scope` / `magnitude_provenance` keys in the
  outputs of `entangled_harmonic_state`, `mollow_pair_state` and
  `qshhg_sidebands.sideband_modes`: the engines compute the symplectic form
  and take the coupling magnitudes as inputs.
- `gaussian_multimode.multipartite_structure`, `squeezed_supermodes`,
  `single_squeezer_bipartition_negativity`: number of squeezed supermodes
  (Bloch–Messiah rank; Williamson route for mixed states), log-negativity
  of every bipartition (N <= 12), genuine-multipartite flag for pure states,
  and the one-squeezer closed form `E_N(A|B) = E_N^BS(r, w_A)` for
  single-supermode states. Rank-one resonant comb: one squeezed supermode,
  all 15 cuts entangled, all following the one-squeezer form to 3e-15;
  Mollow comb: two; three PTC pairs: six squeezers with separable cuts.
- `yi2025/single_squeezed_supermode` validation check (analytic); the
  suite has 50 checks (16 analytic).
- 11 tests (`tests/test_structural_scope.py`).

## [1.31.0] — 2026-09-02

Cross-module identities classified by code relationship (response to
referee point 4.4): identities that hold because one module calls the other
are separated from identities between independent implementations.

### Added
- `benchmarks.identities`: a registry of the twelve cross-module identities
  with a *statically detected* relation (`static_relation`, AST call-graph
  analysis): `independent` (no call path between the two sides; shared
  state representation allowed), `shared_helper` (both sides call the same
  helper for the compared quantity) or `delegation` (one side calls the
  other). `verify_classification` asserts declared == detected;
  `run_identity_checks` evaluates every identity with its agreement;
  `identities_table` renders text/LaTeX. Counts: 8 independent, 1 shared
  helper, 3 delegations.
- Two former delegations received independent second routes:
  `ptc_pair_state_from_monodromy` builds the PTC (k, −k) pair state by
  propagating the vacuum with the exact Mathieu monodromy and the
  standing-wave → travelling-pair map (no Bogoliubov squeezer); its
  log-negativity agrees with the Floquet–Bogoliubov construction to
  2.5×10⁻⁵ at δ = 0.02 with an O(δ) micromotion offset that vanishes with
  the modulation depth. `heralded_stats_fock_oracle` computes interorder
  heralding at the operator level in a truncated Fock space (QuTiP: two-mode
  squeezer, beam-splitter loss with vacuum ancillas, projector herald) and
  agrees with the binomial-thinning formula to 10⁻¹⁶ (truncation mass
  10⁻¹⁶), including inefficient heralds.
- 13 tests (`tests/test_identity_registry.py`): declared == detected,
  delegations have call paths, independents do not, documented counts, all
  identities agree, purity and O(δ) offset of the monodromy route,
  lossy-herald agreement of the oracle route.

## [1.30.0] — 2026-09-02

Classification of the validation suite (response to referee point 4.3):
"N/N checks pass" no longer reads as N quantitative reproductions of
experiments.

### Added
- `benchmarks.KINDS` and a `kind` on every `ValidationResult`: `analytic`
  (closed forms of the paper), `reference` (tabulated data; the library's
  constants were transcribed from the same tables, so residuals are zero by
  construction), `reproduction` (published simulation inputs round-tripped),
  `quantitative` (prediction with the paper's parameters vs a measurement;
  currently empty), `inference` (a measured value used to infer a parameter
  the record lacks), `calibrated` (preset fitted to the measured numbers) and
  `signature` (qualitative feature with freely chosen parameters).
  `run_validation_suite` reports counts per kind and the number of checks
  with a recorded measured value; `ValidationResult.residual` and `.pull`.
- `benchmarks.validation_dashboard` (rows / text / markdown / LaTeX) with
  computed, measured, residual, pull, parameter provenance and pass columns.
- `benchmarks.su11_parameter_inference`: the SU(1,1) checks now infer the
  first-stage squeezing and internal transmission consistent with the
  measured 2.3 dB (Manceau 2017; k = 2, 80 % detection loss) and ~3 dB
  (Frascella 2021), instead of passing an inequality at an arbitrary gain.
  The old check's 5.15 dB at r1 = 1 is a +2.85 dB discrepancy explained by
  the unrecorded gain and internal loss: the lossless chain gives 2.3 dB at
  r1* = 0.68 (0.54 photons), or at r1 = 1 with internal transmission 0.87.
- `benchmarks.residuals_against_digitized` (RMS, relative RMS, chi-square)
  for user-attached digitized curves; no digitized curves ship.
- `BenchmarkDataset.missing_for_quantitative`: for nine records, the
  experimental parameters a quantitative check would need.
- 9 tests (`tests/test_validation_kinds.py`): documented counts per kind
  (15 analytic, 5 reference, 1 reproduction, 3 inference, 2 calibrated,
  23 signature = 49), residual/pull semantics, inference family, dashboard
  formats, digitized-residual machinery on a synthetic curve written by the
  test.

### Changed
- Relabelled: `theidel2024` checks are signatures on a synthetic dipole with
  a chosen coupling; `kern2026` checks verify the reproducibility of a
  preset fitted to the measured mean and std; `rasputnyi2024/bsv_driver_g2`
  is an analytic property of single-mode squeezed vacuum, not of the HHG
  model; `heimerl2024/extreme_event_probability` has a threshold set by the
  library. The suite now has 49 checks (the Manceau validator reports two
  inferences).

## [1.29.0] — 2026-09-02

Cutoff definitions and numerical convergence (response to referee point 4.2).

### Added
- `semiclassical.plateau_knee` and `semiclassical.harmonic_peak_envelope`:
  plateau end from a two-segment fit of the odd-harmonic peak envelope.
  Anchor: within 12 % of `I_p + 3.17 U_p` at 1.0, 1.5 and 2.5×10¹⁴ W/cm²
  (23.2/28.9/39.1 vs 21.0/27.1/39.3) and Δknee/ΔU_p = 3.17/ω within 20 %.
  `spectrum_cutoff(..., method="knee")` exposes it; the legacy −25 dB
  criterion (`method="drop"`, default) is documented as the end of the
  fall-off region, ~7 orders beyond the knee for the coherent-driver SFA.
- `run_experiment` returns `cutoff_knee` / `classical_cutoff_knee` alongside
  the −25 dB values; `experiment.ensemble_convergence` reports plateau yield
  and both cutoffs versus node count and time grid with successive changes.
- `qhhg.saturation_field` and a saturation cap in
  `qhhg.cutoff_extension_estimate` (default `saturation=True`): the tail
  quantile intensity is capped at the intensity where ADK ionization reaches
  90 % before the end of the pulse; the uncapped value is returned as an
  undepleted upper bound. At the standard test point: capped H49
  (I_sat = 2.2⟨I⟩), uncapped H108.
- 10 tests (`tests/test_cutoff_convergence.py`): knee anchors, grid
  convergence, node convergence with and without depletion, saturation cap.

### Fixed
- Spectra from `sfa_dipole_response`, the solid-state media, the SBE and the
  Hubbard solver are now dt-normalized (`rfft · dt`), so absolute spectral
  intensities converge to a grid-independent limit; previously the plateau
  yield scaled ≈ (points per cycle)² and could not be converged. The plateau
  yield of the depleted single-atom spectrum now changes by 10 % from 220 to
  400 points per cycle and by 1.4 % from 400 to 500; the knee is
  grid-invariant from 180 points per cycle.

### Physics consequence
- With depletion the BSV ensemble converges in node count (plateau yield
  within ±10 % from 12 to 96 nodes; knee stable from 24 nodes) whereas the
  undepleted ensemble's yield grows by ~50 % over the same range because the
  intensity tail dominates. Cutoff extension at the standard test point, 24
  nodes: knee H29 → H38 (coherent → BSV, depleted) with the −25 dB point
  H35 → H62; the undepleted values H69 / H78 are artefacts.

## [1.28.0] — 2026-09-02

The intensity ensemble `S_q = ∫ dI P(I) S_cl(I)` was presented without its conditions of validity and, for gas
targets, without ground-state depletion; both are fixed and tested.

### Added
- `semiclassical.adk_rate_absolute`, `semiclassical.ground_state_survival`,
  `semiclassical.sfa_dipole_response`: absolute ADK rate, survival amplitude
  `a(t) = exp(−½∫Γ)`, and a depletion-capable SFA response returning the
  complex spectral amplitude. Anchor: constant field ⇒ population `exp(−Γt)`
  exactly; hydrogen rate reduces to `4/E · exp(−2/3E)`.
- `GasJet(depletion=True)` (new default) and `Medium.response` /
  `Medium.max_field_amplitude` hooks; `damage_threshold_wcm2` on
  `BlochSolid`, `SemiconductorMedium`, `MottInsulator`.
- `drivers.ensemble_sampling`: envelope-weighted orthonormal temporal modes
  (zeroth mode = pulse envelope), mode-coefficient samplers (degenerate BSV:
  real Gaussian, `k = M/2`; twin beam / thermal: complex Gaussian; coherent:
  fixed; squeezed-coherent: amplitude/phase Gaussian), complex-amplitude and
  stochastic-waveform samplers, `effective_mode_number`.
  `Driver.sample_amplitudes`, `Driver.sample_waveforms`,
  `Driver.field_fn_complex`; `BSVDriver(statistics=...)`.
- `run_experiment(mode="intensity" | "amplitude" | "trajectory" | "auto")`,
  with `damage_policy`, per-node ionization fractions, damage fraction,
  relative pulse energies and the coherent mean-field spectrum `|⟨D⟩|²`
  alongside the incoherent `⟨|D|²⟩`; `experiment.ensemble_survival`.
- `PumpProbeDriver.field_fn_complex`: only the quantum pump follows the
  sampled amplitude and phase; the classical probe stays fixed.
- 22 regression tests (`tests/test_ensemble_scope.py`): depletion anchors,
  mode identities (trajectory M=1 ≡ intensity; amplitude ≡ intensity for
  single-color), coherent-vs-incoherent averaging, phase-sensitive
  two-color waveforms, gamma-law energy statistics, damage clipping.

### Changed
- The coherent-driver ensemble test is relabelled a *consistency check by
  construction* (it holds because the delta-like distribution collapses onto
  the mean), not an analytic anchor of the ensemble physics.
- `run_experiment` default mode is `"auto"`: `"amplitude"` for drivers with
  custom (phase-sensitive) waveforms, `"intensity"` otherwise. For single-color
  drivers and media results are unchanged apart from depletion in `GasJet`.
- Packaging metadata corrected: NumPy ≥ 2.0 (the code uses
  `numpy.trapezoid`), Python ≥ 3.10; README test count (558) and record count
  (16) corrected.

### Fixed
- `theory.hubbard_hhg`: the half-filling ground-state search used ARPACK's
  random start vector and failed to converge intermittently for the
  degenerate `U = 0` ground state; it now uses a deterministic start vector,
  a larger iteration budget, and a dense fallback for small dimensions.

### Physics consequence
- At the standard test point (800 nm, 1.5×10¹⁴ W/cm², hydrogen) the BSV
  cutoff extension in the intensity ensemble drops from H35→H81 (undepleted,
  an artefact of tail nodes that fully ionize the target) to H35→H66 with
  depletion; 17 % of the single-mode BSV distribution lies in the saturated
  regime (ionization fraction > 0.9) and the ensemble-averaged ionization
  fraction is 0.22 against 0.08 for the coherent driver.

## [1.27.0] and earlier
- Bug narratives for earlier versions (raw-variance weighting and Rayleigh
  bias in `expdata`; symplectic sign in the pair-correlation generator;
  orientation of the `RρR` tomography iteration) are recorded in the module
  docstrings and in GUIDE.md.
