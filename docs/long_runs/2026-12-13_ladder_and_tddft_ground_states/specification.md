# The ladder and ground-state runs

Issued on 2026-12-01 and returned on 2026-12-13 (ultrafastq 3.2.0 on Princeton Della; 20 tasks, 525 core-hours). Two
comparisons of the convergence-partner runs (`docs/long_runs/2026-11-29_convergence_partners/specification.md`) rested
on a run that was not sound: the CAS(2,9) run of the TD-CASSCF ladder, whose step was unstable, and SALMON's kicks of
neon and argon, which failed the acceptance of a run. The two families below repeat them. Their settings were fixed
and each criterion was stated before the runs; nothing was tuned to an expected value, and a family whose criterion is
not met is reported as it came out. `extract.py` reduces the returned outputs to `data/extract.json`, `local.py`
solves the two pseudo-atoms on a radial grid (`data/pseudo_atom.json`), `analysis.py` applies the criteria
(`data/derived.json`), and `ultrafastq.benchmarks.long_runs.ladder_and_tddft_ground_states` computes the comparisons of
the suite from them: a comparison that meets its criterion is a check, one that does not is a limit of validity
(`ultrafastq.benchmarks.limits`, `docs/capabilities.md`).

| Family | Area | What runs | Criterion | Size |
|---|---|---|---|---|
| F2-11 | many electrons | TD-CASSCF of helium in the pulse of the channel comparison (400 nm, 2e14 W/cm^2, a cos^2 vector potential of 16.5 cycles, then 400 a.u. without field; l_max 12, 80 bohr, the absorber 1e-3 (r - 55)^2 beyond 55 bohr; the dipole every 0.5 a.u.) with the step that keeps the eigenmodes it resolves (`TDCASSCF(theta_max=3)`) and the norm balance: CAS(2,5) with the magnetic numbers (0, 0, 0, 1, -1) and CAS(2,9) with (0, 0, 0, 0, 0, 1, -1, 1, -1), each at dt = 0.05 and 0.025 a.u., from checkpoints | every run accepted: it completes (`propagate(max_defect=1e-3)` stops a run whose step leaves the orbitals' orthonormality by more than 1e-3; a run that is stopped is repeated at half its step) and its norm stays at most 1 + 1e-12; the dipole of each active space within 1e-3 (the largest difference over the largest value) between its two steps; CAS(2,5) against CAS(2,9) within 1 dB rms at H3-H13 (\|A(q w)\|^2 of the dipole, Hann window) at the finer step of each | 4 checkpointed runs on one core, about 550 core-h estimated |
| F5-2 | independent codes | Neon and argon with Octopus 15.1 and SALMON 2.2.2 from the library's runners (`ultrafastq.benchmarks.independent.runners`): the local-density approximation of Perdew and Zunger, the PseudoDojo pseudopotentials (Octopus's set `pseudodojo_lda`; for SALMON the files `Ne.psp8` and `Ar.psp8` of the same table), a sphere (Octopus) or box (SALMON) of radius 20 bohr. (a) The ground states at grid spacings of 0.3, 0.25, 0.2 and 0.15 bohr. (b) The kicks (0.005 a.u., 1,000 a.u. of propagation): SALMON at 0.3, 0.25 and 0.2 bohr at the step the runner writes for it and at 0.3 bohr also at half of it, Octopus at 0.3 and 0.25 bohr | (a) every ground state accepted (the outer p shell degenerate within 1e-4 hartree). Rule after (a): the kicks of two codes are compared only when their outer p levels lie within 5e-3 hartree (`compare_kicks`); if for an atom the levels differ by more than that at both 0.2 and 0.15 bohr, its kicks are not run and the comparison is a limit of validity of the kind *agreement*, stated with the difference. (b) every run accepted (the energy after the kick within 1 % of what the kick gave), each code's cross-section at 27-82 eV within 2 % relative rms between its two finest runs, Octopus against SALMON within 10 % | 16 ground states on 8 processes, about 130 core-h estimated; 12 kicks, about 3,700 core-h estimated |

The library's request for F2-11 (`docs/long_runs/requested/specification.md` of ultrafastq 3.2.0) named dt = 0.025 and
0.0125 a.u. for CAS(2,9). The runs took 0.05 and 0.025 a.u., which halves the cost (0.0125 a.u. alone would take about
600 hours on one core): the step the solver estimates for CAS(2,9) on this grid is 0.082 a.u., and the acceptance and
the criterion between the two steps decide whether 0.05 a.u. is too long.

## What came back

**F2-11.** The four runs completed and are accepted: the largest orthonormality defect of a step is 4.8e-4 (CAS(2,9)
at 0.05 a.u.; 1.8e-5 at 0.025 a.u., 3.5e-7 and 6.5e-9 for CAS(2,5)), no run was stopped, and no norm exceeds 1. Both
active spaces are converged in the step (the dipoles differ by 9.9e-6 and 2.7e-4). CAS(2,5) and CAS(2,9) differ by
2.01 dB rms at H3-H13 (1 dB stated): by -0.27, -1.30, -0.11, +4.69, -0.52 and -0.37 dB at H3 to H13, and by 0.66 dB
rms without H9, the weakest of the six lines. The ladder is not converged to 1 dB at CAS(2,9): the comparison is a
limit of validity of the kind *a value without a convergence certificate*. The runs took 29, 57, 135 and 275 hours on
one core.

**F5-2.** Octopus's eight ground states are accepted, and at 0.2 and 0.15 bohr their outer s and p levels lie within
2.4e-4 hartree of the all-electron levels the pseudopotentials were fitted to. SALMON's outer p levels lie 1.0e-2
(neon) and 4.3e-2 hartree (argon) above Octopus's at every spacing, so by the rule stated before the runs no kick was
run and the comparison of the two codes is a limit of validity of the kind *agreement*. Three further observations
about SALMON 2.2.2:

* Its two runs at 0.15 bohr gave no result. The first attempt for neon ran out of memory at 4 GB per process (eight
  processes); with 16 GB both atoms' runs stopped in the restart writer (`MPI_Type_create_subarray`, an invalid
  argument) after writing their eigenvalues: for an isolated box with an odd number of grid points per edge (267 here;
  134, 160 and 200 at the other spacings) the writer computes a start of -1. Their self-consistency had not converged
  after the 300 iterations it was given (the same for argon at 0.2 bohr).
* Argon's outer p shell is split into one level and two, by 6.1e-3, 4.3e-3 and 2.8e-3 hartree at 0.3, 0.25 and 0.2
  bohr (as the square of the spacing), so none of its ground states is accepted. Neon's is degenerate.
* The levels move by less than 1e-3 hartree with the spacing: the difference from Octopus is not a discretization
  error.

## Why the two codes differ (found after the runs)

SALMON 2.2.2 evaluates the local pseudopotential of an isolated system by interpolating a radial table
(`calc_Vpsl_isolated` in `src/atom/pp/prep_pp.f90`). Beyond the last row of the file it continues the table as
-Z_ion/r, but only in the columns of the angular channels (`src/atom/pp/input_pp.f90`, "outside mr"); the local
potential of a psp8 file is kept in another column (its log: "Lref is replaced to 18"), which stays zero. For the
PseudoDojo files, whose tables end at 3.99 bohr, the atom therefore has no Coulomb attraction beyond 3.99 bohr.

`local.py` tests this reading with the same two files and the same functional on a radial grid. With the local
potential continued as -Z_ion/r its levels are Octopus's; with the potential zero beyond 3.99 bohr they are SALMON's
(hartree; Octopus at 0.15 bohr, SALMON at the finest spacing whose self-consistency converged):

| | radial, Coulomb tail | Octopus | radial, cut at 3.99 bohr | SALMON |
|---|---|---|---|---|
| Ne 2s | -1.327107 | -1.327115 | -1.317060 | -1.317059 (0.2 bohr) |
| Ne 2p | -0.497265 | -0.497307 | -0.487084 | -0.487048 (0.2 bohr) |
| Ar 3s | -0.891653 | -0.891613 | -0.850066 | -0.851683 (0.25 bohr) |
| Ar 3p | -0.381702 | -0.381667 | -0.338115 | -0.339292 (0.25 bohr; the mean of the split shell) |

The cut raises the p level by 10.2 millihartree for neon (6.9e-3 electrons lie beyond 3.99 bohr) and by 43.6
millihartree for argon (6.7e-2 electrons). With the functional the tables were generated with (Perdew and Wang), the
radial solution reproduces their all-electron levels within 8e-7 (neon) and 4e-6 hartree (argon). The two comparisons
of the suite that state this (`tddft_lines/octopus_ground_states_at_the_pseudopotentials_levels` and
`tddft_lines/radial_pseudo_atom_accounts_for_both_codes`) were stated after the runs, with tolerances of 5e-4 and 2e-3
hartree. The split of argon's p shell is not explained by the cut.

The runner was changed accordingly (`ultrafastq.benchmarks.independent.runners`): it gives SALMON a copy of the psp8
file whose table carries the Coulomb tail to the corner of the box (`extend_psp8`), an even number of grid points per
edge (`salmon_box`) and up to 1,000 iterations, and its acceptance of a run reads whether the self-consistency
converged. SALMON's ground states with these inputs, and then the kicks, are a requested run
(`docs/long_runs/requested/specification.md`, F5-3).

## The comparisons these runs repeat

The comparison of the suite on the left was computed from a run that was not sound; it is listed as repeated
(`ultrafastq.benchmarks.limits.REPEATED`) with the comparison of these runs that takes its place.

| Family | Earlier comparison | Comparison of these runs |
|---|---|---|
| F2-11 | `tdcasscf_ladder/ladder_converged_1db`, `tdcasscf_ladder/ladder_converged_1db_with_cas_2_9` | `tdcasscf_ladder/cas_2_5_against_cas_2_9_within_1db` |
| F5-2 | `tddft_adapters/tddft_against_octopus_or_salmon`, `tddft_lines/octopus_and_salmon_within_10pct` | `tddft_lines/octopus_and_salmon_p_levels_within_5_millihartree` |
