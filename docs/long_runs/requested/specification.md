# Requested long runs

No check of the validation suite waits for a run: the two comparisons that failed in ultrafastq 3.2.0 were repeated by
the ladder and ground-state runs (`docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/specification.md`). The
runs below would each decide a limit of validity of the suite (`docs/capabilities.md`). They are specified for
ultrafastq 3.3.0 or later; their settings are fixed here and each criterion is stated before the runs, nothing is
tuned to an expected value, and a family whose criterion is not met is reported as it comes out.

## Runs that follow the ladder and ground-state runs

| Family | Area | What runs | Criterion | Size |
|---|---|---|---|---|
| F2-17 | many electrons | TD-CASSCF of helium in the pulse of the channel comparison with the settings of F2-11 and the active space CAS(2,14), the magnetic numbers (0, 0, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 2, -2), at dt = 0.025 and 0.0125 a.u., from checkpoints | both runs accepted by `TDCASSCF.propagate`; the dipole within 1e-3 between the two steps; CAS(2,9) against CAS(2,14) within 1 dB rms at H3-H13 | 2 checkpointed runs on one core, of the order of 2,000 core-h (CAS(2,9) at 0.025 a.u. took 275 h) |
| F5-3 | independent codes | Neon and argon with SALMON from the runner's present inputs (the psp8 table continued with the Coulomb tail, an even number of grid points, up to 1,000 iterations): the ground states at grid spacings of 0.3, 0.25, 0.2 and 0.15 bohr; then, for an atom whose outer p level lies within 5e-3 hartree of Octopus's at 0.2 and 0.15 bohr, the kicks of F5-2 (SALMON at 0.3, 0.25 and 0.2 bohr and at 0.3 bohr also at half its step; Octopus at 0.3 and 0.25 bohr) | every ground state accepted (`ultrafastq.benchmarks.independent.runners.acceptance`: the self-consistency converged, the outer p shell degenerate within 1e-4 hartree) and SALMON's outer s and p levels within 5e-4 hartree of the radial pseudo-atom's with the Coulomb tail at 0.2 and 0.15 bohr; the kicks accepted (the energy after the kick within 1 % of what the kick gave), each code's cross-section at 27-82 eV within 2 % relative rms between its two finest runs, Octopus against SALMON within 10 % (`compare_kicks`) | 8 ground states on 8 processes (16 GB per process at 0.15 bohr), about 30 core-h; 12 kicks, about 3,700 core-h |

**F2-17.** CAS(2,5) and CAS(2,9), each converged in the time step, differ by 2.0 dB rms at H3-H13: by 4.7 dB at H9,
the weakest of the six lines, and by 0.66 dB over the other five. Their ground states lie 6.1 and 3.7 millihartree
above the exact energy. One more rung says whether the harmonic spectrum of the ladder has converged at CAS(2,9).

**F5-3.** SALMON 2.2.2 takes the local potential of a psp8 pseudopotential as zero beyond the file's table (3.99 bohr
in the PseudoDojo files) when the system is isolated, which places neon's and argon's outer levels 1.0e-2 and 4.3e-2
hartree above the pseudopotentials' own; a radial solution of the pseudo-atoms reproduces both codes' levels
(`docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/local.py`). The table the runner now writes for SALMON
restores the Coulomb tail by SALMON's own interpolation of the table; no SALMON run with it has been made, and the
ground states of this family are that test. They also show whether argon's p shell, split by 2.8e-3 to 6.1e-3 hartree
in the returned runs, is degenerate with the Coulomb tail.

## Runs that would extend the results

Further limits of validity of the kind *a value without a convergence certificate* would each be decided by one more
partner, at settings beyond those of the convergence-partner runs
(`docs/long_runs/2026-11-29_convergence_partners/specification.md`):

| Family | What runs | What it decides |
|---|---|---|
| F1-7 | Hydrogen's photoelectron spectrum at 1.4 and 2.8 I_sat with l_max 300, 450 and 600 at the recording surface of 90 a.u., and surfaces of 120 and 150 a.u., on a momentum grid to 40 Up | whether the excess at 8 Up at the 90 a.u. surface is the partial-wave cutoff (k R reaches 600 there), and the end's convergence in the surface |
| F2-12 | SiH4's degenerate modes at bond dimension 96 | the coherence moves by 0.024 between 48 and 64 (0.02 stated) |
| F2-13 | Krypton's ionic coherence at l_max 22 | 0.015 between 14 and 18 (0.01 stated) |
| F2-14 | Argon's Bell test at l_max 16 | the ionized fraction moves by 13 % between 12 and 14 (the CHSH value is converged) |
| F2-15 | Xenon's TDCIS at an energy cutoff of 35 hartree | its length-form bins over 30-150 eV move by 1.4 dB between 25 and 30 hartree (1 dB stated) |
| F2-16 | SiH4's EOM-CCSD excitation energies with doubly augmented basis sets (d-aug-cc-pVDZ and d-aug-cc-pVTZ) | the Rydberg state C falls by 0.2-0.3 eV from basis to basis in the singly augmented sequence |
| F4-2 | The exact single-mode model in a box of 960 a.u. | its amplitudes move by up to 10 % between 240 and 480 a.u. |
| F6-2 | Level 2 of the reproduction with the release on one node | which of the rules that differed with 3.1.3 depend on the machine |
