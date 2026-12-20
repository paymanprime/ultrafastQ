# ultrafastQ Phase C on the cluster: results

- Library: 2.25.0 (`ultrafastq.__version__` as printed by the environment check, job 16158904: ENVIRONMENT OK).
- NumPy, numba, SciPy, PySCF, Python: NumPy 2.5.4, numba 0.68.0, SciPy 1.18.1, PySCF 2.14.0, Python 3.12 (module anaconda3/2024.10).
- Directory, virtual environment: `/scratch/user/ufq_pC` (`venvPC`, `pip install -e "./ultrafastq[perf,chemistry,io]"`). The bundle came in 4 parts (sha256 392d841a… matches); `ultrafastq_v2_174.tar.xz` sha256 OK.
- Independent codes:
  - **tRecX**: the developer host gitlab.physik.uni-muenchen.de is unreachable from Della (TCP timeout), so I used the public mirror github.com/tRecX-project/tRecX at commit fd6da402331a9fbe4e705c5c87068f2c987622d1 (2025-06-30; `git archive` sha256 8941bee2…62d0). Built with gcc 11.5.0 + openmpi/gcc/4.1.8, fftw 3.3.10, system arpack/lapack/boost 1.75, cmake 3.30.8 (`-DCMAKE_FFTW_INCDIR`); binaries `tRecX`, `Harmonics`. haCC inputs (He l20/l25, CO and N2 l20/l16, the library's pulse exactly) are in `external_build/trecx/inputs/`. **Not run**: the COLUMBUS data aren't available (`DATA_REQUEST.md`).
  - **Octopus 15.1** (octopus-code.org, sha256 6c4deb53…bd165): GCC 11.5.0, OpenMPI 4.1.8, MKL 2024.2 (FFTW interface), GSL 2.6, libxc 6.2.2 (sha256 f72ed08a…dacf3). The build needed 3 tries, with configure fixes only (libxc lib64 symlink; MKL's FFTW).
  - **SALMON 2.2.2** (SALMON2 tag v.2.2.2, sha256 1205969e…e828): the same toolchain, `--enable-mpi --disable-scalapack --disable-libxc`. Build flags `-ffree-line-length-none -fallow-argument-mismatch` were needed (gfortran line truncation), with no source change.
  - **Pseudopotentials**: PseudoDojo ONCVPSP-LDA-PDv0.4 Ne/Ar psp8 (zion 8; sha256 Ne 5d2c087d…, Ar bcc3ffc8…).
  - **RMT**: Phase B's build (b8090be) was available read-only, but PC-8 needs a semi-relativistic (Breit–Pauli) inner region from R-matrix I. Its distribution site (connorb.freeshell.org) returns HTTP 401 (a password from the authors), and RMatrixII is LS-only. PC-8 stopped before the inner-region set-up: 0 core-h, `results_phase_c/pc8/STATUS_PC8.md`. The field (`EField.inp`, `fields.json`) was written.
- Submission dates: PC-9 Hessian and calibrations on 2026-10-24 17:48; priority 1 and priority 2 on 2026-10-24 18:51; TDDFT jobs on 2026-10-24 17:59–18:08; PC-4 n9 rerun on 2026-10-27 21:42; PC-9 mode-8 lines on 2026-10-29 22:01. No tRecX or RMT jobs ran (both blocked). Throttle: none.
- Total core-hours (`sacct`, CPUTimeRAW): **415.4 core-h**. By family:

| Family | Jobs | Core-h |
|---|---|---|
| calibrations | 5 | 3.5 |
| operator (env check, PC-9 Hessian, merges) | 6 | 1.4 |
| pc1 | 8 | 35.0 |
| pc2 | 4 | 3.2 |
| pc2 (TDDFT builds/smokes/lines) | 8 | 0.1 |
| pc3 | 9 | 30.6 |
| pc4 | 6 | 317.2 |
| pc5 | 496 | 17.0 |
| pc6 | 9 | 3.7 |
| pc7 | 24 | 1.8 |
| pc9 | 18 | 2.0 |

(Per-job table: `sacct_phase_c_jobs.txt`.)

## Calibration (prompt, Section 2)

| Task | Estimate (h) | Measured (h) | Ratio |
|---|---|---|---|
| pc9_hessian (16158910) | — | 0.007 (26 s) | — |
| pc1 N2 l12 (16158911, 1 h) | 10.40 | no progress output in 1 h; production 2.50 | 0.24 |
| pc3 800 nm 1e14 l40 m1 (16158912, to completion) | 1.61 | 1.43 (production 1.47) | 0.89 |
| pc4 CAS n5 s10 (16158913, 1 h) | 14.98 | no progress output in 1 h; production 32.95 | 2.20 |
| pc5 design16_k0 (16158914) | 0.13 | 0.024 | 0.18 |
| pc9 eom q0 (16158915) | 0.65 | 0.06 (40 roots written) | 0.09 |

The pc1 and pc4 calibrations print nothing within an hour, so I couldn't extrapolate from them. Their estimates (10.4 and 15.0 h) were well under 72 h, so I submitted. PC-4 then ran 2.2× over its estimate, and n9 went past 72 h (see PC-4).

## Checks while running (prompt, Section 6)

| Check | Outcome | Numbers |
|---|---|---|
| PC-1: library norms at most 1; `check_fields_agree` for every tRecX run | PASS (library) / not run (tRecX) | 8 library runs: max norm 1 + 4.0e-14 (He; round-off), N2/CO ≤ 1 + 7e-16; no tRecX run (COLUMBUS data). The read-back check (field sign, below) is an open issue for when tRecX runs |
| PC-2: every TDDFT line "ran"; the kick's dipole read back | **FAIL** | 6/6 lines status "failed": Octopus (4 lines) rejects the runner's `Units = atomic` (fatal, rc 231); SALMON (2 lines) rejects the box (40 bohr is not a multiple of dl 0.3). No dipole. TDDFT side stopped and reported (you decided on 2026-10-26: report only, no fix) |
| PC-3: norm >= 0.999 at 800 nm up to 1.5e14 W/cm^2; finite momentum defects | PASS | 800 nm ≤ 1.5e14: min norm 0.99995; 2e14: 0.99901 (l60), 0.99938 (l80); 1600 nm: 1.0000; all 9 momentum defects finite (−0.117 … 0.019) |
| PC-4: norm at most 1 + 1e-5 | **FAIL** | n1 s10 1.0, n2 s10 1 + 1.94e-5, n5 s10 1 + 7.28e-5, n5 s20 1 + 1.66e-6; n9 s10 not available (TIMEOUT) |
| PC-5: all 384 direct and 112 design nodes complete | PASS | 384 direct (24 × 16), 16 + 32 + 64 design; `missing_direct` 0 |
| PC-7: no task failed; the exact cascade written for every n | PASS | 24/24 tasks; cascades n = 4, 5, 6, 7 in both variants |
| PC-9: every EOM-CCSD run converged (40 roots); no imaginary frequency | PASS (40 roots) | 22 runs, 40 roots each (the worker writes no explicit convergence flag); Hessian RHF/aug-cc-pVDZ E = −291.24318 Ha, frequencies 983.5 ×3, 1030.5 ×2, 2333.2 ×3, 2341.3 ×1 cm⁻¹: none imaginary |

On PC-4: the norm overshoot (n2, n5 at 10 steps) is a property of the step: at 20 steps it is 1.7e-6. A rerun can't fix it without changing the step, which is not allowed. I stopped and reported it on 2026-10-27 and kept the n9 run going for the ladder; it is an open issue.

## The checks of the merge (`summary_phase_c.json`), as stated in `cluster_phase_c.md`

| Family | Check | Value | Outcome |
|---|---|---|---|
| PC-1 | `check_fields_agree`; `check_he_yield_within_10pct`; `check_he_hhg_within_3db`; `cell_C16` | tRecX outputs missing (`trecx_He/N2/CO.json`) | not evaluated; `cell_C16` **pending** |
| PC-2 | `check_codes_agree_within_10pct` (Ne, Ar); `cell_C17` | octopus_status / salmon_status "failed" (Ne, Ar) | not evaluated; `cell_C17` **pending** |
| PC-3 | `check_momentum_balance_1pct`; `check_l_max_converged_1e+14`, `_2e+14`; `check_m_max_converged` | defect at l80: 0.0065 (1e14), −0.0007 (2e14); l60→l80 share 0.0466→0.0459 (1e14), 0.1380→0.1294 (2e14); m 1→2: 0.0466→0.0469 | true; true; true; true; cell **documented** |
| PC-4 | `check_norm_at_most_1_plus_1e-5`; `check_step_converged_1e-3`; `check_ladder_converged_1db` | max overshoot 7.3e-5; dt rel. dev. 5.3e-5; not evaluated (no CAS n9) | **false**; true; not evaluated |
| PC-5 | `check_emulated_within_2sigma_64` | design 64, h15_25: GP 3.932e-4 ± 4.1e-6 vs direct 4.019e-4 (2.1 σ); PCE 3.986e-4 ± 2.1e-5 (within) | **false** (GP, h15_25 only) |
| PC-6 | `check_bond_converged_1e-3` | bond 32 vs 64 at 64 bins: 3.8e-9 | true |
| PC-7 | `check_hermitian_within_4sigma`; the three predictions per variant | see PC-7 | **false**; Hermitian: narrowing false, saturation broadening true, shorter output true; phenomenological: false, false, true |
| PC-8 | the RMT runs returned (or why not) | 0 runs; `status` pending | not run: R-matrix I unavailable (HTTP 401) |
| PC-9 | `check_beat_in_1.31_1.39fs` (both bases); the two predictions | aug-cc-pVDZ 1.3095 fs; aug-cc-pVTZ 1.4583 fs; decoherence 21.3 fs; no revival | false; false; decoherence within 15 fs false; revival 40–55 fs false |

`failed_checks`: `pc4/check_norm_at_most_1_plus_1e-5`, `pc5/check_emulated_within_2sigma_64`, `pc7/check_hermitian_within_4sigma`; `errors`: none.

## Per family

### PC-1 (tRecX's haCC and the library's channels)

The library side ran completely: 8 tasks, 35.0 core-h against an estimate of 143.

| System | l_max | Yield | HF energy (Ha) | Dimension |
|---|---|---|---|---|
| He | 4 / 8 | 1.396e-5 / 2.408e-5 | −2.861680 | 375 / 665 |
| N2 | 12 / 16 / 20 | 5.058e-4 / 4.985e-4 / 4.962e-4 | −108.2883 / −108.2915 / −108.2909 | 3641 / 4745 / 5817 |
| CO | 12 / 16 / 20 | 7.353e-3 / 6.633e-3 / 6.551e-3 | −111.9740 / −111.9836 / −111.9830 | 3641 / 4745 / 5817 |

- Library convergence (between the last two l_max): N2 0.47 % in the yield and 0.004 dB HHG rms; CO 1.26 % / 0.034 dB. He: 42 % / 5.5 dB between l_max 4 and 8, as the task list defines He, so He is not converged in l_max at these lines.
- tRecX: built and its inputs prepared (see the header), **not run**. haCC needs COLUMBUS molecular data from gitlab.physik.uni-muenchen.de, which Della can't reach. The data request is `external_build/trecx/DATA_REQUEST.md`; `run_trecx.sbatch` is ready for when the data arrive.
- Read-back issue found while preparing (no library patch): tRecX writes `Laser` with Field[0] = +dA/dt, the opposite sign to the library's E, and writes the field to `Laser`, not to `expec`. As things stand, `check_fields_agree` would fail by a factor of 2.0 (sign). This is a library `external_outputs` / `run_meta` issue to fix before C16.
- `cell_C16`: **pending**.

### PC-2 (Octopus, SALMON, TDCIS, the 3D SAE)

- Library side complete: TDCIS (length form) and 3D SAE cross-sections for Ne and Ar (4 tasks, 3.2 core-h).
- TDDFT: all 6 lines **failed** at the codes' input stage. These are library runner bugs in `benchmarks.independent.runners`, not patched, as you decided on 2026-10-26:
  1. Octopus ≥ 14 rejects `Units = atomic` as obsolete (fatal at gs; Octopus 15.1 and the 14.1 source `unit_system.F90:161`).
  2. SALMON 2.2.2 stops at the dft stage: the box 2 × 20 bohr is not a multiple of dl = 0.3 bohr (`abs((rsize/dl)-dble(lg%num)) is too large`). SALMON still exits 0, but its output is missing.
  3. The runner sets nelec = Z (Ne 10, Ar 18), while every available NC LDA pseudopotential has zion = 8. Even with a valid grid, SALMON would compute Ne²⁻ / Ar¹⁰⁻.
- TDDFT core-h 0.13 (8 jobs including 2 smoke). `cell_C17`: **pending**.

### PC-3 (the nondipole share)

9 runs (30.6 core-h against an estimate of 41.9).

| λ (nm) | I (W/cm²) | l_max | m_max | Share | Share (extrapolated) | Share (direct) | Momentum defect | Norm | Yield |
|---|---|---|---|---|---|---|---|---|---|
| 800 | 5e13 | 60 | 1 | −0.0419 | −0.0545 | −0.0411 | 0.0006 | 1.0000 | 2.2e-4 |
| 800 | 1e14 | 40 | 1 | 0.0570 | 0.0459 | 0.0188 | −0.0242 | 1.0000 | 6.54e-3 |
| 800 | 1e14 | 60 | 1 | 0.0466 | 0.0329 | 0.0630 | 0.0100 | 1.0000 | 6.54e-3 |
| 800 | 1e14 | 60 | 2 | 0.0469 | 0.0332 | 0.0638 | 0.0104 | 1.0000 | 6.54e-3 |
| 800 | 1e14 | 80 | 1 | 0.0459 | 0.0319 | 0.0565 | 0.0065 | 1.0000 | 6.54e-3 |
| 800 | 1.5e14 | 60 | 1 | 0.1029 | 0.0901 | 0.1158 | 0.0061 | 0.99995 | 3.41e-2 |
| 800 | 2e14 | 60 | 1 | 0.1380 | 0.1313 | −0.0293 | −0.1167 | 0.99901 | 9.32e-2 |
| 800 | 2e14 | 80 | 1 | 0.1294 | 0.1184 | 0.1426 | −0.0007 | 0.99938 | 9.32e-2 |
| 1600 | 5e13 | 100 | 1 | 0.1934 | 0.1523 | 0.2221 | 0.0188 | 1.0000 | 8.1e-5 |

- All four checks pass. SFA shares: 0.221 (800 nm 5e13), 0.224 (1e14), 0.226 (1.5e14), 0.220 (2e14), 0.223 (1600 nm 5e13).
- Cell `nondipole-3d-longitudinal`: **documented**. The 3D shares lie below the SFA's at 800 nm (0.05–0.13 against 0.22) and reach 0.19 at 1600 nm.

### PC-4 (TD-CASSCF)

| Run | max norm | Yield | Energy (Ha) | Hours |
|---|---|---|---|---|
| CAS n1 s10 | 1.0 | 5.14e-5 | −2.861680 | 1.30 |
| CAS n2 s10 | 1 + 1.94e-5 | 1.96e-5 | −2.877997 | 4.23 |
| CAS n5 s10 | 1 + 7.28e-5 | −7.28e-5 | −2.897674 | 32.95 |
| CAS n5 s20 | 1 + 1.66e-6 | 2.31e-5 | −2.897674 | 62.51 |
| CAS n9 s10 | — | — | — | TIMEOUT at 144.1 h (16355359, 6-day cap, no output) |

- `check_norm_at_most_1_plus_1e-5`: **false** (n2 and n5 at 10 steps). At 10 steps the norm overshoots by up to 7.3e-5; at 20 steps by 1.7e-6. CAS n5 s10's yield is negative (−7.3e-5), which equals its norm overshoot: the yield is read as 1 − norm.
- `check_step_converged_1e-3`: **true** (5.3e-5).
- `check_ladder_converged_1db` (CAS(2,5) against CAS(2,9) at H3–H13): **not evaluated**: CAS(2,9) (n9 s10) did not finish within Della's 6-day cap, so the ladder has no top rung.
- CAS n9 s10: the first attempt (16160636_1) hit TIMEOUT at 72 h. The worker has no checkpoint, so it started again from scratch with `--time=6-00:00:00` (Della's cap) as 16355359. The rerun also hit TIMEOUT at the cap (144.1 h) without writing an output, so CAS(2,9) has no result in this phase.

### PC-5 (emulators on the 3D TDSE)

All 496 tasks ran (17.0 core-h against an estimate of 64.5). Direct quadrature: ionization 4.388e-3, h15_25 4.019e-4.

| Design | Measure | GP (mean ± σ) | PCE (mean ± σ) | GP within 2σ | PCE within 2σ |
|---|---|---|---|---|---|
| 16 | ionization | 4.410e-3 ± 6.6e-5 | 4.409e-3 ± 4.0e-4 | yes | yes |
| 16 | h15_25 | 3.883e-4 ± 3.0e-5 | 4.073e-4 ± 9.3e-5 | yes | yes |
| 32 | ionization | 4.393e-3 ± 1.6e-5 | 4.352e-3 ± 4.4e-5 | yes | yes |
| 32 | h15_25 | 4.043e-4 ± 9.7e-6 | 3.908e-4 ± 5.3e-5 | yes | yes |
| 64 | ionization | 4.384e-3 ± 5.3e-6 | 4.392e-3 ± 7.3e-6 | yes | yes |
| 64 | h15_25 | 3.932e-4 ± 4.1e-6 | 3.986e-4 ± 2.1e-5 | **no** (2.1 σ) | yes |

Co-kriging (design 16, ionization): 4.305e-3 ± 3.2e-4, within 2σ. `check_emulated_within_2sigma_64`: **false**, but only the GP for h15_25 misses: it is 2.1σ off, and its σ shrinks faster than its bias. The inputs are deterministic and the design is fixed, so a rerun can't change this. Open issue.

### PC-6 (TDVP chains)

9 runs (3.7 core-h against an estimate of 33.3). Total signal photons: 2.42592 (16 bins), 4.84810 (32 bins), at bond 16/32/64 (max bond reached 16/32/47–50). The relative deviation between bonds 32 and 64 at 64 bins is 3.8e-9 → `check_bond_converged_1e-3` **true**.

### PC-7 (Maxwell-Bloch)

24/24 tasks (1.8 core-h).

| Cascade n | Hermitian photons ratio (z_max) | Phenomenological photons ratio (z_max) |
|---|---|---|
| 4 | 1.052 (142.3) | 1.713 (373.9) |
| 5 | 1.062 (156.7) | 1.668 (372.6) |
| 6 | 1.071 (183.5) | 1.634 (373.5) |
| 7 | 1.075 (188.0) | 1.596 (370.2) |

- `check_hermitian_within_4sigma`: **false**. The Hermitian variant overshoots the exact cascade's photons by 5.2–7.5 %, outside 4σ. The phenomenological variant overshoots by 60–71 %.
- Gain scan: c1 flux/closure 0.989, depletion 0.0023, g2 2.004; c4: 0.092, 0.29, 1.93; c16: 2.0e-9, 0.75, 1.70 (both variants alike). **c64: NaN in both variants**, deterministic from step 1, so a rerun can't fix it (open issue).
- Linker (Hermitian / phenomenological): spectrum FWHM 1.25 / 1.25 (g10), 1.25 / 2.51 (g20), 2.51 / 2.51 (g40); flux FWHM 2.23 / 2.15, 1.83 / 1.70, 1.35 / 1.30.
- Predictions: Hermitian: gain narrowing **false**, saturation broadening **true**, output shorter than pump **true**. Phenomenological: **false**, **false**, **true**.

### PC-8 (RMT, Ruberti et al.'s pulse)

Not run. The pulse (`EField.inp`, `fields.json`) is written. The semi-relativistic inner region needs R-matrix I, whose download needs a password from the authors (HTTP 401; no public mirror; RMatrixII is LS-only). 0 core-h. Details are in `results_phase_c/pc8/STATUS_PC8.md`. The merge has nothing to decide here; the Bell parameter is computed at the integration.

### PC-9 (SiH4)

- Hessian: RHF/aug-cc-pVDZ, no imaginary frequency. The worker assumes the a1 stretch at mode index 5, but in this Hessian the single a1 stretch (2341.28 cm⁻¹) lies above the t2 stretch (2333.23 cm⁻¹ ×3), at index 8. Index 5 is a t2-stretch component. On 2026-10-24 I held the four mode-5 q ≠ 0 lines (`tasks/held_pc9_mode5.txt`). Per your decision on 2026-10-29, they ran with `--mode 8` (16458912, 4 × 5 min); the outputs keep the `a1_stretch` names. Only those task lines changed. Modes 0 (t2 bend), 3 (e bend) and 6 (t2 stretch) were correct as labelled.
- q = 0: aug-cc-pVDZ: B 9.357 eV, C 12.515 eV, gap 3.158 eV → beat **1.3095 fs** (just below 1.31). aug-cc-pVTZ: B 9.457, C 12.292, gap 2.836 eV → **1.4583 fs**. `check_beat_in_1.31_1.39fs`: **false / false**. The bracket 1.31–1.39 fs lies between the two bases.
- Multimode (a1 stretch, e bend, t2 bend, t2 stretch): beat 1.347 fs (inside the bracket), decoherence 21.3 fs (prediction ≤ 15 fs: **false**), no revival found (prediction 40–55 fs: **false**; min overlap 0.013).

## Failures, tasks without an output, operational changes

### Failures and tasks without an output

- 573 task lines (with the 4 PC-9 lines relabelled to mode 8): 572 complete, 8 failed (code rejected the runner's input; library runner issue), 1 not run (COLUMBUS data unavailable), 1 not run (R-matrix I unavailable: HTTP 401), 1 timeout (583 rows incl. TDDFT/tRecX/RMT).
- 6 TDDFT lines failed: library runner bugs (PC-2), not rerun, as you decided.
- PC-1 tRecX (3 systems) not run: COLUMBUS data. PC-8 RMT not run: R-matrix I.
- pc4 CAS n9 s10: TIMEOUT at 72 h (16160636_1, no checkpoint), rerun 16355359 also hit TIMEOUT at the 6-day cap (144.1 h; State TIMEOUT); no output.

### Operational changes

- `--exclude` of the known bad nodes on the operator jobs.
- PC-9: the four mode-5 lines were held, then run with `--mode 8` (`tasks/tasks_phase_c_pc9_mode8.txt`; `tasks_phase_c_p1_short.txt.orig` and `held_pc9_mode5.txt` kept). No task list was regenerated.
- PC-4: CAS n9 resubmitted with a 6-day limit (Della's cap) after its 72 h TIMEOUT.
- Builds: the SALMON and Octopus build fixes listed in the header (flags and configure options only, no source change).
- I ran the final merge with `slurm_phase_c_merge.sh` (16355368) after the n9 rerun; a provisional 1-core merge (16562922) was used only to draft this report.
- No library, physics, grid, pulse, tolerance, seed, basis or weight changes. Nothing was written into Phase B's directory: PC-8 used none of Phase B's RMT build.

### Open issues — to investigate later

1. **PC-1**: the tRecX side is blocked on COLUMBUS data (`DATA_REQUEST.md`). Once it runs, the tRecX `Laser` field sign/location read-back has to be fixed in the library before `check_fields_agree` can pass.
2. **PC-2**: three library runner bugs (Octopus `Units`; SALMON box/dl; nelec vs zion). No TDDFT result.
3. **PC-4**: the norm overshoots 1 + 1e-5 at 10 steps (n2, n5). The ladder check (CAS(2,5) against CAS(2,9)) is not evaluated: CAS n9 s10 needs more than 6 days on one core and the worker has no checkpoint. It needs a checkpoint/restart in the worker or a parallel CASSCF propagation; rerunning as is cannot fix it.
4. **PC-5**: the GP emulator's h15_25 at design 64 is 2.1σ from the direct quadrature.
5. **PC-7**: the Hermitian variant is 5–7.5 % above the exact cascade (outside 4σ), and gain c64 gives NaN from step 1 in both variants.
6. **PC-8**: blocked on R-matrix I (authors' password).
7. **PC-9**: the beat misses 1.31–1.39 fs in both bases (1.310 / 1.458 fs); the multimode decoherence (21 fs) and revival (none) miss both predictions; the worker's mode labelling assumes the a1 stretch at index 5.

## Measured runtimes (`task_costs_phase_c_measured.tsv`)

The table has the columns of `tasks/task_costs_tasks_phase_c.tsv` plus `measured_hours`, `status`, `attempts` and `log`, with the TDDFT, tRecX and RMT jobs as rows of their own.

| Worker | Class | Tasks | Estimated h | Measured h |
|---|---|---|---|---|
| PC-1 | trecx | 1 | 0.00 | 0.00 |
| PC-8 | rmt | 1 | 0.00 | 0.00 |
| job | tddft (8 ranks) | 8 | 0.00 | 0.02 |
| pc1_channels | big | 6 | 140.40 | 34.77 |
| pc1_channels | short | 2 | 2.60 | 0.21 |
| pc2_library | medium | 2 | 15.60 | 2.09 |
| pc2_library | short | 2 | 2.60 | 1.11 |
| pc3_nondipole | long | 1 | 14.34 | 10.17 |
| pc3_nondipole | medium | 7 | 25.90 | 18.91 |
| pc3_nondipole | short | 1 | 1.61 | 1.47 |
| pc4_casscf | long | 3 | 93.47 | 311.65 |
| pc4_casscf | medium | 1 | 2.40 | 4.23 |
| pc4_casscf | short | 1 | 0.60 | 1.30 |
| pc5_tdse3d | short | 496 | 64.48 | 17.01 |
| pc6_tdvp | long | 2 | 24.96 | 1.70 |
| pc6_tdvp | medium | 2 | 6.24 | 0.98 |
| pc6_tdvp | short | 5 | 2.08 | 0.98 |
| pc7_mb | short | 24 | 20.80 | 1.76 |
| pc9_eom | medium | 1 | 5.20 | 0.90 |
| pc9_eom | short | 17 | 11.05 | 1.10 |

### Returned files

`ultrafastQ_phase_c_results.zip`:
- this report, `summary_phase_c.json`, `task_costs_phase_c_measured.tsv`, `sacct_phase_c_jobs.txt`;
- `results_phase_c.tar.gz`: every `.npz` and `.json` output, the PC-2 stage logs and `pc8/`;
- the independent codes' run directories, inputs, build logs, wrappers, `toolchain.sh` and `SOURCES.sha256`, without binaries or sources: `external_build/{octopus,salmon,libxc}` installs and sources (≈1.5 GB) and the tRecX source/build (313 MB) are left out;
- the task lists, including the `.orig` and held files, `commands_phase_c.log`, the logs of failed tasks and every array log.
