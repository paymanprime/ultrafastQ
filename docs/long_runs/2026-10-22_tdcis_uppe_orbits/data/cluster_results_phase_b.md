# ultrafastQ Phase B — cluster report (library 2.22.0)

Della (account `ACCOUNT`, partition `cpu`), 18–22 Oct 2026. Directory `/scratch/user/ufq_pB`. Every command is in `commands_phase_b.log`; the independent codes' own command logs are in `external_build/{rmt,luna,etraj}/`. The numbers below come from `summary_phase_b.json`, written by the final merge job 16046321 (22 Oct 21:15), and from the files named.

## Summary

| Cell | Family | Decision | Key number | Criterion |
|---|---|---|---|---|
| `tdcis-xenon-hhg-enhancement` | PB-1 | **incomplete** | no strong-field TDCIS run (library bug 1) | documented / factor 3.16 of 10 |
| `tdcis-xenon-4d-rmt` (C2) | PB-1 | **incomplete** | RMT run present but held (library bug 2); operator diagnostic: RMT 104.1 eV / FWHM 39.8 eV vs TDCIS `full_4d` 105.5 / 41.0 | peak 5 eV, FWHM 10 eV |
| `tdcis-xenon-giant-resonance-rmt` (C3) | PB-1 | **incomplete** | RMT held (library bug 2); diagnostic: RMT 108.0 eV / 43.1 eV vs TDCIS `full` 108.6 / 44.1 | peak 5 eV, FWHM 10 eV |
| `tdcis-xenon-hhg-rmt` | PB-1 | **incomplete** | no TDCIS partner (bug 1), strong-field RMT not run | 3 dB rms |
| `tdcis-argon-channels` | PB-2 | **incomplete** | 6 base runs + post partner present; l_max partner failed (bug 1). Plateau full/intra 0.88, 0.67, 0.82 at x = 0.35, 0.5, 0.7 | documented |
| `tdcis-argon-sae-plateau` | PB-2 | **documented** | TDCIS(3p)/SAE(S8) plateau 1.11, 0.85, 1.25 | documented |
| `atomic-kernel-3d-production` | PB-3 | **consistent** | 0.88 dB (30→60), 0.13 dB (60→90) | 1 dB rms |
| `uppe-luna` | PB-4 | **inconsistent** | C10: dI_Luna ≈ 1.7e-3 vs tol 2e-4 (20, 80 fs inconsistent; 40 fs incomplete by the partner rule); ar1bar10cm consistent | per case |
| `uppe-luna-envelope-limit` | PB-4 | **inconsistent** | \|dI(40)/dI(20) − 1/2\| = 0.308 | 0.15 |
| `uppe-rzt-gas-cell` | PB-4 | **documented** | band H15–H25 max at 0.15 bar (UPPE and envelope) | documented |
| `coulomb-orbits-3d-hydrogen-full-tail` | PB-5 | **inconsistent** | M1 0.176, \|M3−asym\| 0.006, M5 0.230 | M1 0.3, M3 0.1, M5 0.2 |
| `coulomb-orbits-scts-3d-hydrogen` | PB-5 | **inconsistent** | M1 1.14, M3 0.25 (TDSE 0.089), M5 0.485 | same |
| `coulomb-orbits-etraj` | PB-5 | **consistent** | largest z = 0.99 (4 measures vs eTraj.jl) | z ≤ 3 |
| `coulomb-orbits-argon-plateau` | PB-5 | **consistent** | reference S2 (round 10 supp), 2 % precision reached | \|log10\| ≤ log10 3 |
| `attoclock-hydrogen` | PB-6 | **documented** | angle 6.3–16.9°, delay −24 to +105 as (1.0–2.5e14) | documented |
| `response-table-3d` | PB-7 | **inconsistent** | held-out 95 % quantile 0.76 (would pass) but stop check `pb7/norm_and_depletion` fails | quantile ≤ 1 and checks pass |
| `excitonic-hbn-harmonics` | PB-8 | **documented** | median above gap +3.73 / +0.90 / −0.38 dB (eps 1/2/4) at 1.16 TW/cm² | documented |
| `qrs-molecular-3d-h2plus-tilted` | PB-8 | **inconsistent** | largest shift difference 0.87 a.u. (R 2, 40°) | 0.2 a.u. |

- **Tasks:** 340 library tasks; 333 have outputs, 7 failed with library bug 1 (6 PB-1 strong-field + `pb2 x0.5 full lmax`). No other failures: the 6 timeouts of the 30 h-capped long arrays all completed on resubmission from their checkpoints.
- **Independent codes:** eTraj.jl 6/6 maps; Luna.jl 6/6 runs; RMT 6 weak-field runs complete but held in `results_phase_b/external_held/rmt/` (library bug 2); strong-field RMT not run (no TDCIS partner).
- **Checks:** 125 of 127 pass. Two "stop" checks fail: `pb6/norm_at_most_one` (norm 1 + 1.37e-12 against a 1e-12 tolerance) and `pb7/norm_and_depletion` (ground-state depletion 0.80 against 0.7). Both families had already finished when the merge evaluated them. No run was changed; both are listed as open issues.
- **Core-hours:** 1520.6 core-h in total (sacct CPUTimeRAW, 46 jobs). The library task arrays took 1182.2 core-h, against an estimate of 4540.6 (2181 of which was the PB-1 strong field, which could not run). The independent codes took 333.4 core-h; 310.5 of that went on the two failed 256-rank RMT strong-field calibrations.
- **Optional extensions postponed to a later run (user decision 2026-10-19).**

## Environment
- **Library.** ultrafastQ 2.22.0 from `ultrafastq_v2_171.tar.xz` (sha256 013b601b…e357, as shipped), installed into `venvPB`. There are no library or physics edits; every changed task list keeps its `.orig`.
- **Environment check.** Job 15794114 ended with ENVIRONMENT OK (`logs/envcheck-15794114.out`), and `pb1field` wrote the RMT field files.
- **Bad nodes excluded** on every submission: `node-1,node-2,node-3` (the original arrays). Later jobs also excluded `node-4,node-5`.

## PB-1: xenon TDCIS at 1.69/1.8 µm and the RMT references (C2, C3)
- **Weak-pulse route checks pass.** `pb1/weak_route_full`: the peak is within 0.0035 eV and the FWHM within 0.12 eV of the shipped curve (108.63 eV, FWHM 44.23 eV). `pb1/weak_route_full_4d`: 0.062 eV and 0.12 eV (105.56 eV, 41.13 eV).
- **Strong-field TDCIS failed (library bug 1).** All 6 tasks (`xe1690_{full,intra}_base`, `xe1690_full_{lmax,ecut}`, `xe1800_{full,intra}_base`) fail at set-up with OverflowError in `ultrafastq/manybody/hartree_fock.py:343`. See Open issue 1. The tasks were removed from `tasks_phase_b_long_t1.txt` (the `.orig` is kept) and never submitted to the array. Cells `tdcis-xenon-hhg-enhancement` and `tdcis-xenon-hhg-rmt` are therefore **incomplete**.
- **RMT weak-field runs** (C2/C3): `xe_weak_3targets` and `xe_weak_4d`, plus box partners at 201.6 and 806.4 a.u. All are complete and use the field from `pb1field`. They are held in `results_phase_b/external_held/rmt/` because the merge's RMT reader raises ValueError (Open issue 2). C2 and C3 are therefore **incomplete** in `summary_phase_b.json`.
  - The operator diagnostic `external_build/rmt/rmt_weak_check.json` interpolates the field to the dipole times and uses the library's `absorption_cross_section`. It is not the merge.
  - Field check: deviation 3.2e-4 of E0. The sign comes from the integral.
  - 3 targets: peak 107.98 eV, FWHM 43.09 eV, against TDCIS `full` 108.63 / 44.23. The box 2×/4× partners change the peak by ≤ 0.21 eV and the FWHM by ≤ 0.62 eV.
  - 2D only: peak 104.14 eV, FWHM 39.79 eV, against TDCIS `full_4d` 105.56 / 41.13. The partners change the peak by ≤ 1.2 eV.
  - If the reader is fixed, both would fall inside the cell tolerances (5 eV, 10 eV).
- **Strong-field RMT** (`xe_hhg_1690nm/1800nm`) was not run, because there is no TDCIS partner. Two 256-rank calibration attempts (15794983 and 15795272) produced no step output in 10 and 62 min (310.5 core-h). This was not diagnosed further. The strong-field inner region (L ≤ 120) is kept in `external_held/rmt/_inner/inner_3_L120`.

## PB-2: argon channel-resolved TDCIS at 800 nm
- **Run checks.** All 7 run checks pass (norm ≤ 1, tSURFF yield ≤ 1.05 × (1 − |α0|²)). The `partner_post_x0.5` check passes (0.006).
- **Failed partner.** `ar_x0.5_full_lmax` failed (OverflowError, library bug 1, at the larger l_max; job 15797685_6, 53 s). It was not resubmitted, so `tdcis-argon-channels` is **incomplete**. Its rows are complete for the 6 base runs:

| x | 3s share full / intra | plateau full / intra | yield full / intra |
|---|---|---|---|
| 0.35 | 6.0e-4 / 8.8e-6 | 0.884 | 1.014 |
| 0.5 | 7.4e-4 / 1.0e-5 | 0.672 | 1.006 |
| 0.7 | 8.3e-4 / 1.1e-5 | 0.823 | 1.006 |

- **`tdcis-argon-sae-plateau`: documented.** The SAE source is round 10's supplement S8, all six files present (S2's grid).

| x | TDCIS 3p / SAE plateau | (PA-3 source) | yield TDCIS 3p / SAE |
|---|---|---|---|
| 0.35 | 1.108 | 0.657 | 0.667 |
| 0.5 | 0.847 | 0.847 | 0.603 |
| 0.7 | 1.255 | 0.815 | 0.701 |

## PB-3: 3D atomic kernel in production
**Consistent.** The rms change of the photon numbers is 0.880 dB from l_max 30 to 60 and 0.131 dB from 60 to 90, against a 1 dB tolerance. All three checks pass: the coherent part equals the solver's emission to 7.2e-16, the photon numbers are positive, and the 1D source times are converged (0.0079).

## PB-4: UPPE against Luna.jl, and the gas cell
- **Checks.** All checks pass: rate table, energy theorem (all cases), Luna layout, rzt steps, gas-cell energy/threshold.
- **`uppe-luna`: inconsistent.** Each case is the library's UPPE against Luna.jl.

| Case | dI | dU | dS (dB) | Tolerance (I, U, S) | Verdict |
|---|---|---|---|---|---|
| c10_20fs | 1.72e-3 | 8.2e-6 | 0.003 | 2e-4, 2e-5, 0.2 | inconsistent |
| c10_40fs | 1.73e-3 | 9.1e-6 | 0.005 | same | incomplete (the Luna rtol 1e-8 partner moved dI by 1.19e-3 > tol/4) |
| c10_80fs | 1.76e-3 | 9.4e-6 | 0.005 | same | inconsistent |
| ar1bar10cm | 2.85e-3 | 1.09e-4 | 0.002 | 0.02, 1e-3, 1.0 | consistent |

  The library's own partners move dI by at most 1.8e-5.
- **`uppe-luna-envelope-limit`: inconsistent.** dI_Luna is 2.79e-3, 2.25e-3 and 1.96e-3 at 20, 40 and 80 fs, a ratio 40/20 of 0.808 (expected 0.5 ± 0.15). The library gives 1.91e-3, 1.01e-3 and 5.1e-4, a ratio of 0.527.
- **`uppe-rzt-gas-cell`: documented.** The band H15–H25 yield peaks at 0.15 bar for both drivers. UPPE over envelope runs from −0.0002 dB (0.01 bar) to −0.63 dB (0.6 bar).

## PB-5: Coulomb orbits at cluster scale (C6)
- **Checks.** All 6 pass. `full_tail_tdse_converged`: the l150 and dt0.025 partners change M1 by ≤ 2.1e-4 and M5 by ≤ 6.4e-4. `argon_precision_reached`: 1.75 % (full) and 1.69 % (screened).
- **`coulomb-orbits-3d-hydrogen-full-tail`: inconsistent.** M1 0.176 (≤ 0.3), M3 0.0943 against TDSE asymmetry 0.0888 (≤ 0.1), M5 0.230 (> 0.2). Only the Hellinger distance fails.
- **`coulomb-orbits-scts-3d-hydrogen`: inconsistent.** M1 1.14, M3 0.250, M5 0.485, with jackknife errors ≤ 9e-4.
- **`coulomb-orbits-etraj`: consistent** against eTraj.jl 1.0.0 (see "Comparison with eTraj.jl").
- **`coulomb-orbits-argon-plateau`: consistent.** The 3D reference is round 10's supplement S2, read from `summary_round10_supp.json` and copied next to `results_phase_b/`.

## PB-6: hydrogen attoclock
**Documented.** All 6 runs are present.

| I (W/cm²) | TDSE angle (°) | delay (as) | orbit angle (°) | TDSE − orbit (°) |
|---|---|---|---|---|
| 1.0e14 | 6.30 | −24.2 | 8.71 | −2.40 |
| 1.5e14 | 11.42 | −6.7 | 10.16 | +1.26 |
| 2.0e14 | 5.88 | +45.0 | 9.65 | −3.77 |
| 2.5e14 | 16.89 | +104.5 | 8.32 | +8.57 |

- **Checks that pass.** `attoclock_converged_in_l_max` (1.8e-13°, 2.5e-9 as), `partial_waves_resolved` (≤ 1e-24) and `segments_reproduce_one_run` (8.3e-15).
- **Stop check that fails: `norm_at_most_one`.** Every run's final norm is 1 + 1.14e-12 to 1 + 1.37e-12, against a 1e-12 tolerance (Open issue 3).

## PB-7: 3D response table
**Inconsistent**, because the rule requires every check to pass.
- **Held-out test.** The held-out ratio's 95 % quantile is 0.760 over 1886 points (max 1.93); on its own this would be consistent. Documented beside it: 3D against SFA, 8.07 dB rms and 1.03 rad rms.
- **Checks that pass.** `nodes_as_listed`, `output_sampling`, `inversion_identity` (6.2e-10) and `converged` (0.056 dB l_max, 0.023 dB dt).
- **Stop check that fails: `norm_and_depletion`.** The norm_max of 1 + 6.0e-13 passes. The depletion fails: 12 node files at I ≥ 3.55e14 W/cm² have depletion 0.709–0.804, above 0.7 (Open issue 4).

## PB-8: hBN excitons and tilted H2+
- **`excitonic-hbn-harmonics`: documented.** There are 30 runs. Partners converge: k400 0.065 dB and dt2 0.040 dB rms above the gap. The Wannier binding energy is 1.43 / 0.81 / 0.38 eV for eps 1 / 2 / 4. All 40 trace checks pass (≤ 2.2e-14).
- **`qrs-molecular-3d-h2plus-tilted`: inconsistent.** The largest |Δ| is 0.869 a.u. (R 2.0, 40°) against a 0.2 tolerance, over 13 points. The shifts grow with angle (10°: ≤ 0.06; 20°: 0.14–0.25; 30°: 0.35–0.50; 40°: 0.74–0.87). The partners m14 and l60 change nothing (0.0), and all 25 norm checks pass.

## Comparison with eTraj.jl (6/6)
- **Code and build.** eTraj.jl v1.0.0, https://github.com/TheStarAlight/eTraj.jl, tag v1.0.0 = commit ea10ed4abfc46786b44a0e9d62be618c77dc60ba. Julia 1.11.3. The env Manifest is the tag's Manifest-v1.11 (sha256 4556e6aa…). The driver is `external_build/etraj/run_etraj.jl`, with inputs `external_build/etraj/inputs/*.toml` written by `make_params.py` from `families.pb5.etraj_settings`. Build and run details are in `external_build/etraj/README_etraj.md` and `commands_etraj.log`.
- **Runs.** Job 15795181 (3.46 core-h) produced `ctmc3d/{base,half}`, `scts3d/base`, `qtmc3d/base` and `scts2d/{base,half}`. eTraj.jl's own convergence test is base against half sampling density. `pb5/etraj_runs_as_stated` passes.

| Row (scored) | library asym / cos² | eTraj.jl asym / cos² | z asym / cos² |
|---|---|---|---|
| ctmc3d, eTraj start | 0.3530 / 0.6706 | 0.3595 / 0.6725 | 0.99 / 0.87 |
| scts2d, eTraj start | 0.2150 / 0.7614 | 0.2143 / 0.7535 | 0.37 / 0.44 |

- **Verdict: consistent** (z ≤ 3 on all four measures).
- **Documented rows with the library's own start.** These are not scored: ctmc3d z = 4.5 / 7.4, scts2d z = 20.3 / 1.2.
- **Documented 3D rows** (Hellinger to the library's 3D SCTS): scts3d 0.159 and qtmc3d 0.162.

## Comparison with Luna.jl (6/6)
- **Code and build.** Luna.jl v0.6.2 from the Julia General registry (git-tree-sha1 c195a3c3b37c1bc1709466a5fa9249808544feab; Manifest sha256 4570916048d0…). Julia 1.10.5. The registry install was not verified against the tag commit 8e7352427 by git.
  - Environment fix: `LD_PRELOAD` of conda's libstdc++ for PyPlot, and OMP_NUM_THREADS=1.
  - Driver: `external_build/luna/run_luna_pb4.jl`, with job script `luna_job.sbatch`. Versions are in `versions.txt` and the install log in `install.log`.
- **Runs.** Jobs 15794526 and 15794762–66 (1.03 core-h in total): c10_20fs, c10_40fs, c10_80fs and ar1bar10cm at rtol 1e-7, plus the convergence partners c10_40fs and ar1bar10cm at rtol 1e-8.
  - Grid: TransRadial, N = 48 and R = 3.61e-4 m (C10); N = 256 and R = 5.67e-4 m (ar1bar10cm); 21 z positions.
  - Luna's own convergence (rtol 1e-7 → 1e-8) moves c10_40fs's dI by 1.19e-3. That is more than a quarter of the C10 tolerance, so c10_40fs is incomplete.
- **Verdicts.** See PB-4. ar1bar10cm is consistent. The C10 cases differ by about 1.7e-3 in dI against a 2e-4 tolerance, which is about 9× the library's partner spread. Envelope-limit scaling is inconsistent.

## RMT (PB-1 independent code)
- **Code.** RMT commit b8090be (built with ifx/mpiifx) and RMatrixII commit a0311f8, from https://gitlab.com/Uk-amor/RMT. The build log and inputs are `external_build/rmt/commands_rmt.log`, `make_rmii_xe.py`, `make_rmt_run.py`, `fit_sto_xe.py` and `sto_xe.json`.
- **Runs and convergence.** The weak runs took 7.4 core-h, plus 0.09 core-h for the inner region L120. RMT's own convergence test is the box partners at 201.6, 403.2 and 806.4 a.u.: they change the peak by ≤ 0.21 eV (3 targets) and ≤ 1.2 eV (2D only).
- **Merge.** Not merged (Open issue 2).

## Every failure and every task without an output
| Task | Cause | Fixable by rerun? |
|---|---|---|
| pb1 xe1690_full_base, xe1690_intra_base, xe1690_full_lmax, xe1690_full_ecut, xe1800_full_base, xe1800_intra_base | OverflowError hartree_fock.py:343 (library bug 1); found in calibration 15794259 | no |
| pb2 ar_x0.5_full_lmax | same OverflowError at l_max × 1.5 (job 15797685_6) | no |
| RMT weak runs (6) — outputs exist, not merged | library RMT reader ValueError (bug 2) | no (library fix) |
| RMT strong field xe_hhg_1690nm/1800nm | not run: no TDCIS partner (bug 1); two 256-rank calibrations gave no output | — |

Six long tasks hit the 30 h cap and completed on resubmission from their checkpoints: pb2 x0.5 full/intra base, x0.7 full/intra base, x0.5 full post, and pb6 I2.5e14 l280. Their logs are `logs/uq_pb_15797685_{2,3,4,5,7}.out`, `logs/uq_pb_15797686_5.out` and the 15890667/15890668 logs.

## Operational changes
1. **2026-10-18. PB-1 strong-field tasks.** The 6 tasks were removed from `tasks_phase_b_long_t1.txt` (`.orig` kept) after calibration 15794259 showed library bug 1.
2. **2026-10-18. pb5tdse l_max 150 moved.** The task (est 15.5 h, no checkpoint, no rate from calibration) moved from medium_t1 to long_t1 (`.orig` kept).
3. **2026-10-18. Submission.** No throttle (the account has no maxjobs limit). Bad nodes were excluded. Arrays: long_t1 15797685, long_t4 15797686, medium 15797687, short 15797688; merge 15797689.
4. **2026-10-18. Long arrays capped.** They were cut from 72 h to 30 h (`scontrol update TimeLimit=1-06:00:00`) to run before the 20 Oct maintenance reservation.
5. **2026-10-19. Safety resubmissions** with the 72 h limits: `tasks/resub_long_t1.txt` (long_t1 without the failing pb2 lmax line) as 15890667, and `tasks/resub_long_t4.txt` as 15890668. Merge 15890669 ran afterany. Finished tasks skip in seconds; checkpointed tasks resumed.
6. **2026-10-18. RMT runs held.** The weak RMT runs were moved, unmodified, to `results_phase_b/external_held/rmt/` (README there), so that the PB-1 TDCIS cells could merge.
7. **2026-10-22. SAE/3D references copied read-only** next to `results_phase_b/`, as the brief's §3.3 and §3.6 allow:
   - `results_round10_supp/s8/x*_cut40_m{0,1}_base.npz` (6 files, S8);
   - `results_phase_a/pa3/x*_cut40_m{0,1}_base.npz` (6 files, PA-3);
   - `summary_round10_supp.json` (S2).
   The sha256 sums are in `commands_phase_b.log`. This turned `tdcis-argon-sae-plateau` from incomplete to documented. The argon-plateau cell's reference became S2. Final merge 16046321; the previous summary is kept as `summary_phase_b.json.merge15890669`.

## Runtimes against estimates (`task_costs_phase_b_measured.tsv`)
- **Calibrations** (`logs/uq_pb_cal_*`):

| Task | Measured | Estimate |
|---|---|---|
| pb2 | ~29 h/task | 150 core-h incl. tSURFF |
| pb3 c8 l90 | 1.27 h | 2.11 h |
| pb4cell | ~3 h | 3.86 h |
| pb4uppe | 0.16 h | 0.94 h |
| pb7 | 0.22 h | 0.37 h |
| pb8exciton | 3.45 h | 8.18 h |
| pb8h2 | ≤ 1.67 h | 1.02 h |

  pb5tdse, pb5scts and pb6 gave no rate within 1 h.
- **Measured per family and class** (core-h; measured = CPUTimeRAW of the attempts that did work):

| Family | Class | Threads | Tasks | With output | Estimated core-h | Measured core-h | Measured/estimate |
|---|---|---|---|---|---|---|---|
| pb1 | long | 1 | 6 | 0 | 2181.3 | 0.0 | - |
| pb1 | short | 1 | 3 | 3 | 2.7 | 0.2 | 0.09 |
| pb2 | long | 1 | 8 | 7 | 932.6 | 228.7 | 0.25 |
| pb3 | short | 1 | 9 | 9 | 9.5 | 4.0 | 0.42 |
| pb4 | short | 1 | 30 | 30 | 78.9 | 23.0 | 0.29 |
| pb5 | medium | 1 | 6 | 6 | 46.0 | 28.3 | 0.62 |
| pb5 | short | 1 | 88 | 88 | 113.2 | 118.4 | 1.05 |
| pb6 | long | 4 | 6 | 6 | 800.4 | 625.8 | 0.78 |
| pb6 | short | 1 | 4 | 4 | 2.6 | 0.5 | 0.21 |
| pb7 | short | 1 | 101 | 101 | 37.9 | 30.4 | 0.80 |
| pb8 | medium | 1 | 41 | 41 | 305.7 | 85.6 | 0.28 |
| pb8 | long | 1 | 1 | 1 | 16.4 | 6.2 | 0.38 |
| pb8 | short | 1 | 37 | 37 | 13.4 | 31.0 | 2.32 |
| **All** | | | 340 | 333 | 4540.6 | 1182.2 | |

The pb8 short tasks measured 2.3× their estimate (31.0 against 13.4 core-h), but the pb8 family as a whole took 122.8 against 335.5. No family exceeded 2× its estimate overall.

## Core-hours per job (sacct, CPUTimeRAW)

| Job | Name | Elements | States | Core-h (CPUTimeRAW) |
|---|---|---|---|---|
| 15794114 | uq_pb_envcheck | 1 | COMPLETED 1 | 0.05 |
| 15794259 | uq_pb_cal_pb1 | 1 | COMPLETED 1 | 0.03 |
| 15794260 | uq_pb_cal_pb2 | 1 | COMPLETED 1 | 1.67 |
| 15794261 | uq_pb_cal_pb3 | 1 | COMPLETED 1 | 1.27 |
| 15794262 | uq_pb_cal_pb4cell | 1 | COMPLETED 1 | 1.00 |
| 15794263 | uq_pb_cal_pb4uppe | 1 | COMPLETED 1 | 0.17 |
| 15794264 | uq_pb_cal_pb5tdse | 1 | COMPLETED 1 | 1.00 |
| 15794265 | uq_pb_cal_pb5scts | 1 | COMPLETED 1 | 1.00 |
| 15794266 | uq_pb_cal_pb6 | 1 | COMPLETED 1 | 4.00 |
| 15794267 | uq_pb_cal_pb7 | 1 | COMPLETED 1 | 0.22 |
| 15794268 | uq_pb_cal_pb8exc | 1 | COMPLETED 1 | 0.01 |
| 15794269 | uq_pb_cal_pb8h2 | 1 | COMPLETED 1 | 0.07 |
| 15794296 | uq_pb_pb4rate | 1 | COMPLETED 1 | 0.00 |
| 15794526 | luna_c10_20fs | 1 | COMPLETED 1 | 0.16 |
| 15794570 | uq_pb_etraj_cal | 1 | COMPLETED 1 | 3.76 |
| 15794601 | rmt_test_t3 | 1 | COMPLETED 1 | 0.01 |
| 15794602 | rmt_test_t4d | 1 | COMPLETED 1 | 0.00 |
| 15794604 | rmt_test_t3 | 1 | COMPLETED 1 | 0.00 |
| 15794605 | rmt_test_t4d | 1 | COMPLETED 1 | 0.00 |
| 15794610 | rmt_test_t3 | 1 | COMPLETED 1 | 0.02 |
| 15794611 | rmt_test_t4d | 1 | COMPLETED 1 | 0.02 |
| 15794673 | rmt_xe_weak_3targets | 1 | COMPLETED 1 | 0.56 |
| 15794674 | rmt_xe_weak_4d | 1 | COMPLETED 1 | 0.45 |
| 15794675 | rmt_xe_weak_3targets_box2x | 1 | COMPLETED 1 | 1.11 |
| 15794676 | rmt_xe_weak_4d_box2x | 1 | COMPLETED 1 | 0.94 |
| 15794681 | rmii_xe_L120 | 1 | COMPLETED 1 | 0.09 |
| 15794762 | luna_c10_40fs | 1 | COMPLETED 1 | 0.02 |
| 15794763 | luna_c10_80fs | 1 | COMPLETED 1 | 0.03 |
| 15794764 | luna_ar1bar10cm | 1 | COMPLETED 1 | 0.32 |
| 15794765 | luna_c10_40fs_rtol1e-8 | 1 | COMPLETED 1 | 0.02 |
| 15794766 | luna_ar1bar10cm_rtol1e-8 | 1 | COMPLETED 1 | 0.48 |
| 15794837 | rmt_xe_weak_3targets_box4x | 1 | COMPLETED 1 | 2.35 |
| 15794838 | rmt_xe_weak_4d_box4x | 1 | COMPLETED 1 | 2.04 |
| 15794983 | rmt_cal_hhg1690 | 1 | CANCELLED 1 | 46.58 |
| 15794990 | uq_pb_etraj_cal | 1 | COMPLETED 1 | 1.36 |
| 15795181 | uq_pb_etraj | 1 | COMPLETED 1 | 3.46 |
| 15795272 | rmt_cal_hhg1690 | 1 | CANCELLED 1 | 263.89 |
| 15797685 | uq_pb | 10 | COMPLETED 4, TIMEOUT 5, FAILED 1 | 194.66 |
| 15797686 | uq_pb | 6 | COMPLETED 5, TIMEOUT 1 | 576.64 |
| 15797687 | uq_pb | 46 | COMPLETED 46 | 104.45 |
| 15797688 | uq_pb | 272 | COMPLETED 272 | 207.69 |
| 15797689 | uq_pb_merge | 1 | COMPLETED 1 | 0.03 |
| 15890667 | uq_pb | 9 | COMPLETED 9 | 49.73 |
| 15890668 | uq_pb | 6 | COMPLETED 6 | 49.14 |
| 15890669 | uq_pb_merge | 1 | COMPLETED 1 | 0.05 |
| 16046321 | uq_pb_merge | 1 | COMPLETED 1 | 0.07 |
| **Total** | | | | **1520.6** |

## Every check (Section 5)

| Check | Value | Criterion | Pass |
|---|---|---|---|
| `pb1/weak_route_full` | 0.003522 | the weak-pulse cross-section of TDCIS peaks within 1 eV and is as wide within 2 eV as the shipped linear-response curve | PASS |
| `pb1/weak_route_full_4d` | 0.06238 | the weak-pulse cross-section of TDCIS peaks within 1 eV and is as wide within 2 eV as the shipped linear-response curve | PASS |
| `pb2/run_x0.35_full_base` | 0.01248 | norm at the end <= 1; the tSURFF yield (all channels) at most 1.05 (1 - /alpha_0/^2) + 1e-6; summed Krylov bound <= 1e-6 | PASS |
| `pb2/run_x0.35_intra_base` | 0.01231 | norm at the end <= 1; the tSURFF yield (all channels) at most 1.05 (1 - /alpha_0/^2) + 1e-6; summed Krylov bound <= 1e-6 | PASS |
| `pb2/run_x0.5_full_base` | 0.05821 | norm at the end <= 1; the tSURFF yield (all channels) at most 1.05 (1 - /alpha_0/^2) + 1e-6; summed Krylov bound <= 1e-6 | PASS |
| `pb2/run_x0.5_intra_base` | 0.05786 | norm at the end <= 1; the tSURFF yield (all channels) at most 1.05 (1 - /alpha_0/^2) + 1e-6; summed Krylov bound <= 1e-6 | PASS |
| `pb2/run_x0.7_full_base` | 0.2139 | norm at the end <= 1; the tSURFF yield (all channels) at most 1.05 (1 - /alpha_0/^2) + 1e-6; summed Krylov bound <= 1e-6 | PASS |
| `pb2/run_x0.7_intra_base` | 0.2127 | norm at the end <= 1; the tSURFF yield (all channels) at most 1.05 (1 - /alpha_0/^2) + 1e-6; summed Krylov bound <= 1e-6 | PASS |
| `pb2/run_x0.5_full_post` | 0.05881 | norm at the end <= 1; the tSURFF yield (all channels) at most 1.05 (1 - /alpha_0/^2) + 1e-6; summed Krylov bound <= 1e-6 | PASS |
| `pb2/partner_post_x0.5` | 0.005975 | the post partner at x = 0.5 (full): the plateau measure within 15% and the yield within 5% | PASS |
| `pb3/coherent_part_is_the_solver_emission` | 7.204e-16 | every 3D run: the accumulator's mean dipole equals TDSE3D.run's dipole within 1e-12 relative (bit for bit expected) and its coherent amplitudes equal -i sum_k P_qk d_k of the solver's dipole within 1e-12 of the l1 scale sum_k /P_qk//d_k/ | PASS |
| `pb3/photon_numbers_positive` | 0.0001132 | every run: N_qq > 0 for H3-H21, the connected normal-moment matrix positive semidefinite (smallest over largest eigenvalue >= -1e-10), and the solver's final norm <= 1 | PASS |
| `pb3/one_d_source_times_converged` | 0.007874 | the 1D photon numbers (total, connected, coherent) of the two-cycle pulse change by at most 1.0 dB rms over H3-H21 when the source spacing halves from 0.2 to 0.1 a.u. (no aliasing of the 1D reference) | PASS |
| `pb4/rate_table_is_the_library_rate` | 0 | <= 1e-12 (the HDF5 table against the .npz and adk_rate_absolute recomputed) | PASS |
| `pb4/uppe_energy_theorem_c10_20fs_base` | 6.757e-11 | <= 100 rtol = 1e-05 | PASS |
| `pb4/uppe_energy_theorem_c10_20fs_fine` | 7.395e-12 | <= 100 rtol = 1e-06 | PASS |
| `pb4/luna_layout_c10_20fs` | complete: True; radial: N: 48; R: 0.0003612; n_z: 21; git_commit: unavailable (Luna is not checkout out for development) | complete, field-resolved TransRadial with the case's N and R, the 21 positions 0..L | PASS |
| `pb4/uppe_energy_theorem_c10_40fs_base` | 1.284e-10 | <= 100 rtol = 1e-05 | PASS |
| `pb4/uppe_energy_theorem_c10_40fs_fine` | 2.022e-11 | <= 100 rtol = 1e-06 | PASS |
| `pb4/luna_layout_c10_40fs` | complete: True; radial: N: 48; R: 0.0003612; n_z: 21; git_commit: unavailable (Luna is not checkout out for development) | complete, field-resolved TransRadial with the case's N and R, the 21 positions 0..L | PASS |
| `pb4/uppe_energy_theorem_c10_80fs_base` | 1.735e-10 | <= 100 rtol = 1e-05 | PASS |
| `pb4/uppe_energy_theorem_c10_80fs_fine` | 2.808e-11 | <= 100 rtol = 1e-06 | PASS |
| `pb4/luna_layout_c10_80fs` | complete: True; radial: N: 48; R: 0.0003612; n_z: 21; git_commit: unavailable (Luna is not checkout out for development) | complete, field-resolved TransRadial with the case's N and R, the 21 positions 0..L | PASS |
| `pb4/uppe_energy_theorem_ar1bar10cm_base` | 1.622e-08 | <= 100 rtol = 1e-05 | PASS |
| `pb4/uppe_energy_theorem_ar1bar10cm_fine` | 1.924e-09 | <= 100 rtol = 1e-06 | PASS |
| `pb4/luna_layout_ar1bar10cm` | complete: True; radial: N: 256; R: 0.0005666; n_z: 21; git_commit: unavailable (Luna is not checkout out for development) | complete, field-resolved TransRadial with the case's N and R, the 21 positions 0..L | PASS |
| `pb4/rzt_steps_reproduce_rzt` | 0 | <= 1e-12 (the yields and sources of rzt's steps fed with rzt's own driver against macroscopic_hhg_rzt) | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.01` | 2.28e-15 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.01` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.015` | 9.297e-16 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.015` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.025` | 6.668e-16 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.025` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.04` | 6.756e-16 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.04` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.06` | 5.742e-16 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.06` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.1` | 7.246e-16 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.1` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.15` | 3.418e-15 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.15` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.25` | 1.097e-15 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.25` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.4` | 4.643e-15 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.4` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb4/gas_cell_uppe_energy_theorem_p0.6` | 2.436e-14 | <= 100 rtol = 1e-05 | PASS |
| `pb4/gas_cell_above_threshold_p0.6` | [2700, 2700] | both shots run the SFA somewhere | PASS |
| `pb5/subset_measures_are_the_records` | 0 | the merge's subset measures reproduce records_phase_b_atoms._orbits_hydrogen_measures for the shipped models within 1e-12 | PASS |
| `pb5/full_tail_tdse_converged` | field_l150_R100_dt0.05: M1: 2.53e-05; asym_change: -2.889e-05; M5: 9.992e-05; field_l100_R100_dt0.025: M1: 0.0002123; asym_change: 1.943e-05; M5: 0.0006438 | the base TDSE (l_max 100, dt 0.05) against its partners l_max 150 and dt 0.025 on the orbits' grid: envelope M1 <= 0.03 decades, asymmetry change <= 0.01, Hellinger <= 0.02 (a tenth of the cell's tolerances) | PASS |
| `pb5/tdse_yields_physical` | 0.006354 | every TDSE run: 0 < yield <= 1 and 0 < ground population <= 1 | PASS |
| `pb5/scts_binning_is_the_librarys` | 0 | on the first chunk of every task the module's ensemble equals scts_ensemble bit for bit and its bin sums give momentum_map's coherent (transport) and incoherent maps within 1e-12 relative | PASS |
| `pb5/etraj_runs_as_stated` | [] | every eTraj.jl output has the stated dimension, momentum grid and phase method (read_etraj; the YAML params_text) | PASS |
| `pb5/argon_precision_reached` | full: 0.01752; screened: 0.01691 | the relative statistical error of the plateau-over-direct ratio in the 20-degree cone at most 0.02 for the full and the screened potential at every intensity | PASS |
| `pb6/attoclock_converged_in_l_max` | angle_deg: 1.813e-13; delay_as: 2.495e-09 | at 2.5e+14 W/cm^2 the peak offset angle changes by at most 0.1 deg and the backpropagated delay by at most 1.0 as from l_max 230 to 280 | PASS |
| `pb6/partial_waves_resolved` | 1.00e+14: 4.137e-26; 1.50e+14: 8.406e-27; 2.00e+14: 9.854e-25; 2.50e+14: 5.794e-24 | the share of the sampled shell in the three highest l of l_max 230 at most 0.01 (wavefunction_sample's top_l_share) at every intensity | PASS |
| `pb6/norm_at_most_one` | 1 | every run's norm stays at or below 1 (1e-12) | **FAIL** |
| `pb6/segments_reproduce_one_run` | 8.262e-15 | a small atom run in three segments equals one call of PolarizedAtom.run within 1e-12 relative (state and dipole) | PASS |
| `pb7/nodes_as_listed` | 0 | every node ran at the intensity of the table's grid (1e-12 relative) | PASS |
| `pb7/norm_and_depletion` | norm_max: 1; depletion_max: 0.8045 | every node: the norm never exceeds 1 (1e-12) and the ground-state depletion stays below 0.7 (hydrogen below its saturation intensity, 4.8e14 W/cm^2) | **FAIL** |
| `pb7/output_sampling` | 400 | every node sampled at or above the headroom of its own cutoff (TDSEAtom3D.output_samples: ok) | PASS |
| `pb7/inversion_identity` | 6.243e-10 | D(phi + pi) = -D(phi) at the two symmetry nodes within 1e-6 relative over the plateau orders (/D/ at least 1e-3 of the node's largest): the identity the merge uses to fill [pi, 2 pi) | PASS |
| `pb7/converged` | lmax: 0.05649; dt: 0.0226 | at 4e14 W/cm^2 and phi = 0, l_max 150 and dt 0.015 change /D_q/ by at most 1.0 dB rms over the plateau orders | PASS |
| `pb8/hbn_plain_trace_I2.900e+11` | 1.887e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I2.900e+11_eps1` | 1.998e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I2.900e+11_eps2` | 2.087e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I2.900e+11_eps4` | 2.132e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I4.101e+11` | 1.865e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I4.101e+11_eps1` | 1.976e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I4.101e+11_eps2` | 2.043e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I4.101e+11_eps4` | 2.087e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I5.800e+11` | 1.843e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I5.800e+11_eps1` | 1.91e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I5.800e+11_eps2` | 2.043e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I5.800e+11_eps4` | 2.021e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I8.202e+11` | 1.887e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I8.202e+11_eps1` | 1.865e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I8.202e+11_eps2` | 2.065e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I8.202e+11_eps4` | 2.109e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I1.160e+12` | 1.887e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I1.160e+12_eps1` | 1.843e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I1.160e+12_eps2` | 1.843e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I1.160e+12_eps4` | 1.954e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I1.640e+12` | 1.821e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I1.640e+12_eps1` | 1.621e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I1.640e+12_eps2` | 1.865e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I1.640e+12_eps4` | 1.932e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I2.320e+12` | 1.821e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I2.320e+12_eps1` | 1.421e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I2.320e+12_eps2` | 1.688e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I2.320e+12_eps4` | 1.799e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I3.281e+12` | 1.799e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I3.281e+12_eps1` | 1.266e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I3.281e+12_eps2` | 1.421e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I3.281e+12_eps4` | 1.643e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I4.640e+12` | 1.843e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I4.640e+12_eps1` | 1.021e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I4.640e+12_eps2` | 1.288e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I4.640e+12_eps4` | 1.465e-14 | <= 1e-8 | PASS |
| `pb8/hbn_plain_trace_I6.562e+12` | 1.799e-14 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I6.562e+12_eps1` | 8.438e-15 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I6.562e+12_eps2` | 9.992e-15 | <= 1e-8 | PASS |
| `pb8/hbn_excitonic_trace_I6.562e+12_eps4` | 1.155e-14 | <= 1e-8 | PASS |
| `pb8/h2_norm_R1.6_th0` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.6_th10` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.6_th20` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.6_th30` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.6_th40` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.8_th0` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.8_th10` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.8_th20` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.8_th30` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R1.8_th40` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2_th0` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2_th10` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2_th20` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2_th30` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2_th40` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.2_th0` | 0.9998 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.2_th10` | 0.9998 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.2_th20` | 0.9998 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.2_th30` | 0.9998 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.2_th40` | 0.9999 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.4_th0` | 0.9996 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.4_th10` | 0.9996 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.4_th20` | 0.9997 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.4_th30` | 0.9997 | <= 1 (absorbed norm only) | PASS |
| `pb8/h2_norm_R2.4_th40` | 0.9998 | <= 1 (absorbed norm only) | PASS |

125 of 127 checks pass

## Open issues — to investigate later (for Phase C)
1. **Library bug 1: Hartree–Fock Poisson kernel overflow.** In `ultrafastq/manybody/hartree_fock.py:343`, the line `self._ker[k] = ... + np.outer(self.r**k, self.r**k) / self.R ** (2 * k + 1)` uses `self.R` as a Python float (R = r_max = 250 a.u. for PB-1). That raises `OverflowError: (34, 'Numerical result out of range')` for k ≥ 64. The exchange needs k up to l_max + 2, so it fails for l_max 120/150 (PB-1) and for PB-2's l_max partner at x = 0.5. A fix would form the ratio as (r/R)^k · (r/R)^k / R, or compute in log space or numpy float arrays with scaling. Effect: 7 tasks without output. The cells `tdcis-xenon-hhg-enhancement` and `tdcis-xenon-hhg-rmt` stay incomplete, and so does `tdcis-argon-channels` (missing l_max partner). The strong-field RMT runs were not attempted. Not patched (no library edits in Phase B).
2. **Library bug 2: RMT reader rejects RMT's mid-step field.** `external_outputs.rmt_absorption_cross_section`, called from `families/pb1.py::_external`, requires `EField.<suffix>` and `expec_z_all.<suffix>` on the same time samples. RMT (commit b8090be, `source/modules/io_files.f90` l. 276) writes the field at t + Δt/2 and the dipole at t. The reader raises `ValueError('the dipole and the field are not on the same time samples')`, and the whole pb1 merge fails. The 6 weak runs are held unmodified in `results_phase_b/external_held/rmt/`. Once the reader accepts the mid-step field (interpolate, or use the library pulse at the dipole times; the operator diagnostic shows a difference ≤ 0.02 eV), move them back with `mv results_phase_b/external_held/rmt/* results_phase_b/external/rmt/` and rerun the merge. Cells C2/C3 (`tdcis-xenon-4d-rmt`, `tdcis-xenon-giant-resonance-rmt`) would then be scored. The diagnostic numbers lie within their tolerances.
3. **`pb6/norm_at_most_one` (stop check) fails by round-off.** The norm is 1 + 1.1–1.4e-12 in all 6 attoclock runs, against the 1e-12 tolerance. It looks like accumulated round-off of a long 4-thread propagation (the segment identity holds to 8e-15). Rerunning cannot change it. Phase C should decide whether the tolerance should scale with the step count. The cell is documented and its numbers are unaffected.
4. **`pb7/norm_and_depletion` (stop check) fails on depletion.** 12 node files at I = 3.55, 3.77 and 4.0e14 W/cm² (all CEPs, plus the dt/l_max partners at 4e14) have a ground-state depletion of 0.709–0.804, against the < 0.7 criterion stated for "hydrogen below its saturation intensity, 4.8e14 W/cm²". The table grid reaches into strong depletion for this pulse. This is a task-design or criterion issue, not something a rerun can fix. The failed check makes `response-table-3d` inconsistent, although its held-out quantile (0.76) would pass.
5. **The 256-rank RMT strong-field calibrations gave no step output** (15794983 and 15795272, 310.5 core-h). This was not diagnosed. It is only needed once bug 1 is fixed.
6. **Luna.jl's own rtol partner at c10_40fs.** It moves dI by 1.19e-3, more than a quarter of the C10 tolerance. The C10 Luna-vs-library gap (~1.7e-3) is of the same size as Luna's rtol sensitivity. A tighter Luna rtol, or a different C10 tolerance, is a Phase C question. Settings were not tuned (rule 6).

Optional extensions were postponed to a later run (user decision 2026-10-19).

## Returned files
- **The delivery zip** `~/ultrafastQ_phaseB_results.zip` (25.2 MB, compact) contains:
  - `report_phase_b.md` and `summary_phase_b.json` (plus the pre-final `summary_phase_b.json.merge15890669`);
  - `task_costs_phase_b_measured.tsv`, `tasks/` (task lists with `.orig` files and their changed versions, `resub_*`), `commands_phase_b.log` and `core_hours_phase_b.tsv`;
  - the logs of the failed tasks (`logs/uq_pb_cal_pb1-15794259.out`, `logs/uq_pb_15797685_6.out`), the timed-out attempts' logs, the merge logs and the calibration logs;
  - the drivers, inputs and logs of the independent codes (text only): `external_build/rmt` (scripts, `commands_rmt.log`, `rmt_weak_check.json`), `external_build/luna`, `external_build/etraj`;
  - the RMT held runs' small metadata and text output (no large binaries);
  - the small results: `.npz`/`.json` of pb1 (no field files), pb2 (non-record), pb3, pb7 and pb8; the eTraj.jl maps `ctmc3d/base.h5` and `scts2d/{base,half}.h5`; Luna's `luna_run.json` and drivers.
  - Left out for size, but in the full tarball: the pb4, pb5 and pb6 outputs, Luna `output.h5`, eTraj.jl `ctmc3d/half`, `qtmc3d` and `scts3d`, and the RMT binaries. See `README_DELIVERY.txt` in the zip (25.2 MB).
- **The full tarball** stays on scratch: `/scratch/user/ufq_pB/ultrafastQ_phaseB_results_full.tar.gz`. It holds every `.npz`/`.json` output and the independent codes' output directories under `results_phase_b/external/` (Luna output.h5 files included), with no `*_record.npz` and no file over 500 MB. The full `results_phase_b/` and `external_held/` trees stay in `/scratch/user/ufq_pB` too.
- **Surface records kept on the cluster** until the user confirms the integration. There are 14 files, 933 MB in total:
  - `results_phase_b/pb2/ar_x0.35_full_base_record.npz`: 80.1 MB
  - `results_phase_b/pb2/ar_x0.35_intra_base_record.npz`: 80.4 MB
  - `results_phase_b/pb2/ar_x0.5_full_base_record.npz`: 130.4 MB
  - `results_phase_b/pb2/ar_x0.5_full_post_record.npz`: 184.6 MB
  - `results_phase_b/pb2/ar_x0.5_intra_base_record.npz`: 130.7 MB
  - `results_phase_b/pb2/ar_x0.7_full_base_record.npz`: 130.7 MB
  - `results_phase_b/pb2/ar_x0.7_intra_base_record.npz`: 131.0 MB
  - `results_phase_b/pb5/tdse_field_l100_R100_dt0.025_record.npz`: 25.9 MB
  - `results_phase_b/pb5/tdse_field_l100_R100_dt0.05_record.npz`: 13.6 MB
  - `results_phase_b/pb5/tdse_field_l100_R130_dt0.05_record.npz`: 13.5 MB
  - `results_phase_b/pb5/tdse_field_l100_R70_dt0.05_record.npz`: 13.8 MB
  - `results_phase_b/pb5/tdse_field_l150_R100_dt0.05_record.npz`: 19.9 MB
  - `results_phase_b/pb5/tdse_field_l60_R100_dt0.05_record.npz`: 8.5 MB
  - `results_phase_b/pb5/tdse_vector_l100_R100_dt0.05_record.npz`: 14.1 MB
