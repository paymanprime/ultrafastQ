# ultrafastQ cluster round 10, supplement: results

- Library: 2.22.0 (`ultrafastq.__version__` as printed by the environment check, job 15794062: `ultrafastq 2.22.0 OK`, library features OK, all 11 smoke tasks and the merge OK)
- NumPy, numba, Python: NumPy 2.5.4, numba 0.68.0, Python 3.12 (anaconda3/2024.10)
- Directory, virtual environment: `/scratch/user/ufq_r10s/cluster_bundle_round10_supp`, `venv10s` (S6 level 2 and workflows: separate `venv10s_l2`, see S6)
- Submission dates (priority 1, priority 2), throttle (if any): both 2026-10-18 22:27 (after the S3 calibration ended); no throttle (no account limits). Safety resubmissions 2026-10-19 22:45 (all found their tasks complete). Remerge with S7's Qprop runs in place 2026-10-22 (job 16046349 cancelled after >30 min pending; the 27 s merge was run on the login node, nice 19).
- Total core-hours (`sacct`, CPUTimeRAW): **796.1 core-h** (arrays 707.5, calibrations 9.1, environment check 0.07, S6 level 2 56.6, S6 workflows 1.5, S7 Qprop 21.1, merges 0.1). Estimate was ~1324 (arrays) + ~40 (S6) + ~32 (Qprop).
- Round 10's stage B at the time of each submission and of the last merge: stage B had finished before this supplement started (round 10's directory had been deleted 2026-10-17 after its final delivery). Its outputs were restored read-only from the delivered `results_round10.tar.xz` into `/scratch/user/ufq_r10s/round10_restored/cluster_bundle_round10` (B3: 512 shot JSONs = replicas 5-8 complete; B4: 6 pair npz) and passed as `--round10` to every merge.
- S1's records (`tasks/s1_records.json`): **none of round 10's records were reused** (`S1_reused: []`): round 10's surface records (`r10_3b/f2.8_*_R20.npz.split/prop.npz`) were deleted with round 10's directory and are not in the delivered archive. All 5 shots were propagated again (f2.8_l200_R20, f2.8_l300_R20, f1.4_l300_R20, f1.4_l300_R30, f2.8_l400_R20).

## Calibration (prompt, step 2)

| Task | Estimate (h) | Measured (h) | Ratio |
|---|---|---|---|
| s1_prop f2.8_l300_R20 (calibrated 1 h, job 15794246) | 20.58 | no checkpoint within 1 h; full run in array 8.94 | 0.43 |
| s2 x0.8_m0_lmax, l_max 200 (1 h, job 15794247, then resumed in the array) | 17.37 | 1.0 + 10.3 = 11.31 | 0.65 |
| s5 a28_s1 (1 h, job 15794248) | 30.17 | no progress output within 1 h; full run in array 9.25 | 0.31 |
| s3 strongest shot ens_Xe_r2_x0.5_k24_m0 (to completion, job 15794249) | 6.70 | 6.14 | 0.92 |

## Checks while running (prompt, Section 5)

| Check | Outcome | Numbers |
|---|---|---|
| S1: `prop.json` and `prop.npz` of every shot; one `time_stride` per shot | PASS | 5/5 shots with prop.json + prop.npz (1.16-3.06 GB); `time_strides` = [1] for every shot |
| S1: `round10_overlap_max_abs_log10` of the two reused shots ≤ 0.01 | NOT APPLICABLE | no round-10 records survived (0 reused), so no overlap measure exists |
| S2: total yields at most 1 (base runs); a resumed task completed | PASS | yields 0.017-0.391 (base), max 0.429 (x0.8 R80); x0.8_m0_lmax resumed from its calibration checkpoint at output sample 1760 and completed; no other task timed out |
| S3: all 192 tasks complete | PASS | 192/192 (both means: 48 shots x 2 channels, complete) |
| S4, S5: every task complete; S5's seed-0 tasks with `exact` and `driver` | PASS | S4 6/6, S5 8/8; a20_s0 and a28_s0 carry `exact` and `driver` |
| S7: every native run with `norm_final` ≤ 1 and `depletion` < 0.5; both Qprop runs copied into `results_round10_supp/s7/qprop/` | PASS (native) / DEVIATION (Qprop) | He l312: norm 0.99998, depl 2.9e-5; Ar l150: 0.99975, 3.6e-4; Ar dt: 0.99975, 3.6e-4. Qprop runs copied 2026-10-22 after user approval (SHA-256 identical to the files the merge read in place), see S7 |
| S8: closed-shell yields at most 1 (`check_yields_at_most_one`); a resumed task completed | PASS | yields 0.007-0.325; no S8 task timed out (no resume needed) |
| stage B: the replicas of B3 and the pairs of B4 returned | PASS | B3 4/4 replicas (5-8, 512 shots), B4 6/6 pairs |

## The checks of the merge (`summary_round10_supp.json`), as stated in `cluster_round10_supp.md`

| Family | Check | Value | Outcome |
|---|---|---|---|
| S1 | `check_growth_within_the_model_term`, `check_converged` | 2.8 I_sat end not found on the grid to 34 Up (largest drop 1.80-1.84 decades < 2.5) -> growth not evaluable; `check_converged` False (R = 30 at 1.4 I_sat: end not found, median +0.64 decades) | FAIL / undecided |
| S2 | `check_plateau_end_within_6pct`, `check_sfa_within_6pct`, `check_converged`, `check_yields_at_most_one` | law: -3.4, -5.5, -7.6, -7.9, -7.9 % at x = 0.35-0.8; SFA: -0.8, -5.2, -7.0, -7.2, -6.9 %; partners: end ≤ 1.2 %, height ≤ 6.5 %; yields ≤ 0.43 | False, False, True, True |
| S3 | `check_certified`, `check_c_in_the_band` | level 39.62 (replica 1: 38.56), spread 1.06 orders; c = 1.478 (replica 1: 1.419) | False (marginal), True |
| S4 | `check_tdse1d_c_within_0p1_of_the_derived`; the 1000-cycle c | 1D median c 1.209 [1.203, 1.216] vs derived 1.206; peak envelope 1.017 [1.004, 1.029] vs 1.054. 1000 cycles W = 60: ADK 1.199 (peak env. 1.224, -0.025); PPT 1.611 (peak env. 1.444, +0.167) | True; documented |
| S5 | `check_not_larger_at_784_photons`, `check_h3_h5_within_10pct` | rel. deviation H3/H5/H7/H9 at 784 photons 0.006/0.049/0.155/2.04 vs 196 photons 0.013/0.068/0.080/0.145 (stat. error NaN -> 0) | False, True |
| S7 | `usable` of He1600_3.00e+14 and Ar1600_8.00e+13 (partners and Qprop, dB); the cell `qrs-3d-harmonics` with `n_usable` | He: partner l_max 312 0.89 dB (≤ 1), Qprop l_max 250 0.94 dB (≤ 1) -> usable True, QRS rms 4.03 dB; Ar: partners l_max 150 0.10 dB, dt/2 0.04 dB (converged), Qprop l_max 150 1.13 dB (> 1) -> usable False; cell inconsistent, worst 4.57 dB > 3 dB, n_usable 7 | He usable, Ar not; cell inconsistent |
| S8 | the cell `qrs-3d-photoelectron-plateau-coulomb` (status, `value_log10`), `convergence_R80`; `cut10` | cut-20 over SFA x QRS 8.58, 7.04, 5.53 at x = 0.35/0.5/0.7 (worst log10 0.934 > 0.477); R80 change -0.05 %, -0.63 %; cut10 19.7, 9.2, 6.7 (not within factor 3) | inconsistent (decided: converged) |
| stage B | B3: `check_certified` (eight replicas); B4: `certified` of each pair | B3 levels 88.2-93.8 (spread 5.56 orders), c 1.21-1.32 -> False; B4: dt4 5.93e14 certified True (end change 0); lmax15 5.93e14 False (end change +0.125); the 4 pairs at 1.16e15 and 2.5e15 have capped ends -> no `certified` | False; 1/6 certified, 1/6 not, 4/6 undecided (capped) |

## S1. Hydrogen's depleted single-shot end in 3D

All 5 shots propagated again (no round-10 record left) and their tSURFF axis spectra completed in 25 chunks.
At 2.8 I_sat (l_max 200/300/400, R = 20) the energy grid now reaches 100 a.u. = 34 Up, but the axis spectrum falls only
1.80 / 1.84 / 1.79 decades below its 5-8 Up median (-6.25 in log10) anywhere on that grid, so the end (2.5 decades
below) is still not reached: `end` = NaN for all three. The medians agree to 0.003 decades across l_max 200-400, so
the spectrum itself is converged in l_max; only the end criterion is not met. At 1.4 I_sat (l_max 300) R = 20 gives
an end of 26.66 a.u. = 18.1 Up (round 10, l_max 150: 17.30 a.u.); R = 30 gives no end (drop 1.95 decades) and its
5-8 Up median lies **0.64 decades above** R = 20's, the same offset round 10 found at l_max 150. So l_max is not the
cause of the R = 20/30 difference. `check_converged` False; growth check not evaluable. Depletion 0.990 (1.4 I_sat),
0.9997 (2.8 I_sat).

## S2. Argon photoelectrons in 3D

All 30 tasks complete, absorber at 120-160 a.u. (≥ 2.5 E0/ω² beyond the surface). Plateau end (Up) base / law:
x0.35 10.59/10.96 (-3.4 %), x0.5 10.09/10.68 (-5.5 %), x0.6 9.76/10.56 (-7.6 %), x0.7 9.66/10.48 (-7.9 %),
x0.8 9.60/10.43 (-7.9 %). Against the SFA with p-shell depletion: -0.8, -5.2, -7.0, -7.2, -6.9 %. Both checks fail at
x ≥ 0.6 by 1-2 points. Converged: the R = 80 partner moves the end by ≤ 1.25 % and the height by ≤ 6.5 %; the
l_max 200 partner reproduces the base to 0 % end / < 1e-4 height. Round 10's anomalously low ends at x0.7/0.8
(7.83, 7.41 Up on the base grid) are gone: they were the absorber fault. Yields 0.017-0.43.

## S3. Xenon in 3D, replica 2

192/192 tasks. Ends: x0.35 38.00 [37.12, 39.37] (28 ok, 20 undefined shots, ESS 36.9); x0.5 41.25 [40.12, 42.27]
(25 ok, 2 floor, 21 undefined, ESS 37.5). Level 39.62 vs replica 1 38.56: spread 1.06 orders, just over the one-order
certification limit -> `check_certified` False (marginal). c = 1.478 (replica 1: 1.419), inside the 1.1-1.8 band.

## S4. The 1D TDSE and the 1000-cycle points

1D TDSE with I_sat at 90 % depletion (2.26e14 W/cm²): median c 1.209 [1.203, 1.216] vs 2.22.0's derived 1.206
(PASS within 0.1); peak envelope 1.017 [1.004, 1.029] vs 1.054. 1000-cycle points, dense median W = 60: ADK
c 1.199 (peak envelope 1.224; diff -0.025), PPT c 1.611 (peak envelope 1.444; diff +0.167).

## S5. The expansion routes at fixed field

8/8 tasks (α0 = 20, 28; coupling 0.0105, 0.0075; field 0.0709 a.u. = that of α0 = 14). Driver photon number
conserved to 8e-6 (α0 20) and 4e-6 (α0 28), norm 0.9997. Relative deviation of the order-2 Wigner route, last chunk,
H3/H5/H7/H9: α0 = 14 (round 9) 0.013/0.068/0.080/0.145; α0 = 20 0.009/0.021/0.052/0.82; α0 = 28 0.006/0.049/0.155/2.04.
H3-H5 within 10 % (PASS), but H7 and H9 grow with the photon number -> `check_not_larger_at_784_photons` False. The
merge's `relative_stat_error` is NaN for every order (four seeds), so the "2x stat. error" allowance was taken as 0
(see Open issues).

## S6. Containers, level 2 and the workflows

- Container: wheel `ultrafastq-2.22.0-py3-none-any.whl` built; `apptainer build` of `apptainer/ultrafastq-local.def`
  succeeded, image sha256 `e5f0d87781da095ee2796c53fcf59ac9fd60cad990e134dfd41de1a138a1c128`; `ultrafastq version`
  prints 2.22.0. **Smoke records FAIL** inside the image: `ImportError _aniso_numba` from `ultrafastq.tdse3d.molecular`
  (the .def installs the wheel without the `[perf]` extra, so numba is absent). Library issue, not patched.
- Level 2 (job 15798407, 1 node 32 cores, 1 h 46 min, 56.6 core-h; separate venv `venv10s_l2` so the arrays' venv was
  untouched): 76 steps: 52 reproduced, 15 differ, 5 failed, 2 skipped (need jax), 2 other; exit 1. The 5 failed rules
  (validation_suite, phase_b_orbits, phase_a_engines, round8_analysis, phase_b_qrs_molecular) fail with
  FileNotFoundError on inputs produced by other rules, consistent with the reported rule-ordering problems ("reads
  the outputs of rule X but does not run after it"); gen_numbers.py: 'pytest --collect-only produced no count'.
  Library issue, not patched.
- Workflows (`profiles/della/config.yaml`: account set to ACCOUNT, `.orig` kept): clamp_scan 136/136 jobs, exit 0,
  accepts H_800_8c_M1_adk; ingest: unchanged, max rel. diff 0.0 (PASS). trajectory_scan exit 1: rule `accept` of
  M4_adk_x0.35_n384_s0 rejected 3x: /end 65.47 vs reference 68.97 (rel 5.1 %), /ionization 0.1752 vs 0.1727
  (1.4 %). Every node job was its own SLURM job (1 CPU each); no multi-job group formed. sacct of 139 jobs:
  136 COMPLETED, 3 FAILED (the accept retries).

## S7. Phase A's two harmonic configurations (PA-2)

Native runs (Phase A's worker, this round's arrays): He1600_3.00e+14_l312 (l_max 312, dr 0.1, dt 0.03; norm_final
0.99998, depletion 2.9e-5), Ar1600_8.00e+13_l150 (l_max 150, dt 0.05; 0.99975, 3.6e-4), Ar1600_8.00e+13_dt (l_max 120,
dt 0.025; 0.99975, 3.6e-4). Bases are Phase A's runs (`reference/phase_a`).

**Qprop runs — merged in place, then copied (user approved 2026-10-22).** Jobs 15794293 (He) and 15794294 (Ar), Phase A's driver
(`qprop/pa2_qprop.py`, Qprop 3.2 + `qprop/pa2_driver`, venvPA), in Phase A's directory:
`sbatch -J uq_s7_qprop -c 1 --mem=6G -t 24:00:00 --export=ALL,ARGS='--atom He --wavelength 1600 --intensity 3.0e14 --dt-factor 0.5 --lmax-factor 1.25 --tag lmax' ops_qprop.sbatch` (Ar: `--atom Ar --intensity 0.8e14`).
Both exit 0 (He 11 h 30 min on node-1, Ar 9 h 35 min on node-2). The merge read them read-only where they were written; after the user approved (2026-10-22) they were copied into
`results_round10_supp/s7/qprop/` (Phase A's originals untouched; SHA-256 identical, so the merge result is unchanged):

| File (in `/scratch/user/ufq_pA/phase_a_cluster_bundle/results_phase_a/pa2_qprop/`) | SHA-256 | E_init | grid (meta) | norm_final, depletion |
|---|---|---|---|---|
| `He1600_3.00e+14_lmax.npz` | `7d6bf1d52e2390909b1c30273d625229f6087a8f25a539f43ca5da2519b7675e` | -0.903833 (Ip 0.9036) | l_max 250, dr 0.05, dt 0.015, r_abs 341.5, r_max 491.5 | 0.99998, 2.9e-5 |
| `Ar1600_8.00e+13_lmax.npz` | `58035d1269f8f987d22535ab12957b1d83e915a4a1adbaf531542cb3eeacc97e` | -0.580087 (Ip 0.5792) | l_max 150, dr 0.0125, dt 0.025, r_abs 176.3, r_max 276.3 | 0.99975, 3.6e-4 |

`meta` records l_max 250 / 150 and dt 0.015 / 0.025, as the prompt requires. The copies have the same SHA-256;
the originals were not modified.

| Configuration | partner(s) rms dB | converged | Qprop vs native rms dB | usable | QRS rms dB (SFA) | Qprop change from Phase A run | Phase A |
|---|---|---|---|---|---|---|---|
| He 1600 nm 3e14 | l_max 312: 0.89 | True | 0.94 | **True** | 4.03 (4.46) | 0.57 dB | partner 1.21 dB, not usable |
| Ar 1600 nm 0.8e14 | l_max 150: 0.10; dt/2: 0.04 | True | 1.13 | **False** | 4.16 (6.89) | 0.09 dB | not usable (Qprop 1.10 dB) |

Argon's Cooper minimum: H53 in both 3D/SFA and the QRS factor. Cell `qrs-3d-harmonics`: **inconsistent** (complete),
7 usable configurations (Phase A's six + He1600_3e14), QRS rms 3.42-4.57 dB, worst 4.57 > 3 dB, as the brief expected.

## S8. Argon's plateau with the Coulomb tail on S2's grid (PA-3)

22/22 tasks. Axis plateau (4-8 Up / 0-2 Up, closed shell) over SFA x QRS:

| x | full | cut 40 | cut 20 | cut 20, R = 80 | cut 10 | Phase A cut 20 |
|---|---|---|---|---|---|---|
| 0.35 | 10.24 | 9.17 | 8.58 | - | 19.66 | 16.5 |
| 0.5 | 5.81 | 4.52 | 7.04 | 7.04 | 9.21 | 7.03 |
| 0.7 | 5.22 | 4.29 | 5.53 | 5.50 | 6.69 | 7.79 |

Cell `qrs-3d-photoelectron-plateau-coulomb`: **inconsistent**, value log10 0.934 (factor 8.6 at x = 0.35) against
the tolerance 0.477 (factor 3); Phase A 1.218. Decided: the R = 80 partners move the cut-20 measure by -0.05 % and
-0.63 % (≤ 20 %). The corrected grid lowers the x = 0.35 and 0.7 measures (to 0.52 and 0.71 of Phase A's) and leaves
x = 0.5 unchanged (1.00). The cut at 10 a.u. is not within a factor 3 either (19.7, 9.2, 6.7): per the brief, the
factor lies in the SFA's returning electrons, not in the potential beyond 5-10 a.u. Full over cut 40/20/10:
1.12/1.19/0.52 (x0.35), 1.29/0.83/0.63 (x0.5), 1.22/0.94/0.78 (x0.7). Yields ≤ 0.33.

## Round 10's stage B (B3, B4)

B3 (R8-7 replicas 5-8, 512 shots, all complete): levels 91.06, 89.44, 90.00, 91.37; c 1.268, 1.245, 1.253, 1.273.
With replicas 1-4 (89.50, 88.19, 93.75, 88.25): spread over eight replicas 5.56 orders -> `check_certified` False;
c of all eight 1.21-1.32. B4 (R9-1 finer pairs): at 5.93e14 W/cm² the dt/4 pair keeps the end (89.25, change 0,
certified True), the l_max-15 pair moves it by +0.125 (certified False per the merge's rule); at 1.16e15 and 2.5e15
both partners have capped ends (235, 447) while the base is ok (150.75) or floor (447) -> no `certified` value.

## Failures and their causes

- **No task failed.** 291/291 task outputs present; all 362 array/merge job records COMPLETED with exit 0; no logs
  with tracebacks; nothing to rerun.
- S6 command failures (library issues, not rerunnable): container smoke ImportError; level 2 5 failed / 15 differing
  rules; trajectory_scan accept rejection (3 FAILED SLURM jobs). See S6 and Open issues.

## Operational changes (with the `.orig` files)

- `ultrafastq/profiles/della/config.yaml`: `slurm_account=ACCOUNT` filled in (`.orig` kept; both in the zip).
- S1: no round-10 records (round 10's dir deleted 2026-10-17) -> 5 shots re-propagated; stage B restored read-only
  from the delivered archive and used as `--round10`.
- Calibrations of s1prop and s5 ran 1 h only (no checkpoint/progress -> no rate); P1/P2 submitted after the S3
  calibration ended (its output exists, so the array line skipped itself).
- p1 s1prop 15806378, p1 long 15806381, p2 s1prop 15806384: `scontrol update TimeLimit=1-06:00:00` to fit before the
  Oct 20 maintenance; p2 long 15806387 kept 72 h. Safety resubmissions 15891094-15891098 (afterany, full limits) and
  final merge 15891099: all tasks were already complete, so they skipped (~0.04 core-h).
- S6 in a separate venv `venv10s_l2` (level-2 extras would have reinstalled ultrafastq into the arrays' venv).
- **S7 Qprop read in place for the merge, then copied** into `results_round10_supp/s7/qprop/` after user approval (2026-10-22; identical SHA-256). The merge was rerun by
  `ops_merge_qprop_inplace.py` (sbatch 16046349 was cancelled while pending; the same 27 s merge ran on the login node, `logs/uq_r10s_merge_qp_login.out`): it imports `merge_round10_supp.py`
  unchanged and points `S7_CONFIGS`' two Qprop entries at the files in Phase A's directory (read-only). The summary
  before it is kept as `summary_round10_supp_without_qprop.json`.

## Runtimes per family and class against the estimates

| Family | Class | Tasks | Estimate (h) | Measured (h) | Ratio | Longest task (h) |
|---|---|---|---|---|---|---|
| S1 | p1 s1prop | 4 | 52.0 | 19.2 | 0.37 | 8.94 |
| S1 | p2 s1prop | 1 | 27.4 | 11.7 | 0.43 | 11.71 |
| S1 | p1 s1axis | 16 | 42.4 | 39.8 | 0.94 | 3.02 |
| S1 | p2 s1axis | 9 | 26.6 | 25.7 | 0.96 | 3.29 |
| S2 | p1 medium | 6 | 40.7 | 29.8 | 0.73 | 5.68 |
| S2 | p1 long | 24 | 346.0 | 182.8 | 0.53 | 11.16 |
| S3 | p1 short | 190 | 87.6 | 41.0 | 0.47 | 2.37 |
| S3 | p1 medium | 2 | 13.4 | 6.2 (calibration) | 0.46 | 6.17 |
| S4 | p1 long | 2 | 18.0 | 12.3 | 0.68 | 7.65 |
| S4 | p2 long | 4 | 190.0 | 88.0 | 0.46 | 27.61 |
| S5 | p2 long | 8 | 229.2 | 89.1 | 0.39 | 16.55 |
| S7 | p2 short | 2 | 3.1 | 1.8 | 0.59 | 1.02 |
| S7 | p2 medium | 1 | 7.2 | 4.7 | 0.65 | 4.68 |
| S8 | p1 medium | 4 | 23.8 | 20.2 | 0.85 | 5.56 |
| S8 | p1 long | 12 | 154.8 | 92.7 | 0.60 | 8.79 |
| S8 | p2 medium | 2 | 11.9 | 9.3 | 0.79 | 4.98 |
| S8 | p2 long | 4 | 50.4 | 33.1 | 0.66 | 8.42 |

Per-task table: `task_costs_round10_supp_measured.tsv` (columns of `tasks/task_costs_tasks_round10_supp.tsv` plus
`measured_hours`, `status`, `attempts`, `log`; the 1 h calibrations of s1prop and s5 that wrote nothing are only in
the per-job core-hours).

### Core-hours per job (`sacct`, CPUTimeRAW)

| Job | What | Core-h |
|---|---|---|
| 15794062 | environment check | 0.07 |
| 15794246 / 47 / 48 / 49 | calibrations s1prop / s2 / s5 / s3 | 1.00 / 1.00 / 1.00 / 6.14 |
| 15794293 / 15794294 | S7 Qprop He / Ar (Phase A dir) | 11.51 / 9.59 |
| 15798407 | S6 level 2 (32 cores) | 56.60 |
| 139 workflow jobs | S6 clamp/trajectory | 1.54 |
| 15806378 / 79 / 80 / 81 / 82 | p1 s1prop / short / medium / long / s1axis | 19.15 / 41.04 / 56.22 / 287.85 / 39.75 |
| 15806384 / 85 / 86 / 87 / 88 | p2 s1prop / short / medium / long / s1axis | 11.71 / 1.81 / 14.01 / 210.23 / 25.67 |
| 15891094-15891098 | safety resubmissions (all skipped) | 0.04 |
| 15806383, 15806389, 15891099 | merges (+ login-node remerge, 27 s) | 0.11 |
| **Total** | | **796.1** |

## Surface records kept on the cluster (not in the zip)

In `results_round10_supp/`: `s1/*/prop.npz` (f1.4_l300_R20 1.16 GB, f1.4_l300_R30 1.16 GB, f2.8_l200_R20 1.54 GB,
f2.8_l300_R20 2.30 GB, f2.8_l400_R20 3.06 GB; 9.22 GB), `s2/*_record.npz` and `s8/*_record.npz` (52 files, 5.61 GB).
Kept until the user confirms the integration.

## Open issues — to investigate later

1. **S1: 2.8 I_sat end still not reached** on the 100 a.u. (34 Up) grid: the axis spectrum drops at most 1.84 decades
   below its 5-8 Up median, so the 2.5-decade criterion never triggers. Either the criterion or the spectrum's high-energy
   floor (depleted shot) needs a decision; rerunning cannot fix it.
2. **S1: R = 20 vs R = 30 difference at 1.4 I_sat persists at l_max 300** (median +0.64 decades, same as round 10 at
   l_max 150); not an l_max effect. Cause undetermined.
3. **S2: plateau end 7-8 % below the law and the SFA at x = 0.6-0.8** although converged (partners ≤ 1.25 %).
4. **S5: order-2 Wigner route not converging at H7/H9 at fixed field** (H9 deviation 0.145 -> 2.04); and the merge's
   `relative_stat_error` is NaN for every order with four seeds, so the statistical allowance was 0 — merge/library
   issue to check.
5. **S3: replica spread 1.06 orders**, just above the one-order certification limit; B3's eight replicas spread 5.56.
6. **S6 container**: `apptainer/ultrafastq-local.def` installs the wheel without `[perf]` -> numba missing ->
   ImportError `_aniso_numba` in the smoke records (library issue, not patched).
7. **S6 level 2**: 5 failed rules (missing inputs from rule ordering), 15 differing rules, gen_numbers.py collect error
   (library issue, not patched).
8. **S6 trajectory_scan**: accept rejects M4_adk_x0.35_n384_s0 (end 65.47 vs 68.97, 5.1 %).
9. **S8 cell inconsistent** on the corrected grid (factor 5.5-8.6 at the cut at 20 a.u.; cut 10 also outside factor 3).
10. **B4**: four pairs at 1.16e15 and 2.5e15 have capped partner ends (undecided); lmax15 at 5.93e14 not certified
    by an end change of 0.125.
11. **S7 Ar 1600 nm 0.8e14 not usable**: native is converged (partners ≤ 0.10 dB) but Qprop at l_max 150 still lies
    1.13 dB from native (Phase A at l_max 120: 1.10 dB; Qprop moved 0.09 dB) -> a code-to-code difference of ~1.1 dB
    that neither l_max nor dt explains.
- **S7's Qprop files: resolved.** Copied into `results_round10_supp/s7/qprop/` after user approval (2026-10-22); SHA-256 identical to the originals.

## Optional extensions postponed to a later run (user decision 2026-10-19)

No optional extensions were run; any optional extension is postponed to a later run.

## Files in `ultrafastQ_round10_supp_results.zip`

This report, `summary_round10_supp.json` (with S7 Qprop and round 10's stage B), `summary_round10_supp_without_qprop.json`,
`task_costs_round10_supp_measured.tsv`, `results_round10_supp.tar.xz` (every .npz/.json output and S6's command outputs,
without the surface records), `tasks/`, `commands_round10_supp.log`, calibration/merge/env/level-2 logs, the S7 Qprop
job logs (from Phase A's `logs/`), `ops_merge_qprop_inplace.{py,sbatch}`, `profiles_della_config.yaml{,.orig}`.
