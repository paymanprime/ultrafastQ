# ultrafastQ cluster round 11: results

- Library: 2.24.0 (`ultrafastq.__version__` as printed by the environment check, job 16102114: ENVIRONMENT OK; Phase B's check under 2.24.0, job 16102208: ENVIRONMENT OK).
- NumPy, numba, h5py, Python: NumPy 2.5.4, numba 0.68.0, h5py 3.16.0, Python 3.12 (module anaconda3/2024.10).
- Directory, virtual environments: `/scratch/user/ufq_r11/cluster_bundle_round11` (`venv11`); `venvPB11` in Phase B's directory `/scratch/user/ufq_pB`; `venv11_l2` (level 2, workflows, build; `[test]` extra added 2026-10-27 for the paper rebuild).
- Submission dates: priority 1 on 2026-10-23 19:52 (sliced short class, last slice 2026-10-24 06:02), priority 2 on 2026-10-23 19:53, R11-1's array 16107058 on 2026-10-23 (resubmission 1 on 2026-10-27 11:37). Throttle: none (`THROTTLE` unset). The short class went in slices of 200 so it stayed under the short QOS's limit of 1000 submitted jobs per user (Section "Operational changes").
- Total core-hours (`sacct`, CPUTimeRAW): **1523.0** (estimate in the brief about 3.2k). By family:

| Family | Jobs | Core-h |
|---|---|---|
| R11-1 (7 TDCIS tasks in `ufq_pB`, 2 submissions each for 6 of them; calibration; env check; merge) | 17 | 651.0 |
| R11-2 (diagnosis 64/128/256 ranks + 1000-step calibration 7.06; production 229.72) | 5 | 236.8 |
| R11-3 (9 Luna.jl runs) | 9 | 0.18 |
| R11-4 (3 propagations + 6 tSURFF chunks) | 9 | 21.4 |
| R11-5 (768 ensemble tasks) | 768 | 313.2 |
| R11-6 (6 reruns) | 6 | 72.1 |
| R11-7 (native 1.0; Qprop 10.71) | 2 | 11.7 |
| R11-8 (106 tasks + 6 interp) | 112 | 82.4 |
| R11-10 (4 exact + 3 routes) | 7 | 4.2 |
| Calibrations (R11-4/5/6/8/10), env check, round merges | 9 | 11.0 |
| R11-9 (level 2 97.48; three paper rebuilds 12.42; 232 workflow jobs 10.27) | 237 | 120.2 |

(Per-job table: `sacct_round11_jobs.txt` (948 jobs) and `results_round11/commands/sacct_workflows_r11.txt` (232 jobs).)

## Calibration (prompt, step 2; R11-1's in Section 4.1)

| Task | Estimate (h) | Measured (h) | Ratio |
|---|---|---|---|
| R11-1 pb1 1690 full base (16102411, 6000 s, checkpoint at step 280 of 23,308 after 4040 s) | 300–400 core-h (Phase B) | 93.5 core-h extrapolated (production: 79.3 h measured over 2 submissions) | 0.23–0.31 (calibration), 0.26 (production) |
| R11-4 `r11_4_prop` f1.4_l300_R30_abs200 (16102236, 1 h) | 4.63 | ~3.5 extrapolated (sample 300 of 1760 at 36 min); production 3.08 | 0.67 |
| R11-5 r9_2 Xe r4 x0.5 k45 m0 (16102237, to completion) | 8.06 | 7.67 | 0.95 |
| R11-6 dt4 2.5e15 (16102238, 1 h) | 20.66 | no progress printed in 1 h; production 32.14 | 1.56 |
| R11-8 bsv_k51 (16102239) | 4.45 | TIMEOUT at my 1:05 calibration limit (operator error: short limit for a medium line); measured in production | — |
| R11-10 routes alpha0 14 box240 (16102240) | 0.36 | 0.104 | 0.29 |

No family went above 2× its estimate except R11-6, at 1.56×. The calibrations' checkpoints were left in place, and the production tasks resumed from them.

## Checks while running (prompt, Section 6)

| Check | Outcome | Numbers |
|---|---|---|
| R11-1: Phase B's environment check OK with 2.24.0; resumed tasks completed; no family error in pb1, pb2 | PASS | env check 16102208 ENVIRONMENT OK (PB-1 and PB-2 smoke tasks); 6 tasks timed out at 72 h and resumed from their checkpoints (logs, e.g. `resuming results_phase_b/pb1/xe1690_full_lmax.npz at step 14080 of 23308`); 7/7 outputs; merge 16562409 `families with errors: none` |
| R11-3: every Luna.jl run complete | PASS | 9/9 `luna_run.json`; merge `luna_rtol*_complete` true for all 9 |
| R11-4: `prop.json` and `prop.npz` of every shot; one `time_stride` per shot; yields at most 1 | PASS | 3/3 prop.json + prop.npz; each shot's two chunks have `time_stride` 1; ionization 0.96596 ≤ 1 for all 3 |
| R11-5: all 768 tasks complete | PASS | 768/768 outputs |
| R11-6: `pts_per_cycle` twice `pts_per_cycle_auto` in every run | PASS | 940 = 2×470 (1.1607e15), 1788 = 2×894 (2.5e15), all 6 runs |
| R11-7: `norm_final` <= 1, `depletion` < 0.5; Qprop's output copied | PASS | native norm_final 0.99978, depletion 3.6e-4; Qprop npz in `results_round11/r11_7/qprop/` (sha256 4d01c358…eb9c5) |
| R11-8: no task failed; six zero-yield shots; `check_interp_reproduces_round9` | PASS | 106/106 + 6/6 interp; bsv k9, k15, k27, k40, k45, k61 `below_threshold` true with yield 0; interp max rel. difference 0.0 |
| R11-9: the container's smoke records without undocumented failures | PASS | 150 checks; undocumented failures: [] |
| R11-10: every exact run's `norm` within 1e-2 of 1 and `n_final` within 1 % of `n_initial`; every route file complete | PASS | norm 0.99932 / 0.99989 / 0.99986 / 0.99968; |Δn|/n ≤ 3.1e-5; 3/3 route files hold P, W12, W16, Q12, Q16 |

No Section 6 check failed, so no family was stopped.

## The checks of the merge (`summary_round11.json`, merge 16562410, 2026-10-31), as stated in `cluster_round11.md`

| Family | Check | Value | Outcome |
|---|---|---|---|
| R11-1 | Phase B's PB-1 and PB-2 cells and checks (`summary_phase_b_round11.json`) | pb2: 10/10 checks pass. pb1: 6 run checks fail (|α₀|² at the end 0.42–0.46 < 0.5); `partner_ecut_1690` 1.51 dB > 1 dB; `partner_lmax_1690` 0.006 dB; weak routes pass; RMT field check 9.3e-9 | pb2 PASS; pb1 FAIL (saturation; ecut partner) → `tdcis-xenon-hhg-enhancement` incomplete; RMT cells incomplete |
| R11-2 | the diagnosis; the run if feasible | steps fine on 64/128/256 ranks; Phase B's hangs = Intel MPI multi-node start-up; production 116,525 steps exit 0 in 6461 s, 229.7 core-h | diagnosis done; run done |
| R11-3 | `uppe-luna-c10` per case; `uppe-luna-envelope-limit` | 1e-10 vs 1e-9 moves dI by 1.7e-4 / 2.3e-4 / 2.7e-4 (> 5e-5 = ¼ of 2e-4) | `uppe-luna-c10` incomplete (all 3 cases); envelope limit consistent (0.011 ≤ 0.15) |
| R11-4 | `check_absorber_was_the_cause`, `check_rule_2p5_suffices` | R30 vs R20 at abs 200: median change 0.643 decade; R30 abs 140 vs abs 200: −7e-8 decade | false; true |
| R11-5 | `check_certified` (replicas 3 and 4), `check_c_in_the_band`; `four_replicas` | levels 39.625 / 39.875 (spread 0.25); c 1.478 / 1.492; four-replica mean 39.53 ± 0.27 (spread 1.31) | true; true |
| R11-6 | each pair's verdict; `round10_remeasured` | 1.1607e15: ends 150.875 (all three) → certified; 2.5e15: base 759.125, lmax15 732.875 (−26.25), dt4 759.75 → not certified; round 10 remeasured: 6 B4 outputs found | certified / not certified; remeasured present |
| R11-7 | `check_codes_agree_within_1db`, `absorber_not_converged` | native vs Qprop rms 1.099 dB; width change native 0.0006 dB, Qprop 0.0003 dB | false (1.10 > 1 dB); false (converged) → verdict "not usable" |
| R11-8 | `check_bsv_end_within_4_of_the_peak_model`, `check_coherent_within_4`, `check_interp_reproduces_round9` | BSV end H55 vs peak model H43 (12 orders; round 9 H51); coherent max |Δ| 56 orders (5 of 24 runs off by > 4); interp 0.0 | false; false; true |
| R11-9 | level 2 (rules reproduced, differing, failed); the workflows' accepts; the trajectory scan | 83 steps: 71 reproduced, 9 differ, 0 failed, 2 skipped (jax); clamp accept H_800_8c_M1_adk true; 96 traj runs, ingest unchanged | see R11-9 (the merge reads 0 rules: schema mismatch, below) |
| R11-10 | `check_the_box_does_not_shape_the_comparison`, `check_routes_at_h3_h5_box240`, `check_a_route_at_h7_h9_box240`, `check_converged_in_the_step`; `verdict` | largest box change 1.02 / 2.49 / 3.87 (tol 0.02); a28 dt/4 change ≤ 3.8e-3 | false; false; false; true; "the routes miss the exact solution" |

## R11-1. Xenon's strong-field TDCIS and PB-2's l_max partner

All seven tasks of `tasks/tasks_round11_pb.txt` ran with release 2.24.0 in `venvPB11`. The Hartree–Fock set-up that stopped Phase B (the OverflowError at `hartree_fock.py:343`) is fixed in 2.23.0+: the calibration got past it. The SHA-256 of Phase B's `families/pb1.py`, `pb2.py`, `phase_b_workers.py` and the check script matched `previous/phase_b_bundle.sha256`.

- Array 16107058 (`--array=0-6 --time=72:00:00 --mem=12G`): task 6 (pb2 x0.5 lmax) COMPLETED in 57.2 h; tasks 0–5 TIMEOUT at 72 h. They resumed from their checkpoints with per-task limits of about 1.25 × the remaining time: 16322793–16322798. All six COMPLETED (21.8 h, 5.0 h, 56.1 h, 29.8 h, 25.2 h, 21.7 h). Task 2 ran close to its limit, so a resume job 16391151 (`afternotok`) was queued. It wasn't needed and was cancelled.
- Measured core-h: 649.3 over the 7 tasks, against Phase B's estimate of 2342.9 (0.28×).
- Merge 16562409: `PHASE_B_FAMILIES=pb1,pb2 python phase_b_workers.py merge results_phase_b summary_phase_b_round11.json`. Phase B's own `summary_phase_b.json` is unchanged.

PB-1 runs (Phase B's run check: norm ≤ 1, |α₀|² at the end ≥ 0.5, Krylov bound ≤ 1e-6):

| Run | |α₀|² end | norm end | Krylov | 5p m=0 hole | 4d m=0 hole | Yield 90–110 eV (v) | Pass |
|---|---|---|---|---|---|---|---|
| 1690 full base | 0.4397 | 0.5331 | 1.06e-7 | 0.0886 | 1.3e-7 | 1.578 | no |
| 1690 intra base | 0.4596 | 0.5509 | 1.07e-7 | 0.0878 | 3.4e-11 | 0.569 | no |
| 1690 full lmax | 0.4393 | 0.5457 | 9.7e-8 | 0.1003 | 1.6e-7 | 1.713 | no |
| 1690 full ecut | 0.4395 | 0.5338 | 1.13e-7 | 0.0892 | 1.5e-7 | 2.846 | no |
| 1800 full base | 0.4223 | 0.5114 | 1.04e-7 | — | — | — | no |
| 1800 intra base | 0.4446 | 0.5287 | 1.07e-7 | — | — | — | no |

- All six fail only on |α₀|² ≥ 0.5: Pabst and Santra's pulse (1.7e14 W/cm²) depletes xenon's ground state to 0.42–0.46 in these runs, i.e. the runs are past the check's saturation threshold. Norm and Krylov pass. This is the physics of the pulse as specified, not a failed run. A rerun can't change it without changing the pulse, which is not allowed (Section 7). It goes to open issues.
- Partners at 1.69 µm: lmax moves the velocity-form yields by 0.006 dB (pass); ecut by 1.51 dB (fail, > 1 dB; the ecut run's 90–110 eV yield is 2.85 against 1.58).
- Cell `tdcis-xenon-hhg-enhancement` (as measured, verdict **incomplete**, "a run check failed (stop and report)"): largest full/intra bin ratio 4.37 at 97.5 eV (within a factor 3.16 of 10); window ratio 90–110 eV 2.78 (> 1); length form 4.37 / 2.78; at 1.8 µm 3.06 / 2.30. The numbers would read consistent, but the merge holds the verdict at incomplete because of the run checks, and the ecut partner alone would make it "documented".
- Weak routes (`weak_route_full`, `weak_route_full_4d`): pass (peak shift 0.0035 / 0.062 eV, FWHM change 0.12 eV).
- PB-2 (argon): all 10 checks pass, including the new `run_x0.5_full_lmax` (yield 0.0582, excitation 0.0660) and `partner_lmax_x0.5` (plateau measure −0.12 %, limit 15 %). `tdcis-argon-channels` and `tdcis-argon-sae-plateau` remain **documented** (the argon-channels cell, incomplete in Phase B, now has all its rows: x0.5 plateau full/intra 0.672, 3s share 7.4e-4).
- Cells C2/C3 (`tdcis-xenon-4d-rmt`, `tdcis-xenon-giant-resonance-rmt`) and `tdcis-xenon-hhg-rmt` stay **incomplete**. The weak-pulse RMT runs that fix the dipole sign are still held in `external_held/rmt/` because of Phase B's open library issue (`external_outputs.rmt_absorption_cross_section` fails on RMT's mid-step field times). Without a sign, the merge doesn't compare R11-2's strong-field run, although that run's field check passes (9.3e-9 of E0).

## R11-2. RMT's strong-field start

Diagnosis (fork, 7.06 core-h; `results_round11/r11_2/`, `r11_2_timings.json`), same box (3064 outer points), RMT b8090be, 100 steps:

| Ranks (nodes) | Job | Launch → banner | Read inner region | Bcast + distribute | First step | Later steps (s/step) | Core-h |
|---|---|---|---|---|---|---|---|
| 64 (1) | 16102663 | ≤ 10 s | 1.63 s | 0.33 s | 0.17 s | 0.101 | 0.44 |
| 128 (1) | 16102765 | ≤ 10 s | 0.90 s | 0.82 s | 0.26 s | 0.040 | 0.96 |
| 256 (2) | 16102766 | ≤ 20 s | 1.10 s | 3.45 s | 0.49 s | 0.024 | 3.06 |

- Every run reached the steps in ≤ 20 s. Phase B's 256-rank calibrations (8 nodes × 32 ranks; 15794983, 15795272) printed nothing at all, so they stalled before RMT's header, in Intel MPI's multi-node start-up. That stall wasn't reproduced on 1–2 nodes. FeGe saw the same hang on Oct 22–23. It isn't RMT's input or set-up.
- 1000-step calibration on 128 ranks (16135598): 0.0452 s/step → 116,525 steps ≈ 1.46 h, ≈ 187 core-h (≪ 20,000).
- Production `xe_hhg_1690nm_3targets` (16355543; after R11-1's 1.69 µm tasks; one genoa node, 128 ranks, launch watchdog): exit 0 in 6461 s (1.79 h), **229.7 core-h**. Run directory `ufq_pB/results_phase_b/external/rmt/xe_hhg_1690nm_3targets/` in Phase B's layout with `run_meta.json`. Phase B's merge of pb1 read it: field check PASS (9.3e-9). The comparison cell is incomplete for the sign reason above.

## R11-3. Luna.jl converged in its tolerance

Driver `run_luna_pb4.jl` SHA-256 bfb9d564…7133 (no record in Phase B's log, so I recorded it here); Luna v0.6.2, Julia 1.10.5 (`external/luna/versions.txt`). 9 single-core jobs 16102263–71, all complete (0.18 core-h).

| Case | Library partner dI | Luna 1e-8 dI | Luna 1e-9 dI | Luna 1e-10 dI | 1e-10 vs 1e-9: I / U / S (dB) | Verdict |
|---|---|---|---|---|---|---|
| c10_20fs | 1.28e-5 | 6.03e-4 | 2.11e-4 | 1.19e-4 | 1.67e-4 / 8.9e-7 / 4.9e-5 | incomplete |
| c10_40fs | 1.62e-5 | 7.11e-4 | 3.05e-4 | 1.36e-4 | 2.26e-4 / 1.0e-6 / 8.4e-4 | incomplete |
| c10_80fs | 1.77e-5 | 7.15e-4 | 3.12e-4 | 1.40e-4 | 2.72e-4 / 1.3e-6 / 9.0e-4 | incomplete |

(dI, U, S are against the library's UPPE; tolerances 2e-4 / 2e-5 / 0.2 dB.)

- `uppe-luna-c10`: **incomplete** in all three cases. Going from rtol 1e-9 to 1e-10 still moves the peak-intensity difference by 1.7–2.7e-4, more than a quarter of its 2e-4 tolerance, so Luna.jl isn't converged in rtol at 1e-9. U and S pass by orders of magnitude. The difference from the library falls with rtol (6e-4 → 3e-4 → 1.2–1.4e-4), and at 1e-10 it is inside the 2e-4 tolerance, but the rule counts the 1e-9 run only when 1e-10 confirms it.
- `uppe-luna-envelope-limit`: **consistent** (|dI(40)/dI(20) − ½| = 0.011; ratios 0.511, 0.699).

## R11-4. The surface question at 1.4 I_sat

Three propagations (16106985; 3.1 h each, est 4.4) and six tSURFF chunks (16106988; 2.0 h each, est 3.4), l_max 300, I = 6.70e14 W/cm² (Up 1.469 a.u.), grid top 45 a.u. (30.6 Up).

| Run | Absorber in quiver amplitudes | End (a.u.) | End/Up | Median 5–8 Up (log10) | Largest drop (decades) | Midpoint end |
|---|---|---|---|---|---|---|
| R20, abs 200 | 4.23 | 26.66 | 18.1 | −5.517 | 2.96 | 16.09 |
| R30, abs 140 | 2.59 | none (floor) | — | −4.874 | 1.95 | 16.31 |
| R30, abs 200 | 4.00 | none (floor) | — | −4.874 | 1.95 | 16.31 |

- `check_absorber_was_the_cause`: **false**. With the absorber at 200 a.u., R = 30 still differs from R = 20 by 0.643 decade (5–8 Up median), above the 0.1 decade limit, and R = 30 has no end (floor). The absorber does not cause S1's surface dependence.
- `check_rule_2p5_suffices`: **true**. R = 30 with the absorber at 140 a.u. (2.5 quiver amplitudes) against 200 a.u.: −7e-8 decade, midpoint end unchanged.
- Against round 10's supplement (absorber 127.6 a.u.): the 200 a.u. runs reproduce it within 5e-6 decade and the same end (26.664).
- Surface records (`s1/*/prop.npz`, 1.1 GB each, 3.3 GB in all) are kept on the cluster and aren't in the returned files (see "Returned files").

## R11-5. Xenon in 3D: replicas 3 and 4

768/768 tasks (746 short + 22 long; 313.2 core-h against 427.8 estimated).

| Replica | x | End | Status | 16–84 % | ESS | Shots ok / capped / floor / undefined |
|---|---|---|---|---|---|---|
| 3 | 0.35 | 38.125 | ok | 37.87–39.14 | 62.8 | 59 / 0 / 5 / 32 |
| 3 | 0.5 | 41.125 | ok | 39.87–42.12 | 71.1 | 62 / 0 / 6 / 28 |
| 4 | 0.35 | 37.875 | ok | 36.12–38.12 | 73.4 | 56 / 1 / 3 / 36 |
| 4 | 0.5 | 41.875 | ok | 40.12–42.12 | 68.9 | 54 / 0 / 9 / 33 |

- Levels: replica 3: 39.625, replica 4: 39.875; spread 0.25 (within one order) → `check_certified` **true**. c = 1.478 / 1.492 (band 1.1–1.8) → `check_c_in_the_band` **true**.
- `four_replicas` (levels 38.5625, 39.625, 39.625, 39.875; weighted by shots): **39.53 ± 0.27**, spread 1.31.
- Calibration line r4 x0.5 k45 m0 ran twice (calibration 16102237 and its array element), with the same atomic output. This was an operational choice so the arrays didn't have to wait.

## R11-6. R9-1's undecided pairs

Six reruns at twice `pts_per_cycle_auto` (16106986/7; 72.1 core-h against 44.0 estimated, 1.6×).

| I (W/cm²) | base end | lmax15 end | dt4 end | Changes (lmax15, dt4) | Verdict |
|---|---|---|---|---|---|
| 1.1607e15 | 150.875 ok | 150.875 ok | 150.875 ok | 0.0, 0.0 | **certified** |
| 2.5000e15 | 759.125 ok | 732.875 ok | 759.75 ok | −26.25, +0.625 | **not certified** |

`round10_remeasured` (round 10's six B4 outputs in the restored directory, read only, remeasured with 2.24.0):

| Output | End as stored (status) | End remeasured 2.24.0 (status) |
|---|---|---|
| dt4 1.1607e15 | 235.0 (capped) | 150.75 (ok) |
| lmax15 1.1607e15 | 235.0 (capped) | 150.875 (ok) |
| dt4 2.5e15 | 447.0 (capped) | 447.0 (floor) |
| lmax15 2.5e15 | 447.0 (capped) | 446.875 (floor) |
| dt4 5.9267e14 | 89.25 (ok) | 89.25 (ok) |
| lmax15 5.9267e14 | 89.375 (ok) | 89.375 (ok) |

Measured at the old output range (top 235/447), round 10's capped pairs read ok (1.16e15) or as a floor (2.5e15). At the doubled range, the 1.16e15 pair agrees exactly with base. At 2.5e15, l_max 15 lowers the end by 26 orders.

## R11-7. Argon at 1600 nm: the absorber

- **Native run** (array priority 2, 16107049; 1.01 h): `round11_workers.py r11_7` with the absorber 200 a.u. wide; meta: l_max 120, dr 0.1, width 200, dt 0.0459 a.u., r_abs 176.34 a.u., 8 cycles. norm_final 0.99978, depletion 3.6e-4, n_c 98.4. Change from the 100 a.u. run: 0.0006 dB.
- **Qprop run** (16102316; 10.71 h wall on one core, est ~12 h): Phase A's driver has no width option, so I wrote a new file, `ufq_pA/.../qprop/pa2_qprop_r11.py`: a copy of `pa2_qprop.py` plus `--width`, which changes only the absorber width. The original is unchanged; the diff is `ops/pa2_qprop_r11.diff`. Command `--atom Ar --wavelength 1600 --intensity 0.8e14 --dt-factor 0.5 --width 200 --tag width200` → `results_phase_a/pa2_qprop/Ar1600_8.00e+13_width200.npz`, copied to `results_round11/r11_7/qprop/` (SHA-256 4d01c3583de0275e26d99aec1e6843d30fd8f2230696d24e35fcecaf776eb9c5). Meta: l_max 120, dr 0.0125, dt 0.025 a.u. (400 samples/cycle), r_abs 176.34 a.u., absorber width 200 a.u. (r_max 376.34), Qprop r^16 amplitude 100; ground-state energy −0.58009 a.u. (library Ip 0.5792). Change from Phase A's 100 a.u. run: 0.0003 dB.
- Merge: native vs Qprop rms **1.099 dB** over H21–H97 → `check_codes_agree_within_1db` **false**; `absorber_not_converged` **false** (both codes moved < 0.001 dB). Verdict **"not usable"**. The ~1.1 dB disagreement is the same as in Phase A (1.0986 dB at 100 a.u.), so the absorber isn't the cause. QRS rms 4.16 dB, SFA 6.89 dB; Cooper minimum H53 in both 3D and QRS.

## R11-8. The (r, z, t) level with the exact source reading

106/106 tasks + 6 interp tasks (82.4 core-h against 120.2 estimated).

- `check_interp_reproduces_round9`: **true** (all 6 interp outputs: same orders, max rel. difference 0.0).
- Below threshold: bsv k9, k15, k27, k40, k45, k61 return zero yields with `below_threshold` true.
- BSV (64 shots, exact reading): end **H55** (16–84 %: H55–H55), round 9 H51, peak model H43 → difference 12 orders → `check_bsv_end_within_4_of_the_peak_model` **false**.
- Coherent (24 runs): 19 within 4 orders of the peak model, 5 not: p0.001 z−1 x2.0 (H99 vs H53), p0.001 z0 x2.0 (H65 vs H77), p0.01 z−1 x1.5 (H99 vs H43), p0.01 z−1 x2.0 (H99 vs H51), p0.01 z0 x2.0 (H65 vs H77); max |Δ| 56 → `check_coherent_within_4` **false**. H99 is the top order: these runs have no cutoff inside the order range.

## R11-9. Level 2, the container and the workflows

- **Container**: `python -m build --wheel` → `ultrafastq-2.24.0-py3-none-any.whl`; `apptainer build` rc 0 (55 s); image SHA-256 372ea2df6f92576ff0ff7ccf2ee2187ae91c95ec51860cc1c9b4a422aa13151c; `apptainer run ultrafastq.sif version` → ultrafastq 2.24.0, Python 3.12.15, NumPy 2.5.4, SciPy 1.18.1, numba 0.68.0. Smoke records: **150 checks; undocumented failures: []**.
- **Level 2** (16102693, 1 node, 32 cores, 3 h 03 min, 97.5 core-h): 83 steps: **71 reproduced, 9 differ, 0 failed, 2 skipped** (`a11_autodiff_reference`, `b1_methods`: need jax), 1 copy. Differing: validation_suite, certificates, focused_end_measures, m4e_focusing, r1_universality, phase_b_manybody, phase_c_s5_exact_partners (max_rel 1.25e-4), a22_positive_p (2 keys missing in the rerun), phase_a_engines (timing exponents). 3 ordering problems: `phase_c_full_tail_tdse` and `phase_c_caustics` read `phase_b_orbits[_tdse3d]`'s outputs, and `phase_c_r9_3_reading` reads `round7_analysis`'s, without running after them. The rule logs of the differing and skipped rules are in `commands/level2_rule_logs/`.
- **Paper on the recomputed results**: the first run said "pytest is not installed" (the prompt's extras don't include `[test]`). I added `[test]` (pytest 9.2.0) to `venv11_l2` and resumed. Rebuild 1 (16355406) failed: no `pdftoppm` on Della, so I installed poppler 26.10.0 in a conda env. Rebuild 2 (16391126): TeX Live 2020 lacks `braket.sty`, `xurl.sty` and `standalone.cls`. I installed braket and xurl from CTAN into `texmf_extra`. Rebuild 3 (16458909, 15 min): **main.pdf (15 pp), supplement.pdf (172 pp), companion.pdf (112 pp) built**; claims 17 supported; figures: 33 differ from the committed ones, 5 same image, 1 identical, 1 stored. `make_fig_solids_ssh.py` failed (`standalone.cls` not found; installing it needs adjustbox, gincltex and filemod, which I couldn't download). 9 macro/.tex files drift (audit, closure, companion, methods, phasea, phaseb, phasec, pillarA, qxuv), matching the 9 differing rules. Files: `level2_round11_paper*.json`.
- **Workflows**: `profiles/della/config.yaml` account set (`.orig` kept). Pass 1 stopped on the short QOS's per-user submit limit (`QOSMaxSubmitJobPerUserLimit` / 'Error in group nodes'): clamp 99/136 and trajectory 74/98 steps. No rule failed. Pass 2 (`--jobs 20`, after the QOS had room): clamp_scan exit 0, `accept_all`: H_800_8c_M1_adk accepted (128 values); trajectory_scan exit 0: 96 runs + `.prov.json` and `traj_summary.json` in `commands/traj_r11/`; ingest: H_800_8c_M1_adk.json **unchanged** (max rel. diff 0.0). 232 SLURM jobs, all COMPLETED, 1 CPU each; clamp 0.69 + trajectory 9.58 core-h (est 3.4). Job groups: every job is named `group_nodes_<rule>`, but each holds one rule on 1 CPU, so the executor formed **no multi-job group**.
- The merge's `r11_9.level2` reads `{"rules": 0, "reproduced": 0}`. `merge_round11.py` looks for a `rules` key, but `ultrafastq reproduce --json` (2.24.0) writes `steps`. This is a schema mismatch in the bundle's merge script, which I left unchanged (no edit). The counts above come from `level2_round11.json` directly.

## R11-10. The expansion routes at fixed field in a larger box

Box 240 a.u., absorber 40 a.u. (twice S5's); α₀ 14 / 20 / 28 (196 / 400 / 784 photons); 4 exact runs + 3 route files (4.2 core-h against 7.5 estimated).

| α₀ | Exact box change H3/H5/H7/H9 | Largest route box change | norm | n_final / n_initial − 1 |
|---|---|---|---|---|
| 14 | 0.050 / 0.093 / 0.229 / 0.234 | 1.02 (P, H9) | 0.99993 | −3.1e-5 |
| 20 | 0.050 / 0.085 / 0.143 / 1.04 | 2.49 (P, H9) | 0.99989 | −1.5e-5 |
| 28 | 0.034 / 0.046 / 0.134 / 3.87 | 2.40 (P, H9) | 0.99986 | −7.5e-6 |

- `check_converged_in_the_step`: **true** (a quarter step moves the 784-photon exact by at most 3.8e-3 at H9, against 1e-2; a quarter against a half: ≤ 8.5e-4).
- `check_the_box_does_not_shape_the_comparison`: **false**. The doubled box moves the exact amplitudes by 3–23 % at H3–H7 and the routes by 6–40 %, all above the 2 % limit, so the larger box's comparison counts.
- `check_routes_at_h3_h5_box240`: **false**; `check_a_route_at_h7_h9_box240`: **false**. In the 240 a.u. box the routes deviate from the exact solution by up to 0.13–0.24 at H5 and 0.11–0.71 at H7 (W16/Q16 best at α₀ 20: 0.11 at H7, 0.48 at H9).
- Verdict: **"the routes miss the exact solution (the box moves the amplitudes by more than its tolerance: the larger box's comparison counts)"**.

## Failures, operational changes and returned files

### Task outcomes

- 903/903 array tasks COMPLETED on the first attempt (`task_costs_round11_measured.tsv`, with the columns of `tasks/task_costs_tasks_round11.tsv` plus `measured_hours`, `status`, `attempts` and `log`; R11-1's 7 tasks, the 9 Luna.jl jobs, the RMT production and the Qprop job as rows of their own, 921 rows). No task is without an output.
- R11-1: 7/7 outputs (6 tasks needed 2 submissions). Luna.jl 9/9; RMT production 1/1; Qprop 1/1.
- Failed jobs, all operational with no lost outputs: calibration cal_r11_8 (TIMEOUT at my 1:05 limit); R11-9 paper rebuilds 1 and 2 (missing `pdftoppm`; missing TeX packages); workflows pass 1 (QOS submit limit). 16391151 cancelled unused.

### Measured runtimes per family and class against the estimates (task hours, 1 core)

| Family | Class | Tasks | Estimate (h) | Measured (h) | Ratio |
|---|---|---|---|---|---|
| r11_4 prop | s1prop | 3 | 13.20 | 9.24 | 0.70 |
| r11_4 tSURFF | s1axis | 6 | 20.28 | 12.11 | 0.60 |
| r11_5 (r9_2) | long | 22 | 177.32 | 88.65 | 0.50 |
| r11_5 (r9_2) | short | 746 | 250.48 | 224.54 | 0.90 |
| r11_6 | long | 1 | 20.66 | 32.14 | 1.56 |
| r11_6 | medium | 4 | 21.76 | 37.43 | 1.72 |
| r11_6 | short | 1 | 1.61 | 2.53 | 1.57 |
| r11_7 native | short | 1 | 1.12 | 1.01 | 0.90 |
| r11_8 (+interp) | medium | 17 | 70.13 | 47.65 | 0.68 |
| r11_8 (+interp) | short | 95 | 50.07 | 34.71 | 0.69 |
| r11_10 exact | medium | 1 | 3.26 | 1.56 | 0.48 |
| r11_10 exact | short | 3 | 3.19 | 2.32 | 0.73 |
| r11_10 routes | short | 3 | 1.08 | 0.32 | 0.30 |
| R11-1 (Phase B) | 72 h array | 7 | 2342.86 core-h | 649.27 | 0.28 |
| R11-2 RMT production | 1 node 128 ranks | 1 | ~187 core-h (cal) | 229.7 core-h | 1.23 |
| R11-3 Luna.jl | single core | 9 | minutes | 0.17 | — |
| R11-7 Qprop | single core | 1 | ~12 | 10.71 | 0.89 |

### Operational changes

- `--exclude` of the known bad nodes (node-1, node-2, node-3, node-4, node-5) on every sbatch. sbatch ignores `SBATCH_EXCLUDE`, so the flag was passed explicitly.
- Priority 1 went through `ops/submit_r11_p1_sliced.sh`, an operator copy of `submit_round11.sh`'s logic (same scripts, limits and memory; `submit_round11.sh` unchanged). The short class went in slices of 200 when the short QOS had room (its per-user submit limit is 1000, and other projects' jobs held part of it). The merge was submitted after the last slice. Ids are in `ops/p1_job_ids.txt`.
- R11-1 resubmission 1 used per-task `--time` of about 1.25 × the remaining time (Della's wall-time rule) instead of a uniform 72 h.
- R11-2: diagnosis and production on one genoa node with a launch watchdog (multi-node Intel MPI start-up hangs).
- R11-7: new driver file `pa2_qprop_r11.py` (copy + `--width`) next to Phase A's driver, which is unchanged.
- R11-9: `[test]` extra in `venv11_l2`; poppler in `ufq_r11/poppler_env` on PATH; braket + xurl from CTAN in `texmf_extra` (TEXINPUTS); `profiles/della/config.yaml` account (`.orig` kept); workflows pass 2 with `--jobs 20` on the command line.
- Final merges: I ran Phase B's merge for pb1/pb2 (16562409) and the round merge (16562410) on 1 core after all families finished. The previous summary is kept as `summary_round11.json.oct25`.
- No library, physics, grid, pulse, tolerance or seed was changed. No task list was regenerated. Nothing was written into round 10's restored directory, and in Phase A/B's directories only the new files named in Sections 4.1–4.4 were written.

### Open issues — to investigate later

1. **PB-1 saturation (R11-1):** at Pabst and Santra's pulse, all six xenon TDCIS runs end with |α₀|² = 0.42–0.46, below the run check's 0.5, so `tdcis-xenon-hhg-enhancement` stays incomplete. The measured numbers (bin ratio 4.37, window ratio 2.78) are in the summary. A rerun can't fix this without changing the pulse.
2. **PB-1 ecut partner:** 1.51 dB > 1 dB at 1.69 µm. The energy cutoff isn't converged for the 90–110 eV yields.
3. **RMT cells C2/C3 and hhg-rmt:** still blocked by Phase B's library issue (`external_outputs.rmt_absorption_cross_section`: RMT's field at mid-step times). The weak-pulse runs that fix the sign remain held, so R11-2's completed strong-field run can't be compared yet.
4. **Luna.jl not converged in rtol at 1e-9 (R11-3):** 1e-10 moves dI by 1.7–2.7e-4 (> ¼ tolerance). Testing rtol 1e-11 is postponed to a later run.
5. **R11-7:** native and Qprop differ by 1.10 dB at both absorber widths, so the gap isn't the absorber.
6. **R11-8:** the exact source reading moves the BSV end to H55 (12 orders above the peak model). 5 coherent runs reach H99 or sit 12 orders below.
7. **R11-10:** the box changes the amplitudes by more than its 2 % tolerance at every order, and the routes miss the exact solution in the larger box.
8. **R11-9:** 9 rules differ and 3 have ordering problems (listed above); the `make_fig_solids_ssh` figure isn't built (`standalone.cls` missing on Della's TeX Live 2020); `merge_round11.py` reads `rules` while the CLI writes `steps` (the level-2 counts in the merge read 0).
9. **R11-6:** the 2.5e15 pair is not certified (l_max 15 lowers the end by 26 orders).

### Returned files

- `ultrafastQ_round11_results.zip` (compact, < 30 MB): this report, `summary_round11.json`, `summary_phase_b_round11.json`, `task_costs_round11_measured.tsv`, `sacct_round11_jobs.txt`, task lists, `commands_round11.log`, ops scripts and `pa2_qprop_r11.diff`, `profiles/della/config.yaml(.orig)`, `results_round11/` (every `.npz`, `.json`, `.h5` except the surface records; R11-2's diagnosis logs, inputs and timings without RMT's wavefunction dumps), R11-1's seven outputs (no `*_record.npz`), R11-2's production metadata, inputs, log tail and dipole/field/population time series, the Luna.jl, RMT and Qprop job logs, the Section 5 outputs, and logs of the failed jobs.
- On the cluster, kept until you confirm the integration:
  - the full tarball `ufq_r11/ultrafastQ_round11_results_full.tar.gz`;
  - the surface records `results_round11/s1/{f1.4_l300_R20_abs200, f1.4_l300_R30_abs140, f1.4_l300_R30_abs200}/prop.npz`, 1.1 GB each (3.3 GB);
  - the RMT production directory with its 3.7 GB `data/` time series and the copied inner region;
  - R11-1's `ar_x0.5_full_lmax_record.npz` (191 MB).
