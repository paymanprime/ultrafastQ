# ultrafastQ cluster round 9: results

- Library: 2.15.1 (`ultrafastq.__version__` as printed by the environment check, job 15321734: ENVIRONMENT OK)
- NumPy 2.5.3, numba 0.68.0, Python 3.12.7 (no NumPy pin needed). Sec. 6 commands ran in a separate checkout
  (`ufq_r9/cmd_checkout`, venv9cmd, NumPy 2.5.4) so the array environment did not change.
- Directory `/scratch/user/ufq_r9/cluster_bundle_round9`, virtual environment `venv9`
  (`/usr/licensed/anaconda3/2024.10/bin/python3 -m venv`; `module load` gave Python 3.9 in this shell).
- Della, account ACCOUNT, partition cpu, 1 core per array task.
- Submission dates: calibrations 2026-10-10 11:49; priority 1 2026-10-10 23:12 (R8-7 23:31); priority 2 2026-10-11 14:11
  (R9-6 2026-10-12 06:34; long R9-6 jobs held with `--begin 2026-10-13T14:30` for the Oct 13 maintenance); priority 3
  2026-10-11 11:58, then cancelled 14:14 (superseded, see R8-3b). No throttle.
- Last task ended 2026-10-15 06:04 (15404130_0); final merge job 15658348 (2026-10-15 22:19, `ops_merge_round9_r93.py`).
- Total core-hours (`sacct`, CPUTimeRAW, every job run from `ufq_r9`): **2,135.6 core-h** (array tasks incl.
  calibrations 2,103.9; of which priority 3, superseded, 148.5; Sec. 6 commands and merges ~31.7).
- Task status: 1,672 planned tasks. Run and complete: P1 1,127/1,127 (incl. 1 timeout rerun), P2 71/455 (R9-4 11, R9-5 12,
  R9-6 36 incl. the calibration, R9-8 12); **not run: R9-2 replica 2 (384 P2 tasks), held on user instruction
  2026-10-11**; P3 (R8-3b, 90 tasks) superseded by round 10's R10-3b and cancelled on user instruction (43 had completed).

## Calibration (prompt, step 2)

| Task | Estimate (h) | Measured (h) | Ratio |
|---|---|---|---|
| R9-1 pair dt 2.5e15 (15322021) | 6.62 | 17.95 | 2.7 |
| R9-2 stage 2 Ar 2.78e15 m0, r1 x0.5 k30 (15322022) | 3.92 | 9.03 | 2.3 |
| R9-4 300c ppt W20 median x0.35 (15322023) | 42.19 | 5.97 | 0.14 |
| R9-5 alpha0 20 s0 (operator probe 15322027, `ops_r9_5_probe.py`) | 45.0 | 14.7 (extrapolated) | 0.33 |
| R9-6 1e15 m0 (15322024) | 16.79 | 39.74 | 2.37 |
| R8-7 6.51e15, r2 x0.5 k50 (15322025) | 4.04 | 11.33 | 2.8 |
| R8-3b Ar k105 m0 (15322026) | 6.98 | TIMEOUT at 24 h | > 3.4 |
| R8-9 1s energy dr 0.2 (15322057) | – | 0.2 s | – |

Calibration outputs were kept (the tasks skipped them in the arrays).

## Checks (prompt, Section 5)

| Check | Outcome | Numbers |
|---|---|---|
| output sampling (no capped 3D end) | **FAIL** (R9-1, R8-7); nyquist PASS (R9-2, R9-6, R9-7) | R9-1: 2 of 32 nodes capped (9.29e14, w 0.0625, dep 0.99964, end 200 = nyquist; 1.16e15, dep 0.99989, end 235) + the 2e14 velocity row; R8-7: 107/512 shots capped (7.41e14–6.51e15 W/cm², depletion ≥ 0.9937). R9-2 stage 2: 0/404 runs with nyquist < 1.3(N_c+30); R9-6 36/36 ≥ 1.3(N_c+30) (e.g. 1e15: 1334 vs 1333.6); R9-7 pts/cycle 480 ≥ headroom 170/236/366 |
| R9-1 velocity-gauge row at 2e14 | **FAIL** (end capped); depletion PASS | end 200 (capped, = nyquist) vs Qprop H40.61; depletion 0.206615 vs 0.206643 (rel 1.3e-4) |
| R9-2 stage 1 against round 7's depletions | depletions PASS; **ends capped** | max rel. depletion difference 4.45e-7 (Ar 5.97e14); all 10 stage-1 ends capped except Xe 3.98e14 (end 58.75); all these shots are fully depleted (dep ≥ 0.9982) |
| replicas not identical (R9-2, R8-7) | R8-7 PASS; R9-2 not testable | R8-7 `identical_replica_ends` false at x 0.35 and 0.5; R9-2 has replica 1 only (replica 2 held) |
| R9-3 shots below the jet threshold | PASS | 106/106 tasks complete; 6 below-threshold shots with zero yields, `below_threshold` true |
| R9-4 identical single-atom curves | PASS | `saturation_curves_identical` true at all 12 window points |
| R9-5 photon number and norm | **FAIL** (photon change); norm PASS | relative photon change −1.78e-5 (alpha0 14), −3.10e-4 (alpha0 20), −5.27e-4 (alpha0 20, s 0.3) vs limit 1e-5; final norms 0.99973, 0.97993, 0.97955 (≤ 1) |
| R8-9 1s energy at dr 0.2 | PASS | −0.5001510772 vs stored −0.500151 (also dr 0.15 −0.5000476 and dr 0.1 −0.50000939 reproduce) |
| R8-3b gate: round 8's R8-2 merged and its checks passed (when priority 3 was submitted) | PASS | round 8 `summary_round8.json` (sha256 0c19bf69…): x0.35/0.5/0.7 length dt1 yields 0.01686, 0.08240, 0.27127 ≤ 1 (velocity gauge 16.44 at dt1 reported, not gating) |
| R8-3b yields at most 1; single-shot ends rising with the intensity | not evaluated | P3 superseded by round 10's R10-3b and cancelled on user instruction; 43 completed outputs kept unmerged in `results_superseded/r8_3b` |

Section 5 says to stop and report: the R9-1, R9-2 stage-1 and R8-7 failures were reported to the coordinator on
2026-10-10/11; the user decided (2026-10-10 23:35) "run R8-7, exclude capped" and (2026-10-11 14:11) to run priority 2
without R9-2 replica 2. The R9-5 photon-change failure was found at the final merge (the tasks had already completed);
it is listed under Open issues.

## R9-1. Native 3D hydrogen with sampled output

Decides: the native ends of the two capped ensembles against Qprop's within 0.2 order; the 2e14 velocity-gauge end within
0.1 order; the 3D certificates (0.1 order, 1 % in depletion) of the strong nodes.

| Ensemble mean I | native end | Qprop end | difference | within 0.2 | nodes capped |
|---|---|---|---|---|---|
| 2.0e14 | 96.375 | 96.345 | +0.030 | yes | 1 |
| 2.5e14 | 95.125 | 95.220 | −0.095 | yes | 1 |

Velocity-gauge rows: 1.5e14 end 34.125 vs Qprop 34.114 (within 0.1, dep 0.08507 vs 0.08510); **2e14 capped (200) vs
40.61**, dep 0.20662 vs 0.20664; 2.5e14 end 47.75 vs 47.735 (within 0.1, dep 0.35789 vs 0.35847).

Strong-node certificates (pairs):

| I | base end | l_max change | dt change | depletion rel. change (l_max / dt) | certified |
|---|---|---|---|---|---|
| 5.93e14 | 89.25 | 0.125 | 0.0 | 2.2e-4 / 7.9e-5 | dt yes, l_max no (0.125 > 0.1) |
| 1.16e15 | 235 (capped) | – | – | 1.0e-5 / 4.3e-6 | no (end capped) |
| 2.5e15 | 447 (capped) | – | – | 9.1e-6 / 1.4e-5 | no (end capped) |

Both ensemble ends agree with Qprop within 0.2 order despite one capped node each (weight 0.0625).

## R9-2. Argon and xenon in 3D

Decides: the 3D clamp factors of argon and xenon, certified (replica spread of the level within one order) or reported with
their replica spread, against the SFA's (ppt_p: Ar 1.32/1.36 unbiased, Xe 1.25/1.28) and 3D hydrogen's 1.26.

- I_sat (3D): Ar 4.11994e14 (round 7 4.11994e14), Xe 1.42449e14 (round 7 1.42449e14).
- Stage 1 (5 intensities each): Ar ends all capped (200, 200, 203, 242, 290; depletion 0.99823 to 1.0); Xe 3.98e14 end 58.75
  (ok), the other four capped (200, 200, 200, 208).
- Replica 1 ensembles: **Ar** x0.35 end 300.0 capped [257, 300], x0.5 end 493.0 capped [445, 493] → no level/c;
  **Xe** x0.35 end 37.125 [36.1, 38.1] (ESS 37.6), x0.5 end 40.0 [38.0, 40.25] (ESS 36.2), level 38.56, **c = 1.419**.
- Replica 2 not run (held, user 2026-10-11) → `replica_level_spread` null, `certified` false for both atoms. Argon's 3D c is
  undetermined (fully depleted shots capped under the −25 dB end rule, as in R8-7).

## R9-3. The (r, z, t) level

Decides: whether the BSV difference of round 7 (H57 against the peak-intensity model's H43) survives the headroom sampling
and the zero-yield shots.

- BSV: 64 shots complete, 6 below threshold (zero yields); **end H51, 16–84 % [51, 53]** (round 7 H57; peak-intensity
  model H43); bright-shot weight share 0.050. So the difference to the peak model shrinks from 14 to 8 orders but survives.
- Coherent runs (24: 4 intensities × 3 positions × 2 pressures): ends 25–99; at 6.276e14 position −1 end 99 for both
  pressures, position 0 67/65, position +1 53.
- Decomposition (18 runs: 6 intensities 3.14e14–3.14e15 × {plasma/absorption on/off}) is in `summary_round9.json`
  (`r9_3.decomposition`), to be paired with the peak-intensity model locally.
- The bundle merge crashes on R9-3 (ragged per-shot order lists); the merge used `ops_merge_round9_r93.py`
  (diff `ops_merge_round9_r93.diff`: union order grid, zero above a shot's own range). See Open issues.

## R9-4. The remaining unbiased clamp factors

Decides: unbiased c with intervals at the 1D TDSE point and the 100–1000-cycle points.

| Point | end measure | window | c | interval | stored c | change |
|---|---|---|---|---|---|---|
| TDSE1D_800_8c_M1 | peak-envelope | – | 0.939 | [0.928, 0.950] | 1.406 | – |
| TDSE1D_800_8c_M1 | median | – | 1.053 | [1.028, 1.079] | 1.406 | – |
| H_800_100c_M1_adk | median | 6 | 1.399 | [1.397, 1.401] | 1.457 | −0.058 |
| H_800_100c_M1_adk | peak-envelope | 2 | 1.204 | [1.183, 1.226] | 1.457 | −0.253 |
| H_800_100c_M1_ppt | median | 6 | 1.836 | [1.831, 1.841] | 1.626 | +0.209 |
| H_800_100c_M1_ppt | peak-envelope | 2 | 1.333 | [1.314, 1.351] | 1.626 | −0.294 |
| H_800_100c_M2_adk | median | 6 | 1.323 | [1.322, 1.325] | 1.187 | +0.136 |
| H_800_100c_M2_adk | peak-envelope | 2 | 1.090 | [1.070, 1.109] | 1.187 | −0.097 |
| H_800_300c_M1_adk | median | 20 | 1.300 | [1.299, 1.300] | 1.313 | −0.013 |
| H_800_300c_M1_adk | peak-envelope | 2 | 1.237 | [1.204, 1.270] | 1.313 | −0.076 |
| H_800_300c_M1_ppt | median | 20 | 1.744 | [1.743, 1.746] | 1.570 | +0.174 |
| H_800_300c_M1_ppt | peak-envelope | 2 | 1.415 | [1.389, 1.442] | 1.570 | −0.155 |
| H_800_1000c_M1_adk | peak-envelope | 2 | 1.224 | [1.193, 1.256] | 1.183 | +0.041 |
| H_800_1000c_M1_ppt | peak-envelope | 2 | 1.444 | [1.400, 1.499] | 1.374 | +0.070 |

TDSE1D end flags: saturation 28 ok / 0 capped, ensemble 4 ok. The unbiased 1D TDSE c (0.94 / 1.05) is well below the stored
1.41.

## R9-5. The expansion routes with more photons

Decides: whether H7 and H9 converge as the photon number grows (round 7: H3–H5 within errors at 109 photons, H7 20 %,
H9 88 %).

Relative deviation by order (H3, H5, H7, H9), three chunks/orders as returned by the merge (W route; Q route similar):

| state | n̄ | driver rel. change | final norm | W rel. deviation (first → last entry) |
|---|---|---|---|---|
| alpha0 14, s 0 | 196 | −1.78e-5 | 0.99973 | H3 0.010→0.013, H5 0.047→0.068, H7 0.098→0.080, H9 0.147→0.145 |
| alpha0 20, s 0 | 400 | −3.10e-4 | 0.97993 | H3 0.340→0.301, H5 0.186, H7 0.145→0.144, H9 0.119→0.150 |
| alpha0 20, s 0.3 | 400 | −5.27e-4 | 0.97955 | H3 0.341→0.301, H5 0.181→0.183, H7 0.137→0.135, H9 0.120→0.165 |

At 196 photons H7 and H9 deviate by 7–10 % and ~15 % (round 7 at 109 photons: 20 % and 88 %); at 400 photons H3 deviates by
~30 % and the driver loses 2 % norm and 3–5e-4 of its photons (above the 1e-5 check), so the 400-photon rows are not
clean (Open issues). `relative_stat_error` is null in the merge output.

## R9-6. Argon in 3D at 1600 nm

Decides: I_sat of 3D argon at the experiment-facing pulse, its map, and whether the 800 nm map transfers (I_sat within 2 %,
depletion within 5 %).

- 36/36 runs complete (16 intensities × m 0/1 + l_max and dt pairs at 1e15).
- **I_sat (3D) = 3.0488e14 W/cm²**; map `maps/ar_1600nm_13c_ppt_p_3d.json` (rms ln Y 0.0119 over 10 points, K 0.406–1.116).
- Transfer: plain ppt_p I_sat 2.5503e14 (−16.3 %, max rel. depletion error 0.626 in 0.5–2 I_sat); the calibrated 800 nm
  map `ar_800nm_8c_ppt_p_3d` I_sat 3.0828e14 (**+1.1 %**, max depletion error 1.8 %) → **`map_800nm_transfers` true**.
- Convergence pairs at 1e15: depletion rel. change l_max 1.1e-16, dt 0.0; end change null (ends capped).
- Ends: 5 of 16 intensities ok (6e13 93.2, 7.24e13 106.4, 8.73e13 122.3, 1.27e14 162.3, 1.53e14 188.5), the other 11 capped
  at the nyquist order (1.05e14 and ≥ 1.85e14). The nyquist check (≥ 1.3(N_c+30)) passes for every run; the capped ends
  are the same fully-depleted / −25 dB end-rule behaviour as R8-7 (Open issues).

## R9-7. The output sampling of R8-1's amplitudes

Decides: whether R8-1's 120-sample amplitudes H3–H25 hold within the bootstrap spread of its g2 (if not, R8-1 is rerun at 480).

| run | max relative amplitude change 120 vs 480 (H3–H25) | H3, H5 change |
|---|---|---|
| TDSE3D 2.06e14 | 2.68 (H21) | 0.011, 0.041 |
| TDSE3D 4.12e14 | 8.87 (H17) | 0.012, 0.028 |
| TDSE3D 8.24e14 | 0.83 | 0.019, 0.056 |
| SFA x 0.5 / 1 / 2 | 1.8e-3 / 2.5e-5 / 4.5e-4 | – |
| TDSE1D x 0.5 / 1 / 2 | 0.88 / 0.99 / 0.96 | – |

The merge does not output the bootstrap spread of R8-1's g2, so the comparison is left to the analysis; the 3D
amplitudes H15–H25 change by 0.13 to 8.9 (relative) between 120 and 480 samples per cycle, while H3–H5 change by 1–6 %;
the 120-sample high-order amplitudes do not hold. Rerunning R8-1 at 480 is a round-10 / coordinator decision (not run here).

## R9-8. The 1600 nm trajectory level

Decides: the trajectory-level ends and c of the experiment-facing case with the corrected p-shell rates (round 5: H376–409,
c = 1.39).

- I_sat 2.5504e14 (round 5 2.6306e14). Ends (4 seeds each): x0.35 368.7 ± 4.1, x0.5 379.7 ± 8.5, x0.7 405.0 ± 6.5;
  level 374.2, **c = 1.387**, R 0.409 (round 5: 376.1 / 385.1 / 408.6, c 1.393, R 0.353).
- At the round-5 intensity level: ends 362.8 / 372.8 / 391.3, c 1.355, R 0.320.

## R8-7. The node certificate of the 3D clamp

Decides: whether the 3D level converges to one order. Run with capped shots reported and excluded on user instruction
(2026-10-10).

| replica | end x0.35 | end x0.5 | level | c |
|---|---|---|---|---|
| 1 | 81.1 | 97.9 | 89.50 | 1.247 |
| 2 | 89.1 | 87.2 | 88.19 | 1.214 |
| 3 | 89.4 | 98.1 | 93.75 | 1.320 |
| 4 | 83.5 | 93.0 | 88.25 | 1.215 |

Level spread **5.56 orders** (all shots) → **not certified** (needs ≤ 1); with capped shots excluded (operator analysis
`ops_r8_7_exclusion.py/.json`) spread 7.44, c 1.12–1.26. Capped: 107/512 shots, 7.41e14–6.51e15 W/cm², depletion ≥ 0.9937,
1.9–9.5 % of the weight per group. Replica ends are not identical (PASS).

## R8-8. Node certificates of the SFA clamp scans

Decides: the node certificate of each point (192 against 384 nodes within one order) and the error of the 12- and 48-node
ends (at the 25-order measure).

| rate | I | change 192→384 | certified | error 12 nodes | error 48 nodes |
|---|---|---|---|---|---|
| adk | 5e13 | −3.75 | no | −18.6 | −6.1 |
| adk | 7.5e13 | +2.00 | no | −12.2 | +2.1 |
| adk | 1e14 | +0.25 | yes | −4.4 | +2.4 |
| adk | 1.5e14 | −0.12 | yes | +0.1 | +3.4 |
| adk | 2e14 | 0.00 | yes | −4.9 | −2.1 |
| adk | 2.5e14 | +0.25 | yes | +1.5 | −1.2 |
| ppt_exact | 5e13 | +6.00 | no | −32.6 | −18.4 |
| ppt_exact | 7.5e13 | −5.75 | no | −28.7 | −8.7 |
| ppt_exact | 1e14 | −5.62 | no | −20.9 | +1.6 |
| ppt_exact | 1.5e14 | −1.62 | no | −4.7 | +6.6 |
| ppt_exact | 2e14 | +0.12 | yes | +6.1 | −1.0 |
| ppt_exact | 2.5e14 | −0.12 | yes | +5.5 | +8.9 |

Certified: 4/6 adk points (≥ 1e14), 2/6 ppt_exact points (≥ 2e14). The stored 12-node ends are off by up to 33 orders at
low intensity.

## R8-9. The Qprop references from recorded commands (including the ATI run)

- Build (job 15321773 + login node for `ati/`): Qprop 3.2 tarball sha256 441b3f0b8cf0c4160cab0668ca1509f2fd666d0e4b832620bad7d4b5b8e785df
  (= `apptainer/qprop.def`), g++ 11.5.0, `-O3 -ffast-math -march=x86-64-v3` (Makefile `-march=native` → x86-64-v3 as in
  round 1; `Makefile.orig` kept). `ati/` failed to link on the compute node (no `libgsl.so` dev symlink) and was built on the
  login node with the same Makefile.
- Rows: all 4 reproduce (end within 0.01, depletion rel. 0): 1e14 27.367 (stored 27.366), 1.5e14 34.115 (34.114), 2e14
  40.613 (40.612), 2.5e14 47.735 (47.735). 1s energies reproduce at dr 0.1, 0.15, 0.2.
- ATI run (15346334): yields 5.9744938664e-03 and 1.6168585927e-02 = stored exactly; total ionization from the spectrum
  0.0137821367 = stored; wall times imag 0.35 s, real 594 s, i-SURFV 12 s, tsurff 469 s. The references reproduce from
  the recorded commands.

## R8-10 to R8-13. Containers, level 2, workflows, batched kernels

- **R8-10.** `ultrafastq.sif`: build FAILS — `403 Forbidden` requesting a bearer token for `ghcr.io/ultrafastq/ultrafastq:2.15.1`
  (image not public / not published); version and pytest inside not possible (Open issues). `qprop.sif` built (43 s,
  sha256 25765b8bbbc3c7535d1ba700ceb0d7129e2b626c7408741d48e4764ebab8f66c); 1s energy at dr 0.2 inside: −0.5001510772 → PASS.
- **R8-11.** `ultrafastq reproduce paper --level 2 --jobs 32` (15346375, 40 min, 21.5 core-h): of 37 steps 18 reproduced,
  11 failed, 6 differ, 2 without status. Failures: `round7_argon_grids` (assertion, value 4.66) and the rules that read its
  outputs (m5e_detection, m5e_detection_uncertainty, m3e_cep, m3_observability_certified, audit_observability, …),
  pillarA_numbers, m1e_experiment_facing, m2e_source_statistics, m4e_focusing, flagship_notebooks; differ: validation_suite,
  r1_universality, c1_flagship, c6_quantum_phase_matching, round7_analysis, plugin_catalogue; the paper's `gen_numbers.py`
  failed (`pytest --collect-only produced no count`). The report also lists rules that read other rules' outputs without
  running after them (dependency-order warnings). Returned: `results_round9/commands/r8_11/` (level2.json,
  reproduction-report.json, rules/, reproduce_runs.json); full outdir `/scratch/user/ufq_r9/level2`.
- **R8-12.** Account filled in `profiles/della/config.yaml` (`.orig` kept). (a) First clamp-scan call failed at parse
  (snakemake 9.27 `--config` nargs swallowed `accept_all`); rerun with the target first (15364132) stopped at 67/231 steps:
  the profile's group `nodes` was submitted as ONE job with summed resources (`--cpus-per-task=100 --mem-per-cpu 400000`)
  → 6 group jobs failed in 0 s. Workaround (15390280, profile unchanged, `--group-components nodes=1`) ran the workflow,
  but both accept steps were REJECTED (H_800_16c saturation end 287.5 vs stored 147.4; H_800_32c ensemble `weight_sum`
  missing in the rerun); ingest report: 16c differs (largest rel. 0.487), 32c differs (0.0). (b) Trajectory scan ran; accept
  REJECTED: end 65.472 vs stored 68.970 (rel 0.051), ionization 0.17521 vs 0.17273 (rel 0.014). Returned: ingest report,
  provenance files, `sacct_r8_12.psv`.
- **R8-13.** `ultrafastq perf run` (15346374, 32 cores): 56 / 46 / 43 / 41 / 41 / 41 s for 1 / 2 / 4 / 8 / 16 / 32 threads.

## R8-3b. The 3D part of the electron clamp (round 8's stage C)

**Superseded by round 10's R10-3b, cancelled on user instruction (2026-10-11).** P3 (90 tasks) was submitted 2026-10-11
11:58 (15364102–06, merge 15364107) after the gate passed, and cancelled at 14:14: 43 tasks completed (outputs kept, not
merged, in `results_superseded/r8_3b`), 41 running + 6 pending cancelled, calibration 15322026 timed out at 24 h;
148.5 core-h used. The R8-3b checks of Section 5 were not evaluated.

## Failures and their causes

| Task / job | Failure | Cause | Action |
|---|---|---|---|
| R9-4 TDSE1D_800_8c_M1 pe (15345051_473) | TIMEOUT 4 h | estimate 1.0 h, measured 6.2 h (not checkpointed) | rerun 36 h (15364036) COMPLETED 6:12:26 |
| R8-3b calibration (15322026) | TIMEOUT 24 h | > 3.4× estimate | P3 sized with factor 5, later superseded |
| Qprop build 15321773 | FAILED (ati link) | compute node lacks `libgsl.so` symlink | `ati/` built on login node |
| R9-1 / R9-2 / R8-7 / R9-6 capped ends | Sec. 5 | fully depleted shots, end at nyquist under the −25 dB end rule | reported; user decisions; Open issues |
| R9-5 photon change | Sec. 5 | driver loses 1.8e-5 to 5.3e-4 of its photons | Open issues |
| R9-3 bundle merge | crash | ragged per-shot order lists in `np.array` | operator merge copy |
| R8-10, R8-11, R8-12 | see above | image not public; library reproduction rules; snakemake/profile | Open issues |

No array task failed for any other reason; every P1/P2 task that was run is COMPLETED.

## Operational changes (with the `.orig` files)

- Wall-time buckets (`ops_buckets.py`): task lines unchanged, `submit_round9.sh` not used; limit = 1.25 × estimate × measured
  factor (r9_1 3.5, r9_2/r9_7 3.0, r9_3 2.0, r9_4 1.5, r8_8 3.0, r8_9 3.0, r8_7 2.8, r8_3b 5.0), buckets 4/8/16/24/36/48/72 h;
  P2 limits from measured ratios; R9-6 1.25 × 2.37 × est (short/medium, `--deadline` before maintenance) and 1.25 × 2.6 × est
  for the long non-checkpointed runs, `--begin 2026-10-13T14:30`. All 1 core.
- `ops_merge_round9_r93.py` (+ `.diff`): operator copy of `merge_round9.py` with a minimal ragged-array fix for R9-3 and an
  `r8_3b` superseded block; the bundle merge file is unchanged.
- Operator analysis scripts (no library change): `ops_r8_7_exclusion.py`, `ops_r9_5_probe.py`, `ops_measured_tsv.py`.
- `.orig` files: `ultrafastq/docs/cluster/qprop/qprop_v3.2/src/base/Makefile.orig` (-march=native → x86-64-v3);
  `cmd_checkout/ultrafastq/profiles/della/config.yaml.orig` (slurm_account = ACCOUNT).
- R8-12 workaround CLI flags (`--group-components nodes=1`, `--set-resources node:runtime=61 coherent:runtime=61`), profile unchanged.
- R9-2 replica 2 held and P3 cancelled on user instruction.

## Runtimes per family and class against the estimates

Measured hours per task: `task_costs_round9_measured.tsv` (columns of `tasks/task_costs_round9.tsv` + measured_hours,
status, attempts, log; longest completed attempt per task).

| family | prio | class | n | est. sum (h) | measured sum (h) | median ratio | ratio range | longest (h) |
|---|---|---|---|---|---|---|---|---|
| r8_7 | 1 | short | 437 | 102.2 | 235.2 | 2.35 | 1.68–3.08 | 2.62 |
| r8_7 | 1 | medium | 75 | 231.5 | 495.5 | 2.24 | 0–2.67 | 8.78 |
| r8_8 | 1 | short | 36 | 21.0 | 2.7 | 0.14 | 0.09–0.24 | 0.12 |
| r8_9 | 1 | short | 7 | 1.9 | 1.0 | 0.35 | 0.06–1.23 | 0.49 |
| r9_1 | 1 | short | 40 | 9.2 | 20.3 | 2.62 | 1.80–3.54 | 2.50 |
| r9_1 | 1 | medium | 4 | 16.1 | 40.9 | 2.43 | 2.34–2.71 | 17.95 |
| r9_2 | 1 | short | 380 | 93.9 | 212.4 | 2.79 | 1.58–5.00 | 2.56 |
| r9_2 | 1 | medium | 24 | 82.0 | 148.3 | 1.95 | 0–2.24 | 7.40 |
| r9_3 | 1 | short | 106 | 30.9 | 82.9 | 1.49 | 0.01–5.37 | 3.22 |
| r9_4 | 1 | short / medium / long | 7 / 6 / 2 | 6.9 / 28.7 / 28.1 | 8.6 / 3.4 / 2.0 | 0.41 / 0.11 / 0.07 | – | 6.21 |
| r9_4 | 2 | short / medium / long | 1 / 6 / 4 | 1.0 / 17.8 / 131.3 | 5.0 / 5.3 / 9.4 | 5.0 / 0.14 / 0.09 | – | 5.02 |
| r9_5 | 2 | long | 12 | 279.0 | 195.3 | 0.89 | 0.34–1.06 | 18.96 |
| r9_6 | 2 | short | 14 | 7.3 | 15.4 | 2.11 | 2.01–2.23 | 1.34 |
| r9_6 | 2 | medium | 12 | 29.0 | 62.5 | 2.14 | 1.97–2.29 | 6.05 |
| r9_6 | 2 | long | 10 | 203.4 | 307.2 | 1.97 | 0.86–2.37 | 39.74 |
| r9_7 | 1 | short | 3 | 2.6 | 5.6 | 2.38 | 2.10–2.45 | 4.04 |
| r9_8 | 2 | medium | 12 | 42.0 | 42.1 | 1.03 | 0.92–1.05 | 3.66 |
| r8_3b (superseded) | 3 | short / medium | 81 / 4 | 24.4 / 17.2 | 141.8 / 30.8 | 13.9 / 0.7 | – | 24.09 |

(Ratios near 0 are skip-runs or below-threshold shots.) R9-6 long jobs used 21.2–39.4 h of 48–110 h limits (non-checkpointed,
deliberately 1.25 × 2.6 × estimate after the 2.37× calibration).

Core-hours per job (CPUTimeRAW): calibrations 15322021 17.95, 15322022 9.03, 15322023 5.98, 15322024 39.74, 15322025 11.33,
15322026 24.08; P1 15345051 207.73, 15345052 125.26, 15345053 162.79, 15345054 10.17, 15345055 2.03, R8-7 15346182 235.16,
15346183 495.53, rerun 15364036 6.21; P2 15368394 5.25, 15368395 9.41, 15368396 5.02, 15368397 195.26, 15368398 42.07,
R9-6 15404126 15.36, 15404127 62.50, 15404128 57.71, 15404129 69.40, 15404130 39.39, 15404131 42.40, 15404132 58.58;
P3 (superseded) 15364102 121.60, 15364103 6.73, 15364104 13.46, 15364105 6.73, 15364106 0; Sec. 6: R8-11 21.51, R8-13 2.40,
R8-9 ATI 0.30, R8-12 0.29 + 0.21 + 0.19 (+ snakemake jobs ~6.4), merges < 0.1 each. Total 2,135.6 core-h.

## Open issues — to investigate later

1. **R9-2 replica 2 held (384 tasks not run).** User decision 2026-10-11. Consequence: no replica spread, R9-2 not certified;
   argon's 3D c undetermined (replica-1 ensemble ends capped: x0.35 300, x0.5 493); xenon c 1.419 from one replica only.
2. **Capped ends of fully depleted shots (R9-1, R9-2, R8-7, R9-6).** The −25 dB end rule returns the nyquist order for
   shots with depletion ≥ ~0.99 (no plateau): R9-1 2/32 nodes (9.29e14, 1.16e15) and pairs at 1.16e15/2.5e15; R9-2 9/10
   stage-1 points and the Ar ensembles; R8-7 107/512 shots (7.4e14–6.5e15, level spread 5.56 with, 7.44 without them);
   R9-6 11/16 intensities. Evidence: `end == nyquist_order`, `end_status` capped in the result JSONs. Suspected cause: the
   end rule is undefined for fully depleted shots; needs a library-side definition (round 10 stage B).
3. **R9-1 velocity-gauge row at 2e14 capped** (end 200 vs Qprop 40.61) while its depletion matches (0.206615 vs 0.206643)
   and the 1.5e14/2.5e14 rows agree within 0.02 order. Suspected: spurious high-order tail in the velocity-gauge spectrum
   at this intensity crossing −25 dB.
4. **R9-5 driver photon change above 1e-5** (−1.78e-5, −3.10e-4, −5.27e-4) and final norm 0.980 at 400 photons; H3 relative
   deviation ~0.30 at 400 photons. Deterministic; suspected truncation of the driver's Fock basis/chunks at alpha0 20.
5. **R9-3 bundle merge bug.** `merge_round9.py` builds `np.array` of ragged per-shot yields (orders differ per shot under
   headroom sampling) and crashes; operator fix in `ops_merge_round9_r93.py` / `.diff`.
6. **R8-10 `ultrafastq.sif`:** `apptainer build` gets 403 Forbidden for `ghcr.io/ultrafastq/ultrafastq:2.15.1` (image not
   public / not published); log `results_round9/commands/r8_10/build_ultrafastq.log`.
7. **R8-11 level 2:** `round7_argon_grids` assertion (4.66) cascades into missing npz for 5+ downstream rules; 11 failed,
   6 differ; dependency-order warnings; `gen_numbers.py` fails (`pytest --collect-only produced no count`). Evidence:
   `results_round9/commands/r8_11/reproduction-report.json` and `rules/*.log`.
8. **R8-12 workflows:** (a) profile group `nodes` submitted as one job with summed resources (snakemake 9.27 / plugin 2.8)
   → 0 s failures (15364867, 15364869–73); (b) clamp accept REJECTED (16c end 287.5 vs 147.4; 32c `weight_sum` missing);
   (c) trajectory accept REJECTED (end 65.472 vs 68.970, ionization 0.17521 vs 0.17273): round 3's stored
   `M4_adk_x0.35_n384_s0` does not reproduce.
9. **R9-7:** 3D amplitudes H15–H25 change by 0.13–8.9 (relative) between 120 and 480 samples/cycle → R8-1's 120-sample
   high-order amplitudes do not hold; R8-1 rerun at 480 not done in this round.
10. **R9-4 TDSE1D unbiased c** 0.94 (pe) / 1.05 (median) vs stored 1.41 — finding to reconcile with the stored value.

## Returned files

- `~/cluster_results_ultrafastQ_round9.md` (this report) and `~/ultrafastQ_round9_results.zip` containing:
  `summary_round9.json`; `results_round9_packed.tar.xz` (all result JSONs of every family, packed losslessly as
  `<family>.npz` + `<family>_skeleton.json`; restore with `tools/unpack_results.py`; verified 1,198/1,198 files identical);
  `results_round9_commands.tar.xz` (`results_round9/commands/` without the Qprop `wf/` and `dat/` wavefunction dumps);
  `maps/`; task lists (`tasks/`); `task_costs_round9_measured.tsv`; `commands_round9.log`; logs of failed tasks;
  `.orig` files with their changed versions; R8-12 provenance; operator scripts and the bundle's own scripts (code bundle,
  without the library zip `ultrafastq_v2_164.zip`, which is unchanged).
- Full data stays on Della: `/scratch/user/ufq_r9/cluster_bundle_round9/results_round9/` (full JSON +
  Qprop dumps), `results_superseded/r8_3b`, `/scratch/user/ufq_r9/level2`, `/scratch/user/ufq_r9/r8_12`.
- Round 10 stage B input: `/scratch/user/ufq_r9/cluster_bundle_round9/summary_round9.json`.
