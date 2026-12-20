# ultrafastQ cluster round 10 (final round): results

> **PARTIAL DELIVERY AT USER REQUEST, 2026-10-15** ("deliver the round10 results as far as its done").
> Stage A (119/119 tasks) is complete and merged (`summary_round10.json`). Stage B is **not** complete. The B3 and B4 tasks are
> still running (expected end about Oct 19). B1/B2 and the Section 6 step (copy into round 9 + re-merge) are **held** until the
> user decides. Stage B outputs finished when this was written (2026-10-15 22:45): B3 21/512 (the outputs in the zip), B4 0/6. The final delivery
> (stage B merge, `summary_round9_with_round10.json`) comes after stage B ends.
> Every number below comes from the output files, the logs, `sacct`, or the merge. Values marked *(operator arithmetic)* are
> simple ratios of merge values, which the merge does not print.

- Library: 2.16.0 (`ultrafastq.__version__` from the environment check 15368547: ENVIRONMENT OK, 94 s).
- NumPy 2.5.4, numba 0.68.0, Python 3.12.7 (anaconda3/2024.10 `python3 -m venv`).
- Directory and virtual environment: `/scratch/user/ufq_r10/cluster_bundle_round10`, `venv10`.
- Submission dates: calibration and priority 1 on 2026-10-11 (14:15–20:47); priority 2 R10-5 on 2026-10-11 15:34; R10-3b on
  2026-10-12 09:33–09:42; R10-1 3D rerun on 2026-10-12 01:16; stage B (B3 and B4 only) on 2026-10-15 22:25. No throttle: the QOS
  limit is MaxSubmit 1000 per user.
- Total core-hours (`sacct` CPUTimeRAW, every `uq_r10*` job up to 2026-10-15 22:40): **646.9 core-h**. Stage A, including
  calibrations, probes and merge, used 634.4. Stage B so far used 12.5 (running). Per job: `ops_corehours_round10.tsv`.
- Round 9 at each submission: running during stage A. It was merged on 2026-10-15 (job 15658348, `ops_merge_round9_r93.py`) into
  `/scratch/user/ufq_r9/cluster_bundle_round9/summary_round9.json` (sha256 bf4f9f93…, written 22:19:36). Stage B
  was generated from that file.

## Calibration (prompt, step 2)

| Task | Estimate (h) | Measured (h) | Ratio | Notes |
|---|---|---|---|---|
| R10-1 `tdse3d --sample 5` (strongest driver), 1 core | 3.50 | 4.57 | 1.31 | 15368568; ppc [400 400 400 430 400]. Not the slowest sample: 3D samples took 1.09–6.85 h |
| R10-2 x0.8 m0 base, 1 core | 3.38 | 5.20 | 1.54 | 1-h run 15368569 wrote no checkpoint in the hour; run to completion 15371832: propagation 34 min, then `tsurff_spectrum` about 4.6 h single-threaded |
| R10-3b f2.8 base, 8 cores | 40.0 (8 cores) | no output at 15.84 h | — | 1-h run 15368570, then run to completion 15371833: propagation about 50 min, then >15 h in single-threaded tSURFF (killed at its limit). Production: 1 core, tSURFF split over energy chunks: 17.6 h wall, 73.0 core-h summed |
| R10-5 theta40 l60 m10, 8 cores | 2.53 (8 cores) | 7.68 (1 core) | 3.0 | 1-h run 15368571 wrote no checkpoint; probes 15371185/86: 23.0 s/sample on 8 threads vs 37.3 s/sample on 1 core (calibration CPU use 15 % of 8 cores) → class moved to 1 core |
| R10-6 c40 e0.01 p0, 1 core | 0.91 | 0.70 | 0.76 | 15368572 |

## Checks while running (prompt, Section 5)

| Check | Outcome | Numbers |
|---|---|---|
| R10-1: 3D rows sampled at ≥ 400 points per cycle (`pts_per_cycle_3d`) | PASS | values present: 400, 416, 424, 430 |
| R10-1: every task of all three models complete; the merge rebuilt the three states | PASS | 48/48 outputs (16 tdse3d, 16 tdse1d, 16 sfa); `n_samples` 16; tdse3d, tdse1d and sfa blocks present |
| R10-2: total yields ≤ 1 (base runs) | PASS | 0.0169, 0.0824, 0.1597, 0.2713, 0.3909 (x0.35…x0.8) |
| R10-2: a resumed task completed from its checkpoint | not exercised | no R10-2 task timed out; every production task completed in its first job |
| R10-3b: total yields ≤ 1; ends rising with intensity | yields PASS; ends **not decidable at 2.8 I_sat** | yields 0.140, 0.593, 0.870, 0.832 (R30), 0.894, 0.891 (lmax). Ends 9.984 → 12.996 → 17.304 a.u. at 0.35 → 0.7 → 1.4 I_sat (rising). f2.8 base, f2.8 lmax and f1.4 R30: end = NaN. Spectra below and in `ops_r10_3b_axis.json` |
| R10-5: every final norm ≤ 1; atom reference present | PASS (to rounding) | `norm_max` 0.9999999999999996 to 1.0000000000000853 (exceeds 1 only at 1e-13); `reference.npz` present (`reference: true`) |
| R10-6: every final norm ≤ 1; eps = 0 runs present for every set | PASS | `norm_max` ≤ 1.0 in all four sets; `floor_eps0` present for c20_base, c20_dt2, c20_lmax60, c40_base |
| stage B: `tasks/stage_b_report.json` (B1–B5) | generated | B1 384, B2 2 atoms (Ar, Xe; 768 tasks), B3 1 (r8_7; 512 tasks), B4 3 intensities (6 tasks), B5 1 (report only). Submission status below |
| stage B: B1–B3 outputs keep round 9's JSON format; B4 ends not `capped` | B3 format PASS so far; B4 pending | 21 B3 JSONs have round 9's keys (intensity, mean, replica, node, weight, pts_per_cycle, nyquist_order, end, end_status, …). No B4 output yet |

## The checks of the merge (`summary_round10.json`), as stated in `cluster_round10.md`

| Family | Check | Value | Outcome |
|---|---|---|---|
| R10-1 | `check_tdse1d_within_0.62` | max abs(log10 g2 1D − 3D) = 0.331 (H5) | **PASS** |
| R10-1 | `check_sfa_within_0.62` | SFA − 3D = −0.729 at H3 (all other orders within 0.37) | **FAIL** |
| R10-1 | `check_no_squeezing`, `check_depletion_clamps_3d_bunching` | true, true | PASS, PASS |
| R10-2 | `check_plateau_end_within_6pct` | deviations −5.7, −0.2, −8.2, −25.4, −28.9 % (x0.35…x0.8) | **FAIL** |
| R10-2 | `check_yields_at_most_one` | max 0.391 | PASS |
| R10-2 | `check_converged` | x0.5 lmax end −5.3 %; x0.7 lmax end +23.4 %, height −40.4 %; x0.7 R80 end +24.1 %, height +141 % | **FAIL** |
| R10-3b | `check_growth_within_the_model_term` | `growth_0p35_to_2p8` = NaN (2.8 I_sat end undetermined) | **FAIL (undetermined)** |
| R10-3b | `check_converged` | `change_f2.8_lmax_R20` = NaN, `change_f1.4_base_R30` = NaN | **FAIL (undetermined)** |
| R10-5 | `check_minimum_follows_bracket` | θ = 20°: minimum H27 vs bracket 23.92 (3.1 orders) | **FAIL** |
| R10-5 | `check_converged` | partner shifts 0, 0, 0 orders | PASS |
| R10-6 | `check_linear_response`, `check_window`, `check_numerics` | true, true, true | PASS |
| R10-6 | measurement | 1.1353e-2 (40-cycle), relative uncertainty 0.178 (lmax60) | registered 2.494e-3 (budget_high 8.18e-4, pull k = 2) |

## R10-1. The 3D part of the C1 flagship at the headroom

Plan sha256 `b65d4701…8422`, mean intensity 2.1252e14 W/cm², 16 samples. g2 by order (H3…H25):

| Order | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D g2 | 12.2 | 10.3 | 7.38 | 5.47 | 3.25 | 3.70 | 3.25 | 3.31 | 5.26 | 5.98 | 5.88 | 4.68 |
| 1D g2 | 5.98 | 4.79 | 3.82 | 6.45 | 6.02 | 6.52 | 6.94 | 5.42 | 8.07 | 7.05 | 6.70 | 9.85 |
| SFA g2 | 2.27 | 4.43 | 4.06 | 3.05 | 2.64 | 3.35 | 4.38 | 3.43 | 6.94 | 2.63 | 3.23 | 2.89 |
| log10 1D − 3D | −0.308 | −0.331 | −0.286 | 0.072 | 0.268 | 0.247 | 0.330 | 0.214 | 0.186 | 0.072 | 0.057 | 0.324 |
| log10 SFA − 3D | **−0.729** | −0.365 | −0.260 | −0.254 | −0.090 | −0.043 | 0.130 | 0.016 | 0.120 | −0.356 | −0.261 | −0.209 |
| round 8 3D g2 | 12.2 | 10.2 | 7.78 | 5.25 | 3.18 | 3.53 | 3.50 | 3.05 | 4.66 | 4.25 | 6.28 | 5.00 |
| round 8 − round 10 (log10) | 0.001 | −0.005 | 0.023 | −0.018 | −0.009 | −0.020 | 0.032 | −0.035 | −0.053 | −0.148 | 0.028 | 0.029 |

- 3D bootstrap intervals: lo 4.88 … 3.24, hi 14.7 … 6.94 (`summary_round10.json`). Round 8's 3D g2 lies **inside** this
  round's interval at **all 12 orders**.
- IC checks: 1D vs 3D PASS (max 0.331). SFA vs 3D FAIL, only at H3 (−0.729).
- The flagship's answer in 3D: the largest 3D g2 at H9–H25 is 5.98 (H21), below 22.7 *(operator reading of the merge values)*.
  The squeezing coefficient is positive in every model (`check_no_squeezing` true; `kappa_min` > 0 everywhere, SFA down to 1e-9).

## R10-2. Argon photoelectrons in 3D, extended

| Run | Intensity (W/cm²) | Plateau end (Up) | Law (Up) | Deviation | Height 4–8 Up / <2 Up | Yield |
|---|---|---|---|---|---|---|
| x0.35 base | 1.4876e14 | 10.337 | 10.962 | −5.7 % | 0.0117 | 0.0169 |
| x0.5 base | 2.1252e14 | 10.657 | 10.676 | −0.2 % | 0.0025 | 0.0824 |
| x0.5 lmax | 2.1252e14 | 10.089 | 10.676 | −5.5 % | 0.0025 | 0.0824 |
| x0.6 base | 2.5502e14 | 9.697 | 10.564 | −8.2 % | 0.0018 | 0.1597 |
| x0.7 base | 2.9752e14 | 7.825 | 10.485 | **−25.4 %** | 0.0026 | 0.2713 |
| x0.7 lmax | 2.9752e14 | 9.657 | 10.485 | −7.9 % | 0.0015 | 0.2710 |
| x0.7 R80 | 2.9752e14 | 9.713 | 10.485 | −7.4 % | 0.0062 | 0.2962 |
| x0.8 base | 3.4003e14 | 7.409 | 10.425 | **−28.9 %** | 0.0040 | 0.3909 |

- Within 6 %: FAIL (x0.6, x0.7, x0.8 base). Convergence FAIL. At x0.7, both partners (l_max × 1.5 and R = 80) move the end from
  7.83 to about 9.7 Up (+23–24 %). So the base end at 0.7 is not converged, and the converged ends at x0.7 still lie 7–8 % below
  the law. At x0.5 the l_max partner moves the end by −5.3 %.
- The surface records (`*_record.npz`, 16 files, 1.252 GB in total, 29.5–111 MB each) stay on the cluster in `results_round10/r10_2/`.
  Their sizes are listed in `r10_2_record_sizes.txt` in the zip.

## R10-3b. The growth of the depleted single-shot end in 3D

| Shot | Intensity (W/cm²) | Depletion | Yield | End (a.u.) | End / Up | Orbit model end | SFA end |
|---|---|---|---|---|---|---|---|
| f0.35 R20 | 1.6755e14 | 0.122 | 0.140 | 9.984 | 27.18 | 5.640 | 4.632 |
| f0.7 R20 | 3.3509e14 | 0.626 | 0.593 | 12.996 | 17.69 | 9.744 | 8.508 |
| f1.4 R20 | 6.7018e14 | 0.990 | 0.870 | 17.304 | 11.78 | 17.52 | 16.02 |
| f1.4 R30 | 6.7018e14 | 0.990 | 0.832 | NaN | NaN | | |
| f2.8 R20 | 1.3404e15 | 0.9997 | 0.894 | NaN | NaN | 31.476 | 26.028 |
| f2.8 lmax R20 | 1.3404e15 | 0.9997 | 0.891 | NaN | NaN | | |

Reference growth from 0.35 to 2.8 I_sat: orbit 5.581, SFA 5.619. The 3D growth is undetermined.

Why the ends are NaN (from the outputs, `ops_r10_3b_axis.json`). The merge's measure is the first energy above 8 Up where the
smoothed axis spectrum lies 2.5 decades below its 5–8 Up median:

| Shot | Up (a.u.) | Grid top / Up | Median log10 5–8 Up | Lowest log10 above 8 Up | Largest drop (decades) |
|---|---|---|---|---|---|
| f0.35 R20 | 0.367 | 122.5 | −3.80 | −7.68 | 3.88 |
| f0.7 R20 | 0.735 | 61.3 | −4.69 | −8.17 | 3.48 |
| f1.4 R20 | 1.469 | 30.6 | −5.53 | −9.04 | 3.51 |
| f1.4 R30 | 1.469 | 30.6 | −4.89 | −6.85 | **1.96** |
| f2.8 R20 | 2.939 | 15.3 | −6.25 | −7.36 | **1.10** |
| f2.8 lmax R20 | 2.939 | 15.3 | −6.25 | −7.38 | **1.13** |

- At 2.8 I_sat the tSURFF grid ends at 45 a.u. (task setting `--e_top 45`), which is 15.3 Up. Within that window the spectrum drops
  only 1.1 decades below its plateau median. log10 per Up bin: −0.3 −1.7 −3.5 −4.8 −5.7 −6.1 −6.3 −6.4 −6.7 −6.9 −7.0 −7.1 −7.1
  −7.2 −7.2. So no 2.5-decade end exists on the grid.
- With R = 30 at 1.4 I_sat, the spectrum flattens at about 10^−6 to 10^−6.5 above 10 Up and drops at most 1.96 decades. With
  R = 20 it reaches 10^−7.6. Its 5–8 Up median is also 0.64 decades higher (−4.89 vs −5.53). Those are large changes from the
  surface radius alone.
- The rising-ends check holds over 0.35 → 1.4 I_sat. *(operator arithmetic)* 3D growth from 0.35 to 1.4 I_sat: 17.304/9.984 = 1.73.
  Orbit model over the same span: 17.52/5.64 = 3.11. SFA: 16.02/4.632 = 3.46. The 3D end at 0.35 I_sat (27 Up) is far above both
  models (5.64 and 4.63 a.u.).
- The f2.8 base and lmax spectra were computed with the operator's energy-split tSURFF (`ops_r10_3b_split.py`). Propagation ran
  with tSURFF stubbed; the energy chunks were assembled with the library's `tsurff._assemble`. The smoke comparison between split
  and unsplit runs was identical (max diff 0). f1.4 R30, which shows the same kind of NaN, was **not** split, so the NaN is not
  caused by the split.

## R10-5. Tilted H2+ in full pulses

| Run | Angle | Minimum order | Bracket order | Cutoff order | norm_max |
|---|---|---|---|---|---|
| θ00 l50 m10 | 0 | 21 | 21.12 | 41.55 | 1.0000 |
| θ10 l50 m10 | 10 | 21 | 21.78 | 41.55 | 1.0000 |
| θ20 l50 m10 | 20 | **27** | 23.92 | 41.55 | 1.0000 |
| θ30 l50 m10 | 30 | 27 | 28.16 | 41.55 | 1.0000 |
| θ30 l50 m14 | 30 | 27 | 28.16 | 41.55 | 1.0000 |
| θ40 l50 m10 | 40 | 35 | 35.99 | 41.55 | 1.0000 |
| θ40 l50 m14 | 40 | 35 | 35.99 | 41.55 | 1.0000 |
| θ40 l60 m10 | 40 | 35 | 35.99 | 41.55 | 1.0000 |

- Ip 1.10371 for every run. The minimum follows the bracket within two orders at 0, 10, 30 and 40 degrees, but not at 20 degrees
  (H27 vs 23.9) → `check_minimum_follows_bracket` FAIL.
- Converged: the m_max 14 and l_max 60 partners move the minimum by 0 orders → PASS.
- In full 8-cycle pulses the minimum moves with angle (H21 → H35 from 0 to 40 degrees). It does not stay at a fixed position as
  round 8's gated burst suggested.

## R10-6. The noise-induced even harmonics of aligned H2+ (prediction 877f0f4a)

| Set | eps | H30 (scaled to 1e-4) | H30 / eps² | common / induced | phases |
|---|---|---|---|---|---|
| c20 base | 0.005 | 2.815e-3 | 1.1261e-2 | 2.1e-7 | 8 |
| c20 base | 0.01 | 1.1224e-2 | 1.1224e-2 | 8.5e-7 | 8 |
| c20 base | 0.02 | 4.433e-2 | 1.1082e-2 | 3.4e-6 | 8 |
| c20 dt/2 | 0.01 | 1.587e-2 | 1.587e-2 | 1.8e-7 | 2 |
| c20 l_max 60 | 0.01 | 1.419e-2 | 1.419e-2 | 9.0e-7 | 2 |
| c40 base | 0.01 | 1.1353e-2 | 1.1353e-2 | 1.2e-8 | 8 |

- eps = 0 floors: c20 base 3.11e-4, c20 dt2 2.04e-5, c20 lmax60 1.84e-4, c40 base 2.91e-6.
- Linear response PASS (H30/eps² 1.108–1.126e-2). Window 40 vs 20 cycles +1.16 % PASS. Numerics (phases 0 and 4): dt/2 −8.1 %,
  l_max 60 −17.8 % PASS (≤ 20 %).
- **Score:** measurement 1.1353e-2 from the 40-cycle runs, relative uncertainty 0.178. Registered value 2.494e-3 (budget_high
  8.18e-4, rule "pull, k = 2"). The merge does not print the pull. *(operator arithmetic)* The measurement is 4.55× the
  registered value; the difference 8.86e-3 is 4.4× the measurement's absolute uncertainty (2.03e-3). This agrees with round 8's
  post-hoc value of about 1e-2.

## Stage B: what round 9 left open

`make_tasks_round10.py --stage B --round9 …/ufq_r9/cluster_bundle_round9` → `tasks/stage_b_report.json`. The generator sizes it at
1670 tasks and 10,164 core-h, at a flat 6 h per round-9 line (the brief says "up to ~600").

| Item | What | Tasks | Est. core-h (round 9 measured basis) | Status |
|---|---|---|---|---|
| B1 | every round-9 task without an output = **R9-2 replica 2** (Ar + Xe), held by the user in round 9 (2026-10-11) | 384 | ~328 (round 9 replica 1: Ar 251.1 + Xe 76.9) | **HELD (user decision)** |
| B2 | R9-2 replicas 3–4, Ar and Xe. Triggered because `replica_level_spread` is None (replica 2 missing) | 768 | ~657 | **HELD (user decision)** |
| B3 | R8-7 replicas 5–8 (level spread 5.56 orders, not certified; 107/512 single-atom points capped in round 9) | 512 | ~742 (round 9's 4 replicas) | **RUNNING**: 15658455 (370 tasks, 1:01 h), 15658456 (58, 4 h), 15658457 (81, 14 h), 15658458 (3, 18 h); **21/512 done** |
| B4 | R9-1 finer pairs (l_max × 1.5, dt/4) at 5.9267e14 (l_max not certified), 1.1607e15 and 2.5e15 (neither certified) | 6 | ~60–100 | **RUNNING/PENDING**: 15658474 (lmax15 5.93e14, 2 h), 15658471 (dt4 5.93e14, 4 h), 15658472 (lmax15 1.16e15, 8 h), 15658459 (dt4 1.16e15, 20 h), 15658473 (lmax15 2.5e15, 32 h), 15658470 (dt4 2.5e15, 72 h; no checkpoint); **0/6 done**; expected end about **Oct 19** |
| B5 | R9-6 pair not certified | — | — | report only (a finer 1600 nm pair exceeds the 72 h class) |
| Sec. 6 | copy B1–B3 JSON into `ufq_r9/results_round9/`, rerun round 9's merge (`summary_round9_with_round10.json`), then `merge_round10.py --round9` | — | — | **HELD**: writes into round 9's directory; waits for the user's decision and the end of stage B |

- B1/B2 task lines are kept in `tasks/sub_b/held_r9_2.txt` (1152 lines).
- B3 and B4 limits are resource-only, from round 9's measured times (`ops_stageB_buckets.py`). B3 by intensity band (round 9 max
  0.48 / 2.52 / 8.78 / 11.33 h → 1:01 / 4 / 14 / 18 h). B4 is not checkpointed: about 2× round 9's pair times scaled to dt/4 and
  l_max × 1.5.
- B3 smoke test on the login node (round 9's `r8_7` worker with library 2.16.0): OK. The first production B3 task took 397 s.
- No stage-B merge has been run. The `stage_b` block of `summary_round10.json` is `{}`.

## Failures and their causes

| Job / task | Failure | Cause | Resolution |
|---|---|---|---|
| 15380101_3,5,7,11,14 (R10-1 tdse3d s03 s06 s08 s12 s15) | TIMEOUT at 6 h | tdse3d writes no checkpoint; these samples ran longer than the calibrated s05 (4.57 h) | rerun 15395041 (12 h): 5/5 COMPLETED (longest 6.85 h) |
| 15368569/70/71 (1-h calibrations R10-2, R10-3b, R10-5) | no checkpoint after 1 h | the first checkpoint segment is longer than 1 h. R10-2 and R10-3b finished propagating within the hour (checkpoint removed on completion) and were killed inside the single-threaded, uncheckpointed `tsurff_spectrum` | runs to completion 15371832 (R10-2, OK) and 15371833 (R10-3b) |
| 15371833 (R10-3b f2.8 base calibration, 8 cores, 16 h) | killed at its limit, no output | >15 h in single-threaded tSURFF (TotalCPU 20.4 h / 15.8 h elapsed) | tSURFF cost probe 15404863 (TIMEOUT at 2 h after its extrapolation); R10-3b moved to 1 core; f2.8 tSURFF split over energy chunks (user's choice) |
| 15407646 (f2.8 single 6-day job) | CANCELLED | replaced by the split runs | 15407966–68 and 15407969–71, all COMPLETED |
| 15371846, 15383548/50/52/54 | CANCELLED | resume follow-ups with nothing left to do (all outputs present) | — |

At the time of writing, no stage-A task is without an output.

## Operational changes (with the `.orig` files)

No bundle file (library, workers, task lists, sbatch scripts) was edited, so there are no `.orig` files. Every change was made
through `sbatch` options or operator scripts (`ops_*`):

- **Wall-time buckets.** P1 was submitted by wall-time buckets instead of `submit_round10.sh` classes (`tasks/sub_p1/*.txt`, same
  lines): R10-1 1D/SFA 1:01 h, R10-6 1:01 h and 1:30 h, R10-1 3D 6 h then the 12 h rerun, R10-2 3 h / 8 h / 9 h / 18 h, with
  `--deadline 2026-10-13T05:55` for maintenance.
- **R10-5 class threaded (8 cores) → 1 core**: 37.3 vs 23.0 s/sample, CPU use 15 % of 8 cores. 24 h limit (15371845), reference
  1:01 h (15371847).
- **R10-3b threaded (8 cores) → 1 core.** Numba runs on 1 thread; tSURFF is serial. f0.35, f0.7 and f1.4 (R20 and R30) ran as
  single jobs (5 h, 12.5 h, 55 h, 55 h).
- **f2.8 base and f2.8 lmax: tSURFF split over energy chunks** (user's choice, 2026-10-12): `ops_r10_3b_split.py` + `ops_split.sbatch`.
  Propagation (prop 15407966 / 15407969), then 6 / 8 energy chunks (15407967 / 15407970; each chunk appends E_top so that q_max
  matches), then assembly by `tsurff._assemble` (15407968 / 15407971). Smoke check split vs unsplit: identical. The intermediate
  `*.npz.split/prop.npz` files (1.54 GB and 2.30 GB) stay on the cluster.
- **Stage-A merge** 15658343 ran on 1 core / 32 GB / 2 h instead of 4 cores / 4 h (it took 8 s).
- **Stage B**: only B3 and B4 submitted, by buckets (`ops_stageB_buckets.py`). B1/B2 held. No merge job queued.
- **Throttle**: none.

## Runtimes per family and class against the estimates

| Family | Tasks | Class (estimate) | Run on | Σ estimate (h) | Σ measured (h) | Ratio | Range (h) |
|---|---|---|---|---|---|---|---|
| R10-1 tdse3d | 16 | medium | 1 core | 56.00 | 67.35 | 1.20 | 1.09–6.85 |
| R10-1 tdse1d | 16 | short | 1 core | 1.60 | 0.10 | 0.06 | 0.01 |
| R10-1 sfa | 16 | short | 1 core | 0.80 | 0.08 | 0.10 | ≤0.01 |
| R10-2 base | 10 | short/medium | 1 core | 29.00 | 45.00 | 1.55 | 1.87–5.51 |
| R10-2 lmax | 4 | medium | 1 core | 30.36 | 30.36 | 1.00 | 7.52–7.75 |
| R10-2 R80 | 2 | medium | 1 core | 7.42 | 10.52 | 1.42 | 5.19–5.33 |
| R10-3b | 6 | threaded (8-core wall) | 1 core | 149.75 | 109.59 (wall; f2.8 = prop + longest chunk + merge) | 0.73 | 2.02–30.82 |
| R10-5 molecule | 8 | threaded (8-core wall) | 1 core | 18.43 | 50.89 | 2.76 | 5.30–8.30 |
| R10-5 reference | 1 | short | 1 core | 0.40 | 0.06 | 0.15 | |
| R10-6 base | 34 | short | 1 core | 19.44 | 11.61 | 0.60 | 0.20–0.70 |
| R10-6 dt2 | 3 | short | 1 core | 2.73 | 1.12 | 0.41 | 0.37–0.38 |
| R10-6 lmax60 | 3 | short | 1 core | 1.98 | 0.81 | 0.41 | 0.27 |

- The f2.8 split runs used 73.0 (base) and 96.1 (lmax) core-h in total.
- Per-task table: `task_costs_round10_measured.tsv` (estimate columns + `measured_hours`, `status`, `attempts`, `log`; stage-B rows
  included with their status).
- Percent of the time limit used (max element), per job: `ops_corehours_round10.tsv`. For example: R10-1 3D rerun 57 %, R10-2 base
  69 %, R10-2 lmax 43 %, R10-5 35 %, R10-3b f1.4 56 %, f2.8 chunks 56–58 %. Limits for runs without checkpoints were set at
  about 1.5–2× the estimate on purpose.

## Open issues — to investigate later

1. **R10-3b: single-shot ends undeterminable at 2.8 I_sat and with R = 30 at 1.4 I_sat** (`end` NaN for f2.8_base_R20,
   f2.8_lmax_R20 and f1.4_base_R30). Rerunning cannot fix this; the task settings are fixed.
   - At 2.8 I_sat the energy grid (`--e_top 45`) ends at 15.3 Up, where the spectrum is only 1.10 decades below its 5–8 Up
     median.
   - The R = 30 spectrum flattens at about 10^−6 to 10^−6.5 (drop 1.96 decades; the R = 20 spectrum drops 3.51).
   - Consequence: growth 0.35 → 2.8 I_sat and both convergence checks are undetermined, so `check_growth_within_the_model_term`
     and `check_converged` are false.
   - The measured 3D ends at 0.35–1.4 I_sat (9.98, 13.0, 17.3 a.u.) differ strongly from both models at 0.35 and 0.7 I_sat.
   - Suspected cause: the grid top is too low for 2.8 I_sat, and a surface-radius-dependent background floor exists.
   - Evidence: `ops_r10_3b_axis.json`, `summary_round10.json` r10_3b, outputs in `results_round10/r10_3b/`.
2. **R10-2: plateau end not converged at 0.7 × 4.25e14 with the base grids.** Both partners move the end by +23–24 %. The base
   ends at 0.7 and 0.8 lie 25–29 % below the law. The x0.8 point has no partner, so whether its −28.9 % deviation comes from the
   base grid cannot be tested from this round's runs. Rerunning the same task cannot fix this.
3. **R10-1: SFA vs 3D outside 0.62 at H3** (−0.729). This is a merge result, not a run failure.
4. **R10-5: minimum at 20 degrees** is 3.1 orders off the bracket (H27 vs 23.9); converged in m_max and l_max.
5. **R10-6: prediction 877f0f4a.** The measurement (1.135e-2 ± 17.8 %) is 4.55× the registered 2.494e-3.
6. **Stage B decisions pending (user):**
   - (a) B1 = R9-2 replica 2 (384 tasks, ~328 core-h). The user held these in round 9; the brief's B1 would rerun them.
   - (b) B2 = R9-2 replicas 3–4 for Ar and Xe (768 tasks, ~657 core-h). Triggered only because replica 2 is missing.
   - B1 + B2 total about 985 core-h (generator figure 6,912) against the brief's "up to ~600" for all of stage B.
   - (c) Section 6: copy stage-B outputs into round 9's `results_round9/` and rerun round 9's merge. This writes into round 9's
     delivered directory.
7. **Round 9 open issues relevant to stage B** (from the coordinator; for a user decision, nothing was submitted):
   - **#9 (R9-7)**: R8-1's 120-sample H15–H25 amplitudes change by 0.13–8.9 at 480 samples. Whether to rerun at 480 is a
     round-10 decision. This round's R10-1 is already sampled at ≥ 400 points per cycle; round 8's 3D g2 lies inside R10-1's
     bootstrap interval at every order.
   - **#4 (R9-5)**: photon change above 1e-5.
   - Neither item is a stage-B line in `make_tasks_round10.py`.
8. **Uncheckpointed long steps (operational).** `tdse3d` (R10-1) and `tsurff_spectrum` (R10-2, R10-3b) are single-threaded and
   not checkpointed. A timeout there loses the whole run (5 R10-1 timeouts; the 15.8 h R10-3b calibration). B4 (`r10_b4`,
   `TDSEAtom3D.response`) is not checkpointed either; its dt/4 run at 2.5e15 has a 72 h limit.

## Returned files

`~/ultrafastQ_round10_results.zip`. Contents:
- this report;
- `summary_round10.json` (stage A; `stage_b` empty);
- `results_round10.tar.xz`: every `.npz`/`.json` output of stage A and the finished stage-B outputs, **without** the R10-2
  `*_record.npz` (1.252 GB, on the cluster) and without the split intermediates `prop.npz`;
- the task lists (`tasks/`), `commands_round10.log`, all logs, the operator scripts (`ops_*`);
- `task_costs_round10_measured.tsv`, `ops_corehours_round10.tsv`, `ops_sacct_round10.tsv`, `ops_r10_3b_axis.json`,
  `tasks/stage_b_report.json`, `r10_2_record_sizes.txt`, and round 9's `summary_round9.json` as used for stage B.

`summary_round9_with_round10.json` does not exist yet (Section 6 is held). Full data: `/scratch/user/ufq_r10/cluster_bundle_round10`.
