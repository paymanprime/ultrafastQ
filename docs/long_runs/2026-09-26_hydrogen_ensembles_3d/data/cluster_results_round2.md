# Cluster results, round 2, for ultrafastQ 2.4.30 (package v2.49)

> Report status: final, 2026-09-26. The follow-up convergence run (B2, strongest node at Δt = 0.0025, job 14428564, 16 h 36 min) finished and confirms Δt = 0.005 (§2).

## 0. Run record

| Item | Value |
|---|---|
| Cluster, scheduler, partition, account | Princeton Della, SLURM, partition `cpu`, account `ACCOUNT` |
| Node types used (CPU model, cores, memory) | Intel Sapphire Rapids (node-*, node-1: 112 cores, 1 TB); Intel Cascade Lake (node-*: 32–40 cores, 190–380 GB); AMD EPYC 9654 Genoa (node-2: 192 cores). One core per run. |
| Dates (start – end) | 2026-09-25 00:08 EDT (environment check) – 2026-09-25 10:50 EDT (last production run); B2 Δt = 0.0025 check finished 2026-09-26 03:27 EDT |
| ultrafastQ version | 2.4.30 |
| Python, NumPy, SciPy, numba versions | Python 3.13.9 (module `anaconda3/2025.12` + venv `~/uq_round2/venv`), NumPy 2.5.3, SciPy 1.18.1, numba 0.67.0 |
| `common/check_env_round2.py` output | `ENVIRONMENT OK`. Reference values: 8 cycles, 10¹⁴ W/cm²: end 27.6077 (ref 27.6077), depletion 0.00868906 (ref 0.00868906). 8 cycles, 3×10¹⁴ W/cm²: end 54.2161 (ref 54.2161), depletion 0.813633 (ref 0.813633). Timing: 40 cycles × 300 samples per cycle in 6.6 s (sandbox 6.2 s), scale factor 1.07. Numba kernel available, cache in `~/uq_round2/numba_cache`. |
| Core-hours per task (B1 / B2 / B3) and total | B1 158.8 (777 jobs, including acceptance) / B2 62.4 (72 node runs + 3 convergence runs) / B3 0.24 / total 221.4 |
| Longest single run per task (wall time) | B1 119.7 min / B2 500.1 min (convergence run at Δt 0.005, 1.336×10¹⁵ W/cm²) / B3 14.2 min |
| Jobs that failed or timed out, and how they were rerun | None failed or timed out. Two B1 array records are CANCELLED because I cancelled pending tasks to resubmit them with a longer limit (§4, items 3–4). |

**Status of tasks**

| Task | Status (done / partial / not done) | Notes |
|---|---|---|
| B1 acceptance (32 cycles) | done | passed exactly (§1.1) |
| B1 production (7 points) | done | all 7 grids reached 90 % depletion at the shipped `grid_max`; no warnings |
| B2 3D hydrogen, 24 nodes at 1.5, 2.0, 2.5×10¹⁴ W/cm² | done | 72 new runs; one node above 1.2×10¹⁵ W/cm² (§2) |
| B3 node convergence with and without depletion | done | the undepleted end reaches the top of the computed range from 192 nodes on (§3) |

## 1. B1: the clamp factor for long pulses

### 1.1 Acceptance

The 32-cycle point through the distributed path, against `reference/H_800_32c_M1_adk.json` (files `taskB1_long_pulses/results/H_800_32c_M1_adk.json` and `reference/H_800_32c_M1_adk.json`):

| Quantity | this run | stored | difference | criterion | passed |
|---|---|---|---|---|---|
| I_sat (W/cm²) | 2.300661e14 | 2.300661e14 (2.301e14) | +0.000 % | < 1 % | yes |
| clamp level | 55.8457 | 55.8457 (55.8) | +0.0000 | < 0.5 order | yes |
| c | 1.5481 | 1.5481 (1.548) | +0.0000 | < 0.02 | yes |

### 1.2 Results

From `results/summary_round2.md` (verbatim):

| point | cycles | FWHM (fs) | rates | M | nodes | I_sat (W/cm²) | ends at 0.2/0.35/0.5/0.7 I_sat | level (spread) | c [range] | c (three-step) | N₋₂₅(I_sat) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H_800_1000c_M1_adk | 1000 | 970 | adk | 1 | 16 | 1.146e+14 | 33.0 / 39.0 / 39.0 / 41.0 | 39.7 (2.0) | 1.239 [1.182, 1.555] | 2.213 | 36.6 |
| H_800_100c_M1_adk | 100 | 97 | adk | 1 | 16 | 1.786e+14 | 39.1 / 47.2 / 47.4 / 49.6 | 48.1 (2.4) | 1.544 [1.443, 1.716] | 1.804 | 40.5 |
| H_800_100c_M1_adk_n24 | 100 | 97 | adk | 1 | 24 | 1.786e+14 | — / 47.3 / 47.5 / 49.6 | 48.1 (2.3) | 1.553 [1.454, 1.719] | 1.807 | 40.5 |
| H_800_100c_M1_ppt | 100 | 97 | ppt_exact | 1 | 16 | 1.869e+14 | 39.1 / 51.2 / 55.4 / 59.5 | 55.4 (8.4) | 1.767 [1.496, 2.083] | 2.044 | 41.1 |
| H_800_100c_M2_adk | 100 | 97 | adk | 2 | 16 | 1.786e+14 | 33.1 / 43.1 / 45.3 / 47.5 | 45.3 (4.3) | 1.246 [1.137, 1.474] | 1.677 | 40.5 |
| H_800_300c_M1_adk | 300 | 291 | adk | 1 | 16 | 1.435e+14 | 37.0 / 43.1 / 43.1 / 45.2 | 43.8 (2.1) | 1.387 [1.309, 1.809] | 2.001 | 38.3 |
| H_800_300c_M1_ppt | 300 | 291 | ppt_exact | 1 | 16 | 1.403e+14 | 37.0 / 43.1 / 47.1 / 49.2 | 46.4 (6.1) | 1.658 [1.340, 1.856] | 2.202 | 37.8 |
| H_800_32c_M1_adk | 32 | 31 | adk | 1 | 16 | 2.301e+14 | 43.1 / 53.8 / 56.6 / 57.2 | 55.8 (3.4) | 1.548 [1.414, 1.643] | 1.678 | 45.9 |

Per production point (files `taskB1_long_pulses/results/<point>.json` and `taskB1_long_pulses/runs/<point>/stage1.json`):

| Point | ensemble ionization at 0.2 / 0.35 / 0.5 / 0.7 I_sat | coherent ends at the same means | grid top (W/cm²) and depletion there | warnings from `b1_collect.py` |
|---|---|---|---|---|
| H_800_100c_M1_adk | 0.059 / 0.146 / 0.222 / 0.301 | 23.1 / 27.0 / 29.1 / 35.0 | 1.5e15, 1.000 | none |
| H_800_300c_M1_adk | 0.057 / 0.141 / 0.216 / 0.295 | 100.0\* / 27.0 / 29.0 / 33.0 | 1.5e15, 1.000 | none |
| H_800_1000c_M1_adk | 0.053 / 0.135 / 0.210 / 0.288 | 100.0\* / 27.0 / 29.0 / 33.0 | 8e14, 1.000 | none |
| H_800_100c_M1_ppt | 0.069 / 0.161 / 0.238 / 0.317 | 23.1 / 27.1 / 31.0 / 35.1 | 1.5e15, 1.000 | none |
| H_800_300c_M1_ppt | 0.065 / 0.155 / 0.231 / 0.310 | 100.0\* / 27.0 / 29.0 / 33.0 | 1.5e15, 1.000 | none |
| H_800_100c_M2_adk | 0.023 / 0.124 / 0.227 / 0.344 | 23.1 / 27.0 / 29.1 / 35.0 | 1.5e15, 1.000 | none |
| H_800_100c_M1_adk_n24 | — / 0.146 / 0.222 / 0.301 | — / 27.0 / 29.1 / 35.0 | 1.5e15, 1.000 | none |

\* The value 100.0 is the top of the computed harmonic range (200 samples per cycle), not a physical end; see §4, item 7.
It affects only the coherent reference at 0.2 I_sat and some single-atom grid points away from c·I_sat.

### 1.3 Duration trend and node convergence

From `results/summary_round2.md` (verbatim):

Duration trend (hydrogen, ADK, single mode): 8 cycles c = 1.343, I_sat 3.31e+14 (stored); 16 cycles c = 1.495, I_sat 2.72e+14 (stored); 32 cycles c = 1.548, I_sat 2.30e+14 (round 2); 32 cycles c = 1.548, I_sat 2.30e+14 (stored); 100 cycles c = 1.544, I_sat 1.79e+14 (round 2); 300 cycles c = 1.387, I_sat 1.43e+14 (round 2); 1000 cycles c = 1.239, I_sat 1.15e+14 (round 2)

Node convergence at 100 cycles (24 − 16 nodes): 0.35 I_sat: +0.10, 0.50 I_sat: +0.08, 0.70 I_sat: +0.04; c 1.544 → 1.553

- **Does c stay in its band (1.3–1.55 ± 0.1) with ADK?**
  - c is 1.343 (8 cycles), 1.495 (16), 1.548 (32), 1.544 (100), 1.387 (300) and 1.239 (1000).
  - It stays inside 1.3–1.55 up to 300 cycles. At 1000 cycles (1 ps) it falls to 1.239: below the nominal band but inside the ±0.1 tolerance.
  - So c peaks at 32–100 cycles and then decreases with duration.
- **Is the clamp flat at every duration?** The ends at 0.35, 0.5 and 0.7 I_sat stay within 5 orders at every duration with ADK and in the two-mode case: spreads 2.0–3.4, and 4.3 for two modes. The exceptions are the exact-rate + PPT points, with spreads of 8.4 at 100 cycles and 6.1 at 300 cycles.
- **How do I_sat and the clamp level fall with duration?**

  | cycles | I_sat (W/cm²) | clamp level |
  |---|---|---|
  | 8 | 3.31×10¹⁴ | H70 (stored) |
  | 16 | 2.72×10¹⁴ | H64 (stored) |
  | 32 | 2.30×10¹⁴ | H55.8 |
  | 100 | 1.786×10¹⁴ | H48.1 |
  | 300 | 1.435×10¹⁴ | H43.8 |
  | 1000 | 1.146×10¹⁴ | H39.7 |

- **Exact rates + PPT against ADK:** c is 1.767 against 1.544 at 100 cycles and 1.658 against 1.387 at 300 cycles; the level is H55.4 against H48.1 and H46.4 against H43.8. PPT gives a higher c and a higher, less flat clamp.
- **Two-mode against single-mode BSV at 100 cycles:** c is 1.246 against 1.544. The single-mode ends stop rising after 0.35 I_sat (47.2, 47.4, 49.6), while the two-mode ends keep rising up to 0.7 I_sat (43.1, 45.3, 47.5).
- **24 against 16 nodes at 100 cycles:** the largest change in an end is +0.10 (at 0.35 I_sat), and c changes by +0.009 (1.544 → 1.553).

## 2. B2: 3D hydrogen with 24 nodes inside the clamp regime

**Grid rule above 1.2×10¹⁵ W/cm².** Only one of the 72 nodes lies there: 1.336127×10¹⁵ W/cm², the strongest node of the 2.5×10¹⁴ mean. The prompt expected about 1.3 and 1.6×10¹⁵.
- I used l_max 200, Δr 0.1, r_abs 3α (180.2 a.u.), width 200 and Δt 0.01, implemented in `tdse/adapter.py`; the round-1 version is kept as `tdse/adapter.py.round1.orig`.
- The convergence pair at that node (`results_round2/b2_convergence_pair.json`) accepted l_max but not Δt: halving Δt moved the end by 0.125 orders, above the 0.1-order limit.
- I therefore adopted **Δt = 0.005** above 1.2×10¹⁵ W/cm². The production run at this node was replaced by the Δt = 0.005 run; the Δt = 0.01 run is kept in `runs_superseded_b2/`.
- A further check, Δt 0.005 against 0.0025, passed: the end is unchanged (167.0728) and the depletion moves by 1.4×10⁻⁷ relative.

| I (W/cm²) | variation | −25 dB end | Δ end | 1 − P_ground | Δ (rel.) | accepted |
|---|---|---|---|---|---|---|
| 1.336127e15 | base (l_max 200, Δt 0.01) | 167.1977 | — | 0.9997463 | — | — |
| 1.336127e15 | l_max 250 | 167.1977 | 0.0000 | 0.9997463 | 0.0 | yes |
| 1.336127e15 | Δt 0.005 | 167.0728 | −0.1250 | 0.9997465 | +2.3e−7 | no (Δ end > 0.1) → Δt 0.005 adopted |
| 1.336127e15 | Δt 0.0025 (against 0.005) | 167.0728 | 0.0000 | 0.9997466 | +1.4e−7 | yes: Δt 0.005 confirmed |

**Results** (from `results/summary_round2.md`, verbatim; recomputed with the Δt = 0.005 run at the strongest node, which leaves every value unchanged at the printed precision):

| mean (W/cm²) | mean / I_sat | end n24 | dipole route | end n16 | Δ (n24 − n16) | ensemble depletion |
|---|---|---|---|---|---|---|
| 1.50e+14 | 0.313 | 85.85 | 85.22 | 93.10 | -7.25 | 0.1802 |
| 2.00e+14 | 0.418 | 91.35 | 86.35 | 96.34 | -5.00 | 0.2406 |
| 2.50e+14 | 0.522 | 94.85 | 94.60 | 95.22 | -0.37 | 0.2913 |

- **Clamp level:** 90.68 with 24 nodes (range 85.85–94.85), against 94.9 (93.1–96.3) with 16. The 16-node ensemble overestimated the ends at the two lower means by 7.25 and 5.00 orders. So the 16-node clamp level of round 1 was not node-converged, even though the 100-cycle SFA point converges (§1.3).
- **c:** 1.258 with 24 nodes (range 1.183–1.326), against 1.33 (1.30–1.35) with 16.
- **New 3D runs:** 72, plus 3 convergence runs. Core-hours: 62.4 (45.8 + 16.6 for the Δt = 0.0025 run). Strongest node: 1.336127×10¹⁵ W/cm².

## 3. B3: the undepleted average against the node number

From `results/summary_round2.md`, with the −20 and −30 dB ends from `taskB3_undepleted/results/b3_nodes.json` (8 cycles, 2×10¹⁴ W/cm², ADK):

| nodes | undepleted −20 / −25 / −30 dB | depleted −20 / −25 / −30 dB | difference at −25 dB |
|---|---|---|---|
| 12 | 115.84 / 117.84 / 119.59 | 66.73 / 68.86 / 86.10 | 48.99 |
| 24 | 144.08 / 146.33 / 148.33 | 73.23 / 77.35 / 79.73 | 68.98 |
| 48 | 171.08 / 173.70 / 176.45 | 68.73 / 71.60 / 80.35 | 102.10 |
| 96 | 189.07 / 202.07 / 204.94 | 68.48 / 73.60 / 81.35 | 128.46 |
| 192 | 219.94 / 219.94 / 219.94 | 68.48 / 73.73 / 79.48 | 146.21 |
| 384 | 219.94 / 219.94 / 219.94 | 68.36 / 73.73 / 79.98 | 146.21 |

- **The undepleted end does not converge by 384 nodes.** From 192 nodes on it equals 219.94 at −20, −25 and −30 dB alike, which is the top of the computed harmonic range: the measure is capped, not converged. The undepleted error (146.2 orders) is therefore a lower bound, as the prompt anticipated.
- **The depleted end is converged:** it stays within ±4 orders of its 384-node value (73.73) from 24 nodes on (71.60–77.35). The 12-node value (68.86) lies 4.9 below it.

## 4. Deviations and problems

1. **`taskB1_long_pulses/slurm_b1_array.sh` adapted to Della** (original kept as `slurm_b1_array.sh.orig`): `--account=ACCOUNT --partition=cpu`, `module load anaconda3/2025.12` placed before `set -u` (the module function references PS1), and activation of `../../venv`.
2. **`check_env_round2.py`** ran through `srun` as prescribed. **B3** ran as `sbatch --wrap` (1 core, 1 h) instead of an interactive `srun`, with the same environment and thread settings.
3. **Time limits scaled by the check's factor 1.07:** short 43 min, medium 4 h 49 min.
   - Della assigns jobs of ≤ 1 h to QOS `test`, which allows only 2 running jobs per user.
   - Tasks 86–168 of grid array 14404897 were cancelled while pending and resubmitted as 14410847 with `--time=01:05:00` (QOS `short`). Users cannot raise the limit of a submitted job.
   - All later short lists used 1 h 05 min. This produced the two CANCELLED records; no run was lost or repeated.
4. **Submission in chunks.** The 415-run short ensemble list exceeded Della's per-user submission limit (1,000 jobs, counting array elements). It was submitted in chunks by `taskB1_long_pulses/submit_chunks.sh`, which is not in the bundle; chunk IDs are in `logs/PROGRESS.md`. Each chunk used the same script, list and seeds.
5. **No scan point was changed.** All seven production grids reached 90 % depletion at the shipped `grid_max`, and `b1_collect.py` wrote no warnings, so `points_round2.py` is unchanged.
6. **B2 grid rule and node replacement,** as described in §2: l_max 200 above 1.2×10¹⁵ W/cm², and Δt 0.005 adopted after the Δt pair failed by 0.025 order. The production run at 1.336127×10¹⁵ W/cm² was replaced by the Δt = 0.005 run, and the Δt 0.005 vs 0.0025 check passed (§2).
   - Only one node lies above 1.2×10¹⁵ W/cm², not the two the prompt expected.
   - `adapter.py.orig` already existed (the pre-round-1 file), so the round-1 version was saved as `adapter.py.round1.orig`.
7. **Top-of-range values in the −25 dB measure (reported, not changed).** Several single-atom grid runs have an end of exactly 100.0, the top of the computed harmonic range at 200 samples per cycle:
   - at the lowest grid intensities, 2.0–3.0×10¹³ W/cm², of the 300-cycle (ADK and PPT) and 1000-cycle points, where N_c ≈ 11–12 leaves the H11…N_c plateau band almost empty;
   - at 4.0–6.1×10¹⁴ W/cm² for 1000 cycles ADK, and 4.2–5.8×10¹⁴ W/cm² for 300 cycles PPT, where N_c ≈ 70–100 reaches the computed range.

   The coherent reference at 0.2 I_sat of those points shows the same 100.0. The clamp levels (H39.7–55.4) are reached on unaffected parts of each single-atom curve, near 1.2–1.8 I_sat, so c does not depend on these points. They do, however, make the single-atom curves non-monotonic at the listed intensities, and the library may want to widen the harmonic range at low samples per cycle.
8. **B3 range cap:** the undepleted end reaches the top of the computed range (219.94) from 192 nodes on (§3).
9. **B2 node convergence:** 24 nodes lower the 3D clamp level by 4.2 orders and c from 1.327 to 1.258. The 16-node values of round 1 at 1.5 and 2.0×10¹⁴ W/cm² were not node-converged.
10. **Home quota.** Della home directories have a 50 GiB quota. The node files (`node_*.npz`) stay in `taskB1_long_pulses/runs/` on the cluster, as instructed, and are not in the bundle.

## 5. Machine-readable summary

`results/summary_round2.json` (from `python summarize_round2.py --b2 ~/cluster_bundle_v2_38/results_round2/b2_nodes24.json`), with the sha256 prefixes of the files it lists.

## 6. Returned files (`results_round2_bundle.zip`)

- `cluster_results_round2.md` (this file) and `results/summary_round2.{json,md}`
- `taskB1_long_pulses/results/*.json` and `*_ensemble_spectra.npz`; `taskB1_long_pulses/runs/*/stage1.json`, `grid_*.json`, `coh_*.json` (not the `node_*.npz`); `points_round2.py` (unchanged); the adapted `slurm_b1_array.sh` with its `.orig`, and `submit_chunks.sh`
- round-1 directory (`cluster_bundle_v2_38/`):
  - `results_round2/b2_nodes24.json`, `b2_ensemble_spectrum_*.csv`, `b2_convergence_pair.json`;
  - `task4_clamp3d/nodes_b2.json` and `runlist_b2.txt`;
  - the `meta.json` of every new 3D run, the convergence runs in `runs_conv_b2/`, and the superseded run in `runs_superseded_b2/`;
  - `tdse/adapter.py`, `adapter.py.round1.orig` and `tdse/qprop/b2_convpair.py`
- `taskB3_undepleted/results/b3_nodes.json`
- `logs/` and `taskB1_long_pulses/logs/`: SLURM output of every job, `PROGRESS.md` and `check_env_round2.txt`
