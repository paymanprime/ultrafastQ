# Cluster results, round 3, for ultrafastQ 2.4.37 (package v2.56)

> Report status: final, 2026-09-26. Every number below comes from the files named next to it.
> Tables marked "verbatim" are pasted from `results/summary_round3.md` (from `summarize_round3.py --b3 … --b0 …`).

## 0. Run record

| Item | Value |
|---|---|
| Cluster, scheduler, partition, account | Princeton Della, SLURM, partition `cpu`, account `ACCOUNT` |
| Node types used | Intel Cascade Lake (node-*, 32–40 cores); Intel Sapphire Rapids (node-*, 112 cores, 1 TB). One core per run. |
| Dates (start – end) | 2026-09-25 15:30 EDT (environment check) – 2026-09-26 10:50 EDT (last B3 convergence run) |
| ultrafastQ version | 2.4.37 |
| Python, NumPy, SciPy, numba versions | Python 3.13.9 (`anaconda3/2025.12` + venv `~/uq_round3/venv`), NumPy 2.5.3, SciPy 1.18.1, numba 0.67.0 |
| `common/check_env_round3.py` output | `ENVIRONMENT OK`. 8 cycles, 10¹⁴ W/cm²: end 27.6077 (ref 27.6077), depletion 0.00868906 (ref 0.00868906). 3×10¹⁴ W/cm²: end 54.2161 (ref 54.2161), depletion 0.813633 (ref 0.813633). Timing: 40 cycles × 300 samples per cycle in 7.1 s (sandbox 6.2 s), factor 1.15 (`logs/check_env_round3.txt`). |
| Core-hours per task (B0 / B1 / B2 / B3) and total | B0 16.6 (round-2 job 14428564, no new runs in round 3) / B1 9.0 / B2 123.0 (acceptance + production) / B3 122.2 (192 node runs + convergence pair) / total 270.8 |
| Longest single run per task (wall time) | B0 16 h 36 min / B1 28.7 min / B2 97.1 min / B3 17 h 28 min (convergence run at Δt 0.0025, 1.64153×10¹⁵ W/cm²) |
| Jobs that failed or timed out, and how they were rerun | None. All 98 B1, 192 B2 and 194 B3 jobs completed. |

| Task | Status (done / partial / not done) | Notes |
|---|---|---|
| B0 round-2 Δt = 0.0025 check (3D, 1.336×10¹⁵ W/cm²) | done | passed: Δ end 0.0, Δ depletion 1.4×10⁻⁷ relative |
| B1 acceptance (trajectory level, M = 4) | done | passed exactly (n = 24 and 48) |
| B1 trajectory-level scan (M = 2, 4, 10; ADK and exact + PPT) | done | 96/96 runs |
| B2 acceptance (32 cycles, ADK) | done | passed exactly |
| B2 1000 cycles, exact rates + PPT | done | grid reached 90 % depletion at the shipped `grid_max` |
| B3 3D hydrogen, 32 and 48 nodes | done | 192/192 new runs + convergence pair; ends not converged in the node number (§4) |

## 1. B0: the round-2 time-step check

From `~/cluster_bundle_v2_38/results_round2/b2_convergence_pair.json` (run `runs_conv_b2/I_1.336127e+15_dt2/`):

| I (W/cm²) | variation | −25 dB end | Δ end | 1 − P_ground | Δ (rel.) | accepted |
|---|---|---|---|---|---|---|
| 1.336127e15 | Δt 0.005 (production) | 167.0728 | — | 0.9997465 | — | — |
| 1.336127e15 | Δt 0.0025 | 167.0728 | 0.0000 | 0.9997466 | +1.4×10⁻⁷ | yes |

Δt = 0.005 is accepted above 1.2×10¹⁵ W/cm², so B3 uses the round-2 rule unchanged.

## 2. B1: trajectory-level multimode BSV

From `results/summary_round3.md` (verbatim):

- n = 24: end 65.106499 (reference 65.10649857954544), ionization 0.387253228 -> PASSED
- n = 48: end 66.481108 (reference 66.48110795454545), ionization 0.378535639 -> PASSED

| M | rates | end ± SE at 0.2 / 0.35 / 0.5 / 0.7 I_sat | ionization at the same means | level | c |
|---|---|---|---|---|---|
| 10 | adk | 48.4 ± 1.6 / 58.5 ± 1.0 / 66.8 ± 0.8 / 71.1 ± 0.3 | 0.036 / 0.182 / 0.365 / 0.570 | 65.4 | 1.203 |
| 10 | ppt_exact | 61.5 ± 2.2 / 78.8 ± 2.6 / 91.0 ± 1.4 / 101.4 ± 2.5 | 0.065 / 0.231 / 0.410 / 0.600 | 90.4 | 1.293 |
| 2 | adk | 62.2 ± 1.0 / 67.4 ± 1.1 / 70.8 ± 0.4 / 73.1 ± 0.7 | 0.062 / 0.181 / 0.290 / 0.408 | 70.4 | 1.348 |
| 2 | ppt_exact | 83.2 ± 1.6 / 91.7 ± 1.3 / 98.0 ± 1.1 / 105.5 ± 0.9 | 0.096 / 0.229 / 0.343 / 0.458 | 98.4 | 1.435 |
| 4 | adk | 58.1 ± 2.7 / 65.5 ± 0.6 / 69.9 ± 1.3 / 71.7 ± 0.6 | 0.046 / 0.184 / 0.330 / 0.488 | 69.1 | 1.307 |
| 4 | ppt_exact | 75.3 ± 4.1 / 87.2 ± 0.7 / 98.6 ± 1.2 / 103.5 ± 1.3 | 0.079 / 0.235 / 0.383 / 0.534 | 96.4 | 1.398 |

- **Trajectory level against intensity level.** The bundle does not contain the intensity-level ends at each mean for M = 2, 4, 10 (`reference/m3_ensemble_levels.json` holds single points only), so I compare the levels quoted in the prompt. The trajectory level lies above the intensity level by:
  - ADK: +0.7 (M = 2: H70.4 against H69.7), +4.5 (M = 4: H69.1 against H64.6) and +9.7 (M = 10: H65.4 against H55.7) orders;
  - exact + PPT: +4.9 (M = 2), +10.3 (M = 4) and +14.1 (M = 10) orders.

  The excess grows with M and exceeds the standard errors (0.3–2.6 orders) everywhere except ADK M = 2.
- **Standard error against n.** All production runs use n = 384, so the n^(−1/2) scaling cannot be tested from them. The four seeds at 0.7 I_sat for M = 4 span 70.11–72.86 with ADK (SE 0.6) and 99.73–105.48 with exact + PPT (SE 1.3) (`taskB1_trajectory/runs_traj/M4_*_x0.70_n384_s{0..3}.json`).
- **c against the intensity level.** At the trajectory level c is 1.348, 1.307 and 1.203 for M = 2, 4, 10 with ADK, against 1.33, 1.18 and 0.96. With exact + PPT it is 1.435, 1.398 and 1.293, against 1.35, 1.22 and 1.05. The trajectory level keeps c ≥ 1.2 for every M, while the intensity level lets it fall below 1 at M = 10.
- **Ionization.** The trajectory-level ensemble ionization at 0.2 / 0.35 / 0.5 / 0.7 I_sat is 0.036–0.096 / 0.181–0.235 / 0.290–0.410 / 0.408–0.600 (table above). The intensity-level ionization at the same means is not in the bundle, so the ratio cannot be given from this run's files.

## 3. B2: the 1000-cycle pulse with exact rates and PPT

From `results/summary_round3.md` (verbatim):

- **B2 H_800_32c_M1_adk**: I_sat 2.3007e+14 W/cm^2, ends 43.1 / 53.8 / 56.6 / 57.2, level 55.85 (spread 3.44), c 1.5481 [1.414, 1.643]
- **B2 H_800_1000c_M1_ppt**: I_sat 1.0564e+14 W/cm^2, ends 31.0 / 39.0 / 41.0 / 41.0, level 40.36 (spread 2.03), c 1.4063 [1.283, 1.688]
- **B2 acceptance**: ΔI_sat +0.000 %, Δlevel +0.0000, Δc +0.0000 -> PASSED

| Quantity | Value | Prediction (cluster_round3.md) |
|---|---|---|
| I_sat (W/cm²) | 1.0564×10¹⁴ | 1.05×10¹⁴ |
| c | 1.406 (range 1.283–1.688) | 1.48 (depletion-time argument) |
| clamp level (spread) | H40.36 (2.03) | — |
| ends at 0.2 / 0.35 / 0.5 / 0.7 I_sat | 31.0 / 39.0 / 41.0 / 41.0 | — |
| ensemble ionization at the same means | 0.061 / 0.148 / 0.224 / 0.303 | — |
| grid top and its depletion | 8×10¹⁴ W/cm², 1.000 | — |

I_sat agrees with the prediction within 0.6 %. c = 1.406 is 0.074 below the depletion-time estimate of 1.48, and below the exact-rate + PPT values of round 2 at 100 and 300 cycles (1.767 and 1.658). With exact rates too, c falls from 300 cycles to 1 ps, as it does with ADK (1.387 → 1.239).

## 4. B3: 3D hydrogen with 32 and 48 nodes

**Grid rule and convergence pair** at the strongest new node (`~/cluster_bundle_v2_38/results_round3/b3_convergence_pair.json`). The round-2 rule is unchanged: l_max 200 and Δt 0.005 above 1.2×10¹⁵ W/cm², and `tdse/adapter.py` was not modified in round 3.

| I (W/cm²) | variation | −25 dB end | Δ end | 1 − P_ground | accepted |
|---|---|---|---|---|---|
| 1.64153e15 | base (l_max 200, Δt 0.005) | 199.9375 | — | 0.9999019 | — |
| 1.64153e15 | l_max 250 | 199.9375 | 0.0000 | 0.9999019 (Δ 0) | yes |
| 1.64153e15 | Δt 0.0025 | 199.9375 | 0.0000 | 0.9999031 (Δ +1.2×10⁻⁶ rel.) | yes |

The end 199.94 is the top of the computed harmonic range at 400 samples per cycle (the node's N_c ≈ 208), so the Δ-end half of this test is not discriminating at this node (§5, item 6). The depletion half passes.

From `results/summary_round3.md` (verbatim):

| mean (W/cm²) | mean / I_sat | 16 nodes | 24 nodes | 32 nodes | 48 nodes |
|---|---|---|---|---|---|
| 1.50e+14 | 0.313 | 93.10 | 85.85 | 89.47 | 80.10 |
| 2.00e+14 | 0.418 | 96.34 | 91.35 | 86.22 | 95.60 |
| 2.50e+14 | 0.522 | 95.22 | 94.85 | 101.72 | 95.60 |

- 16 nodes: level 94.89 (93.10–96.34), c = 1.327 (1.299–1.361)
- 24 nodes: level 90.68 (85.85–94.85), c = 1.260 (1.178–1.327)
- 32 nodes: level 92.47 (86.22–101.72), c = 1.288 (1.180–1.469)
- 48 nodes: level 90.43 (80.10–95.60), c = 1.256 (1.066–1.347)

- **Converged between 32 and 48 nodes? No.** The ends change by −9.37 (1.5×10¹⁴), +9.38 (2.0×10¹⁴) and −6.12 (2.5×10¹⁴) orders. They do not approach a limit from 16 to 48 nodes; the spread across node numbers is 13.0, 10.1 and 6.9 orders at the three means.
- **Level and c at 48 nodes:** H90.43 (range 80.10–95.60) and c = 1.256 (1.066–1.347), against H90.68 and c = 1.260 at 24 nodes. Averaged over the three means the level is stable to 0.25 order between 24 and 48 nodes, although the individual ends are not.
- **Does the end still rise over 0.31–0.52 I_sat?** At 48 nodes it rises by 15.50 orders (80.10 → 95.60), against 13.6 for coherent light. At 24 and 32 nodes the rises are 9.00 and 12.25. The 3D ensemble therefore does not show a flat clamp at this node resolution.

## 5. Deviations and problems

1. **B1.1 acceptance** ran as `sbatch --wrap` (1 core, `--time=01:05:00`) instead of the two interactive `srun` calls, with the same arguments, library and seed. `NUMBA_CACHE_DIR=~/uq_round3/numba_cache` was exported before every submission: the Della scripts default to `<task>/../numba_cache`, which resolves elsewhere.
2. **B2 production grid** (job 14442239) was submitted in parallel with the acceptance, to save wall time. The acceptance passed exactly, so no run was discarded. Both B2 points were driven through stage 1, stage 2 and the final collection by `taskB2_long_pulse_ppt/run_acceptance_chain.sh` and `run_production_chain.sh` (logs in `taskB2_long_pulse_ppt/logs/`).
3. **B3 run list split** at 1.2×10¹⁵ W/cm² (`runlist_b3_le1.2e15.txt`, 189 runs; `runlist_b3_gt1.2e15.txt`, 3 runs). The 3 strongest nodes (1.313, 1.462 and 1.642×10¹⁵) were started at Δt 0.005 before B0 had finished. B0 then passed, so they stand.
4. **B3 convergence pair** run with the round-2 tool `tdse/qprop/b2_convpair.py` (variants `lmax`: l_max 250; `dt2`: Δt 0.0025, i.e. halved), evaluated into `results_round3/b3_convergence_pair.json`.
5. **B2, top-of-range values.** Single-atom grid points of the 1000-cycle PPT point have end = 100.0, the top of the computed range at 200 samples per cycle: at 2.0–3.0×10¹³ and 3.07–6.09×10¹⁴ W/cm² (`runs/H_800_1000c_M1_ppt/stage1.json`), and in the coherent reference at 0.2 I_sat. c·I_sat ≈ 1.49×10¹⁴ lies on the unaffected part of the curve, so c is not affected. This is the same artefact as round 2, §4 item 7.
6. **B3, top-of-range end.** The convergence node at 1.64×10¹⁵ W/cm² reaches the top of the computed range (199.94) in all three variants, so its end cannot move. The strongest nodes carry weight 1/32 or 1/48 in their ensembles.
7. **B3 not node-converged** (§4). This is reported as it came, with no change to the node quadrature or the measure.
8. **No script or library changes.** Round 3 made no change to `points_round3.py`, the grid rule or `tdse/adapter.py`.

## 6. Machine-readable summary

`results/summary_round3.json` (from `python summarize_round3.py --b3 ~/cluster_bundle_v2_38/results_round3/b3_nodes_convergence.json --b0 ~/cluster_bundle_v2_38/results_round2/b2_convergence_pair.json`), with the sha256 prefixes it lists.

## 7. Returned files (`results_round3_bundle.zip`)

- `cluster_results_round3.md` and `results/summary_round3.{json,md}`
- `taskB1_trajectory/runs_traj/*.json`, `traj_summary.json`, `tasks_traj.txt`
- `taskB2_long_pulse_ppt/results/*.json` and `*_ensemble_spectra.npz`; `runs/*/stage1.json`, `grid_*.json`, `coh_*.json` (not `node_*.npz`); the chain scripts
- From the round-1 directory (`home/user/cluster_bundle_v2_38/` in the zip):
  - `results_round3/` (`b3_nodes_convergence.json`, `b3_convergence_pair.json` and the ensemble spectra);
  - `task4_clamp3d/nodes_b3.json`, `runlist_b3*.txt`, `b3_nodes.py` and `b3_post.py`;
  - the `meta.json` of every new 3D run and of the convergence runs;
  - `results_round2/b2_convergence_pair.json`.
- `logs/`, `taskB1_trajectory/logs/` and `taskB2_long_pulse_ppt/logs/`: SLURM output of every job, `PROGRESS.md` and `check_env_round3.txt`
