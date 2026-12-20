# Long-running simulations and dependencies for the third review round

This file lists what the fixes of Referee C's report need from a cluster, and which parts wait for the round-2 cluster runs (`cluster_bundle_round2.zip`, prompt `CLAUDE_CODE_CLUSTER_PROMPT_ROUND2.md`).

## A. Depends on the round-2 cluster runs

| Referee C issue | What is needed | Round-2 source |
|---|---|---|
| M1: the depletion-time argument for c | It predicts c independent of the pulse length at fixed rate slope. Numerically it gives 1.49–1.51 for every ADK point from 8 to 32 cycles. The measured c for 100, 300 and 1000 cycles (100 fs–1 ps) tests this; compare with `depletion_time_clamp` evaluated at the returned I_sat. | task B1 (`results/H_800_{100,300,1000}c_M1_adk.json`, `..._ppt.json`) |
| M6: node convergence of the 3D clamp and long pulses | as listed in the round-2 bundle | tasks B1 and B2 |
| M2: long pulses with the rates 3D supports | B1 runs ADK and exact rates + PPT at 100 and 300 cycles; the 3D-supported numbers of this round (c = 1.55–1.76 for 8–32 cycles) extend with them | task B1 (`H_800_{100,300}c_M1_ppt`) |

### M6: predictions recorded before the round-2 results

M6 (node convergence of the 3D clamp inside the clamp regime; c for pulses of 100 fs–1 ps) is exactly round-2 tasks B2 and B1, which are running. It is **deferred** until they return. Nothing in the library or the manuscript changes for it now.

**Predictions to test when the results return.** Hydrogen, 800 nm, 90 % depletion. They come from the ground-state survival alone, with no dipole, so each takes seconds.
- **I_sat.** The survival-only values reproduce the SFA scans within 1 % at 8–32 cycles, so the B1 values should match them to that level. A larger difference means a problem in the cluster runs.
- **c from the depletion-time argument** (`casestudies.depletion_time_clamp`: shot of 2 I_sat, survival 0.1). The argument predicts that c falls slowly beyond 32 cycles, because the rate steepens as I_sat drops. The measured c rose from 8 to 32 cycles. B1 decides between the two.

| Cycles (≈ fs FWHM) | I_sat, ADK | c predicted, ADK | c measured, ADK | I_sat, exact + PPT | c predicted, exact + PPT | c measured, exact + PPT |
|---|---|---|---|---|---|---|
| 8 | 3.292e+14 | 1.51 | 1.34 | 4.562e+14 | 1.81 | 1.55 |
| 16 | 2.710e+14 | 1.51 | 1.50 | 3.460e+14 | 1.69 | 1.67 |
| 32 | 2.280e+14 | 1.55 | 1.55 | 2.677e+14 | 1.68 | 1.76 |
| 100 | 1.758e+14 | 1.46 | B1 | 1.871e+14 | 1.60 | B1 |
| 300 | 1.411e+14 | 1.43 | B1 | 1.393e+14 | 1.53 | B1 |
| 1000 | 1.136e+14 | 1.40 | B1 | 1.051e+14 | 1.48 | round-3 B2 |

**What to do when the results return.**
- **B2 (3D, 24 nodes at 1.5, 2.0, 2.5×10¹⁴ W/cm²):** replace the 16-node ends in `benchmarks/data/tdse3d_hydrogen.json`, and recompute the level and c with `b2_post.py`. Update:
  - the 3D numbers of Sec. III A;
  - the `tdse3d_hydrogen` checks (clamp and c);
  - the uncertainty table (node-quadrature row);
  - SM Sec. 3D TDSE.
- **B1 (100/300/1000 cycles; ADK and exact + PPT):** add the points to `docs/data/r1_universality.json` and Fig. 2(c). Compare with the table above in the SM derivation section, and state in Sec. III A whether c stays in 1.3–1.8.

### M6: results (round-2 cluster, 2026-09-25)

**Resolved in 2.4.37.**
- **I_sat from the survival alone** matched the SFA runs within 2 %:

  | Cycles, model | Predicted (10¹⁴ W/cm²) | Measured (10¹⁴ W/cm²) |
  |---|---|---|
  | 100, ADK | 1.76 | 1.786 |
  | 300, ADK | 1.41 | 1.435 |
  | 1000, ADK | 1.14 | 1.146 |
  | 100, PPT | 1.87 | 1.869 |
  | 300, PPT | 1.39 | 1.403 |

- **The depletion-time argument predicted that c falls beyond 100 cycles, and it does,** within 12 %:

  | Cycles | Predicted, ADK | Measured, ADK | Predicted, PPT | Measured, PPT |
  |---|---|---|---|---|
  | 100 | 1.46 | 1.544 | 1.60 | 1.767 |
  | 300 | 1.43 | 1.387 | 1.53 | 1.658 |
  | 1000 | 1.40 | 1.239 | — | — |

- **3D hydrogen with 24 nodes:** c = 1.26 (1.18–1.33) against 1.33 with 16, level H90.7. The 16-node ends at 1.5 and 2.0×10¹⁴ were 7.2 and 5.0 orders too high.
- **Still pending from round 2:** the Δt = 0.0025 check at the strongest 3D node (1.336×10¹⁵ W/cm²), expected on 2026-09-26. It is expected to move the end by less than the 0.125 orders between Δt 0.01 and 0.005.

## B. New long runs (round 3)

### B1. Trajectory-level scan of multimode BSV (Referee C, M3)

**Purpose.** The M-dependence of the clamp (M = 2, 4, 10) is given at the intensity level. The trajectory level adds the intra-pulse structure of M temporal modes. At one point (M = 4, 2×10¹⁴ W/cm², ADK) it gives H71 ± 5 against H67 at the intensity level. The −25 dB end is set by rare strong waveforms, so its Monte Carlo error falls only as n^(−1/2). A converged scan needs of order 10³ waveforms per mean.

**Runs.** For each combination of:
- M ∈ {2, 4, 10};
- rates ∈ {adk, ppt_exact};
- x ∈ {0.2, 0.35, 0.5, 0.7} (mean = x·I_sat; I_sat from the stored single-mode point);
- seed ∈ {0, 1, 2, 3};

run one task:

```bash
python docs/cluster/round3_trajectory/traj_worker.py --modes M --rates R --x X --seed S --n 384 --headroom 3 --out runs_traj
```

Then collect:

```bash
python docs/cluster/round3_trajectory/traj_collect.py --runs runs_traj --library-data docs/data/r1_universality --out traj_summary.json
```

This gives the end ± standard error per mean, the clamp level and c at the trajectory level.

**Cost.** 96 tasks. Each task is 384 SFA runs at 8 cycles with 440–1300 samples per cycle, 0.5–5 s each, so 3–30 min per task and about 20 core-h in total; one core per task, 2 GB.

**Report back.** `traj_summary.json` and `runs_traj/*.json`.


### B2. The 1000-cycle pulse with exact rates and PPT (Referee C, M6)

**Purpose.** The round-2 bundle runs 1000 cycles with ADK only, and 100 and 300 cycles with both rate models. M6 asks for c at 100 fs–1 ps with both models. This run completes the set.

**Run.** Add to `taskB1_long_pulses/points_round2.py` of the round-2 bundle:

```python
"H_800_1000c_M1_ppt": dict(n_cycles=1000, grid_max=8e14, rate_model="ppt_exact"),
```

and run it through stages 1 and 2 like the other B1 points (`make_tasklist.py --stage grid --points H_800_1000c_M1_ppt`, collect, `--stage ens`, collect).

**Cost.** As the ADK 1000-cycle point: about 60 core-h, longest single run about 50 min.

**Expected.** I_sat ≈ 1.05×10¹⁴ W/cm² (table above).

**Report back.** `results/H_800_1000c_M1_ppt.json`.

### B3. 3D hydrogen with 32 and 48 nodes inside the clamp regime (Referee C, M6)

**Purpose.** Going from 16 to 24 nodes moved the 3D ends at 1.5 and 2.0×10¹⁴ W/cm² by −7.2 and −5.0 orders, and c from 1.33 to 1.26. Whether 24 nodes are converged is not known; in the strong-field models 24 nodes converge the ends within 0.1 order at 100 cycles.

**Runs.** With the round-1/round-2 3D pipeline (`task4_clamp3d/b2_nodes24.py --n 32` and `--n 48`, then `b2_post.py`):
- 32- and 48-node ensembles at 1.5 and 2.0×10¹⁴ W/cm²;
- the same at 2.5×10¹⁴ if affordable.

Nodes above 1.2×10¹⁵ W/cm² use l_max 200 and Δt 0.005, as in round 2.

**Cost.** About 160 new runs, 100–200 core-h. The strongest nodes (up to about 1.6×10¹⁵ W/cm² at 48 nodes) take about 8 h each.

**Report back.** The ends and c for 16/24/32/48 nodes, `b2_nodes32.json` and `b2_nodes48.json`.

**Bundle and prompt (round 3).**
- `cluster_bundle_round3.zip` with `CLAUDE_CODE_CLUSTER_PROMPT_ROUND3.md` covers B1 (trajectory scan, about 8 core-h by the calibrated cost model), B2 (1000 cycles, exact + PPT, about 60 core-h) and B3 (3D, 32 and 48 nodes, about 110–140 core-h).
- It also includes B0, the pending round-2 Δt = 0.0025 check.
- Results come back as `cluster_results_round3.md` and `results_round3_bundle.zip`.
- The bundle's trajectory worker adds `--mean-wcm2` and `--ppc` for its acceptance test. It reproduces the stored four-mode value exactly, and is folded into the library at the next version.

### Round-3 results (2026-09-26)

**Integrated in 2.4.38.** All tasks are done (`docs/data/round3_cluster/cluster_results_round3.md`).

- **B0.** Δt 0.0025 at 1.336×10¹⁵ W/cm² leaves the end unchanged and moves the depletion by 1.4×10⁻⁷, so Δt 0.005 is confirmed.
- **B1, trajectory level.** Acceptance was exact. c for M = 2, 4, 10 is 1.35, 1.31, 1.20 (ADK) and 1.44, 1.40, 1.29 (PPT). The intensity level understates the ends at 0.35 I_sat by up to 14 (ADK) and 23 (PPT) orders. Fig. 2(c) now uses the trajectory level.
- **B2, 1000 cycles with PPT.**

  | Quantity | Predicted | Measured | Difference |
  |---|---|---|---|
  | I_sat (W/cm²) | 1.05×10¹⁴ | 1.0564×10¹⁴ | 0.6 % |
  | c | 1.48 | 1.406 | 5 % |

  Both predictions are scored. With PPT, c falls 1.77 → 1.66 → 1.41 from 100 to 1000 cycles.
- **B3, 3D with 32 and 48 nodes.** The individual ends do not converge (each spreads by 7–13 orders across 16–48 nodes). The level (H90–92) and c (1.26–1.29) are stable for 24–48 nodes, and the slope over 0.31–0.52 I_sat is not resolved. The paper states this.

### B4 (proposed). Converged single 3D ends: importance sampling of the node tail

**Purpose.** In 3D, stratified nodes do not converge the individual −25 dB ends inside the clamp regime, although their mean is stable. The strongest nodes carry harmonics to the top of the computed range, and the end depends on where the quadrature places them.

**Method.** Importance-sampled node sets that concentrate intensities in the upper tail, with weights, as in Pillar B5 of the strategy report. Run at 1.5 and 2.0×10¹⁴ W/cm² with 48 importance-sampled nodes plus 2 independent replicas, and check the replicas against each other. A higher harmonic cutoff of the computed range (more samples per cycle for the strongest nodes) removes the top-of-range artefact.

**Cost.** About 150 core-h with Qprop, or a few GPU-hours with the native solver (Pillar B1). It is best run once B1 exists.

**Status.** Not requested yet. The paper does not depend on it: it states the level and c as stable, and the single ends as unresolved.

## C. Log

| Referee C issue | Long runs | Depends on round 2 |
|---|---|---|
| M1 (what c means), 2.4.31 | none: the c₅₀ table, the invariant candidates and the depletion-time estimates use the stored saturation curves and the models' rates (seconds) | yes, for the long-pulse test of the argument (B1) |
| M2 (absolute numbers), 2.4.32 | none: exact-rate and p-shell rescans (16/32 cycles, 1600 nm, M = 2/4/10, Ar, Xe), the argon observability grid and the 1600 nm argon grid took about 50 min in total, split into runs of 1–10 min | yes, for the long-pulse extension (B1) |
| M3 (ensemble level), 2.4.33 | B1 (trajectory-level multimode scan, about 20 core-h) | no |
| M4 (argon and xenon rates), 2.4.34 | none: the rate decomposition (300 coherent runs), the Ar/Xe rescans, the argon observability grid and the 1600 nm argon grid took about 25 min, split into runs of 1–5 min | no |
| M5 (Heimerl reproduction), 2.4.35 | none: the five model fits of the six Fano factors take seconds (the multi-hit model about 15 s) | no |
| M6 (pending convergence) | deferred: round-2 B1 and B2; B2 above (1000 cycles, exact + PPT, about 60 core-h); predictions recorded | yes |
| n1–n12 (minor), 2.4.36 | none: the averaging test on the Rasputnyi yields and the pair-coupling estimate take seconds | no |
| Round-2 results integrated, 2.4.37 | M6 resolved (long pulses; 3D 24 nodes); new B3 (3D 32/48 nodes, 100–200 core-h); Δt 0.0025 check pending | — |
| Round-3 bundle | B0–B3 packaged (`cluster_bundle_round3.zip`, prompt `CLAUDE_CODE_CLUSTER_PROMPT_ROUND3.md`) | — |
| Round-3 results integrated, 2.4.38 | B0–B3 done; 3D single ends not node-converged (level and c stable); B4 proposed (importance sampling) | — |
