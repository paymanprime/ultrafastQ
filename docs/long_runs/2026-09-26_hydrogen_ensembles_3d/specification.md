# Long-running simulations for the second review round

The round-1 results (Della, 2026-09-24) resolved every item of §A: the 3D hydrogen clamp and comparison, the datasets that were available, the seven-quanta run, the SSH chains and the preprint status (see the round-2 report, §14). Only §B remains. These jobs are too long for the development sandbox (single core, about five minutes per call). Each entry states the issue it serves, what to run, the cost and what to report back. Items that depend on the round-1 cluster runs are listed separately, and are addressed once `cluster_results.md` from `cluster_bundle_v2_38.zip` comes back.

## A. Items that depended on the round-1 cluster runs — resolved with the returned results (2.4.30)

| Referee B issue | What is needed | Round-1 source |
|---|---|---|
| C1 (R1): clamp level for three-dimensional hydrogen | the 3D TDSE BSV ensemble and the saturation curve; the clamp factor c with the same definition (90 % ground-state depletion) and the same −25 dB measure | `cluster_bundle_v2_38.zip`, task 4 (`task4_clamp3d/postprocess_clamp3d.py` already reports I_sat by ground-state depletion, the single-atom end at I_sat, the clamp level and c) |

Once task 4 returns, the manuscript's Sec. III A states the 3D hydrogen level and c next to the model values of Fig. 2(c).

| Referee B issue | What is needed | Round-1 source |
|---|---|---|
| M2: a published certification checked against the budget | the event count, significance and noise statistics of a published certification (e.g. harmonic g⁽²⁾ or squeezing of Theidel et al., or electron statistics of Heimerl et al.), so that the budget's prediction can be compared with the events actually used | `cluster_bundle_v2_38.zip`, task 2 (published datasets) |
| M6: reproductions of measured data | at least two further datasets with residuals and pulls (targets: \|pull\| ≤ 2 per quantity, χ²/dof ≤ 2): BSV harmonic yields (Rasputnyi et al.), electron-number statistics (Heimerl et al.), harmonic g⁽²⁾/squeezing (Theidel et al.) | `cluster_bundle_v2_38.zip`, task 2 (Source Data files into `docs/data/<record>/`) |
| M6: SFA and 1D TDSE against a 3D TDSE | harmonic spectra, ionization and ATI at 1.0, 1.5, 2.0, 2.5×10¹⁴ W/cm²; targets set in `benchmarks.accuracy_targets`: ionization within a factor 2, plateau within 0.3 decades over H11–N_c, clamp factor c within 0.2 | `cluster_bundle_v2_38.zip`, tasks 3 and 4 |
| m13: preprint status | the publication status at submission of every 2026 preprint behind a quoted number (31 preprint-derived records) | the round-1 bundle's preprint check (listed with the round-1 tasks in `CLAUDE_CODE_CLUSTER_PROMPT.md`) |
| M1: ionization compared like for like | ground-state depletion of 3D hydrogen at 1.0–2.5×10¹⁴ W/cm² for the library pulse, next to 0.23 (1D TDSE at 10¹⁴ W/cm²) and 0.009–0.015 (SFA with ADK or exact rates) | `cluster_bundle_v2_38.zip`, task 3 (`postprocess_tdse3d.py` reports the 3D ground depletion per intensity) |

## B. New long runs (round 2)

### B1. The clamp for pulses of 100 fs to 1 ps (C1, M4: pulse duration)

**Purpose.** The sandbox scan covers 8, 16 and 32 cycles (c = 1.34, 1.50, 1.55). At 800 nm the library's sin² envelope of n cycles has an intensity FWHM of 0.971·n fs, so BSV sources with pulses of 100 fs to 1 ps correspond to about 100–1000 cycles. These runs test whether c stays at 1.3–1.55 (±0.1), and give I_sat and the clamp level at realistic durations.

**Points.**

| Point | Cycles (≈ FWHM fs) | Rates | BSV modes | Nodes |
|---|---|---|---|---|
| H_800_32c_M1_adk (acceptance) | 32 | ADK | 1 | 16 |
| H_800_100c_M1_adk | 100 | ADK | 1 | 16 |
| H_800_300c_M1_adk | 300 | ADK | 1 | 16 |
| H_800_1000c_M1_adk | 1000 | ADK | 1 | 16 |
| H_800_100c_M1_ppt | 100 | exact rates + PPT | 1 | 16 |
| H_800_300c_M1_ppt | 300 | exact rates + PPT | 1 | 16 |
| H_800_100c_M2_adk | 100 | ADK | 2 | 16 |
| H_800_100c_M1_adk_n24 | 100 | ADK | 1 | 24 |

**Method.** The algorithm is `casestudies.clamp_factor`, split into one run per grid intensity, per ensemble node and per coherent mean (`b1_worker.py`); `b1_collect.py` merges them. In the sandbox this split reproduces `clamp_factor` exactly.

**Cost.** With the numba kernel, one core per run, about 72 core-h in total; the longest single run is about 50 min (1000 cycles).

### B2. 3D hydrogen: node convergence inside the clamp regime (C1)

Round 1 tested node convergence only at 10¹⁴ W/cm² (0.21 I_sat, below the clamp), where 24 nodes gave H77 against H70 with 16.

- **Runs.** 24-node ensembles at 1.5, 2.0 and 2.5×10¹⁴ W/cm² with the round-1 Qprop pipeline (`b2_nodes24.py`, `b2_post.py`).
- **Grid above 1.2×10¹⁵ W/cm².** For nodes there: l_max 200, Δt 0.01, r_abs 3α, width 200, with one convergence pair at the strongest node.
- **Cost.** About 70 new runs, 40–80 core-h.
- **Reported.** The 24-node ends against the 16-node ones (H93.1, 96.3, 95.2), and the clamp level and c recomputed with them.

### B3. The undepleted average against the node number (M8)

- **Runs.** Ensembles of 12 to 384 nodes at 2×10¹⁴ W/cm² (8 cycles, SFA), with and without ADK depletion.
- **Reported.** Whether the undepleted end, and hence the error of the undepleted average (now a lower bound of 41 orders), converges.
- **Cost.** About 15 min on one core.

**Bundle and prompt.** Everything is in `cluster_bundle_round2.zip`, with instructions in `CLAUDE_CODE_CLUSTER_PROMPT_ROUND2.md`. The results come back as `cluster_results_round2.md` and `results_round2_bundle.zip`.

## C. Log

| Referee B issue | Long runs | Depends on round 1 |
|---|---|---|
| C1 (R1), 2.4.20 | B1 (pulses of 100 fs – 1 ps), about 1 day single-core per duration, parallel within a point | yes: the 3D hydrogen level (round-1 task 4) |
| C2 (R2(ii)), 2.4.21 | none (the single-emitter parameter scan, the exact collective runs up to eight emitters and the one-dimensional atom under BSV took about 6 minutes in the sandbox) | no |
| M1 (definitions), 2.4.22 | none (the 1D TDSE ensemble depletion at the two ends of the scan took about 2 minutes) | yes, in part: the ground-state depletion of 3D hydrogen, for the like-for-like ionization comparison the referee asks for, comes from the round-1 3D runs (task 3 reports ground-state depletion per intensity) |
| M2 (certification), 2.4.23 | none (the non-Gaussian Monte Carlo over 19 cases took about 4 minutes) | yes, in part: the comparison with a published certification needs the datasets of round-1 task 2 |
| M3 (observability), 2.4.24 | none (the argon intensity grid, 40 SFA runs, took 30 s; focal averaging and phase matching take milliseconds per configuration) | no |
| M4 (parameter realism), 2.4.25 | none here (the experiment-matched argon grid at 1600 nm, 24 SFA runs of 13 cycles at 1800 samples per cycle, took about 10 minutes); the picosecond BSV pulses of B1 remain | no |
| M5 (confidence regions), 2.4.26 | none (exact qubit regions take 0.1–0.4 s each; the coverage tables took about 3 minutes) | no |
| M6 (validation depth), 2.4.27 | none new; the two validation comparisons it asks for (data reproductions, 3D TDSE) are the round-1 tasks 2–4, listed in §A with their targets | yes: tasks 2, 3 and 4 of the round-1 bundle |
| M7 (scope and positioning), 2.4.28 | none (text and structure) | no |
| M8 + m1–m14, 2.4.29 | none (node-quadrature runs with 12 and 48 nodes for both SFA models: about 8 minutes) | m13 only (preprint status) |
| Round-1 results, 2.4.30 | §A resolved: 3D TDSE comparison and clamp (c = 1.33), Heimerl reproduction, Rasputnyi analysis, Jiang values, SSH to 400 cells, seven quanta, preprint status | — |
| Round-2 cluster bundle | B1 (long pulses, 7 points + acceptance), B2 (3D node convergence), B3 (undepleted average): `cluster_bundle_round2.zip` | B2 reuses the round-1 3D pipeline |
| Round-2 results, 2.4.37 | B1 (long pulses), B2 (3D 24 nodes) and B3 (undepleted average) done and integrated; B2 Δt 0.0025 check pending | — |
| Round-2 final check, 2.4.38 | B2 Δt 0.0025 check passed (end unchanged, depletion 1.4e−7) | — |
