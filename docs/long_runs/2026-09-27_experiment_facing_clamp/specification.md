# Long-running simulations for the fifth review round

This file lists what the fixes of Referee E's report (BSV and HHG) need from a cluster. The round-4 tasks (`cluster_round4.md`: 3D hydrogen with importance-stratified nodes, argon in 3D) are separate and still running.

## C1. The experiment-facing clamp at the trajectory level with the source's Schmidt modes (Referee E, M1 step 2)

**Purpose.** The experiment-facing case (argon, 1600 nm, 13 cycles, closed 3p shell with PPT) is given in 2.4.45 at the intensity level:

| Source | Ends at 0.35 / 0.5 / 0.7 I_sat | c | R |
|---|---|---|---|
| Single-mode BSV (g2 = 3) | H394 / 401 / 404 | 1.52 | 0.11 |
| 1.52 effective modes (Kern et al. preset) | H357 / 396 / 403 | 1.36 | 0.50 |

For a multimode source the intensity level ignores the sub-pulse structure of the temporal modes. At 800 nm that structure changed the ends by up to 14–23 orders at 0.35 I_sat.

**Runs.** SFA with depletion, `rate_model="ppt_p"`, Ip = 0.5792, ω = 0.0285, 13-cycle sin², 1800 samples per cycle (as the stored grid `docs/data/m4_grid_ar1600.npz`), I_sat = 2.63×10¹⁴ W/cm².
1. **Waveforms.** Trajectory-level waveforms built on the temporal Schmidt modes of the Kern et al. source (`bsv_source.kern2026_preset`: mode occupations n_k, t_char 13.4 fs; effective mode number 1.52), through `bsv_source.gain_dependent.driver_from_source` or the preset's modes passed to `drivers.ensemble_sampling`.
2. **Means and sampling.** 0.35, 0.5 and 0.7 I_sat; 384 waveforms × 4 seeds per mean.
3. **Acceptance.** With one mode, the trajectory level must reproduce the intensity-level ends of the table above within the seed standard error.
4. **Output.** Ends with standard errors, ionization, level (0.35 and 0.5 I_sat), c, R.

**Cost.** About 4,600 SFA runs at 20–40 s each, about 30–50 core-h. The round-3 trajectory worker (`docs/cluster/round3_trajectory/traj_worker.py`) needs a `--source kern2026` option that takes the preset's modes instead of `BSVDriver(M)`.

## C2. The 800 nm multimode scan with PDC Schmidt modes (Referee E, m5)

**Purpose.** The trajectory-level values for M = 2, 4 and 10 in the main text (c = 1.31, 1.27, 1.13 with ADK; 1.37, 1.34, 1.20 with exact rates and PPT) use envelope-weighted temporal modes. A down-conversion source has Schmidt modes set by its joint spectral amplitude, with unequal weights.

**Runs.**
1. **Sources.** Hydrogen, 800 nm, 8 cycles, ADK and exact rates + PPT. Double-Gaussian joint spectral amplitudes with Schmidt numbers K = 2, 4 and 10 (`bsv_source.gain_dependent.double_gaussian_jsa`, `driver_from_source`), at low gain and at a gain where the mode weights change (`mode_number_vs_gain`).
2. **Sampling.** Means 0.2, 0.35, 0.5 and 0.7 I_sat; 384 waveforms × 4 seeds.
3. **Acceptance.** The round-3 envelope-weighted values reproduced exactly with the old option.

**Cost.** About 10–20 core-h (round-3 task B1 took 9 core-h for the same grid).

## C3. The carrier-envelope phase of the experiment-facing ensemble (Referee E, M3 step 3)

**Purpose.** At 13 cycles and 1600 nm, single-shot ends at CEP 0 and π/2 agree within 0.8 order up to 1.3 I_sat, but differ by 26 orders at 1.9 I_sat, where the ground state is gone on the rising edge. Shots above 1.9 I_sat are 2–10 % of the single-mode ensemble at 0.35–0.7 I_sat, so the experiment-facing ends may keep a CEP dependence.

**Runs.**
1. **Grid.** The 24-point single-atom grid of `docs/data/m4_grid_ar1600.npz` (argon, closed 3p shell with PPT, 13 cycles, 1800 samples per cycle) at CEP π/4, π/2 and 3π/4: 72 SFA runs (`docs/m3e_cep.py`, a `grids1600` variant of `grids`).
2. **Ensembles.** At 0.35, 0.5 and 0.7 I_sat, for one mode and 1.52 modes, at each fixed CEP and averaged.

**Cost.** 72 runs × about 30 s = about 0.6 core-h; also feasible locally in chunks.

## C0. The round-3 multimode scan with a consistent pulse (found while preparing the bundle)

**What was found.** `run_experiment` builds trajectory-level waveforms over its own default of 10 cycles when the caller does not pass `n_cycles`, while the strong-field response integrates over its default of 8. The round-3 worker passed no `n_cycles`, so the multimode waveforms were a 10-cycle envelope cut at 8 cycles.

| Single mode, ADK | Intensity level | Trajectory level, round-3 pulse | Trajectory level, `n_cycles = 8` |
|---|---|---|---|
| 0.35 I_sat | H71.0 | H73.5 | H71.0 |
| 0.5 I_sat | H68.9 | H71.1 | H68.9 |

**What is affected.**
- The intensity level is unaffected, and so are all headline single-mode results and the M1–M5 analyses (direct SFA or intensity level).
- The trajectory-level multimode values in the paper are affected: c = 1.1–1.4 for M = 2–10, and "the intensity level understates the ends at 0.35 I_sat by up to 14 (ADK) and 23 (PPT) orders".

**Runs.** The round-3 scan redone with the pulse passed: M = 2, 4, 10 equal modes, ADK and exact + PPT, 0.2/0.35/0.5/0.7 I_sat, 4 seeds × 384 waveforms: 96 runs, about 14 core-h. Acceptance A1 reproduces the stored round-3 value (70.2283) exactly with the old pulse, which shows the new worker runs the same code path.

**Library follow-up.** `run_experiment` should give the waveforms and the medium one pulse length (forward its `n_cycles` to the medium, or take the medium's). This is for the next release; the round-5 worker passes it explicitly.

## Bundle (delivered)

`cluster_bundle_round5.zip` with `CLAUDE_CODE_CLUSTER_PROMPT_ROUND5.md`. The tasks as packaged:

| Task | Runs | Core-h | Content |
|---|---|---|---|
| Acceptance | 3 | about 1 | A1 round-3 reproduction (legacy pulse); A2 one mode at 1600 nm = intensity level; A3 1600 nm grid point |
| C0 | 96 | about 14 | equal weights, consistent pulse |
| C1a | 12 | about 41 | argon 1600 nm, Kern weights, envelope-weighted modes |
| C1b-sat | 24 | about 0.4 | single-atom curve of the Hermite–Gaussian pulse |
| C1b | 12 | about 75 (gated) | Kern weights on Hermite–Gaussian modes (13.36 fs), 24-cycle window |
| C2 | 128 | about 26 | PDC weights: K = 2, 4, 10 at low gain; K = 4 at gain 2.761 (K_eff 2) |
| C3 | 72 | about 1 | 1600 nm grid at CEP π/4, π/2, 3π/4 |
| **Total** | 347 | about 160 | |

## Referee E, M2–M5

| Issue | Likely compute |
|---|---|
| M2: source saturation (g2 3 / 2.5 / 2) and Schmidt-weight sensitivity | done locally at the intensity level (2.4.47, about 4 min); the trajectory level of a real source is C1 |
| M3: CEP for the 8-cycle points | done locally (2.4.48, about 10 min); the 1600 nm ensemble is C3 |
| M4: consistent focusing geometry and speckle variant | done locally (2.4.49, about 3 min with the focused model); full (r, z, t) propagation with driver reshaping is Pillar B3 of the development plan, not a cluster task here |
| M5: spectrometer response in the observability model | done locally (2.4.50, under a minute) |

## Log

| Referee E issue | Long runs | Status |
|---|---|---|
| M1 (anchor in realistic sources), 2.4.45 | C1 (about 30–50 core-h) for the trajectory level; the rest from stored results | intensity level done; C1 pending |
| m1–m9 (minor), 2.4.46 | C2 (about 10–20 core-h) for m5; the importance-stratified SFA check (m7) ran locally in about 7 min | done; C2 pending |
| M2 (source statistics), 2.4.47 | none: 60 SFA single-shot runs (about 4 min) and quadrature over seven laws; C1 extends it to the trajectory level | done |
| M3 (carrier-envelope phase), 2.4.48 | none for the model case (180 SFA runs, about 10 min, and a 1600 nm single-shot check, about 3 min); C3 (about 0.6 core-h) for the experiment-facing ensemble | model case done; C3 pending |
| M4 (focusing geometry and spatial modes), 2.4.49 | none: focused model over 3 rate models × 2 pressures × 2 positions at 800 nm and the 1600 nm geometry with K_s = 1, 3, 10 (about 3 min); two 800 nm grids (about 40 s) | done |
| M5 (detection model), 2.4.50 | none: 18 focused spectra and recorded ends for four spectrometer configurations (under a minute) | done |

## Round-5 results (received 2026-09-27)

**Status.** All prescribed runs complete (`docs/data/round5_cluster/`, `cluster_results_round5.md`). The total was 260.7 core-h, above the 250 gate: four C1b runs timed out at 12 h and were rerun at 24 h.

**Acceptance.**
- **A1 passes exactly** (70.2283).
- **A3 passes** (279.37).
- **A2 failed** (H386.1 against H401.0). The cause is the stored 24-point 1600 nm grid, which stops at 6×10¹⁴ W/cm² and interpolates coarsely across the depleted tail. On the 47-point grid of 2.4.51 the same 96 shots give H390.8.

**Integrated in 2.4.51.**
- **C0:** trajectory band c = 1.0–1.4; understatement 13 (ADK) and 20 (PPT) orders.
- **C1:** c = 1.39 (envelope modes) and 1.33 (Hermite–Gaussian modes).
- **C2:** the weights act through the effective mode number.
- **C3:** CEP spreads c = 1.35–1.52 at 1600 nm.

**Analysis artefact.** The C1b c = 0.037 in the cluster summary comes from the monotone envelope of `post_c12.py`, which the weakest saturation point (end at the top of the range) takes over. Excluded, c = 1.33. Future post-processing drops such points first.

## Follow-up

| Task | Runs | Cost | Why |
|---|---|---|---|
| C3-ext: the CEP grids (π/4, π/2, 3π/4) extended to the 47 intensities of `docs/data/m4_grid_ar1600.npz` | 69 | about 0.6 core-h, or locally in chunks | the CEP ensembles of C3 use the 24-point grid, whose absolute levels lie 7–22 orders high |
| optional: a denser tail at 1600 nm (for example 16 more points between 3×10¹⁴ and 2.6×10¹⁵ W/cm²) | 16 | about 0.15 core-h | narrows the ±8-order tail uncertainty of the intensity level |
