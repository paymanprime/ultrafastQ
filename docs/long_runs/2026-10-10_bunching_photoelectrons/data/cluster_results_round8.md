# Cluster round 8: results

**Library:** 2.12.9 (`ultrafastq_v2_141.zip`). **Cluster:** Princeton Della, partition `cpu`, account `ACCOUNT`. **Dates:** 2026-10-09 to 2026-10-10.
**Environment:** `venv8` (module anaconda3/2024.10, Python 3.12.7), `pip install -e ./ultrafastq[perf]`, numba 0.68.0. numpy pinned to 2.4.6 (see Environment).
**Directory:** `/scratch/user/ufq_r8/cluster_bundle_round8`. Every command is in `commands_round8.log`.
All numbers come from `results_round8/summary_round8.json` (final merge, 2026-10-10), the per-run `.npz` files, the operator check outputs (`ops_*.txt/json`), or `sacct`.

## Summary

* **Stages A, B and C ran.**
  - A: 234/234 tasks.
  - B: 58/58 tasks.
  - C: 79/90 R8-3b runs finished. The other 11 were **cancelled by user decision on 2026-10-10** because they are superseded by round 9's R8-3b (see R8-3b).
* **Section 6 checks:**
  - **R8-6 reference check FAILED.** It is diagnosed below, and the R8-6 scores are kept out of every conclusion.
  - **R8-5:** passes at θ = 0, but **80° is not converged in m_max** (Δ = 0.111 a.u.).
  - **R8-4:** passes, with **2 ensembles flagged** for quadrature_change > 0.01 (max 0.0249).
  - **R8-2:** the length-gauge check passes. The **velocity-gauge runs show the round-4 artefact** and are not used.
  - **R8-1:** the merge consistency check passes.
* **R8-3b ends are limited by the output sampling of library 2.12.9.** The tSURFF record (220 samples per cycle) has a Nyquist energy of 6.27 a.u., which is 10 Up at 2.9e14 W/cm². The ensemble energy grid ends at 14 Up of the mean intensity. 3 ends are flagged as capped and the R8-3b ensemble c_e is undetermined.
* **Section 4 gate (round 7): PASS.**
  - Hydrogen I_sat_native = 4.7873e14 W/cm², 0.06 % from 4.79e14.
  - Argon I_sat_3d = 4.2504e14 W/cm².
  - Argon closed-shell depletion = 0.00433 at 9.48e13 W/cm², so the velocity-gauge artefact is not present.
  - The snapshot is `reference/summary_round7_used.json`, sha256 `1d383862d175f87387adcb8e9126fda42009f31c709ca1a1d36fd3be9e7c147e`.
* **Usage:** 967 core-hours allocated in total (sacct CPUTimeRAW, table below).

## Environment

* `common/check_env_round8.py` first ended **ENVIRONMENT NOT READY**: `r8_2` failed in `FEDVRGrid` with `Cannot cast ufunc 'add' output from complex128 to float64`. The cause is numpy 2.5.3, whose `legroots` returns complex values; this is the same failure as round 7, and the log is `check_env_numpy253_FAIL.log`.
* **Fix (environment only, no library patch):** `pip install 'numpy<2.5'` gives numpy 2.4.6. After that, `check_env` ended **ENVIRONMENT OK**, with every family and the merge passing (`check_env.log`).
* Round 7 was finished before round 8 started; no round-7 jobs were in the queue. Round 7's directory was only read, and `merge_round7.py` was never run.

## Calibration (before the full submission)

Calibration ran on compute nodes with 8 CPUs, against `tasks/task_costs_round8_A.tsv`. "Measured" is CPU time; allocated core-h is elapsed time × CPUs.

| Family | Local estimate (core-h per task) | Measured (CPU core-h) | Factor | Notes |
|---|---|---|---|---|
| R8-3a, first line (H x0.35 node 0, I = 2.5e6) | 0.1 | 0.33 | 3.3 | 170 s, 87 % of 8 CPUs, RSS 16.5 GB |
| R8-3a, strongest shot (H x0.5 node 23, 5.48e15; added) | 0.1 | 1.13 | 11 | out of memory at 32 GB; 937 s at 128 GB, RSS 41.0 GB, 54 % CPU |
| R8-4 (field, Γ–M index 39 = 2 V/Å) | 0.3 | 0.0055 | 0.02 | 20 s, **single-threaded** (1 of 8 CPUs) |
| R8-4 (breakdown, Γ–M 10 n_c; added) | – | 0.047 | – | 172 s, single-threaded |
| R8-5 (40°) | 6 | 2.55 | 0.43 | 1208 s, 95 % CPU, RSS 0.9 GB (far below the 30 h stop limit) |
| R8-6 (phase 0, ε = 0.01) | 0.25 | 0.31 | 1.24 | 162 s, 86 % CPU |

The first R8-3a line is the weakest node, so the strongest R8-3a shot was calibrated as well. One R8-4 breakdown task was calibrated in the same job.

### Measured runtimes per class and family against the estimates (production)

| Family (class, CPUs) | Tasks | Estimate (core-h/task) | Measured allocated core-h/task | Longest task |
|---|---|---|---|---|
| R8-3a (short, 8) | 128 | 0.1 | 1.47 | 1.11 h (1 TIMEOUT at 1:01, rerun 16 min) |
| R8-4 (short, 1) | 86 | 0.3 | 0.018 | 0.12 h |
| R8-5 (long, 8) | 11 | 6 | 2.58 | 0.69 h |
| R8-6 (medium, 8) | 9 | 0.25 | 0.35 | 0.07 h |
| R8-1 3D (long, 8) | 16 | 2.5 | 3.23 | 0.95 h |
| R8-1 1D/SFA (short, 8) | 32 | small | 0.02 | < 0.01 h |
| R8-2 (medium, 1) | 10 | 1.0 | 2.69 | 4.26 h |
| R8-3b, shots ≤ 4.8e14 (medium, 1) | 72 runs | 1.0 | 1.4–4.5 | 4.5 h |
| R8-3b, shots 6.6e14–7.9e14 (rerun, 1) | 7 runs | 1.0 | about 16 | 17.7 h |
| R8-3b, shots ≥ 8.5e14 | 11 runs | 1.0 | not measured (cancelled at 17.8 h) | – |

## Operational changes

Only resources changed: no task line, grid, pulse or tolerance was altered. Every changed file has its original kept as `.orig`.

1. **`submit_round8.sh`** (`submit_round8.sh.orig`, `submit_round8.diff`):
   - per-class `--time`, `--cpus-per-task` and `--mem-per-cpu` can be overridden through `T_<cls>`, `CPUS_<cls>` and `MEMCPU_<cls>`; the defaults are the originals;
   - R8-4 lines are split from the short list into `tasks_round8_<stage>_short1cpu.txt` and run on 1 CPU, under Della's CPU-utilization rule;
   - an optional `THROTTLE` was added but **not used**: no round-7 jobs were queued, and stage A's 234 tasks are below the QOS limits.
2. **Stage A** (Della wall-time rule, about 1.25× measured, minimum 01:01:00):
   - short R8-3a: 01:01:00, 8 CPUs × 8 GB (64 GB);
   - R8-4: 01:01:00, 1 CPU;
   - medium R8-6: 01:01:00;
   - long R8-5: 03:00:00, because the convergence partners were not calibrated.
3. **Stage B:** submitted with margins (long 12 h, medium 6 h, short 2 h) because these families were not calibrated.
   - R8-2 used 16 % of 8 CPUs, so after 16 minutes it was cancelled and resubmitted on 1 CPU with 8 GB (job 15260781).
   - One output written before the cancel (`x0.5_m0_velocity_dt1`, complete, written atomically) was kept.
   - The dependency of merge 15260019 was updated to the new job.
4. **`make_tasks_round8.py --stage C` crashed** with `TypeError: float() argument must be ... not 'ShotSet'`. `sample_intensities` returns a `ShotSet` dataclass in 2.12.9, but the builder expected a dict.
   - The fix is in the task builder, not the library (`make_tasks_round8.py.orig`, `make_tasks_round8.diff`): the ShotSet is passed on as a dict of its `intensities` and `weights`, which is what the existing dict branch intends.
   - The result is 90 R8-3b tasks.
5. **Stage C:** the 3D FE-DVR code is single-threaded, as R8-2 showed. Stage C used 1 CPU, 4 GB and 8 h.
   - 16 runs timed out and 2 ran out of memory. They were resubmitted on 1 CPU with 16 GB: 9 runs with a 2-day limit (15295027) and 9 with a 6-day limit (15295028). The reasons are in Failures.
6. **Resubmissions:** R8-3a task 62 timed out at 01:01 and was rerun with 3 h (15263584).
7. **User decision 2026-10-10:**
   - 15295027 (2 remaining runs), 15295028 (9 runs) and merge 15295029 were cancelled with `scancel`;
   - no partial outputs existed, because writes are atomic and R8-3b has no checkpoints; `failed/README_cancelled_R8-3b.txt` records this;
   - `merge_round8.py` was run by hand with `venv8`.

## Stage A

### R8-3 (SFA): electron clamp

Data: `summary_round8.json["r8_3a"]`; ends are in a.u. I_inv is the intensity at which the single-shot ends match the ensemble end (log-linear interpolation, as in the merge).

| Target, ⟨I⟩ | Measure | Ensemble end | I_inv | I_inv/⟨I⟩ |
|---|---|---|---|---|
| H, 2.10e14 | axis, scale-free | NaN | – | – |
| H | axis, fixed reference (3 Up) | 3.990 | 3.67e15 | 17.45 |
| H | all angles, scale-free | NaN | – | – |
| H | all angles, fixed reference | 3.927 | 1.60e14 | 0.76 |
| Ar, 1.45e14 | axis, scale-free | 2.578 | 2.54e15 | 17.45 |
| Ar | axis, fixed reference | 2.249 | 2.54e15 | 17.45 |
| Ar | all angles, scale-free | 2.612 | 9.37e13 | 0.64 |
| Ar | all angles, fixed reference | 2.238 | 2.54e15 | 17.45 |

* There are 16 single shots per target, 0.2–8 I_sat (`single_ends` and `single_intensities` in the summary).
* The single-shot ends are **not monotonic in intensity**. For H on the axis with the fixed reference, they run 2.70, 3.33, 4.00, 3.26, 2.12, … for 9.2e13–3.7e15.
* Several I_inv sit at the edge of the single-shot range: 3.67e15 is the strongest single shot, and the merge's `np.interp` clamps there. 17.45 × ⟨I⟩ is that edge.
* **c_e is therefore not determined from R8-3a.** No inverted value is an interior solution of a monotonic single-shot curve. This is listed as an open issue, and the data are reported as computed.

### R8-4: solid clamp, ZnO

| Direction | F_bd at n_c | F_bd at 3 n_c | F_bd at 10 n_c (V/Å) |
|---|---|---|---|
| Γ–M | **0.2908** | 0.3604 | 0.4647 |
| Γ–A | 0.3393 | 0.4372 | 0.4991 |

* **Share of the above-gap interband yield from shots beyond breakdown**, criterion n_c, x = 0.05 / 0.1 / 0.2 / 0.5:
  - Γ–M: M = 1 gives 0.0014 / 0.066 / 0.322 / 0.642; M = 4 gives ~0 / ~0 / 0.0096 / 0.354.
  - Γ–A: M = 1 gives 0.0001 / 0.0079 / 0.123 / 0.693; M = 4 gives ~0 / ~0 / 0.0010 / 0.154.
  - All 48 ensembles (2 directions × 3 criteria × 4 x × 2 M) are in `summary_round8.json["r8_4"]`.
* **Capped shots: 0** in every ensemble.
* **quadrature_change** (102 against 54 nodes, or 54 against 30 where the merge used 54): the largest value is 0.0249, at Γ–A 10 n_c x = 0.5 M = 1 (0.836 against 0.811). **Flag: 2 ensembles are above 0.01**, Γ–A 10 n_c M = 1 at x = 0.2 (0.0131) and x = 0.5 (0.0249). All others are ≤ 0.0073.
* **`interband_ceiling_order` = 1.0 in both directions: anomaly.** The merge takes `orders[argmax(Ib[-1])]` over **all** orders, and order 1 (the below-gap response at the fundamental) dominates.
  - Restricted to above-gap orders (> q_gap = 8.65), a read-only check (`ops_r8_4_ceiling.py`, `ops_r8_4_ceiling.txt`) gives H14 (Γ–M) and H11 (Γ–A) at 2 V/Å, H15 and H9 at 0.51 V/Å, and H9 and H9 at 0.30 V/Å.
  - **The registered "interband ceiling at the maximum-gap order" cannot be read from this field as merged.** Open issue.

### R8-5: tilted H2+, two-centre minimum

| θ | 0° | 10° | 20° | 30° | 40° | 50° | 60° | 70° | 80° | 80° (m_max 13) | 80° (l_max 60) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| minimum (a.u.) | **1.291** | 1.297 | 1.858 | 1.869 | 1.349 | 1.338 | 1.326 | 1.963 | 2.004 | **1.893** | 2.010 |
| depth | 140 | 130 | 237 | 830 | 118 | 62 | 80 | 115 | 34 | 84 | 31 |
| Ip-corrected bracket π/(R cos θ) | 1.234 | 1.272 | 1.397 | 1.645 | 2.102 | 2.986 | 4.935 | 10.55 | 40.9 | | |
| ⊥/∥ at the minimum | 0 | 0.22 | 3.17 | 40.0 | 2.23 | 1.08 | 0.44 | 6.04 | 6.63 | 1.11 | 5.89 |

* **The minimum does not follow R cos θ = π/k.** It stays at 1.29–2.01 a.u. while the bracket moves from 1.23 to 41 a.u., so fraction_of_bracket is negative from 40° on.
* Between 10°, 20–30°, 40–60° and 70–80° it jumps between about 1.3 and about 1.9 a.u., and ⊥/∥ near the minimum is large at 20–30° and 70–80°. The minimum finder may be tracking different spectral features at different angles. This is reported as computed; open issue.

### R8-6: aligned H2+ with a weak 2ω field

**The reference check failed** (Section 6). Per the user's decision, the **scores are excluded from all conclusions**; the merged values are listed only for completeness: H30 even/odd = 0.0111 against the prediction 877f0f4a, 2.49e-3.

## Stages B and C

### R8-1: C1 flagship, 3D vs 1D vs SFA on the same 16 samples

The setup is ⟨I⟩ = 0.5 I_sat_3D = 2.125e14 W/cm², with 5 response rows per sample. The merge replayed the builder against the dry-run rows (`tasks/r8_1_points.json`, sha256 `b65d4701…`) **without raising**, so the merge check passes.

g2 per order (bootstrap interval), H3 to H25:

| Order | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D | 12.2 | 10.2 | 7.78 | 5.25 | 3.18 | 3.53 | 3.50 | 3.05 | 4.66 | 4.25 | 6.28 | 5.00 |
| 3D interval | 4.9–14.7 | 4.6–14.1 | 3.7–8.5 | 2.9–6.1 | 2.2–4.0 | 2.5–5.2 | 2.5–4.7 | 2.2–3.9 | 3.0–6.0 | 3.0–5.8 | 3.6–7.6 | 3.3–7.6 |
| 1D | 5.69 | 4.83 | 3.76 | 6.37 | 6.17 | 6.49 | 7.07 | 5.36 | 7.86 | 7.73 | 6.56 | 9.66 |
| SFA | 2.27 | 4.59 | 4.09 | 3.13 | 2.64 | 3.32 | 4.39 | 3.35 | 6.99 | 2.64 | 3.25 | 2.89 |
| log10 g2, SFA − 3D | −0.73 | −0.34 | −0.28 | −0.22 | −0.08 | −0.03 | +0.10 | +0.04 | +0.18 | −0.21 | −0.29 | −0.24 |
| log10 g2, 1D − 3D | −0.33 | −0.32 | −0.32 | +0.08 | +0.29 | +0.26 | +0.31 | +0.24 | +0.23 | +0.26 | +0.02 | +0.29 |

* kappa_min (3D) falls from 185 (H3) to 3.2e-3 (H25). For 1D it falls from 652 to 7.2e-3; for the SFA it is 5e-6 to 1e-9.
* **IC checks.** The tolerance is to be set from the local SFA–1D comparison and the bootstrap spread, and it is not in the bundle. The numbers are listed for scoring, with no verdict here.

### R8-2: argon photoelectrons in 3D

Per-run values come from the `.npz` files; argon totals combine m = 0 + 2 × m = 1 (merge).

| Run | Yield (merge) | end (Up) | rescattered/direct | Cutoff law (Up) |
|---|---|---|---|---|
| x = 0.35, length | 0.0169 | 3.40 | 0.111 | 10.96 |
| x = 0.5, length | 0.0824 | 3.05 | 0.057 | 10.68 |
| x = 0.7, length | 0.2713 | 3.00 | 0.040 | 10.48 |
| x = 0.5, velocity, dt | **16.44** | NaN | 4.48 | 10.68 |
| x = 0.5, velocity, dt/2 | 0.0301 | 3.66 | 0.049 | 10.68 |

* **Gauge check:**
  - Length gauge: total yield ≤ 1 at every x. **PASS.**
  - Velocity gauge at dt: yield 16.4. The single m runs are also above 1: m = 0 gives 13.6 and m = 1 gives 1.42.
  - Between dt and dt/2 the velocity-gauge yield changes by a factor of about 550.
  - **This is the round-4 velocity-gauge artefact on photoelectrons. The velocity runs are reported and not used.** Even at dt/2, the velocity-gauge yield (0.030) and ionization (m = 0: 0.112 against 0.090 in the length gauge) differ from the length gauge.
* **Plateau end vs the cutoff law:** the `end_half` end is 3.0–3.4 Up, far below 10.007 Up + 0.538 Ip (10.5–11.0 Up). The scale-free end measure lands near the direct-electron end. Open issue.
* The length-gauge setup passes, so stage C was submitted.

### R8-3 (3D): electron clamp in 3D (R8-3b)

**Status: 79 of 90 runs finished** (53 shots; each argon shot combines its m = 0 and m = 1 runs).

**The 18 shots ≥ 6.6e14 W/cm² were rerun after timeouts and out-of-memory failures.** 7 runs finished (6.6e14–7.9e14, 15–18 h each). **The other 11 were cancelled on 2026-10-10 by user decision, as superseded by round 9's R8-3b.** Library 2.15.1 samples the 3D output by cutoff headroom; 2.12.9's 3D ends may be capped at the Nyquist order. The cancelled runs are:
- H 1.91e15, 3.83e15 and 4.30e15;
- Ar 8.50e14, 1.70e15, 3.40e15 and 3.81e15, with m = 0 and m = 1 each.

| Target, ⟨I⟩ | Measure | Ensemble end (a.u.) | I_inv | I_inv/⟨I⟩ | Single shots finished |
|---|---|---|---|---|---|
| H, 1.72e14 | axis, scale-free | NaN | – | – | 4 of 6 (0.2–2 I_sat) |
| H | axis, fixed reference | 3.265 | 9.57e13 | 0.56 | 4 |
| H | all angles, scale-free | NaN | – | – | 4 (1 NaN) |
| H | all angles, fixed reference | 3.689 | 9.57e13 | 0.56 | 4 |
| Ar, 1.52e14 | axis, scale-free | NaN | – | – | 3 of 6 (0.2–1 I_sat) |
| Ar | axis, fixed reference | 3.614 | 4.25e14 | 2.79 | 3 |
| Ar | all angles, scale-free | NaN | – | – | 3 (1 NaN) |
| Ar | all angles, fixed reference | NaN | – | – | 3 |

**Capping check** (`ops_r8_3b_capping.py`, `ops_r8_3b_capping.txt/json`; read-only). It evaluated all four end measures on each of the 53 shots (157 finite ends) and compared them with the energy-grid top and the record's Nyquist energy.

* The tSURFF surface record is sampled at 220 points per cycle, so its **Nyquist energy is 110 ω = 6.27 a.u.** That equals 10 Up at **2.9e14 W/cm²**: no shot above that intensity can show its 10 Up rescattering end below the Nyquist energy. 13 of the 53 finished shots are above it.
* **3 ends are flagged as capped**, all for the single shot H node102 (4.79e14 = I_sat). Its ends are 13.10, 13.57 and 14.53 a.u., at the top of its energy grid (14.69 a.u.) and far above the Nyquist energy.
* The ensemble shots' energy grid ends at 14 Up of the **mean** intensity: 4.57 a.u. for Ar and 5.14 a.u. for H.
  - That is below 10 Up of every shot above about 2e14 W/cm².
  - Those shots' spectra are cut off at the grid top (density at the top up to 3e-3 of the peak), and their fixed-reference ends are NaN.
  - The scale-free ensemble ends are NaN for both targets.
* **R8-3b does not determine c_e in 3D.** This is consistent with round 9 re-running R8-3b with 2.15.1.

## Section 6 checks

| Check | Outcome |
|---|---|
| R8-6: every final norm ≤ 1 | **PASS** (all 9 runs: final 0.99995, max ≤ 1) |
| R8-6: ε = 0 reference, even ≥ 100× below odd at H20–H30 | **FAILED.** Even/odd is 1.3e-3, **2.2e-2**, **8.3e-2**, 5.3e-4, 3.0e-3 and **2.8e-2** at H20 to H30 (merge measure). The family was stopped and reported; see the diagnosis below. |
| R8-5: θ = 0 minimum at 1.27–1.37 a.u. | **PASS** (1.2910) |
| R8-5: 80° partners move the minimum < 0.05 a.u. | l_max 60: 0.006, converged. **m_max 13: 0.111, NOT CONVERGED in m** |
| R8-4: breakdown field near 0.29 V/Å at n_c along Γ–M | **PASS** (0.2908) |
| R8-4: < 5 % of shots capped | **PASS** (0 in all 48 ensembles) |
| R8-4: quadrature_change, flag above 0.01 | **2 flagged**: Γ–A 10 n_c M = 1 at x = 0.2 (0.0131) and x = 0.5 (0.0249) |
| R8-2: yield ≤ 1; velocity gauge stable between dt and dt/2 | Length **PASS**. **Velocity: artefact** (16.4 against 0.030); not used. |
| R8-1: merge consistent with the dry run | **PASS** (no raise) |

**R8-6 diagnosis** (`ops_r8_6_check.py`, `ops_r8_6_check.txt/json`; read-only on the ε = 0 run; no rerun, no pulse, grid or merge change):
* **Not window leakage.** A synthetic odd-only dipole with the same envelope and the reference's odd strengths gives ≤ 2.3e-4 under the merge measure.
* **H22 and H24 fail through the denominator.** The odd peak at H23 is 5.3e-9, about 10⁻³ of its neighbours, consistent with the two-centre interference minimum near H23. That depresses the geometric-mean denominator used by the check; the even peaks there are about 1e-8 in absolute terms.
* **H30 fails partly through the measure.** The ±0.3-order window takes a maximum 0.15 orders off the harmonic. Sampled exactly at H30, the ratio is 4.5e-4, which passes.
* **A real even floor remains.** The even peaks are about 1e-8 to 1.7e-7, roughly 1e-3 to 2e-2 of typical odd peaks. The half-cycle antisymmetry residual of the dipole on the flat top is 1.35e-2 rms. Restricting to the flat top (16 cycles) still gives H24 = 2.4e-2 and H30 = 1.4e-2.
* **Conclusion:** the failure is mostly an artefact of the check's measure (a denominator inside the two-centre minimum, and an off-harmonic window maximum), on top of a genuine even floor of about 1e-3 of the odd orders. That floor is not 100× below the predicted signal (2.49e-3), so **R8-6 cannot score prediction 877f0f4a**. Scores excluded.

## Failures and their causes

| Task(s) | Outcome | Cause | Action |
|---|---|---|---|
| check_env with numpy 2.5.3 | r8_2 failed | numpy 2.5 `legroots` returns complex values, causing a FEDVRGrid casting error | numpy 2.4.6 (environment) |
| calib2 15259406_0 (R8-3a strongest shot) | out of memory at 32 GB | RSS 41 GB for 5.5e15 shots | R8-3a run at 64 GB |
| R8-3a 15259981_62 (H single shot node 14, 2.87e15) | TIMEOUT at 01:01 | strong single shots take about 1 h | rerun 3 h: 15263584, completed (16 min) |
| R8-2 15260017 | cancelled by the operator | single-threaded on 8 CPUs (16 %) | 1-CPU rerun 15260781, all completed |
| `make_tasks_round8.py --stage C` | TypeError (ShotSet) | builder/library API mismatch | builder fix (`.orig` kept) |
| R8-3b 15272245: 16 runs | TIMEOUT at 8 h (all shots ≥ 6.6e14) | `auto_grid(I)` grows the grid with intensity. At 4.8e14: l_max 100, dt 0.03. At 6.6e14–9.6e14: l_max 150, dt 0.01. At ≥ 1.7e15: l_max 200, dt 0.005. Cost is about 6× and 19–24× that of 4.8e14 (4.2 h), and there is no checkpoint. | reruns with 2 and 6 days |
| R8-3b 15272245_28, _29 (H single shots 1.9e15, 3.8e15) | out of memory at 4 GB | larger grid | reruns at 16 GB |
| R8-3b reruns: 2 runs in 15295027, 9 in 15295028 | **CANCELLED (user decision 2026-10-10)** | superseded by round 9 R8-3b (library 2.15.1) | none; no partial outputs |

## Core-hours per job (sacct, CPUTimeRAW = elapsed × allocated CPUs)

| Job | Content | State | core-h |
|---|---|---|---|
| 15259235 | calibration: R8-3a, R8-4, R8-6 | 3 COMPLETED | 0.79 |
| 15259236 | calibration: R8-5 40° | COMPLETED | 2.68 |
| 15259406 | calibration 2: R8-3a strongest, R8-4 breakdown | 1 out of memory, 1 COMPLETED | 0.44 |
| 15259504 | calibration 3: R8-3a strongest at 128 GB | COMPLETED | 2.08 |
| 15259981 | A short: R8-3a (128) | 127 COMPLETED, 1 TIMEOUT | 188.67 |
| 15259982 | A short1cpu: R8-4 (86) | 86 COMPLETED | 1.52 |
| 15259983 | A medium: R8-6 (9) | 9 COMPLETED | 3.15 |
| 15259984 | A long: R8-5 (11) | 11 COMPLETED | 28.34 |
| 15259985 | merge A | COMPLETED | 0.01 |
| 15260016 | B short: R8-1 1D/SFA (32) | 32 COMPLETED | 0.68 |
| 15260017 | B medium: R8-2 on 8 CPUs | 9 cancelled (operator), 1 COMPLETED | 11.18 |
| 15260018 | B long: R8-1 3D (16) | 16 COMPLETED | 51.67 |
| 15260019 | merge B | COMPLETED | 0.02 |
| 15260781 | R8-2 on 1 CPU (10) | 10 COMPLETED | 26.87 |
| 15263584 | R8-3a task 62 rerun | COMPLETED | 2.16 |
| 15272245 | C medium: R8-3b (90) | 72 COMPLETED, 16 TIMEOUT, 2 out of memory | 334.18 |
| 15272246 | merge C | COMPLETED | 0.01 |
| 15295027 | R8-3b rerun, 6.6e14–9.6e14 (9) | 7 COMPLETED, 2 CANCELLED (user) | 152.14 |
| 15295028 | R8-3b rerun, ≥ 1.7e15 (9) | 9 CANCELLED (user) | 160.53 |
| 15295029 | merge after reruns | CANCELLED (user) | 0.00 |
| **total** | | | **967.12** |

## Anomalies

Every failed or rerun task is in the failures table above. Every Section 6 check that failed or was flagged is in the Section 6 table above. Unexpected results:
* R8-3a single-shot ends are not monotonic, and its inversion sits at the edge of the range.
* The R8-5 minimum does not follow R cos θ = π/k.
* The R8-4 ceiling order is 1.0.
* The R8-2 end is at about 3 Up.

All of these are under Open issues.

## Open issues — to investigate later

1. **R8-6 reference check FAILED** (runs `r8_6_phase*_eps*`; data `results_round8/r8_6_phase0_eps0.npz`; `ops_r8_6_check.txt`).
   - **Error:** even/odd of the ε = 0 run is 2.2e-2, 8.3e-2 and 2.8e-2 at H22, H24 and H30, where ≤ 1e-2 is required.
   - **Suspected cause:** the check's measure (the geometric-mean denominator includes H23, which sits in the two-centre minimum at 5.3e-9; and the ±0.3-order window takes an off-harmonic maximum) on top of a genuine even floor of about 1e-3 of the odd orders (half-cycle residual 1.35 %).
   - **Consequence:** the 20-cycle flat top does not isolate the 2ω-induced even signal at the predicted 2.49e-3 level, and the R8-6 scores are excluded.
   - **To do:** a measure on exact harmonic frequencies with a per-order odd reference that is not inside the minimum; a longer flat top or more cycles in the analysis window; check the dipole's half-cycle antisymmetry against the propagation settings.
2. **R8-5 at 80° is not converged in m_max** (`r8_5_theta80_l50_m13` against `_l50_m10`). The minimum moves 2.004 → 1.893 a.u. (Δ = 0.111 > 0.05) and the depth 34 → 84. Suspected cause: m_max = 10 is too small for the strong m-coupling at large tilt. Also: the minimum does not follow R cos θ = π/k and jumps between about 1.3 and 1.9 a.u. with angle, so the minimum finder may switch features. Investigate with spectra plots and per-component minima.
3. **R8-4 quadrature_change above 0.01** for Γ–A, 10 n_c, M = 1: x = 0.2 gives 0.0131 (0.476 against 0.489), and x = 0.5 gives 0.0249 (0.836 against 0.811). Suspected cause: the high breakdown field (0.499 V/Å) puts the threshold split near the top of the field grid. Check with more nodes or a finer field grid near breakdown.
4. **R8-4 `interband_ceiling_order` = 1.0** (both directions). The merge's argmax runs over all orders and picks H1, the below-gap response. Above-gap argmax: H14 (Γ–M) and H11 (Γ–A) at 2 V/Å (`ops_r8_4_ceiling.txt`). The merge should restrict this to orders above the gap and to the field relevant to the prediction.
5. **R8-3b: 11 runs cancelled by user decision, superseded by round 9** (round 9's R8-3b with library 2.15.1, which samples the 3D output by cutoff headroom).
   - Task lines: `tasks/tasks_re_C_mid.txt` lines 8–9 and `tasks/tasks_re_C_high.txt` lines 1–9; H 1.91e15, 3.83e15 and 4.30e15; Ar 8.50e14, 1.70e15, 3.40e15 and 3.81e15, with m = 0 and 1 each.
   - **The R8-3b ends from 2.12.9 are limited by the output sampling.** The record's Nyquist energy is 6.27 a.u. (10 Up at 2.9e14). The 3 ends of H node102 are capped at the grid top (13.1–14.5 a.u.). The ensemble energy grid (14 Up of the mean) truncates shots above about 2e14.
   - The 3D c_e is undetermined; take it from round 9.
6. **R8-3a SFA inversion does not determine c_e.**
   - The single-shot ends are not monotonic in intensity.
   - Several I_inv are clamped at the end of the single-shot range by `np.interp` (3.67e15 for H and 2.54e15 for Ar, both 17.45 ⟨I⟩).
   - The scale-free ensemble ends for H are NaN.
   - Investigate the end measures on the angle-resolved densities, which are kept on scratch in full.
7. **R8-2 plateau end at 3.0–3.4 Up** against the cutoff law at 10.5–11.0 Up. The `end_half` measure appears to find the direct-electron edge, not the rescattering plateau end. Check the measure on `dPdEdOmega` near the polarization axis.
8. **R8-2 velocity gauge:** the round-4 artefact is confirmed on photoelectrons. The yield is 16.4 at dt (13.6 for m = 0 and 1.42 for m = 1, both > 1) and 0.030 at dt/2. Even at dt/2, the m = 0 ionization (0.112) differs from the length gauge (0.090). Not used.
9. **`make_tasks_round8.py` stage C `ShotSet` bug** (the builder expected a dict from `sample_intensities`). Fixed operationally in the builder; it should be fixed in the bundle source for round 9.
10. **R8-3b runtime and memory scale steeply with intensity** through `auto_grid`, and the runs have no checkpoint. Strong shots need 1–4 days on 1 CPU. Consider checkpointing the 3D workers.

## Returned files

In `ultrafastQ_round8_results.zip`:
- this report;
- `summary_round8.json`;
- `reference/summary_round7_used.json` and `.sha256`;
- `results_round8_compact.npz.xz`, the compact `.npz` outputs with `ops_pack_results.py`, `ops_unpack_results.py` and `README_RESULTS_COMPACT.md`. The full-precision tarball is on Della; its path is in the README;
- task lists, including `tasks/r8_1_points.json`;
- `commands_round8.log`;
- `logs/` of the failed and cancelled tasks;
- the `.orig` files with their changed versions and diffs;
- the operator check scripts and their outputs.
