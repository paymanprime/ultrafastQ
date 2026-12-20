# ultrafastQ Phase A — cluster report (library 2.20.0)

Della (account `ACCOUNT`, partition `cpu`; GPU via `--gres=gpu:1`), 13–14 Oct 2026. Bundle directory `/scratch/user/ufq_pA/phase_a_cluster_bundle`. Every command is in `commands_phase_a.log`. The numbers below come from `summary_phase_a.json`, written by merge job 15580643 (14 Oct 19:14), and from the files named.

## Summary
| Cell | Decision | Value | Tolerance |
|---|---|---|---|
| `qrs-3d-harmonics` (PA-2) | **inconsistent** | 6 usable configurations, all 3.42–4.57 dB rms | 3 dB rms |
| `qrs-3d-photoelectron-plateau-coulomb` (PA-3) | **inconsistent** | 3D(cut 20)/(SFA×QRS) = 16.5, 7.03, 7.79 at x = 0.35, 0.5, 0.7 | factor 3 |
| `scid-3d-live` (PA-4) | **consistent** | ≤ 0.074 dB rms; P_ground within 3.2e-4 (relative) | 1 dB, 1 % |
| PA-1 (no cell) | checks pass | full A100: Krylov 74.1×, batched 3D TDSE 12.5× (MIG slice in the merge: 39.5×, 11.9×) | — |

All Section-5 stop checks passed: PA-1, PA-2, PA-3 and PA-4. No task failed. All 38 native tasks, 15 Qprop runs, 4 + 2 SCID-TDSE runs and PA-1 have outputs. Phase A used 187.5 core-h in total (`core_hours_phase_a.tsv`).

## Environment
- **Library.** ultrafastQ 2.20.0, taken from the release archive `ultrafastq_v2_169.tar.xz` (sha256 ca984dba…4355). This matches the user's checksum. The private repository cannot be reached from Della, so there is no git clone.
- **CPU environment.** `venvPA` with Python 3.12.7, NumPy 2.5.4, numba 0.68.0 and JAX 0.11.2 (CPU).
- **GPU environment.** `venvPA_gpu` with jax/jaxlib 0.11.2 and jax-cuda12-plugin 0.11.2 (CUDA runtime 12.9.79). Node driver 610.57.04.
- **Environment check.** `check_env_phase_a.py` ended with ENVIRONMENT OK (job 15508941). The first check (15507583) failed only because the pa1 CPU smoke test needs JAX. Fix: `pip install jax` (CPU build) into venvPA, an environment change only.

## PA-1: engine harness on a GPU
The merge reads job 15513023. Della routed this one-GPU request to a MIG slice (NVIDIA A100 80GB PCIe MIG 3g.40gb, node-1). Results are in `results_phase_a/pa1/`.

| Check | MIG slice (15513023) | Full A100 80GB PCIe (15535864, `results_phase_a/pa1_fullgpu/`) |
|---|---|---|
| platform | gpu ✔ | gpu ✔ |
| Krylov GPU–CPU relative difference (≤ 1e-10) | 3.85e-14 ✔ | 2.89e-14 ✔ |
| batched-dipole GPU–CPU relative difference (≤ 1e-9) | 1.16e-13 ✔ | 1.16e-13 ✔ |
| speed-up `krylov_fixed_jax` (n = 10⁶) | 39.5× | 74.1× (0.0163 s vs 1.204 s) |
| speed-up `tdse3d_batch_jax` | 11.9× | 12.5× (1.108 s vs 13.81 s) |

The full-A100 rerun used `ops_pa1_fullgpu.sh`: the same script as `slurm_phase_a_gpu.sh` plus `--constraint=gpu80`, writing to a separate output directory. For `docs/performance.md`, the full-A100 numbers are the representative ones.

## PA-2: harmonics of He and Ar (`qrs-3d-harmonics`)
**Check PA-2: PASS.** All 14 native runs have `norm_final` ≤ 1 and depletion < 0.5; the largest depletion is 0.078 (Ar800 2e14).

| Config | N_c | QRS rms dB | SFA rms dB | phase rms QRS (rad) | native partners (dB) | Qprop vs native dB | usable | QRS ≤ 3 dB |
|---|---|---|---|---|---|---|---|---|
| He800_4.00e+14 | 64.6 | 4.06 | 5.86 | 1.60 | — | 0.282 | yes | no |
| He800_6.00e+14 | 89.0 | 4.47 | 5.68 | 1.49 | lmax 0.183, dt 0.056 | 0.893 | yes | no |
| He1600_2.00e+14 | 226.8 | 4.19 | 4.85 | 1.95 | — | 0.757 | yes | no |
| He1600_3.00e+14 | 324.4 | 4.03 | 4.45 | 1.72 | **lmax 1.206** | 0.962 | **no** | no |
| Ar800_1.50e+14 | 28.5 | 4.57 | 12.14 | 0.63 | — | 0.706 | yes | no |
| Ar800_2.00e+14 | 34.5 | 4.16 | 10.85 | 1.55 | lmax 0.038 | 0.621 | yes | no |
| Ar1600_8.00e+13 | 98.4 | 4.16 | 6.89 | 1.78 | — | **1.099** | **no** | no |
| Ar1600_1.20e+14 | 137.4 | 3.42 | 5.89 | 1.81 | lmax 0.329, dt 0.083 | 0.785 | yes | no |

**Decision: inconsistent.** Six configurations are usable, which meets the "at least six" requirement. Every one of the six lies above 3 dB; the worst is 4.57 dB (Ar800 1.5e14). The QRS correction lowers the rms below the plain SFA's in every configuration; for argon at 800 nm the improvement is large (12.1 → 4.6 dB and 10.9 → 4.2 dB).

**Two configurations are not usable:**
- **He1600 3e14.** The native l_max × 1.25 partner changes the peaks by 1.21 dB, so the native run is not converged in l_max under the prompt's partner rule.
- **Ar1600 0.8e14.** Qprop and native disagree by 1.10 dB. Halving Qprop's time step changed Qprop by only 0.099 dB, so this is not Qprop's time step.

**Cooper minimum (argon; order of 3D over SFA against the order from |C|²):**

| Config | 3D over SFA | from \|C\|² |
|---|---|---|
| Ar800 1.5e14 | H25 | H25 |
| Ar800 2e14 | H29 | H27 |
| Ar1600 0.8e14 | H53 | H53 |
| Ar1600 1.2e14 | H49 | H53 |

### Qprop (3.3)
**Build.** Qprop 3.2 from the rounds-1–7 tarball (sha256 441b3f0b…5df), built with `-march=x86-64-v3`; the original Makefile is kept as `Makefile.orig`. Build log: `qprop/build_qprop.log`.

**Driver.** I wrote `qprop/pa2_driver/` (`imag_prop_pa2`, `real_prop_pa2`, `potentials_pa2.hh`) and `qprop/pa2_qprop.py`. Qprop 3.2's propagator is velocity gauge only, so the driver works as follows:
- the length gauge is done by even–odd–even l-pair rotations;
- the atomic step is Qprop's own, with A = 0;
- the potential is Tong–Lin with the library's parameters;
- the output is the Ehrenfest acceleration.

**Driver check.** Hydrogen, length gauge, against the library's stored Qprop velocity-gauge spectra: 0.008 dB rms at 1e14 and 0.075 dB rms at 2e14.

**Time step at 1600 nm (change from the first merge).** At 1600 nm, Qprop's first time step (dt 0.05; 0.03 for He 3e14) was not converged. Halving it changed the He1600 2e14 peaks by 1.049 dB rms. The converged-time-step runs were therefore done at dt/2 for all four 1600-nm configurations, plus a dt/4 run for He1600 2e14 to check dt/2 (`qprop_dt_convergence.json`, from `ops_qprop_dtcheck.py`).

| Config | dt0.05 → dt/2 (dB) | dt/2 → dt/4 (dB) | native vs dt0.05 | native vs dt/2 |
|---|---|---|---|---|
| He1600 2e14 | 1.049 | 0.270 | 1.054 | 0.757 |
| He1600 3e14 | 1.159 | — | 1.461 | 0.962 |
| Ar1600 0.8e14 | 0.099 | — | 1.085 | 1.099 |
| Ar1600 1.2e14 | 0.287 | — | 0.745 | 0.785 |

- The dt/2 files are now the Qprop results (`results_phase_a/pa2_qprop/<key>.npz`). The dt-0.05 files are kept in `results_phase_a/pa2_qprop_dt0.05/`.
- The earlier merge (15535779, kept as `summary_phase_a_15535779_dt0.05.json`) decided "incomplete": only five configurations were usable, because He1600 2e14 failed Qprop agreement.
- **Converged Qprop grids.** He: dr 0.05. Ar: dr 0.0125.

  | Config | l_max | r_max | dt | samples per cycle |
  |---|---|---|---|---|
  | He800 4e14 | 100 | 250 | 0.03 | 400 |
  | He800 6e14 | 100 | 270.7 | 0.03 | 400 |
  | He1600 2e14 | 120 | 378.8 | 0.025 | 668 |
  | He1600 3e14 | 200 | 491.5 | 0.015 | 922 |
  | Ar800 1.5e14 | 60 | 200 | 0.05 | 400 |
  | Ar800 2e14 | 60 | 200 | 0.05 | 400 |
  | Ar1600 0.8e14 | 120 | 276.3 | 0.025 | 400 |
  | Ar1600 1.2e14 | 120 | 316 | 0.025 | 436 |

- The absorber is Qprop's r¹⁶ with amplitude 100. The 800-nm partners changed Qprop's peaks by 0.126 dB (He 6e14, dt/2) and 0.095 dB (Ar 2e14, dr/2).

## PA-3: argon photoelectron plateau with the Coulomb tail (`qrs-3d-photoelectron-plateau-coulomb`)
**Check PA-3: PASS.** Every closed-shell yield is ≤ 1; the largest is 0.325 (x 0.7, cut 20). The full-potential runs reproduce R8-2's plateau measure: full/round-8 = 0.99993, 0.99997 and 0.99991.

| x | P(4–8 Up)/P(0–2 Up): none / cut40 / cut20 | SFA | QRS factor | **cut20 / (SFA × QRS)** | full/cut40 | full/cut20 |
|---|---|---|---|---|---|---|
| 0.35 | 1.174e-2 / 1.210e-2 / 1.292e-2 | 1.113e-3 | 0.703 | **16.5** | 0.970 | 0.909 |
| 0.5 | 2.504e-3 / 1.942e-3 / 3.025e-3 | 5.84e-4 | 0.736 | **7.03** | 1.289 | 0.828 |
| 0.7 | 2.559e-3 / 1.933e-3 / 2.279e-3 | 2.36e-4 | 1.239 | **7.79** | 1.324 | 1.123 |

**Decision: inconsistent**, at all three intensities; the largest is log₁₀ 1.218 against the tolerance log₁₀ 3 = 0.477. The l_max × 1.5 partner (x 0.5, cut 20) changes the measure by 0.13 %, within the 15 % allowed. The Coulomb tail changes the measure by at most 32 %, so the factor 7–16 disagreement is not caused by the tail.

The 20 surface records (`*_record.npz`, 29.5–111 MB each, 1.29 GB in total) stay on the cluster in `results_phase_a/pa3/`. Their sizes are listed in `pa3_record_sizes.txt`.

## PA-4: SCID-TDSE against native (`scid-3d-live`)
**Check PA-4: PASS.** Each SCID-TDSE run reports its ground-state population and a spectrum to N_c.

**Source and build.** SCID-TDSE from https://github.com/MBI-Theory/scid-tdse, commit 4efacf32 (tag v2.0 in its history); git-archive sha256 09576253…0afc. Built with gfortran 11.5 `-O3 -march=x86-64-v3` and reference LAPACK/BLAS 3.9, without OpenMP. Build log: `scid/build_scid.log`. The backend is `scid_backend.py`.

**Gauge (deviation).** SCID-TDSE has no length-gauge propagator, so these runs are in velocity gauge. The field matches the library's to 1.3e-12.

**Grid (deviation from its default).**
- The log-uniform grid diverged at 2.5e14 (norm 1e41–1e64 from t ≈ 80). SCID's own grid test flags the junctions of the log-uniform grid (diagnosis tests T1–T6, `scid_tests/`).
- Production therefore uses a **uniform dr = 0.2** grid:
  - 1.0–2.0e14: 1000 points, l_max 60;
  - 2.5e14: 1250 points, l_max 100.
- All runs use dt 0.005, 400.9 samples per cycle and a Manolopoulos CAP (kmin 0.2, δ 0.2).

| I (W/cm²) | native vs SCID (dB rms, H9–N_c) | P_ground native | P_ground SCID | rel. diff | SCID vs stored Qprop (dB) |
|---|---|---|---|---|---|
| 1.0e14 | 0.024 | 0.98384 | 0.98386 | 1.5e-5 | 0.025 |
| 1.5e14 | 0.043 | 0.91495 | 0.91499 | 3.9e-5 | 0.039 |
| 2.0e14 | 0.074 | 0.79334 | 0.79348 | 1.8e-4 | 0.054 |
| 2.5e14 | 0.041 | 0.64173 | 0.64193 | 3.2e-4 | 0.058 |

**Decision: consistent.** SCID partners at 2.5e14: dt/2 changes the peaks by 2.4e-4 dB and P_ground by 6e-6; l_max 150 changes them by 2.5e-11 dB (see Open issues).

## Operational changes
- **Wall-time limits.** The class limits (4/16/72 h) were replaced by per-group limits taken from the calibrations (`tasks/sub/*.txt`, 7 arrays):
  - PA-2/PA-4: about 0.3 × the estimate, minimum 01:01:00;
  - PA-3: 3, 7 and 10 h.

  The lists were compared line by line with `tasks/tasks_phase_a_*.txt` and are identical; nothing was regenerated. pa4n 2.5e14 was completed by its calibration.
- **No throttle and no resubmissions of native tasks.** The automatic merge (15513020) ran before the SCID outputs existed and is kept as `summary_phase_a_auto_15513020.json`. The merge was then rerun by hand twice: 15535779, then 15580643 with the converged-time-step Qprop files. A first attempt at the last merge (15580640) was submitted without venvPA active and cancelled within seconds (logged in `commands_phase_a.log`).
- **PA-1** was repeated on a full A100, as described above.

## Runtimes against estimates (`task_costs_phase_a_measured.tsv`)
| Family / class | tasks | estimated h | measured h | ratio |
|---|---|---|---|---|
| PA-2 short / medium / long | 3 / 9 / 2 | 2.1 / 36.3 / 36.8 | 0.4 / 6.9 / 6.8 | 0.19–0.20 |
| PA-3 short / medium | 6 / 14 | 6.1 / 52.6 | 11.7 / 80.5 | 1.91 / 1.53 |
| PA-4 native short / medium | 3 / 1 | 1.8 / 2.1 | 0.3 / 0.35 | 0.17–0.19 |

**Calibrations.**
- pa4n 2.5e14: 0.35 h against an estimate of 2.09 h.
- pa2 He1600 3e14 lmax: about 3.3 h, extrapolated from the checkpoint (estimate 20.4 h); measured 3.75 h over 2 attempts.
- pa3 x0.7: its uncheckpointed tSURFF was cut at the 1-h limit and the task was rerun in production.

The PA-3 estimates are low by 1.5–1.9× because the 600 a.u. field-free propagation and tSURFF are not in the scaling.

**Core-hours by job group** (`sacct` CPUTimeRAW):

| Job group | jobs | core-h |
|---|---|---|
| native arrays | 37 | 104.7 |
| Qprop | 15 | 56.3 |
| SCID production + partners | 6 | 16.6 |
| SCID tests | 12 | 6.8 |
| calibrations | 3 | 2.35 |
| PA-1 (CPU cores of the GPU jobs) | 2 | 0.5 |
| environment and merge jobs | — | 0.4 |
| **Total** | | **187.5** |

## Open issues — to investigate later
1. **He1600 3e14, native l_max.** The native l_max × 1.25 partner changes the peaks by 1.21 dB (more than 1 dB), so this configuration is excluded. Fixing it would mean changing the settings (a larger l_max), which the rules forbid.
2. **Ar1600 0.8e14: Qprop vs native at 1.10 dB.** The difference is not Qprop's time step (dt/2 changes it by 0.099 dB). It may be Qprop's radial grid or l_max at 1600 nm, but this configuration has no native or Qprop partner to tell. It is excluded.
3. **QRS-corrected SFA misses the 3D harmonics by 3.4–4.6 dB.** This is a physics result, not a numerical failure: every usable configuration lies in this range, partners and Qprop agree, and the cell is inconsistent. The QRS phases also do not track 3D: the circular rms after a linear fit is 0.6–2.0 rad, no better than the plain SFA's.
4. **PA-3 plateau: 3D over SFA × QRS is 7–16.5.** R8-2's full-potential measure is reproduced to 1e-4, and the Coulomb tail changes the measure by at most 32 %. The disagreement therefore lies between the round-8 SFA plateau (with QRS factors 0.70–1.24) and 3D.
5. **SCID l_max-150 partner identical to 2.5e-11 dB.** Its P_ground agrees with the l_max-100 run to 13 digits, although the wall time grew from 12.0 to 16.0 ks. This may only mean the population above l = 100 is negligible, but the namelist's l_max should be checked.
6. **SCID-TDSE runs in velocity gauge on a uniform grid** (deviations above). The stated length gauge is not available in SCID-TDSE.

## Returned files
- `report_phase_a.md` and `summary_phase_a.json`, plus the earlier summaries (`summary_phase_a_15535779_dt0.05.json`, `summary_phase_a_auto_15513020.json`).
- `results_phase_a.tar.gz`: every `.npz`/`.json` under `results_phase_a/` except the `*_record.npz` files.
- `pa3_record_sizes.txt`.
- `qprop_dt_convergence.json`.
- `tasks/`, `task_costs_phase_a_measured.tsv`, `core_hours_phase_a.tsv` and `commands_phase_a.log`.
- `logs/check_env_15507583.out` (the only failed job).
- The Qprop driver (`qprop/pa2_driver/*.cc, *.hh, Makefile`, `qprop/pa2_qprop.py`) and `qprop/build_qprop.log`.
- `scid_backend.py`, `scid_tests/scid_backend_v1_loguniform.py` and `scid/build_scid.log`.
- The `ops_*` scripts.
- `.orig` files: `qprop/qprop_v3.2/src/base/Makefile(.orig)` and the SCID `Makefile(.orig)`.
