# Cluster round 7: results

Cluster: Princeton Della, partition `cpu`, account `ACCOUNT`, one core and 6 GB per task (`slurm_round7_array.sh`). anaconda3/2024.10, Python 3.12.7, venv in the bundle, **ultrafastq 2.8.2** (`pip install -e lib/ultrafastq[perf]`, numba 0.68). Environment fix (no library change): numpy 2.5.3's `legroots` returns complex values, so `FEDVRGrid` raised a casting error (smoke r7_1 and r7_11 FAIL); with `numpy<2.5` (2.4.6; the library requires numpy ≥ 2.0) all 14 smoke runs printed `ok`.

Dates: calibration submitted 2026-10-04 02:43 EDT; stage 1 submitted 04:11 EDT; stage 2 submitted 2026-10-05 22:58 EDT; the last task (an r7_7 rerun) ended as given in the job table below. Every command, in order, is in `commands_round7.log`.

**Total core-hours used (sacct CPUTimeRAW, 1 core per task): 1,453 core-h** (bundle estimate 975–1,785 core-h with R7-2 and R7-8, which are not in this bundle; 917 core-h after calibration for the submitted list).

| job | job id | array tasks | states | core-h |
|---|---|---|---|---|
| calibration | 14963793 | 15 | COMPLETED 15 | 28.2 |
| calibration, long (R7-13 α₀ 6) | 14963794 | 2 | COMPLETED 2 | 30.0 |
| stage 1 short A | 14966871 | 900 | COMPLETED 900 | 46.2 |
| stage 1 medium | 14966872 | 61 | COMPLETED 60, TIMEOUT 1 | 171.4 |
| stage 1 long | 14966873 | 24 | COMPLETED 24 | 311.5 |
| stage 1 short B | 14970789 | 707 | COMPLETED 690, FAILED 10, TIMEOUT 7 | 158.9 |
| merge (stage 1) | 14970790 | 1 | COMPLETED 1 | 0.0 |
| r7_7 rerun of short-B timeouts (48 h) | 14983677 | 7 | COMPLETED 5, TIMEOUT 2 | 196.4 |
| r7_7 rerun of medium timeout (48 h) | 15017091 | 1 | COMPLETED 1 | 16.4 |
| stage 2 part A | 15087762 | 190 | COMPLETED 190 | 314.9 |
| stage 2 part B | 15089012 | 194 | COMPLETED 194 | 70.4 |
| r7_7 H_1600_8c_M1_ppt rerun (5 d) | 15142832 | 2 | COMPLETED 2 | 108.7 |

### Runtime calibration

Calibration (job 14963793 / 14963794), measured against the bundle's laptop estimates: r7_10 saturation 1e14 456 s (est 0.07 h, 1.8×), 4e14 1,281 s (0.22 h, 1.6×), 1.2e15 9,277 s (1.45 h, 1.8×), importance shot is_x0.5_k32 22,321 s (3.88 h, 1.6×), velocity row 2.5e14 4,649 s (0.73 h, 1.8×); r7_11 Ar 9.48e13 m 0 417 s (0.08 h, 1.45×), 9.47e14 m 0 4,240 s (1.58 h, 0.75×); r7_1 32 cycles 1e15 34,474 s (5.56 h, 1.7×); r7_7 32 cycles adk 21,694 s (6.4 h, 0.94×); r7_14 one chunk 310 s (0.25 h); r7_9 187 s (0.15 h); r7_5 300 cycles w0 288 s (0.18 h); r7_12 1 mbar 380 s (0.40 h); r7_4 reference trajectory M10 105 s (0.06 h); r7_6 grid 1,420 s (6.0 h). All classes were within the factor-2 rule. **Change (operational):** the 3D estimates in `make_tasks_round7.py` were multiplied by 1.8 (`CAL3D`) for wall-time margin; original in `make_tasks_round7.py.orig`, diff in `make_tasks_round7.diff`. No task was split.

Measured runtimes per class and family (successful runs, from the `exit 0 after N s` line of each log; per-task values in `task_costs_round7_measured.tsv`):

| class (limit) | family | tasks | est. h (sum) | measured h (sum) | measured/est (median) | longest task h |
|---|---|---|---|---|---|---|
| short (4 h) | r7_1 | 50 | 26.8 | 21.6 | 0.90 | 1.50 |
| short (4 h) | r7_3 | 5 | 1.5 | 1.2 | 0.11 | 1.10 |
| short (4 h) | r7_4 | 920 | 33.2 | 25.1 | 0.70 | 0.05 |
| short (4 h) | r7_5 | 30 | 1.1 | 0.4 | 0.10 | 0.11 |
| short (4 h) | r7_7 | 32 | 22.4 | 248.5 | 3.98 | 54.46 |
| short (4 h) | r7_9 | 90 | 13.5 | 7.7 | 0.57 | 0.10 |
| short (4 h) | r7_10 | 323 | 63.5 | 56.8 | 0.94 | 1.29 |
| short (4 h) | r7_11 | 58 | 14.0 | 11.0 | 0.80 | 0.42 |
| short (4 h) | r7_12 | 82 | 41.8 | 12.7 | 0.33 | 0.22 |
| short (4 h) | r7_14 | 16 | 4.0 | 1.8 | 0.46 | 0.12 |
| medium (16 h) | r7_1 | 8 | 31.1 | 17.4 | 0.49 | 3.76 |
| medium (16 h) | r7_6 | 2 | 9.0 | 0.5 | 0.04 | 0.39 |
| medium (16 h) | r7_7 | 4 | 25.6 | 38.7 | 1.27 | 16.39 |
| medium (16 h) | r7_10 | 40 | 177.8 | 109.8 | 0.56 | 7.00 |
| medium (16 h) | r7_11 | 12 | 33.6 | 21.7 | 0.78 | 2.38 |
| long (72 h) | r7_1 | 2 | 19.5 | 18.6 | 0.95 | 9.58 |
| long (72 h) | r7_10 | 7 | 86.8 | 69.4 | 0.90 | 16.45 |
| long (72 h) | r7_11 | 2 | 16.8 | 14.4 | 0.86 | 7.28 |
| long (72 h) | r7_13 | 16 | 292.4 | 248.7 | 0.98 | 17.06 |
| stage 2 (16 h) | r7_11 ensembles | 384 | — | 385.0 | — | 8.63 |

The one family that did not follow its estimate is **r7_7**: its runtime does not scale as the (cycles/8)² used in the estimate. H_800_16c and H_1600_8c tasks (estimated 1.6 h, short class) ran 15–48+ h; they were resubmitted with 48 h and 5 d limits (they are not checkpointed, so each timeout restarted from zero).

## R7-1: native 3D hydrogen depletion at other pulses

| configuration | intensities | I_sat (W/cm²) | map | rms ln Y | points | K range |
|---|---|---|---|---|---|---|
| 1600nm_8c | 14 (2.000e+13–6.000e+14) | 3.749e+14 | `maps/hydrogen_1600nm_8c_ppt_exact.json` | 0.0114 | 9 | 0.928–1.289 |
| 800nm_4c | 16 (3.000e+13–1.200e+15) | 6.810e+14 | `maps/hydrogen_800nm_4c_ppt_exact.json` | 0.019 | 13 | 0.676–2.746 |
| 800nm_16c | 16 (3.000e+13–1.200e+15) | 3.475e+14 | `maps/hydrogen_800nm_16c_ppt_exact.json` | 0.0501 | 11 | 0.876–4.297 |
| 800nm_32c | 14 (3.000e+13–1.000e+15) | 2.731e+14 | `maps/hydrogen_800nm_32c_ppt_exact.json` | 0.0661 | 10 | 0.895–3.091 |

The SFA (ppt_exact) I_sat for the same pulses is not in `summary_round7.json` (the merge does not compute it); the calibration maps above are against ppt_exact, and K is the native/ppt_exact rate ratio over the fitted range.

## R7-3: Ar/Xe clamp factors with the corrected p-shell rates

| key | stored c | new c | stored I_sat | new I_sat | clamp level |
|---|---|---|---|---|---|
| Xe_800_8c_M1_adk | 1.2792 | 1.2792 | 2.459e+14 | 2.459e+14 | 53.28 |
| Xe_800_8c_M1_pptp | 1.2466 | 1.2533 | 1.211e+14 | 1.204e+14 | 32.85 |
| Ar_800_8c_M1_adk | 1.304 | 1.304 | 4.984e+14 | 4.984e+14 | 99.15 |
| Ar_800_8c_M1_pptp | 1.3399 | 1.3196 | 3.185e+14 | 3.167e+14 | 68.84 |
| Ar_1600_13c_K1_exp | 1.3788 | 1.411 | 2.631e+14 | 2.594e+14 | 383.8 |

The adk keys are unchanged (the f(1, ±1) correction acts on the p-shell rates only); the ppt_p and exp keys move by 0.5–2.3 % in c.

## R7-4: estimators against the 10⁴-shot reference

10 replicas per estimator and n. Bias = mean end − reference end; spread = replica standard deviation; coverage = fraction of replicas whose 68 % interval contains the reference end.

| mean / level | reference end | estimator | mean end | bias | spread | 68 % coverage |
|---|---|---|---|---|---|---|
| intensity_M1_x0.35 | 70.59 | importance_k4_n128 | 69.59 | -1.006 | 1.403 | 0.55 |
|  |  | importance_k4_n512 | 69.89 | -0.7 | 0.898 | 0.6 |
|  |  | importance_k7_n128 | 69.7 | -0.887 | 1.401 | 0.65 |
|  |  | importance_k7_n512 | 69.55 | -1.043 | 0.92 | 0.8 |
|  |  | plain_k0_n128 | 69.84 | -0.756 | 2.149 | 0.7 |
|  |  | plain_k0_n512 | 69.54 | -1.056 | 1.371 | 0.8 |
|  |  | qmc_k0_n128 | 69.79 | -0.8 | 1.263 | 0.8 |
|  |  | qmc_k0_n512 | 70.07 | -0.525 | 0.696 | 1 |
|  |  | stratified_k0_n128 | 69.67 | -0.918 | 1.086 | 0.95 |
|  |  | stratified_k0_n512 | 69.95 | -0.637 | 0.729 | 1 |
| intensity_M1_x0.5 | 72.47 | importance_k4_n128 | 72.6 | 0.131 | 1.338 | 0.8 |
|  |  | importance_k4_n512 | 72.28 | -0.187 | 0.888 | 0.65 |
|  |  | importance_k7_n128 | 72.57 | 0.1 | 1.48 | 0.7 |
|  |  | importance_k7_n512 | 72.22 | -0.244 | 0.713 | 0.85 |
|  |  | plain_k0_n128 | 72.27 | -0.194 | 2.141 | 0.9 |
|  |  | plain_k0_n512 | 72.46 | -0.00625 | 1.432 | 0.7 |
|  |  | qmc_k0_n128 | 72.28 | -0.181 | 0.86 | 0.95 |
|  |  | qmc_k0_n512 | 72.43 | -0.0375 | 0.416 | 1 |
|  |  | stratified_k0_n128 | 72.34 | -0.125 | 0.88 | 1 |
|  |  | stratified_k0_n512 | 72.52 | 0.05 | 0.352 | 1 |
| trajectory_M10_x0.35 | 57.72 | energy-stratified_k3_n128 | 55.91 | -1.812 | 5.656 | 0.3 |
|  |  | energy-stratified_k3_n512 | 55.16 | -2.561 | 1.974 | 0.5 |
|  |  | importance_k3_n128 | 55.94 | -1.787 | 4.945 | 0.5 |
|  |  | importance_k3_n512 | 57.4 | -0.325 | 2.143 | 0.7 |
|  |  | qmc_k3_n128 | 57.16 | -0.562 | 4.834 | 0.6 |
|  |  | qmc_k3_n512 | 56.66 | -1.062 | 1.408 | 0.5 |
| trajectory_M10_x0.5 | 62.47 | energy-stratified_k3_n128 | 70.58 | 8.109 | 20.42 | 0.5 |
|  |  | energy-stratified_k3_n512 | 62.38 | -0.0875 | 1.512 | 0.7 |
|  |  | importance_k3_n128 | 63.83 | 1.362 | 4.356 | 0.5 |
|  |  | importance_k3_n512 | 63.52 | 1.049 | 2.589 | 0.8 |
|  |  | qmc_k3_n128 | 62.79 | 0.325 | 2.779 | 0.9 |
|  |  | qmc_k3_n512 | 62.86 | 0.387 | 1.95 | 0.7 |
| trajectory_M2_x0.35 | 67.09 | energy-stratified_k3_n128 | 67.64 | 0.55 | 2.17 | 0.7 |
|  |  | energy-stratified_k3_n512 | 67.12 | 0.025 | 1.047 | 0.8 |
|  |  | importance_k3_n128 | 67.09 | -1.421e-14 | 1.77 | 0.8 |
|  |  | importance_k3_n512 | 67.75 | 0.662 | 1.115 | 0.3 |
|  |  | qmc_k3_n128 | 67.42 | 0.325 | 2.491 | 0.6 |
|  |  | qmc_k3_n512 | 67.04 | -0.05 | 1.056 | 0.8 |
| trajectory_M2_x0.5 | 71.34 | energy-stratified_k3_n128 | 71.4 | 0.0625 | 1.166 | 1 |
|  |  | energy-stratified_k3_n512 | 70.99 | -0.35 | 1.274 | 0.6 |
|  |  | importance_k3_n128 | 70.82 | -0.525 | 2.02 | 0.6 |
|  |  | importance_k3_n512 | 71.18 | -0.162 | 1.053 | 0.5 |
|  |  | qmc_k3_n128 | 71.15 | -0.187 | 2.053 | 0.6 |
|  |  | qmc_k3_n512 | 71.45 | 0.112 | 0.881 | 0.8 |
| trajectory_M4_x0.35 | 64.47 | energy-stratified_k3_n128 | 64.67 | 0.2 | 2.67 | 0.8 |
|  |  | energy-stratified_k3_n512 | 65.76 | 1.287 | 1.399 | 0.6 |
|  |  | importance_k3_n128 | 63.93 | -0.537 | 2.111 | 0.6 |
|  |  | importance_k3_n512 | 64.58 | 0.112 | 1.017 | 0.6 |
|  |  | qmc_k3_n128 | 65.82 | 1.349 | 3.188 | 0.7 |
|  |  | qmc_k3_n512 | 64.39 | -0.075 | 1.041 | 0.9 |
| trajectory_M4_x0.5 | 69.59 | energy-stratified_k3_n128 | 69.64 | 0.05 | 2.775 | 0.8 |
|  |  | energy-stratified_k3_n512 | 69.02 | -0.575 | 1.269 | 0.9 |
|  |  | importance_k3_n128 | 70.08 | 0.487 | 2.836 | 0.6 |
|  |  | importance_k3_n512 | 69.4 | -0.187 | 1.191 | 0.7 |
|  |  | qmc_k3_n128 | 69.69 | 0.1 | 2.857 | 0.9 |
|  |  | qmc_k3_n512 | 70.1 | 0.512 | 1.353 | 0.9 |

## R7-5: windowed kernel

| cycles, x | window | end(window) | end(window) − end(full) | rms of log spectra |
|---|---|---|---|---|
| c100_x0.5 | w1 | 130 (top of range) | 90.9 | 7.963 |
|  | w1.5 | 130 (top of range) | 90.9 | 7.363 |
|  | w2 | 45.07 | 5.97 | 6.045 |
|  | w3 | 41.1 | 2 | 3.501 |
| c100_x1.0 | w1 | 65.25 | 13.95 | 7.183 |
|  | w1.5 | 63.24 | 11.94 | 5.705 |
|  | w2 | 57.28 | 5.98 | 4.822 |
|  | w3 | 53.3 | 2 | 3.67 |
| c100_x1.5 | w1 | 67.54 | 10 | 4.109 |
|  | w1.5 | 65.56 | 8.02 | 3.849 |
|  | w2 | 61.51 | 3.97 | 2.699 |
|  | w3 | 59.45 | 1.91 | 2.406 |
| c300_x0.5 | w1 | 130 (top of range) | 88.96 | 9.39 |
|  | w1.5 | 130 (top of range) | 88.96 | 9.226 |
|  | w2 | 130 (top of range) | 88.96 | 8.845 |
|  | w3 | 130 (top of range) | 88.96 | 8.176 |
| c300_x1.0 | w1 | 130 (top of range) | 80.88 | 9.792 |
|  | w1.5 | 130 (top of range) | 80.88 | 9.422 |
|  | w2 | 130 (top of range) | 80.88 | 8.69 |
|  | w3 | 130 (top of range) | 80.88 | 7.381 |
| c300_x1.5 | w1 | 130 (top of range) | 72.8 | 9.244 |
|  | w1.5 | 130 (top of range) | 72.8 | 8.617 |
|  | w2 | 130 (top of range) | 72.8 | 7.428 |
|  | w3 | 130 (top of range) | 72.8 | 4.821 |

Ends of 129.99–130.0 are the top of the computed harmonic range (the 25-dB drop is not reached; see Open issues).

## R7-6: QED certificates

- **grid** — parameter grid spacing (R), schedule [0.15, 0.1, 0.075, 0.05, 0.025], observable [1.109655, 1.182161, 1.206308, 1.223044, 1.232866], tolerance 0.01, converged **True**. two-mode engine, 7 quanta per mode (relative tolerance)
  Observables at the finest point: R = 1.23287, n1 = 2.285e-06, n2 = 9.687e-08, g2_11 = 7390, g2_22 = 1.748e+06, g2_12 = 1.262e+05.
- **fock** — parameter fock_cutoff, schedule [2, 3, 4, 5, 6, 7], observable [5.347e-09, 2.039e-09, 1.23e-10, 5.08e-11, 1.105e-11, 3.581e-12], tolerance 1e-08, converged **True**. photon-number tail weight per mode; R = 2.18238, 1.22044, 1.15753, 1.11661, 1.11091, 1.10965
  Observables at the finest point: R = 1.10965, n1 = 2.272e-06, n2 = 8.636e-08, g2_11 = 5473, g2_22 = 1.620e+06, g2_12 = 9.918e+04.

Note that the grid and the Fock-cutoff certificates end at different R (1.233 at R-spacing 0.025 with 7 quanta; 1.110 at cutoff 7 with the default spacing): the grid observable moves 0.8 % between the last two spacings, and the two certificates were run at different fixed values of the other parameter.

## R7-7: unbiased clamp factors

B0 headroom, capped ends excluded (worker settings). κ is the reported tilt; the shot count is not in the merged summary.

| key | stored c (24 midpoint nodes) | c median [interval] | κ | c peak-envelope [interval] | κ |
|---|---|---|---|---|---|
| Ar_800_8c_M1_adk | 1.304 | 1.3525 [1.3394, 1.3658] | 7.046 | 1.2854 [1.2737, 1.2972] | 6.586 |
| Ar_800_8c_M1_pptp | 1.3399 | 1.3573 [1.3435, 1.3713] | 4.756 | 1.3046 [1.2945, 1.3149] | 2.38 |
| H_1600_8c_M1_adk | 1.4666 | 1.3711 [1.3586, 1.3838] | 5.509 | 1.3134 [1.3023, 1.3245] | 2 |
| H_1600_8c_M1_ppt | 1.4836 | 1.4186 [1.4065, 1.4309] | 2.201 | 1.414 [1.3977, 1.4305] | 4.13 |
| H_800_16c_M1_adk | 1.4992 | 1.4234 [1.4125, 1.4343] | 8.597 | 1.2441 [1.2302, 1.2581] | 2 |
| H_800_16c_M1_ppt | 1.5928 | 1.5402 [1.5287, 1.5518] | 5.031 | 1.3003 [1.2876, 1.3132] | 7.191 |
| H_800_32c_M1_adk | 1.5027 | 1.4683 [1.4455, 1.4915] | 7.976 | 1.1662 [1.1502, 1.1836] | 4.843 |
| H_800_32c_M1_ppt | 1.6656 | 1.6422 [1.6346, 1.6497] | 8.173 | 1.2482 [1.2354, 1.2611] | 4.747 |
| H_800_8c_M10_adk | 0.8132 | 0.9403 [0.9383, 0.9422] | 2 | 0.8627 [0.8554, 0.8702] | 2 |
| H_800_8c_M10_ppt | 0.8381 | 0.9297 [0.9218, 0.9378] | 2 | 0.8639 [0.858, 0.8699] | 2 |
| H_800_8c_M1_adk | 1.3322 | 1.3612 [1.3465, 1.3761] | 5.873 | 1.2683 [1.2579, 1.2788] | 4.191 |
| H_800_8c_M1_ppt | 1.4668 | 1.4684 [1.4563, 1.4806] | 8.164 | 1.3018 [1.2907, 1.3129] | 3.152 |
| H_800_8c_M2_adk | 1.2945 | 1.2389 [1.2349, 1.2428] | 3.436 | 1.1519 [1.1429, 1.1609] | 2.595 |
| H_800_8c_M2_ppt | 1.299 | 1.3346 [1.3244, 1.3448] | 4.582 | 1.198 [1.1893, 1.2069] | 2.076 |
| H_800_8c_M4_adk | 1.0753 | 1.1251 [1.1216, 1.1287] | 2.218 | 1.0304 [1.0238, 1.0371] | 2 |
| H_800_8c_M4_ppt | 1.1074 | 1.1626 [1.1539, 1.1713] | 2.791 | 1.0787 [1.0714, 1.0862] | 2 |
| Xe_800_8c_M1_adk | 1.2792 | 1.329 [1.3127, 1.3454] | 8.997 | 1.1673 [1.1571, 1.1776] | 8.196 |
| Xe_800_8c_M1_pptp | 1.2466 | 1.2796 [1.2664, 1.3053] | 3.042 | 1.1677 [1.1232, 1.2139] | 2 |

Not in the table: TDSE1D_800_8c_M1 and TDSE3D_800_8c_M1 (both measures) failed deterministically (see Failures / Open issues).

## R7-9: propagated-driver ensembles

Yields of H21, H41, H61 (16–84 % band where the merge gives it). Full spectra are in `summary_round7.json`.

| x | pressure | position | driver | H21 | H41 | H61 |
|---|---|---|---|---|---|---|
| 0.2 | 0.001 | -2.0 | gaussian | 6.530e+19 [5.81e+19, 7.17e+19] | 4.960e+16 [3.23e+16, 7.06e+16] | 7.498e+11 [3.32e+11, 1.19e+12] |
| 0.2 | 0.001 | -2.0 | propagated | 6.530e+19 [5.81e+19, 7.17e+19] | 5.010e+16 [3.28e+16, 7.09e+16] | 7.840e+11 [3.45e+11, 1.24e+12] |
| 0.2 | 0.001 | -1.0 | gaussian | 6.400e+20 [5.77e+20, 6.86e+20] | 1.802e+19 [1.57e+19, 2.02e+19] | 3.050e+15 [2.36e+15, 3.87e+15] |
| 0.2 | 0.001 | -1.0 | propagated | 6.448e+20 [5.82e+20, 6.91e+20] | 1.933e+19 [1.69e+19, 2.17e+19] | 2.799e+15 [2.14e+15, 3.56e+15] |
| 0.2 | 0.001 | 0.0 | gaussian | 1.576e+21 [1.44e+21, 1.68e+21] | 4.517e+19 [3.96e+19, 4.95e+19] | 1.903e+17 [1.59e+17, 2.14e+17] |
| 0.2 | 0.001 | 0.0 | propagated | 1.598e+21 [1.46e+21, 1.70e+21] | 4.864e+19 [4.28e+19, 5.32e+19] | 1.750e+17 [1.47e+17, 1.98e+17] |
| 0.2 | 0.001 | 1.0 | gaussian | 7.688e+20 [6.96e+20, 8.29e+20] | 4.246e+19 [3.71e+19, 4.77e+19] | 1.320e+16 [1.04e+16, 1.68e+16] |
| 0.2 | 0.001 | 1.0 | propagated | 7.691e+20 [6.96e+20, 8.29e+20] | 4.303e+19 [3.76e+19, 4.84e+19] | 1.363e+16 [1.07e+16, 1.73e+16] |
| 0.2 | 0.001 | 2.0 | gaussian | 6.730e+19 [6.00e+19, 7.39e+19] | 6.870e+16 [4.46e+16, 9.81e+16] | 7.535e+12 [3.25e+12, 1.15e+13] |
| 0.2 | 0.001 | 2.0 | propagated | 6.726e+19 [6.00e+19, 7.38e+19] | 6.817e+16 [4.41e+16, 9.77e+16] | 7.601e+12 [3.28e+12, 1.16e+13] |
| 0.2 | 0.01 | -2.0 | gaussian | 5.279e+21 [4.70e+21, 5.79e+21] | 5.451e+17 [3.64e+17, 7.33e+17] | 5.933e+12 [2.57e+12, 9.03e+12] |
| 0.2 | 0.01 | -2.0 | propagated | 5.279e+21 [4.70e+21, 5.79e+21] | 5.942e+17 [3.78e+17, 8.12e+17] | 4.400e+12 [1.83e+12, 6.96e+12] |
| 0.2 | 0.01 | -1.0 | gaussian | 4.026e+22 [3.59e+22, 4.39e+22] | 1.187e+20 [1.03e+20, 1.33e+20] | 1.630e+16 [1.26e+16, 2.02e+16] |
| 0.2 | 0.01 | -1.0 | propagated | 4.180e+22 [3.72e+22, 4.55e+22] | 1.267e+20 [1.09e+20, 1.44e+20] | 1.184e+16 [9.01e+15, 1.49e+16] |
| 0.2 | 0.01 | 0.0 | gaussian | 8.347e+22 [7.71e+22, 8.88e+22] | 4.571e+20 [3.94e+20, 5.04e+20] | 2.932e+17 [2.51e+17, 3.25e+17] |
| 0.2 | 0.01 | 0.0 | propagated | 7.972e+22 [7.35e+22, 8.55e+22] | 4.696e+20 [3.96e+20, 5.22e+20] | 5.457e+17 [4.70e+17, 6.09e+17] |
| 0.2 | 0.01 | 1.0 | gaussian | 4.955e+22 [4.45e+22, 5.38e+22] | 1.940e+20 [1.69e+20, 2.17e+20] | 3.148e+16 [2.33e+16, 4.05e+16] |
| 0.2 | 0.01 | 1.0 | propagated | 5.080e+22 [4.56e+22, 5.49e+22] | 1.825e+20 [1.57e+20, 2.04e+20] | 2.736e+16 [2.04e+16, 3.54e+16] |
| 0.2 | 0.01 | 2.0 | gaussian | 5.263e+21 [4.69e+21, 5.78e+21] | 1.081e+18 [6.98e+17, 1.49e+18] | 2.136e+12 [9.51e+11, 3.22e+12] |
| 0.2 | 0.01 | 2.0 | propagated | 5.238e+21 [4.67e+21, 5.75e+21] | 1.093e+18 [6.91e+17, 1.54e+18] | 1.938e+12 [8.92e+11, 2.89e+12] |
| 0.2 | 0.1 | -2.0 | gaussian | 5.060e+22 [4.56e+22, 5.61e+22] | 9.894e+17 [7.04e+17, 1.32e+18] | 1.028e+13 [4.38e+12, 1.56e+13] |
| 0.2 | 0.1 | -2.0 | propagated | 4.456e+22 [4.01e+22, 4.91e+22] | 3.960e+17 [2.91e+17, 5.17e+17] | 3.524e+12 [1.37e+12, 5.25e+12] |
| 0.2 | 0.1 | -1.0 | gaussian | 4.457e+23 [3.90e+23, 4.87e+23] | 2.252e+20 [1.94e+20, 2.49e+20] | 5.990e+16 [4.55e+16, 7.47e+16] |
| 0.2 | 0.1 | -1.0 | propagated | 4.561e+23 [3.98e+23, 5.01e+23] | 1.090e+20 [9.51e+19, 1.20e+20] | 2.321e+16 [1.60e+16, 3.18e+16] |
| 0.2 | 0.1 | 0.0 | gaussian | 9.030e+23 [8.30e+23, 9.61e+23] | 7.957e+20 [6.80e+20, 8.83e+20] | 2.576e+18 [2.18e+18, 2.91e+18] |
| 0.2 | 0.1 | 0.0 | propagated | 1.015e+24 [9.35e+23, 1.10e+24] | 1.031e+21 [8.39e+20, 1.18e+21] | 5.758e+18 [4.19e+18, 7.31e+18] |
| 0.2 | 0.1 | 1.0 | gaussian | 3.835e+23 [3.35e+23, 4.22e+23] | 2.241e+20 [1.96e+20, 2.50e+20] | 7.100e+16 [5.59e+16, 9.04e+16] |
| 0.2 | 0.1 | 1.0 | propagated | 4.061e+23 [3.55e+23, 4.44e+23] | 1.385e+20 [1.19e+20, 1.53e+20] | 4.741e+16 [3.70e+16, 5.98e+16] |
| 0.2 | 0.1 | 2.0 | gaussian | 3.573e+22 [3.17e+22, 3.97e+22] | 1.104e+18 [8.12e+17, 1.44e+18] | 1.108e+13 [4.35e+12, 1.75e+13] |
| 0.2 | 0.1 | 2.0 | propagated | 3.022e+22 [2.70e+22, 3.35e+22] | 7.841e+17 [5.68e+17, 1.01e+18] | 6.644e+12 [2.86e+12, 1.01e+13] |
| 0.5 | 0.001 | -2.0 | gaussian | 1.820e+21 [1.65e+21, 1.95e+21] | 9.178e+19 [8.04e+19, 1.04e+20] | 1.108e+16 [8.52e+15, 1.38e+16] |
| 0.5 | 0.001 | -2.0 | propagated | 1.826e+21 [1.65e+21, 1.96e+21] | 9.410e+19 [8.24e+19, 1.06e+20] | 1.163e+16 [8.91e+15, 1.45e+16] |
| 0.5 | 0.001 | -1.0 | gaussian | 4.965e+21 [4.58e+21, 5.29e+21] | 2.748e+20 [2.39e+20, 2.98e+20] | 3.511e+17 [2.91e+17, 3.98e+17] |
| 0.5 | 0.001 | -1.0 | propagated | 5.040e+21 [4.65e+21, 5.37e+21] | 2.985e+20 [2.60e+20, 3.24e+20] | 3.446e+17 [2.86e+17, 3.92e+17] |
| 0.5 | 0.001 | 0.0 | gaussian | 6.684e+21 [6.23e+21, 7.00e+21] | 4.187e+20 [3.86e+20, 4.45e+20] | 1.950e+18 [1.77e+18, 2.16e+18] |
| 0.5 | 0.001 | 0.0 | propagated | 6.809e+21 [6.34e+21, 7.13e+21] | 4.373e+20 [4.03e+20, 4.64e+20] | 2.266e+18 [2.08e+18, 2.45e+18] |
| 0.5 | 0.001 | 1.0 | gaussian | 6.282e+21 [5.76e+21, 6.72e+21] | 6.699e+20 [5.82e+20, 7.32e+20] | 2.755e+18 [2.35e+18, 3.05e+18] |
| 0.5 | 0.001 | 1.0 | propagated | 6.303e+21 [5.78e+21, 6.74e+21] | 6.806e+20 [5.91e+20, 7.45e+20] | 2.868e+18 [2.45e+18, 3.17e+18] |
| 0.5 | 0.001 | 2.0 | gaussian | 1.962e+21 [1.78e+21, 2.11e+21] | 1.352e+20 [1.18e+20, 1.52e+20] | 1.169e+17 [9.01e+16, 1.49e+17] |
| 0.5 | 0.001 | 2.0 | propagated | 1.959e+21 [1.77e+21, 2.11e+21] | 1.348e+20 [1.18e+20, 1.52e+20] | 1.179e+17 [9.08e+16, 1.50e+17] |
| 0.5 | 0.01 | -2.0 | gaussian | 1.133e+23 [1.01e+23, 1.23e+23] | 3.828e+20 [3.28e+20, 4.28e+20] | 8.332e+16 [6.21e+16, 1.06e+17] |
| 0.5 | 0.01 | -2.0 | propagated | 1.173e+23 [1.05e+23, 1.27e+23] | 4.190e+20 [3.58e+20, 4.70e+20] | 6.563e+16 [4.69e+16, 8.54e+16] |
| 0.5 | 0.01 | -1.0 | gaussian | 2.362e+23 [2.19e+23, 2.49e+23] | 1.505e+21 [1.32e+21, 1.65e+21] | 1.834e+18 [1.61e+18, 2.01e+18] |
| 0.5 | 0.01 | -1.0 | propagated | 2.416e+23 [2.23e+23, 2.55e+23] | 1.739e+21 [1.51e+21, 1.91e+21] | 2.055e+18 [1.76e+18, 2.27e+18] |
| 0.5 | 0.01 | 0.0 | gaussian | 2.846e+23 [2.69e+23, 2.97e+23] | 2.934e+21 [2.71e+21, 3.08e+21] | 4.595e+18 [4.15e+18, 4.96e+18] |
| 0.5 | 0.01 | 0.0 | propagated | 2.166e+23 [2.03e+23, 2.29e+23] | 2.883e+21 [2.64e+21, 3.05e+21] | 6.841e+18 [6.07e+18, 7.46e+18] |
| 0.5 | 0.01 | 1.0 | gaussian | 3.310e+23 [3.07e+23, 3.50e+23] | 2.649e+21 [2.30e+21, 2.91e+21] | 4.449e+18 [3.73e+18, 5.01e+18] |
| 0.5 | 0.01 | 1.0 | propagated | 3.284e+23 [3.04e+23, 3.48e+23] | 2.410e+21 [2.10e+21, 2.64e+21] | 3.519e+18 [2.92e+18, 3.99e+18] |
| 0.5 | 0.01 | 2.0 | gaussian | 1.278e+23 [1.14e+23, 1.38e+23] | 6.607e+20 [5.69e+20, 7.35e+20] | 3.984e+16 [3.13e+16, 5.05e+16] |
| 0.5 | 0.01 | 2.0 | propagated | 1.299e+23 [1.16e+23, 1.40e+23] | 6.795e+20 [5.85e+20, 7.53e+20] | 3.829e+16 [2.99e+16, 4.78e+16] |
| 0.5 | 0.1 | -2.0 | gaussian | 9.967e+23 [8.66e+23, 1.09e+24] | 6.278e+20 [5.39e+20, 7.00e+20] | 1.622e+17 [1.23e+17, 2.04e+17] |
| 0.5 | 0.1 | -2.0 | propagated | 1.012e+24 [8.85e+23, 1.11e+24] | 2.990e+20 [2.60e+20, 3.35e+20] | 7.070e+16 [4.86e+16, 9.52e+16] |
| 0.5 | 0.1 | -1.0 | gaussian | 2.289e+24 [2.11e+24, 2.42e+24] | 2.652e+21 [2.34e+21, 2.92e+21] | 7.293e+18 [6.21e+18, 8.09e+18] |
| 0.5 | 0.1 | -1.0 | propagated | 2.353e+24 [2.14e+24, 2.51e+24] | 2.143e+21 [1.90e+21, 2.32e+21] | 5.057e+18 [4.25e+18, 5.65e+18] |
| 0.5 | 0.1 | 0.0 | gaussian | 1.966e+24 [1.83e+24, 2.11e+24] | 3.871e+21 [3.55e+21, 4.09e+21] | 2.547e+19 [2.26e+19, 2.85e+19] |
| 0.5 | 0.1 | 0.0 | propagated | 2.023e+24 [1.85e+24, 2.20e+24] | 5.810e+21 [5.05e+21, 6.61e+21] | 3.569e+19 [2.58e+19, 4.43e+19] |
| 0.5 | 0.1 | 1.0 | gaussian | 2.129e+24 [1.95e+24, 2.25e+24] | 2.746e+21 [2.41e+21, 3.04e+21] | 1.057e+19 [8.99e+18, 1.18e+19] |
| 0.5 | 0.1 | 1.0 | propagated | 2.442e+24 [2.24e+24, 2.61e+24] | 2.070e+21 [1.81e+21, 2.25e+21] | 5.792e+18 [4.89e+18, 6.50e+18] |
| 0.5 | 0.1 | 2.0 | gaussian | 8.910e+23 [7.81e+23, 9.81e+23] | 6.298e+20 [5.37e+20, 7.04e+20] | 1.686e+17 [1.30e+17, 2.18e+17] |
| 0.5 | 0.1 | 2.0 | propagated | 8.854e+23 [7.74e+23, 9.71e+23] | 3.612e+20 [3.11e+20, 3.97e+20] | 1.100e+17 [8.54e+16, 1.39e+17] |
| 1.0 | 0.001 | -2.0 | gaussian | 9.385e+21 [8.55e+21, 1.00e+22] | 7.710e+20 [6.51e+20, 8.53e+20] | 6.942e+17 [6.02e+17, 7.70e+17] |
| 1.0 | 0.001 | -2.0 | propagated | 9.448e+21 [8.62e+21, 1.01e+22] | 8.003e+20 [6.77e+20, 8.85e+20] | 7.611e+17 [6.59e+17, 8.43e+17] |
| 1.0 | 0.001 | -1.0 | gaussian | 1.281e+22 [1.20e+22, 1.35e+22] | 1.039e+21 [9.56e+20, 1.09e+21] | 1.930e+18 [1.75e+18, 2.15e+18] |
| 1.0 | 0.001 | -1.0 | propagated | 1.308e+22 [1.22e+22, 1.38e+22] | 1.136e+21 [1.04e+21, 1.20e+21] | 2.221e+18 [2.02e+18, 2.42e+18] |
| 1.0 | 0.001 | 0.0 | gaussian | 1.222e+22 [1.15e+22, 1.29e+22] | 1.213e+21 [1.14e+21, 1.27e+21] | 8.502e+18 [7.82e+18, 9.03e+18] |
| 1.0 | 0.001 | 0.0 | propagated | 1.248e+22 [1.17e+22, 1.32e+22] | 1.254e+21 [1.18e+21, 1.31e+21] | 1.183e+19 [1.07e+19, 1.25e+19] |
| 1.0 | 0.001 | 1.0 | gaussian | 1.644e+22 [1.54e+22, 1.73e+22] | 2.473e+21 [2.27e+21, 2.62e+21] | 1.641e+19 [1.42e+19, 1.81e+19] |
| 1.0 | 0.001 | 1.0 | propagated | 1.656e+22 [1.55e+22, 1.75e+22] | 2.512e+21 [2.30e+21, 2.66e+21] | 1.728e+19 [1.50e+19, 1.90e+19] |
| 1.0 | 0.001 | 2.0 | gaussian | 1.042e+22 [9.48e+21, 1.11e+22] | 1.194e+21 [1.01e+21, 1.32e+21] | 9.105e+18 [7.70e+18, 1.02e+19] |
| 1.0 | 0.001 | 2.0 | propagated | 1.042e+22 [9.48e+21, 1.11e+22] | 1.194e+21 [1.01e+21, 1.32e+21] | 9.178e+18 [7.76e+18, 1.03e+19] |
| 1.0 | 0.01 | -2.0 | gaussian | 4.795e+23 [4.43e+23, 5.14e+23] | 2.833e+21 [2.44e+21, 3.15e+21] | 6.474e+18 [5.47e+18, 7.23e+18] |
| 1.0 | 0.01 | -2.0 | propagated | 5.025e+23 [4.64e+23, 5.40e+23] | 3.175e+21 [2.70e+21, 3.50e+21] | 5.604e+18 [4.74e+18, 6.29e+18] |
| 1.0 | 0.01 | -1.0 | gaussian | 4.773e+23 [4.45e+23, 5.04e+23] | 4.957e+21 [4.55e+21, 5.24e+21] | 1.272e+19 [1.16e+19, 1.37e+19] |
| 1.0 | 0.01 | -1.0 | propagated | 4.569e+23 [4.26e+23, 4.85e+23] | 5.826e+21 [5.37e+21, 6.21e+21] | 1.301e+19 [1.15e+19, 1.41e+19] |
| 1.0 | 0.01 | 0.0 | gaussian | 5.224e+23 [4.95e+23, 5.49e+23] | 6.860e+21 [6.49e+21, 7.15e+21] | 1.789e+19 [1.64e+19, 1.91e+19] |
| 1.0 | 0.01 | 0.0 | propagated | 3.288e+23 [3.10e+23, 3.49e+23] | 5.652e+21 [5.29e+21, 5.97e+21] | 2.302e+19 [2.11e+19, 2.43e+19] |
| 1.0 | 0.01 | 1.0 | gaussian | 7.511e+23 [7.11e+23, 7.88e+23] | 8.544e+21 [7.78e+21, 9.09e+21] | 2.554e+19 [2.31e+19, 2.83e+19] |
| 1.0 | 0.01 | 1.0 | propagated | 6.909e+23 [6.45e+23, 7.30e+23] | 7.471e+21 [6.86e+21, 8.00e+21] | 1.943e+19 [1.75e+19, 2.17e+19] |
| 1.0 | 0.01 | 2.0 | gaussian | 5.813e+23 [5.35e+23, 6.24e+23] | 4.981e+21 [4.27e+21, 5.46e+21] | 2.787e+18 [2.36e+18, 3.11e+18] |
| 1.0 | 0.01 | 2.0 | propagated | 5.886e+23 [5.40e+23, 6.32e+23] | 4.676e+21 [3.99e+21, 5.18e+21] | 2.376e+18 [2.01e+18, 2.65e+18] |
| 1.0 | 0.1 | -2.0 | gaussian | 4.007e+24 [3.68e+24, 4.27e+24] | 4.312e+21 [3.71e+21, 4.76e+21] | 1.064e+19 [8.94e+18, 1.20e+19] |
| 1.0 | 0.1 | -2.0 | propagated | 4.253e+24 [3.90e+24, 4.57e+24] | 3.076e+21 [2.69e+21, 3.36e+21] | 6.950e+18 [5.91e+18, 7.86e+18] |
| 1.0 | 0.1 | -1.0 | gaussian | 4.200e+24 [3.92e+24, 4.45e+24] | 8.055e+21 [7.41e+21, 8.60e+21] | 3.966e+19 [3.57e+19, 4.35e+19] |
| 1.0 | 0.1 | -1.0 | propagated | 3.655e+24 [3.37e+24, 3.95e+24] | 9.212e+21 [8.50e+21, 9.83e+21] | 2.942e+19 [2.60e+19, 3.27e+19] |
| 1.0 | 0.1 | 0.0 | gaussian | 2.440e+24 [2.26e+24, 2.63e+24] | 7.079e+21 [6.60e+21, 7.53e+21] | 7.347e+19 [6.78e+19, 7.75e+19] |
| 1.0 | 0.1 | 0.0 | propagated | 2.057e+24 [1.85e+24, 2.31e+24] | 8.310e+21 [7.18e+21, 9.71e+21] | 9.460e+19 [7.60e+19, 1.14e+20] |
| 1.0 | 0.1 | 1.0 | gaussian | 3.610e+24 [3.35e+24, 3.87e+24] | 8.027e+21 [7.36e+21, 8.58e+21] | 6.158e+19 [5.52e+19, 6.80e+19] |
| 1.0 | 0.1 | 1.0 | propagated | 3.936e+24 [3.57e+24, 4.30e+24] | 7.225e+21 [6.55e+21, 7.82e+21] | 3.340e+19 [3.02e+19, 3.68e+19] |
| 1.0 | 0.1 | 2.0 | gaussian | 3.919e+24 [3.57e+24, 4.21e+24] | 4.246e+21 [3.65e+21, 4.68e+21] | 1.356e+19 [1.15e+19, 1.52e+19] |
| 1.0 | 0.1 | 2.0 | propagated | 4.010e+24 [3.65e+24, 4.34e+24] | 2.923e+21 [2.57e+21, 3.19e+21] | 7.970e+18 [6.77e+18, 8.94e+18] |

## R7-10: native 3D against Qprop

| I (W/cm²) | gauge | depletion | Qprop depletion | end | Qprop end | plateau dB | Qprop plateau dB |
|---|---|---|---|---|---|---|---|
| 2.500e+14 | length | 0.3582 | 0.35847 | 47.75 | 47.74 | -20.7 | -20.68 |
| 2.500e+14 | velocity | 0.3579 | 0.35847 | 47.75 | 47.74 | -20.68 | -20.68 |
| 2.000e+14 | velocity | 0.20661 | 0.20664 | **110 (range cap)** | 40.61 | -19.52 | -19.4 |
| 1.500e+14 | velocity | 0.085072 | 0.085102 | 34.12 | 34.11 | -20.06 | -20.1 |

Parity stop-check: length-gauge 2.5e14 row depletion 0.3582 vs Qprop 0.3585 (0.07 %), end 47.75 vs 47.735. **PASS.**

Saturation curve: 141 points; **I_sat native = 4.7873e+14 W/cm²** against 4.79e14 (-0.06 %; Qprop curve 4.7860e+14). **PASS** (< 1 %).

Ensembles (native vs stored ends):

| mean I | estimator | nodes/shots | complete | native end | stored end | Qprop round 4 |
|---|---|---|---|---|---|---|
| 5.000e+13 | Gauss nodes | 16 | True | 44 | 44.11 | — |
| 7.500e+13 | Gauss nodes | 16 | True | 56.5 | 56.48 | — |
| 1.000e+14 | Gauss nodes | 24 | True | 76.75 | 76.73 | — |
| 1.000e+14 | Gauss nodes | 16 | True | 70.5 | 70.48 | — |
| 1.500e+14 | Gauss nodes | 16 | True | 93.12 | 93.1 | — |
| 1.675e+14 | importance (kappa 3) | 48 | — | **110 (range cap)** | — | 88.99 (replicas 88.99, 88.99) |
| 2.000e+14 | Gauss nodes | 16 | True | **110 (range cap)** | 96.34 | — |
| 2.393e+14 | importance (kappa 3) | 48 | — | **110 (range cap)** | — | 93.86 (replicas 97.48, 102.1, 94.99) |
| 2.500e+14 | Gauss nodes | 16 | True | **110 (range cap)** | 95.22 | — |

Convergence pairs:

| I | varied | depletion | end |
|---|---|---|---|
| 1.903e+14 | dt | 0.183263 | 39.5 |
| 1.903e+14 | l_max | 0.183296 | 39.5 |
| 5.927e+14 | dt | 0.979686 | **110 (range cap)** |
| 5.927e+14 | l_max | 0.979377 | **110 (range cap)** |
| 1.161e+15 | dt | 0.999887 | **110 (range cap)** |
| 1.161e+15 | l_max | 0.999882 | **110 (range cap)** |
| 2.500e+15 | dt | 0.999681 | **110 (range cap)** |
| 2.500e+15 | l_max | 0.999705 | **110 (range cap)** |

ATI (1e14, 8 cycles): yield 0.014 (ionization 0.0143); stored: {"E_drop_1e-3_au": 1.035, "E_drop_over_Up": 4.7205, "peak_spacing_au": 0.055, "omega_au": 0.057, "yield_0.005_2au": 0.0138, "method": "i-SURFV at R = 100 a.u., l_max 60"}.

## R7-11: argon and xenon in 3D

**Ar**: 18 intensities 3.000e+13–1.500e+15; I_sat (3D closed shell) = 4.2504e+14 W/cm² (SFA ppt_p: 3.138e14); calibration map `maps/ar_800nm_8c_ppt_p_3d.json` rms ln Y 0.0416, 10 points, K 0.304–2.075.

| I | closed-shell depletion | single-atom end |
|---|---|---|
| 3.000e+13 | 2.579e-06 | 19 |
| 3.776e+13 | 1.287e-05 | 19.25 |
| 4.753e+13 | 6.269e-05 | 21 |
| 5.983e+13 | 2.831e-04 | 21.5 |
| 7.532e+13 | 0.00105 | 24.75 |
| 9.480e+13 | 0.00433 | 27.25 |
| 1.193e+14 | 0.0162 | 31.37 |
| 1.502e+14 | 0.0444 | 36 |
| 1.891e+14 | 0.125 | 42.25 |
| 2.380e+14 | 0.303 | 49 |
| 2.996e+14 | 0.558 | 57.87 |
| 3.771e+14 | 0.823 | 68 |
| 4.747e+14 | 0.971 | 79.5 |
| 5.975e+14 | 0.998 | **110 (range cap)** |
| 7.521e+14 | 1 | **110 (range cap)** |
| 9.467e+14 | 1 | **110 (range cap)** |
| 1.192e+15 | 1 | **110 (range cap)** |
| 1.500e+15 | 1 | **110 (range cap)** |

Stage 2 (48 + 48 importance shots, κ 3): end at 0.35 I_sat **110 (range cap)**, at 0.5 I_sat **110 (range cap)**; level **110 (range cap)**; **3D clamp factor c = 3.5291** — not meaningful: both ends sit at the range cap (see Open issues).

**Xe**: 18 intensities 2.000e+13–1.000e+15; I_sat (3D closed shell) = 1.4559e+14 W/cm²; calibration map `maps/xe_800nm_8c_ppt_p_3d.json` rms ln Y 0.0443, 10 points, K 0.393–4.355.

| I | closed-shell depletion | single-atom end |
|---|---|---|
| 2.000e+13 | 4.874e-04 | **110 (range cap)** |
| 2.518e+13 | 0.00168 | **110 (range cap)** |
| 3.169e+13 | 0.00501 | 16.88 |
| 3.989e+13 | 0.0175 | 17.5 |
| 5.021e+13 | 0.0517 | 19.12 |
| 6.320e+13 | 0.122 | 21.25 |
| 7.956e+13 | 0.291 | 23.25 |
| 1.001e+14 | 0.531 | 25.75 |
| 1.260e+14 | 0.817 | 29.62 |
| 1.587e+14 | 0.95 | 33.88 |
| 1.997e+14 | 0.997 | 38.25 |
| 2.514e+14 | 1 | 44.25 |
| 3.164e+14 | 1 | 52 |
| 3.983e+14 | 1 | **110 (range cap)** |
| 5.014e+14 | 1 | **110 (range cap)** |
| 6.311e+14 | 1 | **110 (range cap)** |
| 7.944e+14 | 1 | **110 (range cap)** |
| 1.000e+15 | 1 | **110 (range cap)** |

Stage 2 (48 + 48 importance shots, κ 3): end at 0.35 I_sat 39.88, at 0.5 I_sat 41.87; level 40.88; **3D clamp factor c = 0.1374**.

Ar against Qprop round 4: Qprop closed-shell I_sat 4.1027e+14 (native 4.2504e+14). Note from the merge: "Qprop's curve below about 5e14 W/cm^2 carries a velocity-gauge time-step artefact".

| I | P(m=±1) Qprop (Δt 0.01) | native | difference |
|---|---|---|---|
| 6.355e+14 | 0.7584 | 0.7482 | -0.0102 |
| 7.855e+14 | 0.5994 | 0.5880 | -0.0114 |
| 9.709e+14 | 0.4057 | 0.3980 | -0.0078 |
| 1.200e+15 | 0.2217 | 0.2180 | -0.0037 |

Stop-checks: valence energies Ar −0.5796893, Xe −0.4448126 a.u. (expected −0.5797, −0.4448); Ar closed-shell depletion 0.00433 at 9.48e13 and 0.0162 at 1.19e14, ≈ 0.005 at 1e14 (expected ≈ 0.006, not the 0.07 velocity-gauge artefact); length gauge. **PASS.**

## R7-12: (r, z, t) level

Coherent drivers (H21, H41, H61):

| I | pressure | position | H21 | H41 | H61 |
|---|---|---|---|---|---|
| 1.569e+14 | 0.001 | -1.0 | 2.103e+20 | 1.091e+12 | 3.019e+13 |
| 1.569e+14 | 0.001 | 0.0 | 3.603e+21 | 1.149e+15 | 2.546e+12 |
| 1.569e+14 | 0.001 | 1.0 | 2.651e+20 | 8.370e+11 | 3.363e+13 |
| 1.569e+14 | 0.01 | -1.0 | 1.710e+22 | 1.077e+14 | 2.972e+15 |
| 1.569e+14 | 0.01 | 0.0 | 2.836e+23 | 7.961e+16 | 3.750e+14 |
| 1.569e+14 | 0.01 | 1.0 | 2.059e+22 | 8.280e+13 | 3.315e+15 |
| 3.138e+14 | 0.001 | -1.0 | 8.200e+21 | 5.039e+15 | 2.154e+14 |
| 3.138e+14 | 0.001 | 0.0 | 3.237e+22 | 2.184e+21 | 2.540e+14 |
| 3.138e+14 | 0.001 | 1.0 | 8.182e+21 | 1.606e+16 | 2.702e+14 |
| 3.138e+14 | 0.01 | -1.0 | 6.175e+23 | 2.630e+17 | 2.025e+16 |
| 3.138e+14 | 0.01 | 0.0 | 7.159e+23 | 4.247e+23 | 3.778e+16 |
| 3.138e+14 | 0.01 | 1.0 | 6.511e+23 | 1.245e+18 | 2.689e+16 |
| 4.707e+14 | 0.001 | -1.0 | 2.874e+22 | 2.827e+20 | 3.495e+14 |
| 4.707e+14 | 0.001 | 0.0 | 4.657e+22 | 7.557e+21 | 9.729e+18 |
| 4.707e+14 | 0.001 | 1.0 | 3.454e+22 | 2.408e+21 | 9.054e+14 |
| 4.707e+14 | 0.01 | -1.0 | 1.667e+24 | 2.704e+21 | 3.842e+16 |
| 4.707e+14 | 0.01 | 0.0 | 7.111e+23 | 1.969e+23 | 1.797e+20 |
| 4.707e+14 | 0.01 | 1.0 | 2.097e+24 | 1.183e+23 | 9.579e+16 |
| 6.276e+14 | 0.001 | -1.0 | 5.686e+22 | 2.717e+21 | 3.608e+14 |
| 6.276e+14 | 0.001 | 0.0 | 5.261e+22 | 7.641e+21 | 8.568e+19 |
| 6.276e+14 | 0.001 | 1.0 | 5.816e+22 | 8.318e+21 | 6.249e+16 |
| 6.276e+14 | 0.01 | -1.0 | 2.082e+24 | 2.086e+23 | 8.153e+16 |
| 6.276e+14 | 0.01 | 0.0 | 1.193e+24 | 2.191e+23 | 3.426e+21 |
| 6.276e+14 | 0.01 | 1.0 | 2.550e+24 | 1.062e+24 | 4.388e+17 |

The R7-9 comparison (peak-intensity model) is in the R7-9 table above; the merge does not pair them row by row.

BSV ensemble: 58 shots merged (64 in the task list; 6 failed, see below; the merge's self-normalized mean drops their weights).

| order | yield | 16 % | 84 % |
|---|---|---|---|
| H11 | 2.299e+21 | 1.735e+21 | 2.751e+21 |
| H21 | 3.687e+23 | 2.903e+23 | 4.407e+23 |
| H31 | 5.452e+21 | 4.051e+21 | 6.636e+21 |
| H41 | 6.078e+22 | 4.217e+22 | 7.714e+22 |
| H51 | 1.301e+20 | 9.267e+19 | 1.588e+20 |
| H61 | 1.241e+20 | 7.819e+19 | 1.615e+20 |
| H71 | 1.275e+17 | 7.626e+16 | 1.768e+17 |
| H77 | 7.060e+16 | 4.351e+16 | 1.011e+17 |

`n_sfa_runs` over 82 task files: min 494, median 1788, max 2315 (≈ 2,880 expected on the production grid).

## R7-13: expansion routes against the exact QED (small back-action)

Relative deviations |route − exact|/|exact| at H3, H5, H7, H9 by order 0 / 1 / 2; driver photon numbers from seed 0.

| α₀ | r | route | H3 (o0/o1/o2) | H5 | H7 | H9 | n before → after | relative change |
|---|---|---|---|---|---|---|---|---|
| 6.0 | 0.0 | Wigner | 0.0629 / 0.0724 / 0.0792 | 1.74 / 2.08 / 2.35 | 1.48 / 1.84 / 2.13 | 1.15 / 1.27 / 1.41 | 36 → 36 | 1.265e-07 |
| 6.0 | 0.0 | Husimi | 0.0597 / 0.0658 / 0.0721 | 1.55 / 1.76 / 1.84 | 1.29 / 1.5 / 1.65 | 1.05 / 1.04 / 0.781 | 36 → 36 | 1.265e-07 |
| 8.0 | 0.0 | Wigner | 0.00916 / 0.00874 / 0.0128 | 0.411 / 0.456 / 0.563 | 1.13 / 1.18 / 1.24 | 1.01 / 1.19 / 1.43 | 64 → 63.99999 | -1.034e-07 |
| 8.0 | 0.0 | Husimi | 0.012 / 0.0114 / 0.0285 | 0.385 / 0.364 / 0.838 | 1.09 / 1.03 / 1.28 | 0.894 / 0.994 / 1.47 | 64 → 63.99999 | -1.034e-07 |
| 10.46 | 0.0 | Wigner | 0.00657 / 0.00619 / 0.00689 | 0.0465 / 0.0581 / 0.0577 | 0.198 / 0.211 / 0.196 | 0.882 / 1.07 / 1.8 | 109.4116 → 109.4115 | -6.142e-07 |
| 10.46 | 0.0 | Husimi | 0.0103 / 0.0062 / 0.00569 | 0.0432 / 0.0757 / 0.198 | 0.194 / 0.299 / 0.99 | 0.832 / 0.678 / 2.37 | 109.4116 → 109.4115 | -6.142e-07 |
| 10.46 | 0.3 | Wigner | 0.00517 / 0.00715 / 0.00856 | 0.0449 / 0.071 / 0.088 | 0.301 / 0.299 / 0.353 | 0.616 / 0.669 / 1.06 | 109.5043 → 109.5042 | -9.036e-07 |
| 10.46 | 0.3 | Husimi | 0.00751 / 0.00635 / 0.0109 | 0.021 / 0.0659 / 0.224 | 0.292 / 0.207 / 0.743 | 0.597 / 0.146 / 2.75 | 109.5043 → 109.5042 | -9.036e-07 |

Trend (order-0 Wigner deviation, median over H3–H9, against n̄ = α₀²; α₀ ≤ 4 from round 6):

| α₀ | r | n̄ | order-0 deviation | driver relative change |
|---|---|---|---|---|
| 1.0 | 0.0 | 1 | 1.749 | — |
| 2.0 | 0.0 | 4 | 1.445 | — |
| 3.0 | 0.0 | 9 | 1.561 | — |
| 4.0 | 0.0 | 16 | 1.387 | — |
| 6.0 | 0.0 | 36 | 1.315 | 1.265e-07 |
| 8.0 | 0.0 | 64 | 0.708 | -1.034e-07 |
| 10.46 | 0.0 | 109.4 | 0.122 | -6.142e-07 |
| 1.0 | 0.3 | 1 | 1.807 | — |
| 2.0 | 0.3 | 4 | 2.113 | — |
| 3.0 | 0.3 | 9 | 1.683 | — |
| 4.0 | 0.3 | 16 | 1.51 | — |
| 10.46 | 0.3 | 109.4 | 0.173 | -9.036e-07 |
| 1.0 | 0.5 | 1 | 2.525 | — |
| 2.0 | 0.5 | 4 | 2.275 | — |
| 3.0 | 0.5 | 9 | 1.747 | — |
| 4.0 | 0.5 | 16 | 1.524 | — |

Merge's reading rule: physics (back-action) if the order-0 deviation falls roughly as 1/n_bar together with the driver's relative photon change; a convention problem if it stays constant. The numbers are reported without further interpretation.

## R7-14: CEP ensembles at 1600 nm (47-point grid, current rates)

Complete CEPs: 0, 3pi4, pi2, pi4; incomplete: none. **I_sat from the CEP-0 depletion = 2.6097e+14 W/cm²** against the stored 2.631e+14 (-0.80 %).

| CEP | modes | end 0.35 | end 0.5 | end 0.7 | level | c | R | round 5 C3: c / R |
|---|---|---|---|---|---|---|---|---|
| 3pi4 | K1 | 370.7 | 387.4 | 390.4 | 379 | 1.3779 | 0.215 | 1.4419 / 0.609 |
| 3pi4 | K1.5244 | 360.8 | 380.7 | 388.8 | 370.8 | 1.3365 | 0.303 | 1.2869 / 0.611 |
| 3pi4 | kern2026 | 362.8 | 382.1 | 388 | 372.4 | 1.3448 | 0.274 | — |
| pi4 | K1 | 368.1 | 388.4 | 402.9 | 378.3 | 1.3780 | 0.382 | 1.4192 / 0.051 |
| pi4 | K1.5244 | 358.6 | 385.6 | 389.2 | 372.1 | 1.3469 | 0.336 | 1.3740 / 0.218 |
| pi4 | kern2026 | 358.8 | 385.2 | 388.9 | 372 | 1.3465 | 0.330 | — |
| 0 | K1 | 370.4 | 390.2 | 394 | 380.3 | 1.3867 | 0.259 | 1.5204 / 0.106 |
| 0 | K1.5244 | 362.6 | 374.6 | 392.3 | 368.6 | 1.3282 | 0.326 | 1.3646 / 0.498 |
| 0 | kern2026 | 363.1 | 374.6 | 391.4 | 368.8 | 1.3293 | 0.311 | — |
| pi2 | K1 | 374.7 | 386.2 | 388.5 | 380.4 | 1.3882 | 0.152 | 1.3481 / 0.038 |
| pi2 | K1.5244 | 369.2 | 376.4 | 387.4 | 372.8 | 1.3452 | 0.199 | 1.3394 / 0.055 |
| pi2 | kern2026 | 369.6 | 376.3 | 386.8 | 372.9 | 1.3458 | 0.188 | — |
| uniform | K1 | 370.6 | 387.4 | 392.4 | 379 | 1.3896 | 0.239 | 1.4065 / 0.285 |
| uniform | K1.5244 | 358.8 | 373 | 389 | 365.9 | 1.3225 | 0.331 | 1.3419 / 0.292 |
| uniform | kern2026 | 359.1 | 372.9 | 388.4 | 366 | 1.3232 | 0.320 | — |

## Failures and their causes

| task (file:line / log) | error | cause | action |
|---|---|---|---|
| r7_7 TDSE1D_800_8c_M1 median (`logs/ufq_r7_short_14970789_122.out`) | `ValueError: unknown rate model 'exact (1D)'` / `'exact (3D TDSE)'` | the stored point's rate model is not one the SFA `clamp_factor` re-estimation accepts (library) | deterministic; not rerun; open issue |
| r7_7 TDSE1D_800_8c_M1 peak-envelope (`logs/ufq_r7_short_14970789_123.out`) | `ValueError: unknown rate model 'exact (1D)'` / `'exact (3D TDSE)'` | the stored point's rate model is not one the SFA `clamp_factor` re-estimation accepts (library) | deterministic; not rerun; open issue |
| r7_7 TDSE3D_800_8c_M1 median (`logs/ufq_r7_short_14970789_124.out`) | `ValueError: unknown rate model 'exact (1D)'` / `'exact (3D TDSE)'` | the stored point's rate model is not one the SFA `clamp_factor` re-estimation accepts (library) | deterministic; not rerun; open issue |
| r7_7 TDSE3D_800_8c_M1 peak-envelope (`logs/ufq_r7_short_14970789_125.out`) | `ValueError: unknown rate model 'exact (1D)'` / `'exact (3D TDSE)'` | the stored point's rate model is not one the SFA `clamp_factor` re-estimation accepts (library) | deterministic; not rerun; open issue |
| r7_12 BSV shot k9, I = 4.434e10 W/cm² (`tasks_sub_short_b.txt:638`, `logs/ufq_r7_short_14970789_638.out`) | `ValueError: no point of the jet reaches I_min_wcm2` | every jet point of this low-intensity shot is below 5e12 W/cm² | deterministic; not rerun (no reseeding allowed); merge drops the weight; open issue |
| r7_12 BSV shot k15, I = 1.257e12 W/cm² (`tasks_sub_short_b.txt:644`, `logs/ufq_r7_short_14970789_644.out`) | `ValueError: no point of the jet reaches I_min_wcm2` | every jet point of this low-intensity shot is below 5e12 W/cm² | deterministic; not rerun (no reseeding allowed); merge drops the weight; open issue |
| r7_12 BSV shot k27, I = 9.025e11 W/cm² (`tasks_sub_short_b.txt:656`, `logs/ufq_r7_short_14970789_656.out`) | `ValueError: no point of the jet reaches I_min_wcm2` | every jet point of this low-intensity shot is below 5e12 W/cm² | deterministic; not rerun (no reseeding allowed); merge drops the weight; open issue |
| r7_12 BSV shot k40, I = 8.558e12 W/cm² (`tasks_sub_short_b.txt:669`, `logs/ufq_r7_short_14970789_669.out`) | `ValueError: no point of the jet reaches I_min_wcm2` | every jet point of this low-intensity shot is below 5e12 W/cm² | deterministic; not rerun (no reseeding allowed); merge drops the weight; open issue |
| r7_12 BSV shot k45, I = 8.705e11 W/cm² (`tasks_sub_short_b.txt:674`, `logs/ufq_r7_short_14970789_674.out`) | `ValueError: no point of the jet reaches I_min_wcm2` | every jet point of this low-intensity shot is below 5e12 W/cm² | deterministic; not rerun (no reseeding allowed); merge drops the weight; open issue |
| r7_12 BSV shot k61, I = 8.912e12 W/cm² (`tasks_sub_short_b.txt:690`, `logs/ufq_r7_short_14970789_690.out`) | `ValueError: no point of the jet reaches I_min_wcm2` | every jet point of this low-intensity shot is below 5e12 W/cm² | deterministic; not rerun (no reseeding allowed); merge drops the weight; open issue |
| r7_7 H_800_16c adk pe, H_800_16c ppt median+pe, H_1600_8c adk median+pe, H_1600_8c ppt median+pe (short B 14970789) | TIMEOUT at 4 h | estimate 1.6 h; r7_7 runtime does not follow (cycles/8)² | rerun 14983677 at 48 h: 5 completed, H_1600_8c ppt median+pe TIMEOUT again at 48 h → rerun 15142832 at 5 d: both completed (54.2 h, 54.5 h) |
| r7_7 H_800_32c_M1_ppt pe (medium 14966872_12) | TIMEOUT at 16 h | same | rerun 15017091 at 48 h: completed |
| smoke r7_1, r7_11 (before submission) | `FEDVRGrid` casting error | numpy 2.5.3 `legroots` returns complex | numpy pinned < 2.5 (2.4.6) |

Logs of all failed and timed-out tasks are in `failed_logs/` of the returned bundle.

### Completeness check ("partial families")

The stage-1 merge printed per-family counts such as `r7_12 (2)` and `r7_11 (3)`, which looked like partial families. They are the number of top-level entries in each family's summary block (e.g. `coherent`/`bsv`), not task counts. Against the task lists (1,709 stage-1 + 384 stage-2 lines), every output exists except the 10 deterministic failures above. R7-2 and R7-8 have no runs by design: `README_BUNDLE.md` lists R7-2 as subsumed by R7-11 and R7-8 as needing published material parameters. R7-14 reports no incomplete CEP; R7-10's four Gauss-node ensembles are all `complete`.

## Open issues — to investigate later

Items that rerunning cannot fix (deterministic, or set by worker/library settings that the operator may not change). Delivery was not blocked on them.

**1. r7_7 stored TDSE points cannot be re-estimated (4 tasks).**
- Tasks: `r7_7 --key TDSE1D_800_8c_M1` and `--key TDSE3D_800_8c_M1`, each with `--end_measure median` and `peak-envelope` (short B 14970789 array 122–125; logs `logs/ufq_r7_short_14970789_12{2,3,4,5}.out`).
- Error: `ValueError: unknown rate model 'exact (1D)'` (122, 123) and `'exact (3D TDSE)'` (124, 125), raised in the library after < 5 s.
- Suspected cause: the stored points' rate-model labels are not among the SFA rate models that the `clamp_factor` re-estimation accepts. Either the re-estimation needs a TDSE-rate path, or these keys should be dropped from R7-7's task list. R7-7 has no unbiased c for them.

**2. R7-12 BSV shots below the jet threshold (6 of 64 shots, 17.4% of the total importance weight).**
- Tasks: `tasks_sub_short_b.txt` lines 638, 644, 656, 669, 674, 690 = shots k9, k15, k27, k40, k45, k61 at I = 4.43e10, 1.26e12, 9.02e11, 8.56e12, 8.70e11, 8.91e12 W/cm² (logs `logs/ufq_r7_short_14970789_{638,644,656,669,674,690}.out`).
- Error: `ValueError: no point of the jet reaches I_min_wcm2`.
- Evidence: all six are low-intensity draws of the BSV law, and no point of the (r, z) jet reaches I_min = 5e12 W/cm².
- Suspected cause: the worker raises for a sub-threshold shot instead of returning zero harmonic yield. The merge's self-normalized mean then drops these weights, so the BSV ensemble yield is the mean over the 58 bright shots. Counting the dropped shots as zero yield would multiply it by about 0.826. The prompt forbids reseeding, so these shots were not rerun.

**3. 3D TDSE spectral ends capped at H110 (end = 110.0 in 138 of 369 r7_10/r7_11/r7_13/r7_14 raw files that report an end).**
- Where it matters:
  - the R7-10 2e14 velocity row (native 110 vs Qprop 40.6, while the 2.5e14 and 1.5e14 rows agree to 0.02 orders);
  - 4 of the 6 R7-10 ensemble ends;
  - 6 of the 8 R7-10 convergence pairs;
  - both R7-11 Ar stage-2 ensemble ends, so **Ar's 3D clamp factor c = 3.53 has no physical meaning**;
  - the Ar and Xe single-atom ends in the merge (Ar 5/18, Xe 7/18), including Xe's two lowest intensities.
- Evidence:
  - The 3D workers store the acceleration at 220 samples per 800-nm cycle (`t` has 1,760 points over 8 cycles), so the spectrum stops at the Nyquist order H110.
  - `spectrum_cutoff(method='drop')` returns `h[-1]` when the smoothed spectrum never stays 25 dB below the plateau band.
  - Example: `runs/r7_10/is_x0.5_k32.json` at 1.25e15 W/cm². Its three-step cutoff is H161, beyond the computed range, and the spectrum ends at −82 to −87 dB from H100 to H110.
- Suspected cause: the output sampling (a worker/library setting the operator may not change) is too coarse for the high-intensity shots. At low intensity or in the velocity-gauge row, a noise floor that never falls 25 dB below a weak plateau gives the same fallback. Fix later with finer output sampling or a capped-end flag in the merge (R7-7 already excludes capped ends).

**4. R7-5 windowed-kernel ends at the top of the computed range (≈ H130).** c300_x0.5 at all four windows and c100_x0.5 at window 1 return end 129.99–130.0, the top of the range, so `end(window) − end(full)` ≈ 89–91 there is a range artefact. This is the same `spectrum_cutoff` fallback as item 3, on the SFA path.

**5. r7_7 runtime model.** Runtime does not follow the (cycles/8)² estimate: H_1600_8c tasks estimated at 1.6 h took 41–42 h (adk). The ppt key timed out at 4 h, then at 48 h, and was rerun with a 5-day limit (15142832). The worker has no checkpointing, so every timeout restarted from zero. The 5-day rerun completed.

