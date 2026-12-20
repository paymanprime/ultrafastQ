# Cluster results, round 6

Environment: Princeton Della, partition `cpu`, account `ACCOUNT`. Compute nodes: Intel Cascade Lake (node-1/node-2, 32 cores per node). anaconda3/2024.10, Python 3.12.7, venv in the bundle, ultrafastq **2.5.10** (from `ultrafastq_v2_79.zip`, installed with the `[perf]` extra because `[all]` does not exist; numba 0.68). One core per task, as `slurm_round6_array.sh` sets it. `common/check_env_round6.py`: all seven workers `ok`.

Wall time: submitted 2026-10-02 21:00 EDT; the last task (an R6-2 state) ended 2026-10-04. Runtimes: R6-1 up to 6.8 h, R6-2 14.2–21.3 h per task.

**Total core-hours used (sacct, CPUTimeRAW, 1 core per task): 1,185 core-h** (bundle estimate ≈ 775).

| job | job id | tasks | core-h |
|---|---|---|---|
| calibration, short | 14903785 | 5 (1 failed: r6_4) | 3.8 |
| calibration, medium | 14903786 | 2 | 15.1 |
| A short / medium / long | 14910081 / 14910082 / 14910083 | 418 / 6 / 2 | (with D below) |
| B r6_1 (medium class) | 14911693 | 64 | (in medium) |
| C r6_2 (long class) | 14920513 | 47 | (in long) |
| R6-4 probe | 14952368 | 4 (3 failed) | 0.7 |
| D r6_4 n̄ = 16 | 14953002 | 99 (7 failed) | (in short) |
| by class | | short 517 / medium 70 / long 49 | 193.3 / 237.4 / 735.1 |

## Calibration

| task type | calibration task | measured time | estimate in the bundle | class used |
|---|---|---|---|---|
| r6_1 (800 nm) | x 0.35, n̄ 10⁴, seed 0 | 10,178 s (2.83 h) | 0.8 h (short) | **medium, 16 h**; estimate set to 4.3 h |
| r6_3 | x 0.35, n̄ 10⁴, seed 0 | 1,111 s | short | short (4 h) |
| r6_4 | n̄ 1, seed 0 | **failed after 593 s** (ValueError, see below) | short | (blocked) |
| r6_5 | first short line | 1,619 s | short | short |
| r6_7 (8 cycles) | first short line | 60 s | short | short |
| r6_6 (32 cycles, short branch) | H_800_32c, short | 972 s | medium | medium (16 h) |
| r6_2 | α₀ 1, r 0, seed 0 (with the exact reference) | 53,354 s (14.8 h) | 3.5 h (medium) | **long, 72 h**; estimate set to 10.3 h |

Changes made (operational only): `make_tasks_round6.py` estimates for r6_1 at 800 nm (0.8 → 4.3 h) and r6_2 (3.5/3.0 → 10.3 h), which moves those tasks to the medium and long classes; the original is kept as `make_tasks_round6.py.orig`, and `task_costs_round6.tsv` is regenerated from it. Time limits: the class limits (4 / 16 / 72 h). No task was split: `merge_round6.py` (`_mean_terms`) weights chunks **equally**, not by sample count as the prompt says, so splitting `--n` would have changed the weights. The submission order and every command are in `commands_round6.log`.

## R6-1 Moyal correction to the BSV ensemble spectrum
| λ | x = <I>/I_sat | n̄ | max relative correction (H11–end) | stat. error (median, relative to spectrum) | notes |
|---|---|---|---|---|---|
| 800 nm | 0.35 | 1e+04 | 0.00089 (at H21) | 0.046 | 8 chunks × 256 samples; rate adk; orders H11–H41 |
| 800 nm | 0.35 | 1e+06 | 8.74e-06 (at H21) | 0.046 | 8 chunks × 256 samples; rate adk; orders H11–H41 |
| 800 nm | 0.5 | 1e+04 | 0.000545 (at H21) | 0.041 | 8 chunks × 256 samples; rate adk; orders H11–H41 |
| 800 nm | 0.5 | 1e+06 | 5.26e-06 (at H21) | 0.041 | 8 chunks × 256 samples; rate adk; orders H11–H41 |
| 800 nm | 0.7 | 1e+04 | 0.00174 (at H11) | 0.039 | 8 chunks × 256 samples; rate adk; orders H11–H41 |
| 800 nm | 0.7 | 1e+06 | 1.67e-05 (at H11) | 0.039 | 8 chunks × 256 samples; rate adk; orders H11–H41 |
| 1600 nm | 0.35 | 1e+04 | 0.00376 (at H71) | 0.071 | 8 chunks × 256 samples; rate adk; orders H11–H101 |
| 1600 nm | 0.5 | 1e+04 | 0.00442 (at H75) | 0.062 | 8 chunks × 256 samples; rate adk; orders H11–H101 |

Scaling check (max |correction| at n̄ = 10⁴ divided by that at n̄ = 10⁶, 800 nm): x = 0.35: 102, x = 0.5: 103, x = 0.7: 104. An exact 1/n̄ law gives 100.

## R6-2 Expansion routes against the exact SingleModeQED solution
Relative deviation |route − exact| / |exact| of the harmonic amplitude at H3, H5, H7, H9, per expansion order 0 / 1 / 2. The truncation ratio is the median over the 4 chunks of the Moyal truncation ratio (real part, H3/H5/H7/H9); `valid` counts the chunk × harmonic entries the library flags valid (of 16).

| α₀ | squeezing | route | rel. deviation order 0 / 1 / 2 (H3, H5, H7, H9) | truncation ratio | notes |
|---|---|---|---|---|---|
| 1.0 | 0.0 | wigner+moyal | H3: 3.1 / 3.9 / 4.3; H5: 1.6 / 2.2 / 2.5; H7: 1 / 1.5 / 1.7; H9: 1.9 / 2.6 / 2.8 | 0.33 / 0.18 / 0.12 / 0.22 | valid 4/16; falls with order at 0/4 harmonics; 4 chunks |
| 1.0 | 0.0 | husimi+moyal | H3: 2.7 / 3.5 / 4.8; H5: 1.2 / 1.9 / 3; H7: 0.73 / 1.2 / 2.1; H9: 1.1 / 2.4 / 3.2 | 4.5 / 2.7 / 1.5 / 4.3 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 1.0 | 0.3 | wigner+moyal | H3: 3.5 / 3.9 / 4; H5: 2 / 2.6 / 2.8; H7: 1.6 / 2.3 / 2.5; H9: 1.5 / 1.8 / 1.6 | 0.55 / 0.39 / 0.28 / 0.2 | valid 1/16; falls with order at 0/4 harmonics; 4 chunks |
| 1.0 | 0.3 | husimi+moyal | H3: 3.1 / 3.8 / 4.6; H5: 1.6 / 2.3 / 3.3; H7: 1.1 / 1.8 / 2.8; H9: 1.1 / 1.6 / 1.8 | 9.3 / 1.6 / 1.4 / 0.78 | valid 1/16; falls with order at 0/4 harmonics; 4 chunks |
| 1.0 | 0.5 | wigner+moyal | H3: 2.4 / 2.6 / 2.8; H5: 2.7 / 3.6 / 4; H7: 3.9 / 5.5 / 6.3; H9: 1.5 / 1.9 / 1.9 | 0.6 / 0.22 / 0.076 / 0.044 | valid 9/16; falls with order at 0/4 harmonics; 4 chunks |
| 1.0 | 0.5 | husimi+moyal | H3: 2.1 / 2.5 / 3; H5: 2.1 / 3 / 4.3; H7: 2.6 / 4.1 / 6; H9: 1.1 / 1.5 / 1.8 | 3.1 / 1.3 / 1.9 / 1.4 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 2.0 | 0.0 | wigner+moyal | H3: 1.3 / 1.3 / 1.2; H5: 1.6 / 1.8 / 1.8; H7: 2 / 2.3 / 2.4; H9: 1.3 / 1.6 / 1.6 | 0.54 / 0.36 / 0.33 / 0.11 | valid 2/16; falls with order at 1/4 harmonics; 4 chunks |
| 2.0 | 0.0 | husimi+moyal | H3: 1.3 / 1.3 / 1.3; H5: 1.5 / 1.7 / 1.8; H7: 1.8 / 2.1 / 2.3; H9: 1.1 / 1.5 / 1.8 | 3.3 / 2.4 / 2.4 / 0.93 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 2.0 | 0.3 | wigner+moyal | H3: 0.78 / 0.81 / 0.82; H5: 3 / 3.6 / 3.7; H7: 2.9 / 3.5 / 3.7; H9: 1.3 / 1.7 / 1.8 | 0.5 / 0.29 / 0.17 / 0.11 | valid 3/16; falls with order at 0/4 harmonics; 4 chunks |
| 2.0 | 0.3 | husimi+moyal | H3: 0.78 / 0.8 / 0.78; H5: 2.6 / 3 / 3; H7: 2.3 / 2.9 / 2.7; H9: 1.1 / 1.4 / 1.7 | 1.3 / 2.2 / 1.9 / 3.1 | valid 1/16; falls with order at 0/4 harmonics; 4 chunks |
| 2.0 | 0.5 | wigner+moyal | H3: 0.59 / 0.63 / 0.64; H5: 4.9 / 6.2 / 6.5; H7: 3.2 / 4.1 / 4.3; H9: 1.4 / 1.8 / 1.9 | 0.27 / 0.18 / 0.15 / 0.18 | valid 5/16; falls with order at 0/4 harmonics; 4 chunks |
| 2.0 | 0.5 | husimi+moyal | H3: 0.57 / 0.59 / 0.46; H5: 4 / 5 / 4.6; H7: 2.4 / 3.2 / 3.2; H9: 1.1 / 1.4 / 1.7 | 5.8 / 3 / 1 / 1.6 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 3.0 | 0.0 | wigner+moyal | H3: 0.32 / 0.39 / 0.41; H5: 1.8 / 2.2 / 2.4; H7: 1.8 / 2.3 / 2.5; H9: 1.3 / 1.7 / 1.9 | 0.17 / 0.35 / 0.28 / 0.094 | valid 5/16; falls with order at 0/4 harmonics; 4 chunks |
| 3.0 | 0.0 | husimi+moyal | H3: 0.27 / 0.34 / 0.33; H5: 1.5 / 1.9 / 2; H7: 1.5 / 2 / 2.2; H9: 1.1 / 1.4 / 1.5 | 1.9 / 2.4 / 2 / 1.7 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 3.0 | 0.3 | wigner+moyal | H3: 0.31 / 0.38 / 0.4; H5: 2 / 2.5 / 2.7; H7: 2.1 / 2.7 / 2.8; H9: 1.4 / 1.7 / 1.8 | 0.22 / 0.14 / 0.15 / 0.13 | valid 4/16; falls with order at 0/4 harmonics; 4 chunks |
| 3.0 | 0.3 | husimi+moyal | H3: 0.26 / 0.34 / 0.37; H5: 1.6 / 2.2 / 2.5; H7: 1.6 / 2.3 / 2.6; H9: 1.2 / 1.5 / 1.7 | 0.74 / 2 / 1.3 / 0.89 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 3.0 | 0.5 | wigner+moyal | H3: 0.28 / 0.36 / 0.37; H5: 2.1 / 2.7 / 2.8; H7: 2.2 / 2.9 / 3; H9: 1.4 / 1.7 / 1.8 | 0.4 / 0.57 / 0.39 / 0.06 | valid 3/16; falls with order at 0/4 harmonics; 4 chunks |
| 3.0 | 0.5 | husimi+moyal | H3: 0.23 / 0.31 / 0.29; H5: 1.6 / 2.2 / 2.3; H7: 1.6 / 2.3 / 2.5; H9: 1.2 / 1.5 / 1.8 | 2.1 / 2.8 / 2.4 / 1.4 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 4.0 | 0.0 | wigner+moyal | H3: 0.15 / 0.21 / 0.23; H5: 1.3 / 1.8 / 2; H7: 1.4 / 2 / 2.1; H9: 1.9 / 2.2 / 2.3 | 0.24 / 0.62 / 0.77 / 0.24 | valid 1/16; falls with order at 0/4 harmonics; 4 chunks |
| 4.0 | 0.0 | husimi+moyal | H3: 0.098 / 0.14 / 0.13; H5: 0.97 / 1.3 / 1.2; H7: 1.1 / 1.4 / 1.5; H9: 1.7 / 2.2 / 2.8 | 1.6 / 1.1 / 2.7 / 2.8 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 4.0 | 0.3 | wigner+moyal | H3: 0.14 / 0.2 / 0.23; H5: 1.4 / 2 / 2.2; H7: 1.6 / 2.2 / 2.5; H9: 2.3 / 2.8 / 3 | 0.37 / 0.99 / 1.7 / 0.042 | valid 4/16; falls with order at 0/4 harmonics; 4 chunks |
| 4.0 | 0.3 | husimi+moyal | H3: 0.11 / 0.16 / 0.21; H5: 1.1 / 1.6 / 2; H7: 1.2 / 1.8 / 2.3; H9: 1.9 / 2.6 / 2.8 | 1.5 / 10 / 7.9 / 3 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |
| 4.0 | 0.5 | wigner+moyal | H3: 0.12 / 0.17 / 0.19; H5: 1.4 / 2 / 2.2; H7: 1.6 / 2.3 / 2.6; H9: 2.6 / 3.3 / 3.6 | 0.57 / 1.9 / 7.4 / 0.18 | valid 3/16; falls with order at 0/4 harmonics; 4 chunks |
| 4.0 | 0.5 | husimi+moyal | H3: 0.095 / 0.14 / 0.14; H5: 1.1 / 1.5 / 1.7; H7: 1.2 / 1.8 / 2.2; H9: 2.1 / 3 / 3.8 | 1.9 / 20 / 11 / 2.3 | valid 0/16; falls with order at 0/4 harmonics; 4 chunks |

## R6-3 Harmonic entanglement and squeezing under BSV
| x | n̄ | coupling | E_N (pairs) ± spread | squeezing (dB) | entangled by covariance? |
|---|---|---|---|---|---|
| 0.35 | 1e+04 | 1e-06 | 0±0, 0±0, 0±0, 0±0, 0±0, 0±0 | 0, 0, 0, 0 | no (0/24 pair×chunk) |
| 0.35 | 1e+04 | 1e-04 | 0±0, 2.6e-09±4.6e-09, 0±0, 2.6e-09±4.6e-09, 0±0, 0±0 | 1.8e-14, 1.1e-14, 6.5e-15, 6.8e-15 | H11–H15: 1/4; H13–H15: 1/4 |
| 0.35 | 1e+04 | 1e-02 | 2.6e-09±4.5e-09, 0±0, 0±0, 0±0, 2.6e-09±4.5e-09, 0±0 | 1.8e-10, 1.1e-10, 6.6e-11, 6.3e-11 | H11–H13: 1/4; H13–H17: 1/4 |
| 0.35 | 1e+06 | 1e-06 | 0±0, 0±0, 0±0, 0±0, 0±0, 0±0 | 0, 0, 0, 0 | no (0/24 pair×chunk) |
| 0.35 | 1e+06 | 1e-04 | 0±0, 2.6e-09±4.6e-09, 0±0, 2.6e-09±4.6e-09, 0±0, 0±0 | 1.8e-14, 1.1e-14, 6.5e-15, 6.8e-15 | H11–H15: 1/4; H13–H15: 1/4 |
| 0.35 | 1e+06 | 1e-02 | 0±0, 0±0, 0±0, 0±0, 0±0, 0±0 | 1.9e-10, 1.1e-10, 6.9e-11, 6.4e-11 | no (0/24 pair×chunk) |
| 0.5 | 1e+04 | 1e-06 | 0±0, 0±0, 0±0, 0±0, 0±0, 0±0 | 0, 0, 0, 0 | no (0/24 pair×chunk) |
| 0.5 | 1e+04 | 1e-04 | 0±0, 5.3e-09±5.3e-09, 0±0, 0±0, 0±0, 0±0 | 2e-14, 1.3e-14, 7.7e-15, 7.7e-15 | H11–H15: 2/4 |
| 0.5 | 1e+04 | 1e-02 | 0±0, 0±0, 0±0, 2.6e-09±4.5e-09, 0±0, 2.6e-09±4.5e-09 | 2e-10, 1.2e-10, 7.5e-11, 7.5e-11 | H13–H15: 1/4; H15–H17: 1/4 |
| 0.5 | 1e+06 | 1e-06 | 0±0, 0±0, 0±0, 0±0, 0±0, 0±0 | 0, 0, 0, 0 | no (0/24 pair×chunk) |
| 0.5 | 1e+06 | 1e-04 | 0±0, 2.6e-09±4.6e-09, 0±0, 0±0, 0±0, 0±0 | 2e-14, 1.3e-14, 7.7e-15, 7.7e-15 | H11–H15: 1/4 |
| 0.5 | 1e+06 | 1e-02 | 2.6e-09±4.5e-09, 0±0, 0±0, 2.6e-09±4.5e-09, 0±0, 5.2e-09±5.2e-09 | 2.1e-10, 1.2e-10, 7.8e-11, 7.7e-11 | H11–H13: 1/4; H13–H15: 1/4; H15–H17: 2/4 |

## R6-4 Positive-P against Wigner + Moyal
| n̄ | positive-P (H3…H11) ± SE | W+M order 2 ± SE | pulls | tail index | verdict |
|---|---|---|---|---|---|
| 16 | 1.6e+145±1.7e+145, 3.2e+145±3.7e+145, -9.5e+145±9.2e+145, -1.2e+145±8.4e+144, 5.7e+145±4.9e+145 (imag. parts 2.8e+144, 1.2e+145, -3.6e+145, -9.1e+145, 2.9e+145) | 3.4e-06±1.5e-06, 6.3e-07±2.1e-07, -4.6e-07±1.2e-07, 1.5e-06±1.2e-07, 4.5e-06±2.3e-07 | -0.93, -0.87, 1, 1.4, -1.2 | 0.0178 | positive-P estimate diverged (values ~10¹⁴⁵, tail index ≪ 2, SE unreliable): no usable comparison. Pulls ≈ ±1 only because the positive-P SE is as large as its mean. n = 93000 samples |
| 1 | — (all 100 tasks fail: ValueError, non-finite positive-P SE) | not run (W+M tasks are in the same blocked set) | — | — | blocked by a library error; not patched |
| 2 | — (all 100 tasks fail: ValueError, non-finite positive-P SE) | not run (W+M tasks are in the same blocked set) | — | — | blocked by a library error; not patched |
| 4 | — (all 100 tasks fail: ValueError, non-finite positive-P SE) | not run (W+M tasks are in the same blocked set) | — | — | blocked by a library error; not patched |

## R6-5 Open electron–field dynamics
Two entries per cell are the two harmonics the worker reports. 4 cycles, 2,000 trajectories per setting. Binomial error of the sink fraction √(p(1−p)/2000) is given in brackets.

| I (W/cm²) | κ | sink fraction / closed absorbed norm | n (uncond.) | n (no ionization) | n (closed) | g² (uncond.) | g² (no ionization) | g² (closed) |
|---|---|---|---|---|---|---|---|---|
| 1e+14 | 0 | 0 / 4.33e-05 (±0.0001) | 9.02e-07, 1.89e-08 | 9.02e-07, 1.89e-08 | 9.02e-07, 1.89e-08 | 2.35e+04, 1.97e+06 | 2.35e+04, 1.97e+06 | 2.35e+04, 1.97e+06 |
| 1e+14 | 0.0001 | 0 / 4.33e-05 (±0.0001) | 8.81e-07, 1.84e-08 | 8.81e-07, 1.84e-08 | 9.02e-07, 1.89e-08 | 2.33e+04, 1.95e+06 | 2.33e+04, 1.95e+06 | 2.35e+04, 1.97e+06 |
| 1e+14 | 0.001 | 0 / 4.33e-05 (±0.0001) | 7.12e-07, 1.5e-08 | 7.12e-07, 1.5e-08 | 9.02e-07, 1.89e-08 | 2.25e+04, 1.77e+06 | 2.25e+04, 1.77e+06 | 2.35e+04, 1.97e+06 |
| 2e+14 | 0 | 0.0005 / 0.000657 (±0.0006) | 0.000267, 0.000138 | 9.86e-06, 6.06e-07 | 9.86e-06, 6.06e-07 | 1.57e+03, 1.85e+03 | 940, 6.44e+03 | 940, 6.44e+03 |
| 2e+14 | 0.0001 | 0.0005 / 0.000657 (±0.0006) | 0.000262, 0.000134 | 9.64e-06, 5.93e-07 | 9.86e-06, 6.06e-07 | 1.59e+03, 1.85e+03 | 933, 6.47e+03 | 940, 6.44e+03 |
| 2e+14 | 0.001 | 0.0005 / 0.000657 (±0.0006) | 0.000278, 0.000145 | 7.9e-06, 4.86e-07 | 9.86e-06, 6.06e-07 | 1.55e+03, 1.84e+03 | 879, 6.75e+03 | 940, 6.44e+03 |
| 3e+14 | 0 | 0.006 / 0.00796 (±0.002) | 0.00507, 0.00318 | 4.62e-05, 4.42e-06 | 4.62e-05, 4.42e-06 | 140, 159 | 163, 1.3e+03 | 163, 1.3e+03 |
| 3e+14 | 0.0001 | 0.006 / 0.00796 (±0.002) | 0.00499, 0.00313 | 4.52e-05, 4.33e-06 | 4.62e-05, 4.42e-06 | 140, 159 | 163, 1.31e+03 | 163, 1.3e+03 |
| 3e+14 | 0.001 | 0.006 / 0.00796 (±0.002) | 0.00406, 0.00261 | 3.7e-05, 3.55e-06 | 4.62e-05, 4.42e-06 | 140, 160 | 158, 1.34e+03 | 163, 1.3e+03 |

## R6-6 Clamp factor by orbit branch
| point | c (stored, both) | c short only | c long only |
|---|---|---|---|
| Ar_800_8c_M1_adk | 1.3 | 1.26 | 1.3 |
| Ar_800_8c_M1_pptp | 1.34 | 1.28 | 1.29 |
| H_1600_8c_M1_adk | 1.47 | 1.47 | 1.47 |
| H_1600_8c_M1_ppt | 1.48 | 1.45 | 1.48 |
| H_800_100c_M1_adk | 1.46 | 0.341 | 0.341 |
| H_800_100c_M1_ppt | 1.63 | 3.01 | 0.325 |
| H_800_16c_M1_adk | 1.5 | 1.63 | 1.37 |
| H_800_16c_M1_ppt | 1.59 | 1.82 | 1.53 |
| H_800_32c_M1_adk | 1.5 | 1.58 | 1.27 |
| H_800_32c_M1_ppt | 1.67 | 1.76 | 1.49 |
| H_800_8c_M1_adk | 1.33 | 1.27 | 1.3 |
| H_800_8c_M1_ppt | 1.47 | 1.37 | 1.42 |
| Xe_800_8c_M1_adk | 1.28 | 1.27 | 1.28 |
| Xe_800_8c_M1_pptp | 1.25 | 1.2 | 1.2 |

## R6-7 Clamp factor with the peak-envelope end measure
| point | c stored (dense-median end) | c peak-envelope end | relative change |
|---|---|---|---|
| Ar_800_8c_M1_adk | 1.3 | 1.31 | +0.3 % |
| Ar_800_8c_M1_pptp | 1.34 | 1.33 | -0.7 % |
| H_1600_8c_M1_adk | 1.47 | 1.47 | +0.4 % |
| H_1600_8c_M1_ppt | 1.48 | 1.46 | -1.5 % |
| H_800_100c_M1_adk | 1.46 | 1.33 | -8.6 % |
| H_800_100c_M1_ppt | 1.63 | 1.43 | -12.0 % |
| H_800_16c_M1_adk | 1.5 | 1.25 | -16.8 % |
| H_800_16c_M1_ppt | 1.59 | 1.33 | -16.8 % |
| H_800_300c_M1_adk | 1.31 | 1.28 | -2.3 % |
| H_800_300c_M1_ppt | 1.57 | 1.44 | -8.1 % |
| H_800_32c_M1_adk | 1.5 | 1.17 | -22.1 % |
| H_800_32c_M1_ppt | 1.67 | 1.35 | -19.0 % |
| H_800_8c_M10_adk | 0.813 | 0.81 | -0.4 % |
| H_800_8c_M10_ppt | 0.838 | 0.822 | -2.0 % |
| H_800_8c_M1_adk | 1.33 | 1.3 | -2.5 % |
| H_800_8c_M1_ppt | 1.47 | 1.3 | -11.3 % |
| H_800_8c_M2_adk | 1.29 | 1.24 | -4.5 % |
| H_800_8c_M2_ppt | 1.3 | 1.28 | -1.6 % |
| H_800_8c_M4_adk | 1.08 | 0.961 | -10.7 % |
| H_800_8c_M4_ppt | 1.11 | 1.1 | -0.6 % |
| Xe_800_8c_M1_adk | 1.28 | 1.26 | -1.2 % |
| Xe_800_8c_M1_pptp | 1.25 | 1.27 | +1.6 % |

Range of c: stored 0.813–1.67; peak-envelope 0.81–1.47.


## Reading of the results (against Sec. 6.3 of the prompt; nothing was tuned)

- **R6-1.** The relative Moyal correction scales as 1/n̄: from n̄ = 10⁴ to 10⁶ the maximum correction falls by 102–104×. At n̄ = 10⁶ it is ≤ 1.7×10⁻⁵, and at 10⁴ it is ≤ 1.7×10⁻³ (800 nm) and ≤ 4.4×10⁻³ (1600 nm). In every case it sits far below the 4–7 % sampling error of the spectrum, so it is negligible at the paper's photon numbers. Note: the 1600 nm tasks in the bundle cover x = 0.35 and 0.5 at n̄ = 10⁴ only (no x = 0.7, no 10⁶), and the summary labels them `rate adk`, as the worker writes them.
- **R6-2.** Not as expected. The relative deviation from the exact SingleModeQED amplitudes is O(0.1–6) at every order, **including order 0** (which is the Ehrenfest average of the reference). It does **not** fall with the expansion order: it falls at 1 of 96 (state, route, harmonic) entries and grows at almost all the others. The Moyal truncation ratio is below 5 % only at a few entries (H9 at (α₀ 1, r 0.5) and (4, 0.3); the Wigner route only). There the order-2 deviation is still 1.9 and 3.0. The Husimi route has no entry below 5 %. Because the order-0 disagreement is already large, the cause may be the comparison itself (normalisation or phase convention of the amplitudes, or grid/step settings), not the expansion. This needs a developer check; I did not change anything.
- **R6-3.** Log-negativity and squeezing are at round-off level: E_N ≲ 5×10⁻⁹ with a spread of the same size, and squeezing ~10⁻¹⁰ dB at coupling 10⁻² and ~10⁻¹⁴ dB at 10⁻⁴. Squeezing scales with coupling² as expected. `entangled_by_covariance` is true in a few chunks (1–2 of 4, never all 4), only where E_N ≈ 2.6×10⁻⁹, i.e. a symplectic eigenvalue 0.5 − O(10⁻⁹). I read this as numerical noise, not entanglement: no pair is entangled consistently across chunks.
- **R6-4.** No comparison is possible.
  - n̄ = 1, 2, 4: every task fails in the library. The positive-P sample mean overflows, its standard error becomes non-finite, and `uq/core.py` raises `ValueError: low and high must be finite and non-negative` (via `qhhg/routes.py` `_positive_p`). The probe (user option 1) confirmed this for n̄ 1, 2 and 4, while n̄ 16 runs.
  - n̄ = 16: 92 of 99 tasks completed and 7 seeds failed with the same error. The merged positive-P intensities are ~10¹⁴⁵ with SE of the same size, and the tail index is 0.018 (≪ 2: extremely heavy tails, so the SE is meaningless). The W+M order-2 values are ~10⁻⁶–10⁻⁷. The pulls of ≈ ±1 only reflect that the positive-P SE equals its mean.
  - Library not patched (rule 1). The positive-P estimator needs a developer fix (overflow, or tail handling) before this check can run.
- **R6-5.** The sink fraction agrees with the closed engine's absorbed norm within the binomial error at all intensities: 0 vs 4.3×10⁻⁵ (±1×10⁻⁴), 5.0×10⁻⁴ vs 6.6×10⁻⁴ (±5.7×10⁻⁴), and 6.0×10⁻³ vs 8.0×10⁻³ (±2.0×10⁻³, 1.0σ).
  - At κ = 0, the run conditioned on no ionization reproduces the closed engine exactly (n and g² identical).
  - The unconditioned photon numbers exceed the conditioned ones: ×1 at 10¹⁴, ×27 / ×230 (the two harmonics) at 2×10¹⁴, and ×110 / ×720 at 3×10¹⁴ W/cm². The unconditioned g² is correspondingly lower. Ionized trajectories dominate the photon yield above 2×10¹⁴.
  - κ lowers n roughly in proportion (−2 % at κ 10⁻⁴, −20 % at 10⁻³) and changes g² by a few %.
- **R6-6.**
  - At 8 cycles, both branches give c within 0–7 % of the stored value. The local check is reproduced: H 800 nm 8 c ADK, short 1.27 vs stored 1.33.
  - At 16 and 32 cycles the short branch is above the stored c (1.58–1.82) and the long branch below it (1.27–1.53).
  - **Unexpected, 100 cycles:** ADK gives c_short = c_long = 0.341 (stored 1.46), and PPT gives c_short 3.01 and c_long 0.325 (stored 1.63). These are far outside the 1.2–1.7 range, which suggests that the orbit partition (or the −25 dB end) breaks down at long pulses. The tasks completed without error, and the values are reported as they came out.
- **R6-7.** The peak-envelope end lowers c at almost every point.
  - 8-cycle single-mode points: −2.5 % to +1.6 %, except H 800 nm PPT (−11 %). The local check is reproduced (1.30 vs 1.33).
  - 16–32 cycles: −17 % to −22 %. 100 cycles: −9 % / −12 %. 300 cycles: −2 % / −8 %.
  - Multimode: M4 ADK −11 %; the others within −4.5 %.
  - Across the 16 single-mode points, c stays within 1.17–1.47 under the peak-envelope measure (stored: 1.25–1.67). The quoted range c = 1.2–1.7 therefore holds only with the median measure. With the peak envelope it is ≈ 1.2–1.5, and 1.17 at H 800 nm 32 c ADK. The long pulses (100, 300 c) stay inside 1.28–1.44.

## Failed or cut tasks, and anything unexpected

- **Missing outputs (307, all R6-4; listed in `missing_round6.txt`):**
  - the 300 tasks at n̄ = 1, 2, 4 (96 positive-P seeds plus 4 W+M tasks each): not submitted after the calibration and the probe showed the library error;
  - 7 n̄ = 16 seeds (10, 38, 39, 45, 61, 64, 93): failed with the same ValueError.
  - These were not rerun: they fail deterministically in the library.
- **Calibration** underestimated r6_1 (3.5×) and r6_2 (4.2×). Both were moved up one class (see Calibration). No task hit its time limit.
- **merge_round6.py** weights chunks equally, while the prompt says by sample count; harmless here because all chunks have equal `--n`.
- R6-2 does not converge with the expansion order, and order 0 already deviates (see above).
- R6-6 at 100 cycles gives c far outside the expected range.
- R6-3 `entangled_by_covariance` flags appear at round-off level only.
- The r6_2 calibration task (α₀ 1, r 0, seed 0) was not resubmitted; its calibration output is used in the merge.
- Library, workers' physics settings, task parameters and merge formulas are unchanged.
