# Cluster results, round 4, for ultrafastQ 2.4.44 (package v2.60)

> Report status: **final**, 2026-10-03. Every number below comes from the files named next to it.
> - All runs of B1 (including the third replica at 0.50 and 0.70 I_sat that the brief requires), B2a and B2b finished.
> - A partial version of this report (two B1 replicas) was delivered earlier the same day. The two-replica B1 result is
>   kept as `results_round4/b1_importance_two_replicas.json`.
>
> Tables marked "verbatim" are pasted from `results/summary_round4.md`.

## 0. Run record

| Item | Value |
|---|---|
| Cluster, scheduler, partition, account | Della (Princeton Research Computing), SLURM, partition `cpu`, account `ACCOUNT` |
| Node types used | node-* (login node CPU: AMD EPYC 9654) |
| Dates (start – end) | 2026-09-26 14:46 – 2026-10-03 10:40 (last run of the B1 third replica) |
| ultrafastQ version | 2.4.44 (`~/uq_round4/venv`) |
| Python, NumPy, SciPy, numba versions | Python 3.13.9, NumPy 2.5.3, SciPy 1.18.1; numba kernel available (`~/uq_round4/check_env_round4.txt`) |
| `common/check_env_round4.py` output | ENVIRONMENT OK. 8 cycles at 1e14: end 27.6077 (ref 27.6077), depletion 0.00868906 (ref 0.00868906). 8 cycles at 3e14: end 54.2161 (ref 54.2161), depletion 0.813633 (ref 0.813633). Timing factor 1.39 against the sandbox |
| Core-hours per task (sacct CPUTimeRAW) | B1 ensembles 286.5; B1 convergence pair 37.1; B2 acceptance 2.1; B2a 234.4; B2b 1240.8 (incl. 10 cancelled 26-h attempts); B1 third replica 111.5. Total 1912.4 |
| Longest single run per task (wall time) | B1 9.17 h (third replica 9.76 h); B1 convergence pair 20.88 h; B2 acceptance 2.01 h; B2a 25.21 h; B2b 77.28 h |
| Jobs that failed or timed out, and how they were rerun | B2 acceptance 14490884 stopped at check 1 (see §3), rerun 14506908 with dr 0.00625 added (user instruction), passed. B2b 14638249_0–9 cancelled at 26.3 h (projected 61–107 h > 48 h limit), rerun from scratch as 14708421 with 5-12:00:00, all completed |

| Task | Status (done / partial / not done) | Notes |
|---|---|---|
| B1 acceptance (pipeline check) | done | passed: Δ end 0.0043, ΔP_ground −4.5e-9 (`results_round4/b1_pipeline_check.json`) |
| B1 importance-stratified ensembles (3 means × 2 replicas) | done, with a third replica at 0.50 and 0.70 I_sat | 141/141 + 45/45 runs; replicas agree at 0.35 I_sat, not at 0.50 and 0.70, even with three replicas |
| B1 convergence pair at the cap (2.5×10¹⁵ W/cm²) | done | formally accepted, but the end is at the top of the range (§1) |
| B2 acceptance (argon model, grid, time step) | done | passed on the rerun with dr 0.00625 |
| B2a argon saturation curve (16 intensities × m = 0, 1) | done | 32/32 runs |
| B2b argon ensembles (3 means) | runs done; analysis not possible | 47/47 runs; `post_b2b.py` fails, because every −25 dB end sits at the top of the harmonic range (§2.3, §3) |

## 1. B1: 3D hydrogen, importance-stratified ensembles

Verbatim from `results/summary_round4.md` (B1 section; three replicas at 0.50 and 0.70 I_sat):

| x | replica ends | spread | accepted | combined | coherent |
|---|---|---|---|---|---|
| 0.35 | 88.99, 88.99 | 0.00 | True | 88.99 | 36.24 |
| 0.50 | 97.48, 102.11, 94.99 | 7.12 | False | 93.86 | 45.99 |
| 0.70 | 101.23, 109.86, 102.98 | 8.62 | False | 101.73 | 58.37 |

- R (0.35-0.7 I_sat) = 0.576 (replicas 0.554, 0.944); coherent rise 22.12
- level (0.35, 0.5 I_sat) = 91.42; c = 1.272 (at the two means 1.231, 1.312)
- all replicas within 1 order: False

- **Replica agreement at each mean.**
  - 0.35 I_sat: accepted (spread 0.00).
  - 0.50 I_sat: not accepted. The spread of 4.62 with two replicas grows to 7.12 with three; the third replica gives 94.99.
  - 0.70 I_sat: not accepted (spread 8.62; the third replica gives 102.98).
  - With three replicas the brief's agreement criterion still fails at 0.50 and 0.70 I_sat. The replica-to-replica
    scatter of the importance-stratified 3D ends (one point per stratum) is several orders at these means.
- **R over 0.35–0.7 I_sat:** 0.576 from the combined ends (two-replica value 0.650).
  - `post_b1.py` lists the replica values for replicas 1 and 2 only: 0.554 and 0.944.
  - The coherent rise over the same range is 22.12 orders.
- **Level and c:** the level at 0.35 and 0.5 I_sat is 91.42 (two-replica value 92.24), and c = 1.272 (1.231 and 1.312
  at the two means; two-replica value 1.285).
- **Against the stratified ends of round 3** (`~/cluster_results_round3.md` §4): 16 / 24 / 32 / 48 nodes gave levels
  94.89 / 90.68 / 92.47 / 90.43 and c = 1.327 / 1.260 / 1.288 / 1.256. Round 4 (level 91.42, c = 1.272) lies inside that
  range. Interpolated round-1–3 ends at exactly 0.35 and 0.5 I_sat are not in the files of this run, so they are not given.
- **Capped stratum** (`results_round4/b1_importance.json`, per set).
  - At 0.35 I_sat no node is capped (strongest node 2.03×10¹⁵ W/cm²).
  - At 0.50 and 0.70 I_sat the capped weight at 2.5×10¹⁵ W/cm² is 1.8×10⁻³ (replicas 1, 2), 1.0×10⁻³ (replica 3) and
    5.6×10⁻³ (0.70 I_sat, all replicas).
  - The end without the capped stratum equals the end in every set: 97.48 / 102.11 / 94.99 at 0.50 and
    101.23 / 109.86 / 102.98 at 0.70.
- **Convergence pair at 2.5×10¹⁵ W/cm²** (`results_round4/b1_convergence_pair.json`):
  - l_max 300: Δ end 0.0, Δ depletion −2.2×10⁻¹² relative.
  - Δt 0.0025: Δ end 0.0, Δ depletion +1.2×10⁻⁶ relative.
  - Both are accepted by the brief's rule.
  - **The end is not below the Nyquist order.** It is 199.94 in all three runs, the top of the harmonic range used by
    the comparison script, so the end criterion is not informative at the cap. The depletion criterion is.

## 2. B2: argon in three dimensions

### 2.1 Acceptance (`task_argon/accept_argon.json`, verbatim)

```
"config": {"potential": "tonglin", "dr": 0.0125, "dt_max": 0.05, "energy_tol": 0.004, "samples_per_cycle": 800}
"checks": {"m1_energy": -0.5800870758044645, "m1_equal": true,
           "field_free_P_dt0.05": 1.0000000000107336, "field_free_P_dt0.02": 1.000000000011808, "field_free_P_dt0.01": 0.9999999999751285,
           "weak_field_ends": {"dipole": 399.9375, "acceleration": 399.9375}, "routes_agree_1_order": true,
           "weak_field_P_ground": 0.9811527368329654, "weak_field_wall_h": 1.10763293352392}
"energies": {"tonglin": {"0.05": -0.6006857099841278, "0.025": -0.5826711274382292, "0.0125": -0.5800870758044744, "0.00625": -0.5797407387646015}}
"cost_projection_core_h": {"B2a (32 runs)": 378, "B2b (51 runs)": 1092, "scale_vs_hydrogen": 7.38}
```

- **3p energies (Tong–Lin potential):** −0.60069 (dr 0.05), −0.58267 (0.025), −0.58009 (0.0125) and −0.57974 (0.00625).
  - Chosen: Tong–Lin, dr 0.0125, which is within the 0.004 tolerance of the dr/2 value.
  - The first acceptance run (14490884) tested only dr 0.05/0.025/0.0125 and stopped at check 1. On the user's
    instruction dr 0.00625 was added and the check was rerun (14506908, passed; §3).
- **m = 1 energy:** −0.5800870758044645, equal to m = 0.
- **Field-free stationarity:** P = 1.0000000000107 (dt 0.05), 1.0000000000118 (0.02) and 0.9999999999751 (0.01). Chosen dt: 0.05.
- **Weak-field ends:** 399.94 by both the dipole and the acceleration route, so the routes agree within 1 order. 399.94
  is the top of the harmonic range (800 samples per cycle), a first sign of the problem described in §2.3.
- **Cost projection:** B2a 378 core-h, B2b 1092 core-h, below the 1,500 core-h gate, so B2b was run. It used 1240.8
  core-h, including the cancelled first attempts; see §0.

### 2.2 B2a: saturation (verbatim from `results/summary_round4.md`)

- I_sat closed shell 4.1027e+14, per orbital (m = 0) 5.6390e+14 W/cm^2
- library adk: I_sat 4.9652e+14 (ratio 1.210), rms log-depletion difference 1.769
- library ppt_p: I_sat 3.2261e+14 (ratio 0.786), rms log-depletion difference 0.878

- **Single-atom ends** (`results_round4/b2a_saturation.json`, dipole route, m = 0):
  - 399.94 at the 12 intensities from 5.0×10¹³ to 5.14×10¹⁴ W/cm². That is the top of the range, not a −25 dB end.
  - Real ends only at the four strongest intensities: 99.36, 116.11, 137.85 and 160.72 at 6.36, 7.86, 9.71 and
    12.0 ×10¹⁴ W/cm².
  - The acceleration route and the closed-shell sum show the same pinning (399.94 at the lowest intensities, with one
    value of 330.57).
  - I_sat itself comes from the ground-state depletion and is not affected.

### 2.3 B2b: ensembles

**Ends at 0.35, 0.5, 0.7 I_sat, coherent ends, R, level, c: not available.**
- `task_argon/post_b2b.py` stops with `ZeroDivisionError` when it forms R.
- The ensemble ends and the coherent ends are all 399.94 at all three means, so R = 0/0. Level and c would be read from
  the same pinned values. Source: `results_round4/b2b_end_diagnostic.json`, from the site script
  `task_argon/b2b_end_diagnostic.py`, which uses the bundle's measure and changes no code.

Diagnosis (same file):
- **The harmonic range ends at H399.94** (800 samples per cycle). The −25 dB end is found nowhere below it.
- **Spectral levels of the coherent references** (median in each band, dB relative to the spectrum maximum):

  | mean | H11–50 | H50–100 | H100–150 | H150–200 | H200–300 | H300–400 | order of the maximum |
  |---|---|---|---|---|---|---|---|
  | 0.35 I_sat | −42.4 | −44.4 | −42.3 | −31.5 | −42.7 | −43.1 | H178.2 |
  | 0.50 I_sat | −31.9 | −47.1 | −40.8 | −29.0 | −34.4 | −29.1 | H182.0 |
  | 0.70 I_sat | −29.7 | −46.2 | −41.1 | −32.8 | −36.1 | −30.0 | H1.0 |

- **The signal above the cutoff is unphysical.**
  - The classical cutoff of argon at these intensities (800 nm assumed) lies around H25–45.
  - The spectra are as loud or louder far above it: the global maximum at H178–182 for two of the means, and medians at
    H300–400 equal to or above those at H11–50.
  - So the dipole-route spectra of these 3D argon runs contain a high-frequency component that does not fall off, and
    the −25 dB end measure (plateau H11..N_c, then 25 dB below) never triggers.
  - The same effect pins the B2a single-atom ends up to 5.1×10¹⁴ W/cm² (§2.2). At the four strongest intensities the
    harmonic emission is strong enough to set a real end.
- **Possible causes, not tested here.** Time-step or grid noise of the argon propagation near the Nyquist order, or an
  artefact of the dipole route with the Tong–Lin potential. Qprop's `accel_z` may assume a Coulomb potential, but the
  acceleration route shows the same pinning (§2.1). The rules forbid changing the library or the measure, so B2b is
  reported as runs complete, analysis not possible.

## 3. Deviations and problems

1. **B2 acceptance, first attempt.** Job 14490884 stopped at check 1: dr 0.0125 gave −0.58009, but no dr/2 grid was
   tested, and dr 0.025 against 0.0125 differ by 0.0026 (> 0.002). On the user's instruction (2026-09-26) dr 0.00625 was
   added to `task_argon/accept_argon.py` (original kept as `.orig`; the first result as
   `accept_argon.first_attempt_stopped.json`), and the check was rerun (14506908, passed).
2. **B2b time limit.** The first B2b array (48 h limit) was cancelled for its 10 strongest runs after 26.3 h. Step
   progress of 24–43 % projected 61–107 h, and the runs do not checkpoint. They were rerun from scratch with
   5-12:00:00 (14708421) and completed in 66–77 h. The cancelled attempts are included in the B2b core-hours.
3. **B2b analysis not possible (§2.3).** `post_b2b.py` fails, because every −25 dB end sits at the top of the harmonic
   range. The spectra and the diagnostic are reported, and no code was changed (rule 1).
4. **B1 post-processing** was run only after B2b had finished (2026-10-03). The B1 runs had completed on 2026-09-27.
5. **B1 third replica.** At 0.50 and 0.70 I_sat the two replica ends differ by 4.62 and 8.62 orders (> 1),
   so a third replica was generated with `nodes_b1.py --x 0.5 0.7 --replicas 3 --seed0 1`, 45 new runs, as the brief
   prescribes.
   - That command rewrites `task4_clamp3d/b1/nodes_b1.json` with only the two means. Its replicas 1 and 2 are identical
     to the original ones (checked).
   - The x = 0.35 sets were therefore merged back from the backup (`nodes_b1.json.two_replicas`). The new-only file is
     kept as `nodes_b1.json.x050_x070_three_replicas`.
   - Jobs: band 1 14912340 (21 runs), band 2 14912341 (8), band 3 14912342 (6), band 4 14912343 (10; 36 h limit);
     45/45 completed, 111.5 core-h, longest 9.76 h.
   - With three replicas the agreement criterion still fails at 0.50 and 0.70 I_sat (spreads 7.12 and 8.62). No
     further replicas were run, because the brief prescribes one third replica.
6. **Convergence pair end at the top of its range (§1)** makes the end criterion uninformative at the cap.
7. **`tdse/qprop/b2_convpair.py`** was adapted to 800 samples per cycle (original kept as `.orig`), as the brief asks.

## 4. Machine-readable summary

`~/uq_round4/cluster_bundle_round4/results/summary_round4.json` (with the sha256 prefixes of the files it read), plus
`results_round4/b2b_end_diagnostic.json` and `results_round4/b1_convergence_pair.json` from this run.

## 5. Returned files (`results_round4_bundle.zip`)

- `cluster_results_round4.md`; `results/summary_round4.{json,md}`;
- `results_round4/` (b1_pipeline_check, b1_importance (three replicas), b1_importance_two_replicas, b1_convergence_pair, b2a_saturation, b2b_end_diagnostic);
- the node files and run lists: `task4_clamp3d/b1/nodes_b1.json` (merged) and its two variants, the B1 run lists, `task_argon/nodes_b2b.json`, `runlist_b2a.txt`, `runlist_b2b.txt`;
- `task_argon/accept_argon.json`, `accept_argon.first_attempt_stopped.json`, `argon_config.json`;
- the `meta.json` of every new run (`runs_b4/`, `runs_argon/`, `runs_conv_b4/`), and the `acc.npz` of the convergence pair and of the three B1 coherent references;
- the site scripts `task_argon/b2b_end_diagnostic.py`, `task_argon/run_b2b_chain.sh`; `logs/round4_jobs.txt` and the SLURM logs of the round-4 jobs;
- `code_round4/`: the code changes of this round (README).
  - The two modified bundle scripts with their originals and unified diffs: `task_argon/accept_argon.py`, with dr 0.00625
    added; and `tdse/qprop/b2_convpair.py`, with 800 samples per cycle and the round-4 directories.
  - The site scripts: `b2b_end_diagnostic.py`, `run_b2b_chain.sh`, `pipeline_check_b4.py`.
  - The library (ultrafastq 2.4.44) was not modified.
